use std::{
    collections::{BTreeMap, HashSet},
    fmt,
};

use motionforge::prelude::FrameDesc;
use serde::{Deserialize, Serialize};
use serde_json::Number;

use crate::{
    filtergraph::{FilterGraph, FilterOperation},
    graph_document::NodeId,
};

const SCHEMA_VERSION: u32 = 1;
pub(crate) const EXPOSURE_STOPS_PARAM_ID: &str = "motionforge.exposure.stops";
pub(crate) const LENS_FLARE_SOURCE_X_PARAM_ID: &str = "motionforge.lens_flare.source.x";
pub(crate) const LENS_FLARE_SOURCE_Y_PARAM_ID: &str = "motionforge.lens_flare.source.y";
const EXPOSURE_STOPS_MIN: f32 = -32.0;
const EXPOSURE_STOPS_MAX: f32 = 32.0;
const NANOSECONDS_PER_SECOND: u128 = 1_000_000_000;
const NANOSECONDS_PER_MILLISECOND: u128 = 1_000_000;
const I64_UPPER_EXCLUSIVE_AS_F64: f64 = 9_223_372_036_854_775_808.0;

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct AnimationSet {
    tracks: Vec<AnimationTrack>,
}

pub(crate) struct KeyframeEdit<'a> {
    pub node_id: &'a str,
    pub param_id: &'a str,
    pub time_domain: TimeDomain,
    pub time: TrackTime,
    pub value: f32,
    pub interpolation: Interpolation,
    pub minimum: f32,
    pub maximum: f32,
    pub value_name: &'static str,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AnimationTrack {
    node_id: String,
    param_id: String,
    time_domain: TimeDomain,
    interpolation: Interpolation,
    keys: Vec<KeyframeKey>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum TrackTime {
    PresentationTimeNs(i64),
    FrameIndex(u64),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TimeDomain {
    PresentationTimeNs,
    FrameIndex,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Interpolation {
    Linear,
    Hold,
    Smooth,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct KeyframeKey {
    pub(crate) time: TrackTime,
    pub(crate) value: f32,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RawAnimationSet {
    schema_version: u32,
    tracks: Vec<RawTrack>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RawTrack {
    node_id: String,
    param_id: String,
    time_domain: TimeDomain,
    interpolation: Interpolation,
    keys: Vec<RawKey>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RawKey {
    time: Number,
    value: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum KeyframeError {
    InvalidJson(String),
    UnsupportedVersion(u32),
    InvalidTrack(String),
    InvalidTime(String),
    InvalidValue(String),
    UnknownNodeId(String),
    UnknownParameter { node_id: String, param_id: String },
    TimestampOutOfRange,
}

impl fmt::Display for KeyframeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson(detail) => write!(formatter, "invalid animation sidecar: {detail}"),
            Self::UnsupportedVersion(version) => write!(
                formatter,
                "unsupported animation schema version {version}; expected {SCHEMA_VERSION}"
            ),
            Self::InvalidTrack(detail) => write!(formatter, "invalid keyframe track: {detail}"),
            Self::InvalidTime(detail) => write!(formatter, "invalid keyframe time: {detail}"),
            Self::InvalidValue(detail) => write!(formatter, "invalid keyframe value: {detail}"),
            Self::UnknownNodeId(node_id) => {
                write!(
                    formatter,
                    "animation track references unknown node ID {node_id:?}"
                )
            }
            Self::UnknownParameter { node_id, param_id } => write!(
                formatter,
                "node {node_id:?} does not declare animatable parameter {param_id:?}"
            ),
            Self::TimestampOutOfRange => write!(
                formatter,
                "frame presentation timestamp cannot be represented as signed nanoseconds"
            ),
        }
    }
}

impl std::error::Error for KeyframeError {}

impl AnimationSet {
    pub(crate) fn parse(
        sidecar_json: Option<&str>,
        inline_keys: &[String],
    ) -> Result<Self, KeyframeError> {
        let mut sidecar = match sidecar_json {
            Some(source) => parse_sidecar(source)?,
            None => Self::default(),
        };
        let inline = parse_inline_keys(inline_keys)?;
        let inline_targets = inline
            .iter()
            .map(|track| (track.node_id.as_str(), track.param_id.as_str()))
            .collect::<HashSet<_>>();
        sidecar.tracks.retain(|track| {
            !inline_targets.contains(&(track.node_id.as_str(), track.param_id.as_str()))
        });
        sidecar.tracks.extend(inline);
        Ok(sidecar)
    }

    pub(crate) fn tracks(&self) -> &[AnimationTrack] {
        &self.tracks
    }

    pub(crate) fn track_for_target(
        &self,
        node_id: &str,
        param_id: &str,
    ) -> Option<&AnimationTrack> {
        self.tracks
            .iter()
            .find(|track| track.node_id == node_id && track.param_id == param_id)
    }

    pub(crate) fn has_track(&self, node_id: &str, param_id: &str) -> bool {
        self.track_for_target(node_id, param_id).is_some()
    }

    pub(crate) fn has_tracks_for_node(&self, node_id: &str) -> bool {
        self.tracks.iter().any(|track| track.node_id == node_id)
    }

    pub(crate) fn tracks_compatible_with_operation(
        &self,
        node_id: &str,
        operation: &FilterOperation,
    ) -> bool {
        self.tracks
            .iter()
            .filter(|track| track.node_id == node_id)
            .all(|track| parameter_contract(operation, &track.param_id).is_some())
    }

    pub(crate) fn upsert_exposure_key(
        &mut self,
        node_id: &str,
        time_domain: TimeDomain,
        time: TrackTime,
        value: f32,
        interpolation: Interpolation,
    ) -> Result<(), KeyframeError> {
        self.upsert_key(KeyframeEdit {
            node_id,
            param_id: EXPOSURE_STOPS_PARAM_ID,
            time_domain,
            time,
            value,
            interpolation,
            minimum: EXPOSURE_STOPS_MIN,
            maximum: EXPOSURE_STOPS_MAX,
            value_name: "Exposure stops",
        })
    }

    pub(crate) fn upsert_key(&mut self, edit: KeyframeEdit<'_>) -> Result<(), KeyframeError> {
        let KeyframeEdit {
            node_id,
            param_id,
            time_domain,
            time,
            value,
            interpolation,
            minimum,
            maximum,
            value_name,
        } = edit;
        let key = KeyframeKey {
            time,
            value: validate_range(value, minimum, maximum, value_name)?,
        };
        if !key_matches_domain(time, time_domain) {
            return Err(KeyframeError::InvalidTime(
                "key time does not match its declared time domain".into(),
            ));
        }

        if let Some(track) = self
            .tracks
            .iter_mut()
            .find(|track| track.node_id == node_id && track.param_id == param_id)
        {
            if track.time_domain != time_domain {
                return Err(KeyframeError::InvalidTrack(format!(
                    "track for node {node_id:?} cannot mix presentation-time and frame-index keys"
                )));
            }
            track.interpolation = interpolation;
            match track
                .keys
                .binary_search_by_key(&time, |existing| existing.time)
            {
                Ok(index) => track.keys[index].value = key.value,
                Err(index) => track.keys.insert(index, key),
            }
            validate_track(track, "edited")?;
        } else {
            let track = AnimationTrack {
                node_id: node_id.to_owned(),
                param_id: param_id.to_owned(),
                time_domain,
                interpolation,
                keys: vec![key],
            };
            validate_track(&track, "edited")?;
            self.tracks.push(track);
        }
        self.tracks.sort_by(|left, right| {
            (&left.node_id, &left.param_id).cmp(&(&right.node_id, &right.param_id))
        });
        Ok(())
    }

    pub(crate) fn remove_key(
        &mut self,
        node_id: &str,
        param_id: &str,
        time: TrackTime,
    ) -> Result<(), KeyframeError> {
        let Some(track_index) = self
            .tracks
            .iter()
            .position(|track| track.node_id == node_id && track.param_id == param_id)
        else {
            return Err(KeyframeError::InvalidTrack(format!(
                "node {node_id:?} has no keyframe track for {param_id:?}"
            )));
        };
        let track = &mut self.tracks[track_index];
        let Ok(key_index) = track.keys.binary_search_by_key(&time, |key| key.time) else {
            return Err(KeyframeError::InvalidTime(format!(
                "node {node_id:?} has no key at the selected time"
            )));
        };
        track.keys.remove(key_index);
        if track.keys.is_empty() {
            self.tracks.remove(track_index);
        }
        Ok(())
    }

    pub(crate) fn remove_node_tracks(&mut self, node_id: &str) {
        self.tracks.retain(|track| track.node_id != node_id);
    }

    pub(crate) fn retain_node_tracks(&mut self, node_ids: &HashSet<&str>) {
        self.tracks
            .retain(|track| node_ids.contains(track.node_id()));
    }

    pub(crate) fn to_json(&self) -> Result<String, KeyframeError> {
        let mut tracks = self.tracks.iter().collect::<Vec<_>>();
        tracks.sort_by(|left, right| {
            (&left.node_id, &left.param_id).cmp(&(&right.node_id, &right.param_id))
        });
        let serialized_tracks = tracks
            .into_iter()
            .map(|track| {
                let keys = track
                    .keys
                    .iter()
                    .map(|key| {
                        let time = match key.time {
                            TrackTime::PresentationTimeNs(value) => Number::from(value),
                            TrackTime::FrameIndex(value) => Number::from(value),
                        };
                        RawKey {
                            time,
                            value: key.value,
                        }
                    })
                    .collect();
                RawTrack {
                    node_id: track.node_id.clone(),
                    param_id: track.param_id.clone(),
                    time_domain: track.time_domain,
                    interpolation: track.interpolation,
                    keys,
                }
            })
            .collect();
        serde_json::to_string_pretty(&RawAnimationSet {
            schema_version: SCHEMA_VERSION,
            tracks: serialized_tracks,
        })
        .map_err(|error| KeyframeError::InvalidJson(error.to_string()))
    }

    pub(crate) fn parse_editor_key(
        source: &str,
    ) -> Result<(TimeDomain, TrackTime, f32, Interpolation), KeyframeError> {
        let (time_text, value_and_mode) = source
            .split_once('=')
            .ok_or_else(|| KeyframeError::InvalidTrack("key must use TIME=VALUE[:MODE]".into()))?;
        let (value_text, mode) = match value_and_mode.rsplit_once(':') {
            Some((value, mode)) => (value, Interpolation::parse(mode)?),
            None => (value_and_mode, Interpolation::Linear),
        };
        let value = value_text
            .parse::<f32>()
            .map_err(|_| KeyframeError::InvalidValue(format!("{value_text:?} is not an f32")))?;
        let value = validate_finite_value(value)?;
        let (domain, time) = parse_inline_time(time_text)?;
        Ok((domain, time, value, mode))
    }

    pub(crate) fn validate_targets(
        &self,
        graph: &FilterGraph,
        node_ids: &[NodeId],
    ) -> Result<(), KeyframeError> {
        if graph.nodes.len() != node_ids.len() {
            return Err(KeyframeError::InvalidTrack(format!(
                "{} stable node IDs were supplied for {} graph nodes",
                node_ids.len(),
                graph.nodes.len()
            )));
        }
        let mut node_positions = BTreeMap::new();
        for (index, node_id) in node_ids.iter().enumerate() {
            if node_positions.insert(node_id.as_str(), index).is_some() {
                return Err(KeyframeError::InvalidTrack(format!(
                    "duplicate stable node ID {:?}",
                    node_id.as_str()
                )));
            }
        }
        for track in &self.tracks {
            let Some(index) = node_positions.get(track.node_id.as_str()).copied() else {
                return Err(KeyframeError::UnknownNodeId(track.node_id.clone()));
            };
            let Some((minimum, maximum, value_name)) =
                parameter_contract(&graph.nodes[index].operation, &track.param_id)
            else {
                return Err(KeyframeError::UnknownParameter {
                    node_id: track.node_id.clone(),
                    param_id: track.param_id.clone(),
                });
            };
            for key in &track.keys {
                validate_range(key.value, minimum, maximum, value_name)?;
            }
        }
        Ok(())
    }
}

impl AnimationTrack {
    pub(crate) fn node_id(&self) -> &str {
        &self.node_id
    }

    pub(crate) fn param_id(&self) -> &str {
        &self.param_id
    }

    pub(crate) fn time_domain(&self) -> TimeDomain {
        self.time_domain
    }

    pub(crate) fn interpolation(&self) -> Interpolation {
        self.interpolation
    }

    pub(crate) fn keys(&self) -> &[KeyframeKey] {
        &self.keys
    }

    pub(crate) fn evaluate(&self, frame: &FrameDesc) -> Result<f32, KeyframeError> {
        let time = match self.time_domain {
            TimeDomain::PresentationTimeNs => {
                TrackTime::PresentationTimeNs(timestamp_to_nanoseconds(frame.timestamp.0)?)
            }
            TimeDomain::FrameIndex => TrackTime::FrameIndex(frame.index),
        };
        if let Ok(index) = self.keys.binary_search_by_key(&time, |key| key.time) {
            return Ok(self.keys[index].value);
        }
        let insertion = self.keys.partition_point(|key| key.time < time);
        if insertion == 0 {
            return Ok(self.keys[0].value);
        }
        if insertion == self.keys.len() {
            return Ok(self.keys[self.keys.len() - 1].value);
        }
        let before = self.keys[insertion - 1];
        let after = self.keys[insertion];
        if self.interpolation == Interpolation::Hold {
            return Ok(before.value);
        }
        let weight = interpolation_weight(before.time, time, after.time, self.time_domain);
        let weight = if self.interpolation == Interpolation::Smooth {
            weight * weight * (3.0 - 2.0 * weight)
        } else {
            weight
        };
        let value = before.value + (after.value - before.value) * weight as f32;
        validate_finite_value(value)
    }
}

impl TimeDomain {
    fn parse_key(self, number: &Number) -> Result<TrackTime, KeyframeError> {
        match self {
            Self::PresentationTimeNs => number
                .as_i64()
                .map(TrackTime::PresentationTimeNs)
                .ok_or_else(|| {
                    KeyframeError::InvalidTime(
                        "presentation_time_ns keys must be signed integer nanoseconds".into(),
                    )
                }),
            Self::FrameIndex => number.as_u64().map(TrackTime::FrameIndex).ok_or_else(|| {
                KeyframeError::InvalidTime(
                    "frame_index keys must be nonnegative integer frame indices".into(),
                )
            }),
        }
    }
}

fn parse_sidecar(source: &str) -> Result<AnimationSet, KeyframeError> {
    let raw: RawAnimationSet = serde_json::from_str(source)
        .map_err(|error| KeyframeError::InvalidJson(error.to_string()))?;
    if raw.schema_version != SCHEMA_VERSION {
        return Err(KeyframeError::UnsupportedVersion(raw.schema_version));
    }
    let mut tracks = Vec::with_capacity(raw.tracks.len());
    let mut targets = HashSet::new();
    for raw_track in raw.tracks {
        if !targets.insert((raw_track.node_id.clone(), raw_track.param_id.clone())) {
            return Err(KeyframeError::InvalidTrack(format!(
                "node {:?} parameter {:?} appears in more than one sidecar track",
                raw_track.node_id, raw_track.param_id
            )));
        }
        let mut keys = Vec::with_capacity(raw_track.keys.len());
        for raw_key in raw_track.keys {
            keys.push(KeyframeKey {
                time: raw_track.time_domain.parse_key(&raw_key.time)?,
                value: validate_finite_value(raw_key.value)?,
            });
        }
        let track = AnimationTrack {
            node_id: raw_track.node_id,
            param_id: raw_track.param_id,
            time_domain: raw_track.time_domain,
            interpolation: raw_track.interpolation,
            keys,
        };
        validate_track(&track, "sidecar")?;
        tracks.push(track);
    }
    Ok(AnimationSet { tracks })
}

fn parse_inline_keys(values: &[String]) -> Result<Vec<AnimationTrack>, KeyframeError> {
    let mut grouped = BTreeMap::<(String, String), AnimationTrack>::new();
    for value in values {
        let (identity, value_and_mode) = value.split_once('=').ok_or_else(|| {
            KeyframeError::InvalidTrack(format!(
                "inline key {value:?} must use NODE_ID:PARAM_ID@TIME=VALUE[:MODE]"
            ))
        })?;
        let (value_text, interpolation) = match value_and_mode.rsplit_once(':') {
            Some((value_text, mode)) => (value_text, Interpolation::parse(mode)?),
            None => (value_and_mode, Interpolation::Linear),
        };
        let value = value_text
            .parse::<f32>()
            .map_err(|_| KeyframeError::InvalidValue(format!("{value_text:?} is not an f32")))?;
        let value = validate_finite_value(value)?;
        let (target, time_text) = identity.split_once('@').ok_or_else(|| {
            KeyframeError::InvalidTrack(format!(
                "inline key {value:?} must include @TIME before =VALUE"
            ))
        })?;
        let (node_id, param_id) = target.split_once(':').ok_or_else(|| {
            KeyframeError::InvalidTrack(
                "inline key target must be NODE_ID:PARAM_ID with a stable node ID".into(),
            )
        })?;
        if node_id.is_empty() || param_id.is_empty() {
            return Err(KeyframeError::InvalidTrack(
                "inline key node ID and parameter ID must be nonempty".into(),
            ));
        }
        let (time_domain, time) = parse_inline_time(time_text)?;
        let key = KeyframeKey { time, value };
        let target = (node_id.to_owned(), param_id.to_owned());
        match grouped.get_mut(&target) {
            Some(track) => {
                if track.time_domain != time_domain {
                    return Err(KeyframeError::InvalidTrack(format!(
                        "inline track for node {:?} parameter {:?} mixes time domains: presentation time and frame index",
                        target.0, target.1
                    )));
                }
                if track.interpolation != interpolation {
                    return Err(KeyframeError::InvalidTrack(format!(
                        "inline track for node {:?} parameter {:?} uses more than one interpolation mode",
                        target.0, target.1
                    )));
                }
                track.keys.push(key);
            }
            None => {
                grouped.insert(
                    target.clone(),
                    AnimationTrack {
                        node_id: target.0,
                        param_id: target.1,
                        time_domain,
                        interpolation,
                        keys: vec![key],
                    },
                );
            }
        }
    }
    let mut tracks = grouped.into_values().collect::<Vec<_>>();
    for track in &tracks {
        validate_track(track, "inline")?;
    }
    tracks.sort_by(|left, right| {
        (&left.node_id, &left.param_id).cmp(&(&right.node_id, &right.param_id))
    });
    Ok(tracks)
}

fn parse_inline_time(source: &str) -> Result<(TimeDomain, TrackTime), KeyframeError> {
    if let Some(frame) = source.strip_suffix("frame") {
        if frame.is_empty() || !frame.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(KeyframeError::InvalidTime(format!(
                "frame key {source:?} must be an exact nonnegative integer"
            )));
        }
        let frame_index = frame.parse::<u64>().map_err(|_| {
            KeyframeError::InvalidTime(format!("frame index {frame:?} exceeds u64 range"))
        })?;
        return Ok((TimeDomain::FrameIndex, TrackTime::FrameIndex(frame_index)));
    }
    let (decimal, scale) = if let Some(decimal) = source.strip_suffix("ms") {
        (decimal, NANOSECONDS_PER_MILLISECOND)
    } else if let Some(decimal) = source.strip_suffix('s') {
        (decimal, NANOSECONDS_PER_SECOND)
    } else {
        return Err(KeyframeError::InvalidTime(format!(
            "time {source:?} must end with s, ms, or frame"
        )));
    };
    Ok((
        TimeDomain::PresentationTimeNs,
        TrackTime::PresentationTimeNs(parse_decimal_time(decimal, scale)?),
    ))
}

fn parse_decimal_time(source: &str, nanosecond_scale: u128) -> Result<i64, KeyframeError> {
    let (negative, unsigned) = match source.strip_prefix('-') {
        Some(unsigned) => (true, unsigned),
        None => (false, source.strip_prefix('+').unwrap_or(source)),
    };
    if unsigned.is_empty() {
        return Err(KeyframeError::InvalidTime(format!(
            "decimal time {source:?} has no digits"
        )));
    }
    let (whole_text, fraction_text) = match unsigned.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (unsigned, None),
    };
    if whole_text.is_empty()
        || !whole_text.bytes().all(|byte| byte.is_ascii_digit())
        || fraction_text.is_some_and(|fraction| {
            fraction.is_empty()
                || fraction.len() > 9
                || !fraction.bytes().all(|byte| byte.is_ascii_digit())
        })
    {
        return Err(KeyframeError::InvalidTime(format!(
            "decimal time {source:?} must use digits and at most nine fractional digits"
        )));
    }
    let whole = whole_text.parse::<u128>().map_err(|_| {
        KeyframeError::InvalidTime(format!("decimal time {source:?} exceeds nanosecond range"))
    })?;
    let whole_ns = whole.checked_mul(nanosecond_scale).ok_or_else(|| {
        KeyframeError::InvalidTime(format!("decimal time {source:?} exceeds nanosecond range"))
    })?;
    let fractional_ns = if let Some(fraction) = fraction_text {
        let numerator = fraction.parse::<u128>().map_err(|_| {
            KeyframeError::InvalidTime(format!("invalid fractional time {fraction:?}"))
        })?;
        let denominator = 10_u128.pow(fraction.len() as u32);
        let scaled = numerator.checked_mul(nanosecond_scale).ok_or_else(|| {
            KeyframeError::InvalidTime(format!("decimal time {source:?} exceeds nanosecond range"))
        })?;
        if !scaled.is_multiple_of(denominator) {
            return Err(KeyframeError::InvalidTime(format!(
                "decimal time {source:?} is more precise than one nanosecond"
            )));
        }
        scaled / denominator
    } else {
        0
    };
    let total = whole_ns.checked_add(fractional_ns).ok_or_else(|| {
        KeyframeError::InvalidTime(format!("decimal time {source:?} exceeds nanosecond range"))
    })?;
    let limit = if negative {
        i64::MAX as u128 + 1
    } else {
        i64::MAX as u128
    };
    if total > limit {
        return Err(KeyframeError::InvalidTime(format!(
            "decimal time {source:?} exceeds signed nanosecond range"
        )));
    }
    if negative {
        if total == i64::MAX as u128 + 1 {
            Ok(i64::MIN)
        } else {
            Ok(-(total as i64))
        }
    } else {
        Ok(total as i64)
    }
}

impl Interpolation {
    pub(crate) fn parse(source: &str) -> Result<Self, KeyframeError> {
        match source {
            "linear" => Ok(Self::Linear),
            "hold" => Ok(Self::Hold),
            "smooth" => Ok(Self::Smooth),
            _ => Err(KeyframeError::InvalidTrack(format!(
                "unknown interpolation mode {source:?}; expected linear, hold, or smooth"
            ))),
        }
    }
}

fn validate_track(track: &AnimationTrack, source: &str) -> Result<(), KeyframeError> {
    if track.keys.is_empty() {
        return Err(KeyframeError::InvalidTrack(format!(
            "{source} track for node {:?} parameter {:?} has no keys",
            track.node_id, track.param_id
        )));
    }
    if track.node_id.is_empty() || track.param_id.is_empty() {
        return Err(KeyframeError::InvalidTrack(format!(
            "{source} track node ID and parameter ID must be nonempty"
        )));
    }
    for (index, key) in track.keys.iter().enumerate() {
        if !key_matches_domain(key.time, track.time_domain) {
            return Err(KeyframeError::InvalidTime(format!(
                "{source} track mixes time domains"
            )));
        }
        validate_finite_value(key.value)?;
        if index > 0 && track.keys[index - 1].time >= key.time {
            return Err(KeyframeError::InvalidTrack(format!(
                "{source} track keys must be strictly increasing; duplicate or unsorted time at key {index}"
            )));
        }
    }
    Ok(())
}

fn key_matches_domain(time: TrackTime, domain: TimeDomain) -> bool {
    matches!(
        (domain, time),
        (
            TimeDomain::PresentationTimeNs,
            TrackTime::PresentationTimeNs(_)
        ) | (TimeDomain::FrameIndex, TrackTime::FrameIndex(_))
    )
}

fn validate_finite_value(value: f32) -> Result<f32, KeyframeError> {
    if !value.is_finite() {
        return Err(KeyframeError::InvalidValue(format!(
            "keyframe values must be finite, got {value}"
        )));
    }
    Ok(value)
}

fn validate_range(
    value: f32,
    minimum: f32,
    maximum: f32,
    value_name: &str,
) -> Result<f32, KeyframeError> {
    validate_finite_value(value)?;
    if !(minimum..=maximum).contains(&value) {
        return Err(KeyframeError::InvalidValue(format!(
            "{value_name} must be within [{minimum}, {maximum}], got {value}"
        )));
    }
    Ok(value)
}

pub(crate) fn parameter_contract(
    operation: &FilterOperation,
    param_id: &str,
) -> Option<(f32, f32, &'static str)> {
    match (operation, param_id) {
        (FilterOperation::Exposure(_), EXPOSURE_STOPS_PARAM_ID) => {
            Some((EXPOSURE_STOPS_MIN, EXPOSURE_STOPS_MAX, "Exposure stops"))
        }
        (FilterOperation::LensFlare(_), LENS_FLARE_SOURCE_X_PARAM_ID) => {
            Some((0.0, 1.0, "Lens Flare source X"))
        }
        (FilterOperation::LensFlare(_), LENS_FLARE_SOURCE_Y_PARAM_ID) => {
            Some((0.0, 1.0, "Lens Flare source Y"))
        }
        _ => None,
    }
}

fn timestamp_to_nanoseconds(seconds: f64) -> Result<i64, KeyframeError> {
    let nanoseconds = seconds * NANOSECONDS_PER_SECOND as f64;
    if !nanoseconds.is_finite()
        || nanoseconds < -I64_UPPER_EXCLUSIVE_AS_F64
        || nanoseconds >= I64_UPPER_EXCLUSIVE_AS_F64
    {
        return Err(KeyframeError::TimestampOutOfRange);
    }
    let rounded = nanoseconds.round();
    if rounded < -I64_UPPER_EXCLUSIVE_AS_F64 || rounded >= I64_UPPER_EXCLUSIVE_AS_F64 {
        return Err(KeyframeError::TimestampOutOfRange);
    }
    Ok(rounded as i64)
}

fn interpolation_weight(
    before: TrackTime,
    current: TrackTime,
    after: TrackTime,
    domain: TimeDomain,
) -> f64 {
    match (domain, before, current, after) {
        (
            TimeDomain::PresentationTimeNs,
            TrackTime::PresentationTimeNs(before),
            TrackTime::PresentationTimeNs(current),
            TrackTime::PresentationTimeNs(after),
        ) => (current as i128 - before as i128) as f64 / (after as i128 - before as i128) as f64,
        (
            TimeDomain::FrameIndex,
            TrackTime::FrameIndex(before),
            TrackTime::FrameIndex(current),
            TrackTime::FrameIndex(after),
        ) => (current - before) as f64 / (after - before) as f64,
        _ => unreachable!("track keys and evaluation descriptor use one validated time domain"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use motionforge::prelude::{
        AlphaMode, ColorMetadata, ColorSpace, TextureDesc, TextureUsage, Timestamp,
    };

    fn frame(timestamp_seconds: f64, index: u64) -> FrameDesc {
        FrameDesc {
            image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Straight,
            },
            timestamp: Timestamp(timestamp_seconds),
            index,
        }
    }

    fn track(interpolation: Interpolation) -> AnimationTrack {
        AnimationTrack {
            node_id: "node-000001".into(),
            param_id: EXPOSURE_STOPS_PARAM_ID.into(),
            time_domain: TimeDomain::PresentationTimeNs,
            interpolation,
            keys: vec![
                KeyframeKey {
                    time: TrackTime::PresentationTimeNs(0),
                    value: -2.0,
                },
                KeyframeKey {
                    time: TrackTime::PresentationTimeNs(1_000_000_000),
                    value: 2.0,
                },
            ],
        }
    }

    #[test]
    fn decimal_times_convert_exactly_and_reject_subnanosecond_values() {
        assert_eq!(
            parse_inline_time("2.5s").unwrap().1,
            TrackTime::PresentationTimeNs(2_500_000_000)
        );
        assert_eq!(
            parse_inline_time("2500ms").unwrap().1,
            TrackTime::PresentationTimeNs(2_500_000_000)
        );
        assert_eq!(
            parse_inline_time("17frame").unwrap().1,
            TrackTime::FrameIndex(17)
        );
        assert!(parse_inline_time("1e3s").is_err());
        assert!(parse_inline_time("0.0000000001s").is_err());
    }

    #[test]
    fn evaluation_returns_knots_clamps_and_interpolates_modes() {
        assert_eq!(
            track(Interpolation::Linear)
                .evaluate(&frame(0.5, 0))
                .unwrap(),
            0.0
        );
        assert_eq!(
            track(Interpolation::Smooth)
                .evaluate(&frame(0.5, 0))
                .unwrap(),
            0.0
        );
        assert_eq!(
            track(Interpolation::Hold).evaluate(&frame(0.5, 0)).unwrap(),
            -2.0
        );
        assert_eq!(
            track(Interpolation::Linear)
                .evaluate(&frame(2.0, 0))
                .unwrap(),
            2.0
        );
        assert_eq!(
            track(Interpolation::Linear)
                .evaluate(&frame(1.0, 0))
                .unwrap(),
            2.0
        );
    }

    #[test]
    fn inline_keys_replace_the_complete_sidecar_track() {
        let sidecar = r#"{"schema_version":1,"tracks":[{"node_id":"node-000001","param_id":"motionforge.exposure.stops","time_domain":"presentation_time_ns","interpolation":"linear","keys":[{"time":0,"value":-1.0},{"time":1000000000,"value":1.0}]}]}"#;
        let inline = vec!["node-000001:motionforge.exposure.stops@0s=2.0:hold".into()];
        let set = AnimationSet::parse(Some(sidecar), &inline).unwrap();
        assert_eq!(set.tracks().len(), 1);
        assert_eq!(set.tracks()[0].evaluate(&frame(0.5, 0)).unwrap(), 2.0);
    }

    #[test]
    fn editor_key_upserts_are_ordered_and_round_trip_the_existing_sidecar_schema() {
        let mut set = AnimationSet::default();
        set.upsert_exposure_key(
            "node-000001",
            TimeDomain::PresentationTimeNs,
            TrackTime::PresentationTimeNs(1_000_000_000),
            1.0,
            Interpolation::Linear,
        )
        .unwrap();
        set.upsert_exposure_key(
            "node-000001",
            TimeDomain::PresentationTimeNs,
            TrackTime::PresentationTimeNs(0),
            0.0,
            Interpolation::Linear,
        )
        .unwrap();
        set.upsert_exposure_key(
            "node-000001",
            TimeDomain::PresentationTimeNs,
            TrackTime::PresentationTimeNs(1_000_000_000),
            0.5,
            Interpolation::Linear,
        )
        .unwrap();

        let json = set.to_json().expect("edited sidecar should serialize");
        let restored = AnimationSet::parse(Some(&json), &[]).unwrap();
        assert_eq!(restored, set);
        assert_eq!(restored.tracks().len(), 1);
        assert_eq!(
            restored.tracks()[0].keys[0].time,
            TrackTime::PresentationTimeNs(0)
        );
        assert_eq!(restored.tracks()[0].keys[1].value, 0.5);
        assert_eq!(
            restored.tracks()[0].interpolation,
            Interpolation::Linear,
            "the existing v1 format has one interpolation mode per track"
        );
    }
}
