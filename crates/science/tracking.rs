//! Deterministic one-to-one object tracking over labelled scientific frames.

use std::collections::{BTreeMap, BTreeSet};

use crate::{LabelImage, RegionRecord, RegionTable};

/// Errors returned by object tracking.
#[derive(Clone, Debug, PartialEq)]
pub enum TrackingError {
    /// A physical centroid spacing is invalid.
    InvalidSpacing,
    /// The configured minimum IoU is outside `[0, 1]`.
    InvalidMinimumIou(f64),
    /// A configured centroid-distance ceiling is invalid.
    InvalidMaximumCentroidDistance(f64),
    /// Label grids cannot be associated pixel-for-pixel.
    ExtentMismatch {
        /// Width and height of the first frame, required for all frames.
        expected: [u32; 2],
        /// Width and height of the supplied frame.
        actual: [u32; 2],
        /// Zero-based index of the frame that failed validation.
        frame_index: usize,
    },
    /// A supplied region table does not describe exactly the labels in its frame.
    RegionTableMismatch {
        /// Zero-based index of the frame with mismatched regions.
        frame_index: usize,
    },
    /// More tracks than a non-zero `u32` identifier can represent were requested.
    TrackIdOverflow,
}

impl std::fmt::Display for TrackingError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSpacing => {
                formatter.write_str("tracking spacing must be finite and strictly positive")
            }
            Self::InvalidMinimumIou(value) => {
                write!(formatter, "minimum IoU must be in [0, 1], received {value}")
            }
            Self::InvalidMaximumCentroidDistance(value) => write!(
                formatter,
                "maximum centroid distance must be finite and non-negative, received {value}"
            ),
            Self::ExtentMismatch {
                expected,
                actual,
                frame_index,
            } => write!(
                formatter,
                "frame {frame_index} has extent {actual:?}, expected {expected:?}"
            ),
            Self::RegionTableMismatch { frame_index } => write!(
                formatter,
                "region table does not match canonical labels in frame {frame_index}"
            ),
            Self::TrackIdOverflow => formatter.write_str("track identifier space is exhausted"),
        }
    }
}

impl std::error::Error for TrackingError {}

/// Stable non-zero identifier for one tracked object lineage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TrackId(std::num::NonZeroU32);

impl TrackId {
    /// Returns the numeric stable track identifier.
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// Candidate ordering policy for one-to-one association.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AssociationPolicy {
    /// Prefer largest label intersection-over-union, then nearest physical centroid.
    MaximumOverlap,
    /// Prefer nearest physical centroid, then largest label intersection-over-union.
    NearestCentroid,
}

/// Validated configuration for deterministic pairwise association.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackingConfig {
    /// Candidate sorting policy.
    policy: AssociationPolicy,
    /// Pixel spacing in `[x, y]` order used for centroid distances.
    spacing: [f64; 2],
    /// Inclusive IoU threshold for `MaximumOverlap` candidates.
    minimum_iou: f64,
    /// Optional inclusive physical centroid-distance threshold.
    maximum_centroid_distance: Option<f64>,
}

impl TrackingConfig {
    /// Creates a tracking configuration with no minimum IoU and no distance ceiling.
    pub fn new(policy: AssociationPolicy, spacing: [f64; 2]) -> Result<Self, TrackingError> {
        if spacing
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(TrackingError::InvalidSpacing);
        }
        Ok(Self {
            policy,
            spacing,
            minimum_iou: 0.0,
            maximum_centroid_distance: None,
        })
    }

    /// Sets the inclusive overlap threshold.
    pub fn with_minimum_iou(mut self, minimum_iou: f64) -> Result<Self, TrackingError> {
        if !minimum_iou.is_finite() || !(0.0..=1.0).contains(&minimum_iou) {
            return Err(TrackingError::InvalidMinimumIou(minimum_iou));
        }
        self.minimum_iou = minimum_iou;
        Ok(self)
    }

    /// Sets an inclusive physical centroid-distance ceiling.
    pub fn with_maximum_centroid_distance(
        mut self,
        maximum_centroid_distance: f64,
    ) -> Result<Self, TrackingError> {
        if !maximum_centroid_distance.is_finite() || maximum_centroid_distance < 0.0 {
            return Err(TrackingError::InvalidMaximumCentroidDistance(
                maximum_centroid_distance,
            ));
        }
        self.maximum_centroid_distance = Some(maximum_centroid_distance);
        Ok(self)
    }

    /// Returns the validated association policy.
    pub const fn policy(self) -> AssociationPolicy {
        self.policy
    }

    /// Returns the validated physical centroid spacing.
    pub const fn spacing(self) -> [f64; 2] {
        self.spacing
    }

    /// Returns the validated inclusive overlap threshold.
    pub const fn minimum_iou(self) -> f64 {
        self.minimum_iou
    }

    /// Returns the optional validated physical centroid-distance ceiling.
    pub const fn maximum_centroid_distance(self) -> Option<f64> {
        self.maximum_centroid_distance
    }
}

/// One object observation assigned to a stable track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackObservation {
    /// Stable lineage identifier.
    pub track_id: TrackId,
    /// Input frame index.
    pub frame_index: usize,
    /// Canonical region label in this frame.
    pub region_id: u32,
    /// Pixel-space region centroid.
    pub centroid: [f64; 2],
    /// Number of labelled pixels.
    pub pixel_area: u64,
}

/// A one-to-one association from one frame to the next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackLink {
    /// Stable lineage identifier retained by the current region.
    pub track_id: TrackId,
    /// Prior frame index.
    pub from_frame: usize,
    /// Current frame index.
    pub to_frame: usize,
    /// Prior canonical region label.
    pub from_region: u32,
    /// Current canonical region label.
    pub to_region: u32,
    /// Pixel overlap IoU used for deterministic ordering.
    pub iou: f64,
    /// Physical centroid distance used for deterministic ordering.
    pub centroid_distance: f64,
}

/// An unmatched current region that starts a new track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrackBirth {
    /// Newly allocated stable identifier.
    pub track_id: TrackId,
    /// Frame that contains the new region.
    pub frame_index: usize,
    /// Canonical region label.
    pub region_id: u32,
}

/// An unmatched prior region that ends a track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrackDeath {
    /// Ending stable identifier.
    pub track_id: TrackId,
    /// Last frame containing the track.
    pub frame_index: usize,
    /// Last canonical region label.
    pub region_id: u32,
}

/// Immutable deterministic tracking result.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackTable {
    observations: Vec<TrackObservation>,
    links: Vec<TrackLink>,
    births: Vec<TrackBirth>,
    deaths: Vec<TrackDeath>,
}

impl TrackTable {
    /// Observations sorted by frame and canonical region identifier.
    pub fn observations(&self) -> &[TrackObservation] {
        &self.observations
    }

    /// Successful associations sorted by destination frame and deterministic candidate ordering.
    pub fn links(&self) -> &[TrackLink] {
        &self.links
    }

    /// Track starts sorted by frame and canonical region identifier.
    pub fn births(&self) -> &[TrackBirth] {
        &self.births
    }

    /// Track ends sorted by last frame and canonical region identifier.
    pub fn deaths(&self) -> &[TrackDeath] {
        &self.deaths
    }
}

/// Tracks validated `LabelImage`/`RegionTable` frame pairs using deterministic one-to-one links.
///
/// Each supplied table must describe exactly the non-zero labels in its paired image. Splits and
/// merges remain explicit: at most one successor and one predecessor can be linked, while all
/// other regions become a death or birth according to the selected greedy assignment.
pub fn track_frames(
    frames: &[(&LabelImage, &RegionTable)],
    config: TrackingConfig,
) -> Result<TrackTable, TrackingError> {
    if frames.is_empty() {
        return Ok(TrackTable {
            observations: Vec::new(),
            links: Vec::new(),
            births: Vec::new(),
            deaths: Vec::new(),
        });
    }
    let expected_extent = [frames[0].0.width(), frames[0].0.height()];
    let mut per_frame = Vec::with_capacity(frames.len());
    for (frame_index, (labels, regions)) in frames.iter().enumerate() {
        let extent = [labels.width(), labels.height()];
        if extent != expected_extent {
            return Err(TrackingError::ExtentMismatch {
                expected: expected_extent,
                actual: extent,
                frame_index,
            });
        }
        let records = records_by_id(regions);
        let labels_in_image = labels
            .labels()
            .iter()
            .copied()
            .filter(|label| *label != 0)
            .collect::<BTreeSet<_>>();
        if labels_in_image != records.keys().copied().collect() {
            return Err(TrackingError::RegionTableMismatch { frame_index });
        }
        per_frame.push(records);
    }

    let mut result = TrackTable {
        observations: Vec::new(),
        links: Vec::new(),
        births: Vec::new(),
        deaths: Vec::new(),
    };
    let mut next_track = 1u32;
    let mut active = BTreeMap::<u32, TrackId>::new();
    for (&region_id, record) in &per_frame[0] {
        let track_id = allocate_track_id(&mut next_track)?;
        active.insert(region_id, track_id);
        push_birth_observation(&mut result, track_id, 0, region_id, record);
    }

    for frame_index in 1..frames.len() {
        let candidates = candidates(
            frames[frame_index - 1].0,
            frames[frame_index].0,
            &per_frame[frame_index - 1],
            &per_frame[frame_index],
            &active,
            config,
        );
        let mut matched_previous = BTreeSet::new();
        let mut matched_current = BTreeSet::new();
        let mut next_active = BTreeMap::new();
        for candidate in candidates {
            if !matched_previous.insert(candidate.previous_region)
                || !matched_current.insert(candidate.current_region)
            {
                continue;
            }
            let track_id = active[&candidate.previous_region];
            next_active.insert(candidate.current_region, track_id);
            result.links.push(TrackLink {
                track_id,
                from_frame: frame_index - 1,
                to_frame: frame_index,
                from_region: candidate.previous_region,
                to_region: candidate.current_region,
                iou: candidate.iou,
                centroid_distance: candidate.centroid_distance,
            });
            push_observation(
                &mut result,
                track_id,
                frame_index,
                candidate.current_region,
                per_frame[frame_index][&candidate.current_region],
            );
        }
        for (&region_id, &track_id) in &active {
            if !matched_previous.contains(&region_id) {
                result.deaths.push(TrackDeath {
                    track_id,
                    frame_index: frame_index - 1,
                    region_id,
                });
            }
        }
        for (&region_id, record) in &per_frame[frame_index] {
            if !matched_current.contains(&region_id) {
                let track_id = allocate_track_id(&mut next_track)?;
                next_active.insert(region_id, track_id);
                push_birth_observation(&mut result, track_id, frame_index, region_id, record);
            }
        }
        active = next_active;
    }
    Ok(result)
}

fn records_by_id(regions: &RegionTable) -> BTreeMap<u32, &RegionRecord> {
    regions
        .records()
        .iter()
        .map(|record| (record.id, record))
        .collect()
}

fn allocate_track_id(next_track: &mut u32) -> Result<TrackId, TrackingError> {
    let value = *next_track;
    *next_track = next_track
        .checked_add(1)
        .ok_or(TrackingError::TrackIdOverflow)?;
    std::num::NonZeroU32::new(value)
        .map(TrackId)
        .ok_or(TrackingError::TrackIdOverflow)
}

fn push_birth_observation(
    result: &mut TrackTable,
    track_id: TrackId,
    frame_index: usize,
    region_id: u32,
    record: &RegionRecord,
) {
    result.births.push(TrackBirth {
        track_id,
        frame_index,
        region_id,
    });
    push_observation(result, track_id, frame_index, region_id, record);
}

fn push_observation(
    result: &mut TrackTable,
    track_id: TrackId,
    frame_index: usize,
    region_id: u32,
    record: &RegionRecord,
) {
    result.observations.push(TrackObservation {
        track_id,
        frame_index,
        region_id,
        centroid: record.centroid,
        pixel_area: record.pixel_area,
    });
}

#[derive(Clone, Copy, Debug)]
struct AssociationCandidate {
    previous_region: u32,
    current_region: u32,
    iou: f64,
    centroid_distance: f64,
    track_id: TrackId,
    policy: AssociationPolicy,
}

impl AssociationCandidate {
    fn compare(left: &Self, right: &Self) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        let primary = match left.policy {
            AssociationPolicy::MaximumOverlap => right.iou.total_cmp(&left.iou),
            AssociationPolicy::NearestCentroid => {
                left.centroid_distance.total_cmp(&right.centroid_distance)
            }
        };
        if primary != Ordering::Equal {
            return primary;
        }
        let secondary = match left.policy {
            AssociationPolicy::MaximumOverlap => {
                left.centroid_distance.total_cmp(&right.centroid_distance)
            }
            AssociationPolicy::NearestCentroid => right.iou.total_cmp(&left.iou),
        };
        if secondary != Ordering::Equal {
            return secondary;
        }
        (left.track_id, left.previous_region, left.current_region).cmp(&(
            right.track_id,
            right.previous_region,
            right.current_region,
        ))
    }
}

fn candidates(
    previous_labels: &LabelImage,
    current_labels: &LabelImage,
    previous: &BTreeMap<u32, &RegionRecord>,
    current: &BTreeMap<u32, &RegionRecord>,
    active: &BTreeMap<u32, TrackId>,
    config: TrackingConfig,
) -> Vec<AssociationCandidate> {
    let mut intersections = BTreeMap::<(u32, u32), u64>::new();
    for (&previous_label, &current_label) in
        previous_labels.labels().iter().zip(current_labels.labels())
    {
        if previous_label != 0 && current_label != 0 {
            *intersections
                .entry((previous_label, current_label))
                .or_default() += 1;
        }
    }
    let pairs: Vec<(u32, u32, u64)> = match config.policy {
        AssociationPolicy::MaximumOverlap => intersections
            .into_iter()
            .map(|((previous, current), overlap)| (previous, current, overlap))
            .collect(),
        AssociationPolicy::NearestCentroid => {
            let mut pairs = Vec::with_capacity(previous.len().saturating_mul(current.len()));
            for &previous_id in previous.keys() {
                for &current_id in current.keys() {
                    pairs.push((
                        previous_id,
                        current_id,
                        intersections
                            .get(&(previous_id, current_id))
                            .copied()
                            .unwrap_or(0),
                    ));
                }
            }
            pairs
        }
    };
    let mut candidates = pairs
        .into_iter()
        .filter_map(|(previous_region, current_region, overlap)| {
            let previous_record = previous.get(&previous_region)?;
            let current_record = current.get(&current_region)?;
            let track_id = *active.get(&previous_region)?;
            let union = previous_record.pixel_area + current_record.pixel_area - overlap;
            let iou = overlap as f64 / union as f64;
            let centroid_distance = centroid_distance(
                previous_record.centroid,
                current_record.centroid,
                config.spacing,
            );
            if matches!(config.policy, AssociationPolicy::MaximumOverlap)
                && iou < config.minimum_iou
            {
                return None;
            }
            if config
                .maximum_centroid_distance
                .is_some_and(|maximum| centroid_distance > maximum)
            {
                return None;
            }
            Some(AssociationCandidate {
                previous_region,
                current_region,
                iou,
                centroid_distance,
                track_id,
                policy: config.policy,
            })
        })
        .collect::<Vec<_>>();
    candidates.sort_by(AssociationCandidate::compare);
    candidates
}

fn centroid_distance(first: [f64; 2], second: [f64; 2], spacing: [f64; 2]) -> f64 {
    let dx = (first[0] - second[0]) * spacing[0];
    let dy = (first[1] - second[1]) * spacing[1];
    dx.mul_add(dx, dy * dy).sqrt()
}
