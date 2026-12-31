//! Shared scatter and reciprocal sparse tracking for one bounded shot.
use super::{
    Error, Frame, Observation, PointRequest, RegionError, Request, SetBatch, Settings, luminance,
    region::{propose_on_plane, selection_support, valid_proposal_count},
    set::{analyze_from_reference, read_frame, solver_error},
};
use crate::tracking::{Outcome, Plane, track};
use std::ops::RangeInclusive;

/// Parameters for one automatic scatter-and-track operation.
#[derive(Clone, Debug)]
pub struct AutoTrackRequest {
    /// First absolute frame, inclusive.
    pub start: i32,
    /// Last absolute frame, inclusive. At most 4096 frames are allowed.
    pub end: i32,
    /// Frame from which to scatter and extract the fixed reference patches.
    pub anchor: i32,
    /// Optional half-open source bounds `[left, top, right, bottom]`.
    pub bounds: Option<[u32; 4]>,
    /// Minimum and maximum anchor count, both inclusive and within 5 through 12.
    pub count: RangeInclusive<usize>,
    /// Sparse template, search radius and minimum confidence for both searches.
    pub settings: Settings,
    /// Maximum Euclidean return error in pixels, between zero and the search radius.
    pub reciprocal_max_error_px: f32,
}

/// A forward candidate that did not pass reciprocal search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReciprocalRejection {
    /// Absolute frame containing the rejected forward candidate.
    pub frame: i32,
    /// Nonzero anchor ID in the returned track batch.
    pub id: u64,
    /// Reverse center when the reverse matcher found a unique peak.
    pub reverse_center_px: Option<[f32; 2]>,
}

/// A complete automatic tracking result before any editor publication.
#[derive(Debug)]
pub struct AutoTrackBatch<F> {
    /// Row-ordered reference centers. Their one-based indices are track IDs.
    pub centers: Vec<[f32; 2]>,
    /// Ordered frame evidence, including all accepted, uncertain and lost points.
    pub tracks: SetBatch<F>,
    /// Failed reciprocal checks ordered by absolute frame and track ID.
    pub reciprocal_rejections: Vec<ReciprocalRejection>,
}

/// Failure to complete an automatic tracking operation.
#[derive(Debug, PartialEq)]
pub enum AutoTrackError {
    /// Frame loading, analysis inputs, matching or cancellation failed.
    Analysis(Error),
    /// Proposal geometry or feature support failed before matching.
    Proposal(RegionError),
}

impl std::fmt::Display for AutoTrackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Analysis(Error::Cancelled) => f.write_str("Automatic tracking cancelled"),
            Self::Analysis(Error::Load { frame, message }) => write!(f, "Frame {frame}: {message}"),
            Self::Analysis(Error::InvalidFrame(frame)) => {
                write!(f, "Frame {frame} has an invalid raster")
            }
            Self::Analysis(Error::InvalidRequest) => {
                f.write_str("Invalid automatic tracking settings")
            }
            Self::Analysis(error) => write!(f, "Automatic tracking failed: {error:?}"),
            Self::Proposal(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for AutoTrackError {}

impl From<Error> for AutoTrackError {
    fn from(error: Error) -> Self {
        Self::Analysis(error)
    }
}

impl From<RegionError> for AutoTrackError {
    fn from(error: RegionError) -> Self {
        match error {
            RegionError::Cancelled => Self::Analysis(Error::Cancelled),
            _ => Self::Proposal(error),
        }
    }
}

/// Scatter at the anchor and return a complete reciprocal sparse track batch.
///
/// Load straight sRGB RGBA8 frames, once each. The anchor is loaded first,
/// followed by the forward and backward intervals. A forward match is
/// accepted only if searching back from its new patch finds a unique center
/// within the configured distance of the original anchor. A rejected
/// match retains its forward candidate as uncertain and cannot steer the
/// next prediction. Each direction starts with the original anchor.
///
/// The caller pins media and project identity and owns atomic publication.
/// # Errors
/// Invalid settings, invalid frames, failed matching, insufficient features
/// and cancellation return an error without a partial batch.
pub fn analyze_auto_tracks<F>(
    request: AutoTrackRequest,
    mut load: impl FnMut(i32) -> Result<Frame<F>, String>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<AutoTrackBatch<F>, AutoTrackError> {
    let base = Request {
        start: request.start,
        end: request.end,
        anchor: request.anchor,
        center_px: [0.; 2],
        settings: request.settings,
    };
    base.validate()?;
    if !valid_proposal_count(&request.count)
        || !(0.0..=request.settings.radius_px as f32).contains(&request.reciprocal_max_error_px)
    {
        return Err(Error::InvalidRequest.into());
    }
    let Frame {
        width,
        height,
        rgba,
        fingerprint,
    } = read_frame(request.anchor, &mut load, &mut cancelled)?;
    let support = selection_support(
        [width, height],
        request.bounds.unwrap_or([0, 0, width, height]),
        &request.count,
        request.settings,
        &mut cancelled,
    )?;
    let samples = luminance(&rgba, &mut cancelled)?;
    let reference = Plane {
        width,
        height,
        samples: &samples,
    };
    let centers = propose_on_plane(
        &rgba,
        reference,
        support,
        request.count,
        request.settings,
        &mut cancelled,
    )?;
    drop(rgba);
    let points = centers
        .iter()
        .enumerate()
        .map(|(index, &center_px)| PointRequest {
            id: index as u64 + 1,
            request: Request { center_px, ..base },
        })
        .collect::<Vec<_>>();
    let tolerance = f64::from(request.reciprocal_max_error_px);
    let mut reciprocal = ReciprocalCheck {
        tolerance_squared: tolerance * tolerance,
        rejections: Vec::new(),
    };
    let tracks = analyze_from_reference(
        &points,
        reference,
        fingerprint,
        load,
        &mut cancelled,
        Some(&mut reciprocal),
    )?;
    let mut reciprocal_rejections = reciprocal.rejections;
    reciprocal_rejections.sort_unstable_by_key(|rejection| (rejection.frame, rejection.id));
    super::check_cancel(&mut cancelled)?;
    Ok(AutoTrackBatch {
        centers,
        tracks,
        reciprocal_rejections,
    })
}

pub(super) struct ReciprocalCheck {
    tolerance_squared: f64,
    rejections: Vec<ReciprocalRejection>,
}

impl ReciprocalCheck {
    pub(super) fn verify(
        &mut self,
        reference: Plane<'_>,
        current: Plane<'_>,
        frame: i32,
        point: PointRequest,
        forward: Observation,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Observation, Error> {
        let Observation::Found {
            center_px,
            confidence,
        } = forward
        else {
            return Ok(forward);
        };
        let origin = point.request.center_px;
        let outcome = track(
            current,
            reference,
            center_px,
            origin,
            point.request.settings,
            cancelled,
        )
        .map_err(|reason| solver_error(frame, reason))?;
        let reverse_center_px = match outcome {
            Outcome::Found { center_px, .. } => Some(center_px),
            _ => None,
        };
        if reverse_center_px.is_some_and(|center| {
            let [dx, dy] =
                std::array::from_fn(|axis| f64::from(center[axis]) - f64::from(origin[axis]));
            dx * dx + dy * dy <= self.tolerance_squared
        }) {
            return Ok(forward);
        }
        self.rejections.push(ReciprocalRejection {
            frame,
            id: point.id,
            reverse_center_px,
        });
        Ok(Observation::Uncertain {
            candidate_px: center_px,
            confidence,
        })
    }
}
