//! Shared scatter and reciprocal sparse tracking for one bounded shot.
use super::{
    Error, Frame, Observation, PointRequest, RegionError, Request, SetBatch, Settings, luminance,
    region::{
        SCATTER_SCORE_WORK, bounded_support, dense_max_unique_checks, expanded_match_work,
        expanded_max_unique_checks, propose_dense_on_plane, propose_expanded_on_plane,
        propose_on_plane, selection_support, support_capacity, valid_proposal_count, valid_region,
    },
    set::{analyze_from_reference, read_frame, solver_error},
};
use crate::tracking::{Outcome, Plane, track};
use std::ops::RangeInclusive;

/// Maximum anchors accepted by the explicitly budgeted automatic path.
pub const MAX_EXPANDED_AUTO_TRACK_POINTS: usize = 32;

/// Maximum anchors accepted by the opt-in dense automatic tracking profile.
pub const MAX_DENSE_AUTO_TRACK_POINTS: usize = 384;

/// Minimum separation between reference centers in a dense detection pass.
///
/// The separation applies along at least one raster axis. It never shortens
/// the displacement search, reduces the required border or waives a match
/// or reciprocal check. Use the same policy when validating a stored set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AutoTrackSpacing {
    /// Separate centers by the largest of both template dimensions and
    /// the search diameter (twice the pixel radius plus one).
    #[default]
    SearchWindow,
    /// Separate centers by the larger template dimension. Search windows
    /// may overlap. Dense anchors need not be statistically independent.
    Template,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Density {
    Legacy,
    Expanded,
    Dense(AutoTrackSpacing),
}

impl Density {
    fn count_limit(self) -> usize {
        match self {
            Self::Legacy => 12,
            Self::Expanded => MAX_EXPANDED_AUTO_TRACK_POINTS,
            Self::Dense(_) => MAX_DENSE_AUTO_TRACK_POINTS,
        }
    }
}

/// Upper limits for one explicitly budgeted automatic tracking request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoTrackBudget {
    /// Maximum complete frame/anchor rows, including lost or uncertain samples.
    pub max_observations: u64,
    /// Maximum patch sample visits in scatter and forward/reverse matching.
    ///
    /// This work unit is not elapsed time. It excludes frame decode, conversion
    /// to luminance, and memory transfer. Fractional samples may read four taps.
    pub max_patch_work: u64,
}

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
    /// Inclusive anchor count. The legacy entry accepts 5 through 12,
    /// the expanded entry up to [MAX_EXPANDED_AUTO_TRACK_POINTS] and the
    /// dense entry up to [MAX_DENSE_AUTO_TRACK_POINTS].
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

/// A failed explicitly budgeted automatic tracking request.
#[derive(Debug, PartialEq)]
pub enum ExpandedAutoTrackError {
    /// The requested minimum is larger than the number of possible self-matches.
    InfeasibleAnchorCount {
        /// Minimum requested anchors.
        minimum: usize,
        /// Largest number of unique candidate checks permitted by the selector.
        maximum_checks: usize,
    },
    /// The requested maximum exceeds either supplied upper limit.
    BudgetExceeded {
        /// Complete frame/anchor rows at the requested maximum.
        observations: u64,
        /// Maximum patch sample visits charged before the first frame load.
        patch_work: u64,
        /// Limits supplied for this expanded analysis.
        budget: AutoTrackBudget,
    },
    /// An existing automatic tracking failure.
    Tracking(AutoTrackError),
}

impl std::fmt::Display for ExpandedAutoTrackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InfeasibleAnchorCount {
                minimum,
                maximum_checks,
            } => write!(
                f,
                "Automatic tracking needs {minimum} anchors but permits at most {maximum_checks} candidate checks",
            ),
            Self::BudgetExceeded {
                observations,
                patch_work,
                budget,
            } => write!(
                f,
                "Automatic tracking requires up to {observations} observations and {patch_work} patch samples (budget: {} observations and {} patch samples)",
                budget.max_observations, budget.max_patch_work,
            ),
            Self::Tracking(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for ExpandedAutoTrackError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tracking(error) => Some(error),
            _ => None,
        }
    }
}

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
    load: impl FnMut(i32) -> Result<Frame<F>, String>,
    cancelled: impl FnMut() -> bool,
) -> Result<AutoTrackBatch<F>, AutoTrackError> {
    let base = validate_request(&request, Density::Legacy)?;
    run(request, base, Density::Legacy, load, cancelled)
}

/// Scatter and track up to [MAX_EXPANDED_AUTO_TRACK_POINTS] anchors.
///
/// Validate the maximum requested anchors and frame count before invoking
/// the loader. The admission charges one observation per frame/anchor,
/// up to 32 million patch samples for the texture scan, the capped
/// uniqueness search, and two matches per non-anchor frame/anchor.
/// The expanded grid has 36 cells with at most eight candidates each.
/// Low budgets reject conservatively even if the shot has fewer valid
/// features. The legacy [analyze_auto_tracks] entry keeps its original
/// 12-point limit and selection behavior.
///
/// # Errors
///
/// Reject invalid settings, an impossible minimum anchor count and a
/// request above its budget before loading. Frame, cancellation and other
/// feature failures follow [analyze_auto_tracks].
pub fn analyze_auto_tracks_with_budget<F>(
    request: AutoTrackRequest,
    budget: AutoTrackBudget,
    load: impl FnMut(i32) -> Result<Frame<F>, String>,
    cancelled: impl FnMut() -> bool,
) -> Result<AutoTrackBatch<F>, ExpandedAutoTrackError> {
    analyze_budgeted(request, budget, Density::Expanded, load, cancelled)
}

/// Scatter and track up to [MAX_DENSE_AUTO_TRACK_POINTS] anchors on a large source.
///
/// This opt-in profile uses a 24×16 candidate grid with up to eight retained
/// centers per cell. It shares support, spacing, reciprocal checks and frame
/// traversal with [analyze_auto_tracks_with_budget]. A valid request maximum
/// is an upper limit; the result only succeeds with at least the specified
/// minimum. The caller provides the observation and patch-work budget before
/// any frame is loaded. It owns source identity, publication and memory policy.
///
/// # Errors
///
/// Reject invalid requests, an impossible minimum under the selector work cap,
/// or insufficient budgets before loading. If the actual anchor raster cannot
/// fit the minimum with the required separation, fail without analyzing any
/// other frame. Other frame, feature and cancellation errors follow
/// [analyze_auto_tracks_with_budget].
pub fn analyze_dense_auto_tracks_with_budget<F>(
    request: AutoTrackRequest,
    budget: AutoTrackBudget,
    load: impl FnMut(i32) -> Result<Frame<F>, String>,
    cancelled: impl FnMut() -> bool,
) -> Result<AutoTrackBatch<F>, ExpandedAutoTrackError> {
    analyze_dense_auto_tracks_with_spacing(
        request,
        budget,
        AutoTrackSpacing::SearchWindow,
        load,
        cancelled,
    )
}

/// Run the dense tracker using an explicit reference-center separation.
///
/// This uses the same full search support, shared frame traversal, row budget
/// and work admission as [analyze_dense_auto_tracks_with_budget]. Only the
/// geometric packing check and selection of distinct anchors change. Pass
/// the same policy to [super::valid_dense_auto_centers_with_spacing] when
/// reviewing results before publication.
///
/// # Errors
///
/// The same errors as [analyze_dense_auto_tracks_with_budget] apply. A
/// minimum that cannot fit the decoded support fails after the anchor load,
/// before reading another frame. Cancellation publishes no partial tracks.
pub fn analyze_dense_auto_tracks_with_spacing<F>(
    request: AutoTrackRequest,
    budget: AutoTrackBudget,
    spacing: AutoTrackSpacing,
    load: impl FnMut(i32) -> Result<Frame<F>, String>,
    cancelled: impl FnMut() -> bool,
) -> Result<AutoTrackBatch<F>, ExpandedAutoTrackError> {
    analyze_budgeted(request, budget, Density::Dense(spacing), load, cancelled)
}

fn analyze_budgeted<F>(
    request: AutoTrackRequest,
    budget: AutoTrackBudget,
    density: Density,
    load: impl FnMut(i32) -> Result<Frame<F>, String>,
    cancelled: impl FnMut() -> bool,
) -> Result<AutoTrackBatch<F>, ExpandedAutoTrackError> {
    let base = validate_request(&request, density).map_err(ExpandedAutoTrackError::Tracking)?;
    if request
        .bounds
        .is_some_and(|bounds| !valid_region([4096; 2], bounds))
    {
        return Err(ExpandedAutoTrackError::Tracking(
            RegionError::InvalidRegion.into(),
        ));
    }
    let minimum = *request.count.start();
    let maximum_checks = if matches!(density, Density::Dense(_)) {
        dense_max_unique_checks(request.settings)
    } else {
        expanded_max_unique_checks(request.settings)
    };
    if minimum > maximum_checks {
        return Err(ExpandedAutoTrackError::InfeasibleAnchorCount {
            minimum,
            maximum_checks,
        });
    }
    let frames = (request.end - request.start + 1) as u64;
    let anchors = *request.count.end() as u64;
    let observations = frames * anchors;
    let per_match = u64::from(expanded_match_work(request.settings));
    let patch_work = u64::from(SCATTER_SCORE_WORK)
        + (maximum_checks as u64 + 2 * (frames - 1) * anchors) * per_match;
    if observations > budget.max_observations || patch_work > budget.max_patch_work {
        return Err(ExpandedAutoTrackError::BudgetExceeded {
            observations,
            patch_work,
            budget,
        });
    }
    run(request, base, density, load, cancelled).map_err(ExpandedAutoTrackError::Tracking)
}

fn validate_request(
    request: &AutoTrackRequest,
    density: Density,
) -> Result<Request, AutoTrackError> {
    let base = Request {
        start: request.start,
        end: request.end,
        anchor: request.anchor,
        center_px: [0.; 2],
        settings: request.settings,
    };
    base.validate()?;
    let valid_count = if density == Density::Legacy {
        valid_proposal_count(&request.count)
    } else {
        !request.count.is_empty()
            && *request.count.start() >= 5
            && *request.count.end() <= density.count_limit()
    };
    if !valid_count
        || !(0.0..=request.settings.radius_px as f32).contains(&request.reciprocal_max_error_px)
    {
        return Err(Error::InvalidRequest.into());
    }
    Ok(base)
}

fn run<F>(
    request: AutoTrackRequest,
    base: Request,
    density: Density,
    mut load: impl FnMut(i32) -> Result<Frame<F>, String>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<AutoTrackBatch<F>, AutoTrackError> {
    let Frame {
        width,
        height,
        rgba,
        fingerprint,
    } = read_frame(request.anchor, &mut load, &mut cancelled)?;
    let extent = [width, height];
    let bounds = request.bounds.unwrap_or([0, 0, width, height]);
    let support = if density != Density::Legacy {
        if !valid_region(extent, bounds) {
            return Err(RegionError::InvalidRegion.into());
        }
        bounded_support(extent, bounds, request.settings, &mut cancelled)?
    } else {
        selection_support(
            extent,
            bounds,
            &request.count,
            request.settings,
            &mut cancelled,
        )?
    };
    if let Density::Dense(spacing) = density
        && *request.count.start() > support_capacity(support, request.settings, spacing)
    {
        return Err(RegionError::InsufficientFeatures.into());
    }
    let samples = luminance(&rgba, &mut cancelled)?;
    let reference = Plane {
        width,
        height,
        samples: &samples,
    };
    let centers = match density {
        Density::Legacy => propose_on_plane(
            &rgba,
            reference,
            support,
            request.count,
            request.settings,
            &mut cancelled,
        ),
        Density::Expanded => propose_expanded_on_plane(
            &rgba,
            reference,
            support,
            request.count,
            request.settings,
            &mut cancelled,
        ),
        Density::Dense(spacing) => propose_dense_on_plane(
            &rgba,
            reference,
            support,
            request.count,
            request.settings,
            spacing,
            &mut cancelled,
        ),
    }?;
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
