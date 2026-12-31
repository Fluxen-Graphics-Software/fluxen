//! Partition measured camera observations before bounded pose selection.

use super::{
    CameraBootstrapSettings, MAX_CAMERA_BOOTSTRAP_PAIRS, MIN_ROLE_PAIRS, Pair, Sample,
    add_coverage, fmt, next_spread, pixels_in_bounds, valid_settings,
};

const MIN_POOL_PAIRS: usize = 3 * MIN_ROLE_PAIRS;
const MAX_POOL_PAIRS: usize = 384;

/// Inclusive count of measured pairs accepted for camera bootstrap partitioning.
pub const CAMERA_BOOTSTRAP_POOL_PAIRS: std::ops::RangeInclusive<usize> =
    MIN_POOL_PAIRS..=MAX_POOL_PAIRS;

/// A deterministic proposal for the three measured groups of a camera bootstrap.
///
/// Each group preserves the supplied pixel words and is sorted by increasing
/// tracker ID. Every supplied identity appears exactly once across the groups
/// and the omitted IDs.
#[derive(Clone, Debug)]
pub struct CameraBootstrapPartition {
    /// Pairs available for fitting only.
    pub fit: Vec<Pair>,
    /// Independent pairs available for ranking only.
    pub ranking: Vec<Pair>,
    /// Frozen terminal evidence for the selected candidate.
    pub confirmation: Vec<Pair>,
    /// Ascending IDs excluded by the combined bootstrap limit.
    pub omitted_ids: Vec<u64>,
}

/// Failure to partition a complete pool of measured camera observations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraPoolError {
    /// The supplied pool is outside the inclusive 24–384 range.
    PairCount {
        /// Number of supplied pairs.
        supplied: usize,
    },
    /// The extent, focal length, baseline or cutoff is invalid.
    Calibration,
    /// An endpoint is nonfinite or outside the measured raster.
    Pixel {
        /// ID of the offending pair.
        id: u64,
    },
    /// An ID or an endpoint in one corresponding frame occurs twice.
    Conflict {
        /// Lower conflicting ID, or the repeated ID.
        first: u64,
        /// Higher conflicting ID, or the repeated ID.
        second: u64,
    },
    /// Cancellation was observed before returning a partition.
    Cancelled,
}

impl fmt::Display for CameraPoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PairCount { supplied } => write!(
                f,
                "Expected {MIN_POOL_PAIRS} through {MAX_POOL_PAIRS} camera pairs, found {supplied}"
            ),
            Self::Calibration => f.write_str("Invalid bootstrap camera calibration"),
            Self::Pixel { id } => write!(f, "Camera pair {id} is outside the measured raster"),
            Self::Conflict { first, second } => {
                write!(f, "Camera pairs {first} and {second} conflict")
            }
            Self::Cancelled => f.write_str("Camera pool partition cancelled"),
        }
    }
}

impl std::error::Error for CameraPoolError {}

/// Propose a bounded camera bootstrap partition from 24 through 384 measured pairs.
///
/// The full pool must have unique IDs, including at most one zero ID, and
/// distinct positions in each corresponding frame. Validate every pair before
/// selection, including those that will be omitted. The three groups receive
/// one pair each in rotation, starting with fit, until the input or the
/// combined bootstrap limit is exhausted.
///
/// Each role favors its own weaker-view coverage, total coverage across both
/// 4×3 grids and minimum squared separation in normalized raster units, in
/// that order. The lowest ID wins exact ties. Coverage is a preference.
/// The result does not guarantee a viable pose or independent observations.
/// Pass the three frozen groups to [super::select_camera_bootstrap] for fitting,
/// ranking and confirmation. This function estimates no pose.
///
/// # Errors
///
/// Reject invalid size, calibration, nonfinite or out-of-bounds coordinates,
/// repeated IDs or repeated endpoints in the same frame. Stop on cancellation
/// without returning a partial partition.
pub fn partition_camera_bootstrap(
    pairs: &[Pair],
    settings: CameraBootstrapSettings,
    mut cancelled: impl FnMut() -> bool,
) -> Result<CameraBootstrapPartition, CameraPoolError> {
    use CameraPoolError as Error;
    let mut poll = || {
        if cancelled() {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    };
    poll()?;
    if !CAMERA_BOOTSTRAP_POOL_PAIRS.contains(&pairs.len()) {
        return Err(Error::PairCount {
            supplied: pairs.len(),
        });
    }
    if !valid_settings(settings) {
        return Err(Error::Calibration);
    }

    let mut ordered = pairs.to_vec();
    ordered.sort_by_key(|pair| pair.id);
    for &pair in &ordered {
        poll()?;
        if !pixels_in_bounds(pair, settings.extent) {
            return Err(Error::Pixel { id: pair.id });
        }
    }
    for (index, &pair) in ordered.iter().enumerate() {
        poll()?;
        if let Some(other) = ordered[..index]
            .iter()
            .find(|&&other| pair.conflicts_with(other))
        {
            return Err(Error::Conflict {
                first: other.id,
                second: pair.id,
            });
        }
    }

    let samples: Vec<_> = ordered
        .iter()
        .map(|&pair| Sample::new(pair, settings.extent))
        .collect();
    let mut used = vec![false; samples.len()];
    let mut groups: [Vec<usize>; 3] = Default::default();
    let mut covered = [[0; 2]; 3];
    for step in 0..samples.len().min(MAX_CAMERA_BOOTSTRAP_PAIRS) {
        poll()?;
        let role = step % groups.len();
        let index = next_spread(&samples, &groups[role], covered[role], |index| !used[index]);
        used[index] = true;
        groups[role].push(index);
        add_coverage(&mut covered[role], samples[index]);
    }
    let [fit, ranking, confirmation] = groups.map(|mut group| {
        group.sort_unstable();
        group.into_iter().map(|index| ordered[index]).collect()
    });
    let omitted_ids = ordered
        .iter()
        .zip(used)
        .filter_map(|(pair, selected)| (!selected).then_some(pair.id))
        .collect();
    poll()?;
    Ok(CameraBootstrapPartition {
        fit,
        ranking,
        confirmation,
        omitted_ids,
    })
}
