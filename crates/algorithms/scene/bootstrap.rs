//! Bounded subset selection with distinct fitting, ranking and confirmation evidence.

use super::{
    Pair, PairAssessment, PairAssessmentError, PairAssessmentKind, Solution, assess_two_view_pose,
    geometry::located_local, solve, valid_extent,
};
use std::{cmp::Ordering, fmt};

mod pool;
pub use pool::{
    CAMERA_BOOTSTRAP_POOL_PAIRS, CameraBootstrapPartition, CameraPoolError,
    partition_camera_bootstrap,
};

/// Maximum combined number of unique fit, ranking and confirmation pairs.
pub const MAX_CAMERA_BOOTSTRAP_PAIRS: usize = 128;
/// Maximum distinct subsets passed to the legacy solver in one request.
pub const MAX_CAMERA_BOOTSTRAP_ATTEMPTS: usize = 16;
const MIN_ROLE_PAIRS: usize = 8;
const MIN_CELLS: u32 = 3;
const NEAR_RANK_LOSS: f64 = 1e-6;

/// Shared centered square-pixel calibration and the metric baseline magnitude.
#[derive(Clone, Copy, Debug)]
pub struct CameraBootstrapSettings {
    /// Width and height shared by the two measured rasters.
    pub extent: [u32; 2],
    /// Shared positive focal length in pixels.
    pub focal_px: f64,
    /// Positive normal magnitude of the baseline in meters.
    pub baseline_m: f64,
    /// Positive finite maximum Euclidean endpoint error in pixels.
    pub threshold_px: f64,
}

/// Disjoint roles of the caller's predeclared measured correspondence data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CameraBootstrapRole {
    /// Sole source of proposed fit subsets.
    Fit,
    /// Common external observations used to rank the candidate poses.
    Ranking,
    /// Frozen, terminal observations checked only against the selected pose.
    Confirmation,
}

/// The common-group evidence of one fixed pose.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraBootstrapEvidence {
    /// Complete assessments in ascending ID order, including every failure.
    pub rows: Vec<PairAssessment>,
    /// Number of endpoint pairs that passed the pixel cutoff.
    pub accepted: usize,
    /// Occupied cells of accepted rows in the reference and target 4×3 grids.
    pub accepted_cells: [u32; 2],
    /// Mean truncated squared error normalized by the supplied cutoff.
    /// Unavailable and rejected rows each contribute one.
    pub normalized_loss: f64,
}

impl CameraBootstrapEvidence {
    fn passes(&self) -> bool {
        4 * self.accepted >= 3 * self.rows.len()
            && self.accepted_cells.iter().all(|&cells| cells >= MIN_CELLS)
    }

    fn rank_key(&self) -> (usize, u32, u32) {
        let [a, b] = self.accepted_cells;
        (self.accepted, a.min(b), a + b)
    }
}

/// One bounded candidate passed both independent measured groups.
#[derive(Debug)]
pub struct CameraBootstrap {
    /// Canonically ordered IDs supplied to the existing small-subset solver.
    pub fit_ids: Vec<u64>,
    /// Estimated pose and reconstruction of the chosen fit subset only.
    pub solution: Solution,
    /// Common ranking group assessed against the final public Euler pose.
    pub ranking: CameraBootstrapEvidence,
    /// Terminal confirmation group assessed once against that same pose.
    pub confirmation: CameraBootstrapEvidence,
    /// Count of distinct attempted fit subsets, including solver failures.
    pub attempted_subsets: usize,
}

/// Bootstrap failures distinguish structural admission from bounded search and confirmation.
#[derive(Debug)]
pub enum CameraBootstrapError {
    /// Combined input size exceeds the public cap or is not representable.
    PairCount,
    /// The raster, focal length, metric baseline or cutoff is invalid.
    Calibration,
    /// One role has fewer than eight observations.
    InsufficientRole {
        /// Missing evidence role.
        role: CameraBootstrapRole,
        /// Number of supplied observations.
        supplied: usize,
    },
    /// A measurement is nonfinite or outside its source raster.
    Pixel {
        /// Evidence role of the invalid pair.
        role: CameraBootstrapRole,
        /// ID of the invalid pair.
        id: u64,
    },
    /// IDs or exact observations conflict across the combined role set.
    Conflict {
        /// First conflicting ID in canonical order.
        first: u64,
        /// Second conflicting ID in canonical order.
        second: u64,
    },
    /// No fitted pose in the bounded set passed common ranking evidence.
    NoCandidate {
        /// Number of subsets actually passed to the solver.
        attempted_subsets: usize,
    },
    /// Comparable ranking support yielded materially distinct poses.
    Ambiguous {
        /// Canonically ordered fit IDs for the leading pose.
        leading: Vec<u64>,
        /// Canonically ordered fit IDs for the competing pose.
        alternate: Vec<u64>,
        /// Number of subsets actually passed to the solver.
        attempted_subsets: usize,
    },
    /// The leading ranked pose failed the terminal confirmation.
    ConfirmationFailed {
        /// Canonically ordered fit IDs of the rejected leading pose.
        fit_ids: Vec<u64>,
        /// Its ranking evidence.
        ranking: Box<CameraBootstrapEvidence>,
        /// Its failed terminal evidence, including rejected and missing geometry.
        confirmation: Box<CameraBootstrapEvidence>,
        /// Number of subsets actually passed to the solver before confirmation.
        attempted_subsets: usize,
    },
    /// An assessed candidate could not be evaluated under the declared input contract.
    Assessment(PairAssessmentError),
    /// The caller cancelled before the operation returned.
    Cancelled,
}

impl fmt::Display for CameraBootstrapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PairCount => write!(
                f,
                "Use up to {MAX_CAMERA_BOOTSTRAP_PAIRS} combined camera pairs"
            ),
            Self::Calibration => f.write_str("Invalid bootstrap camera calibration"),
            Self::InsufficientRole { role, supplied } => write!(
                f,
                "{role:?} needs at least {MIN_ROLE_PAIRS} pairs, found {supplied}"
            ),
            Self::Pixel { role, id } => {
                write!(f, "{role:?} pair {id} is outside the measured raster")
            }
            Self::Conflict { first, second } => {
                write!(f, "Bootstrap pairs {first} and {second} conflict")
            }
            Self::NoCandidate { attempted_subsets } => write!(
                f,
                "No camera passed ranking in {attempted_subsets} bounded fit attempts"
            ),
            Self::Ambiguous { .. } => f.write_str("Ranking supports competing camera poses"),
            Self::ConfirmationFailed { confirmation, .. } => write!(
                f,
                "Selected camera failed confirmation with {} of {} accepted pairs",
                confirmation.accepted,
                confirmation.rows.len()
            ),
            Self::Assessment(error) => error.fmt(f),
            Self::Cancelled => f.write_str("Camera bootstrap cancelled"),
        }
    }
}

impl std::error::Error for CameraBootstrapError {}

#[derive(Clone, Copy)]
struct Sample {
    pair: Pair,
    normal: [[f64; 2]; 2],
    cell_bits: [u16; 2],
}

impl Sample {
    fn new(pair: Pair, extent: [u32; 2]) -> Self {
        let [width, height] = extent.map(f64::from);
        let pixels = [pair.first, pair.second];
        let normal = pixels.map(|[x, y]| [x / width, y / height]);
        let cell_bits = pixels.map(|[x, y]| {
            let column = ((x * 4. / width) as u32).min(3);
            let row = ((y * 3. / height) as u32).min(2);
            1 << (row * 4 + column)
        });
        Self {
            pair,
            normal,
            cell_bits,
        }
    }
}

fn valid_settings(settings: CameraBootstrapSettings) -> bool {
    valid_extent(settings.extent)
        && settings.baseline_m.is_normal()
        && settings.baseline_m > 0.
        && [settings.focal_px, settings.threshold_px]
            .iter()
            .all(|v| v.is_finite() && *v > 0.)
}

fn pixels_in_bounds(pair: Pair, extent: [u32; 2]) -> bool {
    [pair.first, pair.second].iter().all(|point| {
        point
            .iter()
            .zip(extent)
            .all(|(value, side)| (0.0..f64::from(side)).contains(value))
    })
}

fn validate_roles(
    roles: [(CameraBootstrapRole, &[Pair]); 3],
    settings: CameraBootstrapSettings,
) -> Result<(), CameraBootstrapError> {
    use CameraBootstrapError as Error;
    let total = roles
        .iter()
        .try_fold(0_usize, |count, (_, pairs)| count.checked_add(pairs.len()));
    if total.is_none_or(|count| count > MAX_CAMERA_BOOTSTRAP_PAIRS) {
        return Err(Error::PairCount);
    }
    if !valid_settings(settings) {
        return Err(Error::Calibration);
    }
    let mut ordered = Vec::new();
    for (role, pairs) in roles {
        if pairs.len() < MIN_ROLE_PAIRS {
            return Err(Error::InsufficientRole {
                role,
                supplied: pairs.len(),
            });
        }
        ordered.extend(pairs.iter().copied().map(|pair| (role, pair)));
    }
    ordered.sort_by_key(|&(role, pair)| (pair.id, role));
    for (index, &(role, pair)) in ordered.iter().enumerate() {
        if !pixels_in_bounds(pair, settings.extent) {
            return Err(Error::Pixel { role, id: pair.id });
        }
        if let Some((_, other)) = ordered[..index]
            .iter()
            .find(|(_, other)| pair.conflicts_with(*other))
        {
            return Err(Error::Conflict {
                first: other.id,
                second: pair.id,
            });
        }
    }
    Ok(())
}

fn canonical(pairs: &[Pair], extent: [u32; 2]) -> Vec<Sample> {
    let mut samples = pairs
        .iter()
        .copied()
        .map(|pair| Sample::new(pair, extent))
        .collect::<Vec<_>>();
    samples.sort_by_key(|sample| sample.pair.id);
    samples
}

fn next_spread(
    samples: &[Sample],
    picked: &[usize],
    covered: [u16; 2],
    available: impl Fn(usize) -> bool,
) -> usize {
    let key = |index: usize| {
        let sample = samples[index];
        let cells = [0, 1].map(|i| (covered[i] | sample.cell_bits[i]).count_ones());
        let separation = picked.iter().fold(f64::INFINITY, |closest, &other| {
            sample
                .normal
                .iter()
                .zip(samples[other].normal)
                .fold(closest, |d, (a, b)| {
                    let dx = a[0] - b[0];
                    let dy = a[1] - b[1];
                    d.min(dx * dx + dy * dy)
                })
        });
        (cells[0].min(cells[1]), cells[0] + cells[1], separation)
    };
    (0..samples.len())
        .filter(|&index| available(index))
        .max_by(|&a, &b| {
            let (a_min, a_total, a_sep) = key(a);
            let (b_min, b_total, b_sep) = key(b);
            (a_min, a_total)
                .cmp(&(b_min, b_total))
                .then_with(|| a_sep.total_cmp(&b_sep))
                .then_with(|| b.cmp(&a))
        })
        .expect("selection count bounded by the available samples")
}

fn add_coverage(covered: &mut [u16; 2], sample: Sample) {
    for (cell, bit) in covered.iter_mut().zip(sample.cell_bits) {
        *cell |= bit;
    }
}

fn spread(samples: &[Sample], seed: Option<usize>, count: usize) -> Vec<usize> {
    let mut picked: Vec<usize> = seed.into_iter().collect();
    let mut covered = seed.map_or([0; 2], |index| samples[index].cell_bits);
    while picked.len() < count {
        let next = next_spread(samples, &picked, covered, |index| !picked.contains(&index));
        picked.push(next);
        add_coverage(&mut covered, samples[next]);
    }
    picked
}

fn evaluate(
    samples: &[Sample],
    settings: CameraBootstrapSettings,
    solution: &Solution,
) -> Result<CameraBootstrapEvidence, PairAssessmentError> {
    let pairs = samples.iter().map(|sample| sample.pair).collect::<Vec<_>>();
    let rows = assess_two_view_pose(
        &pairs,
        settings.extent,
        settings.focal_px,
        (solution.position_m, solution.rotation_deg),
        settings.threshold_px,
    )?;
    let mut accepted = 0;
    let mut cells = [0_u16; 2];
    let mut loss = 0.;
    for (sample, row) in samples.iter().zip(&rows) {
        if let PairAssessmentKind::Accepted(result) = row.kind {
            accepted += 1;
            for (cell, bit) in cells.iter_mut().zip(sample.cell_bits) {
                *cell |= bit;
            }
            let normalized = result.error_px[0].max(result.error_px[1]) / settings.threshold_px;
            loss += normalized * normalized;
        } else {
            loss += 1.;
        }
    }
    Ok(CameraBootstrapEvidence {
        normalized_loss: loss / rows.len() as f64,
        rows,
        accepted,
        accepted_cells: cells.map(u16::count_ones),
    })
}

struct Ranked {
    fit_ids: Vec<u64>,
    solution: Solution,
    evidence: CameraBootstrapEvidence,
}

fn compare(a: &Ranked, b: &Ranked) -> Ordering {
    b.evidence
        .rank_key()
        .cmp(&a.evidence.rank_key())
        .then_with(|| {
            a.evidence
                .normalized_loss
                .total_cmp(&b.evidence.normalized_loss)
        })
        .then_with(|| a.fit_ids.cmp(&b.fit_ids))
}

fn materially_distinct(a: &Solution, b: &Solution) -> bool {
    let unit = |v: [f64; 3]| {
        let scale = v.iter().fold(0_f64, |m, x| m.max(x.abs()));
        let v = v.map(|x| x / scale);
        let norm = v[0].hypot(v[1]).hypot(v[2]);
        v.map(|x| x / norm)
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a.into_iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let direction_cos = dot(unit(a.position_m), unit(b.position_m));
    let trace: f64 = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        .into_iter()
        .map(|axis| {
            dot(
                located_local(axis, a.rotation_deg),
                located_local(axis, b.rotation_deg),
            )
        })
        .sum();
    direction_cos < 1_f64.to_radians().cos() || (trace - 1.) * 0.5 < 0.5_f64.to_radians().cos()
}

fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), CameraBootstrapError> {
    if cancelled() {
        Err(CameraBootstrapError::Cancelled)
    } else {
        Ok(())
    }
}

// This function cannot read the confirmation observations.
fn choose(
    fit: &[Sample],
    ranking: &[Sample],
    settings: CameraBootstrapSettings,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(Ranked, usize), CameraBootstrapError> {
    use CameraBootstrapError as Error;
    let seeds = spread(fit, None, MAX_CAMERA_BOOTSTRAP_ATTEMPTS / 2);
    let larger = fit.len().min(12);
    let mut seen = Vec::new();
    let mut viable = Vec::new();
    for seed in seeds {
        let subset = spread(fit, Some(seed), larger);
        for count in [8, larger] {
            poll(cancelled)?;
            let mut sample = subset[..count]
                .iter()
                .map(|&index| fit[index].pair)
                .collect::<Vec<_>>();
            sample.sort_by_key(|pair| pair.id);
            let fit_ids = sample.iter().map(|pair| pair.id).collect::<Vec<_>>();
            if seen.contains(&fit_ids) {
                continue;
            }
            seen.push(fit_ids.clone());
            let Ok(solution) = solve(
                &sample,
                settings.extent,
                settings.focal_px,
                settings.baseline_m,
                settings.threshold_px,
            ) else {
                continue;
            };
            poll(cancelled)?;
            let evidence = match evaluate(ranking, settings, &solution) {
                Ok(evidence) => evidence,
                Err(PairAssessmentError::Pose) => continue,
                Err(error) => return Err(Error::Assessment(error)),
            };
            if evidence.passes() {
                viable.push(Ranked {
                    fit_ids,
                    solution,
                    evidence,
                });
            }
        }
    }
    poll(cancelled)?;
    let attempted_subsets = seen.len();
    viable.sort_by(compare);
    let mut ranked = viable.into_iter();
    let winner = ranked
        .next()
        .ok_or(Error::NoCandidate { attempted_subsets })?;
    for alternate in ranked {
        if alternate.evidence.rank_key() == winner.evidence.rank_key()
            && alternate.evidence.normalized_loss - winner.evidence.normalized_loss
                <= NEAR_RANK_LOSS
            && materially_distinct(&winner.solution, &alternate.solution)
        {
            return Err(Error::Ambiguous {
                leading: winner.fit_ids,
                alternate: alternate.fit_ids,
                attempted_subsets,
            });
        }
    }
    Ok((winner, attempted_subsets))
}

/// Select a camera bootstrap from three explicitly disjoint measured groups.
///
/// Try at most 16 deterministic spatially spread subsets of 8–12 fit pairs
/// with the existing solver and its planar veto. Rank on the same fixed
/// ranking group by support, weaker-view cell coverage, total cell coverage
/// and normalized truncated error. Assess confirmation once after selection.
/// It never changes the schedule, winner, ranking evidence or fallback.
/// Each non-fit group requires at least 75% support and three occupied
/// 4×3 cells in each image. Candidates tied on support and coverage within
/// 1e-6 mean normalized loss are ambiguous if their signed baseline
/// directions differ by over 1° or their orientations differ by over 0.5°.
///
/// The operation receives only measured pixels and calibration. A pair
/// triangulates using both observations, so agreement tests the fixed pose
/// and does not provide independent prediction of either measured endpoint.
///
/// # Errors
///
/// Reject invalid, conflicting or insufficient groups, cancellation,
/// lack of a supported candidate within the cap, competing poses or failed
/// terminal confirmation. Failure within the cap does not prove no pose exists.
pub fn select_camera_bootstrap(
    fit: &[Pair],
    ranking: &[Pair],
    confirmation: &[Pair],
    settings: CameraBootstrapSettings,
    mut cancelled: impl FnMut() -> bool,
) -> Result<CameraBootstrap, CameraBootstrapError> {
    use CameraBootstrapError as Error;
    use CameraBootstrapRole as Role;
    validate_roles(
        [
            (Role::Fit, fit),
            (Role::Ranking, ranking),
            (Role::Confirmation, confirmation),
        ],
        settings,
    )?;
    poll(&mut cancelled)?;
    let fit = canonical(fit, settings.extent);
    let ranking = canonical(ranking, settings.extent);
    let (winner, attempted_subsets) = choose(&fit, &ranking, settings, &mut cancelled)?;
    poll(&mut cancelled)?;
    let confirmation = evaluate(
        &canonical(confirmation, settings.extent),
        settings,
        &winner.solution,
    )
    .map_err(Error::Assessment)?;
    poll(&mut cancelled)?;
    if !confirmation.passes() {
        return Err(Error::ConfirmationFailed {
            fit_ids: winner.fit_ids,
            ranking: Box::new(winner.evidence),
            confirmation: Box::new(confirmation),
            attempted_subsets,
        });
    }
    Ok(CameraBootstrap {
        fit_ids: winner.fit_ids,
        solution: winner.solution,
        ranking: winner.evidence,
        confirmation,
        attempted_subsets,
    })
}
