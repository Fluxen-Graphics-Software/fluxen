use super::projective::{FrameOrder, MAX_INDEX, Matrix, compose_with_inverse, frame};
use super::{MotionError, ProjectiveWarp};

/// One eligible correspondence in top-left pixel-center coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarCenters {
    /// Unique identity within this fit.
    pub id: u64,
    /// Reference point, with the first pixel center at (0.5, 0.5).
    pub reference_px: [f64; 2],
    /// Current point in the same convention.
    pub current_px: [f64; 2],
}

impl PlanarCenters {
    fn indices(self) -> PlanarPair {
        PlanarPair {
            id: self.id,
            reference: self.reference_px.map(|v| v - 0.5),
            current: self.current_px.map(|v| v - 0.5),
        }
    }
}

/// Failure to admit a center-coordinate fit for a small tracking cohort.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CenterFitError {
    /// The number of eligible pairs is outside 5 through 12.
    Count(usize),
    /// The geometric estimator rejected the supplied observations.
    Fit(PlanarFitError),
    /// The unique model has too few votes for playback or diagnostics.
    Support {
        /// Number of observations passing both error thresholds.
        inliers: usize,
        /// Number of supplied pairs.
        eligible: usize,
    },
}

impl std::fmt::Display for CenterFitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Count(n) => write!(f, "Expected 5 to 12 eligible pairs, got {n}"),
            Self::Fit(error) => std::fmt::Display::fmt(error, f),
            Self::Support { inliers, eligible } => write!(
                f,
                "Need five supporters and a strict majority, got {inliers} of {eligible}"
            ),
        }
    }
}

impl std::error::Error for CenterFitError {}

impl PlanarFit {
    /// Fit 5 to 12 eligible center pairs with a five-vote strict majority.
    ///
    /// Convert to integer-center indices in f64, then use [Self::estimate].
    /// Coordinates may lie outside the raster. The caller selects eligible
    /// measurements before fitting. A warp still requires a separate extent check.
    /// Returns [CenterFitError] for an invalid count, failed fit or weak support.
    pub fn estimate_centers(
        pairs: &[PlanarCenters],
        threshold_px: f64,
    ) -> Result<Self, CenterFitError> {
        let eligible = pairs.len();
        if !(5..=12).contains(&eligible) {
            return Err(CenterFitError::Count(eligible));
        }
        let indices: Vec<_> = pairs.iter().copied().map(PlanarCenters::indices).collect();
        let fit = Self::estimate(&indices, threshold_px).map_err(CenterFitError::Fit)?;
        let inliers = fit.inlier_count();
        if inliers < 5 || inliers * 2 <= eligible {
            return Err(CenterFitError::Support { inliers, eligible });
        }
        Ok(fit)
    }
}

/// A correspondence between pixel centers in two images. IDs need only be unique within a fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarPair {
    /// Stable observation identity, independent of input order.
    pub id: u64,
    /// Reference position in pixels with the first center at (0, 0).
    pub reference: [f64; 2],
    /// Matching current position in the same coordinate convention.
    pub current: [f64; 2],
}

/// Transfer errors of one observation under the selected f64 model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarResidual {
    /// ID supplied by the caller.
    pub id: u64,
    /// Euclidean distance in current pixels, or positive infinity at an undefined projection.
    pub forward_px: f64,
    /// Euclidean distance in reference pixels, or positive infinity at an undefined projection.
    pub inverse_px: f64,
    /// Both distances are at or below the requested threshold.
    pub inlier: bool,
}

/// Selects the output-to-input sampling direction of a fitted motion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanarDirection {
    /// Sample the current image on the reference grid for stabilization.
    ReferenceToCurrent,
    /// Sample the reference image on the current grid for a corner pin.
    CurrentToReference,
}

/// Failures detected before a unique planar support can be returned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanarFitError {
    /// Fewer than four pairs were supplied.
    InsufficientPairs,
    /// More than 32 pairs would exceed the exhaustive search budget.
    TooManyPairs,
    /// The same ID occurs more than once.
    DuplicateId,
    /// A coordinate is nonfinite, exceeds 2²⁴ in magnitude, or a full pair is repeated.
    InvalidPoint,
    /// The pixel threshold must be positive and finite.
    InvalidThreshold,
    /// No well-conditioned four-point hypothesis retained all four defining votes.
    Degenerate,
    /// Distinct sets of IDs tied for the largest support.
    Ambiguous,
}

impl std::fmt::Display for PlanarFitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InsufficientPairs => "a planar fit requires at least four pairs",
            Self::TooManyPairs => "a planar fit accepts at most 32 pairs",
            Self::DuplicateId => "planar observation IDs must be unique",
            Self::InvalidPoint => "invalid planar coordinate or repeated correspondence",
            Self::InvalidThreshold => "the planar pixel threshold must be positive and finite",
            Self::Degenerate => "no usable planar frame",
            Self::Ambiguous => "distinct planar supports have the same maximum size",
        })
    }
}

impl std::error::Error for PlanarFitError {}

/// A deterministic four-point model and its support among all submitted observations.
#[derive(Clone, Debug)]
pub struct PlanarFit {
    model: Model,
    defining: [PlanarPair; 4],
    residuals: Vec<PlanarResidual>,
}

impl PlanarFit {
    /// Estimates motion from 4 to 32 eligible pairs in arbitrary order.
    ///
    /// Each well-conditioned four-pair subset defines a hypothesis. A pair supports it
    /// when both Euclidean transfer errors are at most `threshold_px`. The largest
    /// supporting ID set wins. Within one set, minimize the worst inlier error in either
    /// direction, then prefer the lexicographically first defining IDs. There is no refit.
    /// Callers decide whether the resulting support is sufficient for playback.
    ///
    /// The search evaluates at most 35,960 hypotheses and 1,150,720 pair scores.
    /// Coordinates may be negative and must have magnitude at most 2²⁴.
    /// Observations may share one endpoint. Repeated complete pairs cannot vote twice.
    ///
    /// # Errors
    ///
    /// Returns [`PlanarFitError`] on invalid input, no usable frame or a tie between
    /// different maximal ID sets. Raster validation is deferred to [`Self::warp`].
    pub fn estimate(pairs: &[PlanarPair], threshold_px: f64) -> Result<Self, PlanarFitError> {
        let n = pairs.len();
        if n < 4 {
            return Err(PlanarFitError::InsufficientPairs);
        }
        if n > u32::BITS as usize {
            return Err(PlanarFitError::TooManyPairs);
        }
        if !threshold_px.is_finite() || threshold_px <= 0.0 {
            return Err(PlanarFitError::InvalidThreshold);
        }
        let mut sorted = pairs.to_vec();
        sorted.sort_unstable_by_key(|p| p.id);
        if sorted.windows(2).any(|w| w[0].id == w[1].id) {
            return Err(PlanarFitError::DuplicateId);
        }
        for (i, p) in sorted.iter().enumerate() {
            if p.reference
                .iter()
                .chain(&p.current)
                .any(|x| !x.is_finite() || x.abs() > f64::from(MAX_INDEX))
                || sorted[..i]
                    .iter()
                    .any(|q| q.reference == p.reference && q.current == p.current)
            {
                return Err(PlanarFitError::InvalidPoint);
            }
        }

        let mut best: Option<Candidate> = None;
        let mut ambiguous = false;
        // Lexicographic enumeration resolves exact score ties within a single support.
        for a in 0..n - 3 {
            for b in a + 1..n - 2 {
                for c in b + 1..n - 1 {
                    for d in c + 1..n {
                        let Some(candidate) = Candidate::score(&sorted, [a, b, c, d], threshold_px)
                        else {
                            continue;
                        };
                        match &best {
                            Some(previous) if candidate.count() < previous.count() => continue,
                            Some(previous) if candidate.count() == previous.count() => {
                                ambiguous |= candidate.mask != previous.mask;
                                if candidate.worst >= previous.worst {
                                    continue;
                                }
                            }
                            _ => ambiguous = false,
                        }
                        best = Some(candidate);
                    }
                }
            }
        }
        let best = best.ok_or(PlanarFitError::Degenerate)?;
        if ambiguous {
            return Err(PlanarFitError::Ambiguous);
        }
        Ok(Self {
            model: best.model,
            defining: best.defining,
            residuals: sorted
                .into_iter()
                .map(|p| best.model.residual(p, threshold_px))
                .collect(),
        })
    }

    /// Returns all votes and distances in ascending observation ID order.
    pub fn residuals(&self) -> &[PlanarResidual] {
        &self.residuals
    }

    /// Counts observations passing both directional error tests.
    pub fn inlier_count(&self) -> usize {
        self.residuals.iter().filter(|r| r.inlier).count()
    }

    /// Builds a checked sampling warp for the requested direction and output `[width, height]`.
    ///
    /// Check both directions separately for reversible playback. The returned warp
    /// must be used at the checked extent. No graph work is submitted.
    ///
    /// # Errors
    ///
    /// Returns [`MotionError::InvalidTransform`] if the requested map cannot be sampled
    /// safely after narrowing to f32, using the same raster and precision checks as
    /// [`ProjectiveWarp::from_quads`].
    pub fn warp(
        &self,
        direction: PlanarDirection,
        output_extent: [u32; 2],
    ) -> Result<ProjectiveWarp, MotionError> {
        let reference = self.defining.map(|p| p.reference);
        let current = self.defining.map(|p| p.current);
        let (matrix, output, input) = match direction {
            PlanarDirection::ReferenceToCurrent => (self.model.forward, reference, current),
            PlanarDirection::CurrentToReference => (self.model.inverse, current, reference),
        };
        ProjectiveWarp::checked_projection(matrix, output, input, output_extent)
    }
}

struct Candidate {
    model: Model,
    defining: [PlanarPair; 4],
    mask: u32,
    worst: f64,
}

impl Candidate {
    fn count(&self) -> u32 {
        self.mask.count_ones()
    }

    fn score(pairs: &[PlanarPair], indices: [usize; 4], threshold: f64) -> Option<Self> {
        let defining = indices.map(|i| pairs[i]);
        let reference = frame(defining.map(|p| p.reference), FrameOrder::Unordered).ok()?;
        let current = frame(defining.map(|p| p.current), FrameOrder::Unordered).ok()?;
        let model = Model {
            forward: compose_with_inverse(current, reference),
            inverse: compose_with_inverse(reference, current),
        };
        let mut mask = 0_u32;
        let mut worst = 0.0_f64;
        for (i, &pair) in pairs.iter().enumerate() {
            let r = model.residual(pair, threshold);
            if r.inlier {
                mask |= 1 << i;
                worst = worst.max(r.forward_px).max(r.inverse_px);
            }
        }
        indices
            .iter()
            .all(|&i| mask & (1 << i) != 0)
            .then_some(Self {
                model,
                defining,
                mask,
                worst,
            })
    }
}

#[derive(Clone, Copy, Debug)]
struct Model {
    forward: Matrix,
    inverse: Matrix,
}

impl Model {
    fn residual(&self, pair: PlanarPair, threshold: f64) -> PlanarResidual {
        let forward_px = distance(&self.forward, pair.reference, pair.current);
        let inverse_px = distance(&self.inverse, pair.current, pair.reference);
        PlanarResidual {
            id: pair.id,
            forward_px,
            inverse_px,
            inlier: forward_px <= threshold && inverse_px <= threshold,
        }
    }
}

fn distance(matrix: &Matrix, [x, y]: [f64; 2], [u, v]: [f64; 2]) -> f64 {
    let [a, b, z] = matrix.map(|[i, j, k]| i * x + j * y + k);
    if z == 0.0 || !z.is_finite() {
        return f64::INFINITY;
    }
    let error = (a / z - u).hypot(b / z - v);
    if error.is_finite() {
        error
    } else {
        f64::INFINITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_euclidean_distances_must_meet_the_inclusive_limit() {
        let identity = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let score = |current| {
            let pair = PlanarPair {
                id: 0,
                reference: [0.; 2],
                current,
            };
            Model {
                forward: identity,
                inverse: identity,
            }
            .residual(pair, 0.25)
        };
        assert!(score([0.25, 0.]).inlier);
        assert!(!score([0.1875, 0.1875]).inlier);
        assert!(!score([0., 0.25_f64.next_up()]).inlier);
    }

    #[test]
    fn inverse_error_distinguishes_equal_forward_misses() {
        let model = Model {
            forward: [[530., 0., -864.], [40., 480., -2400.], [1., 0., 432.]],
            inverse: [[2160., 0., 4320.], [-205., 2394., 12890.], [-5., 0., 2650.]],
        };
        for (x, u, expected) in [(24., 26.25, true), (72., 74.25, false)] {
            let r = model.residual(
                PlanarPair {
                    id: 7,
                    reference: [x, 41.],
                    current: [u, 40.],
                },
                0.25,
            );
            assert_eq!(r.forward_px, 0.25);
            assert_eq!(r.inverse_px <= 0.25, expected);
            assert_eq!(r.inlier, expected);
        }
        let pole = model.residual(
            PlanarPair {
                id: 8,
                reference: [-432., 0.],
                current: [0., 0.],
            },
            f64::MAX,
        );
        assert_eq!(pole.forward_px, f64::INFINITY);
        assert!(!pole.inlier);
    }
}
