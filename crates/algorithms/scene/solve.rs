//! Two-view calibrated reconstruction from measured track endpoints.
//!
//! The first camera defines the world frame. The known baseline supplies
//! metric scale. Each candidate is tested against all pairs, including any
//! observation omitted from the fit.

type Vector = [f64; 3];
type Matrix = [Vector; 3];

/// A point observed in both frames, with the originating track identity.
#[derive(Clone, Copy, Debug)]
pub struct Pair {
    /// Stable track identifier, unique in the input.
    pub id: u64,
    /// First image position in pixels, with top-left center at (0.5, 0.5).
    pub first: [f64; 2],
    /// Second image position in the same raster convention.
    pub second: [f64; 2],
}

impl Pair {
    /// Return true if the same tracker or an identical position in either
    /// corresponding frame occurs twice. Positions use exact equality.
    /// A reference coordinate may equal another track's target coordinate.
    pub fn conflicts_with(self, other: Pair) -> bool {
        self.id == other.id || self.first == other.first || self.second == other.second
    }
}

/// Check the number of usable two-frame observations before fitting.
pub fn valid_solve_pair_count(count: usize) -> bool {
    (8..=12).contains(&count)
}

/// Recovered camera pose and sparse reconstruction.
#[derive(Clone, Debug)]
pub struct Solution {
    /// Second camera center in the first camera's world frame, in meters.
    pub position_m: [f64; 3],
    /// Second camera's local-to-world Euler angles, X then Y then Z in degrees.
    pub rotation_deg: [f64; 3],
    /// Finite points in front of both cameras, ordered by track ID.
    pub points: Vec<Point>,
    /// Eligible track IDs without a valid triangulation in the selected pose,
    /// in ascending order. These observations have no reliable world position.
    pub untriangulated_ids: Vec<u64>,
}

/// A triangulated track with its geometric assessment.
#[derive(Clone, Debug)]
pub struct Point {
    /// Original track ID.
    pub id: u64,
    /// Midpoint of the closest approach of the two rays in world meters.
    pub world_m: [f64; 3],
    /// Larger of the two Euclidean reprojection errors, in pixels.
    pub error_px: f64,
    /// Whether the error is within the requested threshold.
    pub inlier: bool,
}

fn dot<const N: usize>(a: [f64; N], b: [f64; N]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(super) fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(super) fn scale(v: Vector, k: f64) -> Vector {
    v.map(|x| x * k)
}

fn unit(v: Vector) -> Vector {
    scale(v, dot(v, v).sqrt().recip())
}

pub(super) fn multiply(m: Matrix, v: Vector) -> Vector {
    m.map(|row| dot(row, v))
}

pub(super) fn transpose(m: Matrix) -> Matrix {
    std::array::from_fn(|i| m.map(|row| row[i]))
}

pub(super) fn combine(a: Matrix, b: Matrix) -> Matrix {
    let columns = transpose(b);
    a.map(|row| columns.map(|column| dot(row, column)))
}

struct Singular<const N: usize> {
    values: [f64; N],
    right: [[f64; N]; N],
}

// Rotate pairs of columns directly. Forming AᵀA would square the condition
// number of the eight-point system and hide a small but observable baseline.
fn singular<const N: usize>(rows: &[[f64; N]]) -> Option<Singular<N>> {
    let mut columns: [[f64; 24]; N] = [[0.; 24]; N];
    for (i, row) in rows.iter().enumerate() {
        for j in 0..N {
            columns[j][i] = row[j];
        }
    }
    let mut right: [[f64; N]; N] =
        std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1. } else { 0. }));
    let energy: f64 = columns.iter().map(|&v| dot(v, v)).sum();
    for _ in 0..64 {
        let mut changed = false;
        for i in 0..N {
            for j in i + 1..N {
                let a = dot(columns[i], columns[i]);
                let b = dot(columns[j], columns[j]);
                let c = dot(columns[i], columns[j]);
                if c.abs() <= 1e-14 * (a * b).sqrt() + 1e-30 * energy {
                    continue;
                }
                let tau = (b - a) / (2. * c);
                let t = tau.signum() / (tau.abs() + tau.hypot(1.));
                let cos = 1. / t.hypot(1.);
                let sin = t * cos;
                rotate_columns(&mut columns, i, j, cos, sin);
                rotate_columns(&mut right, i, j, cos, sin);
                changed = true;
            }
        }
        if !changed {
            let values = columns.map(|v| dot(v, v).sqrt());
            let mut order: [usize; N] = std::array::from_fn(|i| i);
            order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
            return Some(Singular {
                values: order.map(|i| values[i]),
                right: order.map(|i| right[i]),
            });
        }
    }
    None
}

fn rotate_columns<const M: usize, const N: usize>(
    columns: &mut [[f64; M]; N],
    i: usize,
    j: usize,
    cos: f64,
    sin: f64,
) {
    let (left, right) = columns.split_at_mut(j);
    for (a, b) in left[i].iter_mut().zip(&mut right[0]) {
        (*a, *b) = (cos * *a - sin * *b, sin * *a + cos * *b);
    }
}

struct Rays {
    id: u64,
    first: Vector,
    second: Vector,
}

fn essential(rays: &[Rays], omit: Option<usize>) -> Option<Matrix> {
    let rows: Vec<[f64; 9]> = rays
        .iter()
        .enumerate()
        .filter(|(i, _)| Some(*i) != omit)
        .map(|(_, pair)| std::array::from_fn(|k| pair.second[k / 3] * pair.first[k % 3]))
        .collect();
    let svd = singular(&rows)?;
    // Eight independent constraints are needed. A plane or pure rotation
    // admits a family of fundamental matrices, even with perfect matches.
    if svd.values[7] <= 1e-7 * svd.values[0] {
        return None;
    }
    let e = svd.right[8];
    Some(std::array::from_fn(|i| {
        std::array::from_fn(|j| e[i * 3 + j])
    }))
}

#[derive(Clone, Copy)]
struct Pose {
    center: Vector,
    local_to_world: Matrix,
}

// The closest essential matrix has singular values (s, s, 0). The pose
// depends only on the first two axes. Completing both bases by cross product
// keeps the two rotations proper regardless of the signs chosen by the SVD.
fn poses(e: Matrix, baseline: f64) -> Option<[Pose; 4]> {
    let svd = singular(&e)?;
    if svd.values[1] <= 0.5 * svd.values[0] || svd.values[2] > 0.1 * svd.values[0] {
        return None;
    }
    let [v0, v1, _] = svd.right;
    let u0 = unit(multiply(e, v0));
    let u1 = unit(multiply(e, v1));
    let u2 = cross(u0, u1);
    let v2 = cross(v0, v1);
    let rotations = [
        combine(transpose([v0, v1, v2]), [u1, scale(u0, -1.), u2]),
        combine(transpose([v0, v1, v2]), [scale(u1, -1.), u0, u2]),
    ];
    Some(std::array::from_fn(|i| {
        let local_to_world = rotations[i / 2];
        let sign = if i % 2 == 0 { 1. } else { -1. };
        Pose {
            center: scale(multiply(local_to_world, u2), sign * baseline),
            local_to_world,
        }
    }))
}

pub(super) fn euler(m: Matrix) -> Vector {
    let horizontal = m[0][0].hypot(m[1][0]);
    let angles = if horizontal > 1e-10 {
        [
            m[2][1].atan2(m[2][2]),
            (-m[2][0]).atan2(horizontal),
            m[1][0].atan2(m[0][0]),
        ]
    } else {
        [0., (-m[2][0]).atan2(horizontal), (-m[0][1]).atan2(m[1][1])]
    };
    angles.map(f64::to_degrees)
}

fn normalized_residual(ray: Vector, camera_space: Vector) -> [f64; 2] {
    std::array::from_fn(|i| camera_space[i] / camera_space[2] - ray[i] / ray[2])
}

fn error(ray: Vector, camera_space: Vector, focal: f64) -> f64 {
    let [dx, dy] = normalized_residual(ray, camera_space);
    focal * dx.hypot(dy)
}

enum IntersectionFailure {
    LowParallax,
    BehindCamera,
    Numerical,
}

struct Intersection {
    world_m: Vector,
    residual: [[f64; 2]; 2],
    error_px: [f64; 2],
    local_is_finite: bool,
}

fn intersect_rays(
    pose: Pose,
    pair: &Rays,
    focal: f64,
) -> Result<Intersection, IntersectionFailure> {
    let a = pair.first;
    let b = multiply(pose.local_to_world, pair.second);
    let normal = cross(a, b);
    let sine_squared = dot(normal, normal);
    // A ray intersection with less than 0.1 degrees of separation has
    // poorly constrained depth. Reject both parallel and antiparallel rays.
    if sine_squared < 0.1_f64.to_radians().sin().powi(2) {
        return Err(IntersectionFailure::LowParallax);
    }
    let first_depth = dot(cross(pose.center, b), normal) / sine_squared;
    let second_depth = dot(cross(pose.center, a), normal) / sine_squared;
    if !first_depth.is_finite() || !second_depth.is_finite() {
        return Err(IntersectionFailure::Numerical);
    }
    if first_depth <= 0. || second_depth <= 0. {
        return Err(IntersectionFailure::BehindCamera);
    }
    let world_m =
        std::array::from_fn(|i| (a[i] * first_depth + pose.center[i] + b[i] * second_depth) * 0.5);
    if !world_m.iter().all(|value| value.is_finite()) {
        return Err(IntersectionFailure::Numerical);
    }
    let relative = std::array::from_fn(|i| world_m[i] - pose.center[i]);
    let current = multiply(transpose(pose.local_to_world), relative);
    let local_is_finite = current.iter().all(|value| value.is_finite());
    if world_m[2] >= 0. || current[2] >= 0. {
        return Err(if local_is_finite {
            IntersectionFailure::BehindCamera
        } else {
            IntersectionFailure::Numerical
        });
    }
    let residual = [
        normalized_residual(a, world_m),
        normalized_residual(pair.second, current),
    ];
    let error_px = residual.map(|[dx, dy]| focal * dx.hypot(dy));
    if !error_px[0].max(error_px[1]).is_finite() {
        return Err(IntersectionFailure::Numerical);
    }
    Ok(Intersection {
        world_m,
        residual,
        error_px,
        local_is_finite,
    })
}

fn triangulate(pose: Pose, pair: &Rays, focal: f64, threshold: f64) -> Option<Point> {
    let point = intersect_rays(pose, pair, focal).ok()?;
    let error_px = point.error_px[0].max(point.error_px[1]);
    Some(Point {
        id: pair.id,
        world_m: point.world_m,
        error_px,
        inlier: error_px <= threshold,
    })
}

/// Largest number of pairs in one fixed-pose assessment.
pub const MAX_POSE_ASSESSMENT_PAIRS: usize = 128;

/// Invalid input for a fixed-pose assessment. No partial rows are returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairAssessmentError {
    /// The number of supplied pairs is outside 1 through the assessment limit.
    PairCount,
    /// The raster, shared focal length or pixel threshold is invalid.
    Calibration,
    /// The second camera has invalid angles or an unsupported metric baseline.
    Pose,
    /// A measured endpoint is nonfinite or outside the raster.
    Pixel {
        /// ID of the invalid pair.
        id: u64,
    },
    /// The pair duplicates an ID or a position in either corresponding view.
    Conflict {
        /// First conflicting ID in canonical order.
        first: u64,
        /// Second conflicting ID in canonical order, possibly equal to the first.
        second: u64,
    },
}

impl std::fmt::Display for PairAssessmentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PairCount => write!(f, "Expected 1 to {MAX_POSE_ASSESSMENT_PAIRS} pairs"),
            Self::Calibration => {
                f.write_str("Invalid assessment raster, focal length or threshold")
            }
            Self::Pose => f.write_str(
                "Expected finite XYZ camera angles and a metric center with a normal component",
            ),
            Self::Pixel { id } => write!(f, "Pair {id} has an invalid measured pixel"),
            Self::Conflict { first, second } => write!(f, "Pairs {first} and {second} conflict"),
        }
    }
}

impl std::error::Error for PairAssessmentError {}

/// Residuals of a finite fixed-pose triangulation, in reference/target order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairResiduals {
    /// Midpoint of the closest approach of the two camera rays.
    pub world_m: [f64; 3],
    /// Measured minus projected coordinates in pixels, with +Y down.
    pub residual_px: [[f64; 2]; 2],
    /// Euclidean error in pixels at each endpoint, before taking their maximum.
    pub error_px: [f64; 2],
}

/// Outcome of evaluating one pair against a supplied camera pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PairAssessmentKind {
    /// Ray separation is below the solver's existing angular floor.
    LowParallax,
    /// A closest-ray distance or optical depth is nonpositive.
    BehindCamera,
    /// Rays, geometry or residuals cannot be represented in binary64.
    Numerical,
    /// A valid point exceeds the cutoff at one or both endpoints.
    ReprojectionRejected(PairResiduals),
    /// Both endpoint errors are at or below the cutoff.
    Accepted(PairResiduals),
}

/// One measured track and its classification against a fixed pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairAssessment {
    /// Original unique track ID.
    pub id: u64,
    /// Fixed-pose agreement and residuals, when triangulation is reliable.
    pub kind: PairAssessmentKind,
}

fn in_raster(pair: &Pair, extent: [u32; 2]) -> bool {
    [pair.first, pair.second]
        .iter()
        .all(|p| (0..2).all(|axis| (0.0..f64::from(extent[axis])).contains(&p[axis])))
}

fn measured_ray(pixel: [f64; 2], center: [f64; 2], focal_px: f64) -> Vector {
    unit([
        (pixel[0] - center[0]) / focal_px,
        (center[1] - pixel[1]) / focal_px,
        -1.,
    ])
}

/// Assess distinct measured pairs against a known two-view camera pose.
///
/// The reference camera is at the origin and looks down -Z. Supply the
/// second center in meters and local-to-world XYZ angles in degrees, as
/// returned by [solve]. Both images have a common centered square-pixel
/// calibration. The result includes every input ID in ascending order.
/// The point constructed for each pair uses both measured endpoints. This
/// assesses pose agreement and does not estimate or update the pose.
///
/// # Errors
///
/// Reject an invalid pair count or calibration, nonfinite center components,
/// angles outside ±360 degrees, and duplicate or invalid pixels. The center
/// must have at least one component with a normal binary64 magnitude. A zero
/// or all-subnormal center is too small for assessed metric triangulation.
/// For structurally valid input, unavailable geometry remains a classified row.
pub fn assess_two_view_pose(
    pairs: &[Pair],
    extent: [u32; 2],
    focal_px: f64,
    (position_m, rotation_deg): ([f64; 3], [f64; 3]),
    threshold_px: f64,
) -> Result<Vec<PairAssessment>, PairAssessmentError> {
    use PairAssessmentError as Error;
    use PairAssessmentKind as Kind;

    if !(1..=MAX_POSE_ASSESSMENT_PAIRS).contains(&pairs.len()) {
        return Err(Error::PairCount);
    }
    if !super::valid_extent(extent)
        || ![focal_px, threshold_px]
            .iter()
            .all(|x| x.is_finite() && *x > 0.)
    {
        return Err(Error::Calibration);
    }
    if !position_m.iter().all(|value| value.is_finite())
        || !position_m.iter().any(|value| value.is_normal())
        || !rotation_deg
            .iter()
            .all(|angle| (-360.0..=360.).contains(angle))
    {
        return Err(Error::Pose);
    }
    let mut ordered = pairs.to_vec();
    ordered.sort_by_key(|pair| pair.id);
    for (index, &pair) in ordered.iter().enumerate() {
        if !in_raster(&pair, extent) {
            return Err(Error::Pixel { id: pair.id });
        }
        if let Some(other) = ordered[..index].iter().find(|p| pair.conflicts_with(**p)) {
            return Err(Error::Conflict {
                first: other.id,
                second: pair.id,
            });
        }
    }

    let pose = Pose {
        center: position_m,
        // Inverse-transforming the world basis gives columns of world-to-local,
        // which are rows of the local-to-world rotation.
        local_to_world: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
            .map(|axis| super::geometry::located_local(axis, rotation_deg)),
    };
    let center = extent.map(|value| f64::from(value) * 0.5);
    Ok(ordered
        .into_iter()
        .map(|pair| {
            let rays = Rays {
                id: pair.id,
                first: measured_ray(pair.first, center, focal_px),
                second: measured_ray(pair.second, center, focal_px),
            };
            let usable = |ray: Vector| ray[2] < 0. && ray.iter().all(|value| value.is_finite());
            let kind = if !usable(rays.first) || !usable(rays.second) {
                Kind::Numerical
            } else {
                match intersect_rays(pose, &rays, focal_px) {
                    Err(IntersectionFailure::LowParallax) => Kind::LowParallax,
                    Err(IntersectionFailure::BehindCamera) => Kind::BehindCamera,
                    Err(IntersectionFailure::Numerical) => Kind::Numerical,
                    Ok(point) => {
                        let residual_px = point
                            .residual
                            .map(|[dx, dy]| [focal_px * dx, -focal_px * dy]);
                        let residuals = PairResiduals {
                            world_m: point.world_m,
                            residual_px,
                            error_px: point.error_px,
                        };
                        if !point.local_is_finite
                            || !point
                                .error_px
                                .iter()
                                .chain(residual_px.iter().flatten())
                                .all(|value| value.is_finite())
                        {
                            Kind::Numerical
                        } else if point.error_px[0].max(point.error_px[1]) > threshold_px {
                            Kind::ReprojectionRejected(residuals)
                        } else {
                            Kind::Accepted(residuals)
                        }
                    }
                }
            };
            PairAssessment { id: pair.id, kind }
        })
        .collect())
}

// A near-planar scene can have a full-rank eight-point system due to
// rounding or measurement noise. Test whether the accepted rays are also
// explained by one projectivity within the same image-space tolerance.
fn planar(rays: &[Rays], points: &[Point], focal: f64, threshold: f64) -> bool {
    let accepted: Vec<_> = rays
        .iter()
        .filter(|pair| points.iter().any(|p| p.inlier && p.id == pair.id))
        .collect();
    let mut rows = Vec::with_capacity(accepted.len() * 2);
    for pair in &accepted {
        for axis in 0..2 {
            let mut row = [0.; 9];
            let ratio = pair.second[axis] / pair.second[2];
            for i in 0..3 {
                row[axis * 3 + i] = pair.first[i];
                row[6 + i] = -ratio * pair.first[i];
            }
            rows.push(row);
        }
    }
    let Some(svd) = singular(&rows) else {
        return true;
    };
    let h = svd.right[8];
    let map = std::array::from_fn(|i| std::array::from_fn(|j| h[i * 3 + j]));
    accepted.iter().all(|pair| {
        let predicted = multiply(map, pair.first);
        error(pair.second, predicted, focal) <= threshold
    })
}

/// Estimate the second pose and a sparse point cloud from two calibrated views.
///
/// Accepts 8–12 unique tracks on a common 1–4096 px raster, with a centered
/// principal point, square pixels and positive focal length, baseline and
/// reprojection threshold. Measurements are in pixel coordinates from the
/// upper left edge. The first camera is at the origin, looking down -Z.
///
/// Returns an error for invalid calibration, degenerate geometry, a planar
/// explanation or fewer than eight supported points. With redundant tracks
/// the fit also considers leaving out one observation. Failed triangulations
/// are omitted. Triangulated outliers retain their IDs and residuals.
pub fn solve(
    pairs: &[Pair],
    extent: [u32; 2],
    focal_px: f64,
    baseline_m: f64,
    threshold_px: f64,
) -> Result<Solution, &'static str> {
    if !valid_solve_pair_count(pairs.len()) {
        return Err("Camera Solve requires 8 to 12 point pairs");
    }
    if !super::valid_extent(extent)
        || ![focal_px, baseline_m, threshold_px]
            .iter()
            .all(|v| v.is_finite() && *v > 0.)
    {
        return Err("Invalid extent, focal length, baseline or threshold");
    }
    let center = extent.map(|v| f64::from(v) * 0.5);
    let mut ordered = pairs.to_vec();
    ordered.sort_by_key(|p| p.id);
    let mut rays = Vec::with_capacity(pairs.len());
    for (index, pair) in ordered.iter().enumerate() {
        if !in_raster(pair, extent) {
            return Err("Camera observations must be inside the source raster");
        }
        if ordered[..index].iter().any(|p| pair.conflicts_with(*p)) {
            return Err("Camera Solve requires distinct track IDs and observations");
        }
        rays.push(Rays {
            id: pair.id,
            first: measured_ray(pair.first, center, focal_px),
            second: measured_ray(pair.second, center, focal_px),
        });
    }
    if rays
        .iter()
        .any(|p| !p.first.into_iter().chain(p.second).all(f64::is_finite))
    {
        return Err("Camera rays are outside the numerical range");
    }

    let mut best: Option<(usize, f64, Pose, Vec<Point>)> = None;
    let leave_one_out = (0..rays.len()).filter(|_| rays.len() > 8).map(Some);
    for omitted in std::iter::once(None).chain(leave_one_out) {
        let Some(candidates) = essential(&rays, omitted).and_then(|e| poses(e, baseline_m)) else {
            continue;
        };
        for pose in candidates {
            let points: Vec<_> = rays
                .iter()
                .filter_map(|pair| triangulate(pose, pair, focal_px, threshold_px))
                .collect();
            let inliers = points.iter().filter(|p| p.inlier);
            let count = inliers.clone().count();
            if count < 8 || count + 1 < rays.len() {
                continue;
            }
            let error: f64 = inliers.map(|p| p.error_px * p.error_px).sum();
            if best
                .as_ref()
                .is_none_or(|(n, loss, _, _)| count > *n || (count == *n && error < *loss))
            {
                best = Some((count, error, pose, points));
            }
        }
    }
    let Some((_, _, pose, points)) = best else {
        return Err("Insufficient parallax, non-planar support or reprojection agreement");
    };
    if planar(&rays, &points, focal_px, threshold_px) {
        return Err("A planar transform explains the measurements; use points at different depths");
    }
    let untriangulated_ids = rays
        .iter()
        .filter(|ray| !points.iter().any(|point| point.id == ray.id))
        .map(|ray| ray.id)
        .collect();
    Ok(Solution {
        untriangulated_ids,
        position_m: pose.center,
        rotation_deg: euler(pose.local_to_world),
        points,
    })
}

/// A landmark observed in a further calibrated frame.
#[derive(Clone, Copy, Debug)]
pub struct ViewPoint {
    /// Stable ID of the triangulated track.
    pub id: u64,
    /// Reconstructed point in the first camera's world coordinates, in meters.
    pub world_m: [f64; 3],
    /// Measured position from the top-left raster edge, in pixels.
    pub pixel: [f64; 2],
}

#[derive(Clone, Copy)]
struct Landmark {
    world: Vector,
    image: [f64; 2],
}

pub(super) fn difference(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] - b[i])
}

// Estimate a projective camera in centered, scaled world coordinates.
// Its calibration is known, so the left block must be proportional to a
// proper rotation. Resolve the homogeneous sign before projecting onto SO(3).
fn initial_pose(samples: &[Landmark]) -> Option<Pose> {
    let mut rows = Vec::with_capacity(samples.len() * 2);
    for sample in samples {
        let [x, y, z] = sample.world;
        let point = [x, y, z, 1.];
        for axis in 0..2 {
            let mut row = [0.; 12];
            row[axis * 4..axis * 4 + 4].copy_from_slice(&point);
            for i in 0..4 {
                row[8 + i] = sample.image[axis] * point[i];
            }
            rows.push(row);
        }
    }
    let dlt = singular(&rows)?;
    if dlt.values[10] <= 1e-7 * dlt.values[0] {
        return None;
    }
    let p = dlt.right[11];
    let block: Matrix = std::array::from_fn(|i| std::array::from_fn(|j| p[4 * i + j]));
    let det = dot(block[0], cross(block[1], block[2]));
    let svd = singular(&block)?;
    if svd.values[2] <= 0.25 * svd.values[0] {
        return None;
    }
    let sign = det.signum();
    let axes = svd.right.map(|v| scale(unit(multiply(block, v)), sign));
    let local_to_world = combine(transpose(svd.right), axes);
    let magnitude = svd.values.iter().sum::<f64>() / 3.;
    let translation = scale([p[3], p[7], p[11]], sign / magnitude);
    Some(Pose {
        local_to_world,
        center: scale(multiply(local_to_world, translation), -1.),
    })
}

fn local_point(pose: Pose, sample: Landmark) -> Vector {
    multiply(
        transpose(pose.local_to_world),
        difference(sample.world, pose.center),
    )
}

pub(super) fn normalized_projection(local: Vector) -> [f64; 2] {
    [-local[0] / local[2], -local[1] / local[2]]
}

fn image_residual(sample: Landmark, local: Vector) -> [f64; 2] {
    let projected = normalized_projection(local);
    std::array::from_fn(|axis| sample.image[axis] - projected[axis])
}

fn reprojection_loss(pose: Pose, samples: &[Landmark]) -> Option<f64> {
    let mut loss = 0.;
    for &sample in samples {
        let local = local_point(pose, sample);
        if local[2] >= -1e-10 {
            return None;
        }
        let residual = image_residual(sample, local);
        loss += dot(residual, residual);
    }
    loss.is_finite().then_some(loss)
}

// Solve the linearized image error in camera coordinates. For an infinitesimal
// motion the local point changes by translation + rotation × local.
fn correction(pose: Pose, samples: &[Landmark]) -> Option<[f64; 6]> {
    let mut rows = Vec::with_capacity(samples.len() * 2);
    let mut target = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        let local = local_point(pose, sample);
        let residual = image_residual(sample, local);
        let depth = -local[2];
        for axis in 0..2 {
            let mut gradient = [0.; 3];
            gradient[axis] = 1. / depth;
            gradient[2] = local[axis] / (depth * depth);
            let rotation = cross(local, gradient);
            rows.push([
                gradient[0],
                gradient[1],
                gradient[2],
                rotation[0],
                rotation[1],
                rotation[2],
            ]);
            target.push(residual[axis]);
        }
    }
    let svd = singular(&rows)?;
    if svd.values[5] <= 1e-7 * svd.values[0] {
        return None;
    }
    let mut step = [0.; 6];
    for (axis, value) in svd.right.into_iter().zip(svd.values) {
        let projection = rows
            .iter()
            .zip(&target)
            .map(|(&row, &delta)| dot(row, axis) * delta)
            .sum::<f64>()
            / (value * value);
        for i in 0..6 {
            step[i] += axis[i] * projection;
        }
    }
    step.iter().all(|v| v.is_finite()).then_some(step)
}

fn update(pose: Pose, step: [f64; 6], factor: f64) -> Pose {
    let omega = scale([step[3], step[4], step[5]], factor);
    let angle = dot(omega, omega).sqrt();
    let local_to_world = if angle <= 1e-15 {
        pose.local_to_world
    } else {
        let (sin, cos) = angle.sin_cos();
        let axis = scale(omega, angle.recip());
        // Invert the incremental camera-space rotation when updating the
        // world basis, preserving orthonormality even after many refinements.
        pose.local_to_world.map(|v| {
            let side = cross(axis, v);
            let projection = dot(axis, v);
            std::array::from_fn(|i| cos * v[i] - sin * side[i] + (1. - cos) * projection * axis[i])
        })
    };
    let offset = scale([step[0], step[1], step[2]], factor);
    Pose {
        center: difference(pose.center, multiply(local_to_world, offset)),
        local_to_world,
    }
}

fn refine(samples: &[Landmark]) -> Option<Pose> {
    let mut pose = initial_pose(samples)?;
    let mut loss = reprojection_loss(pose, samples)?;
    for _ in 0..12 {
        let step = correction(pose, samples)?;
        if dot(step, step) < 1e-26 {
            break;
        }
        let Some((next, next_loss)) = (0..8).find_map(|k| {
            let candidate = update(pose, step, 0.5_f64.powi(k));
            let candidate_loss = reprojection_loss(candidate, samples)?;
            (candidate_loss < loss).then_some((candidate, candidate_loss))
        }) else {
            break;
        };
        pose = next;
        loss = next_loss;
    }
    Some(pose)
}

fn position_score(pose: Pose, samples: &[Landmark], threshold: f64) -> Option<(usize, f64)> {
    let mut count = 0;
    let mut loss = 0.;
    for &sample in samples {
        let local = local_point(pose, sample);
        if local[2] < -1e-10 {
            let residual = image_residual(sample, local);
            let squared = dot(residual, residual);
            if squared <= threshold * threshold {
                count += 1;
                loss += squared;
            }
        }
    }
    (count >= 6 && count + 1 >= samples.len()).then_some((count, loss))
}

/// Locate a further camera using 6–12 noncoplanar landmarks and their pixels.
///
/// Uses the centered square-pixel calibration of [solve]. Returns the camera
/// center in meters and local-to-world XYZ angles in degrees. At least six
/// points must project in front of the camera within `threshold_px`; with
/// seven or more landmarks at most one inconsistent observation is excluded.
/// Rejects duplicate or invalid observations and rank-deficient poses.
pub fn locate(
    points: &[ViewPoint],
    extent: [u32; 2],
    focal_px: f64,
    threshold_px: f64,
) -> Result<([f64; 3], [f64; 3]), &'static str> {
    if !(6..=12).contains(&points.len()) {
        return Err("Camera location requires 6 to 12 landmarks");
    }
    if !super::valid_extent(extent)
        || ![focal_px, threshold_px]
            .iter()
            .all(|x| x.is_finite() && *x > 0.)
    {
        return Err("Invalid camera calibration or threshold");
    }
    let mut ordered = points.to_vec();
    ordered.sort_by_key(|p| p.id);
    for (i, point) in ordered.iter().enumerate() {
        if !point.world_m.iter().all(|v| v.is_finite())
            || (0..2).any(|axis| !(0.0..f64::from(extent[axis])).contains(&point.pixel[axis]))
            || ordered[..i]
                .iter()
                .any(|p| p.id == point.id || p.world_m == point.world_m || p.pixel == point.pixel)
        {
            return Err("Expected distinct finite landmarks and in-raster pixels");
        }
    }
    let n = ordered.len() as f64;
    let mean = std::array::from_fn(|i| ordered.iter().map(|p| p.world_m[i] / n).sum::<f64>());
    let centered: Vec<_> = ordered
        .iter()
        .map(|p| difference(p.world_m, mean))
        .collect();
    let radius = (centered.iter().map(|&v| dot(v, v)).sum::<f64>() / n).sqrt();
    if !radius.is_finite() || radius <= 0. {
        return Err("Invalid landmark scale");
    }
    let center = extent.map(|n| f64::from(n) * 0.5);
    let samples: Vec<_> = ordered
        .iter()
        .zip(centered)
        .map(|(point, world)| Landmark {
            world: scale(world, radius.recip()),
            image: [
                (point.pixel[0] - center[0]) / focal_px,
                (center[1] - point.pixel[1]) / focal_px,
            ],
        })
        .collect();
    let threshold = threshold_px / focal_px;
    if !threshold.is_finite()
        || threshold <= 0.
        || samples
            .iter()
            .any(|p| !p.image.iter().chain(&p.world).all(|x| x.is_finite()))
    {
        return Err("Camera observations are outside the numerical range");
    }
    let mut best: Option<(usize, f64, Pose)> = None;
    let leave_one_out = (0..samples.len()).filter(|_| samples.len() > 6).map(Some);
    for omitted in std::iter::once(None).chain(leave_one_out) {
        let subset: Vec<_> = samples
            .iter()
            .enumerate()
            .filter_map(|(i, &sample)| (Some(i) != omitted).then_some(sample))
            .collect();
        let Some(pose) = refine(&subset) else {
            continue;
        };
        let Some((count, loss)) = position_score(pose, &samples, threshold) else {
            continue;
        };
        if best.is_none_or(|(n, error, _)| count > n || (count == n && loss < error)) {
            best = Some((count, loss, pose));
        }
    }
    let Some((_, _, pose)) = best else {
        return Err("Insufficient noncoplanar landmarks or reprojection agreement");
    };
    let world = std::array::from_fn(|i| mean[i] + radius * pose.center[i]);
    if !world.iter().all(|v| v.is_finite()) {
        return Err("Camera center is outside the numerical range");
    }
    Ok((world, euler(pose.local_to_world)))
}
