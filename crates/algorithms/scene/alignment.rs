//! Measured floor alignment for a sparse camera reconstruction.
use super::{
    Camera, Solution,
    geometry::located_local,
    solve::{combine, cross, difference, euler, multiply, scale, transpose},
    valid_camera,
};

type Vector = [f64; 3];
type Matrix = [Vector; 3];

/// A failed alignment, observation check or coordinate conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlignmentError {
    /// A selected identity was repeated in the request or the solution.
    Duplicate,
    /// No triangulated point exists for this ID.
    Missing(u64),
    /// The selected observation is not an inlier.
    Rejected(u64),
    /// A position, residual or camera pose is invalid.
    Invalid,
    /// The arms have invalid length, are disproportionate or nearly collinear.
    Degenerate,
    /// The requested metric scale or its reciprocal is not representable.
    Scale,
    /// The selected observations or the source pose have changed.
    Stale,
    /// A conversion exceeded finite or authored camera limits.
    OutsideRange,
}

/// A positive similarity from reference-camera world coordinates to an
/// aligned floor. Directions rotate without translation or scale.
#[derive(Clone, Copy, Debug)]
pub struct Alignment {
    anchors: [u64; 3],
    samples: [(Vector, f64); 3],
    source_pose: (Vector, Vector),
    axes: Matrix,
    scale: f64,
}

fn finite(value: Vector) -> Result<Vector, AlignmentError> {
    if value.into_iter().all(f64::is_finite) {
        Ok(value)
    } else {
        Err(AlignmentError::OutsideRange)
    }
}

fn sample(solution: &Solution, id: u64) -> Result<(Vector, f64), AlignmentError> {
    if solution.untriangulated_ids.contains(&id) {
        return Err(AlignmentError::Missing(id));
    }
    let mut points = solution.points.iter().filter(|point| point.id == id);
    let point = points.next().ok_or(AlignmentError::Missing(id))?;
    if points.next().is_some() {
        return Err(AlignmentError::Duplicate);
    }
    if !point.inlier {
        return Err(AlignmentError::Rejected(id));
    }
    if !point.world_m.into_iter().all(f64::is_finite)
        || point.world_m[2] >= 0.
        || !point.error_px.is_finite()
        || point.error_px < 0.
    {
        return Err(AlignmentError::Invalid);
    }
    Ok((point.world_m, point.error_px))
}

fn length(v: Vector) -> f64 {
    v[0].hypot(v[1]).hypot(v[2])
}

fn rotate_pose(axes: Matrix, degrees: Vector) -> Result<Vector, AlignmentError> {
    if !degrees.into_iter().all(|v| (-360.0..=360.).contains(&v)) {
        return Err(AlignmentError::Invalid);
    }
    // Applying R transpose to the coordinate axes yields the rows of R.
    let local_to_world =
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(|axis| located_local(axis, degrees));
    finite(euler(combine(axes, local_to_world)))
}

impl Alignment {
    /// Use measured inliers in [origin, positive X, floor toward negative Z]
    /// order. The third point may have a component along X. Positive Y is
    /// the cross product of X and the forward floor direction.
    ///
    /// An explicit distance calibrates the origin-to-X segment in meters.
    /// None retains the solution's measured scale.
    ///
    /// # Errors
    ///
    /// Reject invalid or duplicate samples, non-normal arm lengths, arms whose
    /// shorter length is at most one millionth of the longer, and included-angle
    /// sine at or below 0.001. Reject nonpositive or unrepresentable scale.
    pub fn new(
        solution: &Solution,
        anchors: [u64; 3],
        distance_m: Option<f64>,
    ) -> Result<Self, AlignmentError> {
        let [a, b, c] = anchors;
        if a == b || b == c || a == c {
            return Err(AlignmentError::Duplicate);
        }
        if !solution.position_m.into_iter().all(f64::is_finite)
            || !solution
                .rotation_deg
                .into_iter()
                .all(|v| (-360.0..=360.).contains(&v))
        {
            return Err(AlignmentError::Invalid);
        }
        let samples = [
            sample(solution, a)?,
            sample(solution, b)?,
            sample(solution, c)?,
        ];
        let [origin, right, floor] = samples.map(|s| s.0);
        let x = difference(right, origin);
        let forward = difference(floor, origin);
        let lengths = [length(x), length(forward)];
        if !lengths.into_iter().all(f64::is_normal)
            || lengths[0].min(lengths[1]) <= 1e-6 * lengths[0].max(lengths[1])
        {
            return Err(AlignmentError::Degenerate);
        }
        let x = x.map(|v| v / lengths[0]);
        let normal = cross(x, forward.map(|v| v / lengths[1]));
        let sine = length(normal);
        if sine <= 0.001 {
            return Err(AlignmentError::Degenerate);
        }
        let y = normal.map(|v| v / sine);
        let factor = distance_m.map_or(1., |distance| distance / lengths[0]);
        if !factor.is_finite() || factor <= 0. || !factor.recip().is_finite() {
            return Err(AlignmentError::Scale);
        }
        let map = Self {
            anchors,
            samples,
            source_pose: (solution.position_m, solution.rotation_deg),
            axes: [x, y, cross(x, y)],
            scale: factor,
        };
        for (point, _) in samples {
            map.point(point)?;
        }
        Ok(map)
    }

    /// Recheck selected inliers, their measured positions and errors, and the
    /// source pose. The caller still owns document and media revision identity.
    pub fn validate(&self, solution: &Solution) -> Result<(), AlignmentError> {
        if self.source_pose != (solution.position_m, solution.rotation_deg) {
            return Err(AlignmentError::Stale);
        }
        for (id, expected) in self.anchors.into_iter().zip(self.samples) {
            if sample(solution, id)? != expected {
                return Err(AlignmentError::Stale);
            }
        }
        Ok(())
    }

    /// Aligned meters per original world meter.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Convert a world position in meters to aligned meters.
    pub fn point(&self, world: Vector) -> Result<Vector, AlignmentError> {
        let offset = difference(world, self.samples[0].0);
        finite(scale(multiply(self.axes, offset), self.scale))
    }

    /// Convert an aligned point back into the original world.
    pub fn inverse_point(&self, point: Vector) -> Result<Vector, AlignmentError> {
        let offset = multiply(transpose(self.axes), point.map(|v| v / self.scale));
        finite(std::array::from_fn(|i| offset[i] + self.samples[0].0[i]))
    }

    /// Rotate a world direction into the aligned frame, preserving length.
    pub fn direction(&self, direction: Vector) -> Result<Vector, AlignmentError> {
        finite(multiply(self.axes, direction))
    }

    /// Undo the direction rotation without rescaling.
    pub fn inverse_direction(&self, direction: Vector) -> Result<Vector, AlignmentError> {
        finite(multiply(transpose(self.axes), direction))
    }

    /// Convert a binary64 camera center and local-to-world XYZ degrees.
    /// Equivalent Euler angles may differ at a pitch pole. This operation
    /// accepts finite centers beyond the authored camera range. Use [Self::camera]
    /// to enforce authored limits and convert the clipping distances.
    pub fn pose(
        &self,
        position_m: Vector,
        rotation_deg: Vector,
    ) -> Result<(Vector, Vector), AlignmentError> {
        Ok((
            self.point(position_m)?,
            rotate_pose(self.axes, rotation_deg)?,
        ))
    }

    /// Restore a binary64 camera pose to the original world.
    pub fn inverse_pose(
        &self,
        position_m: Vector,
        rotation_deg: Vector,
    ) -> Result<(Vector, Vector), AlignmentError> {
        Ok((
            self.inverse_point(position_m)?,
            rotate_pose(transpose(self.axes), rotation_deg)?,
        ))
    }

    /// Convert an authored camera, retaining aperture and focal length.
    /// Scale near and far distances with the scene. An out-of-range camera
    /// is rejected instead of clipping the result to the authored limits.
    pub fn camera(&self, camera: Camera) -> Result<Camera, AlignmentError> {
        self.convert_camera(camera, false)
    }

    /// Restore an authored camera and its clip distances to the original world.
    pub fn inverse_camera(&self, camera: Camera) -> Result<Camera, AlignmentError> {
        self.convert_camera(camera, true)
    }

    fn convert_camera(&self, camera: Camera, inverse: bool) -> Result<Camera, AlignmentError> {
        if !valid_camera(camera) {
            return Err(AlignmentError::Invalid);
        }
        let position = camera.position_m.map(f64::from);
        let rotation = camera.rotation_deg.map(f64::from);
        let (position, rotation, factor) = if inverse {
            let (p, r) = self.inverse_pose(position, rotation)?;
            (p, r, self.scale.recip())
        } else {
            let (p, r) = self.pose(position, rotation)?;
            (p, r, self.scale)
        };
        let mapped = Camera {
            position_m: position.map(|v| v as f32),
            rotation_deg: rotation.map(|v| v as f32),
            near_m: (f64::from(camera.near_m) * factor) as f32,
            far_m: (f64::from(camera.far_m) * factor) as f32,
            ..camera
        };
        valid_camera(mapped)
            .then_some(mapped)
            .ok_or(AlignmentError::OutsideRange)
    }
}
