//! Orthographic inspection of a solved camera pair and its accepted landmarks.
use super::Solution;

/// A rotation-independent fit in the first camera's world frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloudBounds {
    center_m: [f64; 3],
    radius_m: f64,
}

impl CloudBounds {
    /// Midpoint of the axis-aligned bounds, in world meters.
    pub fn center_m(self) -> [f64; 3] {
        self.center_m
    }

    /// Positive distance to the most distant included point or camera, in meters.
    pub fn radius_m(self) -> f64 {
        self.radius_m
    }
}

impl Solution {
    /// Fit the reference origin, second camera center and inlier landmarks.
    ///
    /// Rejected points and untriangulated IDs do not influence the fit.
    /// Returns None when an included coordinate is nonfinite or the radius
    /// is zero or nonfinite. A nonzero baseline alone is sufficient.
    pub fn cloud_bounds(&self) -> Option<CloudBounds> {
        let points = || {
            [[0.; 3], self.position_m]
                .into_iter()
                .chain(self.points.iter().filter(|p| p.inlier).map(|p| p.world_m))
        };
        let mut lo = [0.; 3];
        let mut hi = [0.; 3];
        for point in points() {
            for axis in 0..3 {
                let value = point[axis];
                if !value.is_finite() {
                    return None;
                }
                lo[axis] = f64::min(lo[axis], value);
                hi[axis] = f64::max(hi[axis], value);
            }
        }
        let center_m = std::array::from_fn(|axis| lo[axis] * 0.5 + hi[axis] * 0.5);
        let radius_m = points()
            .map(|p| {
                (p[0] - center_m[0])
                    .hypot(p[1] - center_m[1])
                    .hypot(p[2] - center_m[2])
            })
            .fold(0., f64::max);
        (radius_m.is_finite() && radius_m > 0.).then_some(CloudBounds { center_m, radius_m })
    }
}

/// Orthographic diagnostic orientation independent of the solved poses.
/// The default yaw and pitch are 0.65 and 0.4 radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloudView {
    yaw: f64,
    pitch: f64,
}

impl Default for CloudView {
    fn default() -> Self {
        Self {
            yaw: 0.65,
            pitch: 0.4,
        }
    }
}

impl CloudView {
    /// Return yaw and pitch in radians, in that order.
    pub fn angles_rad(self) -> [f64; 2] {
        [self.yaw, self.pitch]
    }

    /// Apply a rightward and downward pointer displacement in logical pixels.
    /// Each pixel adds 0.012 radians. Yaw wraps over a full turn and pitch
    /// clamps to ±1.5 radians. Ignore the entire pair if either is nonfinite.
    pub fn orbit(&mut self, delta: [f32; 2]) {
        if !delta.iter().all(|v| v.is_finite()) {
            return;
        }
        self.yaw = (self.yaw + f64::from(delta[0]) * 0.012).rem_euclid(std::f64::consts::TAU);
        self.pitch = (self.pitch + f64::from(delta[1]) * 0.012).clamp(-1.5, 1.5);
    }

    /// Rotate a finite normalized world direction and project it onto the
    /// diagnostic plane, with X right and Y down. A unit axis is suitable
    /// for a direction indicator. This does not translate or scale the vector.
    pub fn project_direction(self, world: [f64; 3]) -> [f32; 2] {
        let [right, down, _] = self.project_components(world);
        [right as f32, down as f32]
    }

    /// World displacement resolved along screen right, down and toward the viewer.
    pub(crate) fn project_components(self, [x, y, z]: [f64; 3]) -> [f64; 3] {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let depth = sy * x + cy * z;
        [cy * x - sy * z, sp * depth - cp * y, cp * depth + sp * y]
    }

    /// Center and normalize a fitted world point or camera position in meters,
    /// then project it in units of the fitted radius. The caller supplies the
    /// screen center and scale. Use only coordinates included in the fit.
    pub fn project(self, bounds: CloudBounds, world_m: [f64; 3]) -> [f32; 2] {
        let normalized =
            std::array::from_fn(|axis| (world_m[axis] - bounds.center_m[axis]) / bounds.radius_m);
        self.project_direction(normalized)
    }
}
