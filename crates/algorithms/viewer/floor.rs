//! Bounded world XZ lattice for free orthographic inspection.
use super::{FreeCamera, Point, Rect, Viewport};

const LIMIT: i64 = 32;

/// The constant world coordinate of a floor line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloorAxis {
    /// Constant X, extending along Z.
    X,
    /// Constant Z, extending along X.
    Z,
}

/// A visible portion of an origin-indexed world floor line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloorLine {
    /// Axis held constant along the segment.
    pub axis: FloorAxis,
    /// Signed world coordinate in lattice intervals.
    pub index: i64,
    /// Endpoints in logical points, clipped to the viewport.
    pub ends: [Point; 2],
}

impl FloorLine {
    /// Every fifth interval is a major line, including index zero.
    pub fn is_major(&self) -> bool {
        self.index % 5 == 0
    }
}

/// Geometry of the horizontal world plane at Y = 0.
#[derive(Clone, Debug, PartialEq)]
pub struct FloorLattice {
    /// Minor interval in world meters.
    pub spacing_m: f64,
    /// Nearest X and Z indices to the center ray's intersection.
    pub center_indices: [i64; 2],
    /// Visible lines in minor-then-major order, at most 130 segments.
    pub lines: Vec<FloorLine>,
}

fn spacing(minimum: f64) -> Option<f64> {
    if !minimum.is_finite() || minimum <= 0. {
        return None;
    }
    let decade = 10_f64.powf(minimum.log10().floor());
    [1., 2., 5., 10.]
        .into_iter()
        .map(|factor| decade * factor)
        .find(|&value| value.is_finite() && value >= minimum)
}

impl FreeCamera {
    /// Return the floor lattice for the full logical viewport. Choose the
    /// smallest 1/2/5 decade interval providing perpendicular separation of
    /// at least 22 points or one twenty-eighth of the diagonal, whichever
    /// is greater. Use 32 intervals either side of the center intersection.
    ///
    /// Return None for invalid or unrepresentable geometry, near edge-on
    /// views, failed intersections or indices beyond the reliable range.
    /// Suppress projected segments shorter than one logical point.
    pub fn floor_lattice(&self, viewport: Rect) -> Option<FloorLattice> {
        let view = Viewport::new(viewport)?;
        let pivot = self.pivot_m();
        let radius = self.radius_m();
        let center = self.project(viewport, pivot)?;
        let basis = |axis: usize| {
            let mut end = pivot;
            end[axis] += radius;
            let p = self.project(viewport, end)?;
            Some([p[0] - center[0], p[1] - center[1]])
        };
        let (x, z) = (basis(0)?, basis(2)?);
        let length = |p: Point| (p[0] * p[0] + p[1] * p[1]).sqrt();
        let long = length(x).max(length(z));
        if !long.is_finite() || long == 0. {
            return None;
        }
        let separation = (x[0] * z[1] - x[1] * z[0]).abs() / long;
        if !separation.is_finite() || separation < long * 0.04 {
            return None;
        }
        let target = 22_f32.max(length(view.size) / 28.);
        let spacing_m = spacing(radius * f64::from(target) / f64::from(separation))?;
        let distance = radius.max(pivot[1].abs()) * 64.;
        let ray = self.cursor_ray(viewport, center, distance)?;
        let hit = ray.intersect_plane([0.; 3], [0., 1., 0.])?.point_m;
        let indices = [hit[0], hit[2]].map(|value| (value / spacing_m).round());
        if indices
            .iter()
            .any(|v| !v.is_finite() || v.abs() > (1_u64 << 48) as f64)
        {
            return None;
        }
        let [ix, iz] = indices.map(|v| v as i64);
        let world = |index: i64| index as f64 * spacing_m;
        let [left, right, back, front] =
            [ix - LIMIT, ix + LIMIT, iz - LIMIT, iz + LIMIT].map(world);
        if ![left, right, back, front].into_iter().all(f64::is_finite) {
            return None;
        }
        let mut lines = Vec::new();
        for major in [false, true] {
            for offset in -LIMIT..=LIMIT {
                let i = ix + offset;
                let j = iz + offset;
                for (axis, index, a, b) in [
                    (FloorAxis::X, i, [world(i), 0., back], [world(i), 0., front]),
                    (FloorAxis::Z, j, [left, 0., world(j)], [right, 0., world(j)]),
                ] {
                    if (index % 5 == 0) != major {
                        continue;
                    }
                    let Some(ends) = self.project_segment(viewport, a, b) else {
                        continue;
                    };
                    let [a, b] = ends;
                    let delta = [a[0] - b[0], a[1] - b[1]];
                    if delta[0] * delta[0] + delta[1] * delta[1] >= 1. {
                        lines.push(FloorLine { axis, index, ends });
                    }
                }
            }
        }
        Some(FloorLattice {
            spacing_m,
            center_indices: [ix, iz],
            lines,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::spacing;

    #[test]
    fn interval_rounds_up_on_a_one_two_five_decade() {
        for (value, expected) in [(0.13, 0.2), (0.31, 0.5), (0.6, 1.), (1., 1.), (20., 20.)] {
            assert_eq!(spacing(value), Some(expected));
        }
        for value in [0., -1., f64::INFINITY, f64::NAN] {
            assert_eq!(spacing(value), None);
        }
    }
}
