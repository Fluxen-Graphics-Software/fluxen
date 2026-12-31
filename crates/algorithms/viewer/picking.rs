//! World-space picking on the independent orthographic inspection view.
use super::{FreeCamera, Point, Rect, Viewport, World, normalized_direction};

/// A world-space ray with a finite origin and normalized direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldRay {
    origin_m: World,
    direction: World,
}

/// A forward ray-plane intersection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    /// Intersection in world meters.
    pub point_m: World,
    /// Positive distance along the ray in meters.
    pub distance_m: f64,
}

fn dot(a: World, b: World) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

impl WorldRay {
    /// Normalize any finite nonzero direction. Reject nonfinite origins.
    pub fn new(origin_m: World, direction: World) -> Option<Self> {
        if !origin_m.iter().all(|x| x.is_finite()) {
            return None;
        }
        Some(Self {
            origin_m,
            direction: normalized_direction(direction)?,
        })
    }

    /// Start of the ray in world meters.
    pub const fn origin_m(self) -> World {
        self.origin_m
    }

    /// Unit direction in world axes.
    pub const fn direction(self) -> World {
        self.direction
    }

    /// Intersect a plane through a world point with either normal orientation.
    ///
    /// Reject invalid inputs, near-parallel rays with absolute cosine at most
    /// 1e-12, nonpositive distances and unrepresentable results. The offset
    /// from the ray origin to the plane point and its projection must be
    /// representable in binary64.
    pub fn intersect_plane(self, point_m: World, normal: World) -> Option<RayHit> {
        let normal = normalized_direction(normal)?;
        let cosine = dot(self.direction, normal);
        if cosine.abs() <= 1e-12 {
            return None;
        }
        let offset = std::array::from_fn(|i| point_m[i] - self.origin_m[i]);
        let distance_m = dot(offset, normal) / cosine;
        if !distance_m.is_finite() || distance_m <= 0. {
            return None;
        }
        let point_m =
            std::array::from_fn(|i| self.direction[i].mul_add(distance_m, self.origin_m[i]));
        point_m.iter().all(|x| x.is_finite()).then_some(RayHit {
            point_m,
            distance_m,
        })
    }
}

impl FreeCamera {
    /// Current inspection pivot in world meters, including local pan.
    pub const fn pivot_m(&self) -> World {
        self.pivot_m
    }

    /// World distance spanning half the shorter viewport dimension.
    pub const fn radius_m(&self) -> f64 {
        self.radius_m
    }

    /// Construct a parallel ray through a logical point in the closed viewport.
    ///
    /// The start lies distance_m in front of the pivot plane. This is an
    /// explicit inspection distance, independent of the authored render camera.
    /// A positive, finite distance and a representable origin are required.
    pub fn cursor_ray(&self, viewport: Rect, cursor: Point, distance_m: f64) -> Option<WorldRay> {
        let view = Viewport::new(viewport)?;
        if !view.contains(cursor) || !distance_m.is_finite() || distance_m <= 0. {
            return None;
        }
        let scale = self.scale(&view)?;
        let [x, y] = [0, 1].map(|i| (f64::from(cursor[i]) - view.center[i]) / scale);
        let axes: [World; 3] = std::array::from_fn(|i| {
            let mut axis = [0.; 3];
            axis[i] = 1.;
            self.orientation.project_components(axis)
        });
        let origin = std::array::from_fn(|i| {
            let [right, down, depth] = axes[i];
            self.pivot_m[i] + x * right + y * down + distance_m * depth
        });
        let direction = axes.map(|axis| -axis[2]);
        let ray = WorldRay::new(origin, direction)?;
        let advance = std::array::from_fn(|i| self.pivot_m[i] - origin[i]);
        let distance = dot(advance, ray.direction);
        (distance.is_finite() && distance > 0.).then_some(ray)
    }
}
