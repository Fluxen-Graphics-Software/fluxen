//! Stateless navigation math for an image and an independent orthographic scene view.
//!
//! Viewports and image rectangles use logical points in left, top, right, bottom
//! order. Screen X increases rightward and screen Y increases downward. Scene
//! coordinates are right-handed world meters with +Y up and local -Z forward.
//! This module does not change an authored camera, image zoom or scene geometry.

use super::{
    RasterMapping,
    scene::{CloudBounds, CloudView},
};

mod floor;
pub use floor::{FloorAxis, FloorLattice, FloorLine};

pub mod gizmo;

mod picking;
pub use picking::{RayHit, WorldRay};

type Rect = [f32; 4];
type Point = [f32; 2];
type World = [f64; 3];

fn normalized_direction(vector: World) -> Option<World> {
    if !vector.iter().all(|x| x.is_finite()) {
        return None;
    }
    let scale = vector.iter().map(|v| v.abs()).fold(0., f64::max);
    if scale == 0. {
        return None;
    }
    let scaled = vector.map(|v| v / scale);
    let norm = scaled
        .into_iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    Some(scaled.map(|v| v / norm))
}

struct Viewport {
    bounds: Rect,
    size: Point,
    center: [f64; 2],
}

impl Viewport {
    fn new(bounds: Rect) -> Option<Self> {
        let [left, top, right, bottom] = bounds;
        let size = [right - left, bottom - top];
        if !size.iter().all(|v| v.is_finite() && *v > 0.) {
            return None;
        }
        let center =
            std::array::from_fn(|i| (f64::from(bounds[i]) + f64::from(bounds[i + 2])) * 0.5);
        Some(Self {
            bounds,
            size,
            center,
        })
    }

    fn contains(&self, point: Point) -> bool {
        (0..2).all(|i| (self.bounds[i]..=self.bounds[i + 2]).contains(&point[i]))
    }

    fn half_span(&self) -> f64 {
        f64::from(self.size[0].min(self.size[1])) * 0.5
    }

    fn image_size(&self, extent: [u32; 2], zoom: f32) -> Option<[f64; 2]> {
        if !zoom.is_finite() || zoom <= 0. || !extent.iter().all(|n| (1..=(1 << 24)).contains(n)) {
            return None;
        }
        let pixels = extent.map(|n| n as f32);
        let scale = (self.size[0] / pixels[0]).min(self.size[1] / pixels[1]) * zoom;
        let size = pixels.map(|n| n * scale);
        size.iter()
            .all(|v| v.is_finite() && *v > 0.)
            .then(|| size.map(f64::from))
    }
}

/// The normalized image location under the center of the viewport.
///
/// The image zoom is supplied separately by the caller. Panning is local to
/// this view and scales with the fitted image when the viewport changes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageView {
    center: [f64; 2],
}

impl ImageView {
    /// Center the image at its midpoint, with no pan.
    pub const fn centered() -> Self {
        Self { center: [0.5; 2] }
    }

    /// Fit the original raster and apply a positive zoom multiplier.
    ///
    /// Returns the complete image rectangle, including portions outside the
    /// viewport. Returns None for invalid or unrepresentable geometry. The
    /// raster extent must be 1 through 2²⁴ pixels per side.
    pub fn rect(&self, viewport: Rect, extent: [u32; 2], zoom: f32) -> Option<Rect> {
        let view = Viewport::new(viewport)?;
        let size = view.image_size(extent, zoom)?;
        let mut rect = [0.; 4];
        for i in 0..2 {
            let start = view.center[i] - self.center[i] * size[i];
            rect[i] = start as f32;
            rect[i + 2] = (start + size[i]) as f32;
        }
        RasterMapping::new(extent, rect)?;
        Some(rect)
    }

    /// Move the image by a screen displacement in logical points.
    ///
    /// Positive deltas move the image right and down. Returns None for invalid
    /// input or a resulting rectangle that cannot be represented.
    pub fn pan(
        &self,
        viewport: Rect,
        extent: [u32; 2],
        zoom: f32,
        delta_points: Point,
    ) -> Option<Self> {
        let size = Viewport::new(viewport)?.image_size(extent, zoom)?;
        let next = Self {
            center: std::array::from_fn(|i| self.center[i] - f64::from(delta_points[i]) / size[i]),
        };
        next.rect(viewport, extent, zoom)?;
        Some(next)
    }

    /// Keep the normalized image location under the anchor fixed across a zoom.
    ///
    /// The anchor must lie within the closed viewport. Returns None for invalid
    /// zooms, bounds, anchors or unrepresentable input or output rectangles.
    pub fn zoom_at(
        &self,
        viewport: Rect,
        extent: [u32; 2],
        old_zoom: f32,
        new_zoom: f32,
        anchor_points: Point,
    ) -> Option<Self> {
        let view = Viewport::new(viewport)?;
        if !view.contains(anchor_points) {
            return None;
        }
        self.rect(viewport, extent, old_zoom)?;
        let old = view.image_size(extent, old_zoom)?;
        let new = view.image_size(extent, new_zoom)?;
        let next = Self {
            center: std::array::from_fn(|i| {
                let delta = f64::from(anchor_points[i]) - view.center[i];
                self.center[i] + delta * (old[i].recip() - new[i].recip())
            }),
        };
        next.rect(viewport, extent, new_zoom)?;
        Some(next)
    }
}

/// A world-space pivot and a positive fit radius, both in meters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneSeed {
    center_m: World,
    radius_m: f64,
}

impl SceneSeed {
    /// Accept a finite center and a finite, strictly positive radius.
    pub fn new(center_m: World, radius_m: f64) -> Option<Self> {
        (center_m.iter().all(|v| v.is_finite()) && radius_m.is_finite() && radius_m > 0.)
            .then_some(Self { center_m, radius_m })
    }

    /// Fit all supplied world points about the midpoint of their axis-aligned bounds.
    ///
    /// The radius is the greatest Euclidean distance from that midpoint. A
    /// single point or coincident points use a one-meter radius. Returns None
    /// for an empty slice, nonfinite input or a nonfinite radius.
    pub fn from_points(points: &[World]) -> Option<Self> {
        let mut lo = *points.first()?;
        let mut hi = lo;
        for point in points {
            for i in 0..3 {
                if !point[i].is_finite() {
                    return None;
                }
                lo[i] = lo[i].min(point[i]);
                hi[i] = hi[i].max(point[i]);
            }
        }
        let center_m = std::array::from_fn(|i| {
            if lo[i] == hi[i] {
                lo[i]
            } else {
                lo[i] * 0.5 + hi[i] * 0.5
            }
        });
        let radius_m = points
            .iter()
            .map(|p| {
                (p[0] - center_m[0])
                    .hypot(p[1] - center_m[1])
                    .hypot(p[2] - center_m[2])
            })
            .fold(0., f64::max);
        Self::new(center_m, if radius_m == 0. { 1. } else { radius_m })
    }

    /// Use the existing inlier and camera fit of a solved scene.
    pub fn from_cloud(bounds: CloudBounds) -> Self {
        Self {
            center_m: bounds.center_m(),
            radius_m: bounds.radius_m(),
        }
    }

    /// Return the world pivot in meters.
    pub fn center_m(self) -> World {
        self.center_m
    }

    /// Return the fit radius in meters.
    pub fn radius_m(self) -> f64 {
        self.radius_m
    }
}

/// A free orthographic inspection camera independent of authored render poses.
///
/// The pivot is at the viewport center. The radius spans half of the shorter
/// viewport dimension. Orientation and orbit follow [CloudView]. No depth
/// clipping, perspective division or authored lens is involved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FreeCamera {
    orientation: CloudView,
    pivot_m: World,
    radius_m: f64,
}

impl FreeCamera {
    /// Start at the scene pivot using the default diagnostic orientation.
    pub fn from_scene(seed: &SceneSeed) -> Option<Self> {
        Self::with_seed(CloudView::default(), seed)
    }

    fn with_seed(orientation: CloudView, seed: &SceneSeed) -> Option<Self> {
        let seed = SceneSeed::new(seed.center_m, seed.radius_m)?;
        Some(Self {
            orientation,
            pivot_m: seed.center_m,
            radius_m: seed.radius_m,
        })
    }

    /// Recenter and fit the supplied bounds, retaining the current orientation.
    ///
    /// Returns None for an invalid viewport or unrepresentable projection scale.
    pub fn fit(&self, seed: &SceneSeed, viewport: Rect) -> Option<Self> {
        let view = Viewport::new(viewport)?;
        let next = Self::with_seed(self.orientation, seed)?;
        next.scale(&view)?;
        Some(next)
    }

    /// Orbit about the pivot by a rightward and downward logical-point displacement.
    ///
    /// The diagnostic orientation wraps yaw and clamps pitch. Returns None for
    /// nonfinite input.
    pub fn orbit(&self, delta_points: Point) -> Option<Self> {
        if !delta_points.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut next = *self;
        next.orientation.orbit(delta_points);
        Some(next)
    }

    fn scale(&self, view: &Viewport) -> Option<f64> {
        let scale = view.half_span() / self.radius_m;
        (scale.is_finite() && scale > 0.).then_some(scale)
    }

    fn shift_pivot(&self, screen_m: [f64; 2], radius_m: f64) -> Option<Self> {
        // The transpose of the orthographic projection maps screen displacements
        // back to world displacements in the view plane.
        let pivot_m = std::array::from_fn(|axis| {
            let mut unit = [0.; 3];
            unit[axis] = 1.;
            let [x, y] = self.orientation.project_direction(unit);
            self.pivot_m[axis] + screen_m[0] * f64::from(x) + screen_m[1] * f64::from(y)
        });
        let seed = SceneSeed::new(pivot_m, radius_m)?;
        Self::with_seed(self.orientation, &seed)
    }

    /// Translate the projected scene by a displacement in logical points.
    ///
    /// Returns None for invalid input or an unrepresentable pivot.
    pub fn pan(&self, viewport: Rect, delta_points: Point) -> Option<Self> {
        let view = Viewport::new(viewport)?;
        let scale = self.scale(&view)?;
        self.shift_pivot(delta_points.map(|v| -f64::from(v) / scale), self.radius_m)
    }

    /// Magnify about a point in the closed viewport, keeping its world anchor fixed.
    ///
    /// A factor greater than one zooms in. Returns None for an invalid anchor,
    /// nonpositive or nonfinite factor, or an unrepresentable scale or pivot.
    pub fn dolly(&self, viewport: Rect, anchor_points: Point, factor: f32) -> Option<Self> {
        let view = Viewport::new(viewport)?;
        if !view.contains(anchor_points)
            || !factor.is_finite()
            || factor <= 0.
            || !factor.recip().is_finite()
            || !(view.half_span() as f32 * factor).is_finite()
        {
            return None;
        }
        let radius_m = self.radius_m / f64::from(factor);
        let change = (self.radius_m - radius_m) / view.half_span();
        let screen_m =
            std::array::from_fn(|i| (f64::from(anchor_points[i]) - view.center[i]) * change);
        let next = self.shift_pivot(screen_m, radius_m)?;
        next.scale(&view)?;
        Some(next)
    }

    fn screen(&self, view: &Viewport, world_m: World) -> Option<Point> {
        self.scale(view)?;
        let normalized = std::array::from_fn(|i| (world_m[i] - self.pivot_m[i]) / self.radius_m);
        if !normalized.iter().all(|v| v.is_finite()) {
            return None;
        }
        let direction = self.orientation.project_direction(normalized);
        let point = std::array::from_fn(|i| {
            (view.center[i] + f64::from(direction[i]) * view.half_span()) as f32
        });
        point.iter().all(|v| v.is_finite()).then_some(point)
    }

    /// Project a world point to logical screen coordinates without clipping.
    ///
    /// Returns None for invalid bounds, nonfinite input or an unrepresentable
    /// projection. Points outside the viewport remain available as line endpoints.
    pub fn project(&self, viewport: Rect, world_m: World) -> Option<Point> {
        self.screen(&Viewport::new(viewport)?, world_m)
    }

    /// Project a point only if it falls inside the closed viewport.
    pub fn project_clipped(&self, viewport: Rect, world_m: World) -> Option<Point> {
        let view = Viewport::new(viewport)?;
        self.screen(&view, world_m)
            .filter(|&point| view.contains(point))
    }

    /// Project and clip a world segment to the closed viewport in endpoint order.
    ///
    /// Returns None for invalid inputs or an invisible segment. A visible
    /// zero-length segment returns the same screen point twice.
    pub fn project_segment(&self, viewport: Rect, a: World, b: World) -> Option<[Point; 2]> {
        let view = Viewport::new(viewport)?;
        let start = self.screen(&view, a)?.map(f64::from);
        let end = self.screen(&view, b)?.map(f64::from);
        let mut segment = [start, end];
        for i in 0..2 {
            let lo = f64::from(view.bounds[i]);
            let hi = f64::from(view.bounds[i + 2]);
            if segment.iter().all(|p| p[i] < lo) || segment.iter().all(|p| p[i] > hi) {
                return None;
            }
            let j = 1 - i;
            for point in &mut segment {
                if (lo..=hi).contains(&point[i]) {
                    continue;
                }
                // Distinct edges can have the same rounded segment parameter.
                // Keep the edge exact and intersect the original projected line.
                point[i] = point[i].clamp(lo, hi);
                if start[j] == end[j] {
                    continue;
                }
                let intercept = end[i] * start[j] - start[i] * end[j];
                point[j] = (end[j] - start[j]).mul_add(point[i], intercept) / (end[i] - start[i]);
            }
        }
        Some(segment.map(|point| {
            std::array::from_fn(|i| (point[i] as f32).clamp(view.bounds[i], view.bounds[i + 2]))
        }))
    }
}
