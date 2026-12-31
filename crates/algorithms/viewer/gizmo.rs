//! Public axis translation for the free orthographic inspection view.

use super::{FreeCamera, Point, Rect, Viewport, World, normalized_direction};

/// Resolve the signed world-space displacement of an unsnapped axis drag.
///
/// The two positions are logical points in the closed viewport, measured
/// from the original press. The axis is a finite, nonzero world direction.
/// Rescaling or reversing that axis leaves the constraint unchanged.
/// Only the component parallel to its orthographic projection contributes.
/// Keep the inspection view fixed for the duration of the drag.
///
/// Returns None for invalid inputs, nonfinite intermediate or output values,
/// or a projected unit-axis length below 1/32. A stationary drag on a
/// usable axis produces zero. The result is a displacement in meters,
/// independent of the view pivot. Apply it to a parentless transform with
/// [crate::scene::Transform3D::translated] to check the authored bounds.
pub fn axis_translation(
    camera: &FreeCamera,
    viewport: Rect,
    axis: World,
    press: Point,
    current: Point,
) -> Option<World> {
    let view = Viewport::new(viewport)?;
    if !view.contains(press) || !view.contains(current) {
        return None;
    }
    let direction = normalized_direction(axis)?;
    let [x, y, _] = camera.orientation.project_components(direction);
    let length_squared = x * x + y * y;
    if length_squared < 1. / 1024. {
        return None;
    }
    let dx = f64::from(current[0]) - f64::from(press[0]);
    let dy = f64::from(current[1]) - f64::from(press[1]);
    let along_points = (dx * x + dy * y) / length_squared;
    let distance = along_points / camera.scale(&view)?;
    if !distance.is_finite() {
        return None;
    }
    Some(direction.map(|value| value * distance))
}
