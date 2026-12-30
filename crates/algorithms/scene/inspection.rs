//! World-space geometry for inspecting authored cards and calibrated cameras.
//!
//! Corners follow top left, top right, bottom right, bottom left in the
//! source's local orientation. Coordinates are right-handed world meters.

use super::{
    Camera, Card, Error,
    geometry::{basis_normal, camera_to_world, focal_px, ray_x, ray_y, world_basis},
    valid_camera, valid_extent,
};

/// Return the world corners of one card after its local-to-parent transform chain.
///
/// The result follows the card's UV order, including for back-facing cards.
/// It is independent of a viewing camera, visibility and the image texture.
///
/// # Errors
///
/// Returns [Error::Geometry] at index zero for invalid card inputs, a
/// nonrepresentable transform chain or a collapsed basis.
pub fn card_corners(card: Card<'_>) -> Result<[[f64; 3]; 4], Error> {
    let [center, right, down, forward] = world_basis(card).ok_or(Error::Geometry(0))?;
    basis_normal(right, down, forward).ok_or(Error::Geometry(0))?;
    Ok([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
        .map(|[u, v]| std::array::from_fn(|i| center[i] + u * right[i] + v * down[i])))
}

/// Return the world corners of the camera frustum at a positive optical depth.
///
/// Use the calibrated camera's horizontal film gate and square pixels. The
/// raster extent is `[width, height]`. The corners use the outer raster edges,
/// with no half-pixel offset. Depth is measured in meters along local -Z,
/// independent of the near and far distances. The world apex is the camera's
/// position. The result follows the source's top-left-first corner order.
///
/// # Errors
///
/// Returns [Error::Extent] for unsupported raster dimensions and
/// [Error::Camera] for an invalid camera, nonpositive or nonfinite depth,
/// or world corners outside the finite binary64 range.
pub fn camera_frustum(
    camera: Camera,
    extent: [u32; 2],
    depth_m: f64,
) -> Result<[[f64; 3]; 4], Error> {
    if !valid_extent(extent) {
        return Err(Error::Extent);
    }
    if !valid_camera(camera) || !depth_m.is_finite() || depth_m <= 0. {
        return Err(Error::Camera);
    }
    let [width, height] = extent;
    let focal = focal_px(camera, width);
    let left = ray_x(0., width, focal) * depth_m;
    let right = ray_x(f64::from(width), width, focal) * depth_m;
    let top = ray_y(0., height, focal) * depth_m;
    let bottom = ray_y(f64::from(height), height, focal) * depth_m;
    let corners = [[left, top], [right, top], [right, bottom], [left, bottom]]
        .map(|[x, y]| camera_to_world(camera, [x, y, -depth_m]));
    if !corners.iter().flatten().all(|v| v.is_finite()) {
        return Err(Error::Camera);
    }
    Ok(corners)
}
