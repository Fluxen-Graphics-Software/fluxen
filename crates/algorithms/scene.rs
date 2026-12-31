//! CPU camera reconstruction, perspective card projection and rasterization.
//!
//! Use [orbit_camera] to update an authored pose around the world origin.
//! Recover a metric camera pose with [solve] and locate further views with [locate].
//! Prepare ordered geometry once with [prepare], then [shade] borrowed, straight sRGB plates.
//! Use [add_scene_to_graph] for GPU color and depth, and [add_depth_display_to_graph]
//! to map depth to grayscale. Both declare passes on the caller's render graph.
//! The caller supplies observations, geometry, textures and output buffers.
//! World coordinates are right-handed with +Y up. The camera looks along -Z.
#![forbid(unsafe_code)]

pub mod alignment;
mod bootstrap;
mod cloud;
pub mod diagnostics;
mod geometry;
mod graph;
#[cfg(test)]
mod graph_tests;
pub mod inspection;
mod placement;
mod raster;
mod solve;
mod solve_calibration;
#[cfg(test)]
mod solve_tests;
#[cfg(test)]
mod tests;

pub use bootstrap::{
    CAMERA_BOOTSTRAP_POOL_PAIRS, CameraBootstrap, CameraBootstrapError, CameraBootstrapEvidence,
    CameraBootstrapPartition, CameraBootstrapRole, CameraBootstrapSettings, CameraPoolError,
    MAX_CAMERA_BOOTSTRAP_ATTEMPTS, MAX_CAMERA_BOOTSTRAP_PAIRS, partition_camera_bootstrap,
    select_camera_bootstrap,
};
pub use cloud::{CloudBounds, CloudView};
pub use geometry::{
    PreparedScene, orbit_camera, prepare, prepare_projected, valid_camera,
    valid_camera_pose_and_lens, valid_card, valid_card_count, valid_depth_limits, valid_transform,
};
pub use graph::{
    DepthMatte, DepthMatteError, SceneGraphError, SceneOutputs, ZDefocus, ZDefocusError,
    ZMergeOutputs, add_depth_display_to_graph, add_projected_scene_to_graph, add_scene_to_graph,
    add_z_defocus_to_graph, add_z_merge_to_graph, validate_projected_scene_projection,
    validate_scene_projection,
};
pub use placement::{PlacementError, place_card};
pub use raster::shade;
pub use solve::{
    MAX_POSE_ASSESSMENT_PAIRS, Pair, PairAssessment, PairAssessmentError, PairAssessmentKind,
    PairResiduals, Point, Solution, ViewPoint, assess_two_view_pose, locate, solve,
    valid_solve_pair_count,
};
pub use solve_calibration::{SolveCalibration, SolveCalibrationError, SolveLens};

/// A pinhole camera with square pixels and a horizontal film gate.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    /// World position in meters, each component within ±10000.
    pub position_m: [f32; 3],
    /// Local-to-world Euler angles in X, Y, Z order, each within ±360 degrees.
    pub rotation_deg: [f32; 3],
    /// Horizontal film aperture in millimeters, 0.1 to 1000.
    pub aperture_mm: f32,
    /// Focal length in millimeters, 0.1 to 1000.
    pub focal_mm: f32,
    /// Inclusive front clipping distance in meters, at least 0.001.
    pub near_m: f32,
    /// Exclusive back clipping distance in meters, greater than near and at most 100000.
    pub far_m: f32,
}

/// Local scale, then X, Y and Z rotations, then translation.
#[derive(Clone, Copy, Debug)]
pub struct Transform3D {
    /// Displacement in parent coordinates, each within ±10000 meters.
    pub translation_m: [f32; 3],
    /// Right-handed Euler angles, each within ±360 degrees.
    pub rotation_deg: [f32; 3],
    /// Positive dimensionless axis factors from 0.001 to 1000.
    pub scale: [f32; 3],
}

/// A centered XY rectangle facing +Z with UV (0, 0) at its top left.
#[derive(Clone, Copy, Debug)]
pub struct Card<'a> {
    /// Width and height before transformation, 0.001 to 10000 meters.
    pub size_m: [f32; 2],
    /// Up to 1024 transforms from local to outermost parent. Empty means identity.
    pub transforms: &'a [Transform3D],
}

/// Raster sample locations for Render3D.
#[derive(Clone, Copy, Debug)]
pub enum Sampling {
    /// One sample at (column + 0.5, row + 0.5), measured from the top left.
    Center,
}

/// Output extent and coverage convention, independent of texture dimensions.
#[derive(Clone, Copy, Debug)]
pub struct RenderSettings {
    /// Number of columns, 1 to 4096.
    pub width: u32,
    /// Number of rows, 1 to 4096.
    pub height: u32,
    /// Coverage samples per pixel.
    pub sampling: Sampling,
}

/// Tightly packed, top-to-bottom, straight-alpha encoded sRGB RGBA8.
#[derive(Clone, Copy, Debug)]
pub struct Texture<'a> {
    /// Number of texel columns, 1 to 4096.
    pub width: u32,
    /// Number of texel rows, 1 to 4096.
    pub height: u32,
    /// Exactly width times height texels with no row padding.
    pub rgba: &'a [[u8; 4]],
}

/// A rejected scene input. Instance indices follow zero-based scene order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Invalid camera pose, lens or clip interval.
    Camera,
    /// Provide one optional projector per card in scene order.
    ProjectorCount,
    /// The projection camera at this instance index is invalid.
    Projector(usize),
    /// Output dimensions exceed the supported range.
    Extent,
    /// A flattened scene requires one through four cards.
    CardCount,
    /// Invalid card dimensions, transform chain or accumulated geometry at this index.
    Geometry(usize),
    /// Provide one texture per card, including culled and repeated cards.
    TextureCount,
    /// A texture has invalid dimensions or data length at this index.
    Texture(usize),
    /// Both output planes must exactly match the raster area.
    Output,
}

/// Check a scene raster's width and height in pixels, each in 1..=4096.
pub fn valid_extent(extent: [u32; 2]) -> bool {
    extent.iter().all(|n| (1..=4096).contains(n))
}

fn area(width: u32, height: u32) -> Option<usize> {
    if valid_extent([width, height]) {
        Some((width * height) as usize)
    } else {
        None
    }
}
