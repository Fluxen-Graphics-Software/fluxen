//! Reprojection diagnostics for supplied calibrated poses, without fitting or interpolation.

use super::{geometry::located_local, solve::normalized_projection, valid_extent};
use crate::animation::MAX_FRAME;

const MAX_DIAGNOSTIC_FRAMES: usize = 4096;
use std::fmt;

/// One requested landmark, even when its world point or its measurement is missing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observation {
    /// Original track identity, unique within the frame.
    pub id: u64,
    /// Reconstructed position in the first camera frame, in meters.
    pub world_m: Option<[f64; 3]>,
    /// Measured position in pixels from the top-left raster edge.
    pub pixel: Option<[f64; 2]>,
}

/// One supplied frame and the pose returned by [`super::locate`], when available.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameSample<'a> {
    /// Absolute frame in 0 through [MAX_FRAME].
    pub frame: i32,
    /// World center in meters and local-to-world XYZ angles in degrees.
    pub pose: Option<([f64; 3], [f64; 3])>,
    /// Zero through twelve requested observations, in caller order.
    pub observations: &'a [Observation],
}

/// Pose availability for the whole frame, including a frame with no observations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoseStatus {
    /// The pose is finite with angles within ±360 degrees.
    Available,
    /// No pose was supplied.
    Missing,
    /// A pose component was nonfinite or an angle was out of range.
    Invalid,
}

/// First unavailable stage of one diagnostic, or a measured projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// The projection and the measurement are in the raster.
    Measured,
    /// The frame has no camera pose.
    MissingPose,
    /// The camera pose is invalid.
    InvalidPose,
    /// The track has no reconstructed world point.
    MissingWorld,
    /// A world component is nonfinite.
    InvalidWorld,
    /// The landmark is at or behind the camera plane.
    BehindCamera,
    /// A finite input produced unrepresentable camera or image coordinates.
    NonFiniteProjection,
    /// The world position projects, but there is no measured pixel.
    MissingMeasurement,
    /// The measured pixel is nonfinite or outside the half-open raster.
    InvalidMeasurement,
    /// A valid measurement projects outside the raster. The residual is retained.
    OutsideRaster,
}

/// Diagnostic for one track in one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reprojection {
    /// Original track identity.
    pub id: u64,
    /// Availability of the projection and the measurement.
    pub status: Status,
    /// Finite projected position in pixels, even outside the raster.
    pub projected_px: Option<[f64; 2]>,
    /// Measured minus projected position. Positive X is right and positive Y is down.
    pub residual_px: Option<[f64; 2]>,
    /// Euclidean magnitude of the signed residual in pixels.
    pub error_px: Option<f64>,
}

/// One output frame with the original observation order.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameDiagnostics {
    /// Absolute frame supplied by the caller.
    pub frame: i32,
    /// Whether a pose was available for this frame.
    pub pose_status: PoseStatus,
    /// Per-track projected positions and residuals.
    pub samples: Vec<Reprojection>,
}

/// Structural errors that prevent evaluating a diagnostic batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagnosticError {
    /// Invalid raster or focal length.
    Calibration,
    /// Invalid absolute frame or too many requested frames.
    Frame,
    /// More than twelve observations in a frame.
    ObservationCount,
    /// Repeated track identity in one frame.
    DuplicateId,
}

impl fmt::Display for DiagnosticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Calibration => {
                f.write_str("Expected a valid raster and positive finite focal length")
            }
            Self::Frame => write!(
                f,
                "Expected at most {MAX_DIAGNOSTIC_FRAMES} frames in 0 through {MAX_FRAME}"
            ),
            Self::ObservationCount => f.write_str("Expected at most twelve observations per frame"),
            Self::DuplicateId => f.write_str("Expected unique track IDs within each frame"),
        }
    }
}

impl std::error::Error for DiagnosticError {}

/// Evaluate already located cameras with centered, square-pixel optics.
///
/// Supply the same undistorted raster and focal length in pixels used for
/// [`super::locate`]. Frames and observations retain their input order.
/// No observations are selected, fitted, sorted or interpolated. A frame
/// may appear more than once. An empty batch returns an empty vector.
///
/// A finite point with positive optical depth has a projection even when
/// its measurement is missing. The half-open raster includes the top and
/// left edges. Missing or invalid measurements have no residual. A valid
/// measurement with an offscreen projection retains its signed residual.
/// Frame pose, world position, projection and measured pixel are checked
/// in that order. No rendering clip distances apply.
///
/// # Errors
///
/// Reject an extent outside 1 through 4096 per side, a nonpositive or
/// nonfinite focal length, more than 4096 frames, an invalid frame
/// index, more than twelve observations per frame or duplicate IDs within
/// a frame. A structural failure returns no partial results.
pub fn diagnose(
    frames: &[FrameSample<'_>],
    extent: [u32; 2],
    focal_px: f64,
) -> Result<Vec<FrameDiagnostics>, DiagnosticError> {
    if !valid_extent(extent) || !focal_px.is_finite() || focal_px <= 0. {
        return Err(DiagnosticError::Calibration);
    }
    if frames.len() > MAX_DIAGNOSTIC_FRAMES {
        return Err(DiagnosticError::Frame);
    }
    for frame in frames {
        if !(0..=MAX_FRAME).contains(&frame.frame) {
            return Err(DiagnosticError::Frame);
        }
        if frame.observations.len() > 12 {
            return Err(DiagnosticError::ObservationCount);
        }
        for (index, observation) in frame.observations.iter().enumerate() {
            if frame.observations[..index]
                .iter()
                .any(|prior| prior.id == observation.id)
            {
                return Err(DiagnosticError::DuplicateId);
            }
        }
    }
    Ok(frames
        .iter()
        .map(|frame| diagnose_frame(frame, extent, focal_px))
        .collect())
}

fn diagnose_frame(frame: &FrameSample<'_>, extent: [u32; 2], focal_px: f64) -> FrameDiagnostics {
    let pose_status = match frame.pose {
        None => PoseStatus::Missing,
        Some((center, angles))
            if center.iter().all(|v| v.is_finite()) && angles.iter().all(|v| v.abs() <= 360.) =>
        {
            PoseStatus::Available
        }
        Some(_) => PoseStatus::Invalid,
    };
    let samples = frame
        .observations
        .iter()
        .map(|&point| match (pose_status, frame.pose) {
            (PoseStatus::Available, Some(pose)) => project(point, pose, extent, focal_px),
            (PoseStatus::Missing, _) => unavailable(point.id, Status::MissingPose),
            _ => unavailable(point.id, Status::InvalidPose),
        })
        .collect();
    FrameDiagnostics {
        frame: frame.frame,
        pose_status,
        samples,
    }
}

fn unavailable(id: u64, status: Status) -> Reprojection {
    Reprojection {
        id,
        status,
        projected_px: None,
        residual_px: None,
        error_px: None,
    }
}

fn project(
    point: Observation,
    (center, angles): ([f64; 3], [f64; 3]),
    extent: [u32; 2],
    focal_px: f64,
) -> Reprojection {
    let Some(world) = point.world_m else {
        return unavailable(point.id, Status::MissingWorld);
    };
    if !world.iter().all(|v| v.is_finite()) {
        return unavailable(point.id, Status::InvalidWorld);
    }
    let relative = std::array::from_fn(|i| world[i] - center[i]);
    let local = located_local(relative, angles);
    if !local.iter().all(|v| v.is_finite()) {
        return unavailable(point.id, Status::NonFiniteProjection);
    }
    if local[2] >= 0. {
        return unavailable(point.id, Status::BehindCamera);
    }
    let [x, y] = normalized_projection(local);
    let projected = [
        f64::from(extent[0]) * 0.5 + focal_px * x,
        f64::from(extent[1]) * 0.5 - focal_px * y,
    ];
    if !projected.iter().all(|v| v.is_finite()) {
        return unavailable(point.id, Status::NonFiniteProjection);
    }
    let mut result = Reprojection {
        projected_px: Some(projected),
        ..unavailable(point.id, Status::MissingMeasurement)
    };
    let Some(measured) = point.pixel else {
        return result;
    };
    let inside = |pixel: [f64; 2]| (0..2).all(|i| (0.0..f64::from(extent[i])).contains(&pixel[i]));
    if !inside(measured) {
        result.status = Status::InvalidMeasurement;
        return result;
    }
    let residual = std::array::from_fn(|i| measured[i] - projected[i]);
    let error = residual[0].hypot(residual[1]);
    if !error.is_finite() {
        result.status = Status::NonFiniteProjection;
        return result;
    }
    result.status = if inside(projected) {
        Status::Measured
    } else {
        Status::OutsideRaster
    };
    result.residual_px = Some(residual);
    result.error_px = Some(error);
    result
}
