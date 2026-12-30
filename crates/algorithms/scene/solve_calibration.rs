//! Centered square-pixel measurements and the corresponding render camera.
use super::{Camera, Error, area, geometry};
use crate::calibration::LensCalibration;

const APERTURE_MM: f32 = 36.;

/// Optical evidence associated with the raster observed by a camera solve.
#[derive(Clone, Copy, Debug)]
pub enum SolveLens {
    /// No calibration is attached. The caller supplies centered ideal pixels.
    Unspecified,
    /// Measurements come directly from the calibrated source. Its radial
    /// coefficient must be zero because the observations are already ideal.
    File(LensCalibration),
    /// Measurements come from an active undistortion of the supplied lens.
    /// The correction must preserve the original extent and principal point.
    Undistorted(LensCalibration),
}

/// Why measured optics cannot be used for a centered pinhole solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveCalibrationError {
    /// The raster is outside the supported 1–4096 pixel range.
    Extent,
    /// The calibration is invalid, off center, on another raster or uncorrected.
    LensGeometry,
    /// The calibration and the measurement focal values differ after narrowing.
    LensFocal,
    /// The focal length does not fit the 36 mm gate and render camera limits.
    FilmGate,
}

/// Checked optics for a centered square-pixel solve and its render camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveCalibration {
    extent: [u32; 2],
    focal_px: f32,
    focal_mm: f32,
}

impl SolveCalibration {
    /// Check the raster, lens evidence and measured focal length in that order.
    ///
    /// A calibrated source must have the exact raster midpoint as principal
    /// point, including half-integer coordinates on odd axes. Compare the
    /// source focal value as f32. Multiply by 36 mm and divide by the raster
    /// width in f32, rounding at each step. Require 0.1–1000 mm inclusive.
    pub fn new(
        extent: [u32; 2],
        focal_px: f32,
        source: SolveLens,
    ) -> Result<Self, SolveCalibrationError> {
        if area(extent[0], extent[1]).is_none() {
            return Err(SolveCalibrationError::Extent);
        }
        if let SolveLens::File(lens) | SolveLens::Undistorted(lens) = source {
            if lens.validate().is_err()
                || lens.extent != extent
                || lens.principal_px != extent.map(|n| f64::from(n) * 0.5)
                || (matches!(source, SolveLens::File(_)) && lens.k1 != 0.)
            {
                return Err(SolveCalibrationError::LensGeometry);
            }
            if lens.focal_px as f32 != focal_px {
                return Err(SolveCalibrationError::LensFocal);
            }
        }
        let focal_mm = APERTURE_MM * focal_px / extent[0] as f32;
        if !(0.1..=1000.).contains(&focal_mm) {
            return Err(SolveCalibrationError::FilmGate);
        }
        Ok(Self {
            extent,
            focal_px,
            focal_mm,
        })
    }

    /// Measured width and height in pixels, in that order.
    pub fn extent(self) -> [u32; 2] {
        self.extent
    }

    /// Measured focal length in pixels for both axes.
    pub fn focal_px(self) -> f32 {
        self.focal_px
    }

    /// Convert a solved pose into a render camera with the calibrated optics.
    ///
    /// Position is in world meters and angles are local-to-world XYZ degrees.
    /// The camera has a 36 mm gate and clipping interval [0.001, 100000) m.
    /// Narrow each pose component once to f32, then check the camera limits.
    /// Returns [Error::Camera] for invalid or unrepresentable poses.
    pub fn camera(self, position_m: [f64; 3], rotation_deg: [f64; 3]) -> Result<Camera, Error> {
        let camera = Camera {
            position_m: position_m.map(|value| value as f32),
            rotation_deg: rotation_deg.map(|value| value as f32),
            aperture_mm: APERTURE_MM,
            focal_mm: self.focal_mm,
            near_m: 0.001,
            far_m: 100000.,
        };
        geometry::valid_camera(camera)
            .then_some(camera)
            .ok_or(Error::Camera)
    }
}
