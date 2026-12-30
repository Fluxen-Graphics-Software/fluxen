//! Radial point calibration for square-pixel rasters.
mod planar_diagnostics;
mod radial_graph;
pub use planar_diagnostics::{CalibratedFitError, CalibratedResidual, planar_diagnostics};
pub use radial_graph::RadialGraphError;

use std::fmt;

/// Static radial-k1@1 model for a full-resolution raster with square pixels.
/// An ideal offset d from the principal point is measured as
/// d * (1 + k1 * |d|² / focal_px²). Positive k1 expands radii.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensCalibration {
    /// Measured raster width and height in pixels.
    pub extent: [u32; 2],
    /// Principal point in source centers, with the top-left center at (0.5, 0.5).
    pub principal_px: [f64; 2],
    /// Positive focal scale in pixels, shared by both axes.
    pub focal_px: f64,
    /// Dimensionless first radial coefficient. Zero is an explicit identity.
    pub k1: f64,
}

impl LensCalibration {
    /// Require dimensions in 1..=4096, finite parameters and a positive focal scale.
    /// For nonzero k1, the radial mapping must also be safe over the full raster.
    /// At the farthest center, both the normalized forward derivative and
    /// inverse fold discriminant must exceed 1e-6. This keeps the inverse
    /// sensitivity near the turning point below roughly 870 in f64.
    pub fn validate(&self) -> Result<(), CalibrationError> {
        if !self.extent.iter().all(|n| (1..=4096).contains(n))
            || !self.principal_px.iter().all(|c| c.is_finite())
            || !self.focal_px.is_finite()
            || self.focal_px <= 0.
            || !self.k1.is_finite()
        {
            return Err(CalibrationError::InvalidCalibration);
        }
        if self.k1 == 0. {
            return Ok(());
        }
        let [dx, dy] = [0, 1].map(|axis| {
            let c = self.principal_px[axis];
            (c - 0.5)
                .abs()
                .max((c - (f64::from(self.extent[axis]) - 0.5)).abs())
        });
        let radius = dx.hypot(dy);
        let q = self.k1 * (radius / self.focal_px).powi(2);
        if (q == 0. && radius != 0.)
            || !(radius * (1. + q)).is_finite()
            || [1. + 3. * q, 1. + 6.75 * q]
                .iter()
                .any(|v| !v.is_finite() || *v <= 1e-6)
        {
            return Err(CalibrationError::UnsafeDomain);
        }
        Ok(())
    }
}

/// Why a supplied radial calibration or coordinate cannot be evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibrationError {
    /// A dimension, principal coordinate, focal scale or coefficient is invalid.
    InvalidCalibration,
    /// The full raster exceeds the safe or representable radial domain.
    UnsafeDomain,
    /// A measured point is outside the sensor's pixel-center rectangle.
    OutsideRaster,
    /// The requested projection is beyond the increasing radial branch.
    Fold,
    /// A coordinate or intermediate cannot be represented reliably.
    Arithmetic,
}

impl fmt::Display for CalibrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCalibration => f.write_str("Invalid tracking lens parameters"),
            Self::UnsafeDomain => f.write_str("Unsafe radial mapping over this raster"),
            Self::OutsideRaster => f.write_str("Measured center outside the calibrated raster"),
            Self::Fold => f.write_str("Point outside the invertible lens domain"),
            Self::Arithmetic => f.write_str("Invalid or unrepresentable lens coordinate"),
        }
    }
}

impl std::error::Error for CalibrationError {}

fn radial_term(lens: &LensCalibration, point: [f64; 2]) -> Result<f64, CalibrationError> {
    lens.validate()?;
    if !point.into_iter().all(f64::is_finite) {
        return Err(CalibrationError::Arithmetic);
    }
    let [cx, cy] = lens.principal_px;
    if lens.k1 == 0. || point == lens.principal_px {
        return Ok(0.);
    }
    let radius = (point[0] - cx).hypot(point[1] - cy) / lens.focal_px;
    let q = lens.k1 * radius.powi(2);
    if !q.is_finite() || q == 0. {
        return Err(CalibrationError::Arithmetic);
    }
    Ok(q)
}

fn finite(point: [f64; 2]) -> Result<[f64; 2], CalibrationError> {
    if point.into_iter().all(f64::is_finite) {
        Ok(point)
    } else {
        Err(CalibrationError::Arithmetic)
    }
}

/// Project an ideal pixel center into measured pixels, without clipping either point.
///
/// The first pixel center is (0.5, 0.5). Fails on invalid calibration, arithmetic
/// overflow or an ideal point beyond the central increasing branch.
pub fn measured_center(
    lens: &LensCalibration,
    ideal: [f64; 2],
) -> Result<[f64; 2], CalibrationError> {
    let q = radial_term(lens, ideal)?;
    if q == 0. {
        return Ok(ideal);
    }
    if 1. + 3. * q <= 0. {
        return Err(CalibrationError::Fold);
    }
    finite(std::array::from_fn(|i| {
        (ideal[i] - lens.principal_px[i]).mul_add(q, ideal[i])
    }))
}

/// Invert a measured pixel center onto the central radial branch.
///
/// Rejects an invalid calibration, a nonfinite or out-of-raster measurement,
/// or an unrepresentable result. Ideal centers may lie outside the raster.
pub fn ideal_center(
    lens: &LensCalibration,
    measured: [f64; 2],
) -> Result<[f64; 2], CalibrationError> {
    let q = radial_term(lens, measured)?;
    if !(0..2).all(|i| (0.5..=f64::from(lens.extent[i]) - 0.5).contains(&measured[i])) {
        return Err(CalibrationError::OutsideRaster);
    }
    if q == 0. {
        return Ok(measured);
    }

    // Solve s + q*s³ = 1. Validation keeps q above -4/27, so the root
    // preceding the fold is in [1, 1.5] for negative coefficients.
    let (mut low, mut high) = if q < 0. {
        (1., 1.5)
    } else {
        (0., 1_f64.min(q.cbrt().recip()))
    };
    for _ in 0..64 {
        let s = (low + high) * 0.5;
        if s * q.mul_add(s * s, 1.) < 1. {
            low = s;
        } else {
            high = s;
        }
    }
    let scale = (low + high) * 0.5;
    finite(std::array::from_fn(|i| {
        let offset = measured[i] - lens.principal_px[i];
        if scale < 0.5 {
            offset.mul_add(scale, lens.principal_px[i])
        } else {
            // Compute s - 1 from the cubic to retain tiny corrections near identity.
            offset.mul_add(-q * scale.powi(3), measured[i])
        }
    }))
}

/// Direction of the image operation, named for its output geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RadialDirection {
    /// Produce an ideal image by sampling the measured input.
    Undistort,
    /// Produce a measured image by sampling the ideal input.
    Redistort,
}

/// A fixed-extent radial warp for a single packed RGBA8 frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadialWarp {
    /// Calibration and shared input and output raster dimensions.
    pub lens: LensCalibration,
    /// Which coordinate space the output occupies.
    pub direction: RadialDirection,
}

/// Failure to produce a complete radial warp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RadialWarpError {
    /// Invalid lens or unrepresentable source coordinate.
    Calibration(CalibrationError),
    /// The input must contain exactly four bytes per pixel.
    InputLength {
        /// Required byte count.
        expected: usize,
        /// Supplied byte count.
        actual: usize,
    },
}

impl fmt::Display for RadialWarpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Calibration(error) => fmt::Display::fmt(error, f),
            Self::InputLength { expected, actual } => {
                write!(f, "Expected {expected} RGBA8 bytes, received {actual}")
            }
        }
    }
}

impl std::error::Error for RadialWarpError {}

/// Warp one row-major straight RGBA8 frame at the calibration extent.
///
/// Pulls one source coordinate per output pixel center. Bilinear sampling uses
/// transparent black outside the frame and rounds each byte independently to
/// the nearest integer, with half values rounded up. No color or alpha conversion
/// is applied. A zero coefficient preserves every byte, including hidden RGB.
///
/// Returns a calibration error for an invalid lens or failed point map, and
/// a length error for a mismatched input. No partial image is returned.
pub fn warp_rgba8_radial(input: &[u8], warp: RadialWarp) -> Result<Vec<u8>, RadialWarpError> {
    let lens = warp.lens;
    lens.validate().map_err(RadialWarpError::Calibration)?;
    let [width, height] = lens.extent;
    // Validation caps both dimensions at 4096, so even the byte count fits u32.
    let expected = (width * height * 4) as usize;
    if input.len() != expected {
        return Err(RadialWarpError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    if lens.k1 == 0. {
        return Ok(input.to_vec());
    }

    let mut output = vec![0; expected];
    for y in 0..height {
        for x in 0..width {
            let center = [f64::from(x) + 0.5, f64::from(y) + 0.5];
            let source = match warp.direction {
                RadialDirection::Undistort => measured_center(&lens, center),
                RadialDirection::Redistort => ideal_center(&lens, center),
            }
            .map_err(RadialWarpError::Calibration)?;
            let offset = ((y * width + x) * 4) as usize;
            let pixel = sample_radial(input, lens.extent, source);
            output[offset..offset + 4].copy_from_slice(&pixel);
        }
    }
    Ok(output)
}

fn sample_radial(input: &[u8], extent: [u32; 2], source: [f64; 2]) -> [u8; 4] {
    let position = source.map(|center| center - 0.5);
    // Discard fully uncovered locations before integer conversion, even for
    // very large finite coordinates. A base of -1 can still contribute.
    if (0..2).any(|i| position[i] <= -1. || position[i] >= f64::from(extent[i])) {
        return [0; 4];
    }
    let [x, y] = position.map(|value| value.floor() as i32);
    let [u, v] = [position[0] - f64::from(x), position[1] - f64::from(y)];
    let mut sum = [0.; 4];
    for (row, wy) in [(y, 1. - v), (y + 1, v)] {
        for (column, wx) in [(x, 1. - u), (x + 1, u)] {
            if column < 0 || row < 0 || column as u32 >= extent[0] || row as u32 >= extent[1] {
                continue;
            }
            let offset = ((row as u32 * extent[0] + column as u32) * 4) as usize;
            for (value, &byte) in sum.iter_mut().zip(&input[offset..offset + 4]) {
                *value += f64::from(byte) * wx * wy;
            }
        }
    }
    sum.map(|value| value.round() as u8)
}
