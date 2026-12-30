//! Ideal-coordinate planar diagnostics for eligible measured point pairs.
use super::{CalibrationError, LensCalibration, ideal_center};
use crate::{CenterFitError, PlanarCenters, PlanarFit};
use std::fmt;

/// One ideal-coordinate observation and its bidirectional transfer errors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalibratedResidual {
    /// Caller-provided observation identity.
    pub id: u64,
    /// Reference center in the ideal image.
    pub reference_ideal_px: [f64; 2],
    /// Current center in the ideal image.
    pub current_ideal_px: [f64; 2],
    /// Forward Euclidean transfer error in ideal pixels.
    pub forward_ideal_px: f64,
    /// Inverse Euclidean transfer error in ideal pixels.
    pub inverse_ideal_px: f64,
    /// Both distances meet the inclusive threshold.
    pub inlier: bool,
}

/// Failure of a calibrated point comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibratedFitError {
    /// The supplied lens is invalid for the full raster.
    Calibration(CalibrationError),
    /// A submitted observation cannot be mapped.
    Point {
        /// Identity of the offending pair.
        id: u64,
        /// Reason the point map failed.
        error: CalibrationError,
    },
    /// The eligible cohort failed the center-coordinate fit.
    Fit(CenterFitError),
    /// A transfer distance was undefined.
    UndefinedProjection(u64),
}

impl fmt::Display for CalibratedFitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Calibration(error) => fmt::Display::fmt(error, f),
            Self::Point { id, error } => write!(f, "Observation {id}: {error}"),
            Self::Fit(error) => fmt::Display::fmt(error, f),
            Self::UndefinedProjection(id) => write!(f, "Undefined projection for observation {id}"),
        }
    }
}

impl std::error::Error for CalibratedFitError {}

/// Compare eligible measured centers in ideal pixel units for one lens.
///
/// Validate the full lens and map both endpoints of every pair, including
/// outliers. A failed conversion rejects the entire cohort. Apply the same
/// support policy as [PlanarFit::estimate_centers] in ideal coordinates.
/// Return finite residuals in increasing ID order. No playback warp is built.
pub fn planar_diagnostics(
    lens: &LensCalibration,
    measured: &[PlanarCenters],
    threshold_ideal_px: f64,
) -> Result<Vec<CalibratedResidual>, CalibratedFitError> {
    lens.validate().map_err(CalibratedFitError::Calibration)?;
    if !(5..=12).contains(&measured.len()) {
        return Err(CalibratedFitError::Fit(CenterFitError::Count(
            measured.len(),
        )));
    }
    let mut ideal = Vec::with_capacity(measured.len());
    for pair in measured {
        let map = |center| {
            ideal_center(lens, center)
                .map_err(|error| CalibratedFitError::Point { id: pair.id, error })
        };
        ideal.push(PlanarCenters {
            id: pair.id,
            reference_px: map(pair.reference_px)?,
            current_px: map(pair.current_px)?,
        });
    }
    let fit =
        PlanarFit::estimate_centers(&ideal, threshold_ideal_px).map_err(CalibratedFitError::Fit)?;
    ideal.sort_unstable_by_key(|pair| pair.id);
    ideal
        .into_iter()
        .zip(fit.residuals())
        .map(|(pair, error)| {
            if !error.forward_px.is_finite() || !error.inverse_px.is_finite() {
                return Err(CalibratedFitError::UndefinedProjection(pair.id));
            }
            Ok(CalibratedResidual {
                id: pair.id,
                reference_ideal_px: pair.reference_px,
                current_ideal_px: pair.current_px,
                forward_ideal_px: error.forward_px,
                inverse_ideal_px: error.inverse_px,
                inlier: error.inlier,
            })
        })
        .collect()
}
