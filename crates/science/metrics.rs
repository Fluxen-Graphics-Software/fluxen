//! Deterministic segmentation validation metrics with physical-distance semantics.

use crate::BinaryMask;
use motionforge_core::Unit;

/// Errors returned by segmentation metric evaluation.
#[derive(Clone, Debug, PartialEq)]
pub enum MetricError {
    /// Inputs do not describe the same pixel grid.
    ExtentMismatch {
        reference: [u32; 2],
        prediction: [u32; 2],
    },
    /// Spacing is not finite and strictly positive.
    InvalidSpacing,
    /// Boundary tolerance is not finite and non-negative.
    InvalidBoundaryTolerance(f64),
}

impl std::fmt::Display for MetricError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ExtentMismatch {
                reference,
                prediction,
            } => write!(
                formatter,
                "metric inputs have different extents: reference {reference:?}, prediction {prediction:?}"
            ),
            Self::InvalidSpacing => {
                formatter.write_str("metric spacing must be finite and strictly positive")
            }
            Self::InvalidBoundaryTolerance(value) => write!(
                formatter,
                "boundary tolerance must be finite and non-negative, received {value}"
            ),
        }
    }
}

impl std::error::Error for MetricError {}

/// Physical configuration shared by boundary and distance metrics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetricConfig {
    /// Pixel spacing in `[x, y]` order.
    spacing: [f64; 2],
    /// Inclusive physical matching radius for boundary F1.
    boundary_tolerance: f64,
    /// Unit label for spacing, tolerance, and returned distances; values are not converted.
    unit: Unit,
}

impl MetricConfig {
    /// Creates a metric configuration with finite positive spacing and tolerance.
    pub fn new(spacing: [f64; 2], boundary_tolerance: f64) -> Result<Self, MetricError> {
        if spacing
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(MetricError::InvalidSpacing);
        }
        if !boundary_tolerance.is_finite() || boundary_tolerance < 0.0 {
            return Err(MetricError::InvalidBoundaryTolerance(boundary_tolerance));
        }
        Ok(Self {
            spacing,
            boundary_tolerance,
            unit: Unit::Unitless,
        })
    }

    /// Labels the configured spacing and distance thresholds without converting their values.
    pub const fn with_unit(mut self, unit: Unit) -> Self {
        self.unit = unit;
        self
    }

    /// Returns the validated physical pixel spacing in `[x, y]` order.
    pub const fn spacing(self) -> [f64; 2] {
        self.spacing
    }

    /// Returns the validated inclusive physical boundary tolerance.
    pub const fn boundary_tolerance(self) -> f64 {
        self.boundary_tolerance
    }

    /// Returns the unit label for spacing, tolerance, and distance outputs.
    pub const fn unit(self) -> Unit {
        self.unit
    }
}

/// Directed and symmetric Hausdorff distances in the configured physical unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HausdorffDistance {
    /// Farthest nearest prediction pixel for every reference foreground pixel.
    pub reference_to_prediction: f64,
    /// Farthest nearest reference pixel for every prediction foreground pixel.
    pub prediction_to_reference: f64,
    /// Maximum of both directed distances.
    pub symmetric: f64,
    /// Unit for all directed and symmetric distances.
    pub unit: Unit,
}

/// A grouped deterministic segmentation-validation report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmentationMetrics {
    /// Foreground overlap normalized by total foreground size.
    pub dice: f64,
    /// Foreground intersection divided by foreground union.
    pub iou: f64,
    /// Harmonic mean of physical-tolerance boundary precision and recall.
    pub boundary_f1: f64,
    /// Directed and symmetric foreground-set distances.
    pub hausdorff: HausdorffDistance,
    /// Unit label for `hausdorff` and the configured boundary tolerance; overlap scores are unitless.
    pub distance_unit: Unit,
}

/// Computes Dice for foreground masks.
///
/// Two empty masks score `1.0`; exactly one empty mask scores `0.0`.
pub fn dice(reference: &BinaryMask, prediction: &BinaryMask) -> Result<f64, MetricError> {
    ensure_extent(reference, prediction)?;
    let (intersection, reference_count, prediction_count) =
        foreground_counts(reference, prediction);
    let denominator = reference_count + prediction_count;
    Ok(if denominator == 0 {
        1.0
    } else {
        2.0 * intersection as f64 / denominator as f64
    })
}

/// Computes intersection-over-union for foreground masks.
///
/// Two empty masks score `1.0`; exactly one empty mask scores `0.0`.
pub fn iou(reference: &BinaryMask, prediction: &BinaryMask) -> Result<f64, MetricError> {
    ensure_extent(reference, prediction)?;
    let (intersection, reference_count, prediction_count) =
        foreground_counts(reference, prediction);
    let union = reference_count + prediction_count - intersection;
    Ok(if union == 0 {
        1.0
    } else {
        intersection as f64 / union as f64
    })
}

/// Computes boundary F1 with an inclusive physical-distance tolerance.
///
/// Boundaries are foreground pixels adjacent to background or an image edge in the four-neighbour
/// topology. Two masks without boundaries score `1.0`; exactly one such mask scores `0.0`.
pub fn boundary_f1(
    reference: &BinaryMask,
    prediction: &BinaryMask,
    config: MetricConfig,
) -> Result<f64, MetricError> {
    ensure_extent(reference, prediction)?;
    let reference_boundary = boundary_points(reference);
    let prediction_boundary = boundary_points(prediction);
    match (
        reference_boundary.is_empty(),
        prediction_boundary.is_empty(),
    ) {
        (true, true) => return Ok(1.0),
        (true, false) | (false, true) => return Ok(0.0),
        (false, false) => {}
    }
    let recall = fraction_within(
        &reference_boundary,
        &prediction_boundary,
        config.spacing,
        config.boundary_tolerance,
    );
    let precision = fraction_within(
        &prediction_boundary,
        &reference_boundary,
        config.spacing,
        config.boundary_tolerance,
    );
    Ok(if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    })
}

/// Computes directed and symmetric foreground Hausdorff distances in physical units.
///
/// Two empty masks return zero in every field. If exactly one mask is empty, every directed
/// distance that has a non-empty source and empty destination, and the symmetric distance, is
/// positive infinity.
pub fn hausdorff(
    reference: &BinaryMask,
    prediction: &BinaryMask,
    config: MetricConfig,
) -> Result<HausdorffDistance, MetricError> {
    ensure_extent(reference, prediction)?;
    let reference_points = foreground_points(reference);
    let prediction_points = foreground_points(prediction);
    let reference_to_prediction =
        directed_hausdorff(&reference_points, &prediction_points, config.spacing);
    let prediction_to_reference =
        directed_hausdorff(&prediction_points, &reference_points, config.spacing);
    Ok(HausdorffDistance {
        reference_to_prediction,
        prediction_to_reference,
        symmetric: reference_to_prediction.max(prediction_to_reference),
        unit: config.unit,
    })
}

/// Computes all supported segmentation metrics with one shared physical configuration.
pub fn evaluate(
    reference: &BinaryMask,
    prediction: &BinaryMask,
    config: MetricConfig,
) -> Result<SegmentationMetrics, MetricError> {
    Ok(SegmentationMetrics {
        dice: dice(reference, prediction)?,
        iou: iou(reference, prediction)?,
        boundary_f1: boundary_f1(reference, prediction, config)?,
        hausdorff: hausdorff(reference, prediction, config)?,
        distance_unit: config.unit,
    })
}

fn ensure_extent(reference: &BinaryMask, prediction: &BinaryMask) -> Result<(), MetricError> {
    if reference.width() == prediction.width() && reference.height() == prediction.height() {
        Ok(())
    } else {
        Err(MetricError::ExtentMismatch {
            reference: [reference.width(), reference.height()],
            prediction: [prediction.width(), prediction.height()],
        })
    }
}

fn foreground_counts(reference: &BinaryMask, prediction: &BinaryMask) -> (u64, u64, u64) {
    reference.values().iter().zip(prediction.values()).fold(
        (0, 0, 0),
        |(intersection, reference_count, prediction_count), (&reference, &prediction)| {
            (
                intersection + u64::from(reference != 0 && prediction != 0),
                reference_count + u64::from(reference != 0),
                prediction_count + u64::from(prediction != 0),
            )
        },
    )
}

fn foreground_points(mask: &BinaryMask) -> Vec<[u32; 2]> {
    mask.values()
        .iter()
        .enumerate()
        .filter_map(|(index, value)| {
            (*value != 0).then_some([index as u32 % mask.width(), index as u32 / mask.width()])
        })
        .collect()
}

fn boundary_points(mask: &BinaryMask) -> Vec<[u32; 2]> {
    foreground_points(mask)
        .into_iter()
        .filter(|&[x, y]| {
            x == 0
                || y == 0
                || x + 1 == mask.width()
                || y + 1 == mask.height()
                || !mask.is_foreground(x - 1, y)
                || !mask.is_foreground(x + 1, y)
                || !mask.is_foreground(x, y - 1)
                || !mask.is_foreground(x, y + 1)
        })
        .collect()
}

fn fraction_within(
    source: &[[u32; 2]],
    target: &[[u32; 2]],
    spacing: [f64; 2],
    tolerance: f64,
) -> f64 {
    let matched = source
        .iter()
        .filter(|&&point| nearest_distance(point, target, spacing) <= tolerance)
        .count();
    matched as f64 / source.len() as f64
}

fn directed_hausdorff(source: &[[u32; 2]], target: &[[u32; 2]], spacing: [f64; 2]) -> f64 {
    match (source.is_empty(), target.is_empty()) {
        (true, _) => 0.0,
        (false, true) => f64::INFINITY,
        (false, false) => source
            .iter()
            .map(|&point| nearest_distance(point, target, spacing))
            .fold(0.0, f64::max),
    }
}

fn nearest_distance(point: [u32; 2], target: &[[u32; 2]], spacing: [f64; 2]) -> f64 {
    target
        .iter()
        .map(|&candidate| physical_distance(point, candidate, spacing))
        .fold(f64::INFINITY, f64::min)
}

fn physical_distance(first: [u32; 2], second: [u32; 2], spacing: [f64; 2]) -> f64 {
    let dx = (first[0] as f64 - second[0] as f64) * spacing[0];
    let dy = (first[1] as f64 - second[1] as f64) * spacing[1];
    dx.mul_add(dx, dy * dy).sqrt()
}
