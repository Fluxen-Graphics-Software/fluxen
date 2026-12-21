//! Deterministic segmentation validation metrics with physical-distance semantics.

use crate::{BinaryMask, distance_transform};
use fluxen_core::Unit;

const HAUSDORFF_PAIRWISE_COMPARISONS_PER_PIXEL_LIMIT: u128 = 24;
const BOUNDARY_RANGE_INDEX_MIN_COMPARISONS: u128 = 4_096;

/// Errors returned by segmentation metric evaluation.
#[derive(Clone, Debug, PartialEq)]
pub enum MetricError {
    /// Inputs do not describe the same pixel grid.
    ExtentMismatch {
        /// Width and height of the reference mask.
        reference: [u32; 2],
        /// Width and height of the prediction mask.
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
    let robust_norm = robust_norm_required(config.spacing);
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
    let maximum_distance = maximum_image_distance(
        [reference.width(), reference.height()],
        config.spacing,
        robust_norm,
    );
    if config.boundary_tolerance >= maximum_distance {
        return Ok(1.0);
    }
    let recall = fraction_within(
        &reference_boundary,
        &prediction_boundary,
        [reference.width(), reference.height()],
        maximum_distance,
        config.spacing,
        config.boundary_tolerance,
        robust_norm,
    );
    let precision = fraction_within(
        &prediction_boundary,
        &reference_boundary,
        [reference.width(), reference.height()],
        maximum_distance,
        config.spacing,
        config.boundary_tolerance,
        robust_norm,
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
    let robust_norm = robust_norm_required(config.spacing);
    let reference_points = foreground_points(reference);
    let prediction_points = foreground_points(prediction);
    let reference_to_prediction = directed_hausdorff(
        &reference_points,
        &prediction_points,
        prediction,
        config.spacing,
        robust_norm,
    )?;
    let prediction_to_reference = directed_hausdorff(
        &prediction_points,
        &reference_points,
        reference,
        config.spacing,
        robust_norm,
    )?;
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

struct BoundaryRowIndex<'a> {
    points: &'a [[u32; 2]],
    row_offsets: Vec<usize>,
}

impl<'a> BoundaryRowIndex<'a> {
    fn new(points: &'a [[u32; 2]], height: u32) -> Option<Self> {
        let row_count = usize::try_from(height).ok()?.checked_add(1)?;
        let mut row_offsets = Vec::new();
        row_offsets.try_reserve_exact(row_count).ok()?;
        row_offsets.resize(row_count, 0);

        let mut point_index = 0;
        for row in 0..height {
            row_offsets[row as usize] = point_index;
            while points.get(point_index).is_some_and(|point| point[1] == row) {
                point_index += 1;
            }
        }
        if point_index != points.len() {
            return None;
        }
        row_offsets[height as usize] = points.len();
        Some(Self {
            points,
            row_offsets,
        })
    }

    fn row_range(&self, row: u32, min_x: u32, max_x: u32) -> &[[u32; 2]] {
        let row_index = row as usize;
        let row_start = self.row_offsets[row_index];
        let row_end = self.row_offsets[row_index + 1];
        let row_points = &self.points[row_start..row_end];
        let start = row_points.partition_point(|point| point[0] < min_x);
        let end = row_points.partition_point(|point| point[0] <= max_x);
        &row_points[start..end]
    }

    fn has_match<F>(
        &self,
        point: [u32; 2],
        image_extent: [u32; 2],
        radius: [u32; 2],
        spacing: [f64; 2],
        tolerance: f64,
        distance: F,
    ) -> bool
    where
        F: Fn([u32; 2], [u32; 2], [f64; 2]) -> f64 + Copy,
    {
        let [width, height] = image_extent;
        let min_x = point[0].saturating_sub(radius[0]);
        let max_x = point[0].saturating_add(radius[0]).min(width - 1);
        let min_y = point[1].saturating_sub(radius[1]);
        let max_y = point[1].saturating_add(radius[1]).min(height - 1);
        (min_y..=max_y).any(|row| {
            self.row_range(row, min_x, max_x)
                .iter()
                .any(|&candidate| distance(point, candidate, spacing) <= tolerance)
        })
    }
}

fn fraction_within(
    source: &[[u32; 2]],
    target: &[[u32; 2]],
    image_extent: [u32; 2],
    maximum_distance: f64,
    spacing: [f64; 2],
    tolerance: f64,
    robust_norm: bool,
) -> f64 {
    let radius = [
        conservative_radius(tolerance, spacing[0], image_extent[0]),
        conservative_radius(tolerance, spacing[1], image_extent[1]),
    ];
    let pairwise_comparisons = source.len() as u128 * target.len() as u128;
    let [width, height] = image_extent;
    let query_area = candidate_span(radius[0], width) * candidate_span(radius[1], height);
    let pixel_count = width as u128 * height as u128;
    let covers_image = query_area == pixel_count;
    let near_maximum_distance = tolerance >= maximum_distance * 0.9;
    let prefer_pairwise = pairwise_comparisons <= BOUNDARY_RANGE_INDEX_MIN_COMPARISONS
        || (covers_image && near_maximum_distance);

    if !prefer_pairwise && let Some(index) = BoundaryRowIndex::new(target, height) {
        return if robust_norm {
            fraction_with_index(
                source,
                &index,
                image_extent,
                radius,
                spacing,
                tolerance,
                physical_distance_robust,
            )
        } else {
            fraction_with_index(
                source,
                &index,
                image_extent,
                radius,
                spacing,
                tolerance,
                physical_distance_fast,
            )
        };
    }

    if robust_norm {
        fraction_within_pairwise(source, target, spacing, tolerance, physical_distance_robust)
    } else {
        fraction_within_pairwise(source, target, spacing, tolerance, physical_distance_fast)
    }
}

fn conservative_radius(tolerance: f64, spacing: f64, extent: u32) -> u32 {
    let maximum_radius = extent - 1;
    let quotient = tolerance / spacing;
    if !quotient.is_finite() || quotient >= maximum_radius as f64 {
        return maximum_radius;
    }
    let guarded_radius = quotient.ceil() + 1.0;
    if !guarded_radius.is_finite() || guarded_radius >= maximum_radius as f64 {
        maximum_radius
    } else {
        guarded_radius as u32
    }
}

fn candidate_span(radius: u32, extent: u32) -> u128 {
    (2 * radius as u128 + 1).min(extent as u128)
}

fn maximum_image_distance(image_extent: [u32; 2], spacing: [f64; 2], robust_norm: bool) -> f64 {
    let far_corner = [image_extent[0] - 1, image_extent[1] - 1];
    if robust_norm {
        physical_distance_robust([0, 0], far_corner, spacing)
    } else {
        physical_distance_fast([0, 0], far_corner, spacing)
    }
}

fn fraction_within_pairwise<F>(
    source: &[[u32; 2]],
    target: &[[u32; 2]],
    spacing: [f64; 2],
    tolerance: f64,
    distance: F,
) -> f64
where
    F: Fn([u32; 2], [u32; 2], [f64; 2]) -> f64 + Copy,
{
    let matched = source
        .iter()
        .filter(|&&point| {
            target
                .iter()
                .any(|&candidate| distance(point, candidate, spacing) <= tolerance)
        })
        .count();
    matched as f64 / source.len() as f64
}

fn fraction_with_index<F>(
    source: &[[u32; 2]],
    index: &BoundaryRowIndex<'_>,
    image_extent: [u32; 2],
    radius: [u32; 2],
    spacing: [f64; 2],
    tolerance: f64,
    distance: F,
) -> f64
where
    F: Fn([u32; 2], [u32; 2], [f64; 2]) -> f64 + Copy,
{
    let matched = source
        .iter()
        .filter(|&&point| {
            index.has_match(point, image_extent, radius, spacing, tolerance, distance)
        })
        .count();
    matched as f64 / source.len() as f64
}

fn directed_hausdorff(
    source: &[[u32; 2]],
    target_points: &[[u32; 2]],
    target: &BinaryMask,
    spacing: [f64; 2],
    robust_norm: bool,
) -> Result<f64, MetricError> {
    if source.is_empty() {
        return Ok(0.0);
    }
    if target_points.is_empty() {
        return Ok(f64::INFINITY);
    }
    let comparisons = source.len() as u128 * target_points.len() as u128;
    let pairwise_limit =
        target.values().len() as u128 * HAUSDORFF_PAIRWISE_COMPARISONS_PER_PIXEL_LIMIT;
    if comparisons <= pairwise_limit {
        let directed = if robust_norm {
            source
                .iter()
                .map(|&point| nearest_distance_robust(point, target_points, spacing))
                .fold(0.0, f64::max)
        } else {
            source
                .iter()
                .map(|&point| nearest_distance_fast(point, target_points, spacing))
                .fold(0.0, f64::max)
        };
        return Ok(directed);
    }
    let distances = distance_to_foreground(target, spacing)?;
    Ok(source
        .iter()
        .map(|&[x, y]| distances.values()[(y * target.width() + x) as usize])
        .fold(0.0, f64::max))
}

fn nearest_distance_fast(point: [u32; 2], target: &[[u32; 2]], spacing: [f64; 2]) -> f64 {
    target
        .iter()
        .map(|&candidate| physical_distance_fast(point, candidate, spacing))
        .fold(f64::INFINITY, f64::min)
}

fn nearest_distance_robust(point: [u32; 2], target: &[[u32; 2]], spacing: [f64; 2]) -> f64 {
    target
        .iter()
        .map(|&candidate| physical_distance_robust(point, candidate, spacing))
        .fold(f64::INFINITY, f64::min)
}

fn physical_distance_fast(first: [u32; 2], second: [u32; 2], spacing: [f64; 2]) -> f64 {
    let dx = (first[0] as f64 - second[0] as f64) * spacing[0];
    let dy = (first[1] as f64 - second[1] as f64) * spacing[1];
    dx.mul_add(dx, dy * dy).sqrt()
}

fn physical_distance_robust(first: [u32; 2], second: [u32; 2], spacing: [f64; 2]) -> f64 {
    let dx = (first[0] as f64 - second[0] as f64) * spacing[0];
    let dy = (first[1] as f64 - second[1] as f64) * spacing[1];
    dx.hypot(dy)
}

fn robust_norm_required(spacing: [f64; 2]) -> bool {
    let min_safe_spacing = f64::MIN_POSITIVE.sqrt() * 2.0;
    let max_safe_spacing = (f64::MAX.sqrt() * 0.5) / u32::MAX as f64;
    spacing
        .iter()
        .any(|&value| value < min_safe_spacing || value > max_safe_spacing)
}

fn distance_to_foreground(
    target: &BinaryMask,
    spacing: [f64; 2],
) -> Result<crate::DistanceImage2d, MetricError> {
    let complement = BinaryMask::new(
        target.width(),
        target.height(),
        target
            .values()
            .iter()
            .map(|&value| u8::from(value == 0))
            .collect(),
    )
    .expect("a binary mask complement retains its validated extent and value count");
    distance_transform(&complement, spacing).map_err(|_| MetricError::InvalidSpacing)
}
