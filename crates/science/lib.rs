//! Backend-neutral scientific imaging primitives.
//!
//! This crate provides image containers and segmentation operations alongside dataset,
//! contour, measurement, registration, tracking and volume APIs. Host-side operations
//! consume host data; they do not implicitly download GPU resources.
//!
//! Applications should enable the `scientific` feature of `fluxen` and use its
//! `scientific` and `dataset` namespaces. Consult the
//! [numerical validation register](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/numerical-validation.md)
//! for operation-specific evidence and limitations.

use fluxen_core::{PhysicalCalibration, Unit};
use std::collections::HashMap;

mod contours;
mod dataset;
pub use contours::{ContourPoint, ObjectContour, object_contours};
pub mod metrics;
pub mod registration;
pub mod tracking;
pub mod volume;

pub use dataset::{
    Chunk, ChunkBounds, ChunkCoord, ChunkReader, ChunkRequest, ChunkScheduler, ChunkShape,
    ChunkWriter, DatasetDesc, DatasetError, InMemoryDataset, LabelStitchMetrics, LabelTile,
    SchedulerConfig, SchedulerMetrics, SpatialBounds, TileOverlap, canonicalize_label_tiles,
    canonicalize_label_tiles_with_metrics,
};

/// Errors returned by scientific image containers and operators.
#[derive(Clone, Debug, PartialEq)]
pub enum ScienceError {
    /// Image extent is empty or cannot be represented.
    EmptyExtent,
    /// Storage length differs from the declared image extent.
    LengthMismatch {
        /// Required number of values.
        expected: usize,
        /// Number of values supplied.
        actual: usize,
    },
    /// A probability is not finite.
    InvalidProbability(f32),
    /// A probability lies outside the inclusive range `[0, 1]`.
    ProbabilityOutOfRange(f32),
    /// A spacing component is not finite and strictly positive.
    InvalidSpacing,
    /// A threshold is not finite.
    InvalidThreshold(f32),
    /// The selected connectivity is unsupported for the dimensionality.
    InvalidConnectivity,
    /// A non-background label is invalid.
    InvalidLabel,
    /// CSV serialization failed.
    InvalidCsv,
    /// Contour traversal did not close within its bounded step budget.
    ContourTraceLimit,
}

impl std::fmt::Display for ScienceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyExtent => f.write_str("image extent must be non-zero"),
            Self::LengthMismatch { expected, actual } => {
                write!(f, "expected {expected} values, received {actual}")
            }
            Self::InvalidProbability(value) => write!(f, "probability {value} is not finite"),
            Self::ProbabilityOutOfRange(value) => {
                write!(f, "probability {value} is outside [0, 1]")
            }
            Self::InvalidSpacing => f.write_str("spacing must be finite and positive"),
            Self::InvalidThreshold(value) => write!(f, "threshold {value} is not finite"),
            Self::InvalidConnectivity => {
                f.write_str("connectivity is unsupported for this dimensionality")
            }
            Self::InvalidLabel => f.write_str("label zero is reserved for background"),
            Self::InvalidCsv => f.write_str("CSV serialization failed"),
            Self::ContourTraceLimit => f.write_str("contour traversal failed to close"),
        }
    }
}
impl std::error::Error for ScienceError {}

/// Pixel connectivity for 2D segmentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Connectivity {
    /// Connect pixels sharing an edge.
    Four,
    /// Connect pixels sharing an edge or corner.
    Eight,
}

/// Host storage representation accepted by a binary mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MaskStorage {
    /// Packed bit representation reserved for a future storage optimization.
    Bit,
    /// One normalized byte per pixel used by the current reference implementation.
    U8,
    /// Two-byte mask representation accepted by scientific input adapters.
    U16,
}

/// Configuration for connected-component labeling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ComponentConfig {
    /// Neighbourhood rule used to connect foreground pixels.
    pub connectivity: Connectivity,
}

impl ComponentConfig {
    /// Creates a component configuration.
    pub const fn new(connectivity: Connectivity) -> Self {
        Self { connectivity }
    }
}

/// Distance metric supported by the CPU reference transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DistanceMetric {
    /// Euclidean distance with the configured spacing.
    Euclidean,
}

/// Configuration for a spacing-aware distance transform.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceTransformConfig {
    /// Pixel spacing in `[x, y]` order; both values must be finite and positive.
    pub spacing: [f64; 2],
    /// Distance metric applied by the transform.
    pub metric: DistanceMetric,
    /// Unit label for `spacing` and output values; no numeric conversion is performed.
    pub unit: Unit,
}

impl DistanceTransformConfig {
    /// Creates an anisotropic Euclidean configuration.
    pub const fn euclidean(spacing: [f64; 2]) -> Self {
        Self {
            spacing,
            metric: DistanceMetric::Euclidean,
            unit: Unit::Unitless,
        }
    }

    /// Labels spacing and output values without converting their numeric values.
    pub const fn with_unit(mut self, unit: Unit) -> Self {
        self.unit = unit;
        self
    }
}

/// A row-major 2D Euclidean distance image with its pixel spacing.
///
/// Spacing is stored in `[x, y]` order. `unit` labels the scale supplied by the caller; it does not
/// convert spacing or distance values. Values are laid out left-to-right, then top-to-bottom.
#[derive(Clone, Debug, PartialEq)]
pub struct DistanceImage2d {
    width: u32,
    height: u32,
    spacing: [f64; 2],
    unit: Unit,
    values: Vec<f64>,
}

impl DistanceImage2d {
    fn new(width: u32, height: u32, spacing: [f64; 2], unit: Unit, values: Vec<f64>) -> Self {
        Self {
            width,
            height,
            spacing,
            unit,
            values,
        }
    }

    /// Width in pixels.
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Pixel spacing in `[x, y]` order, in the units supplied to the transform.
    pub const fn spacing(&self) -> [f64; 2] {
        self.spacing
    }

    /// Unit label for spacing and distance values; accessing it never converts values.
    pub const fn unit(&self) -> Unit {
        self.unit
    }

    /// Row-major distances, indexed as `y * width + x`.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Consumes the image and returns its row-major distances without copying.
    pub fn into_values(self) -> Vec<f64> {
        self.values
    }
}

/// A non-zero object label.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LabelId(std::num::NonZeroU32);

impl LabelId {
    /// Creates a label ID, reserving zero for background.
    pub fn new(value: u32) -> Result<Self, ScienceError> {
        std::num::NonZeroU32::new(value)
            .map(Self)
            .ok_or(ScienceError::InvalidLabel)
    }
    /// Returns the numeric label.
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// A canonical region identifier.
pub type RegionId = LabelId;

/// A row-major binary foreground mask.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryMask {
    width: u32,
    height: u32,
    values: Vec<u8>,
}

impl BinaryMask {
    /// Creates a mask from zero/background and non-zero/foreground bytes.
    pub fn new(width: u32, height: u32, values: Vec<u8>) -> Result<Self, ScienceError> {
        let expected = checked_len(width, height)?;
        if values.len() != expected {
            return Err(ScienceError::LengthMismatch {
                expected,
                actual: values.len(),
            });
        }
        Ok(Self {
            width,
            height,
            values: values
                .into_iter()
                .map(|value| u8::from(value != 0))
                .collect(),
        })
    }
    /// Creates a mask from boolean values.
    pub fn from_bools(width: u32, height: u32, values: Vec<bool>) -> Result<Self, ScienceError> {
        Self::new(width, height, values.into_iter().map(u8::from).collect())
    }
    /// Width in pixels.
    pub const fn width(&self) -> u32 {
        self.width
    }
    /// Height in pixels.
    pub const fn height(&self) -> u32 {
        self.height
    }
    /// Row-major normalized values.
    pub fn values(&self) -> &[u8] {
        &self.values
    }
    /// Returns the normalized storage representation used by this value object.
    pub const fn storage(&self) -> MaskStorage {
        MaskStorage::U8
    }
    /// Returns whether a pixel is foreground.
    pub fn is_foreground(&self, x: u32, y: u32) -> bool {
        self.values[(y * self.width + x) as usize] != 0
    }
}

/// A row-major probability map with explicit `[0, 1]` semantics.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbabilityMap {
    width: u32,
    height: u32,
    values: Vec<f32>,
}

impl ProbabilityMap {
    /// Creates a normalized probability map.
    pub fn new(width: u32, height: u32, values: Vec<f32>) -> Result<Self, ScienceError> {
        let expected = checked_len(width, height)?;
        if values.len() != expected {
            return Err(ScienceError::LengthMismatch {
                expected,
                actual: values.len(),
            });
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(ScienceError::InvalidProbability(
                values
                    .iter()
                    .copied()
                    .find(|value| !value.is_finite())
                    .unwrap_or(f32::NAN),
            ));
        }
        if values.iter().any(|value| !(0.0..=1.0).contains(value)) {
            return Err(ScienceError::ProbabilityOutOfRange(
                values
                    .iter()
                    .copied()
                    .find(|value| !(0.0..=1.0).contains(value))
                    .unwrap(),
            ));
        }
        Ok(Self {
            width,
            height,
            values,
        })
    }
    /// Thresholds the map into a binary mask.
    pub fn threshold(&self, threshold: f32) -> Result<BinaryMask, ScienceError> {
        if !threshold.is_finite() {
            return Err(ScienceError::InvalidThreshold(threshold));
        }
        BinaryMask::from_bools(
            self.width,
            self.height,
            self.values
                .iter()
                .map(|value| *value >= threshold)
                .collect(),
        )
    }
    /// Returns map values in row-major order.
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

/// A row-major canonical label image. Label zero is background.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabelImage {
    width: u32,
    height: u32,
    labels: Vec<u32>,
}

impl LabelImage {
    /// Creates a label image and rejects the reserved sentinel value.
    pub fn new(width: u32, height: u32, labels: Vec<u32>) -> Result<Self, ScienceError> {
        let expected = checked_len(width, height)?;
        if labels.len() != expected {
            return Err(ScienceError::LengthMismatch {
                expected,
                actual: labels.len(),
            });
        }
        if labels.contains(&u32::MAX) {
            return Err(ScienceError::InvalidLabel);
        }
        Ok(Self {
            width,
            height,
            labels,
        })
    }
    /// Width in pixels.
    pub const fn width(&self) -> u32 {
        self.width
    }
    /// Height in pixels.
    pub const fn height(&self) -> u32 {
        self.height
    }
    /// Canonical labels in row-major order.
    pub fn labels(&self) -> &[u32] {
        &self.labels
    }
    /// Returns the label at a pixel.
    pub fn get(&self, x: u32, y: u32) -> u32 {
        self.labels[(y * self.width + x) as usize]
    }
    /// Returns a binary sidecar marking pixels adjacent to a different label or background.
    pub fn boundaries(&self) -> BinaryMask {
        let mut values = vec![0; self.labels.len()];
        for (index, value) in values.iter_mut().enumerate() {
            let label = self.labels[index];
            if label == 0 {
                continue;
            }
            let x = index as u32 % self.width;
            let y = index as u32 / self.width;
            let adjacent = neighbors(x, y, self.width, self.height, Connectivity::Four);
            *value = u8::from(
                adjacent.len() < 4 || adjacent.iter().any(|&(nx, ny)| self.get(nx, ny) != label),
            );
        }
        BinaryMask {
            width: self.width,
            height: self.height,
            values,
        }
    }
    /// Relabels objects by first pixel position, independent of discovery order.
    pub fn canonicalize(&mut self) {
        let mut first = std::collections::BTreeMap::<u32, usize>::new();
        for (index, &label) in self.labels.iter().enumerate() {
            if label != 0 {
                first.entry(label).or_insert(index);
            }
        }
        let mut ordered: Vec<_> = first.into_iter().collect();
        ordered.sort_by_key(|(_, index)| *index);
        let remap: std::collections::HashMap<_, _> = ordered
            .into_iter()
            .enumerate()
            .map(|(index, (label, _))| (label, (index + 1) as u32))
            .collect();
        for label in &mut self.labels {
            if *label != 0 {
                *label = remap[label];
            }
        }
    }
}

/// Computes deterministic 2D connected components with compact canonical labels.
pub fn connected_components(
    mask: &BinaryMask,
    connectivity: Connectivity,
) -> Result<LabelImage, ScienceError> {
    let mut labels = vec![0; mask.values.len()];
    let mut next = 1u32;
    for index in 0..labels.len() {
        if mask.values[index] == 0 || labels[index] != 0 {
            continue;
        }
        let mut queue = std::collections::VecDeque::from([index]);
        labels[index] = next;
        while let Some(current) = queue.pop_front() {
            let x = current as u32 % mask.width;
            let y = current as u32 / mask.width;
            for_each_neighbor(x, y, mask.width, mask.height, connectivity, |nx, ny| {
                let neighbor = (ny * mask.width + nx) as usize;
                if mask.values[neighbor] != 0 && labels[neighbor] == 0 {
                    labels[neighbor] = next;
                    queue.push_back(neighbor);
                }
            });
        }
        next = next.checked_add(1).ok_or(ScienceError::InvalidLabel)?;
    }
    LabelImage::new(mask.width, mask.height, labels)
}

/// Computes connected components from an explicit configuration.
pub fn connected_components_with_config(
    mask: &BinaryMask,
    config: ComponentConfig,
) -> Result<LabelImage, ScienceError> {
    connected_components(mask, config.connectivity)
}

/// Computes the exact Euclidean distance to background, in the supplied spacing units.
pub fn distance_transform(
    mask: &BinaryMask,
    spacing: [f64; 2],
) -> Result<DistanceImage2d, ScienceError> {
    distance_transform_with_config(mask, DistanceTransformConfig::euclidean(spacing))
}

fn distance_transform_configured(
    mask: &BinaryMask,
    config: DistanceTransformConfig,
) -> Result<DistanceImage2d, ScienceError> {
    let spacing = config.spacing;
    if spacing
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(ScienceError::InvalidSpacing);
    }

    let mut output = vec![0.0; mask.values.len()];
    if mask.values.iter().all(|value| *value == 0) {
        return Ok(DistanceImage2d::new(
            mask.width,
            mask.height,
            spacing,
            config.unit,
            output,
        ));
    }
    if mask.values.iter().all(|value| *value != 0) {
        output.fill(f64::INFINITY);
        return Ok(DistanceImage2d::new(
            mask.width,
            mask.height,
            spacing,
            config.unit,
            output,
        ));
    }

    let scale = spacing[0].max(spacing[1]);
    let normalized_x = spacing[0] / scale;
    let normalized_y = spacing[1] / scale;
    let weight_x = normalized_x * normalized_x;
    let weight_y = normalized_y * normalized_y;
    if weight_x < f64::MIN_POSITIVE || weight_y < f64::MIN_POSITIVE {
        distance_transform_extreme_anisotropy(
            mask,
            spacing,
            weight_x < f64::MIN_POSITIVE,
            &mut output,
        );
    } else {
        distance_transform_separable(mask, scale, weight_x, weight_y, &mut output);
    }
    Ok(DistanceImage2d::new(
        mask.width,
        mask.height,
        spacing,
        config.unit,
        output,
    ))
}

fn distance_transform_separable(
    mask: &BinaryMask,
    scale: f64,
    weight_x: f64,
    weight_y: f64,
    output: &mut [f64],
) {
    let width = mask.width as usize;
    let height = mask.height as usize;
    let line_len = width.max(height);
    let mut input_line = vec![f64::INFINITY; line_len];
    let mut output_line = vec![f64::INFINITY; line_len];
    let mut sites = vec![0_usize; line_len];
    let mut boundaries = vec![0.0; line_len + 1];

    for y in 0..height {
        let row_start = y * width;
        for (x, input_value) in input_line[..width].iter_mut().enumerate() {
            *input_value = if mask.values[row_start + x] == 0 {
                0.0
            } else {
                f64::INFINITY
            };
        }
        squared_distance_transform_1d(
            &input_line[..width],
            weight_x,
            &mut output_line[..width],
            &mut sites[..width],
            &mut boundaries[..=width],
        );
        output[row_start..row_start + width].copy_from_slice(&output_line[..width]);
    }

    for x in 0..width {
        for y in 0..height {
            input_line[y] = output[y * width + x];
        }
        squared_distance_transform_1d(
            &input_line[..height],
            weight_y,
            &mut output_line[..height],
            &mut sites[..height],
            &mut boundaries[..=height],
        );
        for (y, &distance_squared) in output_line[..height].iter().enumerate() {
            let index = y * width + x;
            output[index] = if mask.values[index] == 0 {
                0.0
            } else {
                distance_squared.sqrt() * scale
            };
        }
    }
}

fn squared_distance_transform_1d(
    input: &[f64],
    weight: f64,
    output: &mut [f64],
    sites: &mut [usize],
    boundaries: &mut [f64],
) {
    let Some(first_site) = input.iter().position(|value| value.is_finite()) else {
        output.fill(f64::INFINITY);
        return;
    };

    let mut last_site = 0;
    sites[0] = first_site;
    boundaries[0] = f64::NEG_INFINITY;
    boundaries[1] = f64::INFINITY;

    for candidate in first_site + 1..input.len() {
        if !input[candidate].is_finite() {
            continue;
        }
        let mut intersection = parabola_intersection(input, candidate, sites[last_site], weight);
        while intersection <= boundaries[last_site] {
            last_site -= 1;
            intersection = parabola_intersection(input, candidate, sites[last_site], weight);
        }
        last_site += 1;
        sites[last_site] = candidate;
        boundaries[last_site] = intersection;
        boundaries[last_site + 1] = f64::INFINITY;
    }

    let mut active_site = 0;
    for (position, value) in output.iter_mut().enumerate() {
        while boundaries[active_site + 1] < position as f64 {
            active_site += 1;
        }
        let site = sites[active_site];
        let delta = position as f64 - site as f64;
        *value = input[site] + weight * delta * delta;
    }
}

fn parabola_intersection(input: &[f64], left: usize, right: usize, weight: f64) -> f64 {
    let left_position = left as f64;
    let right_position = right as f64;
    (input[left] - input[right]
        + weight * (left_position * left_position - right_position * right_position))
        / (2.0 * weight * (left_position - right_position))
}

fn distance_transform_extreme_anisotropy(
    mask: &BinaryMask,
    spacing: [f64; 2],
    y_axis_dominates: bool,
    output: &mut [f64],
) {
    let width = mask.width as usize;
    let height = mask.height as usize;
    let line_len = width.max(height);
    let mut input_line = vec![f64::INFINITY; line_len];
    let mut output_line = vec![f64::INFINITY; line_len];
    let mut sites = vec![0_usize; line_len];
    let mut boundaries = vec![0.0; line_len + 1];
    let mut nearest_axis_distances = vec![f64::INFINITY; mask.values.len()];

    let active_lines = if y_axis_dominates {
        let mut active_rows = vec![false; height];
        for (y, active_row) in active_rows.iter_mut().enumerate() {
            let row_start = y * width;
            for (x, input_value) in input_line[..width].iter_mut().enumerate() {
                *input_value = if mask.values[row_start + x] == 0 {
                    0.0
                } else {
                    f64::INFINITY
                };
            }
            *active_row = input_line[..width].iter().any(|value| value.is_finite());
            squared_distance_transform_1d(
                &input_line[..width],
                1.0,
                &mut output_line[..width],
                &mut sites[..width],
                &mut boundaries[..=width],
            );
            nearest_axis_distances[row_start..row_start + width]
                .copy_from_slice(&output_line[..width]);
        }
        active_rows
    } else {
        let mut active_columns = vec![false; width];
        for (x, active_column) in active_columns.iter_mut().enumerate() {
            for (y, input_value) in input_line[..height].iter_mut().enumerate() {
                *input_value = if mask.values[y * width + x] == 0 {
                    0.0
                } else {
                    f64::INFINITY
                };
            }
            *active_column = input_line[..height].iter().any(|value| value.is_finite());
            squared_distance_transform_1d(
                &input_line[..height],
                1.0,
                &mut output_line[..height],
                &mut sites[..height],
                &mut boundaries[..=height],
            );
            for y in 0..height {
                nearest_axis_distances[y * width + x] = output_line[y];
            }
        }
        active_columns
    };
    let (previous_line, next_line) = nearest_active_lines(&active_lines);

    for y in 0..height {
        for x in 0..width {
            let (line, position, small_spacing, large_spacing) = if y_axis_dominates {
                (&previous_line, y, spacing[0], spacing[1])
            } else {
                (&previous_line, x, spacing[1], spacing[0])
            };
            let next_position = if y_axis_dominates { y } else { x };
            let candidates = [line[position], next_line[next_position]];
            let nearest_offset = candidates
                .iter()
                .filter(|candidate| **candidate != usize::MAX)
                .map(|candidate| candidate.abs_diff(position))
                .min()
                .unwrap_or(usize::MAX);
            let mut best = f64::INFINITY;
            for candidate in candidates {
                if candidate == usize::MAX || candidate.abs_diff(position) != nearest_offset {
                    continue;
                }
                let (index, axis_distance) = if y_axis_dominates {
                    (
                        candidate * width + x,
                        (y.abs_diff(candidate) as f64) * large_spacing,
                    )
                } else {
                    (
                        y * width + candidate,
                        (x.abs_diff(candidate) as f64) * large_spacing,
                    )
                };
                let other_distance = nearest_axis_distances[index].sqrt() * small_spacing;
                best = best.min(axis_distance.hypot(other_distance));
            }
            output[y * width + x] = best;
        }
    }
}

fn nearest_active_lines(active: &[bool]) -> (Vec<usize>, Vec<usize>) {
    let mut previous = vec![usize::MAX; active.len()];
    let mut next = vec![usize::MAX; active.len()];
    let mut nearest = usize::MAX;
    for (index, is_active) in active.iter().copied().enumerate() {
        if is_active {
            nearest = index;
        }
        previous[index] = nearest;
    }
    nearest = usize::MAX;
    for index in (0..active.len()).rev() {
        if active[index] {
            nearest = index;
        }
        next[index] = nearest;
    }
    (previous, next)
}

/// Computes a distance transform from an explicit configuration.
pub fn distance_transform_with_config(
    mask: &BinaryMask,
    config: DistanceTransformConfig,
) -> Result<DistanceImage2d, ScienceError> {
    match config.metric {
        DistanceMetric::Euclidean => distance_transform_configured(mask, config),
    }
}

fn neighbors(
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    connectivity: Connectivity,
) -> Vec<(u32, u32)> {
    let mut result = Vec::with_capacity(8);
    for dy in -1i32..=1 {
        for dx in -1i32..=1 {
            if dx == 0 && dy == 0
                || matches!(connectivity, Connectivity::Four) && dx != 0 && dy != 0
            {
                continue;
            }
            let nx = x as i32 + dx;
            let ny = y as i32 + dy;
            if nx >= 0 && ny >= 0 && nx < width as i32 && ny < height as i32 {
                result.push((nx as u32, ny as u32));
            }
        }
    }
    result
}

#[inline]
fn for_each_neighbor(
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    connectivity: Connectivity,
    mut visit: impl FnMut(u32, u32),
) {
    for dy in -1_i32..=1 {
        for dx in -1_i32..=1 {
            if (dx == 0 && dy == 0) || (connectivity == Connectivity::Four && dx != 0 && dy != 0) {
                continue;
            }
            let nx = x as i32 + dx;
            let ny = y as i32 + dy;
            if nx >= 0 && ny >= 0 && nx < width as i32 && ny < height as i32 {
                visit(nx as u32, ny as u32);
            }
        }
    }
}
fn checked_len(width: u32, height: u32) -> Result<usize, ScienceError> {
    if width == 0 || height == 0 {
        return Err(ScienceError::EmptyExtent);
    }
    (width as usize)
        .checked_mul(height as usize)
        .ok_or(ScienceError::EmptyExtent)
}

/// A measurement row for one canonical object.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionRecord {
    /// Canonical nonzero region label.
    pub id: u32,
    /// Number of pixels belonging to the region.
    pub pixel_area: u64,
    /// Area in squared calibration units, when calibration is supplied.
    pub physical_area: Option<f64>,
    /// Mean pixel coordinates in `[x, y]` order.
    pub centroid: [f64; 2],
    /// Half-open bounding box `[min_x, min_y, max_x, max_y]` in pixel coordinates.
    pub bounds: [u32; 4],
    /// Number of exposed four-neighbour pixel edges.
    pub perimeter: f64,
    /// Pixel-space circularity `4π × area / perimeter²`, when the perimeter is nonzero.
    pub circularity: Option<f64>,
}

/// Supported S1 region-table columns in deterministic CSV order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegionColumn {
    /// Canonical region identifier.
    RegionId,
    /// Region area in pixels.
    PixelArea,
    /// Calibrated region area, when available.
    PhysicalArea,
    /// Horizontal pixel coordinate of the centroid.
    CentroidX,
    /// Vertical pixel coordinate of the centroid.
    CentroidY,
    /// Inclusive left edge of the pixel bounds.
    MinX,
    /// Inclusive top edge of the pixel bounds.
    MinY,
    /// Exclusive right edge of the pixel bounds.
    MaxX,
    /// Exclusive bottom edge of the pixel bounds.
    MaxY,
    /// Perimeter measured in exposed pixel edges.
    Perimeter,
    /// Dimensionless pixel-space circularity, when defined.
    Circularity,
}

/// Immutable schema for the S1 region table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionTableSchema {
    columns: Vec<RegionColumn>,
}

impl RegionTableSchema {
    /// Returns the canonical S1 schema.
    pub fn standard() -> Self {
        Self {
            columns: vec![
                RegionColumn::RegionId,
                RegionColumn::PixelArea,
                RegionColumn::PhysicalArea,
                RegionColumn::CentroidX,
                RegionColumn::CentroidY,
                RegionColumn::MinX,
                RegionColumn::MinY,
                RegionColumn::MaxX,
                RegionColumn::MaxY,
                RegionColumn::Perimeter,
                RegionColumn::Circularity,
            ],
        }
    }
    /// Returns columns in CSV order.
    pub fn columns(&self) -> &[RegionColumn] {
        &self.columns
    }
}

/// A typed scalar measurement value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MeasurementValue {
    /// An unsigned integer measurement.
    Integer(u64),
    /// A floating-point measurement.
    Real(f64),
    /// A measurement with no available value.
    Missing,
}

/// Unit attached to a measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeasurementUnit {
    /// A measurement expressed in pixels.
    Pixels,
    /// A measurement labeled with a physical unit.
    Physical(Unit),
    /// A dimensionless measurement.
    Unitless,
}

/// Integer bounding box in half-open pixel coordinates.
pub type BoundingBox = [u32; 4];
/// Floating point centroid in pixel coordinates.
pub type Centroid = [f64; 2];

/// Deterministic columnar region measurements.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionTable {
    records: Vec<RegionRecord>,
    calibration: Option<PhysicalCalibration>,
}

impl RegionTable {
    /// Measures canonical labels using optional physical calibration.
    pub fn from_labels(labels: &LabelImage, calibration: Option<PhysicalCalibration>) -> Self {
        let max_label = labels.labels.iter().copied().max().unwrap_or(0);
        let mut records = Vec::new();
        macro_rules! add_pixel {
            ($aggregate:expr, $index:expr, $id:expr) => {{
                let index = $index;
                let id = $id;
                let x = index as u32 % labels.width;
                let y = index as u32 / labels.width;
                let aggregate = $aggregate;
                aggregate.count += 1;
                aggregate.sum_x += x as f64;
                aggregate.sum_y += y as f64;
                aggregate.min_x = aggregate.min_x.min(x);
                aggregate.min_y = aggregate.min_y.min(y);
                aggregate.max_x = aggregate.max_x.max(x);
                aggregate.max_y = aggregate.max_y.max(y);
                aggregate.perimeter += u64::from(x == 0 || labels.labels[index - 1] != id)
                    + u64::from(x + 1 == labels.width || labels.labels[index + 1] != id)
                    + u64::from(y == 0 || labels.labels[index - labels.width as usize] != id)
                    + u64::from(
                        y + 1 == labels.height
                            || labels.labels[index + labels.width as usize] != id,
                    );
            }};
        }
        if max_label == 1 {
            let mut aggregate = RegionAggregate::new();
            for (index, &id) in labels.labels.iter().enumerate() {
                if id == 1 {
                    add_pixel!(&mut aggregate, index, id);
                }
            }
            if aggregate.count > 0 {
                records.push(region_record(1, aggregate, calibration));
            }
        } else if dense_region_labels_fit(
            max_label,
            labels.labels.len(),
            std::mem::size_of::<RegionAggregate>(),
        ) {
            let mut values: Vec<_> = std::iter::repeat_with(RegionAggregate::new)
                .take(max_label as usize + 1)
                .collect();
            for (index, &id) in labels.labels.iter().enumerate() {
                if id != 0 {
                    add_pixel!(&mut values[id as usize], index, id);
                }
            }
            records.extend(
                values
                    .into_iter()
                    .enumerate()
                    .filter_map(|(id, aggregate)| {
                        (aggregate.count > 0)
                            .then(|| region_record(id as u32, aggregate, calibration))
                    }),
            );
        } else {
            let mut values = HashMap::<u32, RegionAggregate>::new();
            for (index, &id) in labels.labels.iter().enumerate() {
                if id != 0 {
                    add_pixel!(
                        values.entry(id).or_insert_with(RegionAggregate::new),
                        index,
                        id
                    );
                }
            }
            records.extend(
                values
                    .into_iter()
                    .map(|(id, aggregate)| region_record(id, aggregate, calibration)),
            );
        }
        records.sort_unstable_by_key(|record| record.id);
        Self {
            records,
            calibration,
        }
    }
    /// Returns records ordered by canonical region ID.
    pub fn records(&self) -> &[RegionRecord] {
        &self.records
    }
    /// Serializes a stable CSV schema with a header and fixed decimal formatting.
    pub fn to_csv(&self) -> String {
        let mut csv = String::from(
            "region_id,pixel_area,physical_area,centroid_x,centroid_y,min_x,min_y,max_x,max_y,perimeter,circularity\n",
        );
        for record in &self.records {
            let physical = record
                .physical_area
                .map_or_else(|| "".to_string(), |value| format!("{value:.6}"));
            let circularity = record
                .circularity
                .map_or_else(|| "".to_string(), |value| format!("{value:.6}"));
            csv.push_str(&format!(
                "{},{},{},{:.6},{:.6},{},{},{},{},{:.6},{}\n",
                record.id,
                record.pixel_area,
                physical,
                record.centroid[0],
                record.centroid[1],
                record.bounds[0],
                record.bounds[1],
                record.bounds[2],
                record.bounds[3],
                record.perimeter,
                circularity
            ));
        }
        csv
    }
    /// Returns the calibration used for physical measurements.
    pub fn calibration(&self) -> Option<PhysicalCalibration> {
        self.calibration
    }

    /// Returns the immutable standard schema used by CSV serialization.
    pub fn schema(&self) -> RegionTableSchema {
        RegionTableSchema::standard()
    }
}

const DENSE_REGION_AGGREGATE_BUDGET_BYTES: usize = 32 * 1024 * 1024;

fn dense_region_labels_fit(max_label: u32, pixel_count: usize, aggregate_size: usize) -> bool {
    let slot_count = max_label as usize + 1;
    slot_count <= pixel_count.saturating_add(1)
        && slot_count.saturating_mul(aggregate_size) <= DENSE_REGION_AGGREGATE_BUDGET_BYTES
}

struct RegionAggregate {
    count: u64,
    sum_x: f64,
    sum_y: f64,
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
    perimeter: u64,
}

impl RegionAggregate {
    fn new() -> Self {
        Self {
            count: 0,
            sum_x: 0.0,
            sum_y: 0.0,
            min_x: u32::MAX,
            min_y: u32::MAX,
            max_x: 0,
            max_y: 0,
            perimeter: 0,
        }
    }
}

fn region_record(
    id: u32,
    aggregate: RegionAggregate,
    calibration: Option<PhysicalCalibration>,
) -> RegionRecord {
    let physical_area = calibration.map(|calibration| {
        aggregate.count as f64 * calibration.spacing[0] * calibration.spacing[1]
    });
    let perimeter = aggregate.perimeter as f64;
    let circularity = (perimeter > 0.0)
        .then(|| 4.0 * std::f64::consts::PI * aggregate.count as f64 / (perimeter * perimeter));
    RegionRecord {
        id,
        pixel_area: aggregate.count,
        physical_area,
        centroid: [
            aggregate.sum_x / aggregate.count as f64,
            aggregate.sum_y / aggregate.count as f64,
        ],
        bounds: [
            aggregate.min_x,
            aggregate.min_y,
            aggregate.max_x + 1,
            aggregate.max_y + 1,
        ],
        perimeter,
        circularity,
    }
}

/// Converts a calibration to a physical area for a pixel count.
pub fn physical_area(pixel_count: u64, calibration: Option<PhysicalCalibration>) -> Option<f64> {
    calibration.map(|value| pixel_count as f64 * value.spacing[0] * value.spacing[1])
}

/// Fills background regions disconnected from the image boundary using four-connectivity.
///
/// This is an explicit host operation on the mask; GPU results must be read back first.
/// Exterior background remains unchanged, including components touching an image edge.
pub fn fill_holes(mask: &BinaryMask) -> BinaryMask {
    let mut exterior = vec![false; mask.values.len()];
    let mut queue = std::collections::VecDeque::new();
    for y in 0..mask.height {
        for x in 0..mask.width {
            if x != 0 && y != 0 && x + 1 != mask.width && y + 1 != mask.height {
                continue;
            }
            let index = (y * mask.width + x) as usize;
            if mask.values[index] == 0 && !exterior[index] {
                exterior[index] = true;
                queue.push_back((x, y));
            }
        }
    }
    while let Some((x, y)) = queue.pop_front() {
        for (nx, ny) in neighbors(x, y, mask.width, mask.height, Connectivity::Four) {
            let index = (ny * mask.width + nx) as usize;
            if mask.values[index] == 0 && !exterior[index] {
                exterior[index] = true;
                queue.push_back((nx, ny));
            }
        }
    }
    BinaryMask {
        width: mask.width,
        height: mask.height,
        values: exterior
            .into_iter()
            .map(|outside| u8::from(!outside))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn components_are_canonical_and_connectivity_is_explicit() {
        let mask = BinaryMask::new(3, 3, vec![1, 0, 1, 0, 1, 0, 1, 0, 1]).unwrap();
        assert_eq!(
            connected_components(&mask, Connectivity::Four)
                .unwrap()
                .labels(),
            &[1, 0, 2, 0, 3, 0, 4, 0, 5]
        );
        assert_eq!(
            connected_components(&mask, Connectivity::Eight)
                .unwrap()
                .labels(),
            &[1, 0, 1, 0, 1, 0, 1, 0, 1]
        );
    }
    #[test]
    fn distance_uses_anisotropic_spacing() {
        let mask = BinaryMask::new(3, 1, vec![1, 1, 0]).unwrap();
        let distance = distance_transform(&mask, [2.0, 1.0]).unwrap();
        assert_eq!(distance.values(), [4.0, 2.0, 0.0]);
    }
    #[test]
    fn region_table_has_physical_measurements_and_stable_csv() {
        let labels = LabelImage::new(2, 2, vec![1, 1, 0, 2]).unwrap();
        let calibration =
            PhysicalCalibration::new([0.5, 2.0, 1.0], [0.0; 3], Unit::Micrometer).unwrap();
        let table = RegionTable::from_labels(&labels, Some(calibration));
        assert_eq!(table.records()[0].pixel_area, 2);
        assert_eq!(table.records()[0].physical_area, Some(2.0));
        assert!(
            table
                .to_csv()
                .starts_with("region_id,pixel_area,physical_area")
        );
        assert_eq!(table.records()[1].perimeter, 4.0);
    }

    #[test]
    fn boundaries_include_image_edges() {
        let labels = LabelImage::new(1, 1, vec![1]).unwrap();
        assert_eq!(labels.boundaries().values(), &[1]);
    }

    #[test]
    fn region_perimeter_counts_shared_edges_once() {
        let labels = LabelImage::new(2, 2, vec![1, 1, 0, 0]).unwrap();
        let table = RegionTable::from_labels(&labels, None);

        assert_eq!(table.records()[0].perimeter, 6.0);
    }
}
