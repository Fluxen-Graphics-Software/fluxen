//! Deterministic CPU references for image statistics and marker-based segmentation.

use std::{collections::BTreeMap, collections::VecDeque, fmt};

mod scopes;
pub use scopes::{
    ScopeConfig, ScopeDomain, ScopeError, ScopeTrace, Scopes, Vectorscope, scopes_rgba8,
    scopes_rgba32f,
};

/// Selects the numeric domain used before histogram binning or brightness measurement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HistogramDomain {
    /// Uses channel values exactly as encoded by the caller.
    #[default]
    Encoded,
    /// Decodes channels with the extended sRGB transfer function before measurement.
    LinearLight,
}

/// Selects how samples outside the configured histogram range are represented.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutOfRangePolicy {
    /// Counts out-of-range samples in dedicated underflow and overflow counters.
    #[default]
    Separate,
    /// Clamps out-of-range samples into the first or last histogram bin.
    Clamp,
}

/// A finite half-open histogram range whose upper endpoint belongs to the final bin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistogramRange {
    /// Smallest in-range sample.
    pub min: f32,
    /// Largest in-range sample.
    pub max: f32,
    /// Handling for samples outside `min..=max`.
    pub out_of_range: OutOfRangePolicy,
}

impl HistogramRange {
    /// Returns the normalized `[0, 1]` range with separate overflow accounting.
    pub const fn normalized() -> Self {
        Self {
            min: 0.0,
            max: 1.0,
            out_of_range: OutOfRangePolicy::Separate,
        }
    }

    /// Creates a validated explicit range.
    pub fn new(
        min: f32,
        max: f32,
        out_of_range: OutOfRangePolicy,
    ) -> Result<Self, StatisticsError> {
        if !min.is_finite() || !max.is_finite() || min >= max {
            return Err(StatisticsError::InvalidHistogramRange);
        }
        Ok(Self {
            min,
            max,
            out_of_range,
        })
    }
}

/// Selects which pixels contribute to image statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HistogramAlphaPolicy {
    /// Includes every pixel regardless of alpha.
    #[default]
    IncludeAll,
    /// Excludes pixels whose alpha channel is exactly zero.
    ExcludeTransparent,
}

/// Validated histogram settings shared by brightness and RGB measurements.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistogramConfig {
    /// Number of equally sized bins.
    pub bins: usize,
    /// Numeric domain used for RGB samples.
    pub domain: HistogramDomain,
    /// Value range and overflow handling.
    pub range: HistogramRange,
    /// Alpha inclusion policy.
    pub alpha: HistogramAlphaPolicy,
}

impl HistogramConfig {
    /// Creates validated histogram settings.
    pub fn new(
        bins: usize,
        domain: HistogramDomain,
        range: HistogramRange,
        alpha: HistogramAlphaPolicy,
    ) -> Result<Self, StatisticsError> {
        if bins == 0 {
            return Err(StatisticsError::ZeroBins);
        }
        HistogramRange::new(range.min, range.max, range.out_of_range)?;
        Ok(Self {
            bins,
            domain,
            range,
            alpha,
        })
    }
}

/// Histogram bins and explicit accounting for every rejected sample.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Histogram {
    /// In-range or clamped sample counts.
    pub bins: Vec<u64>,
    /// Samples below the configured range when overflow is separate.
    pub underflow: u64,
    /// Samples above the configured range when overflow is separate.
    pub overflow: u64,
    /// NaN and infinite samples.
    pub non_finite: u64,
    /// Pixels omitted by the alpha policy.
    pub excluded_by_alpha: u64,
}

impl Histogram {
    /// Returns the number of samples represented by bins.
    pub fn binned_samples(&self) -> u64 {
        self.bins.iter().sum()
    }

    /// Returns the number of observed samples, including rejected samples.
    pub fn observed_samples(&self) -> u64 {
        self.binned_samples()
            + self.underflow
            + self.overflow
            + self.non_finite
            + self.excluded_by_alpha
    }
}

/// Per-channel RGB histogram results using one shared configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbHistograms {
    /// Red-channel histogram.
    pub red: Histogram,
    /// Green-channel histogram.
    pub green: Histogram,
    /// Blue-channel histogram.
    pub blue: Histogram,
}

/// A validated lower and upper percentile pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PercentileRange {
    /// Lower percentile in `[0, 1)`.
    pub low: f32,
    /// Upper percentile in `(0, 1]`.
    pub high: f32,
}

impl PercentileRange {
    /// Creates percentile cutoffs with `low < high`.
    pub fn new(low: f32, high: f32) -> Result<Self, StatisticsError> {
        if !low.is_finite()
            || !high.is_finite()
            || !(0.0..=1.0).contains(&low)
            || !(0.0..=1.0).contains(&high)
            || low >= high
        {
            return Err(StatisticsError::InvalidPercentiles);
        }
        Ok(Self { low, high })
    }
}

/// Settings for per-channel automatic levels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoLevelsConfig {
    /// Shadow and highlight percentiles retained by the transform.
    pub percentiles: PercentileRange,
    /// Alpha inclusion policy used while estimating channel ranges.
    pub alpha: HistogramAlphaPolicy,
}

/// Four- or eight-connected neighborhoods for binary watershed propagation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WatershedConnectivity {
    /// Uses horizontal and vertical neighbors.
    #[default]
    Four,
    /// Also uses diagonal neighbors.
    Eight,
}

/// Bounded execution settings for marker-based binary watershed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryWatershedOptions {
    /// Maximum geodesic distance explored from each marker.
    pub max_iterations: u32,
    /// Pixel connectivity used by the foreground topology.
    pub connectivity: WatershedConnectivity,
}

impl BinaryWatershedOptions {
    /// Creates options with a positive iteration bound.
    pub fn new(
        max_iterations: u32,
        connectivity: WatershedConnectivity,
    ) -> Result<Self, StatisticsError> {
        if max_iterations == 0 {
            return Err(StatisticsError::InvalidIterationLimit);
        }
        Ok(Self {
            max_iterations,
            connectivity,
        })
    }
}

/// An explicit output state for one binary watershed pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryWatershedLabel {
    /// The input pixel is outside the binary foreground.
    Background,
    /// The pixel belongs to the basin identified by this non-zero marker label.
    Basin(u32),
    /// Two or more differently labelled markers reach the pixel at equal distance.
    Boundary,
    /// No marker reached this foreground pixel within the iteration bound.
    Unreached,
}

/// Result of a bounded marker-based binary watershed operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryWatershedResult {
    /// Row-major explicit pixel labels.
    pub labels: Vec<BinaryWatershedLabel>,
    /// Largest propagation distance explored.
    pub iterations: u32,
    /// Whether every foreground pixel was reached within the configured bound.
    pub converged: bool,
}

/// Errors returned by image statistics and segmentation references.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StatisticsError {
    /// Image dimensions must both be non-zero.
    ZeroExtent,
    /// The declared image size cannot be represented by the host.
    ImageTooLarge,
    /// The input length does not match the declared image dimensions.
    InputLength {
        /// Required input length in elements of the affected slice.
        expected: usize,
        /// Actual input length in elements of the affected slice.
        actual: usize,
    },
    /// A histogram must have at least one bin.
    ZeroBins,
    /// A histogram range must contain two ordered finite endpoints.
    InvalidHistogramRange,
    /// Percentiles must be finite, normalized, and strictly ordered.
    InvalidPercentiles,
    /// A brightness target must be finite and non-negative.
    InvalidTargetBrightness,
    /// Brightness cannot be aligned because the measured source is black or empty.
    NoMeasurableBrightness,
    /// A brightness operation received a non-finite RGB channel.
    NonFinitePixel {
        /// Row-major index of the pixel containing a non-finite RGB component.
        index: usize,
    },
    /// Watershed iteration limits must be positive.
    InvalidIterationLimit,
    /// A watershed marker uses the reserved maximum label.
    ReservedMarkerLabel,
    /// A non-zero marker lies outside the binary foreground.
    MarkerOnBackground {
        /// Row-major pixel index of the marker outside the foreground.
        index: usize,
    },
    /// At least one non-zero marker is required.
    NoMarkers,
}

impl fmt::Display for StatisticsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroExtent => formatter.write_str("image dimensions must be non-zero"),
            Self::ImageTooLarge => formatter.write_str("image dimensions exceed host limits"),
            Self::InputLength { expected, actual } => {
                write!(formatter, "expected {expected} samples, received {actual}")
            }
            Self::ZeroBins => formatter.write_str("histogram bin count must be positive"),
            Self::InvalidHistogramRange => {
                formatter.write_str("histogram range must have ordered finite endpoints")
            }
            Self::InvalidPercentiles => {
                formatter.write_str("percentiles must be normalized and strictly ordered")
            }
            Self::InvalidTargetBrightness => {
                formatter.write_str("target brightness must be finite and non-negative")
            }
            Self::NoMeasurableBrightness => {
                formatter.write_str("image has no positive measurable brightness")
            }
            Self::NonFinitePixel { index } => {
                write!(formatter, "pixel {index} contains a non-finite RGB channel")
            }
            Self::InvalidIterationLimit => {
                formatter.write_str("watershed iteration limit must be positive")
            }
            Self::ReservedMarkerLabel => {
                formatter.write_str("u32::MAX is reserved and cannot be a marker label")
            }
            Self::MarkerOnBackground { index } => {
                write!(formatter, "marker at index {index} lies on background")
            }
            Self::NoMarkers => formatter.write_str("watershed requires a non-zero marker"),
        }
    }
}

impl std::error::Error for StatisticsError {}

/// Absolute byte error between two equal-extent straight RGBA8 rasters.
#[derive(Clone, Debug, PartialEq)]
pub struct Rgba8Comparison {
    /// One maximum absolute RGBA component difference per pixel in row order.
    pub difference: Vec<u8>,
    /// Number of pixels with at least one changed component.
    pub changed_pixels: u64,
    /// Largest absolute component difference in byte units.
    pub peak: u8,
    /// Exact sum of absolute differences across all four channels.
    pub absolute_sum: u64,
    /// Absolute sum divided by four times the pixel count, in byte units.
    pub mean_absolute: f64,
}

/// Compare two packed RGBA8 previews before any display-channel selection.
///
/// Include alpha and hidden RGB. No transfer, weighting or premultiplication
/// is applied. The output is an unscaled one-byte difference image.
///
/// # Errors
/// Rejects zero dimensions, invalid input lengths or an unrepresentable size
/// or error sum.
pub fn compare_rgba8(
    a: &[u8],
    b: &[u8],
    width: u32,
    height: u32,
) -> Result<Rgba8Comparison, StatisticsError> {
    let a = raw_rgba8_pixels(a, width, height)?;
    let b = raw_rgba8_pixels(b, width, height)?;
    let mut difference = Vec::new();
    difference
        .try_reserve_exact(a.len())
        .map_err(|_| StatisticsError::ImageTooLarge)?;
    let mut changed_pixels = 0;
    let mut peak = 0;
    let mut absolute_sum = 0_u64;
    for (left, right) in a.iter().zip(b) {
        let mut maximum = 0;
        for (&x, &y) in left.iter().zip(right) {
            let delta = x.abs_diff(y);
            maximum = maximum.max(delta);
            absolute_sum = absolute_sum
                .checked_add(u64::from(delta))
                .ok_or(StatisticsError::ImageTooLarge)?;
        }
        changed_pixels += u64::from(maximum != 0);
        peak = peak.max(maximum);
        difference.push(maximum);
    }
    Ok(Rgba8Comparison {
        difference,
        changed_pixels,
        peak,
        absolute_sum,
        mean_absolute: absolute_sum as f64 / (a.len() as f64 * 4.),
    })
}

/// Borrow a tightly packed RGBA8 raster as top-to-bottom rows of stored pixels.
///
/// # Errors
///
/// Reject zero dimensions, overflowing byte counts and any length other than
/// width times height times four.
pub fn raw_rgba8_pixels(
    input: &[u8],
    width: u32,
    height: u32,
) -> Result<&[[u8; 4]], StatisticsError> {
    validate_rgba8(input, width, height)
}

/// Read the original RGBA bytes at a top-left, zero-based pixel coordinate.
///
/// Returns None for an invalid raster or an out-of-bounds coordinate.
/// No conversion, premultiplication or alpha filtering is performed.
pub fn raw_rgba8_pixel(input: &[u8], width: u32, height: u32, x: u32, y: u32) -> Option<[u8; 4]> {
    let pixels = raw_rgba8_pixels(input, width, height).ok()?;
    if x >= width || y >= height {
        return None;
    }
    pixels
        .get(y as usize * width as usize + x as usize)
        .copied()
}

/// Iterate the requested component in storage order without allocation.
///
/// Includes RGB under zero alpha. Alpha is returned as its stored byte.
pub fn raw_rgba8_channel(
    pixels: &[[u8; 4]],
    channel: super::RgbaChannel,
) -> impl ExactSizeIterator<Item = u8> + '_ {
    let index = channel.index() as usize;
    pixels.iter().map(move |pixel| pixel[index])
}

/// Count exact stored byte values in four 256-bin tables, ordered R, G, B, A.
///
/// Each pixel contributes once per channel, including hidden RGB. An empty
/// slice yields four zero tables. There is no transfer or alpha conversion.
///
/// # Errors
///
/// Returns [StatisticsError::ImageTooLarge] if the pixel count exceeds
/// the capacity of a single u32 bin.
pub fn raw_rgba8_histogram(pixels: &[[u8; 4]]) -> Result<[[u32; 256]; 4], StatisticsError> {
    if u32::try_from(pixels.len()).is_err() {
        return Err(StatisticsError::ImageTooLarge);
    }
    let mut bins = [[0u32; 256]; 4];
    for pixel in pixels {
        for (channel, &value) in bins.iter_mut().zip(pixel) {
            channel[usize::from(value)] += 1;
        }
    }
    Ok(bins)
}

/// Computes a Rec. 709 brightness histogram from tightly packed RGBA8 pixels.
pub fn brightness_histogram_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: HistogramConfig,
) -> Result<Histogram, StatisticsError> {
    let pixels = validate_rgba8(input, width, height)?;
    validate_histogram_config(config)?;
    let mut histogram = empty_histogram(config.bins);
    for pixel in pixels {
        if excludes_pixel(config.alpha, pixel[3] == 0) {
            histogram.excluded_by_alpha += 1;
            continue;
        }
        let rgb = [
            transform_domain(pixel[0] as f32 / 255.0, config.domain),
            transform_domain(pixel[1] as f32 / 255.0, config.domain),
            transform_domain(pixel[2] as f32 / 255.0, config.domain),
        ];
        record_sample(&mut histogram, luminance(rgb), config);
    }
    Ok(histogram)
}

/// Computes independent RGB histograms from tightly packed RGBA8 pixels.
pub fn rgb_histograms_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: HistogramConfig,
) -> Result<RgbHistograms, StatisticsError> {
    let pixels = validate_rgba8(input, width, height)?;
    validate_histogram_config(config)?;
    let mut result = RgbHistograms {
        red: empty_histogram(config.bins),
        green: empty_histogram(config.bins),
        blue: empty_histogram(config.bins),
    };
    for pixel in pixels {
        if excludes_pixel(config.alpha, pixel[3] == 0) {
            result.red.excluded_by_alpha += 1;
            result.green.excluded_by_alpha += 1;
            result.blue.excluded_by_alpha += 1;
            continue;
        }
        record_sample(
            &mut result.red,
            transform_domain(pixel[0] as f32 / 255.0, config.domain),
            config,
        );
        record_sample(
            &mut result.green,
            transform_domain(pixel[1] as f32 / 255.0, config.domain),
            config,
        );
        record_sample(
            &mut result.blue,
            transform_domain(pixel[2] as f32 / 255.0, config.domain),
            config,
        );
    }
    Ok(result)
}

/// Computes a Rec. 709 brightness histogram from row-major RGBA32Float samples.
pub fn brightness_histogram_rgba32f(
    input: &[[f32; 4]],
    width: u32,
    height: u32,
    config: HistogramConfig,
) -> Result<Histogram, StatisticsError> {
    validate_rgba32f(input, width, height)?;
    validate_histogram_config(config)?;
    let mut histogram = empty_histogram(config.bins);
    for pixel in input {
        if excludes_pixel(config.alpha, pixel[3] == 0.0) {
            histogram.excluded_by_alpha += 1;
            continue;
        }
        let rgb = [
            transform_domain(pixel[0], config.domain),
            transform_domain(pixel[1], config.domain),
            transform_domain(pixel[2], config.domain),
        ];
        record_sample(&mut histogram, luminance(rgb), config);
    }
    Ok(histogram)
}

/// Equalizes encoded brightness while preserving alpha and approximate RGB chroma ratios.
pub fn equalize_brightness_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    alpha: HistogramAlphaPolicy,
) -> Result<Vec<u8>, StatisticsError> {
    let pixels = validate_rgba8(input, width, height)?;
    let config = normalized_rgba8_config(alpha)?;
    let histogram = brightness_histogram_rgba8(input, width, height, config)?;
    let lut = equalization_lut(&histogram);
    let mut output = input.to_vec();
    for (index, pixel) in pixels.iter().enumerate() {
        if excludes_pixel(alpha, pixel[3] == 0) {
            continue;
        }
        let rgb = normalized_rgb(pixel);
        let source_luminance = luminance(rgb);
        let mapped = lut[(source_luminance * 255.0).round() as usize] as f32 / 255.0;
        let mapped_rgb = remap_luminance(rgb, source_luminance, mapped);
        write_rgb8(&mut output[index * 4..index * 4 + 3], mapped_rgb);
    }
    Ok(output)
}

/// Equalizes encoded red, green, and blue channels independently while preserving alpha.
pub fn equalize_rgb_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    alpha: HistogramAlphaPolicy,
) -> Result<Vec<u8>, StatisticsError> {
    let pixels = validate_rgba8(input, width, height)?;
    let histograms = rgb_histograms_rgba8(input, width, height, normalized_rgba8_config(alpha)?)?;
    let red = equalization_lut(&histograms.red);
    let green = equalization_lut(&histograms.green);
    let blue = equalization_lut(&histograms.blue);
    let mut output = input.to_vec();
    for (index, pixel) in pixels.iter().enumerate() {
        if excludes_pixel(alpha, pixel[3] == 0) {
            continue;
        }
        output[index * 4] = red[pixel[0] as usize];
        output[index * 4 + 1] = green[pixel[1] as usize];
        output[index * 4 + 2] = blue[pixel[2] as usize];
    }
    Ok(output)
}

/// Applies percentile-based automatic levels independently to RGB channels.
pub fn auto_levels_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    config: AutoLevelsConfig,
) -> Result<Vec<u8>, StatisticsError> {
    validate_percentiles(config.percentiles)?;
    let pixels = validate_rgba8(input, width, height)?;
    let histograms =
        rgb_histograms_rgba8(input, width, height, normalized_rgba8_config(config.alpha)?)?;
    let ranges = [
        percentile_bounds(&histograms.red, config.percentiles),
        percentile_bounds(&histograms.green, config.percentiles),
        percentile_bounds(&histograms.blue, config.percentiles),
    ];
    let mut output = input.to_vec();
    for (index, pixel) in pixels.iter().enumerate() {
        if excludes_pixel(config.alpha, pixel[3] == 0) {
            continue;
        }
        for channel in 0..3 {
            output[index * 4 + channel] = stretch_u8(pixel[channel], ranges[channel]);
        }
    }
    Ok(output)
}

/// Applies one percentile-derived contrast range to all RGB channels.
pub fn auto_contrast_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    percentiles: PercentileRange,
    alpha: HistogramAlphaPolicy,
) -> Result<Vec<u8>, StatisticsError> {
    validate_percentiles(percentiles)?;
    let pixels = validate_rgba8(input, width, height)?;
    let histogram =
        brightness_histogram_rgba8(input, width, height, normalized_rgba8_config(alpha)?)?;
    let range = percentile_bounds(&histogram, percentiles);
    let mut output = input.to_vec();
    for (index, pixel) in pixels.iter().enumerate() {
        if excludes_pixel(alpha, pixel[3] == 0) {
            continue;
        }
        for channel in 0..3 {
            output[index * 4 + channel] = stretch_u8(pixel[channel], range);
        }
    }
    Ok(output)
}

/// Scales RGBA8 brightness toward a target mean in the selected domain.
pub fn align_brightness_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    target_mean: f32,
    domain: HistogramDomain,
    alpha: HistogramAlphaPolicy,
) -> Result<Vec<u8>, StatisticsError> {
    validate_target(target_mean)?;
    let pixels = validate_rgba8(input, width, height)?;
    let mean = mean_brightness_rgba8(pixels, domain, alpha)?;
    let scale = target_mean / mean;
    let mut output = input.to_vec();
    for (index, pixel) in pixels.iter().enumerate() {
        if excludes_pixel(alpha, pixel[3] == 0) {
            continue;
        }
        let transformed = normalized_rgb(pixel).map(|value| transform_domain(value, domain));
        let encoded = transformed.map(|value| inverse_transform_domain(value * scale, domain));
        write_rgb8(&mut output[index * 4..index * 4 + 3], encoded);
    }
    Ok(output)
}

/// Scales float RGB brightness without clamping HDR or negative finite values.
pub fn align_brightness_rgba32f(
    input: &[[f32; 4]],
    width: u32,
    height: u32,
    target_mean: f32,
    domain: HistogramDomain,
    alpha: HistogramAlphaPolicy,
) -> Result<Vec<[f32; 4]>, StatisticsError> {
    validate_target(target_mean)?;
    validate_rgba32f(input, width, height)?;
    let mut sum = 0.0_f64;
    let mut count = 0_u64;
    for (index, pixel) in input.iter().enumerate() {
        if excludes_pixel(alpha, pixel[3] == 0.0) {
            continue;
        }
        if pixel[..3].iter().any(|value| !value.is_finite()) {
            return Err(StatisticsError::NonFinitePixel { index });
        }
        sum += luminance([
            transform_domain(pixel[0], domain),
            transform_domain(pixel[1], domain),
            transform_domain(pixel[2], domain),
        ]) as f64;
        count += 1;
    }
    let mean = checked_mean(sum, count)?;
    let scale = target_mean / mean;
    let mut output = input.to_vec();
    for (index, pixel) in output.iter_mut().enumerate() {
        if excludes_pixel(alpha, pixel[3] == 0.0) {
            continue;
        }
        for channel in &mut pixel[..3] {
            *channel = inverse_transform_domain(transform_domain(*channel, domain) * scale, domain);
        }
        debug_assert!(
            pixel[..3].iter().all(|value| value.is_finite()),
            "pixel {index}"
        );
    }
    Ok(output)
}

/// Partitions binary foreground by nearest marker under a bounded geodesic distance.
///
/// `mask` uses zero for background and any non-zero value for foreground. `markers` uses zero
/// for unseeded pixels and labels in `1..u32::MAX` for seeds. Equal-distance ties between
/// different marker labels become [`BinaryWatershedLabel::Boundary`].
pub fn binary_watershed(
    mask: &[u8],
    markers: &[u32],
    width: u32,
    height: u32,
    options: BinaryWatershedOptions,
) -> Result<BinaryWatershedResult, StatisticsError> {
    let pixel_count = checked_pixel_count(width, height)?;
    validate_length(mask.len(), pixel_count)?;
    validate_length(markers.len(), pixel_count)?;
    if options.max_iterations == 0 {
        return Err(StatisticsError::InvalidIterationLimit);
    }

    let mut seeds = BTreeMap::<u32, Vec<usize>>::new();
    for (index, &label) in markers.iter().enumerate() {
        if label == 0 {
            continue;
        }
        if label == u32::MAX {
            return Err(StatisticsError::ReservedMarkerLabel);
        }
        if mask[index] == 0 {
            return Err(StatisticsError::MarkerOnBackground { index });
        }
        seeds.entry(label).or_default().push(index);
    }
    if seeds.is_empty() {
        return Err(StatisticsError::NoMarkers);
    }

    let mut best_distance = vec![u32::MAX; pixel_count];
    let mut best_label = vec![0_u32; pixel_count];
    let mut tied = vec![false; pixel_count];
    let mut iterations = 0;

    for (label, label_seeds) in seeds {
        let mut distances = vec![u32::MAX; pixel_count];
        let mut queue = VecDeque::new();
        for seed in label_seeds {
            distances[seed] = 0;
            queue.push_back(seed);
        }
        while let Some(index) = queue.pop_front() {
            let distance = distances[index];
            iterations = iterations.max(distance);
            update_watershed_candidate(
                index,
                label,
                distance,
                &mut best_distance,
                &mut best_label,
                &mut tied,
            );
            if distance == options.max_iterations {
                continue;
            }
            for_each_neighbor(index, width, height, options.connectivity, |neighbor| {
                if mask[neighbor] != 0 && distances[neighbor] == u32::MAX {
                    distances[neighbor] = distance + 1;
                    queue.push_back(neighbor);
                }
            });
        }
    }

    let labels = mask
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            if value == 0 {
                BinaryWatershedLabel::Background
            } else if best_distance[index] == u32::MAX {
                BinaryWatershedLabel::Unreached
            } else if tied[index] {
                BinaryWatershedLabel::Boundary
            } else {
                BinaryWatershedLabel::Basin(best_label[index])
            }
        })
        .collect::<Vec<_>>();
    let converged = labels
        .iter()
        .all(|label| *label != BinaryWatershedLabel::Unreached);

    Ok(BinaryWatershedResult {
        labels,
        iterations,
        converged,
    })
}

fn checked_pixel_count(width: u32, height: u32) -> Result<usize, StatisticsError> {
    if width == 0 || height == 0 {
        return Err(StatisticsError::ZeroExtent);
    }
    (width as usize)
        .checked_mul(height as usize)
        .ok_or(StatisticsError::ImageTooLarge)
}

fn validate_length(actual: usize, expected: usize) -> Result<(), StatisticsError> {
    if actual != expected {
        return Err(StatisticsError::InputLength { expected, actual });
    }
    Ok(())
}

fn validate_rgba8(input: &[u8], width: u32, height: u32) -> Result<&[[u8; 4]], StatisticsError> {
    let pixel_count = checked_pixel_count(width, height)?;
    let expected = pixel_count
        .checked_mul(4)
        .ok_or(StatisticsError::ImageTooLarge)?;
    validate_length(input.len(), expected)?;
    let (pixels, remainder) = input.as_chunks::<4>();
    debug_assert!(remainder.is_empty());
    Ok(pixels)
}

fn validate_rgba32f(input: &[[f32; 4]], width: u32, height: u32) -> Result<(), StatisticsError> {
    validate_length(input.len(), checked_pixel_count(width, height)?)
}

fn validate_histogram_config(config: HistogramConfig) -> Result<(), StatisticsError> {
    HistogramConfig::new(config.bins, config.domain, config.range, config.alpha).map(|_| ())
}

fn validate_percentiles(percentiles: PercentileRange) -> Result<(), StatisticsError> {
    PercentileRange::new(percentiles.low, percentiles.high).map(|_| ())
}

fn validate_target(target: f32) -> Result<(), StatisticsError> {
    if !target.is_finite() || target < 0.0 {
        return Err(StatisticsError::InvalidTargetBrightness);
    }
    Ok(())
}

fn normalized_rgba8_config(
    alpha: HistogramAlphaPolicy,
) -> Result<HistogramConfig, StatisticsError> {
    HistogramConfig::new(
        256,
        HistogramDomain::Encoded,
        HistogramRange::normalized(),
        alpha,
    )
}

fn empty_histogram(bins: usize) -> Histogram {
    Histogram {
        bins: vec![0; bins],
        underflow: 0,
        overflow: 0,
        non_finite: 0,
        excluded_by_alpha: 0,
    }
}

fn excludes_pixel(policy: HistogramAlphaPolicy, transparent: bool) -> bool {
    policy == HistogramAlphaPolicy::ExcludeTransparent && transparent
}

fn normalized_rgb(pixel: &[u8; 4]) -> [f32; 3] {
    [
        pixel[0] as f32 / 255.0,
        pixel[1] as f32 / 255.0,
        pixel[2] as f32 / 255.0,
    ]
}

fn luminance(rgb: [f32; 3]) -> f32 {
    rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722
}

fn transform_domain(value: f32, domain: HistogramDomain) -> f32 {
    match domain {
        HistogramDomain::Encoded => value,
        HistogramDomain::LinearLight => {
            if value <= 0.04045 {
                value / 12.92
            } else {
                ((value + 0.055) / 1.055).powf(2.4)
            }
        }
    }
}

fn inverse_transform_domain(value: f32, domain: HistogramDomain) -> f32 {
    match domain {
        HistogramDomain::Encoded => value,
        HistogramDomain::LinearLight => {
            if value <= 0.003_130_8 {
                value * 12.92
            } else {
                1.055 * value.powf(1.0 / 2.4) - 0.055
            }
        }
    }
}

fn record_sample(histogram: &mut Histogram, sample: f32, config: HistogramConfig) {
    if !sample.is_finite() {
        histogram.non_finite += 1;
        return;
    }
    if sample < config.range.min {
        match config.range.out_of_range {
            OutOfRangePolicy::Separate => histogram.underflow += 1,
            OutOfRangePolicy::Clamp => histogram.bins[0] += 1,
        }
        return;
    }
    if sample > config.range.max {
        match config.range.out_of_range {
            OutOfRangePolicy::Separate => histogram.overflow += 1,
            OutOfRangePolicy::Clamp => histogram.bins[config.bins - 1] += 1,
        }
        return;
    }
    let normalized = (sample - config.range.min) / (config.range.max - config.range.min);
    let bin = ((normalized * config.bins as f32).floor() as usize).min(config.bins - 1);
    histogram.bins[bin] += 1;
}

fn equalization_lut(histogram: &Histogram) -> [u8; 256] {
    let mut lut = std::array::from_fn(|index| index as u8);
    let total = histogram.binned_samples();
    let Some(first_nonzero) = histogram.bins.iter().position(|&count| count != 0) else {
        return lut;
    };
    let cdf_min = histogram.bins[first_nonzero];
    if total == cdf_min {
        return lut;
    }
    let mut cumulative = 0_u64;
    for (index, &count) in histogram.bins.iter().enumerate().take(256) {
        cumulative += count;
        let mapped = (cumulative.saturating_sub(cdf_min)) as f64 / (total - cdf_min) as f64;
        lut[index] = (mapped * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    lut
}

fn remap_luminance(rgb: [f32; 3], source: f32, target: f32) -> [f32; 3] {
    if source > f32::EPSILON {
        rgb.map(|channel| channel * target / source)
    } else {
        [target; 3]
    }
}

fn write_rgb8(output: &mut [u8], rgb: [f32; 3]) {
    for (destination, value) in output.iter_mut().zip(rgb) {
        *destination = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
}

fn percentile_bounds(histogram: &Histogram, percentiles: PercentileRange) -> (u8, u8) {
    (
        percentile_bin(histogram, percentiles.low),
        percentile_bin(histogram, percentiles.high),
    )
}

fn percentile_bin(histogram: &Histogram, percentile: f32) -> u8 {
    let total = histogram.binned_samples();
    if total == 0 {
        return 0;
    }
    let rank = (percentile as f64 * (total - 1) as f64).floor() as u64;
    let mut cumulative = 0;
    for (index, &count) in histogram.bins.iter().enumerate() {
        cumulative += count;
        if cumulative > rank {
            return index.min(255) as u8;
        }
    }
    255
}

fn stretch_u8(value: u8, range: (u8, u8)) -> u8 {
    let (black, white) = range;
    if black >= white {
        return value;
    }
    (((value.saturating_sub(black)) as f32 / (white - black) as f32) * 255.0)
        .round()
        .clamp(0.0, 255.0) as u8
}

fn mean_brightness_rgba8(
    pixels: &[[u8; 4]],
    domain: HistogramDomain,
    alpha: HistogramAlphaPolicy,
) -> Result<f32, StatisticsError> {
    let mut sum = 0.0_f64;
    let mut count = 0_u64;
    for pixel in pixels {
        if excludes_pixel(alpha, pixel[3] == 0) {
            continue;
        }
        sum += luminance(normalized_rgb(pixel).map(|value| transform_domain(value, domain))) as f64;
        count += 1;
    }
    checked_mean(sum, count)
}

fn checked_mean(sum: f64, count: u64) -> Result<f32, StatisticsError> {
    if count == 0 {
        return Err(StatisticsError::NoMeasurableBrightness);
    }
    let mean = (sum / count as f64) as f32;
    if !mean.is_finite() || mean <= f32::EPSILON {
        return Err(StatisticsError::NoMeasurableBrightness);
    }
    Ok(mean)
}

fn update_watershed_candidate(
    index: usize,
    label: u32,
    distance: u32,
    best_distance: &mut [u32],
    best_label: &mut [u32],
    tied: &mut [bool],
) {
    if distance < best_distance[index] {
        best_distance[index] = distance;
        best_label[index] = label;
        tied[index] = false;
    } else if distance == best_distance[index] && best_label[index] != label {
        tied[index] = true;
    }
}

fn for_each_neighbor(
    index: usize,
    width: u32,
    height: u32,
    connectivity: WatershedConnectivity,
    mut visit: impl FnMut(usize),
) {
    let width = width as usize;
    let height = height as usize;
    let x = index % width;
    let y = index / width;
    if x > 0 {
        visit(index - 1);
    }
    if x + 1 < width {
        visit(index + 1);
    }
    if y > 0 {
        visit(index - width);
    }
    if y + 1 < height {
        visit(index + width);
    }
    if connectivity == WatershedConnectivity::Eight {
        if x > 0 && y > 0 {
            visit(index - width - 1);
        }
        if x + 1 < width && y > 0 {
            visit(index - width + 1);
        }
        if x > 0 && y + 1 < height {
            visit(index + width - 1);
        }
        if x + 1 < width && y + 1 < height {
            visit(index + width + 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn normalized_config(bins: usize) -> HistogramConfig {
        HistogramConfig::new(
            bins,
            HistogramDomain::Encoded,
            HistogramRange::normalized(),
            HistogramAlphaPolicy::IncludeAll,
        )
        .expect("valid normalized histogram")
    }

    #[test]
    fn one_pixel_brightness_histogram_is_conservative() {
        let histogram =
            brightness_histogram_rgba8(&[255, 255, 255, 17], 1, 1, normalized_config(256))
                .expect("one RGBA8 pixel is valid");

        assert_eq!(histogram.observed_samples(), 1);
        assert_eq!(histogram.binned_samples(), 1);
        assert_eq!(histogram.bins[255], 1);
    }

    #[test]
    fn non_aligned_rgba8_histograms_conserve_every_channel() {
        let width = 17;
        let height = 3;
        let mut pixels = Vec::with_capacity(width * height * 4);
        for index in 0..width * height {
            pixels.extend_from_slice(&[
                (index * 3) as u8,
                (index * 5) as u8,
                (index * 7) as u8,
                if index == 9 { 0 } else { 255 },
            ]);
        }
        let config = HistogramConfig::new(
            32,
            HistogramDomain::Encoded,
            HistogramRange::normalized(),
            HistogramAlphaPolicy::ExcludeTransparent,
        )
        .expect("valid histogram config");

        let brightness = brightness_histogram_rgba8(&pixels, width as u32, height as u32, config)
            .expect("valid image");
        let rgb = rgb_histograms_rgba8(&pixels, width as u32, height as u32, config)
            .expect("valid image");

        assert_eq!(brightness.observed_samples(), 51);
        assert_eq!(brightness.excluded_by_alpha, 1);
        for channel in [&rgb.red, &rgb.green, &rgb.blue] {
            assert_eq!(channel.observed_samples(), 51);
            assert_eq!(channel.binned_samples(), 50);
            assert_eq!(channel.excluded_by_alpha, 1);
        }
    }

    #[test]
    fn explicit_float_range_preserves_hdr_distribution() {
        let pixels = [
            [0.18, 0.18, 0.18, 1.0],
            [0.5, 0.5, 0.5, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [4.0, 4.0, 4.0, 1.0],
        ];
        let hdr_config = HistogramConfig::new(
            10,
            HistogramDomain::Encoded,
            HistogramRange::new(0.0, 5.0, OutOfRangePolicy::Separate).expect("valid HDR range"),
            HistogramAlphaPolicy::IncludeAll,
        )
        .expect("valid histogram config");
        let normalized_config = HistogramConfig::new(
            10,
            HistogramDomain::Encoded,
            HistogramRange::normalized(),
            HistogramAlphaPolicy::IncludeAll,
        )
        .expect("valid histogram config");

        let hdr =
            brightness_histogram_rgba32f(&pixels, 4, 1, hdr_config).expect("valid float image");
        let normalized = brightness_histogram_rgba32f(&pixels, 4, 1, normalized_config)
            .expect("valid float image");

        assert_eq!(hdr.binned_samples(), 4);
        assert_eq!(hdr.overflow, 0);
        assert_eq!(normalized.binned_samples(), 3);
        assert_eq!(normalized.overflow, 1);
        assert_eq!(normalized.observed_samples(), 4);
    }

    #[test]
    fn histogram_policies_account_for_clamping_non_finite_values_and_domain() {
        let pixels = [
            [-1.0, -1.0, -1.0, 1.0],
            [0.5, 0.5, 0.5, 1.0],
            [2.0, 2.0, 2.0, 1.0],
            [f32::NAN, 0.0, 0.0, 1.0],
        ];
        let clamped = brightness_histogram_rgba32f(
            &pixels,
            4,
            1,
            HistogramConfig::new(
                10,
                HistogramDomain::Encoded,
                HistogramRange::new(0.0, 1.0, OutOfRangePolicy::Clamp)
                    .expect("valid normalized range"),
                HistogramAlphaPolicy::IncludeAll,
            )
            .expect("valid config"),
        )
        .expect("valid float image");
        let linear = brightness_histogram_rgba32f(
            &[[0.5, 0.5, 0.5, 1.0]],
            1,
            1,
            HistogramConfig::new(
                10,
                HistogramDomain::LinearLight,
                HistogramRange::normalized(),
                HistogramAlphaPolicy::IncludeAll,
            )
            .expect("valid config"),
        )
        .expect("valid float image");

        assert_eq!(clamped.observed_samples(), 4);
        assert_eq!(clamped.binned_samples(), 3);
        assert_eq!(clamped.non_finite, 1);
        assert_eq!(clamped.underflow, 0);
        assert_eq!(clamped.overflow, 0);
        assert_eq!(clamped.bins[0], 1);
        assert_eq!(clamped.bins[9], 1);
        assert_eq!(linear.bins[2], 1, "linear-light 0.5 belongs near 0.214");
    }

    #[test]
    fn rgb_equalization_and_auto_levels_preserve_alpha() {
        let pixels = [32, 64, 96, 7, 96, 128, 160, 99, 192, 224, 240, 211];
        let equalized = equalize_rgb_rgba8(&pixels, 3, 1, HistogramAlphaPolicy::IncludeAll)
            .expect("valid image");
        let levels = auto_levels_rgba8(
            &pixels,
            3,
            1,
            AutoLevelsConfig {
                percentiles: PercentileRange::new(0.0, 1.0).expect("full percentile range"),
                alpha: HistogramAlphaPolicy::IncludeAll,
            },
        )
        .expect("valid image");

        assert_eq!([equalized[3], equalized[7], equalized[11]], [7, 99, 211]);
        assert_eq!([levels[3], levels[7], levels[11]], [7, 99, 211]);
        assert_eq!(&levels[0..3], &[0, 0, 0]);
        assert_eq!(&levels[8..11], &[255, 255, 255]);
    }

    #[test]
    fn brightness_equalization_expands_a_grayscale_ramp() {
        let pixels = [64, 64, 64, 3, 128, 128, 128, 5, 192, 192, 192, 7];
        let output = equalize_brightness_rgba8(&pixels, 3, 1, HistogramAlphaPolicy::IncludeAll)
            .expect("valid image");

        assert_eq!(&output[0..3], &[0, 0, 0]);
        assert_eq!(&output[4..7], &[128, 128, 128]);
        assert_eq!(&output[8..11], &[255, 255, 255]);
        assert_eq!([output[3], output[7], output[11]], [3, 5, 7]);
    }

    #[test]
    fn auto_contrast_expands_shared_brightness_range() {
        let pixels = [64, 64, 64, 255, 128, 128, 128, 255, 192, 192, 192, 255];
        let output = auto_contrast_rgba8(
            &pixels,
            3,
            1,
            PercentileRange::new(0.0, 1.0).expect("full percentile range"),
            HistogramAlphaPolicy::IncludeAll,
        )
        .expect("valid image");

        assert_eq!(&output[0..3], &[0, 0, 0]);
        assert_eq!(&output[8..11], &[255, 255, 255]);
        assert_eq!([output[3], output[7], output[11]], [255, 255, 255]);
    }

    #[test]
    fn float_brightness_alignment_does_not_clip_hdr_values() {
        let pixels = [[2.0, 2.0, 2.0, 0.25], [4.0, 4.0, 4.0, 0.75]];
        let output = align_brightness_rgba32f(
            &pixels,
            2,
            1,
            6.0,
            HistogramDomain::Encoded,
            HistogramAlphaPolicy::IncludeAll,
        )
        .expect("valid HDR image");

        assert!((output[0][0] - 4.0).abs() < 1.0e-6);
        assert!((output[1][0] - 8.0).abs() < 1.0e-6);
        assert_eq!(output[0][3], 0.25);
        assert_eq!(output[1][3], 0.75);
    }

    #[test]
    fn rgba8_brightness_alignment_preserves_alpha_and_reaches_target() {
        let pixels = [64, 64, 64, 13, 128, 128, 128, 241];
        let output = align_brightness_rgba8(
            &pixels,
            2,
            1,
            0.5,
            HistogramDomain::Encoded,
            HistogramAlphaPolicy::IncludeAll,
        )
        .expect("valid image");
        let measured = brightness_histogram_rgba8(
            &output,
            2,
            1,
            HistogramConfig::new(
                256,
                HistogramDomain::Encoded,
                HistogramRange::normalized(),
                HistogramAlphaPolicy::IncludeAll,
            )
            .expect("valid histogram"),
        )
        .expect("valid output histogram");

        assert_eq!([output[3], output[7]], [13, 241]);
        let weighted_bin_sum: u64 = measured
            .bins
            .iter()
            .enumerate()
            .map(|(bin, count)| bin as u64 * count)
            .sum();
        let mean = weighted_bin_sum as f32 / measured.binned_samples() as f32 / 255.0;
        assert!((mean - 0.5).abs() <= 1.0 / 255.0, "mean was {mean}");
    }

    #[test]
    fn two_marker_plateau_has_deterministic_watershed_boundary() {
        let mask = [1, 1, 1, 1, 1];
        let markers = [1, 0, 0, 0, 2];
        let result = binary_watershed(
            &mask,
            &markers,
            5,
            1,
            BinaryWatershedOptions::new(8, WatershedConnectivity::Four).expect("positive bound"),
        )
        .expect("valid watershed inputs");

        assert_eq!(
            result.labels,
            vec![
                BinaryWatershedLabel::Basin(1),
                BinaryWatershedLabel::Basin(1),
                BinaryWatershedLabel::Boundary,
                BinaryWatershedLabel::Basin(2),
                BinaryWatershedLabel::Basin(2),
            ]
        );
        assert_eq!(result.iterations, 4);
        assert!(result.converged);
    }

    #[test]
    fn watershed_stops_at_iteration_bound() {
        let mask = [1; 7];
        let markers = [1, 0, 0, 0, 0, 0, 0];
        let result = binary_watershed(
            &mask,
            &markers,
            7,
            1,
            BinaryWatershedOptions::new(2, WatershedConnectivity::Four).expect("positive bound"),
        )
        .expect("valid watershed inputs");

        assert_eq!(result.iterations, 2);
        assert!(!result.converged);
        assert_eq!(result.labels[2], BinaryWatershedLabel::Basin(1));
        assert_eq!(result.labels[3], BinaryWatershedLabel::Unreached);
    }

    #[test]
    fn watershed_rejects_markers_outside_foreground() {
        let error = binary_watershed(
            &[1, 0],
            &[0, 7],
            2,
            1,
            BinaryWatershedOptions::new(2, WatershedConnectivity::Four).expect("positive bound"),
        )
        .expect_err("background markers must be rejected");

        assert_eq!(error, StatisticsError::MarkerOnBackground { index: 1 });
    }
}
