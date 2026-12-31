//! CPU measurements for stored RGBA8 or scene-linear RGBA32Float rasters.
//! Inputs must use Rec. 709/sRGB primaries. No transfer conversion is applied.

use super::{
    Histogram, HistogramAlphaPolicy, HistogramConfig, HistogramDomain, HistogramRange,
    OutOfRangePolicy, StatisticsError, empty_histogram, excludes_pixel, luminance, record_sample,
    validate_rgba8, validate_rgba32f,
};
use crate::CropRect;

mod trace;
pub use trace::ScopeTrace;

/// Scope settings shared across all measurements in one request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScopeConfig {
    /// Number of bins per axis, from 2 through 512.
    pub bins: usize,
    /// Inclusive channel and brightness range. Its outlier policy also applies
    /// to the fixed chroma axes. Both endpoints and their f32 span must be finite.
    pub range: HistogramRange,
    /// Include hidden RGB or omit every sample whose alpha is exactly zero.
    pub alpha: HistogramAlphaPolicy,
}

impl Default for ScopeConfig {
    fn default() -> Self {
        Self {
            bins: 256,
            range: HistogramRange::normalized(),
            alpha: HistogramAlphaPolicy::IncludeAll,
        }
    }
}

/// Domain of the source values used for measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopeDomain {
    /// Stored RGBA8 samples divided by 255, without decoding a transfer curve.
    StoredRgba8,
    /// Scene-linear RGBA32Float samples, without clipping or display conversion.
    LinearRgba32f,
}

/// Chroma density with Cb increasing to the right and Cr increasing by row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vectorscope {
    /// Row-major Cr then Cb counts. Both axes span [-0.5, 0.5] inclusively.
    pub bins: Vec<u64>,
    /// Pairs outside either axis under the separate policy, counted once per pixel.
    pub out_of_range: u64,
    /// Pixels with a nonfinite component after alpha filtering.
    pub non_finite: u64,
    /// Pixels omitted by the alpha policy.
    pub excluded_by_alpha: u64,
}

/// Scope counts for one validated rectangle.
#[derive(Clone, Debug, PartialEq)]
pub struct Scopes {
    /// Numeric domain of the input samples.
    pub domain: ScopeDomain,
    /// Settings used by all tables.
    pub config: ScopeConfig,
    /// Measured source rectangle in top-left pixel coordinates.
    pub roi: CropRect,
    /// Channel histograms in RGBA order.
    pub rgba: [Histogram; 4],
    /// One brightness histogram per column, starting at the rectangle's left edge.
    pub waveform: Vec<Histogram>,
    /// Chroma distribution over the same pixels.
    pub vectorscope: Vectorscope,
}

/// Scope request failure before any measurement is returned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScopeError {
    /// Invalid raster layout or histogram range.
    Statistics(StatisticsError),
    /// Image width or height exceeds 4096 pixels.
    ExtentTooLarge,
    /// Bin count is outside 2 through 512.
    InvalidBins,
    /// The rectangle is empty or extends outside the declared raster.
    InvalidRegion,
}

impl std::fmt::Display for ScopeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Statistics(reason) => std::fmt::Display::fmt(reason, f),
            Self::ExtentTooLarge => f.write_str("Scope dimensions exceed 4096 pixels"),
            Self::InvalidBins => f.write_str("Expected 2 to 512 scope bins"),
            Self::InvalidRegion => f.write_str("Expected a nonempty in-bounds scope region"),
        }
    }
}

impl std::error::Error for ScopeError {}

impl From<StatisticsError> for ScopeError {
    fn from(error: StatisticsError) -> Self {
        Self::Statistics(error)
    }
}

/// Measure stored bytes normalized by 255, including hidden RGB by default.
///
/// Use the entire raster with None or an in-bounds [CropRect]. The waveform
/// uses Rec. 709 coefficients on stored values. The vectorscope uses the same
/// values for Cb and Cr. No conversion to scene-linear light is performed.
///
/// # Errors
/// Rejects missing or incomplete rasters, unsupported extents, invalid regions
/// and invalid histogram settings.
pub fn scopes_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    roi: Option<CropRect>,
    config: ScopeConfig,
) -> Result<Scopes, ScopeError> {
    check_extent(width, height)?;
    let pixels = validate_rgba8(input, width, height)?;
    measure(
        width,
        height,
        roi,
        config,
        ScopeDomain::StoredRgba8,
        |index| pixels[index].map(|value| f32::from(value) / 255.),
    )
}

/// Measure straight linear RGBA32Float without an implicit display transform.
///
/// Exactly zero alpha is excluded first under the transparent exclusion policy.
/// Otherwise, any nonfinite component excludes that pixel from all bins and
/// increments each corresponding nonfinite counter once. Finite out-of-range
/// values are counted separately or clamped as configured. One chroma pair
/// outside both axes counts once, or clamps each axis independently.
///
/// # Errors
/// Rejects missing or incomplete rasters, unsupported extents, invalid regions
/// and invalid histogram settings.
pub fn scopes_rgba32f(
    input: &[[f32; 4]],
    width: u32,
    height: u32,
    roi: Option<CropRect>,
    config: ScopeConfig,
) -> Result<Scopes, ScopeError> {
    check_extent(width, height)?;
    validate_rgba32f(input, width, height)?;
    measure(
        width,
        height,
        roi,
        config,
        ScopeDomain::LinearRgba32f,
        |index| input[index],
    )
}

fn check_extent(width: u32, height: u32) -> Result<(), ScopeError> {
    if width > 4096 || height > 4096 {
        return Err(ScopeError::ExtentTooLarge);
    }
    Ok(())
}

fn measure(
    width: u32,
    height: u32,
    roi: Option<CropRect>,
    config: ScopeConfig,
    domain: ScopeDomain,
    pixel: impl Fn(usize) -> [f32; 4],
) -> Result<Scopes, ScopeError> {
    if !(2..=512).contains(&config.bins) {
        return Err(ScopeError::InvalidBins);
    }
    let histogram = HistogramConfig::new(
        config.bins,
        HistogramDomain::Encoded,
        config.range,
        config.alpha,
    )?;
    if !(config.range.max - config.range.min).is_finite() {
        return Err(StatisticsError::InvalidHistogramRange.into());
    }
    let roi = roi.unwrap_or(CropRect::new(0, 0, width, height));
    if roi.width == 0
        || roi.height == 0
        || roi
            .x
            .checked_add(roi.width)
            .is_none_or(|right| right > width)
        || roi
            .y
            .checked_add(roi.height)
            .is_none_or(|bottom| bottom > height)
    {
        return Err(ScopeError::InvalidRegion);
    }

    let mut scopes = Scopes {
        config,
        domain,
        roi,
        rgba: std::array::from_fn(|_| empty_histogram(config.bins)),
        waveform: (0..roi.width)
            .map(|_| empty_histogram(config.bins))
            .collect(),
        vectorscope: Vectorscope {
            bins: vec![0; config.bins * config.bins],
            out_of_range: 0,
            non_finite: 0,
            excluded_by_alpha: 0,
        },
    };
    for y in roi.y..roi.y + roi.height {
        let start = y as usize * width as usize + roi.x as usize;
        for (column, waveform) in scopes.waveform.iter_mut().enumerate() {
            let rgba = pixel(start + column);
            let vectorscope = &mut scopes.vectorscope;
            if excludes_pixel(config.alpha, rgba[3] == 0.) {
                for channel in &mut scopes.rgba {
                    channel.excluded_by_alpha += 1;
                }
                waveform.excluded_by_alpha += 1;
                vectorscope.excluded_by_alpha += 1;
                continue;
            }
            if !rgba.iter().all(|v| v.is_finite()) {
                for channel in &mut scopes.rgba {
                    channel.non_finite += 1;
                }
                waveform.non_finite += 1;
                vectorscope.non_finite += 1;
                continue;
            }
            for (channel, value) in scopes.rgba.iter_mut().zip(rgba) {
                record_sample(channel, value, histogram);
            }
            let rgb = [rgba[0], rgba[1], rgba[2]];
            record_sample(waveform, luminance(rgb), histogram);
            vectorscope.record(rgb, config);
        }
    }
    Ok(scopes)
}

impl Vectorscope {
    fn record(&mut self, rgb: [f32; 3], config: ScopeConfig) {
        // Difference form of (B - Y) / 1.8556 and (R - Y) / 1.5748.
        // Rec. 709 Y = 0.2126R + 0.7152G + 0.0722B. A neutral ramp
        // remains exactly centered, including over-range gray values.
        let [r, g, b] = rgb.map(f64::from);
        let cb = (0.2126 * (b - r) + 0.7152 * (b - g)) / 1.8556;
        let cr = (0.7152 * (r - g) + 0.0722 * (r - b)) / 1.5748;
        if config.range.out_of_range == OutOfRangePolicy::Separate
            && (cb.abs() > 0.5 || cr.abs() > 0.5)
        {
            self.out_of_range += 1;
            return;
        }
        let bin = |axis: f64| {
            let position = axis.clamp(-0.5, 0.5) + 0.5;
            ((position * config.bins as f64).floor() as usize).min(config.bins - 1)
        };
        self.bins[bin(cr) * config.bins + bin(cb)] += 1;
    }
}
