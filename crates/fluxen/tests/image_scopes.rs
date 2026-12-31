//! CPU scope measurements for original RGBA8 and linear RGBA32Float rasters.
use fluxen::algorithms::{
    CropRect, HistogramAlphaPolicy, HistogramRange, OutOfRangePolicy, ScopeConfig, ScopeError,
    StatisticsError, scopes_rgba8, scopes_rgba32f,
};

fn config(bins: usize) -> ScopeConfig {
    ScopeConfig {
        bins,
        range: HistogramRange::normalized(),
        alpha: HistogramAlphaPolicy::IncludeAll,
    }
}

#[test]
fn original_byte_ramp_keeps_alpha_and_hidden_rgb() {
    let input: Vec<u8> = (0..=255_u8).flat_map(|v| [v, v, v, 0]).collect();
    let scopes = scopes_rgba8(&input, 256, 1, None, config(256)).unwrap();
    for hist in &scopes.rgba[..3] {
        assert_eq!(hist.bins, vec![1; 256]);
    }
    assert_eq!(scopes.rgba[3].bins[0], 256);
    assert_eq!(scopes.rgba[3].binned_samples(), 256);
    assert_eq!(scopes.waveform.len(), 256);
    for (x, column) in scopes.waveform.iter().enumerate() {
        assert_eq!(column.bins[x], 1, "column {x}");
        assert_eq!(column.observed_samples(), 1);
    }
    assert_eq!(scopes.vectorscope.bins[128 * 256 + 128], 256);
    assert_eq!(scopes.vectorscope.bins.iter().sum::<u64>(), 256);
    assert_eq!(scopes.vectorscope.out_of_range, 0);
}

#[test]
fn color_bars_show_rec709_luma_and_signed_chroma_axes() {
    let input = [
        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255, 0, 255,
        255, 255, 255, 0, 255, 255, 255, 255, 0, 255,
    ];
    let scopes = scopes_rgba8(&input, 8, 1, None, config(10)).unwrap();
    // Red, green, blue, white, black, cyan, magenta, yellow.
    let luma = [2, 7, 0, 9, 0, 7, 2, 9];
    for (column, expected) in scopes.waveform.iter().zip(luma) {
        assert_eq!(column.bins[expected], 1);
        assert_eq!(column.binned_samples(), 1);
    }
    let mut chroma = vec![0; 100];
    for (cb, cr) in [
        (3, 9),
        (1, 0),
        (9, 4),
        (5, 5),
        (5, 5),
        (6, 0),
        (8, 9),
        (0, 5),
    ] {
        chroma[cr * 10 + cb] += 1;
    }
    assert_eq!(scopes.vectorscope.bins, chroma);
}

#[test]
fn roi_preserves_raster_columns_and_ignores_other_samples() {
    let input = [
        [f32::NAN; 4],
        [0.25, 0.25, 0.25, 0.],
        [0.75, 0.75, 0.75, 1.],
        [f32::INFINITY; 4],
        [f32::NAN; 4],
        [0.5, 0.5, 0.5, 1.],
        [1., 1., 1., 0.],
        [f32::INFINITY; 4],
    ];
    let roi = CropRect::new(1, 0, 2, 2);
    let scopes = scopes_rgba32f(&input, 4, 2, Some(roi), config(4)).unwrap();
    assert_eq!(scopes.roi, roi);
    assert_eq!(scopes.rgba[0].bins, [0, 1, 1, 2]);
    assert_eq!(scopes.rgba[3].bins, [2, 0, 0, 2]);
    assert_eq!(scopes.waveform.len(), 2);
    assert_eq!(scopes.waveform[0].bins, [0, 1, 1, 0]);
    assert_eq!(scopes.waveform[1].bins, [0, 0, 0, 2]);
    assert_eq!(scopes.vectorscope.bins[10], 4);
    let keep = ScopeConfig {
        alpha: HistogramAlphaPolicy::ExcludeTransparent,
        ..config(4)
    };
    let visible = scopes_rgba32f(&input, 4, 2, Some(roi), keep).unwrap();
    assert_eq!(visible.waveform[0].bins, [0, 0, 1, 0]);
    assert_eq!(visible.waveform[1].bins, [0, 0, 0, 1]);
    assert_eq!(visible.rgba[0].excluded_by_alpha, 2);
    assert_eq!(visible.vectorscope.excluded_by_alpha, 2);
    assert_eq!(visible.vectorscope.non_finite, 0);
}

#[test]
fn linear_outliers_are_counted_without_reencoding_or_saturating() {
    let input = [
        [-0.25, -0.25, -0.25, 1.],
        [0.25, 0.25, 0.25, 1.],
        [1., 1., 1., 1.],
        [2., 2., 2., 1.],
        [2., 0., 0., 1.],
        [f32::NAN, 0., 0., 1.],
        [0., 0., 0., f32::INFINITY],
    ];
    let separate = scopes_rgba32f(&input, 1, 7, None, config(4)).unwrap();
    assert_eq!(separate.rgba[0].bins, [0, 1, 0, 1]);
    assert_eq!(separate.rgba[0].underflow, 1);
    assert_eq!(separate.rgba[0].overflow, 2);
    assert_eq!(separate.rgba[0].non_finite, 2);
    assert_eq!(separate.waveform[0].bins, [0, 2, 0, 1]);
    assert_eq!(separate.waveform[0].underflow, 1);
    assert_eq!(separate.waveform[0].overflow, 1);
    assert_eq!(separate.waveform[0].non_finite, 2);
    assert_eq!(separate.vectorscope.bins[10], 4);
    assert_eq!(separate.vectorscope.out_of_range, 1);
    assert_eq!(separate.vectorscope.non_finite, 2);
    for histogram in separate.rgba.iter().chain(&separate.waveform) {
        assert_eq!(histogram.observed_samples(), 7);
    }

    let mut clamped = config(4);
    clamped.range.out_of_range = OutOfRangePolicy::Clamp;
    let bounded = scopes_rgba32f(&input, 1, 7, None, clamped).unwrap();
    assert_eq!(bounded.rgba[0].bins, [1, 1, 0, 3]);
    assert_eq!(bounded.waveform[0].bins, [1, 2, 0, 2]);
    assert_eq!(bounded.vectorscope.bins[3 * 4 + 1], 1);
    assert_eq!(bounded.vectorscope.out_of_range, 0);
    assert_eq!(bounded.vectorscope.non_finite, 2);
}

#[test]
fn a_chroma_pair_outside_both_axes_counts_once() {
    let input = [[4., 0., 4., 1.], [-4., 0., -4., 1.], [0., 0., 0., 0.]];
    let mut settings = config(4);
    let separate = scopes_rgba32f(&input, 3, 1, None, settings).unwrap();
    assert_eq!(separate.vectorscope.out_of_range, 2);
    assert_eq!(separate.vectorscope.bins[10], 1);
    assert_eq!(separate.vectorscope.bins.iter().sum::<u64>(), 1);
    settings.range.out_of_range = OutOfRangePolicy::Clamp;
    let clamped = scopes_rgba32f(&input, 3, 1, None, settings).unwrap();
    assert_eq!(clamped.vectorscope.out_of_range, 0);
    assert_eq!(clamped.vectorscope.bins[0], 1);
    assert_eq!(clamped.vectorscope.bins[15], 1);
    assert_eq!(clamped.vectorscope.bins.iter().sum::<u64>(), 3);
}

#[test]
fn transparent_exclusion_precedes_nonfinite_accounting() {
    let input = [[f32::NAN, 1., 0., 0.], [0., 0., 0., f32::NAN]];
    let settings = ScopeConfig {
        alpha: HistogramAlphaPolicy::ExcludeTransparent,
        ..config(4)
    };
    let scopes = scopes_rgba32f(&input, 1, 2, None, settings).unwrap();
    assert_eq!(scopes.waveform[0].excluded_by_alpha, 1);
    assert_eq!(scopes.waveform[0].non_finite, 1);
    assert_eq!(scopes.vectorscope.excluded_by_alpha, 1);
    assert_eq!(scopes.vectorscope.non_finite, 1);
    assert_eq!(scopes.vectorscope.bins.iter().sum::<u64>(), 0);
}

#[test]
fn missing_or_incomplete_rasters_and_invalid_regions_fail_before_measurement() {
    let pixels = [0_u8; 16];
    assert!(matches!(
        scopes_rgba8(&[], 2, 2, None, config(4)),
        Err(ScopeError::Statistics(StatisticsError::InputLength {
            expected: 16,
            actual: 0
        }))
    ));
    assert!(matches!(
        scopes_rgba32f(&[[0.; 4]; 3], 2, 2, None, config(4)),
        Err(ScopeError::Statistics(StatisticsError::InputLength {
            expected: 4,
            actual: 3
        }))
    ));
    assert!(matches!(
        scopes_rgba8(&[], 0, 2, None, config(4)),
        Err(ScopeError::Statistics(StatisticsError::ZeroExtent))
    ));
    assert!(matches!(
        scopes_rgba8(&[], u32::MAX, u32::MAX, None, config(4)),
        Err(ScopeError::ExtentTooLarge)
    ));
    for rect in [
        CropRect::new(0, 0, 0, 1),
        CropRect::new(0, 0, 1, 0),
        CropRect::new(1, 1, 2, 1),
        CropRect::new(1, 1, 1, 2),
        CropRect::new(u32::MAX, 0, 2, 1),
    ] {
        assert!(matches!(
            scopes_rgba8(&pixels, 2, 2, Some(rect), config(4)),
            Err(ScopeError::InvalidRegion)
        ));
    }
    for bins in [0, 1, 513, usize::MAX] {
        assert!(matches!(
            scopes_rgba8(&pixels, 2, 2, None, config(bins)),
            Err(ScopeError::InvalidBins)
        ));
    }
    let range = HistogramRange {
        min: f32::NAN,
        ..HistogramRange::normalized()
    };
    assert!(matches!(
        scopes_rgba8(&pixels, 2, 2, None, ScopeConfig { range, ..config(4) }),
        Err(ScopeError::Statistics(
            StatisticsError::InvalidHistogramRange
        ))
    ));
}

#[test]
fn custom_range_includes_the_upper_bound_and_does_not_shift_chroma_axes() {
    let data = [[-1.; 4], [0.; 4], [1.; 4], [2.; 4], [3.; 4]];
    let settings = ScopeConfig {
        range: HistogramRange::new(-1., 3., OutOfRangePolicy::Separate).unwrap(),
        ..config(4)
    };
    let scopes = scopes_rgba32f(&data, 5, 1, None, settings).unwrap();
    assert_eq!(scopes.rgba[1].bins, [1, 1, 1, 2]);
    assert_eq!(scopes.vectorscope.bins[10], 5);
    assert_eq!(scopes.vectorscope.out_of_range, 0);
}

#[test]
fn preview_traces_protect_sparse_marks_without_altering_bin_counts() {
    let input = [0, 0, 0, 255, 255, 255, 255, 255];
    let scopes = scopes_rgba8(&input, 2, 1, None, config(256)).unwrap();
    let unchanged = scopes.clone();
    let wave = scopes.waveform_trace().unwrap();
    assert_eq!([wave.width, wave.height], [2, 256]);
    assert_eq!(wave.opacity.len(), 512);
    assert_eq!(&wave.opacity[..2], &[0, 255]);
    assert_eq!(&wave.opacity[510..], &[255, 0]);
    assert!(wave.opacity[3] > 0 && wave.opacity[3] < 255);
    assert!(wave.opacity[10..500].iter().all(|&value| value == 0));
    let vector = scopes.vectorscope_trace().unwrap();
    assert_eq!([vector.width, vector.height], [256, 256]);
    let neutral = 127 * 256 + 128;
    assert_eq!(vector.opacity[neutral], 255);
    assert!(vector.opacity[neutral + 2] > 100);
    assert_eq!(vector.opacity[neutral + 4], 0);
    assert_eq!(vector.opacity[neutral - 256], vector.opacity[neutral + 1]);
    assert_eq!(scopes, unchanged);

    let mut edge = scopes;
    edge.vectorscope.bins.fill(0);
    edge.vectorscope.bins[255 * 256] = 1;
    edge.vectorscope.bins[0] = 3;
    let vector = edge.vectorscope_trace().unwrap();
    assert_eq!(vector.opacity[255 * 256], 255);
    assert!(vector.opacity[0] > 100 && vector.opacity[0] < 255);
    assert_eq!(vector.opacity[255], 0);
    assert_eq!(vector.opacity[256 * 256 - 1], 0);
    edge.vectorscope.bins.pop();
    edge.waveform[0].bins.pop();
    assert!(edge.vectorscope_trace().is_none());
    assert!(edge.waveform_trace().is_none());
}

#[test]
fn waveform_minification_keeps_an_isolated_peak_in_the_last_column() {
    let mut pixels = vec![0; 4096 * 4];
    pixels[4095 * 4..].copy_from_slice(&[255; 4]);
    let mut settings = config(256);
    settings.alpha = HistogramAlphaPolicy::ExcludeTransparent;
    let visible = scopes_rgba8(&pixels, 4096, 1, None, settings).unwrap();
    let wave = visible.waveform_trace().unwrap();
    assert_eq!(wave.width, 512);
    assert_eq!(wave.opacity[511], 255);
    assert!(wave.opacity[..511].iter().all(|&value| value == 0));
    pixels.fill(0);
    let empty = scopes_rgba8(&pixels, 4096, 1, None, settings).unwrap();
    for trace in [empty.waveform_trace(), empty.vectorscope_trace()] {
        assert!(trace.unwrap().opacity.iter().all(|&value| value == 0));
    }
}

#[test]
fn physical_plot_reduction_keeps_sparse_peaks_on_both_axes() {
    let mut bytes = vec![0; 512 * 4];
    bytes[511 * 4..].copy_from_slice(&[255; 4]);
    let mut settings = config(256);
    settings.alpha = HistogramAlphaPolicy::ExcludeTransparent;
    let mut scopes = scopes_rgba8(&bytes, 512, 1, None, settings).unwrap();

    let wave = scopes.waveform_trace_at([160, 14]).unwrap();
    assert_eq!([wave.width, wave.height], [160, 14]);
    assert_eq!(wave.opacity[159], 255);
    assert!(wave.opacity[..159].iter().all(|&value| value == 0));
    assert_eq!(wave.opacity[2 * 160 + 159], 0);

    scopes.vectorscope.bins.fill(0);
    scopes.vectorscope.bins[255 * 256 + 255] = 3;
    scopes.vectorscope.bins[255 * 256 + 254] = 2;
    scopes.vectorscope.bins[0] = 1;
    let vector = scopes.vectorscope_trace_at([14, 14]).unwrap();
    assert_eq!([vector.width, vector.height], [14, 14]);
    assert_eq!(vector.opacity[13], 255);
    assert_eq!(vector.opacity[13 * 14], 128);
    assert_eq!(vector.opacity[0], 0);
    assert_eq!(vector.opacity[13 * 14 + 13], 0);
    assert!(scopes.waveform_trace_at([0, 14]).is_none());
    assert!(scopes.vectorscope_trace_at([14, 0]).is_none());
}
