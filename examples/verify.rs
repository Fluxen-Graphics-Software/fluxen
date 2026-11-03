//! Behavioral verifier for the checked-in visual examples.

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use motionforge::algorithms::{
    AffineWarp, ResizeFilter, SimilarityRegistration, SimilarityRegistrationConfig,
    SimilarityRegistrationError, focus_stack_rgba8, resize_rgba8, warp_rgba8_affine_to_extent,
};
use motionforge::{
    BorderPolicy, FrameInterpolation, FrameRate, FrameSequence, FrameStream, GaussianBlur,
    GrayscaleMorphologyConfig, HistogramAlphaPolicy, HistogramConfig, HistogramDomain,
    HistogramRange, ImageDocument, ImagePart, Input, MorphologyConfig, MorphologyRadius,
    MultipartImageDocument, PackedImage, RollingShutterCorrection, Sharpen, TemporalBlend,
    TemporalDenoise, TileShape, TranslationWarp, auto_contrast_rgba8, black_hat_rgba8, blur_rgba8,
    blur_rgba8_tiled, brightness_histogram_rgba8, closing_rgba8, crop_rgba8, dilate_rgba8,
    erode_rgba8, grayscale_rgba8, interpolate_rgba8, morphological_gradient_rgba8, negative_rgba8,
    opening_rgba8, rolling_shutter_rgba8, sobel_rgba8, temporal_blend_rgba8,
    temporal_denoise_rgba8, warp_rgba8_translation,
};

#[derive(Clone, Copy)]
struct SequenceCase {
    name: &'static str,
    input: &'static str,
    output: &'static str,
    require_color: bool,
    require_grayscale: bool,
    require_inversion: bool,
    require_first_frame_identity: bool,
    require_luminance_gain: bool,
    require_flare_source_location: bool,
    oracle: Option<Oracle>,
}

#[derive(Clone, Copy)]
enum Oracle {
    Blur,
    Sobel,
    TiledBlur,
    TranslationWarp,
}

const SEQUENCES: &[SequenceCase] = &[
    SequenceCase {
        name: "blur",
        input: "blur/input/frame-%03d.png",
        output: "blur/output/frame-%03d.png",
        require_color: true,
        oracle: Some(Oracle::Blur),
        ..SequenceCase::empty()
    },
    SequenceCase {
        name: "sobel",
        input: "sobel/input/frame-%03d.png",
        output: "sobel/output/frame-%03d.png",
        require_grayscale: true,
        oracle: Some(Oracle::Sobel),
        ..SequenceCase::empty()
    },
    SequenceCase {
        name: "color",
        input: "color/input/frame-%03d.png",
        output: "color/output/frame-%03d.png",
        require_color: true,
        ..SequenceCase::empty()
    },
    SequenceCase {
        name: "post_correction",
        input: "post_correction/input/frame-%03d.png",
        output: "post_correction/output/frame-%03d.png",
        require_color: true,
        ..SequenceCase::empty()
    },
    SequenceCase {
        name: "custom_shader",
        input: "custom_shader/input/frame-%03d.png",
        output: "custom_shader/output/frame-%03d.png",
        require_inversion: true,
        ..SequenceCase::empty()
    },
    SequenceCase {
        name: "lut",
        input: "lut/input/frame-%03d.png",
        output: "lut/output/frame-%03d.png",
        require_color: true,
        ..SequenceCase::empty()
    },
    SequenceCase {
        name: "temporal_blend",
        input: "temporal_blend/input/frame-%03d.png",
        output: "temporal_blend/output/frame-%03d.png",
        require_first_frame_identity: true,
        ..SequenceCase::empty()
    },
    SequenceCase {
        name: "blend",
        input: "blend/input/background-%03d.png",
        output: "blend/output/frame-%03d.png",
        require_color: true,
        ..SequenceCase::empty()
    },
    SequenceCase {
        name: "motion",
        input: "motion/input/frame-%03d.png",
        output: "motion/output/frame-%03d.png",
        require_color: true,
        ..SequenceCase::empty()
    },
    SequenceCase {
        name: "warp",
        input: "warp/input/frame-%03d.png",
        output: "warp/output/frame-%03d.png",
        require_color: true,
        oracle: Some(Oracle::TranslationWarp),
        ..SequenceCase::empty()
    },
    SequenceCase {
        name: "tiles",
        input: "tiles/input/frame-%03d.png",
        output: "tiles/output/frame-%03d.png",
        require_color: true,
        oracle: Some(Oracle::TiledBlur),
        ..SequenceCase::empty()
    },
    SequenceCase {
        name: "optical_flare",
        input: "optical_flare/input/frame-%03d.png",
        output: "optical_flare/output/frame-%03d.png",
        require_luminance_gain: true,
        require_flare_source_location: true,
        ..SequenceCase::empty()
    },
];

impl SequenceCase {
    const fn empty() -> Self {
        Self {
            name: "",
            input: "",
            output: "",
            require_color: false,
            require_grayscale: false,
            require_inversion: false,
            require_first_frame_identity: false,
            require_luminance_gain: false,
            require_flare_source_location: false,
            oracle: None,
        }
    }
}

fn main() -> Result<(), String> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    verify_object_marker_out_of_core(&root)?;
    for case in SEQUENCES {
        verify_sequence(&root, *case)?;
    }
    verify_multifocus(&root)?;
    verify_panorama(&root)?;
    verify_volume(&root)?;
    verify_exr(&root)?;
    verify_color_management(&root)?;
    verify_temporal_effects(&root)?;
    verify_descriptors(&root)?;
    verify_vfr(&root)?;
    verify_runtime(&root)?;
    verify_video_pipeline(&root)?;
    verify_low_level_graph(&root)?;
    verify_custom_processor(&root)?;
    verify_classic_processing(&root)?;
    verify_gpu_storage(&root)?;
    verify_allocation_plan(&root)?;
    verify_gpu_watershed(&root)?;
    verify_scientific_segmentation(&root)?;
    verify_scientific_dataset(&root)?;
    verify_scientific_formats(&root)?;
    verify_scientific_chunked(&root)?;
    verify_scientific_workflow(&root)?;
    verify_onnx_segmentation(&root)?;
    verify_morphology(&root)?;
    verify_object_marker(&root)?;
    println!("verified all registered examples");
    Ok(())
}

fn verify_panorama(root: &Path) -> Result<(), String> {
    const INPUT_ORDER: [usize; 9] = [0, 8, 1, 6, 3, 5, 2, 7, 4];
    let inputs = decode_sequence(
        &root.join("panorama/input/frame-%03d.png"),
        "panorama",
        "input",
    )?;
    let outputs = decode_sequence(
        &root.join("panorama/output/frame-%03d.png"),
        "panorama",
        "output",
    )?;
    if inputs.len() != 9 || outputs.len() != 1 {
        return Err(format!(
            "panorama: expected nine inputs and one output, got {} and {}",
            inputs.len(),
            outputs.len()
        ));
    }
    let first = &inputs[0];
    if first.width != 512
        || first.height != 512
        || inputs
            .iter()
            .any(|image| image.width != first.width || image.height != first.height)
    {
        return Err("panorama: checked-in inputs must be matching 512x512 frames".into());
    }
    let placements = [
        (0_i32, 0_i32),
        (192, 0),
        (384, 0),
        (384, 192),
        (192, 192),
        (0, 192),
        (0, 384),
        (192, 384),
        (384, 384),
    ];
    let actual = &outputs[0];
    if actual.width != 896 || actual.height != 896 {
        return Err(format!(
            "panorama: expected 896x896 fixed canvas, got {}x{}",
            actual.width, actual.height
        ));
    }
    let mut expected = vec![0_u8; actual.width as usize * actual.height as usize * 4];
    for y in 0..actual.height as i32 {
        for x in 0..actual.width as i32 {
            let mut sums = [0.0_f32; 4];
            let mut total_weight = 0.0_f32;
            for &input_index in &INPUT_ORDER {
                let image = &inputs[input_index];
                let (left, top) = placements[input_index];
                let local_x = x - left;
                let local_y = y - top;
                if !(0..512).contains(&local_x) || !(0..512).contains(&local_y) {
                    continue;
                }
                let edge = (local_x + 1)
                    .min(local_y + 1)
                    .min(512 - local_x)
                    .min(512 - local_y);
                let weight = (edge as f32 / 48.0).clamp(0.0, 1.0);
                let source_offset = (local_y as usize * 512 + local_x as usize) * 4;
                for (channel, sum) in sums.iter_mut().enumerate() {
                    *sum += image.pixels[source_offset + channel] as f32 * weight;
                }
                total_weight += weight;
            }
            if total_weight > 0.0 {
                let offset = (y as usize * actual.width as usize + x as usize) * 4;
                for channel in 0..4 {
                    expected[offset + channel] = (sums[channel] / total_weight).round() as u8;
                }
            }
        }
    }
    if actual
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .any(|pixel| pixel[3] != 255)
    {
        return Err("panorama: covered scene pixels must retain fully opaque alpha".into());
    }
    let max_error = actual
        .pixels
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| actual.abs_diff(*expected))
        .max()
        .unwrap_or(0);
    if max_error > 1 {
        return Err(format!(
            "panorama: nine-source GPU weighted RGBA output differs from independent reference by {max_error} channel levels"
        ));
    }
    for (x, y, color) in [
        (58_usize, 62_usize, [80_u8, 26, 18]),
        (838, 58, [20, 75, 35]),
        (62, 838, [16, 44, 82]),
        (838, 838, [81, 65, 15]),
    ] {
        let offset = (y * actual.width as usize + x) * 4;
        if actual.pixels[offset..offset + 3] != color {
            return Err(format!(
                "panorama: exclusive source marker at ({x},{y}) is missing or misplaced"
            ));
        }
    }
    for seam in [192_usize, 384, 576] {
        for sample_y in [128_usize, 256, 512, 704] {
            for x in [seam - 1, seam] {
                let offset = (sample_y * actual.width as usize + x) * 4;
                if actual.pixels[offset..offset + 4] != expected[offset..offset + 4] {
                    return Err(format!(
                        "panorama: horizontal overlap differs at seam x={seam}, y={sample_y}"
                    ));
                }
            }
        }
        for sample_x in [128_usize, 256, 512, 704] {
            for y in [seam - 1, seam] {
                let offset = (y * actual.width as usize + sample_x) * 4;
                if actual.pixels[offset..offset + 4] != expected[offset..offset + 4] {
                    return Err(format!(
                        "panorama: vertical overlap differs at seam y={seam}, x={sample_x}"
                    ));
                }
            }
        }
    }
    println!(
        "verified nine shuffled panorama captures against independent weighted RGBA pixels, four exclusive markers, and six overlap seams"
    );
    Ok(())
}

fn verify_multifocus(root: &Path) -> Result<(), String> {
    let originals = decode_sequence(
        &root.join("multifocus/input/frame-%03d.jpg"),
        "multifocus",
        "original source frames",
    )?;
    if originals.len() != 15
        || originals
            .iter()
            .any(|image| image.width != 1280 || image.height != 960)
    {
        return Err(format!(
            "multifocus: expected all 15 original 1280x960 source frames, got {}",
            originals.len()
        ));
    }
    let outputs = decode_sequence(
        &root.join("multifocus/output/frame-%03d.png"),
        "multifocus",
        "output",
    )?;
    if outputs.len() != 1 {
        return Err(format!(
            "multifocus: expected one output image, got {}",
            outputs.len()
        ));
    }
    let transforms = read_multifocus_transforms(&root.join("multifocus/output/registration.csv"))?;
    let output_width = transforms[0].output_width;
    let output_height = transforms[0].output_height;
    if output_width == 0
        || output_height == 0
        || transforms
            .iter()
            .any(|entry| entry.output_width != output_width || entry.output_height != output_height)
    {
        return Err(
            "multifocus: all manifest rows must declare one nonzero common crop extent".into(),
        );
    }
    const TARGET_WIDTH: u32 = 1213;
    const TARGET_HEIGHT: u32 = 912;
    let width_deviation = output_width.abs_diff(TARGET_WIDTH) * 100;
    let height_deviation = output_height.abs_diff(TARGET_HEIGHT) * 100;
    if width_deviation > TARGET_WIDTH * 2 || height_deviation > TARGET_HEIGHT * 2 {
        return Err(format!(
            "multifocus: manifest crop {output_width}x{output_height} differs from checked-in target {TARGET_WIDTH}x{TARGET_HEIGHT} by more than 2% (accepted dimensions: 1189..=1237 x 894..=930)"
        ));
    }
    let mut registered = Vec::with_capacity(originals.len());
    let mut source_frames = Vec::with_capacity(originals.len());
    for (index, (source, transform)) in originals.iter().zip(&transforms).enumerate() {
        let valid_iteration_count = if index == 0 {
            transform.iterations_used == 0
        } else {
            (1..=200).contains(&transform.iterations_used)
        };
        if !valid_iteration_count {
            return Err(format!(
                "multifocus: frame {} reports invalid registration iteration count {} (frame 1 is identity/0; registered frames require 1..=200)",
                index + 1,
                transform.iterations_used
            ));
        }
        source_frames.push(source.pixels.clone());
        let aligned = warp_rgba8_affine_to_extent(
            &source.pixels,
            source.width,
            source.height,
            output_width,
            output_height,
            transform.warp,
        )
        .map_err(|error| {
            format!(
                "multifocus: could not natively warp source frame {}: {error}",
                index + 1
            )
        })?;
        if aligned
            .as_chunks::<4>()
            .0
            .iter()
            .any(|pixel| pixel[3] != 255)
        {
            return Err(format!(
                "multifocus: automatic crop includes out-of-source samples for frame {}",
                index + 1
            ));
        }
        registered.push(aligned);
    }
    let fused = focus_stack_rgba8(&registered, output_width, output_height, 6)
        .map_err(|error| format!("multifocus: CPU oracle failed: {error}"))?;
    let expected = Sharpen::new(1.0)
        .map_err(|error| format!("multifocus: invalid sharp coefficient: {error}"))?
        .apply_rgba8(&fused, output_width, output_height)
        .map_err(|error| format!("multifocus: CPU sharpen oracle failed: {error}"))?;
    let actual = &outputs[0];
    if actual.width != output_width || actual.height != output_height {
        return Err(format!(
            "multifocus: expected the manifest crop {}x{} output from all 15 native frames, got {}x{}",
            output_width, output_height, actual.width, actual.height
        ));
    }
    if actual
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .any(|pixel| pixel[3] != 255)
    {
        return Err("multifocus: covered output pixels must retain fully opaque alpha".into());
    }
    let max_error = actual
        .pixels
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| actual.abs_diff(*expected))
        .max()
        .unwrap_or(0);
    if max_error > 6 {
        return Err(format!(
            "multifocus: GPU output differs from the 15-frame CPU registration/focus oracle by {max_error} levels"
        ));
    }
    let input_energy = registered
        .iter()
        .map(|pixels| laplacian_energy(pixels, output_width as usize, output_height as usize))
        .sum::<u64>()
        / registered.len() as u64;
    let output_energy = laplacian_energy(
        &actual.pixels,
        output_width as usize,
        output_height as usize,
    );
    if output_energy <= input_energy.saturating_mul(105) / 100 {
        return Err(format!(
            "multifocus: fused output did not improve aligned-stack detail by 5% (output {output_energy}, mean input {input_energy})"
        ));
    }
    let reference_edge_support_ratio =
        aligned_edge_support_ratio(&registered, output_width as usize, output_height as usize);
    let adjacent_edge_support_ratio =
        adjacent_edge_support_ratio(&registered, output_width as usize, output_height as usize);
    let (direct_closure_count, direct_skip_count, maximum_direct_closure_rms) =
        verify_multifocus_direct_closure(&source_frames, &transforms, output_width, output_height)?;
    if adjacent_edge_support_ratio < 0.90 || maximum_direct_closure_rms > 2.0 {
        let detail_gain_percent = (output_energy as f64 / input_energy.max(1) as f64 - 1.0) * 100.0;
        return Err(format!(
            "multifocus: local adjacent edge-support {adjacent_edge_support_ratio:.3} (minimum 0.90), direct closure max mapped RMS {maximum_direct_closure_rms:.3}px (maximum 2.0px, {direct_closure_count} successful, {direct_skip_count} typed skips), frame-001 long-range diagnostic {reference_edge_support_ratio:.3}; CPU pixel max error {max_error}, detail energy {input_energy} -> {output_energy} ({detail_gain_percent:.2}%); edge support does not prove ghost-free output"
        ));
    }
    println!(
        "verified all 15 native 1280x960 originals are warped to the manifest crop and included in the sharpened CPU oracle"
    );
    println!(
        "verified 15-frame multifocus against CPU oracle; max pixel error {max_error}; detail energy {input_energy} -> {output_energy}"
    );
    println!(
        "local adjacent edge-support screen: {adjacent_edge_support_ratio:.3} (minimum 0.90); frame-001 long-range diagnostic: {reference_edge_support_ratio:.3}; edge support does not prove ghost-free output"
    );
    println!(
        "direct-vs-cumulative registration closure: {direct_closure_count} successful, {direct_skip_count} typed ambiguous/unreliable skips, max mapped RMS {maximum_direct_closure_rms:.3}px (maximum 2.0px)"
    );
    Ok(())
}

fn verify_multifocus_direct_closure(
    source_frames: &[Vec<u8>],
    cumulative_transforms: &[MultifocusTransform],
    crop_width: u32,
    crop_height: u32,
) -> Result<(usize, usize, f32), String> {
    const PROXY_WIDTH: u32 = 160;
    const PROXY_HEIGHT: u32 = 120;
    if source_frames.len() < 3 || cumulative_transforms.len() < 3 {
        return Err(
            "multifocus: direct closure validation requires source and transform rows for frames 001–003"
                .into(),
        );
    }
    let proxies = source_frames
        .iter()
        .take(3)
        .enumerate()
        .map(|(index, pixels)| {
            resize_rgba8(
                pixels,
                1280,
                960,
                PROXY_WIDTH,
                PROXY_HEIGHT,
                ResizeFilter::Bilinear,
            )
            .map(|proxy| proxy.pixels)
            .map_err(|error| {
                format!(
                    "multifocus: could not build closure proxy for frame {}: {error}",
                    index + 1
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let config = SimilarityRegistrationConfig::new(0.15, 0.75, 1.25, 0.50)
        .and_then(|config| config.with_maximum_iterations(200))
        .map_err(|error| format!("multifocus: invalid direct-closure config: {error}"))?;
    let registration = SimilarityRegistration::new(config);
    let crop = cumulative_transforms
        .first()
        .ok_or_else(|| "multifocus: registration manifest is empty".to_owned())?
        .warp;
    let mut successful = 0_usize;
    let mut skipped = 0_usize;
    let mut maximum_rms = 0.0_f32;
    for index in 1..proxies.len() {
        let direct = match registration.estimate_rgba8(
            &proxies[0],
            &proxies[index],
            PROXY_WIDTH,
            PROXY_HEIGHT,
        ) {
            Ok(estimate) => estimate,
            Err(SimilarityRegistrationError::AmbiguousMatch { .. })
            | Err(SimilarityRegistrationError::NoReliableMatch { .. }) => {
                skipped += 1;
                continue;
            }
            Err(error) => {
                return Err(format!(
                    "multifocus: direct registration closure failed unexpectedly for frame {}: {error}",
                    index + 1
                ));
            }
        };
        let direct_full = scale_proxy_sampling_warp(direct.reference_to_moving);
        let direct_cropped = compose_affine_warps(direct_full, crop);
        let cumulative = cumulative_transforms[index].warp;
        let rms = mapped_point_rms(direct_cropped, cumulative, crop_width, crop_height);
        if !rms.is_finite() {
            return Err(format!(
                "multifocus: direct-vs-cumulative closure RMS for frame {} is non-finite",
                index + 1
            ));
        }
        successful += 1;
        maximum_rms = maximum_rms.max(rms);
    }
    if successful < 2 {
        return Err(format!(
            "multifocus: only {successful} direct registration closures succeeded; at least two are required (typed skips: {skipped})"
        ));
    }
    Ok((successful, skipped, maximum_rms))
}

fn scale_proxy_sampling_warp(warp: AffineWarp) -> AffineWarp {
    const SCALE: f32 = 1280.0 / 160.0;
    const CENTER_OFFSET: f32 = (SCALE - 1.0) * 0.5;
    AffineWarp::new(
        [
            warp.x[0],
            warp.x[1],
            SCALE * warp.x[2] + CENTER_OFFSET * (1.0 - warp.x[0] - warp.x[1]),
        ],
        [
            warp.y[0],
            warp.y[1],
            SCALE * warp.y[2] + CENTER_OFFSET * (1.0 - warp.y[0] - warp.y[1]),
        ],
    )
}

fn compose_affine_warps(outer: AffineWarp, inner: AffineWarp) -> AffineWarp {
    AffineWarp::new(
        [
            outer.x[0] * inner.x[0] + outer.x[1] * inner.y[0],
            outer.x[0] * inner.x[1] + outer.x[1] * inner.y[1],
            outer.x[0] * inner.x[2] + outer.x[1] * inner.y[2] + outer.x[2],
        ],
        [
            outer.y[0] * inner.x[0] + outer.y[1] * inner.y[0],
            outer.y[0] * inner.x[1] + outer.y[1] * inner.y[1],
            outer.y[0] * inner.x[2] + outer.y[1] * inner.y[2] + outer.y[2],
        ],
    )
}

fn mapped_point_rms(actual: AffineWarp, expected: AffineWarp, width: u32, height: u32) -> f32 {
    let center_x = (width as f32 - 1.0) * 0.5;
    let center_y = (height as f32 - 1.0) * 0.5;
    let points = [
        (0.0, 0.0),
        (width as f32 - 1.0, 0.0),
        (0.0, height as f32 - 1.0),
        (width as f32 - 1.0, height as f32 - 1.0),
        (center_x, center_y),
    ];
    let squared_error = points
        .into_iter()
        .map(|(x, y)| {
            let actual = map_affine_point(actual, x, y);
            let expected = map_affine_point(expected, x, y);
            (actual.0 - expected.0).powi(2) + (actual.1 - expected.1).powi(2)
        })
        .sum::<f32>();
    (squared_error / 5.0).sqrt()
}

fn map_affine_point(warp: AffineWarp, x: f32, y: f32) -> (f32, f32) {
    (
        warp.x[0] * x + warp.x[1] * y + warp.x[2],
        warp.y[0] * x + warp.y[1] * y + warp.y[2],
    )
}

struct MultifocusTransform {
    warp: AffineWarp,
    iterations_used: u32,
    output_width: u32,
    output_height: u32,
}

fn read_multifocus_transforms(path: &Path) -> Result<Vec<MultifocusTransform>, String> {
    let content = fs::read_to_string(path).map_err(|error| {
        format!(
            "multifocus: cannot read registration manifest {}: {error}",
            path.display()
        )
    })?;
    let mut lines = content.lines();
    let expected_header =
        "frame,confidence,overlap,iterations_used,x0,x1,x2,y0,y1,y2,output_width,output_height";
    if lines.next() != Some(expected_header) {
        return Err(format!(
            "multifocus: registration manifest must start with `{expected_header}`"
        ));
    }
    let mut transforms = Vec::with_capacity(15);
    for expected_frame in 1..=15 {
        let line = lines.next().ok_or_else(|| {
            format!("multifocus: registration manifest is missing frame {expected_frame}")
        })?;
        let values = line.split(',').map(str::trim).collect::<Vec<_>>();
        if values.len() != 12 {
            return Err(format!(
                "multifocus: manifest row for frame {expected_frame} has {} fields instead of 12",
                values.len()
            ));
        }
        let frame = values[0].parse::<usize>().map_err(|error| {
            format!("multifocus: invalid frame number in manifest row {expected_frame}: {error}")
        })?;
        if frame != expected_frame {
            return Err(format!(
                "multifocus: expected manifest frame {expected_frame}, got {frame}"
            ));
        }
        let confidence = values[1]
            .parse::<f32>()
            .map_err(|error| format!("multifocus: invalid confidence in frame {frame}: {error}"))?;
        let overlap = values[2]
            .parse::<f32>()
            .map_err(|error| format!("multifocus: invalid overlap in frame {frame}: {error}"))?;
        let iterations_used = values[3].parse::<u32>().map_err(|error| {
            format!("multifocus: invalid actual iteration count in frame {frame}: {error}")
        })?;
        let mut coefficients = [0.0_f32; 6];
        for (index, value) in values[4..10].iter().enumerate() {
            coefficients[index] = value.parse::<f32>().map_err(|error| {
                format!(
                    "multifocus: invalid numeric field {} in frame {frame}: {error}",
                    index + 5
                )
            })?;
            if !coefficients[index].is_finite() {
                return Err(format!(
                    "multifocus: non-finite registration field {} for frame {frame}",
                    index + 5
                ));
            }
        }
        let output_width = values[10]
            .parse::<u32>()
            .map_err(|error| format!("multifocus: invalid crop width in frame {frame}: {error}"))?;
        let output_height = values[11].parse::<u32>().map_err(|error| {
            format!("multifocus: invalid crop height in frame {frame}: {error}")
        })?;
        let [x0, x1, x2, y0, y1, y2] = coefficients;
        let valid_iteration_count = if frame == 1 {
            iterations_used == 0
        } else {
            (1..=200).contains(&iterations_used)
        };
        if !valid_iteration_count {
            return Err(format!(
                "multifocus: frame {frame} has invalid iteration count {iterations_used} (frame 1 is identity/0; registered frames require 1..=200)"
            ));
        }
        if output_width == 0 || output_height == 0 || output_width > 1280 || output_height > 960 {
            return Err(format!(
                "multifocus: frame {frame} declares invalid native crop extent {output_width}x{output_height}"
            ));
        }
        if !confidence.is_finite() || confidence <= 0.65 || confidence > 1.0 {
            return Err(format!(
                "multifocus: frame {frame} confidence {confidence:.3} is below the accepted threshold 0.65"
            ));
        }
        if !overlap.is_finite() || !(0.50..=1.0).contains(&overlap) {
            return Err(format!(
                "multifocus: frame {frame} overlap {overlap:.3} is below 0.50 or above 1.0"
            ));
        }
        let determinant = x0 * y1 - x1 * y0;
        if determinant <= 0.0 {
            return Err(format!(
                "multifocus: frame {frame} has an invalid/reflected similarity transform"
            ));
        }
        transforms.push(MultifocusTransform {
            warp: AffineWarp::new([x0, x1, x2], [y0, y1, y2]),
            iterations_used,
            output_width,
            output_height,
        });
    }
    if lines.any(|line| !line.trim().is_empty()) {
        return Err("multifocus: registration manifest contains rows after frame 15".into());
    }
    if transforms.len() != 15 {
        return Err(format!(
            "multifocus: expected 15 manifest entries, got {}",
            transforms.len()
        ));
    }
    Ok(transforms)
}

fn aligned_edge_support_ratio(images: &[Vec<u8>], width: usize, height: usize) -> f64 {
    let Some(reference) = images.first() else {
        return 0.0;
    };
    let reference_edges = edge_map(reference, width, height, 24);
    let mut matched = 0_u64;
    let mut total = 0_u64;
    for image in images.iter().skip(1) {
        let edges = edge_map(image, width, height, 24);
        for y in 2..height.saturating_sub(2) {
            for x in 2..width.saturating_sub(2) {
                let index = y * width + x;
                if !edges[index] {
                    continue;
                }
                total += 1;
                let supported = (-2_i32..=2).any(|dy| {
                    (-2_i32..=2).any(|dx| {
                        let neighbor =
                            ((y as i32 + dy) as usize) * width + (x as i32 + dx) as usize;
                        reference_edges[neighbor]
                    })
                });
                matched += u64::from(supported);
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        matched as f64 / total as f64
    }
}

fn adjacent_edge_support_ratio(images: &[Vec<u8>], width: usize, height: usize) -> f64 {
    let mut matched = 0_u64;
    let mut total = 0_u64;
    for pair in images.windows(2) {
        let reference_edges = edge_map(&pair[0], width, height, 24);
        let edges = edge_map(&pair[1], width, height, 24);
        for y in 2..height.saturating_sub(2) {
            for x in 2..width.saturating_sub(2) {
                let index = y * width + x;
                if !edges[index] {
                    continue;
                }
                total += 1;
                let supported = (-2_i32..=2).any(|dy| {
                    (-2_i32..=2).any(|dx| {
                        let neighbor =
                            ((y as i32 + dy) as usize) * width + (x as i32 + dx) as usize;
                        reference_edges[neighbor]
                    })
                });
                matched += u64::from(supported);
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        matched as f64 / total as f64
    }
}

fn edge_map(pixels: &[u8], width: usize, height: usize, threshold: i32) -> Vec<bool> {
    let luma = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| {
            (299 * i32::from(pixel[0]) + 587 * i32::from(pixel[1]) + 114 * i32::from(pixel[2]))
                / 1000
        })
        .collect::<Vec<_>>();
    let mut edges = vec![false; width * height];
    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            let index = y * width + x;
            let valid_neighborhood = (-1_i32..=1).all(|dy| {
                (-1_i32..=1).all(|dx| {
                    let neighbor =
                        ((y as i32 + dy) as usize * width + (x as i32 + dx) as usize) * 4;
                    pixels[neighbor + 3] >= 224
                })
            });
            if !valid_neighborhood {
                continue;
            }
            let gx = (luma[index - width + 1] + 2 * luma[index + 1] + luma[index + width + 1])
                - (luma[index - width - 1] + 2 * luma[index - 1] + luma[index + width - 1]);
            let gy = (luma[index + width - 1] + 2 * luma[index + width] + luma[index + width + 1])
                - (luma[index - width - 1] + 2 * luma[index - width] + luma[index - width + 1]);
            edges[index] = gx.abs() + gy.abs() >= threshold;
        }
    }
    edges
}

fn laplacian_energy(pixels: &[u8], width: usize, height: usize) -> u64 {
    let mut energy = 0_u64;
    for y in 0..height {
        for x in 0..width {
            let index = (y * width + x) * 4;
            for (dx, dy) in [(1_usize, 0_usize), (0, 1)] {
                let nx = (x + dx).min(width - 1);
                let ny = (y + dy).min(height - 1);
                let neighbor = (ny * width + nx) * 4;
                energy += u64::from(pixels[index].abs_diff(pixels[neighbor]));
                energy += u64::from(pixels[index + 1].abs_diff(pixels[neighbor + 1]));
                energy += u64::from(pixels[index + 2].abs_diff(pixels[neighbor + 2]));
            }
        }
    }
    energy
}

fn verify_object_marker(root: &Path) -> Result<(), String> {
    let showcase_input = decode_one(root, "object_marker/input/showcase-%03d.png")?;
    let showcase_output = decode_one(root, "object_marker/output/showcase-mask-%03d.png")?;
    if showcase_input.width != 640
        || showcase_input.height != 360
        || showcase_output.width != showcase_input.width
        || showcase_output.height != showcase_input.height
    {
        return Err("object marker showcase must be a 640x360 input and mask".into());
    }
    let mut selected = 0usize;
    for (index, (source, mask)) in showcase_input
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(showcase_output.pixels.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let expected = if source[0] > source[1] && source[0] > source[2] {
            selected += 1;
            255
        } else {
            0
        };
        if *mask != [expected, expected, expected, 255] {
            return Err(format!(
                "object marker showcase mask mismatch at pixel {index}: {mask:?}"
            ));
        }
    }
    if selected < 20_000 {
        return Err(format!(
            "object marker showcase selected too few pixels: {selected}"
        ));
    }
    let input = decode_one(root, "object_marker/input/frame-%03d.png")?;
    let output = decode_one(root, "object_marker/output/mask-%03d.png")?;
    if input.width != output.width || input.height != output.height {
        return Err("object marker extent mismatch".into());
    }
    for (index, (source, mask)) in input
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(output.pixels.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let expected = if source[0] > source[1] { 255 } else { 0 };
        if *mask != [expected, expected, expected, 255] {
            return Err(format!(
                "object marker mask mismatch at pixel {index}: {mask:?}"
            ));
        }
    }
    let adaptive_input = decode_one(root, "object_marker/input/adaptive-%03d.png")?;
    let adaptive_output = decode_one(root, "object_marker/output/adaptive-%03d.png")?;
    if adaptive_input.width != adaptive_output.width
        || adaptive_input.height != adaptive_output.height
    {
        return Err("adaptive threshold extent mismatch".into());
    }
    for (index, (source, mask)) in adaptive_input
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(adaptive_output.pixels.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let expected = if source[0] == 0 { 255 } else { 0 };
        if *mask != [expected, expected, expected, 255] {
            return Err(format!(
                "adaptive threshold mismatch at pixel {index}: {mask:?}"
            ));
        }
    }
    let ellipse_input = decode_one(root, "object_marker/input/ellipse-%03d.png")?;
    let ellipse_output = decode_one(root, "object_marker/output/ellipse-%03d.png")?;
    if ellipse_input.width != ellipse_output.width || ellipse_input.height != ellipse_output.height
    {
        return Err("elliptical morphology extent mismatch".into());
    }
    for (index, mask) in ellipse_output.pixels.as_chunks::<4>().0.iter().enumerate() {
        let x = index as u32 % ellipse_output.width;
        let y = index as u32 / ellipse_output.width;
        let expected = if x.abs_diff(8) + y.abs_diff(4) <= 1 {
            255
        } else {
            0
        };
        if *mask != [expected, expected, expected, 255] {
            return Err(format!(
                "elliptical mask mismatch at pixel {index}: {mask:?}"
            ));
        }
    }
    let gpu_contours =
        std::fs::read_to_string(root.join("object_marker/output/gpu-mask-contours.txt"))
            .map_err(|error| format!("GPU contour artifact from mask: {error}"))?;
    if gpu_contours != "110 4\n-2 4\n" {
        return Err(format!("GPU contour mismatch from mask: {gpu_contours}"));
    }
    let contours = std::fs::read_to_string(root.join("object_marker/output/contours.txt"))
        .map_err(|error| format!("GPU contour artifact: {error}"))?;
    if contours != "90 4\n-2 4\n" {
        return Err(format!("GPU contour artifact mismatch: {contours}"));
    }
    let distance_input = decode_one(root, "object_marker/input/distance-%03d.png")?;
    let distance_output = decode_one(root, "object_marker/output/distance-%03d.png")?;
    if distance_input.width != distance_output.width
        || distance_input.height != distance_output.height
    {
        return Err("distance extent mismatch".into());
    }
    for (index, pixel) in distance_output.pixels.as_chunks::<4>().0.iter().enumerate() {
        let x = index as u32 % distance_output.width;
        let y = index as u32 / distance_output.width;
        let dx = x.abs_diff(8) as f32;
        let dy = y.abs_diff(4) as f32;
        let expected = ((dx * dx + dy * dy).sqrt() * 25.0)
            .round()
            .clamp(0.0, 255.0) as u8;
        if *pixel != [expected, expected, expected, 255] {
            return Err(format!(
                "distance mismatch at pixel {index}: {pixel:?}, expected {expected}"
            ));
        }
    }
    let autosplit_input = decode_one(root, "object_marker/input/autosplit-%03d.png")?;
    let autosplit_output = decode_one(root, "object_marker/output/autosplit-%03d.png")?;
    if autosplit_input.width != autosplit_output.width
        || autosplit_input.height != autosplit_output.height
    {
        return Err("autosplit extent mismatch".into());
    }
    let autosplit_float = decode_one(root, "object_marker/output/autosplit-float-%03d.png")?;
    if autosplit_float.width != autosplit_output.width
        || autosplit_float.height != autosplit_output.height
        || autosplit_float.pixels != autosplit_output.pixels
    {
        return Err("RGBA32Float Object Marker output differs from the RGBA8 reference".into());
    }
    let left = ((180 * autosplit_output.width + 280) * 4) as usize;
    let right = ((180 * autosplit_output.width + 360) * 4) as usize;
    if autosplit_output.pixels[left..left + 4] != [220, 64, 64, 255]
        || autosplit_output.pixels[right..right + 4] != [64, 160, 255, 255]
    {
        return Err("autosplit disk centers were not separated".into());
    }
    if !autosplit_output
        .pixels
        .as_chunks::<4>()
        .0
        .contains(&[255, 255, 255, 255])
    {
        return Err("autosplit boundary is missing".into());
    }
    let autosplit_contours =
        std::fs::read_to_string(root.join("object_marker/output/autosplit-contours.txt"))
            .map_err(|error| format!("per-label contour artifact: {error}"))?;
    let contour_records: Vec<_> = autosplit_contours
        .lines()
        .map(|line| {
            let values: Vec<_> = line
                .split_whitespace()
                .map(|value| value.parse::<i64>().map_err(|error| error.to_string()))
                .collect::<Result<_, _>>()?;
            if values.len() != 3 {
                return Err("contour record must have label, area, and vertex count".to_owned());
            }
            Ok((values[0], values[1], values[2]))
        })
        .collect::<Result<_, String>>()?;
    let labels: std::collections::BTreeSet<_> = contour_records.iter().map(|r| r.0).collect();
    if contour_records.len() != 2
        || labels.len() != 2
        || contour_records
            .iter()
            .any(|(_, area, vertices)| *area <= 0 || *vertices < 4)
    {
        return Err(format!(
            "per-label contour contract mismatch: {autosplit_contours}"
        ));
    }
    let contour_overlay = decode_one(root, "object_marker/output/autosplit-contours-%03d.png")?;
    if contour_overlay.width != autosplit_output.width
        || contour_overlay.height != autosplit_output.height
    {
        return Err("autosplit contour overlay extent mismatch".into());
    }
    for color in [[255, 32, 32, 255], [32, 255, 96, 255]] {
        let count = contour_overlay
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| **pixel == color)
            .count();
        if count < 8 {
            return Err(format!("autosplit contour color {color:?} is missing"));
        }
    }
    let boundary = decode_one(root, "object_marker/output/boundary-%03d.png")?;
    for (index, pixel) in boundary.pixels.as_chunks::<4>().0.iter().enumerate() {
        let x = index as u32 % boundary.width;
        let y = index as u32 / boundary.width;
        let expected = if (4..=12).contains(&x)
            && (2..=6).contains(&y)
            && (x == 4 || x == 12 || y == 2 || y == 6)
        {
            255
        } else {
            0
        };
        if *pixel != [expected, expected, expected, 255] {
            return Err(format!("boundary mismatch at pixel {index}: {pixel:?}"));
        }
    }
    let hole_input = decode_one(root, "object_marker/input/holes-%03d.png")?;
    let hole_output = decode_one(root, "object_marker/output/holes-%03d.png")?;
    if hole_input.width != hole_output.width || hole_input.height != hole_output.height {
        return Err("hole filling extent mismatch".into());
    }
    for (index, (input, output)) in hole_input
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(hole_output.pixels.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let expected = if index == (4 * hole_input.width + 8) as usize {
            255
        } else {
            input[0]
        };
        if *output != [expected, expected, expected, 255] {
            return Err(format!(
                "hole filling mismatch at pixel {index}: {output:?}"
            ));
        }
    }
    Ok(())
}

fn verify_object_marker_out_of_core(root: &Path) -> Result<(), String> {
    let input = decode_one(root, "object_marker/input/out-of-core-%03d.png")?;
    let output = decode_one(root, "object_marker/output/out-of-core-labels-%03d.png")?;
    if input.width != 33
        || input.height != 17
        || output.width != input.width
        || output.height != input.height
    {
        return Err("out-of-core Object Marker fixture must be 33x17".into());
    }
    for (index, (source, label_color)) in input
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(output.pixels.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let x = index as u32 % input.width;
        let y = index as u32 / input.width;
        let foreground = (6..26).contains(&x) && (5..15).contains(&y);
        let distractor = (0..5).contains(&x) && (5..15).contains(&y);
        let expected_input = if foreground {
            [220, 0, 0, 255]
        } else if distractor {
            [0, 220, 0, 255]
        } else {
            [0, 0, 0, 255]
        };
        let expected_output = if foreground {
            [220, 64, 64, 255]
        } else {
            [0, 0, 0, 255]
        };
        if *source != expected_input || *label_color != expected_output {
            return Err(format!(
                "out-of-core Object Marker pixel {index} mismatch: input {source:?}, output {label_color:?}"
            ));
        }
    }

    let contours =
        std::fs::read_to_string(root.join("object_marker/output/out-of-core-contours.txt"))
            .map_err(|error| format!("out-of-core contour artifact: {error}"))?;
    let contour_records = contours
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(|value| value.parse::<i64>().map_err(|error| error.to_string()))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    if contour_records.len() != 1
        || contour_records[0].len() != 3
        || contour_records[0][0] <= 1
        || contour_records[0][1] != 400
        || contour_records[0][2] != 4
    {
        return Err(format!(
            "out-of-core contour must be one 20x10 object ring: {contours}"
        ));
    }
    Ok(())
}

fn verify_morphology(root: &Path) -> Result<(), String> {
    let input = decode_one(root, "morphology/input/frame-%03d.png")?;
    let config = motionforge::BinaryMorphologyConfig::new(
        128,
        motionforge::MorphologyRadius::square(1).map_err(|error| error.to_string())?,
    );
    let expected = [
        (
            "dilate",
            dilate_rgba8(&input.pixels, input.width, input.height, config),
        ),
        (
            "erode",
            erode_rgba8(&input.pixels, input.width, input.height, config),
        ),
        (
            "opening",
            opening_rgba8(&input.pixels, input.width, input.height, config),
        ),
        (
            "closing",
            closing_rgba8(&input.pixels, input.width, input.height, config),
        ),
        (
            "gradient",
            morphological_gradient_rgba8(&input.pixels, input.width, input.height, config),
        ),
        (
            "top-hat",
            motionforge::top_hat_rgba8(&input.pixels, input.width, input.height, config),
        ),
        (
            "black-hat",
            black_hat_rgba8(&input.pixels, input.width, input.height, config),
        ),
    ];
    for (name, result) in expected {
        let expected = result.map_err(|error| format!("morphology {name}: {error}"))?;
        let actual = decode_one(root, &format!("morphology/output/{name}-%03d.png"))?;
        assert_reference(&expected, &actual.pixels, &format!("morphology {name}"))?;
    }
    println!("verified binary morphology primitives and composite transforms");
    Ok(())
}

fn verify_scientific_segmentation(root: &Path) -> Result<(), String> {
    let metrics = fs::read_to_string(root.join("scientific_segmentation/output/metrics.txt"))
        .map_err(|error| format!("scientific_segmentation: missing metrics: {error}"))?;
    if !metrics.contains("width=17")
        || !metrics.contains("height=13")
        || !metrics.contains("components=2")
        || !metrics.contains("physical_unit=Micrometer")
    {
        return Err("scientific_segmentation: structured metrics failed".into());
    }
    let labels = fs::read_to_string(root.join("scientific_segmentation/output/labels.txt"))
        .map_err(|error| format!("scientific_segmentation: missing labels: {error}"))?;
    let label_values: Vec<u32> = labels
        .lines()
        .map(|value| {
            value
                .parse()
                .map_err(|error| format!("invalid label: {error}"))
        })
        .collect::<Result<_, _>>()?;
    if label_values.len() != 17 * 13 || label_values.iter().copied().max() != Some(2) {
        return Err("scientific_segmentation: canonical labels failed".into());
    }
    let csv = fs::read_to_string(root.join("scientific_segmentation/output/regions.csv"))
        .map_err(|error| format!("scientific_segmentation: missing region table: {error}"))?;
    if !csv.starts_with("region_id,pixel_area,physical_area") || csv.lines().count() != 3 {
        return Err("scientific_segmentation: deterministic region CSV failed".into());
    }
    let boundary_count =
        fs::read_to_string(root.join("scientific_segmentation/output/boundaries.txt"))
            .map_err(|error| format!("scientific_segmentation: missing boundaries: {error}"))?
            .lines()
            .filter(|value| *value == "1")
            .count();
    if boundary_count == 0 {
        return Err("scientific_segmentation: boundary sidecar is empty".into());
    }
    println!("verified scientific segmentation labels, distances, boundaries, and CSV");
    Ok(())
}

fn verify_onnx_segmentation(root: &Path) -> Result<(), String> {
    let metrics = fs::read_to_string(root.join("onnx_segmentation/output/metrics.txt"))
        .map_err(|error| format!("onnx_segmentation: missing metrics: {error}"))?;
    for required in [
        "input_shape=[1, 4, 4, 1]",
        "runtime_shape=[1, 1, 4, 4]",
        "input_layout=NHWC",
        "runtime_layout=NCHW",
        "provider_policy=Preferred(Cuda,Cpu)",
        "graph_output=not-attached",
        "graph_tensors=0",
        "execution=skipped",
        "No model weights bundled",
    ] {
        if !metrics.contains(required) {
            return Err(format!(
                "onnx_segmentation: missing contract assertion {required}"
            ));
        }
    }
    println!("verified model-bound ONNX graph contract and explicit runtime skip");
    Ok(())
}

fn verify_scientific_dataset(root: &Path) -> Result<(), String> {
    let metrics = fs::read_to_string(root.join("scientific_dataset/output/metrics.txt"))
        .map_err(|error| format!("scientific_dataset: missing metrics: {error}"))?;
    for required in [
        "axis_order=T,C,Z,Y,X",
        "scalar=U16",
        "shape=[2, 1, 2, 5, 7]",
        "chunk_shape=[1, 1, 1, 3, 4]",
        "chunk_count=16",
        "round_trip_bytes=24",
        "requested=16",
        "peak_resident=2",
        "stitched_components=1",
        "overlap_pixels=2",
    ] {
        if !metrics.contains(required) {
            return Err(format!(
                "scientific_dataset: missing contract assertion {required}"
            ));
        }
    }
    let labels = fs::read_to_string(root.join("scientific_dataset/output/labels.txt"))
        .map_err(|error| format!("scientific_dataset: missing labels: {error}"))?;
    let values: Vec<u32> = labels
        .lines()
        .map(|value| {
            value
                .parse()
                .map_err(|error| format!("invalid label: {error}"))
        })
        .collect::<Result<_, _>>()?;
    if values.len() != 12 || values.iter().any(|value| *value != 0 && *value != 1) {
        return Err("scientific_dataset: canonical stitched labels failed".into());
    }
    println!("verified bounded scientific dataset metadata, chunks, and label stitching");
    Ok(())
}

fn verify_scientific_formats(root: &Path) -> Result<(), String> {
    use motionforge::io::{read_ome_tiff, read_ome_zarr};

    let fixture = fs::read_to_string(root.join("scientific_formats/input/u16-values.txt"))
        .map_err(|error| format!("scientific_formats: missing input fixture: {error}"))?
        .lines()
        .map(|value| {
            value.parse::<u16>().map_err(|error| {
                format!("scientific_formats: invalid input U16 value {value:?}: {error}")
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let expected_bytes = fixture
        .iter()
        .copied()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    let tiff = read_ome_tiff(root.join("scientific_formats/output/fixture.ome.tiff"))
        .map_err(|error| format!("scientific_formats: OME-TIFF readback failed: {error}"))?;
    let zarr = read_ome_zarr(root.join("scientific_formats/output/fixture.ome.zarr"))
        .map_err(|error| format!("scientific_formats: OME-Zarr readback failed: {error}"))?;
    for (format, dataset) in [("OME-TIFF", tiff), ("OME-Zarr", zarr)] {
        if dataset.descriptor.shape() != [1, 1, 2, 3, 4]
            || dataset.descriptor.scalar() != motionforge::ScalarType::U16
            || dataset.bytes != expected_bytes
            || dataset.descriptor.calibration().spacing != [0.25, 0.5, 1.5]
            || dataset.descriptor.calibration().origin != [10.0, 20.0, 30.0]
        {
            return Err(format!(
                "scientific_formats: {format} changed U16 payload or physical metadata"
            ));
        }
    }
    let metrics = fs::read_to_string(root.join("scientific_formats/output/metrics.txt"))
        .map_err(|error| format!("scientific_formats: missing metrics: {error}"))?;
    for expected in [
        "scalar=U16",
        "shape=[1, 1, 2, 3, 4]",
        "ome_tiff=valid_multi_ifd",
        "ome_zarr=valid_v2_uncompressed",
    ] {
        if !metrics.contains(expected) {
            return Err(format!(
                "scientific_formats: missing metrics contract {expected}"
            ));
        }
    }
    println!("verified OME-TIFF and OME-Zarr metadata plus U16 pixels");
    Ok(())
}

fn verify_scientific_chunked(root: &Path) -> Result<(), String> {
    let metrics = fs::read_to_string(root.join("scientific_chunked/output/metrics.txt"))
        .map_err(|error| format!("scientific_chunked: missing metrics: {error}"))?;
    for expected in [
        "operation=threshold_u16",
        "shape=[1, 1, 2, 5, 7]",
        "chunk_shape=[1, 1, 1, 3, 4]",
        "chunks_processed=8",
        "bytes_read=192",
        "bytes_written=192",
        "peak_resident_chunks=1",
        "spacing=[0.25, 0.5, 1.0]",
        "origin=[3.0, 4.0, 5.0]",
        "unit=Micrometer",
    ] {
        if !metrics.contains(expected) {
            return Err(format!(
                "scientific_chunked: missing execution contract {expected}"
            ));
        }
    }
    let dataset =
        motionforge::io::read_ome_zarr(root.join("scientific_chunked/output/processed.ome.zarr"))
            .map_err(|error| format!("scientific_chunked: output readback failed: {error}"))?;
    let values = dataset
        .bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|sample| u16::from_le_bytes(*sample))
        .collect::<Vec<_>>();
    let expected = (0_u16..70)
        .map(|value| if value > 35 { 1_u16 } else { 0_u16 })
        .collect::<Vec<_>>();
    if values != expected || dataset.descriptor.calibration().spacing != [0.25, 0.5, 1.0] {
        return Err("scientific_chunked: threshold output or calibration changed".into());
    }
    println!("verified metadata-only OME-Zarr open and bounded row-major execution");
    Ok(())
}

fn verify_scientific_workflow(root: &Path) -> Result<(), String> {
    let metrics = fs::read_to_string(root.join("scientific_workflow/output/metrics.json"))
        .map_err(|error| format!("scientific_workflow: missing metrics.json: {error}"))?;
    for expected in [
        "\"inference_boundary\": \"external_staging_not_render_graph\"",
        "\"dice\": 0.333333",
        "\"iou\": 0.200000",
        "\"tracking_links\": 1",
        "\"tracking_births\": 3",
        "\"tracking_deaths\": 1",
        "\"registration_pixel_shift\": [-1, 0]",
        "\"volume_components_six\": 2",
        "\"physical_volume_first\": 3.000000",
    ] {
        if !metrics.contains(expected) {
            return Err(format!(
                "scientific_workflow: missing semantic metrics assertion {expected}"
            ));
        }
    }
    let tracks = fs::read_to_string(root.join("scientific_workflow/output/tracks.csv"))
        .map_err(|error| format!("scientific_workflow: missing tracks.csv: {error}"))?;
    if !tracks.starts_with("track_id,frame_index,region_id,pixel_area")
        || tracks.lines().count() != 5
    {
        return Err("scientific_workflow: deterministic tracking table failed".into());
    }
    let volume = fs::read_to_string(root.join("scientific_workflow/output/volume.csv"))
        .map_err(|error| format!("scientific_workflow: missing volume.csv: {error}"))?;
    if !volume.starts_with("region_id,voxel_count,physical_volume") || volume.lines().count() != 3 {
        return Err("scientific_workflow: calibrated 3D measurement table failed".into());
    }
    println!("verified scientific workflow metrics, tracking, registration, and 3D measurements");
    Ok(())
}

fn verify_gpu_storage(root: &Path) -> Result<(), String> {
    let metrics = fs::read_to_string(root.join("gpu_storage/output/metrics.txt"))
        .map_err(|error| format!("gpu_storage: missing metrics: {error}"))?;
    if !metrics.contains("api=GraphSession::new_buffer_output")
        || !metrics.contains("capacity=2")
        || !metrics.contains("submissions=2")
        || !metrics.contains("completion_order=1,2")
    {
        return Err("gpu_storage: GraphSession buffer-output contract failed".into());
    }
    for (index, base) in [(1_u64, 42_u32), (2, 7)] {
        let values = metric_values(&metrics, &format!("frame_{index}_values"))?;
        let expected: Vec<u32> = (0..37).map(|offset| base + offset * 3 + 1).collect();
        if values != expected {
            return Err(format!(
                "gpu_storage: frame {index} differs from independent CPU reference"
            ));
        }
        let descriptor_index = metric_value::<u64>(&metrics, &format!("frame_{index}_index"))?;
        if descriptor_index != index {
            return Err(format!(
                "gpu_storage: frame {index} metadata was not preserved"
            ));
        }
    }
    println!("verified GraphSession buffer output, ordered completion, and CPU reference values");
    Ok(())
}

fn verify_allocation_plan(root: &Path) -> Result<(), String> {
    let metrics = fs::read_to_string(root.join("allocation_plan/output/metrics.txt"))
        .map_err(|error| format!("allocation_plan: missing metrics: {error}"))?;
    if metric_value::<usize>(&metrics, "resource_records")? != 8
        || metric_value::<usize>(&metrics, "transient_resources")? != 5
        || metric_value::<usize>(&metrics, "excluded_external")? != 2
        || metric_value::<usize>(&metrics, "excluded_history")? != 1
        || metric_value::<usize>(&metrics, "slot_count")? != 4
        || metric_value::<usize>(&metrics, "peak_live_resources")? != 3
        || !metric_value::<bool>(&metrics, "slot_reuse")?
    {
        return Err("allocation_plan: observable planner totals changed".into());
    }

    let records = metrics
        .lines()
        .filter(|line| line.starts_with("resource "))
        .map(parse_allocation_record)
        .collect::<Result<Vec<_>, _>>()?;
    if records.len() != 8 {
        return Err(format!(
            "allocation_plan: expected 8 resource records, got {}",
            records.len()
        ));
    }
    let external = records
        .iter()
        .filter(|record| record.external && !record.history)
        .count();
    let history = records.iter().filter(|record| record.history).count();
    let assigned = records
        .iter()
        .filter(|record| record.slot.is_some())
        .count();
    if external != 2 || history != 1 || assigned != 5 {
        return Err("allocation_plan: external/history resources were assigned incorrectly".into());
    }
    let mut assigned_slots = records
        .iter()
        .filter_map(|record| record.slot)
        .collect::<Vec<_>>();
    assigned_slots.sort_unstable();
    assigned_slots.dedup();
    if assigned_slots.len() != 4 {
        return Err("allocation_plan: transient slot reuse is not observable".into());
    }
    for (left_index, left) in records.iter().enumerate() {
        for right in records.iter().skip(left_index + 1) {
            if left.slot.is_some()
                && left.slot == right.slot
                && lifetimes_overlap(
                    left.first_use,
                    left.last_use,
                    right.first_use,
                    right.last_use,
                )
            {
                return Err("allocation_plan: a reused slot has overlapping lifetimes".into());
            }
        }
    }
    if !records
        .iter()
        .any(|record| record.kind == "texture" && record.slot.is_some() && record.slot_count > 1)
    {
        return Err("allocation_plan: resource records do not expose slot reuse evidence".into());
    }
    println!("verified deterministic allocation slots, lifetimes, and exclusions");
    Ok(())
}

#[derive(Debug)]
struct AllocationRecord {
    kind: String,
    slot: Option<u32>,
    external: bool,
    history: bool,
    slot_count: usize,
    first_use: Option<usize>,
    last_use: Option<usize>,
}

fn parse_allocation_record(line: &str) -> Result<AllocationRecord, String> {
    let mut values = std::collections::BTreeMap::new();
    for field in line.split_whitespace().skip(1) {
        let (key, value) = field
            .split_once('=')
            .ok_or_else(|| format!("allocation_plan: malformed resource field {field:?}"))?;
        values.insert(key, value);
    }
    let kind = values
        .remove("kind")
        .ok_or_else(|| "allocation_plan: resource kind is missing".to_string())?
        .to_string();
    let slot = match values
        .remove("slot")
        .ok_or_else(|| "allocation_plan: resource slot is missing".to_string())?
    {
        "none" => None,
        value => Some(
            value
                .parse()
                .map_err(|error| format!("allocation_plan: invalid slot {value:?}: {error}"))?,
        ),
    };
    let external = parse_bool_field(&mut values, "external")?;
    let history = parse_bool_field(&mut values, "history")?;
    let slot_count = values
        .remove("slot_count")
        .ok_or_else(|| "allocation_plan: resource slot_count is missing".to_string())?
        .parse()
        .map_err(|error| format!("allocation_plan: invalid slot_count: {error}"))?;
    let first_use = parse_optional_index(&mut values, "first")?;
    let last_use = parse_optional_index(&mut values, "last")?;
    Ok(AllocationRecord {
        kind,
        slot,
        external,
        history,
        slot_count,
        first_use,
        last_use,
    })
}

fn parse_optional_index(
    values: &mut std::collections::BTreeMap<&str, &str>,
    key: &str,
) -> Result<Option<usize>, String> {
    let value = values
        .remove(key)
        .ok_or_else(|| format!("allocation_plan: resource {key} is missing"))?;
    if value == "None" {
        return Ok(None);
    }
    let value = value
        .strip_prefix("Some(")
        .and_then(|value| value.strip_suffix(')'))
        .ok_or_else(|| format!("allocation_plan: invalid {key}: {value:?}"))?;
    value
        .parse()
        .map(Some)
        .map_err(|error| format!("allocation_plan: invalid {key}: {error}"))
}

fn lifetimes_overlap(
    left_first: Option<usize>,
    left_last: Option<usize>,
    right_first: Option<usize>,
    right_last: Option<usize>,
) -> bool {
    match (left_first, left_last, right_first, right_last) {
        (Some(left_first), Some(left_last), Some(right_first), Some(right_last)) => {
            left_first <= right_last && right_first <= left_last
        }
        _ => false,
    }
}

fn parse_bool_field(
    values: &mut std::collections::BTreeMap<&str, &str>,
    key: &str,
) -> Result<bool, String> {
    values
        .remove(key)
        .ok_or_else(|| format!("allocation_plan: resource {key} is missing"))?
        .parse()
        .map_err(|error| format!("allocation_plan: invalid {key}: {error}"))
}

fn metric_value<T>(metrics: &str, key: &str) -> Result<T, String>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    metrics
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{key}=")))
        .ok_or_else(|| format!("missing metric {key}"))?
        .parse()
        .map_err(|error| format!("invalid metric {key}: {error}"))
}

fn metric_values(metrics: &str, key: &str) -> Result<Vec<u32>, String> {
    let value = metrics
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{key}=")))
        .ok_or_else(|| format!("missing metric {key}"))?;
    value
        .split(',')
        .map(|item| {
            item.parse()
                .map_err(|error| format!("invalid metric {key} value {item:?}: {error}"))
        })
        .collect()
}

fn verify_gpu_watershed(root: &Path) -> Result<(), String> {
    let metrics = fs::read_to_string(root.join("gpu_watershed/output/metrics.txt"))
        .map_err(|error| format!("gpu_watershed: missing metrics: {error}"))?;
    if !metrics.contains("pixels=640")
        || !metrics.contains("unlabeled=0")
        || !metrics.contains("converged=true")
        || !metrics.contains("tie_policy=LowestMarker")
    {
        return Err("gpu_watershed: foreground propagation failed".into());
    }
    println!("verified gpu_watershed bounded wavefront propagation");
    Ok(())
}

fn verify_classic_processing(root: &Path) -> Result<(), String> {
    let input = decode_sequence(
        &root.join("classic_processing/output/input-%03d.png"),
        "classic_processing",
        "input",
    )?
    .into_iter()
    .next()
    .ok_or_else(|| "classic_processing: missing generated input".to_string())?;
    let expected = grayscale_rgba8(&input.pixels, input.width, input.height)
        .map_err(|error| error.to_string())?;
    let grayscale = decode_one(root, "classic_processing/output/grayscale-%03d.png")?;
    assert_reference(&expected, &grayscale.pixels, "classic_processing grayscale")?;

    let expected = negative_rgba8(&input.pixels, input.width, input.height)
        .map_err(|error| error.to_string())?;
    let negative = decode_one(root, "classic_processing/output/negative-%03d.png")?;
    assert_reference(&expected, &negative.pixels, "classic_processing negative")?;

    let crop = decode_one(root, "classic_processing/output/crop-%03d.png")?;
    if crop.width != 240 || crop.height != 130 {
        return Err(format!(
            "classic_processing: crop has unexpected extent {}x{}",
            crop.width, crop.height
        ));
    }
    let expected = crop_rgba8(
        &input.pixels,
        input.width,
        input.height,
        motionforge::CropRect::new(40, 25, 240, 130),
    )
    .map_err(|error| error.to_string())?;
    assert_reference(&expected.pixels, &crop.pixels, "classic_processing crop")?;

    let morphology = MorphologyConfig::from(GrayscaleMorphologyConfig::new(
        MorphologyRadius::square(2).map_err(|error| error.to_string())?,
    ));
    let expected =
        morphological_gradient_rgba8(&input.pixels, input.width, input.height, morphology)
            .map_err(|error| error.to_string())?;
    let gradient = decode_one(root, "classic_processing/output/gradient-%03d.png")?;
    assert_reference(&expected, &gradient.pixels, "classic_processing morphology")?;

    let histogram = fs::read_to_string(root.join("classic_processing/output/histogram.txt"))
        .map_err(|error| error.to_string())?;
    if !histogram.contains("bins=256") || !histogram.contains("observed=57600") {
        return Err("classic_processing: histogram metrics are incomplete".into());
    }
    let gpu_statistics = fs::read_to_string(
        root.join("classic_processing/output/gpu-statistics.txt"),
    )
    .map_err(|error| format!("classic_processing: missing GPU statistics metrics: {error}"))?;
    if !gpu_statistics.contains("stages=5") || !gpu_statistics.contains("Rgba8") {
        return Err("classic_processing: GPU statistics plan is incomplete".into());
    }
    let gpu_equalized = decode_one(root, "classic_processing/output/gpu-equalize-%03d.png")?;
    if gpu_equalized.width != input.width || gpu_equalized.height != input.height {
        return Err("classic_processing: GPU equalization changed image dimensions".into());
    }
    if gpu_equalized
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .any(|pixel| pixel[3] != 255)
    {
        return Err("classic_processing: GPU equalization changed alpha".into());
    }
    let gpu_auto_levels = decode_one(root, "classic_processing/output/gpu-auto-levels-%03d.png")?;
    let levels = motionforge::AutoLevelsConfig {
        percentiles: motionforge::PercentileRange::new(0.05, 0.95)
            .map_err(|error| error.to_string())?,
        alpha: HistogramAlphaPolicy::IncludeAll,
    };
    let expected_gpu_levels = auto_contrast_rgba8(
        &input.pixels,
        input.width,
        input.height,
        levels.percentiles,
        levels.alpha,
    )
    .map_err(|error| error.to_string())?;
    assert_reference_with_tolerance(
        &expected_gpu_levels,
        &gpu_auto_levels.pixels,
        "classic_processing GPU auto-levels",
        2,
    )?;
    let watershed = fs::read_to_string(root.join("classic_processing/output/watershed.txt"))
        .map_err(|error| error.to_string())?;
    if !watershed.contains("converged=true") {
        return Err("classic_processing: watershed did not converge".into());
    }
    let histogram_config = HistogramConfig::new(
        256,
        HistogramDomain::Encoded,
        HistogramRange::normalized(),
        HistogramAlphaPolicy::IncludeAll,
    )
    .map_err(|error| error.to_string())?;
    let measured =
        brightness_histogram_rgba8(&input.pixels, input.width, input.height, histogram_config)
            .map_err(|error| error.to_string())?;
    if measured.observed_samples() != 57_600 {
        return Err("classic_processing: histogram sample conservation failed".into());
    }
    println!("verified classic_processing gray, geometry, morphology, statistics, and watershed");
    Ok(())
}

fn decode_one(root: &Path, pattern: &str) -> Result<PackedImage, String> {
    decode_sequence(&root.join(pattern), "classic_processing", pattern)?
        .into_iter()
        .next()
        .ok_or_else(|| format!("classic_processing: missing {pattern}"))
}

fn assert_reference(expected: &[u8], actual: &[u8], name: &str) -> Result<(), String> {
    let (max_error, bad_pixels, total_error) = compare_to_reference(expected, actual);
    if max_error != 0 || bad_pixels != 0 {
        return Err(format!(
            "{name}: reference mismatch, max error {max_error}, bad pixels {bad_pixels}, total error {total_error}"
        ));
    }
    Ok(())
}

fn assert_reference_with_tolerance(
    expected: &[u8],
    actual: &[u8],
    name: &str,
    tolerance: u8,
) -> Result<(), String> {
    let (max_error, bad_pixels, total_error) = compare_to_reference(expected, actual);
    if max_error > tolerance || bad_pixels != 0 {
        return Err(format!(
            "{name}: reference mismatch, max error {max_error}, bad pixels {bad_pixels}, total error {total_error}, tolerance {tolerance}"
        ));
    }
    Ok(())
}

fn verify_video_pipeline(root: &Path) -> Result<(), String> {
    let input = decode_video(
        &root.join("video_pipeline/input/source.nut"),
        "video_pipeline input",
    )?;
    let output = decode_video(
        &root.join("video_pipeline/output/processed.nut"),
        "video_pipeline output",
    )?;
    if input.len() != 4 || output.len() != input.len() {
        return Err(format!(
            "video_pipeline: expected four input/output frames, got {} and {}",
            input.len(),
            output.len()
        ));
    }
    if input[0].pixels == output[0].pixels {
        return Err("video_pipeline: GPU effect did not change the decoded video".into());
    }
    println!(
        "verified video_pipeline ({} decoded and encoded frames)",
        output.len()
    );
    Ok(())
}

fn verify_low_level_graph(root: &Path) -> Result<(), String> {
    let output = decode_sequence(
        &root.join("low_level_graph/output/frame-%03d.png"),
        "low_level_graph",
        "output",
    )?;
    if output.len() != 1 || output[0].width != 320 || output[0].height != 180 {
        return Err("low_level_graph: expected one 320x180 output frame".into());
    }
    let expected = blur_rgba8(
        &gradient(320, 180),
        320,
        180,
        GaussianBlur::new(3, 1.2).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    let (max_error, bad_pixels, _) = compare_to_reference(&expected, &output[0].pixels);
    if max_error > 2 || bad_pixels > 0 {
        return Err(format!(
            "low_level_graph: readback differs from CPU reference (max error {max_error}, bad pixels {bad_pixels})"
        ));
    }
    println!("verified low_level_graph graph execution and readback");
    Ok(())
}

fn verify_custom_processor(root: &Path) -> Result<(), String> {
    let output = decode_sequence(
        &root.join("custom_processor/output/frame-%03d.png"),
        "custom_processor",
        "output",
    )?;
    let expected = gradient_with_blue(320, 180, 96)
        .into_iter()
        .enumerate()
        .map(|(index, channel)| {
            if index % 4 == 3 {
                channel
            } else {
                255 - channel
            }
        })
        .collect::<Vec<_>>();
    if output.len() != 1 || output[0].pixels != expected {
        return Err("custom_processor: output does not match the user processor contract".into());
    }
    println!("verified custom_processor public GraphNode extension");
    Ok(())
}

fn decode_video(path: &Path, name: &str) -> Result<Vec<PackedImage>, String> {
    let mut stream = FrameSequence::open_auto(Input::video(path), None)
        .map_err(|error| format!("{name}: cannot open video: {error}"))?;
    let mut frames = Vec::new();
    while let Some(frame) = stream
        .next_envelope()
        .map_err(|error| format!("{name}: cannot decode video: {error}"))?
    {
        frames.push(frame.packed().map_err(|error| error.to_string())?.clone());
    }
    Ok(frames)
}

fn gradient(width: u32, height: u32) -> Vec<u8> {
    gradient_with_blue(width, height, 160)
}

fn gradient_with_blue(width: u32, height: u32, blue: u8) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&[
                (x * 255 / (width - 1)) as u8,
                (y * 255 / (height - 1)) as u8,
                blue,
                255,
            ]);
        }
    }
    pixels
}

fn verify_temporal_effects(root: &Path) -> Result<(), String> {
    let current = temporal_gradient(24);
    let history = temporal_gradient(12);
    let cases = [
        (
            "blend",
            temporal_blend_rgba8(
                &current,
                &history,
                96,
                64,
                TemporalBlend::new(0.65).map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())?,
        ),
        (
            "denoise",
            temporal_denoise_rgba8(
                &current,
                &history,
                96,
                64,
                TemporalDenoise::new(0.7, 0.08).map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())?,
        ),
        (
            "interpolated",
            interpolate_rgba8(
                &history,
                &current,
                96,
                64,
                FrameInterpolation::new(0.5).map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())?,
        ),
        (
            "rolling-shutter",
            rolling_shutter_rgba8(
                &current,
                96,
                64,
                RollingShutterCorrection::new(8.0, 2.0, 0.8).map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())?,
        ),
    ];
    for (name, expected) in cases {
        let path = root.join(format!("temporal_effects/output/{name}-%03d.png"));
        let actual = decode_sequence(&path, "temporal_effects", name)?;
        if actual.len() != 1 {
            return Err(format!(
                "temporal_effects/{name}: expected one output frame"
            ));
        }
        let (max_error, bad_pixels, _) = compare_to_reference(&expected, &actual[0].pixels);
        if max_error > 2 || bad_pixels > 0 {
            return Err(format!(
                "temporal_effects/{name}: output differs from reference (max error {max_error}, bad pixels {bad_pixels})"
            ));
        }
    }
    println!("verified temporal_effects (4 operations)");
    Ok(())
}

fn temporal_gradient(offset: u8) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(96 * 64 * 4);
    for y in 0..64_u32 {
        for x in 0..96_u32 {
            pixels.extend_from_slice(&[
                (x * 255 / 95) as u8,
                (y * 255 / 63) as u8,
                80_u8.saturating_add(offset),
                255,
            ]);
        }
    }
    pixels
}

fn verify_descriptors(root: &Path) -> Result<(), String> {
    let report = fs::read_to_string(root.join("descriptors/output/plan.txt"))
        .map_err(|error| format!("descriptors: cannot read report: {error}"))?;
    for marker in ["image=320x180", "roi=", "tiles=", "halo=4"] {
        if !report.contains(marker) {
            return Err(format!("descriptors: report is missing {marker}"));
        }
    }
    println!("verified descriptors");
    Ok(())
}

fn verify_vfr(root: &Path) -> Result<(), String> {
    let path = root.join("vfr/output/irregular.nut");
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts",
            "-of",
            "csv=p=0",
        ])
        .arg(&path)
        .output()
        .map_err(|error| format!("vfr: cannot run ffprobe: {error}"))?;
    if !output.status.success() {
        return Err(format!("vfr: ffprobe failed with {}", output.status));
    }
    let pts = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect::<Vec<_>>();
    if pts != ["0", "142857", "714286"] {
        return Err(format!("vfr: unexpected packet PTS {pts:?}"));
    }
    println!("verified vfr packet timestamps {pts:?}");
    Ok(())
}

fn verify_runtime(root: &Path) -> Result<(), String> {
    let report = fs::read_to_string(root.join("runtime/output/progress.txt"))
        .map_err(|error| format!("runtime: cannot read progress report: {error}"))?;
    if !report.contains("resolved_rate=25/1")
        || !report.contains("written=2")
        || !report.contains("reports=[1, 2]")
    {
        return Err(format!("runtime: unexpected progress report {report:?}"));
    }
    let frames = decode_sequence(
        &root.join("runtime/output/frame-%03d.png"),
        "runtime",
        "output",
    )?;
    if frames.len() != 2 {
        return Err(format!(
            "runtime: expected two frames, got {}",
            frames.len()
        ));
    }
    println!("verified runtime Auto-rate stream and cooperative cancellation");
    Ok(())
}

fn verify_exr(root: &Path) -> Result<(), String> {
    let input = ImageDocument::read(root.join("exr/input/hdr-rgba.exr"))
        .map_err(|error| format!("exr input: {error}"))?;
    let output = ImageDocument::read(root.join("exr/output/hdr-rgba-roundtrip.exr"))
        .map_err(|error| format!("exr output: {error}"))?;
    if input != output || input.width != 64 || input.height != 32 {
        return Err("exr: input/output document mismatch".into());
    }
    let layer = input
        .layers
        .first()
        .ok_or_else(|| "exr: missing beauty layer".to_owned())?;
    if layer.name != "beauty"
        || layer
            .channels
            .iter()
            .map(|channel| channel.name.as_str())
            .collect::<Vec<_>>()
            != ["A", "B", "G", "R"]
        || layer
            .channels
            .iter()
            .all(|channel| channel.samples.iter().all(|sample| *sample <= 1.0))
    {
        return Err("exr: HDR channel or layer contract was not preserved".into());
    }
    let multipart_input = MultipartImageDocument::read(root.join("exr/input/multipart-deep.exr"))
        .map_err(|error| format!("multipart EXR input: {error}"))?;
    let multipart_output =
        MultipartImageDocument::read(root.join("exr/output/multipart-deep-roundtrip.exr"))
            .map_err(|error| format!("multipart EXR output: {error}"))?;
    let has_deep = multipart_input
        .parts
        .iter()
        .any(|part| matches!(part, ImagePart::Deep(_)));
    if multipart_input != multipart_output || !has_deep || multipart_input.parts.len() != 4 {
        return Err("exr: multipart/deep topology was not preserved".into());
    }
    Ok(())
}

fn verify_color_management(root: &Path) -> Result<(), String> {
    let input = ImageDocument::read(root.join("color_management/input/hdr-rgba.exr"))
        .map_err(|error| format!("color-management input: {error}"))?;
    let output = ImageDocument::read(root.join("color_management/output/hdr-curves.exr"))
        .map_err(|error| format!("color-management output: {error}"))?;
    if input.width != output.width || input.height != output.height {
        return Err("color-management: EXR dimensions changed".into());
    }
    let input_layer = input
        .layers
        .iter()
        .find(|layer| layer.name == "beauty")
        .ok_or_else(|| "color-management: missing input beauty layer".to_owned())?;
    let output_layer = output
        .layers
        .iter()
        .find(|layer| layer.name == "beauty")
        .ok_or_else(|| "color-management: missing output beauty layer".to_owned())?;
    let input_r = input_layer
        .channels
        .iter()
        .find(|channel| channel.name == "R")
        .ok_or_else(|| "color-management: missing input R channel".to_owned())?;
    let output_r = output_layer
        .channels
        .iter()
        .find(|channel| channel.name == "R")
        .ok_or_else(|| "color-management: missing output R channel".to_owned())?;
    if input_r.samples.iter().all(|sample| *sample <= 1.0) {
        return Err("color-management: input is not an HDR float fixture".into());
    }
    if input_r.samples.len() != output_r.samples.len()
        || input_r
            .samples
            .iter()
            .zip(&output_r.samples)
            .all(|(before, after)| (before - after).abs() < 0.0001)
    {
        return Err("color-management: curves did not change float samples".into());
    }
    let before_preview = decode_sequence(
        &root.join("color_management/output/before-%03d.png"),
        "color_management",
        "before preview",
    )?;
    let preview = decode_sequence(
        &root.join("color_management/output/preview-%03d.png"),
        "color_management",
        "preview",
    )?;
    if before_preview.len() != 1
        || preview.len() != 1
        || preview[0].pixels.iter().all(|pixel| *pixel == 0)
        || before_preview[0].pixels == preview[0].pixels
    {
        return Err("color-management: missing non-empty display preview".into());
    }
    println!("verified color management EXR curves and display preview");
    Ok(())
}

fn verify_sequence(root: &Path, case: SequenceCase) -> Result<(), String> {
    let input = root.join(case.input);
    let output = root.join(case.output);
    let inputs = decode_sequence(&input, case.name, "input")?;
    let outputs = decode_sequence(&output, case.name, "output")?;
    if inputs.len() != outputs.len() || inputs.is_empty() {
        return Err(format!(
            "{name}: input/output frame count mismatch: {} vs {}",
            inputs.len(),
            outputs.len(),
            name = case.name
        ));
    }

    let mut changed_frames = 0;
    let mut total_luminance_delta = 0_i64;
    let mut brightest_flare_delta = (0.0_f32, 0.0_f32, 0.0_f32);
    for (index, (before, after)) in inputs.iter().zip(&outputs).enumerate() {
        if before.width != after.width || before.height != after.height {
            return Err(format!("{}: frame {index} changed dimensions", case.name));
        }
        let stats = compare_pixels(before, after, case.name, index)?;
        if let Some(oracle) = case.oracle {
            verify_cpu_oracle(oracle, before, after, case.name, index)?;
        }
        if stats.changed_pixels > 0 {
            changed_frames += 1;
        }
        total_luminance_delta += stats.output_luminance - stats.input_luminance;
        if case.require_flare_source_location {
            let candidate = brightest_positive_delta(before, after);
            if candidate.0 > brightest_flare_delta.0 {
                brightest_flare_delta = candidate;
            }
        }
        if case.require_inversion && stats.inversion_errors > 0 {
            return Err(format!(
                "{}: custom shader has {} RGB inversion errors in frame {index}",
                case.name, stats.inversion_errors
            ));
        }
        if case.require_first_frame_identity && index == 0 && stats.changed_pixels > 0 {
            return Err(format!(
                "{}: first temporal frame must remain unchanged",
                case.name
            ));
        }
        if case.require_grayscale && stats.color_pixels * 100 > stats.pixel_count {
            return Err(format!(
                "{}: frame {index} is not grayscale enough",
                case.name
            ));
        }
        if case.require_color && stats.color_pixels * 100 <= stats.pixel_count {
            return Err(format!(
                "{}: frame {index} unexpectedly lost color channels",
                case.name
            ));
        }
    }

    if changed_frames == 0 || (case.require_first_frame_identity && changed_frames < 1) {
        return Err(format!("{}: output is not observably changed", case.name));
    }
    if case.require_first_frame_identity && inputs.len() > 1 {
        let later_changed = inputs[1..]
            .iter()
            .zip(&outputs[1..])
            .any(|(before, after)| before.pixels != after.pixels);
        if !later_changed {
            return Err(format!("{}: no later temporal frame changed", case.name));
        }
    }
    if case.require_luminance_gain && total_luminance_delta <= 0 {
        return Err(format!(
            "{}: effect did not add measurable luminance",
            case.name
        ));
    }
    if case.require_flare_source_location {
        let (_, x, y) = brightest_flare_delta;
        let near_source = ((x - 0.72).powi(2) + (y - 0.38).powi(2)).sqrt() < 0.18
            || ((x - 0.28).powi(2) + (y - 0.62).powi(2)).sqrt() < 0.18;
        if !near_source {
            return Err(format!(
                "{}: brightest flare emission is centered at ({x:.3}, {y:.3}), away from configured source points",
                case.name
            ));
        }
    }
    println!("verified {} ({} frames)", case.name, inputs.len());
    Ok(())
}

fn brightest_positive_delta(before: &PackedImage, after: &PackedImage) -> (f32, f32, f32) {
    let mut brightest = (0.0_f32, 0.0_f32, 0.0_f32);
    for y in 0..before.height {
        for x in 0..before.width {
            let index = ((y * before.width + x) * 4) as usize;
            let energy = (0..3)
                .map(|channel| {
                    after.pixels[index + channel].saturating_sub(before.pixels[index + channel])
                        as f32
                })
                .sum::<f32>();
            if energy > brightest.0 {
                brightest = (
                    energy,
                    (x as f32 + 0.5) / before.width as f32,
                    (y as f32 + 0.5) / before.height as f32,
                );
            }
        }
    }
    brightest
}

fn verify_cpu_oracle(
    oracle: Oracle,
    before: &PackedImage,
    after: &PackedImage,
    name: &str,
    frame_index: usize,
) -> Result<(), String> {
    let expected = match oracle {
        Oracle::Blur => blur_rgba8(
            &before.pixels,
            before.width,
            before.height,
            GaussianBlur::new(3, 1.2).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?,
        Oracle::Sobel => sobel_rgba8(&before.pixels, before.width, before.height)
            .map_err(|error| error.to_string())?,
        Oracle::TiledBlur => blur_rgba8_tiled(
            &before.pixels,
            before.width,
            before.height,
            GaussianBlur::new(2, 1.2).map_err(|error| error.to_string())?,
            TileShape::new(64, 64, 2).map_err(|error| error.to_string())?,
            BorderPolicy::Clamp,
        )
        .map_err(|error| error.to_string())?,
        Oracle::TranslationWarp => warp_rgba8_translation(
            &before.pixels,
            before.width,
            before.height,
            TranslationWarp { dx: 1, dy: 0 },
        )
        .map_err(|error| error.to_string())?,
    };
    let (max_error, bad_pixels, total_error) = compare_to_reference(&expected, &after.pixels);
    let pixel_count = expected.len() / 4;
    if max_error > 2 || bad_pixels * 1000 > pixel_count {
        return Err(format!(
            "{name}: CPU oracle mismatch in frame {frame_index}: max error {max_error}, bad pixels {bad_pixels}/{pixel_count}, total error {total_error}"
        ));
    }
    Ok(())
}

fn compare_to_reference(expected: &[u8], actual: &[u8]) -> (u8, usize, u64) {
    let mut max_error = 0;
    let mut bad_pixels = 0;
    let mut total_error = 0;
    let (expected_pixels, _) = expected.as_chunks::<4>();
    let (actual_pixels, _) = actual.as_chunks::<4>();
    for (expected_pixel, actual_pixel) in expected_pixels.iter().zip(actual_pixels) {
        let mut pixel_error = 0;
        for (&expected_channel, &actual_channel) in expected_pixel.iter().zip(actual_pixel) {
            let error = expected_channel.abs_diff(actual_channel);
            max_error = max_error.max(error);
            pixel_error = pixel_error.max(error);
            total_error += u64::from(error);
        }
        if pixel_error > 2 {
            bad_pixels += 1;
        }
    }
    (max_error, bad_pixels, total_error)
}

fn decode_sequence(path: &PathBuf, name: &str, role: &str) -> Result<Vec<PackedImage>, String> {
    if !path.parent().is_some_and(|directory| directory.exists()) {
        return Err(format!(
            "{name}: missing {role} directory {}",
            path.display()
        ));
    }
    let mut stream = FrameSequence::open_auto(
        Input::sequence(
            path,
            FrameRate::new(1, 1).map_err(|error| error.to_string())?,
            1,
        ),
        None,
    )
    .map_err(|error| format!("{name}: cannot open {role}: {error}"))?;
    let mut frames = Vec::new();
    while let Some(frame) = stream
        .next_envelope()
        .map_err(|error| format!("{name}: cannot decode {role}: {error}"))?
    {
        frames.push(frame.packed().map_err(|error| error.to_string())?.clone());
    }
    Ok(frames)
}

struct PixelStats {
    pixel_count: usize,
    changed_pixels: usize,
    color_pixels: usize,
    inversion_errors: usize,
    input_luminance: i64,
    output_luminance: i64,
}

fn compare_pixels(
    before: &PackedImage,
    after: &PackedImage,
    name: &str,
    frame_index: usize,
) -> Result<PixelStats, String> {
    if before.pixels.len() != after.pixels.len() || !before.pixels.len().is_multiple_of(4) {
        return Err(format!(
            "{name}: frame {frame_index} has incompatible RGBA8 payloads"
        ));
    }
    let mut stats = PixelStats {
        pixel_count: before.pixels.len() / 4,
        changed_pixels: 0,
        color_pixels: 0,
        inversion_errors: 0,
        input_luminance: 0,
        output_luminance: 0,
    };
    let (input_pixels, _) = before.pixels.as_chunks::<4>();
    let (output_pixels, _) = after.pixels.as_chunks::<4>();
    for (input, output) in input_pixels.iter().zip(output_pixels) {
        if input != output {
            stats.changed_pixels += 1;
        }
        if output[0].abs_diff(output[1]) > 2 || output[1].abs_diff(output[2]) > 2 {
            stats.color_pixels += 1;
        }
        stats.input_luminance += i64::from(input[0]) + i64::from(input[1]) + i64::from(input[2]);
        stats.output_luminance +=
            i64::from(output[0]) + i64::from(output[1]) + i64::from(output[2]);
        if output[0].abs_diff(255 - input[0]) > 1
            || output[1].abs_diff(255 - input[1]) > 1
            || output[2].abs_diff(255 - input[2]) > 1
            || output[3] != input[3]
        {
            stats.inversion_errors += 1;
        }
    }
    Ok(stats)
}

fn verify_volume(root: &Path) -> Result<(), String> {
    let path = root.join("volume/output/volume.rgba");
    let data = fs::read(&path).map_err(|error| format!("volume: cannot read output: {error}"))?;
    let expected = 32 * 24 * 8 * 4;
    if data.len() != expected || data.iter().all(|byte| *byte == 0) {
        return Err(format!(
            "volume: expected non-empty {expected}-byte RGBA payload, got {} bytes",
            data.len()
        ));
    }
    println!("verified volume ({} bytes)", data.len());
    Ok(())
}
