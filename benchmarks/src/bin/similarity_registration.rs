use std::{
    error::Error,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};

use motionforge::{
    FrameRate, FrameSequence, FrameStream, ImageBuffer, Input, ResizeFilter,
    algorithms::{
        AffineWarp, SimilarityRegistration, SimilarityRegistrationConfig,
        SimilarityRegistrationError, resize_rgba8, warp_rgba8_affine,
    },
    graph::{MultifocusNode, RenderGraph},
};

const FRAME_COUNT: usize = 15;
const PROXY_WIDTH: u32 = 160;
const PROXY_HEIGHT: u32 = 120;
const WARMUP_COUNT: usize = 1;

fn main() -> Result<(), Box<dyn Error>> {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/multifocus/input/frame-%03d.jpg");
    let decode_start = Instant::now();
    let mut sequence =
        FrameSequence::open_auto(Input::sequence(fixture, FrameRate::new(1, 1)?, 1), None)?;
    let mut originals = Vec::with_capacity(FRAME_COUNT);
    while let Some(frame) = sequence.next_envelope()? {
        originals.push(frame.packed()?.clone());
    }
    if originals.len() != FRAME_COUNT {
        return Err(format!(
            "expected {FRAME_COUNT} multifocus fixture frames, got {}",
            originals.len()
        )
        .into());
    }
    let decode_elapsed = decode_start.elapsed();

    let proxy_start = Instant::now();
    let proxies = originals
        .iter()
        .map(|image| {
            resize_rgba8(
                &image.pixels,
                image.width,
                image.height,
                PROXY_WIDTH,
                PROXY_HEIGHT,
                ResizeFilter::Bilinear,
            )
            .map(|proxy| proxy.pixels)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let proxy_elapsed = proxy_start.elapsed();
    let config =
        SimilarityRegistrationConfig::new(0.15, 0.75, 1.25, 0.50)?.with_maximum_iterations(200)?;
    let registration = SimilarityRegistration::new(config);
    let sample_count = std::env::var("MOTIONFORGE_REGISTRATION_BENCH_SAMPLES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(5);

    let pair_profiles = (0..FRAME_COUNT - 1)
        .map(|index| {
            profile_pair(
                &proxies[index],
                &proxies[index + 1],
                registration,
                sample_count,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut batch_samples = Vec::with_capacity(sample_count);
    let mut batch_summaries = Vec::with_capacity(sample_count);
    let mut batch_fingerprints = Vec::with_capacity(sample_count);
    for _ in 0..sample_count {
        let start = Instant::now();
        let results = register_all_pairs(&proxies, registration);
        let elapsed = start.elapsed();
        batch_fingerprints.push(registration_fingerprint(results.iter().map(|result| {
            (
                result.reference_to_moving,
                result.confidence,
                result.overlap_ratio,
                result.iterations_used,
            )
        })));
        let minimum_confidence = results
            .iter()
            .map(|result| result.confidence)
            .fold(f32::INFINITY, f32::min);
        let maximum_iterations = results
            .iter()
            .map(|result| result.iterations_used)
            .max()
            .unwrap_or(0);
        batch_samples.push(elapsed);
        batch_summaries.push((minimum_confidence, maximum_iterations));
    }

    let batch_summary = summarize(&mut batch_samples);
    let minimum_confidence = batch_summaries
        .iter()
        .map(|summary| summary.0)
        .fold(f32::INFINITY, f32::min);
    let maximum_iterations = batch_summaries
        .iter()
        .map(|summary| summary.1)
        .max()
        .unwrap_or(0);
    println!("fixture: 15 native 1280x960 JPEGs, 14 adjacent pairs, 160x120 control proxies");
    println!("profile: release recommended; workers: {}", worker_count());
    println!(
        "decode: {:.3}s; proxy creation: {:.3}s",
        decode_elapsed.as_secs_f64(),
        proxy_elapsed.as_secs_f64()
    );
    for (index, (samples, result)) in pair_profiles.iter().enumerate() {
        let mut samples = samples.clone();
        let (median, p95) = summarize(&mut samples);
        println!(
            "pair {index:02}->{:02}: median {:.3}s, p95 {:.3}s; confidence {:.3}, overlap {:.3}, iterations {}",
            index + 1,
            median.as_secs_f64(),
            p95.as_secs_f64(),
            result.confidence,
            result.overlap_ratio,
            result.iterations_used
        );
    }
    println!(
        "14-pair concurrent batch: median {:.3}s, p95 {:.3}s across {sample_count} samples; minimum confidence {:.3}, maximum iterations {}",
        batch_summary.0.as_secs_f64(),
        batch_summary.1.as_secs_f64(),
        minimum_confidence,
        maximum_iterations
    );
    println!(
        "14-pair registration fingerprint: {:016x}",
        batch_fingerprints[0]
    );
    let node_fingerprint = profile_multifocus_node(&originals, sample_count)?;
    let pair_fingerprint = registration_fingerprint(pair_profiles.iter().map(|(_, result)| {
        (
            result.reference_to_moving,
            result.confidence,
            result.overlap_ratio,
            result.iterations_used,
        )
    }));
    println!("14-pair single-estimate fingerprint: {pair_fingerprint:016x}");
    println!("MultifocusNode registration fingerprint: {node_fingerprint:016x}");
    profile_synthetic_cases(sample_count)?;
    Ok(())
}

fn profile_multifocus_node(
    originals: &[motionforge::io::PackedImage],
    sample_count: usize,
) -> Result<u64, Box<dyn Error>> {
    let mut samples = Vec::with_capacity(sample_count);
    let mut confidence = f32::INFINITY;
    let mut maximum_iterations = 0;
    let mut fingerprint = None;
    for _ in 0..sample_count {
        let inputs = originals
            .iter()
            .map(|image| {
                ImageBuffer::from_raw(
                    image.width,
                    image.height,
                    image.pixel_format,
                    image.pixels.clone(),
                    image.color,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut graph = RenderGraph::new();
        let output = graph.attach(
            MultifocusNode::new(inputs)
                .with_maximum_iterations(200)
                .with_automatic_crop(true)
                .with_crop_inset_fraction(0.015)
                .with_focus_levels(6)
                .with_sharpness(1.0)
                .with_contrast_enhancement(false),
        )?;
        let current_fingerprint =
            registration_fingerprint(output.registrations.iter().map(|registration| {
                (
                    registration.output_to_input,
                    registration.confidence,
                    registration.overlap_ratio,
                    registration.iterations_used,
                )
            }));
        if let Some(expected) = fingerprint {
            assert_eq!(
                current_fingerprint, expected,
                "MultifocusNode output changed between samples"
            );
        } else {
            fingerprint = Some(current_fingerprint);
        }
        samples.push(output.preparation_duration);
        confidence = output
            .registrations
            .iter()
            .map(|registration| registration.confidence)
            .fold(confidence, f32::min);
        maximum_iterations = maximum_iterations.max(
            output
                .registrations
                .iter()
                .map(|registration| registration.iterations_used)
                .max()
                .unwrap_or(0),
        );
    }
    let (median, p95) = summarize(&mut samples);
    println!(
        "MultifocusNode CPU preparation: median {:.3}s, p95 {:.3}s across {sample_count} samples; minimum confidence {:.3}, maximum iterations {}",
        median.as_secs_f64(),
        p95.as_secs_f64(),
        confidence,
        maximum_iterations
    );
    Ok(fingerprint.expect("positive sample count was validated"))
}

fn registration_fingerprint(
    registrations: impl IntoIterator<Item = (AffineWarp, f32, f32, usize)>,
) -> u64 {
    registrations
        .into_iter()
        .flat_map(|(warp, confidence, overlap, iterations)| {
            warp.x
                .into_iter()
                .chain(warp.y)
                .chain([confidence, overlap])
                .map(f32::to_bits)
                .chain([iterations as u32])
        })
        .fold(0xcbf29ce484222325, |hash, word| {
            (hash ^ u64::from(word)).wrapping_mul(0x100000001b3)
        })
}

fn profile_pair(
    reference: &[u8],
    moving: &[u8],
    registration: SimilarityRegistration,
    sample_count: usize,
) -> Result<(Vec<Duration>, motionforge::algorithms::SimilarityTransform), Box<dyn Error>> {
    for _ in 0..WARMUP_COUNT {
        registration.estimate_rgba8(reference, moving, PROXY_WIDTH, PROXY_HEIGHT)?;
    }
    let mut samples = Vec::with_capacity(sample_count);
    let mut result = None;
    for _ in 0..sample_count {
        let start = Instant::now();
        result = Some(registration.estimate_rgba8(reference, moving, PROXY_WIDTH, PROXY_HEIGHT)?);
        samples.push(start.elapsed());
    }
    Ok((
        samples,
        result.expect("positive sample count was validated"),
    ))
}

fn profile_synthetic_cases(sample_count: usize) -> Result<(), Box<dyn Error>> {
    let (width, height) = (PROXY_WIDTH, PROXY_HEIGHT);
    let reference = textured_pixels(width, height);
    let synthetic_config =
        SimilarityRegistrationConfig::new(0.08, 0.94, 1.08, 0.65)?.with_maximum_iterations(200)?;
    let synthetic_registration = SimilarityRegistration::new(synthetic_config);
    let cases = [
        (
            "phase-seed",
            similarity_about_center(width, height, 0.0, 1.0, 0.0, 0.0),
            true,
        ),
        (
            "rotation-scale-fallback",
            similarity_about_center(width, height, 0.06, 1.07, 0.8, -0.5),
            false,
        ),
    ];
    println!(
        "synthetic matrix: deterministic 160x120 fixtures; warmups {WARMUP_COUNT}, samples {sample_count}"
    );
    for (name, generated_warp, is_seeded) in cases {
        let moving = warp_rgba8_affine(&reference, width, height, generated_warp)?;
        let expected = inverse_similarity(generated_warp);
        let (samples, result) =
            profile_pair(&reference, &moving, synthetic_registration, sample_count)?;
        assert_transform_close(
            name,
            result.reference_to_moving,
            expected,
            width,
            height,
            1.25,
        )?;
        let seeded_iteration_limit = 44;
        let used_seeded_path = result.iterations_used <= seeded_iteration_limit;
        if used_seeded_path != is_seeded {
            return Err(format!(
                "{name}: expected {} path (iterations {seeded_iteration_limit} or fewer means seeded), got {} iterations",
                if is_seeded { "phase-seeded" } else { "exhaustive fallback" },
                result.iterations_used
            ).into());
        }
        let (median, p95) = summarize(&mut samples.clone());
        println!(
            "case {name}: accepted via {}; median {:.3}ms p95 {:.3}ms; confidence {:.3}; overlap {:.3}; iterations {}; transform RMS < 1.25px",
            if used_seeded_path {
                "phase seed"
            } else {
                "fallback"
            },
            median.as_secs_f64() * 1000.0,
            p95.as_secs_f64() * 1000.0,
            result.confidence,
            result.overlap_ratio,
            result.iterations_used
        );
    }
    let flat = [90_u8, 90, 90, 255].repeat((width * height) as usize);
    profile_rejection(
        "low-texture",
        &flat,
        &flat,
        (width, height),
        synthetic_registration,
        SimilarityRegistrationError::InsufficientTexture,
        sample_count,
    )?;
    let (periodic_width, periodic_height) = (128, 96);
    let periodic = periodic_pixels(periodic_width, periodic_height);
    profile_rejection(
        "periodic-ambiguity",
        &periodic,
        &periodic,
        (periodic_width, periodic_height),
        synthetic_registration,
        SimilarityRegistrationError::AmbiguousMatch {
            best_score: 0.0,
            runner_up_score: 0.0,
        },
        sample_count,
    )?;
    Ok(())
}

fn profile_rejection(
    name: &str,
    reference: &[u8],
    moving: &[u8],
    extent: (u32, u32),
    registration: SimilarityRegistration,
    expected: SimilarityRegistrationError,
    sample_count: usize,
) -> Result<(), Box<dyn Error>> {
    let (width, height) = extent;
    for _ in 0..WARMUP_COUNT {
        assert_same_rejection(
            name,
            registration.estimate_rgba8(reference, moving, width, height),
            expected,
        )?;
    }
    let mut samples = Vec::with_capacity(sample_count);
    for _ in 0..sample_count {
        let start = Instant::now();
        assert_same_rejection(
            name,
            registration.estimate_rgba8(reference, moving, width, height),
            expected,
        )?;
        samples.push(start.elapsed());
    }
    let (median, p95) = summarize(&mut samples);
    println!(
        "case {name}: typed rejection {expected:?}; median {:.3}ms p95 {:.3}ms",
        median.as_secs_f64() * 1000.0,
        p95.as_secs_f64() * 1000.0
    );
    Ok(())
}

fn assert_same_rejection(
    name: &str,
    result: Result<motionforge::algorithms::SimilarityTransform, SimilarityRegistrationError>,
    expected: SimilarityRegistrationError,
) -> Result<(), Box<dyn Error>> {
    match (result, expected) {
        (
            Err(SimilarityRegistrationError::InsufficientTexture),
            SimilarityRegistrationError::InsufficientTexture,
        ) => Ok(()),
        (
            Err(SimilarityRegistrationError::AmbiguousMatch { .. }),
            SimilarityRegistrationError::AmbiguousMatch { .. },
        ) => Ok(()),
        (actual, expected) => {
            Err(format!("{name}: expected typed rejection {expected:?}, got {actual:?}").into())
        }
    }
}

fn textured_pixels(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    let mut state = 0x9e37_79b9_u32;
    for y in 0..height {
        for x in 0..width {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let broad = ((x * 37 + y * 71 + (x * y) % 127) % 83) as u8;
            let value = 48_u8
                .saturating_add(broad)
                .saturating_add((state >> 27) as u8);
            pixels.extend_from_slice(&[value, value, value, 255]);
        }
    }
    pixels
}

fn periodic_pixels(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let tile_x = x % 16;
            let tile_y = y % 16;
            let value = (24 + (tile_x * 37 + tile_y * 71 + tile_x * tile_y * 13) % 208) as u8;
            pixels.extend_from_slice(&[value, value, value, 255]);
        }
    }
    pixels
}

fn similarity_about_center(
    width: u32,
    height: u32,
    angle: f32,
    scale: f32,
    dx: f32,
    dy: f32,
) -> AffineWarp {
    let (sin, cos) = angle.sin_cos();
    let (a, b) = (scale * cos, scale * sin);
    let center = [(width as f32 - 1.0) * 0.5, (height as f32 - 1.0) * 0.5];
    AffineWarp::new(
        [a, -b, center[0] - a * center[0] + b * center[1] + dx],
        [b, a, center[1] - b * center[0] - a * center[1] + dy],
    )
}

fn inverse_similarity(warp: AffineWarp) -> AffineWarp {
    let determinant = warp.x[0] * warp.y[1] - warp.x[1] * warp.y[0];
    let a = warp.y[1] / determinant;
    let b = -warp.x[1] / determinant;
    let c = -warp.y[0] / determinant;
    let d = warp.x[0] / determinant;
    AffineWarp::new(
        [a, b, -(a * warp.x[2] + b * warp.y[2])],
        [c, d, -(c * warp.x[2] + d * warp.y[2])],
    )
}

fn assert_transform_close(
    name: &str,
    actual: AffineWarp,
    expected: AffineWarp,
    width: u32,
    height: u32,
    max_rms: f32,
) -> Result<(), Box<dyn Error>> {
    let mut squared = 0.0_f64;
    let mut count = 0;
    for y in [0.0, (height as f32 - 1.0) * 0.5, height as f32 - 1.0] {
        for x in [0.0, (width as f32 - 1.0) * 0.5, width as f32 - 1.0] {
            let dx = actual.x[0] * x + actual.x[1] * y + actual.x[2]
                - (expected.x[0] * x + expected.x[1] * y + expected.x[2]);
            let dy = actual.y[0] * x + actual.y[1] * y + actual.y[2]
                - (expected.y[0] * x + expected.y[1] * y + expected.y[2]);
            squared += f64::from(dx * dx + dy * dy);
            count += 1;
        }
    }
    let rms = (squared / count as f64).sqrt();
    if rms > f64::from(max_rms) {
        return Err(format!("{name}: transform RMS {rms:.3}px exceeds {max_rms:.3}px; actual {actual:?}, expected {expected:?}").into());
    }
    Ok(())
}

fn worker_count() -> usize {
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(FRAME_COUNT - 1)
}

fn register_all_pairs(
    proxies: &[Vec<u8>],
    registration: SimilarityRegistration,
) -> Vec<motionforge::algorithms::SimilarityTransform> {
    let next_pair = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles = (0..worker_count())
            .map(|_| {
                let next_pair = &next_pair;
                scope.spawn(move || {
                    let mut results = Vec::new();
                    loop {
                        let pair_index = next_pair.fetch_add(1, Ordering::Relaxed);
                        if pair_index >= FRAME_COUNT - 1 {
                            break;
                        }
                        let result = registration
                            .estimate_rgba8(
                                &proxies[pair_index],
                                &proxies[pair_index + 1],
                                PROXY_WIDTH,
                                PROXY_HEIGHT,
                            )
                            .expect("checked-in multifocus pairs are registerable");
                        results.push((pair_index, result));
                    }
                    results
                })
            })
            .collect::<Vec<_>>();
        let mut results = (0..FRAME_COUNT - 1).map(|_| None).collect::<Vec<_>>();
        for handle in handles {
            for (index, result) in handle.join().expect("registration worker did not panic") {
                results[index] = Some(result);
            }
        }
        results
            .into_iter()
            .map(|result| result.expect("every adjacent pair was estimated"))
            .collect()
    })
}

fn summarize(samples: &mut [Duration]) -> (Duration, Duration) {
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let p95_index = (samples.len() * 95).div_ceil(100).saturating_sub(1);
    (median, samples[p95_index.min(samples.len() - 1)])
}
