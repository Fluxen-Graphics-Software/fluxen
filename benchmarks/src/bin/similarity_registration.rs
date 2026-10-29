use std::{
    error::Error,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};

use motionforge::{
    FrameRate, FrameSequence, FrameStream, Input, ResizeFilter,
    algorithms::{SimilarityRegistration, SimilarityRegistrationConfig, resize_rgba8},
};

const FRAME_COUNT: usize = 15;
const PROXY_WIDTH: u32 = 160;
const PROXY_HEIGHT: u32 = 120;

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

    let mut pair_samples = Vec::with_capacity(sample_count);
    let mut pair_result = None;
    for _ in 0..sample_count {
        let start = Instant::now();
        pair_result = Some(registration.estimate_rgba8(
            &proxies[0],
            &proxies[1],
            PROXY_WIDTH,
            PROXY_HEIGHT,
        )?);
        pair_samples.push(start.elapsed());
    }
    let pair_result = pair_result.expect("positive sample count was validated");

    let mut batch_samples = Vec::with_capacity(sample_count);
    let mut batch_summaries = Vec::with_capacity(sample_count);
    for _ in 0..sample_count {
        let start = Instant::now();
        let results = register_all_pairs(&proxies, registration);
        let elapsed = start.elapsed();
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

    let pair_summary = summarize(&mut pair_samples);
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
    println!(
        "first pair: median {:.3}s, p95 {:.3}s across {sample_count} samples; confidence {:.3}, overlap {:.3}, iterations {}",
        pair_summary.0.as_secs_f64(),
        pair_summary.1.as_secs_f64(),
        pair_result.confidence,
        pair_result.overlap_ratio,
        pair_result.iterations_used
    );
    println!(
        "14-pair concurrent batch: median {:.3}s, p95 {:.3}s across {sample_count} samples; minimum confidence {:.3}, maximum iterations {}",
        batch_summary.0.as_secs_f64(),
        batch_summary.1.as_secs_f64(),
        minimum_confidence,
        maximum_iterations
    );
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
