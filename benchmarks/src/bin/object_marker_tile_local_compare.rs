use std::{error::Error, time::Instant};

use motionforge::{
    AlphaMode, BufferDesc, BufferRange, BufferUsage, ColorMetadata, ColorSpace, FrameDesc,
    GraphSession, RenderGraph, Timestamp,
    algorithms::{
        add_object_watershed_to_graph_until_converged,
        add_object_watershed_to_graph_until_converged_for_independent_tiles,
        certify_independent_watershed_tiles,
    },
    prelude::{TextureDesc, TextureUsage},
};

const DEFAULT_WIDTH: u32 = 3840;
const DEFAULT_HEIGHT: u32 = 2160;
const DEFAULT_WARMUPS: usize = 1;
const DEFAULT_SAMPLES: usize = 3;

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err("set MOTIONFORGE_REQUIRE_GPU=1 to run this GPU benchmark".into());
    }
    let width = env_u32("MOTIONFORGE_TILE_LOCAL_BENCH_WIDTH", DEFAULT_WIDTH)?;
    let height = env_u32("MOTIONFORGE_TILE_LOCAL_BENCH_HEIGHT", DEFAULT_HEIGHT)?;
    let warmups = env_usize("MOTIONFORGE_TILE_LOCAL_BENCH_WARMUPS", DEFAULT_WARMUPS)?;
    let samples = env_usize("MOTIONFORGE_TILE_LOCAL_BENCH_SAMPLES", DEFAULT_SAMPLES)?;
    if width == 0 || height == 0 || samples == 0 {
        return Err("width, height, and sample count must be positive".into());
    }
    if !width.is_multiple_of(8) || !height.is_multiple_of(8) {
        return Err("block-checkerboard fixture dimensions must be multiples of 8".into());
    }
    let pixel_count = width
        .checked_mul(height)
        .filter(|count| *count < u32::MAX)
        .ok_or("image extent exceeds candidate index capacity")?;

    let (pixels, foreground, markers, components) = block_checkerboard_fixture(width, height);
    let certificate = certify_independent_watershed_tiles(width, height, &foreground, &markers)?;
    let output_bytes = u64::from(pixel_count + 1) * 4;
    let mut sessions = [
        build_session(
            width,
            height,
            &pixels,
            &markers,
            &components,
            output_bytes,
            Solver::Jacobi,
            None,
        )?,
        build_session(
            width,
            height,
            &pixels,
            &markers,
            &components,
            output_bytes,
            Solver::TileLocal,
            Some(certificate),
        )?,
    ];

    println!(
        "direct-label watershed isolated A/B fixture=block-checkerboard-8x8 extent={}x{} warmups={} pairs={} timing=GraphSession-submit-full-label-readback parity=full-label-and-status-vector production_route_unchanged=true certificate=CPU-fixture-mask-only-and-not-included-in-timing baseline=resident-Jacobi-convergence candidate=16x16-workgroup-local-convergence",
        width, height, warmups, samples
    );

    let descriptor = |index| FrameDesc {
        image: TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(index as f64),
        index: index as u64,
    };
    let mut elapsed_ms = [Vec::with_capacity(samples), Vec::with_capacity(samples)];
    let mut paired_ratios = Vec::with_capacity(samples);
    let mut canonical: Option<Vec<u32>> = None;
    for iteration in 0..warmups + samples {
        let order = if iteration.is_multiple_of(2) {
            [0, 1]
        } else {
            [1, 0]
        };
        let mut pair: [Option<RunResult>; 2] = [None, None];
        for route in order {
            pair[route] = Some(run_sample(
                &mut sessions[route],
                descriptor(iteration),
                &pixels,
            )?);
        }
        let baseline = pair[0].take().ok_or("missing Jacobi result")?;
        let candidate = pair[1].take().ok_or("missing tile-local result")?;
        if baseline.labels != candidate.labels {
            let mismatch = baseline
                .labels
                .iter()
                .zip(&candidate.labels)
                .position(|(expected, actual)| expected != actual)
                .unwrap_or(baseline.labels.len().min(candidate.labels.len()));
            return Err(format!(
                "Jacobi/tile-local full outputs differ at word {mismatch} on pair {iteration}: baseline={:?}, candidate={:?}",
                baseline.labels.get(mismatch),
                candidate.labels.get(mismatch)
            )
            .into());
        }
        if baseline.labels.len() != pixel_count as usize + 1
            || baseline.labels[pixel_count as usize] != 0
        {
            return Err("Jacobi baseline returned an invalid extent or nonzero status".into());
        }
        if let Some(previous) = &canonical {
            if previous != &candidate.labels {
                return Err("tile-local output changed between benchmark pairs".into());
            }
        } else {
            canonical = Some(candidate.labels.clone());
        }
        if iteration >= warmups {
            elapsed_ms[0].push(baseline.elapsed_ms);
            elapsed_ms[1].push(candidate.elapsed_ms);
            paired_ratios.push(candidate.elapsed_ms / baseline.elapsed_ms);
        }
        println!(
            "pair={} order={:?} jacobi_ms={:.3} tile_local_ms={:.3} exact=true status=0",
            iteration + 1,
            order,
            baseline.elapsed_ms,
            candidate.elapsed_ms
        );
    }
    for (index, values) in elapsed_ms.iter_mut().enumerate() {
        values.sort_by(f64::total_cmp);
        println!(
            "route={} median_ms={:.3} p95_ms={:.3} samples={}",
            if index == 0 { "jacobi" } else { "tile_local" },
            percentile(values, 0.50),
            percentile(values, 0.95),
            values.len()
        );
    }
    paired_ratios.sort_by(f64::total_cmp);
    println!(
        "paired_tile_local_over_jacobi_median_ratio={:.4} pilot=reject-only cpu_oracle=covered-by-required-Metal-contract-tests",
        percentile(&paired_ratios, 0.50)
    );
    Ok(())
}

#[derive(Clone, Copy)]
enum Solver {
    Jacobi,
    TileLocal,
}

struct RunResult {
    labels: Vec<u32>,
    elapsed_ms: f64,
}

fn build_session(
    width: u32,
    height: u32,
    pixels: &[u8],
    markers: &[u32],
    components: &[u32],
    output_bytes: u64,
    solver: Solver,
    certificate: Option<motionforge::algorithms::ObjectWatershedTileIndependenceCertificate>,
) -> Result<GraphSession, Box<dyn Error>> {
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let foreground = graph.import_texture(descriptor)?;
    graph.add_upload(foreground, pixels.to_vec())?;
    let marker_buffer = graph.create_buffer(BufferDesc::new(
        output_bytes,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    ))?;
    graph.add_buffer_upload(marker_buffer, encode_words(markers))?;
    let output = match solver {
        Solver::Jacobi => {
            let components_buffer = graph.create_buffer(BufferDesc::new(
                output_bytes,
                BufferUsage::STORAGE | BufferUsage::COPY_DST,
            ))?;
            graph.add_buffer_upload(components_buffer, encode_words(components))?;
            add_object_watershed_to_graph_until_converged(
                &mut graph,
                foreground,
                marker_buffer,
                components_buffer,
                64,
            )?
        }
        Solver::TileLocal => add_object_watershed_to_graph_until_converged_for_independent_tiles(
            &mut graph,
            foreground,
            marker_buffer,
            certificate.ok_or("tile-local route requires its fixture certificate")?,
        )?,
    };
    Ok(GraphSession::new_buffer_output(
        graph,
        foreground,
        output,
        BufferRange::new(0, output_bytes),
        1,
    )?)
}

fn run_sample(
    session: &mut GraphSession,
    descriptor: FrameDesc,
    pixels: &[u8],
) -> Result<RunResult, Box<dyn Error>> {
    let start = Instant::now();
    session.submit_buffer(descriptor, pixels.to_vec())?;
    loop {
        if let Some((_, output)) = session.poll_buffer_completed()? {
            return Ok(RunResult {
                labels: output.into_u32s()?,
                elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            });
        }
        std::thread::yield_now();
    }
}

fn block_checkerboard_fixture(width: u32, height: u32) -> (Vec<u8>, Vec<bool>, Vec<u32>, Vec<u32>) {
    let pixel_count = (width * height) as usize;
    let mut pixels = [0_u8, 0, 0, 255].repeat(pixel_count);
    let mut foreground = vec![false; pixel_count];
    let mut markers = vec![0_u32; pixel_count + 1];
    let mut components = vec![0_u32; pixel_count + 1];
    let mut label = 2_u32;
    for block_y in (0..height).step_by(8) {
        for block_x in (0..width).step_by(8) {
            if (block_x / 8 + block_y / 8).is_multiple_of(2) {
                continue;
            }
            for y in block_y..block_y + 8 {
                for x in block_x..block_x + 8 {
                    let index = (y * width + x) as usize;
                    let byte_index = index * 4;
                    pixels[byte_index..byte_index + 4].copy_from_slice(&[255, 255, 255, 255]);
                    foreground[index] = true;
                    components[index] = label;
                }
            }
            let seed = ((block_y + 4) * width + block_x + 4) as usize;
            markers[seed] = label - 1;
            label += 1;
        }
    }
    (pixels, foreground, markers, components)
}

fn encode_words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_ne_bytes()).collect()
}

fn percentile(sorted: &[f64], percentile: f64) -> f64 {
    let index = (sorted.len() as f64 * percentile).ceil().max(1.0) as usize - 1;
    sorted[index.min(sorted.len() - 1)]
}

fn env_u32(name: &str, default: u32) -> Result<u32, Box<dyn Error>> {
    match std::env::var(name) {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

fn env_usize(name: &str, default: usize) -> Result<usize, Box<dyn Error>> {
    match std::env::var(name) {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}
