use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

use motionforge::{
    Extent, FrameDesc, FrameRate, FrameSequence, FrameStream, Input, PixelFormat, TextureDesc,
    TextureUsage, Timestamp,
    algorithms::{PanoramaCanvas, PanoramaDiagnostics, PanoramaReadback},
    gpu::{Backend, SubmissionStatus},
    graph::{PanoramaNode, RenderGraph},
    io::PackedImage,
    wgpu::{OutputReadback, OutputReadbackRequest, WgpuBackend},
};

const SOURCE_WIDTH: u32 = 512;
const SOURCE_HEIGHT: u32 = 512;
const SCALED_SOURCE_WIDTH: u32 = SOURCE_WIDTH * 2;
const SCALED_SOURCE_HEIGHT: u32 = SOURCE_HEIGHT * 2;
const CANVAS_WIDTH: u32 = 896;
const CANVAS_HEIGHT: u32 = 896;
const SOURCE_COUNTS: [usize; 5] = [2, 3, 4, 6, 9];

#[derive(Clone, Copy)]
struct PanoramaDimensions {
    source_width: u32,
    source_height: u32,
    canvas_width: u32,
    canvas_height: u32,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err("set MOTIONFORGE_REQUIRE_GPU=1 to run this benchmark".into());
    }
    let samples = std::env::var("MOTIONFORGE_PANORAMA_BENCH_SAMPLES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(3);
    let frames = load_fixtures()?;
    let texture_desc = TextureDesc::rgba8_2d(
        SOURCE_WIDTH,
        SOURCE_HEIGHT,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let descriptor = FrameDesc {
        image: texture_desc,
        color: frames[0].color,
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut backend = WgpuBackend::new()?;
    let mut baseline_nine_placements = None;

    for count in SOURCE_COUNTS {
        let placements = benchmark_case(
            &mut backend,
            &frames,
            count,
            texture_desc,
            &descriptor,
            PanoramaDimensions {
                source_width: SOURCE_WIDTH,
                source_height: SOURCE_HEIGHT,
                canvas_width: CANVAS_WIDTH,
                canvas_height: CANVAS_HEIGHT,
            },
            samples,
        )?;
        if count == 9 {
            baseline_nine_placements = Some(placements);
        }
    }

    let scaled_frames = frames.iter().map(upscale_2x_nearest).collect::<Vec<_>>();
    let scaled_texture_desc = TextureDesc::rgba8_2d(
        SCALED_SOURCE_WIDTH,
        SCALED_SOURCE_HEIGHT,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let scaled_descriptor = FrameDesc {
        image: scaled_texture_desc,
        color: scaled_frames[0].color,
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let scaled_placements = benchmark_case(
        &mut backend,
        &scaled_frames,
        9,
        scaled_texture_desc,
        &scaled_descriptor,
        PanoramaDimensions {
            source_width: SCALED_SOURCE_WIDTH,
            source_height: SCALED_SOURCE_HEIGHT,
            canvas_width: CANVAS_WIDTH * 2,
            canvas_height: CANVAS_HEIGHT * 2,
        },
        samples,
    )?;
    let expected_scaled_placements = baseline_nine_placements
        .ok_or("the 512x512 N=9 baseline did not run")?
        .into_iter()
        .map(|(x, y)| {
            Ok((
                x.checked_mul(2).ok_or("scaled x placement overflow")?,
                y.checked_mul(2).ok_or("scaled y placement overflow")?,
            ))
        })
        .collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;
    if scaled_placements != expected_scaled_placements {
        return Err(format!(
            "1024x1024 panorama placements {scaled_placements:?} did not exactly double the 512x512 placements {expected_scaled_placements:?}"
        )
        .into());
    }
    println!(
        "panorama resolution scaling: 1024x1024 N=9 placements exactly double the 512x512 baseline"
    );
    Ok(())
}

fn load_fixtures() -> Result<Vec<PackedImage>, Box<dyn std::error::Error>> {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../examples/panorama/input/frame-%03d.png");
    let mut stream =
        FrameSequence::open_auto(Input::sequence(&root, FrameRate::new(1, 1)?, 1), None)?;
    let mut frames = Vec::new();
    while let Some(frame) = stream.next_envelope()? {
        frames.push(frame.packed()?.clone());
    }
    if frames.len() != 9
        || frames.iter().any(|frame| {
            frame.width != SOURCE_WIDTH
                || frame.height != SOURCE_HEIGHT
                || frame.pixel_format != PixelFormat::Rgba8
                || frame.pixel_format != frames[0].pixel_format
                || frame.color != frames[0].color
        })
    {
        return Err(
            "panorama scaling benchmark requires the nine checked-in 512x512 fixtures".into(),
        );
    }
    Ok(frames)
}

fn upscale_2x_nearest(frame: &PackedImage) -> PackedImage {
    let width = frame.width * 2;
    let height = frame.height * 2;
    let mut pixels = vec![0; (width * height * 4) as usize];
    for source_y in 0..frame.height {
        for source_x in 0..frame.width {
            let source_offset = ((source_y * frame.width + source_x) * 4) as usize;
            for y_offset in 0..2 {
                for x_offset in 0..2 {
                    let target_x = source_x * 2 + x_offset;
                    let target_y = source_y * 2 + y_offset;
                    let target_offset = ((target_y * width + target_x) * 4) as usize;
                    pixels[target_offset..target_offset + 4]
                        .copy_from_slice(&frame.pixels[source_offset..source_offset + 4]);
                }
            }
        }
    }
    let mut scaled = frame.clone();
    scaled.width = width;
    scaled.height = height;
    scaled.pixels = pixels;
    scaled
}

fn benchmark_case(
    backend: &mut WgpuBackend,
    frames: &[PackedImage],
    count: usize,
    texture_desc: TextureDesc,
    descriptor: &FrameDesc,
    dimensions: PanoramaDimensions,
    samples: usize,
) -> Result<Vec<(i32, i32)>, Box<dyn std::error::Error>> {
    let order = shuffled_connected_subset(count);
    let build_start = Instant::now();
    let mut graph = RenderGraph::new();
    let sources = (0..count)
        .map(|_| graph.import_texture(texture_desc))
        .collect::<Result<Vec<_>, _>>()?;
    let mut upload_bytes = 0_u64;
    for (source, frame_index) in sources.iter().zip(order) {
        let pixels = &frames[frame_index].pixels;
        upload_bytes += pixels.len() as u64;
        graph.add_upload(*source, pixels.clone())?;
    }
    let panorama = graph.attach(
        PanoramaNode::new(sources)
            .canvas(PanoramaCanvas::new(
                Extent::new_2d(dimensions.canvas_width, dimensions.canvas_height),
                (0, 0),
            )?)
            .feather_width(48),
    )?;
    let build_attach = build_start.elapsed();
    let lowering_start = Instant::now();
    let plan = graph.finish()?;
    let lowering = lowering_start.elapsed();
    let layout_bytes = 16 + count as u64 * 8;
    let feature_bytes =
        u64::from(dimensions.source_width) * u64::from(dimensions.source_height) * 8 * count as u64;
    let request = [OutputReadbackRequest::Buffer {
        buffer: panorama.layout,
        range: 0..layout_bytes,
    }];

    let (_, warmup) = execute_layout(backend, descriptor, &plan, &request, count)?;
    if warmup.placements.as_ref().map_or(0, Vec::len) != count {
        return Err(format!("warmup returned incomplete placements for N={count}").into());
    }

    let mut timings = Vec::with_capacity(samples);
    let mut placement_checksum = 0_i64;
    let mut stable_placements = None;
    for _ in 0..samples {
        let (elapsed, readback) = execute_layout(backend, descriptor, &plan, &request, count)?;
        let placements = readback
            .placements
            .as_ref()
            .ok_or_else(|| format!("panorama N={count} returned no placements"))?;
        if placements.len() != count {
            return Err(format!(
                "panorama N={count} returned {} placements",
                placements.len()
            )
            .into());
        }
        if stable_placements
            .as_ref()
            .is_some_and(|expected| expected != placements)
        {
            return Err(format!("panorama N={count} placements changed between samples").into());
        }
        stable_placements = Some(placements.clone());
        placement_checksum = placements
            .iter()
            .map(|(x, y)| i64::from(*x) + i64::from(*y))
            .sum();
        timings.push(elapsed);
    }
    timings.sort_unstable();
    let median = timings[timings.len() / 2];
    let p95 = timings[(timings.len() * 95).div_ceil(100) - 1];
    let samples_ms = timings
        .iter()
        .map(|duration| duration.as_secs_f64() * 1_000.0)
        .collect::<Vec<_>>();
    let pair_count = count * (count - 1) / 2;
    println!(
        "panorama {}x{} N={count:2} pairs={pair_count:2} passes={:3} build_attach_ms={:8.3} lower_ms={:7.3} median_gpu_layout_ms={:9.3} p95_gpu_layout_ms={:9.3} samples={samples} samples_ms={samples_ms:?} upload_bytes={upload_bytes} feature_bytes={feature_bytes} layout_bytes={layout_bytes} placement_checksum={placement_checksum}",
        dimensions.source_width,
        dimensions.source_height,
        plan.passes().len(),
        build_attach.as_secs_f64() * 1_000.0,
        lowering.as_secs_f64() * 1_000.0,
        median.as_secs_f64() * 1_000.0,
        p95.as_secs_f64() * 1_000.0,
    );
    stable_placements.ok_or_else(|| "panorama benchmark collected no placements".into())
}

fn execute_layout(
    backend: &mut WgpuBackend,
    descriptor: &FrameDesc,
    plan: &motionforge::RenderPlan,
    request: &[OutputReadbackRequest],
    count: usize,
) -> Result<(Duration, PanoramaReadback), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let (mut submission, mut tickets) =
        backend.execute_with_output_readbacks(descriptor, plan, request)?;
    let mut bytes = None;
    let mut submission_ready = false;
    while bytes.is_none() || !submission_ready {
        if bytes.is_none() {
            for ticket in &mut tickets {
                if let Some(OutputReadback::Buffer(readback)) =
                    backend.poll_output_readback(ticket)?
                {
                    bytes = Some(readback.as_bytes().to_vec());
                }
            }
        }
        if !submission_ready {
            submission_ready = backend.poll_submission(&mut submission)? == SubmissionStatus::Ready;
        }
        if bytes.is_none() || !submission_ready {
            std::thread::yield_now();
        }
    }
    let readback = PanoramaReadback::decode_buffer(&bytes.unwrap(), count)?;
    if readback.status != PanoramaDiagnostics::Ready {
        return Err(format!("panorama N={count} failed: {:?}", readback.status).into());
    }
    Ok((start.elapsed(), readback))
}

fn shuffled_connected_subset(count: usize) -> Vec<usize> {
    let (subset, shuffled_positions): (&[usize], &[usize]) = match count {
        2 => (&[0, 1], &[0, 1]),
        3 => (&[0, 1, 2], &[0, 2, 1]),
        4 => (&[0, 1, 4, 3], &[0, 3, 1, 2]),
        6 => (&[0, 1, 2, 3, 4, 5], &[0, 5, 2, 4, 1, 3]),
        9 => (&[0, 1, 2, 3, 4, 5, 6, 7, 8], &[0, 8, 1, 6, 3, 5, 2, 7, 4]),
        _ => unreachable!("benchmark source count is fixed"),
    };
    shuffled_positions
        .iter()
        .map(|position| subset[*position])
        .collect()
}
