use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource, SobelNode};
use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, GraphOutputBatch, GraphOutputValue,
    GraphSession, OutputReadbackRegion, RenderGraph, Roi, TextureDesc, TextureUsage, Timestamp,
    sobel_rgba8,
};
use std::error::Error;
use std::time::{Duration, Instant};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const ROI: Roi = Roi {
    x: 117,
    y: 61,
    width: 319,
    height: 181,
};
const DEFAULT_WARMUPS: usize = 5;
const DEFAULT_PAIRS: usize = 31;

struct Sample {
    elapsed: Duration,
    returned_bytes: usize,
    pixels: Vec<u8>,
    report: motionforge::graph::ExecutionReport,
}

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err(
            "set MOTIONFORGE_REQUIRE_GPU=1; this benchmark requires real GPU execution".into(),
        );
    }
    if !std::env::var("WGPU_BACKEND").is_ok_and(|backend| backend.eq_ignore_ascii_case("metal")) {
        return Err("set WGPU_BACKEND=metal to run the required Metal comparison".into());
    }
    let warmups = env_usize("MOTIONFORGE_SESSION_ROI_WARMUPS", DEFAULT_WARMUPS)?;
    let pairs = env_usize("MOTIONFORGE_SESSION_ROI_PAIRS", DEFAULT_PAIRS)?;
    if warmups == 0 || pairs < 31 {
        return Err("use at least 1 warmup pair and 31 measured counterbalanced pairs".into());
    }

    let descriptor = TextureDesc::rgba8_2d(
        WIDTH,
        HEIGHT,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    );
    let pixels = fixture();
    let cpu_reference = sobel_rgba8(&pixels, WIDTH, HEIGHT)?;
    let roi_reference = crop_rgba8(&cpu_reference, ROI, WIDTH);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor)?;
    graph.add_upload(input, pixels.clone())?;
    let output = graph.attach(SobelNode::new(input))?;
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "sobel",
        OutputResource::Texture(output),
    )])?;
    let mut session = GraphSession::new_outputs(graph, input, outputs, 1)?;
    let full_bytes = (WIDTH as usize) * (HEIGHT as usize) * 4;
    let roi_bytes = (ROI.width as usize) * (ROI.height as usize) * 4;

    println!(
        "GraphSession matched readback comparison workload={}x{} roi={},{},{},{} warmup_pairs={} measured_pairs={} graph_passes=1 graph_dispatch_count=not_exposed protocol=alternating_full_and_roi same_graph_same_session full_graph_execution=true timer=submit_outputs_to_poll_outputs_completed includes_input_clone=true excludes_region_configuration_and_cpu_oracle=true backend=Metal speedup_claim=none",
        WIDTH, HEIGHT, ROI.x, ROI.y, ROI.width, ROI.height, warmups, pairs
    );
    println!(
        "expected_returned_bytes full={} roi={} reduction_percent={:.2}",
        full_bytes,
        roi_bytes,
        100.0 * (1.0 - roi_bytes as f64 / full_bytes as f64)
    );

    let mut frame_index = 0_u64;
    for warmup in 0..warmups {
        let order = if warmup % 2 == 0 {
            [false, true]
        } else {
            [true, false]
        };
        for regional in order {
            run_sample(
                &mut session,
                &pixels,
                &cpu_reference,
                &roi_reference,
                regional,
                frame_index,
            )?;
            frame_index += 1;
        }
    }

    let mut full = Vec::with_capacity(pairs);
    let mut regional = Vec::with_capacity(pairs);
    let mut paired_delta_ms = Vec::with_capacity(pairs);
    let mut paired_ratio = Vec::with_capacity(pairs);
    for pair_index in 0..pairs {
        let order = if pair_index % 2 == 0 {
            [false, true]
        } else {
            [true, false]
        };
        let mut pair: [Option<Sample>; 2] = [None, None];
        for is_regional in order {
            pair[usize::from(is_regional)] = Some(run_sample(
                &mut session,
                &pixels,
                &cpu_reference,
                &roi_reference,
                is_regional,
                frame_index,
            )?);
            frame_index += 1;
        }
        let full_sample = pair[0].take().ok_or("missing full-frame sample")?;
        let roi_sample = pair[1].take().ok_or("missing regional sample")?;
        let full_crop = crop_rgba8(&full_sample.pixels, ROI, WIDTH);
        if full_crop != roi_sample.pixels {
            return Err(format!(
                "full-frame crop differs from regional readback at pair {}",
                pair_index + 1
            )
            .into());
        }
        let full_ms = milliseconds(full_sample.elapsed);
        let roi_ms = milliseconds(roi_sample.elapsed);
        paired_delta_ms.push(roi_ms - full_ms);
        paired_ratio.push(roi_ms / full_ms);
        println!(
            "pair={} order={:?} full_ms={:.3} roi_ms={:.3} roi_minus_full_ms={:.3} roi_over_full={:.4} bytes={}/{} exact_full_crop=true",
            pair_index + 1,
            order.map(|value| if value { "roi" } else { "full" }),
            full_ms,
            roi_ms,
            roi_ms - full_ms,
            roi_ms / full_ms,
            full_sample.returned_bytes,
            roi_sample.returned_bytes
        );
        full.push(full_sample);
        regional.push(roi_sample);
    }

    print_summary("full", &full);
    print_summary("roi", &regional);
    println!(
        "paired_roi_minus_full_ms median={:.3} p95={:.3} raw={:?}",
        percentile(&paired_delta_ms, 0.50),
        percentile(&paired_delta_ms, 0.95),
        paired_delta_ms
    );
    println!(
        "paired_roi_over_full median={:.4} p95={:.4} raw={:?}",
        percentile(&paired_ratio, 0.50),
        percentile(&paired_ratio, 0.95),
        paired_ratio
    );
    print_report("full", full.last().ok_or("no full samples")?);
    print_report("roi", regional.last().ok_or("no regional samples")?);
    println!("oracle=sobel_rgba8 CPU reference plus exact crop parity tolerance=2");
    Ok(())
}

fn run_sample(
    session: &mut GraphSession,
    pixels: &[u8],
    cpu_reference: &[u8],
    roi_reference: &[u8],
    regional: bool,
    index: u64,
) -> Result<Sample, Box<dyn Error>> {
    if regional {
        session.set_output_readback_regions(&[OutputReadbackRegion::new("sobel", ROI)])?;
    } else {
        session.set_output_readback_regions(&[])?;
    }
    let frame = FrameDesc {
        image: descriptor(),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(index as f64 / 24.0),
        index,
    };
    let start = Instant::now();
    session.submit_outputs(frame, pixels.to_vec())?;
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed()? {
            break batch;
        }
        std::thread::yield_now();
    };
    let elapsed = start.elapsed();
    validate_output(
        batch,
        regional,
        cpu_reference,
        roi_reference,
        elapsed,
        index,
    )
}

fn validate_output(
    batch: GraphOutputBatch,
    regional: bool,
    cpu_reference: &[u8],
    roi_reference: &[u8],
    elapsed: Duration,
    expected_index: u64,
) -> Result<Sample, Box<dyn Error>> {
    if batch.descriptor.index != expected_index
        || batch.descriptor.timestamp != Timestamp(expected_index as f64 / 24.0)
    {
        return Err(format!(
            "GraphSession changed metadata for frame {expected_index}: index={}, timestamp={:?}",
            batch.descriptor.index, batch.descriptor.timestamp
        )
        .into());
    }
    if batch.outputs.len() != 1 || batch.outputs[0].name != "sobel" {
        return Err("GraphSession returned an unexpected output set".into());
    }
    let output = batch.outputs.into_iter().next().unwrap();
    let pixels = match (regional, output.value) {
        (
            true,
            GraphOutputValue::TextureRegion {
                descriptor: source,
                region,
                pixels,
            },
        ) if source.extent.width == WIDTH && source.extent.height == HEIGHT && region == ROI => {
            pixels
        }
        (false, GraphOutputValue::Texture { descriptor, pixels })
            if descriptor.extent.width == WIDTH && descriptor.extent.height == HEIGHT =>
        {
            pixels
        }
        (true, GraphOutputValue::TextureRegion { .. }) => {
            return Err("regional output returned incorrect source metadata".into());
        }
        _ => return Err("GraphSession returned the wrong texture readback variant".into()),
    };
    let expected = if regional {
        roi_reference
    } else {
        cpu_reference
    };
    assert_pixels_close(&pixels, expected, 2, if regional { "ROI" } else { "full" })?;
    let returned_bytes = pixels.len();
    Ok(Sample {
        elapsed,
        returned_bytes,
        pixels,
        report: batch.report,
    })
}

fn descriptor() -> TextureDesc {
    TextureDesc::rgba8_2d(
        WIDTH,
        HEIGHT,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    )
}

fn fixture() -> Vec<u8> {
    (0..WIDTH * HEIGHT)
        .flat_map(|index| {
            let x = (index % WIDTH) as u8;
            let y = (index / WIDTH) as u8;
            [
                x.wrapping_add(17),
                y.wrapping_add(43),
                x.wrapping_add(y),
                255,
            ]
        })
        .collect()
}

fn crop_rgba8(pixels: &[u8], region: Roi, width: u32) -> Vec<u8> {
    let mut crop = Vec::with_capacity((region.width * region.height * 4) as usize);
    for y in region.y..region.y + region.height {
        let start = ((y * width + region.x) * 4) as usize;
        let end = start + (region.width * 4) as usize;
        crop.extend_from_slice(&pixels[start..end]);
    }
    crop
}

fn assert_pixels_close(
    actual: &[u8],
    expected: &[u8],
    tolerance: u8,
    label: &str,
) -> Result<(), Box<dyn Error>> {
    if actual.len() != expected.len() {
        return Err(format!(
            "{label} output has {} bytes, expected {}",
            actual.len(),
            expected.len()
        )
        .into());
    }
    if let Some((index, (actual, expected))) = actual
        .iter()
        .zip(expected)
        .enumerate()
        .find(|(_, (actual, expected))| actual.abs_diff(**expected) > tolerance)
    {
        return Err(format!(
            "{label} CPU parity failed at byte {index}: GPU={actual}, CPU={expected}, tolerance={tolerance}"
        )
        .into());
    }
    Ok(())
}

fn print_summary(label: &str, samples: &[Sample]) {
    let times = samples
        .iter()
        .map(|sample| milliseconds(sample.elapsed))
        .collect::<Vec<_>>();
    println!(
        "route={} median_ms={:.3} p95_ms={:.3} samples={} returned_bytes={} raw_ms={:?}",
        label,
        percentile(&times, 0.50),
        percentile(&times, 0.95),
        samples.len(),
        samples
            .iter()
            .map(|sample| sample.returned_bytes)
            .sum::<usize>()
            / samples.len(),
        times
    );
}

fn print_report(label: &str, sample: &Sample) {
    let report = &sample.report;
    println!(
        "report route={label} submissions={:?} host_input_bytes={:?} host_output_bytes={:?} gpu_copy_count={:?} host_copy_count={:?} fused_dispatches={:?}",
        report.submissions,
        report.host_input_bytes,
        report.host_output_bytes,
        report.gpu_copy_count,
        report.host_copy_count,
        report.fusion.fused_dispatches
    );
}

fn percentile(values: &[f64], fraction: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let index = ((sorted.len() as f64 * fraction).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[index]
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn env_usize(name: &str, default: usize) -> Result<usize, Box<dyn Error>> {
    Ok(std::env::var(name)
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(default))
}
