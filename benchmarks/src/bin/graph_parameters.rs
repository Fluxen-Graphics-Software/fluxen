use motionforge::algorithms::{Exposure, exposure_rgba8};
use motionforge::graph::{
    ExposureNode, GraphParameterSnapshot, GraphParameterUpdate, GraphParameterValue,
};
use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, GraphSession, RenderGraph, TextureDesc,
    TextureUsage, Timestamp,
};
use std::time::{Duration, Instant};

const EXPOSURE_STOPS: f32 = 1.0;

#[derive(Clone, Copy)]
struct Sample {
    submit: Duration,
    end_to_end: Duration,
}

struct SampleConfig<'a> {
    width: u32,
    height: u32,
    pixels: &'a [u8],
    expected: &'a [u8],
    parameter: motionforge::graph::GraphParameterId,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let samples = std::env::var("MOTIONFORGE_PARAMETER_BENCH_SAMPLES")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(31);
    let warmups = std::env::var("MOTIONFORGE_PARAMETER_BENCH_WARMUPS")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(5);
    if samples < 3 || warmups == 0 {
        return Err("use at least 3 samples and 1 warmup".into());
    }

    for (width, height) in [(1, 1), (640, 360)] {
        benchmark_extent(width, height, warmups, samples)?;
    }
    Ok(())
}

fn benchmark_extent(
    width: u32,
    height: u32,
    warmups: usize,
    sample_count: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    );
    let pixels = fixture(width, height);
    let config = Exposure::new(EXPOSURE_STOPS)?;
    let setup_start = Instant::now();
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor)?;
    graph.add_upload(input, pixels.clone())?;
    let output = graph.attach(ExposureNode::with_animatable_stops(input, config))?;
    let parameter = graph
        .parameters_for_output(output)
        .into_iter()
        .find(|slot| slot.name == "exposure.stops")
        .ok_or("animatable Exposure did not declare its stops parameter")?
        .id;
    let mut session = GraphSession::new(graph, input, output, 1)?;
    let setup_time = setup_start.elapsed();
    let expected = exposure_rgba8(&pixels, width, height, config)?;
    let sample_config = SampleConfig {
        width,
        height,
        pixels: &pixels,
        expected: &expected,
        parameter,
    };

    let mut frame_index = 0_u64;
    for _ in 0..warmups {
        run_sample(&mut session, &sample_config, frame_index, false)?;
        frame_index += 1;
        run_sample(&mut session, &sample_config, frame_index, true)?;
        frame_index += 1;
    }

    let mut static_samples = Vec::with_capacity(sample_count);
    let mut parameter_samples = Vec::with_capacity(sample_count);
    let mut paired_submit_delta_ns = Vec::with_capacity(sample_count);
    let mut paired_end_to_end_delta_ns = Vec::with_capacity(sample_count);
    for pair in 0..sample_count {
        let static_first = pair % 2 == 0;
        let (static_sample, dynamic_sample) = if static_first {
            let static_sample = run_sample(&mut session, &sample_config, frame_index, false)?;
            frame_index += 1;
            let dynamic_sample = run_sample(&mut session, &sample_config, frame_index, true)?;
            (static_sample, dynamic_sample)
        } else {
            let dynamic_sample = run_sample(&mut session, &sample_config, frame_index, true)?;
            frame_index += 1;
            let static_sample = run_sample(&mut session, &sample_config, frame_index, false)?;
            (static_sample, dynamic_sample)
        };
        static_samples.push(static_sample);
        parameter_samples.push(dynamic_sample);
        paired_submit_delta_ns.push(
            dynamic_sample.submit.as_nanos() as i128 - static_sample.submit.as_nanos() as i128,
        );
        paired_end_to_end_delta_ns.push(
            dynamic_sample.end_to_end.as_nanos() as i128
                - static_sample.end_to_end.as_nanos() as i128,
        );
        frame_index += 1;
    }

    println!(
        "workload={width}x{height} samples={sample_count} warmups={warmups} setup_ms={:.3} passes=1 input_bytes={} output_bytes={} dynamic_bytes=4",
        milliseconds(setup_time),
        pixels.len(),
        expected.len()
    );
    print_summary("static_empty_snapshot", &static_samples);
    print_summary("per_frame_snapshot", &parameter_samples);
    println!(
        "paired_dynamic_minus_static_submit_median_ms={:.3} paired_dynamic_minus_static_submit_p95_ms={:.3}",
        signed_percentile_ms(&paired_submit_delta_ns, 0.50),
        signed_percentile_ms(&paired_submit_delta_ns, 0.95)
    );
    println!(
        "paired_dynamic_minus_static_end_to_end_median_ms={:.3} paired_dynamic_minus_static_end_to_end_p95_ms={:.3}",
        signed_percentile_ms(&paired_end_to_end_delta_ns, 0.50),
        signed_percentile_ms(&paired_end_to_end_delta_ns, 0.95)
    );
    println!(
        "raw_static_submit_ms={}",
        raw_values(static_samples.iter().map(|sample| sample.submit))
    );
    println!(
        "raw_dynamic_submit_ms={}",
        raw_values(parameter_samples.iter().map(|sample| sample.submit))
    );
    println!(
        "raw_static_end_to_end_ms={}",
        raw_values(static_samples.iter().map(|sample| sample.end_to_end))
    );
    println!(
        "raw_dynamic_end_to_end_ms={}",
        raw_values(parameter_samples.iter().map(|sample| sample.end_to_end))
    );
    Ok(())
}

fn run_sample(
    session: &mut GraphSession,
    config: &SampleConfig<'_>,
    index: u64,
    dynamic: bool,
) -> Result<Sample, Box<dyn std::error::Error>> {
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(
            config.width,
            config.height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        ),
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(index as f64 / 24.0),
        index,
    };
    let timestamp = frame.timestamp;
    let end_to_end_start = Instant::now();
    let submit_start = Instant::now();
    if dynamic {
        let snapshot = GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
            config.parameter,
            GraphParameterValue::F32(EXPOSURE_STOPS),
        )])?;
        session.submit_with_parameters(frame, config.pixels.to_vec(), snapshot)?;
    } else {
        session.submit(frame, config.pixels.to_vec())?;
    }
    let submit = submit_start.elapsed();

    let output = loop {
        if let Some(output) = session.poll_completed()? {
            break output;
        }
        std::thread::yield_now();
    };
    if output.descriptor.index != index || output.descriptor.timestamp != timestamp {
        return Err(format!("frame metadata changed for index {index}").into());
    }
    if output.pixels != config.expected {
        return Err(format!("pixel mismatch for frame {index}").into());
    }
    Ok(Sample {
        submit,
        end_to_end: end_to_end_start.elapsed(),
    })
}

fn fixture(width: u32, height: u32) -> Vec<u8> {
    (0..width * height)
        .flat_map(|index| {
            let x = (index % width) as u8;
            let y = (index / width) as u8;
            [
                x.wrapping_add(24),
                y.wrapping_add(32),
                x.wrapping_add(y),
                255,
            ]
        })
        .collect()
}

fn print_summary(label: &str, samples: &[Sample]) {
    let submit = samples
        .iter()
        .map(|sample| sample.submit)
        .collect::<Vec<_>>();
    let end_to_end = samples
        .iter()
        .map(|sample| sample.end_to_end)
        .collect::<Vec<_>>();
    println!(
        "{label} submit_median_ms={:.3} submit_p95_ms={:.3} end_to_end_median_ms={:.3} end_to_end_p95_ms={:.3}",
        percentile(&submit, 0.50),
        percentile(&submit, 0.95),
        percentile(&end_to_end, 0.50),
        percentile(&end_to_end, 0.95)
    );
}

fn percentile(values: &[Duration], fraction: f64) -> f64 {
    let mut milliseconds = values
        .iter()
        .map(|value| milliseconds(*value))
        .collect::<Vec<_>>();
    milliseconds.sort_by(f64::total_cmp);
    let index = ((milliseconds.len() as f64 * fraction).ceil() as usize)
        .saturating_sub(1)
        .min(milliseconds.len() - 1);
    milliseconds[index]
}

fn raw_values(values: impl Iterator<Item = Duration>) -> String {
    values
        .map(|value| format!("{:.3}", milliseconds(value)))
        .collect::<Vec<_>>()
        .join(",")
}

fn signed_percentile_ms(values: &[i128], fraction: f64) -> f64 {
    let mut milliseconds = values
        .iter()
        .map(|value| *value as f64 / 1_000_000.0)
        .collect::<Vec<_>>();
    milliseconds.sort_by(f64::total_cmp);
    let index = ((milliseconds.len() as f64 * fraction).ceil() as usize)
        .saturating_sub(1)
        .min(milliseconds.len() - 1);
    milliseconds[index]
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}
