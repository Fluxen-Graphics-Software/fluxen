use std::hint::black_box;
use std::time::{Duration, Instant};

use motionforge::algorithms::{DENSE_OPTICAL_FLOW_WGSL, DenseOpticalFlow};
use motionforge::graph::{
    Backend, ComputePass, Pass, RenderGraph, RenderPlan, ShaderId, SubmissionStatus, TextureId,
};
use motionforge::prelude::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, PixelFormat, TextureDesc, TextureUsage,
    Timestamp,
};
use motionforge::wgpu::{OutputReadback, OutputReadbackRequest, WgpuBackend};

const WARMUPS: usize = 1;
const DEFAULT_SAMPLES: usize = 11;
const FLOW_TOLERANCE: f32 = 1.0e-3;
const RGBA32F_BYTES_PER_PIXEL: u64 = 16;

struct FlowGraph {
    plan: RenderPlan,
    inputs: [TextureId; 2],
    output: TextureId,
    scratch: Vec<TextureId>,
    build_time: Duration,
    lower_time: Duration,
    graph_passes: usize,
    compute_passes: usize,
}

struct Fixture {
    name: &'static str,
    reference: Vec<u8>,
    current: Vec<u8>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err("set MOTIONFORGE_REQUIRE_GPU=1 to run this benchmark".into());
    }
    let samples = std::env::var("MOTIONFORGE_GPU_FLOW_BENCH_SAMPLES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_SAMPLES);
    let mut cases = vec![(640, 360, vec![1, 3, 5, 9, 16], true)];
    if std::env::var_os("MOTIONFORGE_GPU_FLOW_BENCH_FULL_HD").is_some() {
        let mut radii = vec![5, 9];
        if std::env::var_os("MOTIONFORGE_GPU_FLOW_BENCH_FULL_HD_R16").is_some() {
            radii.push(16);
        }
        cases.push((1920, 1080, radii, false));
    }

    let mut backend = WgpuBackend::new()?;
    for (width, height, radii, include_low_contrast) in cases {
        let descriptor = texture_descriptor(width, height);
        let frame = frame_descriptor(descriptor);
        let mut fixtures = vec![translated_texture(width, height)];
        if include_low_contrast {
            fixtures.push(low_contrast_texture(width, height));
        }
        for fixture in fixtures {
            for radius in radii.iter().copied() {
                benchmark_case(
                    &mut backend,
                    &frame,
                    width,
                    height,
                    radius,
                    &fixture,
                    samples,
                )?;
            }
        }
    }
    Ok(())
}

fn benchmark_case(
    backend: &mut WgpuBackend,
    frame: &FrameDesc,
    width: u32,
    height: u32,
    radius: u32,
    fixture: &Fixture,
    samples: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let expected = scalar_reference(&fixture.reference, &fixture.current, width, height, radius);
    let direct = build_graph(width, height, radius, fixture, false)?;
    let production = build_graph(width, height, radius, fixture, true)?;
    validate_plan(
        &direct,
        width,
        height,
        radius,
        &["motionforge.dense_optical_flow"],
    )?;
    let production_shaders = if radius >= 5 {
        vec![
            "motionforge.dense_optical_flow.horizontal_primary",
            "motionforge.dense_optical_flow.horizontal_secondary",
            "motionforge.dense_optical_flow.vertical_solve",
        ]
    } else {
        vec!["motionforge.dense_optical_flow"]
    };
    validate_plan(&production, width, height, radius, &production_shaders)?;

    let direct_output = execute_with_readback(backend, frame, &direct)?;
    let direct_error = verify_field(&direct_output, &expected, width, height)?;
    let production_output = execute_with_readback(backend, frame, &production)?;
    let production_error = verify_field(&production_output, &expected, width, height)?;

    let (direct_submit_samples, production_submit_samples) =
        measure_pair(backend, frame, &direct, &production, samples)?;
    let (direct_readback_samples, production_readback_samples) =
        measure_readback_pair(backend, frame, &direct, &production, samples)?;

    let upload_bytes = (fixture.reference.len() + fixture.current.len()) as u64;
    let output_bytes = u64::from(width) * u64::from(height) * RGBA32F_BYTES_PER_PIXEL;
    let production_scratch_bytes = if radius >= 5 {
        2 * u64::from(width) * u64::from(height) * RGBA32F_BYTES_PER_PIXEL
    } else {
        0
    };
    println!(
        "benchmark=gpu_dense_optical_flow case={} extent={}x{} radius={} samples={} warmups={} upload_bytes_per_run={} rgba32f_output_bytes={} direct_compute_passes={} direct_graph_passes={} production_compute_passes={} production_graph_passes={} production_shaders={} production_logical_scratch_bytes={} direct_max_error={:.7} production_max_error={:.7} direct_graph_build_us={} direct_plan_us={} production_graph_build_us={} production_plan_us={} direct_submit_ready_median_ms={:.3} direct_submit_ready_p95_ms={:.3} direct_submit_ready_raw_ms={} production_submit_ready_median_ms={:.3} production_submit_ready_p95_ms={:.3} production_submit_ready_raw_ms={} direct_submit_readback_median_ms={:.3} direct_submit_readback_p95_ms={:.3} direct_submit_readback_raw_ms={} production_submit_readback_median_ms={:.3} production_submit_readback_p95_ms={:.3} production_submit_readback_raw_ms={}",
        fixture.name,
        width,
        height,
        radius,
        samples,
        WARMUPS,
        upload_bytes,
        output_bytes,
        direct.compute_passes,
        direct.graph_passes,
        production.compute_passes,
        production.graph_passes,
        production_shaders.join(","),
        production_scratch_bytes,
        direct_error,
        production_error,
        direct.build_time.as_micros(),
        direct.lower_time.as_micros(),
        production.build_time.as_micros(),
        production.lower_time.as_micros(),
        percentile_ms(&direct_submit_samples, 50),
        percentile_ms(&direct_submit_samples, 95),
        raw_ms(&direct_submit_samples),
        percentile_ms(&production_submit_samples, 50),
        percentile_ms(&production_submit_samples, 95),
        raw_ms(&production_submit_samples),
        percentile_ms(&direct_readback_samples, 50),
        percentile_ms(&direct_readback_samples, 95),
        raw_ms(&direct_readback_samples),
        percentile_ms(&production_readback_samples, 50),
        percentile_ms(&production_readback_samples, 95),
        raw_ms(&production_readback_samples),
    );
    black_box((direct.output, production.output));
    Ok(())
}

fn build_graph(
    width: u32,
    height: u32,
    radius: u32,
    fixture: &Fixture,
    use_production_builder: bool,
) -> Result<FlowGraph, Box<dyn std::error::Error>> {
    let build_start = Instant::now();
    let mut graph = RenderGraph::new();
    let descriptor = texture_descriptor(width, height);
    let reference = graph.import_texture(descriptor)?;
    let current = graph.import_texture(descriptor)?;
    graph.add_upload(reference, fixture.reference.clone())?;
    graph.add_upload(current, fixture.current.clone())?;
    let output = if use_production_builder {
        DenseOpticalFlow::new(width, height, radius)?
            .add_to_graph(&mut graph, reference, current)?
    } else {
        add_direct_flow(&mut graph, reference, current, width, height, radius)?
    };
    let build_time = build_start.elapsed();
    let lower_start = Instant::now();
    let plan = graph.finish()?;
    let lower_time = lower_start.elapsed();
    let graph_passes = plan.passes().len();
    let compute_passes = plan
        .passes()
        .iter()
        .filter(|pass| matches!(pass, Pass::Compute(_)))
        .count();
    let scratch = if use_production_builder && radius >= 5 {
        plan.passes()
            .iter()
            .filter_map(|pass| match pass {
                Pass::Compute(compute) if compute.label.contains("horizontal") => {
                    compute.writes.first().copied()
                }
                _ => None,
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(FlowGraph {
        plan,
        inputs: [reference, current],
        output,
        scratch,
        build_time,
        lower_time,
        graph_passes,
        compute_passes,
    })
}

fn add_direct_flow(
    graph: &mut RenderGraph,
    reference: TextureId,
    current: TextureId,
    width: u32,
    height: u32,
    radius: u32,
) -> Result<TextureId, Box<dyn std::error::Error>> {
    let output = graph.create_texture(TextureDesc::rgba32_float_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::STORAGE,
    ))?;
    let shader = ShaderId::new("motionforge.dense_optical_flow");
    graph.register_wgsl(shader.clone(), DENSE_OPTICAL_FLOW_WGSL)?;
    graph.add_compute_pass(ComputePass {
        label: "dense optical flow direct benchmark baseline".into(),
        shader,
        reads: vec![reference, current],
        writes: vec![output],
        workgroups: [width.div_ceil(16), height.div_ceil(16), 1],
        parameters: flow_parameters(width, height, radius),
    })?;
    Ok(output)
}

fn validate_plan(
    graph: &FlowGraph,
    width: u32,
    height: u32,
    radius: u32,
    expected_shaders: &[&str],
) -> Result<(), Box<dyn std::error::Error>> {
    let computes = graph
        .plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            Pass::Compute(compute) => Some(compute),
            _ => None,
        })
        .collect::<Vec<_>>();
    let input_bytes = width as usize * height as usize * PixelFormat::Rgba8.bytes_per_texel();
    let uploads_match_inputs = matches!(
        graph.plan.passes().first(),
        Some(Pass::Upload { texture, data }) if *texture == graph.inputs[0] && data.len() == input_bytes
    ) && matches!(
        graph.plan.passes().get(1),
        Some(Pass::Upload { texture, data }) if *texture == graph.inputs[1] && data.len() == input_bytes
    );
    if !uploads_match_inputs {
        return Err("dense-flow graph must upload reference and current inputs in order".into());
    }
    if graph.compute_passes != expected_shaders.len() || computes.len() != expected_shaders.len() {
        return Err(format!(
            "unexpected dense-flow compute count: expected {}, got {}",
            expected_shaders.len(),
            graph.compute_passes,
        )
        .into());
    }
    let workgroups = [width.div_ceil(16), height.div_ceil(16), 1];
    let parameters = flow_parameters(width, height, radius);
    let expected_float_desc =
        TextureDesc::rgba32_float_2d(width, height, TextureUsage::SAMPLED | TextureUsage::STORAGE);
    for (index, (compute, expected_shader)) in computes.iter().zip(expected_shaders).enumerate() {
        if compute.shader.as_str() != *expected_shader
            || compute.workgroups != workgroups
            || compute.parameters != parameters
        {
            return Err(format!(
                "unexpected dense-flow pass {index}: shader={}, expected={expected_shader}, workgroups={:?}, parameters={:?}",
                compute.shader.as_str(),
                compute.workgroups,
                compute.parameters
            )
            .into());
        }
    }
    if expected_shaders.len() == 1 {
        if graph.graph_passes != 3
            || computes[0].reads != graph.inputs
            || computes[0].writes != [graph.output]
            || !graph.scratch.is_empty()
        {
            return Err("direct dense-flow pass sequence/resources are incorrect".into());
        }
    } else {
        if graph.graph_passes != 5 {
            return Err(format!(
                "separable dense-flow graph has {} passes and {} compute passes; actual sequence={:?}",
                graph.graph_passes,
                graph.compute_passes,
                graph.plan.passes().iter().map(|pass| match pass {
                    Pass::Upload { texture, .. } => format!("upload:{texture:?}"),
                    Pass::Compute(compute) => format!("compute:{}", compute.shader.as_str()),
                    other => format!("other:{other:?}"),
                }).collect::<Vec<_>>()
            )
            .into());
        }
        if graph.scratch.len() != 2 {
            return Err(format!(
                "separable dense-flow discovered {} scratch maps, expected two; compute labels: {:?}",
                graph.scratch.len(),
                computes.iter().map(|compute| compute.label.as_str()).collect::<Vec<_>>()
            )
            .into());
        }
        if computes[0].reads != graph.inputs || computes[1].reads != graph.inputs {
            return Err(format!(
                "separable horizontal inputs differ from graph inputs: expected={:?}, primary={:?}, secondary={:?}",
                graph.inputs, computes[0].reads, computes[1].reads
            )
            .into());
        }
        if computes[0].writes.len() != 1 || computes[1].writes.len() != 1 {
            return Err(format!(
                "separable horizontal pass write counts are invalid: primary={}, secondary={}",
                computes[0].writes.len(),
                computes[1].writes.len()
            )
            .into());
        }
        let primary = computes[0].writes[0];
        let secondary = computes[1].writes[0];
        if primary == secondary
            || graph.scratch != [primary, secondary]
            || computes[2].reads != [primary, secondary]
            || computes[2].writes != [graph.output]
        {
            return Err("separable dense-flow scratch/output relationships are incorrect".into());
        }
        for texture in &graph.scratch {
            let scratch_desc = graph
                .plan
                .textures()
                .iter()
                .find(|resource| resource.id == *texture)
                .map(|resource| resource.desc)
                .ok_or("dense-flow scratch descriptor is missing")?;
            if scratch_desc != expected_float_desc {
                return Err(
                    format!("unexpected dense-flow scratch descriptor: {scratch_desc:?}").into(),
                );
            }
        }
    }

    for texture in graph.inputs {
        let input_desc = graph
            .plan
            .textures()
            .iter()
            .find(|resource| resource.id == texture)
            .map(|resource| resource.desc)
            .ok_or("dense-flow input descriptor is missing")?;
        if input_desc != texture_descriptor(width, height) {
            return Err(format!("unexpected dense-flow input descriptor: {input_desc:?}").into());
        }
    }
    let output_desc = graph
        .plan
        .textures()
        .iter()
        .find(|texture| texture.id == graph.output)
        .map(|texture| texture.desc)
        .ok_or("dense-flow output descriptor is missing")?;
    if output_desc != expected_float_desc {
        return Err(format!("unexpected dense-flow output descriptor: {output_desc:?}").into());
    }
    Ok(())
}

fn flow_parameters(width: u32, height: u32, radius: u32) -> Vec<u8> {
    let mut parameters = vec![0; 16];
    parameters[0..4].copy_from_slice(&width.to_ne_bytes());
    parameters[4..8].copy_from_slice(&height.to_ne_bytes());
    parameters[8..12].copy_from_slice(&radius.to_ne_bytes());
    parameters
}

fn measure_pair(
    backend: &mut WgpuBackend,
    frame: &FrameDesc,
    direct: &FlowGraph,
    production: &FlowGraph,
    samples: usize,
) -> Result<(Vec<Duration>, Vec<Duration>), Box<dyn std::error::Error>> {
    for _ in 0..WARMUPS {
        execute_to_ready(backend, frame, &direct.plan)?;
        execute_to_ready(backend, frame, &production.plan)?;
    }
    let mut direct_timings = Vec::with_capacity(samples);
    let mut production_timings = Vec::with_capacity(samples);
    for index in 0..samples {
        if index.is_multiple_of(2) {
            direct_timings.push(execute_to_ready(backend, frame, &direct.plan)?);
            production_timings.push(execute_to_ready(backend, frame, &production.plan)?);
        } else {
            production_timings.push(execute_to_ready(backend, frame, &production.plan)?);
            direct_timings.push(execute_to_ready(backend, frame, &direct.plan)?);
        }
    }
    direct_timings.sort_unstable();
    production_timings.sort_unstable();
    Ok((direct_timings, production_timings))
}

fn measure_readback_pair(
    backend: &mut WgpuBackend,
    frame: &FrameDesc,
    direct: &FlowGraph,
    production: &FlowGraph,
    samples: usize,
) -> Result<(Vec<Duration>, Vec<Duration>), Box<dyn std::error::Error>> {
    for _ in 0..WARMUPS {
        let _ = execute_with_readback(backend, frame, direct)?;
        let _ = execute_with_readback(backend, frame, production)?;
    }
    let mut direct_timings = Vec::with_capacity(samples);
    let mut production_timings = Vec::with_capacity(samples);
    for index in 0..samples {
        if index.is_multiple_of(2) {
            direct_timings.push(measure_one_readback(backend, frame, direct)?);
            production_timings.push(measure_one_readback(backend, frame, production)?);
        } else {
            production_timings.push(measure_one_readback(backend, frame, production)?);
            direct_timings.push(measure_one_readback(backend, frame, direct)?);
        }
    }
    direct_timings.sort_unstable();
    production_timings.sort_unstable();
    Ok((direct_timings, production_timings))
}

fn measure_one_readback(
    backend: &mut WgpuBackend,
    frame: &FrameDesc,
    graph: &FlowGraph,
) -> Result<Duration, Box<dyn std::error::Error>> {
    let start = Instant::now();
    let _ = execute_with_readback(backend, frame, graph)?;
    Ok(start.elapsed())
}

fn execute_to_ready(
    backend: &mut WgpuBackend,
    frame: &FrameDesc,
    plan: &RenderPlan,
) -> Result<Duration, Box<dyn std::error::Error>> {
    let start = Instant::now();
    let mut encoder = backend.begin_frame(frame)?;
    backend.execute_plan(plan, &mut encoder)?;
    let mut submission = backend.submit(encoder)?;
    while backend.poll_submission(&mut submission)? != SubmissionStatus::Ready {
        std::thread::yield_now();
    }
    Ok(start.elapsed())
}

fn execute_with_readback(
    backend: &mut WgpuBackend,
    frame: &FrameDesc,
    graph: &FlowGraph,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let request = [OutputReadbackRequest::Texture {
        texture: graph.output,
        width: frame.image.extent.width,
        height: frame.image.extent.height,
    }];
    let start = Instant::now();
    let (mut submission, mut tickets) =
        backend.execute_with_output_readbacks(frame, &graph.plan, &request)?;
    let mut output = None;
    let mut submission_ready = false;
    while output.is_none() || !submission_ready {
        if output.is_none() {
            for ticket in &mut tickets {
                if let Some(OutputReadback::Texture(bytes)) =
                    backend.poll_output_readback(ticket)?
                {
                    output = Some(bytes);
                }
            }
        }
        if !submission_ready {
            submission_ready = backend.poll_submission(&mut submission)? == SubmissionStatus::Ready;
        }
        if output.is_none() || !submission_ready {
            std::thread::yield_now();
        }
    }
    let elapsed = start.elapsed();
    let output = output.ok_or("dense-flow output readback returned no bytes")?;
    let expected_bytes = frame.image.extent.width as usize
        * frame.image.extent.height as usize
        * PixelFormat::Rgba32Float.bytes_per_texel();
    if output.len() != expected_bytes {
        return Err(format!(
            "dense-flow output readback has {} bytes, expected {expected_bytes}; elapsed={elapsed:?}",
            output.len()
        )
        .into());
    }
    Ok(output)
}

fn verify_field(
    actual: &[u8],
    expected: &[[f32; 4]],
    width: u32,
    height: u32,
) -> Result<f32, Box<dyn std::error::Error>> {
    if expected.len() != width as usize * height as usize {
        return Err(format!(
            "CPU reference has {} pixels, expected {}x{}",
            expected.len(),
            width,
            height
        )
        .into());
    }
    let mut max_error = 0.0_f32;
    for (index, expected) in expected.iter().enumerate() {
        let actual = std::array::from_fn::<_, 4, _>(|channel| {
            let offset = index * 16 + channel * 4;
            f32::from_ne_bytes(actual[offset..offset + 4].try_into().unwrap())
        });
        let x = index as u32 % width;
        let y = index as u32 / width;
        if (actual[2] > 0.0) != (expected[2] > 0.0) {
            return Err(format!(
                "singularity mismatch at ({x},{y}): GPU confidence {}, CPU confidence {}",
                actual[2], expected[2]
            )
            .into());
        }
        for channel in 0..3 {
            let error = (actual[channel] - expected[channel]).abs();
            max_error = max_error.max(error);
            let tolerance = FLOW_TOLERANCE + FLOW_TOLERANCE * expected[channel].abs();
            if error > tolerance {
                return Err(format!(
                    "flow channel {channel} mismatch at ({x},{y}): GPU {}, CPU {}, error={error}, tolerance={tolerance}",
                    actual[channel], expected[channel]
                )
                .into());
            }
        }
        if actual[3] != 1.0 {
            return Err(format!("flow alpha mismatch at ({x},{y}): {}", actual[3]).into());
        }
    }
    Ok(max_error)
}

fn scalar_reference(
    reference_rgba: &[u8],
    current_rgba: &[u8],
    width: u32,
    height: u32,
    radius: u32,
) -> Vec<[f32; 4]> {
    let reference = luma(reference_rgba);
    let current = luma(current_rgba);
    let mut field = vec![[0.0, 0.0, 0.0, 1.0]; (width * height) as usize];
    let radius = radius as i32;
    let border = radius + 1;
    for y in border..height as i32 - border {
        for x in border..width as i32 - border {
            let mut xx = 0.0_f32;
            let mut xy = 0.0_f32;
            let mut yy = 0.0_f32;
            let mut xt = 0.0_f32;
            let mut yt = 0.0_f32;
            let mut gradient_energy = 0.0_f32;
            for wy in -radius..=radius {
                for wx in -radius..=radius {
                    let sx = x + wx;
                    let sy = y + wy;
                    let center = sy as usize * width as usize + sx as usize;
                    let ix = (reference[center + 1] - reference[center - 1]) * 0.5;
                    let iy = (reference[center + width as usize]
                        - reference[center - width as usize])
                        * 0.5;
                    let it = current[center] - reference[center];
                    xx += ix * ix;
                    xy += ix * iy;
                    yy += iy * iy;
                    xt += ix * it;
                    yt += iy * it;
                    gradient_energy += ix * ix + iy * iy;
                }
            }
            let determinant = xx * yy - xy * xy;
            if determinant > 1.0e-6 {
                let dx = (xy * yt - yy * xt) / determinant;
                let dy = (xy * xt - xx * yt) / determinant;
                let confidence =
                    (determinant / (gradient_energy * gradient_energy + 1.0e-6)).clamp(0.0, 1.0);
                field[(y as usize * width as usize) + x as usize] = [dx, dy, confidence, 1.0];
            }
        }
    }
    field
}

fn luma(rgba: &[u8]) -> Vec<f32> {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| {
            0.299 * f32::from(pixel[0]) + 0.587 * f32::from(pixel[1]) + 0.114 * f32::from(pixel[2])
        })
        .collect()
}

fn translated_texture(width: u32, height: u32) -> Fixture {
    make_fixture("texture", width, height, texture_value)
}

fn low_contrast_texture(width: u32, height: u32) -> Fixture {
    make_fixture("low_contrast", width, height, |x, y| {
        100 + ((x * 17 + y * 29 + x * y * 3) % 4) as u8
    })
}

fn make_fixture(
    name: &'static str,
    width: u32,
    height: u32,
    value: impl Fn(u32, u32) -> u8,
) -> Fixture {
    let mut reference = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height {
        for x in 0..width {
            reference.extend_from_slice(&[value(x, y), value(x, y), value(x, y), 255]);
        }
    }
    let mut current = Vec::with_capacity(reference.len());
    for y in 0..height {
        for x in 0..width {
            let source_x = (x + width - 1) % width;
            let pixel = (y * width + source_x) as usize * 4;
            current.extend_from_slice(&reference[pixel..pixel + 4]);
        }
    }
    Fixture {
        name,
        reference,
        current,
    }
}

fn texture_value(x: u32, y: u32) -> u8 {
    ((x.wrapping_mul(19) + y.wrapping_mul(37) + (x.wrapping_mul(y) % 251)) % 251) as u8
}

fn texture_descriptor(width: u32, height: u32) -> TextureDesc {
    TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    )
}

fn frame_descriptor(image: TextureDesc) -> FrameDesc {
    FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    }
}

fn percentile_ms(samples: &[Duration], percentile: usize) -> f64 {
    let rank = (samples.len() * percentile).div_ceil(100).max(1) - 1;
    samples[rank.min(samples.len() - 1)].as_secs_f64() * 1_000.0
}

fn raw_ms(samples: &[Duration]) -> String {
    samples
        .iter()
        .map(|sample| format!("{:.3}", sample.as_secs_f64() * 1_000.0))
        .collect::<Vec<_>>()
        .join(",")
}
