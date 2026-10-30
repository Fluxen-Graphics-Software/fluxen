use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, ComputePass, ExternalInferencePass, FrameDesc, OnnxModel,
    Pass, ProviderKind, ProviderPolicy, RenderGraph, RuntimeConfig, ScalarType, SegmentedExecutor,
    TensorConversionKind, TensorConversionPass, TensorConversionPlacement, TensorDescriptor,
    TensorLayout, TensorMemory, TensorResource, TensorShape, TextureDesc, TextureUsage, Timestamp,
    WgpuBackend, WgpuHostTensorBridge,
    inference::{InferenceNode, Tensor},
};
use std::{
    fs,
    process::Command,
    time::{Duration, Instant},
};

use motionforge::{
    graph::HostTensorPayload,
    inference::{OnnxExternalExecutor, TensorBinding},
};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const WARMUPS: usize = 3;
const SAMPLES: usize = 15;
const LEGACY_WARMUPS: usize = 5;
const LEGACY_SAMPLES: usize = 31;

fn main() {
    let result = if std::env::var_os("MOTIONFORGE_ONNX_BENCH_LEGACY_ONLY").is_some() {
        run_legacy_only()
    } else {
        run().and_then(|()| benchmark_legacy_in_child())
    };
    if let Err(error) = result {
        eprintln!("ONNX benchmark failed: {error}");
        std::process::exit(1);
    }
}

fn benchmark_legacy_in_child() -> Result<(), Box<dyn std::error::Error>> {
    let status = Command::new(std::env::current_exe()?)
        .env("MOTIONFORGE_ONNX_BENCH_LEGACY_ONLY", "1")
        .status()?;
    if !status.success() {
        return Err(format!("legacy ONNX benchmark process exited with {status}").into());
    }
    Ok(())
}

fn run_legacy_only() -> Result<(), Box<dyn std::error::Error>> {
    let model_path = std::env::temp_dir().join(format!(
        "motionforge-onnx-legacy-benchmark-{}.onnx",
        std::process::id()
    ));
    fs::write(&model_path, add_relu_model(HEIGHT as u64, WIDTH as u64))?;
    let config = RuntimeConfig::from_env()?;
    let model = OnnxModel::load(&model_path, config)?;
    let node = InferenceNode::new(TensorBinding::new("input", TensorLayout::NHWC)?)
        .with_output(TensorBinding::new("output", TensorLayout::NHWC)?)
        .with_provider_policy(ProviderPolicy::required(ProviderKind::Cpu));
    benchmark_legacy_graph_provider(model, &node, tensor_descriptor(), &input_values())?;
    let _ = fs::remove_file(model_path);
    Ok(())
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let model_path = std::env::temp_dir().join(format!(
        "motionforge-onnx-benchmark-{}.onnx",
        std::process::id()
    ));
    fs::write(&model_path, add_relu_model(HEIGHT as u64, WIDTH as u64))?;

    let runtime_config = RuntimeConfig::from_env()?;
    let load_start = Instant::now();
    let model = match OnnxModel::load(&model_path, runtime_config.clone()) {
        Ok(model) => model,
        Err(error) if !required("MOTIONFORGE_REQUIRE_ONNX") => {
            eprintln!("SKIP: ONNX Runtime unavailable: {error}");
            let _ = fs::remove_file(model_path);
            return Ok(());
        }
        Err(error) => return Err(error.into()),
    };
    let model_load = load_start.elapsed();

    let frame_desc = frame_descriptor();
    let tensor_desc = tensor_descriptor();
    let input_values = input_values();
    let node = InferenceNode::new(TensorBinding::new("input", TensorLayout::NHWC)?)
        .with_output(TensorBinding::new("output", TensorLayout::NHWC)?)
        .with_placement(motionforge::inference::InferencePlacement::HostStaging)
        .with_provider_policy(ProviderPolicy::required(ProviderKind::Cpu));

    benchmark_provider(&model, &node, &input_values)?;

    let backend_init_start = Instant::now();
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) if !required("MOTIONFORGE_REQUIRE_GPU") => {
            eprintln!("SKIP: wgpu adapter unavailable: {error}");
            let _ = fs::remove_file(model_path);
            return Ok(());
        }
        Err(error) => return Err(error.into()),
    };
    let backend_init = backend_init_start.elapsed();

    let (plan, input, input_tensor) = build_graph(frame_desc.image, tensor_desc.clone(), &model)?;
    let inference_pass = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::ExternalInference(pass) => Some(pass),
            _ => None,
        })
        .ok_or("benchmark graph is missing its model-bound inference pass")?;
    let mut external_executor = OnnxExternalExecutor::for_graph(model)?;
    benchmark_graph_provider(
        &mut external_executor,
        inference_pass,
        input_tensor,
        tensor_desc.clone(),
        &input_values,
    )?;
    let mut executor = SegmentedExecutor::new(backend, external_executor);
    let mut bridge = WgpuHostTensorBridge::new();
    let frame = FrameDesc {
        index: 0,
        timestamp: Timestamp(0.0),
        image: frame_desc.image,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Opaque,
        },
    };
    let input_bytes = float_bytes(&input_values);

    let cold_start = Instant::now();
    let (first_report, first_outputs) =
        executor.execute_host_staged_with_bridge(&frame, &plan, &mut bridge)?;
    let cold_elapsed = cold_start.elapsed();
    validate_outputs(&first_outputs, &input_values)?;

    for _ in 0..WARMUPS {
        let (_, outputs) = executor.execute_host_staged_with_bridge(&frame, &plan, &mut bridge)?;
        validate_outputs(&outputs, &input_values)?;
    }

    let mut samples = Vec::with_capacity(SAMPLES);
    let mut last_report = first_report;
    for sample in 0..SAMPLES {
        let mut descriptor = frame;
        descriptor.index = (WARMUPS + sample + 1) as u64;
        descriptor.timestamp = Timestamp(descriptor.index as f64 / 24.0);
        let start = Instant::now();
        let (report, outputs) =
            executor.execute_host_staged_with_bridge(&descriptor, &plan, &mut bridge)?;
        samples.push(start.elapsed());
        validate_outputs(&outputs, &input_values)?;
        last_report = report;
    }
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let output_bytes = tensor_desc.byte_len()?;
    println!(
        "benchmark=onnx_host_staged width={WIDTH} height={HEIGHT} model=Add+Relu provider=CPU placement=HostStaging model_load_ms={:.3} backend_init_ms={:.3} first_staged_call_after_provider_warm_ms={:.3} warm_median_ms={:.3} samples={} warmups={} gpu_submissions={} provider_invocations={} host_readback_bytes={} host_upload_bytes={} host_copy_count={} input_tensor_bytes={} output_tensor_bytes={} checksum={}",
        model_load.as_secs_f64() * 1000.0,
        backend_init.as_secs_f64() * 1000.0,
        cold_elapsed.as_secs_f64() * 1000.0,
        median.as_secs_f64() * 1000.0,
        SAMPLES,
        WARMUPS,
        last_report.gpu_submissions(),
        last_report.provider_invocations(),
        last_report.host_readback_bytes(),
        last_report.host_upload_bytes(),
        last_report.host_copy_count(),
        input_bytes.len(),
        output_bytes,
        checksum(&first_outputs),
    );
    let _ = input;
    let _ = fs::remove_file(model_path);
    Ok(())
}

fn benchmark_provider(
    model: &OnnxModel,
    node: &InferenceNode,
    values: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    let tensor = Tensor::f32(
        vec![1, HEIGHT as usize, WIDTH as usize, 4],
        TensorLayout::NHWC,
        values.to_vec(),
    )?;
    let cold_start = Instant::now();
    let (cold_output, cold_report) = node.run(model, &tensor)?;
    let cold_total = cold_start.elapsed();
    validate_tensor(&cold_output, values)?;

    for _ in 0..WARMUPS {
        let (output, _) = node.run(model, &tensor)?;
        validate_tensor(&output, values)?;
    }
    let mut wall = Vec::with_capacity(SAMPLES);
    let mut runtime_nanos = Vec::with_capacity(SAMPLES);
    let mut conversion_nanos = Vec::with_capacity(SAMPLES);
    let mut final_report = cold_report;
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let (output, report) = node.run(model, &tensor)?;
        wall.push(start.elapsed());
        runtime_nanos.push(report.inference_nanos);
        conversion_nanos.push(report.transfer.conversion_nanos);
        validate_tensor(&output, values)?;
        final_report = report;
    }
    let wall_median = median_duration(&mut wall);
    let runtime_median = median_u128(&mut runtime_nanos);
    let conversion_median = median_u128(&mut conversion_nanos);
    println!(
        "benchmark=onnx_provider_only width={WIDTH} height={HEIGHT} provider={:?} placement={:?} cold_total_ms={:.3} warm_total_median_ms={:.3} runtime_median_ms={:.3} conversion_median_ms={:.3} input_bytes={} output_bytes={} samples={} warmups={} checksum={}",
        final_report.provider,
        final_report.placement,
        cold_total.as_secs_f64() * 1000.0,
        wall_median.as_secs_f64() * 1000.0,
        runtime_median as f64 / 1_000_000.0,
        conversion_median as f64 / 1_000_000.0,
        final_report.transfer.input_bytes,
        final_report.transfer.output_bytes,
        SAMPLES,
        WARMUPS,
        checksum_tensor(&cold_output),
    );
    Ok(())
}

fn benchmark_legacy_graph_provider(
    model: OnnxModel,
    node: &InferenceNode,
    descriptor: TensorDescriptor,
    values: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = RenderGraph::new();
    let mut input_resource = TensorResource::new("legacy-input", descriptor.clone());
    input_resource.external = true;
    let graph_node = node.add_to_graph(
        &mut graph,
        model.descriptor(),
        input_resource,
        TensorResource::new("legacy-output", descriptor.clone()),
    )?;
    let plan = graph.finish()?;
    let pass = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::ExternalInference(pass) => Some(pass),
            _ => None,
        })
        .ok_or("legacy graph has no inference operation")?;
    let payload = HostTensorPayload::new(graph_node.input, descriptor, float_bytes(values))?;
    let mut executor = OnnxExternalExecutor::new(model, node.clone())?;
    for _ in 0..LEGACY_WARMUPS {
        let (outputs, _) =
            executor.execute_host_staged_with_report(pass, std::slice::from_ref(&payload))?;
        validate_single_host_output(&outputs, values)?;
    }

    let mut wall = Vec::with_capacity(LEGACY_SAMPLES);
    let mut materialized_input_bytes = 0;
    let mut output_bytes = 0;
    let mut output_checksum = 0;
    for _ in 0..LEGACY_SAMPLES {
        let start = Instant::now();
        let (outputs, report) =
            executor.execute_host_staged_with_report(pass, std::slice::from_ref(&payload))?;
        wall.push(start.elapsed());
        validate_single_host_output(&outputs, values)?;
        materialized_input_bytes = report.transfer.input_bytes;
        output_bytes = report.transfer.output_bytes;
        output_checksum = outputs
            .first()
            .map_or(0, |output| checksum_bytes(output.bytes()));
    }
    wall.sort_unstable();
    let median = wall[wall.len() / 2];
    let p95 = wall[(wall.len() * 95).div_ceil(100) - 1];
    let raw_samples = wall
        .iter()
        .map(|sample| format!("{:.3}", sample.as_secs_f64() * 1_000.0))
        .collect::<Vec<_>>()
        .join(",");
    println!(
        "benchmark=onnx_legacy_graph_provider_only width={WIDTH} height={HEIGHT} provider=CPU placement=HostStaging warm_median_ms={:.3} p95_ms={:.3} input_materialized_bytes={} output_bytes={} samples={} warmups={} samples_ms=[{raw_samples}] checksum={output_checksum}",
        median.as_secs_f64() * 1_000.0,
        p95.as_secs_f64() * 1_000.0,
        materialized_input_bytes,
        output_bytes,
        LEGACY_SAMPLES,
        LEGACY_WARMUPS,
    );
    Ok(())
}

fn build_graph(
    image: TextureDesc,
    tensor: TensorDescriptor,
    model: &OnnxModel,
) -> Result<
    (
        motionforge::RenderPlan,
        motionforge::TextureId,
        motionforge::graph::TensorId,
    ),
    Box<dyn std::error::Error>,
> {
    let mut graph = RenderGraph::new();
    let source = graph.import_texture(image)?;
    let source_bytes = float_bytes(&input_values());
    graph.add_upload(source, source_bytes)?;
    let prefix = graph.create_texture(image)?;
    let provider_texture = graph.create_texture(image)?;
    let output = graph.create_texture(image)?;
    let input_tensor = graph.create_tensor(TensorResource::new("input", tensor.clone()))?;
    let final_tensor = graph.create_tensor(TensorResource::new("final", tensor.clone()))?;
    let prefix_shader = motionforge::ShaderId::new("motionforge.bench.onnx.prefix");
    graph.register_wgsl(prefix_shader.clone(), IDENTITY_SHADER)?;
    graph.add_compute_pass(ComputePass {
        label: "benchmark.prefix".into(),
        shader: prefix_shader,
        reads: vec![source],
        writes: vec![prefix],
        workgroups: [WIDTH.div_ceil(8), HEIGHT.div_ceil(8), 1],
        parameters: Vec::new(),
    })?;
    graph.add_tensor_conversion_pass(TensorConversionPass {
        label: "benchmark.image-to-host".into(),
        kind: TensorConversionKind::ImageToTensor,
        texture: prefix,
        tensor: input_tensor,
        placement: TensorConversionPlacement::HostStaging {
            readback_copies: 1,
            upload_copies: 0,
        },
    })?;
    let inference_outputs = model
        .inference()
        .input("input", input_tensor)
        .output("output", tensor.clone())
        .provider(ProviderPolicy::required(ProviderKind::Cpu))
        .attach(&mut graph)?;
    let output_tensor = inference_outputs
        .tensor("output")
        .map_err(|error| format!("model-bound inference output lookup failed: {error}"))?;
    graph.add_tensor_conversion_pass(TensorConversionPass {
        label: "benchmark.host-to-image".into(),
        kind: TensorConversionKind::TensorToImage,
        texture: provider_texture,
        tensor: output_tensor,
        placement: TensorConversionPlacement::HostStaging {
            readback_copies: 0,
            upload_copies: 1,
        },
    })?;
    let suffix_shader = motionforge::ShaderId::new("motionforge.bench.onnx.suffix");
    graph.register_wgsl(suffix_shader.clone(), IDENTITY_SHADER)?;
    graph.add_compute_pass(ComputePass {
        label: "benchmark.suffix".into(),
        shader: suffix_shader,
        reads: vec![provider_texture],
        writes: vec![output],
        workgroups: [WIDTH.div_ceil(8), HEIGHT.div_ceil(8), 1],
        parameters: Vec::new(),
    })?;
    graph.add_tensor_conversion_pass(TensorConversionPass {
        label: "benchmark.final-readback".into(),
        kind: TensorConversionKind::ImageToTensor,
        texture: output,
        tensor: final_tensor,
        placement: TensorConversionPlacement::HostStaging {
            readback_copies: 1,
            upload_copies: 0,
        },
    })?;
    Ok((graph.finish()?, source, input_tensor))
}

fn benchmark_graph_provider(
    executor: &mut OnnxExternalExecutor,
    pass: &ExternalInferencePass,
    input: motionforge::graph::TensorId,
    descriptor: TensorDescriptor,
    values: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    let payload = HostTensorPayload::new(input, descriptor, float_bytes(values))?;
    for _ in 0..WARMUPS {
        let (outputs, _) =
            executor.execute_host_staged_with_report(pass, std::slice::from_ref(&payload))?;
        validate_single_host_output(&outputs, values)?;
    }
    let mut wall = Vec::with_capacity(SAMPLES);
    let mut conversion_nanos = Vec::with_capacity(SAMPLES);
    let mut input_materialized_bytes = 0;
    let mut final_output = None;
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let (outputs, report) =
            executor.execute_host_staged_with_report(pass, std::slice::from_ref(&payload))?;
        wall.push(start.elapsed());
        conversion_nanos.push(report.transfer.conversion_nanos);
        input_materialized_bytes = report.transfer.input_bytes;
        validate_single_host_output(&outputs, values)?;
        final_output = outputs.into_iter().next();
    }
    let wall_median = median_duration(&mut wall);
    let conversion_median = median_u128(&mut conversion_nanos);
    println!(
        "benchmark=onnx_graph_provider_only width={WIDTH} height={HEIGHT} provider=CPU placement=HostStaging warm_median_ms={:.3} conversion_median_us={:.1} input_materialized_bytes={} output_bytes={} samples={} warmups={} checksum={}",
        wall_median.as_secs_f64() * 1_000.0,
        conversion_median as f64 / 1_000.0,
        input_materialized_bytes,
        final_output
            .as_ref()
            .map_or(0, |output| output.bytes().len()),
        SAMPLES,
        WARMUPS,
        final_output.map_or(0, |output| checksum_bytes(output.bytes())),
    );
    Ok(())
}

fn validate_single_host_output(
    outputs: &[HostTensorPayload],
    input: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    if outputs.len() != 1 {
        return Err(format!(
            "expected one model-bound host output, got {}",
            outputs.len()
        )
        .into());
    }
    let expected = float_bytes(&expected_values(input));
    if outputs[0].bytes() != expected {
        return Err("model-bound provider output differs from the Add+ReLU CPU reference".into());
    }
    Ok(())
}

fn checksum_bytes(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    })
}

fn validate_outputs(
    outputs: &[motionforge::graph::HostTensorPayload],
    input: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    if outputs.len() != 2 {
        return Err(format!("expected two host outputs, got {}", outputs.len()).into());
    }
    let expected = expected_values(input);
    for output in outputs {
        let actual = output.bytes();
        if actual.len() != expected.len() * 4 {
            return Err(format!("unexpected output size {}", actual.len()).into());
        }
        let (values, remainder) = actual.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(format!("output has {} trailing bytes", remainder.len()).into());
        }
        for (index, (bytes, expected)) in values.iter().zip(expected.iter()).enumerate() {
            let value = f32::from_ne_bytes(*bytes);
            if value != *expected {
                return Err(format!("output mismatch at {index}: {value} != {expected}").into());
            }
        }
    }
    Ok(())
}

fn validate_tensor(tensor: &Tensor, input: &[f32]) -> Result<(), Box<dyn std::error::Error>> {
    let expected = expected_values(input);
    let bytes = tensor.bytes();
    let (values, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(format!("provider output has {} trailing bytes", remainder.len()).into());
    }
    for (index, (chunk, expected)) in values.iter().zip(expected.iter()).enumerate() {
        let value = f32::from_ne_bytes(*chunk);
        if value != *expected {
            return Err(
                format!("provider output mismatch at {index}: {value} != {expected}").into(),
            );
        }
    }
    Ok(())
}

fn expected_values(values: &[f32]) -> Vec<f32> {
    values.iter().map(|value| (value + 1.0).max(0.0)).collect()
}

fn input_values() -> Vec<f32> {
    let count = WIDTH as usize * HEIGHT as usize * 4;
    (0..count)
        .map(|index| ((index % 29) as i32 - 14) as f32 * 0.25)
        .collect()
}

fn float_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn tensor_descriptor() -> TensorDescriptor {
    TensorDescriptor {
        scalar: ScalarType::F32,
        shape: TensorShape::Static(vec![1, HEIGHT as usize, WIDTH as usize, 4]),
        layout: TensorLayout::NHWC,
        strides: vec![
            HEIGHT as usize * WIDTH as usize * 16,
            WIDTH as usize * 16,
            16,
            4,
        ],
        alignment: 4,
        memory: TensorMemory::Host,
    }
}

fn frame_descriptor() -> FrameDesc {
    FrameDesc {
        index: 0,
        timestamp: Timestamp(0.0),
        image: TextureDesc::rgba32_float_2d(
            WIDTH,
            HEIGHT,
            TextureUsage::SAMPLED
                | TextureUsage::STORAGE
                | TextureUsage::COPY_SRC
                | TextureUsage::COPY_DST,
        ),
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Opaque,
        },
    }
}

fn median_duration(values: &mut [Duration]) -> Duration {
    values.sort_unstable();
    values[values.len() / 2]
}

fn median_u128(values: &mut [u128]) -> u128 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn checksum(outputs: &[motionforge::graph::HostTensorPayload]) -> u64 {
    outputs
        .iter()
        .flat_map(|output| output.bytes().iter())
        .take(128)
        .fold(0_u64, |sum, byte| sum.wrapping_add(u64::from(*byte)))
}

fn checksum_tensor(tensor: &Tensor) -> u64 {
    tensor
        .bytes()
        .iter()
        .take(128)
        .fold(0_u64, |sum, byte| sum.wrapping_add(u64::from(*byte)))
}

fn required(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| matches!(value.as_str(), "1" | "true" | "TRUE"))
}

const IDENTITY_SHADER: &str = r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dimensions = textureDimensions(output_texture);
    if (id.x >= dimensions.x || id.y >= dimensions.y) { return; }
    let coordinate = vec2<i32>(id.xy);
    textureStore(output_texture, coordinate, textureLoad(input_texture, coordinate, 0));
}
"#;

fn add_relu_model(height: u64, width: u64) -> Vec<u8> {
    let shape = [1, height, width, 4];
    let mut graph = Vec::new();
    field_bytes(
        1,
        &node(&["input", "bias"], "sum", "add", "Add"),
        &mut graph,
    );
    field_bytes(1, &node(&["sum"], "output", "relu", "Relu"), &mut graph);
    string_field(2, "benchmark_add_relu", &mut graph);
    field_bytes(5, &initializer(), &mut graph);
    field_bytes(11, &value_info("input", &shape), &mut graph);
    field_bytes(12, &value_info("output", &shape), &mut graph);
    let mut opset = Vec::new();
    field_varint(2, 13, &mut opset);
    let mut model = Vec::new();
    field_varint(1, 8, &mut model);
    field_bytes(7, &graph, &mut model);
    field_bytes(8, &opset, &mut model);
    model
}

fn initializer() -> Vec<u8> {
    let mut tensor = Vec::new();
    field_varint(1, 1, &mut tensor);
    field_varint(2, 1, &mut tensor);
    string_field(8, "bias", &mut tensor);
    tensor.extend_from_slice(&[0x22, 0x04, 0x00, 0x00, 0x80, 0x3f]);
    tensor
}

fn tensor_shape(shape: &[u64]) -> Vec<u8> {
    let mut output = Vec::new();
    for dimension in shape {
        let mut dimension_proto = Vec::new();
        field_varint(1, *dimension, &mut dimension_proto);
        field_bytes(1, &dimension_proto, &mut output);
    }
    output
}

fn value_info(name: &str, shape: &[u64]) -> Vec<u8> {
    let mut tensor_type = Vec::new();
    field_varint(1, 1, &mut tensor_type);
    field_bytes(2, &tensor_shape(shape), &mut tensor_type);
    let mut type_proto = Vec::new();
    field_bytes(1, &tensor_type, &mut type_proto);
    let mut value = Vec::new();
    string_field(1, name, &mut value);
    field_bytes(2, &type_proto, &mut value);
    value
}

fn node(inputs: &[&str], output: &str, name: &str, op_type: &str) -> Vec<u8> {
    let mut value = Vec::new();
    for input in inputs {
        string_field(1, input, &mut value);
    }
    string_field(2, output, &mut value);
    string_field(3, name, &mut value);
    string_field(4, op_type, &mut value);
    value
}

fn string_field(field: u32, value: &str, output: &mut Vec<u8>) {
    field_bytes(field, value.as_bytes(), output);
}

fn field_bytes(field: u32, bytes: &[u8], output: &mut Vec<u8>) {
    varint(((field as u64) << 3) | 2, output);
    varint(bytes.len() as u64, output);
    output.extend_from_slice(bytes);
}

fn field_varint(field: u32, value: u64, output: &mut Vec<u8>) {
    varint((field as u64) << 3, output);
    varint(value, output);
}

fn varint(mut value: u64, output: &mut Vec<u8>) {
    while value >= 0x80 {
        output.push(value as u8 | 0x80);
        value >>= 7;
    }
    output.push(value as u8);
}
