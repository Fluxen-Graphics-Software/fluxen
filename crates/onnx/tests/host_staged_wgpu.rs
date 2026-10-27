use motionforge_core::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, ScalarType, TextureDesc, TextureUsage,
    Timestamp,
};
use motionforge_gpu::{
    ComputePass, ExternalInferencePass, ExternalTensorBinding,
    InferencePlacement as GraphPlacement, ProviderKind as GraphProvider,
    ProviderPolicy as GraphProviderPolicy, RenderGraph, SegmentedEvent, SegmentedExecutor,
    ShaderId, TensorConversionKind, TensorConversionPass, TensorConversionPlacement,
    TensorDescriptor, TensorMemory, TensorResource, TensorShape,
};
use motionforge_onnx::{
    InferenceNode, InferencePlacement as OnnxPlacement, OnnxExternalExecutor, OnnxModel,
    RuntimeConfig, TensorBinding, TensorLayout,
};
use motionforge_wgpu::{WgpuBackend, WgpuHostTensorBridge};
use std::{fs, path::PathBuf};

fn fixture_path() -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "motionforge-host-staged-add-relu-{}.onnx",
        std::process::id()
    ));
    fs::write(&path, add_relu_model()).expect("write deterministic ONNX fixture");
    path
}

fn frame(descriptor: TextureDesc) -> FrameDesc {
    FrameDesc {
        index: 0,
        timestamp: Timestamp(0.0),
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Opaque,
        },
    }
}

fn tensor_descriptor() -> TensorDescriptor {
    TensorDescriptor {
        scalar: ScalarType::F32,
        shape: TensorShape::Static(vec![1, 1, 1, 4]),
        layout: TensorLayout::NHWC,
        strides: vec![16, 16, 16, 4],
        alignment: 4,
        memory: TensorMemory::Host,
    }
}

fn varint(mut value: u64, output: &mut Vec<u8>) {
    while value >= 0x80 {
        output.push((value as u8) | 0x80);
        value >>= 7;
    }
    output.push(value as u8);
}

fn field_varint(field: u32, value: u64, output: &mut Vec<u8>) {
    varint((field as u64) << 3, output);
    varint(value, output);
}

fn field_bytes(field: u32, bytes: &[u8], output: &mut Vec<u8>) {
    varint(((field as u64) << 3) | 2, output);
    varint(bytes.len() as u64, output);
    output.extend_from_slice(bytes);
}

fn string_field(field: u32, value: &str, output: &mut Vec<u8>) {
    field_bytes(field, value.as_bytes(), output);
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

fn initializer() -> Vec<u8> {
    let mut value = Vec::new();
    field_varint(1, 1, &mut value);
    field_varint(2, 1, &mut value);
    string_field(8, "bias", &mut value);
    value.extend_from_slice(&[0x22, 0x04, 0x00, 0x00, 0x80, 0x3f]);
    value
}

fn add_relu_model() -> Vec<u8> {
    let mut graph = Vec::new();
    field_bytes(
        1,
        &node(&["input", "bias"], "sum", "add", "Add"),
        &mut graph,
    );
    field_bytes(1, &node(&["sum"], "output", "relu", "Relu"), &mut graph);
    string_field(2, "add_relu_rgba32f", &mut graph);
    field_bytes(5, &initializer(), &mut graph);
    field_bytes(11, &value_info("input", &[1, 1, 1, 4]), &mut graph);
    field_bytes(12, &value_info("output", &[1, 1, 1, 4]), &mut graph);

    let mut opset = Vec::new();
    field_varint(2, 13, &mut opset);
    let mut model = Vec::new();
    field_varint(1, 8, &mut model);
    field_bytes(7, &graph, &mut model);
    field_bytes(8, &opset, &mut model);
    model
}

fn identity_shader(label: &str) -> (ShaderId, &'static str) {
    (
        ShaderId::new(label),
        r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
}
"#,
    )
}

#[test]
fn real_wgpu_host_staging_invokes_onnx_and_uploads_provider_bytes() {
    let model_path = fixture_path();
    let config = RuntimeConfig::from_env().unwrap();
    let model = match OnnxModel::load(&model_path, config) {
        Ok(model) => model,
        Err(error) if std::env::var_os("MOTIONFORGE_REQUIRE_ONNX").is_none() => {
            eprintln!("SKIP: ONNX Runtime prerequisite unavailable: {error}");
            let _ = fs::remove_file(model_path);
            return;
        }
        Err(error) => panic!("MOTIONFORGE_REQUIRE_ONNX=1 requires ONNX Runtime: {error}"),
    };
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_none() => {
            eprintln!("SKIP: wgpu adapter prerequisite unavailable: {error}");
            let _ = fs::remove_file(model_path);
            return;
        }
        Err(error) => panic!("MOTIONFORGE_REQUIRE_GPU=1 requires a wgpu adapter: {error}"),
    };

    let descriptor = TextureDesc::rgba32_float_2d(
        1,
        1,
        TextureUsage::SAMPLED
            | TextureUsage::STORAGE
            | TextureUsage::COPY_SRC
            | TextureUsage::COPY_DST,
    );
    let tensor = tensor_descriptor();
    let node = InferenceNode::new(TensorBinding::new("input", TensorLayout::NHWC).unwrap())
        .with_output(TensorBinding::new("output", TensorLayout::NHWC).unwrap())
        .with_placement(OnnxPlacement::HostStaging);
    let mut graph = RenderGraph::new();
    let source = graph.import_texture(descriptor).unwrap();
    graph
        .add_upload(
            source,
            [-2.0_f32, 2.0, 3.0, -4.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect(),
        )
        .unwrap();
    let prefix = graph.create_texture(descriptor).unwrap();
    let provider_texture = graph.create_texture(descriptor).unwrap();
    let output = graph.create_texture(descriptor).unwrap();
    let input_tensor = graph
        .create_tensor(TensorResource::new("input", tensor.clone()))
        .unwrap();
    let output_tensor = graph
        .create_tensor(TensorResource::new("output", tensor.clone()))
        .unwrap();
    let final_tensor = graph
        .create_tensor(TensorResource::new("final", tensor.clone()))
        .unwrap();
    let (prefix_shader, prefix_source) = identity_shader("motionforge.test.onnx-prefix");
    graph
        .register_wgsl(prefix_shader.clone(), prefix_source)
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "onnx.prefix".into(),
            shader: prefix_shader,
            reads: vec![source],
            writes: vec![prefix],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "onnx.image-to-host".into(),
            kind: TensorConversionKind::ImageToTensor,
            texture: prefix,
            tensor: input_tensor,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();
    graph
        .add_external_inference_pass(ExternalInferencePass {
            label: "onnx.add-relu".into(),
            operation: "onnx.inference".into(),
            identity: model.descriptor().operation_identity(&node),
            inputs: vec![ExternalTensorBinding {
                name: "input".into(),
                tensor: input_tensor,
                descriptor: tensor.clone(),
            }],
            outputs: vec![ExternalTensorBinding {
                name: "output".into(),
                tensor: output_tensor,
                descriptor: tensor.clone(),
            }],
            provider: GraphProviderPolicy::required(GraphProvider::Cpu),
            placement: GraphPlacement::HostStaging,
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "onnx.host-to-image".into(),
            kind: TensorConversionKind::TensorToImage,
            texture: provider_texture,
            tensor: output_tensor,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 0,
                upload_copies: 1,
            },
        })
        .unwrap();
    let (suffix_shader, suffix_source) = identity_shader("motionforge.test.onnx-suffix");
    graph
        .register_wgsl(suffix_shader.clone(), suffix_source)
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "onnx.suffix".into(),
            shader: suffix_shader,
            reads: vec![provider_texture],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "onnx.final-readback".into(),
            kind: TensorConversionKind::ImageToTensor,
            texture: output,
            tensor: final_tensor,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();
    let plan = graph.finish().unwrap();

    let mut executor =
        SegmentedExecutor::new(backend, OnnxExternalExecutor::new(model, node).unwrap());
    let mut bridge = WgpuHostTensorBridge::new();
    let (report, outputs) = executor
        .execute_host_staged_with_bridge(&frame(descriptor), &plan, &mut bridge)
        .unwrap();
    let expected = [-0.0_f32, 3.0, 4.0, 0.0]
        .into_iter()
        .map(|value| if value == 0.0 { 0.0 } else { value })
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();

    assert_eq!(report.provider_invocations(), 1);
    assert_eq!(report.gpu_submissions(), 2);
    assert_eq!(report.host_readback_bytes(), 32);
    assert_eq!(report.host_upload_bytes(), 16);
    assert_eq!(report.host_copy_count(), 3);
    assert!(report.events().contains(&SegmentedEvent::ExternalInvoked {
        label: "onnx.add-relu".into()
    }));
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].tensor(), output_tensor);
    assert_eq!(outputs[1].tensor(), final_tensor);
    assert_eq!(outputs[0].bytes(), expected.as_slice());
    assert_eq!(outputs[1].bytes(), expected.as_slice());
    let _ = fs::remove_file(model_path);
}
