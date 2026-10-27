#![cfg(feature = "wgpu")]

use motionforge::{
    Access, BufferBinding, BufferDesc, BufferRange, BufferUsage, ColorMetadata, ColorSpace,
    ComputePass, Extent, FrameDesc, GraphError, GraphOutputValue, GraphOutputs, GraphSession,
    GraphSessionOutput, MixedComputePass, OutputBinding, OutputResource, PixelFormat,
    ProcessingSessionError, RenderGraph, ShaderId, TemporalRequirements, TextureDesc, TextureUsage,
};
use std::error::Error;
use std::fmt;

#[test]
fn graph_session_preflight_accepts_bounded_host_staged_external_graphs() {
    let image = TextureDesc::rgba32_float_2d(
        1,
        1,
        TextureUsage::SAMPLED
            | TextureUsage::STORAGE
            | TextureUsage::COPY_DST
            | TextureUsage::COPY_SRC,
    );
    let tensor = motionforge::TensorDescriptor {
        scalar: motionforge::ScalarType::F32,
        shape: motionforge::TensorShape::Static(vec![1, 1, 1, 4]),
        layout: motionforge::TensorLayout::NHWC,
        strides: vec![16, 16, 16, 4],
        alignment: 4,
        memory: motionforge::TensorMemory::Host,
    };
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    let output = graph.create_texture(image).unwrap();
    let input_tensor = graph
        .import_tensor(motionforge::TensorResource::new("input", tensor.clone()))
        .unwrap();
    let output_tensor = graph
        .create_tensor(motionforge::TensorResource::new("output", tensor.clone()))
        .unwrap();
    let final_tensor = graph
        .create_tensor(motionforge::TensorResource::new("final", tensor.clone()))
        .unwrap();
    graph.add_upload(input, vec![0; 16]).unwrap();
    graph
        .add_tensor_conversion_pass(motionforge::TensorConversionPass {
            label: "image-to-tensor".into(),
            kind: motionforge::TensorConversionKind::ImageToTensor,
            texture: input,
            tensor: input_tensor,
            placement: motionforge::TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();
    graph
        .add_external_inference_pass(motionforge::ExternalInferencePass {
            label: "external".into(),
            operation: "test.identity".into(),
            identity: motionforge::ExternalOperationIdentity {
                model_hash: [1; 32],
                signature_hash: [2; 32],
                runtime_abi: "test".into(),
            },
            inputs: vec![motionforge::ExternalTensorBinding {
                name: "input".into(),
                tensor: input_tensor,
                descriptor: tensor.clone(),
            }],
            outputs: vec![motionforge::ExternalTensorBinding {
                name: "output".into(),
                tensor: output_tensor,
                descriptor: tensor.clone(),
            }],
            provider: motionforge::ProviderPolicy::required(motionforge::ProviderKind::Cpu),
            placement: motionforge::InferencePlacement::HostStaging,
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(motionforge::TensorConversionPass {
            label: "tensor-to-image".into(),
            kind: motionforge::TensorConversionKind::TensorToImage,
            texture: output,
            tensor: output_tensor,
            placement: motionforge::TensorConversionPlacement::HostStaging {
                readback_copies: 0,
                upload_copies: 1,
            },
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(motionforge::TensorConversionPass {
            label: "final-readback".into(),
            kind: motionforge::TensorConversionKind::ImageToTensor,
            texture: output,
            tensor: final_tensor,
            placement: motionforge::TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();

    let selected = GraphSession::preflight_host_staged(graph, input, output).unwrap();

    assert_eq!(selected.texture, output);
    assert_eq!(selected.descriptor, image);
}

#[derive(Debug)]
struct IdentityProviderError;

impl fmt::Display for IdentityProviderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("identity provider failed")
    }
}

impl Error for IdentityProviderError {}

struct IdentityProvider;

impl motionforge::graph::ExternalPassExecutor for IdentityProvider {
    type Error = IdentityProviderError;

    fn execute(
        &mut self,
        _pass: &motionforge::graph::ExternalInferencePass,
        _lease: &motionforge::graph::ExternalResourceLease,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    fn execute_host_staged(
        &mut self,
        pass: &motionforge::graph::ExternalInferencePass,
        _lease: &motionforge::graph::ExternalResourceLease,
        inputs: &[motionforge::graph::HostTensorPayload],
    ) -> Result<Vec<motionforge::graph::HostTensorPayload>, Self::Error> {
        let input = inputs.first().ok_or(IdentityProviderError)?;
        let output = pass.outputs.first().ok_or(IdentityProviderError)?;
        motionforge::graph::HostTensorPayload::from_binding(output, input.bytes().to_vec())
            .map(|payload| vec![payload])
            .map_err(|_| IdentityProviderError)
    }
}

#[test]
fn graph_session_executes_host_staged_external_graph_through_facade() {
    let image = TextureDesc::rgba32_float_2d(
        1,
        1,
        TextureUsage::SAMPLED
            | TextureUsage::STORAGE
            | TextureUsage::COPY_DST
            | TextureUsage::COPY_SRC,
    );
    let tensor = motionforge::TensorDescriptor {
        scalar: motionforge::ScalarType::F32,
        shape: motionforge::TensorShape::Static(vec![1, 1, 1, 4]),
        layout: motionforge::TensorLayout::NHWC,
        strides: vec![16, 16, 16, 4],
        alignment: 4,
        memory: motionforge::TensorMemory::Host,
    };
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    let output = graph.create_texture(image).unwrap();
    let input_tensor = graph
        .import_tensor(motionforge::TensorResource::new("input", tensor.clone()))
        .unwrap();
    let output_tensor = graph
        .create_tensor(motionforge::TensorResource::new("output", tensor.clone()))
        .unwrap();
    let final_tensor = graph
        .create_tensor(motionforge::TensorResource::new("final", tensor.clone()))
        .unwrap();
    graph.add_upload(input, vec![0; 16]).unwrap();
    graph
        .add_tensor_conversion_pass(motionforge::TensorConversionPass {
            label: "image-to-tensor".into(),
            kind: motionforge::TensorConversionKind::ImageToTensor,
            texture: input,
            tensor: input_tensor,
            placement: motionforge::TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();
    graph
        .add_external_inference_pass(motionforge::ExternalInferencePass {
            label: "identity".into(),
            operation: "test.identity".into(),
            identity: motionforge::ExternalOperationIdentity {
                model_hash: [3; 32],
                signature_hash: [4; 32],
                runtime_abi: "test".into(),
            },
            inputs: vec![motionforge::ExternalTensorBinding {
                name: "input".into(),
                tensor: input_tensor,
                descriptor: tensor.clone(),
            }],
            outputs: vec![motionforge::ExternalTensorBinding {
                name: "output".into(),
                tensor: output_tensor,
                descriptor: tensor.clone(),
            }],
            provider: motionforge::ProviderPolicy::required(motionforge::ProviderKind::Cpu),
            placement: motionforge::InferencePlacement::HostStaging,
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(motionforge::TensorConversionPass {
            label: "tensor-to-image".into(),
            kind: motionforge::TensorConversionKind::TensorToImage,
            texture: output,
            tensor: output_tensor,
            placement: motionforge::TensorConversionPlacement::HostStaging {
                readback_copies: 0,
                upload_copies: 1,
            },
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(motionforge::TensorConversionPass {
            label: "final-readback".into(),
            kind: motionforge::TensorConversionKind::ImageToTensor,
            texture: output,
            tensor: final_tensor,
            placement: motionforge::TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();

    let mut session = match GraphSession::new_host_staged(graph, input, output, 1) {
        Ok(session) => session,
        Err(error) if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_none() => {
            eprintln!("SKIP: GraphSession host-staged GPU prerequisite unavailable: {error}");
            return;
        }
        Err(error) => {
            panic!("MOTIONFORGE_REQUIRE_GPU=1 requires host-staged GraphSession: {error}")
        }
    };
    let descriptor = frame(0, image);
    let input_pixels = [1.0_f32, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    let (processed, report) = session
        .process_host_staged(descriptor, input_pixels.clone(), &mut IdentityProvider)
        .unwrap();

    assert_eq!(processed.pixels, input_pixels);
    assert_eq!(processed.descriptor.index, 0);
    assert_eq!(processed.descriptor.timestamp, motionforge::Timestamp(0.0));
    assert_eq!(report.external_invocations(), 1);
    assert_eq!(report.gpu_submissions(), 2);
    assert_eq!(report.host_copy_count(), 3);
}

fn descriptor() -> TextureDesc {
    TextureDesc {
        dimension: motionforge::ResourceDimension::D2,
        extent: Extent {
            width: 1,
            height: 1,
            depth: 1,
        },
        format: PixelFormat::Rgba8,
        usage: TextureUsage::COPY_DST
            | TextureUsage::COPY_SRC
            | TextureUsage::SAMPLED
            | TextureUsage::STORAGE,
        mip_levels: 1,
        array_layers: 1,
    }
}

fn frame(index: u64, image: TextureDesc) -> FrameDesc {
    FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: motionforge::AlphaMode::Opaque,
        },
        timestamp: motionforge::Timestamp(index as f64),
        index,
    }
}

fn tensor_descriptor() -> motionforge::TensorDescriptor {
    motionforge::TensorDescriptor {
        scalar: motionforge::ScalarType::F32,
        shape: motionforge::TensorShape::Static(vec![1, 1, 4]),
        layout: motionforge::TensorLayout::HWC,
        strides: vec![16, 16, 4],
        alignment: 4,
        memory: motionforge::TensorMemory::Host,
    }
}

#[test]
fn graph_session_rejects_zero_capacity_before_backend_creation() {
    let mut graph = RenderGraph::new();
    let descriptor = descriptor();
    let input = graph.import_texture(descriptor).unwrap();
    let output = graph.create_texture(descriptor).unwrap();
    let error = match GraphSession::new(graph, input, output, 0) {
        Ok(_) => panic!("zero capacity must be rejected before GPU setup"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        ProcessingSessionError::QueueFull { capacity: 0 }
    ));
}

#[test]
fn graph_session_rejects_missing_input_upload_before_backend_creation() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let output = graph.create_texture(descriptor()).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "copy".into(),
            shader: ShaderId::new("test.copy"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let error = match GraphSession::new(graph, input, output, 1) {
        Ok(_) => panic!("missing upload must be rejected before backend setup"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        ProcessingSessionError::Graph(GraphError::MissingUpload { texture }) if texture == input
    ));
}

#[test]
fn graph_session_rejects_output_that_is_not_produced_before_backend_creation() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let output = graph.create_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();

    let error = match GraphSession::new(graph, input, output, 1) {
        Ok(_) => panic!("unproduced output must be rejected before backend setup"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        ProcessingSessionError::Graph(GraphError::OutputNotProduced { texture }) if texture == output
    ));
}

#[test]
fn graph_session_validates_descriptor_and_payload_without_backend() {
    let expected = descriptor();
    let actual = TextureDesc::rgba8_2d(2, 1, TextureUsage::COPY_DST);
    let error = GraphSession::validate_frame(&frame(0, actual), 8, expected).unwrap_err();

    assert!(matches!(
        error,
        ProcessingSessionError::InputDescriptorMismatch { expected: actual_expected, actual: actual_descriptor }
            if actual_expected == expected && actual_descriptor == actual
    ));
}

#[test]
fn graph_session_preflight_reports_the_selected_output_descriptor() {
    let input_desc = descriptor();
    let output_desc = TextureDesc::rgba8_2d(
        2,
        1,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(input_desc).unwrap();
    let output = graph.create_texture(output_desc).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "copy".into(),
            shader: ShaderId::new("test.copy"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let selected = GraphSession::preflight(graph, input, output).unwrap();

    assert_eq!(
        selected,
        GraphSessionOutput {
            texture: output,
            descriptor: output_desc,
        }
    );
}

#[test]
fn graph_session_preflight_accepts_hdr_float_texture_formats() {
    for format in [PixelFormat::Rgba16Float, PixelFormat::Rgba32Float] {
        let descriptor = TextureDesc {
            dimension: motionforge::ResourceDimension::D2,
            extent: Extent {
                width: 1,
                height: 1,
                depth: 1,
            },
            format,
            usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED | TextureUsage::STORAGE,
            mip_levels: 1,
            array_layers: 1,
        };
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor).unwrap();
        let output = graph.create_texture(descriptor).unwrap();
        graph
            .add_upload(input, vec![0; format.bytes_per_texel()])
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "copy.hdr".into(),
                shader: ShaderId::new("test.copy"),
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters: vec![],
            })
            .unwrap();

        let selected = GraphSession::preflight(graph, input, output).unwrap();
        assert_eq!(selected.descriptor.format, format);
    }
}

#[test]
fn graph_session_rejects_buffer_requirements_during_preflight() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let buffer = graph
        .create_buffer(BufferDesc::new(
            4,
            BufferUsage::COPY_DST | BufferUsage::STORAGE,
        ))
        .unwrap();
    graph.add_buffer_upload(buffer, vec![0; 4]).unwrap();

    let error = GraphSession::preflight(graph, input, input).unwrap_err();

    assert!(matches!(
        error,
        ProcessingSessionError::UnsupportedCapability {
            capability: motionforge::SessionCapability::Buffers
        }
    ));
}

#[test]
fn graph_session_preflight_validates_a_typed_buffer_output_range() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let output = graph
        .create_buffer(BufferDesc::new(
            16,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "buffer output".into(),
            shader: ShaderId::new("test.buffer-output"),
            reads: vec![input],
            writes: vec![],
            buffer_bindings: vec![BufferBinding::storage(1, output, Access::Write)],
            buffer_reads: vec![],
            buffer_writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let selected =
        GraphSession::preflight_buffer_output(graph, input, output, BufferRange::new(4, 8))
            .unwrap();

    assert_eq!(selected, BufferRange::new(4, 8));
}

#[test]
fn graph_session_rejects_unreadable_or_misaligned_buffer_output() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let output = graph
        .create_buffer(BufferDesc::new(16, BufferUsage::STORAGE))
        .unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "buffer output".into(),
            shader: ShaderId::new("test.buffer-output"),
            reads: vec![input],
            writes: vec![],
            buffer_bindings: vec![BufferBinding::storage(1, output, Access::Write)],
            buffer_reads: vec![],
            buffer_writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let error = GraphSession::preflight_buffer_output(graph, input, output, BufferRange::new(1, 4))
        .unwrap_err();

    assert!(matches!(
        error,
        ProcessingSessionError::UnsupportedCapability {
            capability: motionforge::SessionCapability::BufferReadback
        }
    ));
}

#[test]
fn graph_session_processes_buffer_outputs_in_submission_order() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let output = graph
        .create_buffer(BufferDesc::new(
            4,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let shader = ShaderId::new("test.buffer-output");
    graph
        .register_wgsl(
            shader.clone(),
            r#"
                @group(0) @binding(0) var input_texture: texture_2d<f32>;
                @group(0) @binding(1) var<storage, read_write> output_values: array<u32>;

                @compute @workgroup_size(1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
                    output_values[0] = u32(round(pixel.r * 255.0));
                }
            "#,
        )
        .unwrap();
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "buffer output".into(),
            shader,
            reads: vec![input],
            writes: vec![],
            buffer_bindings: vec![BufferBinding::storage(1, output, Access::Write)],
            buffer_reads: vec![],
            buffer_writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let mut session =
        match GraphSession::new_buffer_output(graph, input, output, BufferRange::new(0, 4), 2) {
            Ok(session) => session,
            Err(ProcessingSessionError::Backend(_)) => {
                eprintln!("SKIP graph session buffer output: no wgpu adapter available");
                return;
            }
            Err(error) => panic!("buffer session setup failed unexpectedly: {error}"),
        };

    session
        .submit_buffer(frame(1, descriptor()), vec![42, 0, 0, 255])
        .unwrap();
    session
        .submit_buffer(frame(2, descriptor()), vec![7, 0, 0, 255])
        .unwrap();

    let first = loop {
        if let Some((descriptor, readback)) = session.poll_buffer_completed().unwrap() {
            break (descriptor, readback.into_u32s().unwrap());
        }
        std::thread::yield_now();
    };
    let second = loop {
        if let Some((descriptor, readback)) = session.poll_buffer_completed().unwrap() {
            break (descriptor, readback.into_u32s().unwrap());
        }
        std::thread::yield_now();
    };

    assert_eq!(first.0.index, 1);
    assert_eq!(first.1, vec![42]);
    assert_eq!(second.0.index, 2);
    assert_eq!(second.1, vec![7]);
}

#[test]
fn graph_session_reads_texture_and_buffer_outputs_in_one_ordered_batch() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let texture_output = graph.create_texture(descriptor()).unwrap();
    let buffer_output = graph
        .create_buffer(BufferDesc::new(
            4,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();

    let texture_shader = ShaderId::new("test.multi-output.texture");
    graph
        .register_wgsl(
            texture_shader.clone(),
            r#"
                @group(0) @binding(0) var input_texture: texture_2d<f32>;
                @group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
                @group(0) @binding(2) var<uniform> parameters: vec4<u32>;

                @compute @workgroup_size(1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
                }
            "#,
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "texture output".into(),
            shader: texture_shader,
            reads: vec![input],
            writes: vec![texture_output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let buffer_shader = ShaderId::new("test.multi-output.buffer");
    graph
        .register_wgsl(
            buffer_shader.clone(),
            r#"
                @group(0) @binding(0) var input_texture: texture_2d<f32>;
                @group(0) @binding(1) var<storage, read_write> output_values: array<u32>;

                @compute @workgroup_size(1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
                    output_values[0] = u32(round(pixel.r * 255.0));
                }
            "#,
        )
        .unwrap();
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "buffer output".into(),
            shader: buffer_shader,
            reads: vec![input],
            writes: vec![],
            buffer_bindings: vec![BufferBinding::storage(1, buffer_output, Access::Write)],
            buffer_reads: vec![],
            buffer_writes: vec![buffer_output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("image", OutputResource::Texture(texture_output)),
        OutputBinding::new("stats", OutputResource::Buffer(buffer_output)),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(ProcessingSessionError::Backend(_)) => {
            eprintln!("SKIP graph session multi-output: no wgpu adapter available");
            return;
        }
        Err(error) => panic!("multi-output session setup failed unexpectedly: {error}"),
    };

    session
        .submit_outputs(frame(7, descriptor()), vec![42, 0, 0, 255])
        .unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };

    assert_eq!(batch.descriptor.index, 7);
    assert_eq!(
        batch
            .outputs
            .iter()
            .map(|output| output.name.as_str())
            .collect::<Vec<_>>(),
        vec!["image", "stats"]
    );
    assert!(matches!(
        &batch.outputs[0].value,
        GraphOutputValue::Texture { pixels, .. } if pixels == &vec![42, 0, 0, 255]
    ));
    assert!(matches!(
        &batch.outputs[1].value,
        GraphOutputValue::Buffer(readback) if readback.as_bytes() == [42, 0, 0, 0]
    ));
    assert_eq!(
        batch.report.submissions,
        motionforge::ReportValue::Available(1)
    );
}

#[test]
fn graph_session_rejects_temporal_history_during_preflight() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let history = graph
        .import_history_texture(TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED))
        .unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "history.read".into(),
            shader: ShaderId::new("test.history"),
            reads: vec![history],
            writes: vec![input],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let error = GraphSession::preflight(graph, input, input).unwrap_err();

    assert!(matches!(
        error,
        ProcessingSessionError::UnsupportedCapability {
            capability: motionforge::SessionCapability::TemporalHistory
        }
    ));
}

fn temporal_graph() -> (RenderGraph, motionforge::TextureId, motionforge::TextureId) {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let history = graph.import_history_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let output = graph.create_texture(descriptor()).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "temporal.copy".into(),
            shader: ShaderId::new("test.temporal.copy"),
            reads: vec![input, history],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    (graph, input, output)
}

#[test]
fn graph_session_temporal_preflight_accepts_the_bounded_contract() {
    let (graph, input, output) = temporal_graph();

    let selected = GraphSession::preflight_temporal(
        graph,
        input,
        output,
        1,
        TemporalRequirements::new(1, 0, 0, motionforge::DiscontinuityPolicy::ResetHistory),
    )
    .unwrap();

    assert_eq!(selected.texture, output);
}

#[test]
fn graph_session_temporal_preflight_rejects_unsafe_requirements() {
    let (graph, input, output) = temporal_graph();
    let error = GraphSession::preflight_temporal(
        graph,
        input,
        output,
        2,
        TemporalRequirements::new(2, 0, 0, motionforge::DiscontinuityPolicy::ResetHistory),
    )
    .unwrap_err();

    assert!(matches!(
        error,
        ProcessingSessionError::TemporalConfiguration {
            reason: motionforge::TemporalConfigurationError::CapacityMustBeOne
        }
    ));
}

#[test]
fn graph_session_temporal_runtime_seeds_blends_and_resets_history() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let history = graph.import_history_texture(descriptor()).unwrap();
    let output = graph.create_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let shader = ShaderId::new("test.temporal.blend");
    graph
        .register_wgsl(
            shader.clone(),
            r#"
@group(0) @binding(0) var input_image: texture_2d<f32>;
@group(0) @binding(1) var output_image: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: vec4<f32>;
@group(0) @binding(3) var history_image: texture_2d<f32>;
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let current = textureLoad(input_image, vec2<i32>(id.xy), 0);
    let previous = textureLoad(history_image, vec2<i32>(id.xy), 0);
    textureStore(output_image, vec2<i32>(id.xy), (current + previous) * 0.5);
}
"#,
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "temporal.blend".into(),
            shader,
            reads: vec![input, history],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();

    let requirements =
        TemporalRequirements::new(1, 0, 0, motionforge::DiscontinuityPolicy::ResetHistory);
    let mut session =
        match GraphSession::new_temporal(graph, input, output, 1, Some(1.0), 0.001, requirements) {
            Ok(session) => session,
            Err(error) => {
                eprintln!("skipping temporal graph runtime validation: {error}");
                return;
            }
        };
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];
    let first = session
        .process(frame(0, descriptor()), red.to_vec())
        .unwrap();
    assert_eq!(first.pixels, red);
    assert_eq!(
        first.temporal,
        Some(motionforge::TemporalFrameReport {
            action: motionforge::TemporalFrameAction::Start,
            generation: 0,
        })
    );

    let second = session
        .process(frame(1, descriptor()), blue.to_vec())
        .unwrap();
    assert_eq!(second.pixels, [128, 0, 128, 255]);
    assert_eq!(
        second.temporal.map(|report| report.action),
        Some(motionforge::TemporalFrameAction::Continue)
    );

    let reset = session
        .process(frame(3, descriptor()), blue.to_vec())
        .unwrap();
    assert_eq!(reset.pixels, blue);
    assert_eq!(
        reset.temporal,
        Some(motionforge::TemporalFrameReport {
            action: motionforge::TemporalFrameAction::ResetHistory,
            generation: 1,
        })
    );
}

#[test]
fn graph_session_reports_each_unsupported_execution_boundary() {
    let cases = [
        ("tensor", motionforge::SessionCapability::Tensors),
        (
            "conversion",
            motionforge::SessionCapability::TensorConversions,
        ),
        (
            "external",
            motionforge::SessionCapability::ExternalExecution,
        ),
    ];

    for (label, expected) in cases {
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor()).unwrap();
        graph.add_upload(input, vec![0; 4]).unwrap();
        let tensor_descriptor = tensor_descriptor();
        let tensor = graph
            .import_tensor(motionforge::TensorResource::new(
                "tensor",
                tensor_descriptor.clone(),
            ))
            .unwrap();

        match label {
            "tensor" => {}
            "conversion" => graph
                .add_tensor_conversion_pass(motionforge::TensorConversionPass {
                    label: "image-to-tensor".into(),
                    kind: motionforge::TensorConversionKind::ImageToTensor,
                    texture: input,
                    tensor,
                    placement: motionforge::TensorConversionPlacement::HostStaging {
                        readback_copies: 1,
                        upload_copies: 0,
                    },
                })
                .unwrap(),
            "external" => {
                let output_tensor = graph
                    .import_tensor(motionforge::TensorResource::new(
                        "output",
                        tensor_descriptor.clone(),
                    ))
                    .unwrap();
                graph
                    .add_external_inference_pass(motionforge::ExternalInferencePass {
                        label: "external".into(),
                        operation: "test".into(),
                        identity: motionforge::ExternalOperationIdentity {
                            model_hash: [1; 32],
                            signature_hash: [2; 32],
                            runtime_abi: "test".into(),
                        },
                        inputs: vec![motionforge::ExternalTensorBinding {
                            name: "input".into(),
                            tensor,
                            descriptor: tensor_descriptor.clone(),
                        }],
                        outputs: vec![motionforge::ExternalTensorBinding {
                            name: "output".into(),
                            tensor: output_tensor,
                            descriptor: tensor_descriptor,
                        }],
                        provider: motionforge::ProviderPolicy::Auto,
                        placement: motionforge::InferencePlacement::HostStaging,
                    })
                    .unwrap();
            }
            _ => unreachable!(),
        }

        let error = GraphSession::preflight(graph, input, input).unwrap_err();
        assert!(
            matches!(
                error,
                ProcessingSessionError::UnsupportedCapability { capability } if capability == expected
            ),
            "{label} capability was not reported: {error}"
        );
    }
}

#[test]
fn graph_session_rejects_tensor_to_image_conversion_during_preflight() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let tensor_descriptor = tensor_descriptor();
    let tensor = graph
        .import_tensor(motionforge::TensorResource::new(
            "tensor",
            tensor_descriptor,
        ))
        .unwrap();
    let output = graph
        .attach(motionforge::TensorToImageNode::new(tensor, descriptor()))
        .unwrap();

    let error = GraphSession::preflight(graph, input, output).unwrap_err();
    assert!(matches!(
        error,
        ProcessingSessionError::UnsupportedCapability {
            capability: motionforge::SessionCapability::TensorConversions
        }
    ));
}

#[test]
fn graph_rejects_multi_output_pass_with_typed_arity_error() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    let first = graph.create_texture(descriptor()).unwrap();
    let second = graph.create_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    let error = graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "multi-output".into(),
            shader: ShaderId::new("test.multi-output"),
            reads: vec![input],
            writes: vec![first, second],
            buffer_bindings: vec![],
            buffer_reads: vec![],
            buffer_writes: vec![],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .expect_err("the current single-output texture ABI must reject this plan");
    assert!(matches!(
        error,
        GraphError::MixedTextureArity { label } if label == "multi-output"
    ));
}

#[test]
fn graph_session_publishes_selected_output_descriptor_and_readback_bytes() {
    let input_desc = descriptor();
    let output_desc = TextureDesc {
        usage: TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
        ..input_desc
    };
    let shader = r#"
        @group(0) @binding(0) var input_texture: texture_2d<f32>;
        @group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;

        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
        }
    "#;
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(input_desc).unwrap();
    let output = graph.create_texture(output_desc).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    graph
        .register_wgsl(ShaderId::new("test.selected-output"), shader)
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "selected-output".into(),
            shader: ShaderId::new("test.selected-output"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let mut session = match GraphSession::new(graph, input, output, 1) {
        Ok(session) => session,
        Err(ProcessingSessionError::Backend(_)) => {
            eprintln!("SKIP graph session output publication: no wgpu adapter available");
            return;
        }
        Err(error) => panic!("session setup failed unexpectedly: {error}"),
    };
    let input_frame = frame(7, input_desc);
    let pixels = vec![17, 29, 43, 255];
    let result = session.process(input_frame, pixels.clone()).unwrap();

    assert_eq!(result.descriptor.image, output_desc);
    assert_eq!(result.pixels, pixels);
}

#[test]
fn graph_session_unified_output_readback_preserves_output_descriptor_usage() {
    let input_desc = descriptor();
    let output_desc = TextureDesc {
        usage: TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
        ..input_desc
    };
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(input_desc).unwrap();
    let output = graph.create_texture(output_desc).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();
    graph
        .register_wgsl(
            ShaderId::new("test.unified-output-descriptor"),
            r#"
                @group(0) @binding(0) var input_texture: texture_2d<f32>;
                @group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;

                @compute @workgroup_size(1)
                fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                    textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
                }
            "#,
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "unified output descriptor".into(),
            shader: ShaderId::new("test.unified-output-descriptor"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "output",
        OutputResource::Texture(output),
    )])
    .unwrap();

    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(ProcessingSessionError::Backend(_)) => {
            eprintln!("SKIP graph session unified descriptor: no wgpu adapter available");
            return;
        }
        Err(error) => panic!("unified output session setup failed unexpectedly: {error}"),
    };
    assert_eq!(session.output_descriptor(), output_desc);

    session
        .submit_outputs(frame(11, input_desc), vec![17, 29, 43, 255])
        .unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };

    assert!(matches!(
        &batch.outputs[0].value,
        GraphOutputValue::Texture { descriptor, .. } if *descriptor == output_desc
    ));
}

#[test]
fn graph_session_preserves_submit_poll_order() {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor()).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();

    let mut session = match GraphSession::new(graph, input, input, 2) {
        Ok(session) => session,
        Err(ProcessingSessionError::Backend(_)) => {
            eprintln!("SKIP graph session ordering: no wgpu adapter available");
            return;
        }
        Err(error) => panic!("session setup failed unexpectedly: {error}"),
    };
    let image = descriptor();
    session.submit(frame(1, image), vec![1, 2, 3, 4]).unwrap();
    session.submit(frame(2, image), vec![5, 6, 7, 8]).unwrap();

    let first = loop {
        if let Some(frame) = session.poll_completed().unwrap() {
            break frame;
        }
        std::thread::yield_now();
    };
    let second = loop {
        if let Some(frame) = session.poll_completed().unwrap() {
            break frame;
        }
        std::thread::yield_now();
    };

    assert_eq!(first.descriptor.index, 1);
    assert_eq!(second.descriptor.index, 2);
    assert_eq!(first.pixels, vec![1, 2, 3, 4]);
    assert_eq!(second.pixels, vec![5, 6, 7, 8]);
}

#[test]
fn graph_session_stream_forwards_results_incrementally_in_order() {
    let mut graph = RenderGraph::new();
    let stream_descriptor =
        TextureDesc::rgba8_2d(1, 1, TextureUsage::COPY_DST | TextureUsage::SAMPLED);
    let input = graph.import_texture(stream_descriptor).unwrap();
    graph.add_upload(input, vec![0; 4]).unwrap();

    let mut session = match GraphSession::new(graph, input, input, 2) {
        Ok(session) => session,
        Err(ProcessingSessionError::Backend(_)) => {
            eprintln!("SKIP graph session stream: no wgpu adapter available");
            return;
        }
        Err(error) => panic!("session setup failed unexpectedly: {error}"),
    };
    let frames = (1..=3).map(|index| {
        motionforge::Frame::new(
            motionforge::ImageBuffer::rgba8(
                1,
                1,
                vec![index as u8; 4],
                frame(index, stream_descriptor).color,
            )
            .unwrap(),
            index,
            motionforge::Timestamp(index as f64),
        )
        .unwrap()
    });
    let mut indices = Vec::new();
    session
        .process_stream(frames, |frame| {
            indices.push(frame.index);
            Ok(())
        })
        .unwrap();

    assert_eq!(indices, vec![1, 2, 3]);
}
