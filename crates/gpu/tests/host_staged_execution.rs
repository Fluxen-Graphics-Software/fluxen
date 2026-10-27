use motionforge_core::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, ScalarType, TensorLayout, TextureDesc,
    TextureUsage, Timestamp,
};
use motionforge_gpu::{
    Backend, ComputePass, ExternalInferencePass, ExternalOperationIdentity, ExternalPassExecutor,
    ExternalResourceLease, ExternalTensorBinding, HostTensorBridge, HostTensorPayload,
    InferencePlacement as GraphInferencePlacement, PlanStep, ProviderKind, ProviderPolicy,
    RenderGraph, SegmentedEvent, SegmentedExecutor, ShaderId, TensorConversionKind,
    TensorConversionPass, TensorConversionPlacement, TensorDescriptor, TensorMemory,
    TensorResource, TensorShape, TraceBackend,
};

fn frame() -> FrameDesc {
    FrameDesc {
        index: 0,
        timestamp: Timestamp(0.0),
        image: TextureDesc::rgba32_float_2d(2, 1, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Opaque,
        },
    }
}

fn tensor_descriptor() -> TensorDescriptor {
    TensorDescriptor {
        scalar: ScalarType::F32,
        shape: TensorShape::Static(vec![1, 1, 2, 4]),
        layout: TensorLayout::NHWC,
        strides: vec![32, 32, 16, 4],
        alignment: 4,
        memory: TensorMemory::Host,
    }
}

fn graph() -> motionforge_gpu::RenderPlan {
    let mut graph = RenderGraph::new();
    let texture_desc = TextureDesc::rgba32_float_2d(
        2,
        1,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
    );
    let source = graph.import_texture(texture_desc).unwrap();
    let prefix = graph
        .create_texture(texture_desc)
        .expect("prefix texture should be declared");
    let output = graph
        .create_texture(TextureDesc::rgba32_float_2d(
            2,
            1,
            TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let final_texture = graph
        .create_texture(TextureDesc::rgba32_float_2d(
            2,
            1,
            TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
        ))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "gpu.prefix".into(),
            shader: ShaderId::new("test.prefix"),
            reads: vec![source],
            writes: vec![prefix],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();

    let descriptor = tensor_descriptor();
    let input = graph
        .create_tensor(TensorResource::new("input", descriptor.clone()))
        .unwrap();
    let output_tensor = graph
        .create_tensor(TensorResource::new("output", descriptor.clone()))
        .unwrap();
    let final_tensor = graph
        .create_tensor(TensorResource::new("final", descriptor.clone()))
        .unwrap();
    graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "prefix-to-input".into(),
            kind: TensorConversionKind::ImageToTensor,
            texture: prefix,
            tensor: input,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();
    graph
        .add_external_inference_pass(ExternalInferencePass {
            label: "external.add".into(),
            operation: "test.add".into(),
            identity: ExternalOperationIdentity {
                model_hash: [1; 32],
                signature_hash: [2; 32],
                runtime_abi: "test-1".into(),
            },
            inputs: vec![ExternalTensorBinding {
                name: "input".into(),
                tensor: input,
                descriptor: descriptor.clone(),
            }],
            outputs: vec![ExternalTensorBinding {
                name: "output".into(),
                tensor: output_tensor,
                descriptor: descriptor.clone(),
            }],
            provider: ProviderPolicy::required(ProviderKind::Cpu),
            placement: GraphInferencePlacement::HostStaging,
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "output-to-image".into(),
            kind: TensorConversionKind::TensorToImage,
            texture: output,
            tensor: output_tensor,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 0,
                upload_copies: 1,
            },
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "gpu.suffix".into(),
            shader: ShaderId::new("test.suffix"),
            reads: vec![output],
            writes: vec![final_texture],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "final-to-host".into(),
            kind: TensorConversionKind::ImageToTensor,
            texture: final_texture,
            tensor: final_tensor,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();
    graph.finish().unwrap()
}

#[derive(Default)]
struct TestBridge {
    reads: Vec<(String, Vec<u8>)>,
    writes: Vec<(String, Vec<u8>)>,
}

impl HostTensorBridge<TraceBackend> for TestBridge {
    type Error = motionforge_gpu::TraceError;

    fn read_tensor(
        &mut self,
        _backend: &mut TraceBackend,
        conversion: &motionforge_gpu::TensorConversionExecution,
    ) -> Result<HostTensorPayload, Self::Error> {
        let bytes = (0..8_u32)
            .flat_map(|value| (value as f32).to_ne_bytes())
            .collect::<Vec<_>>();
        self.reads.push((conversion.label.clone(), bytes.clone()));
        HostTensorPayload::new(conversion.tensor, conversion.tensor_desc.clone(), bytes)
            .map_err(|_error| motionforge_gpu::TraceError)
    }

    fn write_tensor(
        &mut self,
        _backend: &mut TraceBackend,
        conversion: &motionforge_gpu::TensorConversionExecution,
        payload: &HostTensorPayload,
        _encoder: &mut <TraceBackend as Backend>::Encoder,
    ) -> Result<(), Self::Error> {
        self.writes
            .push((conversion.label.clone(), payload.bytes().to_vec()));
        Ok(())
    }
}

#[derive(Default)]
struct AddOneExecutor;

impl ExternalPassExecutor for AddOneExecutor {
    type Error = motionforge_gpu::TraceError;

    fn execute(
        &mut self,
        _pass: &ExternalInferencePass,
        _lease: &ExternalResourceLease,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    fn execute_host_staged(
        &mut self,
        pass: &ExternalInferencePass,
        _lease: &ExternalResourceLease,
        inputs: &[HostTensorPayload],
    ) -> Result<Vec<HostTensorPayload>, Self::Error> {
        let input = inputs.first().expect("test provider receives one tensor");
        let output_binding = pass.outputs.first().expect("test provider has one output");
        let bytes = input
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|chunk| (f32::from_ne_bytes(*chunk) + 1.0).to_ne_bytes())
            .collect::<Vec<_>>();
        Ok(vec![
            HostTensorPayload::from_binding(output_binding, bytes)
                .map_err(|_error| motionforge_gpu::TraceError)?,
        ])
    }
}

#[test]
fn host_staged_execution_preserves_order_bytes_and_suffix_submission() {
    let plan = graph();
    assert!(
        plan.steps()
            .iter()
            .any(|step| matches!(step, PlanStep::TensorConversion { .. }))
    );

    let mut executor = SegmentedExecutor::new(TraceBackend::new(), AddOneExecutor);
    let mut bridge = TestBridge::default();
    let (report, outputs) = executor
        .execute_host_staged_with_bridge(&frame(), &plan, &mut bridge)
        .unwrap();

    assert_eq!(report.gpu_submissions(), 2);
    assert_eq!(report.external_invocations(), 1);
    assert_eq!(report.host_readback_bytes(), 64);
    assert_eq!(report.host_upload_bytes(), 32);
    assert_eq!(report.host_copy_count(), 3);
    assert!(
        report
            .events()
            .contains(&SegmentedEvent::GpuSubmitted { segment: 0 })
    );
    assert!(
        report
            .events()
            .iter()
            .any(|event| matches!(event, SegmentedEvent::TensorReadback { bytes: 32, .. }))
    );
    assert!(
        report
            .events()
            .iter()
            .any(|event| matches!(event, SegmentedEvent::TensorUpload { bytes: 32, .. }))
    );
    assert_eq!(bridge.reads.len(), 2);
    assert_eq!(bridge.writes.len(), 1);
    assert_eq!(outputs.len(), 2);
}
