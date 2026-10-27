use super::*;

fn texture(usage: TextureUsage) -> TextureDesc {
    TextureDesc::rgba8_2d(8, 8, usage)
}

#[test]
fn freezes_a_valid_compute_plan() {
    let mut graph = RenderGraph::new();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "fill".into(),
            shader: ShaderId::new("fill"),
            reads: vec![],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 1);
    assert_eq!(plan.passes().len(), 1);
}

#[test]
fn storage_buffer_plan_preserves_descriptor_and_binding_metadata() {
    let mut graph = RenderGraph::new();
    let input = graph.import_buffer(BufferDesc::storage(256)).unwrap();
    let output = graph.create_buffer(BufferDesc::storage(256)).unwrap();

    graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "buffer transform".into(),
            shader: ShaderId::new("test.buffer_transform"),
            reads: vec![input],
            writes: vec![output],
            bindings: vec![
                BufferBinding::storage(0, input, Access::Read),
                BufferBinding::storage(1, output, Access::Write),
            ],
            workgroups: [3, 1, 1],
            parameters: vec![7, 9],
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    assert_eq!(plan.buffers().len(), 2);
    assert_eq!(plan.buffers()[0].desc.size, 256);
    assert_eq!(plan.buffer_passes().len(), 1);
    assert_eq!(plan.buffer_passes()[0].bindings[1].slot, 1);
    assert_eq!(plan.buffer_passes()[0].parameters, vec![7, 9]);
}

#[test]
fn plan_cache_key_includes_buffer_descriptors_and_binding_shape() {
    let mut first = RenderGraph::new();
    let input = first.import_buffer(BufferDesc::storage(64)).unwrap();
    let output = first.create_buffer(BufferDesc::storage(64)).unwrap();
    first
        .add_buffer_compute_pass(BufferComputePass {
            label: "buffer".into(),
            shader: ShaderId::new("test.buffer"),
            reads: vec![input],
            writes: vec![output],
            bindings: vec![
                BufferBinding::storage(0, input, Access::Read),
                BufferBinding::storage(1, output, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let first = first.finish().unwrap();

    let mut second = RenderGraph::new();
    let input = second.import_buffer(BufferDesc::storage(128)).unwrap();
    let output = second.create_buffer(BufferDesc::storage(64)).unwrap();
    second
        .add_buffer_compute_pass(BufferComputePass {
            label: "buffer".into(),
            shader: ShaderId::new("test.buffer"),
            reads: vec![input],
            writes: vec![output],
            bindings: vec![
                BufferBinding::storage(0, input, Access::Read),
                BufferBinding::storage(1, output, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let second = second.finish().unwrap();

    let capabilities = TraceBackend::new().capabilities();
    assert_ne!(
        first.cache_key(capabilities),
        second.cache_key(capabilities)
    );
}

#[test]
fn storage_buffer_pass_rejects_missing_usage_and_duplicate_slots() {
    let mut graph = RenderGraph::new();
    let buffer = graph
        .create_buffer(BufferDesc::new(64, BufferUsage::COPY_SRC))
        .unwrap();
    let result = graph.add_buffer_compute_pass(BufferComputePass {
        label: "invalid usage".into(),
        shader: ShaderId::new("test.invalid"),
        reads: vec![buffer],
        writes: vec![],
        bindings: vec![BufferBinding::storage(0, buffer, Access::Read)],
        workgroups: [1, 1, 1],
        parameters: Vec::new(),
    });
    assert_eq!(
        result,
        Err(GraphError::MissingBufferUsage {
            buffer,
            required: BufferUsage::STORAGE,
        })
    );

    let mut graph = RenderGraph::new();
    let first = graph.create_buffer(BufferDesc::storage(64)).unwrap();
    let second = graph.create_buffer(BufferDesc::storage(64)).unwrap();
    assert_eq!(
        graph.add_buffer_compute_pass(BufferComputePass {
            label: "duplicate slot".into(),
            shader: ShaderId::new("test.duplicate"),
            reads: vec![first, second],
            writes: vec![],
            bindings: vec![
                BufferBinding::storage(0, first, Access::Read),
                BufferBinding::storage(0, second, Access::Read),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        }),
        Err(GraphError::DuplicateBindingSlot {
            label: "duplicate slot".into(),
            slot: 0,
        })
    );
}

#[test]
fn buffer_upload_and_compute_dependencies_are_validated() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_buffer(BufferDesc::new(
            16,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .unwrap();
    let output = graph.create_buffer(BufferDesc::storage(16)).unwrap();
    graph.add_buffer_upload(input, vec![1; 16]).unwrap();
    graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "copy".into(),
            shader: ShaderId::new("test.copy"),
            reads: vec![input],
            writes: vec![output],
            bindings: vec![
                BufferBinding::storage(0, input, Access::Read),
                BufferBinding::storage(1, output, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    assert!(matches!(plan.passes()[0], Pass::BufferUpload { .. }));
    assert!(matches!(plan.passes()[1], Pass::BufferCompute(_)));
}

#[test]
fn optimizer_removes_passes_unrelated_to_selected_output() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let intermediate = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let dead = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "first".into(),
            shader: ShaderId::new("first"),
            reads: vec![input],
            writes: vec![intermediate],
            workgroups: [1, 1, 1],
            parameters: vec![1],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "dead".into(),
            shader: ShaderId::new("dead"),
            reads: vec![],
            writes: vec![dead],
            workgroups: [1, 1, 1],
            parameters: vec![2],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "second".into(),
            shader: ShaderId::new("second"),
            reads: vec![intermediate],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![3],
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    let (optimized, report) = plan.optimize_for(output).unwrap();
    assert_eq!(
        report,
        OptimizationReport {
            original_passes: 3,
            retained_passes: 2,
        }
    );
    assert_eq!(optimized.passes().len(), 2);
    match &optimized.passes()[0] {
        Pass::Compute(pass) => assert_eq!(pass.label, "first"),
        Pass::Upload { .. }
        | Pass::BufferUpload { .. }
        | Pass::MixedCompute(_)
        | Pass::BufferCompute(_)
        | Pass::ExternalInference(_) => {
            panic!("expected compute pass")
        }
    }
    match &optimized.passes()[1] {
        Pass::Compute(pass) => assert_eq!(pass.label, "second"),
        Pass::Upload { .. }
        | Pass::BufferUpload { .. }
        | Pass::MixedCompute(_)
        | Pass::BufferCompute(_)
        | Pass::ExternalInference(_) => {
            panic!("expected compute pass")
        }
    }
}

#[test]
fn plan_cache_key_changes_with_parameters_and_capabilities() {
    let mut graph = RenderGraph::new();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "fill".into(),
            shader: ShaderId::new("fill"),
            reads: vec![],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![1],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let capabilities = TraceBackend::new().capabilities();
    let changed_capabilities = BackendCapabilities {
        max_additional_sampled_resources: capabilities.max_additional_sampled_resources - 1,
        ..capabilities
    };
    assert_ne!(
        plan.cache_key(capabilities),
        plan.cache_key(changed_capabilities)
    );
}

#[test]
fn optimizer_reports_only_known_pointwise_fusion_candidates() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    let middle = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "levels".into(),
            shader: ShaderId::new("motionforge.levels"),
            reads: vec![input],
            writes: vec![middle],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "exposure".into(),
            shader: ShaderId::new("motionforge.exposure"),
            reads: vec![middle],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(
        plan.pointwise_fusion_candidates(),
        vec![FusionCandidate {
            first: PassId(0),
            second: PassId(1)
        }]
    );
}

#[test]
fn optimizer_replaces_exposure_gamma_with_executable_shader() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let middle = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "exposure".into(),
            shader: ShaderId::new("motionforge.exposure"),
            reads: vec![input],
            writes: vec![middle],
            workgroups: [1, 1, 1],
            parameters: vec![1; 16],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "gamma".into(),
            shader: ShaderId::new("motionforge.gamma"),
            reads: vec![middle],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![2; 16],
        })
        .unwrap();
    let mut plan = graph.finish().unwrap();
    let report = plan.fuse_pointwise();
    assert_eq!(report.fused_passes, 1);
    assert_eq!(plan.passes().len(), 1);
    let Pass::Compute(pass) = &plan.passes()[0] else {
        panic!("fusion must retain a compute pass")
    };
    assert_eq!(pass.shader.as_str(), "motionforge.fused.exposure-gamma");
    assert_eq!(pass.parameters, [vec![1; 16], vec![2; 16]].concat());
    assert!(plan.shader_source(&pass.shader).is_some_and(|source| {
        source.contains("params.exposure") && source.contains("params.gamma")
    }));
}

#[test]
fn tile_lowering_preserves_halo_and_roi_selection() {
    let mut graph = RenderGraph::new();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let plan = graph.finish().unwrap();
    let grid = TileGrid::new(
        Extent::new_2d(8, 8),
        motionforge_core::TileShape::new(4, 4, 1).unwrap(),
    )
    .unwrap();
    let lowered = plan
        .lower_tiles(output, grid, Roi::new(4, 4, 1, 1).unwrap())
        .unwrap();
    assert_eq!(lowered.windows().len(), 1);
    assert_eq!(lowered.windows()[0].core.x, 4);
    assert_eq!(lowered.windows()[0].source.x, 3);
}

#[test]
fn plan_cache_key_ignores_upload_payload_but_keeps_upload_shape() {
    let mut first = RenderGraph::new();
    let output = first
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    first.add_upload(output, vec![1; 256]).unwrap();
    let first = first.finish().unwrap();

    let mut second = RenderGraph::new();
    let output = second
        .import_texture(texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST))
        .unwrap();
    second.add_upload(output, vec![9; 256]).unwrap();
    let second = second.finish().unwrap();

    let capabilities = TraceBackend::new().capabilities();
    assert_eq!(
        first.cache_key(capabilities),
        second.cache_key(capabilities)
    );

    let mut different_length = RenderGraph::new();
    let mut smaller_texture = texture(TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    smaller_texture.extent = Extent::new_2d(4, 8);
    let output = different_length.import_texture(smaller_texture).unwrap();
    different_length.add_upload(output, vec![1; 128]).unwrap();
    let different_length = different_length.finish().unwrap();
    assert_ne!(
        first.cache_key(capabilities),
        different_length.cache_key(capabilities)
    );
}

#[test]
fn optimizer_rejects_unproduced_transient_output() {
    let mut graph = RenderGraph::new();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(
        plan.optimize_for(output),
        Err(GraphError::OutputNotProduced { texture: output })
    );
}

#[test]
fn propagates_semantic_image_metadata_through_render_plans() {
    let mut graph = RenderGraph::new();
    let image = ImageDesc::rgba8_color(8, 8).unwrap();
    let texture = graph.import_image(image.clone()).unwrap();

    assert_eq!(graph.image_desc(texture), Some(&image));
    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures()[0].image, Some(image));
    assert!(plan.textures()[0].external);
}

#[test]
fn history_resources_are_read_only_graph_inputs() {
    let mut graph = RenderGraph::new();
    let history = graph
        .import_history_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "history copy".into(),
            shader: ShaderId::new("history.copy"),
            reads: vec![history],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![1],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.history_textures(), &[history]);
    assert!(plan.is_history_texture(history));
}

#[test]
fn history_resources_reject_graph_writes() {
    let mut graph = RenderGraph::new();
    let history = graph
        .import_history_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    assert_eq!(
        graph.add_compute_pass(ComputePass {
            label: "invalid history write".into(),
            shader: ShaderId::new("history.write"),
            reads: vec![],
            writes: vec![history],
            workgroups: [1, 1, 1],
            parameters: vec![1],
        }),
        Err(GraphError::HistoryWrite { texture: history })
    );
}

#[test]
fn trace_capabilities_cover_the_neutral_resource_model() {
    let capabilities = crate::TraceBackend::new().capabilities();
    assert!(capabilities.supports_dimension(ResourceDimension::D2));
    assert!(capabilities.supports_dimension(ResourceDimension::D3));
    assert!(capabilities.supports_format(PixelFormat::Rgba32Float));
    assert_eq!(capabilities.max_additional_sampled_resources, usize::MAX);
    assert!(capabilities.supports_native_shaders);
}

#[test]
fn rejects_read_before_write() {
    let mut graph = RenderGraph::new();
    let texture = graph
        .create_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "read".into(),
            shader: ShaderId::new("read"),
            reads: vec![texture],
            writes: vec![],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    assert_eq!(graph.finish(), Err(GraphError::ReadBeforeWrite { texture }));
}

#[test]
fn schedules_a_reader_after_a_writer_added_later() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let intermediate = graph
        .create_texture(texture(TextureUsage::STORAGE | TextureUsage::SAMPLED))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "reader declared first".into(),
            shader: ShaderId::new("reader"),
            reads: vec![intermediate],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![0],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "writer declared second".into(),
            shader: ShaderId::new("writer"),
            reads: vec![input],
            writes: vec![intermediate],
            workgroups: [1, 1, 1],
            parameters: vec![0],
        })
        .unwrap();

    let plan = graph.finish().unwrap();
    let labels = plan
        .passes()
        .iter()
        .map(|pass| match pass {
            Pass::Compute(compute) => compute.label.as_str(),
            Pass::Upload { .. } | Pass::BufferUpload { .. } => "upload",
            Pass::BufferCompute(compute) => compute.label.as_str(),
            Pass::MixedCompute(compute) => compute.label.as_str(),
            Pass::ExternalInference(inference) => inference.label.as_str(),
        })
        .collect::<Vec<_>>();
    assert_eq!(labels, ["writer declared second", "reader declared first"]);
}

#[test]
fn rejects_dependency_cycles() {
    let mut graph = RenderGraph::new();
    let first = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    let second = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "first".into(),
            shader: ShaderId::new("first"),
            reads: vec![second],
            writes: vec![first],
            workgroups: [1, 1, 1],
            parameters: vec![0],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "second".into(),
            shader: ShaderId::new("second"),
            reads: vec![first],
            writes: vec![second],
            workgroups: [1, 1, 1],
            parameters: vec![0],
        })
        .unwrap();

    assert_eq!(graph.finish(), Err(GraphError::DependencyCycle));
}

#[test]
fn permits_reads_from_imported_resources() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "copy".into(),
            shader: ShaderId::new("copy"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();

    assert!(graph.finish().is_ok());
}

#[test]
fn rejects_compute_usage_contract_mismatches() {
    let mut graph = RenderGraph::new();
    let input = graph
        .create_texture(texture(TextureUsage::COPY_DST))
        .unwrap();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED))
        .unwrap();

    assert_eq!(
        graph.add_compute_pass(ComputePass {
            label: "invalid read".into(),
            shader: ShaderId::new("invalid"),
            reads: vec![input],
            writes: vec![],
            workgroups: [1, 1, 1],
            parameters: vec![],
        }),
        Err(GraphError::MissingTextureUsage {
            texture: input,
            required: TextureUsage::SAMPLED,
        })
    );

    assert_eq!(
        graph.add_compute_pass(ComputePass {
            label: "invalid write".into(),
            shader: ShaderId::new("invalid"),
            reads: vec![],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        }),
        Err(GraphError::MissingTextureUsage {
            texture: output,
            required: TextureUsage::STORAGE,
        })
    );
}

#[test]
fn rejects_upload_without_copy_destination_usage() {
    let mut graph = RenderGraph::new();
    let texture = graph
        .create_texture(texture(TextureUsage::SAMPLED))
        .unwrap();
    assert_eq!(
        graph.add_upload(texture, vec![0; 8 * 8 * 4]),
        Err(GraphError::MissingTextureUsage {
            texture,
            required: TextureUsage::COPY_DST,
        })
    );
}

struct RecordingBackend {
    begin_count: usize,
    encode_count: usize,
    submit_count: usize,
}

impl Backend for RecordingBackend {
    type Error = std::convert::Infallible;
    type Encoder = usize;
    type Submission = usize;

    fn begin_frame(&mut self, _frame: &FrameDesc) -> Result<Self::Encoder, Self::Error> {
        self.begin_count += 1;
        Ok(0)
    }

    fn execute_plan(
        &mut self,
        plan: &RenderPlan,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error> {
        self.encode_count += plan.passes().len();
        *encoder += plan.passes().len();
        Ok(())
    }

    fn submit(&mut self, encoder: Self::Encoder) -> Result<Self::Submission, Self::Error> {
        self.submit_count += 1;
        Ok(encoder)
    }

    fn poll_submission(
        &mut self,
        _submission: &mut Self::Submission,
    ) -> Result<SubmissionStatus, Self::Error> {
        Ok(SubmissionStatus::Ready)
    }
}

#[test]
fn executor_submits_a_complete_plan_once() {
    let mut graph = RenderGraph::new();
    let output = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "first".into(),
            shader: ShaderId::new("first"),
            reads: vec![],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "second".into(),
            shader: ShaderId::new("second"),
            reads: vec![output],
            writes: vec![],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: texture(TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(RecordingBackend {
        begin_count: 0,
        encode_count: 0,
        submit_count: 0,
    });

    assert_eq!(executor.execute(&frame, &plan), Ok(2));
    assert_eq!(executor.backend().begin_count, 1);
    assert_eq!(executor.backend().encode_count, 2);
    assert_eq!(executor.backend().submit_count, 1);
}

#[test]
fn render_plan_recycles_upload_capacity_after_encoding() {
    let mut graph = RenderGraph::new();
    let input = graph
        .create_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::COPY_DST | TextureUsage::SAMPLED,
        ))
        .unwrap();
    graph.add_upload(input, vec![1, 2, 3, 4]).unwrap();
    let mut plan = graph.finish().unwrap();

    let buffers = plan.take_upload_buffers();
    assert_eq!(buffers, vec![vec![1, 2, 3, 4]]);
    assert!(plan.take_upload_buffers().is_empty());
}

#[test]
fn render_plan_replaces_upload_without_rebuilding_passes() {
    let mut graph = RenderGraph::new();
    let input = graph
        .create_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::COPY_DST | TextureUsage::SAMPLED,
        ))
        .unwrap();
    graph.add_upload(input, vec![1, 2, 3, 4]).unwrap();
    let mut plan = graph.finish().unwrap();
    let pass_count = plan.passes().len();

    let previous = plan.replace_upload(input, vec![5, 6, 7, 8]).unwrap();

    assert_eq!(previous, vec![1, 2, 3, 4]);
    assert_eq!(plan.passes().len(), pass_count);
    assert!(matches!(
        &plan.passes()[0],
        Pass::Upload { data, .. } if data == &[5, 6, 7, 8]
    ));
}

#[test]
fn trace_backend_preserves_plan_order_and_submission_boundaries() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            4,
            4,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = graph
        .create_texture(TextureDesc::rgba8_2d(
            4,
            4,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    graph.add_upload(input, vec![0; 4 * 4 * 4]).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "trace-copy".into(),
            shader: ShaderId::new("trace.copy"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(4, 4, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(TraceBackend::new());
    let mut submission = executor.execute(&frame, &plan).unwrap();
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
    assert_eq!(
        executor.backend().events(),
        &[
            trace::TraceEvent::BeginFrame { index: 0 },
            trace::TraceEvent::EncodePass {
                kind: "upload",
                label: "texture-0".into(),
            },
            trace::TraceEvent::EncodePass {
                kind: "compute",
                label: "trace-copy".into(),
            },
            trace::TraceEvent::Submit { index: 0 },
        ]
    );
}
