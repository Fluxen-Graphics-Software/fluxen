#![cfg(all(feature = "wgpu", feature = "ffmpeg"))]

use motionforge::advanced::{EffectChain, EffectContext, EffectNode};
use motionforge::{
    AffineWarp, AffineWarpEffect, AlphaMode, BilinearTranslationWarp,
    BilinearTranslationWarpEffect, Blend, BlendEffect, BlendMode, ColorMetadata, ColorSpace,
    Executor, Exposure, ExposureEffect, FlareAnimation, FlareColor, FlareElement, FlareElementId,
    FlareElementSpec, FlareFrame, FlareOcclusion, FlareOcclusionChannel, FlareSource,
    FlareSourceSet, FrameDesc, Gamma, GammaEffect, GaussianBlur, GaussianBlurEffect, ImageDesc,
    ImageKind, LensFlare, LensFlareEffect, LuminanceTracking, ProjectiveWarp, ProjectiveWarpEffect,
    RenderGraph, Roi, ShaderEffect, ShaderId, SobelEffect, SourceConfidenceReduction,
    StabilizationCrop, StabilizationEffect, StabilizationTransform, TemporalBlend,
    TemporalBlendEffect, TemporalDenoise, TemporalDenoiseEffect, TextureDesc, TextureUsage,
    Timestamp, TrajectoryPoint, TranslationWarp, TranslationWarpEffect,
};
use motionforge::{
    ExrSampleType, FrameEnvelope, FramePayload, ImageChannel, ImageDocument, ImageLayer,
    PackedImage, PlaneSelection,
};
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn facade_frame_stream_exposes_absolute_source_end_pts() {
    use motionforge::io::FrameStream as _;

    struct TimedStream;

    impl motionforge::io::FrameStream for TimedStream {
        fn next_envelope(
            &mut self,
        ) -> motionforge::io::Result<Option<motionforge::io::FrameEnvelope>> {
            Ok(None)
        }

        fn source_end_pts_seconds(&self) -> Option<f64> {
            Some(5.5)
        }
    }

    let stream = TimedStream;
    assert_eq!(stream.source_end_pts_seconds(), Some(5.5));
}

#[test]
fn facade_exposes_animatable_lens_flare_source_parameters_through_sobel() {
    use motionforge::algorithms::{FlareElement, FlareSource};
    use motionforge::graph::{GraphParameterType, OpticalFlareNode, Pass, SobelNode};

    let flare = LensFlare::new(
        FlareSource::new(0.625, 0.375).expect("source should be valid"),
        vec![FlareElement::Glow {
            radius: 0.24,
            intensity: 0.8,
            color: FlareColor::WARM_WHITE,
        }],
    )
    .expect("flare should be valid");
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            13,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        ))
        .unwrap();
    let flare_output = graph
        .attach(OpticalFlareNode::with_animatable_source(input, flare))
        .unwrap();
    let output = graph.attach(SobelNode::new(flare_output)).unwrap();

    let slots = graph.parameters_for_output(output);
    assert_eq!(
        slots.len(),
        2,
        "only primary source X/Y should be animatable"
    );
    let x = slots
        .iter()
        .find(|slot| slot.name == "lens_flare.source.x")
        .expect("source X slot should be exposed by the facade");
    let y = slots
        .iter()
        .find(|slot| slot.name == "lens_flare.source.y")
        .expect("source Y slot should be exposed by the facade");
    for slot in [x, y] {
        assert_eq!(slot.value_type, GraphParameterType::F32);
        assert_eq!(slot.minimum(), 0.0);
        assert_eq!(slot.maximum(), 1.0);
        assert!(slot.unit.contains("normalized"));
    }
    assert_eq!(x.byte_offset, 0);
    assert_eq!(y.byte_offset, 4);

    let plan = graph.finish().unwrap();
    assert_eq!(plan.passes().len(), 2, "animation adds no image pass");
    let Pass::Compute(flare_pass) = &plan.passes()[0] else {
        panic!("Lens Flare should lower to a compute pass");
    };
    assert_eq!(flare_pass.shader.as_str(), "motionforge.lens_flare");
    assert_eq!(flare_pass.reads, vec![input]);
    assert_eq!(flare_pass.writes, vec![flare_output]);
    assert_eq!(flare_pass.workgroups, [2, 1, 1]);
    let Pass::Compute(sobel_pass) = &plan.passes()[1] else {
        panic!("Sobel should lower to a compute pass");
    };
    assert_eq!(sobel_pass.shader.as_str(), "motionforge.sobel.gradient");
    assert_eq!(sobel_pass.reads, vec![flare_output]);
    assert_eq!(sobel_pass.writes, vec![output]);

    let multi_source_flare = LensFlare::new(
        FlareSource::new(0.2, 0.2).unwrap(),
        vec![FlareElement::Glow {
            radius: 0.24,
            intensity: 0.8,
            color: FlareColor::WARM_WHITE,
        }],
    )
    .unwrap()
    .with_sources(
        motionforge::FlareSourceSet::new(vec![
            FlareSource::new(0.2, 0.2).unwrap(),
            FlareSource::new(0.8, 0.8).unwrap(),
        ])
        .unwrap(),
    );
    let mut multi_graph = RenderGraph::new();
    let multi_input = multi_graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            13,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        ))
        .unwrap();
    let multi_output = multi_graph
        .attach(OpticalFlareNode::with_animatable_source(
            multi_input,
            multi_source_flare,
        ))
        .unwrap();
    let multi_slots = multi_graph.parameters_for_output(multi_output);
    assert_eq!(multi_slots.len(), 2);
    assert_eq!(
        multi_slots
            .iter()
            .find(|slot| slot.name == "lens_flare.source.x")
            .unwrap()
            .byte_offset,
        16,
        "multi-source coordinates begin after the existing 16-byte header"
    );
    assert_eq!(
        multi_slots
            .iter()
            .find(|slot| slot.name == "lens_flare.source.y")
            .unwrap()
            .byte_offset,
        20,
        "the second coordinate follows the primary source X field"
    );
}

const COPY_SHADER: &str = "test shader source";

#[test]
fn facade_exposes_shared_object_marker_out_of_core_budget() {
    let budget = motionforge::graph::ObjectMarkerOutOfCoreResourceBudget::new(4096);
    let shared = budget.clone();
    let independent = motionforge::graph::ObjectMarkerOutOfCoreResourceBudget::new(4096);

    assert_eq!(budget.maximum_bytes(), 4096);
    assert_eq!(budget, shared);
    assert_ne!(budget, independent);
    assert_eq!(budget.reserved_bytes(), 0);
}

#[test]
fn facade_exposes_validated_indirect_buffer_compute_pass() {
    use motionforge::graph::{
        Access, BufferBinding, BufferDesc, BufferUsage, IndirectBufferComputePass,
        IndirectDispatch, Pass, RenderGraph, ShaderId,
    };

    let mut graph = RenderGraph::new();
    let arguments = graph
        .import_buffer(BufferDesc::new(
            12,
            BufferUsage::STORAGE | BufferUsage::INDIRECT,
        ))
        .unwrap();
    let output = graph.create_buffer(BufferDesc::storage(64)).unwrap();
    graph
        .add_indirect_buffer_compute_pass(IndirectBufferComputePass {
            label: "indirect facade contract".into(),
            shader: ShaderId::new("test.indirect"),
            reads: vec![],
            writes: vec![output],
            bindings: vec![BufferBinding::storage(0, output, Access::Write)],
            dispatch: IndirectDispatch {
                buffer: arguments,
                offset: 0,
            },
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();

    assert!(matches!(plan.passes(), [Pass::IndirectBufferCompute(_)]));
}

#[test]
fn facade_indirect_compute_accepts_explicit_readwrite_state_alias() {
    use motionforge::graph::{
        Access, BufferBinding, BufferDesc, BufferUsage, IndirectBufferComputePass,
        IndirectDispatch, Pass, RenderGraph, ShaderId,
    };

    let mut graph = RenderGraph::new();
    let arguments = graph
        .import_buffer(BufferDesc::new(12, BufferUsage::INDIRECT))
        .unwrap();
    let state = graph
        .create_buffer(BufferDesc::new(
            16,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_buffer_upload(state, vec![0; 16]).unwrap();
    graph
        .add_indirect_buffer_compute_pass(IndirectBufferComputePass {
            label: "facade explicit readwrite state".into(),
            shader: ShaderId::new("test.indirect_readwrite_state"),
            reads: vec![state],
            writes: vec![state],
            bindings: vec![BufferBinding::storage(0, state, Access::ReadWrite)],
            dispatch: IndirectDispatch {
                buffer: arguments,
                offset: 0,
            },
            parameters: Vec::new(),
        })
        .expect("the facade must allow an explicit readwrite storage alias");

    let plan = graph.finish().unwrap();
    let Pass::IndirectBufferCompute(pass) = plan.passes().last().unwrap() else {
        panic!("expected the indirect compute pass to be retained");
    };
    assert_eq!(pass.reads, [state], "the read dependency must be retained");
    assert_eq!(
        pass.writes,
        [state],
        "the write dependency must be retained"
    );
    assert_eq!(
        pass.bindings.len(),
        1,
        "state must have one explicit binding"
    );
    assert_eq!(pass.bindings[0].buffer, state);
    assert_eq!(pass.bindings[0].access, Access::ReadWrite);
    assert_ne!(
        pass.dispatch.buffer, state,
        "dispatch args must stay separate"
    );
}

#[test]
fn facade_indirect_compute_rejects_mismatched_aliases_and_dispatch_arg_writes() {
    use motionforge::graph::{
        Access, BufferBinding, BufferDesc, BufferUsage, GraphError, IndirectBufferComputePass,
        IndirectDispatch, RenderGraph, ShaderId,
    };

    for access in [Access::Read, Access::Write] {
        let mut graph = RenderGraph::new();
        let arguments = graph
            .import_buffer(BufferDesc::new(12, BufferUsage::INDIRECT))
            .unwrap();
        let state = graph
            .create_buffer(BufferDesc::new(
                16,
                BufferUsage::STORAGE | BufferUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_buffer_upload(state, vec![0; 16]).unwrap();
        let error = graph
            .add_indirect_buffer_compute_pass(IndirectBufferComputePass {
                label: "facade mismatched state alias".into(),
                shader: ShaderId::new("test.indirect_mismatched_state"),
                reads: vec![state],
                writes: vec![state],
                bindings: vec![BufferBinding::storage(0, state, access)],
                dispatch: IndirectDispatch {
                    buffer: arguments,
                    offset: 0,
                },
                parameters: Vec::new(),
            })
            .expect_err("aliased state requires exactly one ReadWrite binding");
        assert!(
            matches!(error, GraphError::ReadWriteBufferAlias { .. }),
            "access {access:?} must reject the read/write alias, got {error:?}"
        );
    }

    let mut graph = RenderGraph::new();
    let arguments = graph
        .import_buffer(BufferDesc::new(
            12,
            BufferUsage::INDIRECT | BufferUsage::STORAGE,
        ))
        .unwrap();
    let output = graph.create_buffer(BufferDesc::storage(16)).unwrap();
    let error = graph
        .add_indirect_buffer_compute_pass(IndirectBufferComputePass {
            label: "facade dispatch args write alias".into(),
            shader: ShaderId::new("test.indirect_args_write"),
            reads: Vec::new(),
            writes: vec![arguments, output],
            bindings: vec![
                BufferBinding::storage(0, arguments, Access::Write),
                BufferBinding::storage(1, output, Access::Write),
            ],
            dispatch: IndirectDispatch {
                buffer: arguments,
                offset: 0,
            },
            parameters: Vec::new(),
        })
        .expect_err("GPU dispatch argument storage must not be writable by its dispatch pass");
    assert!(
        matches!(error, GraphError::ReadWriteBufferAlias { .. }),
        "dispatch argument write must be rejected, got {error:?}"
    );
}

#[test]
fn facade_fixed_buffer_compute_accepts_explicit_readwrite_alias() {
    use motionforge::graph::{
        Access, BufferBinding, BufferComputePass, BufferDesc, BufferUsage, Pass, RenderGraph,
        ShaderId,
    };

    let mut graph = RenderGraph::new();
    let state = graph
        .create_buffer(BufferDesc::new(
            16,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_buffer_upload(state, vec![0; 16]).unwrap();
    graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "facade fixed ReadWrite state".into(),
            shader: ShaderId::new("test.facade_fixed_readwrite"),
            reads: vec![state],
            writes: vec![state],
            bindings: vec![BufferBinding::storage(0, state, Access::ReadWrite)],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .expect("the facade must allow fixed-dispatch ReadWrite state");

    let plan = graph.finish().unwrap();
    let Pass::BufferCompute(pass) = plan.passes().last().unwrap() else {
        panic!("expected the fixed buffer compute pass to be retained");
    };
    assert_eq!(pass.reads, [state]);
    assert_eq!(pass.writes, [state]);
    assert_eq!(pass.bindings.len(), 1);
    assert_eq!(pass.bindings[0].buffer, state);
    assert_eq!(pass.bindings[0].access, Access::ReadWrite);
}

#[test]
fn facade_fixed_buffer_compute_rejects_mismatched_alias_bindings() {
    use motionforge::graph::{
        Access, BufferBinding, BufferComputePass, BufferDesc, BufferUsage, GraphError, RenderGraph,
        ShaderId,
    };

    for access in [Access::Read, Access::Write] {
        let mut graph = RenderGraph::new();
        let state = graph
            .create_buffer(BufferDesc::new(
                16,
                BufferUsage::STORAGE | BufferUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_buffer_upload(state, vec![0; 16]).unwrap();
        let error = graph
            .add_buffer_compute_pass(BufferComputePass {
                label: "facade fixed mismatched state".into(),
                shader: ShaderId::new("test.facade_fixed_mismatched_state"),
                reads: vec![state],
                writes: vec![state],
                bindings: vec![BufferBinding::storage(0, state, access)],
                workgroups: [1, 1, 1],
                parameters: Vec::new(),
            })
            .expect_err("state aliases must declare exactly one ReadWrite binding");
        assert!(
            matches!(error, GraphError::ReadWriteBufferAlias { .. }),
            "binding access {access:?} must reject a state alias, got {error:?}"
        );
    }

    let mut graph = RenderGraph::new();
    let state = graph
        .create_buffer(BufferDesc::new(
            16,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_buffer_upload(state, vec![0; 16]).unwrap();
    let error = graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "facade fixed duplicate state bindings".into(),
            shader: ShaderId::new("test.facade_fixed_duplicate_state_bindings"),
            reads: vec![state],
            writes: vec![state],
            bindings: vec![
                BufferBinding::storage(0, state, Access::Read),
                BufferBinding::storage(1, state, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .expect_err("a state alias must use exactly one ReadWrite binding");
    assert!(
        matches!(error, GraphError::ReadWriteBufferAlias { .. }),
        "separate Read/Write bindings must be rejected, got {error:?}"
    );
}

#[test]
fn lens_flare_is_available_through_the_public_facade() {
    let flare = LensFlare::new(
        FlareSource::new(0.5, 0.5).unwrap(),
        vec![FlareElement::Glow {
            radius: 0.2,
            intensity: 0.5,
            color: FlareColor::WARM_WHITE,
        }],
    )
    .unwrap();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut chain = EffectChain::new();
    chain.push(LensFlareEffect::new(flare));
    let output = chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 1);
    assert_ne!(output, input);
}

#[test]
fn facade_exposes_external_flare_occlusion_without_internal_crates() {
    let flare = LensFlare::new(
        FlareSource::new(0.5, 0.5).unwrap(),
        vec![FlareElement::Glow {
            radius: 0.2,
            intensity: 1.0,
            color: FlareColor::WARM_WHITE,
        }],
    )
    .unwrap();
    let policy = FlareOcclusion::new(0.5, 0.25, FlareOcclusionChannel::Alpha).unwrap();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            8,
            8,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let matte = graph
        .import_texture(TextureDesc::rgba8_2d(
            8,
            8,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut chain = EffectChain::new();
    chain.push(LensFlareEffect::new(flare).with_occlusion_texture(matte, policy));
    chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    assert!(matches!(
        &plan.passes()[0],
        motionforge::Pass::Compute(pass) if pass.reads == vec![input, matte]
    ));
}

#[test]
fn facade_exposes_stable_flare_ids_and_deterministic_animation() {
    let flare = LensFlare::new_with_ids(
        FlareSource::new(0.5, 0.5).unwrap(),
        vec![FlareElementSpec {
            id: FlareElementId::new(17),
            element: FlareElement::Glow {
                radius: 0.2,
                intensity: 0.5,
                color: FlareColor::WARM_WHITE,
            },
        }],
    )
    .unwrap();
    let animation = FlareAnimation::new(99);
    let frame = FlareFrame::new(3, 0.125).unwrap();
    assert_eq!(flare.element_ids(), &[FlareElementId::new(17)]);
    assert_eq!(
        flare.animated(animation, frame),
        flare.animated(animation, frame)
    );
}

#[test]
fn facade_exposes_luminance_tracking_without_internal_crates() {
    let mut pixels = vec![0; 8 * 8 * 4];
    pixels[(4 * 8 + 4) * 4..(4 * 8 + 4) * 4 + 4].copy_from_slice(&[255, 255, 255, 255]);
    let config = LuminanceTracking::new(0.5, 0.1, 1, 2, 0.25).unwrap();
    let mut tracker = motionforge::LuminanceTracker::new(config);
    let sources = tracker.track(&pixels, 8, 8).unwrap();

    assert_eq!(sources.len(), 1);
    assert!(sources[0].confidence > 0.0);
}

#[test]
fn facade_exposes_multi_source_flare_configuration() {
    let flare = LensFlare::new(
        FlareSource::new(0.5, 0.5).unwrap(),
        vec![FlareElement::Glow {
            radius: 0.2,
            intensity: 0.5,
            color: FlareColor::WARM_WHITE,
        }],
    )
    .unwrap()
    .with_sources(
        FlareSourceSet::new(vec![
            FlareSource::new(0.2, 0.2).unwrap(),
            FlareSource::new(0.8, 0.8).unwrap(),
        ])
        .unwrap(),
    );

    assert_eq!(flare.sources().len(), 2);
}

#[test]
fn facade_exposes_source_confidence_reduction_contract() {
    let reduction = SourceConfidenceReduction::new(0.5, 0.25).unwrap();
    assert_eq!(reduction.threshold, 0.5);
    assert_eq!(reduction.softness, 0.25);
}

#[test]
fn facade_graph_executes_through_the_public_trace_backend() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut effects = EffectChain::new();
    effects.push(GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()));
    let output = effects.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(motionforge::testing::TraceBackend::new());
    let mut submission = executor.execute(&frame, &plan).unwrap();
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge::SubmissionStatus::Ready
    );
    assert_eq!(output, plan.textures().last().unwrap().id);
    assert!(matches!(
        executor.backend().events(),
        [
            motionforge::testing::TraceEvent::BeginFrame { index: 0 },
            motionforge::testing::TraceEvent::EncodePass {
                kind: "compute",
                ..
            },
            motionforge::testing::TraceEvent::EncodePass {
                kind: "compute",
                ..
            },
            motionforge::testing::TraceEvent::Submit { index: 0 },
        ]
    ));
}

#[test]
fn facade_exposes_stabilization_as_a_graph_effect() {
    let transform = StabilizationTransform::new(
        TrajectoryPoint { x: 1.0, y: -2.0 },
        StabilizationCrop::Zoom(1.05),
    )
    .unwrap();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            13,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut context = EffectContext::new(&mut graph);
    let mut effect = StabilizationEffect::new(transform);
    let output = effect.build(&mut context, input).unwrap();
    let plan = graph.finish().unwrap();
    assert_ne!(input, output);
    assert_eq!(plan.passes().len(), 1);
    match &plan.passes()[0] {
        motionforge::Pass::Compute(pass) => {
            assert_eq!(pass.shader.as_str(), "motionforge.warp.affine");
            assert_eq!(pass.workgroups, [2, 1, 1]);
        }
        motionforge::Pass::Upload { .. }
        | motionforge::Pass::BufferUpload { .. }
        | motionforge::Pass::BufferCompute(_)
        | motionforge::Pass::IndirectBufferCompute(_)
        | motionforge::Pass::MixedCompute(_)
        | motionforge::Pass::ExternalInference(_)
        | motionforge::Pass::CopyTexture { .. } => {
            panic!("stabilization must emit a compute pass")
        }
    }
}

#[test]
fn facade_blend_supports_a_reusable_alpha_mask() {
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(
        17,
        13,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_DST,
    );
    let background = graph.import_texture(descriptor).unwrap();
    let foreground = graph.import_texture(descriptor).unwrap();
    let mask = graph.import_texture(descriptor).unwrap();
    let mut effect = BlendEffect::new(Blend::new(BlendMode::Screen, 0.8).unwrap());
    let output = effect
        .build_layers_with_mask(
            &mut EffectContext::new(&mut graph),
            background,
            foreground,
            mask,
        )
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_ne!(output, foreground);
    assert_eq!(plan.passes().len(), 1);
    assert!(
        plan.shader_sources()
            .any(|(id, _)| id.as_str() == "motionforge.blend")
    );
}

#[test]
fn facade_temporal_denoise_declares_history_and_threshold_parameters() {
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(
        17,
        13,
        TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_DST,
    );
    let input = graph.import_texture(descriptor).unwrap();
    let history = graph.import_history_texture(descriptor).unwrap();
    let mut effect = TemporalDenoiseEffect::new(TemporalDenoise::new(0.6, 0.1).unwrap());
    let output = effect
        .build(
            &mut EffectContext::new(&mut graph).with_history_texture(history),
            input,
        )
        .unwrap();
    assert_ne!(input, output);
    let plan = graph.finish().unwrap();
    assert_eq!(plan.history_textures(), &[history]);
    assert_eq!(plan.passes().len(), 1);
}

#[test]
fn application_code_can_build_a_graph_through_motionforge_only() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            32,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();

    let mut effects = EffectChain::new();
    effects.push(GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()));
    effects.push(SobelEffect);
    let output = effects.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.textures().last().unwrap().id, output);
    assert_eq!(
        ShaderId::new("motionforge.test").as_str(),
        "motionforge.test"
    );
    assert_eq!(plan.passes().len(), 3);
    assert!(matches!(
        &plan.passes()[0],
        motionforge::Pass::Compute(pass)
            if pass.shader.as_str() == "motionforge.gaussian.horizontal"
                && pass.reads == vec![input]
                && pass.writes.len() == 1
                && pass.workgroups == [2, 2, 1]
    ));
    assert!(matches!(
        &plan.passes()[2],
        motionforge::Pass::Compute(pass)
            if pass.shader.as_str() == "motionforge.sobel.gradient"
                && pass.reads.len() == 1
                && pass.writes == vec![output]
    ));
}

#[test]
fn facade_round_trips_a_multichannel_exr_document() {
    let pixels = 4usize;
    let document = ImageDocument::new(
        2,
        2,
        vec![ImageLayer::new(
            "beauty",
            2,
            2,
            vec![
                ImageChannel::new("R", ExrSampleType::Half, vec![0.0, 1.0, 2.0, 3.0]),
                ImageChannel::new("G", ExrSampleType::Float, vec![1.0; pixels]),
                ImageChannel::new("B", ExrSampleType::Float, vec![0.25; pixels]),
                ImageChannel::new("A", ExrSampleType::Half, vec![1.0; pixels]),
            ],
        )],
    )
    .unwrap();

    let path = std::env::temp_dir().join(format!(
        "motionforge-exr-{}.exr",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    document.write(&path).unwrap();
    let decoded = ImageDocument::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();

    assert_eq!(decoded, document);
}

#[test]
fn facade_exposes_one_temporal_envelope_for_packed_and_document_payloads() {
    let packed = FrameEnvelope::new(
        3,
        0.125,
        FramePayload::Packed(
            PackedImage::rgba8(
                1,
                1,
                vec![10, 20, 30, 255],
                ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Straight,
                },
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let document = ImageDocument::new(
        1,
        1,
        vec![ImageLayer::new(
            "beauty",
            1,
            1,
            vec![ImageChannel::new("R", ExrSampleType::Float, vec![2.0])],
        )],
    )
    .unwrap();
    let document_frame = FrameEnvelope::new(4, 0.25, FramePayload::Document(document)).unwrap();

    assert!(matches!(packed.payload, FramePayload::Packed(_)));
    assert!(matches!(document_frame.payload, FramePayload::Document(_)));
    assert_eq!(packed.index, 3);
}

#[test]
fn packed_envelope_exposes_processing_descriptor() {
    let envelope = FrameEnvelope::new(
        7,
        1.5,
        FramePayload::Packed(
            PackedImage::rgba8(
                1,
                1,
                vec![1, 2, 3, 255],
                ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Opaque,
                },
            )
            .unwrap(),
        ),
    )
    .unwrap();
    let descriptor = envelope.descriptor().unwrap();
    assert_eq!(descriptor.index, 7);
    assert_eq!(descriptor.timestamp, motionforge::Timestamp(1.5));
}

#[test]
fn document_envelope_rejects_packed_processing_without_flattening() {
    let document = ImageDocument::new(
        1,
        1,
        vec![ImageLayer::new(
            "beauty",
            1,
            1,
            vec![ImageChannel::new("R", ExrSampleType::Float, vec![2.0])],
        )],
    )
    .unwrap();
    let envelope = FrameEnvelope::new(0, 0.0, FramePayload::Document(document)).unwrap();

    assert!(matches!(
        envelope.descriptor(),
        Err(motionforge::Error::PackedFrameRequired)
    ));
}

#[test]
fn facade_selects_named_exr_channels_for_explicit_gpu_upload() {
    let document = ImageDocument::new(
        2,
        1,
        vec![ImageLayer::new(
            "beauty",
            2,
            1,
            vec![
                ImageChannel::new("R", ExrSampleType::Float, vec![2.0, 3.0]),
                ImageChannel::new("G", ExrSampleType::Float, vec![4.0, 5.0]),
                ImageChannel::new("B", ExrSampleType::Float, vec![6.0, 7.0]),
            ],
        )],
    )
    .unwrap();
    let plane = document
        .select_plane(PlaneSelection::new("beauty", ["R", "G", "B"]))
        .unwrap();

    assert_eq!(plane.channel_names(), &["R", "G", "B"]);
    assert_eq!(
        plane.texture_desc().format,
        motionforge::PixelFormat::Rgba32Float
    );
    assert_eq!(plane.rgba32_float_bytes().len(), 2 * 4 * 4);

    let mut graph = RenderGraph::new();
    let texture = graph.import_texture(plane.texture_desc()).unwrap();
    graph
        .add_upload(texture, plane.rgba32_float_bytes())
        .unwrap();
    graph.finish().unwrap();
}

#[test]
fn selected_exr_plane_round_trips_through_wgpu_float_readback() {
    let backend = match motionforge::WgpuBackend::new() {
        Ok(backend) => backend,
        Err(_) => return,
    };
    let plane_document = ImageDocument::new(
        1,
        1,
        vec![ImageLayer::new(
            "beauty",
            1,
            1,
            vec![ImageChannel::new("R", ExrSampleType::Float, vec![2.0])],
        )],
    )
    .unwrap();
    let plane = plane_document
        .select_plane(PlaneSelection::new("beauty", ["R"]))
        .unwrap();
    let descriptor = plane.texture_desc();
    let mut graph = RenderGraph::new();
    let texture = graph.import_texture(descriptor).unwrap();
    graph
        .add_upload(texture, plane.rgba32_float_bytes())
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let _submission = executor.execute(&frame, &plan).unwrap();
    let bytes = executor
        .backend_mut()
        .readback_rgba32_float(texture, 1, 1)
        .unwrap();
    assert_eq!(f32::from_ne_bytes(bytes[0..4].try_into().unwrap()), 2.0);
    assert_eq!(f32::from_ne_bytes(bytes[12..16].try_into().unwrap()), 1.0);
}

#[test]
fn gaussian_blur_executes_on_rgba32_float_without_clamping_hdr_values() {
    let backend = match motionforge::WgpuBackend::new() {
        Ok(backend) => backend,
        Err(_) => return,
    };
    let descriptor = TextureDesc {
        dimension: motionforge::ResourceDimension::D2,
        extent: motionforge::Extent::new_2d(2, 1),
        format: motionforge::PixelFormat::Rgba32Float,
        usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        mip_levels: 1,
        array_layers: 1,
    };
    let mut input_bytes = Vec::new();
    for value in [2.0_f32, 4.0, 8.0, 1.0, 2.0, 4.0, 8.0, 1.0] {
        input_bytes.extend_from_slice(&value.to_ne_bytes());
    }
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    graph.add_upload(input, input_bytes).unwrap();
    let mut chain = EffectChain::new();
    chain.push(GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()));
    let output = chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let _submission = executor.execute(&frame, &plan).unwrap();
    let bytes = executor
        .backend_mut()
        .readback_rgba32_float(output, 2, 1)
        .unwrap();
    let values = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_ne_bytes(*chunk))
        .collect::<Vec<_>>();
    assert!(values.iter().all(|value| value.is_finite()));
    assert!(values.iter().any(|value| *value > 1.0));
}

#[test]
fn public_wgpu_executor_preflights_dispatch_before_allocating_plan_textures() {
    let backend = match motionforge::WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping public dispatch preflight test: {error}");
            return;
        }
    };
    let maximum = backend
        .adapter()
        .limits()
        .max_compute_workgroups_per_dimension;
    let desc = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::STORAGE,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
    let output = graph.create_texture(desc).unwrap();
    graph
        .add_compute_pass(motionforge::ComputePass {
            label: "over-limit dispatch through facade".into(),
            shader: ShaderId::new("test.public-dispatch-limit"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [maximum + 1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let error = match executor.execute(&frame, &plan) {
        Ok(_) => panic!("device-invalid dispatch must be rejected before resource allocation"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        motionforge::WgpuBackendError::WorkgroupsTooLarge {
            axis: 0,
            requested,
            maximum: actual_maximum,
            ..
        } if requested == maximum + 1 && actual_maximum == maximum
    ));
    assert_eq!(executor.backend().texture_count(), 0);
}

#[test]
fn public_wgpu_executor_preflights_graph_buffer_limits() {
    let backend = match motionforge::WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping public graph buffer preflight test: {error}");
            return;
        }
    };
    let maximum = backend.storage_capabilities().max_storage_buffer_size;
    let mut graph = RenderGraph::new();
    let oversized = graph
        .create_buffer(motionforge::BufferDesc::new(
            maximum + 1,
            motionforge::BufferUsage::STORAGE,
        ))
        .unwrap();
    graph
        .add_buffer_compute_pass(motionforge::BufferComputePass {
            label: "over-limit graph buffer through facade".into(),
            shader: ShaderId::new("test.public-buffer-limit"),
            reads: Vec::new(),
            writes: vec![oversized],
            bindings: vec![motionforge::BufferBinding::storage(
                0,
                oversized,
                motionforge::Access::Write,
            )],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let image = TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED);
    let frame = FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    assert!(matches!(
        executor.execute(&frame, &plan),
        Err(motionforge::WgpuBackendError::StorageBufferTooLarge {
            size,
            maximum: actual_maximum,
        }) if size == maximum + 1 && actual_maximum == maximum
    ));
    assert_eq!(executor.backend().texture_count(), 0);
}

#[test]
fn wgpu_idle_pool_budget_is_available_through_the_public_facade() {
    let mut backend = match motionforge::WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping public idle-pool budget API test: {error}");
            return;
        }
    };

    assert_eq!(backend.known_idle_pool_payload_bytes(), 0);
    backend.set_idle_pool_budget_bytes(Some(0));
    assert_eq!(backend.known_idle_pool_payload_bytes(), 0);
    backend.set_idle_pool_budget_bytes(None);
}

#[test]
fn exposure_executes_on_rgba32_float_without_unexpected_clamping() {
    let backend = match motionforge::WgpuBackend::new() {
        Ok(backend) => backend,
        Err(_) => return,
    };
    let descriptor = TextureDesc {
        dimension: motionforge::ResourceDimension::D2,
        extent: motionforge::Extent::new_2d(1, 1),
        format: motionforge::PixelFormat::Rgba32Float,
        usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        mip_levels: 1,
        array_layers: 1,
    };
    let input_bytes = [0.5_f32, 1.0, 2.0, 1.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    graph.add_upload(input, input_bytes).unwrap();
    let mut chain = EffectChain::new();
    chain.push(ExposureEffect::new(Exposure::new(1.0).unwrap()));
    let output = chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    executor.execute(&frame, &plan).unwrap();
    let bytes = executor
        .backend_mut()
        .readback_rgba32_float(output, 1, 1)
        .unwrap();
    let values = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_ne_bytes(*chunk))
        .collect::<Vec<_>>();
    assert!(values.iter().all(|value| value.is_finite()));
    assert!(values[0] > 0.5);
    assert!(values[2] > 2.0);
}

#[test]
fn gamma_executes_on_rgba32_float_without_normalizing_hdr_input() {
    let backend = match motionforge::WgpuBackend::new() {
        Ok(backend) => backend,
        Err(_) => return,
    };
    let descriptor = TextureDesc {
        dimension: motionforge::ResourceDimension::D2,
        extent: motionforge::Extent::new_2d(1, 1),
        format: motionforge::PixelFormat::Rgba32Float,
        usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        mip_levels: 1,
        array_layers: 1,
    };
    let input_bytes = [4.0_f32, 2.0, 1.0, 1.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    graph.add_upload(input, input_bytes).unwrap();
    let mut chain = EffectChain::new();
    chain.push(GammaEffect::new(Gamma::new(2.0).unwrap()));
    let output = chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    executor.execute(&frame, &plan).unwrap();
    let bytes = executor
        .backend_mut()
        .readback_rgba32_float(output, 1, 1)
        .unwrap();
    let red = f32::from_ne_bytes(bytes[0..4].try_into().unwrap());
    assert!(red > 1.5, "gamma unexpectedly normalized HDR red to {red}");
}

#[test]
fn custom_shader_effect_is_declared_through_the_public_api() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            32,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut effects = EffectChain::new();
    effects.push(
        ShaderEffect::new("motionforge.test.copy", COPY_SHADER)
            .with_parameters(vec![0; 16])
            .with_workgroup_size([8, 8, 1]),
    );

    let output = effects.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(output, input);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.test.copy")),
        Some(COPY_SHADER)
    );
}

#[test]
fn translation_warp_is_available_without_internal_crate_dependencies() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            32,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut effects = EffectChain::new();
    effects.push(TranslationWarpEffect::new(TranslationWarp::new(2, -1)));

    let output = effects.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(output, input);
    assert_eq!(plan.passes().len(), 1);
    assert!(
        plan.shader_source(&ShaderId::new("motionforge.warp.translation"))
            .is_some()
    );
}

#[test]
fn bilinear_translation_warp_is_available_without_internal_crate_dependencies() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            32,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut effects = EffectChain::new();
    effects.push(BilinearTranslationWarpEffect::new(
        BilinearTranslationWarp::new(0.5, -0.25),
    ));

    let output = effects.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(output, input);
    assert_eq!(plan.passes().len(), 1);
}

#[test]
fn affine_warp_is_available_without_internal_crate_dependencies() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            32,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut effects = EffectChain::new();
    effects.push(AffineWarpEffect::new(AffineWarp::identity()));

    let output = effects.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(output, input);
    assert_eq!(plan.passes().len(), 1);
}

#[test]
fn projective_warp_is_available_without_internal_crate_dependencies() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            32,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut effects = EffectChain::new();
    effects.push(ProjectiveWarpEffect::new(ProjectiveWarp::identity()));

    let output = effects.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(output, input);
    assert_eq!(plan.passes().len(), 1);
}

#[test]
fn semantic_data_model_is_available_through_the_public_facade() {
    let image = ImageDesc::rgba8_color(320, 200).unwrap();
    assert_eq!(image.kind, ImageKind::Color);
    assert_eq!(
        Roi::new(8, 8, 32, 24)
            .unwrap()
            .clipped_to(image.extent())
            .unwrap()
            .width,
        32
    );
}

#[test]
fn scratch_io_counter_saturation_is_observable_through_the_public_facade() {
    let counts = motionforge::algorithms::ScratchIoByteCounts::default();
    counts.record_read(u64::MAX);
    counts.record_read(1);

    assert_eq!(counts.bytes_read(), u64::MAX);
    assert!(counts.overflowed());
}

#[test]
fn temporal_effect_uses_a_public_history_resource() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            32,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let history = graph
        .import_history_texture(TextureDesc::rgba8_2d(32, 24, TextureUsage::SAMPLED))
        .unwrap();
    let mut effects = EffectChain::new();
    effects.push(TemporalBlendEffect::new(TemporalBlend::new(0.75).unwrap()));

    let output = effects
        .build_with_history(&mut graph, input, history)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(effects.temporal_requirements().history, 1);
    assert_eq!(plan.history_textures(), &[history]);
    assert!(matches!(
        plan.passes().last().unwrap(),
        motionforge::Pass::Compute(pass)
            if pass.reads == vec![input, history] && pass.writes == vec![output]
    ));
}

#[test]
fn blend_effect_is_available_through_the_public_facade() {
    let mut graph = RenderGraph::new();
    let background = graph
        .import_texture(TextureDesc::rgba8_2d(
            32,
            24,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let foreground = graph
        .import_texture(TextureDesc::rgba8_2d(32, 24, TextureUsage::SAMPLED))
        .unwrap();
    let mut effect = BlendEffect::new(Blend::new(BlendMode::Screen, 0.8).unwrap());
    let output = effect
        .build_layers(&mut EffectContext::new(&mut graph), background, foreground)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 1);
    assert_ne!(output, background);
}
