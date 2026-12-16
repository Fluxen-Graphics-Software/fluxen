use super::*;
use motionforge_algorithms::{
    BlendMode, FlareOutput, GrayscaleMorphologyConfig, MorphologyConfig, MorphologyOperation,
    MorphologyRadius,
};
use motionforge_core::{DiscontinuityPolicy, TextureDesc, TextureUsage};

struct TemporalTestEffect(TemporalRequirements);

impl EffectNode for TemporalTestEffect {
    fn reset(&mut self) {}

    fn temporal_requirements(&self) -> TemporalRequirements {
        self.0
    }

    fn build(
        &mut self,
        _context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        Ok(input)
    }
}

#[test]
fn chain_builds_heterogeneous_effect_storage() {
    let mut chain = EffectChain::new();
    chain.push(GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()));
    chain.push(SobelEffect);
    assert_eq!(chain.len(), 2);

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output = chain.build(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 3);
    assert_eq!(plan.textures().last().unwrap().id, output);
}

#[test]
fn morphology_effect_builds_a_typed_grayscale_graph_pass() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            5,
            3,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut effect = MorphologyEffect::new(
        MorphologyConfig::from(GrayscaleMorphologyConfig::new(
            MorphologyRadius::square(1).unwrap(),
        )),
        MorphologyOperation::Erode,
    );

    let output = effect
        .build(&mut EffectContext::new(&mut graph), input)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_ne!(output, input);
    assert_eq!(plan.passes().len(), 1);
}

#[test]
fn morphology_effect_builds_binary_configuration_without_grayscale_fallback() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut effect = MorphologyEffect::new(
        MorphologyConfig::from(motionforge_algorithms::BinaryMorphologyConfig::new(
            128,
            MorphologyRadius::square(1).unwrap(),
        )),
        MorphologyOperation::Dilate,
    );

    let output = effect
        .build(&mut EffectContext::new(&mut graph), input)
        .unwrap();

    assert_ne!(output, input);
    assert_eq!(graph.finish().unwrap().passes().len(), 1);
}

#[test]
fn chain_exposes_combined_temporal_requirements() {
    let mut chain = EffectChain::new();
    chain.push(TemporalTestEffect(TemporalRequirements::new(
        2,
        0,
        1,
        DiscontinuityPolicy::HoldLast,
    )));
    chain.push(TemporalTestEffect(TemporalRequirements::new(
        4,
        3,
        2,
        DiscontinuityPolicy::Reject,
    )));
    assert_eq!(
        chain.temporal_requirements(),
        TemporalRequirements::new(4, 3, 3, DiscontinuityPolicy::Reject)
    );
}

#[test]
fn translation_warp_effect_builds_a_graph_pass() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut effect = TranslationWarpEffect::new(TranslationWarp::new(1, -1));
    let output = effect
        .build(&mut EffectContext::new(&mut graph), input)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.textures().last().unwrap().id, output);
}

#[test]
fn bilinear_translation_warp_effect_builds_a_graph_pass() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut effect = BilinearTranslationWarpEffect::new(BilinearTranslationWarp::new(0.5, -0.25));
    let output = effect
        .build(&mut EffectContext::new(&mut graph), input)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.textures().last().unwrap().id, output);
}

#[test]
fn affine_warp_effect_builds_a_graph_pass() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut effect = AffineWarpEffect::new(AffineWarp::identity());
    let output = effect
        .build(&mut EffectContext::new(&mut graph), input)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.textures().last().unwrap().id, output);
}

#[test]
fn lens_flare_effect_declares_a_portable_shader_pass() {
    let flare = LensFlare::new(
        motionforge_algorithms::FlareSource::new(0.65, 0.35).unwrap(),
        vec![
            FlareElement::Glow {
                radius: 0.15,
                intensity: 0.8,
                color: motionforge_algorithms::FlareColor::WARM_WHITE,
            },
            FlareElement::Halo {
                inner_radius: 0.18,
                outer_radius: 0.24,
                intensity: 0.3,
                color: motionforge_algorithms::FlareColor::WARM_WHITE,
            },
        ],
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
    let mut effect = LensFlareEffect::new(flare);
    let output = effect
        .build(&mut EffectContext::new(&mut graph), input)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 1);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.lens_flare")),
        Some(LENS_FLARE_WGSL)
    );
    assert!(matches!(
        &plan.passes()[0],
        motionforge_gpu::Pass::Compute(ComputePass { reads, writes, parameters, .. })
            if reads == &vec![input] && writes == &vec![output] && parameters.len() == 528
    ));
}

#[test]
fn static_single_glow_uses_the_specialized_lens_flare_pass() {
    let source = motionforge_algorithms::FlareSource::new(0.625, 0.375).unwrap();
    let flare = LensFlare::new(
        source,
        vec![FlareElement::Glow {
            radius: 0.24,
            intensity: 0.8,
            color: motionforge_algorithms::FlareColor::WARM_WHITE,
        }],
    )
    .unwrap();
    let descriptor = TextureDesc::rgba8_2d(17, 19, TextureUsage::SAMPLED | TextureUsage::COPY_DST);

    for output_format in [
        FlareOutput::Rgba8,
        FlareOutput::Rgba16Float,
        FlareOutput::Rgba32Float,
    ] {
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor).unwrap();
        let flare = flare.clone().with_output(output_format);
        let static_output = LensFlareEffect::new(flare.clone())
            .build(&mut EffectContext::new(&mut graph), input)
            .unwrap();
        let dynamic_output = LensFlareEffect::new(flare)
            .with_animatable_source()
            .build(&mut EffectContext::new(&mut graph), input)
            .unwrap();
        assert!(graph.parameters_for_output(static_output).is_empty());
        let dynamic_parameters = graph.parameters_for_output(dynamic_output);
        assert_eq!(dynamic_parameters.len(), 2);
        assert_eq!(dynamic_parameters[0].name, "lens_flare.source.x");
        assert_eq!(dynamic_parameters[1].name, "lens_flare.source.y");
        let expected_output_descriptor = TextureDesc {
            format: output_format.pixel_format(),
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
            ..descriptor
        };
        for output in [static_output, dynamic_output] {
            assert_eq!(graph.texture_desc(output), Some(expected_output_descriptor));
        }

        let plan = graph.finish().unwrap();
        let [
            motionforge_gpu::Pass::Compute(static_pass),
            motionforge_gpu::Pass::Compute(dynamic_pass),
        ] = plan.passes()
        else {
            panic!("each Lens Flare output must have exactly one compute pass");
        };
        assert_eq!(static_pass.shader.as_str(), "motionforge.lens_flare.glow");
        assert_eq!(dynamic_pass.shader.as_str(), "motionforge.lens_flare");
        assert_eq!(
            plan.shader_source(&dynamic_pass.shader),
            Some(LENS_FLARE_WGSL)
        );
        assert_ne!(
            plan.shader_source(&static_pass.shader)
                .expect("register specialized WGSL"),
            LENS_FLARE_WGSL,
        );
        for (pass, output) in [(static_pass, static_output), (dynamic_pass, dynamic_output)] {
            assert_eq!(pass.reads, [input]);
            assert_eq!(pass.writes, [output]);
            assert_eq!(pass.workgroups, [2, 2, 1]);
        }
        assert_eq!(static_pass.label, dynamic_pass.label);
        assert_eq!(static_pass.parameters.len(), 528);
        assert_eq!(static_pass.parameters, dynamic_pass.parameters);
        let header: [f32; 4] = std::array::from_fn(|channel| {
            let byte = channel * 4;
            f32::from_ne_bytes(static_pass.parameters[byte..byte + 4].try_into().unwrap())
        });
        let extended_range = if output_format == FlareOutput::Rgba8 {
            0.0
        } else {
            1.0
        };
        assert_eq!(header, [source.x, source.y, 0.0, extended_range]);
    }
}

#[test]
fn lens_flare_single_source_uniform_keeps_source_y_and_alpha_policy_separate() {
    let source = motionforge_algorithms::FlareSource::new(0.62, 0.35).unwrap();
    let flare = LensFlare::new(
        source,
        vec![FlareElement::Glow {
            radius: 0.15,
            intensity: 0.8,
            color: motionforge_algorithms::FlareColor::WARM_WHITE,
        }],
    )
    .unwrap();

    for (use_alpha_occlusion, expected_alpha_policy) in [(false, 0.0), (true, 1.0)] {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                17,
                13,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let effect = if use_alpha_occlusion {
            let matte = graph
                .import_texture(TextureDesc::rgba8_2d(
                    17,
                    13,
                    TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ))
                .unwrap();
            let policy = FlareOcclusion::new(0.5, 0.25, FlareOcclusionChannel::Alpha).unwrap();
            LensFlareEffect::new(flare.clone()).with_occlusion_texture(matte, policy)
        } else {
            LensFlareEffect::new(flare.clone())
        };
        let mut effect = effect;
        effect
            .build(&mut EffectContext::new(&mut graph), input)
            .unwrap();
        let plan = graph.finish().unwrap();
        let motionforge_gpu::Pass::Compute(pass) = &plan.passes()[0] else {
            panic!("lens flare must compile to one compute pass");
        };
        let header: [f32; 4] = std::array::from_fn(|index| {
            let start = index * 4;
            f32::from_ne_bytes(pass.parameters[start..start + 4].try_into().unwrap())
        });

        assert_eq!(header[0], source.x, "source x must occupy header.x");
        assert_eq!(
            header[1], source.y,
            "source y must occupy header.y regardless of occlusion"
        );
        assert_eq!(
            header[2], expected_alpha_policy,
            "alpha-channel policy must occupy its independent header slot"
        );
    }
}

#[test]
fn lens_flare_batches_multiple_sources_in_one_graph_pass() {
    let flare = LensFlare::new(
        motionforge_algorithms::FlareSource::new(0.5, 0.5).unwrap(),
        vec![FlareElement::Glow {
            radius: 0.2,
            intensity: 0.5,
            color: motionforge_algorithms::FlareColor::WARM_WHITE,
        }],
    )
    .unwrap()
    .with_sources(
        motionforge_algorithms::FlareSourceSet::new(vec![
            motionforge_algorithms::FlareSource::new(0.25, 0.25).unwrap(),
            motionforge_algorithms::FlareSource::new(0.75, 0.75).unwrap(),
        ])
        .unwrap(),
    );
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut effect = LensFlareEffect::new(flare);
    let output = effect
        .build(&mut EffectContext::new(&mut graph), input)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 1);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.lens_flare.multi")),
        Some(LENS_FLARE_MULTI_WGSL)
    );
    assert!(matches!(
        &plan.passes()[0],
        motionforge_gpu::Pass::Compute(ComputePass { reads, writes, parameters, .. })
            if reads == &vec![input]
                && writes == &vec![output]
                && parameters.len() == 656
    ));
}

#[test]
fn lens_flare_composes_multi_source_occlusion_in_one_render_pass() {
    let flare = LensFlare::new(
        motionforge_algorithms::FlareSource::new(0.5, 0.5).unwrap(),
        vec![FlareElement::Glow {
            radius: 0.2,
            intensity: 0.5,
            color: motionforge_algorithms::FlareColor::WARM_WHITE,
        }],
    )
    .unwrap()
    .with_sources(
        motionforge_algorithms::FlareSourceSet::new(vec![
            motionforge_algorithms::FlareSource::new(0.25, 0.25).unwrap(),
            motionforge_algorithms::FlareSource::new(0.75, 0.75).unwrap(),
        ])
        .unwrap(),
    );
    let policy = FlareOcclusion::new(0.5, 0.25, FlareOcclusionChannel::Luminance).unwrap();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let matte = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut effect = LensFlareEffect::new(flare).with_occlusion_texture(matte, policy);
    let output = effect
        .build(&mut EffectContext::new(&mut graph), input)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 1);
    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.lens_flare.multi.occluded")),
        Some(LENS_FLARE_MULTI_OCCLUDED_WGSL)
    );
    assert!(matches!(
        &plan.passes()[0],
        motionforge_gpu::Pass::Compute(ComputePass { reads, writes, parameters, .. })
            if reads == &vec![input, matte]
                && writes == &vec![output]
                && parameters.len() == 656
    ));
}

#[test]
fn lens_flare_reduces_source_confidence_before_multi_source_rendering() {
    let flare = LensFlare::new(
        motionforge_algorithms::FlareSource::new(0.5, 0.5).unwrap(),
        vec![FlareElement::Glow {
            radius: 0.2,
            intensity: 0.5,
            color: motionforge_algorithms::FlareColor::WARM_WHITE,
        }],
    )
    .unwrap()
    .with_sources(
        motionforge_algorithms::FlareSourceSet::new(vec![
            motionforge_algorithms::FlareSource::new(0.25, 0.25).unwrap(),
            motionforge_algorithms::FlareSource::new(0.75, 0.75).unwrap(),
        ])
        .unwrap(),
    );
    let reduction = SourceConfidenceReduction::new(0.5, 0.25).unwrap();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            17,
            9,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let confidence = graph
        .import_texture(TextureDesc::rgba32_float_2d(17, 9, TextureUsage::SAMPLED))
        .unwrap();
    let mut effect =
        LensFlareEffect::new(flare).with_source_confidence_texture(confidence, reduction);
    let output = effect
        .build(&mut EffectContext::new(&mut graph), input)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 2);
    assert!(matches!(
        &plan.passes()[0],
        motionforge_gpu::Pass::Compute(ComputePass { reads, parameters, .. })
            if reads == &vec![confidence] && parameters.len() == 9 * 16
    ));
    assert!(matches!(
        &plan.passes()[1],
        motionforge_gpu::Pass::Compute(ComputePass { reads, writes, parameters, .. })
            if reads.len() == 2
                && reads[0] == input
                && writes == &vec![output]
                && parameters.len() == 656
    ));
}

#[test]
fn lens_flare_can_request_float_output_precision() {
    let flare = LensFlare::new(
        motionforge_algorithms::FlareSource::new(0.5, 0.5).unwrap(),
        vec![FlareElement::Glow {
            radius: 0.2,
            intensity: 2.0,
            color: motionforge_algorithms::FlareColor::WARM_WHITE,
        }],
    )
    .unwrap()
    .with_output(FlareOutput::Rgba32Float);
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            8,
            8,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut effect = LensFlareEffect::new(flare);
    let output = effect
        .build(&mut EffectContext::new(&mut graph), input)
        .unwrap();
    assert_eq!(
        graph.texture_desc(output).unwrap().format,
        PixelFormat::Rgba32Float
    );
}

#[test]
fn lens_flare_animation_changes_only_the_declared_frame_payload() {
    let flare = LensFlare::new(
        motionforge_algorithms::FlareSource::new(0.5, 0.5).unwrap(),
        vec![FlareElement::Glow {
            radius: 0.2,
            intensity: 1.0,
            color: motionforge_algorithms::FlareColor::WARM_WHITE,
        }],
    )
    .unwrap();
    let animation = FlareAnimation::new(7).with_shimmer(0.4, 1.0).unwrap();

    let mut first_graph = RenderGraph::new();
    let first_input = first_graph
        .import_texture(TextureDesc::rgba8_2d(
            8,
            8,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut first_effect = LensFlareEffect::new(flare.clone())
        .with_animation(animation)
        .at_frame(FlareFrame::new(0, 0.0).unwrap());
    first_effect
        .build(&mut EffectContext::new(&mut first_graph), first_input)
        .unwrap();
    let first_plan = first_graph.finish().unwrap();

    let mut second_graph = RenderGraph::new();
    let second_input = second_graph
        .import_texture(TextureDesc::rgba8_2d(
            8,
            8,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut second_effect = LensFlareEffect::new(flare)
        .with_animation(animation)
        .at_frame(FlareFrame::new(0, 0.25).unwrap());
    second_effect
        .build(&mut EffectContext::new(&mut second_graph), second_input)
        .unwrap();
    let second_plan = second_graph.finish().unwrap();

    let parameters = |plan: &motionforge_gpu::RenderPlan| match &plan.passes()[0] {
        motionforge_gpu::Pass::Compute(pass) => pass.parameters.clone(),
        _ => panic!("lens flare animation must emit a compute pass"),
    };
    assert_ne!(parameters(&first_plan), parameters(&second_plan));
}

#[test]
fn lens_flare_rejects_build_time_and_frame_scoped_animation_modes_together() {
    let flare = LensFlare::new(
        motionforge_algorithms::FlareSource::new(0.5, 0.5).unwrap(),
        vec![FlareElement::Glow {
            radius: 0.2,
            intensity: 1.0,
            color: motionforge_algorithms::FlareColor::WARM_WHITE,
        }],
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
    let mut effect = LensFlareEffect::new(flare)
        .with_animation(FlareAnimation::new(7))
        .with_animatable_source();

    let error = effect
        .build(&mut EffectContext::new(&mut graph), input)
        .unwrap_err();

    assert_eq!(error, EffectError::ConflictingFlareAnimationModes);
}

#[test]
fn lens_flare_can_read_a_graph_local_occlusion_matte() {
    let flare = LensFlare::new(
        motionforge_algorithms::FlareSource::new(0.5, 0.5).unwrap(),
        vec![FlareElement::Glow {
            radius: 0.2,
            intensity: 1.0,
            color: motionforge_algorithms::FlareColor::WARM_WHITE,
        }],
    )
    .unwrap();
    let policy = FlareOcclusion::new(0.5, 0.25, FlareOcclusionChannel::Luminance).unwrap();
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
    let mut effect = LensFlareEffect::new(flare).with_occlusion_texture(matte, policy);
    let output = effect
        .build(&mut EffectContext::new(&mut graph), input)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(
        plan.shader_source(&ShaderId::new("motionforge.lens_flare.occluded")),
        Some(motionforge_algorithms::LENS_FLARE_OCCLUDED_WGSL)
    );
    assert!(matches!(
        &plan.passes()[0],
        motionforge_gpu::Pass::Compute(ComputePass { reads, writes, parameters, .. })
            if reads == &vec![input, matte]
                && writes == &vec![output]
                && parameters.len() == 544
    ));
}

#[test]
fn projective_warp_effect_builds_a_graph_pass() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let mut effect = ProjectiveWarpEffect::new(ProjectiveWarp::identity());
    let output = effect
        .build(&mut EffectContext::new(&mut graph), input)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.textures().last().unwrap().id, output);
}

#[test]
fn portable_shader_effect_preserves_semantic_image_metadata() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_image(motionforge_core::ImageDesc::rgba8_color(16, 16).unwrap())
        .unwrap();
    let mut effect = ShaderEffect::new(
        "metadata-preserving-test",
        "@compute @workgroup_size(1) fn main() {}",
    )
    .with_parameters(vec![1])
    .with_workgroup_size([1, 1, 1]);
    let output = effect
        .build(&mut EffectContext::new(&mut graph), input)
        .unwrap();
    let input_image = graph.image_desc(input).unwrap();
    let output_image = graph.image_desc(output).unwrap();
    assert_eq!(output_image.kind, input_image.kind);
    assert_eq!(output_image.color, input_image.color);
    assert_eq!(output_image.channels, input_image.channels);
    assert_eq!(output_image.texture.extent, input_image.texture.extent);
}

#[test]
fn temporal_blend_requires_history_and_declares_one_frame_of_state() {
    let effect = TemporalBlendEffect::new(TemporalBlend::new(0.5).unwrap());
    assert_eq!(
        effect.temporal_requirements(),
        TemporalRequirements::new(1, 0, 0, DiscontinuityPolicy::ResetHistory)
    );

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let error = TemporalBlendEffect::new(TemporalBlend::new(0.5).unwrap())
        .build(&mut EffectContext::new(&mut graph), input)
        .unwrap_err();
    assert_eq!(error, EffectError::MissingHistory);
}

#[test]
fn temporal_blend_builds_a_pass_with_history_input() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let history = graph
        .import_history_texture(TextureDesc::rgba8_2d(16, 16, TextureUsage::SAMPLED))
        .unwrap();
    let mut chain = EffectChain::new();
    chain.push(TemporalBlendEffect::new(TemporalBlend::new(0.5).unwrap()));

    let output = chain
        .build_with_history(&mut graph, input, history)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.history_textures(), &[history]);
    assert_eq!(plan.passes().len(), 1);
    assert!(matches!(
        &plan.passes()[0],
        motionforge_gpu::Pass::Compute(pass)
            if pass.reads == vec![input, history] && pass.writes == vec![output]
    ));
}

#[test]
fn temporal_blend_rejects_mismatched_history_during_graph_build() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let history = graph
        .import_history_texture(TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED))
        .unwrap();
    let mut effect = TemporalBlendEffect::new(TemporalBlend::new(0.5).unwrap());
    let error = effect
        .build(
            &mut EffectContext::new(&mut graph).with_history_texture(history),
            input,
        )
        .unwrap_err();
    assert!(matches!(error, EffectError::HistoryMismatch { .. }));
}

#[test]
fn blend_effect_composes_two_layer_inputs_without_backend_types() {
    let mut graph = RenderGraph::new();
    let background = graph
        .import_texture(TextureDesc::rgba8_2d(
            16,
            16,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let foreground = graph
        .import_texture(TextureDesc::rgba8_2d(16, 16, TextureUsage::SAMPLED))
        .unwrap();
    let mut effect = BlendEffect::new(Blend::new(BlendMode::Screen, 0.75).unwrap());
    let output = effect
        .build_layers(&mut EffectContext::new(&mut graph), background, foreground)
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 1);
    assert!(
        matches!(
            &plan.passes()[0],
            motionforge_gpu::Pass::Compute(pass)
                if pass.reads == vec![background, foreground, foreground]
                    && pass.writes == vec![output]
        ),
        "unexpected Blend pass resources: {:#?}",
        plan.passes()[0]
    );
}
