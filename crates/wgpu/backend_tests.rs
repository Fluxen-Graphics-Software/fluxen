use super::*;
use crate::{
    BufferReadback, StorageBufferBinding, StorageBufferDescriptor, StorageBufferUsage,
    StorageComputePass,
};
use motionforge_algorithms::{
    AffineWarp, AutoLevelsGpuConfig, BLEND_WGSL, BRIGHTNESS_CONTRAST_WGSL, BilinearTranslationWarp,
    BinaryMorphologyConfig, Blend, BlendMode, COLOR_GRADE_LUT_WGSL, COLOR_GRADE_WGSL, ColorGrade,
    Complex32, DenseOpticalFlow, EXPOSURE_WGSL, EqualizationConfig, Exposure, Fft2d, FocusStack,
    GAMMA_WGSL, Gamma, GaussianBlur, GpuStatisticsGraphBuilder, GpuWatershedConfig,
    GrayscaleMorphologyConfig, HUE_ROTATE_WGSL, HistogramAlphaPolicy, LENS_FLARE_MULTI_WGSL,
    LENS_FLARE_WGSL, LEVELS_WGSL, LIFT_GAMMA_GAIN_WGSL, LUMINANCE_SOURCE_REDUCTION_WGSL,
    LUMINANCE_SOURCE_WGSL, LUT3D_WGSL, Lut3d, MorphologyConfig, MorphologyOperation,
    MorphologyRadius, MorphologyTransform, PanoramaError, PanoramaGridAlignment,
    PanoramaRegistration, PanoramaStitch, PhaseCorrelation, ProjectiveWarp, SATURATION_WGSL,
    SHARPEN_WGSL, Sharpen, SimilarityRegistration, SimilarityRegistrationConfig, TranslationWarp,
    VIBRANCE_WGSL, WHITE_BALANCE_WGSL, auto_levels_rgba8, black_hat_rgba8, blend_rgba8, blur_rgba8,
    closing_rgba8, dilate_rgba8, equalize_rgb_rgba8, erode_rgba8, exposure_rgba8, fft_2d,
    focus_stack_rgba8, morphological_gradient_rgba8, opening_rgba8, phase_correlate_rgba8,
    resize_rgba8, stitch_panorama_grid_rgba8, stitch_panorama_rgba8, top_hat_rgba8,
    translation_from_correlation_surface, warp_rgba8_affine, warp_rgba8_affine_to_extent,
    warp_rgba8_bilinear_translation, warp_rgba8_projective, warp_rgba8_translation,
};
use motionforge_core::{
    AlphaMode, BorderPolicy, ColorMetadata, ColorSpace, DiscontinuityPolicy, Extent, FrameDesc,
    Roi, ScalarType, TensorLayout, TextureDesc, TextureUsage, TileShape, Timestamp,
};
use motionforge_gpu::{
    Access, AllocationCapability, AllocationCapabilityUnavailable, Backend, BufferBinding,
    BufferComputePass, BufferDesc, BufferUsage, ComputePass, Executor, ExternalInferencePass,
    ExternalOperationIdentity, ExternalPassExecutor, ExternalResourceLease, ExternalTensorBinding,
    GraphParameterSnapshot, GraphParameterUpdate, GraphParameterValue, IndirectBufferComputePass,
    IndirectDispatch, InferencePlacement, PlanStep, ProviderKind, ProviderPolicy, RenderGraph,
    ReportValue, SegmentedEvent, SegmentedExecutor, ShaderId, SubmissionStatus,
    TensorConversionKind, TensorConversionPass, TensorConversionPlacement, TensorDescriptor,
    TensorMemory, TensorResource, TensorShape, TileExecutionError,
};

fn active_graph_buffer_count(backend: &WgpuBackend) -> usize {
    backend
        .frames
        .values()
        .map(|resources| resources.buffers.len())
        .sum()
}

#[test]
fn direct_texture_readback_uses_backend_owned_copy_source_usage() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
            panic!("MOTIONFORGE_REQUIRE_GPU=1 requires wgpu: {error}");
        }
        Err(error) => {
            eprintln!("skipping direct readback backend capability: {error}");
            return;
        }
    };
    let descriptor = TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let mut graph = RenderGraph::new();
    let texture = graph.import_texture(descriptor).unwrap();
    graph.add_upload(texture, vec![0, 0, 0, 255]).unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut encoder = backend.begin_frame(&frame).unwrap();
    backend.execute_plan(&plan, &mut encoder).unwrap();
    let submission = backend.submit(encoder).unwrap();

    let mut readback = backend
        .begin_readback_for_submission(&submission, texture, 1, 1)
        .expect("backend-owned COPY_SRC usage supports direct readback");
    let mut pixels = Vec::new();
    while !backend
        .poll_readback_into(&mut readback, &mut pixels)
        .expect("poll direct readback")
    {}
    assert_eq!(pixels, [0, 0, 0, 255]);
}

#[test]
fn regional_texture_readback_returns_tightly_packed_non_origin_pixels() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
            panic!("MOTIONFORGE_REQUIRE_GPU=1 requires wgpu: {error}");
        }
        Err(error) => {
            eprintln!("skipping regional texture readback: {error}");
            return;
        }
    };
    let descriptor = TextureDesc::rgba8_2d(17, 13, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let pixels = (0..13_u8)
        .flat_map(|y| (0..17_u8).flat_map(move |x| [x, y, x.wrapping_add(y), 255]))
        .collect::<Vec<_>>();
    let mut graph = RenderGraph::new();
    let texture = graph.import_texture(descriptor).unwrap();
    graph.add_upload(texture, pixels.clone()).unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let region = Roi::new(5, 3, 7, 5).unwrap();
    let invalid_region = Roi::new(14, 10, 8, 6).unwrap();
    let invalid_result = backend.execute_with_output_readbacks(
        &frame,
        &plan,
        &[OutputReadbackRequest::TextureRegion {
            texture,
            width: 17,
            height: 13,
            region: invalid_region,
        }],
    );
    assert!(matches!(
        invalid_result,
        Err(WgpuBackendError::ReadbackRegionOutOfBounds {
            texture: error_texture,
            region,
            source_extent: Extent { width: 17, height: 13, depth: 1 },
        }) if error_texture == texture && region == invalid_region
    ));

    let edge_region = Roi::new(16, 12, 1, 1).unwrap();
    let (_submission, mut tickets) = backend
        .execute_with_output_readbacks(
            &frame,
            &plan,
            &[
                OutputReadbackRequest::TextureRegion {
                    texture,
                    width: 17,
                    height: 13,
                    region,
                },
                OutputReadbackRequest::TextureRegion {
                    texture,
                    width: 17,
                    height: 13,
                    region: edge_region,
                },
                OutputReadbackRequest::Texture {
                    texture,
                    width: 17,
                    height: 13,
                },
            ],
        )
        .expect("regional readback submits");
    let mut outputs = (0..tickets.len()).map(|_| None).collect::<Vec<_>>();
    while outputs.iter().any(Option::is_none) {
        for (index, ticket) in tickets.iter_mut().enumerate() {
            if outputs[index].is_none() {
                outputs[index] = backend
                    .poll_output_readback(ticket)
                    .expect("poll regional readback");
            }
        }
        std::thread::yield_now();
    }
    let OutputReadback::TextureRegion(actual) = outputs[0].take().unwrap() else {
        panic!("regional request returned a full-frame or non-texture output");
    };
    let source_pixels = &pixels;
    let expected = (3..8_u32)
        .flat_map(move |y| {
            (5..12_u32).flat_map(move |x| {
                let start = ((y * 17 + x) * 4) as usize;
                source_pixels[start..start + 4].iter().copied()
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(actual.len(), 7 * 5 * 4);
    assert_eq!(actual, expected);
    let OutputReadback::TextureRegion(edge_actual) = outputs[1].take().unwrap() else {
        panic!("1x1 regional request returned a full-frame or non-texture output");
    };
    assert_eq!(edge_actual, [16, 12, 28, 255]);
    let OutputReadback::Texture(full_frame) = outputs[2].take().unwrap() else {
        panic!("full-frame request returned a regional or non-texture output");
    };
    assert_eq!(full_frame, pixels);
}

#[test]
fn frame_parameter_updates_change_uniform_values_without_rebuilding_pipeline() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
            panic!("MOTIONFORGE_REQUIRE_GPU=1 requires wgpu: {error}");
        }
        Err(error) => {
            eprintln!("SKIP frame parameter backend test: no wgpu adapter: {error}");
            return;
        }
    };
    let adapter_info = backend.context.adapter().get_info();
    eprintln!(
        "frame parameter adapter: {} ({:?}), driver {}",
        adapter_info.name, adapter_info.backend, adapter_info.driver
    );
    let pixels = [20, 40, 60, 77];
    let descriptor = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::STORAGE,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    graph.add_upload(input, pixels.to_vec()).unwrap();
    let output = graph.create_texture(descriptor).unwrap();
    let shader = ShaderId::new("motionforge.exposure");
    graph.register_wgsl(shader.clone(), EXPOSURE_WGSL).unwrap();
    let pass = graph
        .add_compute_pass(ComputePass {
            label: "frame parameter exposure".into(),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: [0.0_f32, 0.0, 0.0, 0.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect(),
        })
        .unwrap();
    let parameter = graph
        .register_f32_parameter(pass, "exposure.stops", 0, -32.0, 32.0, "stops")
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

    for stops in [1.0_f32, -1.0] {
        let snapshot = GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
            parameter,
            GraphParameterValue::F32(stops),
        )])
        .unwrap();
        let (mut submission, mut readback) = backend
            .execute_with_readback_and_parameters(&frame, &plan, output, 1, 1, snapshot)
            .unwrap();
        let mut actual = Vec::new();
        while !backend
            .poll_readback_into(&mut readback, &mut actual)
            .unwrap()
        {
            std::thread::yield_now();
        }
        let expected = motionforge_algorithms::exposure_rgba8(
            &pixels,
            1,
            1,
            motionforge_algorithms::Exposure::new(stops).unwrap(),
        )
        .unwrap();
        assert_eq!(actual, expected, "exposure output for {stops} stops");
        while backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
            std::thread::yield_now();
        }
        assert_eq!(
            backend.pipelines.len(),
            1,
            "uniform changes reuse the pipeline"
        );
    }
}

fn capability_preflight_resource_state(
    backend: &WgpuBackend,
) -> (AllocationReport, usize, usize, usize, usize, usize, usize) {
    (
        Backend::allocation_report(backend),
        backend.frames.len(),
        backend.texture_count(),
        active_graph_buffer_count(backend),
        backend.pooled_texture_count(),
        backend.pooled_parameter_buffer_count(),
        backend.pooled_storage_buffer_count(),
    )
}

fn capability_preflight_plan(texture: TextureDesc, workgroups: [u32; 3]) -> RenderPlan {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(texture).unwrap();
    let output = graph.create_texture(texture).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "capability preflight".into(),
            shader: ShaderId::new("test.capability-preflight"),
            reads: vec![input],
            writes: vec![output],
            workgroups,
            parameters: Vec::new(),
        })
        .unwrap();
    graph.finish().unwrap()
}
use std::process::Command;

#[test]
fn executes_graph_storage_buffer_pass_and_reads_back_in_one_submission() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping graph storage execution validation: {error}");
            return;
        }
    };
    let input = (0_u32..37).collect::<Vec<_>>();
    let mut graph = RenderGraph::new();
    let input_buffer = graph
        .create_buffer(BufferDesc::new(
            37 * 4,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .unwrap();
    let output_buffer = graph
        .create_buffer(BufferDesc::new(
            37 * 4,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph
        .add_buffer_upload(input_buffer, as_bytes(&input))
        .unwrap();
    let shader = ShaderId::new("motionforge.test.graph-buffer-double");
    graph
        .register_wgsl(
            shader.clone(),
            r#"
@group(0) @binding(0) var<storage, read> input_values: array<u32>;
@group(0) @binding(1) var<storage, read_write> output_values: array<u32>;
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < 37u) {
        output_values[id.x] = input_values[id.x] * 2u;
    }
}
"#,
        )
        .unwrap();
    graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "graph buffer double".into(),
            shader,
            reads: vec![input_buffer],
            writes: vec![output_buffer],
            bindings: vec![
                BufferBinding::storage(0, input_buffer, Access::Read),
                BufferBinding::storage(1, output_buffer, Access::Write),
            ],
            workgroups: [3, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let (mut submission, mut ticket) = backend
        .execute_with_buffer_readback(&frame, &plan, output_buffer, 0..(37 * 4))
        .unwrap();
    let values = loop {
        if let Some(readback) = backend.poll_buffer_readback(&mut ticket).unwrap() {
            break readback.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(
        values,
        input.iter().map(|value| value * 2).collect::<Vec<_>>()
    );
    assert_eq!(
        backend.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
    let first_report = Backend::allocation_report(&backend);
    assert_eq!(
        first_report.physical_resource_reuse,
        ReportValue::Available(0)
    );
    assert_eq!(
        first_report.physical_memory_reuse,
        ReportValue::Unavailable(motionforge_gpu::ReportUnavailable::Unsupported)
    );

    let (mut second_submission, mut second_ticket) = backend
        .execute_with_buffer_readback(&frame, &plan, output_buffer, 0..(37 * 4))
        .unwrap();
    let second_values = loop {
        if let Some(readback) = backend.poll_buffer_readback(&mut second_ticket).unwrap() {
            break readback.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(
        second_values,
        input.iter().map(|value| value * 2).collect::<Vec<_>>()
    );
    assert_eq!(
        backend.poll_submission(&mut second_submission).unwrap(),
        SubmissionStatus::Ready
    );
    let second_report = Backend::allocation_report(&backend);
    assert!(
        matches!(second_report.physical_resource_reuse, ReportValue::Available(value) if value >= 2),
        "the second graph-buffer frame must reuse pooled handles: {second_report:?}"
    );
    assert_eq!(
        second_report.physical_memory_reuse,
        ReportValue::Unavailable(motionforge_gpu::ReportUnavailable::Unsupported)
    );
}

#[test]
fn executes_gpu_generated_indirect_dispatch_and_reads_partial_workgroup_output() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping indirect dispatch execution validation: {error}");
            return;
        }
    };
    let mut graph = RenderGraph::new();
    let arguments = graph
        .create_buffer(BufferDesc::new(
            16,
            BufferUsage::STORAGE | BufferUsage::INDIRECT | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    let output = graph
        .create_buffer(BufferDesc::new(
            7 * 4,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    let argument_shader = ShaderId::new("motionforge.test.write-indirect-args");
    graph
        .register_wgsl(
            argument_shader.clone(),
            r#"
@group(0) @binding(0) var<storage, read_write> arguments: array<u32>;
@compute @workgroup_size(1)
fn main() {
    arguments[0] = 0u;
    arguments[1] = 2u;
    arguments[2] = 1u;
    arguments[3] = 1u;
}
"#,
        )
        .unwrap();
    graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "write indirect arguments".into(),
            shader: argument_shader,
            reads: vec![],
            writes: vec![arguments],
            bindings: vec![BufferBinding::storage(0, arguments, Access::Write)],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let output_shader = ShaderId::new("motionforge.test.indirect-fill");
    graph
        .register_wgsl(
            output_shader.clone(),
            r#"
@group(0) @binding(0) var<storage, read_write> output: array<u32>;
@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < 7u) {
        output[id.x] = id.x + 10u;
    }
}
"#,
        )
        .unwrap();
    graph
        .add_indirect_buffer_compute_pass(IndirectBufferComputePass {
            label: "indirect fill partial workgroup".into(),
            shader: output_shader,
            reads: vec![],
            writes: vec![output],
            bindings: vec![BufferBinding::storage(0, output, Access::Write)],
            dispatch: IndirectDispatch {
                buffer: arguments,
                offset: 4,
            },
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let (mut submission, mut ticket) = backend
        .execute_with_buffer_readback(&frame, &plan, output, 0..(7 * 4))
        .unwrap();
    let values = loop {
        if let Some(readback) = backend.poll_buffer_readback(&mut ticket).unwrap() {
            break readback.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };

    assert_eq!(values, (10..17).collect::<Vec<_>>());
    assert_eq!(
        backend.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
}

#[test]
fn storage_buffer_descriptor_and_capabilities_are_explicit() {
    let descriptor = StorageBufferDescriptor::storage(148);
    assert_eq!(descriptor.size, 148);
    assert!(descriptor.usage.contains(StorageBufferUsage::STORAGE));

    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping storage capability validation: {error}");
            return;
        }
    };
    let capabilities = backend.storage_capabilities();
    assert!(capabilities.supports_storage_buffers);
    assert!(capabilities.max_storage_buffer_size >= 148);
}

#[test]
fn graph_storage_buffer_above_adapter_limit_returns_typed_error() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping graph storage limit validation: {error}");
            return;
        }
    };
    let maximum = backend.storage_capabilities().max_storage_buffer_size;
    let size = maximum + 4;
    assert!(matches!(
        backend.create_graph_buffer(BufferDesc::new(size, BufferUsage::STORAGE)),
        Err(WgpuBackendError::StorageBufferTooLarge {
            size: actual,
            maximum: actual_maximum
        }) if actual == size && actual_maximum == maximum
    ));
}

#[test]
fn graph_texture_above_adapter_dimension_limit_returns_typed_error() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping graph texture extent validation: {error}");
            return;
        }
    };
    let maximum = backend.context.device().limits().max_texture_dimension_2d;
    let requested = maximum + 1;
    let descriptor = TextureDesc::rgba8_2d(requested, 1, TextureUsage::SAMPLED);

    assert!(matches!(
        backend.create_texture(descriptor),
        Err(WgpuBackendError::TextureTooLarge { .. })
    ));
}

#[test]
fn graph_dispatch_above_adapter_limit_fails_before_texture_allocation() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping graph dispatch limit validation: {error}");
            return;
        }
    };
    let maximum = backend
        .context
        .device()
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
        .add_compute_pass(ComputePass {
            label: "over-limit dispatch".into(),
            shader: ShaderId::new("test.dispatch-limit"),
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
    let mut encoder = backend.begin_frame(&frame).unwrap();

    assert!(matches!(
        backend.execute_plan(&plan, &mut encoder),
        Err(WgpuBackendError::WorkgroupsTooLarge {
            axis: 0,
            requested,
            maximum: actual_maximum,
            ..
        }) if requested == maximum + 1 && actual_maximum == maximum
    ));
    assert_eq!(backend.texture_count(), 0);
    assert_eq!(backend.pooled_texture_count(), 0);
    assert_eq!(active_graph_buffer_count(&backend), 0);
}

#[test]
fn plan_capability_preflight_rejects_adapter_limits_without_resource_side_effects() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping plan capability preflight validation: {error}");
            return;
        }
    };
    let limits = backend.context.device().limits();
    let small = TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::STORAGE);
    let cases = [
        (
            capability_preflight_plan(
                TextureDesc::rgba8_2d(
                    limits.max_texture_dimension_2d + 1,
                    1,
                    TextureUsage::SAMPLED | TextureUsage::STORAGE,
                ),
                [1, 1, 1],
            ),
            "oversized texture descriptor",
        ),
        (
            capability_preflight_plan(
                small,
                [limits.max_compute_workgroups_per_dimension + 1, 1, 1],
            ),
            "oversized workgroup count",
        ),
    ];

    for (plan, case) in cases {
        let before = capability_preflight_resource_state(&backend);
        let error = backend.preflight_plan_capabilities(&plan).expect_err(case);
        assert!(
            matches!(
                error,
                WgpuBackendError::TextureTooLarge { .. }
                    | WgpuBackendError::WorkgroupsTooLarge { .. }
            ),
            "{case} must return a typed device capability error, got {error:?}"
        );
        assert_eq!(
            capability_preflight_resource_state(&backend),
            before,
            "{case} preflight must not change reports, frames, active resources, or pools"
        );
    }
}

#[test]
fn valid_plan_capability_preflight_passes_without_allocating_or_submitting() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping valid plan capability preflight validation: {error}");
            return;
        }
    };
    let texture = TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::STORAGE);
    let plan = capability_preflight_plan(texture, [1, 1, 1]);
    let before = capability_preflight_resource_state(&backend);

    backend.preflight_plan_capabilities(&plan).unwrap();

    assert_eq!(
        capability_preflight_resource_state(&backend),
        before,
        "valid preflight must not allocate resources, create a frame, or submit work"
    );
}

#[test]
fn graph_texture_descriptor_failure_precedes_every_texture_allocation() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping graph texture preflight validation: {error}");
            return;
        }
    };
    let maximum = backend.context.device().limits().max_texture_dimension_2d;
    let small = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::STORAGE,
    );
    let oversized = TextureDesc::rgba8_2d(
        maximum + 1,
        1,
        TextureUsage::SAMPLED | TextureUsage::STORAGE,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(small).unwrap();
    graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
    let output = graph.create_texture(oversized).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "oversized output descriptor".into(),
            shader: ShaderId::new("test.preflight-oversized-texture"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: small,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut encoder = backend.begin_frame(&frame).unwrap();

    assert!(matches!(
        backend.execute_plan(&plan, &mut encoder),
        Err(WgpuBackendError::TextureTooLarge { requested, .. })
            if requested.width == maximum + 1
    ));
    assert_eq!(backend.texture_count(), 0);
    assert_eq!(backend.pooled_texture_count(), 0);
    assert_eq!(active_graph_buffer_count(&backend), 0);
}

#[test]
fn graph_buffer_descriptor_failure_precedes_every_texture_allocation() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping graph buffer preflight validation: {error}");
            return;
        }
    };
    let maximum = backend.storage_capabilities().max_storage_buffer_size;
    let texture_desc = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::STORAGE,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(texture_desc).unwrap();
    graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
    let oversized = graph
        .create_buffer(BufferDesc::new(maximum + 1, BufferUsage::STORAGE))
        .unwrap();
    graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "oversized graph buffer descriptor".into(),
            shader: ShaderId::new("test.preflight-oversized-buffer"),
            reads: Vec::new(),
            writes: vec![oversized],
            bindings: vec![BufferBinding::storage(0, oversized, Access::Write)],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: texture_desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut encoder = backend.begin_frame(&frame).unwrap();

    assert!(matches!(
        backend.execute_plan(&plan, &mut encoder),
        Err(WgpuBackendError::StorageBufferTooLarge { size, maximum: actual_maximum })
            if size == maximum + 1 && actual_maximum == maximum
    ));
    assert_eq!(backend.texture_count(), 0);
    assert_eq!(backend.pooled_texture_count(), 0);
    assert_eq!(active_graph_buffer_count(&backend), 0);
}

#[test]
fn graph_storage_binding_count_is_rejected_before_resource_allocation() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping graph storage binding preflight validation: {error}");
            return;
        }
    };
    let maximum = backend
        .context
        .device()
        .limits()
        .max_storage_buffers_per_shader_stage;
    let texture_desc = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::STORAGE,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(texture_desc).unwrap();
    graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
    let mut bindings = Vec::new();
    let mut reads = Vec::new();
    for slot in 0..=maximum {
        let buffer = graph
            .create_buffer(BufferDesc::new(
                4,
                BufferUsage::STORAGE | BufferUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_buffer_upload(buffer, vec![0; 4]).unwrap();
        reads.push(buffer);
        bindings.push(BufferBinding::storage(slot, buffer, Access::Read));
    }
    graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "over-limit storage bindings".into(),
            shader: ShaderId::new("test.preflight-storage-binding-count"),
            reads,
            writes: Vec::new(),
            bindings,
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: texture_desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut encoder = backend.begin_frame(&frame).unwrap();

    assert!(matches!(
        backend.execute_plan(&plan, &mut encoder),
        Err(WgpuBackendError::StorageBindingsTooLarge {
            requested,
            maximum: actual_maximum,
            ..
        }) if requested == maximum as usize + 1 && actual_maximum == maximum
    ));
    assert_eq!(backend.texture_count(), 0);
    assert_eq!(backend.pooled_texture_count(), 0);
    assert_eq!(active_graph_buffer_count(&backend), 0);
}

fn execute_upload_only_plan_and_wait(backend: &mut WgpuBackend) {
    let image = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    graph.add_upload(input, vec![12, 34, 56, 255]).unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut encoder = backend.begin_frame(&frame).unwrap();
    backend.execute_plan(&plan, &mut encoder).unwrap();
    let mut submission = backend.submit(encoder).unwrap();
    while backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
        std::thread::yield_now();
    }
}

#[test]
fn idle_pool_budget_retains_a_texture_that_fits_exactly() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping idle-pool exact-budget validation: {error}");
            return;
        }
    };
    let image = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    );
    let exact_bytes = image.byte_size().unwrap() as u64;
    backend.set_idle_pool_budget_bytes(Some(exact_bytes));

    execute_upload_only_plan_and_wait(&mut backend);

    assert_eq!(backend.pooled_texture_count(), 1);
    assert_eq!(backend.known_idle_pool_payload_bytes(), exact_bytes);
}

#[test]
fn idle_pool_budget_drops_a_texture_that_exceeds_the_remaining_bytes() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping idle-pool over-budget validation: {error}");
            return;
        }
    };
    let image = TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let texture_bytes = image.byte_size().unwrap() as u64;
    backend.set_idle_pool_budget_bytes(Some(texture_bytes - 1));

    execute_upload_only_plan_and_wait(&mut backend);

    assert_eq!(backend.pooled_texture_count(), 0);
    assert_eq!(backend.known_idle_pool_payload_bytes(), 0);
}

#[test]
fn lowering_idle_pool_budget_drops_existing_idle_resources() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping idle-pool budget reduction validation: {error}");
            return;
        }
    };
    let image = TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let texture_bytes = image.byte_size().unwrap() as u64;
    let storage_descriptor = StorageBufferDescriptor::storage(8);

    execute_upload_only_plan_and_wait(&mut backend);
    let storage = backend.create_storage_buffer(storage_descriptor).unwrap();
    backend.recycle_storage_buffer(storage).unwrap();
    let idle_bytes = texture_bytes + storage_descriptor.size;
    assert_eq!(backend.known_idle_pool_payload_bytes(), idle_bytes);
    assert_eq!(backend.pooled_texture_count(), 1);
    assert_eq!(backend.pooled_storage_buffer_count(), 1);

    backend.set_idle_pool_budget_bytes(Some(idle_bytes - 1));

    assert_eq!(backend.known_idle_pool_payload_bytes(), 0);
    assert_eq!(backend.pooled_texture_count(), 0);
    assert_eq!(backend.pooled_storage_buffer_count(), 0);
}

#[test]
fn idle_pool_budget_counts_recycled_storage_buffers_and_drops_overflow() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping storage idle-pool budget validation: {error}");
            return;
        }
    };
    let descriptor = StorageBufferDescriptor::storage(256);
    backend.set_idle_pool_budget_bytes(Some(256));
    let first = backend.create_storage_buffer(descriptor).unwrap();
    let second = backend.create_storage_buffer(descriptor).unwrap();

    backend.recycle_storage_buffer(first).unwrap();
    backend.recycle_storage_buffer(second).unwrap();

    assert_eq!(backend.pooled_storage_buffer_count(), 1);
    assert_eq!(backend.known_idle_pool_payload_bytes(), 256);
}

#[test]
fn idle_pool_budget_counts_completed_graph_buffers_and_drops_overflow() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping graph-buffer idle-pool budget validation: {error}");
            return;
        }
    };
    backend.set_idle_pool_budget_bytes(Some(256));
    let mut graph = RenderGraph::new();
    let first = graph
        .create_buffer(BufferDesc::new(
            256,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .unwrap();
    let second = graph
        .create_buffer(BufferDesc::new(
            256,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_buffer_upload(first, vec![1; 256]).unwrap();
    graph.add_buffer_upload(second, vec![2; 256]).unwrap();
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
    let mut encoder = backend.begin_frame(&frame).unwrap();
    backend.execute_plan(&plan, &mut encoder).unwrap();
    let mut submission = backend.submit(encoder).unwrap();
    while backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
        std::thread::yield_now();
    }

    assert_eq!(backend.known_idle_pool_payload_bytes(), 256);
}

#[test]
fn idle_pool_budget_counts_uniform_parameter_buffers() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping uniform idle-pool budget validation: {error}");
            return;
        }
    };
    let desc = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::STORAGE,
    );
    backend.set_idle_pool_budget_bytes(Some(24));
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, vec![16, 32, 48, 255]).unwrap();
    let output = graph.create_texture(desc).unwrap();
    let shader = ShaderId::new("motionforge.exposure");
    graph.register_wgsl(shader.clone(), EXPOSURE_WGSL).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "budgeted uniform parameters".into(),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: [0.0_f32, 0.0, 0.0, 0.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect(),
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
    let mut encoder = backend.begin_frame(&frame).unwrap();
    backend.execute_plan(&plan, &mut encoder).unwrap();
    let mut submission = backend.submit(encoder).unwrap();
    while backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
        std::thread::yield_now();
    }

    assert_eq!(backend.known_idle_pool_payload_bytes(), 24);
}

#[test]
fn idle_pool_budget_counts_storage_readback_staging_buffers() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping storage readback idle-pool budget validation: {error}");
            return;
        }
    };
    backend.set_idle_pool_budget_bytes(Some(8));
    let mut graph = RenderGraph::new();
    let buffer = graph
        .create_buffer(BufferDesc::new(
            4,
            BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph.add_buffer_upload(buffer, vec![1, 2, 3, 4]).unwrap();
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
    let (mut submission, mut readback) = backend
        .execute_with_buffer_readback(&frame, &plan, buffer, 0..4)
        .unwrap();
    let mut result = None;
    let mut submission_ready = false;
    while result.is_none() || !submission_ready {
        if result.is_none() {
            result = backend.poll_buffer_readback(&mut readback).unwrap();
        }
        if !submission_ready {
            submission_ready =
                backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Ready;
        }
        if result.is_none() || !submission_ready {
            std::thread::yield_now();
        }
    }
    assert_eq!(result.unwrap().as_bytes(), &[1, 2, 3, 4]);

    assert_eq!(backend.known_idle_pool_payload_bytes(), 8);
}

#[test]
fn idle_pool_budget_counts_texture_readback_staging_buffers() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping texture readback idle-pool budget validation: {error}");
            return;
        }
    };
    let image = TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let texture_bytes = image.byte_size().unwrap() as u64;
    let staging_bytes = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    backend.set_idle_pool_budget_bytes(Some(texture_bytes + staging_bytes));
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    graph.add_upload(input, vec![9, 8, 7, 255]).unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut encoder = backend.begin_frame(&frame).unwrap();
    backend.execute_plan(&plan, &mut encoder).unwrap();
    let mut submission = backend.submit(encoder).unwrap();
    let mut readback = backend
        .begin_readback_for_submission(&submission, input, 1, 1)
        .unwrap();
    let mut output = Vec::new();
    while !backend
        .poll_readback_into(&mut readback, &mut output)
        .unwrap()
    {
        std::thread::yield_now();
    }
    assert_eq!(output, [9, 8, 7, 255]);
    while backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
        std::thread::yield_now();
    }

    assert_eq!(
        backend.known_idle_pool_payload_bytes(),
        texture_bytes + staging_bytes
    );
}

#[test]
fn lowering_idle_pool_budget_does_not_invalidate_pending_readback_tickets() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping active readback idle-pool budget validation: {error}");
            return;
        }
    };
    let image = TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    backend.set_idle_pool_budget_bytes(Some(4));
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    graph.add_upload(input, vec![42, 24, 12, 255]).unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut encoder = backend.begin_frame(&frame).unwrap();
    backend.execute_plan(&plan, &mut encoder).unwrap();
    let mut submission = backend.submit(encoder).unwrap();
    let mut readback = backend
        .begin_readback_for_submission(&submission, input, 1, 1)
        .unwrap();

    backend.set_idle_pool_budget_bytes(Some(0));
    let mut output = Vec::new();
    while !backend
        .poll_readback_into(&mut readback, &mut output)
        .unwrap()
    {
        std::thread::yield_now();
    }
    while backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
        std::thread::yield_now();
    }

    assert_eq!(output, [42, 24, 12, 255]);
    assert_eq!(backend.known_idle_pool_payload_bytes(), 0);
}

#[test]
fn storage_rgba8_histogram_matches_the_cpu_reference() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping storage histogram validation: {error}");
            return;
        }
    };
    let pixels = [
        0_u8, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 255, 0, 255, 0, 255,
    ];
    let histogram = backend.histogram_rgba8(&pixels).unwrap();
    assert_eq!(histogram.iter().sum::<u32>(), 4);
    assert_eq!(histogram[0], 1);
    assert_eq!(histogram[76], 1);
    assert_eq!(histogram[149], 1);
    assert_eq!(histogram[255], 1);
}

#[test]
fn watershed_report_labels_stop_at_the_configured_budget() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping watershed budget boundary validation: {error}");
            return;
        }
    };
    let config = GpuWatershedConfig::new(3, 1, 1).unwrap();
    let labels = backend
        .create_storage_buffer(StorageBufferDescriptor {
            size: 12,
            usage: StorageBufferUsage::STORAGE
                .union(StorageBufferUsage::COPY_DST)
                .union(StorageBufferUsage::COPY_SRC),
        })
        .unwrap();
    let foreground = backend
        .create_storage_buffer(StorageBufferDescriptor::storage_with_copy_dst(12))
        .unwrap();
    let dimensions = backend
        .create_storage_buffer(StorageBufferDescriptor::storage_with_copy_dst(12))
        .unwrap();
    backend
        .write_storage_buffer(&labels, &as_bytes(&[1, u32::MAX, u32::MAX]))
        .unwrap();
    backend
        .write_storage_buffer(&foreground, &as_bytes(&[1, 1, 1]))
        .unwrap();
    backend
        .write_storage_buffer(&dimensions, &as_bytes(&[3, 1, 0]))
        .unwrap();

    let report = backend
        .execute_watershed_with_report(&labels, &foreground, &dimensions, config)
        .unwrap();

    assert_eq!(report.iterations, 1);
    assert_eq!(report.labels, vec![1, 1, u32::MAX]);
    assert!(!report.converged);
    assert_eq!(report.unlabeled, 1);
}

#[test]
fn storage_buffer_pool_reuses_matching_allocations() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping storage pool validation: {error}");
            return;
        }
    };
    let descriptor = StorageBufferDescriptor::storage(256);
    let buffer = backend.create_storage_buffer(descriptor).unwrap();
    backend.recycle_storage_buffer(buffer).unwrap();
    assert_eq!(backend.pooled_storage_buffer_count(), 1);

    let reused = backend.create_storage_buffer(descriptor).unwrap();
    assert_eq!(backend.pooled_storage_buffer_count(), 0);
    backend.recycle_storage_buffer(reused).unwrap();
}

#[test]
fn storage_compute_and_typed_async_readback_handle_partial_workgroups() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping storage execution validation: {error}");
            return;
        }
    };
    let input = (0_u32..37).collect::<Vec<_>>();
    let input_buffer = backend
        .create_storage_buffer(StorageBufferDescriptor::storage_with_copy_dst(
            (input.len() * 4) as u64,
        ))
        .unwrap();
    let output_buffer = backend
        .create_storage_buffer(StorageBufferDescriptor::storage_with_copy_src(
            (input.len() * 4) as u64,
        ))
        .unwrap();
    let input_bytes = as_bytes(&input);
    backend
        .write_storage_buffer(&input_buffer, &input_bytes)
        .unwrap();

    let pass = StorageComputePass::new(
        "double",
        r#"
@group(0) @binding(0) var<storage, read> input_values: array<u32>;
@group(0) @binding(1) var<storage, read_write> output_values: array<u32>;
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < 37u) {
        output_values[id.x] = input_values[id.x] * 2u;
    }
}
"#,
        [
            StorageBufferBinding::read_only(&input_buffer),
            StorageBufferBinding::read_write(&output_buffer),
        ],
        [3, 1, 1],
    )
    .unwrap();
    let (mut submission, mut ticket) = backend
        .execute_storage_compute_with_readback(&pass, &output_buffer, 0..(37 * 4))
        .unwrap();

    let values = loop {
        if let Some(readback) = backend.poll_buffer_readback(&mut ticket).unwrap() {
            break readback.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(
        values,
        input.iter().map(|value| value * 2).collect::<Vec<_>>()
    );
    assert_eq!(
        backend.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
}

#[test]
fn typed_buffer_readback_rejects_misaligned_values() {
    let readback = BufferReadback::new(vec![0_u8; 6], 0);
    assert!(matches!(
        readback.into_u32s(),
        Err(WgpuBackendError::ReadbackType { .. })
    ));
}

#[test]
fn graph_tensor_conversion_is_not_silently_skipped_by_wgpu() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping tensor conversion boundary validation: {error}");
            return;
        }
    };
    let descriptor = TextureDesc::rgba8_2d(1, 1, TextureUsage::COPY_SRC | TextureUsage::SAMPLED);
    let mut graph = RenderGraph::new();
    let texture = graph.import_texture(descriptor).unwrap();
    let tensor = graph
        .import_tensor(TensorResource::new(
            "host.tensor",
            TensorDescriptor {
                scalar: ScalarType::F32,
                shape: TensorShape::Static(vec![1, 1, 1, 4]),
                layout: TensorLayout::NHWC,
                strides: vec![16, 16, 16, 4],
                alignment: 4,
                memory: TensorMemory::Host,
            },
        ))
        .unwrap();
    graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "image-to-host.tensor".into(),
            kind: TensorConversionKind::ImageToTensor,
            texture,
            tensor,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 1,
                upload_copies: 0,
            },
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.steps().len(), 1);
    assert!(matches!(
        &plan.steps()[0],
        PlanStep::TensorConversion { conversion, .. }
            if conversion.label == "image-to-host.tensor"
    ));

    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let error = match executor.execute(&frame, &plan) {
        Ok(_) => panic!("wgpu must reject the unimplemented tensor conversion boundary"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        WgpuBackendError::UnsupportedTensorConversion {
            label,
            kind: TensorConversionKind::ImageToTensor,
            reason,
        } if label == "image-to-host.tensor"
            && reason.contains("Slice 3")
    ));
}

#[test]
fn execute_tiles_rejects_unregistered_shader_with_typed_pass_context() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "MOTIONFORGE_REQUIRE_GPU is set, but no usable wgpu adapter is available: {error}"
                );
            }
            eprintln!("skipping tiled execution boundary validation: {error}");
            return;
        }
    };
    let descriptor = TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::STORAGE);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    let output = graph.create_texture(descriptor).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "tile boundary pass".into(),
            shader: ShaderId::new("motionforge.tileable.pointwise"),
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let grid =
        motionforge_gpu::TileGrid::new(Extent::new_2d(1, 1), TileShape::new(1, 1, 0).unwrap())
            .unwrap();
    let tile_plan = plan
        .lower_tiles(output, grid, Roi::new(0, 0, 1, 1).unwrap())
        .unwrap();
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    let mut executor = Executor::new(backend);
    let error = match executor.execute_tiles(&frame, &plan, &tile_plan) {
        Ok(_) => panic!("wgpu must not silently accept an unsupported tile ABI"),
        Err(error) => error,
    };
    match error {
        TileExecutionError::Backend(WgpuBackendError::UnsupportedTileExecution {
            pass_index,
            label,
            reason,
        }) => {
            assert_eq!(pass_index, 0);
            assert_eq!(label, "tile boundary pass");
            assert!(
                reason.contains("no tile-coordinate WGSL source is registered"),
                "unexpected tile capability reason: {reason}"
            );
        }
        other => panic!("expected typed tile capability boundary, got {other:?}"),
    }
}

#[derive(Default)]
struct AddOneHostProvider;

impl ExternalPassExecutor for AddOneHostProvider {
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
        inputs: &[motionforge_gpu::HostTensorPayload],
    ) -> Result<Vec<motionforge_gpu::HostTensorPayload>, Self::Error> {
        let input = inputs.first().expect("the provider receives one tensor");
        let output = pass
            .outputs
            .first()
            .expect("the provider produces one tensor");
        let bytes = input
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|chunk| (f32::from_ne_bytes(*chunk) + 1.0).to_ne_bytes())
            .collect::<Vec<_>>();
        motionforge_gpu::HostTensorPayload::from_binding(output, bytes)
            .map(|payload| vec![payload])
            .map_err(|_| motionforge_gpu::TraceError)
    }
}

#[test]
fn host_staged_wgpu_bridge_round_trips_rgba32f_with_two_submissions() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "MOTIONFORGE_REQUIRE_GPU is set, but no usable wgpu adapter is available: {error}"
                );
            }
            eprintln!("skipping host-staged wgpu bridge validation: {error}");
            return;
        }
    };
    let descriptor = TextureDesc::rgba32_float_2d(
        1,
        1,
        TextureUsage::SAMPLED
            | TextureUsage::STORAGE
            | TextureUsage::COPY_SRC
            | TextureUsage::COPY_DST,
    );
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let tensor_descriptor = TensorDescriptor {
        scalar: ScalarType::F32,
        shape: TensorShape::Static(vec![1, 1, 1, 4]),
        layout: TensorLayout::NHWC,
        strides: vec![16, 16, 16, 4],
        alignment: 4,
        memory: TensorMemory::Host,
    };

    let mut graph = RenderGraph::new();
    let source = graph.import_texture(descriptor).unwrap();
    graph
        .add_upload(
            source,
            [1.0_f32, 2.0, 3.0, 4.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect(),
        )
        .unwrap();
    let prefix = graph.create_texture(descriptor).unwrap();
    let provider_texture = graph.create_texture(descriptor).unwrap();
    let output = graph.create_texture(descriptor).unwrap();
    let input_tensor = graph
        .create_tensor(TensorResource::new(
            "prefix.tensor",
            tensor_descriptor.clone(),
        ))
        .unwrap();
    let output_tensor = graph
        .create_tensor(TensorResource::new(
            "provider.tensor",
            tensor_descriptor.clone(),
        ))
        .unwrap();
    let final_tensor = graph
        .create_tensor(TensorResource::new(
            "final.tensor",
            tensor_descriptor.clone(),
        ))
        .unwrap();

    let prefix_shader = ShaderId::new("motionforge.test.host-prefix");
    graph
        .register_wgsl(
            prefix_shader.clone(),
            r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
}
"#,
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "gpu.prefix".into(),
            shader: prefix_shader,
            reads: vec![source],
            writes: vec![prefix],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "prefix-to-host".into(),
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
            label: "provider.add-one".into(),
            operation: "test.add-one".into(),
            identity: ExternalOperationIdentity {
                model_hash: [7; 32],
                signature_hash: [8; 32],
                runtime_abi: "test-provider-1".into(),
            },
            inputs: vec![ExternalTensorBinding {
                name: "input".into(),
                tensor: input_tensor,
                descriptor: tensor_descriptor.clone(),
            }],
            outputs: vec![ExternalTensorBinding {
                name: "output".into(),
                tensor: output_tensor,
                descriptor: tensor_descriptor.clone(),
            }],
            provider: ProviderPolicy::required(ProviderKind::Cpu),
            placement: InferencePlacement::HostStaging,
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "host-to-provider-image".into(),
            kind: TensorConversionKind::TensorToImage,
            texture: provider_texture,
            tensor: output_tensor,
            placement: TensorConversionPlacement::HostStaging {
                readback_copies: 0,
                upload_copies: 1,
            },
        })
        .unwrap();

    let suffix_shader = ShaderId::new("motionforge.test.host-suffix");
    graph
        .register_wgsl(
            suffix_shader.clone(),
            r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba32float, write>;
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
}
"#,
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "gpu.suffix".into(),
            shader: suffix_shader,
            reads: vec![provider_texture],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    graph
        .add_tensor_conversion_pass(TensorConversionPass {
            label: "final-to-host".into(),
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

    let mut executor = SegmentedExecutor::new(backend, AddOneHostProvider);
    let mut bridge = WgpuHostTensorBridge::new();
    let (report, outputs) = executor
        .execute_host_staged_with_bridge(&frame, &plan, &mut bridge)
        .unwrap();

    let expected_output = [2.0_f32, 3.0, 4.0, 5.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    assert_eq!(report.gpu_submissions(), 2);
    assert_eq!(report.host_readback_bytes(), 32);
    assert_eq!(report.host_upload_bytes(), 16);
    assert_eq!(report.host_copy_count(), 3);
    assert!(
        report
            .events()
            .contains(&SegmentedEvent::GpuSubmitted { segment: 0 })
    );
    assert!(
        report
            .events()
            .contains(&SegmentedEvent::GpuSubmitted { segment: 1 })
    );
    assert_eq!(outputs[0].tensor(), output_tensor);
    assert_eq!(outputs[1].tensor(), final_tensor);
    assert_eq!(outputs[0].bytes(), expected_output.as_slice());
    assert_eq!(outputs[1].bytes(), expected_output.as_slice());
}

fn as_bytes(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

#[test]
fn required_gpu_policy_fails_when_an_adapter_is_unavailable() {
    if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_none() {
        return;
    }
    WgpuBackend::new()
        .expect("MOTIONFORGE_REQUIRE_GPU is set, but no usable wgpu adapter is available");
}

#[test]
fn advertises_the_formats_used_by_the_wgpu_executor() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping wgpu capability validation: {error}");
            return;
        }
    };
    let capabilities = backend.capabilities();
    assert!(capabilities.supports_dimension(ResourceDimension::D3));
    assert!(capabilities.supports_format(PixelFormat::Rgba32Float));
    assert_eq!(capabilities.max_additional_sampled_resources, 4);
    assert!(!capabilities.supports_native_shaders);
}

#[test]
fn allocates_bounded_persistent_gpu_history_and_resets_generation() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping temporal history GPU validation: {error}");
            return;
        }
    };
    let descriptor = TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED);
    assert!(matches!(
        backend.create_history(descriptor, 0),
        Err(WgpuBackendError::InvalidHistoryCapacity)
    ));
    let mut history = backend.create_history(descriptor, 3).unwrap();
    assert_eq!(history.capacity(), 3);
    assert_eq!(history.descriptor(), descriptor);
    assert_eq!(history.generation(), 0);
    assert!(!history.is_initialized());
    history.reset();
    assert_eq!(history.generation(), 1);
    assert_eq!(history.latest_slot(), None);
}

#[test]
fn temporal_gpu_session_applies_first_frame_and_reset_policy() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping temporal session validation: {error}");
            return;
        }
    };
    let descriptor = TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED);
    let requirements = TemporalRequirements::new(1, 0, 0, DiscontinuityPolicy::ResetHistory);
    let mut session =
        GpuTemporalSession::new(&backend, descriptor, 2, Some(1.0), 0.001, requirements).unwrap();
    let frame = |index, timestamp| FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(timestamp),
        index,
    };
    let mut graph = RenderGraph::new();
    let history_id = graph.import_history_texture(descriptor).unwrap();
    assert_eq!(
        session
            .prepare(&mut backend, history_id, frame(0, 0.0))
            .unwrap(),
        (TemporalFrameAction::Start, false)
    );
    assert_eq!(session.generation(), 0);
    assert_eq!(
        session
            .prepare(&mut backend, history_id, frame(2, 2.0))
            .unwrap(),
        (TemporalFrameAction::ResetHistory, false)
    );
    assert_eq!(session.generation(), 1);
}

#[test]
fn copies_active_frame_texture_into_persistent_history() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping temporal history copy validation: {error}");
            return;
        }
    };
    let descriptor = TextureDesc::rgba8_2d(4, 4, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    graph.add_upload(input, vec![37; 4 * 4 * 4]).unwrap();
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
    let mut encoder = backend.begin_frame(&frame).unwrap();
    backend.execute_plan(&plan, &mut encoder).unwrap();
    let mut history = backend.create_history(descriptor, 2).unwrap();
    assert_eq!(
        backend
            .copy_texture_to_history(&mut encoder, input, &mut history)
            .unwrap(),
        0
    );
    assert_eq!(history.latest_slot(), Some(0));
    let mut submission = backend.submit(encoder).unwrap();
    while backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
        std::thread::yield_now();
    }
}

#[test]
fn binds_latest_history_texture_as_a_graph_sampled_input() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping temporal history binding validation: {error}");
            return;
        }
    };
    let width = 8_u32;
    let height = 8_u32;
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let input_data = [42_u8, 84, 126, 255].repeat((width * height) as usize);
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    let mut source_graph = RenderGraph::new();
    let source = source_graph.import_texture(descriptor).unwrap();
    source_graph.add_upload(source, input_data.clone()).unwrap();
    let source_plan = source_graph.finish().unwrap();
    let mut encoder = backend.begin_frame(&frame).unwrap();
    backend.execute_plan(&source_plan, &mut encoder).unwrap();
    let mut history = backend.create_history(descriptor, 2).unwrap();
    backend
        .copy_texture_to_history(&mut encoder, source, &mut history)
        .unwrap();
    let mut submission = backend.submit(encoder).unwrap();
    while backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
        std::thread::yield_now();
    }

    let source = history.descriptor();
    let mut graph = RenderGraph::new();
    let history_texture = graph.import_history_texture(source).unwrap();
    let output = graph
        .create_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    let shader = motionforge_gpu::ShaderId::new("motionforge.test.history-copy");
    graph
        .register_wgsl(
            shader.clone(),
            r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
}

"#,
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "history sampled copy".into(),
            shader,
            reads: vec![history_texture],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    backend.bind_history(history_texture, &history);
    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let actual = executor
        .backend_mut()
        .readback_rgba8(output, width, height)
        .unwrap();
    assert_eq!(actual, input_data);
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
}

#[test]
fn temporal_submission_publishes_history_only_after_completion() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping temporal submission ordering validation: {error}");
            return;
        }
    };
    let descriptor = TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::COPY_DST | TextureUsage::SAMPLED | TextureUsage::STORAGE,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    let history = graph.import_history_texture(descriptor).unwrap();
    let output = graph.create_texture(descriptor).unwrap();
    graph.add_upload(input, vec![255, 0, 0, 255]).unwrap();
    let shader = ShaderId::new("test.temporal.ordering");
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
    textureStore(output_image, vec2<i32>(id.xy), textureLoad(input_image, vec2<i32>(id.xy), 0));
}
"#,
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "temporal ordering".into(),
            shader,
            reads: vec![input, history],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut history_state = backend.create_history(descriptor, 1).unwrap();
    let (mut submission, mut readback, slot) = backend
        .execute_temporal_with_readback(
            &frame,
            &plan,
            output,
            (1, 1),
            TemporalExecution {
                history: &mut history_state,
                history_texture: history,
                seed_from_input: true,
                input_texture: input,
            },
        )
        .unwrap();
    assert!(!history_state.is_initialized());
    loop {
        if backend.poll_readback(&mut readback).unwrap().is_some()
            && backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Ready
        {
            break;
        }
        std::thread::yield_now();
    }
    assert!(!history_state.is_initialized());
    history_state.publish_write_slot(slot);
    assert!(history_state.is_initialized());
}

#[test]
fn executes_a_graph_plan_and_reads_back_the_result() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping graph GPU validation: {error}");
            return;
        }
    };
    let width = 17;
    let height = 13;
    let input_data = (0..width * height * 4)
        .map(|index| ((index * 37) % 256) as u8)
        .collect::<Vec<_>>();
    let config = GaussianBlur::new(2, 1.0).unwrap();
    let expected = blur_rgba8(&input_data, width, height, config).unwrap();

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, input_data).unwrap();
    let output = config.add_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    let mut executor = Executor::new(backend);
    let (mut submission, mut readback) = executor
        .backend_mut()
        .execute_with_readback(&frame, &plan, output, width, height)
        .unwrap();
    let mut actual = Vec::with_capacity((width * height * 4) as usize);
    let actual = loop {
        if executor
            .backend_mut()
            .poll_readback_into(&mut readback, &mut actual)
            .unwrap()
        {
            break actual;
        }
        std::thread::yield_now();
    };
    executor.backend_mut().recycle_textures();
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
    assert_eq!(executor.backend().texture_count(), 0);
    assert_eq!(executor.backend().pooled_texture_count(), 3);

    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (*actual as i16 - *expected as i16).abs() <= 2,
            "pixel byte {index} differs: GPU={actual}, CPU={expected}"
        );
    }
}

#[test]
fn native_wgpu_pointwise_tiles_match_cpu_reference_on_partial_tiles() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "MOTIONFORGE_REQUIRE_GPU is set, but no usable wgpu adapter is available: {error}"
                );
            }
            eprintln!("skipping native pointwise tile validation: {error}");
            return;
        }
    };
    let width = 19_u32;
    let height = 13_u32;
    let input = (0..(width * height * 4))
        .map(|index| ((index * 29 + 7) % 256) as u8)
        .collect::<Vec<_>>();
    let (pixels, remainder) = input.as_chunks::<4>();
    assert!(remainder.is_empty());
    let expected = pixels
        .iter()
        .flat_map(|pixel| [255 - pixel[0], 255 - pixel[1], 255 - pixel[2], pixel[3]])
        .collect::<Vec<_>>();

    let mut graph = RenderGraph::new();
    let input_texture = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let output_texture = graph
        .create_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
        ))
        .unwrap();
    graph.add_upload(input_texture, input).unwrap();
    let shader = ShaderId::new("motionforge.tileable.pointwise.invert");
    graph
        .register_wgsl(
            shader.clone(),
            r#"
struct TileParams {
    core_origin: vec2<u32>,
    core_extent: vec2<u32>,
    source_origin: vec2<u32>,
    source_extent: vec2<u32>,
    image_extent: vec2<u32>,
    border_policy: u32,
    _padding: u32,
};
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> tile: TileParams;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= tile.core_extent.x || id.y >= tile.core_extent.y) { return; }
    let coordinate = tile.core_origin + id.xy;
    let value = textureLoad(input_texture, vec2<i32>(coordinate), 0);
    textureStore(output_texture, vec2<i32>(coordinate), vec4<f32>(1.0 - value.rgb, value.a));
}
"#,
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "tile pointwise invert".into(),
            shader,
            reads: vec![input_texture],
            writes: vec![output_texture],
            workgroups: [2, 1, 1],
            parameters: Vec::new(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let tiles = plan
        .lower_tiles_with_border(
            output_texture,
            motionforge_core::TileGrid::new(
                Extent::new_2d(width, height),
                TileShape::new(7, 5, 0).unwrap(),
            )
            .unwrap(),
            Roi::new(0, 0, width, height).unwrap(),
            BorderPolicy::Clamp,
        )
        .unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let (mut submission, report) = executor
        .execute_tiles(&frame, &plan, &tiles)
        .expect("pointwise tile plan must execute on wgpu");
    let mut readback = executor
        .backend_mut()
        .begin_readback_for_submission(&submission, output_texture, width, height)
        .expect("pointwise tile output must remain readable through its submission");
    let actual = loop {
        if let Some(bytes) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
            break bytes;
        }
        std::thread::yield_now();
    };
    while executor.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
        std::thread::yield_now();
    }
    assert_eq!(report.submissions, ReportValue::Available(1));
    assert_eq!(report.tiling.dispatched_tiles, ReportValue::Available(9));
    assert_eq!(actual, expected);
}

#[test]
fn native_wgpu_tiled_gaussian_matches_independent_cpu_reference() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "MOTIONFORGE_REQUIRE_GPU is set, but no usable wgpu adapter is available: {error}"
                );
            }
            eprintln!("skipping native Gaussian tile validation: {error}");
            return;
        }
    };
    let width = 19_u32;
    let height = 13_u32;
    let input = (0..(width * height * 4))
        .map(|index| ((index * 17 + 3) % 256) as u8)
        .collect::<Vec<_>>();
    let blur = GaussianBlur::new(2, 1.0).unwrap();
    let expected = blur_rgba8(&input, width, height, blur).unwrap();

    let mut graph = RenderGraph::new();
    let input_texture = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input_texture, input).unwrap();
    let output_texture = blur.add_to_graph(&mut graph, input_texture).unwrap();
    let plan = graph.finish().unwrap();
    let tiles = plan
        .lower_tiles_with_border(
            output_texture,
            motionforge_core::TileGrid::new(
                Extent::new_2d(width, height),
                TileShape::new(7, 5, blur.radius).unwrap(),
            )
            .unwrap(),
            Roi::new(0, 0, width, height).unwrap(),
            BorderPolicy::Clamp,
        )
        .unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let (mut submission, report) = executor
        .execute_tiles(&frame, &plan, &tiles)
        .expect("Gaussian tile plan must execute on wgpu");
    let mut readback = executor
        .backend_mut()
        .begin_readback_for_submission(&submission, output_texture, width, height)
        .expect("Gaussian tile output must remain readable through its submission");
    let actual = loop {
        if let Some(bytes) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
            break bytes;
        }
        std::thread::yield_now();
    };
    while executor.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
        std::thread::yield_now();
    }
    assert_eq!(report.tiling.dispatched_tiles, ReportValue::Available(18));
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (*actual as i16 - *expected as i16).abs() <= 2,
            "tiled Gaussian byte {index} differs: GPU={actual}, CPU={expected}"
        );
    }
}

#[test]
fn allocation_report_proves_graph_pool_handle_reuse_without_memory_aliasing_claims() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "MOTIONFORGE_REQUIRE_GPU is set, but no usable wgpu adapter is available: {error}"
                );
            }
            eprintln!("skipping allocation reuse validation: {error}");
            return;
        }
    };
    assert_eq!(
        Backend::allocation_capabilities(&backend).resource_handle_reuse,
        AllocationCapability::Available
    );
    assert_eq!(
        Backend::allocation_capabilities(&backend).physical_memory_aliasing,
        AllocationCapability::Unavailable(AllocationCapabilityUnavailable::Unsupported)
    );

    let width = 4;
    let height = 4;
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    graph
        .add_upload(input, vec![127; (width * height * 4) as usize])
        .unwrap();
    let blur = GaussianBlur::new(1, 1.0).unwrap();
    let intermediate = blur.add_to_graph(&mut graph, input).unwrap();
    let output = blur.add_to_graph(&mut graph, intermediate).unwrap();
    let plan = graph.finish().unwrap();
    let logical_reuse_count = plan.allocation_plan().logical_reuse_count();
    assert!(
        logical_reuse_count >= 1,
        "the graph must contain compatible non-overlapping transient resources"
    );

    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    for index in 0..2 {
        let mut frame = frame;
        frame.index = index;
        let (mut submission, mut ticket) = backend
            .execute_with_readback(&frame, &plan, output, width, height)
            .unwrap();
        loop {
            if backend.poll_readback(&mut ticket).unwrap().is_some() {
                break;
            }
            std::thread::yield_now();
        }
        drop(ticket);
        loop {
            if backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Ready {
                break;
            }
            std::thread::yield_now();
        }

        let report = Backend::allocation_report(&backend);
        assert_eq!(
            report.logical_slot_reuse,
            ReportValue::Available(logical_reuse_count),
            "logical reuse must come from the neutral allocation plan"
        );
        assert_eq!(
            report.physical_memory_reuse,
            ReportValue::Unavailable(motionforge_gpu::ReportUnavailable::Unsupported),
            "wgpu cannot prove driver-memory aliasing"
        );
        if index == 0 {
            assert_eq!(report.physical_resource_reuse, ReportValue::Available(0));
        } else {
            assert!(
                matches!(
                    report.physical_resource_reuse,
                    ReportValue::Available(value) if value >= 2
                ),
                "the second compatible frame must reuse both pooled transient textures: {report:?}"
            );
        }
    }
}

fn serial_transient_texture_graph() -> (RenderPlan, [TextureId; 3]) {
    let width = 4;
    let height = 4;
    let input_desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let output_desc =
        TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED | TextureUsage::STORAGE);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(input_desc).unwrap();
    graph
        .add_upload(input, vec![0; (width * height * 4) as usize])
        .unwrap();
    let outputs = std::array::from_fn(|_| graph.create_texture(output_desc).unwrap());
    let shader = ShaderId::new("motionforge.test.allocation.serial-output");
    graph
        .register_wgsl(
            shader.clone(),
            r#"
@group(0) @binding(0) var input_image: texture_2d<f32>;
@group(0) @binding(1) var output_image: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> output_value: vec4<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < 4u && id.y < 4u) {
        let input_value = textureLoad(input_image, vec2<i32>(id.xy), 0);
        textureStore(output_image, vec2<i32>(id.xy), output_value + input_value * 0.0);
    }
}
"#,
        )
        .unwrap();
    for (output, rgba) in outputs.iter().copied().zip([
        [16_u8, 32, 48, 255],
        [64_u8, 80, 96, 255],
        [112_u8, 128, 144, 255],
    ]) {
        let parameters = rgba
            .into_iter()
            .map(|channel| f32::from(channel) / 255.0)
            .flat_map(f32::to_ne_bytes)
            .collect();
        graph
            .add_compute_pass(ComputePass {
                label: "write serial allocation test texture".into(),
                shader: shader.clone(),
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters,
            })
            .unwrap();
    }
    (graph.finish().unwrap(), outputs)
}

fn poll_graph_texture_readbacks(
    backend: &mut WgpuBackend,
    tickets: &mut [OutputReadbackTicket],
) -> Vec<Vec<u8>> {
    let mut results = vec![None; tickets.len()];
    while results.iter().any(Option::is_none) {
        for (index, ticket) in tickets.iter_mut().enumerate() {
            if results[index].is_none()
                && let Some(OutputReadback::Texture(pixels)) =
                    backend.poll_output_readback(ticket).unwrap()
            {
                results[index] = Some(pixels);
            }
        }
        if results.iter().any(Option::is_none) {
            std::thread::yield_now();
        }
    }
    results.into_iter().map(Option::unwrap).collect()
}

#[test]
fn output_readback_executes_alias_plan_without_replacing_requested_texture() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "MOTIONFORGE_REQUIRE_GPU is set, but no usable wgpu adapter is available: {error}"
                );
            }
            eprintln!("skipping output readback allocation alias validation: {error}");
            return;
        }
    };
    let (plan, outputs) = serial_transient_texture_graph();
    let allocation_plan = plan.allocation_plan();
    let slots = outputs.map(|output| {
        allocation_plan
            .resource(output)
            .expect("every serial output has an allocation record")
            .slot
    });
    assert_eq!(slots[0], slots[1]);
    assert_eq!(slots[1], slots[2]);
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(4, 4, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let requests = [OutputReadbackRequest::Texture {
        texture: outputs[2],
        width: 4,
        height: 4,
    }];
    let (_submission, mut tickets) = backend
        .execute_with_output_readbacks(&frame, &plan, &requests)
        .unwrap();
    let actual = poll_graph_texture_readbacks(&mut backend, &mut tickets);
    assert_eq!(actual.len(), 1);
    assert_eq!(actual[0], [112_u8, 128, 144, 255].repeat(16));
    let report = Backend::allocation_report(&backend);
    assert!(
        matches!(report.physical_resource_reuse, ReportValue::Available(count) if count >= 1),
        "same-plan compatible transient outputs should reuse resource handles: {report:?}"
    );
}

#[test]
fn output_readback_pins_multiple_requested_textures_sharing_an_allocation_slot() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "MOTIONFORGE_REQUIRE_GPU is set, but no usable wgpu adapter is available: {error}"
                );
            }
            eprintln!("skipping multiple output allocation pin validation: {error}");
            return;
        }
    };
    let (plan, outputs) = serial_transient_texture_graph();
    let requests = [outputs[0], outputs[2]].map(|texture| OutputReadbackRequest::Texture {
        texture,
        width: 4,
        height: 4,
    });
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(4, 4, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let (_submission, mut tickets) = backend
        .execute_with_output_readbacks(&frame, &plan, &requests)
        .unwrap();
    let actual = poll_graph_texture_readbacks(&mut backend, &mut tickets);
    assert_eq!(actual.len(), 2);
    assert_eq!(actual[0], [16_u8, 32, 48, 255].repeat(16));
    assert_eq!(actual[1], [112_u8, 128, 144, 255].repeat(16));
}

#[test]
fn aliased_unrequested_texture_rejects_late_readback_but_pinned_output_remains_readable() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "MOTIONFORGE_REQUIRE_GPU is set, but no usable wgpu adapter is available: {error}"
                );
            }
            eprintln!("skipping aliased late readback validation: {error}");
            return;
        }
    };
    let (plan, outputs) = serial_transient_texture_graph();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(4, 4, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let requests = [OutputReadbackRequest::Texture {
        texture: outputs[2],
        width: 4,
        height: 4,
    }];
    let (mut submission, mut requested_tickets) = backend
        .execute_with_output_readbacks(&frame, &plan, &requests)
        .unwrap();
    let requested_pixels = poll_graph_texture_readbacks(&mut backend, &mut requested_tickets);
    assert_eq!(requested_pixels[0], [112_u8, 128, 144, 255].repeat(16));

    let late_alias = backend.begin_readback_for_submission(&submission, outputs[0], 4, 4);
    assert!(matches!(
        late_alias,
        Err(WgpuBackendError::TransientTextureAliased { texture }) if texture == outputs[0]
    ));

    let mut pinned_ticket = backend
        .begin_readback_for_submission(&submission, outputs[2], 4, 4)
        .expect("a texture pinned by the execution readback request remains readable");
    let pinned_pixels = loop {
        if let Some(pixels) = backend.poll_readback(&mut pinned_ticket).unwrap() {
            break pixels;
        }
        std::thread::yield_now();
    };
    assert_eq!(pinned_pixels, [112_u8, 128, 144, 255].repeat(16));
    while backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
        std::thread::yield_now();
    }
}

#[test]
fn executes_grayscale_morphology_against_cpu_reference_on_non_aligned_rgba8_input() {
    let width = 17;
    let height = 9;
    let input_data = (0..width * height * 4)
        .map(|index| ((index * 29 + 7) % 256) as u8)
        .collect::<Vec<_>>();
    let config = GrayscaleMorphologyConfig::new(MorphologyRadius::square(1).unwrap());
    let expected_dilate = dilate_rgba8(&input_data, width, height, config).unwrap();
    let expected_erode = erode_rgba8(&input_data, width, height, config).unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    for (operation, expected) in [
        (MorphologyOperation::Dilate, expected_dilate),
        (MorphologyOperation::Erode, expected_erode),
    ] {
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, input_data.clone()).unwrap();
        let output = config.add_to_graph(&mut graph, input, operation).unwrap();
        let plan = graph.finish().unwrap();
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping morphology GPU validation: {error}");
                return;
            }
        };
        let mut executor = Executor::new(backend);
        let (mut submission, mut readback) = executor
            .backend_mut()
            .execute_with_readback(&frame, &plan, output, width, height)
            .unwrap();
        let mut actual = Vec::with_capacity(expected.len());
        let actual = loop {
            if executor
                .backend_mut()
                .poll_readback_into(&mut readback, &mut actual)
                .unwrap()
            {
                break actual;
            }
            std::thread::yield_now();
        };
        assert_eq!(
            actual, expected,
            "GPU morphology mismatch for {operation:?}"
        );
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            SubmissionStatus::Ready
        );
    }
}

#[test]
fn executes_luminance_morphology_with_exact_reference_quantization() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping morphology luminance validation: {error}");
            return;
        }
    };
    let width = 3;
    let height = 1;
    let input_data = vec![
        255, 0, 0, 17, // red
        0, 255, 0, 29, // green
        0, 0, 255, 43, // blue
    ];
    let config = GrayscaleMorphologyConfig::new(MorphologyRadius::square(1).unwrap());
    let expected = dilate_rgba8(&input_data, width, height, config).unwrap();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, input_data).unwrap();
    let output = config
        .add_to_graph(&mut graph, input, MorphologyOperation::Dilate)
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let (mut submission, mut readback) = executor
        .backend_mut()
        .execute_with_readback(&frame, &plan, output, width, height)
        .unwrap();
    let mut actual = Vec::new();
    loop {
        if executor
            .backend_mut()
            .poll_readback_into(&mut readback, &mut actual)
            .unwrap()
        {
            break;
        }
        std::thread::yield_now();
    }
    assert_eq!(actual, expected);
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
}

#[test]
fn executes_binary_morphology_composites_against_independent_fixture() {
    let width = 3;
    let height = 3;
    let input = [
        0, 0, 0, 73, 0, 0, 0, 73, 0, 0, 0, 73, 0, 0, 0, 73, 255, 255, 255, 73, 0, 0, 0, 73, 0, 0,
        0, 73, 0, 0, 0, 73, 0, 0, 0, 73,
    ];
    let black = [0, 0, 0, 73].repeat(9);
    let white = [255, 255, 255, 73].repeat(9);
    let center = input.to_vec();
    let mut all_except_center = white.clone();
    all_except_center[16..19].fill(0);
    let config = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap());
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    for (transform, expected) in [
        (
            MorphologyTransform::Primitive(MorphologyOperation::Dilate),
            white.clone(),
        ),
        (
            MorphologyTransform::Primitive(MorphologyOperation::Erode),
            black.clone(),
        ),
        (MorphologyTransform::Opening, black.clone()),
        (MorphologyTransform::Closing, white.clone()),
        (MorphologyTransform::Gradient, white.clone()),
        (MorphologyTransform::TopHat, center),
        (MorphologyTransform::BlackHat, all_except_center),
    ] {
        let mut graph = RenderGraph::new();
        let input_texture = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input_texture, input.to_vec()).unwrap();
        let output = MorphologyConfig::from(config)
            .add_transform_to_graph(&mut graph, input_texture, transform)
            .unwrap();
        let plan = graph.finish().unwrap();
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping binary morphology GPU validation: {error}");
                return;
            }
        };
        let mut executor = Executor::new(backend);
        let (mut submission, mut readback) = executor
            .backend_mut()
            .execute_with_readback(&frame, &plan, output, width, height)
            .unwrap();
        let mut actual = Vec::new();
        while !executor
            .backend_mut()
            .poll_readback_into(&mut readback, &mut actual)
            .unwrap()
        {
            std::thread::yield_now();
        }
        assert_eq!(actual, expected, "binary transform {transform:?} mismatch");
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            SubmissionStatus::Ready
        );
    }
}

#[test]
fn executes_binary_and_composite_morphology_against_cpu_reference_on_partial_workgroups() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping binary morphology GPU validation: {error}");
            return;
        }
    };
    let width = 7;
    let height = 5;
    let input = (0..width * height)
        .flat_map(|index| {
            let value = if index % 7 == 0 || index == 16 {
                255
            } else {
                0
            };
            [value, value, value, 37]
        })
        .collect::<Vec<_>>();
    let config = motionforge_algorithms::BinaryMorphologyConfig::new(
        128,
        MorphologyRadius::square(1).unwrap(),
    );
    let transforms = [
        (
            MorphologyTransform::Primitive(MorphologyOperation::Dilate),
            dilate_rgba8(&input, width, height, config).unwrap(),
        ),
        (
            MorphologyTransform::Primitive(MorphologyOperation::Erode),
            erode_rgba8(&input, width, height, config).unwrap(),
        ),
        (
            MorphologyTransform::Opening,
            opening_rgba8(&input, width, height, config).unwrap(),
        ),
        (
            MorphologyTransform::Closing,
            closing_rgba8(&input, width, height, config).unwrap(),
        ),
        (
            MorphologyTransform::Gradient,
            morphological_gradient_rgba8(&input, width, height, config).unwrap(),
        ),
        (
            MorphologyTransform::TopHat,
            top_hat_rgba8(&input, width, height, config).unwrap(),
        ),
        (
            MorphologyTransform::BlackHat,
            black_hat_rgba8(&input, width, height, config).unwrap(),
        ),
    ];
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);

    for (transform, expected) in transforms {
        let mut graph = RenderGraph::new();
        let input_texture = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input_texture, input.clone()).unwrap();
        let output = MorphologyConfig::from(config)
            .add_transform_to_graph(&mut graph, input_texture, transform)
            .unwrap();
        let plan = graph.finish().unwrap();
        let (mut submission, mut readback) = executor
            .backend_mut()
            .execute_with_readback(&frame, &plan, output, width, height)
            .unwrap();
        let mut actual = Vec::new();
        loop {
            if executor
                .backend_mut()
                .poll_readback_into(&mut readback, &mut actual)
                .unwrap()
            {
                break;
            }
            std::thread::yield_now();
        }
        assert_eq!(
            actual, expected,
            "GPU morphology mismatch for {transform:?}"
        );
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            SubmissionStatus::Ready
        );
    }
}

#[test]
fn executes_binary_morphology_transforms_against_an_independent_reference() {
    let width = 7;
    let height = 5;
    let input = (0..width * height)
        .flat_map(|index| {
            let foreground = index == 8 || index == 16 || index == 17 || index == 18;
            let value = if foreground { 255 } else { 0 };
            [value, value, value, 77]
        })
        .collect::<Vec<_>>();
    let config = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap());
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    for transform in [
        MorphologyTransform::Primitive(MorphologyOperation::Dilate),
        MorphologyTransform::Primitive(MorphologyOperation::Erode),
        MorphologyTransform::Opening,
        MorphologyTransform::Closing,
        MorphologyTransform::Gradient,
        MorphologyTransform::TopHat,
        MorphologyTransform::BlackHat,
    ] {
        let mut graph = RenderGraph::new();
        let input_texture = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input_texture, input.clone()).unwrap();
        let output = MorphologyConfig::from(config)
            .add_transform_to_graph(&mut graph, input_texture, transform)
            .unwrap();
        let plan = graph.finish().unwrap();
        let expected = binary_reference_transform(&input, width, height, transform);
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping binary morphology validation: {error}");
                return;
            }
        };
        let mut executor = Executor::new(backend);
        let (mut submission, mut readback) = executor
            .backend_mut()
            .execute_with_readback(&frame, &plan, output, width, height)
            .unwrap();
        let actual = loop {
            if let Some(bytes) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
                break bytes;
            }
            std::thread::yield_now();
        };
        assert_eq!(
            actual, expected,
            "binary morphology mismatch for {transform:?}"
        );
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            SubmissionStatus::Ready
        );
    }
}

fn binary_reference_transform(
    input: &[u8],
    width: u32,
    height: u32,
    transform: MorphologyTransform,
) -> Vec<u8> {
    let primitive = |source: &[u8], dilate: bool| {
        let mut output = vec![0; source.len()];
        for y in 0..height {
            for x in 0..width {
                let mut value = if dilate { 0 } else { 255 };
                for offset_y in -1_i32..=1 {
                    for offset_x in -1_i32..=1 {
                        let sample_x = (x as i32 + offset_x).clamp(0, width as i32 - 1) as u32;
                        let sample_y = (y as i32 + offset_y).clamp(0, height as i32 - 1) as u32;
                        let index = ((sample_y * width + sample_x) * 4) as usize;
                        let sample = if source[index] >= 128 { 255 } else { 0 };
                        value = if dilate {
                            value.max(sample)
                        } else {
                            value.min(sample)
                        };
                    }
                }
                let index = ((y * width + x) * 4) as usize;
                output[index..index + 3].fill(value);
                output[index + 3] = 77;
            }
        }
        output
    };
    let subtract = |minuend: &[u8], subtrahend: &[u8]| {
        let (minuend, minuend_remainder) = minuend.as_chunks::<4>();
        let (subtrahend, subtrahend_remainder) = subtrahend.as_chunks::<4>();
        assert!(minuend_remainder.is_empty() && subtrahend_remainder.is_empty());
        minuend
            .iter()
            .zip(subtrahend)
            .flat_map(|(left, right)| {
                [
                    left[0].saturating_sub(right[0]),
                    left[1].saturating_sub(right[1]),
                    left[2].saturating_sub(right[2]),
                    77,
                ]
            })
            .collect::<Vec<_>>()
    };

    match transform {
        MorphologyTransform::Primitive(MorphologyOperation::Dilate) => primitive(input, true),
        MorphologyTransform::Primitive(MorphologyOperation::Erode) => primitive(input, false),
        MorphologyTransform::Opening => {
            let eroded = primitive(input, false);
            primitive(&eroded, true)
        }
        MorphologyTransform::Closing => {
            let dilated = primitive(input, true);
            primitive(&dilated, false)
        }
        MorphologyTransform::Gradient => {
            let dilated = primitive(input, true);
            let eroded = primitive(input, false);
            subtract(&dilated, &eroded)
        }
        MorphologyTransform::TopHat => {
            let eroded = primitive(input, false);
            let opened = primitive(&eroded, true);
            subtract(input, &opened)
        }
        MorphologyTransform::BlackHat => {
            let dilated = primitive(input, true);
            let closed = primitive(&dilated, false);
            subtract(&closed, input)
        }
    }
}

#[test]
fn executes_gpu_equalization_with_texture_and_storage_stages() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping mixed statistics GPU validation: {error}");
            return;
        }
    };
    let width = 17;
    let height = 13;
    let input = (0..width * height)
        .flat_map(|index| {
            let value = ((index * 13) % 256) as u8;
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let expected = equalize_rgb_rgba8(
        &input,
        width,
        height,
        motionforge_algorithms::HistogramAlphaPolicy::IncludeAll,
    )
    .unwrap();
    let (plan, output) = GpuStatisticsGraphBuilder::new(
        motionforge_core::Extent::new_2d(width, height),
        motionforge_core::PixelFormat::Rgba8,
    )
    .build_equalization(EqualizationConfig)
    .unwrap()
    .into_equalization_graph(input)
    .unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let (mut submission, mut readback) = executor
        .backend_mut()
        .execute_with_readback(&frame, &plan, output, width, height)
        .unwrap();
    let mut actual = Vec::new();
    while !executor
        .backend_mut()
        .poll_readback_into(&mut readback, &mut actual)
        .unwrap()
    {
        std::thread::yield_now();
    }
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        if index % 4 == 3 {
            assert_eq!(*actual, *expected, "alpha changed at byte {index}");
        } else {
            assert!(
                (*actual as i16 - *expected as i16).abs() <= 2,
                "equalization mismatch at byte {index}: actual={actual} expected={expected}"
            );
        }
    }
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
}

#[test]
fn executes_gpu_auto_levels_with_percentile_parameters() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping auto-levels GPU validation: {error}");
            return;
        }
    };
    let width = 17;
    let height = 13;
    let input = (0..width * height)
        .flat_map(|index| {
            let value = ((index * 17 + 23) % 256) as u8;
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let config = AutoLevelsGpuConfig::new(0.05, 0.95).unwrap();
    let expected = auto_levels_rgba8(
        &input,
        width,
        height,
        motionforge_algorithms::AutoLevelsConfig {
            percentiles: motionforge_algorithms::PercentileRange::new(
                config.low_percentile,
                config.high_percentile,
            )
            .unwrap(),
            alpha: HistogramAlphaPolicy::IncludeAll,
        },
    )
    .unwrap();
    let mut graph = RenderGraph::new();
    let input_texture = graph
        .create_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input_texture, input).unwrap();
    let output = GpuStatisticsGraphBuilder::new(
        motionforge_core::Extent::new_2d(width, height),
        motionforge_core::PixelFormat::Rgba8,
    )
    .build_auto_levels(config)
    .unwrap()
    .add_auto_levels_to_graph(&mut graph, input_texture)
    .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let (mut submission, mut readback) = executor
        .backend_mut()
        .execute_with_readback(&frame, &plan, output.image, width, height)
        .unwrap();
    let mut actual = Vec::new();
    while !executor
        .backend_mut()
        .poll_readback_into(&mut readback, &mut actual)
        .unwrap()
    {
        std::thread::yield_now();
    }
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (*actual as i16 - *expected as i16).abs() <= 2,
            "auto-levels mismatch at byte {index}: actual={actual} expected={expected}"
        );
    }
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
}

#[test]
fn keeps_multiple_frame_slots_in_flight() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping frame-slot GPU validation: {error}");
            return;
        }
    };
    let width = 8_u32;
    let height = 8_u32;
    let input_data = [64_u8, 96, 128, 255].repeat((width * height) as usize);
    let config = GaussianBlur::new(1, 1.0).unwrap();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, input_data).unwrap();
    let output = config.add_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    let frame = |index| FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(index as f64),
        index,
    };

    let mut executor = Executor::new(backend);
    let mut first = executor.execute(&frame(0), &plan).unwrap();
    let mut second = executor.execute(&frame(1), &plan).unwrap();
    assert_eq!(executor.backend().texture_count(), 6);
    let mut first_readback = executor
        .backend_mut()
        .begin_readback_for_submission(&first, output, width, height)
        .unwrap();
    assert!(matches!(
        executor
            .backend_mut()
            .begin_readback_for_submission(&first, output, width + 1, height),
        Err(WgpuBackendError::ReadbackExtent { .. })
    ));
    let mut second_readback = executor
        .backend_mut()
        .begin_readback_for_submission(&second, output, width, height)
        .unwrap();
    let mut first_output = None;
    let mut second_output = None;
    while first_output.is_none() || second_output.is_none() {
        if first_output.is_none() {
            first_output = executor
                .backend_mut()
                .poll_readback(&mut first_readback)
                .unwrap();
        }
        if second_output.is_none() {
            second_output = executor
                .backend_mut()
                .poll_readback(&mut second_readback)
                .unwrap();
        }
        if first_output.is_none() || second_output.is_none() {
            std::thread::yield_now();
        }
    }
    assert_eq!(first_output, second_output);
    assert_eq!(
        executor.poll_submission(&mut first).unwrap(),
        SubmissionStatus::Ready
    );
    assert_eq!(
        executor.poll_submission(&mut second).unwrap(),
        SubmissionStatus::Ready
    );
    assert_eq!(executor.backend().texture_count(), 0);
}

#[test]
fn enforces_the_configured_in_flight_limit() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend.with_max_in_flight(1).unwrap(),
        Err(error) => {
            eprintln!("skipping frame-limit GPU validation: {error}");
            return;
        }
    };
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let first = executor.backend_mut().begin_frame(&frame).unwrap();
    assert!(matches!(
        executor.backend_mut().begin_frame(&frame),
        Err(WgpuBackendError::TooManyInFlightFrames { limit: 1 })
    ));
    executor.backend_mut().abort(first);
}

#[test]
fn executes_shader_source_embedded_in_a_graph_plan() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping custom shader GPU validation: {error}");
            return;
        }
    };
    let width = 8_u32;
    let height = 8_u32;
    let input_data = [42_u8, 84, 126, 255].repeat((width * height) as usize);
    let source = r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> parameters: vec4<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
if (id.x >= 8u || id.y >= 8u) { return; }
textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
}
"#;

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, input_data.clone()).unwrap();
    let output = graph
        .create_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    let shader = motionforge_gpu::ShaderId::new("motionforge.test.copy");
    graph.register_wgsl(shader.clone(), source).unwrap();
    graph
        .add_compute_pass(motionforge_gpu::ComputePass {
            label: "custom shader copy".into(),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: vec![0; 16],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let mut readback = executor
        .backend_mut()
        .begin_readback_rgba8(output, width, height)
        .unwrap();
    let actual = loop {
        if let Some(output) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
            break output;
        }
        std::thread::yield_now();
    };
    assert_eq!(actual, input_data);
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn executes_fused_exposure_gamma_and_matches_unfused_plan() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping fused shader GPU validation: {error}");
            return;
        }
    };
    let width = 8_u32;
    let height = 8_u32;
    let input_data = [64_u8, 128, 192, 255].repeat((width * height) as usize);
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, input_data).unwrap();
    let middle = graph
        .create_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    let output = graph
        .create_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    let exposure = ShaderId::new("motionforge.exposure");
    let gamma = ShaderId::new("motionforge.gamma");
    graph
        .register_wgsl(exposure.clone(), EXPOSURE_WGSL)
        .unwrap();
    graph.register_wgsl(gamma.clone(), GAMMA_WGSL).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "exposure".into(),
            shader: exposure,
            reads: vec![input],
            writes: vec![middle],
            workgroups: [1, 1, 1],
            parameters: [1.0_f32, 0.0, 0.0, 0.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect(),
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "gamma".into(),
            shader: gamma,
            reads: vec![middle],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: [2.0_f32, 0.0, 0.0, 0.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut unfused = Executor::new(backend);
    let mut first = unfused.execute(&frame, &plan).unwrap();
    let expected = unfused
        .backend_mut()
        .readback_rgba8(output, width, height)
        .unwrap();
    let _ = unfused.poll_submission(&mut first);
    let mut fused = Executor::new(WgpuBackend::new().unwrap());
    let (mut second, report) = fused.execute_optimized(&frame, &plan).unwrap();
    let actual = fused
        .backend_mut()
        .readback_rgba8(output, width, height)
        .unwrap();
    let _ = fused.poll_submission(&mut second);
    assert_eq!(report.fused_passes, 1);
    assert_eq!(actual, expected);
}

#[test]
fn frame_parameters_match_between_fused_and_unfused_exposure_gamma_graphs() {
    let mut unfused_backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
            panic!("MOTIONFORGE_REQUIRE_GPU=1 requires wgpu: {error}");
        }
        Err(error) => {
            eprintln!("SKIP fused frame parameters: no wgpu adapter: {error}");
            return;
        }
    };
    let mut fused_backend = WgpuBackend::new().expect("second backend uses the available adapter");
    let adapter_info = unfused_backend.context.adapter().get_info();
    eprintln!(
        "fused frame parameters adapter: {} ({:?}), driver {}",
        adapter_info.name, adapter_info.backend, adapter_info.driver
    );

    let width = 17_u32;
    let height = 9_u32;
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::STORAGE,
    );
    let input_pixels = [32_u8, 64, 96, 128].repeat((width * height) as usize);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    graph.add_upload(input, input_pixels.clone()).unwrap();
    let first = graph.create_texture(descriptor).unwrap();
    let middle = graph.create_texture(descriptor).unwrap();
    let output = graph.create_texture(descriptor).unwrap();
    let exposure = ShaderId::new("motionforge.exposure");
    let gamma = ShaderId::new("motionforge.gamma");
    graph
        .register_wgsl(exposure.clone(), EXPOSURE_WGSL)
        .unwrap();
    graph.register_wgsl(gamma.clone(), GAMMA_WGSL).unwrap();
    let first_pass = graph
        .add_compute_pass(ComputePass {
            label: "first dynamic exposure".into(),
            shader: exposure.clone(),
            reads: vec![input],
            writes: vec![first],
            workgroups: [3, 2, 1],
            parameters: [0.0_f32, 0.0, 0.0, 0.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect(),
        })
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "identity gamma".into(),
            shader: gamma,
            reads: vec![first],
            writes: vec![middle],
            workgroups: [3, 2, 1],
            parameters: [1.0_f32, 0.0, 0.0, 0.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect(),
        })
        .unwrap();
    let second_pass = graph
        .add_compute_pass(ComputePass {
            label: "second dynamic exposure".into(),
            shader: exposure,
            reads: vec![middle],
            writes: vec![output],
            workgroups: [3, 2, 1],
            parameters: [0.0_f32, 0.0, 0.0, 0.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect(),
        })
        .unwrap();
    let first_parameter = graph
        .register_f32_parameter(first_pass, "exposure.first", 0, -32.0, 32.0, "stops")
        .unwrap();
    let second_parameter = graph
        .register_f32_parameter(second_pass, "exposure.second", 0, -32.0, 32.0, "stops")
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(plan.parameter_slots().len(), 2);
    assert_eq!(plan.parameter_slots()[0].pass, first_pass);
    assert_eq!(plan.parameter_slots()[0].byte_offset, 0);
    assert_eq!(plan.parameter_slots()[1].pass, second_pass);
    assert_eq!(plan.parameter_slots()[1].byte_offset, 0);
    assert_eq!(
        plan.parameter_slots()[0].value_type,
        motionforge_gpu::GraphParameterType::F32
    );
    assert_eq!(plan.passes().len(), 4, "upload plus three compute passes");

    let mut fused_plan = plan.clone();
    let fusion = fused_plan.fuse_pointwise();
    assert_eq!(fusion.fused_passes, 1);
    assert_eq!(
        fused_plan.passes().len(),
        2,
        "upload plus fused compute pass"
    );
    assert_eq!(fused_plan.parameter_slots().len(), 2);
    assert!(
        fused_plan
            .parameter_slots()
            .iter()
            .all(|slot| slot.pass == first_pass)
    );
    assert_eq!(fused_plan.parameter_slots()[0].byte_offset, 0);
    assert_eq!(fused_plan.parameter_slots()[1].byte_offset, 32);
    assert_eq!(
        fused_plan.passes().iter().find_map(|pass| match pass {
            motionforge_gpu::Pass::Compute(compute) => Some(compute.workgroups),
            _ => None,
        }),
        Some([3, 2, 1]),
        "fusion preserves the partial-workgroup dispatch"
    );

    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    for (index, stops) in [[1.0_f32, 0.0_f32], [0.0, -1.0]].into_iter().enumerate() {
        let snapshot = GraphParameterSnapshot::try_new(vec![
            GraphParameterUpdate::new(first_parameter, GraphParameterValue::F32(stops[0])),
            GraphParameterUpdate::new(second_parameter, GraphParameterValue::F32(stops[1])),
        ])
        .unwrap();
        let expected_first = exposure_rgba8(
            &input_pixels,
            width,
            height,
            Exposure::new(stops[0]).unwrap(),
        )
        .unwrap();
        let expected_middle = motionforge_algorithms::gamma_rgba8(
            &expected_first,
            width,
            height,
            Gamma::new(1.0).unwrap(),
        )
        .unwrap();
        let expected = exposure_rgba8(
            &expected_middle,
            width,
            height,
            Exposure::new(stops[1]).unwrap(),
        )
        .unwrap();

        let (mut unfused_submission, mut unfused_readback) = unfused_backend
            .execute_with_readback_and_parameters(
                &frame,
                &plan,
                output,
                width,
                height,
                snapshot.clone(),
            )
            .unwrap();
        let mut unfused_pixels = Vec::new();
        while !unfused_backend
            .poll_readback_into(&mut unfused_readback, &mut unfused_pixels)
            .unwrap()
        {
            std::thread::yield_now();
        }
        assert_eq!(unfused_pixels, expected, "unfused oracle case {index}");
        while unfused_backend
            .poll_submission(&mut unfused_submission)
            .unwrap()
            == SubmissionStatus::Pending
        {
            std::thread::yield_now();
        }

        let (mut fused_submission, mut fused_readback) = fused_backend
            .execute_with_readback_and_parameters(
                &frame,
                &fused_plan,
                output,
                width,
                height,
                snapshot,
            )
            .unwrap();
        let mut fused_pixels = Vec::new();
        while !fused_backend
            .poll_readback_into(&mut fused_readback, &mut fused_pixels)
            .unwrap()
        {
            std::thread::yield_now();
        }
        assert_eq!(fused_pixels, expected, "fused oracle case {index}");
        assert_eq!(fused_pixels, unfused_pixels, "fusion parity case {index}");
        while fused_backend
            .poll_submission(&mut fused_submission)
            .unwrap()
            == SubmissionStatus::Pending
        {
            std::thread::yield_now();
        }
    }
}

#[test]
fn gpu_fft_matches_the_cpu_reference() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping GPU FFT validation: {error}");
            return;
        }
    };
    let width = 4_u32;
    let height = 4_u32;
    let input = (0..(width * height) as usize)
        .map(|index| Complex32::new(index as f32 * 0.25, (index % 3) as f32 - 1.0))
        .collect::<Vec<_>>();
    let mut input_data = Vec::with_capacity(input.len() * 16);
    for value in &input {
        input_data.extend(value.re.to_ne_bytes());
        input_data.extend(value.im.to_ne_bytes());
        input_data.extend(0.0_f32.to_ne_bytes());
        input_data.extend(1.0_f32.to_ne_bytes());
    }
    let mut graph = RenderGraph::new();
    let input_texture = graph
        .import_texture(TextureDesc::rgba32_float_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input_texture, input_data).unwrap();
    let output = Fft2d::forward(width, height)
        .unwrap()
        .add_to_graph(&mut graph, input_texture)
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba32_float_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    let expected = fft_2d(&input, width, height).unwrap();
    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let mut readback = executor
        .backend_mut()
        .begin_readback(output, width, height)
        .unwrap();
    let actual = loop {
        if let Some(bytes) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
            break bytes;
        }
        std::thread::yield_now();
    };
    for (index, expected_value) in expected.iter().enumerate() {
        let base = index * 16;
        let actual_re = f32::from_ne_bytes(actual[base..base + 4].try_into().unwrap());
        let actual_im = f32::from_ne_bytes(actual[base + 4..base + 8].try_into().unwrap());
        assert!(
            (actual_re - expected_value.re).abs() < 0.001,
            "real at {index}"
        );
        assert!(
            (actual_im - expected_value.im).abs() < 0.001,
            "imaginary at {index}"
        );
    }
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn gpu_phase_correlation_finds_translation() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping GPU phase-correlation validation: {error}");
            return;
        }
    };
    let width = 8_u32;
    let height = 8_u32;
    let mut reference = vec![0_u8; (width * height * 4) as usize];
    for y in 0..height {
        for x in 0..width {
            let value = ((x * 31 + y * 17) % 251) as u8;
            let offset = ((y * width + x) * 4) as usize;
            reference[offset..offset + 4].copy_from_slice(&[value, value / 2, 255 - value, 255]);
        }
    }
    let mut current = vec![0_u8; reference.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = (x + width - 1) % width;
            let source = ((y * width + source_x) * 4) as usize;
            let destination = ((y * width + x) * 4) as usize;
            current[destination..destination + 4].copy_from_slice(&reference[source..source + 4]);
        }
    }
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let reference_texture = graph.import_texture(descriptor).unwrap();
    let current_texture = graph.import_texture(descriptor).unwrap();
    graph
        .add_upload(reference_texture, reference.clone())
        .unwrap();
    graph.add_upload(current_texture, current.clone()).unwrap();
    let output = PhaseCorrelation::new(width, height)
        .unwrap()
        .add_to_graph(&mut graph, reference_texture, current_texture)
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let mut readback = executor
        .backend_mut()
        .begin_readback(output, width, height)
        .unwrap();
    let actual = loop {
        if let Some(bytes) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
            break bytes;
        }
        std::thread::yield_now();
    };
    let estimate = translation_from_correlation_surface(&actual, width, height).unwrap();
    assert_eq!(
        estimate.vector(),
        motionforge_algorithms::MotionVector { dx: 1, dy: 0 }
    );
    assert!(estimate.confidence() > 0.9);
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn gpu_panorama_reduces_registration_to_one_texel_and_matches_cpu_stitch_reference() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping GPU panorama validation: {error}");
            return;
        }
    };
    let (width, height) = (16_u32, 8_u32);
    let mut reference = vec![0_u8; (width * height * 4) as usize];
    for y in 0..height {
        for x in 0..width {
            let value = ((x * 31 + y * 17 + x * y * 13) % 251) as u8;
            let offset = ((y * width + x) * 4) as usize;
            reference[offset..offset + 4].copy_from_slice(&[value, value / 2, 255 - value, 255]);
        }
    }
    let mut current = vec![0_u8; reference.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = (x + width - 2) % width;
            let source = ((y * width + source_x) * 4) as usize;
            let destination = ((y * width + x) * 4) as usize;
            current[destination..destination + 4].copy_from_slice(&reference[source..source + 4]);
        }
    }
    let expected_alignment = phase_correlate_rgba8(&reference, &current, width, height).unwrap();
    assert_eq!(
        expected_alignment.vector(),
        motionforge_algorithms::MotionVector { dx: 2, dy: 0 }
    );

    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut registration_graph = RenderGraph::new();
    let reference_texture = registration_graph.import_texture(descriptor).unwrap();
    let current_texture = registration_graph.import_texture(descriptor).unwrap();
    registration_graph
        .add_upload(reference_texture, reference.clone())
        .unwrap();
    registration_graph
        .add_upload(current_texture, current.clone())
        .unwrap();
    let registration = PanoramaRegistration::new(width, height).unwrap();
    let control_texture = registration
        .add_to_graph(&mut registration_graph, reference_texture, current_texture)
        .unwrap();
    let registration_plan = registration_graph.finish().unwrap();
    assert_eq!(
        registration_plan
            .textures()
            .iter()
            .find(|texture| texture.id == control_texture)
            .unwrap()
            .desc
            .extent,
        Extent::new_2d(1, 1)
    );
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let mut registration_submission = executor.execute(&frame, &registration_plan).unwrap();
    let control = executor
        .backend_mut()
        .readback_rgba32_float(control_texture, 1, 1)
        .unwrap();
    assert_eq!(
        control.len(),
        16,
        "registration reads one RGBA32Float texel"
    );
    let alignment = registration.decode(&control).unwrap();
    assert_eq!(alignment.translation(), expected_alignment.vector());
    assert!(alignment.confidence() >= 0.05);
    assert_eq!(
        executor
            .poll_submission(&mut registration_submission)
            .unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );

    let mut stitch_graph = RenderGraph::new();
    let reference_texture = stitch_graph.import_texture(descriptor).unwrap();
    let current_texture = stitch_graph.import_texture(descriptor).unwrap();
    stitch_graph
        .add_upload(reference_texture, reference.clone())
        .unwrap();
    stitch_graph
        .add_upload(current_texture, current.clone())
        .unwrap();
    let output = PanoramaStitch::new(3)
        .unwrap()
        .add_to_graph(
            &mut stitch_graph,
            reference_texture,
            current_texture,
            alignment,
        )
        .unwrap();
    assert_eq!(output.extent, Extent::new_2d(18, 8));
    assert_eq!(output.origin, (-2, 0));
    let stitch_plan = stitch_graph.finish().unwrap();
    let mut stitch_submission = executor.execute(&frame, &stitch_plan).unwrap();
    let actual = executor
        .backend_mut()
        .readback_rgba8(output.texture, output.extent.width, output.extent.height)
        .unwrap();
    let expected = stitch_panorama_rgba8(
        &reference,
        &current,
        width,
        height,
        expected_alignment.vector(),
        3,
    )
    .unwrap();
    assert_eq!(output.extent, expected.extent);
    assert_eq!(output.origin, expected.origin);
    let maximum_error = actual
        .iter()
        .zip(&expected.pixels)
        .map(|(actual, expected)| actual.abs_diff(*expected))
        .max()
        .unwrap_or(0);
    assert!(
        maximum_error <= 1,
        "GPU panorama differs from CPU stitch oracle by {maximum_error} channel levels"
    );
    assert_eq!(
        executor.poll_submission(&mut stitch_submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn gpu_panorama_grid_registers_vertical_and_horizontal_edges_and_matches_cpu_reference() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!("GPU is required for panorama grid validation: {error}");
            }
            eprintln!("skipping GPU panorama grid validation: {error}");
            return;
        }
    };

    let (width, height, scene_width, scene_height) = (64_u32, 64_u32, 96_u32, 96_u32);
    let mut scene = vec![0_u8; (scene_width * scene_height * 4) as usize];
    for y in 0..scene_height {
        for x in 0..scene_width {
            let value = ((x * 31 + y * 17 + x * y * 13 + x * x * 7 + y * y * 11) % 251) as u8;
            let index = ((y * scene_width + x) * 4) as usize;
            scene[index..index + 4].copy_from_slice(&[
                value,
                value.wrapping_mul(73).wrapping_add((y * 19) as u8),
                255_u8.wrapping_sub(value).wrapping_add((x * 3) as u8),
                255,
            ]);
        }
    }
    let crop_origins = [(0_u32, 0_u32), (24, 0), (0, 24), (24, 24)];
    let images: [Vec<u8>; 4] = std::array::from_fn(|image_index| {
        let (origin_x, origin_y) = crop_origins[image_index];
        let mut crop = vec![0_u8; (width * height * 4) as usize];
        for y in 0..height {
            let source_start = (((origin_y + y) * scene_width + origin_x) * 4) as usize;
            let destination_start = (y * width * 4) as usize;
            let row_bytes = (width * 4) as usize;
            crop[destination_start..destination_start + row_bytes]
                .copy_from_slice(&scene[source_start..source_start + row_bytes]);
        }
        crop
    });

    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut registration_graph = RenderGraph::new();
    let source_textures: [motionforge_gpu::TextureId; 4] =
        std::array::from_fn(|_| registration_graph.import_texture(descriptor).unwrap());
    for (texture, pixels) in source_textures.iter().copied().zip(&images) {
        registration_graph
            .add_upload(texture, pixels.clone())
            .unwrap();
    }
    let edge_indices = [(0_usize, 1_usize), (0, 2), (1, 3), (2, 3)];
    let registrations = [
        PanoramaRegistration::new(width, height).unwrap(),
        PanoramaRegistration::new(width, height).unwrap(),
        PanoramaRegistration::new(width, height).unwrap(),
        PanoramaRegistration::new(width, height).unwrap(),
    ];
    let control_textures: [motionforge_gpu::TextureId; 4] = std::array::from_fn(|edge_index| {
        let (reference_index, current_index) = edge_indices[edge_index];
        registrations[edge_index]
            .add_to_graph(
                &mut registration_graph,
                source_textures[reference_index],
                source_textures[current_index],
            )
            .unwrap()
    });
    let registration_plan = registration_graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let mut registration_submission = executor.execute(&frame, &registration_plan).unwrap();
    let mut control_tickets: [ReadbackTicket; 4] = std::array::from_fn(|index| {
        executor
            .backend_mut()
            .begin_readback_rgba32_float_for_submission(
                &registration_submission,
                control_textures[index],
                1,
                1,
            )
            .unwrap()
    });
    let alignments: [motionforge_algorithms::PanoramaAlignment; 4] =
        std::array::from_fn(|edge_index| {
            let record = loop {
                if let Some(record) = executor
                    .backend_mut()
                    .poll_readback(&mut control_tickets[edge_index])
                    .unwrap()
                {
                    break record;
                }
                std::thread::yield_now();
            };
            assert_eq!(record.len(), 16, "each edge returns one control texel");
            registrations[edge_index].decode(&record).unwrap()
        });
    assert_eq!(
        executor
            .poll_submission(&mut registration_submission)
            .unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
    for alignment in alignments {
        assert!(
            alignment.confidence() >= 0.05,
            "each horizontal and vertical edge must have a valid confidence"
        );
    }
    let layout = PanoramaGridAlignment::from_2x2_edges(alignments).unwrap();
    assert_eq!(layout.origins(), [(0, 0), (24, 0), (0, 24), (24, 24)]);

    let mut stitch_graph = RenderGraph::new();
    let stitch_textures: [motionforge_gpu::TextureId; 4] =
        std::array::from_fn(|_| stitch_graph.import_texture(descriptor).unwrap());
    for (texture, pixels) in stitch_textures.iter().copied().zip(&images) {
        stitch_graph.add_upload(texture, pixels.clone()).unwrap();
    }
    let panorama = PanoramaStitch::new(16)
        .unwrap()
        .add_grid_to_graph(&mut stitch_graph, stitch_textures, layout)
        .unwrap();
    assert_eq!(panorama.origin, (0, 0));
    assert_eq!(panorama.extent, Extent::new_2d(88, 88));
    let stitch_plan = stitch_graph.finish().unwrap();
    assert_eq!(
        stitch_plan.passes().len(),
        5,
        "four uploads and one stitch pass"
    );
    let Pass::Compute(stitch_pass) = stitch_plan.passes().last().unwrap() else {
        panic!("panorama grid must end in a compute pass");
    };
    assert_eq!(
        stitch_pass.shader,
        ShaderId::new("motionforge.panorama.grid_stitch")
    );
    assert_eq!(stitch_pass.reads, stitch_textures);
    assert_eq!(stitch_pass.writes, vec![panorama.texture]);
    assert_eq!(stitch_pass.workgroups, [6, 6, 1]);

    let mut stitch_submission = executor.execute(&frame, &stitch_plan).unwrap();
    let actual = executor
        .backend_mut()
        .readback_rgba8(
            panorama.texture,
            panorama.extent.width,
            panorama.extent.height,
        )
        .unwrap();
    let source_refs = images.each_ref().map(Vec::as_slice);
    let expected = stitch_panorama_grid_rgba8(&source_refs, width, height, layout, 16).unwrap();
    assert_eq!(panorama.extent, expected.extent);
    assert_eq!(panorama.origin, expected.origin);
    let maximum_error = actual
        .iter()
        .zip(&expected.pixels)
        .map(|(actual, expected)| actual.abs_diff(*expected))
        .max()
        .unwrap_or(0);
    assert!(
        maximum_error <= 1,
        "GPU panorama grid differs from CPU oracle by {maximum_error} channel levels"
    );
    assert_eq!(
        executor.poll_submission(&mut stitch_submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn gpu_panorama_rejects_ambiguous_flat_registration_from_the_compact_control_texel() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!("GPU is required for panorama validation: {error}");
            }
            eprintln!("skipping GPU panorama ambiguity validation: {error}");
            return;
        }
    };
    let (width, height) = (16_u32, 8_u32);
    let flat = [96_u8, 96, 96, 255].repeat((width * height) as usize);
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let reference = graph.import_texture(descriptor).unwrap();
    let current = graph.import_texture(descriptor).unwrap();
    graph.add_upload(reference, flat.clone()).unwrap();
    graph.add_upload(current, flat).unwrap();
    let registration = PanoramaRegistration::new(width, height).unwrap();
    let control = registration
        .add_to_graph(&mut graph, reference, current)
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let record = executor
        .backend_mut()
        .readback_rgba32_float(control, 1, 1)
        .unwrap();
    assert_eq!(
        record.len(),
        16,
        "only the compact control texel is read back"
    );
    assert!(matches!(
        registration.decode(&record),
        Err(PanoramaError::AmbiguousPeak { .. })
    ));
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn gpu_multifocus_laplacian_stack_matches_cpu_reference_at_640x360() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping GPU multifocus validation: {error}");
            return;
        }
    };
    let (width, height) = (640_u32, 360_u32);
    let make_frame = |focus_left: bool| {
        let mut pixels = vec![0_u8; (width * height * 4) as usize];
        for y in 0..height {
            for x in 0..width {
                let in_focus = (x < width / 2) == focus_left;
                let value = if in_focus && x % 2 == 0 {
                    224
                } else if in_focus {
                    32
                } else {
                    128
                };
                let offset = ((y * width + x) * 4) as usize;
                let alpha = if focus_left {
                    ((x + y) % 255) as u8
                } else {
                    255
                };
                pixels[offset..offset + 4].copy_from_slice(&[value, value, value, alpha]);
            }
        }
        pixels
    };
    let images = [make_frame(true), make_frame(false)];
    let expected = focus_stack_rgba8(&images, width, height, 6).unwrap();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input_a = graph.import_texture(desc).unwrap();
    let input_b = graph.import_texture(desc).unwrap();
    graph.add_upload(input_a, images[0].clone()).unwrap();
    graph.add_upload(input_b, images[1].clone()).unwrap();
    let output = FocusStack::new(6)
        .unwrap()
        .add_to_graph(&mut graph, &[input_a, input_b])
        .unwrap();
    let plan = graph.finish().unwrap();
    assert!(plan.passes().len() >= 25);
    assert!(plan.passes().iter().any(|pass| matches!(pass, Pass::Compute(pass) if pass.label.contains("focus weights and Laplacian blend"))));
    let mut executor = Executor::new(backend);
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let actual = executor
        .backend_mut()
        .readback_rgba8(output, width, height)
        .unwrap();
    let max_error = actual
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| actual.abs_diff(*expected))
        .max()
        .unwrap_or(0);
    assert!(
        max_error <= 3,
        "GPU focus-stack output differs from CPU reference by up to {max_error} levels"
    );
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn gpu_multifocus_processes_all_original_frames_at_native_resolution() {
    const SOURCE_WIDTH: u32 = 1280;
    const SOURCE_HEIGHT: u32 = 960;
    const PROXY_WIDTH: u32 = 160;
    const PROXY_HEIGHT: u32 = 120;
    const FRAME_COUNT: usize = 15;
    let gpu_required = std::env::var("MOTIONFORGE_REQUIRE_GPU").is_ok_and(|value| value == "1");
    let ffmpeg = Command::new("ffmpeg").arg("-version").output();
    match ffmpeg {
        Ok(output) if output.status.success() => {}
        result if gpu_required => panic!("required multifocus fixture needs ffmpeg: {result:?}"),
        _ => {
            eprintln!("skipping multifocus fixture: ffmpeg CLI is unavailable");
            return;
        }
    }
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) if gpu_required => {
            panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}")
        }
        Err(error) => {
            eprintln!("skipping multifocus fixture: {error}");
            return;
        }
    };
    let fixture_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/multifocus/input");
    let mut images = Vec::with_capacity(FRAME_COUNT);
    for index in 1..=FRAME_COUNT {
        let path = fixture_dir.join(format!("frame-{index:03}.jpg"));
        let decoded = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&path)
            .args(["-f", "rawvideo", "-pix_fmt", "rgba", "-"])
            .output()
            .unwrap_or_else(|error| panic!("ffmpeg failed to decode {}: {error}", path.display()));
        assert!(
            decoded.status.success(),
            "failed to decode {}",
            path.display()
        );
        assert_eq!(
            decoded.stdout.len(),
            (SOURCE_WIDTH * SOURCE_HEIGHT * 4) as usize,
            "unexpected native pixel extent for {}",
            path.display()
        );
        images.push(decoded.stdout);
    }

    let proxies = images
        .iter()
        .map(|image| {
            resize_rgba8(
                image,
                SOURCE_WIDTH,
                SOURCE_HEIGHT,
                PROXY_WIDTH,
                PROXY_HEIGHT,
                motionforge_algorithms::ResizeFilter::Bilinear,
            )
            .unwrap()
            .pixels
        })
        .collect::<Vec<_>>();
    let registration = SimilarityRegistration::new(
        SimilarityRegistrationConfig::new(0.15, 0.75, 1.25, 0.50)
            .unwrap()
            .with_maximum_iterations(200)
            .unwrap(),
    );
    let mut warps = vec![AffineWarp::identity()];
    let mut confidence = vec![1.0_f32];
    let mut overlap = vec![1.0_f32];
    let mut iterations = vec![0_usize];
    let mut cumulative = AffineWarp::identity();
    for index in 1..FRAME_COUNT {
        let estimate = registration
            .estimate_rgba8(
                &proxies[index - 1],
                &proxies[index],
                PROXY_WIDTH,
                PROXY_HEIGHT,
            )
            .unwrap_or_else(|error| panic!("frame {:03} registration failed: {error}", index + 1));
        assert!(
            estimate.confidence > 0.65,
            "frame {:03} confidence is too low",
            index + 1
        );
        assert!(estimate.iterations_used <= 200);
        cumulative = compose_test_affine(
            proxy_to_native_test(estimate.reference_to_moving),
            cumulative,
        );
        warps.push(cumulative);
        confidence.push(estimate.confidence);
        overlap.push(estimate.overlap_ratio);
        iterations.push(estimate.iterations_used);
    }
    let (crop_center, crop_scale) = common_native_crop_test(&warps, SOURCE_WIDTH, SOURCE_HEIGHT)
        .expect("all source transforms should have a common crop");
    let output_width = ((SOURCE_WIDTH - 1) as f32 * crop_scale * 0.97).floor() as u32 + 1;
    let output_height = ((SOURCE_HEIGHT - 1) as f32 * crop_scale * 0.97).floor() as u32 + 1;
    assert!((1190..=1237).contains(&output_width));
    assert!((894..=930).contains(&output_height));
    let crop_start = [
        crop_center[0] - (output_width - 1) as f32 * 0.5,
        crop_center[1] - (output_height - 1) as f32 * 0.5,
    ];
    let final_warps = warps
        .iter()
        .map(|warp| compose_test_crop(*warp, crop_start))
        .collect::<Vec<_>>();

    let mut expected_inputs = final_warps
        .iter()
        .zip(&images)
        .map(|(warp, image)| {
            warp_rgba8_affine_to_extent(
                image,
                SOURCE_WIDTH,
                SOURCE_HEIGHT,
                output_width,
                output_height,
                *warp,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let expected_focused =
        focus_stack_rgba8(&expected_inputs, output_width, output_height, 6).unwrap();
    expected_inputs.clear();
    let expected = Sharpen::new(1.0)
        .unwrap()
        .apply_rgba8(&expected_focused, output_width, output_height)
        .unwrap();

    let source_desc = TextureDesc::rgba8_2d(
        SOURCE_WIDTH,
        SOURCE_HEIGHT,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let output_desc = TextureDesc::rgba8_2d(
        output_width,
        output_height,
        TextureUsage::SAMPLED | TextureUsage::STORAGE,
    );
    let mut graph = RenderGraph::new();
    let mut aligned = Vec::with_capacity(FRAME_COUNT);
    for (image, warp) in images.iter().zip(&final_warps) {
        let source = graph.import_texture(source_desc).unwrap();
        graph.add_upload(source, image.clone()).unwrap();
        aligned.push(
            warp.add_to_graph_with_extent(
                &mut graph,
                source,
                Extent::new_2d(output_width, output_height),
            )
            .unwrap(),
        );
    }
    let focused_texture = FocusStack::new(6)
        .unwrap()
        .add_to_graph(&mut graph, &aligned)
        .unwrap();
    let sharpened = graph.create_texture(output_desc).unwrap();
    let sharpen_shader = ShaderId::new("motionforge.sharpen");
    graph
        .register_wgsl(sharpen_shader.clone(), SHARPEN_WGSL)
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "sharpen focused multifocus stack".into(),
            shader: sharpen_shader,
            reads: vec![focused_texture],
            writes: vec![sharpened],
            workgroups: [output_width.div_ceil(16), output_height.div_ceil(16), 1],
            parameters: Sharpen::new(1.0).unwrap().parameters(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    assert!(plan.passes().len() > 250);
    let allocation_plan = plan.allocation_plan();
    assert!(allocation_plan.slot_count() > 0);
    assert!(allocation_plan.peak_live_resources() >= FRAME_COUNT);
    let frame = FrameDesc {
        image: source_desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let mut focused_ticket = executor
        .backend_mut()
        .begin_readback(focused_texture, output_width, output_height)
        .unwrap();
    let mut sharpened_ticket = executor
        .backend_mut()
        .begin_readback(sharpened, output_width, output_height)
        .unwrap();
    let actual_focused = loop {
        if let Some(bytes) = executor
            .backend_mut()
            .poll_readback(&mut focused_ticket)
            .unwrap()
        {
            break bytes;
        }
        std::thread::yield_now();
    };
    let focused_max_error = actual_focused
        .iter()
        .zip(&expected_focused)
        .map(|(actual, expected)| actual.abs_diff(*expected))
        .max()
        .unwrap_or(0);
    let actual = loop {
        if let Some(bytes) = executor
            .backend_mut()
            .poll_readback(&mut sharpened_ticket)
            .unwrap()
        {
            break bytes;
        }
        std::thread::yield_now();
    };
    let max_error = actual
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| actual.abs_diff(*expected))
        .max()
        .unwrap_or(0);
    assert!(
        max_error <= 6,
        "native multifocus GPU output differs from CPU oracle by {max_error}"
    );
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
    assert!(
        focused_max_error <= 3,
        "native FocusStack differs from CPU oracle by {focused_max_error}"
    );
    eprintln!(
        "native multifocus verified: 15 inputs, {output_width}x{output_height}, FocusStack max error {focused_max_error}, sharpened max error {max_error}, confidence {:?}, overlap {:?}, iterations {:?}",
        confidence, overlap, iterations
    );
}

fn proxy_to_native_test(warp: AffineWarp) -> AffineWarp {
    let scale = 1280.0 / 160.0;
    let offset = (scale - 1.0) * 0.5;
    AffineWarp::new(
        [
            warp.x[0],
            warp.x[1],
            scale * warp.x[2] + offset * (1.0 - warp.x[0] - warp.x[1]),
        ],
        [
            warp.y[0],
            warp.y[1],
            scale * warp.y[2] + offset * (1.0 - warp.y[0] - warp.y[1]),
        ],
    )
}

fn compose_test_affine(outer: AffineWarp, inner: AffineWarp) -> AffineWarp {
    AffineWarp::new(
        [
            outer.x[0] * inner.x[0] + outer.x[1] * inner.y[0],
            outer.x[0] * inner.x[1] + outer.x[1] * inner.y[1],
            outer.x[0] * inner.x[2] + outer.x[1] * inner.y[2] + outer.x[2],
        ],
        [
            outer.y[0] * inner.x[0] + outer.y[1] * inner.y[0],
            outer.y[0] * inner.x[1] + outer.y[1] * inner.y[1],
            outer.y[0] * inner.x[2] + outer.y[1] * inner.y[2] + outer.y[2],
        ],
    )
}

fn compose_test_crop(warp: AffineWarp, start: [f32; 2]) -> AffineWarp {
    AffineWarp::new(
        [
            warp.x[0],
            warp.x[1],
            warp.x[0] * start[0] + warp.x[1] * start[1] + warp.x[2],
        ],
        [
            warp.y[0],
            warp.y[1],
            warp.y[0] * start[0] + warp.y[1] * start[1] + warp.y[2],
        ],
    )
}

fn common_native_crop_test(
    warps: &[AffineWarp],
    width: u32,
    height: u32,
) -> Option<([f32; 2], f32)> {
    let mut low = 0.0_f32;
    let mut high = 1.0_f32;
    let mut center = [0.0, 0.0];
    for _ in 0..28 {
        let scale = (low + high) * 0.5;
        let half_width = (width - 1) as f32 * scale * 0.5;
        let half_height = (height - 1) as f32 * scale * 0.5;
        let mut polygon = vec![
            [0.0, 0.0],
            [(width - 1) as f32, 0.0],
            [(width - 1) as f32, (height - 1) as f32],
            [0.0, (height - 1) as f32],
        ];
        for warp in warps {
            let rx = warp.x[0].abs() * half_width + warp.x[1].abs() * half_height;
            let ry = warp.y[0].abs() * half_width + warp.y[1].abs() * half_height;
            for (a, b, limit) in [
                (warp.x[0], warp.x[1], (width - 3) as f32 - rx - warp.x[2]),
                (-warp.x[0], -warp.x[1], warp.x[2] - rx - 2.0),
                (warp.y[0], warp.y[1], (height - 3) as f32 - ry - warp.y[2]),
                (-warp.y[0], -warp.y[1], warp.y[2] - ry - 2.0),
            ] {
                polygon = clip_test_half_plane(&polygon, a, b, limit);
            }
            if polygon.len() < 3 {
                break;
            }
        }
        if polygon.len() >= 3 {
            low = scale;
            let sum = polygon
                .iter()
                .fold([0.0, 0.0], |sum, p| [sum[0] + p[0], sum[1] + p[1]]);
            center = [sum[0] / polygon.len() as f32, sum[1] / polygon.len() as f32];
        } else {
            high = scale;
        }
    }
    (low > 0.05).then_some((center, low))
}

fn clip_test_half_plane(polygon: &[[f32; 2]], a: f32, b: f32, limit: f32) -> Vec<[f32; 2]> {
    if polygon.is_empty() {
        return Vec::new();
    }
    let mut result = Vec::new();
    let mut previous = *polygon.last().unwrap();
    let mut previous_distance = a * previous[0] + b * previous[1] - limit;
    for current in polygon.iter().copied() {
        let distance = a * current[0] + b * current[1] - limit;
        if (previous_distance <= 0.0) != (distance <= 0.0) {
            let t = previous_distance / (previous_distance - distance);
            result.push([
                previous[0] + t * (current[0] - previous[0]),
                previous[1] + t * (current[1] - previous[1]),
            ]);
        }
        if distance <= 0.0 {
            result.push(current);
        }
        previous = current;
        previous_distance = distance;
    }
    result
}

#[test]
fn gpu_dense_optical_flow_matches_scalar_reference_for_the_full_field_and_border() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping GPU dense-flow validation: {error}");
            return;
        }
    };
    let width = 53_u32;
    let height = 47_u32;
    let mut reference = vec![0_u8; (width * height * 4) as usize];
    for y in 0..height {
        for x in 0..width {
            let value = ((x * 19 + y * 37 + (x * y) % 29) % 251) as u8;
            let offset = ((y * width + x) * 4) as usize;
            reference[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    let mut current = vec![0_u8; reference.len()];
    for y in 0..height {
        for x in 0..width {
            let source_x = (x + width - 1) % width;
            let source = ((y * width + source_x) * 4) as usize;
            let destination = ((y * width + x) * 4) as usize;
            current[destination..destination + 4].copy_from_slice(&reference[source..source + 4]);
        }
    }
    let mut executor = Executor::new(backend);
    for radius in [1_u32, 3, 5, 9, 16] {
        let expected =
            scalar_dense_flow_reference_for_gpu(&reference, &current, width, height, radius);
        let mut graph = RenderGraph::new();
        let descriptor = TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let reference_texture = graph.import_texture(descriptor).unwrap();
        let current_texture = graph.import_texture(descriptor).unwrap();
        graph
            .add_upload(reference_texture, reference.clone())
            .unwrap();
        graph.add_upload(current_texture, current.clone()).unwrap();
        let output = DenseOpticalFlow::new(width, height, radius)
            .unwrap()
            .add_to_graph(&mut graph, reference_texture, current_texture)
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: descriptor,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: u64::from(radius),
        };
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let mut readback = executor
            .backend_mut()
            .begin_readback(output, width, height)
            .unwrap();
        let actual = loop {
            if let Some(bytes) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
                break bytes;
            }
            std::thread::yield_now();
        };
        for (index, expected) in expected.iter().enumerate() {
            let x = index as u32 % width;
            let y = index as u32 / width;
            let base = index * 16;
            let actual_dx = f32::from_ne_bytes(actual[base..base + 4].try_into().unwrap());
            let actual_dy = f32::from_ne_bytes(actual[base + 4..base + 8].try_into().unwrap());
            let actual_confidence =
                f32::from_ne_bytes(actual[base + 8..base + 12].try_into().unwrap());
            let actual_w = f32::from_ne_bytes(actual[base + 12..base + 16].try_into().unwrap());
            assert_eq!(
                actual_confidence > 0.0,
                expected[2] > 0.0,
                "GPU dense flow singularity mismatch at r={radius}, ({x}, {y}): actual={actual_confidence:?}, expected={:?}",
                expected[2]
            );
            for (channel, actual, expected) in [
                ("dx", actual_dx, expected[0]),
                ("dy", actual_dy, expected[1]),
                ("confidence", actual_confidence, expected[2]),
            ] {
                assert!(
                    (actual - expected).abs() <= 0.001,
                    "GPU dense flow {channel} mismatch at r={radius}, ({x}, {y}): actual={actual:?}, expected={expected:?}"
                );
            }
            assert_eq!(actual_w, 1.0, "GPU flow alpha channel at ({x}, {y})");

            let border = radius + 1;
            if x < border || y < border || x + border >= width || y + border >= height {
                assert_eq!(actual_dx, 0.0, "border dx at r={radius}, ({x}, {y})");
                assert_eq!(actual_dy, 0.0, "border dy at r={radius}, ({x}, {y})");
                assert_eq!(
                    actual_confidence, 0.0,
                    "border confidence at r={radius}, ({x}, {y})"
                );
            }
        }
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }
}

#[test]
fn gpu_dense_optical_flow_preserves_byte_scale_low_contrast_classification() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping GPU low-contrast dense-flow validation: {error}");
            return;
        }
    };
    let width = 19_u32;
    let height = 15_u32;
    let mut reference = vec![0_u8; (width * height * 4) as usize];
    let mut current = vec![0_u8; reference.len()];
    for y in 0..height {
        for x in 0..width {
            let value = 100 + ((x * 17 + y * 29 + x * y * 3) % 4) as u8;
            let offset = ((y * width + x) * 4) as usize;
            reference[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    for y in 0..height {
        for x in 0..width {
            let source_x = (x + width - 1) % width;
            let source = ((y * width + source_x) * 4) as usize;
            let destination = ((y * width + x) * 4) as usize;
            current[destination..destination + 4].copy_from_slice(&reference[source..source + 4]);
        }
    }
    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let reference_texture = graph.import_texture(descriptor).unwrap();
    let current_texture = graph.import_texture(descriptor).unwrap();
    graph
        .add_upload(reference_texture, reference.clone())
        .unwrap();
    graph.add_upload(current_texture, current.clone()).unwrap();
    let flat_reference = vec![100_u8; (width * height * 4) as usize];
    let flat_current = flat_reference.clone();
    let flat_reference_texture = graph.import_texture(descriptor).unwrap();
    let flat_current_texture = graph.import_texture(descriptor).unwrap();
    graph
        .add_upload(flat_reference_texture, flat_reference.clone())
        .unwrap();
    graph
        .add_upload(flat_current_texture, flat_current.clone())
        .unwrap();
    let mut outputs = Vec::new();
    for radius in [2_u32, 5] {
        outputs.push((
            radius,
            false,
            DenseOpticalFlow::new(width, height, radius)
                .unwrap()
                .add_to_graph(&mut graph, reference_texture, current_texture)
                .unwrap(),
        ));
        outputs.push((
            radius,
            true,
            DenseOpticalFlow::new(width, height, radius)
                .unwrap()
                .add_to_graph(&mut graph, flat_reference_texture, flat_current_texture)
                .unwrap(),
        ));
    }
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    for (radius, is_flat, output) in outputs {
        let (source_reference, source_current, label) = if is_flat {
            (&flat_reference, &flat_current, "flat singular")
        } else {
            (&reference, &current, "low-contrast translated")
        };
        let expected = scalar_dense_flow_reference_for_gpu(
            source_reference,
            source_current,
            width,
            height,
            radius,
        );
        if is_flat {
            assert!(expected.iter().all(|sample| sample[2] == 0.0));
        } else {
            assert!(
                expected.iter().any(|sample| sample[2] > 0.0),
                "{label} fixture at r={radius} must contain CPU-classified nonsingular windows"
            );
        }
        let mut readback = executor
            .backend_mut()
            .begin_readback(output, width, height)
            .unwrap();
        let actual = loop {
            if let Some(bytes) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
                break bytes;
            }
            std::thread::yield_now();
        };
        assert_gpu_dense_flow_matches_oracle(&actual, &expected, width, height, radius, label);
    }
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn gpu_dense_optical_flow_preserves_near_cutoff_classification() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("MOTIONFORGE_REQUIRE_GPU=1 but wgpu is unavailable: {error}");
            }
            eprintln!("skipping near-cutoff dense-flow validation: {error}");
            return;
        }
    };
    let width = 19_u32;
    let height = 19_u32;
    let radius = 7_u32;
    let mut reference = vec![0_u8; (width * height * 4) as usize];
    for y in 0..height {
        for x in 0..width {
            let base = ((y * width + x) * 4) as usize;
            reference[base..base + 4].copy_from_slice(&[
                40 + 9 * y as u8,
                160 - 4 * y as u8,
                160 - 3 * y as u8 + x as u8,
                255,
            ]);
        }
    }
    let center = ((9 * width + 9) * 4) as usize;
    reference[center] += 9;
    reference[center + 1] -= 4;
    reference[center + 2] -= 3;
    let current = reference.clone();
    let expected = scalar_dense_flow_reference_for_gpu(&reference, &current, width, height, radius);
    let center_index = (9 * width + 9) as usize;
    let center_confidence = expected[center_index][2];
    assert!(
        center_confidence > 0.0 && center_confidence < 1.0e-6,
        "near-cutoff fixture center must be CPU-classified nonsingular with confidence below 1e-6; got {center_confidence:?}"
    );

    let mut graph = RenderGraph::new();
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let reference_texture = graph.import_texture(descriptor).unwrap();
    let current_texture = graph.import_texture(descriptor).unwrap();
    graph
        .add_upload(reference_texture, reference.clone())
        .unwrap();
    graph.add_upload(current_texture, current).unwrap();
    let output = DenseOpticalFlow::new(width, height, radius)
        .unwrap()
        .add_to_graph(&mut graph, reference_texture, current_texture)
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let mut readback = executor
        .backend_mut()
        .begin_readback(output, width, height)
        .unwrap();
    let actual = loop {
        if let Some(bytes) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
            break bytes;
        }
        std::thread::yield_now();
    };
    assert_gpu_dense_flow_matches_oracle(&actual, &expected, width, height, radius, "near-cutoff");
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

fn assert_gpu_dense_flow_matches_oracle(
    actual: &[u8],
    expected: &[[f32; 3]],
    width: u32,
    height: u32,
    radius: u32,
    label: &str,
) {
    for (index, expected) in expected.iter().enumerate() {
        let x = index as u32 % width;
        let y = index as u32 / width;
        let base = index * 16;
        let actual_dx = f32::from_ne_bytes(actual[base..base + 4].try_into().unwrap());
        let actual_dy = f32::from_ne_bytes(actual[base + 4..base + 8].try_into().unwrap());
        let actual_confidence = f32::from_ne_bytes(actual[base + 8..base + 12].try_into().unwrap());
        let actual_w = f32::from_ne_bytes(actual[base + 12..base + 16].try_into().unwrap());
        assert_eq!(
            actual_confidence > 0.0,
            expected[2] > 0.0,
            "GPU {label} singularity mismatch at r={radius}, ({x}, {y}): actual={actual_confidence:?}, expected={:?}",
            expected[2]
        );
        for (channel, actual, expected) in [
            ("dx", actual_dx, expected[0]),
            ("dy", actual_dy, expected[1]),
            ("confidence", actual_confidence, expected[2]),
        ] {
            assert!(
                (actual - expected).abs() <= 0.001,
                "GPU {label} {channel} mismatch at r={radius}, ({x}, {y}): actual={actual:?}, expected={expected:?}"
            );
        }
        assert_eq!(actual_w, 1.0, "GPU {label} alpha mismatch at ({x}, {y})");

        let border = radius + 1;
        if x < border || y < border || x + border >= width || y + border >= height {
            assert_eq!(actual_dx, 0.0, "GPU {label} border dx at ({x}, {y})");
            assert_eq!(actual_dy, 0.0, "GPU {label} border dy at ({x}, {y})");
            assert_eq!(
                actual_confidence, 0.0,
                "GPU {label} border confidence at ({x}, {y})"
            );
        }
    }
}

fn scalar_dense_flow_reference_for_gpu(
    reference: &[u8],
    current: &[u8],
    width: u32,
    height: u32,
    radius: u32,
) -> Vec<[f32; 3]> {
    let luma = |image: &[u8]| {
        image
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                0.299 * f32::from(pixel[0])
                    + 0.587 * f32::from(pixel[1])
                    + 0.114 * f32::from(pixel[2])
            })
            .collect::<Vec<_>>()
    };
    let reference = luma(reference);
    let current = luma(current);
    let mut field = vec![[0.0; 3]; (width * height) as usize];
    let radius = radius as i32;
    for y in radius + 1..height as i32 - radius - 1 {
        for x in radius + 1..width as i32 - radius - 1 {
            let mut xx = 0.0_f32;
            let mut xy = 0.0_f32;
            let mut yy = 0.0_f32;
            let mut xt = 0.0_f32;
            let mut yt = 0.0_f32;
            let mut gradient_energy = 0.0_f32;
            for sample_y in (y - radius)..=(y + radius) {
                for sample_x in (x - radius)..=(x + radius) {
                    let center = (sample_y as u32 * width + sample_x as u32) as usize;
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
                field[(y as u32 * width + x as u32) as usize] = [dx, dy, confidence];
            }
        }
    }
    field
}

#[test]
fn executes_all_photoshop_blend_modes_against_cpu_reference() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping blend mode GPU validation: {error}");
            return;
        }
    };
    let width = 7_u32;
    let height = 5_u32;
    let background = (0..width * height * 4)
        .map(|index| ((index * 31 + 17) % 256) as u8)
        .collect::<Vec<_>>();
    let foreground = (0..width * height * 4)
        .map(|index| ((index * 47 + 53) % 256) as u8)
        .collect::<Vec<_>>();
    let modes = [
        BlendMode::Normal,
        BlendMode::Dissolve,
        BlendMode::Behind,
        BlendMode::Clear,
        BlendMode::Add,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Darken,
        BlendMode::Lighten,
        BlendMode::ColorBurn,
        BlendMode::LinearBurn,
        BlendMode::DarkerColor,
        BlendMode::ColorDodge,
        BlendMode::LinearDodge,
        BlendMode::LighterColor,
        BlendMode::Overlay,
        BlendMode::SoftLight,
        BlendMode::HardLight,
        BlendMode::VividLight,
        BlendMode::LinearLight,
        BlendMode::PinLight,
        BlendMode::HardMix,
        BlendMode::Difference,
        BlendMode::Exclusion,
        BlendMode::Subtract,
        BlendMode::Divide,
        BlendMode::Hue,
        BlendMode::Saturation,
        BlendMode::Color,
        BlendMode::Luminosity,
        BlendMode::PassThrough,
    ];
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    for (index, mode) in modes.into_iter().enumerate() {
        let mut graph = RenderGraph::new();
        let background_id = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let foreground_id = graph
            .import_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(background_id, background.clone()).unwrap();
        graph.add_upload(foreground_id, foreground.clone()).unwrap();
        let config = Blend::new(mode, 0.73).unwrap();
        let output = config
            .add_to_graph(&mut graph, background_id, foreground_id)
            .unwrap();
        let plan = graph.finish().unwrap();
        assert_eq!(
            plan.shader_source(&ShaderId::new("motionforge.blend")),
            Some(BLEND_WGSL)
        );
        let mut submission = executor
            .execute(
                &FrameDesc {
                    index: index as u64,
                    timestamp: Timestamp(index as f64),
                    ..frame
                },
                &plan,
            )
            .unwrap();
        let actual = executor
            .backend_mut()
            .readback_rgba8(output, width, height)
            .unwrap();
        let expected = blend_rgba8(&background, &foreground, width, height, config).unwrap();
        for (byte, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (i16::from(*actual) - i16::from(*expected)).abs() <= 3,
                "mode {mode:?} index {index} byte {byte}: GPU={actual} CPU={expected}"
            );
        }
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            SubmissionStatus::Ready
        );
    }
}

#[test]
fn executes_translation_warp_from_the_algorithm_graph_builder() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping translation warp GPU validation: {error}");
            return;
        }
    };
    let width = 19_u32;
    let height = 11_u32;
    let input_data = (0..width * height * 4)
        .map(|index| ((index * 29) % 256) as u8)
        .collect::<Vec<_>>();
    let warp = TranslationWarp::new(2, -1);
    let expected = warp_rgba8_translation(&input_data, width, height, warp).unwrap();

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, input_data).unwrap();
    let output = warp.add_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let mut readback = executor
        .backend_mut()
        .begin_readback_rgba8(output, width, height)
        .unwrap();
    let actual = loop {
        if let Some(output) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
            break output;
        }
        std::thread::yield_now();
    };

    assert_eq!(actual, expected);
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn executes_bilinear_translation_warp_from_the_algorithm_graph_builder() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping bilinear translation warp GPU validation: {error}");
            return;
        }
    };
    let width = 19_u32;
    let height = 11_u32;
    let input_data = (0..width * height * 4)
        .map(|index| ((index * 29) % 256) as u8)
        .collect::<Vec<_>>();
    let warp = BilinearTranslationWarp::new(0.375, -0.625);
    let expected = warp_rgba8_bilinear_translation(&input_data, width, height, warp).unwrap();

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, input_data).unwrap();
    let output = warp.add_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let actual = executor
        .backend_mut()
        .readback_rgba8(output, width, height)
        .unwrap();

    for (actual, expected) in actual.iter().zip(expected.iter()) {
        assert!((i16::from(*actual) - i16::from(*expected)).abs() <= 1);
    }
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn executes_affine_warp_from_the_algorithm_graph_builder() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping affine warp GPU validation: {error}");
            return;
        }
    };
    let width = 19_u32;
    let height = 11_u32;
    let input_data = (0..width * height * 4)
        .map(|index| ((index * 29) % 256) as u8)
        .collect::<Vec<_>>();
    let warp = AffineWarp::new([1.0, 0.0, 0.375], [0.0, 1.0, -0.625]);
    let expected = warp_rgba8_affine(&input_data, width, height, warp).unwrap();

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, input_data).unwrap();
    let output = warp.add_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let actual = executor
        .backend_mut()
        .readback_rgba8(output, width, height)
        .unwrap();

    for (actual, expected) in actual.iter().zip(expected.iter()) {
        assert!((i16::from(*actual) - i16::from(*expected)).abs() <= 1);
    }
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn executes_affine_warp_into_a_distinct_partial_workgroup_extent() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "MOTIONFORGE_REQUIRE_GPU is set, but no usable wgpu adapter is available: {error}"
                );
            }
            eprintln!("skipping cropped affine warp GPU validation: {error}");
            return;
        }
    };
    let (input_width, input_height) = (37_u32, 29_u32);
    let (output_width, output_height) = (31_u32, 23_u32);
    let input_data = (0..input_width * input_height * 4)
        .map(|index| ((index * 29 + 13) % 256) as u8)
        .collect::<Vec<_>>();
    let warp = AffineWarp::new([1.0, 0.0, 3.25], [0.0, 1.0, 2.5]);
    let expected = warp_rgba8_affine_to_extent(
        &input_data,
        input_width,
        input_height,
        output_width,
        output_height,
        warp,
    )
    .unwrap();

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            input_width,
            input_height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, input_data).unwrap();
    let output = warp
        .add_to_graph_with_extent(
            &mut graph,
            input,
            Extent::new_2d(output_width, output_height),
        )
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(input_width, input_height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let actual = executor
        .backend_mut()
        .readback_rgba8(output, output_width, output_height)
        .unwrap();
    for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (i16::from(*actual) - i16::from(*expected)).abs() <= 1,
            "channel {index}: GPU value {actual} differs from CPU reference {expected}"
        );
    }
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn executes_projective_warp_from_the_algorithm_graph_builder() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping projective warp GPU validation: {error}");
            return;
        }
    };
    let width = 19_u32;
    let height = 11_u32;
    let input_data = (0..width * height * 4)
        .map(|index| ((index * 31) % 256) as u8)
        .collect::<Vec<_>>();
    let warp =
        ProjectiveWarp::new([1.0, 0.0, 0.375, 0.0, 1.0, -0.625, 0.001, 0.0005, 1.0]).unwrap();
    let expected = warp_rgba8_projective(&input_data, width, height, warp).unwrap();

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, input_data).unwrap();
    let output = warp.add_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let actual = executor
        .backend_mut()
        .readback_rgba8(output, width, height)
        .unwrap();

    for (actual, expected) in actual.iter().zip(expected.iter()) {
        assert!((i16::from(*actual) - i16::from(*expected)).abs() <= 1);
    }
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn executes_float16_and_float32_custom_formats() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping wide-format GPU validation: {error}");
            return;
        }
    };
    let source = r#"
@group(0) @binding(0) var input_texture: texture_2d<INPUT>;
@group(0) @binding(1) var output_texture: texture_storage_2d<FORMAT, write>;
@group(0) @binding(2) var<uniform> parameters: vec4<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
textureStore(output_texture, vec2<i32>(id.xy), textureLoad(input_texture, vec2<i32>(id.xy), 0));
}
"#;
    let width = 2_u32;
    let height = 2_u32;
    let mut executor = Executor::new(backend);

    for (format, storage_format, input_kind, input_data) in [
        (
            PixelFormat::Rgba16Float,
            "rgba16float",
            "f32",
            vec![0_u8; 2 * 2 * 8],
        ),
        (
            PixelFormat::Rgba32Float,
            "rgba32float",
            "f32",
            vec![0_u8; 2 * 2 * 16],
        ),
        (
            PixelFormat::Rgba16,
            "rgba16uint",
            "u32",
            vec![0_u8; 2 * 2 * 8],
        ),
    ] {
        let descriptor = TextureDesc {
            dimension: ResourceDimension::D2,
            extent: motionforge_core::Extent::new_2d(width, height),
            format,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            mip_levels: 1,
            array_layers: 1,
        };
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor).unwrap();
        graph.add_upload(input, input_data.clone()).unwrap();
        let output = graph
            .import_texture(TextureDesc {
                usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
                ..descriptor
            })
            .unwrap();
        let shader = ShaderId::new(format!("wide-format-{storage_format}"));
        graph
            .register_wgsl(
                shader.clone(),
                source
                    .replace("FORMAT", storage_format)
                    .replace("INPUT", input_kind),
            )
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: format!("copy {storage_format}"),
                shader,
                reads: vec![input],
                writes: vec![output],
                workgroups: [width, height, 1],
                parameters: vec![0; 16],
            })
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
        let submission = executor.execute(&frame, &plan).unwrap();
        let mut ticket = executor
            .backend_mut()
            .begin_readback_for_submission(&submission, output, width, height)
            .unwrap();
        let actual = loop {
            if let Some(output) = executor.backend_mut().poll_readback(&mut ticket).unwrap() {
                break output;
            }
            std::thread::yield_now();
        };
        assert_eq!(actual.len(), input_data.len());
    }
}

#[test]
fn lens_flare_float_output_preserves_energy_above_one() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping HDR lens-flare validation: {error}");
            return;
        }
    };
    let mut parameters = Vec::with_capacity(33 * 16);
    let mut push = |values: [f32; 4]| {
        parameters.extend(values.into_iter().flat_map(f32::to_ne_bytes));
    };
    push([0.5, 0.5, 0.0, 1.0]);
    push([0.0, 0.0, 0.5, 0.0]);
    push([0.0, 0.0, 0.0, 4.0]);
    push([1.0, 1.0, 1.0, 1.0]);
    push([0.0; 4]);
    for _ in 1..8 {
        push([-1.0, 0.0, 0.0, 0.0]);
        push([0.0; 4]);
        push([0.0; 4]);
        push([0.0; 4]);
    }
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
    let output = graph
        .create_texture(TextureDesc::rgba32_float_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    let shader = ShaderId::new("motionforge.lens_flare.hdr-test");
    graph
        .register_wgsl(shader.clone(), LENS_FLARE_WGSL)
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "lens flare HDR test".into(),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters,
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let submission = executor.execute(&frame, &plan).unwrap();
    let mut ticket = executor
        .backend_mut()
        .begin_readback_for_submission(&submission, output, 1, 1)
        .unwrap();
    let bytes = loop {
        if let Some(bytes) = executor.backend_mut().poll_readback(&mut ticket).unwrap() {
            break bytes;
        }
        std::thread::yield_now();
    };
    let red = f32::from_ne_bytes(bytes[0..4].try_into().unwrap());
    assert!(red > 1.0, "HDR flare energy was clamped: {red}");
}

#[test]
fn lens_flare_occlusion_reads_an_external_matte() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping lens-flare occlusion validation: {error}");
            return;
        }
    };
    let mut parameters = Vec::with_capacity(34 * 16);
    let mut push = |values: [f32; 4]| {
        parameters.extend(values.into_iter().flat_map(f32::to_ne_bytes));
    };
    push([0.5, 0.5, 0.0, 0.0]);
    push([0.5, 1.0, 0.0, 0.0]);
    push([0.0, 0.0, 0.5, 0.0]);
    push([0.0, 0.0, 0.0, 1.0]);
    push([1.0, 1.0, 1.0, 1.0]);
    push([0.0; 4]);
    for _ in 1..8 {
        push([-1.0, 0.0, 0.0, 0.0]);
        push([0.0; 4]);
        push([0.0; 4]);
        push([0.0; 4]);
    }
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let matte = graph
        .import_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
    graph.add_upload(matte, vec![255, 255, 255, 255]).unwrap();
    let output = graph
        .create_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    let shader = ShaderId::new("motionforge.lens_flare.occluded");
    graph
        .register_wgsl(
            shader.clone(),
            motionforge_algorithms::LENS_FLARE_OCCLUDED_WGSL,
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "lens flare occlusion test".into(),
            shader,
            reads: vec![input, matte],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters,
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let output_pixels = executor.backend_mut().readback_rgba8(output, 1, 1).unwrap();
    assert_eq!(output_pixels, vec![0, 0, 0, 255]);
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn gpu_luminance_source_extraction_matches_the_threshold_contract() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping luminance source extraction validation: {error}");
            return;
        }
    };
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, vec![255, 255, 255, 255]).unwrap();
    let output = graph
        .create_texture(TextureDesc::rgba32_float_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    let shader = ShaderId::new("motionforge.lens_flare.source_extraction");
    graph
        .register_wgsl(shader.clone(), LUMINANCE_SOURCE_WGSL)
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "luminance source extraction test".into(),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: [0.5_f32, 0.1, 0.0, 0.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let submission = executor.execute(&frame, &plan).unwrap();
    let mut ticket = executor
        .backend_mut()
        .begin_readback_for_submission(&submission, output, 1, 1)
        .unwrap();
    let bytes = loop {
        if let Some(bytes) = executor.backend_mut().poll_readback(&mut ticket).unwrap() {
            break bytes;
        }
        std::thread::yield_now();
    };
    let confidence = f32::from_ne_bytes(bytes[0..4].try_into().unwrap());
    let luminance = f32::from_ne_bytes(bytes[4..8].try_into().unwrap());
    assert!((confidence - 1.0).abs() < 0.001);
    assert!((luminance - 1.0).abs() < 0.001);
}

#[test]
fn gpu_multi_source_flare_renders_in_one_dispatch() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping multi-source flare validation: {error}");
            return;
        }
    };
    let mut parameters = Vec::with_capacity(41 * 16);
    let mut push = |values: [f32; 4]| {
        parameters.extend(values.into_iter().flat_map(f32::to_ne_bytes));
    };
    push([2.0, 0.0, 0.0, 0.0]);
    push([0.5, 0.5, 0.0, 0.0]);
    push([0.5, 0.5, 0.0, 0.0]);
    for _ in 2..8 {
        push([0.0; 4]);
    }
    push([0.0, 0.0, 0.5, 0.0]);
    push([0.0, 0.0, 0.0, 1.0]);
    push([1.0, 1.0, 1.0, 1.0]);
    push([0.0; 4]);
    for _ in 1..8 {
        push([-1.0, 0.0, 0.0, 0.0]);
        push([0.0; 4]);
        push([0.0; 4]);
        push([0.0; 4]);
    }
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
    let output = graph
        .create_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    let shader = ShaderId::new("motionforge.lens_flare.multi");
    graph
        .register_wgsl(shader.clone(), LENS_FLARE_MULTI_WGSL)
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "multi-source flare test".into(),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters,
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let output_pixels = executor.backend_mut().readback_rgba8(output, 1, 1).unwrap();
    assert!(output_pixels[0] > 0);
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn gpu_source_confidence_reduction_reads_one_visibility_value_per_source() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping source confidence reduction validation: {error}");
            return;
        }
    };
    let mut confidence_data = Vec::new();
    for confidence in [1.0_f32, 0.0] {
        confidence_data.extend([confidence, confidence, 0.0, 1.0]);
    }
    let mut parameters = Vec::with_capacity(9 * 16);
    let mut push = |values: [f32; 4]| {
        parameters.extend(values.into_iter().flat_map(f32::to_ne_bytes));
    };
    push([2.0, 0.5, 0.75, 0.0]);
    push([0.25, 0.5, 0.0, 0.0]);
    push([0.75, 0.5, 0.0, 0.0]);
    for _ in 2..8 {
        push([0.0; 4]);
    }

    let mut graph = RenderGraph::new();
    let confidence = graph
        .import_texture(TextureDesc::rgba32_float_2d(
            2,
            1,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph
        .add_upload(
            confidence,
            confidence_data
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect(),
        )
        .unwrap();
    let output = graph
        .create_texture(TextureDesc::rgba8_2d(
            8,
            1,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    let shader = ShaderId::new("motionforge.lens_flare.source_confidence_reduction");
    graph
        .register_wgsl(shader.clone(), LUMINANCE_SOURCE_REDUCTION_WGSL)
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "source confidence reduction test".into(),
            shader,
            reads: vec![confidence],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters,
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(2, 1, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let _submission = executor.execute(&frame, &plan).unwrap();
    let output_pixels = executor.backend_mut().readback_rgba8(output, 8, 1).unwrap();
    assert!(output_pixels[0] > 250);
    assert!(output_pixels[4] < 5);
}

#[test]
fn gpu_multi_source_flare_consumes_reduced_visibility_texture() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping multi-source confidence flare validation: {error}");
            return;
        }
    };
    let mut visibility_data = vec![0_u8; 8 * 4];
    visibility_data[0] = 255;
    visibility_data[3] = 255;
    let mut parameters = Vec::with_capacity(41 * 16);
    let mut push = |values: [f32; 4]| {
        parameters.extend(values.into_iter().flat_map(f32::to_ne_bytes));
    };
    push([1.0, 0.0, 0.0, 0.0]);
    push([0.5, 0.5, 0.0, 0.0]);
    for _ in 1..8 {
        push([0.0; 4]);
    }
    push([0.0, 0.0, 0.5, 0.0]);
    push([0.0, 0.0, 0.0, 1.0]);
    push([1.0, 1.0, 1.0, 1.0]);
    push([0.0; 4]);
    for _ in 1..8 {
        push([-1.0, 0.0, 0.0, 0.0]);
        push([0.0; 4]);
        push([0.0; 4]);
        push([0.0; 4]);
    }
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let visibility = graph
        .import_texture(TextureDesc::rgba8_2d(
            8,
            1,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, vec![0, 0, 0, 255]).unwrap();
    graph.add_upload(visibility, visibility_data).unwrap();
    let output = graph
        .create_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    let shader = ShaderId::new("motionforge.lens_flare.multi.confidence");
    graph
        .register_wgsl(
            shader.clone(),
            motionforge_algorithms::LENS_FLARE_MULTI_CONFIDENCE_WGSL,
        )
        .unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "multi-source confidence flare test".into(),
            shader,
            reads: vec![input, visibility],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters,
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let output_pixels = executor.backend_mut().readback_rgba8(output, 1, 1).unwrap();
    assert!(output_pixels[0] > 0);
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn color_effect_shaders_compile_and_execute_on_gpu() {
    let shaders = [
        ("motionforge.levels", LEVELS_WGSL, vec![0; 32]),
        ("motionforge.exposure", EXPOSURE_WGSL, vec![0; 16]),
        (
            "motionforge.brightness-contrast",
            BRIGHTNESS_CONTRAST_WGSL,
            vec![0; 16],
        ),
        ("motionforge.gamma", GAMMA_WGSL, vec![0; 16]),
        ("motionforge.white-balance", WHITE_BALANCE_WGSL, vec![0; 16]),
        (
            "motionforge.lift-gamma-gain",
            LIFT_GAMMA_GAIN_WGSL,
            vec![0; 48],
        ),
        ("motionforge.saturation", SATURATION_WGSL, vec![0; 16]),
        ("motionforge.vibrance", VIBRANCE_WGSL, vec![0; 16]),
        ("motionforge.hue-rotate", HUE_ROTATE_WGSL, vec![0; 16]),
        ("motionforge.color-grade", COLOR_GRADE_WGSL, vec![0; 128]),
    ];
    for (shader_name, source, parameters) in shaders {
        let backend = match WgpuBackend::new() {
            Ok(backend) => backend,
            Err(error) => {
                eprintln!("skipping color shader GPU validation: {error}");
                return;
            }
        };
        let width = 4;
        let height = 4;
        let input_data = [64_u8, 128, 192, 255].repeat(width * height);
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                width as u32,
                height as u32,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        graph.add_upload(input, input_data).unwrap();
        let output = graph
            .create_texture(TextureDesc::rgba8_2d(
                width as u32,
                height as u32,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let shader = ShaderId::new(shader_name);
        graph.register_wgsl(shader.clone(), source).unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: shader_name.into(),
                shader,
                reads: vec![input],
                writes: vec![output],
                workgroups: [1, 1, 1],
                parameters,
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let frame = FrameDesc {
            image: TextureDesc::rgba8_2d(width as u32, height as u32, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        let mut executor = Executor::new(backend);
        let mut submission = executor.execute(&frame, &plan).unwrap();
        let mut readback = executor
            .backend_mut()
            .begin_readback_rgba8(output, width as u32, height as u32)
            .unwrap();
        let actual = loop {
            if let Some(output) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
                break output;
            }
            std::thread::yield_now();
        };
        assert_eq!(actual.len(), width * height * 4);
        assert_eq!(
            executor.poll_submission(&mut submission).unwrap(),
            motionforge_gpu::SubmissionStatus::Ready
        );
    }
}

#[test]
fn executes_identity_3d_lut_on_a_2d_image() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping 3D LUT GPU validation: {error}");
            return;
        }
    };
    let width = 4_u32;
    let height = 2_u32;
    let input_data = [32_u8, 96, 224, 255, 220, 128, 40, 17].repeat(4);
    let lut = Lut3d::identity(2).unwrap();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, input_data.clone()).unwrap();
    let lut_texture = graph
        .import_texture(TextureDesc::rgba8_3d(
            2,
            2,
            2,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph
        .add_upload(lut_texture, lut.rgba8_data().to_vec())
        .unwrap();
    let output = graph
        .create_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    let shader = ShaderId::new("test.lut3d");
    graph.register_wgsl(shader.clone(), LUT3D_WGSL).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "identity 3D LUT".into(),
            shader,
            reads: vec![input, lut_texture],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: lut.parameters(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let actual = executor
        .backend_mut()
        .readback_rgba8(output, width, height)
        .unwrap();
    assert_eq!(actual, input_data);
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn executes_fused_color_grade_with_identity_lut_on_gpu() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping fused color grade LUT validation: {error}");
            return;
        }
    };
    let width = 2_u32;
    let height = 1_u32;
    let input_data = vec![20_u8, 80, 160, 17, 200, 100, 40, 231];
    let lut = Lut3d::identity(2).unwrap();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, input_data.clone()).unwrap();
    let lut_texture = graph
        .import_texture(TextureDesc::rgba8_3d(
            2,
            2,
            2,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph
        .add_upload(lut_texture, lut.rgba8_data().to_vec())
        .unwrap();
    let output = graph
        .create_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    let shader = ShaderId::new("test.color-grade-lut");
    graph
        .register_wgsl(shader.clone(), COLOR_GRADE_LUT_WGSL)
        .unwrap();
    let mut parameters = ColorGrade::default().parameters();
    parameters[124..128].copy_from_slice(&2.0_f32.to_ne_bytes());
    parameters.extend(
        [0.0_f32, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]
            .into_iter()
            .flat_map(f32::to_ne_bytes),
    );
    graph
        .add_compute_pass(ComputePass {
            label: "identity color grade LUT".into(),
            shader,
            reads: vec![input, lut_texture],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters,
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let actual = executor
        .backend_mut()
        .readback_rgba8(output, width, height)
        .unwrap();
    assert_eq!(actual, input_data);
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn executes_and_reads_back_a_3d_texture() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("skipping 3D texture GPU validation: {error}");
            return;
        }
    };
    let width = 4_u32;
    let height = 3_u32;
    let depth = 2_u32;
    let input_data = (0..width * height * depth)
        .flat_map(|value| [value as u8, 64, 128, 255])
        .collect::<Vec<_>>();
    let shader_source = r#"
@group(0) @binding(0) var input_texture: texture_3d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: vec4<u32>;
@compute @workgroup_size(2, 2, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
let size = textureDimensions(input_texture);
if (any(id >= size)) { return; }
let pixel = textureLoad(input_texture, vec3<i32>(id), 0);
textureStore(output_texture, vec3<i32>(id), vec4<f32>(1.0 - pixel.rgb, pixel.a));
}
"#;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_3d(
            width,
            height,
            depth,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, input_data.clone()).unwrap();
    let output = graph
        .create_texture(TextureDesc::rgba8_3d(
            width,
            height,
            depth,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .unwrap();
    let shader = ShaderId::new("test.volume.invert");
    graph.register_wgsl(shader.clone(), shader_source).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "3D invert".into(),
            shader,
            reads: vec![input],
            writes: vec![output],
            workgroups: [2, 2, 2],
            parameters: vec![0; 16],
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let mut readback = executor
        .backend_mut()
        .begin_readback_rgba8_3d(output, width, height, depth)
        .unwrap();
    let actual = loop {
        if let Some(output) = executor.backend_mut().poll_readback(&mut readback).unwrap() {
            break output;
        }
        std::thread::yield_now();
    };
    assert_eq!(actual.len(), input_data.len());
    assert_eq!(actual[0..4], [255, 191, 127, 255]);
    assert_eq!(
        actual[(width * height * 4) as usize..][0..4],
        [243, 191, 127, 255]
    );
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge_gpu::SubmissionStatus::Ready
    );
}

#[test]
fn executes_hsl_threshold_on_partial_workgroup() {
    let width = 17;
    let height = 1;
    let mut pixels = [0, 255, 0, 255].repeat(width as usize);
    pixels[..4].copy_from_slice(&[255, 0, 0, 123]);
    pixels[64..68].copy_from_slice(&[255, 0, 32, 255]);
    let mut expected = [0, 0, 0, 255].repeat(width as usize);
    expected[..4].copy_from_slice(&[255, 255, 255, 255]);
    expected[64..68].copy_from_slice(&[255, 255, 255, 255]);
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels).unwrap();
    let output = motionforge_algorithms::HslThreshold::new([350.0, 10.0], [0.5, 1.0], [0.2, 0.8])
        .unwrap()
        .add_to_graph(&mut graph, input)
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
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required GPU unavailable: {error}");
            }
            eprintln!("skipping HSL GPU validation: {error}");
            return;
        }
    };
    let mut executor = Executor::new(backend);
    let (mut submission, mut readback) = executor
        .backend_mut()
        .execute_with_readback(&frame, &plan, output, width, height)
        .unwrap();
    let mut actual = Vec::new();
    while !executor
        .backend_mut()
        .poll_readback_into(&mut readback, &mut actual)
        .unwrap()
    {
        std::thread::yield_now();
    }
    assert_eq!(actual, expected, "HSL hue wrap mask mismatch");
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
}

#[test]
fn executes_gaussian_adaptive_threshold_for_dark_center() {
    let width = 3;
    let height = 3;
    let mut pixels = [200, 200, 200, 255].repeat(9);
    pixels[16..20].copy_from_slice(&[0, 0, 0, 255]);
    let mut expected = [0, 0, 0, 255].repeat(9);
    expected[16..20].copy_from_slice(&[255, 255, 255, 255]);
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels).unwrap();
    let output = motionforge_algorithms::GaussianAdaptiveThreshold::new(1, 1.0)
        .unwrap()
        .add_to_graph(&mut graph, input)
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
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required GPU unavailable: {error}");
            }
            eprintln!("skipping adaptive GPU validation: {error}");
            return;
        }
    };
    let mut executor = Executor::new(backend);
    let (mut submission, mut readback) = executor
        .backend_mut()
        .execute_with_readback(&frame, &plan, output, width, height)
        .unwrap();
    let mut actual = Vec::new();
    while !executor
        .backend_mut()
        .poll_readback_into(&mut readback, &mut actual)
        .unwrap()
    {
        std::thread::yield_now();
    }
    assert_eq!(actual, expected, "Gaussian adaptive threshold mismatch");
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
}

#[test]
fn executes_elliptical_binary_dilation_as_cross_for_unit_radius() {
    let width = 5;
    let height = 5;
    let mut pixels = [0, 0, 0, 255].repeat(25);
    pixels[48..52].copy_from_slice(&[255, 255, 255, 255]);
    let mut expected = [0, 0, 0, 255].repeat(25);
    for index in [7, 11, 12, 13, 17] {
        expected[index * 4..index * 4 + 4].copy_from_slice(&[255, 255, 255, 255]);
    }
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels).unwrap();
    let config = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap());
    let output = config
        .add_elliptical_to_graph(
            &mut graph,
            input,
            MorphologyTransform::Primitive(MorphologyOperation::Dilate),
        )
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
    let backend = match WgpuBackend::new() {
        Ok(b) => b,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required GPU unavailable: {error}");
            }
            eprintln!("skipping elliptical GPU validation: {error}");
            return;
        }
    };
    let mut executor = Executor::new(backend);
    let (mut submission, mut readback) = executor
        .backend_mut()
        .execute_with_readback(&frame, &plan, output, width, height)
        .unwrap();
    let mut actual = Vec::new();
    while !executor
        .backend_mut()
        .poll_readback_into(&mut readback, &mut actual)
        .unwrap()
    {
        std::thread::yield_now();
    }
    assert_eq!(actual, expected, "elliptical dilation mismatch");
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
}

#[test]
fn binary_morphology_applies_threshold_to_gray_pixels() {
    let width = 5;
    let height = 5;
    let mut pixels = [0, 0, 0, 255].repeat(25);
    pixels[48..52].copy_from_slice(&[127, 127, 127, 255]);
    let expected = [0, 0, 0, 255].repeat(25);
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels).unwrap();
    let config = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap());
    let output = config
        .add_elliptical_to_graph(
            &mut graph,
            input,
            MorphologyTransform::Primitive(MorphologyOperation::Dilate),
        )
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
    let backend = match WgpuBackend::new() {
        Ok(b) => b,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required GPU unavailable: {error}");
            }
            eprintln!("skipping elliptical GPU validation: {error}");
            return;
        }
    };
    let mut executor = Executor::new(backend);
    let (mut submission, mut readback) = executor
        .backend_mut()
        .execute_with_readback(&frame, &plan, output, width, height)
        .unwrap();
    let mut actual = Vec::new();
    while !executor
        .backend_mut()
        .poll_readback_into(&mut readback, &mut actual)
        .unwrap()
    {
        std::thread::yield_now();
    }
    assert_eq!(actual, expected, "binary threshold mismatch");
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
}

#[test]
fn executes_object_distance_transform_on_gpu_against_fixed_reference() {
    let width = 3;
    let height = 3;
    let mut pixels = [255, 255, 255, 255].repeat(9);
    pixels[16..20].copy_from_slice(&[0, 0, 0, 255]);
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels).unwrap();
    let output = motionforge_algorithms::add_object_distance_to_graph(&mut graph, input).unwrap();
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
    let backend = match WgpuBackend::new() {
        Ok(b) => b,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required GPU unavailable: {error}");
            }
            eprintln!("skipping distance GPU validation: {error}");
            return;
        }
    };
    let mut executor = Executor::new(backend);
    let (mut submission, mut readback) = executor
        .backend_mut()
        .execute_with_readback(&frame, &plan, output, width, height)
        .unwrap();
    let mut actual = Vec::new();
    while !executor
        .backend_mut()
        .poll_readback_into(&mut readback, &mut actual)
        .unwrap()
    {
        std::thread::yield_now();
    }
    let expected = [
        2.0_f32.sqrt(),
        1.0,
        2.0_f32.sqrt(),
        1.0,
        0.0,
        1.0,
        2.0_f32.sqrt(),
        1.0,
        2.0_f32.sqrt(),
    ];
    assert_eq!(actual.len(), 9 * 16);
    for (i, &want) in expected.iter().enumerate() {
        let got = f32::from_ne_bytes(actual[i * 16..i * 16 + 4].try_into().unwrap());
        assert!(
            (got - want).abs() < 1e-5,
            "distance mismatch at {i}: {got} versus {want}"
        );
    }
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
}

#[test]
fn gpu_object_distance_peaks_select_center_of_single_object() {
    let width = 5;
    let height = 1;
    let input_pixels = [
        [0, 0, 0, 255],
        [255, 255, 255, 255],
        [255, 255, 255, 255],
        [255, 255, 255, 255],
        [0, 0, 0, 255],
    ]
    .concat();
    let expected = [
        [0, 0, 0, 255],
        [0, 0, 0, 255],
        [255, 255, 255, 255],
        [0, 0, 0, 255],
        [0, 0, 0, 255],
    ]
    .concat();
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, input_pixels).unwrap();
    let distances =
        motionforge_algorithms::add_object_distance_to_graph(&mut graph, input).unwrap();
    let output =
        motionforge_algorithms::add_object_peaks_to_graph(&mut graph, distances, 1).unwrap();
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
    let backend = match WgpuBackend::new() {
        Ok(b) => b,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required GPU unavailable: {error}");
            }
            eprintln!("skipping GPU peak validation: {error}");
            return;
        }
    };
    let mut executor = Executor::new(backend);
    let (mut submission, mut readback) = executor
        .backend_mut()
        .execute_with_readback(&frame, &plan, output, width, height)
        .unwrap();
    let mut actual = Vec::new();
    while !executor
        .backend_mut()
        .poll_readback_into(&mut readback, &mut actual)
        .unwrap()
    {
        std::thread::yield_now();
    }
    assert_eq!(actual, expected, "GPU peak detection mismatch");
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
}

#[test]
fn gpu_object_boundary_extracts_outer_pixels_of_filled_square() {
    let width = 5;
    let height = 5;
    let mut pixels = [0, 0, 0, 255].repeat(25);
    for y in 1..4 {
        for x in 1..4 {
            let i = (y * 5 + x) * 4;
            pixels[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
    }
    let mut expected = pixels.clone();
    expected[48..52].copy_from_slice(&[0, 0, 0, 255]);
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels).unwrap();
    let output = motionforge_algorithms::add_object_boundary_to_graph(&mut graph, input).unwrap();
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
    let backend = match WgpuBackend::new() {
        Ok(b) => b,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping object boundary: {e}");
            return;
        }
    };
    let mut executor = Executor::new(backend);
    let (mut submission, mut readback) = executor
        .backend_mut()
        .execute_with_readback(&frame, &plan, output, width, height)
        .unwrap();
    let mut actual = Vec::new();
    while !executor
        .backend_mut()
        .poll_readback_into(&mut readback, &mut actual)
        .unwrap()
    {
        std::thread::yield_now();
    }
    assert_eq!(actual, expected, "GPU boundary mask mismatch");
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn injected_submit_rejection_retires_slot_and_backend_recovers() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required for submit rejection lifecycle test: {error}");
            }
            eprintln!("skipping submit rejection lifecycle test: {error}");
            return;
        }
    };
    let values = [7_u32];
    let mut graph = RenderGraph::new();
    let input = graph
        .create_buffer(BufferDesc::new(
            4,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .unwrap();
    let output = graph
        .create_buffer(BufferDesc::new(
            4,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    graph.add_buffer_upload(input, as_bytes(&values)).unwrap();
    let shader = ShaderId::new("motionforge.test.submit-rejection-double");
    graph
        .register_wgsl(
            shader.clone(),
            r#"
@group(0) @binding(0) var<storage, read> input_values: array<u32>;
@group(0) @binding(1) var<storage, read_write> output_values: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x == 0u) { output_values[0] = input_values[0] * 2u; }
}
"#,
        )
        .unwrap();
    graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "submit rejection recovery reference".into(),
            shader,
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
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    let mut encoder = Backend::begin_frame(&mut backend, &frame).unwrap();
    Backend::execute_plan(&mut backend, &plan, &mut encoder).unwrap();
    backend.fail_next_submit_for_test();
    assert!(matches!(
        Backend::submit(&mut backend, encoder),
        Err(WgpuBackendError::InjectedSubmitFailure)
    ));
    assert!(backend.active_slot_id.is_none());
    assert!(backend.frames.is_empty());
    assert_eq!(active_graph_buffer_count(&backend), 0);

    let (mut submission, mut ticket) = backend
        .execute_with_buffer_readback(&frame, &plan, output, 0..4)
        .expect("healthy submission should succeed after the injected rejection");
    let actual = loop {
        if let Some(readback) = backend.poll_buffer_readback(&mut ticket).unwrap() {
            break readback.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    while matches!(
        backend.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Pending
    ) {
        std::thread::yield_now();
    }
    assert_eq!(actual, [14]);
}
