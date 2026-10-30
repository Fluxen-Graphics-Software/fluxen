use motionforge::algorithms::add_object_distance_to_graph;
use motionforge::graph::{Pass, RenderGraph, ShaderId};
use motionforge::prelude::{TextureDesc, TextureUsage};

const STORAGE_BINDING_LIMIT: u64 = 128 * 1024 * 1024;
const WIDTH: u32 = 4096;
const HEIGHT: u32 = 4097;

#[test]
fn object_distance_chunks_full_extent_scratch_without_scan_fallback() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(WIDTH, HEIGHT, TextureUsage::SAMPLED))
        .unwrap();
    let output = add_object_distance_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    let rows_shader = ShaderId::new("motionforge.object_distance_linear_rows");
    let columns_shader = ShaderId::new("motionforge.object_distance_linear_columns");
    let row_passes: Vec<_> = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            Pass::MixedCompute(pass) if pass.shader == rows_shader => Some(pass),
            _ => None,
        })
        .collect();
    let column_passes: Vec<_> = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            Pass::MixedCompute(pass) if pass.shader == columns_shader => Some(pass),
            _ => None,
        })
        .collect();

    assert!(
        !row_passes.is_empty(),
        "row transform must use the exact linear path"
    );
    assert!(
        column_passes.len() >= 2,
        "the full-height envelope exceeds one 128 MiB binding and must be chunked"
    );
    assert_eq!(row_passes[0].reads, [input]);
    let horizontal = row_passes[0].writes[0];
    assert!(row_passes.iter().all(|pass| pass.writes == [horizontal]));
    assert!(
        column_passes
            .iter()
            .all(|pass| { pass.reads == [horizontal] && pass.writes == [output] })
    );
    assert_eq!(row_passes.len(), 1);
    assert_eq!(
        row_passes[0].parameters,
        [WIDTH, HEIGHT, 0, HEIGHT].map(u32::to_le_bytes).concat()
    );
    assert_eq!(column_passes.len(), 2);
    assert_eq!(
        column_passes[0].parameters,
        [WIDTH, HEIGHT, 0, 4095].map(u32::to_le_bytes).concat()
    );
    assert_eq!(
        column_passes[1].parameters,
        [WIDTH, HEIGHT, 4095, 1].map(u32::to_le_bytes).concat()
    );
    assert!(
        row_passes.iter().chain(&column_passes).all(|pass| {
            pass.buffer_bindings[0].buffer == row_passes[0].buffer_bindings[0].buffer
        })
    );
    assert!(
        plan.passes()
            .iter()
            .all(|pass| matches!(pass, Pass::MixedCompute(_))),
        "an extent above the scratch threshold must not use the quadratic scan shaders"
    );

    for pass in plan.passes() {
        let Pass::MixedCompute(pass) = pass else {
            unreachable!("all distance stages must remain mixed compute passes")
        };
        assert!(
            !pass.buffer_bindings.is_empty(),
            "{:?} needs declared scratch",
            pass.shader
        );
        for binding in &pass.buffer_bindings {
            let resource = plan
                .buffers()
                .iter()
                .find(|resource| resource.id == binding.buffer)
                .unwrap_or_else(|| panic!("{:?} references an undeclared buffer", pass.shader));
            assert!(
                resource.desc.size <= STORAGE_BINDING_LIMIT,
                "{:?} binds {} bytes, exceeding the guaranteed storage limit",
                pass.shader,
                resource.desc.size
            );
        }
    }
}

#[test]
fn object_distance_chunks_both_axes_and_reuses_one_bounded_scratch_buffer() {
    const WIDTH: u32 = 8192;
    const HEIGHT: u32 = 8192;

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(WIDTH, HEIGHT, TextureUsage::SAMPLED))
        .unwrap();
    add_object_distance_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    let row_shader = ShaderId::new("motionforge.object_distance_linear_rows");
    let column_shader = ShaderId::new("motionforge.object_distance_linear_columns");
    let row_passes: Vec<_> = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            Pass::MixedCompute(pass) if pass.shader == row_shader => Some(pass),
            _ => None,
        })
        .collect();
    let column_passes: Vec<_> = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            Pass::MixedCompute(pass) if pass.shader == column_shader => Some(pass),
            _ => None,
        })
        .collect();

    assert_eq!(row_passes.len(), 2);
    assert_eq!(column_passes.len(), 4);
    assert_eq!(
        row_passes[0].parameters,
        [WIDTH, HEIGHT, 0, 4096].map(u32::to_le_bytes).concat()
    );
    assert_eq!(
        row_passes[1].parameters,
        [WIDTH, HEIGHT, 4096, 4096].map(u32::to_le_bytes).concat()
    );
    for (index, pass) in column_passes.iter().enumerate() {
        let start = index as u32 * 2048;
        assert_eq!(
            pass.parameters,
            [WIDTH, HEIGHT, start, 2048].map(u32::to_le_bytes).concat()
        );
    }

    let scratch = row_passes[0].buffer_bindings[0].buffer;
    assert!(row_passes.iter().chain(&column_passes).all(|pass| {
        pass.buffer_bindings.len() == 1 && pass.buffer_bindings[0].buffer == scratch
    }));
    let scratch_desc = plan
        .buffers()
        .iter()
        .find(|resource| resource.id == scratch)
        .unwrap();
    assert_eq!(scratch_desc.desc.size, STORAGE_BINDING_LIMIT);
    assert!(
        plan.buffers()
            .iter()
            .all(|resource| { resource.desc.size <= STORAGE_BINDING_LIMIT })
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn object_distance_gpu_matches_cpu_reference_across_column_chunk_boundary() {
    use motionforge::GraphSession;
    use motionforge::graph::{Access, MixedComputePass};
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferBinding, BufferDesc, BufferRange, BufferUsage};

    const PROBE_SHADER: &str = r#"
@group(0) @binding(0) var distance: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> mismatches: array<atomic<u32>>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(distance);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let actual = textureLoad(distance, vec2<i32>(id.xy), 0);
    let expected_distance = f32(min(id.x, id.y));
    let tolerance = 2.0 * 1.1920928955078125e-7 * max(abs(expected_distance), 1.0);
    let expected_alpha = select(1.0, 0.0, id.x == 0u || id.y == 0u);
    if (abs(actual.r - expected_distance) > tolerance || actual.g != 0.0 ||
        actual.b != 0.0 || actual.a != expected_alpha) {
        atomicAdd(&mismatches[0], 1u);
    }
}
"#;

    let input_descriptor = TextureDesc::rgba8_2d(
        WIDTH,
        HEIGHT,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut pixels = vec![255_u8; (WIDTH * HEIGHT * 4) as usize];
    for y in 0..HEIGHT {
        let left = ((y * WIDTH) * 4) as usize;
        pixels[left] = 0;
    }
    pixels[..(WIDTH * 4) as usize]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .for_each(|pixel| pixel[0] = 0);

    let mut graph = RenderGraph::new();
    let input = graph.import_texture(input_descriptor).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let distance = add_object_distance_to_graph(&mut graph, input).unwrap();
    let mismatches = graph
        .create_buffer(BufferDesc::new(
            4,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        ))
        .unwrap();
    graph
        .add_buffer_upload(mismatches, 0_u32.to_ne_bytes().to_vec())
        .unwrap();
    let probe_shader = ShaderId::new("motionforge.test.object_distance_chunk_probe");
    graph
        .register_wgsl(probe_shader.clone(), PROBE_SHADER)
        .unwrap();
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "compare chunked distance image with CPU formula".into(),
            shader: probe_shader,
            reads: vec![distance],
            writes: vec![],
            buffer_bindings: vec![BufferBinding::storage(1, mismatches, Access::ReadWrite)],
            buffer_reads: vec![mismatches],
            buffer_writes: vec![mismatches],
            workgroups: [WIDTH.div_ceil(16), HEIGHT.div_ceil(16), 1],
            parameters: Vec::new(),
        })
        .unwrap();

    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        mismatches,
        BufferRange::new(0, 4),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required GPU unavailable for 4096x4097 chunk reference: {error}");
            }
            eprintln!("SKIP: 4096x4097 distance chunk GPU unavailable: {error}");
            return;
        }
    };
    session
        .submit_buffer(
            FrameDesc {
                image: input_descriptor,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            },
            pixels,
        )
        .unwrap();
    let mismatches = loop {
        if let Some((_, readback)) = session.poll_buffer_completed().unwrap() {
            break readback;
        }
        std::thread::yield_now();
    };
    let mismatch_count = u32::from_ne_bytes(mismatches.as_bytes().try_into().unwrap());
    assert_eq!(
        mismatch_count, 0,
        "all 4096x4097 pixels must match the independent CPU formula"
    );
}
