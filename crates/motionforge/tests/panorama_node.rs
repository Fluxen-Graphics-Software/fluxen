#![cfg(feature = "wgpu")]

use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, Extent, FrameDesc, FrameRate, FrameSequence, FrameStream,
    Input, PixelFormat, TextureDesc, TextureUsage, Timestamp,
    algorithms::{PanoramaCanvas, PanoramaDiagnostics, PanoramaReadback, PanoramaRegistration},
    graph::{Executor, PanoramaNode, RenderGraph},
    wgpu::WgpuBackend,
};

fn descriptor() -> TextureDesc {
    TextureDesc::rgba8_2d(64, 64, TextureUsage::SAMPLED | TextureUsage::COPY_DST)
}

fn large_descriptor() -> TextureDesc {
    TextureDesc::rgba8_2d(512, 512, TextureUsage::SAMPLED | TextureUsage::COPY_DST)
}

fn append_sources(graph: &mut RenderGraph, count: usize) -> Vec<motionforge::TextureId> {
    (0..count)
        .map(|_| graph.import_texture(descriptor()).unwrap())
        .collect()
}

fn scene_crop(left: i32, top: i32, alpha: u8) -> Vec<u8> {
    let mut pixels = vec![0_u8; 64 * 64 * 4];
    for y in 0..64_i32 {
        for x in 0..64_i32 {
            let world_x = x + left;
            let world_y = y + top;
            let noise = ((world_x * 31
                + world_y * 17
                + world_x * world_y * 13
                + world_x * world_x * 7
                + world_y * world_y * 11)
                .rem_euclid(251)) as u8;
            let offset = (y as usize * 64 + x as usize) * 4;
            pixels[offset..offset + 4].copy_from_slice(&[
                noise,
                noise.wrapping_mul(3),
                255_u8.wrapping_sub(noise),
                alpha,
            ]);
        }
    }
    pixels
}

fn large_scene_crop(left: i32, top: i32) -> Vec<u8> {
    let mut pixels = vec![0_u8; 512 * 512 * 4];
    for y in 0..512_i32 {
        for x in 0..512_i32 {
            let world_x = x + left;
            let world_y = y + top;
            let mut hash = (world_x as u32).wrapping_mul(0x9e37_79b1)
                ^ (world_y as u32).wrapping_mul(0x85eb_ca77)
                ^ 0xc2b2_ae3d;
            hash ^= hash >> 16;
            hash = hash.wrapping_mul(0x7feb_352d);
            hash ^= hash >> 15;
            hash = hash.wrapping_mul(0x846c_a68b);
            hash ^= hash >> 16;
            let noise = hash as u8;
            let offset = (y as usize * 512 + x as usize) * 4;
            pixels[offset..offset + 4].copy_from_slice(&[
                noise,
                noise.wrapping_mul(3),
                255 - noise,
                255,
            ]);
        }
    }
    pixels
}

fn large_repetitive_frame() -> Vec<u8> {
    let mut pixels = vec![0_u8; 512 * 512 * 4];
    for y in 0..512_usize {
        for x in 0..512_usize {
            let value = (((x / 8) % 4) * 49 + ((y / 8) % 4) * 37) as u8;
            let offset = (y * 512 + x) * 4;
            pixels[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    pixels
}

fn large_panorama_diagnostic(
    backend: &mut WgpuBackend,
    inputs: &[Vec<u8>],
    canvas: Extent,
) -> PanoramaReadback {
    let mut graph = RenderGraph::new();
    let sources = (0..inputs.len())
        .map(|_| graph.import_texture(large_descriptor()).unwrap())
        .collect::<Vec<_>>();
    for (&source, pixels) in sources.iter().zip(inputs) {
        graph.add_upload(source, pixels.clone()).unwrap();
    }
    let output = graph
        .attach(
            PanoramaNode::new(sources.clone()).canvas(PanoramaCanvas::new(canvas, (0, 0)).unwrap()),
        )
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: large_descriptor(),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let request = [motionforge::wgpu::OutputReadbackRequest::Buffer {
        buffer: output.layout,
        range: 0..(16 + sources.len() as u64 * 8),
    }];
    let (_submission, mut tickets) = backend
        .execute_with_output_readbacks(&frame, &plan, &request)
        .unwrap();
    loop {
        if let Some(motionforge::wgpu::OutputReadback::Buffer(buffer)) =
            backend.poll_output_readback(&mut tickets[0]).unwrap()
        {
            return PanoramaReadback::decode_buffer(buffer.as_bytes(), sources.len()).unwrap();
        }
        std::thread::yield_now();
    }
}

fn inconsistent_cycle_sources() -> [Vec<u8>; 3] {
    const SIDE: usize = 64;
    let mut parent = (0..3 * SIDE * SIDE).collect::<Vec<_>>();

    fn root(parent: &mut [usize], mut index: usize) -> usize {
        while parent[index] != index {
            let grandparent = parent[parent[index]];
            parent[index] = grandparent;
            index = grandparent;
        }
        index
    }

    fn join(parent: &mut [usize], left: usize, right: usize) {
        let left_root = root(parent, left);
        let right_root = root(parent, right);
        parent[right_root] = left_root;
    }

    let index = |image: usize, x: usize, y: usize| image * SIDE * SIDE + y * SIDE + x;
    for y in 0..SIDE {
        for x in 24..SIDE {
            join(&mut parent, index(0, x, y), index(1, x - 24, y));
            join(&mut parent, index(1, x, y), index(2, x - 24, y));
        }
        for x in 0..SIDE - 24 {
            join(&mut parent, index(0, x, y), index(2, x + 24, y));
        }
    }

    std::array::from_fn(|image| {
        let mut pixels = vec![0_u8; SIDE * SIDE * 4];
        for y in 0..SIDE {
            for x in 0..SIDE {
                let mut hash = (root(&mut parent, index(image, x, y)) as u32)
                    .wrapping_mul(0x9e37_79b1)
                    .wrapping_add(0x85eb_ca77);
                hash ^= hash >> 16;
                hash = hash.wrapping_mul(0x7feb_352d);
                hash ^= hash >> 15;
                let value = hash as u8;
                let offset = (y * SIDE + x) * 4;
                pixels[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
            }
        }
        pixels
    })
}

#[test]
fn arbitrary_source_counts_compile_as_linear_storage_buffer_graphs() {
    for count in [1_usize, 2, 4, 7] {
        let mut graph = RenderGraph::new();
        let sources = append_sources(&mut graph, count);
        let output = graph
            .attach(
                PanoramaNode::new(sources.clone())
                    .canvas(PanoramaCanvas::new(Extent::new_2d(181, 179), (-2, -2)).unwrap())
                    .feather_width(16),
            )
            .unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(output.source_count, count);
        assert_eq!(output.extent, Extent::new_2d(181, 179));
        assert_eq!(output.origin, (-2, -2));
        assert_eq!(
            plan.textures()
                .iter()
                .find(|r| r.id == output.texture)
                .unwrap()
                .desc
                .format,
            PixelFormat::Rgba8
        );
        assert!(
            plan.buffers()
                .iter()
                .any(|buffer| buffer.id == output.layout)
        );

        let shaders = plan
            .passes()
            .iter()
            .filter_map(|pass| match pass {
                motionforge::Pass::MixedCompute(pass) => Some(pass.shader.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        let pair_registration_count = plan
            .passes()
            .iter()
            .filter(|pass| match pass {
                motionforge::Pass::Compute(pass) => {
                    pass.shader.as_str() == "motionforge.phase_correlation.cross_power"
                }
                _ => false,
            })
            .count();
        let expected_pair_count = count * count.saturating_sub(1) / 2;
        assert_eq!(
            pair_registration_count, expected_pair_count,
            "each unordered source pair must be registered exactly once"
        );
        assert_eq!(
            shaders
                .iter()
                .filter(|id| **id == "motionforge.panorama.accumulate")
                .count(),
            count
        );
        assert_eq!(
            shaders
                .iter()
                .filter(|id| **id == "motionforge.panorama.resolve")
                .count(),
            1
        );
        assert!(shaders.iter().all(|id| !id.contains("grid")));
        for pass in plan.passes().iter().filter_map(|pass| match pass {
            motionforge::Pass::MixedCompute(pass)
                if pass.shader.as_str() == "motionforge.panorama.accumulate" =>
            {
                Some(pass)
            }
            _ => None,
        }) {
            assert_eq!(
                pass.reads.len(),
                1,
                "each accumulation pass binds one source image"
            );
            assert!(
                !pass.buffer_bindings.is_empty(),
                "accumulation must use storage buffers"
            );
            assert!(
                pass.buffer_bindings
                    .iter()
                    .any(|binding| binding.access == motionforge::Access::ReadWrite),
                "accumulator storage buffers must be read/write"
            );
            assert_eq!(pass.workgroups.len(), 3);
        }
    }
}

#[test]
fn unordered_pair_validation_reuses_per_source_full_resolution_features() {
    const FEATURE_SHADER: &str = "motionforge.panorama.unordered-source-features";
    const PAIR_VALIDATE_SHADER: &str = "motionforge.panorama.unordered-pair-validate";

    let mut graph = RenderGraph::new();
    let sources = (0..2)
        .map(|_| graph.import_texture(large_descriptor()).unwrap())
        .collect::<Vec<_>>();
    let canvas = PanoramaCanvas::new(Extent::new_2d(896, 896), (0, 0)).unwrap();
    let output = graph
        .attach(PanoramaNode::new(sources.clone()).canvas(canvas))
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(output.source_count, sources.len());
    assert_eq!(output.extent, Extent::new_2d(896, 896));
    assert_eq!(output.origin, (0, 0));
    assert_eq!(
        plan.buffers()
            .iter()
            .find(|buffer| buffer.id == output.layout)
            .expect("panorama layout remains readable")
            .desc
            .size,
        32,
        "layout keeps the existing header and one placement per source"
    );
    assert_eq!(
        plan.segments().len(),
        1,
        "panorama remains one GPU submission"
    );

    let feature_passes = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            motionforge::Pass::MixedCompute(pass) if pass.shader.as_str() == FEATURE_SHADER => {
                Some(pass)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        feature_passes.len(),
        sources.len(),
        "each source must produce exactly one reusable feature buffer"
    );

    let mut feature_sources = std::collections::HashSet::new();
    let feature_buffers = feature_passes
        .iter()
        .map(|pass| {
            assert_eq!(pass.reads.len(), 1, "features are derived from one source");
            assert!(pass.writes.is_empty(), "features are stored in a buffer");
            let source = pass.reads[0];
            assert!(sources.contains(&source));
            feature_sources.insert(source);
            assert_eq!(pass.buffer_writes.len(), 1);
            assert_eq!(pass.buffer_reads.len(), 0);
            assert_eq!(pass.buffer_bindings.len(), 1);
            let feature = pass.buffer_writes[0];
            assert_eq!(pass.buffer_bindings[0].buffer, feature);
            assert_eq!(pass.buffer_bindings[0].access, motionforge::Access::Write);
            assert_eq!(pass.workgroups, [32, 32, 1]);
            let resource = plan
                .buffers()
                .iter()
                .find(|resource| resource.id == feature)
                .expect("feature buffer is declared in the plan");
            assert_eq!(resource.desc.size, 512 * 512 * 8);
            feature
        })
        .collect::<Vec<_>>();
    assert_eq!(
        feature_buffers.len(),
        sources.len(),
        "features are source-local and cannot be shared across inputs"
    );
    assert_eq!(
        feature_buffers
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        sources.len(),
        "every source owns a distinct reusable feature resource"
    );
    assert_eq!(
        feature_sources,
        sources.iter().copied().collect(),
        "each input source must have exactly one corresponding feature pass"
    );

    let pair_validation = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            motionforge::Pass::MixedCompute(pass)
                if pass.shader.as_str() == PAIR_VALIDATE_SHADER =>
            {
                Some(pass)
            }
            _ => None,
        })
        .expect("one unordered source pair is validated");
    assert_eq!(pair_validation.workgroups, [1, 1, 1]);
    assert_eq!(pair_validation.reads.len(), 1);
    let raw_control = plan
        .textures()
        .iter()
        .find(|texture| texture.id == pair_validation.reads[0])
        .expect("the raw registration texture is declared");
    assert_eq!(raw_control.desc.format, PixelFormat::Rgba32Float);
    assert_eq!(raw_control.desc.extent, Extent::new_2d(1, 1));
    assert_eq!(
        pair_validation.parameters,
        [512_u32, 512, 128, 128, 2, 0, 1, 8, 8, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
        "the validator retains the raw control geometry and native search window"
    );
    assert!(pair_validation.writes.is_empty());
    assert_eq!(pair_validation.buffer_reads.len(), sources.len() + 1);
    let [pair_matrix] = pair_validation.buffer_writes.as_slice() else {
        panic!("pair validation must write the existing signed pair matrix directly");
    };
    assert_eq!(pair_validation.buffer_bindings.len(), sources.len() + 1);
    assert!(pair_validation.buffer_bindings.iter().any(|binding| {
        binding.buffer == *pair_matrix && binding.access == motionforge::Access::ReadWrite
    }));
    for feature in &feature_buffers {
        assert!(
            pair_validation.buffer_reads.contains(feature),
            "pair validation must read the precomputed feature for each source"
        );
        assert!(pair_validation.buffer_bindings.iter().any(|binding| {
            binding.buffer == *feature && binding.access == motionforge::Access::Read
        }));
    }
    assert_eq!(
        pair_validation
            .buffer_reads
            .iter()
            .copied()
            .filter(|buffer| buffer != pair_matrix)
            .collect::<std::collections::HashSet<_>>(),
        feature_buffers.iter().copied().collect(),
        "pair validation reads exactly the two corresponding source feature buffers"
    );
    assert_eq!(
        pair_validation
            .buffer_bindings
            .iter()
            .map(|binding| binding.slot)
            .collect::<Vec<_>>(),
        [1, 2, 3],
        "the matrix and feature buffers follow the raw registration texture binding"
    );
    assert!(!plan.passes().iter().any(|pass| match pass {
        motionforge::Pass::Compute(pass) => {
            pass.shader.as_str() == "motionforge.panorama.unordered-control-pack"
        }
        motionforge::Pass::MixedCompute(pass) => {
            pass.shader.as_str() == "motionforge.panorama.unordered-pair-pack"
        }
        _ => false,
    }));

    let validation_source = plan
        .shader_source(&motionforge::ShaderId::new(PAIR_VALIDATE_SHADER))
        .expect("pair validation shader is registered");
    assert!(
        validation_source.contains("@workgroup_size(64, 1, 1)"),
        "each pair dispatch must expose parallel candidate lanes"
    );
    assert!(
        !validation_source.contains("luminance_high_pass"),
        "pair validation must use precomputed high-pass values instead of rebuilding 3x3 neighborhoods"
    );
}

#[test]
fn unordered_pair_validation_preserves_raw_ambiguous_and_invalid_records() {
    use motionforge::{
        graph::{Access, Backend, BufferBinding, MixedComputePass, SubmissionStatus},
        prelude::{BufferDesc, BufferUsage},
        wgpu::{OutputReadback, OutputReadbackRequest},
    };

    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            assert_ne!(
                std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref(),
                Ok("1"),
                "required Panorama pair validation GPU unavailable: {error}"
            );
            eprintln!("skipping Panorama pair validation GPU test: {error}");
            return;
        }
    };
    let shader = motionforge::ShaderId::new("motionforge.panorama.unordered-pair-validate");
    let mut panorama = RenderGraph::new();
    let sources = append_sources(&mut panorama, 2);
    panorama
        .attach(
            PanoramaNode::new(sources)
                .canvas(PanoramaCanvas::new(Extent::new_2d(96, 96), (0, 0)).unwrap()),
        )
        .unwrap();
    let plan = panorama.finish().unwrap();
    let source = plan.shader_source(&shader).expect("production pair shader");
    let control_desc =
        TextureDesc::rgba32_float_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let frame = FrameDesc {
        image: control_desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let diagonal = [37_u32, 38, 39, 40];
    for (control, forward, reverse) in [
        (
            [-3.0_f32, 2.0, 1.0, 1.0],
            [24_i32, -16, 0, 2],
            [-24_i32, 16, 0, 2],
        ),
        ([64.0, 0.0, 0.1, 0.096], [-512, 0, 0, 2], [512, 0, 0, 2]),
        ([65.0, 0.0, 1.0, 0.0], [0, 0, 0, 5], [0, 0, 0, 5]),
        ([0.5, 2.0, 1.0, 0.0], [0, 0, 0, 5], [0, 0, 0, 5]),
        ([f32::NAN, 2.0, 1.0, 0.0], [0, 0, 0, 5], [0, 0, 0, 5]),
    ] {
        let mut graph = RenderGraph::new();
        graph.register_wgsl(shader.clone(), source).unwrap();
        let registration = graph.import_texture(control_desc).unwrap();
        graph
            .add_upload(
                registration,
                control.into_iter().flat_map(f32::to_le_bytes).collect(),
            )
            .unwrap();
        let matrix = graph
            .create_buffer(BufferDesc::new(
                64,
                BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
            ))
            .unwrap();
        let features = [(); 2].map(|()| {
            let buffer = graph
                .create_buffer(BufferDesc::new(
                    8,
                    BufferUsage::STORAGE | BufferUsage::COPY_DST,
                ))
                .unwrap();
            graph.add_buffer_upload(buffer, vec![0; 8]).unwrap();
            buffer
        });
        graph
            .add_buffer_upload(
                matrix,
                diagonal
                    .repeat(4)
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect(),
            )
            .unwrap();
        graph
            .add_mixed_compute_pass(MixedComputePass {
                label: "validate raw Panorama pair control".into(),
                shader: shader.clone(),
                reads: vec![registration],
                writes: vec![],
                buffer_bindings: vec![
                    BufferBinding::storage(1, matrix, Access::ReadWrite),
                    BufferBinding::storage(2, features[0], Access::Read),
                    BufferBinding::storage(3, features[1], Access::Read),
                ],
                buffer_reads: vec![matrix, features[0], features[1]],
                buffer_writes: vec![matrix],
                workgroups: [1, 1, 1],
                parameters: [512_u32, 512, 128, 128, 2, 0, 1, 8, 8, 0]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect(),
            })
            .unwrap();
        let plan = graph.finish().unwrap();
        let readback = [OutputReadbackRequest::Buffer {
            buffer: matrix,
            range: 0..64,
        }];
        let (mut submission, mut tickets) = backend
            .execute_with_output_readbacks(&frame, &plan, &readback)
            .unwrap();
        let matrix_bytes = loop {
            if let Some(OutputReadback::Buffer(buffer)) =
                backend.poll_output_readback(&mut tickets[0]).unwrap()
            {
                break buffer;
            }
            std::thread::yield_now();
        };
        while backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
            std::thread::yield_now();
        }
        let words = matrix_bytes
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>();
        let expected = [
            diagonal,
            forward.map(|word| word as u32),
            reverse.map(|word| word as u32),
            diagonal,
        ]
        .concat();
        assert_eq!(words, expected, "raw control {control:?}");
    }
}

#[test]
fn coarse_panorama_ncc_preserves_original_candidate_layout() {
    const COARSE_NCC_SHADER: &str = "motionforge.panorama.unordered-coarse-ncc";

    let mut graph = RenderGraph::new();
    let source = TextureDesc::rgba8_2d(2048, 2048, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let sources = (0..9)
        .map(|_| graph.import_texture(source).unwrap())
        .collect::<Vec<_>>();
    graph
        .attach(
            PanoramaNode::new(sources)
                .canvas(PanoramaCanvas::new(Extent::new_2d(2048, 2048), (0, 0)).unwrap()),
        )
        .expect("large panorama attaches");
    let plan = graph.finish().unwrap();

    let pass = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            motionforge::Pass::Compute(pass) if pass.shader.as_str() == COARSE_NCC_SHADER => {
                Some(pass)
            }
            _ => None,
        })
        .expect("large panoramas declare coarse NCC registration");

    assert_eq!(
        pass.workgroups,
        [64, 64, 1],
        "each workgroup retains the original 8x8 candidate tile"
    );
    assert_eq!(
        pass.reads.len(),
        2,
        "each score compares two source thumbnails"
    );
    assert_eq!(
        pass.writes.len(),
        1,
        "the score surface remains a single GPU resource"
    );
    assert_eq!(
        plan.textures()
            .iter()
            .find(|texture| texture.id == pass.writes[0])
            .expect("the NCC score surface is declared")
            .desc,
        TextureDesc::rgba32_float_2d(512, 512, TextureUsage::SAMPLED | TextureUsage::STORAGE,),
        "all fallback shift candidates retain one score texel each"
    );
    assert_eq!(
        pass.parameters,
        [256_u32, 256, 512, 512]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
        "the kernel receives unchanged thumbnail and search extents"
    );
    let shader = plan
        .shader_source(&motionforge::ShaderId::new(COARSE_NCC_SHADER))
        .expect("coarse NCC shader is registered");
    assert!(
        shader.contains("@workgroup_size(8, 8, 1)"),
        "each candidate keeps the original sequential 16x16 sample accumulation"
    );
    assert!(shader.contains("const SAMPLE_SIDE: u32 = 16u;"));
}

#[test]
fn batched_coarse_panorama_binds_the_ordered_control_atlas_once() {
    const NCC_SHADER: &str = "motionforge.panorama.batched-coarse-ncc";
    const REDUCE_SHADER: &str = "motionforge.panorama.batched-coarse-reduce";
    const PAIR_SHADER: &str = "motionforge.panorama.unordered-pair-validate";
    let mut graph = RenderGraph::new();
    let sources = (0..3)
        .map(|_| graph.import_texture(large_descriptor()).unwrap())
        .collect::<Vec<_>>();
    graph
        .attach(
            PanoramaNode::new(sources)
                .canvas(PanoramaCanvas::new(Extent::new_2d(1024, 512), (0, 0)).unwrap()),
        )
        .unwrap();
    let plan = graph.finish().unwrap();
    let passes = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            motionforge::Pass::MixedCompute(pass) => Some(pass),
            _ => None,
        })
        .collect::<Vec<_>>();
    let [score]: [&motionforge::graph::MixedComputePass; 1] = passes
        .iter()
        .copied()
        .filter(|pass| pass.shader.as_str() == NCC_SHADER)
        .collect::<Vec<_>>()
        .try_into()
        .expect("one coarse score dispatch");
    let [reduce]: [&motionforge::graph::MixedComputePass; 1] = passes
        .iter()
        .copied()
        .filter(|pass| pass.shader.as_str() == REDUCE_SHADER)
        .collect::<Vec<_>>()
        .try_into()
        .expect("one coarse reduce dispatch");
    assert_eq!(score.workgroups, [16, 16, 3]);
    assert_eq!(reduce.workgroups, [3, 1, 1]);
    assert_eq!(score.buffer_writes, reduce.buffer_reads);
    let score_plane = plan
        .buffers()
        .iter()
        .find(|resource| resource.id == score.buffer_writes[0])
        .unwrap();
    assert_eq!(score_plane.desc.size, 3 * 128 * 128 * 4);
    let atlas = plan
        .textures()
        .iter()
        .find(|resource| resource.id == reduce.writes[0])
        .unwrap();
    assert_eq!(
        atlas.desc,
        TextureDesc::rgba32_float_2d(3, 1, TextureUsage::SAMPLED | TextureUsage::STORAGE)
    );
    let controls = passes
        .iter()
        .filter(|pass| pass.shader.as_str() == PAIR_SHADER)
        .enumerate()
        .map(|(pair_index, pass)| {
            assert_eq!(pass.reads, [atlas.id]);
            let index = u32::from_le_bytes(pass.parameters[36..40].try_into().unwrap());
            assert_eq!(index, pair_index as u32);
            index
        })
        .collect::<Vec<_>>();
    assert_eq!(controls, [0, 1, 2]);
}

#[test]
fn batched_panorama_native_refinement_uses_one_dispatch_for_all_pairs() {
    const BATCHED_PAIR_SHADER: &str = "motionforge.panorama.batched-pair-validate";
    const SOLO_PAIR_SHADER: &str = "motionforge.panorama.unordered-pair-validate";
    let mut graph = RenderGraph::new();
    let sources = (0..9)
        .map(|_| graph.import_texture(large_descriptor()).unwrap())
        .collect::<Vec<_>>();
    graph
        .attach(
            PanoramaNode::new(sources)
                .canvas(PanoramaCanvas::new(Extent::new_2d(896, 896), (0, 0)).unwrap()),
        )
        .unwrap();
    let plan = graph.finish().unwrap();
    let passes = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            motionforge::Pass::MixedCompute(pass) => Some(pass),
            _ => None,
        })
        .collect::<Vec<_>>();
    let [validator]: [&motionforge::graph::MixedComputePass; 1] = passes
        .iter()
        .copied()
        .filter(|pass| pass.shader.as_str() == BATCHED_PAIR_SHADER)
        .collect::<Vec<_>>()
        .try_into()
        .expect("all eligible native pairs share one dispatch");
    assert_eq!(validator.workgroups, [36, 1, 1]);
    assert_eq!(validator.reads.len(), 1);
    assert!(validator.writes.is_empty());
    let [matrix, features, pairs] = validator.buffer_bindings.as_slice() else {
        panic!("expected the existing pair matrix, shared features and ordered pair table");
    };
    assert_eq!(validator.buffer_writes, [matrix.buffer]);
    assert_eq!(matrix.access, motionforge::Access::ReadWrite);
    let size = |buffer| {
        plan.buffers()
            .iter()
            .find(|resource| resource.id == buffer)
            .unwrap()
            .desc
            .size
    };
    assert_eq!(size(features.buffer), 9 * 512 * 512 * 8);
    assert_eq!(size(pairs.buffer), 36 * 8);
    assert!(
        !passes
            .iter()
            .any(|pass| pass.shader.as_str() == SOLO_PAIR_SHADER)
    );
}

#[test]
fn gpu_coarse_panorama_keeps_flat_and_repetitive_pairs_ambiguous() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "required coarse-NCC ambiguity GPU test could not initialize adapter: {error}"
                );
            }
            eprintln!("skipping coarse-NCC ambiguity GPU test: {error}");
            return;
        }
    };
    let flat = vec![42_u8; 512 * 512 * 4];
    let repetitive = large_repetitive_frame();

    for (case, pair) in [
        ("flat", vec![flat.clone(), flat.clone()]),
        ("periodic", vec![repetitive.clone(), repetitive]),
    ] {
        let diagnostic = large_panorama_diagnostic(&mut backend, &pair, Extent::new_2d(1024, 512));
        assert_eq!(
            diagnostic.status,
            PanoramaDiagnostics::AmbiguousRegistration { edge: 0 },
            "{case} thumbnails must not create a false confident edge; placements={:?}",
            diagnostic.placements
        );
    }
}

#[test]
fn gpu_coarse_panorama_accepts_overlap_just_above_thirty_percent() {
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "required coarse-NCC overlap GPU test could not initialize adapter: {error}"
                );
            }
            eprintln!("skipping coarse-NCC overlap GPU test: {error}");
            return;
        }
    };
    let diagnostic = large_panorama_diagnostic(
        &mut backend,
        &[large_scene_crop(0, 0), large_scene_crop(352, 0)],
        Extent::new_2d(864, 512),
    );

    assert_eq!(diagnostic.status, PanoramaDiagnostics::Ready);
    assert_eq!(diagnostic.placements, Some(vec![(0, 0), (352, 0)]));
}

#[test]
fn full_hd_canvas_uses_bounded_two_dimensional_dispatch_without_gpu_allocation() {
    let mut graph = RenderGraph::new();
    let source = graph.import_texture(descriptor()).unwrap();
    graph
        .attach(
            PanoramaNode::new(vec![source])
                .canvas(PanoramaCanvas::new(Extent::new_2d(3840, 2160), (-128, -128)).unwrap()),
        )
        .unwrap();
    let plan = graph.finish().unwrap();
    let pixel_count = 3840_u64 * 2160;
    for pass in plan.passes().iter().filter_map(|pass| match pass {
        motionforge::Pass::MixedCompute(pass)
            if matches!(
                pass.shader.as_str(),
                "motionforge.panorama.unordered-init"
                    | "motionforge.panorama.accumulate"
                    | "motionforge.panorama.resolve"
            ) =>
        {
            Some(pass)
        }
        _ => None,
    }) {
        assert!(
            pass.workgroups[0] <= 65_535,
            "X dispatch exceeds WebGPU limit"
        );
        assert!(
            pass.workgroups[1] <= 65_535,
            "Y dispatch exceeds WebGPU limit"
        );
        let invocation_capacity =
            u64::from(pass.workgroups[0]) * u64::from(pass.workgroups[1]) * 64;
        assert!(
            invocation_capacity >= pixel_count,
            "{} dispatch does not cover the fixed canvas",
            pass.shader.as_str()
        );
    }
}

#[test]
fn empty_and_invalid_panorama_inputs_fail_without_changing_graph_resources_or_passes() {
    let mut graph = RenderGraph::new();
    let before = graph.import_texture(descriptor()).unwrap();
    let error = graph.attach(PanoramaNode::new(Vec::new())).unwrap_err();
    assert!(matches!(
        error,
        motionforge::algorithms::PanoramaError::EmptyInputs
    ));
    let after = graph.finish().unwrap();
    assert!(after.passes().is_empty());
    assert_eq!(after.textures().len(), 1);
    assert_eq!(after.textures()[0].id, before);
}

#[test]
fn panorama_rejects_mismatched_sources_and_missing_canvas_transactionally() {
    let mut graph = RenderGraph::new();
    let first = graph.import_texture(descriptor()).unwrap();
    let second = graph
        .import_texture(TextureDesc::rgba8_2d(
            32,
            64,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    assert!(
        graph
            .attach(PanoramaNode::new(vec![first, second]))
            .is_err()
    );
    let plan = graph.finish().unwrap();
    assert!(plan.passes().is_empty());
    assert_eq!(plan.textures().len(), 2);
}

#[test]
fn panorama_rejects_non_power_of_two_registration_extent_without_partial_graph_work() {
    let mut graph = RenderGraph::new();
    let first = graph
        .import_texture(TextureDesc::rgba8_2d(
            48,
            64,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let second = graph
        .import_texture(TextureDesc::rgba8_2d(
            48,
            64,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    assert!(
        graph
            .attach(
                PanoramaNode::new(vec![first, second])
                    .canvas(PanoramaCanvas::new(Extent::new_2d(96, 64), (0, 0)).unwrap())
            )
            .is_err()
    );
    let plan = graph.finish().unwrap();
    assert!(plan.passes().is_empty());
    assert_eq!(plan.textures().len(), 2);
}

#[test]
fn panorama_rejects_unsampled_source_before_graph_mutation() {
    let mut graph = RenderGraph::new();
    let source = graph
        .import_texture(TextureDesc::rgba8_2d(64, 64, TextureUsage::COPY_DST))
        .unwrap();
    assert!(
        graph
            .attach(
                PanoramaNode::new(vec![source])
                    .canvas(PanoramaCanvas::new(Extent::new_2d(64, 64), (0, 0)).unwrap(),),
            )
            .is_err()
    );
    let plan = graph.finish().unwrap();
    assert!(plan.passes().is_empty());
    assert_eq!(plan.textures().len(), 1);
    assert!(plan.buffers().is_empty());
}

#[test]
fn panorama_rejects_minimum_world_origin_without_overflow_or_graph_mutation() {
    let mut graph = RenderGraph::new();
    let source = graph.import_texture(descriptor()).unwrap();
    let canvas = PanoramaCanvas::new(Extent::new_2d(64, 64), (i32::MIN, 0)).unwrap();
    let error = graph
        .attach(PanoramaNode::new(vec![source]).canvas(canvas))
        .unwrap_err();
    assert!(matches!(
        error,
        motionforge::algorithms::PanoramaError::SourceOutsideCanvas { source: 0 }
    ));
    let plan = graph.finish().unwrap();
    assert!(plan.passes().is_empty());
    assert!(plan.buffers().is_empty());
    assert_eq!(plan.textures().len(), 1);
}

#[test]
fn panorama_rejects_canvas_scratch_over_device_storage_cap_transactionally() {
    let mut graph = RenderGraph::new();
    let source = graph.import_texture(descriptor()).unwrap();
    let canvas = PanoramaCanvas::new(Extent::new_2d(4096, 2160), (-1, -1)).unwrap();
    let error = graph
        .attach(PanoramaNode::new(vec![source]).canvas(canvas))
        .unwrap_err();
    assert!(matches!(
        error,
        motionforge::algorithms::PanoramaError::StorageBufferTooLarge {
            buffer_size,
            maximum
        } if buffer_size > maximum
    ));
    let plan = graph.finish().unwrap();
    assert!(plan.passes().is_empty());
    assert!(plan.buffers().is_empty());
    assert_eq!(plan.textures().len(), 1);
}

#[test]
fn panorama_diagnostics_layout_is_little_endian_and_supports_wide_edge_indices() {
    let mut bytes = vec![0_u8; 16 + 302 * 8];
    bytes[0..4].copy_from_slice(&1_u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&300_u32.to_le_bytes());
    bytes[8..12].copy_from_slice(&(-17_i32).to_le_bytes());
    bytes[12..16].copy_from_slice(&23_i32.to_le_bytes());
    for index in 0..301 {
        let offset = 16 + index * 8;
        bytes[offset..offset + 4].copy_from_slice(&(index as i32).to_le_bytes());
        bytes[offset + 4..offset + 8].copy_from_slice(&(-(index as i32)).to_le_bytes());
    }

    let decoded = PanoramaReadback::decode_buffer(&bytes, 302).unwrap();
    assert_eq!(
        decoded.status,
        PanoramaDiagnostics::AmbiguousRegistration { edge: 300 }
    );
    assert_eq!(decoded.placements.as_ref().unwrap()[300], (300, -300));
}

#[test]
fn panorama_readback_preserves_typed_canvas_failure() {
    let mut bytes = vec![0_u8; 16 + 2 * 8];
    bytes[0..4].copy_from_slice(&4_u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&1_u32.to_le_bytes());
    bytes[8..12].copy_from_slice(&(-3_i32).to_le_bytes());
    bytes[12..16].copy_from_slice(&5_i32.to_le_bytes());
    let decoded = PanoramaReadback::decode_buffer(&bytes, 2).unwrap();
    assert_eq!(
        decoded.status,
        PanoramaDiagnostics::CanvasOutOfBounds { source: 1 }
    );
    assert_eq!(decoded.placements, None);
}

#[test]
fn panorama_cpu_oracle_accumulates_all_weighted_rgba_sources_before_normalizing() {
    let sources = [
        (0_i32, 0_i32, [100_u8, 20, 40, 80]),
        (24, 0, [20_u8, 100, 40, 160]),
        (48, 0, [20_u8, 40, 100, 240]),
    ];
    let actual = cpu_weighted_reference(&sources, 80, 64, 16);
    let overlap = actual[((8 * 80 + 32) * 4)..((8 * 80 + 32) * 4 + 4)].to_vec();
    assert_eq!(overlap, vec![60, 60, 40, 120]);
}

fn cpu_weighted_reference(
    sources: &[(i32, i32, [u8; 4])],
    width: u32,
    height: u32,
    feather: u32,
) -> Vec<u8> {
    let mut output = vec![0_u8; (width * height * 4) as usize];
    for y in 0..height as i32 {
        for x in 0..width as i32 {
            let mut sums = [0.0_f32; 4];
            let mut total_weight = 0.0_f32;
            for &(left, top, rgba) in sources {
                let local_x = x - left;
                let local_y = y - top;
                if !(0..64).contains(&local_x) || !(0..64).contains(&local_y) {
                    continue;
                }
                let edge = (local_x + 1)
                    .min(local_y + 1)
                    .min(64 - local_x)
                    .min(64 - local_y) as f32;
                let weight = (edge / feather as f32).clamp(0.0, 1.0);
                for channel in 0..4 {
                    sums[channel] += rgba[channel] as f32 * weight;
                }
                total_weight += weight;
            }
            if total_weight > 0.0 {
                let offset = ((y as u32 * width + x as u32) * 4) as usize;
                for channel in 0..4 {
                    output[offset + channel] = (sums[channel] / total_weight).round() as u8;
                }
            }
        }
    }
    output
}

#[test]
fn seven_image_gpu_panorama_matches_independent_weighted_rgba_reference() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!("required panorama GPU test could not initialize adapter: {error}");
            }
            eprintln!("skipping panorama GPU test: {error}");
            return;
        }
    };
    let width = 64_u32;
    let height = 64_u32;
    let positions = [
        (0_i32, 0_i32),
        (24, 0),
        (48, 0),
        (48, 24),
        (24, 24),
        (0, 24),
        (0, 48),
    ];
    let mut graph = RenderGraph::new();
    let sources = append_sources(&mut graph, positions.len());
    let mut images = Vec::new();
    for (index, &(left, top)) in positions.iter().enumerate() {
        let mut pixels = vec![0_u8; (width * height * 4) as usize];
        for y in 0..height as i32 {
            for x in 0..width as i32 {
                let world_x = x + left;
                let world_y = y + top;
                let noise = ((world_x * 31
                    + world_y * 17
                    + world_x * world_y * 13
                    + world_x * world_x * 7
                    + world_y * world_y * 11)
                    .rem_euclid(251)) as u8;
                let offset = ((y as u32 * width + x as u32) * 4) as usize;
                pixels[offset..offset + 4].copy_from_slice(&[
                    noise,
                    noise.wrapping_mul(3),
                    255_u8.wrapping_sub(noise),
                    160 + index as u8,
                ]);
            }
        }
        graph.add_upload(sources[index], pixels.clone()).unwrap();
        images.push(pixels);
    }
    let canvas = PanoramaCanvas::new(Extent::new_2d(181, 179), (-2, -2)).unwrap();
    let output = graph
        .attach(PanoramaNode::new(sources).canvas(canvas).feather_width(16))
        .unwrap();
    let plan = graph.finish().unwrap();
    assert_eq!(
        plan.passes()
            .iter()
            .filter(|pass| matches!(pass, motionforge::Pass::Upload { .. }))
            .count(),
        7
    );
    let frame = FrameDesc {
        image: descriptor(),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let mut ticket = executor
        .backend_mut()
        .begin_readback_for_submission(
            &submission,
            output.texture,
            output.extent.width,
            output.extent.height,
        )
        .unwrap();
    let actual = loop {
        if let Some(pixels) = executor.backend_mut().poll_readback(&mut ticket).unwrap() {
            break pixels;
        }
        std::thread::yield_now();
    };
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        motionforge::graph::SubmissionStatus::Ready
    );
    let cpu_sources = positions
        .iter()
        .enumerate()
        .map(|(index, &(x, y))| {
            let mut packed = vec![0_u8; (width * height * 4) as usize];
            for py in 0..height as i32 {
                for px in 0..width as i32 {
                    let gx = px + x;
                    let gy = py + y;
                    let noise = ((gx * 31 + gy * 17 + gx * gy * 13 + gx * gx * 7 + gy * gy * 11)
                        .rem_euclid(251)) as u8;
                    let offset = ((py as u32 * width + px as u32) * 4) as usize;
                    packed[offset..offset + 4].copy_from_slice(&[
                        noise,
                        noise.wrapping_mul(3),
                        255_u8.wrapping_sub(noise),
                        160 + index as u8,
                    ]);
                }
            }
            (x + 2, y + 2, packed)
        })
        .collect::<Vec<_>>();
    let expected =
        cpu_weighted_reference_images(&cpu_sources, output.extent.width, output.extent.height, 16);
    assert_eq!(actual.len(), expected.len());
    let max_error = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(
        max_error <= 2,
        "seven-source weighted RGBA output differs from independent oracle by {max_error}"
    );
}

#[test]
fn shuffled_gpu_panorama_discovers_overlaps_without_traversal_order() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!("required shuffled-panorama GPU test could not initialize adapter: {error}");
            }
            eprintln!("skipping shuffled-panorama GPU test: {error}");
            return;
        }
    };

    let ordered_scene_positions = [(0_i32, 0_i32), (24, 0), (48, 0)];
    let shuffled_scene_indices = [0_usize, 2, 1];
    let source_count = shuffled_scene_indices.len();
    let mut graph = RenderGraph::new();
    let sources = append_sources(&mut graph, source_count);
    let mut oracle_sources = Vec::with_capacity(sources.len());
    for (input_index, (&source, scene_index)) in
        sources.iter().zip(shuffled_scene_indices).enumerate()
    {
        let (left, top) = ordered_scene_positions[scene_index];
        let pixels = scene_crop(left, top, 128 + input_index as u8 * 32);
        graph.add_upload(source, pixels.clone()).unwrap();
        oracle_sources.push((left + 2, top + 2, pixels));
    }

    let canvas = PanoramaCanvas::new(Extent::new_2d(116, 68), (-2, -2)).unwrap();
    let output = graph
        .attach(PanoramaNode::new(sources).canvas(canvas).feather_width(16))
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor(),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let requests = [
        motionforge::wgpu::OutputReadbackRequest::Buffer {
            buffer: output.layout,
            range: 0..40,
        },
        motionforge::wgpu::OutputReadbackRequest::Texture {
            texture: output.texture,
            width: output.extent.width,
            height: output.extent.height,
        },
    ];
    let mut backend = backend;
    let (_submission, mut tickets) = backend
        .execute_with_output_readbacks(&frame, &plan, &requests)
        .unwrap();
    let mut diagnostic = None;
    let mut rendered = None;
    while diagnostic.is_none() || rendered.is_none() {
        for (index, ticket) in tickets.iter_mut().enumerate() {
            if index == 0 && diagnostic.is_none() {
                if let Some(motionforge::wgpu::OutputReadback::Buffer(buffer)) =
                    backend.poll_output_readback(ticket).unwrap()
                {
                    diagnostic = Some(
                        PanoramaReadback::decode_buffer(buffer.as_bytes(), source_count).unwrap(),
                    );
                }
            } else if index == 1
                && rendered.is_none()
                && let Some(motionforge::wgpu::OutputReadback::Texture(pixels)) =
                    backend.poll_output_readback(ticket).unwrap()
            {
                rendered = Some(pixels);
            }
        }
        if diagnostic.is_none() || rendered.is_none() {
            std::thread::yield_now();
        }
    }

    let diagnostic = diagnostic.unwrap();
    assert_eq!(diagnostic.status, PanoramaDiagnostics::Ready);
    assert_eq!(
        diagnostic.placements,
        Some(vec![(2, 2), (50, 2), (26, 2)]),
        "placements must remain associated with caller input order even when that order is shuffled"
    );
    let expected = cpu_weighted_reference_images(
        &oracle_sources,
        output.extent.width,
        output.extent.height,
        16,
    );
    let rendered = rendered.unwrap();
    let max_error = rendered
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| actual.abs_diff(*expected))
        .max()
        .unwrap_or(0);
    assert!(
        max_error <= 2,
        "shuffled three-image output differs from the independent weighted RGBA oracle by {max_error}"
    );
}

#[test]
fn disconnected_gpu_panorama_source_is_reported_and_never_fabricated_into_output() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "required disconnected-panorama GPU test could not initialize adapter: {error}"
                );
            }
            eprintln!("skipping disconnected-panorama GPU test: {error}");
            return;
        }
    };

    let mut graph = RenderGraph::new();
    let sources = append_sources(&mut graph, 4);
    for (source, pixels) in sources.iter().copied().zip([
        scene_crop(0, 0, 255),
        scene_crop(24, 0, 255),
        scene_crop(48, 0, 255),
        vec![0_u8; 64 * 64 * 4],
    ]) {
        graph.add_upload(source, pixels).unwrap();
    }
    let output = graph
        .attach(
            PanoramaNode::new(sources.clone())
                .canvas(PanoramaCanvas::new(Extent::new_2d(116, 68), (-2, -2)).unwrap())
                .feather_width(16),
        )
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor(),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let requests = [
        motionforge::wgpu::OutputReadbackRequest::Buffer {
            buffer: output.layout,
            range: 0..48,
        },
        motionforge::wgpu::OutputReadbackRequest::Texture {
            texture: output.texture,
            width: output.extent.width,
            height: output.extent.height,
        },
    ];
    let mut backend = backend;
    let (_submission, mut tickets) = backend
        .execute_with_output_readbacks(&frame, &plan, &requests)
        .unwrap();
    let mut diagnostic = None;
    let mut rendered = None;
    while diagnostic.is_none() || rendered.is_none() {
        for (index, ticket) in tickets.iter_mut().enumerate() {
            if index == 0 && diagnostic.is_none() {
                if let Some(motionforge::wgpu::OutputReadback::Buffer(buffer)) =
                    backend.poll_output_readback(ticket).unwrap()
                {
                    diagnostic = Some(
                        PanoramaReadback::decode_buffer(buffer.as_bytes(), sources.len()).unwrap(),
                    );
                }
            } else if index == 1
                && rendered.is_none()
                && let Some(motionforge::wgpu::OutputReadback::Texture(pixels)) =
                    backend.poll_output_readback(ticket).unwrap()
            {
                rendered = Some(pixels);
            }
        }
        if diagnostic.is_none() || rendered.is_none() {
            std::thread::yield_now();
        }
    }

    let diagnostic = diagnostic.unwrap();
    assert_eq!(
        diagnostic.status,
        PanoramaDiagnostics::DisconnectedSource { source: 3 },
        "the graph must identify the disconnected input by its caller-order index"
    );
    assert!(
        rendered.unwrap().iter().all(|channel| *channel == 0),
        "a disconnected input must fail closed to transparent output"
    );
}

#[test]
fn gpu_panorama_rejects_high_confidence_pair_with_inconsistent_sampled_overlap() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!("required NCC-rejection GPU test could not initialize adapter: {error}");
            }
            eprintln!("skipping NCC-rejection GPU test: {error}");
            return;
        }
    };

    let reference = scene_crop(0, 0, 255);
    let mut changed = reference.clone();
    for sample_y in 0..16_usize {
        for sample_x in 0..16_usize {
            let x = sample_x * 4 + 2;
            let y = sample_y * 4 + 2;
            let offset = (y * 64 + x) * 4;
            for channel in 0..3 {
                changed[offset + channel] = u8::MAX - changed[offset + channel];
            }
        }
    }

    let mut graph = RenderGraph::new();
    let sources = append_sources(&mut graph, 2);
    graph.add_upload(sources[0], reference.clone()).unwrap();
    graph.add_upload(sources[1], changed).unwrap();
    let raw_registration = PanoramaRegistration::new(64, 64)
        .unwrap()
        .add_to_graph(&mut graph, sources[0], sources[1])
        .unwrap();
    let output = graph
        .attach(
            PanoramaNode::new(sources)
                .canvas(PanoramaCanvas::new(Extent::new_2d(73, 71), (-4, -3)).unwrap())
                .feather_width(16),
        )
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor(),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let requests = [
        motionforge::wgpu::OutputReadbackRequest::Texture {
            texture: raw_registration,
            width: 1,
            height: 1,
        },
        motionforge::wgpu::OutputReadbackRequest::Buffer {
            buffer: output.layout,
            range: 0..32,
        },
        motionforge::wgpu::OutputReadbackRequest::Texture {
            texture: output.texture,
            width: output.extent.width,
            height: output.extent.height,
        },
    ];
    let mut backend = backend;
    let (_submission, mut tickets) = backend
        .execute_with_output_readbacks(&frame, &plan, &requests)
        .unwrap();
    let mut control = None;
    let mut diagnostic = None;
    let mut rendered = None;
    while control.is_none() || diagnostic.is_none() || rendered.is_none() {
        for (index, ticket) in tickets.iter_mut().enumerate() {
            if (index == 0 && control.is_some())
                || (index == 1 && diagnostic.is_some())
                || (index == 2 && rendered.is_some())
            {
                continue;
            }
            if let Some(readback) = backend.poll_output_readback(ticket).unwrap() {
                match (index, readback) {
                    (0, motionforge::wgpu::OutputReadback::Texture(bytes)) => control = Some(bytes),
                    (1, motionforge::wgpu::OutputReadback::Buffer(bytes)) => {
                        diagnostic =
                            Some(PanoramaReadback::decode_buffer(bytes.as_bytes(), 2).unwrap())
                    }
                    (2, motionforge::wgpu::OutputReadback::Texture(bytes)) => {
                        rendered = Some(bytes)
                    }
                    _ => panic!("unexpected output readback kind at index {index}"),
                }
            }
        }
        if control.is_none() || diagnostic.is_none() || rendered.is_none() {
            std::thread::yield_now();
        }
    }

    let alignment = PanoramaRegistration::new(64, 64)
        .unwrap()
        .decode(control.as_deref().unwrap())
        .unwrap();
    assert!(
        alignment.confidence() >= 0.05,
        "fixture must retain a strong phase-correlation peak; got {}",
        alignment.confidence()
    );
    assert_eq!(
        diagnostic.unwrap().status,
        PanoramaDiagnostics::DisconnectedSource { source: 1 },
        "the GPU overlap-content check must reject the only pair despite its strong phase peak"
    );
    assert!(
        rendered.unwrap().iter().all(|channel| *channel == 0),
        "a pair rejected by content validation must fail closed to transparent output"
    );
}

#[test]
fn gpu_panorama_refines_coarse_registration_to_off_grid_full_resolution_translation() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!("required coarse-panorama GPU test could not initialize adapter: {error}");
            }
            eprintln!("skipping coarse-panorama GPU test: {error}");
            return;
        }
    };

    let scene_positions = [(0_i32, 0_i32), (195, 0), (390, 0)];
    let input_order = [0_usize, 2, 1];
    let mut graph = RenderGraph::new();
    let sources = (0..input_order.len())
        .map(|_| graph.import_texture(large_descriptor()).unwrap())
        .collect::<Vec<_>>();
    for (&source, scene_index) in sources.iter().zip(input_order) {
        let (x, y) = scene_positions[scene_index];
        graph.add_upload(source, large_scene_crop(x, y)).unwrap();
    }
    let output = graph
        .attach(
            PanoramaNode::new(sources.clone())
                .canvas(PanoramaCanvas::new(Extent::new_2d(916, 520), (-4, -4)).unwrap())
                .feather_width(32),
        )
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: large_descriptor(),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let request = [motionforge::wgpu::OutputReadbackRequest::Buffer {
        buffer: output.layout,
        range: 0..40,
    }];
    let mut backend = backend;
    let (_submission, mut tickets) = backend
        .execute_with_output_readbacks(&frame, &plan, &request)
        .unwrap();
    let mut diagnostic = None;
    while diagnostic.is_none() {
        if let Some(motionforge::wgpu::OutputReadback::Buffer(buffer)) =
            backend.poll_output_readback(&mut tickets[0]).unwrap()
        {
            diagnostic = Some(PanoramaReadback::decode_buffer(buffer.as_bytes(), 3).unwrap());
        } else {
            std::thread::yield_now();
        }
    }

    let diagnostic = diagnostic.unwrap();
    assert_eq!(diagnostic.status, PanoramaDiagnostics::Ready);
    assert_eq!(
        diagnostic.placements,
        Some(vec![(4, 4), (394, 4), (199, 4)]),
        "local full-resolution refinement must recover translations not divisible by the 4x thumbnail scale"
    );
}

#[test]
fn gpu_panorama_rejects_weaker_false_edges_and_stitches_nine_shuffled_sources() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "required nine-source panorama GPU test could not initialize adapter: {error}"
                );
            }
            eprintln!("skipping nine-source panorama GPU test: {error}");
            return;
        }
    };

    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/panorama/input/frame-%03d.png");
    let mut stream = FrameSequence::open_auto(
        Input::sequence(&root, FrameRate::new(1, 1).unwrap(), 1),
        None,
    )
    .unwrap();
    let mut decoded = Vec::new();
    while let Some(frame) = stream.next_envelope().unwrap() {
        decoded.push(frame.packed().unwrap().clone());
    }
    assert_eq!(decoded.len(), 9);

    let input_order = [0_usize, 8, 1, 6, 3, 5, 2, 7, 4];
    let expected_positions = [
        (0, 0),
        (384, 384),
        (192, 0),
        (0, 384),
        (384, 192),
        (0, 192),
        (384, 0),
        (192, 384),
        (192, 192),
    ];
    let mut graph = RenderGraph::new();
    let sources = (0..input_order.len())
        .map(|_| graph.import_texture(large_descriptor()).unwrap())
        .collect::<Vec<_>>();
    for (&source, scene_index) in sources.iter().zip(input_order) {
        graph
            .add_upload(source, decoded[scene_index].pixels.clone())
            .unwrap();
    }
    let output = graph
        .attach(
            PanoramaNode::new(sources)
                .canvas(PanoramaCanvas::new(Extent::new_2d(896, 896), (0, 0)).unwrap())
                .feather_width(48),
        )
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: large_descriptor(),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let request = [motionforge::wgpu::OutputReadbackRequest::Buffer {
        buffer: output.layout,
        range: 0..88,
    }];
    let mut backend = backend;
    let (_submission, mut tickets) = backend
        .execute_with_output_readbacks(&frame, &plan, &request)
        .unwrap();
    let mut bytes = None;
    while bytes.is_none() {
        if let Some(motionforge::wgpu::OutputReadback::Buffer(buffer)) =
            backend.poll_output_readback(&mut tickets[0]).unwrap()
        {
            bytes = Some(buffer.as_bytes().to_vec());
        } else {
            std::thread::yield_now();
        }
    }
    let diagnostic = PanoramaReadback::decode_buffer(bytes.as_deref().unwrap(), 9).unwrap();
    assert_eq!(diagnostic.status, PanoramaDiagnostics::Ready);
    assert_eq!(diagnostic.placements, Some(expected_positions.to_vec()));
}

#[test]
fn gpu_panorama_rejects_a_strong_inconsistent_registration_cycle() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "required inconsistent-cycle GPU test could not initialize adapter: {error}"
                );
            }
            eprintln!("skipping inconsistent-cycle GPU test: {error}");
            return;
        }
    };

    let mut graph = RenderGraph::new();
    let sources = append_sources(&mut graph, 3);
    for (source, pixels) in sources.iter().zip(inconsistent_cycle_sources()) {
        graph.add_upload(*source, pixels).unwrap();
    }
    let output = graph
        .attach(
            PanoramaNode::new(sources)
                .canvas(PanoramaCanvas::new(Extent::new_2d(144, 72), (-32, -4)).unwrap())
                .feather_width(16),
        )
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor(),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let requests = [
        motionforge::wgpu::OutputReadbackRequest::Buffer {
            buffer: output.layout,
            range: 0..40,
        },
        motionforge::wgpu::OutputReadbackRequest::Texture {
            texture: output.texture,
            width: output.extent.width,
            height: output.extent.height,
        },
    ];
    let mut backend = backend;
    let (_submission, mut tickets) = backend
        .execute_with_output_readbacks(&frame, &plan, &requests)
        .unwrap();
    let mut diagnostic = None;
    let mut pixels = None;
    while diagnostic.is_none() || pixels.is_none() {
        for (index, ticket) in tickets.iter_mut().enumerate() {
            if index == 0 && diagnostic.is_none() {
                if let Some(motionforge::wgpu::OutputReadback::Buffer(buffer)) =
                    backend.poll_output_readback(ticket).unwrap()
                {
                    diagnostic =
                        Some(PanoramaReadback::decode_buffer(buffer.as_bytes(), 3).unwrap());
                }
            } else if index == 1
                && pixels.is_none()
                && let Some(motionforge::wgpu::OutputReadback::Texture(readback)) =
                    backend.poll_output_readback(ticket).unwrap()
            {
                pixels = Some(readback);
            }
        }
        if diagnostic.is_none() || pixels.is_none() {
            std::thread::yield_now();
        }
    }

    assert_eq!(
        diagnostic.unwrap().status,
        PanoramaDiagnostics::InconsistentPair {
            pair: (1, 2),
            residual: (-72, 0),
        },
        "an equally strong but contradictory edge must fail registration"
    );
    assert!(
        pixels.unwrap().iter().all(|channel| *channel == 0),
        "a strong inconsistent cycle must resolve the output as transparent"
    );
}

#[test]
fn single_image_gpu_panorama_copies_pixels_and_reports_canvas_relative_placement() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "required single-source panorama GPU test could not initialize adapter: {error}"
                );
            }
            eprintln!("skipping single-source panorama GPU test: {error}");
            return;
        }
    };
    let pixels = scene_crop(0, 0, 0);
    let mut graph = RenderGraph::new();
    let source = graph.import_texture(descriptor()).unwrap();
    graph.add_upload(source, pixels.clone()).unwrap();
    let output = graph
        .attach(
            PanoramaNode::new(vec![source])
                .canvas(PanoramaCanvas::new(Extent::new_2d(72, 70), (-3, -2)).unwrap())
                .feather_width(16),
        )
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor(),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let requests = [
        motionforge::wgpu::OutputReadbackRequest::Buffer {
            buffer: output.layout,
            range: 0..24,
        },
        motionforge::wgpu::OutputReadbackRequest::Texture {
            texture: output.texture,
            width: output.extent.width,
            height: output.extent.height,
        },
    ];
    let mut backend = backend;
    let (_submission, mut tickets) = backend
        .execute_with_output_readbacks(&frame, &plan, &requests)
        .unwrap();
    let mut readback = None;
    let mut rendered = None;
    while readback.is_none() || rendered.is_none() {
        for (index, ticket) in tickets.iter_mut().enumerate() {
            if index == 0 && readback.is_none() {
                if let Some(motionforge::wgpu::OutputReadback::Buffer(buffer)) =
                    backend.poll_output_readback(ticket).unwrap()
                {
                    readback = Some(PanoramaReadback::decode_buffer(buffer.as_bytes(), 1).unwrap());
                }
            } else if index == 1
                && rendered.is_none()
                && let Some(motionforge::wgpu::OutputReadback::Texture(pixels)) =
                    backend.poll_output_readback(ticket).unwrap()
            {
                rendered = Some(pixels);
            }
        }
        if readback.is_none() || rendered.is_none() {
            std::thread::yield_now();
        }
    }
    let readback = readback.unwrap();
    assert_eq!(readback.status, PanoramaDiagnostics::Ready);
    assert_eq!(readback.placements, Some(vec![(3, 2)]));
    let expected = cpu_weighted_reference_images(
        &[(3, 2, pixels)],
        output.extent.width,
        output.extent.height,
        16,
    );
    let rendered = rendered.unwrap();
    let max_error = rendered
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| actual.abs_diff(*expected))
        .max()
        .unwrap_or(0);
    assert!(
        max_error <= 1,
        "single-source output differs from its CPU reference by {max_error}"
    );
}

#[test]
fn ambiguous_pair_reports_gpu_edge_diagnostic_and_resolves_transparent_output() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!(
                    "required panorama diagnostics GPU test could not initialize adapter: {error}"
                );
            }
            eprintln!("skipping panorama diagnostics GPU test: {error}");
            return;
        }
    };
    let mut graph = RenderGraph::new();
    let sources = append_sources(&mut graph, 2);
    let blank = vec![0_u8; 64 * 64 * 4];
    for source in sources.iter().copied() {
        graph.add_upload(source, blank.clone()).unwrap();
    }
    let output = graph
        .attach(
            PanoramaNode::new(sources)
                .canvas(PanoramaCanvas::new(Extent::new_2d(73, 71), (-4, -3)).unwrap())
                .feather_width(16),
        )
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor(),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let requests = [
        motionforge::wgpu::OutputReadbackRequest::Buffer {
            buffer: output.layout,
            range: 0..32,
        },
        motionforge::wgpu::OutputReadbackRequest::Texture {
            texture: output.texture,
            width: output.extent.width,
            height: output.extent.height,
        },
    ];
    let mut backend = backend;
    let (_submission, mut tickets) = backend
        .execute_with_output_readbacks(&frame, &plan, &requests)
        .unwrap();
    let mut diagnostic = None;
    let mut pixels = None;
    while diagnostic.is_none() || pixels.is_none() {
        for (index, ticket) in tickets.iter_mut().enumerate() {
            if index == 0 && diagnostic.is_none() {
                if let Some(motionforge::wgpu::OutputReadback::Buffer(buffer)) =
                    backend.poll_output_readback(ticket).unwrap()
                {
                    diagnostic =
                        Some(PanoramaReadback::decode_buffer(buffer.as_bytes(), 2).unwrap());
                }
            } else if index == 1
                && pixels.is_none()
                && let Some(motionforge::wgpu::OutputReadback::Texture(readback)) =
                    backend.poll_output_readback(ticket).unwrap()
            {
                pixels = Some(readback);
            }
        }
        if diagnostic.is_none() || pixels.is_none() {
            std::thread::yield_now();
        }
    }
    assert_eq!(
        diagnostic.unwrap().status,
        PanoramaDiagnostics::AmbiguousRegistration { edge: 0 }
    );
    assert!(
        pixels.unwrap().iter().all(|channel| *channel == 0),
        "a failed registration must resolve the requested canvas as transparent"
    );
}

#[test]
fn registered_source_outside_canvas_reports_gpu_source_index_and_transparent_output() {
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) => {
            if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_some() {
                panic!("required canvas bounds GPU test could not initialize adapter: {error}");
            }
            eprintln!("skipping canvas bounds GPU test: {error}");
            return;
        }
    };
    let mut graph = RenderGraph::new();
    let sources = append_sources(&mut graph, 2);
    graph.add_upload(sources[0], scene_crop(0, 0, 255)).unwrap();
    graph
        .add_upload(sources[1], scene_crop(24, 0, 255))
        .unwrap();
    let output = graph
        .attach(
            PanoramaNode::new(sources)
                .canvas(PanoramaCanvas::new(Extent::new_2d(64, 64), (0, 0)).unwrap())
                .feather_width(16),
        )
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: descriptor(),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let requests = [
        motionforge::wgpu::OutputReadbackRequest::Buffer {
            buffer: output.layout,
            range: 0..32,
        },
        motionforge::wgpu::OutputReadbackRequest::Texture {
            texture: output.texture,
            width: output.extent.width,
            height: output.extent.height,
        },
    ];
    let mut backend = backend;
    let (_submission, mut tickets) = backend
        .execute_with_output_readbacks(&frame, &plan, &requests)
        .unwrap();
    let mut readback = None;
    let mut rendered = None;
    while readback.is_none() || rendered.is_none() {
        for (index, ticket) in tickets.iter_mut().enumerate() {
            if index == 0 && readback.is_none() {
                if let Some(motionforge::wgpu::OutputReadback::Buffer(buffer)) =
                    backend.poll_output_readback(ticket).unwrap()
                {
                    readback = Some(PanoramaReadback::decode_buffer(buffer.as_bytes(), 2).unwrap());
                }
            } else if index == 1
                && rendered.is_none()
                && let Some(motionforge::wgpu::OutputReadback::Texture(pixels)) =
                    backend.poll_output_readback(ticket).unwrap()
            {
                rendered = Some(pixels);
            }
        }
        if readback.is_none() || rendered.is_none() {
            std::thread::yield_now();
        }
    }
    let readback = readback.unwrap();
    assert_eq!(
        readback.status,
        PanoramaDiagnostics::CanvasOutOfBounds { source: 1 }
    );
    assert_eq!(readback.placements, None);
    assert!(
        rendered.unwrap().iter().all(|channel| *channel == 0),
        "a source outside the canvas must make the full output transparent"
    );
}

fn cpu_weighted_reference_images(
    sources: &[(i32, i32, Vec<u8>)],
    width: u32,
    height: u32,
    feather: u32,
) -> Vec<u8> {
    let mut output = vec![0_u8; (width * height * 4) as usize];
    for y in 0..height as i32 {
        for x in 0..width as i32 {
            let mut sums = [0.0_f32; 4];
            let mut total_weight = 0.0_f32;
            for (left, top, pixels) in sources {
                let local_x = x - left;
                let local_y = y - top;
                if !(0..64).contains(&local_x) || !(0..64).contains(&local_y) {
                    continue;
                }
                let edge = (local_x + 1)
                    .min(local_y + 1)
                    .min(64 - local_x)
                    .min(64 - local_y) as f32;
                let weight = (edge / feather as f32).clamp(0.0, 1.0);
                let offset = ((local_y as u32 * 64 + local_x as u32) * 4) as usize;
                for channel in 0..4 {
                    sums[channel] += pixels[offset + channel] as f32 * weight;
                }
                total_weight += weight;
            }
            if total_weight > 0.0 {
                let offset = ((y as u32 * width + x as u32) * 4) as usize;
                for channel in 0..4 {
                    output[offset + channel] = (sums[channel] / total_weight).round() as u8;
                }
            }
        }
    }
    output
}
