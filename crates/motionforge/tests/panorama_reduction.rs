#![cfg(feature = "wgpu")]

use motionforge::{
    AlphaMode, BufferDesc, BufferUsage, ColorMetadata, ColorSpace, FrameDesc, ShaderId,
    TextureDesc, TextureUsage, Timestamp,
    gpu::{Backend, SubmissionStatus},
    graph::{Access, BufferBinding, ComputePass, MixedComputePass, RenderGraph},
    wgpu::{OutputReadback, OutputReadbackRequest, WgpuBackend},
};

const COARSE_REDUCE_SHADER: &str = "motionforge.panorama.unordered-coarse-reduce";
const RADIUS: u32 = 2;
const INVALID_SCORE: f32 = -3.402823e38;
const SHADER: &str =
    include_str!("../../algorithms/shaders/panorama_unordered_coarse_reduce_wgsl.wgsl");

#[derive(Clone, Copy, Debug, PartialEq)]
struct Reduction {
    dx: i32,
    dy: i32,
    peak: f32,
    runner_up: f32,
}

#[test]
fn production_coarse_reducer_matches_serial_cpu_reference_bit_for_bit() {
    let cases = [
        (1, 1, vec![0.25]),
        (2, 3, vec![0.0; 6]),
        (7, 5, tied_wrapped_scores(7, 5)),
        (19, 11, deterministic_scores(19, 11)),
    ];
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_none() => {
            eprintln!("SKIP: panorama reduction GPU adapter unavailable: {error}");
            return;
        }
        Err(error) => panic!("MOTIONFORGE_REQUIRE_GPU=1 requires panorama reducer GPU: {error}"),
    };
    for (width, height, scores) in cases {
        let actual = run_production_reducer(&mut backend, width, height, &scores);
        let expected = cpu_reference(width, height, &scores);
        assert_eq!(actual.dx, expected.dx, "dx at {width}x{height}");
        assert_eq!(actual.dy, expected.dy, "dy at {width}x{height}");
        assert_eq!(
            actual.peak.to_bits(),
            expected.peak.to_bits(),
            "peak bits at {width}x{height}"
        );
        assert_eq!(
            actual.runner_up.to_bits(),
            expected.runner_up.to_bits(),
            "runner-up bits at {width}x{height}"
        );
    }
}

fn run_production_reducer(
    backend: &mut WgpuBackend,
    width: u32,
    height: u32,
    scores: &[f32],
) -> Reduction {
    assert_eq!(scores.len(), (width * height) as usize);
    let input_desc = TextureDesc::rgba32_float_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let output_desc =
        TextureDesc::rgba32_float_2d(1, 1, TextureUsage::STORAGE | TextureUsage::COPY_SRC);
    let mut graph = RenderGraph::new();
    let score_surface = graph.import_texture(input_desc).unwrap();
    let output = graph.import_texture(output_desc).unwrap();
    let pixels = scores
        .iter()
        .flat_map(|score| {
            [*score, 0.0, 0.0, 1.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
        })
        .collect::<Vec<_>>();
    graph.add_upload(score_surface, pixels).unwrap();
    let shader = ShaderId::new(COARSE_REDUCE_SHADER);
    graph.register_wgsl(shader.clone(), SHADER).unwrap();
    graph
        .add_compute_pass(ComputePass {
            label: "test production panorama coarse reduction".into(),
            shader,
            reads: vec![score_surface],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: [width, height, RADIUS, 0]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
        })
        .unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        index: 0,
        timestamp: Timestamp(0.0),
        image: input_desc,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Opaque,
        },
    };
    let request = [OutputReadbackRequest::Texture {
        texture: output,
        width: 1,
        height: 1,
    }];
    let (mut submission, mut tickets) = backend
        .execute_with_output_readbacks(&frame, &plan, &request)
        .unwrap();
    let result = loop {
        if let Some(OutputReadback::Texture(bytes)) =
            backend.poll_output_readback(&mut tickets[0]).unwrap()
        {
            assert_eq!(bytes.len(), 16);
            let channel = |index: usize| {
                f32::from_ne_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
            };
            break Reduction {
                dx: channel(0) as i32,
                dy: channel(1) as i32,
                peak: channel(2),
                runner_up: channel(3),
            };
        }
        std::thread::yield_now();
    };
    while backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
        std::thread::yield_now();
    }
    result
}

fn cpu_reference(width: u32, height: u32, scores: &[f32]) -> Reduction {
    let mut peak_index = 0_usize;
    for index in 1..scores.len() {
        if scores[index] > scores[peak_index] {
            peak_index = index;
        }
    }
    let peak_x = peak_index as u32 % width;
    let peak_y = peak_index as u32 / width;
    let mut runner_up = INVALID_SCORE;
    for (index, score) in scores.iter().enumerate() {
        let x = index as u32 % width;
        let y = index as u32 / width;
        let dx = x.abs_diff(peak_x).min(width - x.abs_diff(peak_x));
        let dy = y.abs_diff(peak_y).min(height - y.abs_diff(peak_y));
        if dx.max(dy) > RADIUS {
            runner_up = runner_up.max(*score);
        }
    }
    Reduction {
        dx: wrapped_shift(peak_x, width),
        dy: wrapped_shift(peak_y, height),
        peak: scores[peak_index],
        runner_up,
    }
}

fn wrapped_shift(position: u32, extent: u32) -> i32 {
    if position <= extent / 2 {
        position as i32
    } else {
        position as i32 - extent as i32
    }
}

fn tied_wrapped_scores(width: u32, height: u32) -> Vec<f32> {
    let mut scores = vec![-0.75; (width * height) as usize];
    scores[0] = 0.875;
    scores[(height as usize - 1) * width as usize] = 0.875;
    scores[width as usize - 1] = 0.875;
    scores[(height as usize / 2) * width as usize + width as usize / 2] = 0.5;
    scores
}

fn deterministic_scores(width: u32, height: u32) -> Vec<f32> {
    (0..width * height)
        .map(|index| {
            let mut value = index.wrapping_mul(0x9e37_79b9) ^ 0xa511_e9b3;
            value ^= value >> 16;
            value = value.wrapping_mul(0x7feb_352d);
            value ^= value >> 15;
            ((value % 2001) as i32 - 1000) as f32 / 997.0
        })
        .collect()
}

#[test]
fn batched_coarse_registration_matches_unbatched_raw_controls() {
    let source = |name: &str| {
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../algorithms/shaders");
        std::fs::read_to_string(folder.join(name))
            .unwrap_or_else(|error| panic!("production batched shader {name}: {error}"))
    };
    let luma_source = source("panorama_batched_luma_wgsl.wgsl");
    let score_source = source("panorama_batched_coarse_ncc_wgsl.wgsl");
    let reduce_source = source("panorama_batched_coarse_reduce_wgsl.wgsl");
    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error) if std::env::var_os("MOTIONFORGE_REQUIRE_GPU").is_none() => {
            eprintln!("SKIP: panorama batch GPU adapter unavailable: {error}");
            return;
        }
        Err(error) => panic!("MOTIONFORGE_REQUIRE_GPU=1 requires panorama batch GPU: {error}"),
    };
    const WIDTH: u32 = 7;
    const HEIGHT: u32 = 5;
    const PAIRS: [[u32; 2]; 3] = [[0, 1], [0, 2], [1, 2]];
    let score_width = 2 * WIDTH;
    let score_height = 2 * HEIGHT;
    let pair_count = PAIRS.len() as u32;
    let words = |params: &[u32]| params.iter().copied().flat_map(u32::to_le_bytes).collect();
    let mut graph = RenderGraph::new();
    let luma_shader = ShaderId::new("motionforge.panorama.batched-luma");
    let score_shader = ShaderId::new("motionforge.panorama.batched-coarse-ncc");
    let reduce_shader = ShaderId::new("motionforge.panorama.batched-coarse-reduce");
    let legacy_score_shader = ShaderId::new("motionforge.panorama.unordered-coarse-ncc");
    let legacy_reduce_shader = ShaderId::new(COARSE_REDUCE_SHADER);
    for (shader, wgsl) in [
        (&luma_shader, luma_source.as_str()),
        (&score_shader, score_source.as_str()),
        (&reduce_shader, reduce_source.as_str()),
        (
            &legacy_score_shader,
            include_str!("../../algorithms/shaders/panorama_unordered_coarse_ncc_wgsl.wgsl"),
        ),
        (&legacy_reduce_shader, SHADER),
    ] {
        graph.register_wgsl(shader.clone(), wgsl).unwrap();
    }
    let thumbnail_desc = TextureDesc::rgba8_2d(
        WIDTH,
        HEIGHT,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let luma = graph
        .create_buffer(BufferDesc::storage(u64::from(WIDTH * HEIGHT * 3 * 4)))
        .unwrap();
    let thumbnails: Vec<_> = [(0_u32, 0_u32), (2, 1), (1, 3)]
        .into_iter()
        .enumerate()
        .map(|(index, (shift_x, shift_y))| {
            let thumbnail = graph.import_texture(thumbnail_desc).unwrap();
            let pixels = (0..HEIGHT)
                .flat_map(|y| {
                    (0..WIDTH).flat_map(move |x| {
                        let x = x + shift_x;
                        let y = y + shift_y;
                        [
                            (x * x * 39 + y * 53 + x * y * 17) as u8,
                            (x * 23 + y * y * 61 + x * y * 29) as u8,
                            (x * 67 + y * 43 + x * x * y * 11) as u8,
                            255,
                        ]
                    })
                })
                .collect();
            graph.add_upload(thumbnail, pixels).unwrap();
            graph
                .add_mixed_compute_pass(MixedComputePass {
                    label: format!("extract luma for production panorama thumbnail {index}"),
                    shader: luma_shader.clone(),
                    reads: vec![thumbnail],
                    writes: vec![],
                    buffer_bindings: vec![BufferBinding::storage(1, luma, Access::ReadWrite)],
                    buffer_reads: vec![luma],
                    buffer_writes: vec![luma],
                    workgroups: [WIDTH.div_ceil(8), HEIGHT.div_ceil(8), 1],
                    parameters: words(&[WIDTH, HEIGHT, index as u32, 0]),
                })
                .unwrap();
            thumbnail
        })
        .collect();
    let pair_table = graph
        .create_buffer(BufferDesc::new(
            u64::from(pair_count) * 8,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
        ))
        .unwrap();
    graph
        .add_buffer_upload(
            pair_table,
            PAIRS
                .into_iter()
                .flatten()
                .flat_map(u32::to_le_bytes)
                .collect(),
        )
        .unwrap();
    let scores = graph
        .create_buffer(BufferDesc::storage(u64::from(
            score_width * score_height * pair_count * 4,
        )))
        .unwrap();
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "run production batched Panorama NCC".into(),
            shader: score_shader,
            reads: vec![],
            writes: vec![],
            buffer_bindings: vec![
                BufferBinding::storage(0, luma, Access::Read),
                BufferBinding::storage(1, pair_table, Access::Read),
                BufferBinding::storage(2, scores, Access::Write),
            ],
            buffer_reads: vec![luma, pair_table],
            buffer_writes: vec![scores],
            workgroups: [
                score_width.div_ceil(8),
                score_height.div_ceil(8),
                pair_count,
            ],
            parameters: words(&[WIDTH, HEIGHT, score_width, score_height, pair_count, 0]),
        })
        .unwrap();
    let atlas = graph
        .import_texture(TextureDesc::rgba32_float_2d(
            pair_count,
            1,
            TextureUsage::STORAGE | TextureUsage::COPY_SRC,
        ))
        .unwrap();
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "run production batched Panorama reduction".into(),
            shader: reduce_shader,
            reads: vec![],
            writes: vec![atlas],
            buffer_bindings: vec![BufferBinding::storage(1, scores, Access::Read)],
            buffer_reads: vec![scores],
            buffer_writes: vec![],
            workgroups: [pair_count, 1, 1],
            parameters: words(&[score_width, score_height, RADIUS, pair_count]),
        })
        .unwrap();
    let mut requests = vec![OutputReadbackRequest::Texture {
        texture: atlas,
        width: pair_count,
        height: 1,
    }];
    for [left, right] in PAIRS {
        let score_surface = graph
            .create_texture(TextureDesc::rgba32_float_2d(
                score_width,
                score_height,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .unwrap();
        let control = graph
            .import_texture(TextureDesc::rgba32_float_2d(
                1,
                1,
                TextureUsage::STORAGE | TextureUsage::COPY_SRC,
            ))
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "run legacy per-pair Panorama NCC".into(),
                shader: legacy_score_shader.clone(),
                reads: vec![thumbnails[left as usize], thumbnails[right as usize]],
                writes: vec![score_surface],
                workgroups: [score_width.div_ceil(8), score_height.div_ceil(8), 1],
                parameters: words(&[WIDTH, HEIGHT, score_width, score_height]),
            })
            .unwrap();
        graph
            .add_compute_pass(ComputePass {
                label: "run legacy per-pair Panorama reduction".into(),
                shader: legacy_reduce_shader.clone(),
                reads: vec![score_surface],
                writes: vec![control],
                workgroups: [1, 1, 1],
                parameters: words(&[score_width, score_height, RADIUS, 0]),
            })
            .unwrap();
        requests.push(OutputReadbackRequest::Texture {
            texture: control,
            width: 1,
            height: 1,
        });
    }
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        index: 0,
        timestamp: Timestamp(0.0),
        image: thumbnail_desc,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Opaque,
        },
    };
    let (mut submission, mut tickets) = backend
        .execute_with_output_readbacks(&frame, &plan, &requests)
        .unwrap();
    let results: Vec<_> = tickets
        .iter_mut()
        .map(|ticket| {
            loop {
                if let Some(OutputReadback::Texture(bytes)) =
                    backend.poll_output_readback(ticket).unwrap()
                {
                    break bytes;
                }
                std::thread::yield_now();
            }
        })
        .collect();
    while backend.poll_submission(&mut submission).unwrap() == SubmissionStatus::Pending {
        std::thread::yield_now();
    }
    assert_eq!(results[0].len(), PAIRS.len() * 16);
    assert_ne!(
        results[1], results[2],
        "fixture distinguishes atlas pair order"
    );
    for (index, pair) in PAIRS.iter().enumerate() {
        assert_eq!(
            &results[0][index * 16..(index + 1) * 16],
            results[index + 1],
            "raw control words for pair {pair:?}"
        );
    }
}
