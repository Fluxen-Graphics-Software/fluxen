#![cfg(feature = "wgpu")]

use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, ShaderId, TextureDesc, TextureUsage,
    Timestamp,
    gpu::{Backend, SubmissionStatus},
    graph::{ComputePass, RenderGraph},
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
