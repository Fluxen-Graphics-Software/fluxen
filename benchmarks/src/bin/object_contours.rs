use std::time::Instant;

use motionforge::algorithms::add_object_contour_edges_to_graph;
use motionforge::graph::RenderGraph;
use motionforge::prelude::{TextureDesc, TextureUsage};
use motionforge::{
    AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dimensions = if std::env::var_os("MOTIONFORGE_CONTOUR_BENCH_FULL_HD").is_some() {
        vec![(WIDTH, HEIGHT), (1920, 1080)]
    } else {
        vec![(WIDTH, HEIGHT)]
    };

    for (width, height) in dimensions {
        for (name, mask) in cases(width, height) {
            benchmark_case(&name, width, height, &mask)?;
        }
    }
    Ok(())
}

fn cases(width: u32, height: u32) -> Vec<(String, Vec<bool>)> {
    let count = (width * height) as usize;
    let mut cases = Vec::new();

    let mut rectangle = vec![false; count];
    for y in height / 4..height * 3 / 4 {
        for x in width / 4..width * 3 / 4 {
            rectangle[(y * width + x) as usize] = true;
        }
    }
    cases.push(("solid_rectangle".into(), rectangle));

    let mut ring = vec![false; count];
    for y in height / 4..height * 3 / 4 {
        for x in width / 4..width * 3 / 4 {
            if x < width / 4 + 8
                || x >= width * 3 / 4 - 8
                || y < height / 4 + 8
                || y >= height * 3 / 4 - 8
            {
                ring[(y * width + x) as usize] = true;
            }
        }
    }
    cases.push(("rectangle_with_hole".into(), ring));

    let checkerboard = (0..count)
        .map(|index| ((index as u32 % width) + (index as u32 / width)).is_multiple_of(2))
        .collect();
    cases.push(("checkerboard".into(), checkerboard));

    let mut islands = vec![false; count];
    for y in (8..height).step_by(24) {
        for x in (8..width).step_by(24) {
            for dy in 0..8.min(height - y) {
                for dx in 0..8.min(width - x) {
                    islands[((y + dy) * width + x + dx) as usize] = true;
                }
            }
        }
    }
    cases.push(("many_islands".into(), islands));

    let mut snake = vec![false; count];
    let mut y = 4_u32;
    let mut right = true;
    while y + 2 < height {
        let (start, end) = if right {
            (4, width - 4)
        } else {
            (width - 4, 4)
        };
        for x in start.min(end)..=start.max(end) {
            snake[(y * width + x) as usize] = true;
        }
        if y + 2 < height {
            let x = if right { width - 4 } else { 4 };
            snake[(y * width + x) as usize] = true;
            snake[((y + 1) * width + x) as usize] = true;
            snake[((y + 2) * width + x) as usize] = true;
        }
        y += 3;
        right = !right;
    }
    cases.push(("thin_snake".into(), snake));

    let sparse = (0..count)
        .map(|index| {
            let x = index as u32 % width;
            let y = index as u32 / width;
            let dx = x as i64 - (width / 2) as i64;
            let dy = y as i64 - (height / 2) as i64;
            dx * dx + dy * dy <= 80_i64 * 80
        })
        .collect();
    cases.push(("single_disk".into(), sparse));
    cases
}

fn benchmark_case(
    name: &str,
    width: u32,
    height: u32,
    mask: &[bool],
) -> Result<(), Box<dyn std::error::Error>> {
    let pixels = mask
        .iter()
        .flat_map(|&foreground| {
            let value = if foreground { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor)?;
    graph.add_upload(input, pixels.clone())?;
    let output = add_object_contour_edges_to_graph(&mut graph, input)?;
    let edge_count = u64::from(width) * u64::from(height) * 4;
    let jump_rounds = (u32::BITS - (edge_count as u32 - 1).leading_zeros()).max(1);
    let declared_passes = 8 + usize::try_from(jump_rounds).unwrap_or(usize::MAX) * 2;
    let fixed_readback_bytes = output.byte_len;
    let estimated_storage_bytes = edge_count * 36;
    let graph_build_start = Instant::now();
    let mut session = GraphSession::new_buffer_output(
        graph,
        input,
        output.buffer,
        BufferRange::new(0, output.byte_len),
        1,
    )?;
    let graph_build = graph_build_start.elapsed();

    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let cold_start = Instant::now();
    session.submit_buffer(frame, pixels.clone())?;
    let cold_words = readback_words(&mut session)?;
    let cold_time = cold_start.elapsed();
    output.decode(&cold_words, None)?;

    let mut warm_times = Vec::with_capacity(5);
    let mut rings = Vec::new();
    for _ in 0..5 {
        let gpu_start = Instant::now();
        session.submit_buffer(frame, pixels.clone())?;
        let words = readback_words(&mut session)?;
        warm_times.push(gpu_start.elapsed());
        rings = output.decode(&words, None)?;
    }
    warm_times.sort_unstable();
    let gpu_readback_time = warm_times[warm_times.len() / 2];
    let returned_vertices = rings.iter().map(|ring| ring.vertices.len()).sum::<usize>();
    println!(
        "contour_baseline case={name} width={width} height={height} graph_build_us={} gpu_cold_us={} gpu_steady_median_us={} graph_passes={declared_passes} returned_vertices={returned_vertices} rings={} readback_bytes={fixed_readback_bytes} estimated_storage_bytes={estimated_storage_bytes}",
        graph_build.as_micros(),
        cold_time.as_micros(),
        gpu_readback_time.as_micros(),
        rings.len(),
    );
    Ok(())
}

fn readback_words(session: &mut GraphSession) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    loop {
        if let Some((_, readback)) = session.poll_buffer_completed()? {
            return Ok(readback.into_u32s()?);
        }
        std::thread::yield_now();
    }
}
