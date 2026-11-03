use std::{error::Error, num::NonZeroU32, time::Instant};

use motionforge::{
    AlphaMode, BufferDesc, BufferOutputStreamEvent, BufferRange, BufferUsage, ColorMetadata,
    ColorSpace, FrameDesc, GraphSession, RenderGraph, Timestamp,
    algorithms::{
        add_object_watershed_to_graph_until_converged,
        add_object_watershed_worklist_to_graph_until_converged_with_submission_group,
    },
    prelude::{TextureDesc, TextureUsage},
};

const DEFAULT_WIDTH: u32 = 128;
const DEFAULT_HEIGHT: u32 = 64;
const WARMUPS: usize = 1;
const SAMPLES: usize = 3;
const DEFAULT_WORKLIST_GROUP: u32 = 4;
const MAX_WORKLIST_GROUP: u32 = 64;

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err("set MOTIONFORGE_REQUIRE_GPU=1 to run this GPU benchmark".into());
    }
    let width = env_u32("MOTIONFORGE_WORKLIST_BENCH_WIDTH", DEFAULT_WIDTH)?;
    let height = env_u32("MOTIONFORGE_WORKLIST_BENCH_HEIGHT", DEFAULT_HEIGHT)?;
    let warmups = env_usize("MOTIONFORGE_WORKLIST_BENCH_WARMUPS", WARMUPS)?;
    let samples = env_usize("MOTIONFORGE_WORKLIST_BENCH_SAMPLES", SAMPLES)?;
    let worklist_group = parse_worklist_group(
        &std::env::var("MOTIONFORGE_WORKLIST_BENCH_GROUP").unwrap_or_else(|error| match error {
            std::env::VarError::NotPresent => DEFAULT_WORKLIST_GROUP.to_string(),
            std::env::VarError::NotUnicode(value) => value.to_string_lossy().into_owned(),
        }),
    )?;
    let fixture = match std::env::var("MOTIONFORGE_WORKLIST_BENCH_FIXTURE") {
        Ok(value) if value == "sparse" => Fixture::Sparse,
        Ok(value) if value == "long-path" => Fixture::LongPath,
        Ok(value) if value == "block-checkerboard" => Fixture::BlockCheckerboard,
        Ok(value) => return Err(format!("unsupported worklist fixture: {value}").into()),
        Err(std::env::VarError::NotPresent) => Fixture::Sparse,
        Err(error) => return Err(error.into()),
    };
    if width == 0 || height == 0 || samples == 0 {
        return Err("width, height, and sample count must be positive".into());
    }
    let pixel_count = width
        .checked_mul(height)
        .ok_or("image extent overflows u32 pixel count")?;
    if pixel_count == u32::MAX {
        return Err("worklist benchmark extent exceeds candidate index capacity".into());
    }
    if fixture == Fixture::Sparse && (width < 24 || height < 16) {
        return Err("sparse fixture requires at least 24x16 pixels".into());
    }
    if fixture == Fixture::LongPath && (width < 2 || height < 2) {
        return Err("long-path fixture requires at least 2x2 pixels".into());
    }

    let pixels = make_fixture(width, height, fixture);
    let labels_bytes = u64::from(pixel_count + 1) * 4;
    let (markers, components) = make_labels(width, height, fixture, &pixels);
    let expected_worklist_generations =
        expected_worklist_generations(width, height, &pixels, &markers)
            .ok_or("fixture must be fully reachable from its marker seeds")?;
    let descriptor = FrameDesc {
        image: TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut sessions = [
        build_session(
            descriptor.image,
            &pixels,
            &markers,
            &components,
            labels_bytes,
            Solver::Jacobi,
            worklist_group,
        )?,
        build_session(
            descriptor.image,
            &pixels,
            &markers,
            &components,
            labels_bytes,
            Solver::Worklist,
            worklist_group,
        )?,
    ];
    println!(
        "direct-label watershed isolated A/B fixture={} extent={}x{} warmups={} pairs={} worklist_group={} expected_worklist_generations={} timing=GraphSession-submit-continuations-full-label-readback exactness=full-buffer-equality-and-zero-status-outside-timing payload_scope=Jacobi-two-generations-8P;worklist-current-labels-plus-two-queues-and-proposals-16P;excludes-input-markers-components-output-control-allocator-and-driver production_route_unchanged=true",
        fixture.name(),
        width,
        height,
        warmups,
        samples,
        worklist_group,
        expected_worklist_generations
    );

    let mut times_ms = [Vec::with_capacity(samples), Vec::with_capacity(samples)];
    let mut continuations = [0_u64; 2];
    let mut repeat_body_chunks = [0_u64; 2];
    let mut canonical: Option<Vec<u32>> = None;
    for iteration in 0..warmups + samples {
        let order = pair_order(iteration);
        let mut pair: [Option<RunResult>; 2] = [None, None];
        for route in order {
            let result = run_sample(&mut sessions[route], descriptor, &pixels)?;
            if result.labels.len() != pixel_count as usize + 1 {
                return Err(format!(
                    "{} output length {} differs from expected {}",
                    Solver::from_index(route).name(),
                    result.labels.len(),
                    pixel_count as usize + 1
                )
                .into());
            }
            continuations[route] = result.continuations;
            let group = if route == 0 {
                ObjectMarkerJacobiGroup::CHUNKS_PER_SUBMISSION
            } else {
                worklist_group.get()
            };
            repeat_body_chunks[route] = result.continuations * u64::from(group);
            pair[route] = Some(result);
        }
        let jacobi = pair[0].take().ok_or("missing Jacobi result")?;
        let worklist = pair[1].take().ok_or("missing worklist result")?;
        if jacobi.labels != worklist.labels {
            let mismatch = jacobi
                .labels
                .iter()
                .zip(&worklist.labels)
                .position(|(left, right)| left != right)
                .unwrap_or(jacobi.labels.len().min(worklist.labels.len()));
            return Err(format!(
                "Jacobi/worklist full label outputs differ at word {mismatch} on iteration {iteration} (warmup={}, order={order:?}, jacobi={:?}, worklist={:?}, statuses=[{:?}, {:?}], continuations=[{}, {}])",
                iteration < warmups,
                jacobi.labels.get(mismatch),
                worklist.labels.get(mismatch),
                jacobi.labels.get(pixel_count as usize),
                worklist.labels.get(pixel_count as usize),
                jacobi.continuations,
                worklist.continuations,
            )
            .into());
        }
        if jacobi.labels[pixel_count as usize] != 0 {
            return Err(format!(
                "Jacobi solver did not converge (status {})",
                jacobi.labels[pixel_count as usize]
            )
            .into());
        }
        if worklist.labels[pixel_count as usize] != 0 {
            return Err(format!(
                "worklist solver did not converge (status {})",
                worklist.labels[pixel_count as usize]
            )
            .into());
        }
        if let Some(previous) = &canonical {
            if previous != &jacobi.labels {
                return Err("direct-label output changed between benchmark pairs".into());
            }
        } else {
            canonical = Some(jacobi.labels.clone());
        }
        if iteration >= warmups {
            times_ms[0].push(jacobi.elapsed_ms);
            times_ms[1].push(worklist.elapsed_ms);
        }
    }

    for route in 0..2 {
        let sorted = sorted(times_ms[route].clone());
        let route_name = Solver::from_index(route).name();
        let idle_worklist_chunks = if route == 1 {
            Some(repeat_body_chunks[route].saturating_sub(expected_worklist_generations))
        } else {
            None
        };
        println!(
            "route={} p50_ms={:.3} p95_ms={:.3} samples_ms={:?} continuation_submissions={} repeat_group={} repeat_body_chunks_executed={} worklist_idle_chunks_after_expected_quiescence={:?} estimated_pixel_proportional_payload_bytes={}",
            route_name,
            percentile(&sorted, 0.50),
            percentile(&sorted, 0.95),
            times_ms[route],
            continuations[route],
            if route == 0 {
                ObjectMarkerJacobiGroup::CHUNKS_PER_SUBMISSION
            } else {
                worklist_group.get()
            },
            repeat_body_chunks[route],
            idle_worklist_chunks,
            estimated_pixel_proportional_payload_bytes(pixel_count, Solver::from_index(route)),
        );
    }
    let ratios = times_ms[0]
        .iter()
        .zip(&times_ms[1])
        .map(|(jacobi, worklist)| worklist / jacobi)
        .collect::<Vec<_>>();
    let ratios_sorted = sorted(ratios.clone());
    println!(
        "parity=exact_full_labels_and_status samples={} paired_worklist_over_jacobi_p50={:.3} paired_worklist_over_jacobi_p95={:.3} paired_ratios={:?} cpu_oracle=not_run",
        samples,
        percentile(&ratios_sorted, 0.50),
        percentile(&ratios_sorted, 0.95),
        ratios
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fixture {
    Sparse,
    LongPath,
    BlockCheckerboard,
}

impl Fixture {
    const fn name(self) -> &'static str {
        match self {
            Self::Sparse => "sparse-two-disks",
            Self::LongPath => "serpentine-long-path",
            Self::BlockCheckerboard => "block-checkerboard-8x8",
        }
    }
}

#[derive(Clone, Copy)]
enum Solver {
    Jacobi,
    Worklist,
}

struct ObjectMarkerJacobiGroup;

impl ObjectMarkerJacobiGroup {
    const CHUNKS_PER_SUBMISSION: u32 = 4;
}

impl Solver {
    const fn from_index(index: usize) -> Self {
        if index == 0 {
            Self::Jacobi
        } else {
            Self::Worklist
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Jacobi => "jacobi",
            Self::Worklist => "active_pixel_worklist",
        }
    }
}

struct BenchmarkSession {
    session: GraphSession,
}

struct RunResult {
    labels: Vec<u32>,
    elapsed_ms: f64,
    continuations: u64,
}

fn build_session(
    image: TextureDesc,
    pixels: &[u8],
    markers: &[u32],
    components: &[u32],
    output_bytes: u64,
    solver: Solver,
    worklist_group: NonZeroU32,
) -> Result<BenchmarkSession, Box<dyn Error>> {
    let mut graph = RenderGraph::new();
    let foreground = graph.import_texture(image)?;
    graph.add_upload(foreground, pixels.to_vec())?;
    let source_desc = BufferDesc::new(output_bytes, BufferUsage::STORAGE | BufferUsage::COPY_DST);
    let markers_buffer = graph.create_buffer(source_desc)?;
    let components_buffer = graph.create_buffer(source_desc)?;
    graph.add_buffer_upload(markers_buffer, encode_words(markers))?;
    graph.add_buffer_upload(components_buffer, encode_words(components))?;
    let output = match solver {
        Solver::Jacobi => add_object_watershed_to_graph_until_converged(
            &mut graph,
            foreground,
            markers_buffer,
            components_buffer,
            64,
        )?,
        Solver::Worklist => {
            add_object_watershed_worklist_to_graph_until_converged_with_submission_group(
                &mut graph,
                foreground,
                markers_buffer,
                components_buffer,
                worklist_group,
            )?
        }
    };
    let session = GraphSession::new_buffer_output_stream(
        graph,
        foreground,
        output,
        BufferRange::new(0, output_bytes),
        output_bytes,
        1,
    )?;
    Ok(BenchmarkSession { session })
}

fn run_sample(
    benchmark: &mut BenchmarkSession,
    descriptor: FrameDesc,
    pixels: &[u8],
) -> Result<RunResult, Box<dyn Error>> {
    let start = Instant::now();
    benchmark
        .session
        .submit_buffer(descriptor, pixels.to_vec())?;
    let mut words = Vec::new();
    let continuations = loop {
        match benchmark.session.poll_buffer_page()? {
            Some(BufferOutputStreamEvent::Page(page)) => {
                let (page_words, remainder) = page.bytes.as_chunks::<4>();
                if !remainder.is_empty() {
                    return Err("label output readback is not word aligned".into());
                }
                words.extend(page_words.iter().map(|word| u32::from_ne_bytes(*word)));
            }
            Some(BufferOutputStreamEvent::Complete {
                continuation_submissions,
                ..
            }) => break continuation_submissions,
            Some(BufferOutputStreamEvent::Cancelled { .. }) => {
                return Err("uncancelled benchmark frame reported cancellation".into());
            }
            None => std::thread::yield_now(),
        }
    };
    Ok(RunResult {
        labels: words,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        continuations,
    })
}

fn make_fixture(width: u32, height: u32, fixture: Fixture) -> Vec<u8> {
    let mut rgba = [0_u8, 0, 0, 255].repeat((width * height) as usize);
    let mut set = |x: u32, y: u32| {
        let offset = ((y * width + x) * 4) as usize;
        rgba[offset..offset + 4].copy_from_slice(&[255, 255, 255, 255]);
    };
    match fixture {
        Fixture::Sparse => {
            let radius = height.min(width / 4) / 5;
            for center_x in [width / 3, width * 2 / 3] {
                let center_y = height / 2;
                for y in center_y - radius..=center_y + radius {
                    for x in center_x - radius..=center_x + radius {
                        let dx = i64::from(x) - i64::from(center_x);
                        let dy = i64::from(y) - i64::from(center_y);
                        if dx * dx + dy * dy <= i64::from(radius * radius) {
                            set(x, y);
                        }
                    }
                }
            }
        }
        Fixture::LongPath => {
            for y in (0..height).step_by(2) {
                for x in 0..width {
                    set(x, y);
                }
                if y + 1 < height {
                    let connector_x = if (y / 2).is_multiple_of(2) {
                        width - 1
                    } else {
                        0
                    };
                    set(connector_x, y + 1);
                }
            }
        }
        Fixture::BlockCheckerboard => {
            for block_y in (0..height).step_by(8) {
                for block_x in (0..width).step_by(8) {
                    if !((block_x / 8 + block_y / 8).is_multiple_of(2)) {
                        continue;
                    }
                    for y in block_y..(block_y + 8).min(height) {
                        for x in block_x..(block_x + 8).min(width) {
                            set(x, y);
                        }
                    }
                }
            }
        }
    }
    rgba
}

fn make_labels(width: u32, height: u32, fixture: Fixture, pixels: &[u8]) -> (Vec<u32>, Vec<u32>) {
    let pixel_count = (width * height) as usize;
    let mut markers = vec![0_u32; pixel_count + 1];
    let mut components = vec![0_u32; pixel_count + 1];
    match fixture {
        Fixture::Sparse => {
            for (label, center_x) in [width / 3, width * 2 / 3].into_iter().enumerate() {
                let center = ((height / 2) * width + center_x) as usize;
                markers[center] = label as u32 + 1;
            }
            for index in 0..pixel_count {
                if pixels[index * 4] != 0 {
                    let x = index as u32 % width;
                    components[index] = if x < width / 2 { 1 } else { 2 };
                }
            }
        }
        Fixture::LongPath => {
            markers[0] = 1;
            for index in 0..pixel_count {
                if pixels[index * 4] != 0 {
                    components[index] = 1;
                }
            }
        }
        Fixture::BlockCheckerboard => {
            let mut component = 2_u32;
            for block_y in (0..height).step_by(8) {
                for block_x in (0..width).step_by(8) {
                    if !((block_x / 8 + block_y / 8).is_multiple_of(2)) {
                        continue;
                    }
                    let end_x = (block_x + 8).min(width);
                    let end_y = (block_y + 8).min(height);
                    for y in block_y..end_y {
                        for x in block_x..end_x {
                            components[(y * width + x) as usize] = component;
                        }
                    }
                    let seed_x = block_x + (end_x - block_x) / 2;
                    let seed_y = block_y + (end_y - block_y) / 2;
                    markers[(seed_y * width + seed_x) as usize] = component - 1;
                    component += 1;
                }
            }
        }
    }
    (markers, components)
}

fn encode_words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_ne_bytes()).collect()
}

fn expected_worklist_generations(
    width: u32,
    height: u32,
    pixels: &[u8],
    markers: &[u32],
) -> Option<u64> {
    let pixel_count = width.checked_mul(height)? as usize;
    let mut distances = vec![u32::MAX; pixel_count];
    let mut pending = std::collections::VecDeque::new();
    for index in 0..pixel_count {
        if markers[index] != 0 && pixels[index * 4] != 0 {
            distances[index] = 0;
            pending.push_back(index);
        }
    }
    while let Some(index) = pending.pop_front() {
        let x = index % width as usize;
        let y = index / width as usize;
        let next_distance = distances[index].checked_add(1)?;
        let neighbors = [
            x.checked_sub(1).map(|next_x| y * width as usize + next_x),
            (x + 1 < width as usize).then_some(y * width as usize + x + 1),
            y.checked_sub(1).map(|next_y| next_y * width as usize + x),
            (y + 1 < height as usize).then_some((y + 1) * width as usize + x),
        ];
        for neighbor in neighbors.into_iter().flatten() {
            if pixels[neighbor * 4] != 0 && distances[neighbor] == u32::MAX {
                distances[neighbor] = next_distance;
                pending.push_back(neighbor);
            }
        }
    }
    (0..pixel_count)
        .filter(|index| pixels[index * 4] != 0)
        .map(|index| distances[index])
        .filter(|distance| *distance != u32::MAX)
        .max()
        .and_then(|distance| u64::from(distance).checked_add(1))
}

fn estimated_pixel_proportional_payload_bytes(pixel_count: u32, solver: Solver) -> u64 {
    let pixels = u64::from(pixel_count);
    match solver {
        Solver::Jacobi => 8 * pixels,
        Solver::Worklist => 16 * pixels,
    }
}

fn pair_order(iteration: usize) -> [usize; 2] {
    if iteration.is_multiple_of(2) {
        [0, 1]
    } else {
        [1, 0]
    }
}

fn sorted(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(f64::total_cmp);
    values
}

fn percentile(sorted: &[f64], percentile: f64) -> f64 {
    let index = (sorted.len() as f64 * percentile).ceil().max(1.0) as usize - 1;
    sorted[index.min(sorted.len() - 1)]
}

fn env_u32(name: &str, default: u32) -> Result<u32, Box<dyn Error>> {
    match std::env::var(name) {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

fn env_usize(name: &str, default: usize) -> Result<usize, Box<dyn Error>> {
    match std::env::var(name) {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

fn parse_worklist_group(value: &str) -> Result<NonZeroU32, Box<dyn Error>> {
    let group = value.parse::<u32>()?;
    let group = NonZeroU32::new(group).ok_or("worklist group must be positive")?;
    if group.get() > MAX_WORKLIST_GROUP {
        return Err(format!("worklist group must be at most {MAX_WORKLIST_GROUP}").into());
    }
    Ok(group)
}

#[cfg(test)]
mod tests {
    use super::{
        Fixture, expected_worklist_generations, make_fixture, make_labels, pair_order,
        parse_worklist_group,
    };

    #[test]
    fn paired_order_alternates_route_first() {
        assert_eq!(pair_order(0), [0, 1]);
        assert_eq!(pair_order(1), [1, 0]);
        assert_eq!(pair_order(2), [0, 1]);
        assert_eq!(pair_order(3), [1, 0]);
    }

    #[test]
    fn worklist_group_parser_accepts_tuning_values_and_rejects_unbounded_values() {
        assert_eq!(parse_worklist_group("4").unwrap().get(), 4);
        assert_eq!(parse_worklist_group("16").unwrap().get(), 16);
        assert_eq!(parse_worklist_group("64").unwrap().get(), 64);
        assert!(parse_worklist_group("0").is_err());
        assert!(parse_worklist_group("65").is_err());
        assert!(parse_worklist_group("not-a-number").is_err());
    }

    #[test]
    fn worklist_generation_bounds_cover_sparse_and_serpentine_fixture_distances() {
        for (fixture, expected) in [(Fixture::Sparse, 9), (Fixture::LongPath, 4128)] {
            let (width, height) = (128, 64);
            let pixels = make_fixture(width, height, fixture);
            let (markers, _) = make_labels(width, height, fixture, &pixels);
            assert_eq!(
                expected_worklist_generations(width, height, &pixels, &markers),
                Some(expected),
                "{} fixture generation bound",
                fixture.name()
            );
        }
    }

    #[test]
    fn block_checkerboard_fixture_has_one_seed_per_island_and_bounded_distance() {
        let (width, height) = (32, 32);
        let pixels = make_fixture(width, height, Fixture::BlockCheckerboard);
        let (markers, components) = make_labels(width, height, Fixture::BlockCheckerboard, &pixels);
        assert_eq!(
            pixels.chunks_exact(4).filter(|pixel| pixel[0] != 0).count(),
            512
        );
        assert_eq!(markers.iter().filter(|label| **label != 0).count(), 8);
        assert_eq!(components.iter().filter(|label| **label != 0).count(), 512);
        assert_eq!(
            expected_worklist_generations(width, height, &pixels, &markers),
            Some(9)
        );
    }

    #[test]
    fn long_path_fixture_has_one_seed_and_one_connected_foreground() {
        let (width, height) = (17, 9);
        let pixels = make_fixture(width, height, Fixture::LongPath);
        let (markers, components) = make_labels(width, height, Fixture::LongPath, &pixels);
        let foreground = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| pixel[0] != 0)
            .collect::<Vec<_>>();
        assert_eq!(markers.iter().filter(|label| **label != 0).count(), 1);
        assert_eq!(
            components.iter().filter(|label| **label != 0).count(),
            foreground.iter().filter(|pixel| **pixel).count()
        );
        assert!(foreground[0]);
        let mut reached = vec![false; foreground.len()];
        let mut pending = std::collections::VecDeque::from([0_usize]);
        reached[0] = true;
        while let Some(index) = pending.pop_front() {
            let x = index % width as usize;
            let y = index / width as usize;
            let neighbors = [
                x.checked_sub(1).map(|next_x| y * width as usize + next_x),
                (x + 1 < width as usize).then_some(y * width as usize + x + 1),
                y.checked_sub(1).map(|next_y| next_y * width as usize + x),
                (y + 1 < height as usize).then_some((y + 1) * width as usize + x),
            ];
            for neighbor in neighbors.into_iter().flatten() {
                if foreground[neighbor] && !reached[neighbor] {
                    reached[neighbor] = true;
                    pending.push_back(neighbor);
                }
            }
        }
        assert_eq!(
            reached.iter().filter(|pixel| **pixel).count(),
            foreground.iter().filter(|pixel| **pixel).count()
        );
        assert_component_labels_match_cpu_bfs(width, height, &foreground, &markers, &components, 1);
    }

    #[test]
    fn sparse_fixture_has_two_disconnected_seeded_components() {
        let (width, height) = (128, 64);
        let pixels = make_fixture(width, height, Fixture::Sparse);
        let (markers, components) = make_labels(width, height, Fixture::Sparse, &pixels);
        let foreground = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| pixel[0] != 0)
            .collect::<Vec<_>>();
        assert_component_labels_match_cpu_bfs(width, height, &foreground, &markers, &components, 2);
    }

    fn assert_component_labels_match_cpu_bfs(
        width: u32,
        height: u32,
        foreground: &[bool],
        markers: &[u32],
        components: &[u32],
        expected_components: usize,
    ) {
        let mut seen = vec![false; foreground.len()];
        let mut component_count = 0;
        for start in 0..foreground.len() {
            if !foreground[start] || seen[start] {
                continue;
            }
            component_count += 1;
            let mut pending = std::collections::VecDeque::from([start]);
            seen[start] = true;
            let mut seed_label = None;
            while let Some(index) = pending.pop_front() {
                if markers[index] != 0 {
                    assert!(seed_label.replace(markers[index]).is_none());
                }
                assert_eq!(components[index], components[start]);
                let x = index % width as usize;
                let y = index / width as usize;
                let neighbors = [
                    x.checked_sub(1).map(|next_x| y * width as usize + next_x),
                    (x + 1 < width as usize).then_some(y * width as usize + x + 1),
                    y.checked_sub(1).map(|next_y| next_y * width as usize + x),
                    (y + 1 < height as usize).then_some((y + 1) * width as usize + x),
                ];
                for neighbor in neighbors.into_iter().flatten() {
                    if foreground[neighbor] && !seen[neighbor] {
                        seen[neighbor] = true;
                        pending.push_back(neighbor);
                    }
                }
            }
            assert_eq!(
                Some(components[start]),
                seed_label,
                "each foreground component must have exactly one matching marker seed"
            );
        }
        assert_eq!(component_count, expected_components);
        assert_eq!(
            seen.iter().filter(|is_foreground| **is_foreground).count(),
            foreground
                .iter()
                .filter(|is_foreground| **is_foreground)
                .count()
        );
    }
}
