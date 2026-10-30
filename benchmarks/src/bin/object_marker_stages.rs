use std::{collections::VecDeque, error::Error, time::Instant};

use motionforge::{
    AlphaMode, BufferBinding, BufferDesc, BufferRange, BufferUsage, ColorMetadata, ColorSpace,
    FrameDesc, GraphOutputValue, GraphSession, Timestamp,
    algorithms::{
        add_object_components_to_graph, add_object_distance_to_graph, add_object_watershed_to_graph,
    },
    graph::{
        Access, GraphOutputs, MixedComputePass, OutputBinding, OutputResource, RenderGraph,
        ShaderId,
    },
    prelude::{TextureDesc, TextureUsage},
    scientific::{BinaryMask, distance_transform},
};

const WARMUPS: usize = 3;
const SAMPLES: usize = 11;
const BUDGET: u32 = 256;
const STORAGE_BINDING_LIMIT: u64 = 128 * 1024 * 1024;

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err("set MOTIONFORGE_REQUIRE_GPU=1 to require a GPU adapter".into());
    }
    for (width, height) in [(640, 360), (1920, 1080)] {
        let mask = make_mask(width, height);
        benchmark_distance(width, height, &mask)?;
        benchmark_components(width, height, &mask)?;
        benchmark_watershed(width, height, &mask)?;
    }
    for (width, height) in [(2049, 1025), (3840, 2160), (4096, 4097)] {
        if (width, height) == (4096, 4097) {
            benchmark_chunked_distance_reference()?;
        } else {
            let mask = make_mask(width, height);
            benchmark_distance(width, height, &mask)?;
        }
    }
    Ok(())
}

fn descriptor(width: u32, height: u32) -> TextureDesc {
    TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    )
}

fn frame(desc: TextureDesc) -> FrameDesc {
    FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    }
}

fn mask_pixels(mask: &[bool]) -> Vec<u8> {
    mask.iter()
        .flat_map(|&v| {
            let x = if v { 255 } else { 0 };
            [x, x, x, 255]
        })
        .collect()
}

fn upload_u32(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn benchmark_distance(width: u32, height: u32, mask: &[bool]) -> Result<(), Box<dyn Error>> {
    let pixels = mask_pixels(mask);
    let binary_mask = BinaryMask::from_bools(width, height, mask.to_vec())?;
    let expected = distance_transform(&binary_mask, [1.0, 1.0])?;
    let desc = descriptor(width, height);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc)?;
    graph.add_upload(input, pixels.clone())?;
    let output = add_object_distance_to_graph(&mut graph, input)?;
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "distance",
        OutputResource::Texture(output),
    )])?;
    let mut session = GraphSession::new_outputs(graph, input, outputs, 1)?;
    let mut times = Vec::with_capacity(SAMPLES);
    for sample in 0..WARMUPS + SAMPLES {
        let start = Instant::now();
        session.submit_outputs(frame(desc), pixels.clone())?;
        let batch = loop {
            if let Some(batch) = session.poll_outputs_completed()? {
                break batch;
            }
            std::thread::yield_now();
        };
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        let GraphOutputValue::Texture { pixels: actual, .. } = &batch.outputs[0].value else {
            return Err("distance stage returned a non-texture output".into());
        };
        validate_distance(width, height, mask, expected.values(), actual)?;
        if sample >= WARMUPS {
            times.push(elapsed);
        }
    }
    let mut sorted = times.clone();
    sorted.sort_by(f64::total_cmp);
    println!(
        "stage=distance extent={width}x{height} warmups={WARMUPS} samples={SAMPLES} compute_passes={} cpu_oracle=scientific_edt readback_bytes={} median_ms={:.3} p95_ms={:.3} samples_ms={times:?}",
        distance_pass_count(width, height),
        u64::from(width) * u64::from(height) * 16,
        percentile(&sorted, 0.5),
        percentile(&sorted, 0.95),
    );
    Ok(())
}

fn distance_pass_count(width: u32, height: u32) -> u32 {
    let row_bytes_per_row = u64::from(width) * std::mem::size_of::<f32>() as u64;
    let column_bytes_per_column = u64::from(height) * 2 * std::mem::size_of::<f32>() as u64;
    let rows_per_batch = (STORAGE_BINDING_LIMIT / row_bytes_per_row).min(u64::from(height)) as u32;
    let columns_per_batch =
        (STORAGE_BINDING_LIMIT / column_bytes_per_column).min(u64::from(width)) as u32;
    height.div_ceil(rows_per_batch) + width.div_ceil(columns_per_batch)
}

fn benchmark_chunked_distance_reference() -> Result<(), Box<dyn Error>> {
    const WIDTH: u32 = 4096;
    const HEIGHT: u32 = 4097;
    const INITIALIZE_SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> count: array<atomic<u32>>;
@compute @workgroup_size(1)
fn main() { atomicStore(&count[0], 0u); }
"#;
    const REFERENCE_SHADER: &str = r#"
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

    let desc = descriptor(WIDTH, HEIGHT);
    let mut pixels = vec![255_u8; (WIDTH * HEIGHT * 4) as usize];
    for y in 0..HEIGHT {
        pixels[(y * WIDTH * 4) as usize] = 0;
    }
    pixels[..(WIDTH * 4) as usize]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .for_each(|pixel| pixel[0] = 0);

    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc)?;
    graph.add_upload(input, pixels.clone())?;
    let distance = add_object_distance_to_graph(&mut graph, input)?;
    let mismatch_buffer = graph.create_buffer(BufferDesc::new(
        4,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    ))?;
    let initialize = ShaderId::new("motionforge.benchmark.object_distance_probe_init");
    graph.register_wgsl(initialize.clone(), INITIALIZE_SHADER)?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "clear distance mismatch counter".into(),
        shader: initialize,
        reads: vec![],
        writes: vec![],
        buffer_bindings: vec![BufferBinding::storage(
            0,
            mismatch_buffer,
            Access::ReadWrite,
        )],
        buffer_reads: vec![mismatch_buffer],
        buffer_writes: vec![mismatch_buffer],
        workgroups: [1, 1, 1],
        parameters: vec![],
    })?;
    let reference = ShaderId::new("motionforge.benchmark.object_distance_reference");
    graph.register_wgsl(reference.clone(), REFERENCE_SHADER)?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "validate every chunked distance pixel against the analytic oracle".into(),
        shader: reference,
        reads: vec![distance],
        writes: vec![],
        buffer_bindings: vec![BufferBinding::storage(
            1,
            mismatch_buffer,
            Access::ReadWrite,
        )],
        buffer_reads: vec![mismatch_buffer],
        buffer_writes: vec![mismatch_buffer],
        workgroups: [WIDTH.div_ceil(16), HEIGHT.div_ceil(16), 1],
        parameters: vec![],
    })?;
    let mut session =
        GraphSession::new_buffer_output(graph, input, mismatch_buffer, BufferRange::new(0, 4), 1)?;
    let mut times = Vec::with_capacity(SAMPLES);
    for sample in 0..WARMUPS + SAMPLES {
        let start = Instant::now();
        session.submit_buffer(frame(desc), pixels.clone())?;
        let readback = loop {
            if let Some((_, readback)) = session.poll_buffer_completed()? {
                break readback;
            }
            std::thread::yield_now();
        };
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        let mismatches = u32::from_ne_bytes(readback.as_bytes().try_into()?);
        if mismatches != 0 {
            return Err(format!(
                "{mismatches} chunked distance pixels differ from analytic oracle"
            )
            .into());
        }
        if sample >= WARMUPS {
            times.push(elapsed);
        }
    }
    let mut sorted = times.clone();
    sorted.sort_by(f64::total_cmp);
    println!(
        "stage=distance_chunked_analytic_oracle extent={WIDTH}x{HEIGHT} warmups={WARMUPS} samples={SAMPLES} distance_passes={} verification_passes=2 readback_bytes=4 mismatches=0 median_ms={:.3} p95_ms={:.3} samples_ms={times:?}",
        distance_pass_count(WIDTH, HEIGHT),
        percentile(&sorted, 0.5),
        percentile(&sorted, 0.95),
    );
    Ok(())
}

fn validate_distance(
    width: u32,
    height: u32,
    mask: &[bool],
    expected: &[f64],
    actual: &[u8],
) -> Result<(), Box<dyn Error>> {
    if actual.len() != expected.len() * 16 {
        return Err(format!(
            "distance readback has {} bytes, expected {}",
            actual.len(),
            expected.len() * 16
        )
        .into());
    }
    for (index, &expected_distance) in expected.iter().enumerate() {
        let pixel = &actual[index * 16..(index + 1) * 16];
        let channel = |component: usize| {
            f32::from_ne_bytes(pixel[component * 4..component * 4 + 4].try_into().unwrap())
        };
        let actual_distance = channel(0);
        let expected_distance = expected_distance as f32;
        let tolerance = 2.0 * f32::EPSILON * expected_distance.abs().max(1.0);
        if actual_distance != expected_distance
            && (actual_distance - expected_distance).abs() > tolerance
        {
            return Err(format!(
                "distance mismatch at ({}, {}) in {width}x{height}: {actual_distance} != {expected_distance}",
                index as u32 % width,
                index as u32 / width
            )
            .into());
        }
        if channel(1) != 0.0 || channel(2) != 0.0 || channel(3) != f32::from(mask[index]) {
            return Err(format!("distance channel contract mismatch at pixel {index}").into());
        }
    }
    Ok(())
}

fn benchmark_components(width: u32, height: u32, mask: &[bool]) -> Result<(), Box<dyn Error>> {
    let pixels = mask_pixels(mask);
    let expected = cpu_components(width as usize, height as usize, mask);
    let desc = descriptor(width, height);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc)?;
    graph.add_upload(input, pixels.clone())?;
    let output = add_object_components_to_graph(&mut graph, input, BUDGET)?;
    let compute_passes = BUDGET as usize + 3;
    let groups = u64::from(width.div_ceil(16)) * u64::from(height.div_ceil(16));
    let pixel_bytes = u64::from(width) * u64::from(height) * 4;
    let logical_scratch = pixel_bytes * 3 + 16 + groups * 4;
    let upload_bytes = pixel_bytes + 12;
    let readback_bytes = pixel_bytes + 4;
    let mut session = GraphSession::new_buffer_output(
        graph,
        input,
        output,
        BufferRange::new(0, readback_bytes),
        1,
    )?;
    let times = run_samples(&mut session, frame(desc), pixels, &expected)?;
    print_result(StageResult {
        stage: "components",
        width,
        height,
        compute_passes,
        logical_scratch,
        upload_bytes,
        readback_bytes,
        times: &times,
        status: expected.last().copied().unwrap_or(u32::MAX),
    });
    Ok(())
}

fn benchmark_watershed(width: u32, height: u32, mask: &[bool]) -> Result<(), Box<dyn Error>> {
    let pixels = mask_pixels(mask);
    let count = mask.len();
    let markers = make_markers(width, height, mask);
    let components = cpu_components(width as usize, height as usize, mask);
    let expected = cpu_watershed(
        width as usize,
        height as usize,
        mask,
        &markers,
        &components,
        BUDGET,
    );
    let desc = descriptor(width, height);
    let buffer_desc = BufferDesc::new(
        ((count + 1) * 4) as u64,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let foreground = graph.import_texture(desc)?;
    graph.add_upload(foreground, pixels.clone())?;
    let marker_buffer = graph.create_buffer(buffer_desc)?;
    let component_buffer = graph.create_buffer(buffer_desc)?;
    graph.add_buffer_upload(marker_buffer, upload_u32(&markers))?;
    graph.add_buffer_upload(component_buffer, upload_u32(&components))?;
    let output = add_object_watershed_to_graph(
        &mut graph,
        foreground,
        marker_buffer,
        component_buffer,
        BUDGET,
    )?;
    let compute_passes = BUDGET as usize + 3;
    let groups = u64::from(width.div_ceil(16)) * u64::from(height.div_ceil(16));
    let pixel_bytes = u64::from(width) * u64::from(height) * 4;
    let label_bytes = ((count + 1) * 4) as u64;
    let logical_scratch = pixel_bytes * 3 + 12 + groups * 4;
    let upload_bytes = pixel_bytes + label_bytes * 2 + 8;
    let readback_bytes = label_bytes;
    let mut session = GraphSession::new_buffer_output(
        graph,
        foreground,
        output,
        BufferRange::new(0, readback_bytes),
        1,
    )?;
    let times = run_samples(&mut session, frame(desc), pixels, &expected)?;
    print_result(StageResult {
        stage: "watershed_precomputed_inputs",
        width,
        height,
        compute_passes,
        logical_scratch,
        upload_bytes,
        readback_bytes,
        times: &times,
        status: expected.last().copied().unwrap_or(u32::MAX),
    });
    Ok(())
}

fn run_samples(
    session: &mut GraphSession,
    frame: FrameDesc,
    pixels: Vec<u8>,
    expected: &[u32],
) -> Result<Vec<f64>, Box<dyn Error>> {
    let mut samples = Vec::with_capacity(SAMPLES);
    for index in 0..WARMUPS + SAMPLES {
        let start = Instant::now();
        session.submit_buffer(frame, pixels.clone())?;
        let result = loop {
            if let Some((_, output)) = session.poll_buffer_completed()? {
                break output.into_u32s()?;
            }
            std::thread::yield_now();
        };
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        if result != expected {
            return Err(format!("GPU output differs from independent CPU reference at sample {index}; status={:?}, expected_status={:?}", result.last(), expected.last()).into());
        }
        if index >= WARMUPS {
            samples.push(elapsed);
        }
    }
    Ok(samples)
}

struct StageResult<'a> {
    stage: &'a str,
    width: u32,
    height: u32,
    compute_passes: usize,
    logical_scratch: u64,
    upload_bytes: u64,
    readback_bytes: u64,
    times: &'a [f64],
    status: u32,
}

fn print_result(result: StageResult<'_>) {
    let mut sorted = result.times.to_vec();
    sorted.sort_by(f64::total_cmp);
    println!(
        "stage={} extent={}x{} budget={BUDGET} warmups={WARMUPS} samples={SAMPLES} compute_passes={} logical_scratch_bytes={} declared_graph_upload_bytes={} readback_bytes={} status={} median_ms={:.3} p95_ms={:.3} samples_ms={:?}",
        result.stage,
        result.width,
        result.height,
        result.compute_passes,
        result.logical_scratch,
        result.upload_bytes,
        result.readback_bytes,
        result.status,
        percentile(&sorted, 0.5),
        percentile(&sorted, 0.95),
        result.times
    );
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() as f64 * p).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1)]
}

fn make_mask(width: u32, height: u32) -> Vec<bool> {
    let mut mask = vec![false; (width * height) as usize];
    let radius = (height / 8) as i32;
    for center_x in [width / 3, width * 2 / 3] {
        for y in height / 2 - radius as u32..=height / 2 + radius as u32 {
            for x in center_x - radius as u32..=center_x + radius as u32 {
                let dx = x as i32 - center_x as i32;
                let dy = y as i32 - height as i32 / 2;
                if dx * dx + dy * dy <= radius * radius {
                    mask[(y * width + x) as usize] = true;
                }
            }
        }
    }
    mask
}

fn make_markers(width: u32, height: u32, mask: &[bool]) -> Vec<u32> {
    let mut labels = vec![0; mask.len() + 1];
    let mut next = 1;
    for (x, y) in [(width / 3, height / 2), (width * 2 / 3, height / 2)] {
        let index = (y * width + x) as usize;
        if mask[index] {
            labels[index] = next;
            next += 1;
        }
    }
    labels
}

fn cpu_components(width: usize, height: usize, mask: &[bool]) -> Vec<u32> {
    let mut labels = vec![0; mask.len() + 1];
    let mut visited = vec![false; mask.len()];
    for seed in 0..mask.len() {
        if !mask[seed] || visited[seed] {
            continue;
        }
        let label = seed as u32 + 1;
        let mut queue = VecDeque::from([seed]);
        visited[seed] = true;
        while let Some(index) = queue.pop_front() {
            labels[index] = label;
            let x = index % width;
            let y = index / width;
            for dy in -1_i32..=1 {
                for dx in -1_i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                        continue;
                    }
                    let neighbor = ny as usize * width + nx as usize;
                    if mask[neighbor] && !visited[neighbor] {
                        visited[neighbor] = true;
                        queue.push_back(neighbor);
                    }
                }
            }
        }
    }
    labels
}

fn cpu_watershed(
    width: usize,
    height: usize,
    foreground: &[bool],
    markers: &[u32],
    components: &[u32],
    budget: u32,
) -> Vec<u32> {
    let count = foreground.len();
    let mut current: Vec<u32> = foreground
        .iter()
        .enumerate()
        .map(|(i, &fg)| {
            if !fg {
                1
            } else if markers[i] != 0 {
                markers[i] + 1
            } else {
                0
            }
        })
        .collect();
    let mut previous = current.clone();
    for _ in 0..budget {
        let mut next = current.clone();
        for index in 0..count {
            if current[index] != 0 {
                continue;
            }
            let x = index % width;
            let y = index / width;
            let mut owner = 0;
            let mut conflict = false;
            for neighbor in [
                (x > 0).then_some(index.wrapping_sub(1)),
                (x + 1 < width).then_some(index + 1),
                (y > 0).then_some(index.wrapping_sub(width)),
                (y + 1 < height).then_some(index + width),
            ]
            .into_iter()
            .flatten()
            {
                let label = current[neighbor];
                if label <= 1 || label == u32::MAX {
                    continue;
                }
                if owner != 0 && owner != label {
                    conflict = true;
                } else {
                    owner = label;
                }
            }
            next[index] = if conflict { u32::MAX } else { owner };
        }
        previous = std::mem::replace(&mut current, next);
    }
    let changed = current != previous;
    let mut output = current.clone();
    for index in 0..count {
        let label = current[index];
        if label <= 1 || label == u32::MAX {
            continue;
        }
        let x = index % width;
        let y = index / width;
        for neighbor in [
            (x > 0).then_some(index.wrapping_sub(1)),
            (x + 1 < width).then_some(index + 1),
            (y > 0).then_some(index.wrapping_sub(width)),
            (y + 1 < height).then_some(index + width),
        ]
        .into_iter()
        .flatten()
        {
            let other = current[neighbor];
            if other > 1 && other != u32::MAX && other < label {
                output[index] = u32::MAX;
                break;
            }
        }
    }
    let has_unreached = current.contains(&0);
    let has_components = components[..count].iter().any(|&x| x != 0);
    let has_markers = markers[..count].iter().any(|&x| x != 0);
    let mut status = 0;
    if has_unreached {
        status = 3;
    }
    if changed {
        status = 1;
    }
    if has_components && !has_markers {
        status = 4;
    }
    if components[count] != 0 || markers[count] != 0 {
        status = 2;
    }
    output.push(status);
    output
}
