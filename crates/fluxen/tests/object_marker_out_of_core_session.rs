#![cfg(feature = "wgpu")]

use fluxen::CancellationToken;
use fluxen::GraphSession;
use fluxen::algorithms::{
    ContourEdgeIdentity, ObjectMarkerOutOfCorePageOrder, ScratchIoByteCounts, StitchedContourPoint,
    StitchedContourRing,
};
use fluxen::graph::{
    GraphOutputs, ObjectMarkerCleanupShape, ObjectMarkerConfig, ObjectMarkerNode,
    ObjectMarkerOutOfCoreBudgetKind, ObjectMarkerOutOfCoreEvent, ObjectMarkerOutOfCoreOptions,
    ObjectMarkerOutOfCorePageSource, ObjectMarkerOutOfCorePayloadEstimate,
    ObjectMarkerOutOfCorePhase, ObjectMarkerOutOfCoreResourceBudget,
    ObjectMarkerOutOfCoreResultSink, ObjectMarkerOutOfCoreSessionError, ObjectMarkerPagedOptions,
    ObjectMarkerWatershedPageShape, OutputBinding, OutputResource, ProcessingSessionError,
    RenderGraph, SessionCapability,
};
use fluxen::prelude::{
    AlphaMode, ColorMetadata, ColorSpace, Extent, FrameDesc, PixelFormat, ResourceDimension,
    TextureDesc, TextureUsage, Timestamp,
};
use std::{
    io,
    path::PathBuf,
    sync::{Arc, Mutex},
};

const WIDTH: u32 = 33;
const HEIGHT: u32 = 17;
const PAGE_WIDTH: u32 = 16;
const PAGE_HEIGHT: u32 = 16;
const RECTANGLE: [u32; 4] = [6, 5, 26, 15];

#[derive(Clone)]
struct FixtureSource {
    bytes: Vec<u8>,
    format: PixelFormat,
    width: u32,
    fail_at: Option<u64>,
    short_at: Option<u64>,
    panic_at: Option<u64>,
    state: Arc<Mutex<SourceState>>,
}

#[cfg(feature = "internal-candidate-tests")]
#[derive(Clone, Default)]
struct OneShotSourceState {
    requests: Vec<u64>,
}

#[cfg(feature = "internal-candidate-tests")]
struct OneShotFixtureSource {
    inner: FixtureSource,
    state: Arc<Mutex<OneShotSourceState>>,
}

#[derive(Clone, Default)]
struct SourceState {
    reads: Vec<u64>,
}

impl ObjectMarkerOutOfCorePageSource for FixtureSource {
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        destination: &mut [u8],
        _cancellation: &CancellationToken,
    ) -> io::Result<usize> {
        self.state.lock().unwrap().reads.push(page_index);
        if self.panic_at == Some(page_index) {
            panic!("injected source page panic");
        }
        if self.fail_at == Some(page_index) {
            return Err(io::Error::other("injected source page failure"));
        }

        let bytes_per_pixel = self.format.bytes_per_texel();
        let expected = extent[0] as usize * extent[1] as usize * bytes_per_pixel;
        assert_eq!(destination.len(), expected);
        for row in 0..extent[1] {
            for column in 0..extent[0] {
                let source_pixel = ((origin[1] + row) * self.width + origin[0] + column) as usize;
                let target_pixel = (row * extent[0] + column) as usize;
                let source_offset = source_pixel * bytes_per_pixel;
                let target_offset = target_pixel * bytes_per_pixel;
                destination[target_offset..target_offset + bytes_per_pixel]
                    .copy_from_slice(&self.bytes[source_offset..source_offset + bytes_per_pixel]);
            }
        }
        Ok(if self.short_at == Some(page_index) {
            expected - 1
        } else {
            expected
        })
    }
}

#[cfg(feature = "internal-candidate-tests")]
impl ObjectMarkerOutOfCorePageSource for OneShotFixtureSource {
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        destination: &mut [u8],
        cancellation: &CancellationToken,
    ) -> io::Result<usize> {
        {
            let mut state = self.state.lock().unwrap();
            if state.requests.contains(&page_index) {
                return Err(io::Error::other(format!(
                    "one-shot source page {page_index} was requested more than once"
                )));
            }
            state.requests.push(page_index);
        }
        self.inner
            .read_page(page_index, origin, extent, destination, cancellation)
    }
}

#[derive(Clone, Default)]
struct SinkState {
    begins: usize,
    commits: usize,
    aborts: usize,
    labels: Option<Vec<u32>>,
    staged_labels: Option<Vec<u32>>,
    rings: Vec<StitchedContourRing>,
    staged_rings: Option<Vec<StitchedContourRing>>,
    written_pages: Vec<u64>,
    fail_label_page: Option<u64>,
    panic_label_page: Option<u64>,
    pause_on_label_page: Option<u64>,
    release_label_page: Option<Arc<std::sync::atomic::AtomicBool>>,
    callback_exited: Option<Arc<std::sync::atomic::AtomicBool>>,
    pause_on_contour_ring: bool,
    release_contour_ring: Option<Arc<std::sync::atomic::AtomicBool>>,
    contour_callback_entered: Option<Arc<std::sync::atomic::AtomicBool>>,
    contour_callback_exited: Option<Arc<std::sync::atomic::AtomicBool>>,
    width: u32,
    ring_write_calls: usize,
}

struct FixtureSink(Arc<Mutex<SinkState>>);

impl ObjectMarkerOutOfCoreResultSink for FixtureSink {
    fn begin(&mut self, extent: Extent, _expected_label_pages: u64) -> io::Result<()> {
        let mut state = self.0.lock().unwrap();
        state.begins += 1;
        state.width = extent.width;
        state.staged_labels = Some(vec![
            u32::MAX;
            extent.width as usize * extent.height as usize
        ]);
        state.staged_rings = Some(Vec::new());
        Ok(())
    }

    fn write_label_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        labels: &[u32],
        cancellation: &CancellationToken,
    ) -> io::Result<()> {
        let should_panic = self.0.lock().unwrap().panic_label_page == Some(page_index);
        if should_panic {
            panic!("injected output page panic");
        }
        let mut state = self.0.lock().unwrap();
        if state.fail_label_page == Some(page_index) {
            return Err(io::Error::other("injected output page failure"));
        }
        if state.pause_on_label_page == Some(page_index) {
            let callback_exited = state.callback_exited.clone();
            let release_label_page = state.release_label_page.clone();
            drop(state);
            while !cancellation.is_cancelled()
                && !release_label_page
                    .as_ref()
                    .is_some_and(|release| release.load(std::sync::atomic::Ordering::Acquire))
            {
                std::thread::yield_now();
            }
            if let Some(callback_exited) = callback_exited {
                callback_exited.store(true, std::sync::atomic::Ordering::Release);
            }
            if cancellation.is_cancelled() {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "cooperatively cancelled label page write",
                ));
            }
            state = self.0.lock().unwrap();
        }
        state.written_pages.push(page_index);
        let width = state.width;
        let staged = state.staged_labels.as_mut().unwrap();
        for row in 0..extent[1] {
            for column in 0..extent[0] {
                let global = ((origin[1] + row) * width + origin[0] + column) as usize;
                let local = (row * extent[0] + column) as usize;
                staged[global] = labels[local];
            }
        }
        Ok(())
    }

    fn write_contour_ring(
        &mut self,
        ring: StitchedContourRing,
        cancellation: &CancellationToken,
    ) -> io::Result<()> {
        let mut state = self.0.lock().unwrap();
        state.ring_write_calls += 1;
        if state.pause_on_contour_ring {
            let callback_entered = state.contour_callback_entered.clone();
            let callback_exited = state.contour_callback_exited.clone();
            let release_contour_ring = state.release_contour_ring.clone();
            drop(state);
            if let Some(callback_entered) = callback_entered {
                callback_entered.store(true, std::sync::atomic::Ordering::Release);
            }
            while !cancellation.is_cancelled()
                && !release_contour_ring
                    .as_ref()
                    .is_some_and(|release| release.load(std::sync::atomic::Ordering::Acquire))
            {
                std::thread::yield_now();
            }
            if let Some(callback_exited) = callback_exited {
                callback_exited.store(true, std::sync::atomic::Ordering::Release);
            }
            if cancellation.is_cancelled() {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "cooperatively cancelled contour ring write",
                ));
            }
            state = self.0.lock().unwrap();
        }
        state.staged_rings.as_mut().unwrap().push(ring);
        Ok(())
    }

    fn commit(&mut self) -> io::Result<()> {
        let mut state = self.0.lock().unwrap();
        state.commits += 1;
        state.labels = state.staged_labels.take();
        state.rings = state.staged_rings.take().unwrap_or_default();
        Ok(())
    }

    fn abort(&mut self) -> io::Result<()> {
        let mut state = self.0.lock().unwrap();
        state.aborts += 1;
        state.staged_labels = None;
        state.staged_rings = None;
        Ok(())
    }
}

fn scratch_directory() -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "motionforge-object-marker-session-ooc-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&path).unwrap();
    path
}

fn descriptor(format: PixelFormat, width: u32, height: u32) -> FrameDesc {
    FrameDesc {
        image: TextureDesc {
            dimension: ResourceDimension::D2,
            extent: Extent::new_2d(width, height),
            format,
            usage: TextureUsage::SAMPLED,
            mip_levels: 1,
            array_layers: 1,
        },
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    }
}

fn graph(
    format: PixelFormat,
    include_contours: bool,
    width: u32,
    height: u32,
) -> (
    RenderGraph,
    fluxen::graph::TextureId,
    fluxen::graph::ObjectMarkerOutput,
) {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor(format, width, height).image)
        .unwrap();
    let output = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                threshold: 128,
                cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
                cleanup_radius: 1,
                include_contours,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap();
    (graph, input, output)
}

fn source(
    format: PixelFormat,
    fail_at: Option<u64>,
    width: u32,
    height: u32,
) -> (FixtureSource, Arc<Mutex<SourceState>>) {
    let byte_len = width as usize * height as usize * format.bytes_per_texel();
    let state = Arc::new(Mutex::new(SourceState::default()));
    (
        FixtureSource {
            bytes: vec![0; byte_len],
            format,
            width,
            fail_at,
            short_at: None,
            panic_at: None,
            state: state.clone(),
        },
        state,
    )
}

fn options(
    scratch_directory: PathBuf,
    page_order: ObjectMarkerOutOfCorePageOrder,
) -> ObjectMarkerOutOfCoreOptions {
    options_with_shape(scratch_directory, page_order, PAGE_WIDTH, PAGE_HEIGHT)
}

fn options_with_shape(
    scratch_directory: PathBuf,
    page_order: ObjectMarkerOutOfCorePageOrder,
    page_width: u32,
    page_height: u32,
) -> ObjectMarkerOutOfCoreOptions {
    ObjectMarkerOutOfCoreOptions {
        page_width,
        page_height,
        page_order,
        watershed_page_shape: None,
        scratch_directory,
        maximum_scratch_payload_bytes: 1 << 20,
        maximum_host_payload_bytes: 1 << 20,
        maximum_gpu_payload_bytes: 1 << 20,
        maximum_transfer_staging_bytes: 1 << 20,
        maximum_contour_scratch_bytes: 1 << 20,
        maximum_contour_result_bytes: 1 << 20,
        maximum_total_known_payload_bytes: 1 << 24,
        shared_resource_budget: None,
        scratch_io_counts: None,
    }
}

fn set_white_rectangle(source: &mut FixtureSource, rectangle: [u32; 4]) {
    assert_eq!(source.format, PixelFormat::Rgba8);
    let [left, top, right, bottom] = rectangle;
    for y in top..bottom {
        for x in left..right {
            let pixel = (y * source.width + x) as usize * 4;
            source.bytes[pixel..pixel + 4].fill(u8::MAX);
        }
    }
}

fn rectangle_cpu_reference(width: u32, height: u32, rectangle: [u32; 4]) -> (Vec<u32>, u32) {
    let [left, top, right, bottom] = rectangle;
    let pixel_count = (width * height) as usize;
    let foreground = (0..pixel_count)
        .map(|index| {
            let x = index as u32 % width;
            let y = index as u32 / width;
            (left..right).contains(&x) && (top..bottom).contains(&y)
        })
        .collect::<Vec<_>>();

    let mut eroded = vec![false; pixel_count];
    for y in 0..height {
        for x in 0..width {
            let index = (y * width + x) as usize;
            eroded[index] = (-1_i32..=1).all(|dy| {
                (-1_i32..=1).all(|dx| {
                    let sample_x = (x as i32 + dx).clamp(0, width as i32 - 1) as u32;
                    let sample_y = (y as i32 + dy).clamp(0, height as i32 - 1) as u32;
                    foreground[(sample_y * width + sample_x) as usize]
                })
            });
        }
    }
    let mut opened = vec![false; pixel_count];
    for y in 0..height {
        for x in 0..width {
            let index = (y * width + x) as usize;
            opened[index] = (-1_i32..=1).any(|dy| {
                (-1_i32..=1).any(|dx| {
                    let sample_x = (x as i32 + dx).clamp(0, width as i32 - 1) as u32;
                    let sample_y = (y as i32 + dy).clamp(0, height as i32 - 1) as u32;
                    eroded[(sample_y * width + sample_x) as usize]
                })
            });
        }
    }
    let foreground = opened;

    let mut distance = vec![0.0_f32; pixel_count];
    for y in 0..height {
        for x in 0..width {
            let index = (y * width + x) as usize;
            if foreground[index] {
                let nearest_squared_distance = (0..height)
                    .flat_map(|background_y| {
                        (0..width).map(move |background_x| (background_x, background_y))
                    })
                    .filter(|(background_x, background_y)| {
                        !foreground[(*background_y * width + *background_x) as usize]
                    })
                    .map(|(background_x, background_y)| {
                        let dx = x as i64 - background_x as i64;
                        let dy = y as i64 - background_y as i64;
                        dx * dx + dy * dy
                    })
                    .min()
                    .expect("the rectangle has in-frame background neighbors");
                distance[index] = (nearest_squared_distance as f32).sqrt();
            }
        }
    }

    let mut weights = (-4_i32..=4)
        .map(|offset| (-((offset * offset) as f32) / 2.0).exp())
        .collect::<Vec<_>>();
    let weight_sum = weights.iter().sum::<f32>();
    for weight in &mut weights {
        *weight /= weight_sum;
    }
    let mut horizontal = vec![0.0_f32; pixel_count];
    for y in 0..height {
        for x in 0..width {
            let mut value = 0.0_f32;
            for (weight_index, offset) in (-4_i32..=4).enumerate() {
                let sample_x = (x as i32 + offset).clamp(0, width as i32 - 1) as u32;
                value += distance[(y * width + sample_x) as usize] * weights[weight_index];
            }
            horizontal[(y * width + x) as usize] = value;
        }
    }
    let mut blurred = vec![0.0_f32; pixel_count];
    for y in 0..height {
        for x in 0..width {
            let mut value = 0.0_f32;
            for (weight_index, offset) in (-4_i32..=4).enumerate() {
                let sample_y = (y as i32 + offset).clamp(0, height as i32 - 1) as u32;
                value += horizontal[(sample_y * width + x) as usize] * weights[weight_index];
            }
            blurred[(y * width + x) as usize] = value;
        }
    }

    let mut peaks = vec![false; pixel_count];
    for y in 0..height {
        for x in 0..width {
            let index = (y * width + x) as usize;
            if !foreground[index] || blurred[index] < 0.5 {
                continue;
            }
            let mut local_maximum = 0.0_f32;
            for dy in -2_i32..=2 {
                let row_radius =
                    (2.0_f32 * (1.0 - (dy as f32 / 2.0).powi(2)).max(0.0).sqrt()).round() as i32;
                for dx in -row_radius..=row_radius {
                    let sample_x = (x as i32 + dx).clamp(0, width as i32 - 1) as u32;
                    let sample_y = (y as i32 + dy).clamp(0, height as i32 - 1) as u32;
                    local_maximum =
                        local_maximum.max(blurred[(sample_y * width + sample_x) as usize]);
                }
            }
            let tolerance = 1.0e-6 * local_maximum.abs().clamp(1.0, 1.0e20);
            peaks[index] =
                blurred[index] >= local_maximum || local_maximum - blurred[index] <= tolerance;
        }
    }

    let mut visited = vec![false; pixel_count];
    let mut peak_component_starts = Vec::new();
    for start in 0..pixel_count {
        if !peaks[start] || visited[start] {
            continue;
        }
        peak_component_starts.push(start);
        let mut queue = std::collections::VecDeque::from([start]);
        visited[start] = true;
        while let Some(index) = queue.pop_front() {
            let x = index as u32 % width;
            let y = index as u32 / width;
            for dy in -1_i32..=1 {
                for dx in -1_i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let neighbor_x = x as i32 + dx;
                    let neighbor_y = y as i32 + dy;
                    if neighbor_x < 0
                        || neighbor_y < 0
                        || neighbor_x >= width as i32
                        || neighbor_y >= height as i32
                    {
                        continue;
                    }
                    let neighbor = (neighbor_y as u32 * width + neighbor_x as u32) as usize;
                    if peaks[neighbor] && !visited[neighbor] {
                        visited[neighbor] = true;
                        queue.push_back(neighbor);
                    }
                }
            }
        }
    }
    assert_eq!(
        peak_component_starts.len(),
        1,
        "the rectangular distance maximum plateau must be one 8-connected marker"
    );
    let object_label = peak_component_starts[0] as u32 + 2;
    let labels = foreground
        .into_iter()
        .map(|is_foreground| if is_foreground { object_label } else { 1 })
        .collect();
    (labels, object_label)
}

fn options_with_estimate(
    scratch_directory: PathBuf,
    estimate: ObjectMarkerOutOfCorePayloadEstimate,
) -> ObjectMarkerOutOfCoreOptions {
    ObjectMarkerOutOfCoreOptions {
        page_width: PAGE_WIDTH,
        page_height: PAGE_HEIGHT,
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
        watershed_page_shape: None,
        scratch_directory,
        maximum_scratch_payload_bytes: estimate.scratch_bytes,
        maximum_host_payload_bytes: estimate.host_bytes,
        maximum_gpu_payload_bytes: estimate.gpu_bytes,
        maximum_transfer_staging_bytes: estimate.transfer_staging_bytes,
        maximum_contour_scratch_bytes: estimate.contour_scratch_bytes,
        maximum_contour_result_bytes: estimate.contour_result_bytes,
        maximum_total_known_payload_bytes: estimate.total_known_payload_bytes,
        shared_resource_budget: None,
        scratch_io_counts: None,
    }
}

fn preflight(
    options: ObjectMarkerOutOfCoreOptions,
) -> Result<ObjectMarkerOutOfCorePayloadEstimate, ObjectMarkerOutOfCoreSessionError> {
    preflight_for(WIDTH, HEIGHT, options)
}

fn preflight_for(
    width: u32,
    height: u32,
    options: ObjectMarkerOutOfCoreOptions,
) -> Result<ObjectMarkerOutOfCorePayloadEstimate, ObjectMarkerOutOfCoreSessionError> {
    let (graph, input, output) = graph(PixelFormat::Rgba8, true, width, height);
    GraphSession::preflight_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(PixelFormat::Rgba8, width, height),
        options,
    )
}

fn run(
    format: PixelFormat,
    page_order: ObjectMarkerOutOfCorePageOrder,
    include_contours: bool,
    width: u32,
    height: u32,
) -> (Vec<u32>, Vec<StitchedContourRing>, SourceState, SinkState) {
    run_with_watershed_shape(
        format,
        page_order,
        include_contours,
        width,
        height,
        None,
        None,
    )
}

fn run_with_watershed_shape(
    format: PixelFormat,
    page_order: ObjectMarkerOutOfCorePageOrder,
    include_contours: bool,
    width: u32,
    height: u32,
    watershed_page_shape: Option<ObjectMarkerWatershedPageShape>,
    source_pixels: Option<Vec<u8>>,
) -> (Vec<u32>, Vec<StitchedContourRing>, SourceState, SinkState) {
    let (graph, input, output) = graph(format, include_contours, width, height);
    let (mut source, source_state) = source(format, None, width, height);
    if let Some(source_pixels) = source_pixels {
        assert_eq!(source_pixels.len(), source.bytes.len());
        source.bytes = source_pixels;
    }
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(format, width, height),
        source,
        FixtureSink(sink_state.clone()),
        ObjectMarkerOutOfCoreOptions {
            watershed_page_shape,
            ..options(scratch.clone(), page_order)
        },
    )
    .expect("valid graph and quotas must construct the out-of-core session");

    loop {
        if matches!(
            session.poll_object_marker_out_of_core().unwrap(),
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. })
        ) {
            break;
        }
    }
    drop(session);
    let _ = std::fs::remove_dir_all(scratch);
    let mut sink = sink_state.lock().unwrap().clone();
    (
        sink.labels.take().unwrap(),
        std::mem::take(&mut sink.rings),
        source_state.lock().unwrap().clone(),
        sink,
    )
}

fn fragmented_islands_fixture(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for origin_y in (4..height.saturating_sub(5)).step_by(9) {
        for origin_x in (4..width.saturating_sub(5)).step_by(9) {
            for y in origin_y..origin_y + 5 {
                for x in origin_x..origin_x + 5 {
                    let offset = ((y * width + x) * 4) as usize;
                    pixels[offset..offset + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
    }
    pixels
}

fn fragmented_cell_fixture(width: u32, height: u32) -> Vec<u8> {
    let cell_width = (width / 12).max(8).min(width);
    let cell_height = (height / 8).max(8).min(height);
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            if !((x / cell_width + 2 * (y / cell_height)).is_multiple_of(3)) {
                let offset = ((y * width + x) * 4) as usize;
                pixels[offset..offset + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
    }
    pixels
}

fn run_whole_frame_with_contours(
    width: u32,
    height: u32,
    pixels: &[u8],
) -> (Vec<u32>, Vec<StitchedContourRing>) {
    use fluxen::GraphSession;

    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.to_vec()).unwrap();
    let output = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                threshold: 128,
                cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
                cleanup_radius: 1,
                include_contours: true,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap();
    let contours = output.contours.expect("contours are enabled");
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("contours", OutputResource::Buffer(contours.buffer))
            .with_buffer_range(fluxen::BufferRange::new(0, contours.byte_len)),
        OutputBinding::new("labels", OutputResource::Buffer(output.labels_and_status)),
    ])
    .unwrap();
    let mut session = GraphSession::new_outputs(graph, input, outputs, 1).unwrap_or_else(|error| {
        panic!("required GPU must construct whole-frame Object Marker: {error}")
    });
    let mut frame = descriptor(PixelFormat::Rgba8, width, height);
    frame.image = desc;
    session.submit_outputs(frame, pixels.to_vec()).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let mut values = batch.outputs.into_iter();
    let fluxen::GraphOutputValue::Buffer(edge_readback) = values.next().unwrap().value else {
        panic!("whole-frame contour output must be a buffer");
    };
    let fluxen::GraphOutputValue::Buffer(label_readback) = values.next().unwrap().value else {
        panic!("whole-frame label output must be a buffer");
    };
    let edge_words = edge_readback.into_u32s().unwrap();
    let label_words = label_readback.into_u32s().unwrap();
    assert_eq!(
        label_words.last(),
        Some(&0),
        "whole-frame watershed must converge"
    );
    let gpu_rings = contours.decode(&edge_words, Some(&label_words)).unwrap();
    let rings = gpu_rings
        .into_iter()
        .map(|ring| {
            let pixel = ring.cycle_id / 4;
            StitchedContourRing {
                cycle_id: ContourEdgeIdentity {
                    x: pixel % width,
                    y: pixel / width,
                    direction: (ring.cycle_id % 4) as u8,
                },
                vertices: ring
                    .vertices
                    .into_iter()
                    .map(|point| StitchedContourPoint {
                        x: point.x,
                        y: point.y,
                    })
                    .collect(),
                signed_area2: i128::from(ring.signed_area2),
                label: ring.label,
            }
        })
        .collect();
    (label_words, rings)
}

fn run_paged_frame_with_contours(
    width: u32,
    height: u32,
    pixels: &[u8],
) -> (Vec<u32>, Vec<StitchedContourRing>) {
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.to_vec()).unwrap();
    let output = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                threshold: 128,
                cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
                cleanup_radius: 1,
                include_contours: true,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap();
    let contours = output.contours.expect("contours are enabled");
    let scratch = scratch_directory();
    let options = ObjectMarkerPagedOptions {
        maximum_host_payload_bytes: u64::MAX,
        scratch_directory: scratch.clone(),
        maximum_scratch_payload_bytes: u64::MAX,
        maximum_gpu_payload_bytes: u64::MAX,
        maximum_transfer_staging_bytes: u64::MAX,
    };
    let mut session = GraphSession::new_object_marker_paged(graph, input, output, options)
        .unwrap_or_else(|error| panic!("required GPU must construct paged Object Marker: {error}"));
    let mut frame = descriptor(PixelFormat::Rgba8, width, height);
    frame.image = desc;
    session.submit_outputs(frame, pixels.to_vec()).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    drop(session);
    let _ = std::fs::remove_dir_all(scratch);
    let mut values = batch.outputs.into_iter();
    let fluxen::GraphOutputValue::Buffer(label_readback) = values.next().unwrap().value else {
        panic!("paged label output must be a buffer");
    };
    let fluxen::GraphOutputValue::Buffer(edge_readback) = values.next().unwrap().value else {
        panic!("paged contour output must be a buffer");
    };
    let edge_words = edge_readback.into_u32s().unwrap();
    let label_words = label_readback.into_u32s().unwrap();
    assert_eq!(
        label_words.last(),
        Some(&0),
        "paged watershed must converge"
    );
    let gpu_rings = contours.decode(&edge_words, Some(&label_words)).unwrap();
    let rings = gpu_rings
        .into_iter()
        .map(|ring| {
            let pixel = ring.cycle_id / 4;
            StitchedContourRing {
                cycle_id: fluxen::algorithms::ContourEdgeIdentity {
                    x: pixel % width,
                    y: pixel / width,
                    direction: (ring.cycle_id % 4) as u8,
                },
                vertices: ring
                    .vertices
                    .into_iter()
                    .map(|point| fluxen::algorithms::StitchedContourPoint {
                        x: point.x,
                        y: point.y,
                    })
                    .collect(),
                signed_area2: i128::from(ring.signed_area2),
                label: ring.label,
            }
        })
        .collect::<Vec<_>>();
    (label_words, rings)
}

#[test]
fn fragmented_islands_ooc_matches_whole_node_labels_and_contour_rings() {
    let (width, height) = (32, 24);
    let pixels = fragmented_islands_fixture(width, height);
    let (mut raw_source, _) = source(PixelFormat::Rgba8, None, width, height);
    raw_source.bytes = pixels.clone();

    let (graph, input, output) = graph(PixelFormat::Rgba8, true, width, height);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(PixelFormat::Rgba8, width, height),
        raw_source,
        FixtureSink(sink_state.clone()),
        options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::Reverse),
    )
    .expect("fragmented fixture must construct the OOC session");
    loop {
        if matches!(
            session.poll_object_marker_out_of_core().unwrap(),
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. })
        ) {
            break;
        }
    }
    drop(session);
    let _ = std::fs::remove_dir_all(scratch);
    let out_of_core = sink_state.lock().unwrap().clone();
    let ooc_labels = out_of_core.labels.expect("OOC labels must be committed");
    let ooc_rings = out_of_core.rings;
    assert_eq!(out_of_core.commits, 1);
    assert_eq!(out_of_core.aborts, 0);

    let (whole_labels, whole_rings) = run_whole_frame_with_contours(width, height, &pixels);
    assert_eq!(whole_labels.len(), (width * height + 1) as usize);
    assert_eq!(
        ooc_labels,
        whole_labels[..(width * height) as usize],
        "fragmented 32x24 OOC labels must match the whole-frame ObjectMarkerNode"
    );
    assert_eq!(
        ooc_rings, whole_rings,
        "fragmented 32x24 OOC contour rings must match the whole-frame ObjectMarkerNode"
    );
}

#[test]
fn fragmented_cell_pattern_ooc_matches_whole_node_labels_and_contour_rings() {
    let (width, height) = (32, 24);
    let pixels = fragmented_cell_fixture(width, height);
    let (mut raw_source, _) = source(PixelFormat::Rgba8, None, width, height);
    raw_source.bytes = pixels.clone();

    let (graph, input, output) = graph(PixelFormat::Rgba8, true, width, height);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(PixelFormat::Rgba8, width, height),
        raw_source,
        FixtureSink(sink_state.clone()),
        options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::Reverse),
    )
    .expect("benchmark fragmented-cell fixture must construct the OOC session");
    loop {
        if matches!(
            session.poll_object_marker_out_of_core().unwrap(),
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. })
        ) {
            break;
        }
    }
    drop(session);
    let _ = std::fs::remove_dir_all(scratch);
    let out_of_core = sink_state.lock().unwrap().clone();
    let ooc_labels = out_of_core.labels.expect("OOC labels must be committed");
    let ooc_rings = out_of_core.rings;
    assert_eq!(out_of_core.commits, 1);
    assert_eq!(out_of_core.aborts, 0);

    let (whole_labels, whole_rings) = run_whole_frame_with_contours(width, height, &pixels);
    assert_eq!(whole_labels.len(), (width * height + 1) as usize);
    let expected_labels = &whole_labels[..(width * height) as usize];
    let difference_count = ooc_labels
        .iter()
        .zip(expected_labels)
        .filter(|(actual, expected)| actual != expected)
        .count();
    let first_differences = ooc_labels
        .iter()
        .zip(expected_labels)
        .enumerate()
        .filter(|(_, (actual, expected))| actual != expected)
        .take(12)
        .map(|(index, (actual, expected))| {
            (
                index as u32 % width,
                index as u32 / width,
                *actual,
                *expected,
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        difference_count, 0,
        "benchmark 32x24 fragmented-cell labels differ from whole-frame ObjectMarkerNode at {difference_count} pixels; first (x, y, ooc, whole)={first_differences:?}"
    );
    assert_eq!(
        ooc_rings, whole_rings,
        "benchmark 32x24 fragmented-cell rings must match whole-frame ObjectMarkerNode"
    );
}

#[test]
fn fragmented_cell_pattern_paged_watershed_matches_whole_node() {
    let (width, height) = (32, 24);
    let pixels = fragmented_islands_fixture(width, height);
    let (whole_labels, whole_rings) = run_whole_frame_with_contours(width, height, &pixels);
    let (paged_labels, paged_rings) = run_paged_frame_with_contours(width, height, &pixels);

    assert_eq!(
        paged_labels, whole_labels,
        "paged watershed on resident upstream state must match the whole-frame node"
    );
    assert_eq!(
        paged_rings, whole_rings,
        "paged watershed contours must match the whole-frame node"
    );
}

fn worker_outputs(session: &GraphSession) -> GraphOutputs {
    GraphOutputs::try_new(vec![OutputBinding::new(
        "output",
        OutputResource::Texture(session.output_texture()),
    )])
    .unwrap()
}

fn assert_worker_retirement(mut session: GraphSession, scratch: PathBuf) {
    let pending = session.pending_len();
    let repeated = [
        session.poll_object_marker_out_of_core(),
        session.poll_object_marker_out_of_core(),
    ];
    let selection = session.select_outputs(worker_outputs(&session));
    let regions = session.set_output_readback_regions(&[]);
    let extent = session.output_descriptor().extent;
    let frame = descriptor(PixelFormat::Rgba8, extent.width, extent.height);
    let submit = session.submit(frame, vec![255; frame.image.byte_size().unwrap()]);
    let poll = session.poll_completed();
    let finish = session.finish();
    drop(session);
    let _ = std::fs::remove_dir_all(scratch);

    assert!(
        pending == 0 && repeated.iter().all(|result| matches!(result, Ok(None))),
        "after terminal delivery: pending={pending}, repeat polls={repeated:?}"
    );
    assert!(matches!(
        selection,
        Err(ProcessingSessionError::UnsupportedCapability {
            capability: SessionCapability::SelectableOutputs
        })
    ));
    for result in [submit, poll.map(drop), finish.map(drop), regions] {
        assert!(matches!(
            result,
            Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::OutOfCoreObjectMarker
            })
        ));
    }
}

#[test]
fn single_foreground_pixel_matches_independent_label_and_cell_ring_reference() {
    let format = PixelFormat::Rgba8;
    let width = 1;
    let height = 1;
    let (graph, input, output) = graph(format, true, width, height);
    let (mut source, source_state) = source(format, None, width, height);
    source.bytes.fill(u8::MAX);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(format, width, height),
        source,
        FixtureSink(sink_state.clone()),
        options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor),
    )
    .expect("one foreground pixel is a valid Object Marker input");

    assert_eq!(session.adapter_identity(), None);
    assert_eq!(session.known_idle_pool_payload_bytes(), 0);
    for result in [
        session.set_idle_pool_budget_bytes(Some(0)),
        session.known_payload_estimate().map(drop),
    ] {
        assert!(matches!(
            result,
            Err(ProcessingSessionError::UnsupportedCapability {
                capability: SessionCapability::OutOfCoreObjectMarker
            })
        ));
    }
    assert_eq!(session.pending_len(), 1);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while sink_state.lock().unwrap().commits == 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for commit"
        );
        std::thread::yield_now();
    }
    assert_eq!(
        session.pending_len(),
        1,
        "unread completion occupies capacity"
    );
    for result in [
        session.select_outputs(worker_outputs(&session)),
        session.set_output_readback_regions(&[]),
    ] {
        assert!(matches!(
            result,
            Err(ProcessingSessionError::SessionBusy { pending: 1 })
        ));
    }
    loop {
        if let Some(ObjectMarkerOutOfCoreEvent::Complete {
            label_pages,
            contour_rings,
        }) = session.poll_object_marker_out_of_core().unwrap()
        {
            assert_eq!((label_pages, contour_rings), (1, 1));
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for completion"
        );
        std::thread::yield_now();
    }
    let sink = sink_state.lock().unwrap().clone();

    // Independent 1x1 reference: clamped 3x3 opening preserves the only foreground sample;
    // its distance is infinite because the image contains no background sample, so that sole
    // pixel is the unique peak and canonical marker 1 becomes watershed label 2.
    assert_eq!(sink.labels, Some(vec![2]));
    assert_eq!(
        sink.rings,
        vec![StitchedContourRing {
            cycle_id: fluxen::algorithms::ContourEdgeIdentity {
                x: 0,
                y: 0,
                direction: 0,
            },
            vertices: vec![
                fluxen::algorithms::StitchedContourPoint { x: 0, y: 0 },
                fluxen::algorithms::StitchedContourPoint { x: 1, y: 0 },
                fluxen::algorithms::StitchedContourPoint { x: 1, y: 1 },
                fluxen::algorithms::StitchedContourPoint { x: 0, y: 1 },
            ],
            signed_area2: 2,
            label: Some(2),
        }]
    );
    assert_eq!(source_state.lock().unwrap().reads, vec![0]);
    assert_eq!(sink.written_pages, vec![0]);
    assert_eq!(sink.begins, 1);
    assert_eq!(sink.commits, 1);
    assert_eq!(sink.aborts, 0);
    assert_eq!(
        sink.ring_write_calls, 1,
        "the ring is delivered once to the sink"
    );
    assert_worker_retirement(session, scratch);
}

#[test]
fn rectangle_crossing_page_seams_matches_independent_whole_frame_labels_and_ring() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (mut source, source_state) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut source, RECTANGLE);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let page_width = 8;
    let page_height = 8;
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        options_with_shape(
            scratch.clone(),
            ObjectMarkerOutOfCorePageOrder::RowMajor,
            page_width,
            page_height,
        ),
    )
    .expect("the cross-page rectangular object must be a valid input");

    loop {
        if matches!(
            session.poll_object_marker_out_of_core().unwrap(),
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. })
        ) {
            break;
        }
    }
    drop(session);
    let _ = std::fs::remove_dir_all(scratch);
    let sink = sink_state.lock().unwrap().clone();

    let (expected_labels, object_label) = rectangle_cpu_reference(WIDTH, HEIGHT, RECTANGLE);
    assert_eq!(sink.labels, Some(expected_labels));
    let [left, top, right, bottom] = RECTANGLE;
    assert_eq!(
        sink.rings,
        vec![StitchedContourRing {
            cycle_id: fluxen::algorithms::ContourEdgeIdentity {
                x: left,
                y: top,
                direction: 0,
            },
            vertices: vec![
                fluxen::algorithms::StitchedContourPoint { x: left, y: top },
                fluxen::algorithms::StitchedContourPoint { x: right, y: top },
                fluxen::algorithms::StitchedContourPoint {
                    x: right,
                    y: bottom
                },
                fluxen::algorithms::StitchedContourPoint { x: left, y: bottom },
            ],
            signed_area2: i128::from(2 * (right - left) * (bottom - top)),
            label: Some(object_label),
        }]
    );
    assert_eq!(
        source_state.lock().unwrap().reads,
        (0..15).collect::<Vec<_>>(),
        "the 20x10 component crosses four page seams and raw pages are read once"
    );
    assert_eq!(sink.written_pages, (0..15).collect::<Vec<_>>());
    assert_eq!(sink.ring_write_calls, 1);
    assert_eq!(sink.commits, 1);
    assert_eq!(sink.aborts, 0);
}

#[test]
fn graph_session_processes_raw_pages_to_final_labels_and_optional_contours() {
    for format in [
        PixelFormat::Rgba8,
        PixelFormat::Rgba16,
        PixelFormat::Rgba16Float,
        PixelFormat::Rgba32Float,
    ] {
        for (order, expected_page_order) in [
            (
                ObjectMarkerOutOfCorePageOrder::RowMajor,
                vec![0, 1, 2, 3, 4, 5],
            ),
            (
                ObjectMarkerOutOfCorePageOrder::Reverse,
                vec![5, 4, 3, 2, 1, 0],
            ),
        ] {
            let (labels, rings, source_state, sink_state) = run(format, order, true, WIDTH, HEIGHT);
            let independent_labels = vec![1; WIDTH as usize * HEIGHT as usize];
            assert_eq!(
                labels, independent_labels,
                "all-zero RGBA must be background ({format:?})"
            );
            assert!(
                rings.is_empty(),
                "an all-background image has no contour rings"
            );
            assert_eq!(
                source_state.reads, expected_page_order,
                "source pages read once in declared order"
            );
            assert_eq!(
                sink_state.written_pages,
                vec![0, 1, 2, 3, 4, 5],
                "sink pages are always row-major"
            );
            assert_eq!(sink_state.begins, 1);
            assert_eq!(sink_state.commits, 1);
            assert_eq!(sink_state.aborts, 0);
        }
    }
}

#[test]
fn one_page_watershed_generations_use_host_memory_instead_of_scratch_files() {
    let (graph, input, output) = graph(PixelFormat::Rgba8, false, WIDTH, HEIGHT);
    let (source, _) = source(PixelFormat::Rgba8, None, WIDTH, HEIGHT);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let counts = ScratchIoByteCounts::default();
    let mut session_options = options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor);
    session_options.scratch_io_counts = Some(counts.clone());
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(PixelFormat::Rgba8, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state),
        session_options,
    )
    .unwrap();
    loop {
        if matches!(
            session.poll_object_marker_out_of_core().unwrap(),
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. })
        ) {
            break;
        }
    }
    assert_eq!(counts.bytes_read(), 42_373);
    assert_eq!(
        counts.bytes_written(),
        35_343,
        "zero-filled statistics scratch omits the former 12-byte-per-pixel prefill"
    );
    drop(session);
    let _ = std::fs::remove_dir_all(scratch);
}

#[test]
fn custom_watershed_page_shape_runs_through_the_facade_with_exact_labels() {
    let pixels = [0_u8, 0, 0, 255].repeat((WIDTH * HEIGHT) as usize);
    let mut rectangle_pixels = FixtureSource {
        bytes: pixels,
        format: PixelFormat::Rgba8,
        width: WIDTH,
        fail_at: None,
        short_at: None,
        panic_at: None,
        state: Arc::new(Mutex::new(SourceState::default())),
    };
    set_white_rectangle(&mut rectangle_pixels, RECTANGLE);
    let (labels, rings, source_state, sink_state) = run_with_watershed_shape(
        PixelFormat::Rgba8,
        ObjectMarkerOutOfCorePageOrder::Reverse,
        true,
        WIDTH,
        HEIGHT,
        Some(ObjectMarkerWatershedPageShape::new(16, 32)),
        Some(rectangle_pixels.bytes),
    );
    let (expected_labels, object_label) = rectangle_cpu_reference(WIDTH, HEIGHT, RECTANGLE);
    assert_eq!(labels, expected_labels);
    let [left, top, right, bottom] = RECTANGLE;
    assert_eq!(
        rings,
        vec![StitchedContourRing {
            cycle_id: ContourEdgeIdentity {
                x: left,
                y: top,
                direction: 0,
            },
            vertices: vec![
                StitchedContourPoint { x: left, y: top },
                StitchedContourPoint { x: right, y: top },
                StitchedContourPoint {
                    x: right,
                    y: bottom,
                },
                StitchedContourPoint { x: left, y: bottom },
            ],
            signed_area2: i128::from(2 * (right - left) * (bottom - top)),
            label: Some(object_label),
        }]
    );
    assert_eq!(source_state.reads, [5, 4, 3, 2, 1, 0]);
    assert_eq!(sink_state.commits, 1);
    assert_eq!(sink_state.aborts, 0);
}

#[test]
fn maximum_watershed_page_extent_crosses_a_seam_with_exact_ooc_labels_and_ring() {
    let (width, height) = (2051, 17);
    let rectangle = [2040, 3, 2050, 14];
    let mut source = source(PixelFormat::Rgba8, None, width, height).0;
    set_white_rectangle(&mut source, rectangle);

    let scratch = scratch_directory();
    let mut session_options = options_with_shape(
        scratch.clone(),
        ObjectMarkerOutOfCorePageOrder::Reverse,
        512,
        32,
    );
    session_options.watershed_page_shape = Some(ObjectMarkerWatershedPageShape::new(2048, height));
    session_options.maximum_scratch_payload_bytes = u64::MAX;
    session_options.maximum_host_payload_bytes = u64::MAX;
    session_options.maximum_gpu_payload_bytes = u64::MAX;
    session_options.maximum_transfer_staging_bytes = u64::MAX;
    session_options.maximum_contour_scratch_bytes = u64::MAX;
    session_options.maximum_contour_result_bytes = u64::MAX;
    session_options.maximum_total_known_payload_bytes = u64::MAX;
    let estimate = preflight_for(width, height, session_options.clone()).unwrap();
    session_options.maximum_scratch_payload_bytes = estimate.scratch_bytes;
    session_options.maximum_host_payload_bytes = estimate.host_bytes;
    session_options.maximum_gpu_payload_bytes = estimate.gpu_bytes;
    session_options.maximum_transfer_staging_bytes = estimate.transfer_staging_bytes;
    session_options.maximum_contour_scratch_bytes = estimate.contour_scratch_bytes;
    session_options.maximum_contour_result_bytes = estimate.contour_result_bytes;
    session_options.maximum_total_known_payload_bytes = estimate.total_known_payload_bytes;

    let counts = ScratchIoByteCounts::default();
    session_options.scratch_io_counts = Some(counts.clone());
    let (graph, input, output) = graph(PixelFormat::Rgba8, true, width, height);
    let source_state = source.state.clone();
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(PixelFormat::Rgba8, width, height),
        source,
        FixtureSink(sink_state.clone()),
        session_options,
    )
    .unwrap();

    loop {
        if matches!(
            session.poll_object_marker_out_of_core().unwrap(),
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. })
        ) {
            break;
        }
    }
    drop(session);

    let (expected_labels, object_label) = rectangle_cpu_reference(width, height, rectangle);
    let sink = sink_state.lock().unwrap().clone();
    assert_eq!(sink.labels.as_deref(), Some(expected_labels.as_slice()));
    assert_eq!(sink.commits, 1);
    assert_eq!(sink.aborts, 0);
    assert_eq!(sink.written_pages, [0, 1, 2, 3, 4]);
    assert_eq!(source_state.lock().unwrap().reads, [4, 3, 2, 1, 0]);
    assert_eq!(
        sink.rings,
        vec![StitchedContourRing {
            cycle_id: ContourEdgeIdentity {
                x: rectangle[0],
                y: rectangle[1],
                direction: 0,
            },
            vertices: vec![
                StitchedContourPoint {
                    x: rectangle[0],
                    y: rectangle[1],
                },
                StitchedContourPoint {
                    x: rectangle[2],
                    y: rectangle[1],
                },
                StitchedContourPoint {
                    x: rectangle[2],
                    y: rectangle[3],
                },
                StitchedContourPoint {
                    x: rectangle[0],
                    y: rectangle[3],
                },
            ],
            signed_area2: i128::from(
                2 * (rectangle[2] - rectangle[0]) * (rectangle[3] - rectangle[1]),
            ),
            label: Some(object_label),
        }]
    );
    assert!(counts.bytes_read() > 0);
    assert!(counts.bytes_written() > 0);
    let _ = std::fs::remove_dir_all(scratch);
}

#[test]
fn disabling_contours_never_calls_the_ring_sink() {
    let (_, rings, _, sink_state) = run(
        PixelFormat::Rgba8,
        ObjectMarkerOutOfCorePageOrder::RowMajor,
        false,
        WIDTH,
        HEIGHT,
    );
    assert!(rings.is_empty());
    assert_eq!(sink_state.ring_write_calls, 0);
    assert_eq!(sink_state.commits, 1);
    assert_eq!(sink_state.aborts, 0);
}

#[test]
fn preflight_rejection_has_no_source_sink_or_scratch_side_effects() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (source, source_state) = source(format, None, WIDTH, HEIGHT);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let mut under_budget = options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor);
    under_budget.maximum_total_known_payload_bytes = 0;

    let result = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        under_budget,
    );

    assert!(
        matches!(
            result,
            Err(ObjectMarkerOutOfCoreSessionError::BudgetExceeded {
                kind: ObjectMarkerOutOfCoreBudgetKind::AggregateKnownPayload,
                required_bytes,
                maximum_bytes: 0,
            }) if required_bytes > 0
        ),
        "zero aggregate known-payload budget must fail with its typed preflight error"
    );
    assert!(source_state.lock().unwrap().reads.is_empty());
    let state = sink_state.lock().unwrap();
    assert_eq!(state.begins, 0);
    assert_eq!(state.commits, 0);
    assert_eq!(state.aborts, 0);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir_all(scratch).unwrap();
}

#[test]
fn custom_watershed_shape_changes_scratch_quota_and_preserves_auto_route_peak() {
    let scratch = scratch_directory();
    let configured = ObjectMarkerOutOfCoreOptions {
        watershed_page_shape: Some(ObjectMarkerWatershedPageShape::new(64, 32)),
        maximum_scratch_payload_bytes: u64::MAX,
        maximum_host_payload_bytes: u64::MAX,
        maximum_gpu_payload_bytes: u64::MAX,
        maximum_transfer_staging_bytes: u64::MAX,
        maximum_contour_scratch_bytes: u64::MAX,
        maximum_contour_result_bytes: u64::MAX,
        maximum_total_known_payload_bytes: u64::MAX,
        ..options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor)
    };
    let estimate = preflight_for(1920, 1080, configured.clone()).unwrap();
    let default_estimate = preflight_for(
        1920,
        1080,
        ObjectMarkerOutOfCoreOptions {
            watershed_page_shape: None,
            ..configured.clone()
        },
    )
    .unwrap();
    assert_eq!(estimate.gpu_bytes, default_estimate.gpu_bytes);
    assert_ne!(estimate.scratch_bytes, default_estimate.scratch_bytes);
    assert!(estimate.host_bytes > 0);
    assert_eq!(
        estimate.transfer_staging_bytes,
        default_estimate.transfer_staging_bytes
    );
    let exact_budget = ObjectMarkerOutOfCoreOptions {
        maximum_scratch_payload_bytes: estimate.scratch_bytes,
        maximum_host_payload_bytes: estimate.host_bytes,
        maximum_gpu_payload_bytes: estimate.gpu_bytes,
        maximum_transfer_staging_bytes: estimate.transfer_staging_bytes,
        maximum_contour_scratch_bytes: estimate.contour_scratch_bytes,
        maximum_contour_result_bytes: estimate.contour_result_bytes,
        maximum_total_known_payload_bytes: estimate.total_known_payload_bytes,
        ..configured.clone()
    };
    assert_eq!(preflight_for(1920, 1080, exact_budget).unwrap(), estimate);

    for (kind, required_bytes) in [
        (
            ObjectMarkerOutOfCoreBudgetKind::HostWorkingSet,
            estimate.host_bytes,
        ),
        (
            ObjectMarkerOutOfCoreBudgetKind::GpuPayload,
            estimate.gpu_bytes,
        ),
        (
            ObjectMarkerOutOfCoreBudgetKind::TransferStaging,
            estimate.transfer_staging_bytes,
        ),
    ] {
        let mut under_budget = configured.clone();
        let quota = required_bytes - 1;
        match kind {
            ObjectMarkerOutOfCoreBudgetKind::HostWorkingSet => {
                under_budget.maximum_host_payload_bytes = quota;
            }
            ObjectMarkerOutOfCoreBudgetKind::GpuPayload => {
                under_budget.maximum_gpu_payload_bytes = quota;
            }
            ObjectMarkerOutOfCoreBudgetKind::TransferStaging => {
                under_budget.maximum_transfer_staging_bytes = quota;
            }
            _ => unreachable!("only selected-shape quotas are covered here"),
        }
        let under_budget_result = preflight_for(1920, 1080, under_budget);
        match kind {
            ObjectMarkerOutOfCoreBudgetKind::HostWorkingSet => assert!(matches!(
                under_budget_result,
                Err(ObjectMarkerOutOfCoreSessionError::BudgetExceeded {
                    kind: rejected_kind,
                    required_bytes: rejected_bytes,
                    maximum_bytes,
                }) if rejected_kind == kind
                    && rejected_bytes == required_bytes
                    && maximum_bytes == quota
            )),
            ObjectMarkerOutOfCoreBudgetKind::GpuPayload
            | ObjectMarkerOutOfCoreBudgetKind::TransferStaging => {
                let fallback =
                    under_budget_result.expect("paged route must fit the lowered route quota");
                assert!(fallback.gpu_bytes < estimate.gpu_bytes);
                assert!(fallback.transfer_staging_bytes < estimate.transfer_staging_bytes);
                assert!(
                    fallback.gpu_bytes <= quota
                        || kind != ObjectMarkerOutOfCoreBudgetKind::GpuPayload
                );
                assert!(
                    fallback.transfer_staging_bytes <= quota
                        || kind != ObjectMarkerOutOfCoreBudgetKind::TransferStaging
                );
            }
            _ => unreachable!("only selected-shape quotas are covered here"),
        }
    }
    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn facade_preserves_typed_watershed_failure_and_error_source() {
    let error = ObjectMarkerOutOfCoreSessionError::from(
        fluxen::graph::ObjectWatershedPagedSessionError::GenerationExhausted { limit: 7 },
    );
    assert!(matches!(
        &error,
        ObjectMarkerOutOfCoreSessionError::Watershed(error)
            if matches!(
                **error,
                fluxen::graph::ObjectWatershedPagedSessionError::GenerationExhausted {
                    limit: 7
                }
            )
    ));
    assert!(std::error::Error::source(&error).is_some());
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn frontier_candidate_ooc_session_matches_independent_rectangle_reference() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (mut source, source_state) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut source, RECTANGLE);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let options = ObjectMarkerOutOfCoreOptions {
        watershed_page_shape: Some(ObjectMarkerWatershedPageShape::new(16, 16)),
        ..options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor)
    };
    let mut session = GraphSession::new_object_marker_out_of_core_frontier_candidate(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        options,
    )
    .expect("the feature-gated frontier candidate should pass OOC preflight");

    loop {
        if matches!(
            session.poll_object_marker_out_of_core().unwrap(),
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. })
        ) {
            break;
        }
    }

    let sink = sink_state.lock().unwrap().clone();
    let (expected_labels, object_label) = rectangle_cpu_reference(WIDTH, HEIGHT, RECTANGLE);
    assert_eq!(sink.labels, Some(expected_labels));
    let [left, top, right, bottom] = RECTANGLE;
    assert_eq!(
        sink.rings,
        vec![StitchedContourRing {
            cycle_id: ContourEdgeIdentity {
                x: left,
                y: top,
                direction: 0,
            },
            vertices: vec![
                StitchedContourPoint { x: left, y: top },
                StitchedContourPoint { x: right, y: top },
                StitchedContourPoint {
                    x: right,
                    y: bottom,
                },
                StitchedContourPoint { x: left, y: bottom },
            ],
            signed_area2: i128::from(2 * (right - left) * (bottom - top)),
            label: Some(object_label),
        }]
    );
    assert_eq!(source_state.lock().unwrap().reads, vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(sink.written_pages, vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(sink.begins, 1);
    assert_eq!(sink.commits, 1);
    assert_eq!(sink.aborts, 0);
    assert_eq!(
        std::fs::read_dir(&scratch).unwrap().count(),
        0,
        "successful candidate publication must retire its scratch store"
    );
    drop(session);
    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn resident_jacobi_candidate_matches_independent_rectangle_reference() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (mut source, source_state) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut source, RECTANGLE);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let options = options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor);
    let mut session = GraphSession::new_object_marker_out_of_core_resident_candidate(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        options,
    )
    .expect("resident Jacobi candidate should pass complete OOC preflight");

    loop {
        if matches!(
            session.poll_object_marker_out_of_core().unwrap(),
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. })
        ) {
            break;
        }
    }

    let sink = sink_state.lock().unwrap().clone();
    let (expected_labels, object_label) = rectangle_cpu_reference(WIDTH, HEIGHT, RECTANGLE);
    assert_eq!(sink.labels, Some(expected_labels));
    let [left, top, right, bottom] = RECTANGLE;
    assert_eq!(
        sink.rings,
        vec![StitchedContourRing {
            cycle_id: ContourEdgeIdentity {
                x: left,
                y: top,
                direction: 0,
            },
            vertices: vec![
                StitchedContourPoint { x: left, y: top },
                StitchedContourPoint { x: right, y: top },
                StitchedContourPoint {
                    x: right,
                    y: bottom,
                },
                StitchedContourPoint { x: left, y: bottom },
            ],
            signed_area2: i128::from(2 * (right - left) * (bottom - top)),
            label: Some(object_label),
        }],
        "resident Jacobi candidate must emit the exact independent rectangle contour ring"
    );
    assert_eq!(source_state.lock().unwrap().reads, vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(sink.begins, 1);
    assert_eq!(sink.commits, 1);
    assert_eq!(sink.aborts, 0);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    drop(session);
    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn resident_candidate_with_one_shot_source_matches_rectangle_oracle_and_commits_once() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (mut fixture_source, _) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut fixture_source, RECTANGLE);
    let source_state = Arc::new(Mutex::new(OneShotSourceState::default()));
    let source = OneShotFixtureSource {
        inner: fixture_source,
        state: source_state.clone(),
    };
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core_resident_candidate(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor),
    )
    .expect("resident candidate should accept a one-shot page source");

    loop {
        if matches!(
            session.poll_object_marker_out_of_core().unwrap(),
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. })
        ) {
            break;
        }
    }

    let sink = sink_state.lock().unwrap().clone();
    let (expected_labels, object_label) = rectangle_cpu_reference(WIDTH, HEIGHT, RECTANGLE);
    assert_eq!(sink.labels, Some(expected_labels));
    let [left, top, right, bottom] = RECTANGLE;
    assert_eq!(
        sink.rings,
        vec![StitchedContourRing {
            cycle_id: ContourEdgeIdentity {
                x: left,
                y: top,
                direction: 0,
            },
            vertices: vec![
                StitchedContourPoint { x: left, y: top },
                StitchedContourPoint { x: right, y: top },
                StitchedContourPoint {
                    x: right,
                    y: bottom,
                },
                StitchedContourPoint { x: left, y: bottom },
            ],
            signed_area2: i128::from(2 * (right - left) * (bottom - top)),
            label: Some(object_label),
        }]
    );
    assert_eq!(
        source_state.lock().unwrap().requests,
        vec![0, 1, 2, 3, 4, 5]
    );
    assert_eq!(sink.written_pages, vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(sink.begins, 1);
    assert_eq!(sink.commits, 1);
    assert_eq!(sink.aborts, 0);
    drop(session);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn automatic_full_frame_hybrid_selects_sparse_default_configuration() {
    const WIDTH: u32 = 3840;
    const HEIGHT: u32 = 2160;
    const RECTANGLE: [u32; 4] = [200, 200, 600, 600];

    let format = PixelFormat::Rgba8;
    let descriptor = descriptor(format, WIDTH, HEIGHT);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor.image).unwrap();
    let output = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig::default(),
        ))
        .unwrap();
    let (mut fixture_source, _) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut fixture_source, RECTANGLE);
    let source_state = Arc::new(Mutex::new(OneShotSourceState::default()));
    let source = OneShotFixtureSource {
        inner: fixture_source,
        state: source_state.clone(),
    };
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let mut session_options = options_with_shape(
        scratch.clone(),
        ObjectMarkerOutOfCorePageOrder::RowMajor,
        480,
        64,
    );
    session_options.watershed_page_shape = Some(ObjectMarkerWatershedPageShape::new(2048, 2048));
    session_options.maximum_scratch_payload_bytes = u64::MAX;
    session_options.maximum_host_payload_bytes = u64::MAX;
    session_options.maximum_gpu_payload_bytes = u64::MAX;
    session_options.maximum_transfer_staging_bytes = u64::MAX;
    session_options.maximum_contour_scratch_bytes = u64::MAX;
    session_options.maximum_contour_result_bytes = u64::MAX;
    session_options.maximum_total_known_payload_bytes = u64::MAX;
    session_options.scratch_io_counts = Some(fluxen::algorithms::ScratchIoByteCounts::default());
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor,
        source,
        FixtureSink(sink_state.clone()),
        session_options,
    )
    .expect("measured sparse default input must pass Object Marker preflight");

    let mut phases = Vec::new();
    loop {
        match session.poll_object_marker_out_of_core().unwrap() {
            Some(ObjectMarkerOutOfCoreEvent::Progress { phase, .. }) => {
                if phases.last() != Some(&phase) {
                    phases.push(phase);
                }
            }
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. }) => break,
            None => std::thread::yield_now(),
        }
    }

    let sink = sink_state.lock().unwrap().clone();
    let labels = sink
        .labels
        .expect("the accepted hybrid route must publish labels");
    assert_eq!(labels.len(), (WIDTH * HEIGHT) as usize);
    let mut object_label = None;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let label = labels[(y * WIDTH + x) as usize];
            let inside_rectangle = (RECTANGLE[0]..RECTANGLE[2]).contains(&x)
                && (RECTANGLE[1]..RECTANGLE[3]).contains(&y);
            let trimmed_corner = [
                (RECTANGLE[0], RECTANGLE[1]),
                (RECTANGLE[2] - 1, RECTANGLE[1]),
                (RECTANGLE[0], RECTANGLE[3] - 1),
                (RECTANGLE[2] - 1, RECTANGLE[3] - 1),
            ]
            .contains(&(x, y));
            if inside_rectangle && !trimmed_corner {
                assert!(
                    label > 1,
                    "foreground pixel ({x}, {y}) must have an object label"
                );
                if let Some(expected) = object_label {
                    assert_eq!(label, expected, "the single rectangle has one marker label");
                } else {
                    object_label = Some(label);
                }
            } else {
                assert_eq!(label, 1, "background pixel ({x}, {y}) must retain label 1");
            }
        }
    }
    let object_label = object_label.expect("the fixture contains foreground");
    assert_eq!(
        sink.rings,
        vec![StitchedContourRing {
            cycle_id: ContourEdgeIdentity {
                x: RECTANGLE[0] + 1,
                y: RECTANGLE[1],
                direction: 0,
            },
            vertices: vec![
                StitchedContourPoint {
                    x: RECTANGLE[0] + 1,
                    y: RECTANGLE[1],
                },
                StitchedContourPoint {
                    x: RECTANGLE[2] - 1,
                    y: RECTANGLE[1],
                },
                StitchedContourPoint {
                    x: RECTANGLE[2] - 1,
                    y: RECTANGLE[1] + 1,
                },
                StitchedContourPoint {
                    x: RECTANGLE[2],
                    y: RECTANGLE[1] + 1,
                },
                StitchedContourPoint {
                    x: RECTANGLE[2],
                    y: RECTANGLE[3] - 1,
                },
                StitchedContourPoint {
                    x: RECTANGLE[2] - 1,
                    y: RECTANGLE[3] - 1,
                },
                StitchedContourPoint {
                    x: RECTANGLE[2] - 1,
                    y: RECTANGLE[3],
                },
                StitchedContourPoint {
                    x: RECTANGLE[0] + 1,
                    y: RECTANGLE[3],
                },
                StitchedContourPoint {
                    x: RECTANGLE[0] + 1,
                    y: RECTANGLE[3] - 1,
                },
                StitchedContourPoint {
                    x: RECTANGLE[0],
                    y: RECTANGLE[3] - 1,
                },
                StitchedContourPoint {
                    x: RECTANGLE[0],
                    y: RECTANGLE[1] + 1,
                },
                StitchedContourPoint {
                    x: RECTANGLE[0] + 1,
                    y: RECTANGLE[1] + 1,
                },
            ],
            signed_area2: 319_992,
            label: Some(object_label),
        }],
        "automatic hybrid route must emit the exact contour ring after default ellipse opening"
    );
    assert!(phases.contains(&ObjectMarkerOutOfCorePhase::Watershed));
    assert!(
        !phases.contains(&ObjectMarkerOutOfCorePhase::Distance),
        "sparse selector match must skip OOC preprocessing; phases were {phases:?}"
    );
    assert_eq!(
        source_state.lock().unwrap().requests,
        (0..272).collect::<Vec<_>>()
    );
    assert_eq!(sink.begins, 1);
    assert_eq!(sink.commits, 1);
    assert_eq!(sink.aborts, 0);
    drop(session);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn automatic_full_frame_hybrid_selects_measured_1080p_sparse_configuration() {
    const WIDTH: u32 = 1920;
    const HEIGHT: u32 = 1080;
    const RECTANGLE: [u32; 4] = [200, 200, 600, 600];

    let format = PixelFormat::Rgba8;
    let descriptor = descriptor(format, WIDTH, HEIGHT);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor.image).unwrap();
    let output = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig::default(),
        ))
        .unwrap();
    let (mut fixture_source, _) = source(format, None, WIDTH, HEIGHT);
    for y in RECTANGLE[1]..RECTANGLE[3] {
        for x in RECTANGLE[0]..RECTANGLE[2] {
            let pixel = (y * WIDTH + x) as usize * 4;
            fixture_source.bytes[pixel..pixel + 4].copy_from_slice(&[0, 179, 0, 255]);
        }
    }
    let source_state = Arc::new(Mutex::new(OneShotSourceState::default()));
    let source = OneShotFixtureSource {
        inner: fixture_source,
        state: source_state.clone(),
    };
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let mut session_options = options_with_shape(
        scratch.clone(),
        ObjectMarkerOutOfCorePageOrder::RowMajor,
        480,
        64,
    );
    session_options.watershed_page_shape = Some(ObjectMarkerWatershedPageShape::new(WIDTH, HEIGHT));
    session_options.maximum_scratch_payload_bytes = u64::MAX;
    session_options.maximum_host_payload_bytes = u64::MAX;
    session_options.maximum_gpu_payload_bytes = u64::MAX;
    session_options.maximum_transfer_staging_bytes = u64::MAX;
    session_options.maximum_contour_scratch_bytes = u64::MAX;
    session_options.maximum_contour_result_bytes = u64::MAX;
    session_options.maximum_total_known_payload_bytes = u64::MAX;
    session_options.scratch_io_counts = Some(ScratchIoByteCounts::default());
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor,
        source,
        FixtureSink(sink_state.clone()),
        session_options,
    )
    .expect("measured 1080p sparse input must pass Object Marker preflight");

    let mut phases = Vec::new();
    loop {
        match session.poll_object_marker_out_of_core().unwrap() {
            Some(ObjectMarkerOutOfCoreEvent::Progress { phase, .. }) => {
                if phases.last() != Some(&phase) {
                    phases.push(phase);
                }
            }
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. }) => break,
            None => std::thread::yield_now(),
        }
    }

    let sink = sink_state.lock().unwrap().clone();
    assert!(phases.contains(&ObjectMarkerOutOfCorePhase::Watershed));
    assert!(
        !phases.contains(&ObjectMarkerOutOfCorePhase::Distance),
        "the admitted sparse profile must skip OOC preprocessing; phases were {phases:?}"
    );
    let mut expected_labels = vec![1; (WIDTH * HEIGHT) as usize];
    for y in RECTANGLE[1]..RECTANGLE[3] {
        for x in RECTANGLE[0]..RECTANGLE[2] {
            if ![
                (RECTANGLE[0], RECTANGLE[1]),
                (RECTANGLE[2] - 1, RECTANGLE[1]),
                (RECTANGLE[0], RECTANGLE[3] - 1),
                (RECTANGLE[2] - 1, RECTANGLE[3] - 1),
            ]
            .contains(&(x, y))
            {
                expected_labels[(y * WIDTH + x) as usize] = 2;
            }
        }
    }
    let actual_labels = sink
        .labels
        .expect("the session must commit Object Marker labels");
    let mut object_labels = actual_labels
        .iter()
        .copied()
        .filter(|&label| label != 1)
        .collect::<Vec<_>>();
    object_labels.sort_unstable();
    object_labels.dedup();
    assert_eq!(object_labels.len(), 1, "the rectangle must form one basin");
    let object_label = object_labels[0];
    let normalized_labels = actual_labels
        .iter()
        .map(|&label| if label == 1 { 1 } else { 2 })
        .collect::<Vec<_>>();
    assert_eq!(normalized_labels, expected_labels);
    let point = |x, y| StitchedContourPoint { x, y };
    assert_eq!(
        sink.rings,
        vec![StitchedContourRing {
            cycle_id: ContourEdgeIdentity {
                x: RECTANGLE[0] + 1,
                y: RECTANGLE[1],
                direction: 0,
            },
            vertices: vec![
                point(RECTANGLE[0] + 1, RECTANGLE[1]),
                point(RECTANGLE[2] - 1, RECTANGLE[1]),
                point(RECTANGLE[2] - 1, RECTANGLE[1] + 1),
                point(RECTANGLE[2], RECTANGLE[1] + 1),
                point(RECTANGLE[2], RECTANGLE[3] - 1),
                point(RECTANGLE[2] - 1, RECTANGLE[3] - 1),
                point(RECTANGLE[2] - 1, RECTANGLE[3]),
                point(RECTANGLE[0] + 1, RECTANGLE[3]),
                point(RECTANGLE[0] + 1, RECTANGLE[3] - 1),
                point(RECTANGLE[0], RECTANGLE[3] - 1),
                point(RECTANGLE[0], RECTANGLE[1] + 1),
                point(RECTANGLE[0] + 1, RECTANGLE[1] + 1),
            ],
            signed_area2: 319_992,
            label: Some(object_label),
        }]
    );
    assert_eq!(
        source_state.lock().unwrap().requests,
        (0..68).collect::<Vec<_>>()
    );
    assert_eq!(sink.begins, 1);
    assert_eq!(sink.commits, 1);
    assert_eq!(sink.aborts, 0);
    drop(session);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn full_frame_hybrid_candidate_matches_rectangle_oracle_with_one_shot_source() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (mut fixture_source, _) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut fixture_source, RECTANGLE);
    let source_state = Arc::new(Mutex::new(OneShotSourceState::default()));
    let source = OneShotFixtureSource {
        inner: fixture_source,
        state: source_state.clone(),
    };
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let mut session =
        GraphSession::new_object_marker_out_of_core_full_frame_hybrid_candidate_for_test(
            graph,
            input,
            output,
            descriptor(format, WIDTH, HEIGHT),
            source,
            FixtureSink(sink_state.clone()),
            options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor),
        )
        .expect("full-frame hybrid candidate should pass complete OOC preflight");

    let mut phases = Vec::new();
    loop {
        match session.poll_object_marker_out_of_core().unwrap() {
            Some(ObjectMarkerOutOfCoreEvent::Progress { phase, .. }) => {
                if phases.last() != Some(&phase) {
                    phases.push(phase);
                }
            }
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. }) => break,
            None => std::thread::yield_now(),
        }
    }

    let sink = sink_state.lock().unwrap().clone();
    let (expected_labels, object_label) = rectangle_cpu_reference(WIDTH, HEIGHT, RECTANGLE);
    assert_eq!(sink.labels, Some(expected_labels));
    let [left, top, right, bottom] = RECTANGLE;
    assert_eq!(
        sink.rings,
        vec![StitchedContourRing {
            cycle_id: ContourEdgeIdentity {
                x: left,
                y: top,
                direction: 0,
            },
            vertices: vec![
                StitchedContourPoint { x: left, y: top },
                StitchedContourPoint { x: right, y: top },
                StitchedContourPoint {
                    x: right,
                    y: bottom,
                },
                StitchedContourPoint { x: left, y: bottom },
            ],
            signed_area2: i128::from(2 * (right - left) * (bottom - top)),
            label: Some(object_label),
        }],
        "full-frame hybrid candidate must emit the canonical independent rectangle ring"
    );
    assert_eq!(
        source_state.lock().unwrap().requests,
        vec![0, 1, 2, 3, 4, 5]
    );
    assert_eq!(sink.begins, 1);
    assert_eq!(sink.commits, 1);
    assert_eq!(sink.aborts, 0);
    assert!(phases.contains(&ObjectMarkerOutOfCorePhase::Watershed));
    assert!(
        !phases.contains(&ObjectMarkerOutOfCorePhase::Distance),
        "successful full-frame hybrid must bypass OOC preprocessing; observed phases: {phases:?}"
    );
    drop(session);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn full_frame_hybrid_readback_failure_falls_back_without_replaying_caller_source() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (mut fixture_source, _) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut fixture_source, RECTANGLE);
    let source_state = Arc::new(Mutex::new(OneShotSourceState::default()));
    let source = OneShotFixtureSource {
        inner: fixture_source,
        state: source_state.clone(),
    };
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core_full_frame_hybrid_candidate_with_readback_failure_for_test(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor),
    )
    .expect("hybrid candidate should preflight before consuming its one-shot source");

    let mut phases = Vec::new();
    loop {
        match session.poll_object_marker_out_of_core() {
            Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => break,
            Ok(Some(ObjectMarkerOutOfCoreEvent::Progress { phase, .. })) => {
                if phases.last() != Some(&phase) {
                    phases.push(phase);
                }
            }
            Ok(None) => std::thread::yield_now(),
            Err(error) => panic!("hybrid readback failure should replay cached input: {error}"),
        }
    }

    let sink = sink_state.lock().unwrap().clone();
    let (expected_labels, object_label) = rectangle_cpu_reference(WIDTH, HEIGHT, RECTANGLE);
    assert_eq!(sink.labels, Some(expected_labels));
    let [left, top, right, bottom] = RECTANGLE;
    assert_eq!(
        sink.rings,
        vec![StitchedContourRing {
            cycle_id: ContourEdgeIdentity {
                x: left,
                y: top,
                direction: 0,
            },
            vertices: vec![
                StitchedContourPoint { x: left, y: top },
                StitchedContourPoint { x: right, y: top },
                StitchedContourPoint {
                    x: right,
                    y: bottom,
                },
                StitchedContourPoint { x: left, y: bottom },
            ],
            signed_area2: i128::from(2 * (right - left) * (bottom - top)),
            label: Some(object_label),
        }],
        "fallback must publish the canonical independent rectangle ring"
    );
    assert_eq!(
        source_state.lock().unwrap().requests,
        vec![0, 1, 2, 3, 4, 5]
    );
    assert_eq!(sink.begins, 1);
    assert_eq!(sink.commits, 1);
    assert_eq!(sink.aborts, 0);
    let candidate_phase = phases
        .iter()
        .position(|phase| *phase == ObjectMarkerOutOfCorePhase::Watershed)
        .expect("candidate must run before fallback");
    let fallback_phase = phases
        .iter()
        .position(|phase| *phase == ObjectMarkerOutOfCorePhase::Distance)
        .expect("readback failure must execute OOC fallback");
    assert!(candidate_phase < fallback_phase);
    drop(session);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn dense_single_component_default_route_matches_resident_jacobi() {
    let (width, height) = (320, 180);
    let rectangle = [4, 4, 316, 176];
    let run = |resident_candidate: bool| {
        let scratch = scratch_directory();
        let mut session_options =
            options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor);
        session_options.maximum_scratch_payload_bytes = u64::MAX;
        session_options.maximum_host_payload_bytes = u64::MAX;
        session_options.maximum_gpu_payload_bytes = u64::MAX;
        session_options.maximum_transfer_staging_bytes = u64::MAX;
        session_options.maximum_contour_scratch_bytes = u64::MAX;
        session_options.maximum_contour_result_bytes = u64::MAX;
        session_options.maximum_total_known_payload_bytes = u64::MAX;

        let (preflight_graph, preflight_input, preflight_output) =
            graph(PixelFormat::Rgba8, true, width, height);
        let estimate = GraphSession::preflight_object_marker_resident_candidate(
            preflight_graph,
            preflight_input,
            preflight_output,
            descriptor(PixelFormat::Rgba8, width, height),
            session_options.clone(),
        )
        .expect("resident estimate should admit the measured dense extent");
        session_options = options_with_estimate(scratch.clone(), estimate);

        let (graph, input, output) = graph(PixelFormat::Rgba8, true, width, height);
        let (mut source, _) = source(PixelFormat::Rgba8, None, width, height);
        set_white_rectangle(&mut source, rectangle);
        let sink_state = Arc::new(Mutex::new(SinkState::default()));
        let mut session = if resident_candidate {
            GraphSession::new_object_marker_out_of_core_resident_candidate(
                graph,
                input,
                output,
                descriptor(PixelFormat::Rgba8, width, height),
                source,
                FixtureSink(sink_state.clone()),
                session_options,
            )
        } else {
            GraphSession::new_object_marker_out_of_core(
                graph,
                input,
                output,
                descriptor(PixelFormat::Rgba8, width, height),
                source,
                FixtureSink(sink_state.clone()),
                session_options,
            )
        }
        .expect("dense Object Marker route should pass preflight");

        loop {
            if matches!(
                session.poll_object_marker_out_of_core().unwrap(),
                Some(ObjectMarkerOutOfCoreEvent::Complete { .. })
            ) {
                break;
            }
        }
        drop(session);
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
        std::fs::remove_dir_all(scratch).unwrap();
        sink_state.lock().unwrap().clone()
    };

    let automatic = run(false);
    let explicit_resident = run(true);
    assert_eq!(
        automatic.labels, explicit_resident.labels,
        "dense automatic selection must preserve exact label output"
    );
    assert_eq!(
        automatic.rings, explicit_resident.rings,
        "dense automatic selection must preserve exact contour output"
    );
    assert_eq!(automatic.commits, 1);
    assert_eq!(automatic.aborts, 0);
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn resident_jacobi_candidate_rejects_underbudget_before_source_sink_or_scratch() {
    let scratch = scratch_directory();
    let source_options = options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor);
    let estimate = {
        let (graph, input, output) = graph(PixelFormat::Rgba8, true, WIDTH, HEIGHT);
        GraphSession::preflight_object_marker_resident_candidate(
            graph,
            input,
            output,
            descriptor(PixelFormat::Rgba8, WIDTH, HEIGHT),
            source_options.clone(),
        )
        .unwrap()
    };
    let exact_options = options_with_estimate(scratch.clone(), estimate);
    let (preflight_graph, input, output) = graph(PixelFormat::Rgba8, true, WIDTH, HEIGHT);
    GraphSession::preflight_object_marker_resident_candidate(
        preflight_graph,
        input,
        output,
        descriptor(PixelFormat::Rgba8, WIDTH, HEIGHT),
        exact_options,
    )
    .expect("resident candidate admits every exact category estimate");

    for (kind, required_bytes) in [
        (
            ObjectMarkerOutOfCoreBudgetKind::ScratchStorage,
            estimate.scratch_bytes,
        ),
        (
            ObjectMarkerOutOfCoreBudgetKind::HostWorkingSet,
            estimate.host_bytes,
        ),
        (
            ObjectMarkerOutOfCoreBudgetKind::GpuPayload,
            estimate.gpu_bytes,
        ),
        (
            ObjectMarkerOutOfCoreBudgetKind::TransferStaging,
            estimate.transfer_staging_bytes,
        ),
        (
            ObjectMarkerOutOfCoreBudgetKind::ContourScratch,
            estimate.contour_scratch_bytes,
        ),
        (
            ObjectMarkerOutOfCoreBudgetKind::ContourResult,
            estimate.contour_result_bytes,
        ),
        (
            ObjectMarkerOutOfCoreBudgetKind::AggregateKnownPayload,
            estimate.total_known_payload_bytes,
        ),
    ] {
        let mut underbudget = source_options.clone();
        let maximum_bytes = required_bytes
            .checked_sub(1)
            .expect("fixture quota is nonzero");
        match kind {
            ObjectMarkerOutOfCoreBudgetKind::ScratchStorage => {
                underbudget.maximum_scratch_payload_bytes = maximum_bytes
            }
            ObjectMarkerOutOfCoreBudgetKind::HostWorkingSet => {
                underbudget.maximum_host_payload_bytes = maximum_bytes
            }
            ObjectMarkerOutOfCoreBudgetKind::GpuPayload => {
                underbudget.maximum_gpu_payload_bytes = maximum_bytes
            }
            ObjectMarkerOutOfCoreBudgetKind::TransferStaging => {
                underbudget.maximum_transfer_staging_bytes = maximum_bytes
            }
            ObjectMarkerOutOfCoreBudgetKind::ContourScratch => {
                underbudget.maximum_contour_scratch_bytes = maximum_bytes
            }
            ObjectMarkerOutOfCoreBudgetKind::ContourResult => {
                underbudget.maximum_contour_result_bytes = maximum_bytes
            }
            ObjectMarkerOutOfCoreBudgetKind::AggregateKnownPayload => {
                underbudget.maximum_total_known_payload_bytes = maximum_bytes
            }
        }
        let (graph, input, output) = graph(PixelFormat::Rgba8, true, WIDTH, HEIGHT);
        assert!(
            matches!(
                GraphSession::preflight_object_marker_resident_candidate(
                    graph,
                    input,
                    output,
                    descriptor(PixelFormat::Rgba8, WIDTH, HEIGHT),
                    underbudget,
                ),
                Err(ObjectMarkerOutOfCoreSessionError::BudgetExceeded {
                    kind: actual_kind,
                    required_bytes: actual_required,
                    maximum_bytes: actual_maximum,
                }) if actual_kind == kind
                    && actual_required == required_bytes
                    && actual_maximum == maximum_bytes
            ),
            "resident candidate must reject one byte under the {kind:?} estimate"
        );
    }

    let (graph, input, output) = graph(PixelFormat::Rgba8, true, WIDTH, HEIGHT);
    let (source, source_state) = source(PixelFormat::Rgba8, None, WIDTH, HEIGHT);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let options = ObjectMarkerOutOfCoreOptions {
        maximum_gpu_payload_bytes: estimate.gpu_bytes - 1,
        ..source_options
    };

    assert!(matches!(
        GraphSession::new_object_marker_out_of_core_resident_candidate(
            graph,
            input,
            output,
            descriptor(PixelFormat::Rgba8, WIDTH, HEIGHT),
            source,
            FixtureSink(sink_state.clone()),
            options,
        ),
        Err(ObjectMarkerOutOfCoreSessionError::BudgetExceeded {
            kind: ObjectMarkerOutOfCoreBudgetKind::GpuPayload,
            required_bytes,
            maximum_bytes,
        }) if required_bytes == estimate.gpu_bytes
            && maximum_bytes == estimate.gpu_bytes - 1
    ));
    assert!(source_state.lock().unwrap().reads.is_empty());
    let sink = sink_state.lock().unwrap();
    assert_eq!(sink.begins, 0);
    assert_eq!(sink.aborts, 0);
    drop(sink);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn resident_jacobi_candidate_cancellation_does_not_publish_partial_output() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (mut source, _) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut source, RECTANGLE);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let shared_budget = ObjectMarkerOutOfCoreResourceBudget::new(u64::MAX);
    let mut candidate_options = options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor);
    candidate_options.shared_resource_budget = Some(shared_budget.clone());
    let mut session = GraphSession::new_object_marker_out_of_core_resident_candidate(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        candidate_options,
    )
    .unwrap();

    loop {
        match session.poll_object_marker_out_of_core() {
            Ok(Some(ObjectMarkerOutOfCoreEvent::Progress {
                phase: ObjectMarkerOutOfCorePhase::Watershed,
                ..
            })) => {
                session.cancel_object_marker_out_of_core().unwrap();
                break;
            }
            Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => {
                panic!("resident watershed must still be active when cancellation is requested")
            }
            Ok(_) => std::thread::yield_now(),
            Err(error) => panic!("resident candidate failed before cancellation: {error}"),
        }
    }
    loop {
        match session.poll_object_marker_out_of_core() {
            Err(ObjectMarkerOutOfCoreSessionError::Cancelled) => break,
            Ok(_) => std::thread::yield_now(),
            Err(error) => panic!("resident cancellation returned the wrong error: {error}"),
        }
    }

    let sink = sink_state.lock().unwrap();
    assert_eq!(sink.begins, 0);
    assert_eq!(sink.commits, 0);
    assert_eq!(sink.aborts, 0);
    drop(sink);
    drop(session);
    assert_eq!(shared_budget.reserved_bytes(), 0);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn resident_jacobi_candidate_readback_failure_does_not_publish_partial_output() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (mut source, source_state) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut source, RECTANGLE);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core_resident_candidate_with_readback_failure_for_test(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor),
    )
    .unwrap();

    loop {
        match session.poll_object_marker_out_of_core() {
            Err(ObjectMarkerOutOfCoreSessionError::Execution(_)) => break,
            Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => {
                panic!("injected resident output readback failure must prevent commit")
            }
            Ok(_) => std::thread::yield_now(),
            Err(error) => panic!("resident readback failure returned the wrong error: {error}"),
        }
    }

    assert_eq!(source_state.lock().unwrap().reads, vec![0, 1, 2, 3, 4, 5]);
    let sink = sink_state.lock().unwrap();
    assert_eq!(sink.begins, 0);
    assert_eq!(sink.commits, 0);
    assert_eq!(sink.aborts, 0);
    drop(sink);
    drop(session);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn resident_jacobi_candidate_submit_failure_does_not_publish_partial_output() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (mut source, _) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut source, RECTANGLE);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core_resident_candidate_with_submit_failure_for_test(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor),
    )
    .unwrap();

    loop {
        match session.poll_object_marker_out_of_core() {
            Err(ObjectMarkerOutOfCoreSessionError::Watershed(_))
            | Err(ObjectMarkerOutOfCoreSessionError::Execution(_)) => break,
            Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => {
                panic!("injected resident submission failure must prevent commit")
            }
            Ok(_) => std::thread::yield_now(),
            Err(error) => panic!("resident submit failure returned the wrong error: {error}"),
        }
    }

    let sink = sink_state.lock().unwrap();
    assert_eq!(sink.begins, 0);
    assert_eq!(sink.commits, 0);
    assert_eq!(sink.aborts, 0);
    drop(sink);
    drop(session);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn frontier_candidate_constructor_rejects_underbudget_before_source_sink_or_scratch() {
    let scratch = scratch_directory();
    let mut source_options = options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor);
    source_options.watershed_page_shape = Some(ObjectMarkerWatershedPageShape::new(16, 16));
    let estimate = {
        let (graph, input, output) = graph(PixelFormat::Rgba8, true, WIDTH, HEIGHT);
        GraphSession::preflight_object_marker_frontier_candidate(
            graph,
            input,
            output,
            descriptor(PixelFormat::Rgba8, WIDTH, HEIGHT),
            source_options.clone(),
        )
        .unwrap()
    };
    let (graph, input, output) = graph(PixelFormat::Rgba8, true, WIDTH, HEIGHT);
    let (source, source_state) = source(PixelFormat::Rgba8, None, WIDTH, HEIGHT);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let options = ObjectMarkerOutOfCoreOptions {
        maximum_scratch_payload_bytes: estimate.scratch_bytes - 1,
        ..source_options
    };

    assert!(matches!(
        GraphSession::new_object_marker_out_of_core_frontier_candidate(
            graph,
            input,
            output,
            descriptor(PixelFormat::Rgba8, WIDTH, HEIGHT),
            source,
            FixtureSink(sink_state.clone()),
            options,
        ),
        Err(ObjectMarkerOutOfCoreSessionError::BudgetExceeded {
            kind: ObjectMarkerOutOfCoreBudgetKind::ScratchStorage,
            required_bytes,
            maximum_bytes,
        }) if required_bytes == estimate.scratch_bytes
            && maximum_bytes == estimate.scratch_bytes - 1
    ));
    assert!(source_state.lock().unwrap().reads.is_empty());
    let sink = sink_state.lock().unwrap();
    assert_eq!(sink.begins, 0);
    assert_eq!(sink.aborts, 0);
    drop(sink);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn frontier_candidate_cancellation_during_watershed_retires_scratch_without_sink_transaction() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (mut source, _) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut source, RECTANGLE);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core_frontier_candidate(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        ObjectMarkerOutOfCoreOptions {
            watershed_page_shape: Some(ObjectMarkerWatershedPageShape::new(16, 16)),
            ..options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor)
        },
    )
    .unwrap();

    loop {
        match session.poll_object_marker_out_of_core().unwrap() {
            Some(ObjectMarkerOutOfCoreEvent::Progress {
                phase: ObjectMarkerOutOfCorePhase::Watershed,
                completed_pages,
                total_pages,
            }) if completed_pages > 0 && completed_pages < total_pages => {
                session.cancel_object_marker_out_of_core().unwrap();
                break;
            }
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. }) => {
                panic!("the candidate fixture should still be iterating when cancellation starts")
            }
            _ => {}
        }
    }

    let terminal_error = loop {
        match session.poll_object_marker_out_of_core() {
            Err(error) => break error,
            Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => {
                panic!("a cancelled candidate must not publish a completed result")
            }
            Ok(_) => std::thread::yield_now(),
        }
    };
    assert!(matches!(
        terminal_error,
        ObjectMarkerOutOfCoreSessionError::Cancelled
    ));
    let sink = sink_state.lock().unwrap();
    assert_eq!(sink.begins, 0);
    assert_eq!(sink.commits, 0);
    assert_eq!(sink.aborts, 0);
    assert!(sink.labels.is_none());
    drop(sink);
    drop(session);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn frontier_worker_readback_failure_preserves_typed_error_and_releases_resources() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, false, WIDTH, HEIGHT);
    let (mut source, _) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut source, RECTANGLE);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let budget = ObjectMarkerOutOfCoreResourceBudget::new(u64::MAX);
    let options = ObjectMarkerOutOfCoreOptions {
        watershed_page_shape: Some(ObjectMarkerWatershedPageShape::new(16, 16)),
        shared_resource_budget: Some(budget.clone()),
        ..options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor)
    };
    let mut session = GraphSession::new_object_marker_out_of_core_frontier_candidate_with_readback_failure_for_test(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        options.clone(),
    )
    .expect("the injected failure session should pass candidate preflight");

    let error = loop {
        match session.poll_object_marker_out_of_core() {
            Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => {
                panic!("an injected page readback error must prevent publication")
            }
            Ok(_) => std::thread::yield_now(),
            Err(error) => break error,
        }
    };
    assert!(matches!(
        error,
        ObjectMarkerOutOfCoreSessionError::Watershed(error)
            if matches!(
                *error,
                fluxen::graph::ObjectWatershedPagedSessionError::Session(_)
            )
    ));
    let sink = sink_state.lock().unwrap();
    assert_eq!(sink.begins, 0);
    assert_eq!(sink.commits, 0);
    assert_eq!(sink.aborts, 0);
    assert!(sink.labels.is_none());
    drop(sink);
    drop(session);
    assert_eq!(budget.reserved_bytes(), 0);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);

    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn frontier_candidate_sink_failure_aborts_and_retires_converged_scratch() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, false, WIDTH, HEIGHT);
    let (mut source, _) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut source, RECTANGLE);
    let sink_state = Arc::new(Mutex::new(SinkState {
        fail_label_page: Some(0),
        ..SinkState::default()
    }));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core_frontier_candidate(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        ObjectMarkerOutOfCoreOptions {
            watershed_page_shape: Some(ObjectMarkerWatershedPageShape::new(16, 16)),
            ..options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor)
        },
    )
    .expect("candidate setup should pass preflight before source reads");

    let error = loop {
        match session.poll_object_marker_out_of_core() {
            Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => {
                panic!("the injected sink failure must prevent publication")
            }
            Ok(_) => {}
            Err(error) => break error,
        }
    };

    assert!(error.to_string().contains("sink"));
    let sink = sink_state.lock().unwrap();
    assert_eq!(sink.begins, 1);
    assert_eq!(sink.commits, 0);
    assert_eq!(sink.aborts, 1);
    assert!(sink.labels.is_none());
    drop(sink);
    drop(session);
    assert_eq!(
        std::fs::read_dir(&scratch).unwrap().count(),
        0,
        "a converged candidate must retire scratch after output failure"
    );
    std::fs::remove_dir_all(scratch).unwrap();
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn frontier_candidate_preflight_accounts_for_scratch_bitsets_and_page_graph_before_side_effects() {
    const WIDTH: u32 = 65;
    const HEIGHT: u32 = 9;
    const PAGE_WIDTH: u32 = 16;
    const PAGE_HEIGHT: u32 = 16;

    let scratch = scratch_directory();
    let page_columns = WIDTH.div_ceil(PAGE_WIDTH) as u64;
    let page_rows = HEIGHT.div_ceil(PAGE_HEIGHT) as u64;
    let page_count = page_columns * page_rows;
    let bitset_bytes = page_count.div_ceil(64) * std::mem::size_of::<u64>() as u64;
    let stacked_page_input_bytes = 2 * u64::from(PAGE_WIDTH + 2) * u64::from(PAGE_HEIGHT + 2) * 4;
    let interleaved_page_output_bytes = 8 * u64::from(PAGE_WIDTH) * u64::from(PAGE_HEIGHT);

    let candidate_preflight = |options| {
        let (graph, input, output) = graph(PixelFormat::Rgba8, true, WIDTH, HEIGHT);
        GraphSession::preflight_object_marker_frontier_candidate(
            graph,
            input,
            output,
            descriptor(PixelFormat::Rgba8, WIDTH, HEIGHT),
            options,
        )
    };
    let baseline_preflight = |options| {
        let (graph, input, output) = graph(PixelFormat::Rgba8, true, WIDTH, HEIGHT);
        GraphSession::preflight_object_marker_out_of_core(
            graph,
            input,
            output,
            descriptor(PixelFormat::Rgba8, WIDTH, HEIGHT),
            options,
        )
    };
    let generous = ObjectMarkerOutOfCoreOptions {
        page_width: PAGE_WIDTH,
        page_height: PAGE_HEIGHT,
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
        watershed_page_shape: Some(ObjectMarkerWatershedPageShape::new(PAGE_WIDTH, PAGE_HEIGHT)),
        scratch_directory: scratch.clone(),
        maximum_scratch_payload_bytes: u64::MAX,
        maximum_host_payload_bytes: u64::MAX,
        maximum_gpu_payload_bytes: u64::MAX,
        maximum_transfer_staging_bytes: u64::MAX,
        maximum_contour_scratch_bytes: u64::MAX,
        maximum_contour_result_bytes: u64::MAX,
        maximum_total_known_payload_bytes: u64::MAX,
        shared_resource_budget: None,
        scratch_io_counts: None,
    };

    let estimate = candidate_preflight(generous.clone())
        .expect("frontier candidate preflight must return its complete checked estimate");
    let pixels = u64::from(WIDTH) * u64::from(HEIGHT);
    let baseline = baseline_preflight(generous.clone()).unwrap();
    assert_eq!(estimate.scratch_bytes - baseline.scratch_bytes, 4 * pixels);
    assert!(estimate.host_bytes >= 2 * bitset_bytes);
    assert_eq!(
        estimate.gpu_bytes,
        stacked_page_input_bytes + interleaved_page_output_bytes + 16,
        "candidate GPU estimate includes the aligned three-word shader parameter block"
    );
    assert_eq!(
        estimate.transfer_staging_bytes,
        stacked_page_input_bytes + interleaved_page_output_bytes
    );

    let exact = ObjectMarkerOutOfCoreOptions {
        maximum_scratch_payload_bytes: estimate.scratch_bytes,
        maximum_host_payload_bytes: estimate.host_bytes,
        maximum_gpu_payload_bytes: estimate.gpu_bytes,
        maximum_transfer_staging_bytes: estimate.transfer_staging_bytes,
        maximum_contour_scratch_bytes: estimate.contour_scratch_bytes,
        maximum_contour_result_bytes: estimate.contour_result_bytes,
        maximum_total_known_payload_bytes: estimate.total_known_payload_bytes,
        ..generous.clone()
    };
    assert_eq!(
        candidate_preflight(exact).unwrap(),
        estimate,
        "the exact candidate estimate must be admitted"
    );

    for kind in [
        ObjectMarkerOutOfCoreBudgetKind::ScratchStorage,
        ObjectMarkerOutOfCoreBudgetKind::HostWorkingSet,
        ObjectMarkerOutOfCoreBudgetKind::GpuPayload,
        ObjectMarkerOutOfCoreBudgetKind::TransferStaging,
        ObjectMarkerOutOfCoreBudgetKind::AggregateKnownPayload,
    ] {
        let required_bytes = match kind {
            ObjectMarkerOutOfCoreBudgetKind::ScratchStorage => estimate.scratch_bytes,
            ObjectMarkerOutOfCoreBudgetKind::HostWorkingSet => estimate.host_bytes,
            ObjectMarkerOutOfCoreBudgetKind::GpuPayload => estimate.gpu_bytes,
            ObjectMarkerOutOfCoreBudgetKind::TransferStaging => estimate.transfer_staging_bytes,
            ObjectMarkerOutOfCoreBudgetKind::AggregateKnownPayload => {
                estimate.total_known_payload_bytes
            }
            _ => unreachable!("candidate test restricts itself to watershed resource quotas"),
        };
        let quota = required_bytes - 1;
        let mut under = generous.clone();
        match kind {
            ObjectMarkerOutOfCoreBudgetKind::ScratchStorage => {
                under.maximum_scratch_payload_bytes = quota;
            }
            ObjectMarkerOutOfCoreBudgetKind::HostWorkingSet => {
                under.maximum_host_payload_bytes = quota;
            }
            ObjectMarkerOutOfCoreBudgetKind::GpuPayload => {
                under.maximum_gpu_payload_bytes = quota;
            }
            ObjectMarkerOutOfCoreBudgetKind::TransferStaging => {
                under.maximum_transfer_staging_bytes = quota;
            }
            ObjectMarkerOutOfCoreBudgetKind::AggregateKnownPayload => {
                under.maximum_total_known_payload_bytes = quota;
            }
            _ => unreachable!("candidate test restricts itself to watershed resource quotas"),
        }
        assert!(matches!(
            candidate_preflight(under),
            Err(ObjectMarkerOutOfCoreSessionError::BudgetExceeded {
                kind: rejected_kind,
                required_bytes: rejected_bytes,
                maximum_bytes,
            }) if rejected_kind == kind
                && rejected_bytes == required_bytes
                && maximum_bytes == quota
        ));
    }
    assert_eq!(
        std::fs::read_dir(&scratch).unwrap().count(),
        0,
        "candidate preflight must not create private scratch entries"
    );
    std::fs::remove_dir_all(scratch).unwrap();
}

#[test]
fn every_payload_quota_admits_its_exact_estimate_and_rejects_one_byte_less() {
    let scratch = scratch_directory();
    let maximum = 1 << 30;
    let baseline = options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor);
    let generous = ObjectMarkerOutOfCoreOptions {
        maximum_scratch_payload_bytes: maximum,
        maximum_host_payload_bytes: maximum,
        maximum_gpu_payload_bytes: maximum,
        maximum_transfer_staging_bytes: maximum,
        maximum_contour_scratch_bytes: maximum,
        maximum_contour_result_bytes: maximum,
        ..baseline
    };
    let estimate = preflight(generous).expect("generous quotas must admit the complete plan");
    let aggregate = [
        estimate.scratch_bytes,
        estimate.host_bytes,
        estimate.gpu_bytes,
        estimate.transfer_staging_bytes,
        estimate.contour_scratch_bytes,
        estimate.contour_result_bytes,
    ]
    .into_iter()
    .try_fold(0_u64, u64::checked_add)
    .expect("independent aggregate estimate must fit u64");
    assert_eq!(estimate.total_known_payload_bytes, aggregate);
    let mut exact_total = options_with_estimate(scratch.clone(), estimate);
    exact_total.maximum_total_known_payload_bytes = aggregate;
    assert!(
        preflight(exact_total.clone()).is_ok(),
        "exact aggregate quota"
    );
    exact_total.maximum_total_known_payload_bytes -= 1;
    assert!(
        matches!(
            preflight(exact_total),
            Err(ObjectMarkerOutOfCoreSessionError::BudgetExceeded {
                kind: ObjectMarkerOutOfCoreBudgetKind::AggregateKnownPayload,
                required_bytes,
                maximum_bytes,
            }) if required_bytes == aggregate && maximum_bytes == aggregate - 1
        ),
        "one-byte-under aggregate quota must return its typed preflight error"
    );

    let (no_contour_graph, no_contour_input, no_contour_output) =
        graph(PixelFormat::Rgba8, false, WIDTH, HEIGHT);
    let no_contour_options = options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor);
    let no_contour_estimate = GraphSession::preflight_object_marker_out_of_core(
        no_contour_graph,
        no_contour_input,
        no_contour_output,
        descriptor(PixelFormat::Rgba8, WIDTH, HEIGHT),
        no_contour_options.clone(),
    )
    .expect("contour-free graph must preflight");
    assert_eq!(no_contour_estimate.contour_scratch_bytes, 0);
    assert_eq!(no_contour_estimate.contour_result_bytes, 0);
    let no_contour_total = [
        no_contour_estimate.scratch_bytes,
        no_contour_estimate.host_bytes,
        no_contour_estimate.gpu_bytes,
        no_contour_estimate.transfer_staging_bytes,
        no_contour_estimate.contour_scratch_bytes,
        no_contour_estimate.contour_result_bytes,
    ]
    .into_iter()
    .try_fold(0_u64, u64::checked_add)
    .expect("contour-free aggregate estimate must fit u64");
    assert_eq!(
        no_contour_estimate.total_known_payload_bytes,
        no_contour_total
    );
    let mut no_contour_exact = no_contour_options.clone();
    no_contour_exact.maximum_total_known_payload_bytes = no_contour_total;
    let (exact_graph, exact_input, exact_output) = graph(PixelFormat::Rgba8, false, WIDTH, HEIGHT);
    assert!(
        GraphSession::preflight_object_marker_out_of_core(
            exact_graph,
            exact_input,
            exact_output,
            descriptor(PixelFormat::Rgba8, WIDTH, HEIGHT),
            no_contour_exact.clone(),
        )
        .is_ok()
    );
    no_contour_exact.maximum_total_known_payload_bytes -= 1;
    let (under_graph, under_input, under_output) = graph(PixelFormat::Rgba8, false, WIDTH, HEIGHT);
    assert!(matches!(
        GraphSession::preflight_object_marker_out_of_core(
            under_graph,
            under_input,
            under_output,
            descriptor(PixelFormat::Rgba8, WIDTH, HEIGHT),
            no_contour_exact,
        ),
        Err(ObjectMarkerOutOfCoreSessionError::BudgetExceeded {
            kind: ObjectMarkerOutOfCoreBudgetKind::AggregateKnownPayload,
            required_bytes,
            maximum_bytes,
        }) if required_bytes == no_contour_total && maximum_bytes == no_contour_total - 1
    ));

    for kind in [
        ObjectMarkerOutOfCoreBudgetKind::ScratchStorage,
        ObjectMarkerOutOfCoreBudgetKind::HostWorkingSet,
        ObjectMarkerOutOfCoreBudgetKind::GpuPayload,
        ObjectMarkerOutOfCoreBudgetKind::TransferStaging,
        ObjectMarkerOutOfCoreBudgetKind::ContourScratch,
        ObjectMarkerOutOfCoreBudgetKind::ContourResult,
        ObjectMarkerOutOfCoreBudgetKind::AggregateKnownPayload,
    ] {
        let required = match kind {
            ObjectMarkerOutOfCoreBudgetKind::ScratchStorage => estimate.scratch_bytes,
            ObjectMarkerOutOfCoreBudgetKind::HostWorkingSet => estimate.host_bytes,
            ObjectMarkerOutOfCoreBudgetKind::GpuPayload => estimate.gpu_bytes,
            ObjectMarkerOutOfCoreBudgetKind::TransferStaging => estimate.transfer_staging_bytes,
            ObjectMarkerOutOfCoreBudgetKind::ContourScratch => estimate.contour_scratch_bytes,
            ObjectMarkerOutOfCoreBudgetKind::ContourResult => estimate.contour_result_bytes,
            ObjectMarkerOutOfCoreBudgetKind::AggregateKnownPayload => {
                estimate.total_known_payload_bytes
            }
        };
        assert!(required > 0, "the enabled plan must account for {kind:?}");

        let make_limited = |limit| {
            let mut limits = options_with_estimate(scratch.clone(), estimate);
            match kind {
                ObjectMarkerOutOfCoreBudgetKind::ScratchStorage => {
                    limits.maximum_scratch_payload_bytes = limit
                }
                ObjectMarkerOutOfCoreBudgetKind::HostWorkingSet => {
                    limits.maximum_host_payload_bytes = limit
                }
                ObjectMarkerOutOfCoreBudgetKind::GpuPayload => {
                    limits.maximum_gpu_payload_bytes = limit
                }
                ObjectMarkerOutOfCoreBudgetKind::TransferStaging => {
                    limits.maximum_transfer_staging_bytes = limit
                }
                ObjectMarkerOutOfCoreBudgetKind::ContourScratch => {
                    limits.maximum_contour_scratch_bytes = limit
                }
                ObjectMarkerOutOfCoreBudgetKind::ContourResult => {
                    limits.maximum_contour_result_bytes = limit
                }
                ObjectMarkerOutOfCoreBudgetKind::AggregateKnownPayload => {
                    limits.maximum_total_known_payload_bytes = limit
                }
            }
            limits
        };

        assert!(
            preflight(make_limited(required)).is_ok(),
            "exact {kind:?} quota"
        );
        assert!(
            matches!(
                preflight(make_limited(required - 1)),
                Err(ObjectMarkerOutOfCoreSessionError::BudgetExceeded {
                    kind: actual,
                    required_bytes,
                    maximum_bytes,
                }) if actual == kind && required_bytes == required && maximum_bytes == required - 1
            ),
            "one-byte-under {kind:?} quota must return its typed preflight error"
        );
    }
    std::fs::remove_dir_all(scratch).unwrap();
}

#[test]
fn aggregate_preflight_scales_to_production_extents_and_rgba_formats() {
    let scratch = scratch_directory();
    for (width, height) in [(640, 360), (1920, 1080)] {
        for format in [
            PixelFormat::Rgba8,
            PixelFormat::Rgba16,
            PixelFormat::Rgba16Float,
            PixelFormat::Rgba32Float,
        ] {
            let (object_graph, input, output) = graph(format, true, width, height);
            let base_options = ObjectMarkerOutOfCoreOptions {
                maximum_scratch_payload_bytes: u64::MAX,
                maximum_host_payload_bytes: u64::MAX,
                maximum_gpu_payload_bytes: u64::MAX,
                maximum_transfer_staging_bytes: u64::MAX,
                maximum_contour_scratch_bytes: u64::MAX,
                maximum_contour_result_bytes: u64::MAX,
                maximum_total_known_payload_bytes: u64::MAX,
                shared_resource_budget: None,
                scratch_io_counts: None,
                ..options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor)
            };
            let estimate = GraphSession::preflight_object_marker_out_of_core(
                object_graph,
                input,
                output,
                descriptor(format, width, height),
                base_options,
            )
            .unwrap_or_else(|error| {
                panic!("{format:?} {width}x{height} preflight should succeed: {error}")
            });
            let aggregate = [
                estimate.scratch_bytes,
                estimate.host_bytes,
                estimate.gpu_bytes,
                estimate.transfer_staging_bytes,
                estimate.contour_scratch_bytes,
                estimate.contour_result_bytes,
            ]
            .into_iter()
            .try_fold(0_u64, u64::checked_add)
            .expect("production extent aggregate estimate must fit u64");
            assert_eq!(estimate.total_known_payload_bytes, aggregate);

            let exact_options = options_with_estimate(scratch.clone(), estimate);
            let (exact_graph, exact_input, exact_output) = graph(format, true, width, height);
            let mut exact_options = exact_options;
            exact_options.maximum_total_known_payload_bytes = aggregate;
            assert!(
                GraphSession::preflight_object_marker_out_of_core(
                    exact_graph,
                    exact_input,
                    exact_output,
                    descriptor(format, width, height),
                    exact_options.clone(),
                )
                .is_ok(),
                "exact aggregate quota must admit {format:?} {width}x{height}"
            );
            let (under_graph, under_input, under_output) = graph(format, true, width, height);
            exact_options.maximum_total_known_payload_bytes = aggregate - 1;
            let under_estimate = GraphSession::preflight_object_marker_out_of_core(
                under_graph,
                under_input,
                under_output,
                descriptor(format, width, height),
                exact_options,
            )
            .unwrap_or_else(|error| {
                panic!("paged fallback should satisfy the smaller aggregate quota for {format:?} {width}x{height}: {error}")
            });
            assert!(
                under_estimate.total_known_payload_bytes < aggregate,
                "preflight must report the paged fallback estimate when resident exceeds the aggregate quota"
            );
            assert!(
                under_estimate.gpu_bytes < estimate.gpu_bytes
                    && under_estimate.transfer_staging_bytes < estimate.transfer_staging_bytes,
                "resident GPU and transfer overages must fall back to the smaller paged route"
            );
        }
    }
    std::fs::remove_dir_all(scratch).unwrap();
}

#[test]
fn source_failure_aborts_the_single_final_transaction_without_publishing_partial_labels() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (source, source_state) = source(format, Some(1), WIDTH, HEIGHT);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor),
    )
    .unwrap();

    assert_eq!(session.pending_len(), 1);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let error = loop {
        match session.poll_object_marker_out_of_core() {
            Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => {
                panic!("source failure must not publish a complete result")
            }
            Ok(_) => {}
            Err(error) => break error,
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for source failure"
        );
        std::thread::yield_now();
    };
    assert!(error.to_string().contains("source"));
    assert!(matches!(
        error,
        ObjectMarkerOutOfCoreSessionError::SourceIo { page_index: 1, source }
            if source.to_string() == "injected source page failure"
    ));
    assert_eq!(source_state.lock().unwrap().reads, vec![0, 1]);
    let state = sink_state.lock().unwrap();
    assert_eq!(state.commits, 0);
    assert!(state.begins <= 1);
    assert_eq!(state.aborts, usize::from(state.begins == 1));
    assert!(state.labels.is_none());
    assert!(state.rings.is_empty());
    drop(state);
    assert_worker_retirement(session, scratch);
}

#[test]
fn short_raw_page_aborts_without_committing_any_output() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (mut source, source_state) = source(format, None, WIDTH, HEIGHT);
    source.short_at = Some(1);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor),
    )
    .unwrap();

    let error = loop {
        match session.poll_object_marker_out_of_core() {
            Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => {
                panic!("incomplete raw page must not commit")
            }
            Ok(_) => {}
            Err(error) => break error,
        }
    };
    assert!(error.to_string().contains("incomplete"));
    assert_eq!(source_state.lock().unwrap().reads, vec![0, 1]);
    let state = sink_state.lock().unwrap();
    assert_eq!(state.commits, 0);
    assert!(state.begins <= 1);
    assert_eq!(state.aborts, usize::from(state.begins == 1));
    assert!(state.labels.is_none());
    drop(state);
    drop(session);
    let _ = std::fs::remove_dir_all(scratch);
}

#[test]
fn final_label_sink_write_failure_aborts_once_and_preserves_no_partial_result() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (source, _) = source(format, None, WIDTH, HEIGHT);
    let sink_state = Arc::new(Mutex::new(SinkState {
        fail_label_page: Some(1),
        ..SinkState::default()
    }));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor),
    )
    .unwrap();

    let error = loop {
        match session.poll_object_marker_out_of_core() {
            Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => {
                panic!("sink failure must not commit")
            }
            Ok(_) => {}
            Err(error) => break error,
        }
    };
    assert!(error.to_string().contains("sink"));
    let state = sink_state.lock().unwrap();
    assert_eq!(state.written_pages, vec![0]);
    assert_eq!(state.begins, 1);
    assert_eq!(state.commits, 0);
    assert_eq!(state.aborts, 1);
    assert!(state.labels.is_none());
    drop(state);
    drop(session);
    let _ = std::fs::remove_dir_all(scratch);
}

#[test]
fn cancellation_after_a_label_page_aborts_without_publishing_partial_output() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (source, _) = source(format, None, WIDTH, HEIGHT);
    let sink_state = Arc::new(Mutex::new(SinkState {
        pause_on_label_page: Some(1),
        ..SinkState::default()
    }));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor),
    )
    .unwrap();

    assert_eq!(session.pending_len(), 1);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        match session.poll_object_marker_out_of_core().unwrap() {
            Some(ObjectMarkerOutOfCoreEvent::Progress {
                phase: ObjectMarkerOutOfCorePhase::LabelOutput,
                completed_pages: 1,
                ..
            }) => break,
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. }) => {
                panic!("the fixture must be cancelled before transaction completion")
            }
            _ => std::thread::yield_now(),
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the session must report one completed label page"
        );
    }
    assert_eq!(
        session.pending_len(),
        1,
        "progress must not retire the worker"
    );
    session.cancel_object_marker_out_of_core().unwrap();
    let error = loop {
        match session.poll_object_marker_out_of_core() {
            Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => {
                panic!("cancelled output must not commit")
            }
            Ok(_) => {}
            Err(error) => break error,
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for cancellation"
        );
        std::thread::yield_now();
    };
    assert!(error.to_string().contains("cancel"));
    assert!(matches!(
        error,
        ObjectMarkerOutOfCoreSessionError::Cancelled
    ));
    let state = sink_state.lock().unwrap();
    assert_eq!(state.commits, 0);
    assert_eq!(state.aborts, 1);
    assert!(state.labels.is_none());
    assert!(state.rings.is_empty());
    drop(state);
    assert_worker_retirement(session, scratch);
}

#[test]
fn cancellation_during_contour_ring_write_returns_typed_cancelled() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (mut source, _) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut source, RECTANGLE);
    let callback_entered = Arc::new(AtomicBool::new(false));
    let callback_exited = Arc::new(AtomicBool::new(false));
    let sink_state = Arc::new(Mutex::new(SinkState {
        pause_on_contour_ring: true,
        contour_callback_entered: Some(callback_entered.clone()),
        contour_callback_exited: Some(callback_exited.clone()),
        ..SinkState::default()
    }));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor),
    )
    .unwrap();

    for _ in 0..2_000_000 {
        if callback_entered.load(Ordering::Acquire) {
            break;
        }
        let _ = session.poll_object_marker_out_of_core().unwrap();
        std::thread::yield_now();
    }
    assert!(
        callback_entered.load(Ordering::Acquire),
        "worker must reach the contour-ring sink callback before cancellation"
    );
    session.cancel_object_marker_out_of_core().unwrap();
    let error = loop {
        match session.poll_object_marker_out_of_core() {
            Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => {
                panic!("cancelled contour output must not commit")
            }
            Ok(_) => std::thread::yield_now(),
            Err(error) => break error,
        }
    };
    assert!(matches!(
        error,
        ObjectMarkerOutOfCoreSessionError::Cancelled
    ));
    assert!(callback_exited.load(Ordering::Acquire));
    let state = sink_state.lock().unwrap();
    assert_eq!(state.ring_write_calls, 1);
    assert_eq!(state.begins, 1);
    assert_eq!(state.aborts, 1);
    assert_eq!(state.commits, 0);
    assert!(state.labels.is_none());
    assert!(state.rings.is_empty());
    drop(state);
    drop(session);
    let _ = std::fs::remove_dir_all(scratch);
}

#[test]
fn concurrent_out_of_core_sessions_isolate_cancellation_and_commit_the_other_result() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let format = PixelFormat::Rgba8;
    let (first_graph, first_input, first_output) = graph(format, true, WIDTH, HEIGHT);
    let (mut first_source, _) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut first_source, RECTANGLE);
    let first_sink_state = Arc::new(Mutex::new(SinkState {
        pause_on_label_page: Some(1),
        ..SinkState::default()
    }));
    let first_scratch = scratch_directory();
    let mut first_session = GraphSession::new_object_marker_out_of_core(
        first_graph,
        first_input,
        first_output,
        descriptor(format, WIDTH, HEIGHT),
        first_source,
        FixtureSink(first_sink_state.clone()),
        options(
            first_scratch.clone(),
            ObjectMarkerOutOfCorePageOrder::RowMajor,
        ),
    )
    .unwrap();

    let (second_graph, second_input, second_output) = graph(format, true, WIDTH, HEIGHT);
    let (mut second_source, _) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut second_source, RECTANGLE);
    let release_second_sink = Arc::new(AtomicBool::new(false));
    let second_sink_state = Arc::new(Mutex::new(SinkState {
        pause_on_label_page: Some(1),
        release_label_page: Some(release_second_sink.clone()),
        ..SinkState::default()
    }));
    let second_scratch = scratch_directory();
    let mut second_session = GraphSession::new_object_marker_out_of_core(
        second_graph,
        second_input,
        second_output,
        descriptor(format, WIDTH, HEIGHT),
        second_source,
        FixtureSink(second_sink_state.clone()),
        options(
            second_scratch.clone(),
            ObjectMarkerOutOfCorePageOrder::RowMajor,
        ),
    )
    .unwrap();

    let mut first_paused_after_one_page = false;
    let mut second_paused_after_one_page = false;
    for _ in 0..200_000 {
        if !first_paused_after_one_page {
            match first_session.poll_object_marker_out_of_core().unwrap() {
                Some(ObjectMarkerOutOfCoreEvent::Progress {
                    phase: ObjectMarkerOutOfCorePhase::LabelOutput,
                    completed_pages: 1,
                    ..
                }) => first_paused_after_one_page = true,
                Some(ObjectMarkerOutOfCoreEvent::Complete { .. }) => {
                    panic!("first session must remain paused before transaction completion")
                }
                _ => {}
            }
        }
        if !second_paused_after_one_page {
            match second_session.poll_object_marker_out_of_core().unwrap() {
                Some(ObjectMarkerOutOfCoreEvent::Progress {
                    phase: ObjectMarkerOutOfCorePhase::LabelOutput,
                    completed_pages: 1,
                    ..
                }) => second_paused_after_one_page = true,
                Some(ObjectMarkerOutOfCoreEvent::Complete { .. }) => {
                    panic!("second session must remain paused before transaction completion")
                }
                _ => {}
            }
        }
        if first_paused_after_one_page && second_paused_after_one_page {
            break;
        }
        std::thread::yield_now();
    }
    assert!(
        first_paused_after_one_page && second_paused_after_one_page,
        "both independent sessions must reach the same in-flight output boundary"
    );

    first_session.cancel_object_marker_out_of_core().unwrap();
    release_second_sink.store(true, Ordering::Release);
    let mut first_cancelled = false;
    let mut second_committed = false;
    for _ in 0..200_000 {
        if !first_cancelled {
            match first_session.poll_object_marker_out_of_core() {
                Err(ObjectMarkerOutOfCoreSessionError::Cancelled) => first_cancelled = true,
                Err(error) => panic!("first session returned unexpected failure: {error}"),
                Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => {
                    panic!("cancelled first session must not commit")
                }
                Ok(_) => {}
            }
        }
        if !second_committed
            && let Some(ObjectMarkerOutOfCoreEvent::Complete { .. }) =
                second_session.poll_object_marker_out_of_core().unwrap()
        {
            second_committed = true;
        }
        if first_cancelled && second_committed {
            break;
        }
        std::thread::yield_now();
    }
    assert!(first_cancelled, "first session must retire as cancelled");
    assert!(
        second_committed,
        "independent second session must finish and commit"
    );

    let first_state = first_sink_state.lock().unwrap();
    assert_eq!(first_state.commits, 0);
    assert_eq!(first_state.aborts, 1);
    assert!(first_state.labels.is_none());
    drop(first_state);

    let second_state = second_sink_state.lock().unwrap();
    assert_eq!(second_state.commits, 1);
    assert_eq!(second_state.aborts, 0);
    let expected = rectangle_cpu_reference(WIDTH, HEIGHT, RECTANGLE).0;
    assert_eq!(second_state.labels.as_deref(), Some(expected.as_slice()));
    drop(second_state);

    drop(first_session);
    drop(second_session);
    let _ = std::fs::remove_dir_all(first_scratch);
    let _ = std::fs::remove_dir_all(second_scratch);
}

#[test]
fn shared_resource_budget_rejects_concurrent_session_before_side_effects_and_releases_on_cancel() {
    let format = PixelFormat::Rgba8;
    let shared_scratch = scratch_directory();
    let mut first_options = options(
        shared_scratch.clone(),
        ObjectMarkerOutOfCorePageOrder::RowMajor,
    );
    let estimate = preflight(first_options.clone()).unwrap();
    let budget = ObjectMarkerOutOfCoreResourceBudget::new(estimate.total_known_payload_bytes);
    first_options.shared_resource_budget = Some(budget.clone());

    let (first_graph, first_input, first_output) = graph(format, true, WIDTH, HEIGHT);
    let (mut first_source, first_source_state) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut first_source, RECTANGLE);
    let first_sink_state = Arc::new(Mutex::new(SinkState {
        pause_on_label_page: Some(1),
        ..SinkState::default()
    }));
    let mut first_session = GraphSession::new_object_marker_out_of_core(
        first_graph,
        first_input,
        first_output,
        descriptor(format, WIDTH, HEIGHT),
        first_source,
        FixtureSink(first_sink_state.clone()),
        first_options,
    )
    .unwrap();
    assert_eq!(budget.reserved_bytes(), estimate.total_known_payload_bytes);

    let mut first_paused = false;
    for _ in 0..200_000 {
        if matches!(
            first_session.poll_object_marker_out_of_core().unwrap(),
            Some(ObjectMarkerOutOfCoreEvent::Progress {
                phase: ObjectMarkerOutOfCorePhase::LabelOutput,
                completed_pages: 1,
                ..
            })
        ) {
            first_paused = true;
            break;
        }
        std::thread::yield_now();
    }
    assert!(
        first_paused,
        "first worker must hold its lease while paused at output"
    );

    let (second_graph, second_input, second_output) = graph(format, true, WIDTH, HEIGHT);
    let (second_source, second_source_state) = source(format, None, WIDTH, HEIGHT);
    let second_sink_state = Arc::new(Mutex::new(SinkState::default()));
    let second_scratch = scratch_directory();
    let mut second_options = options(
        second_scratch.clone(),
        ObjectMarkerOutOfCorePageOrder::RowMajor,
    );
    second_options.shared_resource_budget = Some(budget.clone());
    assert!(matches!(
        GraphSession::new_object_marker_out_of_core(
            second_graph,
            second_input,
            second_output,
            descriptor(format, WIDTH, HEIGHT),
            second_source,
            FixtureSink(second_sink_state.clone()),
            second_options.clone(),
        ),
        Err(ObjectMarkerOutOfCoreSessionError::SharedResourceBudgetExceeded {
            maximum_bytes,
            reserved_bytes,
            requested_bytes,
        }) if maximum_bytes == estimate.total_known_payload_bytes
            && reserved_bytes == estimate.total_known_payload_bytes
            && requested_bytes == estimate.total_known_payload_bytes
    ));
    assert!(second_source_state.lock().unwrap().reads.is_empty());
    assert_eq!(second_sink_state.lock().unwrap().begins, 0);
    assert_eq!(std::fs::read_dir(&second_scratch).unwrap().count(), 0);
    assert_eq!(budget.reserved_bytes(), estimate.total_known_payload_bytes);

    first_session.cancel_object_marker_out_of_core().unwrap();
    let mut first_cancelled = false;
    for _ in 0..200_000 {
        match first_session.poll_object_marker_out_of_core() {
            Err(ObjectMarkerOutOfCoreSessionError::Cancelled) => {
                first_cancelled = true;
                break;
            }
            Err(error) => panic!("unexpected cancellation result: {error}"),
            Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => {
                panic!("cancelled worker must not commit")
            }
            Ok(_) => std::thread::yield_now(),
        }
    }
    assert!(first_cancelled);
    assert_eq!(budget.reserved_bytes(), 0);
    assert!(!first_source_state.lock().unwrap().reads.is_empty());
    assert_eq!(first_sink_state.lock().unwrap().aborts, 1);
    drop(first_session);
    let _ = std::fs::remove_dir_all(shared_scratch);

    let (retry_graph, retry_input, retry_output) = graph(format, true, WIDTH, HEIGHT);
    let (mut retry_source, _) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut retry_source, RECTANGLE);
    let retry_sink_state = Arc::new(Mutex::new(SinkState::default()));
    let mut retry_session = GraphSession::new_object_marker_out_of_core(
        retry_graph,
        retry_input,
        retry_output,
        descriptor(format, WIDTH, HEIGHT),
        retry_source,
        FixtureSink(retry_sink_state.clone()),
        second_options,
    )
    .unwrap();
    assert_eq!(budget.reserved_bytes(), estimate.total_known_payload_bytes);
    let mut completed = false;
    for _ in 0..200_000 {
        match retry_session.poll_object_marker_out_of_core().unwrap() {
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. }) => {
                completed = true;
                break;
            }
            _ => std::thread::yield_now(),
        }
    }
    assert!(
        completed,
        "retry worker must finish after the first lease is released"
    );
    assert_eq!(budget.reserved_bytes(), 0);
    assert_eq!(retry_sink_state.lock().unwrap().commits, 1);
    drop(retry_session);
    let _ = std::fs::remove_dir_all(second_scratch);
}

#[cfg(panic = "unwind")]
#[test]
fn sink_panic_after_begin_aborts_once_and_returns_typed_worker_panic() {
    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, true, WIDTH, HEIGHT);
    let (source, _) = source(format, None, WIDTH, HEIGHT);
    let sink_state = Arc::new(Mutex::new(SinkState {
        panic_label_page: Some(0),
        ..SinkState::default()
    }));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor),
    )
    .unwrap();

    let error = loop {
        match session.poll_object_marker_out_of_core() {
            Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => {
                panic!("a panicking sink must not commit")
            }
            Ok(_) => std::thread::yield_now(),
            Err(error) => break error,
        }
    };
    assert!(matches!(
        error,
        ObjectMarkerOutOfCoreSessionError::WorkerPanicked {
            phase: ObjectMarkerOutOfCorePhase::LabelOutput
        }
    ));
    let state = sink_state.lock().unwrap();
    assert_eq!(state.begins, 1);
    assert_eq!(state.aborts, 1);
    assert_eq!(state.commits, 0);
    assert!(state.labels.is_none());
    drop(state);
    drop(session);
    let _ = std::fs::remove_dir_all(scratch);
}

#[test]
fn dropping_session_cancels_and_joins_worker_before_returning() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let format = PixelFormat::Rgba8;
    let (graph, input, output) = graph(format, false, WIDTH, HEIGHT);
    let (source, _) = source(format, None, WIDTH, HEIGHT);
    let callback_exited = Arc::new(AtomicBool::new(false));
    let sink_state = Arc::new(Mutex::new(SinkState {
        pause_on_label_page: Some(1),
        callback_exited: Some(callback_exited.clone()),
        ..SinkState::default()
    }));
    let scratch = scratch_directory();
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        source,
        FixtureSink(sink_state.clone()),
        options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor),
    )
    .unwrap();

    let mut reached_blocked_callback = false;
    for _ in 0..100_000 {
        match session.poll_object_marker_out_of_core().unwrap() {
            Some(ObjectMarkerOutOfCoreEvent::Progress {
                phase: ObjectMarkerOutOfCorePhase::LabelOutput,
                completed_pages: 1,
                ..
            }) => {
                reached_blocked_callback = true;
                break;
            }
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. }) => {
                panic!("the fixture must be dropped before transaction completion")
            }
            _ => std::thread::yield_now(),
        }
    }
    assert!(reached_blocked_callback);
    drop(session);
    assert!(
        callback_exited.load(Ordering::Acquire),
        "Drop must request cancellation and join before returning"
    );
    let state = sink_state.lock().unwrap();
    assert_eq!(state.commits, 0);
    assert_eq!(state.aborts, 1);
    assert!(state.labels.is_none());
    drop(state);
    let _ = std::fs::remove_dir_all(scratch);
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn jacobi_worker_submit_rejection_preserves_error_and_releases_resources() {
    let format = PixelFormat::Rgba8;
    let (initial_graph, input, output) = graph(format, false, WIDTH, HEIGHT);
    let (mut initial_source, source_state) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut initial_source, RECTANGLE);
    let sink_state = Arc::new(Mutex::new(SinkState::default()));
    let scratch = scratch_directory();
    let budget = ObjectMarkerOutOfCoreResourceBudget::new(u64::MAX);
    let options = ObjectMarkerOutOfCoreOptions {
        watershed_page_shape: Some(ObjectMarkerWatershedPageShape::new(16, 16)),
        shared_resource_budget: Some(budget.clone()),
        ..options(scratch.clone(), ObjectMarkerOutOfCorePageOrder::RowMajor)
    };
    let mut session = GraphSession::new_object_marker_out_of_core_with_submit_failure_for_test(
        initial_graph,
        input,
        output,
        descriptor(format, WIDTH, HEIGHT),
        initial_source,
        FixtureSink(sink_state.clone()),
        options.clone(),
    )
    .expect("submit failure session should pass preflight");

    let error = loop {
        match session.poll_object_marker_out_of_core() {
            Ok(Some(ObjectMarkerOutOfCoreEvent::Complete { .. })) => {
                panic!("an injected submit rejection must prevent publication")
            }
            Ok(_) => std::thread::yield_now(),
            Err(error) => break error,
        }
    };
    assert!(matches!(
        error,
        ObjectMarkerOutOfCoreSessionError::Watershed(error)
            if matches!(
                *error,
                fluxen::graph::ObjectWatershedPagedSessionError::Session(
                    fluxen::ProcessingSessionError::Backend(
                        fluxen::WgpuBackendError::InjectedSubmitFailure
                    )
                )
            )
    ));
    assert!(!source_state.lock().unwrap().reads.is_empty());
    let sink = sink_state.lock().unwrap();
    assert_eq!(sink.begins, 0);
    assert_eq!(sink.commits, 0);
    assert_eq!(sink.aborts, 0);
    assert!(sink.labels.is_none());
    assert!(sink.rings.is_empty());
    drop(sink);
    drop(session);
    assert_eq!(budget.reserved_bytes(), 0);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);

    let (retry_graph, retry_input, retry_output) = graph(format, false, WIDTH, HEIGHT);
    let (mut retry_source, _) = source(format, None, WIDTH, HEIGHT);
    set_white_rectangle(&mut retry_source, RECTANGLE);
    let retry_sink_state = Arc::new(Mutex::new(SinkState::default()));
    let mut retry = GraphSession::new_object_marker_out_of_core(
        retry_graph,
        retry_input,
        retry_output,
        descriptor(format, WIDTH, HEIGHT),
        retry_source,
        FixtureSink(retry_sink_state.clone()),
        options,
    )
    .expect("released quota should admit a healthy OOC retry");
    loop {
        if matches!(
            retry.poll_object_marker_out_of_core().unwrap(),
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. })
        ) {
            break;
        }
    }
    assert_eq!(
        retry_sink_state.lock().unwrap().labels,
        Some(rectangle_cpu_reference(WIDTH, HEIGHT, RECTANGLE).0)
    );
    assert_eq!(retry_sink_state.lock().unwrap().commits, 1);
    drop(retry);
    assert_eq!(budget.reserved_bytes(), 0);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir_all(scratch).unwrap();
}
