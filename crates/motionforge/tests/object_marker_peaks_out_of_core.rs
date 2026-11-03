use motionforge::algorithms::{
    ObjectMarkerOutOfCorePageOrder, ObjectMarkerOutOfCorePeaksOptions,
    ObjectMarkerOutOfCorePeaksPageSink, ObjectMarkerOutOfCorePeaksPageSource,
    ObjectMarkerOutOfCorePeaksPhase, ObjectMarkerOutOfCorePeaksPlan, ScratchIoByteCounts,
    add_object_peaks_to_graph,
};
use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource, RenderGraph};
use motionforge::prelude::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
};
use motionforge::{GraphOutputValue, GraphSession};
use std::io;

const WIDTH: usize = 33;
const HEIGHT: usize = 17;
const PAGE_WIDTH: usize = 16;
const PAGE_HEIGHT: usize = 16;
const BLUR_RADIUS: i32 = 4;

struct Source {
    width: usize,
    distance: Vec<f32>,
    foreground: Vec<u8>,
    requests: Vec<u64>,
    incomplete_at: Option<u64>,
    fail_at: Option<u64>,
}

impl ObjectMarkerOutOfCorePeaksPageSource for Source {
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        distance: &mut [f32],
        foreground: &mut [u8],
    ) -> io::Result<usize> {
        self.requests.push(page_index);
        if self.fail_at == Some(page_index) {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "injected source failure",
            ));
        }
        let pixels = extent[0] as usize * extent[1] as usize;
        for y in 0..extent[1] as usize {
            for x in 0..extent[0] as usize {
                let global = (origin[1] as usize + y) * self.width + origin[0] as usize + x;
                let local = y * extent[0] as usize + x;
                distance[local] = self.distance[global];
                foreground[local] = self.foreground[global];
            }
        }
        if self.incomplete_at == Some(page_index) {
            Ok(pixels.saturating_sub(1))
        } else {
            Ok(pixels)
        }
    }
}

#[derive(Default)]
struct Sink {
    begins: usize,
    commits: usize,
    aborts: usize,
    pages: Vec<u64>,
    width: usize,
    staged: Option<Vec<u8>>,
    published: Option<Vec<u8>>,
    fail_write_at: Option<u64>,
    fail_abort: bool,
    retain_smoothed_distance: bool,
    smoothed_distance: Vec<f32>,
}

impl ObjectMarkerOutOfCorePeaksPageSink for Sink {
    fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
        self.begins += 1;
        self.width = extent[0] as usize;
        self.staged = Some(vec![u8::MAX; extent[0] as usize * extent[1] as usize]);
        self.smoothed_distance = vec![f32::NAN; extent[0] as usize * extent[1] as usize];
        Ok(())
    }

    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        peaks: &[u8],
    ) -> io::Result<()> {
        self.pages.push(page_index);
        if self.fail_write_at == Some(page_index) {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "injected sink failure",
            ));
        }
        let width = self.width;
        let staged = self.staged.as_mut().unwrap();
        for y in 0..extent[1] as usize {
            for x in 0..extent[0] as usize {
                let global = (origin[1] as usize + y) * width + origin[0] as usize + x;
                let local = y * extent[0] as usize + x;
                staged[global] = peaks[local];
            }
        }
        Ok(())
    }

    fn commit(&mut self) -> io::Result<()> {
        self.commits += 1;
        self.published = self.staged.take();
        Ok(())
    }

    fn abort(&mut self) -> io::Result<()> {
        self.aborts += 1;
        self.staged = None;
        if self.fail_abort {
            Err(io::Error::other("injected abort failure"))
        } else {
            Ok(())
        }
    }

    fn wants_smoothed_distance(&self) -> bool {
        self.retain_smoothed_distance
    }

    fn write_smoothed_distance_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        distance: &[f32],
    ) -> io::Result<()> {
        for y in 0..extent[1] as usize {
            for x in 0..extent[0] as usize {
                self.smoothed_distance
                    [(origin[1] as usize + y) * self.width + origin[0] as usize + x] =
                    distance[y * extent[0] as usize + x];
            }
        }
        Ok(())
    }
}

fn scratch_directory() -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_DIRECTORY: AtomicU64 = AtomicU64::new(0);
    let unique = NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "motionforge-object-peaks-ooc-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir(&path).unwrap();
    path
}

fn plan(
    width: usize,
    height: usize,
    page_width: usize,
    page_height: usize,
    radius: u32,
) -> ObjectMarkerOutOfCorePeaksPlan {
    ObjectMarkerOutOfCorePeaksPlan::new(
        width as u32,
        height as u32,
        page_width as u32,
        page_height as u32,
        radius,
    )
    .unwrap()
}

fn make_options(
    scratch_directory: std::path::PathBuf,
    plan: ObjectMarkerOutOfCorePeaksPlan,
    page_order: ObjectMarkerOutOfCorePageOrder,
) -> ObjectMarkerOutOfCorePeaksOptions {
    ObjectMarkerOutOfCorePeaksOptions {
        scratch_directory,
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        page_order,
    }
}

fn fixture() -> (Vec<f32>, Vec<u8>) {
    let mut distance = vec![0.0; WIDTH * HEIGHT];
    let mut foreground = vec![1; WIDTH * HEIGHT];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let index = y * WIDTH + x;
            distance[index] = 0.5 + ((x * 13 + y * 7) % 23) as f32 / 10.0;
            if (x + 2 * y) % 29 == 0 {
                foreground[index] = 0;
            }
        }
    }
    // A wide equal-height plateau checks that all tied local maxima survive.
    for x in 13..20 {
        distance[8 * WIDTH + x] = 8.0;
    }
    // Threshold boundary and clear margin samples exercise the inclusive 0.5 rule.
    distance[0] = 0.5;
    distance[1] = f32::from_bits(0.5_f32.to_bits() - 1);
    foreground[2] = 0;
    // A strong local maximum under a clear foreground mask must not become a peak.
    distance[5 * WIDTH + 5] = 100.0;
    foreground[5 * WIDTH + 5] = 0;
    (distance, foreground)
}

fn gaussian_weights() -> [f32; 9] {
    let mut weights = std::array::from_fn(|index| {
        let offset = index as i32 - BLUR_RADIUS;
        let squared = offset * offset;
        (-(squared as f32) * (1.0_f32 / 2.0_f32)).exp()
    });
    let sum = weights.iter().copied().sum::<f32>();
    for weight in &mut weights {
        *weight /= sum;
    }
    weights
}

fn clamp_coordinate(value: i32, limit: usize) -> usize {
    value.clamp(0, limit as i32 - 1) as usize
}

fn gaussian_reference(distance: &[f32], width: usize, height: usize) -> Vec<f32> {
    let weights = gaussian_weights();
    let mut horizontal = vec![0.0_f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut value = 0.0_f32;
            for offset in -BLUR_RADIUS..=BLUR_RADIUS {
                let sample_x = clamp_coordinate(x as i32 + offset, width);
                value += distance[y * width + sample_x] * weights[(offset + BLUR_RADIUS) as usize];
            }
            horizontal[y * width + x] = value;
        }
    }

    let mut blurred = vec![0.0_f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut value = 0.0_f32;
            for offset in -BLUR_RADIUS..=BLUR_RADIUS {
                let sample_y = clamp_coordinate(y as i32 + offset, height);
                value +=
                    horizontal[sample_y * width + x] * weights[(offset + BLUR_RADIUS) as usize];
            }
            blurred[y * width + x] = value;
        }
    }
    blurred
}

fn ellipse_row_radius(radius: u32, dy: i32) -> u32 {
    let radius = radius as i32;
    let ratio = dy as f32 / radius as f32;
    (radius as f32 * (1.0 - ratio * ratio).max(0.0).sqrt()).round() as u32
}

fn peak_reference(
    distance: &[f32],
    foreground: &[u8],
    width: usize,
    height: usize,
    radius: u32,
) -> Vec<u8> {
    let blurred = gaussian_reference(distance, width, height);
    let radius_i32 = radius as i32;
    let mut peaks = vec![0; width * height];
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let center = blurred[index];
            let mut maximum = 0.0_f32;
            for dy in -radius_i32..=radius_i32 {
                let sample_y = clamp_coordinate(y as i32 + dy, height);
                let row_radius = ellipse_row_radius(radius, dy) as i32;
                let left = clamp_coordinate(x as i32 - row_radius, width);
                let right = clamp_coordinate(x as i32 + row_radius, width);
                for sample_x in left..=right {
                    maximum = maximum.max(blurred[sample_y * width + sample_x]);
                }
            }
            let tolerance = 1.0e-6 * maximum.abs().clamp(1.0, 1.0e20);
            peaks[index] = u8::from(
                center >= 0.5
                    && (center >= maximum || maximum - center <= tolerance)
                    && foreground[index] == 1,
            );
        }
    }
    peaks
}

fn make_source(width: usize, _height: usize, distance: &[f32], foreground: &[u8]) -> Source {
    Source {
        width,
        distance: distance.to_vec(),
        foreground: foreground.to_vec(),
        requests: Vec::new(),
        incomplete_at: None,
        fail_at: None,
    }
}

#[cfg(feature = "wgpu")]
fn execute_resident_peak_graph(width: usize, height: usize, distance: &[f32]) -> Option<Vec<u8>> {
    let descriptor = TextureDesc::rgba32_float_2d(
        width as u32,
        height as u32,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let pixels = distance
        .iter()
        .flat_map(|&value| [value, 0.0, 0.0, 1.0])
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let peaks = add_object_peaks_to_graph(&mut graph, input, 1).unwrap();
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "peaks",
        OutputResource::Texture(peaks),
    )])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
            panic!("required GPU cannot execute the resident peak graph: {error}");
        }
        Err(error) => {
            eprintln!("skipping resident near-tie peak comparison: {error}");
            return None;
        }
    };
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_outputs(frame, pixels).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let output = batch.outputs.into_iter().next().unwrap().value;
    let GraphOutputValue::Texture { pixels, .. } = output else {
        panic!("peak output must be an RGBA8 texture");
    };
    Some(
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| u8::from(pixel[0] >= 128))
            .collect(),
    )
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_near_tie_peak_policy_matches_out_of_core_across_page_orders() {
    const WIDTH: usize = 33;
    const HEIGHT: usize = 17;
    const LOWER_X: usize = 15;
    const HIGHER_X: usize = 16;
    const Y: usize = 8;

    for scale in [1.0_f32, 8.0, 128.0] {
        let index = Y * WIDTH + LOWER_X;
        let mut base = vec![0.0_f32; WIDTH * HEIGHT];
        for y in 4..=12 {
            for x in LOWER_X..=HIGHER_X {
                base[y * WIDTH + x] = scale;
            }
        }

        let probe_delta = scale * 1.0e-3;
        let mut probe = base.clone();
        probe[index] -= probe_delta;
        let probe_blurred = gaussian_reference(&probe, WIDTH, HEIGHT);
        let higher_index = Y * WIDTH + HIGHER_X;
        let maximum = probe_blurred[index - 1]
            .max(probe_blurred[index + 1])
            .max(probe_blurred[index - WIDTH])
            .max(probe_blurred[index + WIDTH])
            .max(probe_blurred[higher_index]);
        let coefficient = (maximum - probe_blurred[index]) / probe_delta;
        let tolerance = 1.0e-6 * maximum.abs().clamp(1.0, 1.0e20);
        for (side, ratio) in [("inside", 0.9_f32), ("outside", 1.1_f32)] {
            let delta = (tolerance * ratio / coefficient).max(f32::EPSILON * scale * 8.0);
            let mut distance = base.clone();
            distance[index] = scale - delta;
            let blurred = gaussian_reference(&distance, WIDTH, HEIGHT);
            let neighborhood_max = blurred[index - 1]
                .max(blurred[index + 1])
                .max(blurred[index - WIDTH])
                .max(blurred[index + WIDTH])
                .max(blurred[higher_index]);
            let difference = neighborhood_max - blurred[index];
            let tolerance = 1.0e-6 * neighborhood_max.abs().clamp(1.0, 1.0e20);
            assert_eq!(
                difference <= tolerance,
                side == "inside",
                "fixture must lie {side} the near-tie threshold at scale {scale}: difference={difference}, tolerance={tolerance}"
            );

            let foreground = vec![1_u8; WIDTH * HEIGHT];
            let expected = peak_reference(&distance, &foreground, WIDTH, HEIGHT, 1);
            assert_eq!(expected[index], u8::from(side == "inside"));
            assert_eq!(expected[higher_index], 1);
            let resident = execute_resident_peak_graph(WIDTH, HEIGHT, &distance)
                .expect("required GPU must execute the resident peak graph");
            assert_eq!(
                resident, expected,
                "resident GPU mismatch at scale {scale} {side}"
            );

            for page_order in [
                ObjectMarkerOutOfCorePageOrder::RowMajor,
                ObjectMarkerOutOfCorePageOrder::Reverse,
            ] {
                let plan = plan(WIDTH, HEIGHT, PAGE_WIDTH, PAGE_HEIGHT, 1);
                let scratch = scratch_directory();
                let options = make_options(scratch.clone(), plan, page_order);
                let mut source = make_source(WIDTH, HEIGHT, &distance, &foreground);
                let mut sink = Sink::default();
                plan.execute(&mut source, &mut sink, &options, |_| false)
                    .unwrap();
                assert_eq!(
                    sink.published.unwrap(),
                    expected,
                    "out-of-core mismatch at scale {scale} {side}, order {page_order:?}"
                );
                assert_eq!(sink.commits, 1);
                assert_eq!(sink.aborts, 0);
                assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
                std::fs::remove_dir(scratch).unwrap();
            }
        }
    }
}

#[test]
fn paged_gaussian_and_ellipse_peaks_match_independent_whole_frame_oracle() {
    let (distance, foreground) = fixture();
    let expected = peak_reference(&distance, &foreground, WIDTH, HEIGHT, 3);
    assert!(expected.contains(&0));
    assert!(expected.contains(&1));
    assert_eq!(
        expected[5 * WIDTH + 5],
        0,
        "background masks even a strong maximum"
    );
    let plan = plan(WIDTH, HEIGHT, PAGE_WIDTH, PAGE_HEIGHT, 3);
    assert_eq!(plan.page_count(), 6);
    assert_eq!(plan.scratch_bytes(), 9 * (WIDTH * HEIGHT) as u64);

    for page_order in [
        ObjectMarkerOutOfCorePageOrder::RowMajor,
        ObjectMarkerOutOfCorePageOrder::Reverse,
    ] {
        let scratch = scratch_directory();
        let options = make_options(scratch.clone(), plan, page_order);
        let mut source = make_source(WIDTH, HEIGHT, &distance, &foreground);
        let mut sink = Sink::default();
        let report = plan
            .execute(&mut source, &mut sink, &options, |_| false)
            .unwrap();

        assert_eq!(report.page_count, 6);
        assert_eq!(report.peak_scratch_bytes, plan.scratch_bytes());
        assert_eq!(
            report.peak_page_working_bytes,
            plan.maximum_page_working_bytes()
        );
        assert_eq!(source.requests.len(), 6);
        assert_eq!(
            source.requests,
            match page_order {
                ObjectMarkerOutOfCorePageOrder::RowMajor => vec![0, 1, 2, 3, 4, 5],
                ObjectMarkerOutOfCorePageOrder::Reverse => vec![5, 4, 3, 2, 1, 0],
            }
        );
        assert_eq!(sink.pages, [0, 1, 2, 3, 4, 5]);
        assert_eq!((sink.begins, sink.commits, sink.aborts), (1, 1, 0));
        let actual = sink.published.unwrap();
        assert!(actual.iter().all(|sample| *sample <= 1));
        assert_eq!(actual, expected);
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
        std::fs::remove_dir(scratch).unwrap();
    }
}

#[test]
fn gaussian_and_peak_windows_stream_without_changing_results_or_rereading_blurred_plane() {
    let (distance, foreground) = fixture();
    let expected = peak_reference(&distance, &foreground, WIDTH, HEIGHT, 3);
    let maximum_radius_plan = plan(WIDTH, HEIGHT, PAGE_WIDTH, PAGE_HEIGHT, 250);
    let plan = plan(WIDTH, HEIGHT, PAGE_WIDTH, PAGE_HEIGHT, 3);
    let scratch = scratch_directory();
    let options = make_options(
        scratch.clone(),
        plan,
        ObjectMarkerOutOfCorePageOrder::Reverse,
    );
    let mut source = make_source(WIDTH, HEIGHT, &distance, &foreground);
    let mut sink = Sink::default();
    let counts = ScratchIoByteCounts::default();

    plan.execute_with_scratch_io_counts(
        &mut source,
        &mut sink,
        &options,
        |_| false,
        counts.clone(),
    )
    .unwrap();

    assert_eq!(sink.published.unwrap(), expected);
    assert_eq!(
        counts.bytes_read(),
        10 * (WIDTH * HEIGHT) as u64,
        "fused peak streaming must eliminate the separate blurred-plane read: {counts:?}"
    );
    assert!(!counts.overflowed());
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();

    let expected_peak_working_bytes = (WIDTH as u64 * 26)
        + (WIDTH as u64 * 9 * std::mem::size_of::<f32>() as u64)
        + (501 * std::mem::size_of::<f32>() as u64)
        + (WIDTH as u64 * 501 * std::mem::size_of::<f32>() as u64);
    assert_eq!(
        maximum_radius_plan.maximum_page_working_bytes(),
        expected_peak_working_bytes
    );
}

#[test]
fn facade_sink_can_stream_gaussian_smoothed_distance_pages() {
    let (distance, foreground) = fixture();
    let expected = gaussian_reference(&distance, WIDTH, HEIGHT);
    let plan = plan(WIDTH, HEIGHT, PAGE_WIDTH, PAGE_HEIGHT, 3);
    let scratch = scratch_directory();
    let options = make_options(
        scratch.clone(),
        plan,
        ObjectMarkerOutOfCorePageOrder::Reverse,
    );
    let mut source = make_source(WIDTH, HEIGHT, &distance, &foreground);
    let mut sink = Sink {
        retain_smoothed_distance: true,
        ..Sink::default()
    };

    plan.execute(&mut source, &mut sink, &options, |_| false)
        .unwrap();

    assert_eq!(sink.smoothed_distance, expected);
    assert_eq!(sink.commits, 1);
    assert_eq!(sink.aborts, 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn tiny_constant_plateau_and_positive_infinity_preserve_peak_ties() {
    for radius in [1, 250] {
        let plan = plan(1, 1, 1, 1, radius);
        for (value, foreground, expected_peak) in [
            (0.5, 1, 1),
            (0.49, 1, 0),
            (0.51, 1, 1),
            (0.75, 0, 0),
            (f32::INFINITY, 1, 1),
        ] {
            let scratch = scratch_directory();
            let options = make_options(
                scratch.clone(),
                plan,
                ObjectMarkerOutOfCorePageOrder::RowMajor,
            );
            let mut source = make_source(1, 1, &[value], &[foreground]);
            let mut sink = Sink::default();
            plan.execute(&mut source, &mut sink, &options, |_| false)
                .unwrap();
            assert_eq!(
                sink.published.unwrap(),
                [expected_peak],
                "radius {radius}, value {value}, mask {foreground}"
            );
            assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
            std::fs::remove_dir(scratch).unwrap();
        }
    }

    let width = 7;
    let height = 1;
    let distance = vec![4.0; width * height];
    let foreground = vec![1; width * height];
    let plan = plan(width, height, 3, 1, 1);
    let scratch = scratch_directory();
    let options = make_options(
        scratch.clone(),
        plan,
        ObjectMarkerOutOfCorePageOrder::Reverse,
    );
    let mut source = make_source(width, height, &distance, &foreground);
    let mut sink = Sink::default();
    plan.execute(&mut source, &mut sink, &options, |_| false)
        .unwrap();
    assert_eq!(sink.published.unwrap(), vec![1; width]);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn quota_rejection_precedes_source_sink_and_scratch_side_effects() {
    let (distance, foreground) = fixture();
    let plan = plan(WIDTH, HEIGHT, PAGE_WIDTH, PAGE_HEIGHT, 2);
    for (maximum_scratch_bytes, maximum_page_working_bytes, expected_kind, required_bytes) in [
        (
            plan.scratch_bytes() - 1,
            plan.maximum_page_working_bytes(),
            motionforge::algorithms::ObjectMarkerOutOfCorePeaksBudgetKind::ScratchPayload,
            plan.scratch_bytes(),
        ),
        (
            plan.scratch_bytes(),
            plan.maximum_page_working_bytes() - 1,
            motionforge::algorithms::ObjectMarkerOutOfCorePeaksBudgetKind::PageWorkingSet,
            plan.maximum_page_working_bytes(),
        ),
    ] {
        let scratch = scratch_directory();
        let options = ObjectMarkerOutOfCorePeaksOptions {
            scratch_directory: scratch.clone(),
            maximum_scratch_bytes,
            maximum_page_working_bytes,
            page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
        };
        let mut source = make_source(WIDTH, HEIGHT, &distance, &foreground);
        let mut sink = Sink::default();
        assert!(matches!(
            plan.execute(&mut source, &mut sink, &options, |_| false),
            Err(motionforge::algorithms::ObjectMarkerOutOfCorePeaksError::BudgetExceeded {
                kind,
                required_bytes: actual_required,
                maximum_bytes,
            }) if actual_required == required_bytes
                && maximum_bytes + 1 == actual_required
                && kind == expected_kind
        ));
        assert!(source.requests.is_empty());
        assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
        std::fs::remove_dir(scratch).unwrap();
    }
}

#[test]
fn invalid_incomplete_and_nonfinite_pages_fail_before_sink_begin() {
    let plan = plan(WIDTH, HEIGHT, PAGE_WIDTH, PAGE_HEIGHT, 2);
    for value in [f32::NAN, -1.0, f32::NEG_INFINITY] {
        let mut distance = vec![1.0; WIDTH * HEIGHT];
        let foreground = vec![1; WIDTH * HEIGHT];
        distance[5] = value;
        let scratch = scratch_directory();
        let options = make_options(
            scratch.clone(),
            plan,
            ObjectMarkerOutOfCorePageOrder::RowMajor,
        );
        let mut source = make_source(WIDTH, HEIGHT, &distance, &foreground);
        let mut sink = Sink::default();
        assert!(matches!(
            plan.execute(&mut source, &mut sink, &options, |_| false),
            Err(
                motionforge::algorithms::ObjectMarkerOutOfCorePeaksError::InvalidDistanceValue { .. }
            )
        ));
        assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
        std::fs::remove_dir(scratch).unwrap();
    }

    let distance = vec![1.0; WIDTH * HEIGHT];
    let mut foreground = vec![1; WIDTH * HEIGHT];
    foreground[5] = 2;
    let scratch = scratch_directory();
    let options = make_options(
        scratch.clone(),
        plan,
        ObjectMarkerOutOfCorePageOrder::RowMajor,
    );
    let mut source = make_source(WIDTH, HEIGHT, &distance, &foreground);
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(
            motionforge::algorithms::ObjectMarkerOutOfCorePeaksError::InvalidMaskValue {
                page_index: 0,
                pixel_index: 5,
                value: 2,
            }
        )
    ));
    assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();

    let scratch = scratch_directory();
    let options = make_options(
        scratch.clone(),
        plan,
        ObjectMarkerOutOfCorePageOrder::RowMajor,
    );
    let mut source = make_source(WIDTH, HEIGHT, &distance, &foreground);
    source.incomplete_at = Some(0);
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(
            motionforge::algorithms::ObjectMarkerOutOfCorePeaksError::IncompletePage {
                page_index: 0,
                expected_pixels: 256,
                actual_pixels: 255,
            }
        )
    ));
    assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn cancellation_aborts_only_after_emit_transaction_begins() {
    use ObjectMarkerOutOfCorePeaksPhase as Phase;
    let (distance, foreground) = fixture();
    let plan = plan(WIDTH, HEIGHT, PAGE_WIDTH, PAGE_HEIGHT, 2);
    for target in [
        Phase::ReadPages,
        Phase::HorizontalBlur,
        Phase::VerticalBlur,
        Phase::PeakReduction,
        Phase::EmitPages,
    ] {
        let scratch = scratch_directory();
        let options = make_options(
            scratch.clone(),
            plan,
            ObjectMarkerOutOfCorePageOrder::RowMajor,
        );
        let mut source = make_source(WIDTH, HEIGHT, &distance, &foreground);
        let mut sink = Sink::default();
        assert!(matches!(
            plan.execute(&mut source, &mut sink, &options, |phase| phase == target),
            Err(motionforge::algorithms::ObjectMarkerOutOfCorePeaksError::Cancelled {
                phase
            }) if phase == target
        ));
        assert_eq!(sink.begins, usize::from(target == Phase::EmitPages));
        assert_eq!(sink.aborts, usize::from(target == Phase::EmitPages));
        assert_eq!(sink.commits, 0);
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
        std::fs::remove_dir(scratch).unwrap();
    }
}

#[test]
fn source_and_sink_failures_remain_transactional() {
    let (distance, foreground) = fixture();
    let plan = plan(WIDTH, HEIGHT, PAGE_WIDTH, PAGE_HEIGHT, 2);
    let scratch = scratch_directory();
    let options = make_options(
        scratch.clone(),
        plan,
        ObjectMarkerOutOfCorePageOrder::RowMajor,
    );
    let mut source = make_source(WIDTH, HEIGHT, &distance, &foreground);
    source.fail_at = Some(2);
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(
            motionforge::algorithms::ObjectMarkerOutOfCorePeaksError::SourceIo {
                page_index: 2,
                ..
            }
        )
    ));
    assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();

    let scratch = scratch_directory();
    let options = make_options(
        scratch.clone(),
        plan,
        ObjectMarkerOutOfCorePageOrder::RowMajor,
    );
    let mut source = make_source(WIDTH, HEIGHT, &distance, &foreground);
    let mut sink = Sink {
        fail_write_at: Some(1),
        ..Sink::default()
    };
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(motionforge::algorithms::ObjectMarkerOutOfCorePeaksError::SinkIo { .. })
    ));
    assert_eq!((sink.begins, sink.commits, sink.aborts), (1, 0, 1));
    assert!(sink.published.is_none());
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();

    let scratch = scratch_directory();
    let options = make_options(
        scratch.clone(),
        plan,
        ObjectMarkerOutOfCorePageOrder::RowMajor,
    );
    let mut source = make_source(WIDTH, HEIGHT, &distance, &foreground);
    let mut sink = Sink {
        fail_write_at: Some(1),
        fail_abort: true,
        ..Sink::default()
    };
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(motionforge::algorithms::ObjectMarkerOutOfCorePeaksError::AbortFailed {
            failure,
            ..
        }) if matches!(
            *failure,
            motionforge::algorithms::ObjectMarkerOutOfCorePeaksError::SinkIo { .. }
        )
    ));
    assert_eq!((sink.begins, sink.commits, sink.aborts), (1, 0, 1));
    assert!(sink.published.is_none());
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}
