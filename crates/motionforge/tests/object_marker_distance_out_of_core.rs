use motionforge::algorithms::{
    ObjectMarkerOutOfCoreDistanceBudgetKind, ObjectMarkerOutOfCoreDistanceOptions,
    ObjectMarkerOutOfCoreDistancePageSink, ObjectMarkerOutOfCoreDistancePageSource,
    ObjectMarkerOutOfCoreDistancePlan, ObjectMarkerOutOfCorePageOrder,
};
use std::io;

const WIDTH: usize = 33;
const HEIGHT: usize = 17;
const PAGE_WIDTH: usize = 16;
const PAGE_HEIGHT: usize = 16;

struct MaskSource {
    width: usize,
    height: usize,
    mask: Vec<u8>,
    requests: Vec<u64>,
}

impl ObjectMarkerOutOfCoreDistancePageSource for MaskSource {
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        mask: &mut [u8],
    ) -> io::Result<()> {
        self.requests.push(page_index);
        for y in 0..extent[1] {
            for x in 0..extent[0] {
                let global = (origin[1] + y) as usize * self.width + (origin[0] + x) as usize;
                assert!(origin[1] + y < self.height as u32);
                let local = y as usize * extent[0] as usize + x as usize;
                mask[local] = self.mask[global];
            }
        }
        Ok(())
    }
}

struct IncompleteMaskSource;

impl ObjectMarkerOutOfCoreDistancePageSource for IncompleteMaskSource {
    fn read_page(
        &mut self,
        _page_index: u64,
        _origin: [u32; 2],
        _extent: [u32; 2],
        _destination: &mut [u8],
    ) -> io::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct DistanceSink {
    begins: usize,
    commits: usize,
    aborts: usize,
    pages: Vec<u64>,
    staged_distance: Option<Vec<f32>>,
    staged_foreground: Option<Vec<u8>>,
    published: Option<(Vec<f32>, Vec<u8>)>,
    width: usize,
}

impl ObjectMarkerOutOfCoreDistancePageSink for DistanceSink {
    fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
        self.begins += 1;
        self.width = extent[0] as usize;
        let pixel_count = (extent[0] * extent[1]) as usize;
        self.staged_distance = Some(vec![f32::NAN; pixel_count]);
        self.staged_foreground = Some(vec![u8::MAX; pixel_count]);
        Ok(())
    }

    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        distance: &[f32],
        foreground: &[u8],
    ) -> io::Result<()> {
        self.pages.push(page_index);
        let staged_distance = self.staged_distance.as_mut().unwrap();
        let staged_foreground = self.staged_foreground.as_mut().unwrap();
        for y in 0..extent[1] {
            for x in 0..extent[0] {
                let global = (origin[1] + y) as usize * self.width + (origin[0] + x) as usize;
                let local = y as usize * extent[0] as usize + x as usize;
                staged_distance[global] = distance[local];
                staged_foreground[global] = foreground[local];
            }
        }
        Ok(())
    }

    fn commit(&mut self) -> io::Result<()> {
        self.commits += 1;
        self.published = Some((
            self.staged_distance.take().unwrap(),
            self.staged_foreground.take().unwrap(),
        ));
        Ok(())
    }

    fn abort(&mut self) -> io::Result<()> {
        self.aborts += 1;
        self.staged_distance = None;
        self.staged_foreground = None;
        Ok(())
    }
}

fn scratch_directory() -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_DIRECTORY: AtomicU64 = AtomicU64::new(0);
    let unique = NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "motionforge-object-distance-ooc-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir(&path).unwrap();
    path
}

fn fixture() -> Vec<u8> {
    let mut mask = vec![1; WIDTH * HEIGHT];
    for (x, y) in [
        (0, 0),
        (15, 0),
        (16, 0),
        (32, 0),
        (0, 8),
        (11, 8),
        (16, 8),
        (32, 8),
        (0, 16),
        (15, 16),
        (16, 16),
        (32, 16),
    ] {
        mask[y * WIDTH + x] = 0;
    }
    mask
}

fn brute_force_reference(mask: &[u8], width: usize, height: usize) -> Vec<f32> {
    assert_eq!(mask.len(), width * height);
    let backgrounds = mask
        .iter()
        .enumerate()
        .filter_map(|(index, &value)| (value == 0).then_some((index % width, index / width)))
        .collect::<Vec<_>>();
    mask.iter()
        .enumerate()
        .map(|(index, &value)| {
            if value == 0 {
                return 0.0;
            }
            if backgrounds.is_empty() {
                return f32::INFINITY;
            }
            let x = index % width;
            let y = index / width;
            backgrounds
                .iter()
                .map(|&(background_x, background_y)| {
                    let dx = x.abs_diff(background_x) as f32;
                    let dy = y.abs_diff(background_y) as f32;
                    (dx * dx + dy * dy).sqrt()
                })
                .fold(f32::INFINITY, f32::min)
        })
        .collect()
}

#[test]
fn out_of_core_distance_matches_brute_force_and_emits_row_major_pages() {
    let plan = ObjectMarkerOutOfCoreDistancePlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
    )
    .unwrap();
    assert_eq!(plan.page_count(), 6);
    assert_eq!(plan.scratch_bytes(), 9 * (WIDTH * HEIGHT) as u64);

    let mask = fixture();
    let expected_distance = brute_force_reference(&mask, WIDTH, HEIGHT);
    for page_order in [
        ObjectMarkerOutOfCorePageOrder::RowMajor,
        ObjectMarkerOutOfCorePageOrder::Reverse,
    ] {
        let scratch = scratch_directory();
        let options = ObjectMarkerOutOfCoreDistanceOptions {
            scratch_directory: scratch.clone(),
            maximum_scratch_bytes: plan.scratch_bytes(),
            maximum_page_working_bytes: plan.maximum_page_working_bytes(),
            page_order,
        };
        let mut source = MaskSource {
            width: WIDTH,
            height: HEIGHT,
            mask: mask.clone(),
            requests: Vec::new(),
        };
        let mut sink = DistanceSink::default();

        let report = plan
            .execute(&mut source, &mut sink, &options, |_| false)
            .unwrap();

        assert_eq!(report.page_count, 6);
        assert_eq!(report.peak_scratch_bytes, plan.scratch_bytes());
        assert_eq!(
            report.peak_page_working_bytes,
            plan.maximum_page_working_bytes()
        );
        assert_eq!(
            source.requests.len(),
            6,
            "each input page is read exactly once"
        );
        assert_eq!(
            source.requests,
            match page_order {
                ObjectMarkerOutOfCorePageOrder::RowMajor => vec![0, 1, 2, 3, 4, 5],
                ObjectMarkerOutOfCorePageOrder::Reverse => vec![5, 4, 3, 2, 1, 0],
            }
        );
        assert_eq!(sink.pages, [0, 1, 2, 3, 4, 5]);
        assert_eq!((sink.begins, sink.commits, sink.aborts), (1, 1, 0));
        assert!(sink.staged_distance.is_none());
        assert!(sink.staged_foreground.is_none());
        let (actual_distance, actual_foreground) = sink.published.unwrap();
        assert_eq!(actual_foreground, mask, "RGBA32Float alpha-mask parity");
        assert_eq!(
            actual_distance, expected_distance,
            "exact nearest-background EDT"
        );
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
        std::fs::remove_dir(scratch).unwrap();
    }
}

#[test]
fn distance_column_tile_budget_and_seams_match_brute_force_reference() {
    let width = 1031;
    let height = 17;
    let page_width = 128;
    let page_height = 16;
    let mut mask = vec![1; width * height];
    for (x, y) in [
        (0, 0),
        (511, 8),
        (512, 8),
        (1023, 15),
        (1024, 16),
        (1030, 0),
    ] {
        mask[y * width + x] = 0;
    }
    let expected_distance = brute_force_reference(&mask, width, height);
    let plan = ObjectMarkerOutOfCoreDistancePlan::new(
        width as u32,
        height as u32,
        page_width as u32,
        page_height as u32,
    )
    .unwrap();
    assert!(
        plan.maximum_page_working_bytes() >= (height * 512 * 8) as u64,
        "preflight must include both 512-column vertical slabs"
    );
    assert_eq!(plan.page_count(), 18);

    for page_order in [
        ObjectMarkerOutOfCorePageOrder::RowMajor,
        ObjectMarkerOutOfCorePageOrder::Reverse,
    ] {
        let scratch = scratch_directory();
        let options = ObjectMarkerOutOfCoreDistanceOptions {
            scratch_directory: scratch.clone(),
            maximum_scratch_bytes: plan.scratch_bytes(),
            maximum_page_working_bytes: plan.maximum_page_working_bytes(),
            page_order,
        };
        let mut source = MaskSource {
            width,
            height,
            mask: mask.clone(),
            requests: Vec::new(),
        };
        let mut sink = DistanceSink::default();
        let report = plan
            .execute(&mut source, &mut sink, &options, |_| false)
            .unwrap();

        assert_eq!(report.page_count, 18);
        assert_eq!(
            report.peak_page_working_bytes,
            plan.maximum_page_working_bytes()
        );
        assert_eq!(sink.pages, (0..18).collect::<Vec<_>>());
        assert_eq!((sink.begins, sink.commits, sink.aborts), (1, 1, 0));
        let (actual_distance, actual_foreground) = sink.published.unwrap();
        assert_eq!(actual_foreground, mask);
        assert_eq!(actual_distance, expected_distance);
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
        std::fs::remove_dir(scratch).unwrap();
    }
}

#[test]
fn out_of_core_distance_quota_rejection_precedes_source_and_sink_activity() {
    let plan = ObjectMarkerOutOfCoreDistancePlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
    )
    .unwrap();
    let scratch = scratch_directory();
    let options = ObjectMarkerOutOfCoreDistanceOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes() - 1,
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
    };
    let mut source = MaskSource {
        width: WIDTH,
        height: HEIGHT,
        mask: fixture(),
        requests: Vec::new(),
    };
    let mut sink = DistanceSink::default();

    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(motionforge::algorithms::ObjectMarkerOutOfCoreDistanceError::BudgetExceeded {
            kind: ObjectMarkerOutOfCoreDistanceBudgetKind::ScratchPayload,
            required_bytes,
            maximum_bytes,
        }) if required_bytes == plan.scratch_bytes() && maximum_bytes + 1 == required_bytes
    ));
    assert!(source.requests.is_empty());
    assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
    assert!(sink.published.is_none());
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn out_of_core_distance_page_budget_rejection_precedes_source_and_sink_activity() {
    let plan = ObjectMarkerOutOfCoreDistancePlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
    )
    .unwrap();
    let scratch = scratch_directory();
    let options = ObjectMarkerOutOfCoreDistanceOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes() - 1,
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
    };
    let mut source = MaskSource {
        width: WIDTH,
        height: HEIGHT,
        mask: fixture(),
        requests: Vec::new(),
    };
    let mut sink = DistanceSink::default();

    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(motionforge::algorithms::ObjectMarkerOutOfCoreDistanceError::BudgetExceeded {
            kind: ObjectMarkerOutOfCoreDistanceBudgetKind::PageWorkingSet,
            required_bytes,
            maximum_bytes,
        }) if required_bytes == plan.maximum_page_working_bytes()
            && maximum_bytes + 1 == required_bytes
    ));
    assert!(source.requests.is_empty());
    assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
    assert!(sink.published.is_none());
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn out_of_core_distance_rejects_incomplete_page_before_sink_begin() {
    let plan = ObjectMarkerOutOfCoreDistancePlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
    )
    .unwrap();
    let scratch = scratch_directory();
    let options = ObjectMarkerOutOfCoreDistanceOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
    };
    let mut source = IncompleteMaskSource;
    let mut sink = DistanceSink::default();

    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(
            motionforge::algorithms::ObjectMarkerOutOfCoreDistanceError::InvalidMaskValue {
                page_index: 0,
                pixel_index: 0,
                value: u8::MAX,
            }
        )
    ));
    assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[cfg(feature = "wgpu")]
#[test]
fn out_of_core_distance_matches_gpu_shader_on_partial_workgroups() {
    use motionforge::algorithms::add_object_distance_to_graph;
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource, RenderGraph};
    use motionforge::prelude::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
    };
    use motionforge::{GraphOutputValue, GraphSession};

    let mask = fixture();
    let pixels = mask
        .iter()
        .flat_map(|&value| {
            let value = value * 255;
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let descriptor = TextureDesc::rgba8_2d(
        WIDTH as u32,
        HEIGHT as u32,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let distance = add_object_distance_to_graph(&mut graph, input).unwrap();
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "distance",
        OutputResource::Texture(distance),
    )])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required for out-of-core distance parity: {error}");
            }
            eprintln!("skipping out-of-core distance GPU parity: {error}");
            return;
        }
    };
    session
        .submit_outputs(
            FrameDesc {
                image: descriptor,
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
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let GraphOutputValue::Texture { pixels, .. } = &batch.outputs[0].value else {
        panic!("expected RGBA32Float GPU distance output");
    };
    let scratch = scratch_directory();
    let plan = ObjectMarkerOutOfCoreDistancePlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
    )
    .unwrap();
    let options = ObjectMarkerOutOfCoreDistanceOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        page_order: ObjectMarkerOutOfCorePageOrder::Reverse,
    };
    let mut source = MaskSource {
        width: WIDTH,
        height: HEIGHT,
        mask: mask.clone(),
        requests: Vec::new(),
    };
    let mut sink = DistanceSink::default();
    plan.execute(&mut source, &mut sink, &options, |_| false)
        .unwrap();
    let (expected_distance, expected_foreground) = sink.published.unwrap();
    assert_eq!(expected_foreground, mask);
    assert_eq!(pixels.len(), WIDTH * HEIGHT * 16);
    for index in 0..WIDTH * HEIGHT {
        let offset = index * 16;
        let actual_distance = f32::from_ne_bytes(pixels[offset..offset + 4].try_into().unwrap());
        let actual_foreground =
            f32::from_ne_bytes(pixels[offset + 12..offset + 16].try_into().unwrap());
        let expected = expected_distance[index];
        let tolerance = 2.0 * f32::EPSILON * expected.abs().max(1.0);
        assert!(
            actual_distance == expected || (actual_distance - expected).abs() <= tolerance,
            "GPU distance mismatch at ({},{}): {actual_distance} != {expected}",
            index % WIDTH,
            index / WIDTH
        );
        assert_eq!(actual_foreground, f32::from(expected_foreground[index]));
    }
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}
