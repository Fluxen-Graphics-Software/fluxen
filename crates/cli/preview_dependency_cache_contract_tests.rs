//! Native Viewer contracts for exact selected-dependency preview reuse.

use super::*;

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
static FIXTURE_NUMBER: AtomicU64 = AtomicU64::new(0);

struct ViewerFixture {
    directory: PathBuf,
    source_cache: Mutex<PreviewStillSourceCache>,
    result_cache: Mutex<PreviewResultCache>,
}

impl ViewerFixture {
    fn new() -> Self {
        let number = FIXTURE_NUMBER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "mforge-viewer-dependencies-{}-{number}",
            std::process::id()
        ));
        fs::create_dir(&directory).expect("Viewer dependency fixture directory");
        let fixture = Self {
            directory,
            source_cache: Mutex::default(),
            result_cache: Mutex::default(),
        };
        let pixels = (0..HEIGHT)
            .flat_map(|y| {
                (0..WIDTH).flat_map(move |x| {
                    [
                        ((x * 13 + y * 7 + 19) % 211) as u8,
                        ((x * 5 + y * 17 + 31) % 197) as u8,
                        ((x * 23 + y * 3 + 11) % 223) as u8,
                        255,
                    ]
                })
            })
            .collect::<Vec<_>>();
        image::save_buffer(
            fixture.source_path(),
            &pixels,
            WIDTH,
            HEIGHT,
            image::ColorType::Rgba8,
        )
        .expect("encode uneven RGBA8 dependency fixture");
        fixture
    }

    fn source_path(&self) -> PathBuf {
        self.directory.join("plate.png")
    }

    fn graph(&self, ancestor_stops: f32, sibling_stops: f32) -> FilterGraph {
        filtergraph::parse(
            &[format!("plate=still:{}", self.source_path().display())],
            &format!(
                "[plate]exposure=stops={ancestor_stops}[lit];[lit]sobel[edges];\
                 [plate]exposure=stops={sibling_stops}[neighbor]"
            ),
            filtergraph::Syntax::Ffmpeg,
            &["[edges]".into(), "[neighbor]".into()],
            false,
        )
        .expect("parse the selected Exposure-to-Sobel graph and sibling branch")
    }

    fn render(
        &self,
        graph: &FilterGraph,
        quality: PreviewQuality,
        region: Option<Roi>,
    ) -> std::result::Result<PreviewFrame, String> {
        run_tui_preview_request_with_result_cache(
            graph.clone(),
            "edges".into(),
            PreviewRequest {
                cache_eligible: true,
                quality,
                region,
                frame_index: 0,
                animation_document: None,
            },
            &self.source_cache,
            &self.result_cache,
        )
    }
}

impl Drop for ViewerFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.directory);
    }
}

fn first_preview(result: std::result::Result<PreviewFrame, String>) -> Option<PreviewFrame> {
    match result {
        Ok(frame) => Some(frame),
        Err(error)
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1")
                && super::tests::is_gpu_unavailable_error(&error) =>
        {
            eprintln!("SKIP Viewer dependency cache contract: GPU unavailable: {error}");
            None
        }
        Err(error) => panic!("preview the selected dependency graph: {error}"),
    }
}

fn assert_cache_hit(actual: &PreviewFrame, expected: &PreviewFrame, operation: &str) {
    assert_eq!(actual.timings.result_cache_hit, Some(true), "{operation}");
    assert_eq!(actual.timings.graph_build, None, "{operation}");
    assert_eq!(actual.timings.session_setup, None, "{operation}");
    assert_eq!(actual.timings.submit_readback, None, "{operation}");
    assert_eq!(actual.output_label, expected.output_label, "{operation}");
    assert_eq!(
        (actual.width, actual.height),
        (expected.width, expected.height),
        "{operation}"
    );
    assert_eq!(actual.region, expected.region, "{operation}");
    assert_eq!(actual.quality, expected.quality, "{operation}");
    assert_eq!(actual.frame_index, expected.frame_index, "{operation}");
    assert_eq!(
        actual.timestamp_seconds.to_bits(),
        expected.timestamp_seconds.to_bits(),
        "{operation}"
    );
    assert_eq!(actual.pixels, expected.pixels, "{operation}");
}

fn assert_cache_miss(frame: &PreviewFrame, operation: &str) {
    assert_eq!(frame.timings.result_cache_hit, Some(false), "{operation}");
    assert!(frame.timings.graph_build.is_some(), "{operation}");
    assert!(frame.timings.session_setup.is_some(), "{operation}");
    assert!(frame.timings.submit_readback.is_some(), "{operation}");
}

#[test]
fn selected_dependency_cache_ignores_sibling_edits_and_keeps_undo_results() {
    let viewer = ViewerFixture::new();
    let original = viewer.graph(0.5, 0.25);
    let sibling_changed = viewer.graph(0.5, -0.75);
    let ancestor_changed = viewer.graph(-1.5, -0.75);

    let Some(first) = first_preview(viewer.render(&original, PreviewQuality::Full, None)) else {
        return;
    };
    assert_cache_miss(&first, "first selected render");
    let warm = viewer
        .render(&original, PreviewQuality::Full, None)
        .expect("warm original selected result");
    assert_cache_hit(&warm, &first, "repeat original");

    let sibling = viewer
        .render(&sibling_changed, PreviewQuality::Full, None)
        .expect("preview after editing the sibling branch");
    assert_cache_hit(&sibling, &first, "sibling edit");

    let changed = viewer
        .render(&ancestor_changed, PreviewQuality::Full, None)
        .expect("preview after editing the selected Exposure ancestor");
    assert_cache_miss(&changed, "selected ancestor edit");
    assert_ne!(
        changed.pixels, first.pixels,
        "selected ancestor changes pixels"
    );

    let undone = viewer
        .render(&sibling_changed, PreviewQuality::Full, None)
        .expect("undo the selected ancestor edit while keeping the sibling edit");
    assert_cache_hit(&undone, &first, "selected ancestor undo");
}

fn assert_roi_matches_full(actual: &PreviewFrame, full: &PreviewFrame, region: Roi) {
    assert_eq!(actual.region, Some(region));
    assert_eq!(actual.quality, PreviewQuality::Full);
    assert_eq!((actual.width, actual.height), (region.width, region.height));
    let row_bytes = (full.width * 4) as usize;
    let pixel_offset = (region.x * 4) as usize;
    let crop_row_bytes = (region.width * 4) as usize;
    let expected = full
        .pixels
        .chunks_exact(row_bytes)
        .skip(region.y as usize)
        .take(region.height as usize)
        .flat_map(|row| {
            row[pixel_offset..pixel_offset + crop_row_bytes]
                .iter()
                .copied()
        })
        .collect::<Vec<_>>();
    assert_eq!(actual.pixels, expected, "pixels in {region:?}");
}

#[test]
fn selected_dependency_cache_keys_exact_roi_and_half_independently() {
    let viewer = ViewerFixture::new();
    let graph = viewer.graph(0.5, 0.25);
    let first_region = Roi::new(2, 3, 7, 5).unwrap();
    let second_region = Roi::new(6, 5, 7, 5).unwrap();

    let Some(full) = first_preview(viewer.render(&graph, PreviewQuality::Full, None)) else {
        return;
    };
    assert_cache_miss(&full, "first Full render");
    assert_eq!((full.width, full.height), (WIDTH, HEIGHT));

    let first_roi = viewer
        .render(&graph, PreviewQuality::Full, Some(first_region))
        .expect("render first exact ROI");
    assert_cache_miss(&first_roi, "first exact ROI");
    assert_roi_matches_full(&first_roi, &full, first_region);

    let second_roi = viewer
        .render(&graph, PreviewQuality::Full, Some(second_region))
        .expect("render shifted same-size ROI");
    assert_cache_miss(&second_roi, "shifted same-size ROI");
    assert_roi_matches_full(&second_roi, &full, second_region);
    assert_ne!(second_roi.pixels, first_roi.pixels);

    let repeated_roi = viewer
        .render(&graph, PreviewQuality::Full, Some(first_region))
        .expect("reuse first exact ROI");
    assert_cache_hit(&repeated_roi, &first_roi, "repeat first ROI");

    let half = viewer
        .render(&graph, PreviewQuality::Half, None)
        .expect("render first Half preview");
    assert_cache_miss(&half, "first Half render");
    assert_eq!((half.width, half.height), (9, 7));
    assert_eq!(half.quality, PreviewQuality::Half);
    assert_eq!(half.region, None);

    let repeated_half = viewer
        .render(&graph, PreviewQuality::Half, None)
        .expect("reuse Half preview");
    assert_cache_hit(&repeated_half, &half, "repeat Half");

    let full_again = viewer
        .render(&graph, PreviewQuality::Full, None)
        .expect("reuse Full preview after ROI and Half requests");
    assert_cache_hit(&full_again, &full, "repeat Full");
}
