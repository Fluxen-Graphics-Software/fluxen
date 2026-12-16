//! Native Viewer contracts for exact regional execution and full-graph fallback.

use super::*;
use std::path::Path;

const WIDTH: u32 = 65;
const HEIGHT: u32 = 49;
const EXPOSURE_SOBEL: &str = "[plate]exposure=stops=0.5[lit];[lit]sobel[view]";
const REPEATED_SOBEL: &str = "[plate]exposure=stops=0.5[lit];[lit]sobel[edges];[edges]sobel[view]";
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
            "mforge-viewer-exact-roi-{}-{number}",
            std::process::id()
        ));
        fs::create_dir(&directory).expect("Viewer exact ROI fixture directory");
        Self {
            directory,
            source_cache: Mutex::default(),
            result_cache: Mutex::default(),
        }
    }

    fn still_graph(&self, expression: &str) -> FilterGraph {
        let path = self.directory.join("plate.png");
        write_png(&path, 0);
        parse_graph(&format!("still:{}", path.display()), expression)
    }

    fn sequence_graph(&self, expression: &str) -> FilterGraph {
        write_png(&self.directory.join("plate_001.png"), 0);
        write_png(&self.directory.join("plate_002.png"), 71);
        let pattern = self.directory.join("plate_%03d.png");
        parse_graph(pattern.to_str().unwrap(), expression)
    }

    fn render(
        &self,
        graph: &FilterGraph,
        region: Option<Roi>,
        frame_index: u64,
    ) -> std::result::Result<PreviewFrame, String> {
        run_tui_preview_request_with_result_cache(
            graph.clone(),
            "view".into(),
            PreviewRequest {
                cache_eligible: false,
                quality: PreviewQuality::Full,
                region,
                frame_index,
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

fn parse_graph(source: &str, expression: &str) -> FilterGraph {
    filtergraph::parse(
        &[format!("plate={source}")],
        expression,
        filtergraph::Syntax::Ffmpeg,
        &["[view]".into()],
        false,
    )
    .expect("parse the fixture's selected unary graph")
}

fn write_png(path: &Path, seed: u32) {
    let pixels = (0..HEIGHT)
        .flat_map(|y| {
            (0..WIDTH).flat_map(move |x| {
                [
                    ((x * 13 + y * 7 + seed * 3 + 19) % 211) as u8,
                    ((x * 5 + y * 17 + seed * 7 + 31) % 197) as u8,
                    ((x * 23 + y * 3 + seed * 11 + 11) % 223) as u8,
                    ((x * 17 + y * 29 + seed) % 256) as u8,
                ]
            })
        })
        .collect::<Vec<_>>();
    image::save_buffer(path, &pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)
        .expect("write deterministic odd-sized RGBA8 fixture");
}

fn first_preview(result: std::result::Result<PreviewFrame, String>) -> Option<PreviewFrame> {
    match result {
        Ok(frame) => Some(frame),
        Err(error)
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1")
                && super::tests::is_gpu_unavailable_error(&error) =>
        {
            eprintln!("SKIP exact ROI execution contract: GPU unavailable: {error}");
            None
        }
        Err(error) => panic!("run exact ROI Viewer fixture: {error}"),
    }
}

fn assert_exact_full_crop(full: &PreviewFrame, regional: &PreviewFrame, region: Roi) {
    assert_eq!((full.width, full.height), (WIDTH, HEIGHT));
    assert_eq!(full.region, None);
    assert_eq!(full.timings.region_processing_extent, None);
    assert_eq!(
        (regional.width, regional.height),
        (region.width, region.height)
    );
    assert_eq!(regional.region, Some(region));
    assert_eq!(regional.quality, PreviewQuality::Full);
    assert_eq!(regional.output_label, full.output_label);
    assert_eq!(regional.frame_index, full.frame_index);
    assert_eq!(
        regional.timestamp_seconds.to_bits(),
        full.timestamp_seconds.to_bits()
    );
    assert_eq!(regional.timings.result_cache_hit, None);
    assert!(regional.timings.graph_build.is_some());
    assert!(regional.timings.submit_readback.is_some());
    assert_eq!(
        regional.pixels.len(),
        (region.width * region.height * 4) as usize
    );

    for (row, pixels) in regional
        .pixels
        .chunks_exact((region.width * 4) as usize)
        .enumerate()
    {
        let start = (((region.y as usize + row) * WIDTH as usize) + region.x as usize) * 4;
        assert_eq!(
            pixels,
            &full.pixels[start..start + pixels.len()],
            "RGBA8 differs from the full GPU render at relative row {row} of {region:?}"
        );
    }
}

#[test]
fn exact_roi_executes_selected_exposure_sobel_with_a_clipped_halo() {
    let viewer = ViewerFixture::new();
    let graph = viewer.still_graph(EXPOSURE_SOBEL);
    let Some(full) = first_preview(viewer.render(&graph, None, 0)) else {
        return;
    };

    for (roi, processing_extent) in [
        (Roi::new(19, 15, 17, 9).unwrap(), (19, 11)),
        (Roi::new(0, 0, 17, 9).unwrap(), (18, 10)),
        (Roi::new(48, 40, 17, 9).unwrap(), (18, 10)),
    ] {
        let regional = viewer
            .render(&graph, Some(roi), 0)
            .expect("render exact ROI of Exposure followed by Sobel");
        assert_exact_full_crop(&full, &regional, roi);
        assert_eq!(
            regional.timings.region_processing_extent,
            Some(processing_extent),
            "ROI {roi:?} must execute its actual compact halo extent"
        );
    }
}

#[test]
fn exact_roi_executes_at_a_nonzero_numbered_sequence_ordinal() {
    let viewer = ViewerFixture::new();
    let graph = viewer.sequence_graph(EXPOSURE_SOBEL);
    let Some(full) = first_preview(viewer.render(&graph, None, 1)) else {
        return;
    };
    assert_eq!(full.frame_index, 1);
    assert_eq!(full.timestamp_seconds, 0.04);
    let first = viewer
        .render(&graph, None, 0)
        .expect("render sequence start");
    assert_ne!(
        first.pixels, full.pixels,
        "fixture changes between sequence frames"
    );

    let region = Roi::new(19, 15, 17, 9).unwrap();
    let regional = viewer
        .render(&graph, Some(region), 1)
        .expect("render localized second frame of the PNG sequence");
    assert_exact_full_crop(&full, &regional, region);
    assert_eq!(regional.timings.region_processing_extent, Some((19, 11)));
}

#[test]
fn exact_roi_uses_full_graph_regional_readback_for_two_sobel_passes() {
    let viewer = ViewerFixture::new();
    let graph = viewer.still_graph(REPEATED_SOBEL);
    let Some(full) = first_preview(viewer.render(&graph, None, 0)) else {
        return;
    };

    let region = Roi::new(19, 15, 17, 9).unwrap();
    let regional = viewer
        .render(&graph, Some(region), 0)
        .expect("read exact regional pixels from a full graph with two Sobel passes");
    assert_exact_full_crop(&full, &regional, region);
    assert_eq!(
        regional.timings.region_processing_extent, None,
        "two neighborhood passes must keep the full-graph execution path"
    );
}
