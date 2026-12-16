//! Native Viewer contracts for external categorical matte bindings.

use std::{
    fs,
    path::PathBuf,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use motionforge::Roi;

use crate::{
    PreviewFrame, PreviewQuality, PreviewRequest, PreviewResultCache, PreviewStillSourceCache,
    filtergraph::{self, FilterGraph, Syntax},
    run_tui_preview_request_with_result_cache,
};

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
const OUTPUT: &str = "composited";
const INDEPENDENT: &str = "independent";

struct Fixture {
    directory: PathBuf,
    graph: FilterGraph,
}

impl Fixture {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "mforge-categorical-viewer-{}-{id}",
            std::process::id()
        ));
        let graph = filtergraph::parse(
            &[
                format!("base=still:{}", directory.join("base.png").display()),
                format!("front=still:{}", directory.join("front.png").display()),
                format!("matte=labels:{}", directory.join("mask.mflabel").display()),
            ],
            "[base][front][matte]blend=mode=normal:mask-channel=labels:mask-fit=contain:mask-label=4294967295[composited];[base]exposure=stops=0[independent]",
            Syntax::Ffmpeg,
            &[format!("[{OUTPUT}]")],
            false,
        )
        .expect("parse a categorical composite with an unmapped image branch");
        fs::create_dir(&directory).expect("reserve the Viewer fixture directory");
        let fixture = Self { directory, graph };
        for (file, level) in [("base.png", 0_u8), ("front.png", 255)] {
            let pixels = [level, level, level, 255].repeat((WIDTH * HEIGHT) as usize);
            image::save_buffer(
                fixture.directory.join(file),
                &pixels,
                WIDTH,
                HEIGHT,
                image::ColorType::Rgba8,
            )
            .expect("write an opaque Viewer fixture image");
        }
        let mut labels = b"MFLABEL\0".to_vec();
        labels.extend(
            [1, 2, 1, 0, u32::MAX - 1, u32::MAX]
                .into_iter()
                .flat_map(u32::to_le_bytes),
        );
        fs::write(fixture.labels(), labels).expect("write two distinct u32 categories");
        fixture
    }

    fn labels(&self) -> PathBuf {
        self.directory.join("mask.mflabel")
    }

    fn preview(&self, label: &str, region: Option<Roi>) -> Result<PreviewFrame, String> {
        run_tui_preview_request_with_result_cache(
            self.graph.clone(),
            label.to_owned(),
            PreviewRequest {
                cache_eligible: true,
                quality: PreviewQuality::Full,
                region,
                frame_index: 0,
                animation_document: None,
            },
            &Mutex::new(PreviewStillSourceCache::default()),
            &Mutex::new(PreviewResultCache::default()),
        )
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.directory);
    }
}

fn preview_or_skip(result: Result<PreviewFrame, String>) -> Option<PreviewFrame> {
    match result {
        Ok(frame) => Some(frame),
        Err(error)
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1")
                && crate::tests::is_gpu_unavailable_error(&error) =>
        {
            eprintln!("SKIP categorical Viewer GPU contract: {error}");
            None
        }
        Err(error) => panic!("categorical Viewer rejected a valid image request: {error}"),
    }
}

fn assert_pixels(frame: &PreviewFrame, region: Option<Roi>, categorical: bool) {
    let extent = region.unwrap_or_else(|| Roi::new(0, 0, WIDTH, HEIGHT).unwrap());
    assert_eq!(frame.region, region);
    assert_eq!(frame.quality, PreviewQuality::Full);
    assert_eq!((frame.width, frame.height), (extent.width, extent.height));
    assert_eq!((frame.frame_index, frame.timestamp_seconds), (0, 0.0));
    assert_eq!(
        frame.pixels.len(),
        (extent.width * extent.height * 4) as usize
    );
    for y in 0..extent.height {
        for x in 0..extent.width {
            let image_x = extent.x + x;
            let image_y = extent.y + y;
            // The 2:1 matte fills 17 pixels horizontally and 8.5 vertically. Its center split
            // falls exactly on the center of x=8, which belongs to the right category.
            let level = if categorical && image_x >= 8 && (2..=10).contains(&image_y) {
                255
            } else {
                0
            };
            let byte = ((y * extent.width + x) * 4) as usize;
            assert_eq!(
                &frame.pixels[byte..byte + 4],
                &[level, level, level, 255],
                "exact categorical compositing at image pixel ({image_x},{image_y})"
            );
        }
    }
}

#[test]
fn categorical_viewer_renders_full_and_regional_label_selection() {
    let fixture = Fixture::new();
    let Some(full) = preview_or_skip(fixture.preview(OUTPUT, None)) else {
        return;
    };
    assert_eq!(full.output_label, OUTPUT);
    assert_pixels(&full, None, true);

    let region = Roi::new(6, 1, 5, 5).unwrap();
    let regional = fixture
        .preview(OUTPUT, Some(region))
        .expect("preview regional matte");
    assert_eq!(regional.output_label, OUTPUT);
    assert_pixels(&regional, Some(region), true);
}

#[test]
fn categorical_viewer_rejects_malformed_labels_on_the_selected_image_path() {
    let fixture = Fixture::new();
    fs::write(fixture.labels(), [0; 32]).expect("replace the typed label fixture with bad magic");
    let error = fixture
        .preview(OUTPUT, None)
        .expect_err("reject invalid label bytes");
    assert!(
        error.contains("mask.mflabel") && error.contains("magic"),
        "{error}"
    );
}

#[test]
fn categorical_viewer_roi_ignores_labels_outside_the_selected_image_path() {
    let fixture = Fixture::new();
    fs::remove_file(fixture.labels()).expect("make the unrelated typed binding unreadable");
    let region = Roi::new(6, 1, 5, 5).unwrap();
    let Some(frame) = preview_or_skip(fixture.preview(INDEPENDENT, Some(region))) else {
        return;
    };
    assert_eq!(frame.output_label, INDEPENDENT);
    assert_pixels(&frame, Some(region), false);
}
