//! Native Viewer contracts for graph-resident half-resolution preview.

use super::*;
use motionforge::algorithms::{Exposure, exposure_rgba8};
use std::path::Path;

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
static FIXTURE_NUMBER: AtomicU64 = AtomicU64::new(0);

struct FixtureDirectory(PathBuf);

impl FixtureDirectory {
    fn new() -> Self {
        let number = FIXTURE_NUMBER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "mforge-viewer-proxy-{}-{number}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("Viewer proxy fixture directory");
        Self(path)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for FixtureDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ViewerRequest {
    graph: FilterGraph,
    document: GraphDocument,
    source_cache: Mutex<PreviewStillSourceCache>,
    result_cache: Mutex<PreviewResultCache>,
}

impl ViewerRequest {
    fn new(path: &Path, expression: &str, map: &str) -> Self {
        let graph = filtergraph::parse(
            &[format!("plate=still:{}", path.display())],
            expression,
            filtergraph::Syntax::Ffmpeg,
            &[format!("[{map}]")],
            false,
        )
        .expect("parse Viewer proxy input graph");
        let document = GraphDocument::from_filter_graph(graph.clone());
        Self {
            graph,
            document,
            source_cache: Mutex::new(PreviewStillSourceCache::default()),
            result_cache: Mutex::new(PreviewResultCache::default()),
        }
    }

    fn run(
        &self,
        selected: &str,
        quality: PreviewQuality,
        region: Option<Roi>,
        animation_document: Option<(Vec<NodeId>, AnimationSet)>,
    ) -> std::result::Result<PreviewFrame, String> {
        run_tui_preview_request_with_result_cache(
            self.graph.clone(),
            selected.into(),
            PreviewRequest {
                cache_eligible: true,
                region,
                frame_index: 0,
                animation_document,
                quality,
            },
            &self.source_cache,
            &self.result_cache,
        )
    }
}

fn write_png(path: &Path, pixels: &[u8], width: u32, height: u32) {
    image::save_buffer(path, pixels, width, height, image::ColorType::Rgba8)
        .expect("write the RGBA8 proxy fixture");
}

fn pixels() -> Vec<u8> {
    (0..HEIGHT)
        .flat_map(|y| {
            (0..WIDTH).flat_map(move |x| {
                let alpha = match (x, y) {
                    (0..=1, 0..=1) => 0,
                    (2, 0) => 1,
                    (2..=3, 0..=1) => 0,
                    _ => [255, 81, 20, 191, 0][((x + y * 3) % 5) as usize],
                };
                [
                    ((x * 23 + y * 9 + 12) % 219) as u8,
                    ((x * 3 + y * 25 + 45) % 214) as u8,
                    ((x * 17 + y * 7 + 67) % 198) as u8,
                    alpha,
                ]
            })
        })
        .collect()
}

fn half_reference(source: &[u8], width: u32, height: u32) -> Vec<u8> {
    let mut reduced = Vec::new();
    for box_y in (0..height).step_by(2) {
        for box_x in (0..width).step_by(2) {
            let mut weighted_rgb = [0.0; 3];
            let mut coverage = 0.0;
            for dy in 0..2 {
                for dx in 0..2 {
                    let x = (box_x + dx).min(width - 1);
                    let y = (box_y + dy).min(height - 1);
                    let base = ((y * width + x) * 4) as usize;
                    let alpha = f64::from(source[base + 3]);
                    coverage += alpha;
                    for channel in 0..3 {
                        weighted_rgb[channel] += alpha * f64::from(source[base + channel]);
                    }
                }
            }
            let output_alpha = (coverage / 4.0).round() as u8;
            let rgb = if output_alpha == 0 {
                [0; 3]
            } else {
                weighted_rgb.map(|value| (value / coverage).round() as u8)
            };
            reduced.extend(rgb);
            reduced.push(output_alpha);
        }
    }
    reduced
}

fn preview_or_skip(result: std::result::Result<PreviewFrame, String>) -> Option<PreviewFrame> {
    match result {
        Ok(frame) => Some(frame),
        Err(error)
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1")
                && super::tests::is_gpu_unavailable_error(&error) =>
        {
            eprintln!("SKIP Viewer proxy contract: GPU unavailable: {error}");
            None
        }
        Err(error) => panic!("Viewer proxy failed: {error}"),
    }
}

#[test]
fn viewer_proxy_reduces_input_before_exposure_and_preserves_the_full_cache() {
    let directory = FixtureDirectory::new();
    let path = directory.file("blended-coverage.png");
    let source = pixels();
    write_png(&path, &source, WIDTH, HEIGHT);
    let viewer = ViewerRequest::new(
        &path,
        "[plate]exposure=stops=1[view];[plate]blur=radius=2:sigma=1[unrelated]",
        "unrelated",
    );
    let Some(full) = preview_or_skip(viewer.run("view", PreviewQuality::Full, None, None)) else {
        return;
    };
    let exposure = Exposure::new(1.0).unwrap();
    assert_eq!((full.width, full.height), (WIDTH, HEIGHT));
    assert_eq!(
        full.pixels,
        exposure_rgba8(&source, WIDTH, HEIGHT, exposure).unwrap()
    );
    let warmed = viewer
        .run("view", PreviewQuality::Full, None, None)
        .unwrap();
    assert_eq!(warmed.timings.result_cache_hit, Some(true));

    let half = viewer
        .run("view", PreviewQuality::Half, None, None)
        .unwrap();
    let (half_width, half_height) = (WIDTH.div_ceil(2), HEIGHT.div_ceil(2));
    assert_eq!((half.width, half.height), (half_width, half_height));
    assert_eq!(
        half.output_label, "view",
        "selection was never the final mapped branch"
    );
    assert_eq!(half.frame_index, full.frame_index);
    assert_eq!(half.timestamp_seconds, full.timestamp_seconds);
    assert_eq!(half.region, None);
    assert_eq!(half.timings.result_cache_hit, Some(false));
    assert_eq!(viewer.result_cache.lock().unwrap().entry_count(), 2);

    let reduced = half_reference(&source, WIDTH, HEIGHT);
    assert_eq!(
        &reduced[..8],
        &[0; 8],
        "all-transparent and rounded-zero source boxes"
    );
    let expected = exposure_rgba8(&reduced, half_width, half_height, exposure).unwrap();
    assert_eq!(
        half.pixels, expected,
        "Exposure must evaluate against the proxy texture"
    );
    let full_again = viewer
        .run("view", PreviewQuality::Full, None, None)
        .unwrap();
    assert_eq!(full_again.timings.result_cache_hit, Some(true));
    assert_eq!(full_again.pixels, full.pixels);
}

#[test]
fn viewer_proxy_clamps_a_single_transparent_texel_to_one_black_output_texel() {
    let directory = FixtureDirectory::new();
    let path = directory.file("hidden-color.png");
    write_png(&path, &[252, 89, 142, 0], 1, 1);
    let viewer = ViewerRequest::new(&path, "[plate]exposure=stops=0[view]", "view");
    let Some(half) = preview_or_skip(viewer.run("view", PreviewQuality::Half, None, None)) else {
        return;
    };
    assert_eq!((half.width, half.height), (1, 1));
    assert_eq!(
        half.pixels,
        [0, 0, 0, 0],
        "a fully transparent box must not preserve hidden RGB"
    );
}

#[test]
fn viewer_proxy_reports_unsupported_dependencies_roi_and_active_animation() {
    let viewer = ViewerRequest::new(
        Path::new("unopened-proxy-fixture.png"),
        "[plate]blur=radius=1:sigma=1[blurred];[blurred]exposure=stops=0[dependent];[plate]exposure=stops=0[view]",
        "view",
    );
    let rejected_node = viewer
        .run("dependent", PreviewQuality::Half, None, None)
        .expect_err("the selected dependency closure includes unsupported Blur");
    let rejected_node = rejected_node.to_ascii_lowercase();
    assert!(rejected_node.contains("blur"), "{rejected_node}");
    assert!(
        rejected_node.contains("proxy") || rejected_node.contains("half"),
        "{rejected_node}"
    );

    let region = Roi::new(0, 0, 1, 1).unwrap();
    let rejected_roi = viewer
        .run("view", PreviewQuality::Half, Some(region), None)
        .expect_err("ROI should require Full Viewer quality");
    assert!(
        rejected_roi.to_ascii_lowercase().contains("roi"),
        "{rejected_roi}"
    );

    let ids = viewer.document.node_ids().to_vec();
    let animation = AnimationSet::parse(
        None,
        &[format!(
            "{}:motionforge.exposure.stops@0frame=1:hold",
            ids[2].as_str()
        )],
    )
    .unwrap();
    let rejected_animation = viewer
        .run("view", PreviewQuality::Half, None, Some((ids, animation)))
        .expect_err("an animated selected branch should require Full Viewer quality");
    assert!(
        rejected_animation.to_ascii_lowercase().contains("animat"),
        "{rejected_animation}"
    );
}
