//! Native Viewer contracts for frame-domain and presentation-time animation.

use super::*;
use motionforge::algorithms::{Blend, BlendMode, Exposure, blend_rgba8, exposure_rgba8};
use std::path::Path;

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
static FIXTURE_NUMBER: AtomicU64 = AtomicU64::new(0);

struct FixtureDirectory(PathBuf);

impl FixtureDirectory {
    fn new() -> Self {
        let number = FIXTURE_NUMBER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "mforge-viewer-animation-{}-{number}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("Viewer animation fixture directory");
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

fn pixels(seed: u8) -> Vec<u8> {
    (0..WIDTH * HEIGHT)
        .flat_map(|index| {
            [
                seed + (index % 23) as u8,
                seed + (index % 37) as u8,
                seed + (index % 53) as u8,
                255,
            ]
        })
        .collect()
}

fn save_still(path: &Path, pixels: &[u8]) {
    image::save_buffer(path, pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)
        .expect("write the Viewer animation PNG fixture");
}

fn assert_image(frame: &PreviewFrame, expected: &[u8], scenario: &str) {
    assert_eq!((frame.width, frame.height), (WIDTH, HEIGHT), "{scenario}");
    assert_eq!(frame.pixels.len(), expected.len(), "{scenario}");
    for (index, (&actual, &expected)) in frame.pixels.iter().zip(expected).enumerate() {
        assert!(
            actual.abs_diff(expected) <= 2,
            "{scenario}, byte {index}: GPU={actual}, CPU={expected}, tolerance=2"
        );
    }
}

fn preview_or_skip(result: std::result::Result<PreviewFrame, String>) -> Option<PreviewFrame> {
    match result {
        Ok(frame) => Some(frame),
        Err(error)
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1")
                && super::tests::is_gpu_unavailable_error(&error) =>
        {
            eprintln!("SKIP Viewer animation contract: GPU unavailable: {error}");
            None
        }
        Err(error) => panic!("Viewer animation failed: {error}"),
    }
}

#[test]
fn viewer_animation_updates_unmapped_still_branch_after_static_cache_warmup() {
    let directory = FixtureDirectory::new();
    let plate_path = directory.file("plate.png");
    let plate = pixels(26);
    save_still(&plate_path, &plate);
    let graph = filtergraph::parse(
        &[format!("plate=still:{}", plate_path.display())],
        "[plate]exposure=stops=0[view];[plate]exposure=stops=0[other]",
        filtergraph::Syntax::Ffmpeg,
        &["[other]".into()],
        false,
    )
    .expect("two-branch still graph with an unmapped Viewer selection");
    let document = GraphDocument::from_filter_graph(graph.clone());
    assert!(graph.outputs.iter().all(|output| output.label != "view"));
    let source_cache = Mutex::new(PreviewStillSourceCache::default());
    let result_cache = Mutex::new(PreviewResultCache::default());
    let request = |animation_document| {
        run_tui_preview_request_with_result_cache(
            graph.clone(),
            "view".into(),
            PreviewRequest {
                cache_eligible: true,
                quality: PreviewQuality::Full,
                region: None,
                frame_index: 0,
                animation_document,
            },
            &source_cache,
            &result_cache,
        )
    };
    let Some(static_frame) = preview_or_skip(request(None)) else {
        return;
    };
    assert_image(&static_frame, &plate, "static Viewer output");
    let cached_frame = request(None).expect("warm static still cache lookup");
    assert_eq!(cached_frame.timings.result_cache_hit, Some(true));

    let ids = document.node_ids().to_vec();
    let tracks = AnimationSet::parse(
        None,
        &[
            format!(
                "{}:motionforge.exposure.stops@0frame=1:hold",
                ids[0].as_str()
            ),
            format!(
                "{}:motionforge.exposure.stops@0frame=-1:hold",
                ids[1].as_str()
            ),
        ],
    )
    .expect("frame-domain Exposure tracks on both branches");
    let animated = request(Some((ids, tracks))).expect("animated branch should render");
    let expected = exposure_rgba8(&plate, WIDTH, HEIGHT, Exposure::new(1.0).unwrap()).unwrap();
    assert_eq!(animated.output_label, "view");
    assert_eq!(animated.frame_index, 0);
    assert_eq!(animated.timestamp_seconds, 0.0);
    assert_image(&animated, &expected, "selected animated still branch");
    assert_eq!(animated.timings.source_cache_hit, Some(true));
    assert_eq!(animated.timings.result_cache_hit, None);
    assert_eq!(result_cache.lock().unwrap().entry_count(), 1);

    let static_again = request(None).expect("static cache should remain usable after animation");
    assert_eq!(static_again.timings.result_cache_hit, Some(true));
    assert_image(&static_again, &plate, "static Viewer after animated render");
}

#[test]
fn viewer_animation_evaluates_video_exposure_at_decoded_vfr_pts() {
    let directory = FixtureDirectory::new();
    let primary = directory.file("vfr.mkv");
    let secondary = directory.file("overlay.mkv");
    let primary_frames = [pixels(17), pixels(26), pixels(35)];
    let secondary_frames = [
        pixels(12),
        pixels(23),
        pixels(34),
        pixels(45),
        pixels(56),
        pixels(67),
    ];
    super::tests::write_tui_video_fixture(
        &primary,
        &primary_frames,
        Some("setpts='if(eq(N,0),0,if(eq(N,1),1,4))'"),
    );
    super::tests::write_tui_video_fixture(&secondary, &secondary_frames, None);
    let graph = filtergraph::parse(
        &[
            format!("base={}", primary.display()),
            format!("overlay={}", secondary.display()),
        ],
        "[base][overlay]blend=mode=normal:opacity=0.5[composite];[composite]exposure=stops=0[view]",
        filtergraph::Syntax::Ffmpeg,
        &["[view]".into()],
        false,
    )
    .expect("timestamp-synchronized graph with animatable Exposure");
    let document = GraphDocument::from_filter_graph(graph.clone());
    let ids = document.node_ids().to_vec();
    let exposure_id = ids[1].as_str();
    let tracks = AnimationSet::parse(
        None,
        &[
            format!("{exposure_id}:motionforge.exposure.stops@0s=-1:hold"),
            format!("{exposure_id}:motionforge.exposure.stops@1s=1:hold"),
        ],
    )
    .expect("presentation-time keys for the moving Viewer output");
    let preview = run_tui_preview_request_with_result_cache(
        graph,
        "view".into(),
        PreviewRequest {
            cache_eligible: true,
            quality: PreviewQuality::Full,
            region: None,
            frame_index: 2,
            animation_document: Some((ids, tracks)),
        },
        &Mutex::new(PreviewStillSourceCache::default()),
        &Mutex::new(PreviewResultCache::default()),
    );
    let Some(preview) = preview_or_skip(preview) else {
        return;
    };

    // Ordinal 2 occurs at one second, not at the nominal CFR time of half a second.
    assert_eq!(preview.frame_index, 2);
    assert_eq!(preview.timestamp_seconds, 1.0);
    let blend = Blend::new(BlendMode::Normal, 0.5).unwrap();
    let composite = blend_rgba8(
        &primary_frames[2],
        &secondary_frames[4],
        WIDTH,
        HEIGHT,
        blend,
    )
    .expect("CPU blend of frames synchronized to primary PTS");
    let expected = exposure_rgba8(&composite, WIDTH, HEIGHT, Exposure::new(1.0).unwrap()).unwrap();
    assert_image(&preview, &expected, "animated Viewer at decoded VFR PTS");
}
