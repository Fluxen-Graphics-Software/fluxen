use std::{
    fs,
    path::{Path, PathBuf},
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};

use super::{
    PreviewFrame, PreviewReadback, PreviewResultCache, PreviewResultKey, PreviewStillSourceCache,
    PreviewTimings,
    filtergraph::{self, Syntax},
    run_tui_preview_with_result_cache,
};

fn key(graph: &str, output: &str, source: &[u8]) -> PreviewResultKey {
    use sha2::{Digest, Sha256};

    PreviewResultKey::new(
        graph.into(),
        PreviewReadback::default(),
        output.into(),
        PathBuf::from("/tmp/source.png"),
        Sha256::digest(source).into(),
    )
}

fn frame(pixels: Vec<u8>) -> PreviewFrame {
    PreviewFrame {
        output_label: "edges".into(),
        width: 2,
        height: 1,
        frame_index: 0,
        timestamp_seconds: 0.0,
        region: None,
        quality: crate::PreviewQuality::Full,
        pixels,
        elapsed: std::time::Duration::from_millis(2),
        timings: PreviewTimings {
            submit_readback: Some(std::time::Duration::from_millis(1)),
            ..PreviewTimings::default()
        },
    }
}

#[test]
fn identical_result_request_skips_the_render_runner_and_returns_fresh_hit_timings() {
    let mut cache = PreviewResultCache::with_byte_limit(1024);
    let mut calls = 0;
    let request_key = key("[plate]sobel[edges]", "edges", b"png snapshot");
    let (first, first_hit) = cache
        .get_or_render_if(true, request_key.clone(), || {
            calls += 1;
            Ok(frame(vec![1, 2, 3, 255, 4, 5, 6, 255]))
        })
        .expect("first preview should render");
    assert!(!first_hit);
    assert_eq!(first.pixels.len(), 8);

    let (second, second_hit) = cache
        .get_or_render_if(true, request_key, || {
            calls += 1;
            Ok(frame(vec![9; 8]))
        })
        .expect("cached preview should return");

    assert!(second_hit);
    assert_eq!(
        calls, 1,
        "cache hit must not invoke the graph/session runner"
    );
    assert_eq!(second.pixels, first.pixels);
    assert_eq!(second.width, first.width);
    assert_eq!(second.height, first.height);
    assert_eq!(second.output_label, first.output_label);
    assert_eq!(second.frame_index, first.frame_index);
    assert_eq!(second.timestamp_seconds, first.timestamp_seconds);
    assert_eq!(second.timings.result_cache_hit, Some(true));
    assert!(second.timings.submit_readback.is_none());
}

#[test]
fn graph_output_source_path_and_source_content_are_independent_cache_key_fields() {
    let base = key("[plate]sobel[edges]", "edges", b"png snapshot");
    let changed_graph = key("[plate]blur[edges]", "edges", b"png snapshot");
    let changed_output = key("[plate]sobel[edges]", "other", b"png snapshot");
    let changed_source = key("[plate]sobel[edges]", "edges", b"replacement bytes");
    let changed_path = PreviewResultKey::new(
        "[plate]sobel[edges]".into(),
        PreviewReadback::default(),
        "edges".into(),
        PathBuf::from("/tmp/other-source.png"),
        key("x", "x", b"png snapshot").source_sha256,
    );

    assert_ne!(base, changed_graph);
    assert_ne!(base, changed_output);
    assert_ne!(base, changed_source);
    assert_ne!(base, changed_path);
}

#[test]
fn oversized_and_ineligible_results_bypass_storage_and_still_run_preview() {
    let mut cache = PreviewResultCache::with_byte_limit(7);
    let mut calls = 0;
    let (oversized, oversized_hit) = cache
        .get_or_render_if(true, key("graph", "out", b"large"), || {
            calls += 1;
            Ok(frame(vec![1; 8]))
        })
        .expect("oversized preview should still render");
    assert!(!oversized_hit);
    assert_eq!(oversized.pixels.len(), 8);
    assert_eq!(cache.retained_bytes(), 0);

    let (ineligible, ineligible_hit) = cache
        .get_or_render_if(false, key("graph", "out", b"small"), || {
            calls += 1;
            Ok(frame(vec![2; 4]))
        })
        .expect("ineligible preview should use normal rendering");
    assert!(!ineligible_hit);
    assert_eq!(ineligible.pixels, vec![2; 4]);
    assert_eq!(calls, 2);
    assert_eq!(cache.retained_bytes(), 0);
}

#[test]
fn oversized_result_does_not_evict_an_existing_cached_output() {
    let mut cache = PreviewResultCache::with_limits(256, 2);
    let cached_key = key("graph", "cached", b"source");
    cache
        .get_or_render_if(true, cached_key.clone(), || Ok(frame(vec![1; 8])))
        .expect("small result should fit");
    let retained_before = cache.retained_bytes();
    assert_eq!(cache.entry_count(), 1);

    let oversized_key = key("graph", "large", b"source");
    cache
        .get_or_render_if(true, oversized_key, || Ok(frame(vec![2; 512])))
        .expect("oversized output should still render");
    assert_eq!(cache.retained_bytes(), retained_before);
    assert_eq!(cache.entry_count(), 1);

    let (cached, hit) = cache
        .get_or_render_if(true, cached_key, || Ok(frame(vec![3; 8])))
        .expect("valid prior entry should survive oversized result");
    assert!(hit);
    assert_eq!(cached.pixels, vec![1; 8]);
}

#[test]
fn failed_render_is_not_cached_and_a_later_retry_runs_again() {
    let mut cache = PreviewResultCache::with_byte_limit(1024);
    let request_key = key("graph", "out", b"source");
    assert!(
        cache
            .get_or_render_if(true, request_key.clone(), || Err("render failed".into()))
            .is_err()
    );

    let (rendered, hit) = cache
        .get_or_render_if(true, request_key, || Ok(frame(vec![3; 8])))
        .expect("retry should render after failure");
    assert!(!hit);
    assert_eq!(rendered.pixels, vec![3; 8]);
    assert!(cache.retained_bytes() >= 8);
    assert!(cache.retained_bytes() <= 1024);
}

#[test]
fn replacement_eviction_is_deterministic_and_respects_the_byte_limit() {
    let mut cache = PreviewResultCache::with_byte_limit(1024);
    let first_key = key("graph-a", "out", b"source-a");
    let second_key = key("graph-b", "out", b"source-b");
    cache
        .get_or_render_if(true, first_key.clone(), || Ok(frame(vec![1; 8])))
        .expect("first preview should render");
    let first_retained = cache.retained_bytes();
    assert!(first_retained >= 8);

    cache
        .get_or_render_if(true, second_key, || Ok(frame(vec![2; 12])))
        .expect("replacement preview should render");
    let second_retained = cache.retained_bytes();
    assert!(second_retained >= 12);
    assert_ne!(first_retained, second_retained);

    let (replaced, hit) = cache
        .get_or_render_if(true, first_key, || Ok(frame(vec![3; 8])))
        .expect("evicted entry should rerender");
    assert!(!hit);
    assert_eq!(replaced.pixels, vec![3; 8]);
    assert_eq!(cache.retained_bytes(), first_retained);
    assert!(cache.retained_bytes() <= 1024);
}

#[test]
fn multiple_outputs_remain_cached_with_deterministic_lru_eviction_and_namespace_reset() {
    let mut cache = PreviewResultCache::with_limits(1024, 2);
    let output_a = key("same graph", "A", b"same source");
    let output_b = key("same graph", "B", b"same source");
    let output_c = key("same graph", "C", b"same source");
    let mut renders = 0;

    for (request, pixels) in [
        (output_a.clone(), vec![1; 8]),
        (output_b.clone(), vec![2; 8]),
    ] {
        let (_, hit) = cache
            .get_or_render_if(true, request, || {
                renders += 1;
                Ok(frame(pixels))
            })
            .expect("each first output request should render");
        assert!(!hit);
    }

    let (a_hit, hit) = cache
        .get_or_render_if(true, output_a.clone(), || {
            renders += 1;
            Ok(frame(vec![9; 8]))
        })
        .expect("A should coexist with B and be refreshed as most recent");
    assert!(hit);
    assert_eq!(a_hit.pixels, vec![1; 8]);

    cache
        .get_or_render_if(true, output_c.clone(), || {
            renders += 1;
            Ok(frame(vec![3; 8]))
        })
        .expect("C should evict least-recently-used B");

    let (_, a_still_hit) = cache
        .get_or_render_if(true, output_a.clone(), || {
            renders += 1;
            Ok(frame(vec![7; 8]))
        })
        .expect("A should survive eviction");
    assert!(a_still_hit);

    let (b_rerendered, b_hit) = cache
        .get_or_render_if(true, output_b, || {
            renders += 1;
            Ok(frame(vec![4; 8]))
        })
        .expect("B should rerender after deterministic LRU eviction");
    assert!(!b_hit);
    assert_eq!(b_rerendered.pixels, vec![4; 8]);
    assert_eq!(renders, 4);
    assert_eq!(cache.entry_count(), 2);
    assert!(cache.retained_bytes() <= 1024);

    let changed_source = key("same graph", "A", b"mutated source");
    let (_, namespace_hit) = cache
        .get_or_render_if(true, changed_source.clone(), || {
            renders += 1;
            Ok(frame(vec![5; 8]))
        })
        .expect("changed source namespace should render");
    assert!(!namespace_hit);
    assert_eq!(cache.entry_count(), 1, "changed source clears old outputs");

    let (same_namespace_hit, hit) = cache
        .get_or_render_if(true, changed_source, || {
            renders += 1;
            Ok(frame(vec![6; 8]))
        })
        .expect("exact source namespace should hit");
    assert!(hit);
    assert_eq!(same_namespace_hit.pixels, vec![5; 8]);
    assert_eq!(renders, 5);
}

#[test]
fn path_and_source_digest_changes_clear_the_result_namespace() {
    let base = key("graph", "A", b"source");
    let changed_source = key("graph", "A", b"changed source");
    let changed_path = PreviewResultKey::new(
        "graph".into(),
        PreviewReadback::default(),
        "A".into(),
        PathBuf::from("/tmp/other-source.png"),
        base.source_sha256,
    );

    for next_namespace in [changed_source, changed_path] {
        let mut cache = PreviewResultCache::with_limits(1024, 4);
        for output in ["A", "B"] {
            let request = key("graph", output, b"source");
            cache
                .get_or_render_if(true, request, || Ok(frame(vec![1; 8])))
                .expect("initial namespace output should render");
        }
        assert_eq!(cache.entry_count(), 2);

        let (_, hit) = cache
            .get_or_render_if(true, next_namespace, || Ok(frame(vec![2; 8])))
            .expect("changed graph/source namespace should render");
        assert!(!hit);
        assert_eq!(cache.entry_count(), 1);
    }
}

#[test]
fn failed_render_after_source_change_does_not_preserve_old_entries() {
    let mut cache = PreviewResultCache::with_limits(1024, 4);
    let old_output = key("old graph", "A", b"source");
    cache
        .get_or_render_if(true, old_output, || Ok(frame(vec![1; 8])))
        .expect("old graph output should render");
    assert_eq!(cache.entry_count(), 1);

    let changed_output = key("new graph", "A", b"new source");
    assert!(
        cache
            .get_or_render_if(true, changed_output.clone(), || Err("render failed".into()))
            .is_err()
    );
    assert_eq!(cache.entry_count(), 0);

    let (_, hit) = cache
        .get_or_render_if(true, changed_output, || Ok(frame(vec![2; 8])))
        .expect("retry should render in the new namespace");
    assert!(!hit);
}

#[cfg(target_os = "macos")]
#[test]
fn required_metal_still_preview_result_hit_matches_cpu_oracle_without_resubmission() {
    use motionforge::{Exposure, exposure_rgba8, sobel_rgba8};

    struct TemporaryDirectory(PathBuf);
    impl TemporaryDirectory {
        fn new() -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock should be after Unix epoch")
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "motionforge-preview-result-metal-{}-{nonce}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("temporary preview directory should be created");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TemporaryDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    assert_eq!(
        std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref(),
        Ok("1"),
        "real preview-cache execution requires a mandatory Metal adapter run"
    );

    let directory = TemporaryDirectory::new();
    let source_path = directory.path().join("source.png");
    let pixels = (0..13)
        .flat_map(|y| {
            (0..17).flat_map(move |x| {
                [
                    ((x * 13 + y * 7 + 19) % 211) as u8,
                    ((x * 5 + y * 17 + 31) % 197) as u8,
                    ((x * 23 + y * 3 + 11) % 223) as u8,
                    255,
                ]
            })
        })
        .collect::<Vec<_>>();
    image::save_buffer(&source_path, &pixels, 17, 13, image::ColorType::Rgba8)
        .expect("deterministic 17x13 source should be encoded");
    let graph = filtergraph::parse(
        &[format!("plate=still:{}", source_path.display())],
        "[plate]exposure=stops=0.5[lit];[lit]sobel[edges]",
        Syntax::Ffmpeg,
        &["[edges]".into()],
        false,
    )
    .expect("Exposure-to-Sobel preview graph should parse");
    let source_cache = Mutex::new(PreviewStillSourceCache::default());
    let result_cache = Mutex::new(PreviewResultCache::default());

    let first = run_tui_preview_with_result_cache(
        graph.clone(),
        "edges".into(),
        true,
        &source_cache,
        &result_cache,
    )
    .expect("first required-Metal preview should render and populate the caches");
    let second = run_tui_preview_with_result_cache(
        graph,
        "edges".into(),
        true,
        &source_cache,
        &result_cache,
    )
    .expect("identical required-Metal preview should reuse the cached result");

    assert_eq!(first.timings.source_cache_hit, Some(false));
    assert_eq!(first.timings.result_cache_hit, Some(false));
    assert_eq!(second.timings.source_cache_hit, Some(true));
    assert_eq!(second.timings.result_cache_hit, Some(true));
    assert!(second.timings.result_cache_lookup.is_some());
    assert!(second.timings.source_snapshot_read.is_some());
    assert_eq!(second.timings.session_setup, None);
    assert_eq!(second.timings.submit_readback, None);
    assert_eq!((first.width, first.height), (17, 13));
    assert_eq!(second.width, first.width);
    assert_eq!(second.height, first.height);
    assert_eq!(second.output_label, first.output_label);
    assert_eq!(second.frame_index, first.frame_index);
    assert_eq!(second.timestamp_seconds, first.timestamp_seconds);
    assert_eq!(second.pixels, first.pixels);

    let exposed = exposure_rgba8(
        &pixels,
        17,
        13,
        Exposure::new(0.5).expect("fixture exposure should be valid"),
    )
    .expect("CPU Exposure oracle should run");
    let expected = sobel_rgba8(&exposed, 17, 13).expect("CPU Sobel oracle should run");
    assert_eq!(first.pixels.len(), expected.len());
    let (actual_pixels, actual_remainder) = first.pixels.as_chunks::<4>();
    let (expected_pixels, expected_remainder) = expected.as_chunks::<4>();
    assert!(actual_remainder.is_empty());
    assert!(expected_remainder.is_empty());
    for (actual, expected) in actual_pixels.iter().zip(expected_pixels) {
        assert_eq!(actual[3], expected[3], "alpha should be preserved exactly");
        for channel in 0..3 {
            assert!(
                actual[channel].abs_diff(expected[channel]) <= 2,
                "Metal Exposure-to-Sobel mismatch at channel {channel}: actual={}, expected={}, tolerance=2",
                actual[channel],
                expected[channel]
            );
        }
    }
}
