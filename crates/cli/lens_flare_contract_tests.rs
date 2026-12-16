use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use crate::{
    filtergraph::{self, FilterGraph, GraphErrorKind, Syntax},
    graph_document::GraphDocument,
};

static TEMP_DIRECTORY_ID: AtomicU64 = AtomicU64::new(0);

struct TemporaryDirectory(PathBuf);

impl TemporaryDirectory {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock should be after the Unix epoch")
            .as_nanos();
        let id = TEMP_DIRECTORY_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("mforge-lens-flare-{nonce}-{id}"));
        fs::create_dir(&path).expect("temporary test directory should be created");
        Self(path)
    }

    fn scene_path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write_scene(&self, name: &str, source_x: f32) -> PathBuf {
        let path = self.scene_path(name);
        fs::write(&path, scene_json(source_x, 1, 1)).expect("flare scene should be written");
        path
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scene_json(source_x: f32, source_count: usize, element_count: usize) -> String {
    let sources = (0..source_count)
        .map(|index| {
            format!(
                "{{\"x\":{},\"y\":0.375}}",
                if index == 0 { source_x } else { 0.25 }
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let elements = (0..element_count)
        .map(|index| {
            format!(
                "{{\"id\":{index},\"kind\":\"glow\",\"radius\":0.2,\"intensity\":0.5,\"color\":{{\"r\":1.0,\"g\":0.72,\"b\":0.42}}}}"
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!("{{\"schema_version\":1,\"sources\":[{sources}],\"elements\":[{elements}]}}")
}

fn parse_scene(
    path: &std::path::Path,
    syntax: Syntax,
) -> Result<FilterGraph, filtergraph::GraphError> {
    let separator = match syntax {
        Syntax::Ffmpeg => '=',
        Syntax::Compact => ':',
    };
    filtergraph::parse(
        &["base=still:input.png".into()],
        &format!("[base]lens-flare=scene{separator}{}[flare]", path.display()),
        syntax,
        &["[flare]".into()],
        false,
    )
}

#[test]
fn lens_flare_scene_sidecar_parses_in_both_dialects_and_embeds_a_normalized_snapshot() {
    let temp = TemporaryDirectory::new();
    let first_path = temp.write_scene("first.json", 0.625);
    let second_path = temp.write_scene("second.json", 0.625);

    let ffmpeg = parse_scene(&first_path, Syntax::Ffmpeg)
        .expect("FFmpeg syntax should accept a valid static flare scene");
    let compact = parse_scene(&second_path, Syntax::Compact)
        .expect("compact syntax should accept a valid static flare scene");

    assert_eq!(
        ffmpeg.canonical_text(),
        compact.canonical_text(),
        "both dialects should lower the same scene to one canonical graph"
    );
    assert!(
        !ffmpeg
            .canonical_text()
            .contains(&first_path.display().to_string()),
        "canonical graph data should embed the normalized scene, not a mutable sidecar path"
    );

    let pinned_text = ffmpeg.canonical_text();
    fs::write(&first_path, scene_json(0.875, 1, 1)).expect("sidecar mutation should succeed");
    assert_eq!(
        ffmpeg.canonical_text(),
        pinned_text,
        "an already parsed graph should retain the immutable scene snapshot"
    );
    assert_ne!(
        parse_scene(&first_path, Syntax::Ffmpeg)
            .expect("the edited sidecar should parse as a new scene")
            .canonical_text(),
        pinned_text,
        "re-parsing a changed sidecar should produce a different normalized scene"
    );
}

#[test]
fn lens_flare_scene_survives_versioned_graph_document_round_trip() {
    let temp = TemporaryDirectory::new();
    let scene_path = temp.write_scene("scene.json", 0.625);
    let graph = parse_scene(&scene_path, Syntax::Ffmpeg)
        .expect("valid Lens Flare graph should parse before document persistence");
    let document = GraphDocument::from_filter_graph(graph.clone());
    let original_node_ids = document.node_ids().to_vec();
    let serialized = document.to_mfg();

    assert!(
        !serialized.contains(&scene_path.display().to_string()),
        "saved graph documents must not depend on the scene sidecar path"
    );

    let restored = GraphDocument::from_mfg(&serialized, &["base=still:rebound.png".into()], &[])
        .expect("versioned Lens Flare graph document should reload");
    assert_eq!(restored.node_ids(), original_node_ids);
    assert_eq!(restored.canonical_text(), document.canonical_text());
    assert_eq!(restored.input_bindings()[0].path, "still:rebound.png");
}

#[test]
fn lens_flare_scene_validation_rejects_unknown_schema_fields_and_gpu_overlimits() {
    let temp = TemporaryDirectory::new();
    let valid_limit_path = temp.scene_path("eight-sources-and-elements.json");
    fs::write(&valid_limit_path, scene_json(0.625, 8, 8))
        .expect("scene at the supported GPU limits should be written");
    parse_scene(&valid_limit_path, Syntax::Ffmpeg)
        .expect("eight sources and eight elements should remain within GPU limits");

    let cases = [
        (
            "unknown-version.json",
            r#"{"schema_version":77,"sources":[{"x":0.625,"y":0.375}],"elements":[{"id":0,"kind":"glow","radius":0.2,"intensity":0.5,"color":{"r":1.0,"g":0.72,"b":0.42}}]}"#.to_owned(),
        ),
        (
            "unknown-field.json",
            r#"{"schema_version":1,"unexpected":true,"sources":[{"x":0.625,"y":0.375}],"elements":[{"id":0,"kind":"glow","radius":0.2,"intensity":0.5,"color":{"r":1.0,"g":0.72,"b":0.42}}]}"#.to_owned(),
        ),
        ("nine-sources.json", scene_json(0.625, 9, 1)),
        ("nine-elements.json", scene_json(0.625, 1, 9)),
    ];

    for (filename, contents) in cases {
        let path = temp.scene_path(filename);
        fs::write(&path, contents).expect("invalid scene should be written for validation");
        let error = parse_scene(&path, Syntax::Ffmpeg)
            .expect_err("invalid scene contract must be rejected before GPU setup");
        let diagnostic = error.to_string();
        assert_ne!(
            error.kind,
            GraphErrorKind::UnknownFilter,
            "{filename}: validation must reach Lens Flare scene loading, not pass because the filter is missing"
        );
        assert!(
            diagnostic.contains("lens-flare")
                || diagnostic.contains("scene")
                || diagnostic.contains("source")
                || diagnostic.contains("element"),
            "{filename}: actionable diagnostics should identify the Lens Flare scene, got {diagnostic:?}"
        );
    }
}
