#![cfg(feature = "media")]

use std::{
    fs,
    io::Write,
    process::{Command, Output, Stdio},
};

fn run_filtergraph(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mforge"))
        .args(args)
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .output()
        .expect("mforge process should start")
}

fn diagnostic_text(output: &Output) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn graph_output(args: &[&str], expected_graph: &str) -> String {
    let output = run_filtergraph(args);
    let text = diagnostic_text(&output);
    assert!(
        output.status.success(),
        "--print-graph should validate without opening inputs or initializing the GPU:\n{text}"
    );
    assert!(
        output.stderr.is_empty(),
        "unexpected graph diagnostics:\n{text}"
    );
    assert_eq!(
        output.stdout.as_slice(),
        expected_graph.as_bytes(),
        "--print-graph must emit the canonical graph and mapped outputs with trailing newlines"
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn assert_location(text: &str, one_based_column: usize) {
    let expected = format!("line 1, column {one_based_column}");
    assert!(
        text.contains(&expected),
        "diagnostic should report exact one-based source location {expected:?}:\n{text}"
    );
}

#[test]
fn versioned_graph_document_loads_through_filter_complex_file() {
    let path = std::env::temp_dir().join(format!(
        "mforge-filtergraph-document-{}.mfg",
        std::process::id()
    ));
    fs::write(
        &path,
        "# mforge-document: {\"schema_version\":1,\"inputs\":[\"base\"],\"nodes\":[{\"id\":\"persistent-blur\",\"output\":\"soft\"}],\"outputs\":[\"soft\"]}\n[base]blur=radius=2:sigma=1[soft]\n",
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .args([
            "--filter-complex-file",
            path.to_str().unwrap(),
            "-i",
            "base=machine-local.png",
            "--print-graph",
        ])
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .output()
        .unwrap();
    let _ = fs::remove_file(path);
    let text = diagnostic_text(&output);
    assert!(
        output.status.success(),
        "document should load without GPU setup:\n{text}"
    );
    assert_eq!(
        output.stdout,
        b"[base]blur=radius=2:sigma=1[soft]\nMapped outputs: [soft]\n"
    );
    assert!(!text.contains("machine-local.png"));
}

#[test]
fn graph_document_can_be_loaded_from_standard_input() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .args([
            "--filter-complex-file",
            "-",
            "-i",
            "base=machine-local.png",
            "--print-graph",
        ])
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"[base]sobel[edges]\n")
        .unwrap();
    let output = child.wait_with_output().unwrap();
    let text = diagnostic_text(&output);
    assert!(
        output.status.success(),
        "stdin graph should parse without GPU setup:\n{text}"
    );
    assert_eq!(
        output.stdout,
        b"[base]sobel[edges]\nMapped outputs: [edges]\n"
    );
}

#[test]
fn compact_graph_file_uses_its_selector_and_reports_file_line_for_mixed_syntax() {
    let path = std::env::temp_dir().join(format!("mforge-compact-{}.mfg", std::process::id()));
    let render = || {
        run_filtergraph(&[
            "--filter-complex-file",
            path.to_str().unwrap(),
            "-i",
            "base=local.png",
            "--print-graph",
        ])
    };
    fs::write(
        &path,
        "# mforge-syntax: compact\n[base]blur=radius:2,sigma:1[soft]\n",
    )
    .unwrap();
    let accepted = render();
    fs::write(
        &path,
        "# mforge-syntax: compact\n[base]blur=radius=2:sigma=1[soft]\n",
    )
    .unwrap();
    let invalid = render();
    fs::remove_file(&path).unwrap();
    assert!(accepted.status.success(), "{}", diagnostic_text(&accepted));
    assert_eq!(
        accepted.stdout,
        b"[base]blur=radius=2:sigma=1[soft]\nMapped outputs: [soft]\n"
    );
    assert!(!invalid.status.success());
    let diagnostic = diagnostic_text(&invalid);
    assert!(diagnostic.contains(path.to_str().unwrap()), "{diagnostic}");
    assert!(diagnostic.contains("line 2, column"), "{diagnostic}");
}

fn assert_invalid_graph(args: &[&str], expected: &str) -> String {
    let output = run_filtergraph(args);
    let text = diagnostic_text(&output);
    assert!(
        !output.status.success(),
        "invalid graph unexpectedly succeeded:\n{text}"
    );
    assert!(
        text.to_ascii_lowercase()
            .contains(&expected.to_ascii_lowercase()),
        "diagnostic should mention {expected:?}:\n{text}"
    );
    text
}

#[test]
fn vf_blur_chain_normalizes_to_canonical_ffmpeg_graph() {
    let expected = "[base]blur=radius=3:sigma=1.25[out]\nMapped outputs: [out]\n";
    let vf = graph_output(
        &[
            "-i",
            "base=missing.png",
            "-vf",
            "blur=radius=3:sigma=1.25",
            "-map",
            "[out]",
            "--print-graph",
        ],
        expected,
    );
    let complex = graph_output(
        &[
            "-i",
            "base=missing.png",
            "-filter-complex",
            "[base]blur=radius=3:sigma=1.25[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        expected,
    );

    assert_eq!(vf, complex);
}

#[test]
fn unnamed_inputs_have_stable_labels_and_keep_declaration_order() {
    graph_output(
        &["-i", "still:plate.png", "-vf", "sobel", "--print-graph"],
        "[in]sobel[out]\nMapped outputs: [out]\n",
    );
    graph_output(
        &[
            "-i",
            "./plate=take.png",
            "-i",
            "in1=foreground.png",
            "--filter-complex",
            "[in2][in1]blend=mode=normal[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "[in2][in1]blend=mode=normal:opacity=1[out]\nMapped outputs: [out]\n",
    );
}

#[test]
fn exposure_filter_parses_and_writes_its_static_stops_canonically() {
    graph_output(
        &[
            "-i",
            "base=missing.png",
            "-vf",
            "exposure=stops=0.5",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "[base]exposure=stops=0.5[out]\nMapped outputs: [out]\n",
    );
}

#[test]
fn exposure_filter_defaults_to_zero_stops_and_serializes_the_default() {
    graph_output(
        &[
            "-i",
            "base=missing.png",
            "-vf",
            "exposure",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "[base]exposure=stops=0[out]\nMapped outputs: [out]\n",
    );
}

#[test]
fn inline_keyframes_are_accepted_for_stable_exposure_node_ids() {
    graph_output(
        &[
            "-i",
            "base=missing.png",
            "-vf",
            "exposure=stops=0",
            "--keyframe",
            "node-000001:motionforge.exposure.stops@0s=0.0:linear",
            "--keyframe",
            "node-000001:motionforge.exposure.stops@2.5s=1.25:linear",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "[base]exposure=stops=0[out]\nMapped outputs: [out]\n",
    );
}

#[test]
fn ffmpeg_graph_supports_source_fanout_and_multiple_mapped_outputs() {
    graph_output(
        &[
            "-i",
            "base=missing.png",
            "-filter-complex",
            "[base]blur=radius=3:sigma=1.25[soft];[base]sobel[edges]",
            "-map",
            "[soft]",
            "-map",
            "[edges]",
            "--print-graph",
        ],
        "[base]blur=radius=3:sigma=1.25[soft];[base]sobel[edges]\nMapped outputs: [soft], [edges]\n",
    );
}

#[test]
fn shuffle_parses_two_named_images_and_canonicalizes_channel_routes() {
    graph_output(
        &[
            "-i",
            "base=base.png",
            "-i",
            "overlay=overlay.png",
            "-filter-complex",
            "[base][overlay]shuffle=red=secondary.blue:green=primary.red:blue=black:alpha=white[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "[base][overlay]shuffle=red=secondary.blue:green=primary.red:blue=black:alpha=white[out]\nMapped outputs: [out]\n",
    );
}

#[test]
fn blend_parses_two_layers_and_optional_matte_in_both_syntaxes() {
    graph_output(
        &[
            "-i",
            "base=base.png",
            "-i",
            "foreground=foreground.png",
            "-i",
            "matte=matte.png",
            "-filter-complex",
            "[base][foreground][matte]blend=mode=screen:opacity=0.8[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "[base][foreground][matte]blend=mode=screen:opacity=0.8:mask-fit=contain[out]\nMapped outputs: [out]\n",
    );
    graph_output(
        &[
            "-i",
            "base=base.png",
            "-i",
            "foreground=foreground.png",
            "-filter-complex",
            "[base][foreground]blend=mode:screen,opacity:0.8[out]",
            "--filter-syntax",
            "compact",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "[base][foreground]blend=mode=screen:opacity=0.8[out]\nMapped outputs: [out]\n",
    );
}

#[test]
fn blend_mask_fit_and_offsets_parse_in_both_syntaxes_and_canonicalize() {
    let expected = "[base][foreground][matte]blend=mode=screen:opacity=0.8:mask-fit=contain:mask-x=3:mask-y=-2[out]\nMapped outputs: [out]\n";
    graph_output(
        &[
            "-i",
            "base=base.png",
            "-i",
            "foreground=foreground.png",
            "-i",
            "matte=matte.png",
            "-filter-complex",
            "[base][foreground][matte]blend=mode=screen:opacity=0.8:mask-fit=contain:mask-x=3:mask-y=-2[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        expected,
    );
    graph_output(
        &[
            "-i",
            "base=base.png",
            "-i",
            "foreground=foreground.png",
            "-i",
            "matte=matte.png",
            "-filter-complex",
            "[base][foreground][matte]blend=mode:screen,opacity:0.8,mask-fit:contain,mask-x:3,mask-y:-2[out]",
            "--filter-syntax",
            "compact",
            "-map",
            "[out]",
            "--print-graph",
        ],
        expected,
    );
}

#[test]
fn blend_mask_fit_rejects_unknown_fit_and_non_i32_offsets() {
    for (graph, expected_diagnostic) in [
        (
            "[base][foreground][matte]blend=mode=normal:mask-fit=shrink[out]",
            "mask-fit",
        ),
        (
            "[base][foreground][matte]blend=mode=normal:mask-x=2147483648[out]",
            "mask-x",
        ),
        (
            "[base][foreground][matte]blend=mode=normal:mask-y=-2147483649[out]",
            "mask-y",
        ),
        (
            "[base][foreground]blend=mode=normal:mask-fit=stretch[out]",
            "third matte input",
        ),
    ] {
        let output = run_filtergraph(&[
            "-i",
            "base=base.png",
            "-i",
            "foreground=foreground.png",
            "-i",
            "matte=matte.png",
            "-filter-complex",
            graph,
            "-map",
            "[out]",
            "--print-graph",
        ]);
        let text = diagnostic_text(&output);
        assert!(
            !output.status.success(),
            "invalid Blend option was accepted: {graph}"
        );
        assert!(
            text.contains(expected_diagnostic),
            "expected diagnostic containing {expected_diagnostic:?}:\n{text}"
        );
    }
}

#[test]
fn blend_rejects_invalid_modes_opacity_and_input_arity() {
    assert_invalid_graph(
        &[
            "-i",
            "base=base.png",
            "-filter-complex",
            "[base]blend=mode=screen[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "foreground",
    );
    assert_invalid_graph(
        &[
            "-i",
            "base=base.png",
            "-i",
            "fg=fg.png",
            "-filter-complex",
            "[base][fg]blend=mode=unknown[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "mode",
    );
    assert_invalid_graph(
        &[
            "-i",
            "base=base.png",
            "-i",
            "fg=fg.png",
            "-filter-complex",
            "[base][fg]blend=mode=screen:opacity=1.1[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "opacity",
    );
    assert_invalid_graph(
        &[
            "-i",
            "base=base.png",
            "-i",
            "fg=fg.png",
            "-i",
            "matte=matte.png",
            "-i",
            "extra=extra.png",
            "-filter-complex",
            "[base][fg][matte][extra]blend=mode=screen[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "optional third",
    );
    assert_invalid_graph(
        &[
            "-i",
            "base=base.png",
            "-i",
            "fg=fg.png",
            "-filter-complex",
            "[base][fg]blend=mode=pass-through[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "mode",
    );
}

#[test]
fn shuffle_requires_a_secondary_input_when_a_route_selects_it() {
    assert_invalid_graph(
        &[
            "-i",
            "base=base.png",
            "-filter-complex",
            "[base]shuffle=red=secondary.blue[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "secondary input label",
    );
}

#[test]
fn shuffle_rejects_more_than_two_image_inputs() {
    assert_invalid_graph(
        &[
            "-i",
            "base=base.png",
            "-i",
            "overlay=overlay.png",
            "-i",
            "matte=matte.png",
            "-filter-complex",
            "[base][overlay][matte]shuffle[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "one primary and one optional secondary",
    );
}

#[test]
fn ffmpeg_comma_chain_canonicalizes_to_explicit_link_graph() {
    let expected = "[base]blur=radius=3:sigma=1.25[soft];[soft]sobel[edges]\nMapped outputs: [soft], [edges]\n";
    let comma_chain = graph_output(
        &[
            "-i",
            "base=missing.png",
            "--filter-complex",
            "[base]blur=radius=3:sigma=1.25[soft],sobel[edges]",
            "-map",
            "[soft]",
            "-map",
            "[edges]",
            "--print-graph",
        ],
        expected,
    );
    let explicit_link = graph_output(
        &[
            "-i",
            "base=missing.png",
            "-filter-complex",
            "[base]blur=radius=3:sigma=1.25[soft];[soft]sobel[edges]",
            "-map",
            "[soft]",
            "-map",
            "[edges]",
            "--print-graph",
        ],
        expected,
    );

    assert_eq!(comma_chain, explicit_link);
}

#[test]
fn implicit_ffmpeg_comma_chain_canonicalizes_to_explicit_links() {
    let expected = "[base]blur=radius=3:sigma=1.25[node-0001.image];[node-0001.image]sobel[edges]\nMapped outputs: [edges]\n";
    let implicit = graph_output(
        &[
            "-i",
            "base=missing.png",
            "-filter-complex",
            "[base]blur=radius=3:sigma=1.25,sobel[edges]",
            "-map",
            "[edges]",
            "--print-graph",
        ],
        expected,
    );
    let explicit = graph_output(
        &[
            "-i",
            "base=missing.png",
            "-filter-complex",
            "[base]blur=radius=3:sigma=1.25[node-0001.image];[node-0001.image]sobel[edges]",
            "-map",
            "[edges]",
            "--print-graph",
        ],
        expected,
    );

    assert_eq!(implicit, explicit);
}

#[test]
fn implicit_intermediate_labels_skip_input_and_producer_collisions() {
    graph_output(
        &[
            "-i",
            "base=missing.png",
            "-i",
            "node-0001.image=reserved.png",
            "-filter-complex",
            "[base]sobel[node-0002.image];[base]blur=radius=3:sigma=1.25,sobel[edges]",
            "-map",
            "[edges]",
            "--print-graph",
        ],
        "[base]sobel[node-0002.image];[base]blur=radius=3:sigma=1.25[node-0003.image];[node-0003.image]sobel[edges]\nMapped outputs: [edges]\n",
    );
}

#[test]
fn implicit_intermediate_labels_reserve_later_unresolved_references() {
    let text = assert_invalid_graph(
        &[
            "-i",
            "base=missing.png",
            "-filter-complex",
            "[base]blur=radius=3:sigma=1.25,sobel[edges];[node-0001.image]sobel[other]",
            "-map",
            "[edges]",
            "-map",
            "[other]",
            "--print-graph",
        ],
        "unresolved input",
    );
    assert!(
        text.contains("node-0001.image"),
        "diagnostic should preserve the unresolved reference label:\n{text}"
    );
    assert_location(&text, 45);
}

#[test]
fn compact_and_ffmpeg_spellings_have_identical_canonical_output() {
    let expected = "[base]blur=radius=3:sigma=1.25[soft];[base]sobel[edges]\nMapped outputs: [soft], [edges]\n";
    let ffmpeg = graph_output(
        &[
            "-i",
            "base=missing.png",
            "--filter-syntax",
            "ffmpeg",
            "--filter-complex",
            "[base]blur=radius=3:sigma=1.25[soft];[base]sobel[edges]",
            "-map",
            "[soft]",
            "-map",
            "[edges]",
            "--print-graph",
        ],
        expected,
    );
    let compact = graph_output(
        &[
            "-i",
            "base=missing.png",
            "--filter-syntax",
            "compact",
            "--filter-complex",
            "[base]blur=radius:3,sigma:1.25[soft];[base]sobel[edges]",
            "-map",
            "[soft]",
            "-map",
            "[edges]",
            "--print-graph",
        ],
        expected,
    );

    assert_eq!(ffmpeg, compact);
}

#[test]
fn print_graph_lists_only_the_selected_terminal_branch() {
    graph_output(
        &[
            "-i",
            "base=missing.png",
            "-filter-complex",
            "[base]blur=radius=3:sigma=1.25[soft];[base]sobel[edges]",
            "-map",
            "[edges]",
            "--print-graph",
        ],
        "[base]blur=radius=3:sigma=1.25[soft];[base]sobel[edges]\nMapped outputs: [edges]\n",
    );
}

#[test]
fn namespaced_tui_labels_parse_and_round_trip_in_canonical_graph() {
    let expected = "[source.main]blur=radius=3:sigma=1.25[node-0001.image]\nMapped outputs: [node-0001.image]\n";
    let canonical = graph_output(
        &[
            "-i",
            "source.main=missing.png",
            "-filter-complex",
            "[source.main]blur=radius=3:sigma=1.25[node-0001.image]",
            "-map",
            "[node-0001.image]",
            "--print-graph",
        ],
        expected,
    );
    let round_trip = graph_output(
        &[
            "-i",
            "source.main=missing.png",
            "-filter-complex",
            canonical
                .lines()
                .next()
                .expect("canonical graph line exists"),
            "-map",
            "[node-0001.image]",
            "--print-graph",
        ],
        expected,
    );

    assert_eq!(
        canonical, round_trip,
        "label spelling must survive parse/print/parse"
    );
}

#[test]
fn duplicate_blur_parameter_is_reported_at_the_duplicate_key() {
    let text = assert_invalid_graph(
        &[
            "-i",
            "base=missing.png",
            "-filter-complex",
            "[base]blur=radius=3:radius=4:sigma=1.25[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "blur parameter radius is specified more than once",
    );
    assert_location(&text, 21);
}

#[test]
fn duplicate_mapped_output_label_is_reported() {
    assert_invalid_graph(
        &[
            "-i",
            "base=missing.png",
            "-filter-complex",
            "[base]sobel[edges]",
            "-map",
            "[edges]",
            "-map",
            "[edges]",
            "--print-graph",
        ],
        "mapped more than once",
    );
}

#[test]
fn object_marker_labels_namespace_cannot_collide_with_an_image_output_during_parse() {
    let output = run_filtergraph(&[
        "-i",
        "base=base.png",
        "-i",
        "overlay=overlay.png",
        "-filter-complex",
        "[base]object-marker=threshold=128:contours=true[split];[overlay]sobel[split.labels]",
        "-map",
        "[split.labels]",
        "--print-graph",
    ]);
    let text = diagnostic_text(&output);
    assert!(
        !output.status.success(),
        "parse must reject an image output that aliases Object Marker labels:\n{text}"
    );
    assert!(
        text.contains("split.labels"),
        "collision diagnostic should identify the shared typed/image label:\n{text}"
    );
}

#[test]
fn object_marker_labels_namespace_cannot_collide_with_an_image_output_during_document_load() {
    let path = std::env::temp_dir().join(format!(
        "mforge-object-marker-namespace-collision-{}.mfg",
        std::process::id()
    ));
    fs::write(
        &path,
        "# mforge-document: {\"schema_version\":1,\"inputs\":[\"base\",\"overlay\"],\"nodes\":[{\"id\":\"marker\",\"output\":\"split\"},{\"id\":\"edges\",\"output\":\"split.labels\"}],\"outputs\":[\"split.labels\"]}\n[base]object-marker=threshold=128:contours=true[split];[overlay]sobel[split.labels]\n",
    )
    .expect("versioned collision document should be written");
    let output = run_filtergraph(&[
        "--filter-complex-file",
        path.to_str().expect("temporary path should be UTF-8"),
        "-i",
        "base=base.png",
        "-i",
        "overlay=overlay.png",
        "--print-graph",
    ]);
    let _ = fs::remove_file(path);
    let text = diagnostic_text(&output);
    assert!(
        !output.status.success(),
        "loading a versioned graph must revalidate cross-namespace output identity:\n{text}"
    );
    assert!(
        text.contains("split.labels"),
        "document-load diagnostic should identify the shared typed/image label:\n{text}"
    );
}

#[test]
fn unknown_filter_in_ffmpeg_and_compact_syntax_reports_exact_source_column() {
    let ffmpeg = assert_invalid_graph(
        &[
            "-i",
            "base=missing.png",
            "--filter-syntax",
            "ffmpeg",
            "--filter-complex",
            "[base]unknown[bad]",
            "-map",
            "[bad]",
            "--print-graph",
        ],
        "unknown filter",
    );
    assert_location(&ffmpeg, 7);

    let compact = assert_invalid_graph(
        &[
            "-i",
            "base=missing.png",
            "--filter-syntax",
            "compact",
            "--filter-complex",
            "[base]unknown[bad]",
            "-map",
            "[bad]",
            "--print-graph",
        ],
        "unknown filter",
    );
    assert_location(&compact, 7);
}

#[test]
fn unknown_parameter_is_reported() {
    let text = assert_invalid_graph(
        &[
            "-i",
            "base=missing.png",
            "-filter-complex",
            "[base]blur=radius=3:sigma=1.25:bogus=4[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "unknown blur parameter",
    );
    assert_location(&text, 32);
}

#[test]
fn invalid_gaussian_value_is_reported_at_the_invalid_value() {
    let text = assert_invalid_graph(
        &[
            "-i",
            "base=missing.png",
            "-filter-complex",
            "[base]blur=radius=3:sigma=0[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "sigma",
    );
    assert_location(&text, 27);
}

#[test]
fn unresolved_filter_input_is_reported_with_source_column() {
    let text = assert_invalid_graph(
        &[
            "-i",
            "base=missing.png",
            "-filter-complex",
            "[missing]sobel[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "missing",
    );
    assert_location(&text, 1);
}

#[test]
fn compact_delimiters_are_rejected_in_ffmpeg_mode() {
    assert_invalid_graph(
        &[
            "-i",
            "base=missing.png",
            "--filter-syntax",
            "ffmpeg",
            "-filter-complex",
            "[base]blur=radius:3,sigma:1.25[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "compact",
    );
}

#[test]
fn ffmpeg_option_delimiters_are_rejected_in_compact_mode() {
    assert_invalid_graph(
        &[
            "-i",
            "base=missing.png",
            "--filter-syntax",
            "compact",
            "-filter-complex",
            "[base]blur=radius=3:sigma=1.25[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "delimiter",
    );
}

#[test]
fn duplicate_output_label_is_reported_with_source_column() {
    let text = assert_invalid_graph(
        &[
            "-i",
            "base=missing.png",
            "-filter-complex",
            "[base]blur=radius=3:sigma=1.25[out];[base]sobel[out]",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "duplicate output",
    );
    assert_location(&text, 48);
}

#[test]
fn unresolved_mapped_label_is_reported() {
    let text = assert_invalid_graph(
        &[
            "-i",
            "base=missing.png",
            "-filter-complex",
            "[base]sobel[edges]",
            "-map",
            "[missing]",
            "--print-graph",
        ],
        "missing",
    );
    assert_location(&text, 1);
}

#[test]
fn missing_output_label_bracket_reports_eof_column() {
    let text = assert_invalid_graph(
        &[
            "-i",
            "base=missing.png",
            "-filter-complex",
            "[base]blur=radius=3:sigma=1.25[out",
            "-map",
            "[out]",
            "--print-graph",
        ],
        "syntax",
    );
    assert_location(&text, 35);
}

#[test]
fn bounded_malformed_inputs_return_filtergraph_diagnostics_without_panicking() {
    let malformed = [
        "",
        ";",
        "[",
        "]",
        "[base",
        "[base]",
        "[base]blur[",
        "[][]sobel[out]",
    ];

    for graph in malformed {
        let output = run_filtergraph(&[
            "-i",
            "base=missing.png",
            "-filter-complex",
            graph,
            "-map",
            "[out]",
            "--print-graph",
        ]);
        let text = diagnostic_text(&output);
        let lower = text.to_ascii_lowercase();

        assert!(
            !lower.contains("panicked at"),
            "malformed graph {graph:?} panicked:\n{text}"
        );
        assert!(
            !output.status.success(),
            "malformed graph {graph:?} unexpectedly succeeded:\n{text}"
        );
        assert!(
            lower.contains("syntax")
                || lower.contains("filtergraph")
                || lower.contains("malformed"),
            "malformed graph {graph:?} did not reach filtergraph validation:\n{text}"
        );
    }
}

#[test]
fn panorama_filter_accepts_arbitrary_ordered_inputs_and_composes_with_sobel() {
    graph_output(
        &[
            "-i",
            "north=still:north.png",
            "-i",
            "center=still:center.png",
            "-i",
            "south=still:south.png",
            "-filter-complex",
            "[north][center][south]panorama=width=1600:height=900:origin-x=-12:origin-y=24:feather=48[pano];[pano]sobel[edges]",
            "-map",
            "[edges]",
            "--print-graph",
        ],
        "[north][center][south]panorama=width=1600:height=900:origin-x=-12:origin-y=24:feather=48[pano];[pano]sobel[edges]\nMapped outputs: [edges]\n",
    );
}

#[test]
fn panorama_filter_rejects_missing_canvas_and_unknown_options() {
    for (expression, expected) in [
        ("[a][b]panorama[stitched]", "canvas"),
        (
            "[a][b]panorama=width=100:height=80:unknown=1[stitched]",
            "unknown",
        ),
    ] {
        let text = assert_invalid_graph(
            &[
                "-i",
                "a=still:a.png",
                "-i",
                "b=still:b.png",
                "-filter-complex",
                expression,
                "-map",
                "[stitched]",
                "--print-graph",
            ],
            expected,
        );
        assert!(
            text.contains("panorama"),
            "diagnostic lost filter context: {text}"
        );
    }
}

#[test]
fn multifocus_filter_canonicalizes_typed_options_and_composes_with_sobel() {
    graph_output(
        &[
            "-i",
            "near=still:near.png",
            "-i",
            "far=still:far.png",
            "-filter-complex",
            "[near][far]multifocus=iterations=200:auto-crop=true:crop-inset=0.015:levels=6:sharpness=1:enhance-contrast=false[focus];[focus]sobel[edges]",
            "-map",
            "[edges]",
            "--print-graph",
        ],
        "[near][far]multifocus=iterations=200:auto-crop=true:crop-inset=0.015:levels=6:sharpness=1:enhance-contrast=false[focus];[focus]sobel[edges]\nMapped outputs: [edges]\n",
    );
}

#[test]
fn multifocus_filter_rejects_invalid_source_count_and_settings() {
    assert_invalid_graph(
        &[
            "-i",
            "near=still:near.png",
            "-filter-complex",
            "[near]multifocus[focus]",
            "-map",
            "[focus]",
            "--print-graph",
        ],
        "at least two",
    );
    for (expression, expected) in [
        ("[a][b]multifocus=iterations=0[focus]", "iterations"),
        ("[a][b]multifocus=levels=0[focus]", "levels"),
        ("[a][b]multifocus=sharpness=5[focus]", "sharpness"),
        ("[a][b]multifocus=disk=true[focus]", "unknown"),
    ] {
        assert_invalid_graph(
            &[
                "-i",
                "a=still:a.png",
                "-i",
                "b=still:b.png",
                "-filter-complex",
                expression,
                "-map",
                "[focus]",
                "--print-graph",
            ],
            expected,
        );
    }
}
