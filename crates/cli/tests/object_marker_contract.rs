#![cfg(feature = "media")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
const LABEL_MAGIC: &[u8; 8] = b"MFLABEL\0";

static TEST_DIRECTORY_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time should be after the Unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "mforge-object-marker-{}-{nonce}-{}",
            std::process::id(),
            TEST_DIRECTORY_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).expect("test directory should be created");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn black_still(directory: &TestDirectory) -> PathBuf {
    let path = directory.path().join("empty-foreground.png");
    let rgba = [0, 0, 0, 255].repeat((WIDTH * HEIGHT) as usize);
    image::save_buffer(&path, &rgba, WIDTH, HEIGHT, image::ColorType::Rgba8)
        .expect("deterministic empty foreground fixture should be written");
    path
}

fn run_cli(arguments: &[String], required_gpu: bool) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mforge"));
    command.args(arguments).env(
        "WGPU_BACKEND",
        if required_gpu {
            "metal"
        } else {
            "motionforge-invalid-backend"
        },
    );
    if required_gpu {
        command.env("MOTIONFORGE_REQUIRE_GPU", "1");
    }
    command.output().expect("mforge should start")
}

fn text(output: &Output) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn graph_arguments(input: &Path, contours: bool) -> Vec<String> {
    vec![
        "-i".into(),
        format!("base=still:{}", input.display()),
        "-filter-complex".into(),
        format!("[base]object-marker=threshold=128:contours={contours}[split]"),
    ]
}

fn label_envelope(width: u32, height: u32, labels: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(24 + labels.len() * 4);
    bytes.extend_from_slice(LABEL_MAGIC);
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(&width.to_le_bytes());
    bytes.extend_from_slice(&height.to_le_bytes());
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    for label in labels {
        bytes.extend_from_slice(&label.to_le_bytes());
    }
    bytes
}

fn dark_rgb_still(directory: &TestDirectory) -> (PathBuf, Vec<u8>) {
    let path = directory.path().join("dark-rgb.png");
    let input = image::RgbaImage::from_fn(WIDTH, HEIGHT, |x, y| {
        image::Rgba([
            (3 * x + 2 * y + 11) as u8,
            (x + 5 * y + 13) as u8,
            (5 * x + y + 3) as u8,
            255,
        ])
    });
    input.save(&path).expect("write dark RGB still fixture");
    (path, input.into_raw())
}

fn mixed_graph_arguments(input: &Path, contours: &Path, png: &Path, labels: &Path) -> Vec<String> {
    let mut arguments = vec![
        "-i".into(),
        format!("base=still:{}", input.display()),
        "-filter-complex".into(),
        "[base]object-marker=threshold=128:contours=true[split];[base]shuffle=red=primary.blue:blue=primary.red[image]".into(),
    ];
    for (label, path) in [
        ("[split.contours]", contours),
        ("[image]", png),
        ("[split.labels]", labels),
    ] {
        arguments.extend([
            "-map".into(),
            label.into(),
            "-o".into(),
            path.display().to_string(),
        ]);
    }
    arguments
}

#[test]
fn parses_object_marker_as_a_typed_graph_operation_and_maps_labels() {
    let directory = TestDirectory::new();
    let input = black_still(&directory);
    let mut arguments = graph_arguments(&input, false);
    arguments.extend([
        "-map".into(),
        "[split.labels]".into(),
        "--print-graph".into(),
    ]);
    let output = run_cli(&arguments, false);
    let output_text = text(&output);
    assert!(
        output.status.success(),
        "Object Marker should parse without opening the input or initializing a GPU:\n{output_text}"
    );
    assert!(
        output
            .stdout
            .windows(b"object-marker".len())
            .any(|w| w == b"object-marker")
    );
    assert!(
        output_text.contains("Mapped outputs: [split.labels]"),
        "the canonical graph should expose the typed labels output:\n{output_text}"
    );
}

#[test]
fn exports_exact_empty_mask_label_envelope_on_required_metal() {
    let directory = TestDirectory::new();
    let input = black_still(&directory);
    let label_path = directory.path().join("labels.mflabel");
    let mut arguments = graph_arguments(&input, false);
    arguments.extend([
        "-map".into(),
        "[split.labels]".into(),
        "-o".into(),
        label_path.display().to_string(),
    ]);

    let output = run_cli(&arguments, true);
    let output_text = text(&output);
    assert!(
        output.status.success(),
        "empty foreground should produce a valid label artifact on required Metal:\n{output_text}"
    );
    let labels = vec![1; (WIDTH * HEIGHT) as usize];
    assert_eq!(
        fs::read(&label_path).expect("label artifact should be published"),
        label_envelope(WIDTH, HEIGHT, &labels),
        "an analytically empty foreground has exact background label 1 at every pixel; the envelope must be little-endian and exclude the status trailer"
    );
}

#[test]
fn exports_opt_in_empty_contours_in_one_typed_output_batch_on_required_metal() {
    let directory = TestDirectory::new();
    let input = black_still(&directory);
    let label_path = directory.path().join("labels.mflabel");
    let contours_path = directory.path().join("contours.json");
    let mut arguments = graph_arguments(&input, true);
    arguments.extend([
        "-map".into(),
        "[split.labels]".into(),
        "-o".into(),
        label_path.display().to_string(),
        "-map".into(),
        "[split.contours]".into(),
        "-o".into(),
        contours_path.display().to_string(),
    ]);

    let output = run_cli(&arguments, true);
    let output_text = text(&output);
    assert!(
        output.status.success(),
        "explicit empty contour output should be returned alongside labels:\n{output_text}"
    );
    assert_eq!(
        fs::read(&label_path).expect("label artifact should be published"),
        label_envelope(WIDTH, HEIGHT, &vec![1; (WIDTH * HEIGHT) as usize])
    );
    let contours: serde_json::Value = serde_json::from_slice(
        &fs::read(&contours_path).expect("contour artifact should be published"),
    )
    .expect("contour artifact should be valid JSON");
    assert_eq!(contours["schema_version"], 1);
    assert_eq!(contours["width"], WIDTH);
    assert_eq!(contours["height"], HEIGHT);
    assert_eq!(
        contours["rings"],
        serde_json::Value::Array(Vec::new()),
        "the independent CPU oracle for an empty mask contains no contour rings"
    );
}

#[test]
fn overwrite_replaces_mapped_object_marker_labels_and_contours() {
    let directory = TestDirectory::new();
    let input = black_still(&directory);
    let labels = directory.path().join("labels.mflabel");
    let contours = directory.path().join("contours.json");
    let mut arguments = graph_arguments(&input, true);
    arguments.extend([
        "-map".into(),
        "[split.contours]".into(),
        "-o".into(),
        contours.display().to_string(),
        "-map".into(),
        "[split.labels]".into(),
        "-o".into(),
        labels.display().to_string(),
    ]);
    assert_object_marker_overwrite(&directory, arguments, &labels, &contours);
}

#[test]
fn overwrite_replaces_object_marker_command_labels_and_contours() {
    let directory = TestDirectory::new();
    let input = black_still(&directory);
    let labels = directory.path().join("labels.mflabel");
    let contours = directory.path().join("contours.json");
    let arguments = vec![
        "object-marker".into(),
        "-i".into(),
        input.display().to_string(),
        "--labels".into(),
        labels.display().to_string(),
        "--contours".into(),
        contours.display().to_string(),
        "--threshold".into(),
        "128".into(),
    ];
    assert_object_marker_overwrite(&directory, arguments, &labels, &contours);
}

fn assert_object_marker_overwrite(
    directory: &TestDirectory,
    mut arguments: Vec<String>,
    labels: &Path,
    contours: &Path,
) {
    let previous_labels = label_envelope(1, 1, &[1]);
    let previous_contours = br#"{"schema_version":1,"width":1,"height":1,"rings":[]}"#;
    fs::write(labels, &previous_labels).unwrap();
    fs::write(contours, previous_contours).unwrap();

    let refused = run_cli(&arguments, false);
    assert!(!refused.status.success());
    assert!(
        text(&refused).contains("already exists"),
        "{}",
        text(&refused)
    );
    assert_eq!(fs::read(labels).unwrap(), previous_labels);
    assert_eq!(fs::read(contours).unwrap(), previous_contours);
    assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 3);

    arguments.push("--overwrite".into());
    let output = run_cli(&arguments, true);
    assert!(output.status.success(), "{}", text(&output));

    // The opaque black fixture has background label 1 everywhere and no contour rings.
    assert_eq!(
        fs::read(labels).unwrap(),
        label_envelope(WIDTH, HEIGHT, &vec![1; (WIDTH * HEIGHT) as usize])
    );
    let contour_json: serde_json::Value =
        serde_json::from_slice(&fs::read(contours).unwrap()).unwrap();
    assert_eq!(
        contour_json,
        serde_json::json!({ "schema_version": 1, "width": WIDTH, "height": HEIGHT, "rings": [] })
    );
    assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 3);
}

#[test]
fn exports_contours_png_and_labels_in_mixed_map_order_on_required_metal() {
    let directory = TestDirectory::new();
    let (input, source_pixels) = dark_rgb_still(&directory);
    let contours = directory.path().join("contours.json");
    let png = directory.path().join("shuffled.png");
    let labels = directory.path().join("labels.mflabel");
    let report_path = directory.path().join("render-report.json");

    let mut args = mixed_graph_arguments(&input, &contours, &png, &labels);
    args.extend(["--report".to_owned(), report_path.display().to_string()]);
    let output = run_cli(&args, true);
    assert!(
        output.status.success(),
        "contour, image and labels maps must publish their typed artifacts together:\n{}",
        text(&output)
    );

    let pixels = image::open(&png)
        .expect("decode the published PNG")
        .into_rgba8();
    let expected = source_pixels
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[red, green, blue, alpha]| [blue, green, red, alpha])
        .collect::<Vec<_>>();
    assert_eq!(pixels.dimensions(), (WIDTH, HEIGHT));
    assert_eq!(
        pixels.as_raw(),
        &expected,
        "the image destination uses the selected Shuffle branch"
    );

    let expected_labels = vec![1; (WIDTH * HEIGHT) as usize];
    assert_eq!(
        fs::read(&labels).expect("read the mixed label artifact"),
        label_envelope(WIDTH, HEIGHT, &expected_labels),
        "the fixture has no foreground above threshold; every label is background"
    );
    let contour_json: serde_json::Value =
        serde_json::from_slice(&fs::read(&contours).expect("read the mixed contour artifact"))
            .expect("parse contour JSON from the first mapped destination");
    assert_eq!(
        contour_json,
        serde_json::json!({"schema_version": 1, "width": WIDTH, "height": HEIGHT, "rings": []})
    );
    let report_text = fs::read_to_string(report_path).expect("read the mixed render report");
    assert!(!report_text.contains(directory.path().to_str().unwrap()));
    let report: serde_json::Value = serde_json::from_str(&report_text).unwrap();
    assert_eq!(report["schema_version"], 1);
    assert_eq!(report["status"], "succeeded");
    assert_eq!(report["completed_frames"], 1);
    let measurements = &report["measurements"];
    for stage in [
        "decode_ms",
        "graph_prepare_ms",
        "execution_readback_ms",
        "encode_ms",
    ] {
        let duration = measurements[stage]
            .as_u64()
            .unwrap_or_else(|| panic!("expected observed stage {stage}: {measurements}"));
        assert!(duration <= report["elapsed_ms"].as_u64().unwrap());
    }
    assert_eq!(measurements["execution_engine"], "wgpu");
    if cfg!(target_os = "macos") {
        assert_eq!(measurements["backend"], "Metal");
    }
    assert!(
        measurements["device"]
            .as_str()
            .is_some_and(|name| !name.is_empty())
    );
    assert_eq!(
        measurements["primary_extent"],
        serde_json::json!([WIDTH, HEIGHT])
    );
    assert!(measurements["nominal_source_rate"].is_null());
    for endpoint in ["first", "last"] {
        assert_eq!(measurements[format!("{endpoint}_frame_index")], 0);
        assert_eq!(
            measurements[format!("{endpoint}_frame_pts_seconds")].as_f64(),
            Some(0.0)
        );
    }
    let resources = &measurements["resources"];
    let image_bytes = u64::from(WIDTH * HEIGHT * 4);
    let submissions = resources["submissions"].as_u64().unwrap();
    assert!(
        submissions >= 2,
        "watershed and final readback: {resources}"
    );
    assert_eq!(resources["gpu_copy_count"], submissions - 1 + 4);
    assert_eq!(resources["host_input_bytes"], image_bytes);
    assert!(resources["host_output_bytes"].as_u64().unwrap() >= 3 * image_bytes);
}

#[test]
fn dry_run_explains_mixed_object_marker_maps_and_real_readback_dependencies() {
    let directory = TestDirectory::new();
    let (input, _) = dark_rgb_still(&directory);
    let root = directory.path().canonicalize().unwrap();
    let contours = root.join("contours.json");
    let png = root.join("shuffled.png");
    let labels = root.join("labels.mflabel");
    let plan = inspect_object_marker(mixed_graph_arguments(&input, &contours, &png, &labels));

    let outputs = plan["outputs"].as_array().unwrap();
    assert_eq!(outputs.len(), 3, "only the public maps are emitted: {plan}");
    for (output, label, path, kind) in [
        (&outputs[0], "split.contours", &contours, "contours"),
        (&outputs[1], "image", &png, "image"),
        (&outputs[2], "split.labels", &labels, "labels"),
    ] {
        assert_eq!(output["label"], label);
        assert_eq!(
            output["destination"],
            serde_json::json!({ "path": path, "kind": kind })
        );
        assert!(!path.exists(), "inspection published {}", path.display());
    }

    assert_explained_buffer(&plan, &outputs[0], 7_072);
    assert_explained_buffer(&plan, &outputs[2], 888);
    assert_ne!(outputs[0]["resource"], outputs[2]["resource"]);
    let texture = plan["textures"]
        .as_array()
        .unwrap()
        .iter()
        .find(|texture| texture["id"] == outputs[1]["resource"])
        .expect("mapped Shuffle output refers to a retained texture");
    assert_eq!(texture["extent"], serde_json::json!([WIDTH, HEIGHT, 1]));
    assert_eq!(texture["format"], "Rgba8");
    assert!(outputs[1]["buffer_range"].is_null());
    let dependencies = outputs[0]["readback_dependencies"].as_array().unwrap();
    assert!(dependencies.iter().any(|dependency| {
        dependency["resource"] == outputs[2]["resource"]
            && dependency["buffer_range"] == outputs[2]["buffer_range"]
    }));
    assert_eq!(plan["runtime"], "unavailable_before_execution");
    assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 1);
}

#[test]
fn dry_run_keeps_hidden_label_status_readback_for_contour_only_map() {
    let directory = TestDirectory::new();
    let (input, _) = dark_rgb_still(&directory);
    let contours = directory.path().join("only-contours.json");
    let mut arguments = graph_arguments(&input, true);
    arguments.extend([
        "-map".into(),
        "[split.contours]".into(),
        "-o".into(),
        contours.display().to_string(),
    ]);
    let plan = inspect_object_marker(arguments);

    let outputs = plan["outputs"].as_array().unwrap();
    assert_eq!(
        outputs.len(),
        1,
        "the hidden label readback is not a public map"
    );
    let mapped = &outputs[0];
    assert_eq!(mapped["label"], "split.contours");
    assert_eq!(mapped["destination"]["kind"], "contours");
    assert_explained_buffer(&plan, mapped, 7_072);
    let dependencies = mapped["readback_dependencies"].as_array().unwrap();
    assert_eq!(
        dependencies.len(),
        1,
        "contours need the matching label/status readback"
    );
    assert_explained_buffer(&plan, &dependencies[0], 888);
    assert_ne!(mapped["resource"], dependencies[0]["resource"]);
    assert!(!contours.exists());
    assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 1);
}

#[test]
fn dry_run_rejects_wrong_contour_extension_before_decoding_input() {
    let directory = TestDirectory::new();
    let missing = directory.path().join("missing-input.png");
    let wrong_extension = directory.path().join("wrong-contours.mflabel");
    let mut arguments = graph_arguments(&missing, true);
    arguments.extend([
        "-map".into(),
        "[split.contours]".into(),
        "-o".into(),
        wrong_extension.display().to_string(),
        "--dry-run".into(),
        "--explain-format".into(),
        "json".into(),
    ]);
    let output = run_cli(&arguments, false);
    let diagnostic = text(&output);
    assert!(!output.status.success());
    assert!(
        diagnostic.contains("split.contours")
            && diagnostic.contains("requires the .json extension"),
        "wrong contour extension must fail before decode: {diagnostic}"
    );
    assert!(output.stdout.is_empty());
    assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 0);
}

fn inspect_object_marker(mut arguments: Vec<String>) -> serde_json::Value {
    arguments.extend(["--dry-run".into(), "--explain-format".into(), "json".into()]);
    let output = run_cli(&arguments, false);
    assert!(output.status.success(), "{}", text(&output));
    serde_json::from_slice(&output.stdout).expect("typed Object Marker dry-run JSON")
}

fn assert_explained_buffer(plan: &serde_json::Value, binding: &serde_json::Value, size: u64) {
    assert_eq!(
        binding["buffer_range"],
        serde_json::json!({ "offset": 0, "size": size })
    );
    let buffer = plan["buffers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|buffer| buffer["id"] == binding["resource"])
        .expect("readback refers to a retained logical buffer");
    assert!(
        buffer["bytes"]
            .as_u64()
            .is_some_and(|actual| actual >= size)
    );
}

#[test]
fn rejects_occupied_final_mixed_destination_without_publishing_siblings() {
    let directory = TestDirectory::new();
    let (input, _) = dark_rgb_still(&directory);
    let contours = directory.path().join("contours.json");
    let png = directory.path().join("shuffled.png");
    let labels = directory.path().join("occupied.mflabel");
    let original = b"keep existing last destination";
    fs::write(&labels, original).expect("reserve the final mapped destination");

    let output = run_cli(
        &mixed_graph_arguments(&input, &contours, &png, &labels),
        false,
    );
    let diagnostic = text(&output);
    assert!(
        !output.status.success()
            && diagnostic.contains("occupied.mflabel")
            && diagnostic.contains("already exists"),
        "identify the occupied final destination in the mixed transaction:\n{diagnostic}"
    );
    assert_eq!(fs::read(&labels).unwrap(), original);
    assert!(
        !contours.exists() && !png.exists(),
        "preceding mapped siblings must stay absent"
    );
    let mut names = fs::read_dir(directory.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect::<Vec<_>>();
    names.sort_unstable();
    assert_eq!(
        names,
        ["dark-rgb.png", "occupied.mflabel"],
        "failure must not leave staging artifacts"
    );
}

#[test]
fn rejects_contour_mapping_when_contours_are_not_enabled() {
    let directory = TestDirectory::new();
    let input = black_still(&directory);
    let mut arguments = graph_arguments(&input, false);
    arguments.extend([
        "-map".into(),
        "[split.contours]".into(),
        "--print-graph".into(),
    ]);
    let output = run_cli(&arguments, false);
    let output_text = text(&output);
    assert!(
        !output.status.success(),
        "contour output must not silently allocate contour buffers by default:\n{output_text}"
    );
    assert!(
        output_text.to_ascii_lowercase().contains("contours=true"),
        "diagnostic should tell the user how to request contours:\n{output_text}"
    );
}

#[test]
fn rejects_unpaired_typed_maps_and_outputs_before_gpu_setup() {
    let directory = TestDirectory::new();
    let input = black_still(&directory);
    let mut arguments = graph_arguments(&input, true);
    arguments.extend([
        "-map".into(),
        "[split.labels]".into(),
        "-map".into(),
        "[split.contours]".into(),
        "-o".into(),
        directory
            .path()
            .join("labels.mflabel")
            .display()
            .to_string(),
        "--print-graph".into(),
    ]);
    let output = run_cli(&arguments, false);
    let output_text = text(&output);
    assert!(
        !output.status.success(),
        "every mapped typed resource must have exactly one matching output path:\n{output_text}"
    );
    assert!(
        output_text.to_ascii_lowercase().contains("same number"),
        "diagnostic should explain map/output pairing:\n{output_text}"
    );
    assert!(
        !directory.path().join("labels.mflabel").exists(),
        "invalid map/output pairing must fail before creating artifacts"
    );
}

#[test]
fn object_marker_command_outputs_match_the_filtergraph_and_cpu_reference() {
    let directory = TestDirectory::new();
    let input = black_still(&directory);
    let command_labels = directory.path().join("command-labels.mflabel");
    let command_contours = directory.path().join("command-contours.json");
    let graph_labels = directory.path().join("graph-labels.mflabel");
    let graph_contours = directory.path().join("graph-contours.json");

    let command = run_cli(
        &[
            "object-marker".into(),
            "-i".into(),
            input.display().to_string(),
            "--labels".into(),
            command_labels.display().to_string(),
            "--contours".into(),
            command_contours.display().to_string(),
        ],
        true,
    );
    assert!(
        command.status.success(),
        "typed Object Marker command should execute on required Metal:\n{}",
        text(&command)
    );

    let mut graph = graph_arguments(&input, true);
    graph.extend([
        "-map".into(),
        "[split.labels]".into(),
        "-o".into(),
        graph_labels.display().to_string(),
        "-map".into(),
        "[split.contours]".into(),
        "-o".into(),
        graph_contours.display().to_string(),
    ]);
    let graph = run_cli(&graph, true);
    assert!(
        graph.status.success(),
        "equivalent filtergraph should execute on required Metal:\n{}",
        text(&graph)
    );

    let labels = fs::read(&command_labels).expect("command should publish labels");
    assert_eq!(
        labels,
        label_envelope(WIDTH, HEIGHT, &vec![1; (WIDTH * HEIGHT) as usize]),
        "independent CPU reference for an empty foreground is background label 1 everywhere"
    );
    assert_eq!(
        labels,
        fs::read(&graph_labels).expect("filtergraph should publish labels"),
        "convenience command must lower to the existing filtergraph contract"
    );
    let command_contour_bytes =
        fs::read(&command_contours).expect("command should publish contours");
    assert_eq!(
        command_contour_bytes,
        fs::read(&graph_contours).expect("filtergraph should publish contours")
    );
    let contours: serde_json::Value =
        serde_json::from_slice(&command_contour_bytes).expect("contours should be valid JSON");
    assert_eq!(contours["schema_version"], 1);
    assert_eq!(contours["width"], WIDTH);
    assert_eq!(contours["height"], HEIGHT);
    assert_eq!(
        contours["rings"],
        serde_json::Value::Array(Vec::new()),
        "independent empty-mask contour reference contains no rings"
    );

    let labels_only_path = directory.path().join("labels-only.mflabel");
    let labels_only = run_cli(
        &[
            "object-marker".into(),
            "-i".into(),
            input.display().to_string(),
            "--labels".into(),
            labels_only_path.display().to_string(),
        ],
        true,
    );
    assert!(
        labels_only.status.success(),
        "contours should remain optional:\n{}",
        text(&labels_only)
    );
    assert_eq!(
        fs::read(&labels_only_path).expect("labels-only command should publish labels"),
        labels
    );
}

#[test]
fn object_marker_command_help_documents_outputs_and_threshold() {
    let output = run_cli(&["object-marker".into(), "--help".into()], false);
    let output_text = text(&output);
    assert!(
        output.status.success(),
        "help should render:\n{output_text}"
    );
    assert!(
        output_text.contains("--labels"),
        "help should require labels:\n{output_text}"
    );
    assert!(
        output_text.contains("--contours"),
        "help should show optional contours:\n{output_text}"
    );
    assert!(
        output_text.contains("--threshold"),
        "help should document threshold:\n{output_text}"
    );
    assert!(
        output_text.contains("0..=255"),
        "help should show the threshold range:\n{output_text}"
    );
}

#[test]
fn object_marker_command_preflights_media_and_destinations_before_gpu_setup() {
    let directory = TestDirectory::new();
    let input = black_still(&directory);
    let existing_labels = directory.path().join("existing.mflabel");
    fs::write(&existing_labels, b"preserve this").expect("existing destination should be written");

    let existing = run_cli(
        &[
            "object-marker".into(),
            "-i".into(),
            input.display().to_string(),
            "--labels".into(),
            existing_labels.display().to_string(),
        ],
        false,
    );
    let existing_text = text(&existing);
    assert!(
        !existing.status.success() && existing_text.contains("already exists"),
        "existing destinations should fail before the deliberately invalid GPU backend:\n{existing_text}"
    );
    assert_eq!(
        fs::read(&existing_labels).expect("existing destination should remain"),
        b"preserve this"
    );

    let shared = directory.path().join("shared-output");
    let aliased = run_cli(
        &[
            "object-marker".into(),
            "-i".into(),
            input.display().to_string(),
            "--labels".into(),
            shared.display().to_string(),
            "--contours".into(),
            shared.display().to_string(),
        ],
        false,
    );
    let aliased_text = text(&aliased);
    assert!(
        !aliased.status.success() && aliased_text.contains("distinct"),
        "labels and contours cannot share a destination and must fail before GPU setup:\n{aliased_text}"
    );
    assert!(!shared.exists(), "preflight must not create an artifact");

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let alias_parent = directory.path().join("alias-parent");
        symlink(directory.path(), &alias_parent).expect("directory alias should be created");
        let real_destination = directory.path().join("symlink-output");
        let aliased_destination = alias_parent.join("symlink-output");
        let aliased = run_cli(
            &[
                "object-marker".into(),
                "-i".into(),
                input.display().to_string(),
                "--labels".into(),
                real_destination.display().to_string(),
                "--contours".into(),
                aliased_destination.display().to_string(),
            ],
            false,
        );
        let aliased_text = text(&aliased);
        assert!(
            !aliased.status.success() && aliased_text.contains("distinct"),
            "symlinked parent aliases must be rejected before GPU setup:\n{aliased_text}"
        );
        assert!(!real_destination.exists());
    }

    let invalid_parent_labels = directory.path().join("missing-parent/labels.mflabel");
    let invalid_parent = run_cli(
        &[
            "object-marker".into(),
            "-i".into(),
            input.display().to_string(),
            "--labels".into(),
            invalid_parent_labels.display().to_string(),
        ],
        false,
    );
    let invalid_parent_text = text(&invalid_parent);
    assert!(
        !invalid_parent.status.success() && invalid_parent_text.contains("parent"),
        "invalid output parents should fail before GPU setup:\n{invalid_parent_text}"
    );
    assert!(!invalid_parent_labels.exists());

    let invalid_threshold_labels = directory.path().join("invalid-threshold.mflabel");
    let invalid_threshold = run_cli(
        &[
            "object-marker".into(),
            "-i".into(),
            input.display().to_string(),
            "--labels".into(),
            invalid_threshold_labels.display().to_string(),
            "--threshold".into(),
            "256".into(),
        ],
        false,
    );
    let invalid_threshold_text = text(&invalid_threshold);
    assert!(
        !invalid_threshold.status.success() && invalid_threshold_text.contains("invalid value"),
        "thresholds outside u8 must be rejected before GPU setup:\n{invalid_threshold_text}"
    );
    assert!(!invalid_threshold_labels.exists());

    let moving = directory.path().join("moving.mp4");
    fs::write(&moving, b"not opened as a supported still image")
        .expect("moving-media placeholder should be written");
    let moving_labels = directory.path().join("moving.mflabel");
    let moving_result = run_cli(
        &[
            "object-marker".into(),
            "-i".into(),
            moving.display().to_string(),
            "--labels".into(),
            moving_labels.display().to_string(),
        ],
        false,
    );
    let moving_text = text(&moving_result);
    assert!(
        !moving_result.status.success() && moving_text.contains("still image"),
        "moving media must be rejected before backend setup:\n{moving_text}"
    );
    assert!(
        !moving_labels.exists(),
        "unsupported input must not publish labels"
    );
}
