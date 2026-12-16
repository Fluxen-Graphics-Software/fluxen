#![cfg(feature = "media")]

use std::{path::PathBuf, process::Command};

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn explains_real_graph_descriptors_and_dependencies_without_a_gpu() {
    let dir =
        Fixture(std::env::temp_dir().join(format!("motionforge-explain-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();
    let input = dir.0.join("clip.png");
    let destination = dir.0.canonicalize().unwrap().join("must-not-write.png");
    image::RgbaImage::from_pixel(17, 13, image::Rgba([54, 121, 190, 255]))
        .save(&input)
        .unwrap();

    let inspect = |flag, destination: Option<&std::path::Path>| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mforge"));
        command
            .args([
                "-i",
                &format!("base=still:{}", input.display()),
                "-filter-complex",
                "[base]sobel[out];[base]blur=radius=2:sigma=0.7[unused]",
                "-map",
                "[out]",
                flag,
                "--explain-format",
                "json",
            ])
            .env("WGPU_BACKEND", "deliberately-invalid-for-no-gpu");
        if let Some(destination) = destination {
            command.arg("-o").arg(destination);
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "{flag}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        output.stdout
    };
    let explanation = inspect("--explain", Some(&destination));
    assert_eq!(explanation, inspect("--dry-run", Some(&destination)));
    let logical_only: serde_json::Value =
        serde_json::from_slice(&inspect("--dry-run", None)).unwrap();
    assert_eq!(logical_only["outputs"][0]["label"], "out");
    assert!(
        !destination.exists(),
        "graph explanation must not publish output"
    );
    let plan: serde_json::Value = serde_json::from_slice(&explanation).unwrap();
    assert_eq!(plan["schema_version"], 1);
    assert_eq!(plan["inputs"][0]["label"], "base");
    assert_eq!(plan["inputs"][0]["extent"], serde_json::json!([17, 13, 1]));
    assert_eq!(plan["inputs"][0]["format"], "Rgba8");
    assert_eq!(plan["outputs"][0]["label"], "out");
    assert_eq!(
        plan["outputs"][0]["destination"],
        serde_json::json!({ "path": destination, "kind": "image" })
    );
    let passes = plan["passes"].as_array().unwrap();
    assert!(
        passes
            .iter()
            .all(|pass| pass["shader"] != "motionforge.gaussian.horizontal"),
        "unused branch must be absent from the selected plan"
    );
    let sobel = passes
        .iter()
        .find(|pass| pass["shader"] == "motionforge.sobel.gradient")
        .unwrap();
    assert_eq!(sobel["workgroups"], serde_json::json!([2, 1, 1]));
    assert_eq!(sobel["reads"].as_array().unwrap().len(), 1);
    assert_eq!(sobel["writes"].as_array().unwrap().len(), 1);
    assert_ne!(sobel["reads"], sobel["writes"]);
    assert_eq!(plan["runtime"], "unavailable_before_execution");
}

#[test]
fn dry_run_reports_timestamp_blend_policies_and_video_destination_without_gpu() {
    let directory = Fixture::blend("timestamp");
    for (input, video, frames) in [
        ("base.png", "base.mkv", "3"),
        ("foreground.png", "foreground.mkv", "2"),
    ] {
        let encoded = Command::new("ffmpeg")
            .current_dir(&directory.0)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-loop",
                "1",
                "-framerate",
                "4",
                "-i",
                input,
                "-frames:v",
                frames,
                "-an",
                "-c:v",
                "ffv1",
                "-pix_fmt",
                "bgra",
                video,
            ])
            .output()
            .expect("FFmpeg should generate a finite CFR video fixture");
        assert!(
            encoded.status.success(),
            "encode {video}: {}",
            String::from_utf8_lossy(&encoded.stderr)
        );
    }
    let destination = directory
        .0
        .canonicalize()
        .unwrap()
        .join("must-not-write.mkv");
    for (arguments, expected_policy, expected_kind) in [
        (&["--input-policy", "foreground=hold"][..], "hold", "video"),
        (&[][..], "clear", "video"),
        (
            &["--input-policy", "foreground=hold", "--vfr"][..],
            "hold",
            "video_vfr",
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_mforge"))
            .current_dir(&directory.0)
            .env("WGPU_BACKEND", "deliberately-invalid-for-no-gpu")
            .args([
                "-i",
                "base=base.mkv",
                "-i",
                "foreground=foreground.mkv",
                "--filter-complex",
                "[base][foreground]blend=mode=normal:opacity=1[out]",
                "-map",
                "[out]",
                "--dry-run",
                "--explain-format",
                "json",
            ])
            .args(arguments)
            .arg("-o")
            .arg(&destination)
            .output()
            .expect("run timestamp Blend dry-run");
        assert!(
            output.status.success(),
            "{expected_kind} dry-run with {expected_policy} policy: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let plan: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(plan["synchronization"], "timestamp");
        assert_eq!(plan["inputs"][0]["label"], "base");
        assert_eq!(plan["inputs"][0]["temporal_policy"], "primary");
        assert_eq!(plan["inputs"][1]["label"], "foreground");
        assert_eq!(plan["inputs"][1]["temporal_policy"], expected_policy);
        assert_eq!(plan["outputs"][0]["label"], "out");
        assert_eq!(
            plan["outputs"][0]["destination"],
            serde_json::json!({ "path": destination, "kind": expected_kind })
        );
        assert!(!destination.exists());
        assert_eq!(std::fs::read_dir(&directory.0).unwrap().count(), 5);
    }
}

#[test]
fn dry_run_rejects_two_mapped_outputs_with_one_destination_without_touching_files() {
    let directory = Fixture::blend("output-count");
    let destination = directory.0.join("must-not-touch.png");
    let sentinel = b"pre-existing destination bytes";
    std::fs::write(&destination, sentinel).unwrap();

    let output = dry_run_two_still_maps(&directory)
        .arg("-o")
        .arg(&destination)
        .output()
        .expect("run dry-run with mismatched output count");
    assert_eq!(std::fs::read(&destination).unwrap(), sentinel);
    assert_eq!(std::fs::read_dir(&directory.0).unwrap().count(), 4);
    let diagnostic = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "expected refusal: {diagnostic}");
    assert!(
        diagnostic.contains("2 maps") && diagnostic.contains("1 output"),
        "{diagnostic}"
    );
    assert!(output.stdout.is_empty());
}

#[test]
fn dry_run_rejects_duplicate_output_paths_without_publishing() {
    let directory = Fixture::blend("duplicate-output");
    let destination = directory.0.join("must-not-write.png");
    let output = dry_run_two_still_maps(&directory)
        .arg("-o")
        .arg(&destination)
        .arg("-o")
        .arg(&destination)
        .output()
        .expect("run dry-run with duplicate destinations");

    assert!(!destination.exists());
    assert_eq!(std::fs::read_dir(&directory.0).unwrap().count(), 3);
    let diagnostic = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "expected refusal: {diagnostic}");
    assert!(
        diagnostic.contains("output")
            && (diagnostic.contains("overlap") || diagnostic.contains("duplicate")),
        "{diagnostic}"
    );
    assert!(output.stdout.is_empty());
}

#[test]
fn dry_run_validates_shared_sequence_placeholder_in_frame_name() {
    let directory = Fixture::blend("shared-sequence");
    let root = directory.0.canonicalize().unwrap();
    for ordinal in 1..=2 {
        std::fs::copy(
            root.join("base.png"),
            root.join(format!("clip-{ordinal:03}.png")),
        )
        .unwrap();
    }
    let shared = root.join("shared");
    std::fs::create_dir(&shared).unwrap();
    let unrelated = shared.join("keep.txt");
    let sentinel = b"unrelated existing file";
    std::fs::write(&unrelated, sentinel).unwrap();
    let inspect = |destination: &std::path::Path| {
        Command::new(env!("CARGO_BIN_EXE_mforge"))
            .current_dir(&root)
            .env("WGPU_BACKEND", "deliberately-invalid-for-no-gpu")
            .args([
                "-i",
                "base=clip-%03d.png",
                "-r",
                "4/1",
                "-vf",
                "sobel",
                "--dry-run",
                "--explain-format",
                "json",
                "-o",
            ])
            .arg(destination)
            .output()
            .expect("inspect a moving graph's numbered output")
    };

    let valid = shared.join("frame-%03d.png");
    let output = inspect(&valid);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let plan: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        plan["outputs"][0]["destination"],
        serde_json::json!({ "path": valid, "kind": "sequence" })
    );

    let invalid = root.join("bad-%03d/frame.png");
    let output = inspect(&invalid);
    assert_eq!(std::fs::read(unrelated).unwrap(), sentinel);
    assert_eq!(std::fs::read_dir(&shared).unwrap().count(), 1);
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 6);
    let diagnostic = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "a parent-directory placeholder was accepted"
    );
    assert!(
        diagnostic.contains("placeholder") && diagnostic.contains("file name"),
        "{diagnostic}"
    );
    assert!(output.stdout.is_empty());
}

fn dry_run_two_still_maps(directory: &Fixture) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mforge"));
    command
        .current_dir(&directory.0)
        .env("WGPU_BACKEND", "deliberately-invalid-for-no-gpu")
        .args([
            "-i",
            "base=still:base.png",
            "--filter-complex",
            "[base]sobel[edges];[base]exposure=stops=1[exposed]",
            "-map",
            "[edges]",
            "-map",
            "[exposed]",
            "--dry-run",
            "--explain-format",
            "json",
        ]);
    command
}

#[test]
fn explain_rejects_missing_media_without_initializing_backend() {
    let output = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .args([
            "-i",
            "base=still:deliberately-missing-explain.png",
            "-vf",
            "sobel",
            "--explain",
        ])
        .env("WGPU_BACKEND", "deliberately-invalid-for-no-gpu")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(
        error.contains("deliberately-missing-explain.png"),
        "{error}"
    );
}

impl Fixture {
    fn blend(variant: &str) -> Self {
        let dir = Self(std::env::temp_dir().join(format!(
            "motionforge-explain-blend-{variant}-{}",
            std::process::id()
        )));
        std::fs::create_dir(&dir.0).expect("create isolated Blend explain fixture");
        for (name, extent, value) in [
            ("base.png", (17, 13), 0),
            ("foreground.png", (17, 13), 255),
            ("matte.png", (2, 1), 73),
        ] {
            image::RgbaImage::from_pixel(extent.0, extent.1, image::Rgba([value, 115, 237, 255]))
                .save(dir.0.join(name))
                .expect("write Blend explain fixture input");
        }
        dir
    }

    fn explain_blend(&self, bindings: &[&str], expression: &str) -> serde_json::Value {
        let output = Command::new(env!("CARGO_BIN_EXE_mforge"))
            .current_dir(&self.0)
            .args([
                "-i",
                "base=still:base.png",
                "-i",
                "foreground=still:foreground.png",
            ])
            .args(bindings)
            .args([
                "--filter-complex",
                expression,
                "-map",
                "[out]",
                "--explain",
                "--explain-format",
                "json",
                "-o",
                "must-not-write.png",
            ])
            .env("WGPU_BACKEND", "deliberately-invalid-for-no-gpu")
            .output()
            .expect("start CPU-only Blend graph explanation");
        assert!(
            output.status.success(),
            "explain Blend: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            !self.0.join("must-not-write.png").exists(),
            "graph explanation must not publish an image"
        );
        serde_json::from_slice(&output.stdout).expect("Blend Explain JSON")
    }
}

#[test]
fn explain_reports_resolved_gray_matte_on_selected_dependency_and_prunes_other_branch() {
    let directory = Fixture::blend("gray");
    let plan = directory.explain_blend(
        &["-i", "matte=still:matte.png"],
        "[base][foreground][matte]blend=mode=normal:mask-channel=gray:mask-fit=contain:mask-x=1:mask-y=-2[mixed];\
         [mixed]sobel[out];\
         [base][foreground][matte]blend=mode=normal:mask-channel=alpha:mask-fit=stretch[unused]",
    );
    let mattes = plan["blend_mattes"]
        .as_array()
        .expect("report resolved matte geometry");
    assert_eq!(mattes.len(), 1, "exclude the unmapped Blend: {plan}");
    let matte = &mattes[0];
    assert_eq!(matte["output"], "mixed");
    assert_eq!(matte["input"], "matte");
    assert_eq!(matte["source_extent"], serde_json::json!([2, 1, 1]));
    assert_eq!(matte["output_extent"], serde_json::json!([17, 13, 1]));
    assert_eq!(matte["fit"], "contain");
    assert_eq!(matte["scale"], serde_json::json!([8.5, 8.5]));
    assert_eq!(matte["origin"], serde_json::json!([1.0, 0.25]));
    assert_eq!(matte["sampling"], "bilinear");
    assert_eq!(matte["channel"], "gray");
    assert_eq!(matte["outside"], "zero");
    assert!(matte.get("label").is_none());
    assert_eq!(
        plan["passes"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|pass| pass["shader"] == "motionforge.blend")
            .count(),
        1,
        "the explained geometry should agree with the pruned graph"
    );
}

#[test]
fn explain_reports_typed_categorical_source_geometry_without_initializing_a_gpu() {
    let directory = Fixture::blend("categorical");
    write_categorical_label_fixture(&directory);
    let plan = directory.explain_blend(
        &["-i", "matte=labels:labels.mflabel"],
        "[base][foreground][matte]blend=mode=normal:mask-channel=labels:mask-label=4294967295:mask-fit=contain:mask-x=1:mask-y=-2[out]",
    );
    let mattes = plan["blend_mattes"]
        .as_array()
        .expect("report resolved categorical matte geometry");
    assert_eq!(mattes.len(), 1);
    let matte = &mattes[0];
    assert_eq!(matte["output"], "out");
    assert_eq!(matte["input"], "matte");
    assert_eq!(matte["source_extent"], serde_json::json!([2, 1, 1]));
    assert_eq!(matte["output_extent"], serde_json::json!([17, 13, 1]));
    assert_eq!(matte["fit"], "contain");
    assert_eq!(matte["scale"], serde_json::json!([8.5, 8.5]));
    assert_eq!(matte["origin"], serde_json::json!([1.0, 0.25]));
    assert_eq!(matte["sampling"], "nearest");
    assert_eq!(matte["channel"], "labels");
    assert_eq!(matte["outside"], "zero");
    assert_eq!(matte["label"], serde_json::json!(u32::MAX));
    assert!(
        plan["passes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|pass| pass["shader"] == "mforge.matte.label-selection"),
        "Explain must inspect the real categorical selection pass"
    );
}

fn write_categorical_label_fixture(directory: &Fixture) {
    let mut label_file = b"MFLABEL\0".to_vec();
    label_file.extend(
        [1, 2, 1, 0, u32::MAX - 1, u32::MAX]
            .into_iter()
            .flat_map(u32::to_le_bytes),
    );
    std::fs::write(directory.0.join("labels.mflabel"), label_file)
        .expect("write a typed v1 label fixture");
}

#[test]
fn dry_run_rejects_temporal_policy_for_categorical_label_input() {
    let directory = Fixture::blend("categorical-policy");
    write_categorical_label_fixture(&directory);
    let destination = directory.0.join("must-not-write.png");
    let output = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .current_dir(&directory.0)
        .env("WGPU_BACKEND", "deliberately-invalid-for-no-gpu")
        .args([
            "-i",
            "base=still:base.png",
            "-i",
            "foreground=still:foreground.png",
            "-i",
            "matte=labels:labels.mflabel",
            "--input-policy",
            "matte=hold",
            "--filter-complex",
            "[base][foreground][matte]blend=mode=normal:mask-channel=labels:mask-label=4294967295[out]",
            "-map",
            "[out]",
            "--dry-run",
            "--explain-format",
            "json",
            "-o",
        ])
        .arg(&destination)
        .output()
        .expect("dry-run categorical temporal policy validation");

    assert!(!destination.exists());
    assert_eq!(std::fs::read_dir(&directory.0).unwrap().count(), 4);
    let diagnostic = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "categorical labels accepted a temporal policy"
    );
    assert!(
        diagnostic.contains("matte")
            && (diagnostic.contains("requires a moving video source")
                || diagnostic.contains("categorical")),
        "{diagnostic}"
    );
    assert!(output.stdout.is_empty());
}
