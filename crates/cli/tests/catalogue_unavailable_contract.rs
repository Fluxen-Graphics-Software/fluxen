#![cfg(feature = "media")]

use std::process::{Command, Output};

use serde_json::Value;

fn run(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mforge"))
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .args(arguments)
        .output()
        .unwrap()
}

#[test]
fn all_catalogue_separates_executable_filters_from_typed_unavailable_workflows() {
    let output = run(&["filters", "--all", "--format", "json"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let records: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
    let lookup = |name: &str| {
        records
            .iter()
            .find(|record| record["name"] == name)
            .unwrap()
    };
    assert_eq!(lookup("levels")["availability"], "executable");
    assert!(lookup("levels")["example"].is_string());
    for (name, reason) in [
        ("temporal-denoise", "history_required"),
        ("watershed", "typed_input_required"),
        ("onnx", "runtime_required"),
    ] {
        let record = lookup(name);
        assert_eq!(record["availability"], "unavailable");
        assert_eq!(record["reason"], reason);
        assert!(
            record["detail"]
                .as_str()
                .is_some_and(|text| !text.is_empty())
        );
        assert!(record.get("example").is_none());
        let detail = run(&["filters", name, "--format", "json"]);
        assert!(
            detail.status.success(),
            "{}",
            String::from_utf8_lossy(&detail.stderr)
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&detail.stdout).unwrap(),
            serde_json::json!([record])
        );
    }
}

#[test]
fn known_unavailable_filter_rejects_before_media_and_is_distinct_from_a_typo() {
    for (filter, expected) in [
        ("temporal-denoise", "filtergraph unavailable filter"),
        ("temporal-denios", "filtergraph unknown filter"),
    ] {
        let graph = format!("[plate]{filter}[out]");
        let output = run(&[
            "-i",
            "plate=still:unused.png",
            "--filter-complex",
            &graph,
            "-map",
            "[out]",
            "--print-graph",
        ]);
        assert!(!output.status.success());
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(message.contains(expected), "{message}");
        if filter == "temporal-denoise" {
            assert!(message.contains("history_required"), "{message}");
            assert!(message.contains("line 1, column 8"), "{message}");
        }
    }
}

#[test]
fn standalone_availability_matches_build_without_probing_gpu_or_runtime() {
    for (name, subcommand, compiled, runtime) in [
        ("onnx", "run", cfg!(feature = "onnx"), Some("onnxruntime")),
        ("scientific", "regions", cfg!(feature = "scientific"), None),
    ] {
        let output = run(&["filters", name, "--format", "json"]);
        assert!(output.status.success(), "catalogue query for {name}");
        let records: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
        let record = &records[0];
        assert_eq!(record["availability"], "unavailable", "packed {name}");
        assert_eq!(
            record["standalone"]["command"],
            format!("{name} {subcommand}")
        );
        assert_eq!(record["standalone"]["feature"], name);
        assert_eq!(record["standalone"]["compiled"], compiled);
        assert_eq!(record["standalone"]["runtime"], serde_json::json!(runtime));
        assert_eq!(
            run(&[name, subcommand, "--help"]).status.success(),
            compiled
        );
    }

    for name in ["brightness-contrast", "hue-rotate", "lift-gamma-gain"] {
        let output = run(&["filters", name, "--format", "json"]);
        assert!(output.status.success(), "catalogue query for {name}");
        let records: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(records[0]["reason"], "cli_binding_required");
        assert!(records[0].get("standalone").is_none());
    }
}
