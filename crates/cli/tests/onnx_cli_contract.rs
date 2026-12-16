#![cfg(all(feature = "media", feature = "onnx"))]

use motionforge::inference::{
    InferenceError, OnnxModel, ProviderKind, ProviderPolicy, RuntimeConfig,
};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

const MODEL: &str = "add-relu.onnx";
const INPUT: &str = "input:1,1,1,4=values.f32le";
const RESULT: &str = "result.json";
const RAW_INPUT: [f32; 4] = [-2.0, 2.0, 3.0, -4.0];

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let directory =
            std::env::temp_dir().join(format!("mforge-onnx-{}-{nonce}-{id}", std::process::id(),));
        fs::create_dir(&directory).expect("create isolated ONNX test directory");
        let fixture = Self(directory);
        fs::write(fixture.0.join(MODEL), add_relu_model()).expect("write deterministic ONNX model");
        fixture.set_input(RAW_INPUT);
        fixture
    }

    fn set_bytes(&self, bytes: impl AsRef<[u8]>) {
        fs::write(self.0.join("values.f32le"), bytes).expect("write raw input tensor");
    }

    fn set_input(&self, values: [f32; 4]) {
        self.set_bytes(
            values
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        );
    }

    fn command(&self, options: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mforge"));
        command
            .current_dir(&self.0)
            .env("MOTIONFORGE_ONNX_PROVIDER", "cpu")
            .args(["onnx", "run", "--model", MODEL, "-o", RESULT])
            .args(options);
        command
    }

    fn run(&self, options: &[&str]) -> Output {
        self.command(options).output().expect("start ONNX CLI")
    }

    fn run_without_runtime(&self, options: &[&str]) -> Output {
        self.command(options)
            .env(
                "MOTIONFORGE_ONNX_RUNTIME",
                self.0.join("absent-runtime.dylib"),
            )
            .env("MOTIONFORGE_REQUIRE_ONNX", "1")
            .output()
            .expect("start ONNX CLI with an unavailable runtime")
    }

    fn assert_files(&self, expected: &[&str]) {
        let mut files = fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();
        files.sort_unstable();
        assert_eq!(files, expected, "unexpected output or staging file");
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn diagnostics(output: &Output) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn assert_rejected(output: &Output, case: &str) {
    let message = diagnostics(output);
    assert!(!output.status.success(), "accepted {case}: {message}");
    assert!(
        !message.contains("unrecognized subcommand"),
        "{case} did not reach the ONNX subcommand: {message}"
    );
}

fn assert_preflight_rejected(fixture: &Fixture, options: &[&str], case: &str) {
    let output = fixture.run_without_runtime(options);
    assert_rejected(&output, case);
    let message = diagnostics(&output);
    assert!(
        !message.contains("absent-runtime.dylib")
            && !message.contains("ONNX Runtime is unavailable"),
        "{case} must fail before loading the runtime: {message}"
    );
    fixture.assert_files(&[MODEL, "values.f32le"]);
}

fn has_cpu_runtime(fixture: &Fixture) -> bool {
    let mut config = RuntimeConfig::from_env().expect("valid ONNX Runtime test environment");
    config.provider_policy = ProviderPolicy::required(ProviderKind::Cpu);
    let required = config.require_runtime;
    match OnnxModel::load(fixture.0.join(MODEL), config) {
        Ok(_) => true,
        Err(error @ InferenceError::RuntimeUnavailable { .. }) if !required => {
            eprintln!("SKIP: native ONNX CLI fixture requires ONNX Runtime: {error}");
            false
        }
        Err(error) => panic!("ONNX CPU runtime preflight for the CLI fixture failed: {error}"),
    }
}

#[test]
fn onnx_cli_executes_named_outputs_in_selection_order_and_preserves_existing_result() {
    let fixture = Fixture::new();
    if !has_cpu_runtime(&fixture) {
        return;
    }
    let valid = [
        "--input",
        INPUT,
        "--select",
        "sum:1,1,1,4",
        "--select",
        "output:1,1,1,4",
    ];
    let output = fixture.run(&valid);
    assert!(
        output.status.success(),
        "ONNX CPU inference: {}",
        diagnostics(&output)
    );
    let result_path = fixture.0.join(RESULT);
    let bytes = fs::read(&result_path).expect("read published result");
    let artifact: Value = serde_json::from_slice(&bytes).expect("parse result JSON");
    assert_eq!(
        artifact["outputs"],
        json!([
            {"name": "sum", "shape": [1, 1, 1, 4], "values": [-1.0, 3.0, 4.0, -3.0]},
            {"name": "output", "shape": [1, 1, 1, 4], "values": [0.0, 3.0, 4.0, 0.0]}
        ]),
        "one scalar bias precedes ReLU, and select order differs from model output order"
    );
    fixture.assert_files(&[MODEL, RESULT, "values.f32le"]);
    fixture.set_input([8.0; 4]);
    assert_rejected(
        &fixture.run(&valid),
        "a second valid run against an occupied destination",
    );
    assert_eq!(fs::read(&result_path).unwrap(), bytes);
    fixture.assert_files(&[MODEL, RESULT, "values.f32le"]);

    fs::remove_file(result_path).unwrap();
    for (case, options) in [
        (
            "absent model input port",
            &[
                "--input",
                "missing:1,1,1,4=values.f32le",
                "--select",
                "sum:1,1,1,4",
            ][..],
        ),
        (
            "absent model output port",
            &["--input", INPUT, "--select", "missing:1,1,1,4"][..],
        ),
        (
            "input shape with wrong axis order",
            &[
                "--input",
                "input:1,1,4,1=values.f32le",
                "--select",
                "sum:1,1,1,4",
            ][..],
        ),
        (
            "output shape with wrong axis order",
            &["--input", INPUT, "--select", "output:1,1,4,1"][..],
        ),
    ] {
        assert_rejected(&fixture.run(options), case);
        fixture.assert_files(&[MODEL, "values.f32le"]);
    }
}

#[test]
fn onnx_cli_rejects_invalid_tensor_arguments_without_publishing() {
    let fixture = Fixture::new();
    for (case, options) in [
        ("missing input binding", &["--select", "output:1,1,1,4"][..]),
        ("missing output selection", &["--input", INPUT][..]),
        (
            "second input binding",
            &[
                "--input",
                INPUT,
                "--input",
                "other:1,1,1,4=values.f32le",
                "--select",
                "output:1,1,1,4",
            ][..],
        ),
        (
            "duplicate output selection",
            &[
                "--input",
                INPUT,
                "--select",
                "output:1,1,1,4",
                "--select",
                "output:1,1,1,4",
            ][..],
        ),
        (
            "invalid tensor rank",
            &[
                "--input",
                "input:1,1,4=values.f32le",
                "--select",
                "output:1,1,1,4",
            ][..],
        ),
        (
            "zero output extent",
            &["--input", INPUT, "--select", "output:1,0,1,4"][..],
        ),
        (
            "overflowing tensor shape",
            &[
                "--input",
                INPUT,
                "--select",
                "output:4294967295,4294967295,2,4",
            ][..],
        ),
    ] {
        assert_preflight_rejected(&fixture, options, case);
    }
    let options = ["--input", INPUT, "--select", "output:1,1,1,4"];
    for (case, bytes) in [
        ("short payload", vec![0; 15]),
        ("long payload", vec![0; 17]),
    ] {
        fixture.set_bytes(bytes);
        assert_preflight_rejected(&fixture, &options, case);
    }
    fixture.set_input([1.0, f32::NAN, 3.0, 4.0]);
    assert_preflight_rejected(&fixture, &options, "nonfinite f32 input");

    fixture.set_input(RAW_INPUT);
    let unavailable = fixture.run_without_runtime(&options);
    assert_rejected(&unavailable, "an explicitly unavailable runtime");
    assert!(
        diagnostics(&unavailable).contains("ONNX Runtime is unavailable"),
        "valid tensor arguments should reach runtime discovery: {}",
        diagnostics(&unavailable)
    );
    fixture.assert_files(&[MODEL, "values.f32le"]);
}

fn varint(mut value: u64, output: &mut Vec<u8>) {
    while value >= 0x80 {
        output.push((value as u8) | 0x80);
        value >>= 7;
    }
    output.push(value as u8);
}

fn field_varint(field: u32, value: u64, output: &mut Vec<u8>) {
    varint(u64::from(field) << 3, output);
    varint(value, output);
}

fn field_bytes(field: u32, value: &[u8], output: &mut Vec<u8>) {
    varint((u64::from(field) << 3) | 2, output);
    varint(value.len() as u64, output);
    output.extend_from_slice(value);
}

fn value_info(name: &str) -> Vec<u8> {
    let mut shape = Vec::new();
    for dimension in [1, 1, 1, 4] {
        field_bytes(1, &[0x08, dimension], &mut shape);
    }
    let mut tensor_type = vec![0x08, 0x01];
    field_bytes(2, &shape, &mut tensor_type);
    let mut value_type = Vec::new();
    field_bytes(1, &tensor_type, &mut value_type);
    let mut info = Vec::new();
    field_bytes(1, name.as_bytes(), &mut info);
    field_bytes(2, &value_type, &mut info);
    info
}

fn node(inputs: &[&str], output: &str, name: &str, op: &str) -> Vec<u8> {
    let mut node = Vec::new();
    for input in inputs {
        field_bytes(1, input.as_bytes(), &mut node);
    }
    field_bytes(2, output.as_bytes(), &mut node);
    field_bytes(3, name.as_bytes(), &mut node);
    field_bytes(4, op.as_bytes(), &mut node);
    node
}

fn add_relu_model() -> Vec<u8> {
    let mut bias = Vec::new();
    field_varint(1, 1, &mut bias);
    field_varint(2, 1, &mut bias);
    field_bytes(8, b"bias", &mut bias);
    field_bytes(4, &1.0_f32.to_le_bytes(), &mut bias);

    let mut graph = Vec::new();
    field_bytes(
        1,
        &node(&["input", "bias"], "sum", "add", "Add"),
        &mut graph,
    );
    field_bytes(1, &node(&["sum"], "output", "relu", "Relu"), &mut graph);
    field_bytes(2, b"add_relu_rgba32f", &mut graph);
    field_bytes(5, &bias, &mut graph);
    field_bytes(11, &value_info("input"), &mut graph);
    field_bytes(12, &value_info("output"), &mut graph);
    field_bytes(12, &value_info("sum"), &mut graph);

    let mut opset = Vec::new();
    field_varint(2, 13, &mut opset);
    let mut model = Vec::new();
    field_varint(1, 8, &mut model);
    field_bytes(7, &graph, &mut model);
    field_bytes(8, &opset, &mut model);
    model
}
