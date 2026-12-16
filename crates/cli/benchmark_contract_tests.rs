use std::{
    cell::Cell,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use super::benchmark::{
    BenchmarkConfig, BenchmarkRecord, BenchmarkSample, BenchmarkSeriesError, BenchmarkStopReason,
    CompatibilityStatus, SampleRole, SampleStatus, WorkloadIdentity, compare_records, read_json,
    retain_latest, run_series, write_csv, write_json,
};
use serde_json::Value;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "motionforge-benchmark-contract-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("temporary benchmark directory should be created");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn config(warmups: u8, measured_samples: u8) -> BenchmarkConfig {
    BenchmarkConfig::new(warmups, measured_samples).expect("valid bounded config")
}

fn workload() -> WorkloadIdentity {
    WorkloadIdentity::test_fixture()
}

fn sample(role: SampleRole, duration_ns: u64) -> BenchmarkSample {
    BenchmarkSample::new(role, Some(duration_ns), SampleStatus::Succeeded)
}

fn record(durations: &[u64]) -> BenchmarkRecord {
    let samples = durations
        .iter()
        .enumerate()
        .map(|(index, duration)| {
            sample(
                SampleRole::Measured {
                    index: u8::try_from(index).expect("test sample index fits"),
                },
                *duration,
            )
        })
        .collect();
    BenchmarkRecord::new(config(1, durations.len() as u8), workload(), samples)
        .expect("test record should be valid")
}

#[test]
fn benchmark_config_enforces_warmup_and_sample_limits() {
    assert!(BenchmarkConfig::new(0, 1).is_ok());
    assert!(BenchmarkConfig::new(20, 100).is_ok());
    assert!(BenchmarkConfig::new(21, 1).is_err());
    assert!(BenchmarkConfig::new(0, 0).is_err());
    assert!(BenchmarkConfig::new(0, 101).is_err());
}

#[test]
fn statistics_preserve_samples_and_use_declared_integer_estimators() {
    let summary = record(&[40, 10, 30, 20]).statistics();

    assert_eq!(summary.sample_count, 4);
    assert_eq!(summary.samples_ns, [40, 10, 30, 20]);
    assert_eq!(summary.median_ns, 25);
    assert_eq!(summary.p95_ns, 40);
    assert_eq!(summary.min_ns, 10);
    assert_eq!(summary.max_ns, 40);
    assert_eq!(summary.spread_ns, 30);
}

#[test]
fn nearest_rank_p95_uses_ceil_of_ninety_five_percent() {
    let nineteen = (1..=19).collect::<Vec<_>>();
    assert_eq!(record(&nineteen).statistics().p95_ns, 19);

    let twenty = (1..=20).collect::<Vec<_>>();
    assert_eq!(record(&twenty).statistics().p95_ns, 19);
}

#[test]
fn statistics_handle_single_sample_and_reject_empty_measured_samples() {
    let summary = record(&[7]).statistics();
    assert_eq!(summary.median_ns, 7);
    assert_eq!(summary.p95_ns, 7);
    assert_eq!(summary.spread_ns, 0);
    assert!(BenchmarkRecord::new(config(0, 1), workload(), Vec::new()).is_err());
}

#[test]
fn failed_or_cancelled_samples_make_the_series_partial() {
    let samples = vec![
        sample(SampleRole::Measured { index: 0 }, 1_000),
        BenchmarkSample::new(
            SampleRole::Measured { index: 1 },
            None,
            SampleStatus::Cancelled,
        ),
    ];
    let record = BenchmarkRecord::new(config(0, 2), workload(), samples)
        .expect("partial benchmark record should retain completed samples");

    assert!(record.is_partial());
    assert_eq!(record.statistics().sample_count, 1);
}

#[test]
fn compatibility_reports_each_material_field_mismatch() {
    let left = record(&[10, 20]);
    let mut right = left.clone();
    right.workload.graph_fingerprint = "different-graph-fingerprint".into();
    right.workload.output_fingerprint = "different-output-fingerprint".into();

    let result = compare_records(&left, &right);

    assert_eq!(result.status, CompatibilityStatus::Incompatible);
    assert!(
        result
            .reasons
            .iter()
            .any(|reason| reason.field == "graph_fingerprint")
    );
    assert!(
        result
            .reasons
            .iter()
            .any(|reason| reason.field == "output_fingerprint")
    );
}

#[test]
fn unknown_input_or_backend_identity_never_claims_verified_compatibility() {
    let left = record(&[10, 20]);
    let mut right = left.clone();
    right.workload.identity_confidence = None;
    right.workload.backend = None;
    right.workload.device = None;

    let result = compare_records(&left, &right);

    assert_eq!(result.status, CompatibilityStatus::Unknown);
    assert!(!result.reasons.is_empty());
}

#[test]
fn json_export_is_versioned_sanitized_and_keeps_every_sample() {
    let mut record = record(&[30, 10, 20]);
    record.workload.graph_fingerprint = "opaque-graph-fingerprint".into();
    record.workload.input_metadata_fingerprint = "opaque-input-metadata".into();
    let directory = TempDir::new();
    let destination = directory.path().join("benchmark.json");

    write_json(&destination, &record).expect("JSON export should succeed");

    let bytes = fs::read(&destination).expect("export should exist");
    let json: Value = serde_json::from_slice(&bytes).expect("export should be valid JSON");
    let serialized = String::from_utf8(bytes).expect("JSON should be UTF-8");
    assert_eq!(json["schema_version"], 1);
    assert_eq!(json["samples"].as_array().unwrap().len(), 3);
    assert!(serialized.contains("opaque-graph-fingerprint"));
    assert!(serialized.contains("opaque-input-metadata"));
    for private_value in [
        "/Users/private-user/secret/frame.png",
        "confidential-node-label",
        "backend device serial 42",
    ] {
        assert!(!serialized.contains(private_value));
    }
}

#[test]
fn csv_export_has_stable_header_and_one_row_per_sample() {
    let record = record(&[100, 200]);
    let directory = TempDir::new();
    let destination = directory.path().join("benchmark.csv");

    write_csv(&destination, &record).expect("CSV export should succeed");

    let csv = fs::read_to_string(&destination).expect("CSV export should exist");
    let mut lines = csv.lines();
    let header = lines.next().expect("CSV header should exist");
    assert!(header.contains("record_id"));
    assert!(header.contains("sample_role"));
    assert!(header.contains("duration_ns"));
    let rows = lines.collect::<Vec<_>>();
    assert_eq!(rows.len(), 2);
    assert!(rows[0].contains(",100,"));
    assert!(rows[1].contains(",200,"));
}

#[test]
fn exporters_refuse_overwrite_and_leave_existing_bytes_untouched() {
    let directory = TempDir::new();
    for (name, export) in [
        (
            "existing.json",
            write_json as fn(&Path, &BenchmarkRecord) -> std::io::Result<()>,
        ),
        (
            "existing.csv",
            write_csv as fn(&Path, &BenchmarkRecord) -> std::io::Result<()>,
        ),
    ] {
        let destination = directory.path().join(name);
        fs::write(&destination, b"prior export").unwrap();
        assert!(export(&destination, &record(&[1])).is_err());
        assert_eq!(fs::read(&destination).unwrap(), b"prior export");
    }
}

#[test]
fn history_retention_keeps_the_newest_records_in_order() {
    let mut history = vec![record(&[1]), record(&[2]), record(&[3]), record(&[4])];

    retain_latest(&mut history, 2);

    assert_eq!(history.len(), 2);
    assert_eq!(history[0].statistics().samples_ns, [3]);
    assert_eq!(history[1].statistics().samples_ns, [4]);
}

#[test]
fn benchmark_series_runs_first_run_warmups_then_measured_samples_in_order() {
    let config = config(2, 3);
    let mut observed_roles = Vec::new();
    let result = run_series(
        config,
        workload(),
        true,
        |role| {
            observed_roles.push(role);
            Ok(match role {
                SampleRole::FirstRun => 900,
                SampleRole::Warmup { .. } => 800,
                SampleRole::Measured { index } => u64::from(index + 1) * 100,
            })
        },
        || true,
    )
    .expect("valid benchmark config should run");

    assert_eq!(
        observed_roles,
        [
            SampleRole::FirstRun,
            SampleRole::Warmup { index: 0 },
            SampleRole::Warmup { index: 1 },
            SampleRole::Measured { index: 0 },
            SampleRole::Measured { index: 1 },
            SampleRole::Measured { index: 2 },
        ]
    );
    assert_eq!(result.record.samples.len(), 6);
    assert_eq!(result.record.statistics().samples_ns, [100, 200, 300]);
}

#[test]
fn failed_or_cancelled_iteration_stops_and_preserves_partial_samples() {
    for (stop_status, expected_role) in [
        (SampleStatus::Failed, SampleRole::Measured { index: 0 }),
        (SampleStatus::Cancelled, SampleRole::Warmup { index: 0 }),
    ] {
        let mut observed_roles = Vec::new();
        let result = run_series(
            config(2, 3),
            workload(),
            false,
            |role| {
                observed_roles.push(role);
                if role == expected_role {
                    Err(stop_status)
                } else {
                    Ok(500)
                }
            },
            || true,
        )
        .expect("valid benchmark config should run");

        assert_eq!(observed_roles.last(), Some(&expected_role));
        assert_eq!(result.record.samples.last().unwrap().status, stop_status);
        assert!(result.record.is_partial());
        assert!(result.record.stop_reason.is_some());
        assert_eq!(result.record.samples.len(), observed_roles.len());
    }
}

#[test]
fn workload_identity_change_stops_before_the_next_sample_without_fake_measurement() {
    let invocation_count = Cell::new(0);
    let result = run_series(
        config(1, 3),
        workload(),
        false,
        |_| {
            invocation_count.set(invocation_count.get() + 1);
            Ok(600)
        },
        || invocation_count.get() == 0,
    )
    .expect("valid benchmark config should run");

    assert_eq!(invocation_count.get(), 1);
    assert_eq!(result.record.samples.len(), 1);
    assert!(result.record.is_partial());
    assert!(result.record.stop_reason.is_some());
}

#[test]
fn json_history_preserves_typed_stop_reason_and_partial_status() {
    let directory = TempDir::new();
    let workload_checks = Cell::new(0);
    let cases = [
        (
            "cancelled",
            BenchmarkStopReason::Cancelled,
            run_series(
                config(0, 2),
                workload(),
                false,
                |_| Err(SampleStatus::Cancelled),
                || true,
            )
            .expect("valid benchmark config should run"),
        ),
        (
            "failed",
            BenchmarkStopReason::SampleFailed,
            run_series(
                config(0, 2),
                workload(),
                false,
                |_| Err(SampleStatus::Failed),
                || true,
            )
            .expect("valid benchmark config should run"),
        ),
        (
            "workload-changed",
            BenchmarkStopReason::WorkloadChanged,
            run_series(
                config(0, 2),
                workload(),
                false,
                |_| Ok(700),
                || {
                    let previous = workload_checks.get();
                    workload_checks.set(previous + 1);
                    previous == 0
                },
            )
            .expect("valid benchmark config should run"),
        ),
    ];

    for (name, expected_reason, result) in cases {
        assert_eq!(result.record.stop_reason, Some(expected_reason));
        assert!(result.record.is_partial());
        if expected_reason == BenchmarkStopReason::WorkloadChanged {
            assert_eq!(result.record.samples.len(), 1);
            assert_eq!(result.record.samples[0].duration_ns, Some(700));
        } else {
            assert_eq!(result.record.samples.len(), 1);
            assert_eq!(result.record.samples[0].duration_ns, None);
        }

        let path = directory.path().join(format!("{name}.json"));
        write_json(&path, &result.record).expect("partial series should persist");
        let loaded = read_json(&path).expect("partial series should reload");
        assert_eq!(loaded.stop_reason, Some(expected_reason));
        assert!(loaded.is_partial());
    }
}

#[test]
fn comparison_rejects_different_first_run_protocols() {
    let without_first_run = BenchmarkRecord::new(
        config(0, 1),
        workload(),
        vec![sample(SampleRole::Measured { index: 0 }, 100)],
    )
    .unwrap();
    let mut with_first_run = without_first_run.clone();
    with_first_run.samples.insert(
        0,
        BenchmarkSample::new(SampleRole::FirstRun, Some(900), SampleStatus::Succeeded),
    );

    let comparison = compare_records(&without_first_run, &with_first_run);

    assert_eq!(comparison.status, CompatibilityStatus::Incompatible);
    assert!(comparison.reasons.iter().any(|reason| {
        reason.field.contains("first_run") || reason.field.contains("sample_protocol")
    }));
}

#[test]
fn read_json_rejects_path_like_record_id_before_reexport() {
    let directory = TempDir::new();
    let path = directory.path().join("malicious-record.json");
    let mut value = serde_json::to_value(record(&[100])).unwrap();
    value["record_id"] = Value::String("../../Users/private/secret/benchmark.json".into());
    fs::write(&path, serde_json::to_vec_pretty(&value).unwrap()).unwrap();

    assert!(read_json(&path).is_err());
}

#[test]
fn read_json_rejects_out_of_order_sample_roles() {
    let directory = TempDir::new();
    let out_of_order_path = directory.path().join("out-of-order.json");
    let ordered_samples = vec![
        BenchmarkSample::new(SampleRole::FirstRun, Some(900), SampleStatus::Succeeded),
        BenchmarkSample::new(
            SampleRole::Warmup { index: 0 },
            Some(800),
            SampleStatus::Succeeded,
        ),
        BenchmarkSample::new(
            SampleRole::Measured { index: 0 },
            Some(100),
            SampleStatus::Succeeded,
        ),
    ];
    let ordered = BenchmarkRecord::new(config(1, 1), workload(), ordered_samples).unwrap();
    let mut malformed = serde_json::to_value(ordered).unwrap();
    malformed["samples"].as_array_mut().unwrap().swap(1, 2);
    fs::write(
        &out_of_order_path,
        serde_json::to_vec_pretty(&malformed).unwrap(),
    )
    .unwrap();
    assert!(read_json(&out_of_order_path).is_err());
}

#[test]
fn read_json_rejects_stop_reason_that_conflicts_with_sample_status() {
    let directory = TempDir::new();
    let mismatch_path = directory.path().join("stop-reason-mismatch.json");
    let complete = BenchmarkRecord::new(
        config(0, 1),
        workload(),
        vec![sample(SampleRole::Measured { index: 0 }, 100)],
    )
    .unwrap();
    let mut mismatch = serde_json::to_value(complete).unwrap();
    mismatch["stop_reason"] = serde_json::json!("cancelled");
    fs::write(
        &mismatch_path,
        serde_json::to_vec_pretty(&mismatch).unwrap(),
    )
    .unwrap();
    assert!(read_json(&mismatch_path).is_err());
}

#[test]
fn run_series_rejects_invalid_crate_built_config_without_panicking() {
    let invalid = BenchmarkConfig {
        warmups: u8::MAX,
        measured_samples: 0,
        frame_range: None,
    };
    let calls = Cell::new(0);
    let result = run_series(
        invalid,
        workload(),
        false,
        |_| {
            calls.set(calls.get() + 1);
            Ok(100)
        },
        || true,
    );

    assert!(result.is_err(), "invalid config must be rejected");
    assert_eq!(
        calls.get(),
        0,
        "invalid config must not start sample workers"
    );
}

#[test]
fn run_series_rejects_unsafe_workload_metadata_before_invoking_worker() {
    let mut unsafe_workload = workload();
    unsafe_workload.graph_fingerprint = "/Users/private-user/graph.mfg".into();
    let calls = Cell::new(0);

    let result = run_series(
        config(0, 1),
        unsafe_workload,
        false,
        |_| {
            calls.set(calls.get() + 1);
            Ok(100)
        },
        || true,
    );

    assert!(matches!(
        result,
        Err(BenchmarkSeriesError::UnsafeWorkloadMetadata)
    ));
    assert_eq!(
        calls.get(),
        0,
        "unsafe workload must be rejected before execution"
    );
}

#[test]
fn benchmark_measurements_round_trip_partial_samples_without_adding_to_statistics() {
    use std::time::Duration;

    use motionforge::graph::{ExecutionReport, ReportValue};
    use serde_json::json;

    use crate::{
        benchmark::{SampleObservation, run_series_with_measurements},
        run_report::{HostStage, RunMeasurements},
    };

    let result = run_series_with_measurements(
        config(0, 3),
        workload(),
        false,
        |role| {
            let mut measurements = RunMeasurements::default();
            let elapsed = match role {
                SampleRole::Measured { index: 0 } => {
                    measurements.record(HostStage::Decode, Duration::from_millis(2));
                    let mut batch = ExecutionReport::unavailable();
                    batch.submissions = ReportValue::Available(1);
                    batch.host_output_bytes = ReportValue::Available(884);
                    measurements.observe_batch(&batch);
                    Ok(20_000_000)
                }
                SampleRole::Measured { index: 1 } => {
                    measurements.record(HostStage::Decode, Duration::ZERO);
                    Err(SampleStatus::Cancelled)
                }
                other => panic!("unexpected benchmark invocation: {other:?}"),
            };
            SampleObservation {
                elapsed,
                measurements: Some(measurements),
            }
        },
        || true,
    )
    .expect("the cancelled series retains both attempted samples");
    let directory = TempDir::new();
    let destination = directory.path().join("measured.json");
    write_json(&destination, &result.record).unwrap();
    let json: Value = serde_json::from_slice(&fs::read(&destination).unwrap()).unwrap();
    let samples = json["samples"].as_array().unwrap();
    assert_eq!(samples.len(), 2);
    assert_eq!(samples[0]["measurements"]["decode_ms"], 2);
    assert_eq!(
        samples[0]["measurements"]["resources"],
        json!({"submissions": 1, "host_input_bytes": null, "host_output_bytes": 884, "gpu_copy_count": null})
    );
    assert_eq!(samples[1]["status"], "cancelled");
    assert!(samples[1]["duration_ns"].is_null());
    assert_eq!(samples[1]["measurements"]["decode_ms"], 0);
    assert!(samples[1]["measurements"]["resources"].is_null());
    let restored = read_json(&destination).unwrap();
    assert_eq!(restored.samples, result.record.samples);
    assert_eq!(restored.statistics().samples_ns, [20_000_000]);
}

#[test]
fn read_json_rejects_unsupported_schema_version() {
    let directory = TempDir::new();
    let path = directory.path().join("unsupported-schema.json");
    let mut value = serde_json::to_value(record(&[100])).unwrap();
    value["schema_version"] = serde_json::json!(999);
    fs::write(&path, serde_json::to_vec_pretty(&value).unwrap()).unwrap();

    assert!(read_json(&path).is_err());
}
