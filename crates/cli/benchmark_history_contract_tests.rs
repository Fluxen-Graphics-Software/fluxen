use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use super::benchmark::{
    BenchmarkConfig, BenchmarkRecord, BenchmarkSample, SampleRole, SampleStatus, WorkloadIdentity,
    append_history, load_history,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "motionforge-benchmark-history-contract-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("temporary history directory should be created");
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

fn record(index: u64) -> BenchmarkRecord {
    let sample = BenchmarkSample::new(
        SampleRole::Measured { index: 0 },
        Some(index * 100),
        SampleStatus::Succeeded,
    );
    let mut record = BenchmarkRecord::new(
        BenchmarkConfig::new(0, 1).expect("valid one-sample protocol"),
        WorkloadIdentity::test_fixture(),
        vec![sample],
    )
    .expect("valid history record");
    record.record_id = format!("{:032x}-123-{:016x}", 0, index);
    record
}

#[test]
fn history_loads_records_in_oldest_to_newest_order() {
    let directory = TempDir::new();

    for index in 1..=3 {
        append_history(directory.path(), &record(index), 10)
            .expect("history record should be appended");
    }

    let loaded = load_history(directory.path()).expect("history should load");
    assert_eq!(
        loaded
            .iter()
            .map(|record| record.record_id.as_str())
            .collect::<Vec<_>>(),
        [
            "00000000000000000000000000000000-123-0000000000000001",
            "00000000000000000000000000000000-123-0000000000000002",
            "00000000000000000000000000000000-123-0000000000000003",
        ]
    );
}

#[test]
fn history_retention_removes_oldest_disk_records() {
    let directory = TempDir::new();
    for index in 1..=4 {
        append_history(directory.path(), &record(index), 3)
            .expect("history record should be appended");
    }

    let loaded = load_history(directory.path()).expect("bounded history should load");
    assert_eq!(loaded.len(), 3);
    assert_eq!(loaded[0].statistics().samples_ns, [200]);
    assert_eq!(loaded[1].statistics().samples_ns, [300]);
    assert_eq!(loaded[2].statistics().samples_ns, [400]);
}

#[test]
fn history_does_not_overwrite_duplicate_records_or_hide_corrupt_json() {
    let directory = TempDir::new();
    let original = record(1);
    append_history(directory.path(), &original, 10).expect("first append should succeed");
    let result = append_history(directory.path(), &original, 10);
    assert!(
        result.is_err(),
        "duplicate record IDs must not overwrite history"
    );
    assert_eq!(load_history(directory.path()).unwrap().len(), 1);

    fs::write(directory.path().join("corrupt.json"), b"{not valid json").unwrap();
    assert!(
        load_history(directory.path()).is_err(),
        "corrupt history must be reported instead of silently skipped"
    );
}

#[test]
fn history_rejects_unsafe_metadata_without_persisting_a_record() {
    let directory = TempDir::new();
    let mut unsafe_record = record(1);
    unsafe_record.workload.graph_fingerprint = "/Users/private-user/scene.mfg".into();

    assert!(append_history(directory.path(), &unsafe_record, 10).is_err());
    assert_eq!(
        fs::read_dir(directory.path()).unwrap().count(),
        0,
        "unsafe benchmark metadata must not be persisted"
    );
}
