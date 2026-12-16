#![cfg(feature = "media")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let id = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("mforge-fanout-{}-{id}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn assert_entries(&self, expected: &[&str]) {
        let mut entries = fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();
        entries.sort();
        assert_eq!(entries, expected, "preflight must not stage destinations");
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn preflight(first: &Path, second: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mforge"))
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .args([
            "--audio",
            "none",
            "-i",
            "base=deliberately-missing-fanout-input.mkv",
            "--filter-complex",
            "[base]exposure=stops=0[left];[base]exposure=stops=1[right]",
            "--map",
            "[left]",
            "--map",
            "[right]",
            "-o",
        ])
        .arg(first)
        .arg("-o")
        .arg(second)
        .output()
        .expect("run mixed-destination preflight")
}

fn assert_rejected(output: Output, reason: &str) {
    let diagnostic = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "unexpectedly accepted two destinations"
    );
    assert!(
        diagnostic.contains(reason),
        "expected {reason:?}: {diagnostic}"
    );
}

fn assert_single_video_preflight(fixture: &Fixture, output: Output) {
    let diagnostic = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        fs::read(fixture.path("occupied.mkv")).unwrap(),
        b"existing movie sentinel"
    );
    fixture.assert_entries(&["occupied.mkv"]);
    assert!(!output.status.success(), "occupied video was accepted");
    assert!(
        diagnostic.contains("already exists") && diagnostic.contains("occupied.mkv"),
        "expected the occupied destination to fail before input or GPU setup: {diagnostic}"
    );
}

#[test]
fn occupied_single_silent_cfr_graph_is_refused_before_opening_input() {
    let fixture = Fixture::new();
    let occupied = fixture.path("occupied.mkv");
    fs::write(&occupied, b"existing movie sentinel").unwrap();

    let result = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .args(["--audio", "none", "-i"])
        .arg(format!(
            "base={}",
            fixture.path("missing-input.mkv").display()
        ))
        .args([
            "--filter-complex",
            "[base]exposure=stops=1[out]",
            "--map",
            "[out]",
            "-o",
        ])
        .arg(occupied)
        .output()
        .expect("run silent CFR graph preflight");

    assert_single_video_preflight(&fixture, result);
}

#[test]
fn occupied_single_legacy_video_is_refused_before_opening_input() {
    let fixture = Fixture::new();
    let occupied = fixture.path("occupied.mkv");
    fs::write(&occupied, b"existing movie sentinel").unwrap();

    let result = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .arg("video")
        .arg(fixture.path("missing-input.mkv"))
        .arg(fixture.path("cache"))
        .arg("-o")
        .arg(occupied)
        .output()
        .expect("run legacy video passthrough preflight");

    assert_single_video_preflight(&fixture, result);
}

#[test]
fn fanout_rejects_an_occupied_video_destination_before_staging() {
    let fixture = Fixture::new();
    let occupied = fixture.path("occupied.mkv");
    fs::write(&occupied, b"existing movie sentinel").unwrap();
    assert_rejected(
        preflight(&fixture.path("new.mkv"), &occupied),
        "already exists",
    );
    assert_eq!(fs::read(&occupied).unwrap(), b"existing movie sentinel");
    fixture.assert_entries(&["occupied.mkv"]);
}

#[cfg(unix)]
#[test]
fn fanout_rejects_dangling_symlinks_and_resolves_parent_after_symlink() {
    use std::os::unix::fs::symlink;

    let fixture = Fixture::new();
    fs::create_dir_all(fixture.path("actual/inner")).unwrap();
    symlink(fixture.path("actual/inner"), fixture.path("alias")).unwrap();
    let dangling = fixture.path("dangling.mkv");
    let missing = fixture.path("missing.mkv");
    symlink(&missing, &dangling).unwrap();
    assert_rejected(
        preflight(&fixture.path("new.mkv"), &dangling),
        "already exists",
    );
    assert_eq!(fs::read_link(&dangling).unwrap(), missing);
    assert!(!missing.exists());

    assert_rejected(
        preflight(
            &fixture.path("alias/../same.mkv"),
            &fixture.path("actual/same.mkv"),
        ),
        "overlap",
    );
    assert!(!fixture.path("actual/same.mkv").exists());
    assert_eq!(fs::read_dir(fixture.path("actual")).unwrap().count(), 1);
    fixture.assert_entries(&["actual", "alias", "dangling.mkv"]);
}
