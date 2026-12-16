#![cfg(all(feature = "media", feature = "scientific"))]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

const HEADER: &str = "region_id,pixel_area,physical_area,centroid_x,centroid_y,min_x,min_y,max_x,max_y,perimeter,circularity";
const SEGMENTATION_MASK: &[u8] =
    include_bytes!("../../../examples/scientific_segmentation/input/mask.txt");

struct FixtureDirectory(PathBuf);

impl FixtureDirectory {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "mforge-scientific-regions-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("create isolated scientific fixture directory");
        Self(path)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn assert_files(&self, expected: &[&str]) {
        let mut files = fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();
        files.sort_unstable();
        assert_eq!(
            files, expected,
            "unexpected publication or staging artifact"
        );
    }
}

impl Drop for FixtureDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn regions(input: &Path, output: &Path, width: &str, height: &str, options: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mforge"))
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .args(["scientific", "regions", "-i"])
        .arg(input)
        .args(["--width", width, "--height", height, "-o"])
        .arg(output)
        .args(options)
        .output()
        .expect("start scientific regions CLI")
}

fn diagnostics(output: &Output) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn require_success(output: &Output, operation: &str) {
    assert!(
        output.status.success(),
        "{operation}: {}",
        diagnostics(output)
    );
}

#[test]
fn scientific_regions_writes_exact_calibrated_csv_using_the_cpu() {
    let directory = FixtureDirectory::new();
    let mask = directory.file("mask.txt");
    let report = directory.file("regions.csv");
    fs::write(&mask, SEGMENTATION_MASK).expect("copy the deterministic binary mask fixture");

    let output = regions(
        &mask,
        &report,
        "17",
        "13",
        &[
            "--connectivity",
            "4",
            "--spacing-x-um",
            "0.5",
            "--spacing-y-um",
            "0.75",
        ],
    );
    require_success(&output, "measure two calibrated binary regions");
    let csv = fs::read_to_string(&report).expect("read published CSV");
    assert_eq!(
        csv,
        format!(
            "{HEADER}\n\
             1,20,7.500000,4.000000,3.500000,2,2,7,6,18.000000,0.775702\n\
             2,20,7.500000,12.000000,8.500000,10,7,15,11,18.000000,0.775702\n"
        ),
        "two 5×4 components have 20 pixels, 7.5 µm² and perimeter 18 pixels each"
    );
    directory.assert_files(&["mask.txt", "regions.csv"]);
}

#[test]
fn scientific_regions_diagonal_connectivity_and_uncalibrated_area_are_explicit() {
    let directory = FixtureDirectory::new();
    let mask = directory.file("mask.txt");
    let four_report = directory.file("four.csv");
    let eight_report = directory.file("eight.csv");
    fs::write(&mask, b"1\t0\r\n0 1\n").expect("write a whitespace-delimited diagonal mask");

    let four = regions(&mask, &four_report, "2", "2", &[]);
    require_success(&four, "measure with default four-connectivity");
    let eight = regions(&mask, &eight_report, "2", "2", &["--connectivity", "8"]);
    require_success(&eight, "measure with eight-connectivity");
    let four_csv = fs::read_to_string(four_report).unwrap();
    let eight_csv = fs::read_to_string(eight_report).unwrap();
    assert_eq!(
        four_csv,
        format!(
            "{HEADER}\n\
             1,1,,0.000000,0.000000,0,0,1,1,4.000000,0.785398\n\
             2,1,,1.000000,1.000000,1,1,2,2,4.000000,0.785398\n"
        )
    );
    assert_eq!(
        eight_csv,
        format!("{HEADER}\n1,2,,0.500000,0.500000,0,0,2,2,8.000000,0.392699\n")
    );
    directory.assert_files(&["eight.csv", "four.csv", "mask.txt"]);
}

#[test]
fn scientific_regions_rejects_invalid_dimensions_samples_and_calibration_without_staging() {
    let directory = FixtureDirectory::new();
    let mask = directory.file("mask.txt");
    let report = directory.file("regions.csv");
    for (name, samples, width, height, options) in [
        ("zero width", "1", "0", "1", &[][..]),
        ("zero height", "1", "1", "0", &[][..]),
        ("dimension overflow", "1", "4294967296", "1", &[][..]),
        (
            "unaddressable mask",
            "1",
            "4294967295",
            "4294967295",
            &[][..],
        ),
        ("too few samples", "1 0 0", "2", "2", &[][..]),
        ("too many samples", "1 0 0 1 0", "2", "2", &[][..]),
        ("nonbinary value", "1 0 2 1", "2", "2", &[][..]),
        ("malformed token", "1 0 0 x", "2", "2", &[][..]),
        (
            "invalid connectivity",
            "1",
            "1",
            "1",
            &["--connectivity", "6"][..],
        ),
        ("CLI pixel budget", "1", "1025", "1025", &[][..]),
        ("two joined samples", "10", "1", "1", &[][..]),
        (
            "overflowing area",
            "1",
            "1",
            "1",
            &["--spacing-x-um", "1e308", "--spacing-y-um", "1e308"][..],
        ),
        (
            "underflowing area",
            "1",
            "1",
            "1",
            &["--spacing-x-um", "1e-300", "--spacing-y-um", "1e-300"][..],
        ),
        (
            "unpaired spacing",
            "1",
            "1",
            "1",
            &["--spacing-x-um", "0.5"][..],
        ),
        (
            "zero spacing",
            "1",
            "1",
            "1",
            &["--spacing-x-um", "0", "--spacing-y-um", "1"][..],
        ),
        (
            "nonfinite spacing",
            "1",
            "1",
            "1",
            &["--spacing-x-um", "NaN", "--spacing-y-um", "1"][..],
        ),
    ] {
        fs::write(&mask, samples).unwrap();
        let output = regions(&mask, &report, width, height, options);
        let diagnostic = diagnostics(&output);
        assert!(!output.status.success(), "accepted {name}: {diagnostic}");
        assert!(
            !diagnostic.contains("unrecognized subcommand"),
            "{name} must fail in the scientific command: {diagnostic}"
        );
        directory.assert_files(&["mask.txt"]);
    }
}

#[test]
fn scientific_regions_leaves_an_existing_destination_untouched_even_with_valid_input() {
    let directory = FixtureDirectory::new();
    let mask = directory.file("mask.txt");
    let report = directory.file("regions.csv");
    let existing = b"existing report\n";
    fs::write(&report, existing).expect("reserve the existing output");
    fs::write(&mask, b"1 0\n0 1\n").unwrap();

    let output = regions(&mask, &report, "2", "2", &[]);
    let diagnostic = diagnostics(&output);
    assert!(
        !output.status.success(),
        "replaced an existing output: {diagnostic}"
    );
    assert!(
        diagnostic.to_ascii_lowercase().contains("exist"),
        "expected an occupied-destination diagnostic: {diagnostic}"
    );
    assert_eq!(fs::read(&report).unwrap(), existing);
    directory.assert_files(&["mask.txt", "regions.csv"]);
}
