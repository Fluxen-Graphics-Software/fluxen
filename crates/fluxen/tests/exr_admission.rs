//! Admission is decided from the same checked headers used for flat decoding.
#![cfg(feature = "ffmpeg")]

use fluxen::io::{
    Error, ExrAdmissionError, ExrReadHeader, ExrReadLimits, ExrSampleType, ImageChannel,
    ImageDocument, ImageLayer,
};
use std::path::PathBuf;

fn path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "fluxen-exr-admission-{label}-{}.exr",
        std::process::id()
    ))
}

fn document(value: f32) -> ImageDocument {
    let channel = |name: &str, sample_type| ImageChannel::new(name, sample_type, vec![value; 6]);
    ImageDocument::new(
        3,
        2,
        vec![
            ImageLayer::new(
                "first",
                3,
                2,
                vec![
                    channel("Y", ExrSampleType::Half),
                    channel("Z", ExrSampleType::Float),
                ],
            ),
            ImageLayer::new("second", 3, 2, vec![channel("Y", ExrSampleType::Float)]),
        ],
    )
    .unwrap()
}

const LIMITS: ExrReadLimits = ExrReadLimits::new(6, 3)
    .with_max_dimensions(3, 2)
    .with_max_samples(18);

#[derive(Debug, PartialEq)]
struct RejectedAt(u64);

#[test]
fn validated_header_precedes_chunks_for_scanline_and_tiled_files() {
    let source = document(0.5);
    for tiled in [false, true] {
        let file = path(if tiled { "tiled" } else { "scanline" });
        if tiled {
            source.write_tiled(&file, 2, 1).unwrap();
        } else {
            source.write_scanlines(&file).unwrap();
        }
        let mut calls = 0;
        let loaded = ImageDocument::read_with_admission(&file, LIMITS, |header| {
            calls += 1;
            assert_eq!(
                header,
                ExrReadHeader {
                    width: 3,
                    height: 2,
                    layers: 2,
                    channels: 3,
                    samples: 18,
                }
            );
            assert_eq!(header.staged_payload_bytes(96), Some(264));
            assert_eq!(header.staged_payload_bytes(u64::MAX - 168), Some(u64::MAX));
            assert_eq!(header.staged_payload_bytes(u64::MAX - 167), None);
            Ok::<(), RejectedAt>(())
        })
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(loaded, source);
        assert_eq!(
            ImageDocument::read_with_limits(&file, LIMITS).unwrap(),
            source
        );

        let truncated = std::fs::OpenOptions::new().write(true).open(&file).unwrap();
        truncated
            .set_len(truncated.metadata().unwrap().len() - 1)
            .unwrap();
        drop(truncated);
        let rejected = ImageDocument::read_with_admission(&file, LIMITS, |header| {
            calls += 1;
            Err(RejectedAt(header.samples))
        });
        assert_eq!(calls, 2);
        assert!(matches!(
            rejected,
            Err(ExrAdmissionError::Rejected(RejectedAt(18)))
        ));
        let approved = ImageDocument::read_with_admission(&file, LIMITS, |_| {
            calls += 1;
            Ok::<(), RejectedAt>(())
        });
        assert_eq!(calls, 3);
        assert!(matches!(
            approved,
            Err(ExrAdmissionError::Read(Error::Exr(_)))
        ));
        assert!(matches!(
            ImageDocument::read_with_limits(&file, LIMITS),
            Err(Error::Exr(_))
        ));
        std::fs::remove_file(file).unwrap();
    }
}

#[test]
fn rejected_headers_never_invoke_the_caller() {
    let file = path("invalid");
    document(0.25).write_scanlines(&file).unwrap();
    for limits in [
        LIMITS.with_max_dimensions(2, 2),
        LIMITS.with_max_dimensions(3, 1),
        ExrReadLimits::new(5, 3),
        ExrReadLimits::new(6, 2),
        LIMITS.with_max_samples(17),
    ] {
        let result = ImageDocument::read_with_admission::<RejectedAt>(&file, limits, |_| {
            panic!("invalid header reached admission")
        });
        assert!(matches!(
            result,
            Err(ExrAdmissionError::Read(Error::InvalidArgument(_)))
        ));
    }
    std::fs::write(&file, b"invalid EXR").unwrap();
    let result = ImageDocument::read_with_admission::<RejectedAt>(&file, LIMITS, |_| {
        panic!("malformed header reached admission")
    });
    assert!(matches!(
        result,
        Err(ExrAdmissionError::Read(Error::Exr(_)))
    ));
    std::fs::remove_file(file).unwrap();
}

#[cfg(unix)]
#[test]
fn replacing_the_path_during_admission_does_not_replace_the_open_reader() {
    let file = path("original");
    let replacement = path("replacement");
    let original = document(0.25);
    let other = document(0.75);
    original.write_scanlines(&file).unwrap();
    other.write_scanlines(&replacement).unwrap();
    let loaded =
        ImageDocument::read_with_admission(&file, LIMITS, |_| std::fs::rename(&replacement, &file))
            .unwrap();
    assert_eq!(loaded, original);
    assert_eq!(
        ImageDocument::read_with_limits(&file, LIMITS).unwrap(),
        other
    );
    std::fs::remove_file(file).unwrap();
}

#[test]
fn admission_compares_exact_budget_before_decoding() {
    let file = path("budget");
    let source = document(0.5);
    source.write_scanlines(&file).unwrap();
    let read = |budget| {
        ImageDocument::read_with_admission(&file, LIMITS, |header| {
            let bytes =
                fluxen::algorithms::rgba32f_branch_payload_bytes(header.width, header.height, 3, 1)
                    .unwrap();
            if bytes > budget {
                return Err(RejectedAt(bytes));
            }
            Ok(())
        })
    };
    // Eleven 96-byte planes, four 512-byte transfers and one 256-byte uniform.
    assert_eq!(read(3360).unwrap(), source);
    assert!(matches!(
        read(3359),
        Err(ExrAdmissionError::Rejected(RejectedAt(3360)))
    ));
    std::fs::remove_file(file).unwrap();
}
