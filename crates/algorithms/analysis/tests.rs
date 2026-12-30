use super::*;
use std::cell::Cell;

fn request() -> Request {
    Request {
        start: 100,
        end: 103,
        anchor: 101,
        center_px: [7.5, 6.5],
        settings: Settings {
            template_px: [7, 7],
            radius_px: 4,
            minimum_confidence: 0.85,
        },
    }
}

fn frame(number: i32) -> Frame<i32> {
    let patch = [
        [0, 19, 52, 0, 0],
        [13, 71, 209, 83, 12],
        [0, 229, 255, 168, 0],
        [7, 90, 14, 112, 48],
        [0, 32, 10, 0, 96],
    ];
    let (x, y) = match number {
        100 => (5, 7),
        101 => (7, 6),
        102 | 103 => (10, 4),
        104 => (11, 5),
        105 => (12, 6),
        _ => panic!("unexpected load at {number}"),
    };
    let mut rgba = [0, 0, 0, 255].repeat(17 * 13);
    for (row, line) in patch.into_iter().enumerate() {
        for (col, value) in line.into_iter().enumerate() {
            let at = ((y + row - 2) * 17 + x + col - 2) * 4;
            let alpha = if number == 103 { 0 } else { 255 };
            rgba[at..at + 4].copy_from_slice(&[value, value, value, alpha]);
        }
    }
    Frame {
        width: 17,
        height: 13,
        rgba,
        fingerprint: number,
    }
}

#[test]
fn absolute_keys_are_ordered_and_hidden_rgb_cannot_drive_motion() {
    let mut reads = Vec::new();
    let batch = analyze(
        request(),
        |n| {
            reads.push(n);
            Ok(frame(n))
        },
        || false,
    )
    .unwrap();
    assert_eq!(reads, [101, 102, 103, 100]);
    assert_eq!(
        (batch.width, batch.height, batch.samples.len()),
        (17, 13, 4)
    );
    for (i, sample) in batch.samples.iter().enumerate() {
        assert_eq!(sample.frame, 100 + i as i32);
        assert_eq!(sample.fingerprint, sample.frame);
    }
    let at = |i: usize| batch.samples[i].observation;
    assert!(matches!(
        at(0),
        Observation::Found {
            center_px: [5.5, 7.5],
            ..
        }
    ));
    assert_eq!(
        at(1),
        Observation::Anchor {
            center_px: [7.5, 6.5]
        }
    );
    assert!(matches!(
        at(2),
        Observation::Found {
            center_px: [10.5, 4.5],
            ..
        }
    ));
    assert!(matches!(at(3), Observation::Lost(_)));
}

#[test]
fn restart_only_reads_the_corrected_suffix_and_keeps_absolute_positions() {
    let job = Request {
        start: 104,
        end: 105,
        anchor: 104,
        center_px: [11.5, 5.5],
        ..request()
    };
    let batch = analyze(job, |n| Ok(frame(n)), || false).unwrap();
    assert_eq!(batch.samples.len(), 2);
    assert_eq!(batch.samples[0].frame, 104);
    assert!(matches!(
        batch.samples[1].observation,
        Observation::Found {
            center_px: [12.5, 6.5],
            ..
        }
    ));
}

#[test]
fn invalid_requests_never_load() {
    let job = request();
    for invalid in [
        Request { start: -1, ..job },
        Request {
            end: 1_000_000,
            ..job
        },
        Request { end: 4196, ..job },
        Request { anchor: 104, ..job },
        Request { end: 99, ..job },
        Request {
            center_px: [f32::NAN, 1.0],
            ..job
        },
        Request {
            settings: Settings {
                template_px: [4, 7],
                ..job.settings
            },
            ..job
        },
    ] {
        assert!(analyze::<()>(invalid, |_| panic!("unexpected read"), || false).is_err());
    }
}

#[test]
fn failure_and_cancellation_never_return_partial_keys() {
    let calls = Cell::new(0);
    let load = |n| {
        calls.set(calls.get() + 1);
        Ok(frame(n))
    };
    assert!(matches!(
        analyze(request(), load, || calls.get() == 2),
        Err(Error::Cancelled)
    ));
    assert_eq!(calls.get(), 2);
    let broken = |n| {
        if n == 103 {
            Err("decode".into())
        } else {
            Ok(frame(n))
        }
    };
    assert!(matches!(
        analyze(request(), broken, || false),
        Err(Error::Load { frame: 103, .. })
    ));
    for changed in [false, true] {
        let load = |n| {
            let mut plate = frame(n);
            if n == 102 {
                if changed {
                    plate.width = 13;
                    plate.height = 17;
                } else {
                    plate.rgba.pop();
                }
            }
            Ok(plate)
        };
        assert!(matches!(
            analyze(request(), load, || false),
            Err(Error::InvalidFrame(102))
        ));
    }
}

#[test]
fn normalized_encoded_luma_includes_coverage() {
    let rgba = [
        255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 255, 255, 255, 255, 0,
    ];
    let actual = luminance(&rgba, &mut || false).unwrap();
    assert_eq!(actual.len(), 4);
    for (got, want) in actual
        .iter()
        .zip([0.2126, 0.7152 * 128.0 / 255.0, 0.0722, 0.0])
    {
        assert!((got - want).abs() <= 2.0 * f32::EPSILON);
    }
}

#[test]
fn single_frame_preserves_the_anchor_and_rejects_an_incomplete_template() {
    let job = Request {
        start: 101,
        end: 101,
        ..request()
    };
    let result = analyze(job, |n| Ok(frame(n)), || false).unwrap();
    assert_eq!(result.samples.len(), 1);
    let invalid = Request {
        center_px: [3.49, 3.5],
        ..job
    };
    assert!(matches!(
        analyze(invalid, |n| Ok(frame(n)), || false),
        Err(Error::InvalidAnchor)
    ));
}

#[test]
fn a_perfect_ambiguous_peak_is_not_an_accepted_measurement() {
    let job = Request {
        start: 100,
        end: 101,
        anchor: 100,
        center_px: [2.5, 1.5],
        settings: Settings {
            template_px: [3, 3],
            radius_px: 1,
            minimum_confidence: 0.85,
        },
    };
    let load = |number| {
        Ok(Frame {
            width: 5,
            height: 3,
            rgba: [0, 128, 255]
                .into_iter()
                .flat_map(|v| [v, v, v, 255].repeat(5))
                .collect(),
            fingerprint: number,
        })
    };
    let result = analyze(job, load, || false).unwrap();
    assert!(matches!(
        result.samples[1].observation,
        Observation::Uncertain {
            confidence: 1.0,
            ..
        }
    ));
}
