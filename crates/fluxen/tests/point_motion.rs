//! Independent acceptance fixtures for the public point analysis boundary.
#![forbid(unsafe_code)]

use fluxen::algorithms::analysis::{Error, Frame, Loss, Observation, Request, Settings, analyze};
use std::cell::Cell;

const JOB: Request = Request {
    start: 8,
    end: 14,
    anchor: 10,
    center_px: [20.5, 13.5],
    settings: Settings {
        template_px: [7, 7],
        radius_px: 5,
        minimum_confidence: 0.85,
    },
};

fn impulses(n: i32, points: &[(usize, usize, u8)]) -> Frame<u64> {
    let mut rgba = [0, 0, 0, 255].repeat(41 * 27);
    for &(x, y, value) in points {
        let index = (41 * y + x) * 4;
        rgba[index..index + 3].fill(value);
    }
    Frame {
        width: 41,
        height: 27,
        rgba,
        fingerprint: 9000 - n as u64,
    }
}

fn sequence(n: i32) -> Frame<u64> {
    let points: &[_] = match n {
        8 => &[(10, 8, 240)],
        9 => &[(15, 8, 240)],
        10 => &[(20, 13, 240)],
        11 => &[(25, 13, 240)],
        12 => &[(20, 8, 240), (30, 8, 240)],
        13 => &[],
        14 => &[(30, 18, 240)],
        _ => panic!("unexpected load {n}"),
    };
    let mut image = impulses(n, points);
    if n == 13 {
        let i = (41 * 13 + 25) * 4;
        image.rgba[i..i + 4].copy_from_slice(&[255, 255, 255, 0]);
    }
    image
}

fn measured(value: Observation) -> [f32; 2] {
    let Observation::Found {
        center_px,
        confidence,
    } = value
    else {
        panic!("expected a reliable point, got {value:?}");
    };
    assert!((0.98..=1.0).contains(&confidence), "{value:?}");
    center_px
}

#[test]
fn recover_from_last_accepted_point_and_reset_backward_prediction() {
    let mut reads = Vec::new();
    let batch = analyze(
        JOB,
        |n| {
            reads.push(n);
            Ok(sequence(n))
        },
        || false,
    )
    .unwrap();
    assert_eq!(reads, [10, 11, 12, 13, 14, 9, 8]);
    assert_eq!(batch.samples.len(), 7);
    for (n, sample) in (8..=14).zip(&batch.samples) {
        assert_eq!(sample.frame, n);
        assert_eq!(sample.fingerprint, 9000 - n as u64);
        let value = sample.observation;
        match n {
            8 => assert_eq!(measured(value), [10.5, 8.5]),
            9 => assert_eq!(measured(value), [15.5, 8.5]),
            10 => assert_eq!(
                value,
                Observation::Anchor {
                    center_px: JOB.center_px
                }
            ),
            11 => assert_eq!(measured(value), [25.5, 13.5]),
            12 => assert!(matches!(
                value,
                Observation::Uncertain { confidence: 1., .. }
            )),
            13 => assert_eq!(value, Observation::Lost(Loss::Textureless)),
            14 => assert_eq!(measured(value), [30.5, 18.5]),
            _ => unreachable!(),
        }
    }
}

#[test]
fn quarter_pixel_motion_in_both_directions_has_an_exact_rational_peak() {
    // A 192 impulse at fractional sampling phase (1/4, 1/2) contributes
    // 24 and 72 to each of two rows. The anchor encodes those values exactly.
    let job = Request {
        start: 9,
        end: 11,
        ..JOB
    };
    let result = analyze(
        job,
        |n| {
            Ok(match n {
                9 => impulses(n, &[(18, 15, 192)]),
                10 => impulses(n, &[(19, 12, 24), (20, 12, 72), (19, 13, 24), (20, 13, 72)]),
                11 => impulses(n, &[(21, 12, 192)]),
                _ => panic!("unexpected frame {n}"),
            })
        },
        || false,
    )
    .unwrap();
    for (i, expected) in [(0, [18.75, 16.0]), (2, [21.75, 13.0])] {
        let actual = measured(result.samples[i].observation);
        assert_eq!(actual, expected);
    }
}

#[test]
fn corrected_suffix_has_a_new_template_but_returns_absolute_points() {
    let restart = Request {
        start: 13,
        anchor: 13,
        center_px: [28.5, 10.5],
        ..JOB
    };
    let mut reads = Vec::new();
    let result = analyze(
        restart,
        |n| {
            reads.push(n);
            Ok(match n {
                13 => impulses(n, &[(27, 9, 24), (28, 9, 72), (27, 10, 24), (28, 10, 72)]),
                14 => impulses(n, &[(29, 9, 192)]),
                _ => panic!("unexpected prefix read"),
            })
        },
        || false,
    )
    .unwrap();
    assert_eq!(reads, [13, 14]);
    assert_eq!(result.samples.len(), 2);
    assert_eq!(
        result.samples[0].observation,
        Observation::Anchor {
            center_px: restart.center_px
        }
    );
    let last = &result.samples[1];
    assert_eq!((last.frame, last.fingerprint), (14, 8986));
    let [x, y] = measured(last.observation);
    assert_eq!([x, y], [29.75, 10.0]);
    assert_eq!([x - JOB.center_px[0], y - JOB.center_px[1]], [9.25, -3.5]);
}

#[test]
fn cancel_during_backward_search_discards_completed_forward_results() {
    let mut reads = Vec::new();
    let in_reverse = Cell::new(false);
    let mut polls = 0;
    let result = analyze(
        JOB,
        |n| {
            reads.push(n);
            in_reverse.set(n < JOB.anchor);
            Ok(sequence(n))
        },
        || {
            if in_reverse.get() {
                polls += 1;
            }
            polls >= 12
        },
    );
    assert!(matches!(result, Err(Error::Cancelled)), "{result:?}");
    assert_eq!(reads, [10, 11, 12, 13, 14, 9]);
}

const LANDMARKS: [(f64, f64); 5] = [(-24., -16.), (24., -16.), (24., 16.), (-24., 16.), (0., 0.)];

fn projected_plate(n: i32) -> Frame<u64> {
    let mut rgba = Vec::new();
    for row in 0..81 {
        for col in 0..97 {
            let (x, y) = (f64::from(col - 48), f64::from(row - 40));
            let (u, v) = if n == 0 {
                (x, y)
            } else {
                // Invert the continuous plane before sampling any marker.
                let u = (x - 3.2) / (1. - (x - 2.) / 480.);
                (u, y * (1. + u / 480.) + 1.)
            };
            let mut signal = 0.0_f64;
            for (a, b) in LANDMARKS {
                let r2 = (u - a).powi(2) + (v - b).powi(2);
                signal += (-r2 / 8.).exp();
            }
            let byte = (signal * 240.).round() as u8;
            rgba.extend([byte, byte, byte, 255]);
        }
    }
    Frame {
        width: 97,
        height: 81,
        rgba,
        fingerprint: n as u64,
    }
}

#[test]
fn perspective_motion_of_four_corners_and_an_independent_interior_point() {
    // Relative to (48.5, 40.5), the right and left denominators are
    // 21/20 and 19/20. The center moves 3.2 pixels, not the corner mean 2.
    let expected = [
        (26.5, 40.5 - 340. / 19.),
        (74.5, 40.5 - 340. / 21.),
        (74.5, 40.5 + 300. / 21.),
        (26.5, 40.5 + 300. / 19.),
        (51.7, 39.5),
    ];
    for ((u, v), (x, y)) in LANDMARKS.into_iter().zip(expected) {
        let job = Request {
            start: 0,
            anchor: 0,
            end: 1,
            center_px: [(48.5 + u) as f32, (40.5 + v) as f32],
            settings: Settings {
                template_px: [15, 15],
                ..JOB.settings
            },
        };
        let result = analyze(job, |n| Ok(projected_plate(n)), || false).unwrap();
        let value = result.samples[1].observation;
        let [a, b] = measured(value);
        let residual = [f64::from(a) - x, f64::from(b) - y];
        println!("point=({u},{v}) {value:?} residual_px={residual:?}");
        assert!(residual.iter().all(|e| e.abs() <= 0.08), "{residual:?}");
    }
}
