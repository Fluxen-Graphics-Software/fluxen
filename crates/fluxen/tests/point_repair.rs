//! Public interval repair with immutable source evidence.
use fluxen::algorithms::analysis::{
    Batch, Error, Frame, Loss, Observation, RepairAnchor, RepairError, Request, Sample, Settings,
    repair,
};
use std::cell::Cell;

const JOB: Request = Request {
    start: 10,
    end: 18,
    anchor: 10,
    center_px: [6.5, 6.5],
    settings: Settings {
        template_px: [7, 7],
        radius_px: 4,
        minimum_confidence: 0.85,
    },
};
const ANCHORS: [RepairAnchor; 2] = [
    RepairAnchor {
        frame: 12,
        center_px: [8.5, 6.5],
    },
    RepairAnchor {
        frame: 16,
        center_px: [12.5, 6.5],
    },
];

fn base() -> Batch<u64> {
    let samples = (JOB.start..=JOB.end)
        .map(|frame| {
            let observation = match frame {
                10 => Observation::Anchor {
                    center_px: JOB.center_px,
                },
                12 | 16 => Observation::Anchor {
                    center_px: [frame as f32 - 3.5, 6.5],
                },
                18 => Observation::Uncertain {
                    candidate_px: [14.5, 6.5],
                    confidence: 0.9,
                },
                _ => Observation::Lost(Loss::Outside),
            };
            Sample {
                frame,
                fingerprint: 700 + frame as u64,
                observation,
            }
        })
        .collect();
    Batch {
        width: 24,
        height: 13,
        samples,
    }
}

fn shot(frame: i32) -> Frame<u64> {
    let mut rgba = [0, 0, 0, 255].repeat(24 * 13);
    if frame != 16 {
        let x = (frame - 4) as usize;
        let marker = [
            [0, 19, 52, 0, 0],
            [13, 71, 209, 83, 12],
            [0, 229, 255, 168, 0],
            [7, 90, 14, 112, 48],
            [0, 32, 10, 0, 96],
        ];
        for (row, line) in marker.into_iter().enumerate() {
            for (column, value) in line.into_iter().enumerate() {
                let offset = ((row + 4) * 24 + x + column - 2) * 4;
                rgba[offset..offset + 3].fill(value);
            }
        }
    }
    Frame {
        width: 24,
        height: 13,
        rgba,
        fingerprint: 700 + frame as u64,
    }
}

#[test]
fn nearest_anchor_partitions_the_interval_and_ties_use_the_earlier_template() {
    let original = base();
    let mut reads = Vec::new();
    let candidate = repair(
        JOB,
        &original,
        11,
        17,
        &ANCHORS,
        |frame| {
            reads.push(frame);
            Ok(shot(frame))
        },
        || false,
    )
    .unwrap();
    // The earlier anchor has texture, the later anchor is deliberately flat.
    // Frame 14 is equidistant and must be analyzed from frame 12.
    assert_eq!(reads, [12, 13, 14, 11, 16, 17, 15]);
    assert_eq!((candidate.width, candidate.height), (24, 13));
    assert_eq!(candidate.samples.len(), original.samples.len());
    for (before, after) in original.samples.iter().zip(&candidate.samples) {
        assert_eq!(
            (after.frame, after.fingerprint),
            (before.frame, before.fingerprint)
        );
        match after.frame {
            10 | 12 | 16 | 18 => assert_eq!(after.observation, before.observation),
            11 | 13 | 14 => assert!(matches!(
                after.observation,
                Observation::Found { center_px, .. }
                    if center_px == [after.frame as f32 - 3.5, 6.5]
            )),
            15 | 17 => assert_eq!(after.observation, Observation::Lost(Loss::Textureless)),
            _ => unreachable!(),
        }
    }
    assert_eq!(
        original.samples[4].observation,
        Observation::Lost(Loss::Outside)
    );
}

#[test]
fn a_new_manual_anchor_may_replace_only_an_unprotected_observation() {
    let original = base();
    let new = RepairAnchor {
        frame: 14,
        center_px: [10.5, 6.5],
    };
    let result = repair(JOB, &original, 14, 14, &[new], |n| Ok(shot(n)), || false).unwrap();
    for (before, after) in original.samples.iter().zip(&result.samples) {
        assert_eq!(before.fingerprint, after.fingerprint);
        if before.frame == 14 {
            assert_eq!(
                after.observation,
                Observation::Anchor {
                    center_px: new.center_px
                }
            );
        } else {
            assert_eq!(before.observation, after.observation);
        }
    }
}

#[test]
fn reference_adjacent_anchors_and_singleton_segments_still_check_evidence() {
    let original = base();
    let anchors = [
        RepairAnchor {
            frame: 10,
            center_px: JOB.center_px,
        },
        ANCHORS[0],
        RepairAnchor {
            frame: 13,
            center_px: [9.5, 6.5],
        },
    ];
    let mut reads = Vec::new();
    let candidate = repair(
        JOB,
        &original,
        10,
        13,
        &anchors,
        |n| {
            reads.push(n);
            Ok(shot(n))
        },
        || false,
    )
    .unwrap();
    assert_eq!(reads, [10, 11, 12, 13]);
    assert_eq!(
        candidate.samples[0].observation,
        original.samples[0].observation
    );
    assert_eq!(
        candidate.samples[2].observation,
        original.samples[2].observation
    );
    assert_eq!(
        candidate.samples[4].observation,
        original.samples[4].observation
    );
    assert_eq!(
        candidate.samples[6].observation,
        original.samples[6].observation
    );
    let stale = repair(
        JOB,
        &original,
        10,
        13,
        &anchors,
        |n| {
            let mut source = shot(n);
            if n == 13 {
                source.fingerprint += 1;
            }
            Ok(source)
        },
        || false,
    );
    assert_eq!(stale.unwrap_err(), RepairError::Stale(13));
}

#[test]
fn invalid_ranges_and_anchor_lists_fail_before_loading() {
    let original = base();
    let reject = |start, end, anchors: &[RepairAnchor]| {
        repair(
            JOB,
            &original,
            start,
            end,
            anchors,
            |_| panic!("invalid request read media"),
            || false,
        )
        .unwrap_err()
    };
    for (start, end) in [(9, 17), (11, 19), (17, 11), (i32::MIN, i32::MAX)] {
        assert_eq!(reject(start, end, &ANCHORS), RepairError::InvalidRange);
    }
    for anchors in [
        vec![],
        vec![ANCHORS[0]],
        vec![ANCHORS[1], ANCHORS[0]],
        vec![ANCHORS[0], ANCHORS[0], ANCHORS[1]],
        vec![
            RepairAnchor {
                center_px: [8.75, 6.5],
                ..ANCHORS[0]
            },
            ANCHORS[1],
        ],
        vec![
            ANCHORS[0],
            RepairAnchor {
                frame: 14,
                center_px: [0.5, 6.5],
            },
            ANCHORS[1],
        ],
        vec![
            ANCHORS[0],
            RepairAnchor {
                frame: 14,
                center_px: [f32::NAN, 6.5],
            },
            ANCHORS[1],
        ],
        vec![
            ANCHORS[0],
            ANCHORS[1],
            RepairAnchor {
                frame: 18,
                center_px: [14.5, 6.5],
            },
        ],
    ] {
        assert_eq!(reject(11, 17, &anchors), RepairError::InvalidAnchors);
    }
}

#[test]
fn malformed_base_and_settings_cannot_start_a_repair() {
    let mut original = base();
    let reject = |request, track: &Batch<u64>| {
        repair(
            request,
            track,
            11,
            17,
            &ANCHORS,
            |_| panic!("invalid base read media"),
            || false,
        )
        .unwrap_err()
    };
    assert_eq!(
        reject(
            Request {
                center_px: [7.5, 6.5],
                ..JOB
            },
            &original
        ),
        RepairError::InvalidBase
    );
    assert_eq!(
        reject(
            Request {
                end: 4096 + JOB.start,
                ..JOB
            },
            &original
        ),
        RepairError::InvalidBase
    );
    original.samples[8].frame = 17;
    assert_eq!(reject(JOB, &original), RepairError::InvalidBase);
    original.samples[8].frame = 18;
    original.samples[8].observation = Observation::Found {
        center_px: [8.5, 6.5],
        confidence: f32::NAN,
    };
    assert_eq!(reject(JOB, &original), RepairError::InvalidBase);
}

#[test]
fn stale_layout_or_fingerprint_discards_the_entire_result() {
    let original = base();
    for variant in 0..3 {
        let mut reads = Vec::new();
        let result = repair(
            JOB,
            &original,
            11,
            17,
            &ANCHORS,
            |frame| {
                reads.push(frame);
                let mut source = shot(frame);
                if frame == 16 {
                    match variant {
                        0 => source.fingerprint += 1,
                        1 => source.width -= 1,
                        _ => {
                            source.rgba.pop();
                        }
                    }
                }
                Ok(source)
            },
            || false,
        );
        assert_eq!(result.unwrap_err(), RepairError::Stale(16));
        assert_eq!(reads, [12, 13, 14, 11, 16]);
        assert_eq!(
            original.samples[4].observation,
            Observation::Lost(Loss::Outside)
        );
    }
}

#[test]
fn cancellation_and_loader_failure_do_not_publish_a_prefix() {
    let original = base();
    for limit in [0, 2, 5] {
        let calls = Cell::new(0);
        let result = repair(
            JOB,
            &original,
            11,
            17,
            &ANCHORS,
            |n| {
                calls.set(calls.get() + 1);
                Ok(shot(n))
            },
            || calls.get() == limit,
        );
        assert_eq!(result.unwrap_err(), RepairError::Cancelled);
        assert_eq!(calls.get(), limit);
    }
    let result = repair(
        JOB,
        &original,
        11,
        17,
        &ANCHORS,
        |n| {
            if n == 15 {
                Err("missing image".into())
            } else {
                Ok(shot(n))
            }
        },
        || false,
    );
    assert_eq!(
        result.unwrap_err(),
        RepairError::Analysis(Error::Load {
            frame: 15,
            message: "missing image".into(),
        })
    );
}
