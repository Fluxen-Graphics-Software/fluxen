//! A translating marker crosses a moving obstruction in both time directions.
use fluxen::algorithms::analysis::{Batch, Frame, Observation, Request, Settings, analyze};

const JOB: Request = Request {
    start: 14,
    end: 26,
    anchor: 20,
    center_px: [48.5, 24.5],
    settings: Settings {
        template_px: [9, 9],
        radius_px: 4,
        minimum_confidence: 0.9,
    },
};

fn blank(n: i32) -> Frame<u64> {
    Frame {
        width: 97,
        height: 49,
        rgba: [20, 20, 20, 255].repeat(97 * 49),
        fingerprint: 700 + n as u64,
    }
}

fn stamp(image: &mut Frame<u64>, x: usize, y: usize, decoy: bool) {
    for j in 0..9 {
        for i in 0..9 {
            let offset = ((y + j - 4) * 97 + x + i - 4) * 4;
            let v = if decoy {
                i * 21
            } else {
                (53 * i + 31 * j + 97 * i * j) % 231
            };
            image.rgba[offset..offset + 3].fill(v as u8 + 20);
        }
    }
}

fn shot(n: i32) -> Frame<u64> {
    let mut image = blank(n);
    let t = n - 20;
    let x = (48 + 3 * t) as usize;
    stamp(&mut image, x, 24, false);
    match t.abs() {
        2..=4 => {
            let left = (48 + 2 * t - 10) as usize;
            for line in image.rgba.as_chunks_mut::<{ 97 * 4 }>().0 {
                for pixel in line[left * 4..(left + 21) * 4].as_chunks_mut::<4>().0 {
                    pixel[..3].fill(115);
                }
            }
        }
        5 => stamp(&mut image, 48, 36, true),
        6 => stamp(&mut image, x, 36, false),
        _ => {}
    }
    image
}

fn tracked() -> Batch<u64> {
    analyze(JOB, |n| Ok(shot(n)), || false).unwrap()
}

#[test]
fn ordinary_analysis_loses_the_return_outside_radius_four() {
    let batch = tracked();
    for row in &batch.samples {
        let t = row.frame - 20;
        match t.abs() {
            0 => assert_eq!(
                row.observation,
                Observation::Anchor {
                    center_px: JOB.center_px
                }
            ),
            1 => assert!(
                matches!(row.observation, Observation::Found { center_px, .. }
                if center_px == [48.5 + 3. * t as f32, 24.5]),
                "{row:?}"
            ),
            _ => assert!(matches!(row.observation, Observation::Lost(_)), "{row:?}"),
        }
        if t.abs() == 5 {
            eprintln!(
                "frame {} return 12px past last match, {:?}",
                row.frame, row.observation
            );
        }
    }
}

use fluxen::algorithms::analysis::{Candidate, Loss, RecoveryError, reacquire};

#[test]
fn a_single_reviewable_match_after_the_gap_in_either_direction() {
    let batch = tracked();
    for (target, last, x) in [(15, 19, 33.5), (25, 21, 63.5)] {
        let mut reads = vec![];
        let result = reacquire(
            JOB,
            &batch,
            target,
            |n| {
                reads.push(n);
                Ok(shot(n))
            },
            || false,
        )
        .unwrap();
        assert_eq!(reads, [20, last, target]);
        assert_eq!(
            result,
            Candidate {
                center_px: [x, 24.5],
                confidence: 1.
            }
        );
        eprintln!("frame {target}, {result:?}");
    }
    for row in &batch.samples {
        if (row.frame - 20).abs() >= 2 {
            assert!(matches!(row.observation, Observation::Lost(_)));
        }
    }
}

#[test]
fn a_copy_a_decoy_or_a_covered_patch_never_proposes_a_correction() {
    let batch = tracked();
    for frame in [14, 26] {
        assert_eq!(
            reacquire(JOB, &batch, frame, |n| Ok(shot(n)), || false),
            Err(RecoveryError::Ambiguous)
        );
    }
    for frame in [16, 17, 18, 22, 23, 24] {
        assert!(matches!(
            reacquire(JOB, &batch, frame, |n| Ok(shot(n)), || false),
            Err(RecoveryError::Lost(_))
        ));
    }
    for missing in [20, 25] {
        let load = |n| Ok(if n == missing { blank(n) } else { shot(n) });
        assert_eq!(
            reacquire(JOB, &batch, 25, load, || false),
            Err(RecoveryError::Lost(Loss::Textureless))
        );
    }
    let load = |n| {
        let mut frame = shot(n);
        if n == 25 {
            frame = blank(n);
            stamp(&mut frame, 63, 24, true);
        }
        Ok(frame)
    };
    assert_eq!(
        reacquire(JOB, &batch, 25, load, || false),
        Err(RecoveryError::Lost(Loss::LowConfidence))
    );
}

#[test]
fn reject_stale_rows_and_ineligible_requests_before_reading_media() {
    let mut batch = tracked();
    let reject = |request, batch: &Batch<u64>, frame| {
        assert!(
            reacquire(
                request,
                batch,
                frame,
                |_| panic!("unexpected read"),
                || false
            )
            .is_err()
        );
    };
    for frame in [i32::MIN, 13, 19, 20, 21, 27, i32::MAX] {
        reject(JOB, &batch, frame);
    }
    reject(
        Request {
            center_px: [49.5, 24.5],
            ..JOB
        },
        &batch,
        25,
    );
    reject(Request { start: 13, ..JOB }, &batch, 25);
    batch.samples[7].frame = 22;
    reject(JOB, &batch, 25);
    batch.samples[7].frame = 21;
    batch.samples[7].observation = Observation::Found {
        center_px: [51.5, 24.5],
        confidence: 0.89,
    };
    reject(JOB, &batch, 25);
    batch.samples[7].observation = Observation::Anchor {
        center_px: [f32::NAN, 24.5],
    };
    reject(JOB, &batch, 25);
}

#[test]
fn recheck_all_three_fingerprints_and_frame_layouts() {
    let batch = tracked();
    for stale in [20, 21, 25] {
        let load = |n| {
            let mut frame = shot(n);
            if n == stale {
                frame.fingerprint += 1;
            }
            Ok(frame)
        };
        assert_eq!(
            reacquire(JOB, &batch, 25, load, || false),
            Err(RecoveryError::Stale(stale))
        );
        for swap in [false, true] {
            let load = |n| {
                let mut frame = shot(n);
                if n == stale {
                    if swap {
                        std::mem::swap(&mut frame.width, &mut frame.height);
                    } else {
                        frame.rgba.pop();
                    }
                }
                Ok(frame)
            };
            assert!(reacquire(JOB, &batch, 25, load, || false).is_err());
        }
    }
    let err = reacquire(JOB, &batch, 25, |_| Err("offline".into()), || false).unwrap_err();
    assert!(err.to_string().contains("offline"));
}

#[test]
fn cancellation_before_decode_or_inside_the_expanded_search() {
    let batch = tracked();
    assert_eq!(
        reacquire(JOB, &batch, 25, |_| panic!("unexpected read"), || true),
        Err(RecoveryError::Cancelled)
    );
    let mut polls = 0;
    let mut reads = 0;
    let load = |n| {
        reads += 1;
        Ok(shot(n))
    };
    assert_eq!(
        reacquire(JOB, &batch, 25, load, || {
            polls += 1;
            polls == 100
        }),
        Err(RecoveryError::Cancelled)
    );
    assert_eq!(reads, 3);
}

#[test]
fn cap_at_sixty_four_and_clip_to_complete_templates_only() {
    let mut batch = tracked();
    batch.samples[7].observation = Observation::Anchor {
        center_px: [8.5, 24.5],
    };
    let mut request = JOB;
    request.settings.radius_px = 20;
    let attempt = |x| {
        reacquire(
            request,
            &batch,
            25,
            |n| {
                let mut image = shot(n);
                if n == 25 {
                    image = blank(n);
                    stamp(&mut image, x, 24, false);
                }
                Ok(image)
            },
            || false,
        )
    };
    for x in [4, 72] {
        assert_eq!(attempt(x).unwrap().center_px, [x as f32 + 0.5, 24.5]);
    }
    assert!(attempt(73).is_err());
    assert!(attempt(92).is_err());
}

#[test]
fn an_uncertain_candidate_does_not_steer_the_search_or_block_a_review() {
    let mut batch = tracked();
    let uncertain = Observation::Uncertain {
        candidate_px: [5.5, 6.5],
        confidence: 1.,
    };
    batch.samples[10].observation = uncertain;
    batch.samples[11].observation = uncertain;
    let found = reacquire(JOB, &batch, 25, |n| Ok(shot(n)), || false).unwrap();
    assert_eq!(found.center_px, [63.5, 24.5]);
    assert_eq!(batch.samples[11].observation, uncertain);
}

#[test]
fn no_extra_read_when_the_anchor_was_the_last_accepted_point() {
    let mut batch = tracked();
    batch.samples[7].observation = Observation::Lost(Loss::Textureless);
    let mut reads = Vec::new();
    let found = reacquire(
        JOB,
        &batch,
        25,
        |n| {
            reads.push(n);
            Ok(shot(n))
        },
        || false,
    )
    .unwrap();
    assert_eq!(found.center_px, [63.5, 24.5]);
    assert_eq!(reads, [20, 25]);
}

#[test]
fn the_wider_search_keeps_a_confidence_floor_even_on_permissive_tracks() {
    let mut job = JOB;
    job.settings.minimum_confidence = 0.;
    let load = |n| {
        let mut image = shot(n);
        if n == 25 {
            image = blank(n);
            stamp(&mut image, 63, 24, true);
        }
        Ok(image)
    };
    assert_eq!(
        reacquire(job, &tracked(), 25, load, || false),
        Err(RecoveryError::Lost(Loss::LowConfidence))
    );
}
