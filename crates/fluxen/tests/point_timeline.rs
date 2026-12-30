//! Review saved point timelines through the facade without loading media.
use fluxen::algorithms::analysis::review::{
    ReviewCoverage, ReviewGap, ReviewSample, ReviewState, ReviewTrack, review_tracks,
};
use fluxen::algorithms::analysis::{Error, Loss, Observation};

fn row(frame: i32, observation: Observation) -> ReviewSample {
    ReviewSample {
        frame,
        observation: Some(observation),
        correction_px: None,
    }
}

fn track(id: u64, samples: &[ReviewSample]) -> ReviewTrack<'_> {
    ReviewTrack {
        id,
        extent: [17, 13],
        samples,
    }
}

fn fixture() -> [ReviewSample; 6] {
    use Observation::*;
    [
        row(
            100,
            Found {
                center_px: [5.5, 7.5],
                confidence: 0.98,
            },
        ),
        row(
            101,
            Anchor {
                center_px: [7.5, 6.5],
            },
        ),
        row(
            102,
            Found {
                center_px: [10.5, 4.5],
                confidence: 0.99,
            },
        ),
        row(103, Lost(Loss::Textureless)),
        row(
            104,
            Uncertain {
                candidate_px: [11.5, 5.5],
                confidence: 1.0,
            },
        ),
        row(
            105,
            Found {
                center_px: [12.75, 6.5],
                confidence: 0.9,
            },
        ),
    ]
}

#[test]
fn saved_six_frame_track_retains_evidence_and_gap_endpoints() {
    use ReviewState::*;
    let saved = fixture();
    let review = review_tracks(100, 105, &[track(7, &saved)]).unwrap();
    assert_eq!(review.usable(), 4);
    assert_eq!(review.rows().len(), 6);
    assert_eq!(
        review.gaps(),
        [ReviewGap {
            id: 7,
            start: 103,
            end: 104
        }]
    );
    assert_eq!(review.issues(), [(103, 7), (104, 7)]);
    for (index, state) in [Found, Anchor, Found, Lost, Uncertain, Found]
        .into_iter()
        .enumerate()
    {
        let result = review.rows()[index];
        assert_eq!(result.id, 7);
        assert_eq!(result.sample, saved[index]);
        assert_eq!(result.state(), state);
    }
    assert_eq!(review.rows()[1].accepted_px(), Some([7.5, 6.5]));
    assert_eq!(review.rows()[3].accepted_px(), None);
    assert_eq!(review.rows()[4].accepted_px(), None);
    assert_eq!(review.next_issue(101, 7), Some((103, 7)));
    assert_eq!(review.next_issue(103, 7), Some((104, 7)));
    assert_eq!(review.next_issue(104, 7), None);
    assert_eq!(review.previous_issue(105, 7), Some((104, 7)));
    assert_eq!(review.previous_issue(103, 7), None);
}

#[test]
fn manual_evidence_has_no_invented_measurement_and_overlays_keep_originals() {
    let mut saved = fixture();
    saved[3].observation = None;
    saved[3].correction_px = Some([0.5, 12.5]);
    saved[4].correction_px = Some([16.5, 0.5]);
    let review = review_tracks(100, 105, &[track(7, &saved)]).unwrap();
    assert_eq!(review.usable(), 6);
    assert!(review.issues().is_empty());
    assert!(review.gaps().is_empty());
    for index in [3, 4] {
        let result = review.rows()[index];
        assert_eq!(result.state(), ReviewState::Corrected);
        assert_eq!(result.accepted_px(), saved[index].correction_px);
        assert_eq!(result.sample, saved[index]);
    }
    assert_eq!(review.rows()[3].sample.observation, None);
    assert_eq!(
        review.rows()[4].sample.observation,
        fixture()[4].observation
    );
    assert_eq!(review.next_issue(100, 7), None);
    assert_eq!(review.previous_issue(105, 7), None);
}

#[test]
fn sparse_tracks_use_absolute_frame_then_id_order_in_both_directions() {
    let a = [
        row(1, Observation::Lost(Loss::Outside)),
        row(2, fixture()[0].observation.unwrap()),
    ];
    let b = [
        row(0, fixture()[1].observation.unwrap()),
        row(3, Observation::Lost(Loss::LowConfidence)),
    ];
    let review = review_tracks(0, 3, &[track(21, &a), track(4, &b)]).unwrap();
    assert_eq!(review.usable(), 2);
    assert_eq!(
        review.coverage(),
        [
            ReviewCoverage {
                id: 4,
                usable: 1,
                total: 4
            },
            ReviewCoverage {
                id: 21,
                usable: 1,
                total: 4
            },
        ]
    );
    assert_eq!(review.at(1).unwrap(), &review.rows()[2..4]);
    assert!(review.at(-1).is_none());
    assert!(review.at(4).is_none());
    assert_eq!(
        review.issues(),
        [(0, 21), (1, 4), (1, 21), (2, 4), (3, 4), (3, 21)]
    );
    assert_eq!(
        review.gaps(),
        [
            ReviewGap {
                id: 4,
                start: 1,
                end: 3
            },
            ReviewGap {
                id: 21,
                start: 0,
                end: 1
            },
            ReviewGap {
                id: 21,
                start: 3,
                end: 3
            },
        ]
    );
    let rows = review.rows();
    assert_eq!(rows[1].state(), ReviewState::Missing);
    assert_eq!(rows[1].sample.frame, 0);
    assert_eq!(rows[1].sample.observation, None);
    assert_eq!(rows[3].state(), ReviewState::Lost);
    assert_eq!(
        rows[3].sample.observation,
        Some(Observation::Lost(Loss::Outside))
    );
    assert_eq!(review.next_issue(1, 4), Some((1, 21)));
    assert_eq!(review.previous_issue(1, 21), Some((1, 4)));
    assert_eq!(review.next_issue(1, 5), Some((1, 21)));
    assert_eq!(review.previous_issue(0, 21), None);
    assert_eq!(review.next_issue(3, 21), None);
    let reversed = review_tracks(0, 3, &[track(4, &b), track(21, &a)]).unwrap();
    assert_eq!(review.rows(), reversed.rows());
    assert_eq!(review.gaps(), reversed.gaps());
    assert_eq!(review.issues(), reversed.issues());
}

#[test]
fn valid_low_confidence_is_not_an_extra_review_threshold() {
    let samples = [row(
        999_999,
        Observation::Found {
            center_px: [0.5, 0.5],
            confidence: 0.01,
        },
    )];
    let review = review_tracks(999_999, 999_999, &[track(u64::MAX, &samples)]).unwrap();
    assert_eq!(review.usable(), 1);
    assert_eq!(review.rows()[0].state(), ReviewState::Found);
    assert!(review.issues().is_empty());
}

#[test]
fn invalid_ranges_ids_extents_and_rows_fail_as_a_batch() {
    let saved = fixture();
    let valid = track(7, &saved);
    for (start, end) in [
        (-1, 105),
        (105, 100),
        (100, 1_000_000),
        (0, 4096),
        (i32::MIN, i32::MAX),
    ] {
        assert!(matches!(
            review_tracks(start, end, &[valid]),
            Err(Error::InvalidRequest)
        ));
    }
    for bad in [
        track(0, &saved),
        track(7, &saved),
        ReviewTrack {
            extent: [18, 13],
            ..track(8, &saved)
        },
    ] {
        assert!(matches!(
            review_tracks(100, 105, &[valid, bad]),
            Err(Error::InvalidRequest)
        ));
    }
    for invalid in [
        [saved[0], saved[0]],
        [saved[1], saved[0]],
        [
            saved[0],
            ReviewSample {
                frame: 106,
                ..saved[1]
            },
        ],
        [
            saved[0],
            ReviewSample {
                observation: None,
                ..saved[1]
            },
        ],
    ] {
        assert!(matches!(
            review_tracks(100, 105, &[valid, track(8, &invalid)]),
            Err(Error::InvalidRequest)
        ));
    }
}

#[test]
fn malformed_centers_and_confidence_are_rejected_even_under_corrections() {
    let saved = fixture();
    for center_px in [
        [0.49, 2.5],
        [1.5, 12.51],
        [f32::NAN, 2.],
        [2., f32::INFINITY],
    ] {
        let invalid = [ReviewSample {
            correction_px: Some(center_px),
            ..saved[0]
        }];
        assert!(matches!(
            review_tracks(100, 100, &[track(7, &invalid)]),
            Err(Error::InvalidRequest)
        ));
    }
    for confidence in [0., -0.1, 1.01, f32::NAN, f32::INFINITY] {
        let invalid = [ReviewSample {
            correction_px: Some([1.5, 1.5]),
            ..row(
                100,
                Observation::Uncertain {
                    candidate_px: [2.5, 2.5],
                    confidence,
                },
            )
        }];
        assert!(matches!(
            review_tracks(100, 100, &[track(7, &invalid)]),
            Err(Error::InvalidRequest)
        ));
    }
    let invalid = [row(
        100,
        Observation::Found {
            center_px: [17., 5.5],
            confidence: 1.,
        },
    )];
    assert!(matches!(
        review_tracks(100, 100, &[track(7, &invalid)]),
        Err(Error::InvalidRequest)
    ));
}

#[test]
fn full_bounds_are_inclusive_and_missing_is_not_a_fabricated_loss() {
    let sample = [row(999_999, Observation::Lost(Loss::Outside))];
    let mut tracks: Vec<_> = (1..=12).map(|id| track(id, &sample)).collect();
    let review = review_tracks(995_904, 999_999, &tracks).unwrap();
    assert_eq!(review.rows().len(), 12 * 4096);
    assert_eq!(review.usable(), 0);
    assert_eq!(review.gaps().len(), 12);
    assert_eq!(review.issues().len(), 12 * 4096);
    assert_eq!(review.next_issue(995_903, u64::MAX), Some((995_904, 1)));
    assert_eq!(review.previous_issue(1_000_000, 0), Some((999_999, 12)));
    assert_eq!(review.at(995_904).unwrap()[0].state(), ReviewState::Missing);
    assert_eq!(review.at(999_999).unwrap()[0].state(), ReviewState::Lost);
    assert!(review.at(i32::MIN).is_none());
    assert!(review.at(i32::MAX).is_none());
    tracks.push(track(13, &sample));
    assert!(matches!(
        review_tracks(995_904, 999_999, &tracks),
        Err(Error::InvalidRequest)
    ));
    assert!(matches!(
        review_tracks(0, 0, &[]),
        Err(Error::InvalidRequest)
    ));
    assert!(matches!(
        review_tracks(0, 0, &[track(7, &[])]),
        Err(Error::InvalidRequest)
    ));
    for extent in [[0, 1], [1, 4097]] {
        let invalid = ReviewTrack {
            extent,
            ..track(1, &sample)
        };
        assert!(matches!(
            review_tracks(999_999, 999_999, &[invalid]),
            Err(Error::InvalidRequest)
        ));
    }
}
