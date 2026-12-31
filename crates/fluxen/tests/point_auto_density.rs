//! Public expanded automatic tracking on independently translated sparse features.
use fluxen::algorithms::analysis::{
    AutoTrackBudget, AutoTrackError, AutoTrackRequest, Error, ExpandedAutoTrackError, Frame,
    MAX_EXPANDED_AUTO_TRACK_POINTS, Observation, PointRequest, RegionError, Request, Settings,
    analyze_auto_tracks, analyze_auto_tracks_with_budget, analyze_set, propose_region_with_limits,
    valid_expanded_auto_centers,
};

const WIDTH: u32 = 136;
const HEIGHT: u32 = 112;
const FIRST: i32 = 101;
const ANCHOR: i32 = 102;
const LAST: i32 = 103;
const POINTS: usize = 24;
const SETTINGS: Settings = Settings {
    template_px: [5, 5],
    radius_px: 2,
    minimum_confidence: 0.90,
};
// 32M scan taps + 288 unique self-matches + 2 * 24 * 2 reciprocal searches.
// Each match visits at most 25 * (6 * 6 + 109) patch samples.
const PATCH_WORK: u64 = 33_392_000;

fn request() -> AutoTrackRequest {
    AutoTrackRequest {
        start: FIRST,
        end: LAST,
        anchor: ANCHOR,
        bounds: None,
        count: POINTS..=POINTS,
        settings: SETTINGS,
        reciprocal_max_error_px: 0.5,
    }
}

fn feature_value(id: u32, x: u32, y: u32) -> u8 {
    let mut word = (id * 25 + y * 5 + x).wrapping_add(0x7498_b19a);
    word ^= word >> 16;
    word = word.wrapping_mul(0x7feb_352d);
    word ^= word >> 15;
    word = word.wrapping_mul(0x846c_a68b);
    (word ^ (word >> 16)) as u8
}

fn frame(index: i32) -> Frame<u64> {
    let mut rgba = vec![0; (WIDTH * HEIGHT * 4) as usize];
    for id in 0..POINTS as u32 {
        let left = 12 + 21 * (id % 6) + (index - FIRST) as u32;
        let top = 12 + 24 * (id / 6);
        for y in 0..5 {
            for x in 0..5 {
                let offset = ((top + y) * WIDTH + left + x) as usize * 4;
                let value = feature_value(id, x, y);
                rgba[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
            }
        }
    }
    Frame {
        width: WIDTH,
        height: HEIGHT,
        rgba,
        fingerprint: 400 + index as u64,
    }
}

#[test]
fn expanded_auto_tracks_more_than_twelve_real_templates_then_replays_every_frame() {
    let budget = AutoTrackBudget {
        max_observations: 72,
        max_patch_work: PATCH_WORK,
    };
    let mut loads = Vec::new();
    let batch = analyze_auto_tracks_with_budget(
        request(),
        budget,
        |index| {
            loads.push(index);
            Ok(frame(index))
        },
        || false,
    )
    .unwrap();
    assert_eq!(loads, [ANCHOR, LAST, FIRST]);
    assert_eq!(batch.centers.len(), POINTS);
    let extent = [WIDTH, HEIGHT];
    let bounds = [0, 0, WIDTH, HEIGHT];
    assert!(valid_expanded_auto_centers(
        extent,
        bounds,
        SETTINGS,
        &batch.centers
    ));
    let mut invalid = batch.centers.clone();
    invalid[1] = [invalid[0][0] + 1., invalid[0][1]];
    assert!(!valid_expanded_auto_centers(
        extent, bounds, SETTINGS, &invalid
    ));
    let collinear: Vec<_> = (0..5).map(|i| [14.5 + 10. * i as f32, 14.5]).collect();
    assert!(!valid_expanded_auto_centers(
        extent, bounds, SETTINGS, &collinear
    ));
    assert!(batch.reciprocal_rejections.is_empty());
    for index in FIRST..=LAST {
        let row = batch.tracks.at(index).unwrap();
        assert_eq!(row.fingerprint, 400 + index as u64);
        assert_eq!(row.points.len(), POINTS);
        for (slot, &(id, sample)) in row.points.iter().enumerate() {
            assert_eq!(id, slot as u64 + 1);
            let center = [
                14.5 + (slot % 6) as f32 * 21. + (index - FIRST) as f32,
                14.5 + (slot / 6) as f32 * 24.,
            ];
            if index == ANCHOR {
                assert_eq!(sample, Observation::Anchor { center_px: center });
                assert_eq!(batch.centers[slot], center);
            } else {
                let Observation::Found {
                    center_px,
                    confidence,
                } = sample
                else {
                    panic!("frame {index}, axis slot {slot}: {sample:?}");
                };
                assert_eq!(center_px, center);
                assert!(confidence >= 0.99);
            }
        }
    }
    let tracks = batch.tracks.into_tracks();
    assert_eq!(tracks.len(), POINTS);
    assert!(tracks.iter().all(|(_, track)| track.samples.len() == 3));
}

#[test]
fn expanded_budget_rejects_both_shortfalls_before_the_loader() {
    for budget in [
        AutoTrackBudget {
            max_observations: 71,
            max_patch_work: PATCH_WORK,
        },
        AutoTrackBudget {
            max_observations: 72,
            max_patch_work: PATCH_WORK - 1,
        },
    ] {
        let result = analyze_auto_tracks_with_budget(
            request(),
            budget,
            |_| -> Result<Frame<()>, String> { panic!("budget must precede loading") },
            || false,
        );
        assert!(matches!(
            result,
            Err(ExpandedAutoTrackError::BudgetExceeded {
                observations: 72,
                patch_work: PATCH_WORK,
                budget: actual,
            }) if actual == budget
        ));
    }

    let mut too_many = request();
    too_many.count = 5..=MAX_EXPANDED_AUTO_TRACK_POINTS + 1;
    let result = analyze_auto_tracks_with_budget(
        too_many,
        AutoTrackBudget {
            max_observations: u64::MAX,
            max_patch_work: u64::MAX,
        },
        |_| -> Result<Frame<()>, String> { panic!("count must precede loading") },
        || false,
    );
    assert!(matches!(
        result,
        Err(ExpandedAutoTrackError::Tracking(AutoTrackError::Analysis(
            Error::InvalidRequest
        )))
    ));
}

#[test]
fn guaranteed_anchor_shortfall_rejects_before_loading() {
    let mut impossible = request();
    impossible.count = 13..=32;
    impossible.settings.template_px = [31, 31];
    impossible.settings.radius_px = 64;
    let result = analyze_auto_tracks_with_budget(
        impossible,
        AutoTrackBudget {
            max_observations: u64::MAX,
            max_patch_work: u64::MAX,
        },
        |_| -> Result<Frame<()>, String> {
            panic!("known uniqueness shortfall must precede loading")
        },
        || false,
    );
    assert!(matches!(
        result,
        Err(ExpandedAutoTrackError::InfeasibleAnchorCount {
            minimum: 13,
            maximum_checks: 12,
        }),
    ));
}

#[test]
fn legacy_manual_and_auto_count_contracts_remain_independent() {
    let image = frame(ANCHOR);
    assert_eq!(
        propose_region_with_limits(
            &image.rgba,
            [WIDTH, HEIGHT],
            [0, 0, WIDTH, HEIGHT],
            13..=24,
            SETTINGS,
            || false,
        ),
        Err(RegionError::InvalidSettings)
    );
    let legacy = analyze_auto_tracks(
        request(),
        |_| -> Result<Frame<()>, String> { panic!("legacy automatic limit must precede loading") },
        || false,
    );
    assert!(matches!(
        legacy,
        Err(AutoTrackError::Analysis(Error::InvalidRequest))
    ));
    let points: Vec<_> = (1..=13)
        .map(|id| PointRequest {
            id,
            request: Request {
                start: FIRST,
                end: LAST,
                anchor: ANCHOR,
                center_px: [14.5, 14.5],
                settings: SETTINGS,
            },
        })
        .collect();
    let legacy = analyze_set(
        &points,
        |_| -> Result<Frame<()>, String> { panic!("legacy set limit must precede loading") },
        || false,
    );
    assert!(matches!(legacy, Err(Error::InvalidRequest)));
}

#[test]
fn expanded_auto_rejects_impossible_bounds_before_loading() {
    for bounds in [[8, 5, 8, 19], [1, 2, 4097, 19]] {
        let mut request = request();
        request.bounds = Some(bounds);
        let outcome = analyze_auto_tracks_with_budget(
            request,
            AutoTrackBudget {
                max_observations: u64::MAX,
                max_patch_work: u64::MAX,
            },
            |_| -> Result<Frame<u64>, String> {
                panic!("impossible bounds must not load the anchor")
            },
            || false,
        );
        assert!(matches!(
            outcome,
            Err(ExpandedAutoTrackError::Tracking(AutoTrackError::Proposal(
                RegionError::InvalidRegion
            )))
        ));
    }
}
