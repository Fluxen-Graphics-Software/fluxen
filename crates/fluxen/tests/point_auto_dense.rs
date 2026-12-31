//! Public dense cohort witness using independently translated opaque landmarks.

use fluxen::algorithms::analysis::{
    AutoTrackBudget, AutoTrackError, AutoTrackRequest, Error, ExpandedAutoTrackError, Frame,
    MAX_DENSE_AUTO_TRACK_POINTS, Observation, RegionError, Settings,
    analyze_dense_auto_tracks_with_budget, valid_dense_auto_centers,
};

const EXTENT: [u32; 2] = [1280, 720];
const FIRST: i32 = 100;
const LAST: i32 = 101;
const POINTS: usize = 320;
const SETTINGS: Settings = Settings {
    template_px: [11, 11],
    radius_px: 16,
    minimum_confidence: 0.9,
};
// 32M scan positions + (1306 self checks + 2 × 320 temporal checks) × 153,065.
const BUDGET: AutoTrackBudget = AutoTrackBudget {
    max_observations: 640,
    max_patch_work: 329_864_490,
};

fn request() -> AutoTrackRequest {
    AutoTrackRequest {
        start: FIRST,
        end: LAST,
        anchor: FIRST,
        count: POINTS..=POINTS,
        bounds: None,
        settings: SETTINGS,
        reciprocal_max_error_px: 1.,
    }
}

fn marks() -> Vec<[u32; 2]> {
    // One independently specified reference center in each occupied cell.
    // The 1280×720 profile samples every fourth position from (21,21).
    let center =
        |cell: u32, cells: u32, length: u32| 21 + ((2 * cell + 1) * length / (2 * cells)) / 4 * 4;
    let mut markers = Vec::new();
    for row in 0..16 {
        for col in 0..24 {
            if (col + 2 * row) % 6 != 0 {
                markers.push([center(col, 24, 1238), center(row, 16, 678)]);
            }
        }
    }
    assert_eq!(markers.len(), POINTS);
    markers
}

fn feature(marker: u32, x: u32, y: u32) -> u8 {
    let mut bits = (marker * 121 + y * 11 + x).wrapping_add(0x7498_b19a);
    bits ^= bits >> 16;
    bits = bits.wrapping_mul(0x7feb_352d);
    bits ^= bits >> 15;
    bits = bits.wrapping_mul(0x846c_a68b);
    (bits ^ (bits >> 16)) as u8
}

fn at(center: [u32; 2], frame: i32) -> [u32; 2] {
    let step = (frame - FIRST) as u32;
    [center[0] + 2 * step, center[1] - step]
}

fn frame(markers: &[[u32; 2]], frame: i32) -> Frame<u64> {
    let [width, height] = EXTENT;
    let mut rgba = vec![0; (width * height * 4) as usize];
    for (id, &marker) in markers.iter().enumerate() {
        let [cx, cy] = at(marker, frame);
        for y in 0..11 {
            for x in 0..11 {
                let offset = (((cy - 5 + y) * width + cx - 5 + x) * 4) as usize;
                let value = feature(id as u32, x, y);
                rgba[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
            }
        }
    }
    Frame {
        width,
        height,
        rgba,
        fingerprint: 730 + frame as u64,
    }
}

#[test]
fn dense_auto_tracks_320_independent_landmarks_with_reciprocal_measurements() {
    let markers = marks();
    let mut loads = Vec::new();
    let result = analyze_dense_auto_tracks_with_budget(
        request(),
        BUDGET,
        |index| {
            loads.push(index);
            Ok(frame(&markers, index))
        },
        || false,
    )
    .unwrap();
    assert_eq!(loads, [FIRST, LAST]);
    assert_eq!(result.centers.len(), POINTS);
    assert!(valid_dense_auto_centers(
        EXTENT,
        [0, 0, EXTENT[0], EXTENT[1]],
        SETTINGS,
        &result.centers,
    ));
    assert!(result.reciprocal_rejections.is_empty());
    for index in [FIRST, LAST] {
        let row = result.tracks.at(index).unwrap();
        assert_eq!(row.frame, index);
        assert_eq!(row.fingerprint, 730 + index as u64);
        assert_eq!(row.points.len(), POINTS);
        for (slot, (&marker, &(id, value))) in markers.iter().zip(&row.points).enumerate() {
            assert_eq!(id, slot as u64 + 1);
            let expected = at(marker, index).map(|coordinate| coordinate as f32 + 0.5);
            if index == FIRST {
                assert_eq!(
                    value,
                    Observation::Anchor {
                        center_px: expected
                    }
                );
                assert_eq!(result.centers[slot], expected);
            } else {
                let Observation::Found {
                    center_px,
                    confidence,
                } = value
                else {
                    panic!("marker {id} was not accepted: {value:?}");
                };
                assert_eq!(center_px, expected, "marker {id}");
                assert!(confidence >= 0.99, "marker {id}: {confidence}");
            }
        }
    }
    let tracks = result.tracks.into_tracks();
    assert_eq!(tracks.len(), POINTS);
    assert!(tracks.iter().all(|(_, track)| track.samples.len() == 2));
}

#[test]
fn dense_auto_checks_budget_limits_and_cancellation_before_io() {
    let forbidden_load = |_| -> Result<Frame<()>, String> { panic!("unexpected frame load") };
    for budget in [
        AutoTrackBudget {
            max_observations: 639,
            ..BUDGET
        },
        AutoTrackBudget {
            max_patch_work: 329_864_489,
            ..BUDGET
        },
    ] {
        let result =
            analyze_dense_auto_tracks_with_budget(request(), budget, forbidden_load, || false);
        assert!(matches!(
            result,
            Err(ExpandedAutoTrackError::BudgetExceeded {
                observations: 640, patch_work: 329_864_490, budget: actual,
            }) if actual == budget
        ));
    }
    let oversized = AutoTrackRequest {
        count: POINTS..=MAX_DENSE_AUTO_TRACK_POINTS + 1,
        ..request()
    };
    assert!(matches!(
        analyze_dense_auto_tracks_with_budget(oversized, BUDGET, forbidden_load, || false),
        Err(ExpandedAutoTrackError::Tracking(AutoTrackError::Analysis(
            Error::InvalidRequest
        )))
    ));
    assert!(matches!(
        analyze_dense_auto_tracks_with_budget(request(), BUDGET, forbidden_load, || true),
        Err(ExpandedAutoTrackError::Tracking(AutoTrackError::Analysis(
            Error::Cancelled
        )))
    ));
}

#[test]
fn dense_auto_rejects_impossible_decoded_packing_without_loading_the_second_frame() {
    let mut loads = Vec::new();
    let result = analyze_dense_auto_tracks_with_budget(
        request(),
        BUDGET,
        |index| {
            loads.push(index);
            Ok(Frame {
                width: 640,
                height: 480,
                rgba: vec![0; 640 * 480 * 4],
                fingerprint: (),
            })
        },
        || false,
    );
    assert_eq!(loads, [FIRST]);
    assert!(matches!(
        result,
        Err(ExpandedAutoTrackError::Tracking(AutoTrackError::Proposal(
            RegionError::InsufficientFeatures
        )))
    ));
}
