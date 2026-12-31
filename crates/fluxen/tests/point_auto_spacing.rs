//! Public dense auto-tracker spacing contract with translated opaque landmarks.
use fluxen::algorithms::analysis::{
    AutoTrackBudget, AutoTrackError, AutoTrackRequest, AutoTrackSpacing, Error,
    ExpandedAutoTrackError, Frame, Observation, RegionError, Settings,
    analyze_dense_auto_tracks_with_budget, analyze_dense_auto_tracks_with_spacing,
    valid_auto_track_spacing, valid_dense_auto_centers, valid_dense_auto_centers_with_spacing,
};

const EXTENT: [u32; 2] = [144, 104];
const FIRST: i32 = 100;
const ANCHOR: i32 = 101;
const LAST: i32 = 102;
const PACKED_BOUNDS: [u32; 4] = [25, 27, 60, 46];
const FULL_BOUNDS: [u32; 4] = [0, 0, EXTENT[0], EXTENT[1]];
const PACKED: [[i32; 2]; 6] = [[30, 30], [42, 30], [54, 30], [30, 42], [42, 42], [54, 42]];
const SPREAD: [[i32; 2]; 6] = [[27, 27], [63, 27], [99, 27], [27, 68], [63, 68], [99, 68]];
const SETTINGS: Settings = Settings {
    template_px: [11, 7],
    radius_px: 16,
    minimum_confidence: 0.9,
};
// 32M scan positions + (2053 uniqueness checks + 24 time checks) × 97,405.
const BUDGET: AutoTrackBudget = AutoTrackBudget {
    max_observations: 18,
    max_patch_work: 234_310_185,
};

fn request(bounds: [u32; 4]) -> AutoTrackRequest {
    AutoTrackRequest {
        start: FIRST,
        end: LAST,
        anchor: ANCHOR,
        bounds: Some(bounds),
        count: 6..=6,
        settings: SETTINGS,
        reciprocal_max_error_px: 1.,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Raster {
    Clean,
    RepeatedAnchors,
    FalseReturn,
}

fn shifted([x, y]: [i32; 2], frame: i32) -> [i32; 2] {
    let step = frame - ANCHOR;
    [x + step * 13, y - step * 2]
}

fn pixel_center(pixel: [i32; 2]) -> [f32; 2] {
    pixel.map(|value| value as f32 + 0.5)
}

fn code(marker: usize, tap: usize) -> u8 {
    if marker == 0 && tap < 2 {
        return [48, 184][tap];
    }
    let mut bits = ((marker * 77 + tap) as u32).wrapping_add(0x17a9_835d);
    bits ^= bits >> 16;
    bits = bits.wrapping_mul(0x7feb_352d);
    bits ^= bits >> 15;
    bits = bits.wrapping_mul(0x846c_a68b);
    [48, 184][((bits ^ (bits >> 16)) & 1) as usize]
}

fn paint(rgba: &mut [u8], [cx, cy]: [i32; 2], marker: usize, decoy: bool) {
    for row in 0..7 {
        for col in 0..11 {
            let tap = row * 11 + col;
            let value = code(marker, tap);
            // Swap one dark and one bright tap. The resulting appearance is
            // similar to the original but an exact decoy wins in reverse.
            let value = if decoy && tap < 2 { 232 - value } else { value };
            let x = cx - 5 + col as i32;
            let y = cy - 3 + row as i32;
            let offset = ((y as u32 * EXTENT[0] + x as u32) * 4) as usize;
            rgba[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
}

fn image(markers: &[[i32; 2]; 6], frame: i32, raster: Raster) -> Frame<i32> {
    let [width, height] = EXTENT;
    let mut rgba = vec![0; (width * height * 4) as usize];
    for (index, &center) in markers.iter().enumerate() {
        let pattern = if raster == Raster::RepeatedAnchors && index == 1 {
            0
        } else {
            index
        };
        let decoy = raster == Raster::FalseReturn && frame == LAST && index == 0;
        paint(&mut rgba, shifted(center, frame), pattern, decoy);
    }
    if raster == Raster::FalseReturn && frame == ANCHOR {
        paint(&mut rgba, [30, 16], 0, true);
    }
    Frame {
        width,
        height,
        rgba,
        fingerprint: 700 + frame,
    }
}

#[test]
fn dense_spacing_changes_packing_without_changing_frame_order_or_motion() {
    let mut loads = Vec::new();
    let rejected = analyze_dense_auto_tracks_with_spacing(
        request(PACKED_BOUNDS),
        BUDGET,
        AutoTrackSpacing::SearchWindow,
        |frame| {
            loads.push(frame);
            Ok(image(&PACKED, frame, Raster::Clean))
        },
        || false,
    );
    assert!(matches!(
        rejected,
        Err(ExpandedAutoTrackError::Tracking(AutoTrackError::Proposal(
            RegionError::InsufficientFeatures
        )))
    ));
    assert_eq!(loads, [ANCHOR]);

    loads.clear();
    let result = analyze_dense_auto_tracks_with_spacing(
        request(PACKED_BOUNDS),
        BUDGET,
        AutoTrackSpacing::Template,
        |frame| {
            loads.push(frame);
            Ok(image(&PACKED, frame, Raster::Clean))
        },
        || false,
    )
    .unwrap();
    assert_eq!(loads, [ANCHOR, LAST, FIRST]);
    assert_eq!(result.centers, PACKED.map(pixel_center));
    assert!(result.reciprocal_rejections.is_empty());
    for frame in FIRST..=LAST {
        let row = result.tracks.at(frame).unwrap();
        assert_eq!((row.frame, row.fingerprint), (frame, 700 + frame));
        assert_eq!(row.points.len(), PACKED.len());
        for (slot, (&marker, &(id, observation))) in PACKED.iter().zip(&row.points).enumerate() {
            assert_eq!(id, slot as u64 + 1);
            let expected = pixel_center(shifted(marker, frame));
            match observation {
                Observation::Anchor { center_px } if frame == ANCHOR => {
                    assert_eq!(center_px, expected);
                }
                Observation::Found {
                    center_px,
                    confidence,
                } if frame != ANCHOR => {
                    assert_eq!(center_px, expected, "frame {frame}, marker {id}");
                    assert!(confidence >= 0.99, "frame {frame}, marker {id}");
                }
                other => panic!("frame {frame}, marker {id}: unexpected {other:?}"),
            }
        }
    }
}

#[test]
fn dense_spacing_validator_uses_inclusive_chebyshev_separation_for_rectangles() {
    let geometry = |[dx, dy]: [f32; 2]| {
        [
            [35.5, 29.5],
            [35.5 + dx, 29.5 + dy],
            [140.5, 29.5],
            [35.5, 110.5],
            [140.5, 110.5],
        ]
    };
    for template_px in [[11, 7], [7, 11]] {
        let settings = Settings {
            template_px,
            ..SETTINGS
        };
        for (policy, cut) in [
            (AutoTrackSpacing::SearchWindow, 33.),
            (AutoTrackSpacing::Template, 11.),
        ] {
            let valid = |points: [[f32; 2]; 5]| {
                valid_dense_auto_centers_with_spacing(
                    [200, 160],
                    [0, 0, 200, 160],
                    settings,
                    policy,
                    &points,
                )
            };
            assert!(valid(geometry([cut, 0.])), "{template_px:?}, cut={cut}");
            assert!(valid(geometry([0., cut])), "{template_px:?}, cut={cut}");
            assert!(
                !valid(geometry([cut - 1., cut - 1.])),
                "{template_px:?}, cut={cut}"
            );
        }
    }

    let mut centers = PACKED.map(pixel_center);
    assert!(valid_dense_auto_centers_with_spacing(
        EXTENT,
        PACKED_BOUNDS,
        SETTINGS,
        AutoTrackSpacing::Template,
        &centers,
    ));
    assert!(!valid_dense_auto_centers(
        EXTENT,
        PACKED_BOUNDS,
        SETTINGS,
        &centers
    ));
    // It is inside the ROI, but its 11-pixel patch crosses the left edge.
    centers[0][0] = 29.5;
    assert!(!valid_dense_auto_centers_with_spacing(
        EXTENT,
        PACKED_BOUNDS,
        SETTINGS,
        AutoTrackSpacing::Template,
        &centers,
    ));
}

#[test]
fn closer_centers_still_require_search_support_noncollinearity_and_pixel_centers() {
    let valid = |points: &[[f32; 2]]| {
        valid_dense_auto_centers_with_spacing(
            [640, 512],
            [0, 0, 640, 512],
            SETTINGS,
            AutoTrackSpacing::Template,
            points,
        )
    };
    let mut points = SPREAD.map(pixel_center);
    assert!(valid(&points));
    assert!(!valid(&points[..4]));
    points[0][0] = 21.5;
    assert!(valid(&points));
    points[0][0] = 20.5;
    assert!(
        !valid(&points),
        "template fits but left edge of the 16 px search does not"
    );
    points[0][0] = 21.75;
    assert!(!valid(&points));
    let line = [24.5, 48.5, 72.5, 96.5, 120.5].map(|x| [x, 80.5]);
    assert!(!valid(&line));
    let grid: Vec<_> = (0..385)
        .map(|i| [25.5 + 12. * (i % 20) as f32, 25.5 + 12. * (i / 20) as f32])
        .collect();
    assert!(valid(&grid[..384]));
    assert!(!valid(&grid));
}

#[test]
fn dense_spacing_default_matches_the_existing_successful_entry_point() {
    assert!(matches!(
        AutoTrackSpacing::default(),
        AutoTrackSpacing::SearchWindow
    ));
    let load = |frame| Ok(image(&SPREAD, frame, Raster::Clean));
    let legacy =
        analyze_dense_auto_tracks_with_budget(request(FULL_BOUNDS), BUDGET, load, || false)
            .unwrap();
    let explicit = analyze_dense_auto_tracks_with_spacing(
        request(FULL_BOUNDS),
        BUDGET,
        AutoTrackSpacing::SearchWindow,
        load,
        || false,
    )
    .unwrap();
    assert_eq!(legacy.centers, SPREAD.map(pixel_center));
    assert_eq!(explicit.centers, legacy.centers);
    assert_eq!(explicit.reciprocal_rejections, legacy.reciprocal_rejections);
    assert!(valid_dense_auto_centers(
        EXTENT,
        FULL_BOUNDS,
        SETTINGS,
        &legacy.centers
    ));
    assert!(valid_dense_auto_centers_with_spacing(
        EXTENT,
        FULL_BOUNDS,
        SETTINGS,
        AutoTrackSpacing::SearchWindow,
        &legacy.centers,
    ));
    for frame in FIRST..=LAST {
        let before = legacy.tracks.at(frame).unwrap();
        let after = explicit.tracks.at(frame).unwrap();
        assert_eq!(after.frame, before.frame);
        assert_eq!(after.fingerprint, before.fingerprint);
        assert_eq!(after.points, before.points);
    }
}

#[test]
fn dense_template_spacing_retains_unique_and_reciprocal_matching() {
    let mut loads = Vec::new();
    let rejected = analyze_dense_auto_tracks_with_spacing(
        request(PACKED_BOUNDS),
        BUDGET,
        AutoTrackSpacing::Template,
        |frame| {
            loads.push(frame);
            Ok(image(&PACKED, frame, Raster::RepeatedAnchors))
        },
        || false,
    );
    assert!(matches!(
        rejected,
        Err(ExpandedAutoTrackError::Tracking(AutoTrackError::Proposal(
            RegionError::InsufficientFeatures
        )))
    ));
    assert_eq!(loads, [ANCHOR]);

    let result = analyze_dense_auto_tracks_with_spacing(
        request(PACKED_BOUNDS),
        BUDGET,
        AutoTrackSpacing::Template,
        |frame| Ok(image(&PACKED, frame, Raster::FalseReturn)),
        || false,
    )
    .unwrap();
    assert_eq!(result.centers, PACKED.map(pixel_center));
    let [(id, rejected), other @ ..] = &result.tracks.at(LAST).unwrap().points[..] else {
        panic!("missing endpoint observations");
    };
    assert_eq!(*id, 1);
    let Observation::Uncertain {
        candidate_px,
        confidence,
    } = *rejected
    else {
        panic!("false return accepted: {rejected:?}");
    };
    assert!(confidence >= SETTINGS.minimum_confidence);
    let near = |[x, y]: [f32; 2], [a, b]: [f32; 2]| (x - a).hypot(y - b) <= 0.5;
    // The nonidentical appearance permits subpixel refinement. The candidate
    // and exact return decoy remain many pixels from the wrong alternatives.
    assert!(near(candidate_px, pixel_center(shifted(PACKED[0], LAST))));
    assert!(
        other
            .iter()
            .all(|(_, obs)| matches!(obs, Observation::Found { .. }))
    );
    let [rejection] = result.reciprocal_rejections.as_slice() else {
        panic!(
            "expected just one false return: {:?}",
            result.reciprocal_rejections
        );
    };
    assert_eq!((rejection.frame, rejection.id), (LAST, 1));
    assert!(near(rejection.reverse_center_px.unwrap(), [30.5, 16.5]));
}

#[test]
fn dense_spacing_keeps_budget_cancellation_and_roi_admission_bounded() {
    let forbidden_load = |_| -> Result<Frame<i32>, String> { panic!("unexpected frame load") };
    for policy in [AutoTrackSpacing::SearchWindow, AutoTrackSpacing::Template] {
        for budget in [
            AutoTrackBudget {
                max_observations: 17,
                ..BUDGET
            },
            AutoTrackBudget {
                max_patch_work: 234_310_184,
                ..BUDGET
            },
        ] {
            let actual = analyze_dense_auto_tracks_with_spacing(
                request(PACKED_BOUNDS),
                budget,
                policy,
                forbidden_load,
                || false,
            );
            assert!(matches!(
                actual,
                Err(ExpandedAutoTrackError::BudgetExceeded {
                    observations: 18, patch_work: 234_310_185, budget: supplied,
                }) if supplied == budget
            ));
        }

        let result = analyze_dense_auto_tracks_with_spacing(
            request(PACKED_BOUNDS),
            BUDGET,
            policy,
            forbidden_load,
            || true,
        );
        assert!(matches!(
            result,
            Err(ExpandedAutoTrackError::Tracking(AutoTrackError::Analysis(
                Error::Cancelled
            )))
        ));
        let result = analyze_dense_auto_tracks_with_spacing(
            request([60, 27, 25, 46]),
            BUDGET,
            policy,
            forbidden_load,
            || false,
        );
        assert!(matches!(
            result,
            Err(ExpandedAutoTrackError::Tracking(AutoTrackError::Proposal(
                RegionError::InvalidRegion
            )))
        ));
    }

    let cancelled = std::cell::Cell::new(false);
    let result = analyze_dense_auto_tracks_with_spacing(
        request(PACKED_BOUNDS),
        BUDGET,
        AutoTrackSpacing::Template,
        |frame| {
            assert_eq!(frame, ANCHOR);
            assert!(!cancelled.replace(true), "anchor loaded twice");
            Ok(image(&PACKED, frame, Raster::Clean))
        },
        || cancelled.get(),
    );
    assert!(cancelled.get());
    assert!(matches!(
        result,
        Err(ExpandedAutoTrackError::Tracking(AutoTrackError::Analysis(
            Error::Cancelled
        )))
    ));
}

#[test]
fn saved_auto_subset_checks_spacing_after_pruning_down_to_one_anchor() {
    use AutoTrackSpacing::{SearchWindow, Template};
    let settings = Settings {
        template_px: [11, 9],
        radius_px: 16,
        minimum_confidence: 0.9,
    };
    let packed = [[30.5, 24.5], [41.5, 24.5], [52.5, 24.5], [63.5, 24.5]];
    for count in 1..=4 {
        assert!(valid_auto_track_spacing(
            settings,
            Template,
            &packed[..count]
        ));
        assert_eq!(
            valid_auto_track_spacing(settings, SearchWindow, &packed[..count]),
            count == 1
        );
    }
    assert!(!valid_auto_track_spacing(settings, Template, &[]));
    for center in [
        [40.5, 34.5],
        [f32::NAN, 42.5],
        [f32::INFINITY, 30.5],
        [-0.5, 48.5],
        [66., 61.5],
    ] {
        assert!(!valid_auto_track_spacing(
            settings,
            Template,
            &[packed[0], center]
        ));
    }
    assert!(valid_auto_track_spacing(
        settings,
        SearchWindow,
        &[packed[0], packed[3]]
    ));
    let many = (0..385)
        .map(|i| [30.5 + (i % 30) as f32 * 33., 24.5 + (i / 30) as f32 * 33.])
        .collect::<Vec<_>>();
    assert!(valid_auto_track_spacing(
        settings,
        SearchWindow,
        &many[..384]
    ));
    assert!(!valid_auto_track_spacing(settings, SearchWindow, &many));
    assert!(!valid_auto_track_spacing(
        Settings {
            template_px: [0, 11],
            ..settings
        },
        Template,
        &packed
    ));
}
