//! Absolute animation time and parameter sampling through the facade.
use fluxen::algorithms::animation::{Keyframe, remap, sample};

#[test]
fn validate_curves_without_selecting_a_frame() {
    use fluxen::algorithms::animation::{MAX_KEYS, validate_keys};

    assert_eq!(MAX_KEYS, 4096);
    let first = Keyframe {
        frame: 0,
        value: -0.,
    };
    let last = Keyframe {
        frame: 999_999,
        value: f32::MAX,
    };
    assert!(validate_keys(&[last]));
    assert!(validate_keys(&[first, last]));
    assert!(!validate_keys(&[]));
    assert!(!validate_keys(&[last, first]));
    assert!(!validate_keys(&[first, first]));
    for frame in [-1, 1_000_000] {
        assert!(!validate_keys(&[Keyframe { frame, ..first }]));
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(!validate_keys(&[first, Keyframe { value, ..last }]));
    }
    let mut keys: Vec<_> = (0..4096).map(|frame| Keyframe { frame, ..first }).collect();
    assert!(validate_keys(&keys));
    keys.push(last);
    assert!(!validate_keys(&keys));
}

#[test]
fn nonuniform_scalar_keys_hold_endpoints_and_support_random_access() {
    let keys = [
        Keyframe {
            frame: 7,
            value: -1.,
        },
        Keyframe {
            frame: 11,
            value: 3.,
        },
        Keyframe {
            frame: 19,
            value: 7.,
        },
    ];
    for (frame, expected) in [
        (19, 7.),
        (9, 1.),
        (0, -1.),
        (14, 4.5),
        (11, 3.),
        (999999, 7.),
    ] {
        assert_eq!(sample(&keys, frame), Some(expected), "frame {frame}");
    }
    assert_eq!(sample(&keys[1..2], 0), Some(3.));
    let zero = Keyframe {
        frame: 8,
        value: -0.,
    };
    assert_eq!(
        sample(&[keys[0], zero], 8).unwrap().to_bits(),
        (-0.0_f32).to_bits()
    );
    let extreme = [
        Keyframe {
            frame: 0,
            value: -f32::MAX,
        },
        Keyframe {
            frame: 2,
            value: f32::MAX,
        },
    ];
    assert_eq!(sample(&extreme, 1), Some(0.));
}

#[test]
fn invalid_keys_and_frames_fail_even_outside_the_sample_interval() {
    let key = Keyframe {
        frame: 10,
        value: 0.,
    };
    assert_eq!(sample(&[], 0), None);
    assert_eq!(sample(&[key, key], 0), None);
    assert_eq!(sample(&[key, Keyframe { frame: 9, ..key }], 0), None);
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(sample(&[key, Keyframe { frame: 20, value }], 0), None);
    }
    for frame in [-1, 1_000_000] {
        assert_eq!(sample(&[key], frame), None);
        assert_eq!(sample(&[Keyframe { frame, ..key }], 0), None);
    }
    let mut keys: Vec<_> = (0..4096).map(|frame| Keyframe { frame, ..key }).collect();
    assert_eq!(sample(&keys, 4095), Some(0.));
    keys.push(Keyframe { frame: 4096, ..key });
    assert_eq!(sample(&keys, 4095), None);
}

#[test]
fn signed_retime_floors_before_offset_and_rejects_invalid_domains() {
    assert_eq!(remap(5, -1, 2, 10), Some(7));
    assert_eq!(remap(5, 3, 2, -2), Some(5));
    assert_eq!(remap(999999, 0, 1, 9), Some(9));
    assert_eq!(remap(999999, i32::MAX, u32::MAX, 0), Some(499999));
    assert_eq!(remap(1, 1, 0, 0), None);
    assert_eq!(remap(0, 1, 1, -1), None);
    assert_eq!(remap(999999, 1, 1, 1), None);
    assert_eq!(remap(999999, i32::MAX, 1, 0), None);
    assert_eq!(remap(-1, 0, 1, 0), None);
    assert_eq!(remap(1_000_000, 0, 1, 0), None);
}

#[test]
fn absolute_time_and_relative_ordinals_have_independent_origins() {
    use fluxen::algorithms::animation::{absolute_pts, relative_index, seconds, source_index};
    for (frame, ticks, index) in [
        (1005, 1_006_005, 4),
        (1001, 1_002_001, 0),
        (1002, 1_003_002, 1),
    ] {
        let pts = absolute_pts(frame, 24_000, 1001);
        assert_eq!(pts, (ticks, 24_000));
        assert_eq!(seconds(pts), Some(ticks as f64 / 24_000.));
        assert_eq!(relative_index(frame, 1001), index);
    }
    assert_eq!(
        absolute_pts(999_999, 1_000_000, 1_000_000),
        (999_999_000_000, 1_000_000)
    );
    assert_eq!(seconds((1, 0)), None);
    assert_eq!(seconds((1001, 24_000)), Some(1001. / 24_000.));
    assert_eq!(relative_index(i32::MAX, i32::MIN), 4_294_967_295);
    assert_eq!(source_index(1005, 1001), Some(4));
    assert_eq!(source_index(1005, 1005), Some(0));
    assert_eq!(source_index(1000, 1001), None);
    assert_eq!(source_index(0, -1), None);
    assert_eq!(source_index(1_000_000, 0), None);
    assert_eq!(source_index(999_999, 0), Some(999_999));
}

#[test]
fn inclusive_frame_count_checks_both_limits() {
    use fluxen::algorithms::animation::frame_count;
    assert_eq!(frame_count(10, 15), Some(6));
    assert_eq!(frame_count(999_999, 999_999), Some(1));
    assert_eq!(frame_count(0, 999_999), Some(1_000_000));
    for (start, end) in [(4, 3), (-1, 1), (0, 1_000_000), (i32::MIN, i32::MAX)] {
        assert_eq!(frame_count(start, end), None);
    }
}

#[test]
fn numbered_tokens_cross_width_boundaries_without_aliases() {
    use fluxen::algorithms::animation::{format_frame_number, parse_frame_number};
    for (frame, token) in [
        (0, "0000"),
        (1, "0001"),
        (9999, "9999"),
        (10000, "10000"),
        (99999, "99999"),
        (100000, "100000"),
        (999999, "999999"),
    ] {
        assert_eq!(format_frame_number(frame).as_deref(), Some(token));
        assert_eq!(parse_frame_number(token), Some(frame));
    }
    for frame in [-1, 1_000_000, i32::MIN, i32::MAX] {
        assert_eq!(format_frame_number(frame), None);
    }
    for token in [
        "",
        "001",
        "00001",
        "000000",
        "1000000",
        "+123",
        "-123",
        " 123",
        "１２３４",
    ] {
        assert_eq!(parse_frame_number(token), None, "{token:?}");
    }
}

#[test]
fn sequence_gaps_and_clip_ranges_preserve_inclusive_boundaries() {
    use fluxen::algorithms::animation::{default_clip_range, first_missing_frame};
    let frames = [1, 1, 2, 4, 5, 7];
    assert_eq!(first_missing_frame(1, 7, frames), Some(3));
    assert_eq!(first_missing_frame(4, 7, frames), Some(6));
    assert_eq!(first_missing_frame(4, 5, frames), None);
    assert_eq!(first_missing_frame(7, 7, frames), None);
    assert_eq!(first_missing_frame(9, 8, frames), None);
    assert_eq!(first_missing_frame(999999, 999999, []), Some(999999));
    assert_eq!(first_missing_frame(i32::MAX, i32::MAX, [i32::MAX]), None);
    for (count, expected) in [
        (0, None),
        (1, Some(1..=1)),
        (999999, Some(1..=999999)),
        (1000000, Some(0..=999999)),
        (1000001, None),
        (u32::MAX, None),
    ] {
        assert_eq!(default_clip_range(count), expected);
    }
}

#[test]
fn fractional_positions_round_offsets_with_later_frame_ties() {
    use fluxen::algorithms::animation::frame_at_fraction;

    for (fraction, expected) in [
        (-1., 17),
        (-0., 17),
        (0.125, 18),
        (0.375, 19),
        (0.5, 19),
        (1., 21),
        (2., 21),
    ] {
        assert_eq!(frame_at_fraction(17, 21, fraction), Some(expected));
    }
    assert_eq!(frame_at_fraction(0, 999_999, 0.5), Some(500_000));
    assert_eq!(frame_at_fraction(999_999, 999_999, 0.75), Some(999_999));
    for fraction in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(frame_at_fraction(17, 21, fraction), None);
    }
    for (start, end) in [(-1, 0), (7, 6), (0, 1_000_000)] {
        assert_eq!(frame_at_fraction(start, end, 0.5), None);
    }
}

#[test]
fn clock_period_and_rate_limits_preserve_rational_input() {
    use fluxen::algorithms::animation::{frame_period, rate_in_range};
    use std::time::Duration;

    assert_eq!(
        frame_period(24_000, 1001),
        Some(Duration::from_nanos(41_708_333)),
    );
    assert_eq!(
        frame_period(1, 1_000_000),
        Some(Duration::from_secs(1_000_000)),
    );
    assert_eq!(frame_period(1_000_000, 1), Some(Duration::from_micros(1)));
    assert_eq!(frame_period(u32::MAX, 1), Some(Duration::ZERO));
    assert_eq!(frame_period(0, 1), None);
    assert_eq!(frame_period(1, 0), None);

    for (num, den, expected) in [
        (0, 1, false),
        (1, 0, false),
        (999_999, 1_000_000, false),
        (1_000_000, 1_000_000, true),
        (999_840, 4166, true),
        (999_841, 4166, false),
        (u32::MAX, u32::MAX, true),
        (u32::MAX - 1, u32::MAX, false),
    ] {
        assert_eq!(rate_in_range(num, den, 1..=240), expected);
    }
    assert!(!rate_in_range(1, 1, std::ops::RangeInclusive::new(2, 1)));
}
