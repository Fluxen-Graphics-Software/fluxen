//! Public CPU curve contract, independent of graphics and transport features.
use fluxen::algorithms::animation::{
    Curve, CurveKey, Interpolation, Keyframe, MAX_FRAME, MAX_KEYS, sample,
};

fn key(frame: i32, value: f32, interpolation: Interpolation) -> CurveKey {
    CurveKey {
        frame,
        value,
        interpolation,
    }
}

fn segment(mode: Interpolation) -> [CurveKey; 2] {
    [key(10, 0., mode), key(18, 1., Interpolation::Linear)]
}

#[test]
fn ease_and_hermite_retain_tiny_offsets_at_both_ends() {
    use Interpolation::*;
    // At a turning point both Hermite tangents vanish. The remainder
    // 3r² - 2r³ rounds to 3r² in binary32 at this exact binary offset.
    let r = 2.0_f64.powi(-30);
    let expected = (3. * r * r) as f32;
    for mode in [EaseInOut, Smooth] {
        let keys = [
            key(0, 0., mode),
            key(1, 1., mode),
            key(2, 0., mode),
            key(3, 1., mode),
            key(4, 0., mode),
        ];
        let curve = Curve::new(&keys).unwrap();
        assert_eq!(curve.sample(2. - r), Some(expected), "{mode:?} falling");
        assert_eq!(curve.sample(2. + r), Some(expected), "{mode:?} rising");
    }
    let tiny = 2.0_f64.powi(-60);
    let keys = [key(0, 0., EaseOut), key(1, 1., Linear)];
    assert_eq!(
        Curve::new(&keys).unwrap().sample(tiny),
        Some((2. * tiny) as f32)
    );
    let falling = [key(0, 1., EaseIn), key(3, 0., Linear)];
    let before = 3.0_f64.next_down();
    let fraction = (3. - before) / 3.;
    assert_eq!(
        Curve::new(&falling).unwrap().sample(before),
        Some((2. * fraction) as f32)
    );
}

#[test]
fn smooth_retains_the_cubic_term_at_limited_tangents_in_both_directions() {
    use Interpolation::Smooth;
    // The limited endpoint slope is 3s and the reversal has zero slope.
    // At a distance 2^-52 the sole remaining term s*t^3 is 2^-126.
    let s = 2.0_f32.powi(30);
    let rising = [
        key(0, 5. * s, Smooth),
        key(1, 0., Smooth),
        key(2, s, Smooth),
    ];
    let falling = [
        key(1, s, Smooth),
        key(2, 0., Smooth),
        key(3, 5. * s, Smooth),
    ];
    for (keys, frame) in [(rising, 1.0_f64.next_up()), (falling, 2.0_f64.next_down())] {
        assert_eq!(
            Curve::new(&keys).unwrap().sample(frame),
            Some(f32::MIN_POSITIVE)
        );
    }
}

#[test]
fn linear_preserves_legacy_integer_samples_and_fractional_seeks() {
    assert_eq!(Interpolation::default(), Interpolation::Linear);
    let legacy = [
        Keyframe {
            frame: 0,
            value: -1.,
        },
        Keyframe {
            frame: 3,
            value: 1.,
        },
        Keyframe {
            frame: 8,
            value: -0.,
        },
        Keyframe {
            frame: 11,
            value: f32::MAX,
        },
        Keyframe {
            frame: 16,
            value: -f32::MAX,
        },
    ];
    let keys = legacy.map(|k| key(k.frame, k.value, Interpolation::default()));
    let curve = Curve::new(&keys).unwrap();
    assert_eq!(curve.keys(), &keys);
    for frame in (0..=17).rev().chain(0..=17).chain([MAX_FRAME, 1, 8, 1]) {
        assert_eq!(
            curve.sample(f64::from(frame)).unwrap().to_bits(),
            sample(&legacy, frame).unwrap().to_bits(),
            "frame {frame}"
        );
    }
    assert_eq!(curve.sample(1.).unwrap().to_bits(), 0xbeaa_aaab);
    assert_eq!(curve.sample(1.5), Some(0.));
    assert_eq!(curve.sample(4.25), Some(0.75));
    assert_eq!(curve.sample(13.5), Some(0.));
}

#[test]
fn each_outgoing_mode_owns_only_its_open_interval() {
    use Interpolation::*;
    let keys = [
        key(4, -0., Hold),
        key(6, 8., EaseIn),
        key(10, 0., EaseOut),
        key(12, 8., EaseInOut),
        key(20, 0., Linear),
        key(22, -0., Hold),
    ];
    let curve = Curve::new(&keys).unwrap();
    for (frame, expected) in [
        (19., 0.34375_f32),
        (11.5, 7.5),
        (7., 7.5),
        (5.999, -0.),
        (0., -0.),
        (14., 6.75),
        (10.5, 3.5),
        (8., 6.),
        (21., 0.),
        (999_999., -0.),
        (7., 7.5),
    ] {
        assert_eq!(
            curve.sample(frame).unwrap().to_bits(),
            expected.to_bits(),
            "frame {frame}"
        );
    }
    for k in keys {
        assert_eq!(
            curve.sample(f64::from(k.frame)).unwrap().to_bits(),
            k.value.to_bits()
        );
    }
    let one = [key(18, -0., Smooth)];
    let single = Curve::new(&one).unwrap();
    for frame in [0., 17.25, 18., 18.5, 999_999.] {
        assert_eq!(
            single.sample(frame).unwrap().to_bits(),
            (-0.0_f32).to_bits()
        );
    }
}

#[test]
fn smooth_uses_nonuniform_tangents_and_stops_at_turns_and_plateaus() {
    use Interpolation::Smooth;
    let keys = [key(0, 0., Smooth), key(2, 2., Smooth), key(6, 4., Smooth)];
    let curve = Curve::new(&keys).unwrap();
    // Secants 1 and 1/2 give tangents 7/6, 9/13 and 1/6 per frame.
    // At each midpoint the correction is span * (left - right) / 8.
    assert_eq!(curve.sample(1.), Some(349. / 312.));
    assert_eq!(curve.sample(4.), Some(509. / 156.));
    let turning_keys = [
        key(0, 0., Smooth),
        key(2, 4., Smooth),
        key(4, 0., Smooth),
        key(7, 0., Smooth),
        key(8, -2., Smooth),
    ];
    let turn = Curve::new(&turning_keys).unwrap();
    assert_eq!(turn.sample(1.), Some(3.));
    assert_eq!(turn.sample(3.), Some(2.));
    assert_eq!(turn.sample(5.5), Some(0.));
    for pair in turn.keys().windows(2) {
        let [a, b] = [pair[0], pair[1]];
        let mut previous = a.value;
        for i in 1..=64 {
            let position = f64::from(a.frame) + f64::from(b.frame - a.frame) * f64::from(i) / 64.;
            let value = turn.sample(position).unwrap();
            assert!((a.value.min(b.value)..=a.value.max(b.value)).contains(&value));
            assert!(if a.value <= b.value {
                value >= previous
            } else {
                value <= previous
            });
            previous = value;
        }
    }
    let two = segment(Smooth);
    assert_eq!(Curve::new(&two).unwrap().sample(12.), Some(0.25));
}

#[test]
fn bezier_inverts_time_and_uses_signed_value_delta() {
    use Interpolation::*;
    // For both handle x coordinates zero, time is u cubed.
    // The y coordinates 0 and 1 give 3u² - 2u³.
    let cubic = Bezier {
        out_handle: [0., 0.],
        in_handle: [0., 1.],
    };
    let keys = segment(cubic);
    let curve = Curve::new(&keys).unwrap();
    assert_eq!(curve.sample(10.125), Some(0.15625));
    assert_eq!(curve.sample(11.), Some(0.5));
    assert_eq!(curve.sample(13.375), Some(0.84375));
    let descending_keys = [key(10, 8., cubic), key(18, -4., Linear)];
    let descending = Curve::new(&descending_keys).unwrap();
    assert_eq!(descending.sample(11.), Some(2.));
    assert_eq!(descending.sample(10.125), Some(6.125));
    let reflected_keys = segment(Bezier {
        out_handle: [1., 0.],
        in_handle: [1., 1.],
    });
    let reflected = Curve::new(&reflected_keys).unwrap();
    assert_eq!(reflected.sample(17.), Some(0.5));
    let asymmetric_keys = segment(Bezier {
        out_handle: [0.25, 1.],
        in_handle: [0.5, 0.],
    });
    let asymmetric = Curve::new(&asymmetric_keys).unwrap();
    // At u = 1/4 the Bernstein weights are [27, 27, 9, 1] / 64.
    // This gives time 49/256 and value 28/64.
    assert_eq!(asymmetric.sample(11.53125), Some(0.4375));
    let crossed_y_keys = segment(Bezier {
        out_handle: [0.25, 1.],
        in_handle: [0.75, 0.],
    });
    let crossed_y = Curve::new(&crossed_y_keys).unwrap();
    assert_eq!(crossed_y.sample(14.), Some(0.5));
    // x and y coincide at every parameter, including flat endpoint tangents.
    let diagonal_keys = segment(Bezier {
        out_handle: [0., 0.],
        in_handle: [1., 1.],
    });
    let diagonal = Curve::new(&diagonal_keys).unwrap();
    for frame in [10.25, 11., 13.5, 14., 17.875] {
        assert_eq!(diagonal.sample(frame), Some(((frame - 10.) / 8.) as f32));
    }
}

#[test]
fn bezier_flat_time_endpoints_resolve_small_fractional_offsets() {
    use Interpolation::*;
    let flat = Bezier {
        out_handle: [0., 1.],
        in_handle: [0., 1.],
    };
    let keys = [key(0, 0., flat), key(1, 1., Linear)];
    let curve = Curve::new(&keys).unwrap();
    // x = u³, y = 1 - (1-u)³. The leading term is 3u.
    // For u = 2^-60 and 2^-100, the other terms round away in f32.
    for exponent in [-60, -100] {
        let u = 2.0_f64.powi(exponent);
        assert_eq!(curve.sample(u * u * u), Some((3. * u) as f32));
    }
    let flat = Bezier {
        out_handle: [1., 0.],
        in_handle: [1., 0.],
    };
    let reversed = [key(0, 1., flat), key(1, 0., Linear)];
    let reverse = Curve::new(&reversed).unwrap();
    let u = 2.0_f64.powi(-17);
    let expected = (3. * u - 3. * u * u + u * u * u) as f32;
    assert_eq!(reverse.sample(1. - u * u * u), Some(expected));
}

#[test]
fn all_modes_preserve_extreme_finite_values_and_endpoint_bits() {
    use Interpolation::*;
    for mode in [
        Hold,
        Linear,
        EaseIn,
        EaseOut,
        EaseInOut,
        Smooth,
        Bezier {
            out_handle: [0., 1.],
            in_handle: [1., 0.],
        },
    ] {
        let keys = [key(1, f32::MAX, mode), key(5, -f32::MAX, mode)];
        let curve = Curve::new(&keys).unwrap();
        for frame in [0., 1., 1.25, 2., 3., 4., 4.75, 5., 999_999.] {
            assert!(
                curve.sample(frame).unwrap().is_finite(),
                "{mode:?} at {frame}"
            );
        }
        assert_eq!(curve.sample(1.).unwrap().to_bits(), f32::MAX.to_bits());
        assert_eq!(curve.sample(5.).unwrap().to_bits(), (-f32::MAX).to_bits());
        let zero_keys = [key(1, -0., mode), key(5, 0., mode)];
        let zeros = Curve::new(&zero_keys).unwrap();
        assert_eq!(zeros.sample(1.).unwrap().to_bits(), (-0.0_f32).to_bits());
        assert_eq!(zeros.sample(5.).unwrap().to_bits(), 0.0_f32.to_bits());
    }
}

#[test]
fn validates_the_whole_curve_and_rejects_nonfinite_or_out_of_domain_samples() {
    use Interpolation::*;
    let a = key(0, 0., Linear);
    let b = key(MAX_FRAME, 1., Hold);
    assert!(Curve::new(&[]).is_none());
    assert!(Curve::new(&[a, a]).is_none());
    assert!(Curve::new(&[b, a]).is_none());
    for frame in [i32::MIN, -1, MAX_FRAME + 1, i32::MAX] {
        assert!(Curve::new(&[key(frame, 0., Hold)]).is_none());
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(Curve::new(&[a, key(1, value, Linear)]).is_none());
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 1.01] {
        for (out_handle, in_handle) in [
            ([value, 0.], [1., 1.]),
            ([0., value], [1., 1.]),
            ([0., 0.], [value, 1.]),
            ([0., 0.], [1., value]),
        ] {
            let mode = Bezier {
                out_handle,
                in_handle,
            };
            assert!(Curve::new(&[key(0, 0., mode), b]).is_none());
            assert!(Curve::new(&[a, key(1, 0., mode)]).is_none());
        }
    }
    let reversed = Bezier {
        out_handle: [0.75, 0.],
        in_handle: [0.25, 1.],
    };
    assert!(Curve::new(&[key(0, 0., reversed)]).is_none());
    let valid = [a, b];
    let curve = Curve::new(&valid).unwrap();
    for frame in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.25,
        999_999.25,
    ] {
        assert_eq!(curve.sample(frame), None);
    }
    assert_eq!(curve.sample(-0.), Some(0.));
    assert_eq!(curve.sample(999_999.), Some(1.));
}

#[test]
fn maximum_key_count_supports_repeated_random_access() {
    let mut keys: Vec<_> = (0..MAX_KEYS)
        .map(|i| key(i as i32 * 2, i as f32, Interpolation::Linear))
        .collect();
    keys.push(key(MAX_FRAME, 0., Interpolation::Hold));
    assert!(Curve::new(&keys).is_none());
    let curve = Curve::new(&keys[..MAX_KEYS]).unwrap();
    assert_eq!(curve.keys().len(), MAX_KEYS);
    assert!(std::ptr::eq(curve.keys(), &keys[..MAX_KEYS]));
    for i in 0..MAX_KEYS {
        let index = (i * 2053) % MAX_KEYS;
        assert_eq!(curve.sample((index * 2) as f64), Some(index as f32));
        if index + 1 < MAX_KEYS {
            assert_eq!(
                curve.sample((index * 2) as f64 + 0.5),
                Some(index as f32 + 0.25)
            );
        }
    }
}
