//! Public curve edits operate on immutable snapshots of authored keys.
use fluxen::algorithms::animation::{
    BezierHandle, Curve, CurveKey, EditError, Interpolation, KeySelection, MAX_FRAME, MAX_KEYS,
    ValueSelection, bezier_handle_at, delete_keys, insert_key, insert_sampled_key, move_keys,
    movement_bounds, set_interpolation, shift_values, update_key,
};

fn key(frame: i32, value: f32) -> CurveKey {
    CurveKey {
        frame,
        value,
        interpolation: Interpolation::Linear,
    }
}

fn selection<'a>(keys: &'a [CurveKey], indices: &'a [usize]) -> KeySelection<'a> {
    KeySelection { keys, indices }
}

#[test]
fn insertion_samples_original_curve_and_inherits_only_an_existing_left_mode() {
    let mut keys = [key(10, 5.), key(18, 21.)];
    keys[0].interpolation = Interpolation::EaseIn;
    keys[1].interpolation = Interpolation::Hold;
    let edited = insert_sampled_key(&keys, 12).unwrap();
    assert_eq!(
        edited[1],
        CurveKey {
            frame: 12,
            value: 6.,
            interpolation: Interpolation::EaseIn
        }
    );
    assert_eq!(insert_sampled_key(&keys, 0).unwrap()[0], key(0, 5.));
    assert_eq!(
        insert_sampled_key(&keys, 21).unwrap()[2].interpolation,
        Interpolation::Hold
    );
    assert_eq!(insert_sampled_key(&keys, 18), Err(EditError::OccupiedFrame));
    assert_eq!(insert_sampled_key(&[], 13), Err(EditError::InvalidCurve));
    assert_eq!(insert_sampled_key(&keys, -1), Err(EditError::InvalidKey));
}

#[test]
fn bezier_drags_use_authored_axes_and_keep_order_on_falling_and_flat_segments() {
    let mode = Interpolation::Bezier {
        out_handle: [0.25, 0.5],
        in_handle: [0.75, 0.625],
    };
    let a = CurveKey {
        interpolation: mode,
        ..key(8, 4.)
    };
    let b = key(16, -4.);
    assert_eq!(
        bezier_handle_at(a, b, BezierHandle::Out, [19., 2.]),
        Ok(Interpolation::Bezier {
            out_handle: [0.75, 0.25],
            in_handle: [0.75, 0.625]
        })
    );
    assert_eq!(
        bezier_handle_at(a, b, BezierHandle::In, [3., -9.]),
        Ok(Interpolation::Bezier {
            out_handle: [0.25, 0.5],
            in_handle: [0.25, 1.]
        })
    );
    assert_eq!(
        bezier_handle_at(a, key(16, 4.), BezierHandle::In, [12., 2.]),
        Ok(Interpolation::Bezier {
            out_handle: [0.25, 0.5],
            in_handle: [0.5, 0.625]
        })
    );
    for (left, right, destination) in [
        (a, b, [f64::NAN, 1.]),
        (a, a, [9., 3.]),
        (key(8, 2.), b, [10., 1.]),
    ] {
        assert_eq!(
            bezier_handle_at(left, right, BezierHandle::In, destination),
            Err(EditError::InvalidKey)
        );
    }
}

#[test]
fn insert_update_and_delete_preserve_unrelated_keys() {
    let first = key(0, -0.);
    let last = key(MAX_FRAME, f32::MAX);
    let input = [first, last];
    let middle = key(17, 3.);
    let inserted = insert_key(&input, middle).unwrap();
    assert_eq!(inserted, [first, middle, last]);
    assert_eq!(inserted[0].value.to_bits(), (-0.0_f32).to_bits());
    assert_eq!(insert_key(&input, last), Err(EditError::OccupiedFrame));
    assert_eq!(update_key(&input, middle), Err(EditError::MissingFrame));

    let changed = CurveKey {
        interpolation: Interpolation::Hold,
        ..key(17, -8.)
    };
    let updated = update_key(&inserted, changed).unwrap();
    assert_eq!(updated, [first, changed, last]);
    assert_eq!(Curve::new(&updated).unwrap().sample(18.), Some(-8.));
    assert_eq!(
        delete_keys(selection(&updated, &[0, 2])).unwrap(),
        [changed]
    );
    assert_eq!(
        delete_keys(selection(&input, &[0, 1])),
        Err(EditError::LastKey)
    );
    assert_eq!(input, [first, last]);
}

#[test]
fn invalid_input_and_capacity_fail_before_publication() {
    let keys = [key(0, 1.), key(9, 2.)];
    for invalid in [key(-1, 1.), key(MAX_FRAME + 1, 1.), key(3, f32::NAN)] {
        assert_eq!(insert_key(&keys, invalid), Err(EditError::InvalidKey));
    }
    assert_eq!(
        update_key(&keys, key(9, f32::INFINITY)),
        Err(EditError::InvalidKey)
    );
    for invalid in [&[][..], &[keys[0], keys[0]], &[keys[1], keys[0]]] {
        assert_eq!(
            insert_key(invalid, key(3, 0.)),
            Err(EditError::InvalidCurve)
        );
    }
    let full: Vec<_> = (0..MAX_KEYS).map(|i| key(i as i32, 0.)).collect();
    assert!(insert_key(&full, key(MAX_FRAME, 1.)).is_err());
    assert_eq!(update_key(&full, key(0, 1.)).unwrap().len(), MAX_KEYS);
}

#[test]
fn interpolation_is_outgoing_and_survives_a_later_insert() {
    let keys = [key(4, 2.), key(8, 6.), key(12, 0.)];
    let changed = set_interpolation(selection(&keys, &[0, 2]), Interpolation::Hold).unwrap();
    assert_eq!(changed[1], keys[1]);
    let extended = insert_key(&changed, key(16, 8.)).unwrap();
    let curve = Curve::new(&extended).unwrap();
    for (frame, value) in [(6., 2.), (8., 6.), (10., 3.), (14., 0.), (16., 8.)] {
        assert_eq!(curve.sample(frame), Some(value), "frame {frame}");
    }
    let invalid = Interpolation::Bezier {
        out_handle: [0.8, 0.2],
        in_handle: [0.3, 0.7],
    };
    assert_eq!(
        set_interpolation(selection(&keys, &[2]), invalid),
        Err(EditError::InvalidKey)
    );
}

#[test]
fn disjoint_runs_and_channels_share_one_offset() {
    let a = [
        key(2, -1.),
        key(6, 1.),
        key(9, 2.),
        key(15, 3.),
        key(20, 4.),
    ];
    let b = [
        key(10, 1.),
        CurveKey {
            interpolation: Interpolation::Hold,
            ..key(12, -0.)
        },
        key(16, 3.),
    ];
    let channels = [selection(&a, &[0, 1, 3]), selection(&b, &[1])];
    assert_eq!(movement_bounds(&channels[..1]), Ok(-2..=2));
    let bounds = movement_bounds(&channels).unwrap();
    assert_eq!(bounds, -1..=2);
    assert_eq!(20.clamp(*bounds.start(), *bounds.end()), 2);
    let shifted = move_keys(&channels, 2).unwrap();
    assert_eq!(
        shifted[0],
        [key(4, -1.), key(8, 1.), a[2], key(17, 3.), a[4]]
    );
    assert_eq!(shifted[1], [b[0], CurveKey { frame: 14, ..b[1] }, b[2]]);
    assert_eq!(shifted[1][1].value.to_bits(), (-0.0_f32).to_bits());
    assert_eq!(move_keys(&channels, 0).unwrap(), [a.to_vec(), b.to_vec()]);
    assert_eq!(move_keys(&channels, -1).unwrap()[1][1].frame, 11);
    for delta in [-3, -2, 3, 5, i32::MIN, i32::MAX] {
        assert_eq!(move_keys(&channels, delta), Err(EditError::OutsideBounds));
    }
    assert_eq!(a[0].frame, 2);
    assert_eq!(b[1].frame, 12);
}

#[test]
fn adjacent_selected_keys_can_pass_their_old_frames_but_not_fixed_neighbors() {
    let keys = [key(0, 1.), key(3, 2.), key(4, 3.), key(9, 4.)];
    let channels = [selection(&keys, &[1, 2])];
    assert_eq!(movement_bounds(&channels), Ok(-2..=4));
    assert_eq!(
        move_keys(&channels, 4).unwrap()[0],
        [keys[0], key(7, 2.), key(8, 3.), keys[3]]
    );
    for delta in [-4, -3, 5, 6] {
        assert_eq!(move_keys(&channels, delta), Err(EditError::OutsideBounds));
    }
}

#[test]
fn absolute_bounds_include_both_endpoints() {
    let keys = [key(1, 1.), key(MAX_FRAME - 1, 2.)];
    let all = [selection(&keys, &[0, 1])];
    assert_eq!(movement_bounds(&all), Ok(-1..=1));
    assert_eq!(move_keys(&all, -1).unwrap()[0][0].frame, 0);
    assert_eq!(move_keys(&all, 1).unwrap()[0][1].frame, MAX_FRAME);
    for delta in [-2, 2] {
        assert_eq!(move_keys(&all, delta), Err(EditError::OutsideBounds));
    }
    let last = [key(MAX_FRAME, 0.)];
    assert_eq!(
        movement_bounds(&[selection(&last, &[0])]),
        Ok(-MAX_FRAME..=0)
    );
}

#[test]
fn invalid_later_channel_rejects_the_whole_batch_even_at_zero_offset() {
    let keys = [key(1, 0.), key(2, 1.)];
    let first = selection(&keys, &[0]);
    assert_eq!(movement_bounds(&[]), Err(EditError::InvalidSelection));
    for bad in [&[][..], &[0, 0], &[1, 0], &[2], &[usize::MAX]] {
        let invalid = selection(&keys, bad);
        assert_eq!(
            move_keys(&[first, invalid], 0),
            Err(EditError::InvalidSelection)
        );
        assert_eq!(delete_keys(invalid), Err(EditError::InvalidSelection));
    }
    let invalid_curve = [key(5, 0.), key(6, f32::NAN)];
    let channels = [first, selection(&invalid_curve, &[0])];
    assert_eq!(move_keys(&channels, 1), Err(EditError::InvalidCurve));
    assert_eq!(keys, [key(1, 0.), key(2, 1.)]);
}

#[test]
fn value_drag_clamps_once_for_all_selected_keys_and_channels() {
    let a = [key(7, -1.), key(13, 2.), key(20, 3.)];
    let b = [key(3, -0.25), key(5, 0.5)];
    let channels = [
        ValueSelection {
            selection: selection(&a, &[0, 1]),
            limits: -3.0..=3.0,
        },
        ValueSelection {
            selection: selection(&b, &[0]),
            limits: -0.5..=1.0,
        },
    ];
    let up = shift_values(&channels, f64::MAX).unwrap();
    assert_eq!(up[0], [key(7, 0.), key(13, 3.), a[2]]);
    assert_eq!(up[1], [key(3, 0.75), b[1]]);
    let down = shift_values(&channels, -10.).unwrap();
    assert_eq!(down[0], [key(7, -1.25), key(13, 1.75), a[2]]);
    assert_eq!(down[1], [key(3, -0.5), b[1]]);
    assert_eq!(shift_values(&channels, 0.5).unwrap()[1][0], key(3, 0.25));
    for delta in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(shift_values(&channels, delta), Err(EditError::InvalidDelta));
    }
}

#[test]
fn value_drag_validates_every_channel_and_preserves_zero_shift_bits() {
    let keys = [key(3, -0.), key(8, 1.)];
    let selected = selection(&keys, &[0]);
    let locked = ValueSelection {
        selection: selected,
        limits: 0.0..=1.0,
    };
    let result = shift_values(&[locked], -1.).unwrap();
    assert_eq!(result[0][0].value.to_bits(), (-0.0_f32).to_bits());
    for limits in [f32::NAN..=1., 0.0..=f32::INFINITY, 0.0..=0.5] {
        let channels = [
            ValueSelection {
                selection: selected,
                limits: -1.0..=1.0,
            },
            ValueSelection {
                selection: selected,
                limits,
            },
        ];
        assert_eq!(
            shift_values(&channels, 0.5),
            Err(EditError::InvalidValueRange)
        );
    }
    let (low, high) = (1., 0.);
    let reversed = ValueSelection {
        selection: selected,
        limits: low..=high,
    };
    assert_eq!(
        shift_values(&[reversed], 0.),
        Err(EditError::InvalidValueRange)
    );
    assert_eq!(keys[0].value.to_bits(), (-0.0_f32).to_bits());
}

#[test]
fn value_drag_uses_wide_intermediates_across_the_finite_f32_domain() {
    let keys = [key(0, -f32::MAX)];
    let channels = [ValueSelection {
        selection: selection(&keys, &[0]),
        limits: -f32::MAX..=f32::MAX,
    }];
    let result = shift_values(&channels, f64::MAX).unwrap();
    assert_eq!(result[0], [key(0, f32::MAX)]);
}
