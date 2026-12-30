//! Public diagnostic consumer using supplied poses and sparse observations.
use fluxen::algorithms::scene::{
    ViewPoint,
    diagnostics::{DiagnosticError, FrameSample, Observation, PoseStatus, Status, diagnose},
    locate,
};

const EXTENT: [u32; 2] = [640, 480];
const FOCAL: f64 = 100.;
const IDENTITY: ([f64; 3], [f64; 3]) = ([0.; 3], [0.; 3]);

fn observed(id: u64, world_m: [f64; 3], pixel: [f64; 2]) -> Observation {
    Observation {
        id,
        world_m: Some(world_m),
        pixel: Some(pixel),
    }
}

fn frame<'a>(frame: i32, observations: &'a [Observation]) -> FrameSample<'a> {
    FrameSample {
        frame,
        pose: Some(IDENTITY),
        observations,
    }
}

#[test]
fn measured_minus_projected_uses_right_and_down_pixel_axes() {
    let points = [
        observed(94, [1., 1., -2.], [373., 186.]),
        observed(6, [-1., -1., -2.], [267., 294.]),
        observed(u64::MAX, [0., 0., -3.], [320., 240.]),
    ];
    let rows = diagnose(&[frame(7, &points)], EXTENT, FOCAL).unwrap();
    assert_eq!(rows[0].frame, 7);
    assert_eq!(rows[0].pose_status, PoseStatus::Available);
    for (row, (id, projected, delta, error)) in rows[0].samples.iter().zip([
        (94, [370., 190.], [3., -4.], 5.),
        (6, [270., 290.], [-3., 4.], 5.),
        (u64::MAX, [320., 240.], [0., 0.], 0.),
    ]) {
        assert_eq!(row.id, id);
        assert_eq!(row.status, Status::Measured);
        assert_eq!(row.projected_px, Some(projected));
        assert_eq!(row.residual_px, Some(delta));
        assert_eq!(row.error_px, Some(error));
    }
}

#[test]
fn frame_order_pose_gaps_and_quarter_turns_are_preserved() {
    let points = [observed(7, [-2., 0., 5.], [296., 217.])];
    let frames = [
        FrameSample {
            pose: Some(([2., -1., 4.], [0., 90., 0.])),
            ..frame(999_999, &points)
        },
        FrameSample {
            pose: None,
            ..frame(9, &points)
        },
        FrameSample {
            pose: Some(([f64::NAN, 0., 0.], [0.; 3])),
            ..frame(3, &points)
        },
        FrameSample {
            pose: None,
            ..frame(0, &[])
        },
    ];
    let rows = diagnose(&frames, EXTENT, FOCAL).unwrap();
    assert_eq!(
        rows.iter().map(|r| r.frame).collect::<Vec<_>>(),
        [999_999, 9, 3, 0]
    );
    assert_eq!(rows[0].samples[0].projected_px, Some([295., 215.]));
    assert_eq!(rows[0].samples[0].residual_px, Some([1., 2.]));
    assert_eq!(rows[1].pose_status, PoseStatus::Missing);
    assert_eq!(rows[1].samples[0].status, Status::MissingPose);
    assert_eq!(rows[2].pose_status, PoseStatus::Invalid);
    assert_eq!(rows[2].samples[0].status, Status::InvalidPose);
    assert_eq!(rows[3].pose_status, PoseStatus::Missing);
    assert!(rows[3].samples.is_empty());
    for row in &rows[1..3] {
        assert_eq!(row.samples[0].projected_px, None);
        assert_eq!(row.samples[0].error_px, None);
    }
}

#[test]
fn missing_invalid_and_offscreen_measurements_keep_their_identity() {
    let valid = observed(0, [0., 0., -2.], [320., 240.]);
    let points = [
        Observation {
            id: 1,
            world_m: None,
            ..valid
        },
        Observation {
            id: 2,
            pixel: None,
            ..valid
        },
        observed(3, [f64::NAN, 0., -2.], [320., 240.]),
        observed(4, [0., 0., -2.], [640., 120.]),
        observed(5, [0., 0., -2.], [f64::NAN, 120.]),
        observed(6, [0., 0., 0.], [0., 0.]),
        observed(7, [0., 0., 1.], [0., 0.]),
        observed(8, [3.2, 0., -1.], [320., 240.]),
        observed(9, [-3.2, 2.4, -1.], [0., 0.]),
        observed(10, [f64::MAX, 0., -1.], [0., 0.]),
        observed(11, [0., 0., -2.], [-1., 0.]),
        valid,
    ];
    let rows = diagnose(&[frame(1, &points)], EXTENT, FOCAL).unwrap();
    let samples = &rows[0].samples;
    assert_eq!(samples.len(), 12);
    for (row, expected) in samples.iter().zip([
        Status::MissingWorld,
        Status::MissingMeasurement,
        Status::InvalidWorld,
        Status::InvalidMeasurement,
        Status::InvalidMeasurement,
        Status::BehindCamera,
        Status::BehindCamera,
        Status::OutsideRaster,
        Status::Measured,
        Status::NonFiniteProjection,
        Status::InvalidMeasurement,
        Status::Measured,
    ]) {
        assert_eq!(row.status, expected, "ID {}", row.id);
    }
    assert_eq!(samples[1].projected_px, Some([320., 240.]));
    assert_eq!(samples[1].residual_px, None);
    assert_eq!(samples[3].projected_px, Some([320., 240.]));
    assert_eq!(samples[3].error_px, None);
    assert_eq!(samples[7].projected_px, Some([640., 240.]));
    assert_eq!(samples[7].residual_px, Some([-320., 0.]));
    assert_eq!(samples[8].projected_px, Some([0., 0.]));
    assert_eq!(samples[9].projected_px, None);
}

#[test]
fn calibrated_odd_extent_and_large_center_use_binary64_pose_components() {
    let observations = [observed(5, [16_777_218., 0.5, -2.], [4.5, 2.5])];
    let view = FrameSample {
        pose: Some(([16_777_217., 0., 0.], [0.; 3])),
        ..frame(6, &observations)
    };
    let rows = diagnose(&[view], [5, 7], 4.).unwrap();
    assert_eq!(rows[0].samples[0].projected_px, Some([4.5, 2.5]));
    assert_eq!(rows[0].samples[0].error_px, Some(0.));
}

#[test]
fn numeric_extremes_and_duplicate_positions_do_not_filter_track_ids() {
    let points = [
        observed(1, [1., 0., -2.], [320., 290.]),
        observed(2, [1., 0., -2.], [320., 290.]),
    ];
    let quarter = FrameSample {
        pose: Some(([0.; 3], [0., 0., 90.])),
        ..frame(7, &points)
    };
    let invalid = FrameSample {
        pose: Some(([0.; 3], [0., 361., 0.])),
        ..frame(8, &points)
    };
    let rows = diagnose(&[quarter, invalid, quarter], EXTENT, FOCAL).unwrap();
    assert_eq!(rows[0], rows[2]);
    assert_eq!(rows[0].samples[0].projected_px, Some([320., 290.]));
    assert_eq!(rows[0].samples[1].id, 2);
    assert_eq!(rows[1].pose_status, PoseStatus::Invalid);
    let tiny = [observed(0, [1., 0., -f64::from_bits(1)], [0., 0.])];
    let result = diagnose(&[frame(0, &tiny)], EXTENT, FOCAL).unwrap();
    assert_eq!(result[0].samples[0].status, Status::NonFiniteProjection);
}

#[test]
fn located_pose_evaluates_a_held_out_measurement_without_refitting() {
    // Independent observations in a centered camera at [1, -1, 0].
    let landmarks = [
        ([-1., 1., -4.], [270., 190.]),
        ([3., 0., -5.], [360., 220.]),
        ([1., -3., -8.], [320., 265.]),
        ([4., 2., -6.], [370., 190.]),
        ([-2., -2., -5.], [260., 260.]),
        ([2., 3., -8.], [332.5, 190.]),
        ([0., -1., -10.], [310., 240.]),
        ([3., -3., -4.], [370., 290.]),
    ];
    let points: Vec<_> = landmarks
        .into_iter()
        .enumerate()
        .map(|(index, (world_m, pixel))| ViewPoint {
            id: index as u64 + 1,
            world_m,
            pixel,
        })
        .collect();
    let pose = locate(&points, EXTENT, FOCAL, 0.5).unwrap();
    let held_out = [observed(93, [2., 0., -4.], [348., 211.])];
    let view = FrameSample {
        pose: Some(pose),
        ..frame(72, &held_out)
    };
    let rows = diagnose(&[view], EXTENT, FOCAL).unwrap();
    let result = &rows[0].samples[0];
    let residual = result.residual_px.unwrap();
    assert!((residual[0] - 3.).abs() < 1e-5);
    assert!((residual[1] + 4.).abs() < 1e-5);
    assert!((result.error_px.unwrap() - 5.).abs() < 1e-5);
}

#[test]
fn invalid_batch_structure_returns_no_partial_result() {
    let points = [observed(4, [0., 0., -1.], [320., 240.])];
    let valid = frame(0, &points);
    let full_batch = vec![valid; 4096];
    assert_eq!(diagnose(&full_batch, EXTENT, FOCAL).unwrap().len(), 4096);
    assert_eq!(
        diagnose(&vec![valid; 4097], EXTENT, FOCAL),
        Err(DiagnosticError::Frame)
    );
    for size in [[0, 1], [1, 0], [4097, 1], [1, 4097]] {
        assert_eq!(
            diagnose(&[valid], size, FOCAL),
            Err(DiagnosticError::Calibration)
        );
    }
    for focal in [f64::NAN, f64::INFINITY, 0., -1.] {
        assert_eq!(
            diagnose(&[valid], EXTENT, focal),
            Err(DiagnosticError::Calibration)
        );
    }
    for invalid in [-1, 1_000_000] {
        assert_eq!(
            diagnose(&[valid, frame(invalid, &points)], EXTENT, FOCAL),
            Err(DiagnosticError::Frame)
        );
    }
    let duplicate = [points[0], points[0]];
    assert_eq!(
        diagnose(&[valid, frame(1, &duplicate)], EXTENT, FOCAL),
        Err(DiagnosticError::DuplicateId)
    );
    let too_many = [points[0]; 13];
    assert_eq!(
        diagnose(&[frame(0, &too_many)], EXTENT, FOCAL),
        Err(DiagnosticError::ObservationCount)
    );
    assert!(diagnose(&[], EXTENT, FOCAL).unwrap().is_empty());
    assert!(diagnose(&[frame(0, &[])], [4096, 4096], FOCAL).is_ok());
}
