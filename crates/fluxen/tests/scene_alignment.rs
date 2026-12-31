//! Independent public alignment and camera projection checks.
use fluxen::algorithms::scene::{
    Camera, Point, Solution,
    alignment::{Alignment, AlignmentError},
};

const IDS: [u64; 3] = [91, 17, 43];
type V = [f64; 3];

fn solution() -> Solution {
    Solution {
        position_m: [0.5, 0., 0.],
        rotation_deg: [5., -12., 9.],
        points: [
            (17, [1., 0., -5.]),
            (43, [1., -1., -8.]),
            (91, [1., -2., -5.]),
        ]
        .into_iter()
        .map(|(id, world_m)| Point {
            id,
            world_m,
            error_px: 0.1,
            inlier: true,
        })
        .collect(),
        untriangulated_ids: vec![112],
    }
}

fn close(a: V, b: V, tolerance: f64) {
    for (x, y) in a.into_iter().zip(b) {
        assert!((x - y).abs() <= tolerance, "{a:?} vs {b:?}");
    }
}

// Test-only camera basis and independent pinhole projection.
fn view(position: V, degrees: V, point: V) -> V {
    let [x, y, z] = degrees.map(f64::to_radians);
    let (sx, cx) = x.sin_cos();
    let (sy, cy) = y.sin_cos();
    let (sz, cz) = z.sin_cos();
    let axes = [
        [cz * cy, sz * cy, -sy],
        [cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx],
        [cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx],
    ];
    let local = axes.map(|axis| {
        (0..3)
            .map(|i| axis[i] * (point[i] - position[i]))
            .sum::<f64>()
    });
    assert!(local[2] < 0.);
    [
        480. - 720. * local[0] / local[2],
        270. + 720. * local[1] / local[2],
        -local[2],
    ]
}

#[test]
fn ordered_ids_define_a_right_handed_floor_and_explicit_scale() {
    let raw = solution();
    let aligned = Alignment::new(&raw, IDS, Some(4.)).unwrap();
    assert_eq!(aligned.scale(), 2.);
    assert_eq!(aligned.point([1., -2., -5.]).unwrap(), [0.; 3]);
    assert_eq!(aligned.point([1., 0., -5.]).unwrap(), [4., 0., 0.]);
    assert_eq!(aligned.point([1., -1., -8.]).unwrap(), [2., 0., -6.]);
    assert_eq!(aligned.point([3., 0., -9.]).unwrap(), [4., -4., -8.]);
    assert_eq!(
        aligned.inverse_point([4., -4., -8.]).unwrap(),
        [3., 0., -9.]
    );
    assert_eq!(aligned.direction([-1., 0., 0.]).unwrap(), [0., 1., 0.]);
    assert_eq!(
        aligned.inverse_direction([0., 0., -3.]).unwrap(),
        [0., 0., -3.]
    );
    let metric = Alignment::new(&raw, IDS, None).unwrap();
    assert_eq!(metric.scale(), 1.);
    assert_eq!(metric.point([1., 0., -5.]).unwrap(), [2., 0., 0.]);
}

#[test]
fn tilted_floor_and_pole_poses_keep_held_out_raster_coordinates() {
    let mut raw = solution();
    raw.points[0].world_m = [3., -1., -6.];
    raw.points[1].world_m = [0., -1., -8.];
    let map = Alignment::new(&raw, IDS, Some(3.)).unwrap();
    let floor = map.point(raw.points[1].world_m).unwrap();
    assert!(floor[1].abs() < 1e-12 && floor[2] < 0.);
    for rotation in [
        [5., -12., 9.],
        [0., 0., 0.],
        [17., 90., 31.],
        [5., -90., -23.],
    ] {
        let position = raw.position_m;
        let (p, r) = map.pose(position, rotation).unwrap();
        let (back_p, back_r) = map.inverse_pose(p, r).unwrap();
        close(back_p, position, 1e-12);
        let point = match rotation[1] {
            90. => [-6., 0.2, -1.],
            -90. => [6., 0.2, -1.],
            _ => [0.75, 0.4, -7.],
        };
        let before = view(position, rotation, point);
        let after = view(p, r, map.point(point).unwrap());
        let restored = view(back_p, back_r, point);
        for axis in 0..2 {
            assert!(
                (after[axis] - before[axis]).abs() <= 1e-7,
                "{before:?} -> {after:?}"
            );
            assert!(
                (restored[axis] - before[axis]).abs() <= 1e-7,
                "{before:?} -> {restored:?}"
            );
        }
        assert!((after[2] - before[2] * map.scale()).abs() <= 1e-12);
        assert!((restored[2] - before[2]).abs() <= 1e-12);
    }
}

#[test]
fn camera_conversion_preserves_optics_and_scales_clipping() {
    let map = Alignment::new(&solution(), IDS, Some(4.)).unwrap();
    let camera = Camera {
        position_m: [0.; 3],
        rotation_deg: [0.; 3],
        aperture_mm: 36.,
        focal_mm: 27.,
        near_m: 0.25,
        far_m: 100.,
    };
    let aligned = map.camera(camera).unwrap();
    assert_eq!(aligned.position_m, [4., 2., 10.]);
    assert_eq!(aligned.rotation_deg, [0., 0., -90.]);
    assert_eq!((aligned.near_m, aligned.far_m), (0.5, 200.));
    assert_eq!((aligned.aperture_mm, aligned.focal_mm), (36., 27.));
    let back = map.inverse_camera(aligned).unwrap();
    assert_eq!(back.position_m, camera.position_m);
    assert_eq!(back.rotation_deg, camera.rotation_deg);
    assert_eq!((back.near_m, back.far_m), (camera.near_m, camera.far_m));
    assert!(matches!(
        map.camera(Camera {
            far_m: 100000.,
            ..camera
        }),
        Err(AlignmentError::OutsideRange)
    ));
    assert!(matches!(
        map.camera(Camera {
            position_m: [0., 0., 10000.],
            ..camera
        }),
        Err(AlignmentError::OutsideRange)
    ));
    let smaller = Alignment::new(&solution(), IDS, Some(1.)).unwrap();
    assert!(matches!(
        smaller.camera(Camera {
            near_m: 0.001,
            ..camera
        }),
        Err(AlignmentError::OutsideRange)
    ));
    assert!(matches!(
        map.camera(Camera {
            rotation_deg: [0., 361., 0.],
            ..camera
        }),
        Err(AlignmentError::Invalid)
    ));
    assert_eq!(
        map.pose([0.; 3], [0., f64::INFINITY, 0.]),
        Err(AlignmentError::Invalid)
    );
    assert!(map.direction([f64::NAN, 0., 1.]).is_err());
    assert!(map.point([f64::MAX, 0., 0.]).is_err());
}

#[test]
fn invalid_or_stale_measurements_never_supply_a_frame() {
    let raw = solution();
    let map = Alignment::new(&raw, IDS, None).unwrap();
    assert!(map.validate(&raw).is_ok());
    for ids in [[91, 17, 17], [91, 17, 112], [91, 17, 0]] {
        assert!(Alignment::new(&raw, ids, None).is_err());
    }
    for meters in [0., -1., f64::NAN, f64::INFINITY, f64::MIN_POSITIVE / 4.] {
        assert!(Alignment::new(&raw, IDS, Some(meters)).is_err());
    }
    let mut changed = raw.clone();
    changed.position_m[0] += 0.5;
    assert_eq!(map.validate(&changed), Err(AlignmentError::Stale));
    changed = raw.clone();
    changed.rotation_deg[2] += 1.;
    assert_eq!(map.validate(&changed), Err(AlignmentError::Stale));
    changed = raw.clone();
    changed.points[0].error_px += 0.1;
    assert_eq!(map.validate(&changed), Err(AlignmentError::Stale));
    changed = raw.clone();
    changed.points[0].world_m[1] += 0.5;
    assert_eq!(map.validate(&changed), Err(AlignmentError::Stale));
    changed.points[0].inlier = false;
    assert!(map.validate(&changed).is_err());
    changed = raw.clone();
    changed.points.push(raw.points[0].clone());
    assert!(Alignment::new(&changed, IDS, None).is_err());
    changed = raw.clone();
    changed.points[1].error_px = f64::NAN;
    assert!(Alignment::new(&changed, IDS, None).is_err());
    changed = raw.clone();
    changed.points[1].world_m = [1., -1., -5.];
    assert!(Alignment::new(&changed, IDS, None).is_err());
    changed.points[1].world_m = [1., -1., -5.00001];
    assert!(Alignment::new(&changed, IDS, None).is_err());
    changed.points[1].world_m = [1., -1., f64::INFINITY];
    assert!(Alignment::new(&changed, IDS, None).is_err());
}

#[test]
fn rejects_subnormal_arms_before_constructing_a_non_unit_basis() {
    let mut raw = solution();
    let smallest = f64::from_bits(1);
    raw.points[2].world_m = [0., 0., -5.];
    raw.points[0].world_m = [smallest, smallest, -5.];
    raw.points[1].world_m = [0., 8. * smallest, -5.];
    assert!(matches!(
        Alignment::new(&raw, IDS, None),
        Err(AlignmentError::Degenerate)
    ));
}

#[test]
fn shorter_arm_limit_is_inclusive() {
    let mut raw = solution();
    raw.points[2].world_m = [0., 0., -5.];
    raw.points[1].world_m = [0., 0., -6.];
    raw.points[0].world_m = [1e-6, 0., -5.];
    assert!(matches!(
        Alignment::new(&raw, IDS, None),
        Err(AlignmentError::Degenerate)
    ));
    raw.points[0].world_m = [1.01e-6, 0., -5.];
    let map = Alignment::new(&raw, IDS, Some(1.)).unwrap();
    close(
        map.point(raw.points[0].world_m).unwrap(),
        [1., 0., 0.],
        1e-12,
    );
}
