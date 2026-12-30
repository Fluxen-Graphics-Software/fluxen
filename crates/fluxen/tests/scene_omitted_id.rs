//! A single bearing without parallax must not acquire a fabricated depth.
use fluxen::algorithms::scene::{Pair, solve};

#[test]
fn parallel_bearing_has_an_id_but_no_triangulated_point() {
    // Camera B is one meter to the right and rolled +90 degrees.
    // A point at depth d moves by 600/d pixels before the roll.
    // Each row is (reference x, reference y, disparity in pixels).
    let finite = [
        (230.0, 195.0, 120.0),
        (475.0, 151.0, 75.0),
        (647.0, 391.0, 100.0),
        (274.0, 478.0, 60.0),
        (526.0, 354.0, 50.0),
        (328.0, 116.0, 150.0),
        (603.0, 240.0, 60.0),
        (450.0, 440.0, 100.0),
        (221.0, 320.0, 75.0),
        (563.0, 185.0, 120.0),
        (380.0, 390.0, 50.0),
    ];
    let mut pairs: Vec<_> = finite
        .into_iter()
        .enumerate()
        .map(|(index, (x, y, disparity))| Pair {
            id: 100 + index as u64,
            first: [x, y],
            second: [400.0 - (y - 300.0), 300.0 + (x - 400.0) - disparity],
        })
        .collect();

    // The same world direction projects to both pixels. Translation has
    // no effect on that bearing, so the rays cannot intersect at finite depth.
    let parallel_id = 7;
    pairs.insert(
        4,
        Pair {
            id: parallel_id,
            first: [500.0, 240.0],
            second: [460.0, 400.0],
        },
    );

    let solution = solve(&pairs, [800, 600], 600.0, 1.0, 0.5).unwrap();
    assert_eq!(solution.untriangulated_ids, [parallel_id]);
    assert_eq!(solution.points.len(), finite.len());
    for (index, point) in solution.points.iter().enumerate() {
        assert_eq!(point.id, 100 + index as u64);
        assert!(point.inlier, "finite track {} was rejected", point.id);
        assert!(point.error_px < 0.001, "track {} residual", point.id);
        let expected_depth = 600.0 / finite[index].2;
        assert!(
            (point.world_m[2] + expected_depth).abs() < 0.001,
            "track {} depth",
            point.id
        );
    }
    for (actual, expected) in solution.position_m.into_iter().zip([1.0, 0.0, 0.0]) {
        assert!((actual - expected).abs() < 0.0001, "camera center");
    }
    for (actual, expected) in solution.rotation_deg.into_iter().zip([0.0, 0.0, 90.0]) {
        assert!((actual - expected).abs() < 0.001, "camera rotation");
    }
}
