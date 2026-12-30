//! Public CPU consumer for a calibrated three-view shot and a held-out card.
use fluxen::algorithms::scene::{
    Camera, Card, Pair, RenderSettings, Sampling, Texture, Transform3D, ViewPoint, locate, prepare,
    shade, solve,
};

const EXTENT: [u32; 2] = [1280, 720];
const FOCAL_PX: f64 = 880.0;
const SECOND_CENTER: [f64; 3] = [-0.8, 0.48, 0.36];
const SECOND_ANGLES: [f64; 3] = [2.0, -5.0, 3.0];
const THIRD_CENTER: [f64; 3] = [0.53, -0.33, 0.7];
const THIRD_ANGLES: [f64; 3] = [-4.0, 6.0, -3.0];

// Independent pinhole observations of the signed fixture, in A/B/C order.
// Pixel centers start at (0.5, 0.5). The solver never sees the world truth.
const OBSERVATIONS: [[[f64; 2]; 3]; 12] = [
    [
        [400.00000000, 232.00000000],
        [458.98194790, 336.53360176],
        [440.60706828, 155.26871234],
    ],
    [
        [796.12903226, 430.96774194],
        [807.60151662, 533.39168553],
        [807.86724650, 316.63138378],
    ],
    [
        [596.00000000, 492.00000000],
        [595.60392244, 571.13229245],
        [643.10873297, 390.56877512],
    ],
    [
        [912.67605634, 310.42253521],
        [907.01546164, 417.89352413],
        [925.37447147, 202.58663435],
    ],
    [
        [708.44444444, 213.33333333],
        [707.68347100, 303.47166531],
        [740.87026256, 127.71758160],
    ],
    [
        [381.17647059, 463.52941176],
        [402.26046084, 544.15285693],
        [446.32366546, 367.01734097],
    ],
    [
        [496.74418605, 298.60465116],
        [580.07109086, 425.82887264],
        [512.55599203, 199.86102543],
    ],
    [
        [793.48837209, 462.32558140],
        [778.92980409, 546.10677953],
        [829.18835245, 357.97855547],
    ],
    [
        [726.27450980, 325.49019608],
        [767.62396190, 446.03093427],
        [724.39383515, 217.12907627],
    ],
    [
        [467.82608696, 226.08695652],
        [474.56785804, 300.42779745],
        [519.04236130, 156.27640902],
    ],
    [
        [655.71428571, 501.42857143],
        [684.90890118, 601.43528308],
        [676.28553272, 380.88572459],
    ],
    [
        [856.81159420, 206.95652174],
        [862.89271055, 321.39144136],
        [865.75858618, 106.83949300],
    ],
];

fn assert_pose(actual: [f64; 3], expected: [f64; 3], tolerance: f64, label: &str) {
    for axis in 0..3 {
        assert!(
            (actual[axis] - expected[axis]).abs() <= tolerance,
            "{label} axis {axis}: got {actual:?}, expected {expected:?}"
        );
    }
}

fn assert_projection(center: [f64; 3], angles: [f64; 3], [x, y]: [usize; 2], expected_depth: f32) {
    let camera = Camera {
        position_m: center.map(|value| value as f32),
        rotation_deg: angles.map(|value| value as f32),
        aperture_mm: 36.0,
        focal_mm: 24.75,
        near_m: 0.001,
        far_m: 100.0,
    };
    let settings = RenderSettings {
        width: EXTENT[0],
        height: EXTENT[1],
        sampling: Sampling::Center,
    };
    // This card is centered on the independent held-out landmark.
    let transforms = [Transform3D {
        translation_m: [0.25, -0.48, -6.5],
        rotation_deg: [0.0; 3],
        scale: [1.0; 3],
    }];
    let card = Card {
        size_m: [0.05, 0.05],
        transforms: &transforms,
    };
    let scene = prepare(camera, settings, &[card]).unwrap();
    let texel = [27, 93, 211, 255];
    let texture = Texture {
        width: 1,
        height: 1,
        rgba: &[texel],
    };
    let width = EXTENT[0] as usize;
    let count = width * EXTENT[1] as usize;
    let mut color = vec![[255; 4]; count];
    let mut depth = vec![-1.0; count];
    shade(&scene, &[texture], &mut color, &mut depth).unwrap();

    let index = y * width + x;
    assert_eq!(color[index], texel, "held-out pixel ({x}, {y})");
    assert!(
        (depth[index] - expected_depth).abs() < 0.0001,
        "depth at ({x}, {y}) was {}, expected {expected_depth}",
        depth[index]
    );
    assert_eq!(color[index + 12], [0; 4]);
    assert_eq!(depth[index + 12], 0.0);
}

#[test]
fn signed_camera_solve_projects_a_held_out_card_in_three_views() {
    let mut pairs: Vec<_> = OBSERVATIONS
        .iter()
        .enumerate()
        .map(|(index, pixels)| Pair {
            id: 41 + 7 * index as u64,
            first: pixels[0],
            second: pixels[1],
        })
        .collect();
    let mut scaled = pairs[..8].to_vec();
    scaled.reverse();
    let eight = solve(&scaled, EXTENT, FOCAL_PX, 2.5, 0.5).unwrap();
    assert_pose(
        eight.position_m,
        SECOND_CENTER.map(|v| 2.5 * v),
        0.0001,
        "scaled center",
    );
    assert_pose(eight.rotation_deg, SECOND_ANGLES, 0.001, "scaled angles");
    assert!(solve(&scaled[..7], EXTENT, FOCAL_PX, 1.0, 0.5).is_err());

    pairs.reverse();
    let solution = solve(&pairs, EXTENT, FOCAL_PX, 1.0, 0.5).unwrap();
    assert_pose(solution.position_m, SECOND_CENTER, 0.0001, "second center");
    assert_pose(solution.rotation_deg, SECOND_ANGLES, 0.001, "second angles");
    assert!(solution.untriangulated_ids.is_empty());
    assert_eq!(solution.points.len(), OBSERVATIONS.len());
    let mut third = Vec::new();
    for (index, point) in solution.points.iter().enumerate() {
        assert_eq!(point.id, 41 + 7 * index as u64);
        assert!(point.inlier && (0.0..0.001).contains(&point.error_px));
        assert!(point.world_m.iter().all(|v| v.is_finite()) && point.world_m[2] < 0.0);
        third.push(ViewPoint {
            id: point.id,
            world_m: point.world_m,
            pixel: OBSERVATIONS[index][2],
        });
    }
    assert!(locate(&third[..5], EXTENT, FOCAL_PX, 0.5).is_err());
    for count in [6, 12] {
        let (center, angles) = locate(&third[..count], EXTENT, FOCAL_PX, 0.5).unwrap();
        assert_pose(center, THIRD_CENTER, 0.0001, "third center");
        assert_pose(angles, THIRD_ANGLES, 0.001, "third angles");
        if count == 12 {
            assert_projection(center, angles, [699, 318], 7.182486);
        }
    }

    // Depth is evaluated at the raster sample center, not the card center.
    assert_projection([0.0; 3], [0.0; 3], [673, 424], 6.5);
    assert_projection(
        solution.position_m,
        solution.rotation_deg,
        [690, 520],
        6.881144,
    );
}
