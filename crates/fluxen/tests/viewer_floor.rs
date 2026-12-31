//! Public floor geometry compared with the original Studio lattice policy.
use fluxen::algorithms::viewer::{FloorAxis, FreeCamera, SceneSeed};

type Rect = [f32; 4];
type Segment = [[f32; 2]; 2];
type Reference = (f64, [i64; 2], Vec<(FloorAxis, i64, Segment)>);

fn legacy(view: &FreeCamera, rect: Rect) -> Option<Reference> {
    let pivot = view.pivot_m();
    let radius = view.radius_m();
    let center = view.project(rect, pivot)?;
    let basis = |axis: usize| {
        let mut end = pivot;
        end[axis] += radius;
        let projected = view.project(rect, end)?;
        Some([projected[0] - center[0], projected[1] - center[1]])
    };
    let (x, z) = (basis(0)?, basis(2)?);
    let length = |v: [f32; 2]| (v[0] * v[0] + v[1] * v[1]).sqrt();
    let long = length(x).max(length(z));
    let separation = (x[0] * z[1] - x[1] * z[0]).abs() / long;
    if !long.is_finite() || long == 0. || separation < long * 0.04 {
        return None;
    }
    let diagonal = length([rect[2] - rect[0], rect[3] - rect[1]]);
    let minimum = radius * f64::from(22_f32.max(diagonal / 28.)) / f64::from(separation);
    let decade = 10_f64.powf(minimum.log10().floor());
    let step = [1., 2., 5., 10.]
        .into_iter()
        .map(|n| n * decade)
        .find(|&v| v.is_finite() && v >= minimum)?;
    let distance = radius.max(pivot[1].abs()) * 64.;
    let ray = view.cursor_ray(rect, center, distance)?;
    let hit = ray.intersect_plane([0.; 3], [0., 1., 0.])?.point_m;
    let indices = [hit[0], hit[2]].map(|v| (v / step).round());
    if indices
        .iter()
        .any(|i| !i.is_finite() || i.abs() > (1_u64 << 48) as f64)
    {
        return None;
    }
    let [ix, iz] = indices.map(|i| i as i64);
    let world = |i: i64| i as f64 * step;
    let mut lines = Vec::new();
    for major in [false, true] {
        for offset in -32..=32 {
            let (i, j) = (ix + offset, iz + offset);
            for (axis, index, a, b) in [
                (
                    FloorAxis::X,
                    i,
                    [world(i), 0., world(iz - 32)],
                    [world(i), 0., world(iz + 32)],
                ),
                (
                    FloorAxis::Z,
                    j,
                    [world(ix - 32), 0., world(j)],
                    [world(ix + 32), 0., world(j)],
                ),
            ] {
                if (index % 5 == 0) == major
                    && let Some([a, b]) = view.project_segment(rect, a, b)
                    && (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) >= 1.
                {
                    lines.push((axis, index, [a, b]));
                }
            }
        }
    }
    Some((step, [ix, iz], lines))
}

#[test]
fn floor_lattice_matches_studio_for_the_same_camera_and_rect() {
    let view = FreeCamera::from_scene(&SceneSeed::new([0.; 3], 2.).unwrap()).unwrap();
    let rect = [30., 40., 630., 440.];
    let tilted = FreeCamera::from_scene(&SceneSeed::new([2., 3., -4.], 4.).unwrap()).unwrap();
    for camera in [
        view,
        view.orbit([70., -12.]).unwrap(),
        view.pan(rect, [1800., 20.]).unwrap(),
        view.dolly(rect, [330., 240.], 8.).unwrap(),
        tilted,
        tilted.orbit([-120., 52.]).unwrap(),
        view.orbit([0., -0.4 / 0.012]).unwrap(),
    ] {
        for viewport in [rect, [0., 0., 1600., 180.], [5., 3., 165., 1003.]] {
            let expected = legacy(&camera, viewport);
            let actual = camera.floor_lattice(viewport);
            assert_eq!(actual.is_some(), expected.is_some());
            let (Some(grid), Some((step, indices, lines))) = (actual, expected) else {
                continue;
            };
            assert_eq!(grid.spacing_m, step);
            assert_eq!(grid.center_indices, indices);
            assert_eq!(grid.lines.len(), lines.len());
            assert!(grid.lines.len() <= 130);
            for (line, (axis, index, ends)) in grid.lines.iter().zip(lines) {
                assert_eq!((line.axis, line.index, line.ends), (axis, index, ends));
                assert_eq!(line.is_major(), index % 5 == 0);
                assert!(
                    line.ends.iter().all(
                        |p| (0..2).all(|k| { (viewport[k]..=viewport[k + 2]).contains(&p[k]) })
                    )
                );
            }
        }
    }
}

#[test]
fn floor_lattice_suppresses_invalid_and_edge_on_views() {
    let camera = FreeCamera::from_scene(&SceneSeed::new([0.; 3], 2.).unwrap()).unwrap();
    let rect = [30., 40., 630., 440.];
    // At the default tilt a half-meter interval projects to about 23.5 points
    // perpendicular to the longer axis, below the 25.75-point diagonal bound.
    assert_eq!(camera.floor_lattice(rect).unwrap().spacing_m, 1.);
    for invalid in [[0.; 4], [0., 0., f32::NAN, 40.], [1., 1., 0., 90.]] {
        assert!(camera.floor_lattice(invalid).is_none());
    }
    let edge = camera.orbit([0., -0.4 / 0.012]).unwrap();
    assert!(edge.floor_lattice(rect).is_none());
    let remote = FreeCamera::from_scene(&SceneSeed::new([1e16, 0., 0.], 2.).unwrap()).unwrap();
    assert!(remote.floor_lattice(rect).is_none());
}

#[test]
fn near_top_floor_matches_independent_origin_index_and_clipped_axes() {
    let camera = FreeCamera::from_scene(&SceneSeed::new([1., 2., -2.], 2.).unwrap())
        .unwrap()
        .orbit([-0.65 / 0.012, 1000.])
        .unwrap();
    let viewport = [30., 40., 630., 440.];
    let floor = camera.floor_lattice(viewport).unwrap();
    // At the clamped 1.5 rad pitch, scale is 100 points per meter.
    // The center ray meets X = 1 and Z = -2 - 2 cot(1.5).
    // Nearest half-meter coordinates are X index 2 and Z index -4.
    assert_eq!(floor.spacing_m, 0.5);
    assert_eq!(floor.center_indices, [2, -4]);

    let line = |axis, index| {
        floor
            .lines
            .iter()
            .find(|line| line.axis == axis && line.index == index)
            .unwrap()
    };
    let x = line(FloorAxis::X, 2);
    let z = line(FloorAxis::Z, -4);
    assert!(!x.is_major() && !z.is_major());
    let assert_endpoints = |actual: Segment, expected: Segment| {
        for (a, b) in actual
            .into_iter()
            .flatten()
            .zip(expected.into_iter().flatten())
        {
            assert!((a - b).abs() <= 0.0002, "{a} vs {b}");
        }
    };
    assert_endpoints(x.ends, [[330., 40.], [330., 440.]]);
    assert_endpoints(z.ends, [[30., 254.147_45], [630., 254.147_45]]);

    // Forty points per meter and the tall viewport's diagonal demand 1 m.
    let tall = camera.floor_lattice([5., 3., 165., 1003.]).unwrap();
    assert_eq!(tall.spacing_m, 1.);
    assert_eq!(tall.center_indices, [1, -2]);
}
