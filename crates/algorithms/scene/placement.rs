//! Place a centered card using three measured inliers in the reference frame.
use super::{Solution, Transform3D, valid_transform};

type World = [f64; 3];

/// Why an authored card cannot be placed from this selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacementError {
    /// A selected ID was reused or occurs more than once in the solution.
    Duplicate,
    /// No reliable triangulation exists for this tracker.
    Missing(u64),
    /// The selected tracker was rejected by the endpoint fit.
    Rejected(u64),
    /// A selected landmark is nonfinite or behind the reference camera.
    Invalid(u64),
    /// The selected positions are coincident, disproportionate or nearly collinear.
    Degenerate,
    /// The card would face away from the reference camera or be edge-on.
    Facing,
    /// The resulting pose cannot be represented by an authored transform.
    OutsidePose,
}

fn landmark(solution: &Solution, id: u64) -> Result<World, PlacementError> {
    if solution.untriangulated_ids.contains(&id) {
        return Err(PlacementError::Missing(id));
    }
    let mut matches = solution.points.iter().filter(|point| point.id == id);
    let point = matches.next().ok_or(PlacementError::Missing(id))?;
    if matches.next().is_some() {
        return Err(PlacementError::Duplicate);
    }
    if !point.inlier {
        return Err(PlacementError::Rejected(id));
    }
    if !point.world_m.into_iter().all(f64::is_finite) || point.world_m[2] >= 0. {
        return Err(PlacementError::Invalid(id));
    }
    Ok(point.world_m)
}

fn length(v: World) -> f64 {
    v[0].hypot(v[1]).hypot(v[2])
}

fn cross(a: World, b: World) -> World {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

// Columns of Rz * Ry * Rx are the local right, up and front axes.
fn angles(right: World, up: World, front: World) -> [f32; 3] {
    let horizontal = right[0].hypot(right[1]);
    let pitch = (-right[2]).atan2(horizontal);
    let (tilt, roll) = if horizontal <= 1e-12 {
        // At either pitch pole, absorb roll into X and choose Z = 0.
        ((-front[1]).atan2(up[1]), 0.)
    } else {
        (up[2].atan2(front[2]), right[1].atan2(right[0]))
    };
    [tilt, pitch, roll].map(|radians| radians.to_degrees() as f32)
}

/// Place a root-level card at three measured landmarks from one accepted solution.
///
/// Supply `[center, right, up_hint]` in tracker ID order of use. The direction
/// from the center to the right landmark defines local +X. The up hint fixes
/// the side of the local +Y axis after removing its rightward component.
/// Local +Z is the front face. The reference camera is at world zero.
///
/// The returned transform has unit scale. Retain the authored card dimensions.
/// The solution's measured baseline supplies the world scale. Do not use a
/// parent transform without first converting the placement to that space.
///
/// # Errors
///
/// Reject repeated, missing, rejected or invalid anchors. The shorter arm
/// must exceed one millionth of the longer one. The sine of the included
/// angle must exceed 0.001. The front must face the reference camera with
/// a direction cosine greater than 0.000001. Reject an unrepresentable pose.
pub fn place_card(solution: &Solution, anchors: [u64; 3]) -> Result<Transform3D, PlacementError> {
    let [center_id, right_id, up_id] = anchors;
    if center_id == right_id || center_id == up_id || right_id == up_id {
        return Err(PlacementError::Duplicate);
    }
    let center = landmark(solution, center_id)?;
    let right = landmark(solution, right_id)?;
    let hint = landmark(solution, up_id)?;
    let arm = |point: World| std::array::from_fn(|i| point[i] - center[i]);
    let a = arm(right);
    let b = arm(hint);
    let lengths = [length(a), length(b)];
    if !lengths.into_iter().all(f64::is_finite)
        || lengths[0].min(lengths[1]) <= 1e-6 * lengths[0].max(lengths[1])
    {
        return Err(PlacementError::Degenerate);
    }
    let x = a.map(|v| v / lengths[0]);
    let normal = cross(x, b.map(|v| v / lengths[1]));
    let sine = length(normal);
    if sine <= 1e-3 {
        return Err(PlacementError::Degenerate);
    }
    let z = normal.map(|v| v / sine);
    let y = cross(z, x);
    let distance = length(center);
    if !distance.is_finite() {
        return Err(PlacementError::OutsidePose);
    }
    let facing = z
        .into_iter()
        .zip(center)
        .map(|(n, c)| -n * (c / distance))
        .sum::<f64>();
    if facing <= 1e-6 {
        return Err(PlacementError::Facing);
    }
    let transform = Transform3D {
        translation_m: center.map(|v| v as f32),
        rotation_deg: angles(x, y, z),
        scale: [1.; 3],
    };
    if transform.translation_m[2] >= 0. || !valid_transform(transform) {
        return Err(PlacementError::OutsidePose);
    }
    Ok(transform)
}
