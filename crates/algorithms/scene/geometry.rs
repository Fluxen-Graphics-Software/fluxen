//! Transform card bases into camera space and clip homogeneous ray intersections.

use super::{Camera, Card, Error, RenderSettings, Transform3D, area};

type Vector = [f64; 3];

const MAX_POSITION_M: f32 = 10000.;

fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

// Preserve the CPU reference's reduced-angle classification and the GPU
// uniform path's exact signed-angle classification near quarter turns.
pub(super) fn axis_rotation(angle: f32, quarter_turn: f32) -> (f64, f64) {
    match quarter_turn {
        0. | 360. | -360. => (0., 1.),
        90. | -270. => (1., 0.),
        180. | -180. => (0., -1.),
        270. | -90. => (-1., 0.),
        _ => f64::from(angle).to_radians().sin_cos(),
    }
}

fn rotation(degrees: [f32; 3]) -> [(f64, f64); 3] {
    degrees.map(|angle| axis_rotation(angle, angle.rem_euclid(360.)))
}

fn rotate(mut v: Vector, angles: [(f64, f64); 3], inverse: bool) -> Vector {
    for step in 0..3 {
        let axis = if inverse { 2 - step } else { step };
        let (sin, cos) = angles[axis];
        let sin = if inverse { -sin } else { sin };
        let i = (axis + 1) % 3;
        let j = (axis + 2) % 3;
        (v[i], v[j]) = (cos * v[i] - sin * v[j], sin * v[i] + cos * v[j]);
    }
    v
}

// Located poses retain binary64 precision through the inverse XYZ rotation.
pub(super) fn located_local(relative: Vector, degrees: Vector) -> Vector {
    let axes = degrees.map(|angle| {
        if angle % 90. == 0. {
            let quarter = angle as f32;
            axis_rotation(quarter, quarter.rem_euclid(360.))
        } else {
            angle.to_radians().sin_cos()
        }
    });
    rotate(relative, axes, true)
}

fn valid_pose(position: [f32; 3], angles: [f32; 3]) -> bool {
    position.iter().all(|v| v.abs() <= MAX_POSITION_M) && angles.iter().all(|v| v.abs() <= 360.)
}

/// Orbit an authored camera around world zero at absolute pitch and yaw in degrees.
///
/// The origin keeps its camera-space coordinates, even when it is off axis.
/// Roll, optics and clipping stay fixed. The old XYZ basis is inverted before
/// applying the new basis. Angles are stored without wrapping.
///
/// # Errors
///
/// Returns [Error::Camera] if the input or output violates [Camera]'s pose,
/// lens or clipping limits, including a non-finite angle or a position outside
/// ±10000 meters after rounding to `f32`.
pub fn orbit_camera(mut camera: Camera, angles: [f32; 2]) -> Result<Camera, Error> {
    if !valid_camera(camera) {
        return Err(Error::Camera);
    }

    // Authored poses use binary64 trigonometry without the raster quarter-turn
    // classification. Preserve that rounding when updating an existing shot.
    let basis = |degrees: [f32; 3]| degrees.map(|angle| f64::from(angle).to_radians().sin_cos());
    let local = rotate(
        camera.position_m.map(f64::from),
        basis(camera.rotation_deg),
        true,
    );
    camera.rotation_deg[..2].copy_from_slice(&angles);
    camera.position_m = rotate(local, basis(camera.rotation_deg), false).map(|v| v as f32);
    if !valid_pose(camera.position_m, camera.rotation_deg) {
        return Err(Error::Camera);
    }
    Ok(camera)
}

/// Immutable camera-space planes, reusable with new textures of any supported size.
#[derive(Debug)]
pub struct PreparedScene {
    pub(super) settings: RenderSettings,
    pub(super) pixels: usize,
    pub(super) focal_px: f64,
    pub(super) planes: Vec<Plane>,
    near: f64,
    far: f64,
}

#[derive(Debug)]
pub(super) struct Plane {
    pub(super) projector: Option<Projector>,
    normal: Vector,
    offset: f64,
    horizontal: Vector,
    vertical: Vector,
}

/// Check card dimensions and the 1024-transform limit. Validate each
/// transform separately. Preparation also checks accumulated geometry.
pub fn valid_card(card: Card<'_>) -> bool {
    card.size_m.iter().all(|v| (0.001..=10000.).contains(v)) && card.transforms.len() <= 1024
}

/// Check the translation, rotation and positive scale of a single transform.
pub fn valid_transform(transform: Transform3D) -> bool {
    valid_pose(transform.translation_m, transform.rotation_deg)
        && transform.scale.iter().all(|v| (0.001..=1000.).contains(v))
}

impl Transform3D {
    /// Apply a displacement in the transform's parent coordinates, in meters.
    ///
    /// A parentless transform uses world axes. A parented transform requires
    /// the caller to supply the displacement in that parent's frame.
    /// The absolute position is checked against ±10000 meters in f64 before
    /// one f32 conversion. Rotation, scale and untranslated axes keep their
    /// authored values. A zero displacement returns the valid original pose.
    ///
    /// Returns None when the original transform is invalid or the resulting
    /// coordinate is nonfinite or exceeds the supported range.
    pub fn translated(mut self, delta_m: [f64; 3]) -> Option<Self> {
        if !valid_transform(self) {
            return None;
        }
        let position_m = std::array::from_fn(|axis| {
            let start = f64::from(self.translation_m[axis]);
            if delta_m[axis] == 0. {
                start
            } else {
                start + delta_m[axis]
            }
        });
        if !position_m
            .iter()
            .all(|value| value.abs() <= f64::from(MAX_POSITION_M))
        {
            return None;
        }
        self.translation_m = position_m.map(|value| value as f32);
        Some(self)
    }
}

pub(super) fn world_basis(card: Card<'_>) -> Option<[Vector; 4]> {
    if !valid_card(card) {
        return None;
    }
    let mut center = [0.; 3];
    let mut right = [f64::from(card.size_m[0]), 0., 0.];
    let mut down = [0., -f64::from(card.size_m[1]), 0.];
    let mut forward = [0., 0., 1.];
    for t in card.transforms {
        if !valid_transform(*t) {
            return None;
        }
        let angles = rotation(t.rotation_deg);
        let linear = |v: Vector| {
            let scaled = std::array::from_fn(|i| v[i] * f64::from(t.scale[i]));
            rotate(scaled, angles, false)
        };
        center = linear(center);
        for (c, x) in center.iter_mut().zip(t.translation_m) {
            *c += f64::from(x);
        }
        right = linear(right);
        down = linear(down);
        forward = linear(forward);
        if ![center, right, down, forward]
            .into_iter()
            .flatten()
            .all(|v| (v as f32).is_finite())
        {
            return None;
        }
    }

    Some([center, right, down, forward])
}

pub(super) fn basis_normal(right: Vector, down: Vector, forward: Vector) -> Option<Vector> {
    let normal = cross(right, down);
    let det = dot(normal, forward);
    if det >= 0.
        || [normal, cross(down, forward), cross(forward, right)]
            .into_iter()
            .flatten()
            .any(|v| !((v / det) as f32).is_finite())
    {
        return None;
    }

    Some(normal)
}

fn plane(card: Card<'_>, camera: Camera) -> Option<Plane> {
    let [mut center, right, down, forward] = world_basis(card)?;
    for (c, x) in center.iter_mut().zip(camera.position_m) {
        *c -= f64::from(x);
    }
    let view = rotation(camera.rotation_deg);
    let [center, right, down, forward] =
        [center, right, down, forward].map(|v| rotate(v, view, true));
    let normal = basis_normal(right, down, forward)?;
    Some(Plane {
        projector: None,
        normal,
        offset: dot(normal, center),
        horizontal: cross(down, center),
        vertical: cross(center, right),
    })
}

/// Check world pose, horizontal aperture and focal length independently
/// of clipping, so editors can identify the responsible controls.
pub fn valid_camera_pose_and_lens(camera: Camera) -> bool {
    valid_pose(camera.position_m, camera.rotation_deg)
        && (0.1..=1000.).contains(&camera.aperture_mm)
        && (0.1..=1000.).contains(&camera.focal_mm)
}

/// Check the inclusive near and exclusive far distances in meters.
/// Both camera clipping and depth display require 0.001 ≤ near < far ≤ 100000.
pub fn valid_depth_limits(near_m: f32, far_m: f32) -> bool {
    0.001 <= near_m && near_m < far_m && far_m <= 100000.
}

/// Check all camera parameters, including clipping.
pub fn valid_camera(camera: Camera) -> bool {
    valid_camera_pose_and_lens(camera) && valid_depth_limits(camera.near_m, camera.far_m)
}

/// Check the number of flattened card instances, including repeated textures.
pub fn valid_card_count(count: usize) -> bool {
    (1..=4).contains(&count)
}

pub(super) fn validate_scene(
    camera: Camera,
    settings: RenderSettings,
    count: usize,
) -> Result<usize, Error> {
    let pixels = area(settings.width, settings.height).ok_or(Error::Extent)?;
    if !valid_camera(camera) {
        return Err(Error::Camera);
    }
    if !valid_card_count(count) {
        return Err(Error::CardCount);
    }
    Ok(pixels)
}

pub(super) fn focal_px(camera: Camera, width: u32) -> f64 {
    f64::from(width) * f64::from(camera.focal_mm) / f64::from(camera.aperture_mm)
}

pub(super) fn ray_x(x: f64, width: u32, focal_px: f64) -> f64 {
    (x - f64::from(width) * 0.5) / focal_px
}

pub(super) fn ray_y(y: f64, height: u32, focal_px: f64) -> f64 {
    (f64::from(height) * 0.5 - y) / focal_px
}

pub(super) fn camera_to_world(camera: Camera, local: Vector) -> Vector {
    let mut world = rotate(local, rotation(camera.rotation_deg), false);
    for (component, position) in world.iter_mut().zip(camera.position_m) {
        *component += f64::from(position);
    }
    world
}

/// Validate the camera, raster and one to four cards in Merge3D order.
///
/// Returns an input error for out-of-range values, non-finite transforms or
/// a collapsed basis. Back-facing cards remain valid but cover no samples.
pub fn prepare(
    camera: Camera,
    settings: RenderSettings,
    cards: &[Card<'_>],
) -> Result<PreparedScene, Error> {
    let pixels = validate_scene(camera, settings, cards.len())?;
    let planes = cards
        .iter()
        .enumerate()
        .map(|(i, &card)| plane(card, camera).ok_or(Error::Geometry(i)))
        .collect::<Result<_, _>>()?;
    Ok(PreparedScene {
        settings,
        pixels,
        focal_px: focal_px(camera, settings.width),
        planes,
        near: camera.near_m.into(),
        far: camera.far_m.into(),
    })
}

#[derive(Debug)]
pub(super) struct Projector {
    view_rotation: [(f64, f64); 3],
    projector_rotation: [(f64, f64); 3],
    view_origin: Vector,
    focal_ratio: f64,
    near: f64,
    far: f64,
}

impl Projector {
    fn new(view: Camera, projector: Camera) -> Self {
        Self {
            view_rotation: rotation(view.rotation_deg),
            projector_rotation: rotation(projector.rotation_deg),
            view_origin: std::array::from_fn(|i| {
                f64::from(view.position_m[i]) - f64::from(projector.position_m[i])
            }),
            focal_ratio: f64::from(projector.focal_mm) / f64::from(projector.aperture_mm),
            near: f64::from(projector.near_m),
            far: f64::from(projector.far_m),
        }
    }

    pub(super) fn uv(&self, ray: Vector, depth: f64, width: u32, height: u32) -> Option<[f64; 2]> {
        let mut point = rotate(ray.map(|v| v * depth), self.view_rotation, false);
        for (coordinate, offset) in point.iter_mut().zip(self.view_origin) {
            *coordinate += offset;
        }
        let [x, y, z] = rotate(point, self.projector_rotation, true);
        let distance = -z;
        if !(self.near..self.far).contains(&distance) {
            return None;
        }
        let width = f64::from(width);
        let height = f64::from(height);
        let focal = width * self.focal_ratio;
        let u = width * 0.5 + focal * x / distance;
        let v = height * 0.5 - focal * y / distance;
        if !(0.0..width).contains(&u) || !(0.0..height).contains(&v) {
            return None;
        }
        Some([u / width, v / height])
    }
}

/// Prepare one to four cards with independent perspective texture projection.
///
/// Supply one optional camera per card in scene order. None preserves local
/// UV sampling. A projector maps the unrounded view hit through its own
/// pose and lens onto the source texture, with square pixels and a centered
/// principal point. The actual texture width sets its horizontal field of
/// view. The projector clips to its near-inclusive, far-exclusive interval
/// and the half-open source raster. Outside that footprint the card has no
/// coverage. Projector occlusion is disabled. Depth uses the view camera.
///
/// Returns the same camera, extent and geometry errors as [prepare], plus
/// [Error::ProjectorCount] for a mismatched list or [Error::Projector] for
/// the first invalid projection camera. Use [super::shade] to render.
pub fn prepare_projected(
    view: Camera,
    settings: RenderSettings,
    cards: &[Card<'_>],
    projectors: &[Option<Camera>],
) -> Result<PreparedScene, Error> {
    let mut scene = prepare(view, settings, cards)?;
    if projectors.len() != cards.len() {
        return Err(Error::ProjectorCount);
    }
    for (index, (plane, &projector)) in scene.planes.iter_mut().zip(projectors).enumerate() {
        if let Some(camera) = projector {
            if !valid_camera(camera) {
                return Err(Error::Projector(index));
            }
            plane.projector = Some(Projector::new(view, camera));
        }
    }
    Ok(scene)
}

// At an exact edge, include the sample only if increasing raster X enters
// the interior, or increasing raster Y for a horizontal edge (+Y down).
fn inside(distance: f64, normal: Vector, axis: Vector, sign: f64) -> bool {
    if distance != 0. {
        return distance > 0.;
    }
    let dx = 0.5 * normal[0] + sign * axis[0];
    let dy = -(0.5 * normal[1] + sign * axis[1]);
    dx > 0. || (dx == 0. && dy > 0.)
}

impl PreparedScene {
    pub(super) fn intersect(&self, plane: &Plane, ray: Vector) -> Option<(f64, [f64; 2])> {
        // Solve depth * ray = center + s * right + t * down by triple products.
        // Clip the homogeneous coordinates before dividing, even across the eye.
        let w = dot(plane.normal, ray);
        if w <= 0. || plane.offset < self.near * w || plane.offset >= self.far * w {
            return None;
        }
        let s = dot(plane.horizontal, ray);
        let t = dot(plane.vertical, ray);
        for (value, axis) in [(s, plane.horizontal), (t, plane.vertical)] {
            if !inside(0.5 * w + value, plane.normal, axis, 1.)
                || !inside(0.5 * w - value, plane.normal, axis, -1.)
            {
                return None;
            }
        }
        Some((plane.offset / w, [0.5 + s / w, 0.5 + t / w]))
    }
}
