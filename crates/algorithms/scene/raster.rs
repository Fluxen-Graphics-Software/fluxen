//! Pixel-center coverage, texture filtering and depth-ordered compositing.

use super::{
    Error, PreparedScene, Sampling, Texture, area,
    geometry::{ray_x, ray_y},
};

fn taps(uv: f64, size: u32) -> (usize, usize, f64) {
    let last = (size - 1) as usize;
    let x = (uv * f64::from(size) - 0.5).clamp(0., last as f64);
    // A round trip through normalized UV can move a texel center by a few
    // ulps. A spurious nonzero weight would incorrectly occlude depth.
    let center = x.round();
    if (x - center).abs() <= 4. * f64::EPSILON * f64::from(size) {
        return (center as usize, center as usize, 0.);
    }
    let lo = x as usize;
    (lo, (lo + 1).min(last), x - lo as f64)
}

fn filtered(texture: Texture<'_>, [u, v]: [f64; 2]) -> [f64; 4] {
    let (left, right, dx) = taps(u, texture.width);
    let (top, bottom, dy) = taps(v, texture.height);
    let mut sample = [0.; 4];
    for (row, wy) in [(top, 1. - dy), (bottom, dy)] {
        for (col, wx) in [(left, 1. - dx), (right, dx)] {
            let rgba = texture.rgba[row * texture.width as usize + col];
            let weight = wx * wy * f64::from(rgba[3]) / 255.;
            for k in 0..3 {
                sample[k] += weight * f64::from(rgba[k]);
            }
            sample[3] += weight;
        }
    }
    sample
}

fn pixel(scene: &PreparedScene, textures: &[Texture<'_>], ray: [f64; 3]) -> ([u8; 4], f32) {
    let mut hits = [(0_f32, 0_usize, [0.; 2]); 4];
    let mut count = 0;
    for (i, plane) in scene.planes.iter().enumerate() {
        if let Some((depth, uv)) = scene.intersect(plane, ray) {
            let uv = if let Some(projector) = &plane.projector {
                let texture = textures[i];
                let Some(uv) = projector.uv(ray, depth, texture.width, texture.height) else {
                    continue;
                };
                uv
            } else {
                uv
            };
            hits[count] = (depth as f32, i, uv);
            count += 1;
        }
    }
    hits[..count].sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut nearest = 0.;
    let mut sum = [0.; 4];
    for &(depth, i, uv) in &hits[..count] {
        let sample = filtered(textures[i], uv);
        if sample[3] == 0. {
            continue;
        }
        if nearest == 0. {
            nearest = depth;
        }
        let remaining = 1. - sum[3];
        for k in 0..4 {
            sum[k] += remaining * sample[k];
        }
        if sum[3] >= 1. {
            break;
        }
    }
    if nearest == 0. {
        return ([0; 4], 0.);
    }
    let mut rgba = [0; 4];
    for k in 0..3 {
        rgba[k] = (sum[k] / sum[3]).round() as u8;
    }
    rgba[3] = (255. * sum[3]).round() as u8;
    (rgba, nearest)
}

/// Render the prepared scene into borrowed color and depth planes in row order.
///
/// Supply one texture per card, in the same order as preparation. Bilinear taps
/// clamp at the edges and blend premultiplied in the stored transfer domain.
/// Earlier cards win equal f32 depth. Output is straight sRGB RGBA8 rounded to
/// nearest byte and nearest nonzero-alpha camera depth in meters. Uncovered
/// samples are transparent black with zero depth. Both planes are overwritten.
///
/// Returns an error before writing if a texture is missing, extra or malformed,
/// or if either output length differs from the prepared raster area.
pub fn shade(
    scene: &PreparedScene,
    textures: &[Texture<'_>],
    color: &mut [[u8; 4]],
    depth: &mut [f32],
) -> Result<(), Error> {
    if textures.len() != scene.planes.len() {
        return Err(Error::TextureCount);
    }
    for (index, texture) in textures.iter().enumerate() {
        if area(texture.width, texture.height) != Some(texture.rgba.len()) {
            return Err(Error::Texture(index));
        }
    }
    if color.len() != scene.pixels || depth.len() != scene.pixels {
        return Err(Error::Output);
    }

    let offset = match scene.settings.sampling {
        Sampling::Center => 0.5,
    };
    let width = scene.settings.width;
    let height = scene.settings.height;
    for y in 0..height {
        let ry = ray_y(f64::from(y) + offset, height, scene.focal_px);
        for x in 0..width {
            let rx = ray_x(f64::from(x) + offset, width, scene.focal_px);
            let index = (y * width + x) as usize;
            (color[index], depth[index]) = pixel(scene, textures, [rx, ry, -1.]);
        }
    }
    Ok(())
}
