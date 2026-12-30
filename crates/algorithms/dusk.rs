//! Fixed procedural Dusk plate for revision-one projects.

use super::{AlphaMode, ColorMetadata, ColorSpace, PixelFormat};
use fluxen_core::ImageBuffer;

/// Generate the revision-one Dusk plate in row-major, straight sRGB RGBA8.
///
/// The fixed 960 × 540 image has opaque alpha. Each call starts from seed 17.
/// Keep the f32 operation order, noise consumption and saturating truncation
/// stable for existing projects. Transcendental functions follow the target's
/// Rust math implementation. Byte parity is measured on matching targets.
pub fn dusk_rgba8_v1() -> ImageBuffer {
    let (width, height) = (960, 540);
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    let mut seed = 17_u32;
    let mut noise = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 16) as f32 / 65536. - 0.5
    };
    for y in 0..height {
        let v = y as f32 / height as f32;
        let ripple = noise();
        for x in 0..width {
            let u = x as f32 / width as f32;
            let h = (v / 0.66).min(1.);
            let d = ((u - 0.64) * 1.78).hypot(v - 0.44);
            let glow = (-5. * d).exp();
            let mut rgb = [
                24. + 183. * h * h + 121. * glow,
                26. + 65. * h + 55. * glow,
                64. + 64. * h - 29. * glow,
            ];
            if d < 0.121 {
                rgb = [255., 225. - v * 70., 148. - v * 99.]
            }
            if v < 0.66 {
                for (i, color) in [
                    [144., 76., 105.],
                    [89., 58., 97.],
                    [47., 41., 78.],
                    [24., 27., 54.],
                ]
                .into_iter()
                .enumerate()
                {
                    let t = i as f32;
                    let a = u * 9. + t * 13.;
                    let ridge = 0.51
                        + t * 0.058
                        + 0.082 * a.sin()
                        + 0.033 * (a * 2.7).sin()
                        + 0.009 * (a * 9.).sin()
                        + 0.004 * (a * 41.).sin()
                        - 0.45 * (u - 0.5).powi(2);
                    if v > ridge {
                        rgb = color
                    }
                }
            } else {
                let depth = (v - 0.66) / 0.34;
                let wave =
                    ((u * 17. + ripple * 8. + depth * 60.).sin() + noise() * 0.32) * 0.5 + 0.5;
                let shine = (-(u - 0.64 + ripple * 0.21 * (depth + 0.2)).abs() * 16.).exp()
                    * (1. - depth)
                    * wave;
                rgb = [
                    25. + 71. * (1. - depth) + 205. * shine,
                    30. + 26. * (1. - depth) + 114. * shine,
                    58. + 37. * (1. - depth) + 12. * wave,
                ];
            }
            let grain = noise() * 5.;
            rgba.extend(rgb.map(|c| (c + grain) as u8));
            rgba.push(255);
        }
    }
    ImageBuffer {
        width,
        height,
        pixel_format: PixelFormat::Rgba8,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
        pixels: rgba,
    }
}
