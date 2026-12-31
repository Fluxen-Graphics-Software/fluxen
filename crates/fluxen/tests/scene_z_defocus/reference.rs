//! Independent small-image oracle. Enumerate the whole raster for each destination.

pub type Pixel = [u8; 4];

pub fn reference(
    width: usize,
    image: &[Pixel],
    depth: &[f32],
    mask: Option<&[Pixel]>,
    focus_m: f32,
    max_radius_px: u32,
) -> Vec<Pixel> {
    assert!(width > 0 && image.len().is_multiple_of(width));
    assert_eq!(depth.len(), image.len());
    assert!(mask.is_none_or(|m| m.len() == image.len()));
    assert!(focus_m.is_finite() && focus_m > 0. && max_radius_px <= 16);
    let focus = f64::from(focus_m);
    let band = |z: f32| -> Option<i32> {
        if !z.is_normal() || z < 0. {
            return None;
        }
        let z = f64::from(z);
        let distance = (z - focus).abs() / z;
        let radius = (distance.min(1.) * f64::from(max_radius_px)).round() as i32;
        Some(if z < focus { -radius } else { radius })
    };
    let bands: Vec<_> = depth.iter().copied().map(band).collect();
    let premult = |pixel: Pixel| {
        let alpha = f64::from(pixel[3]);
        [
            f64::from(pixel[0]) * alpha,
            f64::from(pixel[1]) * alpha,
            f64::from(pixel[2]) * alpha,
            alpha,
        ]
    };
    let byte = |v: f64| v.round().clamp(0., 255.) as u8;
    let mut output = Vec::with_capacity(image.len());
    for (at, &source) in image.iter().enumerate() {
        let amount = mask.map_or(255, |m| m[at][3]);
        if max_radius_px == 0 || amount == 0 {
            output.push(source);
            continue;
        }
        let Some(radius) = bands[at] else {
            output.push([0; 4]);
            continue;
        };
        if radius == 0 {
            output.push(source);
            continue;
        }
        let mut sum = [0.; 4];
        let mut count = 0;
        for (index, &tap) in image.iter().enumerate() {
            let dx = (index % width).abs_diff(at % width);
            let dy = (index / width).abs_diff(at / width);
            if bands[index] != Some(radius) || dx * dx + dy * dy > (radius * radius) as usize {
                continue;
            }
            count += 1;
            let color = premult(tap);
            for channel in 0..4 {
                sum[channel] += color[channel];
            }
        }
        let mut filtered = premult(source);
        let weight = f64::from(amount) / 255.;
        for i in 0..4 {
            filtered[i] = filtered[i] * (1. - weight) + weight * sum[i] / f64::from(count);
        }
        let alpha = byte(filtered[3]);
        if alpha == 0 {
            output.push([0; 4]);
        } else {
            let mut pixel = [0; 4];
            for i in 0..3 {
                pixel[i] = byte(filtered[i] / filtered[3]);
            }
            pixel[3] = alpha;
            output.push(pixel);
        }
    }
    output
}

#[test]
fn independent_hand_values_cover_edges_and_hidden_rgb() {
    let row = [[255, 0, 0, 255], [0, 255, 0, 0], [0, 0, 255, 128]];
    let pixels = reference(3, &row, &[4.; 3], None, 2., 2);
    assert_eq!(
        pixels,
        [[255, 0, 0, 128], [170, 0, 85, 128], [0, 0, 255, 64]]
    );
    let mask = [[0, 0, 0, 0], [0, 0, 0, 128], [255; 4]];
    let mixed = reference(3, &row, &[4.; 3], Some(&mask), 2., 2);
    assert_eq!(mixed, [[255, 0, 0, 255], [170, 0, 85, 64], [0, 0, 255, 64]]);
}

#[test]
fn independent_focus_exchange_and_miss_priority() {
    let row = [
        [255; 4],
        [0, 0, 0, 255],
        [240, 30, 0, 255],
        [0, 0, 0, 255],
        [255; 4],
    ];
    let depth = [4., 4., 2., 4., 0.];
    let focused = reference(5, &row, &depth, None, 2., 2);
    assert_eq!(
        focused,
        [
            [128, 128, 128, 255],
            [128, 128, 128, 255],
            row[2],
            row[3],
            [0; 4]
        ]
    );
    let other = reference(5, &row, &depth, None, 4., 2);
    assert_eq!(other, [row[0], row[1], row[2], row[3], [0; 4]]);
    assert_eq!(reference(5, &row, &depth, Some(&[[0; 4]; 5]), 2., 0), row);
    assert_eq!(reference(5, &row, &depth, None, 2., 0), row);
    assert_eq!(reference(5, &row, &depth, Some(&[[0; 4]; 5]), 2., 16), row);
}
