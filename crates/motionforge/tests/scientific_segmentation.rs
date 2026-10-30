#![cfg(feature = "scientific")]

use motionforge::scientific::volume::{
    VolumeConnectivity, VolumeLabelImage, VolumeMask, VolumeRegionRecord, VolumeRegionTable,
    connected_components_3d,
};
use motionforge::scientific::{
    Axis, AxisSet, AxisType, BinaryMask, Connectivity, DistanceTransformConfig, LabelImage,
    PhysicalCalibration, RegionRecord, RegionTable, ScalarType, TensorDesc, TensorLayout, Unit,
    connected_components, distance_transform, distance_transform_with_config,
};

#[test]
fn region_table_handles_sparse_labels_in_sorted_order_with_exact_measurements() {
    let high_id = u32::MAX - 1;
    let labels =
        LabelImage::new(4, 3, vec![7, 7, 0, high_id, 7, 9, 9, high_id, 0, 9, 9, 0]).unwrap();
    let calibration =
        PhysicalCalibration::new([0.5, 2.0, 1.0], [10.0, -4.0, 100.0], Unit::Micrometer).unwrap();

    let table = RegionTable::from_labels(&labels, Some(calibration));
    let perimeter = |area: f64, p: f64| Some(4.0 * std::f64::consts::PI * area / (p * p));
    let expected = [
        RegionRecord {
            id: 7,
            pixel_area: 3,
            physical_area: Some(3.0),
            centroid: [1.0 / 3.0, 1.0 / 3.0],
            bounds: [0, 0, 2, 2],
            perimeter: 8.0,
            circularity: perimeter(3.0, 8.0),
        },
        RegionRecord {
            id: 9,
            pixel_area: 4,
            physical_area: Some(4.0),
            centroid: [1.5, 1.5],
            bounds: [1, 1, 3, 3],
            perimeter: 8.0,
            circularity: perimeter(4.0, 8.0),
        },
        RegionRecord {
            id: high_id,
            pixel_area: 2,
            physical_area: Some(2.0),
            centroid: [3.0, 0.5],
            bounds: [3, 0, 4, 2],
            perimeter: 6.0,
            circularity: perimeter(2.0, 6.0),
        },
    ];
    assert_eq!(table.records(), expected);
    assert_eq!(table.calibration(), Some(calibration));
}

#[test]
fn region_table_returns_no_rows_for_an_all_background_image() {
    let labels = LabelImage::new(3, 2, vec![0; 6]).unwrap();
    assert!(RegionTable::from_labels(&labels, None).records().is_empty());
}

#[test]
fn volume_region_table_handles_sparse_ids_and_physical_xyz_calibration() {
    let high_id = u32::MAX - 1;
    let labels = VolumeLabelImage::new(
        4,
        3,
        2,
        vec![
            0, 5, 5, 0, 0, 0, 0, high_id, 0, 0, 0, high_id, 5, 0, 0, 0, 5, 0, 0, 0, 0, 0, high_id,
            0,
        ],
    )
    .unwrap();
    let calibration =
        PhysicalCalibration::new([0.5, 2.0, 3.0], [10.0, -4.0, 100.0], Unit::Micrometer).unwrap();

    let table = VolumeRegionTable::from_labels(&labels, Some(calibration));
    let expected = [
        VolumeRegionRecord {
            id: 5,
            voxel_count: 4,
            physical_volume: Some(12.0),
            centroid: [0.75, 0.25, 0.5],
            physical_centroid: Some([10.375, -3.5, 101.5]),
            bounds: [0, 0, 0, 3, 2, 2],
        },
        VolumeRegionRecord {
            id: high_id,
            voxel_count: 3,
            physical_volume: Some(9.0),
            centroid: [8.0 / 3.0, 5.0 / 3.0, 1.0 / 3.0],
            physical_centroid: Some([
                10.0 + (8.0 / 3.0) * 0.5,
                -4.0 + (5.0 / 3.0) * 2.0,
                100.0 + (1.0 / 3.0) * 3.0,
            ]),
            bounds: [2, 1, 0, 4, 3, 2],
        },
    ];
    assert_eq!(table.records(), expected);
    assert_eq!(table.calibration(), Some(calibration));
}

#[test]
fn volume_region_table_returns_no_rows_for_an_all_background_volume() {
    let labels = VolumeLabelImage::new(2, 2, 2, vec![0; 8]).unwrap();
    assert!(
        VolumeRegionTable::from_labels(&labels, None)
            .records()
            .is_empty()
    );
}

#[test]
fn public_facade_exposes_scientific_contracts_without_internal_crates() {
    let axes = AxisSet::new(vec![
        Axis::new(AxisType::Y, 3).unwrap(),
        Axis::new(AxisType::X, 4).unwrap(),
    ])
    .unwrap();
    let tensor = TensorDesc::new(ScalarType::U16, axes, TensorLayout::HWC).unwrap();
    assert_eq!(tensor.byte_len(), Ok(24));

    let mask = BinaryMask::new(4, 3, vec![1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1]).unwrap();
    let labels = connected_components(&mask, Connectivity::Four).unwrap();
    assert_eq!(labels.labels(), &[1, 1, 0, 0, 1, 0, 2, 0, 0, 0, 2, 2]);
    let distance = distance_transform(&mask, [0.5, 2.0]).unwrap();
    assert_eq!(distance.width(), 4);
    assert_eq!(distance.height(), 3);
    assert_eq!(distance.spacing(), [0.5, 2.0]);
    assert_eq!(distance.values()[2], 0.0);

    let calibration =
        PhysicalCalibration::new([0.5, 2.0, 1.0], [0.0; 3], Unit::Micrometer).unwrap();
    let table = RegionTable::from_labels(&labels, Some(calibration));
    assert_eq!(table.records().len(), 2);
    assert!(table.to_csv().contains("physical_area"));
}

#[test]
fn distance_image_preserves_extent_spacing_order_and_owned_values() {
    let anisotropic_mask = BinaryMask::new(2, 1, vec![1, 0]).unwrap();
    let distance = distance_transform(&anisotropic_mask, [0.5, 2.0]).unwrap();

    assert_eq!((distance.width(), distance.height()), (2, 1));
    assert_eq!(distance.spacing(), [0.5, 2.0]);
    assert_eq!(distance.values(), &[0.5, 0.0]);

    let one_pixel_background = BinaryMask::new(1, 1, vec![0]).unwrap();
    let distance = distance_transform(&one_pixel_background, [1.0, 1.0]).unwrap();
    assert_eq!((distance.width(), distance.height()), (1, 1));
    assert_eq!(distance.values(), &[0.0]);
    assert_eq!(distance.into_values(), vec![0.0]);
}

#[test]
fn distance_image_preserves_default_and_configured_unit_without_converting_values() {
    let mask = BinaryMask::new(2, 1, vec![1, 0]).unwrap();
    let spacing = [0.5, 2.0];
    let default_distance = distance_transform(&mask, spacing).unwrap();
    let unitless_distance =
        distance_transform_with_config(&mask, DistanceTransformConfig::euclidean(spacing)).unwrap();
    let micrometer_distance = distance_transform_with_config(
        &mask,
        DistanceTransformConfig::euclidean(spacing).with_unit(Unit::Micrometer),
    )
    .unwrap();

    assert_eq!(default_distance.unit(), Unit::Unitless);
    assert_eq!(unitless_distance.unit(), Unit::Unitless);
    assert_eq!(micrometer_distance.unit(), Unit::Micrometer);
    assert_eq!(micrometer_distance.spacing(), spacing);
    assert_eq!(micrometer_distance.values(), default_distance.values());
    assert_eq!(micrometer_distance.values(), &[0.5, 0.0]);
}

#[test]
fn distance_transform_matches_independent_brute_force_for_anisotropic_masks() {
    let fixtures = [
        (1, 1, vec![0]),
        (1, 7, vec![1, 1, 0, 1, 1, 1, 1]),
        (7, 1, vec![1, 0, 1, 1, 1, 1, 1]),
        (4, 3, vec![1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1]),
        (
            5,
            4,
            vec![1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1],
        ),
    ];

    for (width, height, values) in fixtures {
        let mask = BinaryMask::new(width, height, values.clone()).unwrap();
        for spacing in [[0.25, 3.0], [2.5, 0.125], [1e-200, 1e200], [1e200, 1e-200]] {
            let actual = distance_transform(&mask, spacing).unwrap();
            let expected = brute_force_distance_transform(width, height, &values, spacing);

            for (index, (&actual, &expected)) in actual.values().iter().zip(&expected).enumerate() {
                let tolerance = 1e-12 * expected.abs().max(1.0);
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "distance mismatch at ({}, {}), spacing {spacing:?}: expected {expected}, got {actual}",
                    index as u32 % width,
                    index as u32 / width,
                );
            }
        }
    }
}

#[test]
fn distance_transform_matches_brute_force_for_every_three_by_three_mask() {
    for bits in 0_u16..(1 << 9) {
        let values = (0..9)
            .map(|index| u8::from(bits & (1 << index) != 0))
            .collect::<Vec<_>>();
        let mask = BinaryMask::new(3, 3, values.clone()).unwrap();
        for spacing in [[1.0, 1.0], [0.25, 2.75], [1e-200, 1e200], [1e200, 1e-200]] {
            let actual = distance_transform(&mask, spacing).unwrap();
            let expected = brute_force_distance_transform(3, 3, &values, spacing);
            for (index, (&actual, &expected)) in actual.values().iter().zip(&expected).enumerate() {
                if expected.is_infinite() {
                    assert_eq!(actual, expected, "mask {bits:#011b}, spacing {spacing:?}");
                    continue;
                }
                let tolerance = expected.abs().max(f64::MIN_POSITIVE) * 1e-12;
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "distance mismatch for mask {bits:#011b} at ({}, {}), spacing {spacing:?}: expected {expected}, got {actual}",
                    index % 3,
                    index / 3,
                );
            }
        }
    }
}

#[test]
fn distance_transform_preserves_background_and_no_background_semantics() {
    let all_background = BinaryMask::new(3, 2, vec![0; 6]).unwrap();
    let distances = distance_transform(&all_background, [0.5, 2.0]).unwrap();
    assert_eq!(distances.values(), &[0.0; 6]);

    let all_foreground = BinaryMask::new(3, 2, vec![1; 6]).unwrap();
    let distances = distance_transform(&all_foreground, [0.5, 2.0]).unwrap();
    assert!(
        distances
            .values()
            .iter()
            .all(|distance| distance.is_infinite()),
        "a mask without any background has infinite distance everywhere"
    );
}

#[test]
fn distance_transform_preserves_extreme_finite_spacing() {
    let large_spacing = BinaryMask::new(2, 2, vec![0, 1, 1, 1]).unwrap();
    let distances = distance_transform(&large_spacing, [1e200, 1e200]).unwrap();
    assert_eq!(distances.values()[1], 1e200);
    assert_eq!(distances.values()[2], 1e200);
    assert!(distances.values()[3].is_finite());
    assert!((distances.values()[3] / 1e200 - 2.0_f64.sqrt()).abs() < 1e-14);

    let extreme_anisotropy = BinaryMask::new(2, 1, vec![0, 1]).unwrap();
    let distances = distance_transform(&extreme_anisotropy, [1e-200, 1e200]).unwrap();
    assert_eq!(distances.values(), &[0.0, 1e-200]);
}

#[test]
fn distance_transform_rejects_invalid_spacing() {
    let mask = BinaryMask::new(2, 1, vec![1, 0]).unwrap();
    for spacing in [
        [0.0, 1.0],
        [-1.0, 1.0],
        [f64::NAN, 1.0],
        [1.0, f64::INFINITY],
    ] {
        assert_eq!(
            distance_transform(&mask, spacing),
            Err(motionforge::scientific::ScienceError::InvalidSpacing),
            "spacing {spacing:?} must be rejected"
        );
    }
}

#[test]
fn distance_transform_scales_to_large_anisotropic_masks() {
    let (width, height) = (1024_u32, 768_u32);
    let seed = (width / 2, height / 2);
    let mut values = vec![1; (width * height) as usize];
    values[(seed.1 * width + seed.0) as usize] = 0;
    let mask = BinaryMask::new(width, height, values).unwrap();
    for spacing in [[0.75, 1.25], [1e-200, 1e200], [1e200, 1e-200]] {
        let distances = distance_transform(&mask, spacing).unwrap();
        assert_eq!((distances.width(), distances.height()), (width, height));
        assert_eq!(distances.values()[(seed.1 * width + seed.0) as usize], 0.0);

        for y in 0..height {
            for x in 0..width {
                let dx = (x as f64 - seed.0 as f64) * spacing[0];
                let dy = (y as f64 - seed.1 as f64) * spacing[1];
                let expected = dx.hypot(dy);
                let actual = distances.values()[(y * width + x) as usize];
                let tolerance = 1e-12 * expected.abs().max(f64::MIN_POSITIVE);
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "large-mask distance mismatch at ({x}, {y}), spacing {spacing:?}: expected {expected}, got {actual}"
                );
            }
        }
    }
}

#[test]
fn distance_transform_scales_with_extreme_anisotropic_spacing() {
    let (width, height) = (513_u32, 385_u32);
    let seed = (width / 2, height / 2);
    let mut values = vec![1; (width * height) as usize];
    values[(seed.1 * width + seed.0) as usize] = 0;
    let mask = BinaryMask::new(width, height, values).unwrap();
    let spacing = [1e-200, 1e200];

    let distances = distance_transform(&mask, spacing).unwrap();
    for y in 0..height {
        for x in 0..width {
            let dx = (x as f64 - seed.0 as f64) * spacing[0];
            let dy = (y as f64 - seed.1 as f64) * spacing[1];
            let expected = dx.hypot(dy);
            let actual = distances.values()[(y * width + x) as usize];
            if y == seed.1 {
                assert_eq!(actual, expected, "horizontal underflow at ({x}, {y})");
            } else {
                assert!(
                    (actual - expected).abs() <= expected * 1e-12,
                    "extreme-spacing mismatch at ({x}, {y}): expected {expected}, got {actual}"
                );
            }
        }
    }
}

fn brute_force_distance_transform(
    width: u32,
    height: u32,
    mask: &[u8],
    spacing: [f64; 2],
) -> Vec<f64> {
    let mut distances = Vec::with_capacity(mask.len());
    for index in 0..mask.len() {
        if mask[index] == 0 {
            distances.push(0.0);
            continue;
        }

        let x = (index as u32 % width) as f64;
        let y = (index as u32 / width) as f64;
        let nearest = mask
            .iter()
            .enumerate()
            .filter(|(_, value)| **value == 0)
            .map(|(other, _)| {
                let other_x = (other as u32 % width) as f64;
                let other_y = (other as u32 / width) as f64;
                ((x - other_x) * spacing[0]).hypot((y - other_y) * spacing[1])
            })
            .fold(f64::INFINITY, f64::min);
        distances.push(nearest);
    }
    assert_eq!(mask.len(), (width * height) as usize);
    distances
}

#[test]
fn canonical_labels_are_stable_for_equivalent_provisional_labels() {
    let mut first = LabelImage::new(4, 1, vec![9, 9, 0, 4]).unwrap();
    let mut second = LabelImage::new(4, 1, vec![3, 3, 0, 8]).unwrap();
    first.canonicalize();
    second.canonicalize();
    assert_eq!(first.labels(), second.labels());
}

#[test]
fn connected_components_match_an_independent_oracle_on_deterministic_masks() {
    for connectivity in [Connectivity::Four, Connectivity::Eight] {
        for seed in 1..=12_u32 {
            let (width, height) = (37_u32, 29_u32);
            let mut state = seed;
            let values = (0..width * height)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    u8::from(state % 5 != 0)
                })
                .collect::<Vec<_>>();
            let mask = BinaryMask::new(width, height, values).unwrap();
            let actual = connected_components(&mask, connectivity).unwrap();
            assert_eq!(
                actual.labels(),
                component_oracle(&mask, connectivity),
                "seed={seed} connectivity={connectivity:?}"
            );
        }
    }
}

#[test]
fn connected_components_3d_match_an_independent_oracle_on_deterministic_volumes() {
    for connectivity in [
        VolumeConnectivity::Six,
        VolumeConnectivity::Eighteen,
        VolumeConnectivity::TwentySix,
    ] {
        for seed in 1..=8_u32 {
            let [width, height, depth] = [13_u32, 11_u32, 9_u32];
            let mut state = seed;
            let values = (0..width * height * depth)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    u8::from(state % 4 != 0)
                })
                .collect::<Vec<_>>();
            let mask = VolumeMask::new(width, height, depth, values).unwrap();
            let actual = connected_components_3d(&mask, connectivity).unwrap();
            assert_eq!(
                actual.labels(),
                component_oracle_3d(&mask, connectivity),
                "seed={seed} connectivity={connectivity:?}"
            );
        }
    }
}

fn component_oracle(mask: &BinaryMask, connectivity: Connectivity) -> Vec<u32> {
    let width = mask.width();
    let height = mask.height();
    let mut labels = vec![0; mask.values().len()];
    let mut next = 1;
    for start in 0..labels.len() {
        if mask.values()[start] == 0 || labels[start] != 0 {
            continue;
        }
        labels[start] = next;
        let mut queue = std::collections::VecDeque::from([start]);
        while let Some(index) = queue.pop_front() {
            let x = (index % width as usize) as i32;
            let y = (index / width as usize) as i32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if (dx == 0 && dy == 0)
                        || (connectivity == Connectivity::Four && dx != 0 && dy != 0)
                    {
                        continue;
                    }
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                        continue;
                    }
                    let neighbor = ny as usize * width as usize + nx as usize;
                    if mask.values()[neighbor] != 0 && labels[neighbor] == 0 {
                        labels[neighbor] = next;
                        queue.push_back(neighbor);
                    }
                }
            }
        }
        next += 1;
    }
    labels
}

fn component_oracle_3d(mask: &VolumeMask, connectivity: VolumeConnectivity) -> Vec<u32> {
    let [width, height, depth] = mask.extent();
    let plane = width as usize * height as usize;
    let mut labels = vec![0; mask.values().len()];
    let mut next = 1;
    for start in 0..labels.len() {
        if mask.values()[start] == 0 || labels[start] != 0 {
            continue;
        }
        labels[start] = next;
        let mut queue = std::collections::VecDeque::from([start]);
        while let Some(index) = queue.pop_front() {
            let z = (index / plane) as i32;
            let remainder = index % plane;
            let y = (remainder / width as usize) as i32;
            let x = (remainder % width as usize) as i32;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let changed_axes =
                            u8::from(dx != 0) + u8::from(dy != 0) + u8::from(dz != 0);
                        if changed_axes == 0
                            || (connectivity == VolumeConnectivity::Six && changed_axes != 1)
                            || (connectivity == VolumeConnectivity::Eighteen && changed_axes == 3)
                        {
                            continue;
                        }
                        let (nx, ny, nz) = (x + dx, y + dy, z + dz);
                        if nx < 0
                            || ny < 0
                            || nz < 0
                            || nx >= width as i32
                            || ny >= height as i32
                            || nz >= depth as i32
                        {
                            continue;
                        }
                        let neighbor =
                            nz as usize * plane + ny as usize * width as usize + nx as usize;
                        if mask.values()[neighbor] != 0 && labels[neighbor] == 0 {
                            labels[neighbor] = next;
                            queue.push_back(neighbor);
                        }
                    }
                }
            }
        }
        next += 1;
    }
    labels
}
