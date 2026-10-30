use std::hint::black_box;
use std::time::{Duration, Instant};

use motionforge::scientific::volume::{VolumeLabelImage, VolumeRegionRecord, VolumeRegionTable};
use motionforge::scientific::{LabelImage, RegionRecord, RegionTable};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let warmups = env_count("MOTIONFORGE_REGION_TABLE_WARMUPS", 2);
    let samples = env_count("MOTIONFORGE_REGION_TABLE_SAMPLES", 7);
    for (name, width, height, labels) in [
        ("2d-single", 256, 256, single_2d(256, 256)),
        ("2d-16-blocks", 256, 256, blocks_2d(256, 256)),
        ("2d-unique", 96, 96, unique_2d(96, 96)),
    ] {
        let image = LabelImage::new(width, height, labels)?;
        let table = RegionTable::from_labels(&image, None);
        assert_eq!(table.records(), reference_2d(&image));
        let checksum = region_checksum(&table);
        let optimized = measure(warmups, samples, || {
            black_box(RegionTable::from_labels(black_box(&image), None));
        });
        let baseline = measure(warmups, samples, || {
            black_box(reference_2d(black_box(&image)));
        });
        report(
            name,
            width as usize * height as usize,
            table.records().len(),
            checksum,
            &baseline,
            &optimized,
        );
    }

    for (name, width, height, depth, labels) in [
        ("3d-single", 64, 64, 16, single_3d(64, 64, 16)),
        ("3d-16-blocks", 64, 64, 16, blocks_3d(64, 64, 16)),
        ("3d-unique", 32, 32, 8, unique_3d(32, 32, 8)),
    ] {
        let volume = VolumeLabelImage::new(width, height, depth, labels)?;
        let table = VolumeRegionTable::from_labels(&volume, None);
        assert_eq!(table.records(), reference_3d(&volume));
        let checksum = volume_checksum(&table);
        let optimized = measure(warmups, samples, || {
            black_box(VolumeRegionTable::from_labels(black_box(&volume), None));
        });
        let baseline = measure(warmups, samples, || {
            black_box(reference_3d(black_box(&volume)));
        });
        report(
            name,
            width as usize * height as usize * depth as usize,
            table.records().len(),
            checksum,
            &baseline,
            &optimized,
        );
    }
    Ok(())
}

fn env_count(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default)
}

fn measure(warmups: usize, samples: usize, mut operation: impl FnMut()) -> Vec<Duration> {
    for _ in 0..warmups {
        operation();
    }
    let mut durations = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        operation();
        durations.push(start.elapsed());
    }
    durations.sort_unstable();
    durations
}

fn report(
    name: &str,
    pixels: usize,
    records: usize,
    checksum: u64,
    baseline: &[Duration],
    optimized: &[Duration],
) {
    let median_ms = |samples: &[Duration]| samples[samples.len() / 2].as_secs_f64() * 1_000.0;
    let p95_ms = |samples: &[Duration]| {
        samples[(samples.len() * 95)
            .div_ceil(100)
            .saturating_sub(1)
            .min(samples.len() - 1)]
        .as_secs_f64()
            * 1_000.0
    };
    println!(
        "benchmark=region_tables case={name} pixels={pixels} regions={records} warmups={} samples={} baseline_median_ms={:.3} baseline_p95_ms={:.3} one_pass_median_ms={:.3} one_pass_p95_ms={:.3} checksum={checksum:016x}",
        env_count("MOTIONFORGE_REGION_TABLE_WARMUPS", 2),
        baseline.len(),
        median_ms(baseline),
        p95_ms(baseline),
        median_ms(optimized),
        p95_ms(optimized),
    );
}

fn single_2d(width: u32, height: u32) -> Vec<u32> {
    vec![1; (width * height) as usize]
}

fn blocks_2d(width: u32, height: u32) -> Vec<u32> {
    (0..height)
        .flat_map(|y| (0..width).map(move |x| y / (height / 4) * 4 + x / (width / 4) + 1))
        .collect()
}

fn unique_2d(width: u32, height: u32) -> Vec<u32> {
    (1..=width * height).collect()
}

fn single_3d(width: u32, height: u32, depth: u32) -> Vec<u32> {
    vec![1; (width * height * depth) as usize]
}

fn blocks_3d(width: u32, height: u32, depth: u32) -> Vec<u32> {
    (0..depth)
        .flat_map(|z| {
            (0..height).flat_map(move |y| {
                (0..width)
                    .map(move |x| z / (depth / 2) * 8 + y / (height / 4) * 4 + x / (width / 2) + 1)
            })
        })
        .collect()
}

fn unique_3d(width: u32, height: u32, depth: u32) -> Vec<u32> {
    (1..=width * height * depth).collect()
}

fn region_checksum(table: &RegionTable) -> u64 {
    table
        .records()
        .iter()
        .fold(0xcbf29ce484222325, |hash, record| {
            [
                record.id as u64,
                record.pixel_area,
                record.centroid[0].to_bits(),
                record.centroid[1].to_bits(),
                record.bounds[0] as u64,
                record.bounds[1] as u64,
                record.bounds[2] as u64,
                record.bounds[3] as u64,
                record.perimeter.to_bits(),
            ]
            .into_iter()
            .fold(hash, mix)
        })
}

fn volume_checksum(table: &VolumeRegionTable) -> u64 {
    table
        .records()
        .iter()
        .fold(0xcbf29ce484222325, |hash, record| {
            [
                record.id as u64,
                record.voxel_count,
                record.centroid[0].to_bits(),
                record.centroid[1].to_bits(),
                record.centroid[2].to_bits(),
                record.bounds[0] as u64,
                record.bounds[1] as u64,
                record.bounds[2] as u64,
                record.bounds[3] as u64,
                record.bounds[4] as u64,
                record.bounds[5] as u64,
            ]
            .into_iter()
            .fold(hash, mix)
        })
}

fn mix(hash: u64, value: u64) -> u64 {
    (hash ^ value).wrapping_mul(0x100000001b3)
}

fn reference_2d(image: &LabelImage) -> Vec<RegionRecord> {
    let labels = image.labels();
    let (width, height) = (image.width(), image.height());
    let max_label = labels.iter().copied().max().unwrap_or(0);
    let mut records = Vec::new();
    for id in 1..=max_label {
        let mut count = 0u64;
        let mut sum_x = 0.0;
        let mut sum_y = 0.0;
        let mut minimum = [width, height];
        let mut maximum = [0; 2];
        let mut perimeter = 0u64;
        for (index, &label) in labels.iter().enumerate() {
            if label != id {
                continue;
            }
            let x = index as u32 % width;
            let y = index as u32 / width;
            count += 1;
            sum_x += x as f64;
            sum_y += y as f64;
            minimum[0] = minimum[0].min(x);
            minimum[1] = minimum[1].min(y);
            maximum[0] = maximum[0].max(x);
            maximum[1] = maximum[1].max(y);
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = x as i64 + dx;
                let ny = y as i64 + dy;
                if nx < 0
                    || ny < 0
                    || nx >= width as i64
                    || ny >= height as i64
                    || labels[ny as usize * width as usize + nx as usize] != id
                {
                    perimeter += 1;
                }
            }
        }
        if count == 0 {
            continue;
        }
        let perimeter = perimeter as f64;
        records.push(RegionRecord {
            id,
            pixel_area: count,
            physical_area: None,
            centroid: [sum_x / count as f64, sum_y / count as f64],
            bounds: [minimum[0], minimum[1], maximum[0] + 1, maximum[1] + 1],
            perimeter,
            circularity: (perimeter > 0.0)
                .then(|| 4.0 * std::f64::consts::PI * count as f64 / perimeter.powi(2)),
        });
    }
    records
}

fn reference_3d(volume: &VolumeLabelImage) -> Vec<VolumeRegionRecord> {
    let labels = volume.labels();
    let [width, height, _depth] = volume.extent();
    let max_label = labels.iter().copied().max().unwrap_or(0);
    let mut records = Vec::new();
    for id in 1..=max_label {
        let mut count = 0u64;
        let mut sums = [0.0; 3];
        let mut minimum = [width, height, volume.extent()[2]];
        let mut maximum = [0; 3];
        for (index, &label) in labels.iter().enumerate() {
            if label != id {
                continue;
            }
            let x = index as u32 % width;
            let y = (index as u32 / width) % height;
            let z = index as u32 / (width * height);
            count += 1;
            sums[0] += x as f64;
            sums[1] += y as f64;
            sums[2] += z as f64;
            minimum[0] = minimum[0].min(x);
            minimum[1] = minimum[1].min(y);
            minimum[2] = minimum[2].min(z);
            maximum[0] = maximum[0].max(x);
            maximum[1] = maximum[1].max(y);
            maximum[2] = maximum[2].max(z);
        }
        if count == 0 {
            continue;
        }
        records.push(VolumeRegionRecord {
            id,
            voxel_count: count,
            physical_volume: None,
            centroid: [
                sums[0] / count as f64,
                sums[1] / count as f64,
                sums[2] / count as f64,
            ],
            physical_centroid: None,
            bounds: [
                minimum[0],
                minimum[1],
                minimum[2],
                maximum[0] + 1,
                maximum[1] + 1,
                maximum[2] + 1,
            ],
        });
    }
    records
}
