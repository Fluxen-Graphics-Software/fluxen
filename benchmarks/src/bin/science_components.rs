use std::hint::black_box;
use std::time::{Duration, Instant};

use motionforge::scientific::{
    BinaryMask, Connectivity, connected_components,
    volume::{VolumeConnectivity, VolumeMask, connected_components_3d},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (width, height) = (512_u32, 512_u32);
    for (name, values) in [
        ("dense", vec![1; (width * height) as usize]),
        ("checkerboard", checkerboard(width, height)),
        ("deterministic-noise", deterministic_noise(width, height)),
    ] {
        let mask = BinaryMask::new(width, height, values)?;
        let expected = reference_components(&mask, Connectivity::Eight);
        let actual = connected_components(&mask, Connectivity::Eight)?;
        assert_eq!(actual.labels(), expected, "case={name}");
        let baseline = measure(|| {
            black_box(reference_components(black_box(&mask), Connectivity::Eight));
        });
        let optimized = measure(|| {
            black_box(connected_components(black_box(&mask), Connectivity::Eight).unwrap());
        });
        println!(
            "benchmark=science_components case={name} width={width} height={height} connectivity=eight warmups=1 samples=5 baseline_median_ms={:.3} current_median_ms={:.3} labels={} checksum={:016x}",
            median_ms(&baseline),
            median_ms(&optimized),
            expected.iter().copied().max().unwrap_or(0),
            checksum(&expected),
        );
    }

    let (width, height, depth) = (64_u32, 64_u32, 16_u32);
    let volume = VolumeMask::new(
        width,
        height,
        depth,
        deterministic_noise_3d(width, height, depth),
    )?;
    let expected = reference_components_3d(&volume, VolumeConnectivity::TwentySix);
    let actual = connected_components_3d(&volume, VolumeConnectivity::TwentySix)?;
    assert_eq!(actual.labels(), expected);
    let baseline = measure(|| {
        black_box(reference_components_3d(
            black_box(&volume),
            VolumeConnectivity::TwentySix,
        ));
    });
    let optimized = measure(|| {
        black_box(
            connected_components_3d(black_box(&volume), VolumeConnectivity::TwentySix).unwrap(),
        );
    });
    println!(
        "benchmark=science_components case=3d-deterministic-noise width={width} height={height} depth={depth} connectivity=26 warmups=1 samples=5 baseline_median_ms={:.3} current_median_ms={:.3} labels={} checksum={:016x}",
        median_ms(&baseline),
        median_ms(&optimized),
        expected.iter().copied().max().unwrap_or(0),
        checksum(&expected),
    );
    Ok(())
}

fn measure(mut operation: impl FnMut()) -> Vec<Duration> {
    operation();
    let mut values = (0..5)
        .map(|_| {
            let start = Instant::now();
            operation();
            start.elapsed()
        })
        .collect::<Vec<_>>();
    values.sort_unstable();
    values
}

fn median_ms(samples: &[Duration]) -> f64 {
    samples[samples.len() / 2].as_secs_f64() * 1000.0
}

fn checkerboard(width: u32, height: u32) -> Vec<u8> {
    (0..height)
        .flat_map(|y| (0..width).map(move |x| u8::from((x + y) % 2 == 0)))
        .collect()
}

fn deterministic_noise(width: u32, height: u32) -> Vec<u8> {
    let mut state = 0x6d2b_79f5_u32;
    (0..width * height)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            u8::from(state.is_multiple_of(2))
        })
        .collect()
}

fn deterministic_noise_3d(width: u32, height: u32, depth: u32) -> Vec<u8> {
    let mut state = 0xa511_e9b3_u32;
    (0..width * height * depth)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            u8::from(state.is_multiple_of(2))
        })
        .collect()
}

fn reference_components(mask: &BinaryMask, connectivity: Connectivity) -> Vec<u32> {
    let (width, height) = (mask.width(), mask.height());
    let mut labels = vec![0; mask.values().len()];
    let mut next = 1_u32;
    for start in 0..labels.len() {
        if mask.values()[start] == 0 || labels[start] != 0 {
            continue;
        }
        labels[start] = next;
        let mut queue = std::collections::VecDeque::from([start]);
        while let Some(index) = queue.pop_front() {
            for (x, y) in allocated_neighbors(
                index as u32 % width,
                index as u32 / width,
                width,
                height,
                connectivity,
            ) {
                let neighbor = (y * width + x) as usize;
                if mask.values()[neighbor] != 0 && labels[neighbor] == 0 {
                    labels[neighbor] = next;
                    queue.push_back(neighbor);
                }
            }
        }
        next += 1;
    }
    labels
}

fn allocated_neighbors(
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    connectivity: Connectivity,
) -> Vec<(u32, u32)> {
    let mut result = Vec::with_capacity(8);
    for dy in -1_i32..=1 {
        for dx in -1_i32..=1 {
            if (dx == 0 && dy == 0) || (connectivity == Connectivity::Four && dx != 0 && dy != 0) {
                continue;
            }
            let nx = x as i32 + dx;
            let ny = y as i32 + dy;
            if nx >= 0 && ny >= 0 && nx < width as i32 && ny < height as i32 {
                result.push((nx as u32, ny as u32));
            }
        }
    }
    result
}

fn checksum(labels: &[u32]) -> u64 {
    labels.iter().fold(0xcbf29ce484222325, |hash, label| {
        (hash ^ u64::from(*label)).wrapping_mul(0x100000001b3)
    })
}

fn reference_components_3d(mask: &VolumeMask, connectivity: VolumeConnectivity) -> Vec<u32> {
    let [width, height, depth] = mask.extent();
    let plane = width as usize * height as usize;
    let mut labels = vec![0; mask.values().len()];
    let mut next = 1_u32;
    for start in 0..labels.len() {
        if mask.values()[start] == 0 || labels[start] != 0 {
            continue;
        }
        labels[start] = next;
        let mut queue = std::collections::VecDeque::from([start]);
        while let Some(index) = queue.pop_front() {
            let z = (index / plane) as u32;
            let remainder = index % plane;
            let y = (remainder / width as usize) as u32;
            let x = (remainder % width as usize) as u32;
            for (nx, ny, nz) in allocated_neighbors_3d(x, y, z, width, height, depth, connectivity)
            {
                let neighbor = nz as usize * plane + ny as usize * width as usize + nx as usize;
                if mask.values()[neighbor] != 0 && labels[neighbor] == 0 {
                    labels[neighbor] = next;
                    queue.push_back(neighbor);
                }
            }
        }
        next += 1;
    }
    labels
}

fn allocated_neighbors_3d(
    x: u32,
    y: u32,
    z: u32,
    width: u32,
    height: u32,
    depth: u32,
    connectivity: VolumeConnectivity,
) -> Vec<(u32, u32, u32)> {
    let mut result = Vec::with_capacity(26);
    for dz in -1_i32..=1 {
        for dy in -1_i32..=1 {
            for dx in -1_i32..=1 {
                let changed_axes = u8::from(dx != 0) + u8::from(dy != 0) + u8::from(dz != 0);
                if changed_axes == 0
                    || (connectivity == VolumeConnectivity::Six && changed_axes != 1)
                    || (connectivity == VolumeConnectivity::Eighteen && changed_axes == 3)
                {
                    continue;
                }
                let (nx, ny, nz) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
                if nx >= 0
                    && ny >= 0
                    && nz >= 0
                    && nx < width as i32
                    && ny < height as i32
                    && nz < depth as i32
                {
                    result.push((nx as u32, ny as u32, nz as u32));
                }
            }
        }
    }
    result
}
