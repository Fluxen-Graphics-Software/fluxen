use std::{
    collections::VecDeque,
    error::Error,
    fs, io,
    path::PathBuf,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use motionforge::algorithms::{
    ObjectMarkerConnectivity, ObjectMarkerOutOfCoreCclOptions, ObjectMarkerOutOfCoreCclPlan,
    ObjectMarkerOutOfCorePageOrder, ObjectMarkerOutOfCorePageSink, ObjectMarkerOutOfCorePageSource,
};

struct MaskSource {
    width: u32,
    pixels: Vec<u8>,
}

impl ObjectMarkerOutOfCorePageSource for MaskSource {
    fn read_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        destination: &mut [u8],
    ) -> io::Result<()> {
        for y in 0..extent[1] {
            let source_start = ((origin[1] + y) * self.width + origin[0]) as usize;
            let row_start = (y * extent[0]) as usize;
            destination[row_start..row_start + extent[0] as usize]
                .copy_from_slice(&self.pixels[source_start..source_start + extent[0] as usize]);
        }
        Ok(())
    }
}

#[derive(Default)]
struct LabelSink {
    width: u32,
    labels: Vec<u32>,
}

impl ObjectMarkerOutOfCorePageSink for LabelSink {
    fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
        self.width = extent[0];
        self.labels = vec![u32::MAX; (extent[0] * extent[1]) as usize];
        Ok(())
    }

    fn write_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        labels: &[u32],
    ) -> io::Result<()> {
        for y in 0..extent[1] {
            let source_start = (y * extent[0]) as usize;
            let destination_start = ((origin[1] + y) * self.width + origin[0]) as usize;
            let row_length = extent[0] as usize;
            self.labels[destination_start..destination_start + row_length]
                .copy_from_slice(&labels[source_start..source_start + row_length]);
        }
        Ok(())
    }

    fn commit(&mut self) -> io::Result<()> {
        Ok(())
    }

    fn abort(&mut self) -> io::Result<()> {
        self.labels.clear();
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let warmups = env_usize("MOTIONFORGE_OOC_CCL_WARMUPS", 3)?;
    let samples = env_usize("MOTIONFORGE_OOC_CCL_SAMPLES", 7)?;
    let scratch_root = scratch_root()?;
    fs::create_dir(&scratch_root)?;
    println!(
        "Object Marker out-of-core CCL benchmark; page=128x128; connectivity=Eight; warmups={warmups}; samples={samples}; parity=independent CPU BFS"
    );

    for (width, height) in [(640, 360), (1920, 1080)] {
        for pattern in ["sparse", "fragmented", "checkerboard", "serpentine"] {
            let pixels = fixture(width, height, pattern);
            let expected = cpu_labels(&pixels, width, height);
            let plan = ObjectMarkerOutOfCoreCclPlan::new(width, height, 128, 128)?;
            let options = ObjectMarkerOutOfCoreCclOptions {
                scratch_directory: scratch_root.clone(),
                maximum_scratch_bytes: plan.scratch_bytes(),
                maximum_page_working_bytes: plan.maximum_page_working_bytes(),
                connectivity: ObjectMarkerConnectivity::Eight,
                page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
            };
            let mut timings = Vec::with_capacity(samples);
            for sample in 0..warmups + samples {
                let mut source = MaskSource {
                    width,
                    pixels: pixels.clone(),
                };
                let mut sink = LabelSink::default();
                let started = Instant::now();
                let report = plan.execute(&mut source, &mut sink, &options, |_| false)?;
                let elapsed = started.elapsed();
                if sink.labels != expected {
                    return Err(
                        format!("{pattern} {width}x{height} labels differ from CPU BFS").into(),
                    );
                }
                if report.page_working_bytes != plan.maximum_page_working_bytes() {
                    return Err("reported page working-set budget differs from the CCL plan".into());
                }
                if sample >= warmups {
                    timings.push(elapsed);
                }
            }
            let (median, p95) = quantiles(&mut timings);
            println!(
                "pattern={pattern} extent={width}x{height} pages={} page_working_bytes={} median_ms={:.3} p95_ms={:.3} samples_ms={:?} exact_cpu_labels=true",
                plan.page_count(),
                plan.maximum_page_working_bytes(),
                median.as_secs_f64() * 1_000.0,
                p95.as_secs_f64() * 1_000.0,
                timings
                    .iter()
                    .map(|duration| duration.as_secs_f64() * 1_000.0)
                    .collect::<Vec<_>>(),
            );
        }
    }

    fs::remove_dir_all(scratch_root)?;
    Ok(())
}

fn fixture(width: u32, height: u32, pattern: &str) -> Vec<u8> {
    let mut pixels = vec![0; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let foreground = match pattern {
                "sparse" => {
                    let center_a = (width / 3, height / 2);
                    let center_b = (width * 2 / 3, height / 2);
                    let in_disk = |center: (u32, u32)| {
                        let dx = i64::from(x) - i64::from(center.0);
                        let dy = i64::from(y) - i64::from(center.1);
                        dx * dx + dy * dy <= 48_i64 * 48
                    };
                    in_disk(center_a) || in_disk(center_b)
                }
                "fragmented" => (x * 17 + y * 29 + x * y * 11) % 23 < 9,
                "checkerboard" => (x + y) % 2 == 0,
                "serpentine" => {
                    y % 2 == 0
                        || (y % 2 == 1
                            && if (y / 2) % 2 == 0 {
                                x + 1 == width
                            } else {
                                x == 0
                            })
                }
                _ => unreachable!("benchmark fixture is selected from a fixed list"),
            };
            pixels[(y * width + x) as usize] = u8::from(foreground);
        }
    }
    pixels
}

fn cpu_labels(mask: &[u8], width: u32, height: u32) -> Vec<u32> {
    let mut labels = vec![0; mask.len()];
    let mut queue = VecDeque::new();
    for start in 0..mask.len() {
        if mask[start] == 0 || labels[start] != 0 {
            continue;
        }
        let canonical = start as u32 + 1;
        labels[start] = canonical;
        queue.push_back(start);
        while let Some(index) = queue.pop_front() {
            let x = index as i64 % i64::from(width);
            let y = index as i64 / i64::from(width);
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx < 0 || ny < 0 || nx >= i64::from(width) || ny >= i64::from(height) {
                        continue;
                    }
                    let neighbor = ny as usize * width as usize + nx as usize;
                    if mask[neighbor] != 0 && labels[neighbor] == 0 {
                        labels[neighbor] = canonical;
                        queue.push_back(neighbor);
                    }
                }
            }
        }
    }
    labels
}

fn quantiles(samples: &mut [Duration]) -> (Duration, Duration) {
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let p95_index = samples
        .len()
        .saturating_mul(95)
        .div_ceil(100)
        .saturating_sub(1);
    (median, samples[p95_index])
}

fn env_usize(name: &str, default: usize) -> Result<usize, Box<dyn Error>> {
    let value = match std::env::var(name) {
        Ok(value) => value.parse::<usize>()?,
        Err(std::env::VarError::NotPresent) => default,
        Err(error) => return Err(error.into()),
    };
    if value == 0 {
        return Err(format!("{name} must be positive").into());
    }
    Ok(value)
}

fn scratch_root() -> Result<PathBuf, Box<dyn Error>> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    Ok(std::env::temp_dir().join(format!(
        "motionforge-ooc-ccl-remap-{}-{nonce}",
        std::process::id()
    )))
}
