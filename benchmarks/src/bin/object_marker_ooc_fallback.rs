use std::{
    collections::BTreeMap,
    error::Error,
    fs, io,
    path::PathBuf,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use motionforge::algorithms::{
    ObjectMarkerOutOfCoreFallbackOptions, ObjectMarkerOutOfCoreFallbackPlan,
    ObjectMarkerOutOfCorePageOrder, ObjectMarkerOutOfCoreStatsPageSink,
    ObjectMarkerOutOfCoreStatsPageSource,
};

struct StatsSource {
    width: u32,
    labels: Vec<u32>,
    distances: Vec<f32>,
    peaks: Vec<u8>,
}

impl ObjectMarkerOutOfCoreStatsPageSource for StatsSource {
    fn read_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        labels: &mut [u32],
        distances: &mut [f32],
        peaks: &mut [u8],
    ) -> io::Result<()> {
        for y in 0..extent[1] {
            let source = ((origin[1] + y) * self.width + origin[0]) as usize;
            let target = (y * extent[0]) as usize;
            let count = extent[0] as usize;
            labels[target..target + count].copy_from_slice(&self.labels[source..source + count]);
            distances[target..target + count]
                .copy_from_slice(&self.distances[source..source + count]);
            peaks[target..target + count].copy_from_slice(&self.peaks[source..source + count]);
        }
        Ok(())
    }
}

#[derive(Default)]
struct MarkerSink {
    width: u32,
    output: Vec<u8>,
}

impl ObjectMarkerOutOfCoreStatsPageSink for MarkerSink {
    fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
        self.width = extent[0];
        self.output = vec![u8::MAX; (extent[0] * extent[1]) as usize];
        Ok(())
    }

    fn write_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        markers: &[u8],
    ) -> io::Result<()> {
        for y in 0..extent[1] {
            let source = (y * extent[0]) as usize;
            let target = ((origin[1] + y) * self.width + origin[0]) as usize;
            let count = extent[0] as usize;
            self.output[target..target + count].copy_from_slice(&markers[source..source + count]);
        }
        Ok(())
    }

    fn commit(&mut self) -> io::Result<()> {
        Ok(())
    }

    fn abort(&mut self) -> io::Result<()> {
        self.output.clear();
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let warmups = env_usize("MOTIONFORGE_OOC_FALLBACK_WARMUPS", 3)?;
    let samples = env_usize("MOTIONFORGE_OOC_FALLBACK_SAMPLES", 7)?;
    let extents = env_values(
        "MOTIONFORGE_OOC_FALLBACK_EXTENTS",
        &["640x360", "1920x1080"],
    );
    let patterns = env_values(
        "MOTIONFORGE_OOC_FALLBACK_PATTERNS",
        &["sparse", "dense", "fragmented", "checkerboard"],
    );
    let scratch = scratch_root()?;
    fs::create_dir(&scratch)?;
    println!(
        "Object Marker OOC fallback reduction; page=128x128; warmups={warmups}; samples={samples}; parity=independent CPU reference"
    );
    for extent in extents {
        let (width, height) = parse_extent(&extent)?;
        for pattern in &patterns {
            let (labels, distances, peaks) = fixture(width, height, pattern);
            let expected = cpu_reference(&labels, &distances, &peaks);
            let plan = ObjectMarkerOutOfCoreFallbackPlan::new(width, height, 128, 128)?;
            let options = ObjectMarkerOutOfCoreFallbackOptions {
                scratch_directory: scratch.clone(),
                maximum_scratch_bytes: plan.scratch_bytes(),
                maximum_page_working_bytes: plan.maximum_page_working_bytes(),
                page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
                upstream_ccl_status: 0,
            };
            let mut timings = Vec::with_capacity(samples);
            for sample in 0..warmups + samples {
                let mut source = StatsSource {
                    width,
                    labels: labels.clone(),
                    distances: distances.clone(),
                    peaks: peaks.clone(),
                };
                let mut sink = MarkerSink::default();
                let started = Instant::now();
                let report = plan.execute(&mut source, &mut sink, &options, |_| false)?;
                let elapsed = started.elapsed();
                if sink.output != expected {
                    return Err(format!(
                        "{pattern} {width}x{height} marker output differs from CPU oracle"
                    )
                    .into());
                }
                if report.page_working_bytes != plan.maximum_page_working_bytes() {
                    return Err("page working-set report differs from fallback plan".into());
                }
                if sample >= warmups {
                    timings.push(elapsed);
                }
            }
            let (median, p95) = quantiles(&mut timings);
            println!(
                "pattern={pattern} extent={width}x{height} pages={} page_working_bytes={} median_ms={:.3} p95_ms={:.3} samples_ms={:?} exact_cpu_output=true",
                plan.page_count(),
                plan.maximum_page_working_bytes(),
                median.as_secs_f64() * 1000.0,
                p95.as_secs_f64() * 1000.0,
                timings
                    .iter()
                    .map(|duration| duration.as_secs_f64() * 1000.0)
                    .collect::<Vec<_>>()
            );
        }
    }
    fs::remove_dir_all(scratch)?;
    Ok(())
}

fn fixture(width: u32, height: u32, pattern: &str) -> (Vec<u32>, Vec<f32>, Vec<u8>) {
    let count = (width * height) as usize;
    let mut labels = vec![0; count];
    let mut distances = vec![0.0; count];
    let mut peaks = vec![0; count];
    for y in 0..height {
        for x in 0..width {
            let index = (y * width + x) as usize;
            let label = match pattern {
                "sparse" => ((x as i64 - width as i64 / 2).pow(2)
                    + (y as i64 - height as i64 / 2).pow(2)
                    <= 48_i64 * 48)
                    .then_some(1),
                "dense" => Some(1),
                "fragmented" => {
                    ((x * 17 + y * 29 + x * y * 11) % 23 < 9).then_some(index as u32 + 1)
                }
                "checkerboard" => ((x + y) % 2 == 0).then_some(index as u32 + 1),
                _ => unreachable!(),
            };
            labels[index] = label.unwrap_or(0);
            distances[index] = ((index * 31) % 127) as f32 - 19.0;
            peaks[index] = u8::from(label.is_some() && index.is_multiple_of(257));
        }
    }
    (labels, distances, peaks)
}

fn cpu_reference(labels: &[u32], distances: &[f32], peaks: &[u8]) -> Vec<u8> {
    let mut records = BTreeMap::<u32, (bool, f32, usize)>::new();
    for (index, &label) in labels.iter().enumerate() {
        if label == 0 {
            continue;
        }
        let distance = distances[index].max(0.0);
        let record = records
            .entry(label)
            .or_insert((false, f32::NEG_INFINITY, usize::MAX));
        record.0 |= peaks[index] == 1;
        if distance > record.1 || (distance == record.1 && index < record.2) {
            record.1 = distance;
            record.2 = index;
        }
    }
    labels
        .iter()
        .enumerate()
        .map(|(index, label)| {
            u8::from(
                *label != 0
                    && (peaks[index] == 1 || (!records[label].0 && records[label].2 == index)),
            )
        })
        .collect()
}

fn quantiles(samples: &mut [Duration]) -> (Duration, Duration) {
    samples.sort_unstable();
    let p95 = samples
        .len()
        .saturating_mul(95)
        .div_ceil(100)
        .saturating_sub(1);
    (samples[samples.len() / 2], samples[p95])
}

fn env_usize(name: &str, default: usize) -> Result<usize, Box<dyn Error>> {
    match std::env::var(name) {
        Ok(value) => Ok(value.parse::<usize>()?),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

fn env_values<'a>(name: &str, defaults: &'a [&'a str]) -> Vec<String> {
    std::env::var(name)
        .map(|value| value.split(',').map(str::to_owned).collect())
        .unwrap_or_else(|_| defaults.iter().map(|value| (*value).to_owned()).collect())
}

fn parse_extent(value: &str) -> Result<(u32, u32), Box<dyn Error>> {
    let (width, height) = value
        .split_once('x')
        .ok_or_else(|| format!("invalid extent {value:?}; expected WIDTHxHEIGHT"))?;
    Ok((width.parse()?, height.parse()?))
}

fn scratch_root() -> Result<PathBuf, Box<dyn Error>> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    Ok(std::env::temp_dir().join(format!(
        "motionforge-ooc-fallback-{}-{nonce}",
        std::process::id()
    )))
}
