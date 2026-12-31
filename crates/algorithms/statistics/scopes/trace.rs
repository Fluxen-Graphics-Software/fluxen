use super::Scopes;

const MAX_WAVE_COLUMNS: usize = 512;
const MAX_SCOPE_BINS: usize = 512;
const MAX_SOURCE_COLUMNS: usize = 4096;

/// Top-down, row-major coverage for a scope preview.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopeTrace {
    /// Number of columns in the coverage plane.
    pub width: usize,
    /// Number of rows in the coverage plane.
    pub height: usize,
    /// Coverage from 0 (clear) to 255 (opaque), with one byte per texel.
    pub opacity: Vec<u8>,
}

impl Scopes {
    /// Draw a waveform preview with higher luma toward the top.
    ///
    /// Source columns map proportionally into at most 512 display columns.
    /// Counts assigned to the same display bin are summed with saturation.
    /// Occupied bins get logarithmic coverage relative to the largest count.
    /// A vertical one-texel halo uses three quarters of the bin's coverage.
    /// Returns None for an invalid waveform shape. An empty histogram draws clear.
    pub fn waveform_trace(&self) -> Option<ScopeTrace> {
        self.waveform_trace_at([MAX_WAVE_COLUMNS, MAX_SCOPE_BINS])
    }

    /// Draw a waveform preview no larger than the requested physical texel extent.
    ///
    /// When reducing, each output bin keeps the largest count from its assigned
    /// cells in the bounded waveform before logarithmic coverage and halo.
    /// A zero display dimension or an invalid waveform returns None.
    pub fn waveform_trace_at(&self, limit: [usize; 2]) -> Option<ScopeTrace> {
        let bins = self.config.bins;
        let columns = self.waveform.len();
        if !(2..=MAX_SCOPE_BINS).contains(&bins)
            || !(1..=MAX_SOURCE_COLUMNS).contains(&columns)
            || columns != self.roi.width as usize
            || self.waveform.iter().any(|column| column.bins.len() != bins)
        {
            return None;
        }
        let width = columns.min(MAX_WAVE_COLUMNS);
        let mut counts = vec![0u64; width * bins];
        for (source_x, column) in self.waveform.iter().enumerate() {
            let x = source_x * width / columns;
            for (y, &count) in column.bins.iter().rev().enumerate() {
                let cell = &mut counts[y * width + x];
                *cell = cell.saturating_add(count);
            }
        }
        let (extent, counts) = reduce_peaks(counts.into_iter(), [width, bins], limit)?;
        let [width, height] = extent;
        Some(ScopeTrace {
            width,
            height,
            opacity: spread(&log_coverage(counts), extent, false, &[3]),
        })
    }

    /// Draw a vectorscope preview with Cb right and Cr up.
    ///
    /// Occupied bins get logarithmic coverage relative to the largest count.
    /// Each axis adds a halo of three quarters at one texel and half at two
    /// texels. Diagonal falloff is separable, overlaps use the maximum, and
    /// the halo clips to the plane. Returns None for an invalid table shape.
    /// An empty histogram draws clear.
    pub fn vectorscope_trace(&self) -> Option<ScopeTrace> {
        self.vectorscope_trace_at([MAX_SCOPE_BINS; 2])
    }

    /// Draw a vectorscope preview no larger than the requested physical texel extent.
    ///
    /// When reducing, each output bin keeps the largest count from its assigned
    /// cells before logarithmic coverage and halo. A zero display dimension or
    /// an invalid vectorscope returns None.
    pub fn vectorscope_trace_at(&self, limit: [usize; 2]) -> Option<ScopeTrace> {
        let bins = self.config.bins;
        if !(2..=MAX_SCOPE_BINS).contains(&bins) || self.vectorscope.bins.len() != bins * bins {
            return None;
        }
        let counts = self
            .vectorscope
            .bins
            .chunks_exact(bins)
            .rev()
            .flatten()
            .copied();
        let (extent, counts) = reduce_peaks(counts, [bins; 2], limit)?;
        let [width, height] = extent;
        let coverage = log_coverage(counts);
        let horizontal = spread(&coverage, extent, true, &[3, 2]);
        Some(ScopeTrace {
            width,
            height,
            opacity: spread(&horizontal, extent, false, &[3, 2]),
        })
    }
}

fn reduce_peaks(
    counts: impl Iterator<Item = u64>,
    [source_width, source_height]: [usize; 2],
    [max_width, max_height]: [usize; 2],
) -> Option<([usize; 2], Vec<u64>)> {
    let width = source_width.min(max_width);
    let height = source_height.min(max_height);
    if width == 0 || height == 0 {
        return None;
    }
    if [width, height] == [source_width, source_height] {
        return Some(([width, height], counts.collect()));
    }
    let mut result = vec![0u64; width * height];
    for (index, count) in counts.enumerate().filter(|(_, count)| *count != 0) {
        let x = (index % source_width) * width / source_width;
        let y = (index / source_width) * height / source_height;
        let cell = &mut result[y * width + x];
        *cell = (*cell).max(count);
    }
    Some(([width, height], result))
}

fn log_coverage(counts: Vec<u64>) -> Vec<u8> {
    let peak = (counts.iter().copied().max().unwrap_or(0) as f64).ln_1p();
    counts
        .into_iter()
        .map(|count| {
            if count == 0 {
                0
            } else {
                (255. * ((count as f64).ln_1p() / peak)).round().max(1.) as u8
            }
        })
        .collect()
}

fn spread(
    coverage: &[u8],
    [width, height]: [usize; 2],
    horizontal: bool,
    weights: &[u16],
) -> Vec<u8> {
    let mut output = coverage.to_vec();
    let stride = if horizontal { 1 } else { width };
    let bound = if horizontal { width } else { height };
    for (index, &value) in coverage.iter().enumerate().filter(|(_, value)| **value > 0) {
        let coordinate = (index / stride) % bound;
        for (offset, &weight) in weights.iter().enumerate() {
            let distance = offset + 1;
            let opacity = (u16::from(value) * weight / 4) as u8;
            if coordinate >= distance {
                let neighbor = &mut output[index - distance * stride];
                *neighbor = (*neighbor).max(opacity);
            }
            if coordinate + distance < bound {
                let neighbor = &mut output[index + distance * stride];
                *neighbor = (*neighbor).max(opacity);
            }
        }
    }
    output
}
