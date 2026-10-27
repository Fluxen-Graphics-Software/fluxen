struct Histogram {
    bins: array<atomic<u32>>,
};

struct Lut {
    values: array<u32, 256>,
};

struct Parameters {
    low_percentile: f32,
    high_percentile: f32,
    _padding: vec2<f32>,
};

@group(0) @binding(0) var<storage, read> histogram: Histogram;
@group(0) @binding(1) var<storage, read_write> lut: Lut;
@group(0) @binding(2) var<uniform> parameters: Parameters;

@compute @workgroup_size(1)
fn main() {
    var cumulative: u32 = 0u;
    var total: u32 = 0u;
    for (var index: u32 = 0u; index < 256u; index = index + 1u) {
        total = total + atomicLoad(&histogram.bins[index]);
    }
    var last_rank = 0u;
    if (total > 0u) {
        last_rank = total - 1u;
    }
    let low_target = u32(f32(last_rank) * parameters.low_percentile);
    let high_target = u32(f32(last_rank) * parameters.high_percentile);
    var low_bin = 0u;
    var high_bin = 255u;
    var found_low = false;
    var found_high = false;
    for (var index: u32 = 0u; index < 256u; index = index + 1u) {
        let count = atomicLoad(&histogram.bins[index]);
        cumulative = cumulative + count;
        if (cumulative >= low_target && !found_low) {
            low_bin = index;
            found_low = true;
        }
        if (cumulative >= high_target && !found_high) {
            high_bin = index;
            found_high = true;
        }
    }
    let span = max(high_bin - low_bin, 1u);
    for (var index: u32 = 0u; index < 256u; index = index + 1u) {
        let numerator = (max(index, low_bin) - low_bin) * 255u;
        lut.values[index] = clamp((numerator + span / 2u) / span, 0u, 255u);
    }
}
