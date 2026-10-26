struct Histogram {
    bins: array<atomic<u32>>,
};

struct Lut {
    values: array<u32, 256>,
};

@group(0) @binding(0) var<storage, read> histogram: Histogram;
@group(0) @binding(1) var<storage, read_write> lut: Lut;

@compute @workgroup_size(1)
fn main() {
    var total = 0u;
    var first_nonzero = 0u;
    var found_first = false;
    for (var index = 0u; index < 256u; index = index + 1u) {
        let count = atomicLoad(&histogram.bins[index]);
        total = total + count;
        if (count > 0u && !found_first) {
            first_nonzero = index;
            found_first = true;
        }
    }
    let first_count = atomicLoad(&histogram.bins[first_nonzero]);
    let denominator = max(total - first_count, 1u);
    var cumulative = 0u;
    for (var index = 0u; index < 256u; index = index + 1u) {
        cumulative = cumulative + atomicLoad(&histogram.bins[index]);
        let numerator = max(cumulative, first_count) - first_count;
        let scaled = numerator * 255u;
        lut.values[index] = min(scaled / denominator, 255u);
    }
}
