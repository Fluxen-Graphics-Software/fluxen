struct Histogram {
    bins: array<atomic<u32>>,
};

@group(0) @binding(0) var<storage, read_write> histogram: Histogram;
@group(0) @binding(1) var<storage, read_write> partials: Histogram;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&histogram.bins)) {
        atomicStore(&histogram.bins[id.x], 0u);
    }
    if (id.x < arrayLength(&partials.bins)) {
        atomicStore(&partials.bins[id.x], 0u);
    }
}
