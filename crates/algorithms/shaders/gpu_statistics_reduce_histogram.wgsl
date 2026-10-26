struct PartialHistogram {
    bins: array<u32>,
};

struct Histogram {
    bins: array<atomic<u32>>,
};

@group(0) @binding(0) var<storage, read> partials: PartialHistogram;
@group(0) @binding(1) var<storage, read_write> histogram: Histogram;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < 256u) {
        var offset = id.x;
        var total = 0u;
        while (offset < arrayLength(&partials.bins)) {
            total = total + partials.bins[offset];
            offset = offset + 256u;
        }
        atomicStore(&histogram.bins[id.x], total);
    }
}
