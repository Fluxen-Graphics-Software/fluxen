@group(0) @binding(0) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> output: array<atomic<u32>>;

const COMPACT_MAGIC: u32 = 0xfffffffcu;
const COMPACT_VERSION: u32 = 1u;
const NO_ERROR_SLOT: u32 = 0xffffffffu;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&counts)) {
        atomicStore(&counts[id.x], 0u);
    }
    if (id.x == 0u) {
        atomicStore(&output[0], COMPACT_MAGIC);
        atomicStore(&output[1], COMPACT_VERSION);
        atomicStore(&output[2], 0u);
        atomicStore(&output[3], 0u);
        atomicStore(&output[4], NO_ERROR_SLOT);
    }
}
