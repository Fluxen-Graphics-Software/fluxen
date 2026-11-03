struct ContourEdgeOutput {
    cycle_id: u32,
    rank: u32,
}

@group(0) @binding(0) var<storage, read> successors: array<u32>;
@group(0) @binding(1) var<storage, read> cycles: array<u32>;
@group(0) @binding(2) var<storage, read> ranks: array<u32>;
@group(0) @binding(3) var<storage, read> counts: array<u32>;
@group(0) @binding(4) var<storage, read_write> output: array<ContourEdgeOutput>;
@group(0) @binding(5) var<uniform> params: vec4<u32>;

const INACTIVE: u32 = 0xffffffffu;
const ERROR: u32 = 0xfffffffdu;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&successors)) { return; }
    let successor = successors[id.x];
    output[id.x] = ContourEdgeOutput(INACTIVE, 0u);
    if (successor == ERROR) {
        output[id.x] = ContourEdgeOutput(ERROR, 2u);
        return;
    }
    if (successor == INACTIVE) { return; }

    let cycle = cycles[id.x];
    let length = counts[cycle];
    if (length == 0u) {
        output[id.x] = ContourEdgeOutput(ERROR, 2u);
        return;
    }
    let size = params.xy;
    let pixel = id.x / 4u;
    let x = i32(pixel % size.x);
    let y = i32(pixel / size.x);
    let direction = id.x % 4u;
    let start = array<vec2<i32>, 4>(
        vec2<i32>(x, y), vec2<i32>(x + 1, y),
        vec2<i32>(x + 1, y + 1), vec2<i32>(x, y + 1)
    )[direction];
    let rank = ranks[id.x];
    let previous_rank = select(rank - 1u, length - 1u, rank == 0u);
    let offsets = array<vec2<i32>, 4>(
        vec2<i32>(-1, -1), vec2<i32>(0, -1),
        vec2<i32>(0, 0), vec2<i32>(-1, 0)
    );
    let directions = array<u32, 4>(1u, 2u, 3u, 0u);
    var previous_direction = 0xffffffffu;
    for (var i = 0u; i < 4u; i++) {
        let cx = start.x + offsets[i].x;
        let cy = start.y + offsets[i].y;
        if (cx < 0 || cy < 0 || cx >= i32(size.x) || cy >= i32(size.y)) { continue; }
        let candidate = (u32(cy) * size.x + u32(cx)) * 4u + directions[i];
        if (successors[candidate] != INACTIVE
            && successors[candidate] != ERROR
            && cycles[candidate] == cycle
            && ranks[candidate] == previous_rank) {
            previous_direction = directions[i];
        }
    }
    if (previous_direction == 0xffffffffu) {
        output[id.x] = ContourEdgeOutput(ERROR, 2u);
        return;
    }
    if (previous_direction != direction) {
        output[id.x] = ContourEdgeOutput(cycle, rank);
    }
}
