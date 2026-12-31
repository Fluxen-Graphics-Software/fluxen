struct Job {
    width: u32,
    x: u32,
    y: u32,
    reference_slot: u32,
    reference_id: u32,
    ordinal: u32,
}

struct Moments {
    reference_id: u32,
    ordinal: u32,
    sum: u32,
    sum_squared: u32,
    product_sum: u32,
}

@group(0) @binding(0) var<storage, read> current: array<u32>;
@group(0) @binding(1) var<storage, read> references: array<u32>;
@group(0) @binding(2) var<storage, read> jobs: array<Job>;
@group(0) @binding(3) var<storage, read_write> moments: array<Moments>;

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.x;
    if (row >= arrayLength(&jobs)) {
        return;
    }
    let job = jobs[row];
    let start = job.reference_slot * 121u;
    var sum = 0u;
    var sum_squared = 0u;
    var product_sum = 0u;
    for (var sample = 0u; sample < 121u; sample += 1u) {
        let index = (job.y + sample / 11u) * job.width + job.x + sample % 11u;
        let value = current[index];
        sum += value;
        sum_squared += value * value;
        product_sum += references[start + sample] * value;
    }
    moments[row] = Moments(job.reference_id, job.ordinal, sum, sum_squared, product_sum);
}
