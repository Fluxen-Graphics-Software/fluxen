struct Job {
    width: u32,
    x: u32,
    y: u32,
    reference_slot: u32,
    reference_id: u32,
    ordinal: u32,
}

struct Score {
    reference_id: u32,
    ordinal: u32,
    status: u32,
    bits: u32,
}

@group(0) @binding(0) var<storage, read> current: array<f32>;
@group(0) @binding(1) var<storage, read> references: array<f32>;
@group(0) @binding(2) var<storage, read> jobs: array<Job>;
@group(0) @binding(3) var<storage, read_write> scores: array<Score>;

fn current_index(job: Job, sample: u32) -> u32 {
    return (job.y + sample / 11u) * job.width + job.x + sample % 11u;
}

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.x;
    if (row >= arrayLength(&jobs)) {
        return;
    }
    let job = jobs[row];
    let start = job.reference_slot * 121u;
    var reference_sum = 0.0;
    var current_sum = 0.0;
    for (var sample = 0u; sample < 121u; sample += 1u) {
        reference_sum += references[start + sample];
        current_sum += current[current_index(job, sample)];
    }
    let reference_mean = reference_sum / 121.0;
    let current_mean = current_sum / 121.0;
    var reference_energy = 0.0;
    var current_energy = 0.0;
    var cross = 0.0;
    for (var sample = 0u; sample < 121u; sample += 1u) {
        let a = references[start + sample] - reference_mean;
        let b = current[current_index(job, sample)] - current_mean;
        reference_energy += a * a;
        current_energy += b * b;
        cross += a * b;
    }
    if (reference_energy <= 121.0e-10 || current_energy <= 121.0e-10) {
        scores[row] = Score(job.reference_id, job.ordinal, 0u, 0u);
        return;
    }
    let ncc = clamp(cross / sqrt(reference_energy * current_energy), -1.0, 1.0);
    scores[row] = Score(job.reference_id, job.ordinal, 1u, bitcast<u32>(ncc));
}
