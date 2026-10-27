use std::{fs, path::PathBuf};

use motionforge::{
    BufferBinding, BufferComputePass, BufferDesc, BufferUsage, TextureDesc, TextureUsage,
    graph::{Access, ComputePass, MixedComputePass, RenderGraph, ShaderId},
};

fn main() -> Result<(), String> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("allocation_plan/output");
    fs::create_dir_all(&root).map_err(|error| error.to_string())?;

    let texture = |usage| TextureDesc::rgba8_2d(8, 8, usage);
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(texture(TextureUsage::SAMPLED))
        .map_err(|error| error.to_string())?;
    let history = graph
        .import_history_texture(texture(TextureUsage::SAMPLED))
        .map_err(|error| error.to_string())?;
    let first_texture = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .map_err(|error| error.to_string())?;
    let second_texture = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .map_err(|error| error.to_string())?;
    let output_texture = graph
        .create_texture(texture(TextureUsage::SAMPLED | TextureUsage::STORAGE))
        .map_err(|error| error.to_string())?;
    let external_buffer = graph
        .import_buffer(BufferDesc::storage(64))
        .map_err(|error| error.to_string())?;
    let first_buffer = graph
        .create_buffer(BufferDesc::new(64, BufferUsage::STORAGE))
        .map_err(|error| error.to_string())?;
    let second_buffer = graph
        .create_buffer(BufferDesc::new(64, BufferUsage::STORAGE))
        .map_err(|error| error.to_string())?;

    graph
        .add_compute_pass(ComputePass {
            label: "first transient texture".into(),
            shader: ShaderId::new("examples.allocation.first-texture"),
            reads: vec![input],
            writes: vec![first_texture],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .map_err(|error| error.to_string())?;
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "second texture and first buffer".into(),
            shader: ShaderId::new("examples.allocation.second-texture"),
            reads: vec![first_texture],
            writes: vec![second_texture],
            buffer_bindings: vec![BufferBinding::storage(2, first_buffer, Access::Write)],
            buffer_reads: vec![],
            buffer_writes: vec![first_buffer],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .map_err(|error| error.to_string())?;
    graph
        .add_buffer_compute_pass(BufferComputePass {
            label: "second transient buffer".into(),
            shader: ShaderId::new("examples.allocation.second-buffer"),
            reads: vec![first_buffer, external_buffer],
            writes: vec![second_buffer],
            bindings: vec![
                BufferBinding::storage(0, first_buffer, Access::Read),
                BufferBinding::storage(1, external_buffer, Access::Read),
                BufferBinding::storage(2, second_buffer, Access::Write),
            ],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .map_err(|error| error.to_string())?;
    graph
        .add_compute_pass(ComputePass {
            label: "history-aware final texture".into(),
            shader: ShaderId::new("examples.allocation.final-texture"),
            reads: vec![second_texture, history],
            writes: vec![output_texture],
            workgroups: [1, 1, 1],
            parameters: vec![],
        })
        .map_err(|error| error.to_string())?;

    let plan = graph.finish().map_err(|error| error.to_string())?;
    let allocations = plan.allocation_plan();
    let records = allocations.resources();
    let transient_resources = records
        .iter()
        .filter(|record| record.slot.is_some())
        .count();
    let excluded_external = records
        .iter()
        .filter(|record| record.external && !record.history)
        .count();
    let excluded_history = records.iter().filter(|record| record.history).count();
    let assigned_slots = records
        .iter()
        .filter_map(|record| record.slot)
        .collect::<Vec<_>>();
    let slot_reuse = assigned_slots.len() > allocations.slot_count();

    let mut metrics = format!(
        "resource_records={}\ntransient_resources={}\nexcluded_external={}\nexcluded_history={}\nslot_count={}\npeak_live_resources={}\nslot_reuse={}\n",
        records.len(),
        transient_resources,
        excluded_external,
        excluded_history,
        allocations.slot_count(),
        allocations.peak_live_resources(),
        slot_reuse,
    );
    for record in records {
        let kind = if record.resource.is_buffer() {
            "buffer"
        } else {
            "texture"
        };
        let slot = record
            .slot
            .map(|slot| slot.index().to_string())
            .unwrap_or_else(|| "none".into());
        metrics.push_str(&format!(
            "resource kind={kind} slot={slot} external={} history={} slot_count={} first={:?} last={:?}\n",
            record.external,
            record.history,
            allocations.slot_count(),
            record.lifetime.first_use,
            record.lifetime.last_use,
        ));
    }
    fs::write(root.join("metrics.txt"), metrics).map_err(|error| error.to_string())?;
    println!("wrote deterministic allocation-plan metrics");
    Ok(())
}
