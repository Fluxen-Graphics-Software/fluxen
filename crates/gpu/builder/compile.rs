//! Resolve dependencies and conversion barriers into an immutable execution plan.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::{GraphError, GraphStep, RenderGraph};
use crate::{
    BufferId, Pass, RenderPlan, StepId, TensorConversionKind, TensorId, TextureId, pass_reads,
    schedule::ScheduledStep,
};

impl RenderGraph {
    /// Validates and freezes the graph into an immutable render plan.
    pub fn finish(self) -> Result<RenderPlan, GraphError> {
        let mut writers = HashMap::<TextureId, Vec<usize>>::new();
        let mut buffer_writers = HashMap::<BufferId, Vec<usize>>::new();
        let mut tensor_writers = HashMap::<TensorId, Vec<usize>>::new();
        for (index, pass) in self.passes.iter().enumerate() {
            match pass {
                Pass::Upload { texture, .. } => {
                    writers.entry(*texture).or_default().push(index);
                }
                Pass::CopyTexture { destination, .. } => {
                    writers.entry(*destination).or_default().push(index);
                }
                Pass::BufferUpload { buffer, .. } => {
                    buffer_writers.entry(*buffer).or_default().push(index);
                }
                Pass::Compute(compute) => {
                    for texture in &compute.writes {
                        writers.entry(*texture).or_default().push(index);
                    }
                }
                Pass::MixedCompute(compute) => {
                    for texture in &compute.writes {
                        writers.entry(*texture).or_default().push(index);
                    }
                    for buffer in &compute.buffer_writes {
                        buffer_writers.entry(*buffer).or_default().push(index);
                    }
                }
                Pass::BufferCompute(compute) => {
                    for buffer in &compute.writes {
                        buffer_writers.entry(*buffer).or_default().push(index);
                    }
                }
                Pass::IndirectBufferCompute(compute) => {
                    for buffer in &compute.writes {
                        buffer_writers.entry(*buffer).or_default().push(index);
                    }
                }
                Pass::ExternalInference(inference) => {
                    for binding in &inference.outputs {
                        tensor_writers
                            .entry(binding.tensor)
                            .or_default()
                            .push(index);
                    }
                }
            }
        }

        let conversion_tensor_outputs = self
            .tensor_conversions
            .iter()
            .filter_map(|conversion| {
                (conversion.kind == TensorConversionKind::ImageToTensor)
                    .then_some(conversion.tensor)
            })
            .collect::<HashSet<_>>();
        let conversion_texture_outputs = self
            .tensor_conversions
            .iter()
            .filter_map(|conversion| {
                (conversion.kind == TensorConversionKind::TensorToImage)
                    .then_some(conversion.texture)
            })
            .collect::<HashSet<_>>();
        for conversion in &self.tensor_conversions {
            if !self.has_texture(conversion.texture) {
                return Err(GraphError::UnknownTexture {
                    texture: conversion.texture,
                });
            }
            if !self.has_tensor(conversion.tensor) {
                return Err(GraphError::UnknownTensor {
                    tensor: conversion.tensor,
                });
            }
            match conversion.kind {
                TensorConversionKind::ImageToTensor => {
                    let imported = self
                        .textures
                        .get(conversion.texture.index() as usize)
                        .is_some_and(|resource| resource.external);
                    if !imported
                        && !writers.contains_key(&conversion.texture)
                        && !conversion_texture_outputs.contains(&conversion.texture)
                    {
                        return Err(GraphError::ReadBeforeWrite {
                            texture: conversion.texture,
                        });
                    }
                }
                TensorConversionKind::TensorToImage => {
                    let imported = self
                        .tensors
                        .get(conversion.tensor.index() as usize)
                        .is_some_and(|resource| resource.external);
                    if !imported
                        && !tensor_writers.contains_key(&conversion.tensor)
                        && !conversion_tensor_outputs.contains(&conversion.tensor)
                    {
                        return Err(GraphError::ReadBeforeWriteTensor {
                            tensor: conversion.tensor,
                        });
                    }
                }
            }
        }

        // A single schedule includes both pass dependencies and conversion barriers.
        let pass_steps = self
            .steps
            .iter()
            .enumerate()
            .filter_map(|(index, step)| matches!(step, GraphStep::Pass(_)).then_some(index))
            .collect::<Vec<_>>();
        let mut step_edges = vec![HashSet::<usize>::new(); self.steps.len()];
        let mut add_edge = |from: usize, to: usize| {
            if from != to {
                step_edges[pass_steps[from]].insert(pass_steps[to]);
            }
        };
        for (texture, texture_writers) in &writers {
            for pair in texture_writers.windows(2) {
                add_edge(pair[0], pair[1]);
            }
            for (index, pass) in self.passes.iter().enumerate() {
                if !pass_reads(pass, *texture) {
                    continue;
                }
                let writer = texture_writers
                    .iter()
                    .rev()
                    .find(|writer| **writer < index)
                    .or_else(|| texture_writers.first())
                    .copied();
                if let Some(writer) = writer {
                    add_edge(writer, index);
                } else if !self
                    .textures
                    .get(texture.index() as usize)
                    .is_some_and(|resource| resource.external)
                {
                    return Err(GraphError::ReadBeforeWrite { texture: *texture });
                }
            }
        }
        for (buffer, resource_writers) in &buffer_writers {
            for pair in resource_writers.windows(2) {
                add_edge(pair[0], pair[1]);
            }
            for (index, pass) in self.passes.iter().enumerate() {
                if !pass_reads_buffer(pass, *buffer) {
                    continue;
                }
                let writer = resource_writers
                    .iter()
                    .rev()
                    .find(|writer| **writer < index)
                    .or_else(|| resource_writers.first())
                    .copied();
                if let Some(writer) = writer {
                    add_edge(writer, index);
                } else if !self
                    .buffers
                    .get(buffer.index() as usize)
                    .is_some_and(|resource| resource.external)
                {
                    return Err(GraphError::ReadBeforeWriteBuffer { buffer: *buffer });
                }
            }
        }
        for (tensor, tensor_writers) in &tensor_writers {
            for pair in tensor_writers.windows(2) {
                add_edge(pair[0], pair[1]);
            }
            for (index, pass) in self.passes.iter().enumerate() {
                if !pass_reads_tensor(pass, *tensor) {
                    continue;
                }
                let writer = tensor_writers
                    .iter()
                    .rev()
                    .find(|writer| **writer < index)
                    .or_else(|| tensor_writers.first())
                    .copied();
                if let Some(writer) = writer {
                    add_edge(writer, index);
                } else if !self
                    .tensors
                    .get(tensor.index() as usize)
                    .is_some_and(|resource| resource.external)
                {
                    return Err(GraphError::ReadBeforeWriteTensor { tensor: *tensor });
                }
            }
        }
        for pass in &self.passes {
            match pass {
                Pass::Compute(compute) => {
                    for texture in &compute.reads {
                        let imported = self
                            .textures
                            .get(texture.index() as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported
                            && !writers.contains_key(texture)
                            && !conversion_texture_outputs.contains(texture)
                        {
                            return Err(GraphError::ReadBeforeWrite { texture: *texture });
                        }
                    }
                }
                Pass::MixedCompute(compute) => {
                    for texture in &compute.reads {
                        let imported = self
                            .textures
                            .get(texture.index() as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported
                            && !writers.contains_key(texture)
                            && !conversion_texture_outputs.contains(texture)
                        {
                            return Err(GraphError::ReadBeforeWrite { texture: *texture });
                        }
                    }
                    for buffer in &compute.buffer_reads {
                        let imported = self
                            .buffers
                            .get(buffer.index() as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported && !buffer_writers.contains_key(buffer) {
                            return Err(GraphError::ReadBeforeWriteBuffer { buffer: *buffer });
                        }
                    }
                }
                Pass::BufferCompute(compute) => {
                    for buffer in &compute.reads {
                        let imported = self
                            .buffers
                            .get(buffer.index() as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported && !buffer_writers.contains_key(buffer) {
                            return Err(GraphError::ReadBeforeWriteBuffer { buffer: *buffer });
                        }
                    }
                }
                Pass::IndirectBufferCompute(compute) => {
                    for buffer in compute
                        .reads
                        .iter()
                        .copied()
                        .chain(std::iter::once(compute.dispatch.buffer))
                    {
                        let imported = self
                            .buffers
                            .get(buffer.index() as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported && !buffer_writers.contains_key(&buffer) {
                            return Err(GraphError::ReadBeforeWriteBuffer { buffer });
                        }
                    }
                }
                Pass::ExternalInference(inference) => {
                    for binding in &inference.inputs {
                        let imported = self
                            .tensors
                            .get(binding.tensor.index() as usize)
                            .is_some_and(|resource| resource.external);
                        if !imported
                            && !tensor_writers.contains_key(&binding.tensor)
                            && !conversion_tensor_outputs.contains(&binding.tensor)
                        {
                            return Err(GraphError::ReadBeforeWriteTensor {
                                tensor: binding.tensor,
                            });
                        }
                    }
                }
                Pass::CopyTexture { source, .. } => {
                    let imported = self
                        .textures
                        .get(source.index() as usize)
                        .is_some_and(|resource| resource.external);
                    if !imported && !writers.contains_key(source) {
                        return Err(GraphError::ReadBeforeWrite { texture: *source });
                    }
                }
                Pass::Upload { .. } | Pass::BufferUpload { .. } => {}
            }
        }

        for (left, pair) in self.steps.windows(2).enumerate() {
            if pair
                .iter()
                .any(|step| matches!(step, GraphStep::TensorConversion(_)))
            {
                step_edges[left].insert(left + 1);
            }
        }

        let mut step_indegree = vec![0_usize; self.steps.len()];
        for outgoing in &step_edges {
            for &target in outgoing {
                step_indegree[target] += 1;
            }
        }
        let mut ready = (0..self.steps.len())
            .filter(|index| step_indegree[*index] == 0)
            .collect::<BTreeSet<_>>();
        let mut step_order = Vec::with_capacity(self.steps.len());
        while let Some(index) = ready.pop_first() {
            step_order.push(index);
            for &target in &step_edges[index] {
                step_indegree[target] -= 1;
                if step_indegree[target] == 0 {
                    ready.insert(target);
                }
            }
        }
        if step_order.len() != self.steps.len() {
            return Err(GraphError::DependencyCycle);
        }

        let mut declared = self.passes.into_iter().map(Some).collect::<Vec<_>>();
        let mut passes = Vec::with_capacity(declared.len());
        let mut pass_ids = Vec::with_capacity(declared.len());
        let mut steps = Vec::with_capacity(step_order.len());
        for index in step_order {
            let id = StepId::new(self.graph_id, index as u32);
            let step = match self.steps[index] {
                GraphStep::Pass(pass_id) => {
                    let mut pass = declared[pass_id.index as usize]
                        .take()
                        .expect("each declared pass occurs in exactly one step");
                    // Initial admission charges tight payloads. Runtime replacements retain spare capacity.
                    if let Pass::Upload { data, .. } | Pass::BufferUpload { data, .. } = &mut pass
                        && data.capacity() != data.len()
                    {
                        *data = std::mem::take(data).into_boxed_slice().into_vec();
                    }
                    let slot = passes.len();
                    pass_ids.push(pass_id);
                    passes.push(pass);
                    ScheduledStep::pass(id, slot)
                }
                GraphStep::TensorConversion(slot) => ScheduledStep::conversion(id, slot),
            };
            steps.push(step);
        }

        Ok(RenderPlan {
            graph_id: self.graph_id,
            textures: self.textures,
            buffers: self.buffers,
            tensors: self.tensors,
            passes,
            pass_ids,
            parameter_slots: self.parameter_slots,
            steps,
            tensor_conversions: self.tensor_conversions,
            shader_sources: self.shader_sources,
            pointwise_semantics: self.pointwise_semantics,
            fused_operations: Vec::new(),
            selected_textures: Vec::new(),
            history_textures: self.history_textures,
            runtime_repeat_regions: self.runtime_repeat_regions,
        })
    }
}

fn pass_reads_buffer(pass: &Pass, buffer: BufferId) -> bool {
    match pass {
        Pass::BufferCompute(compute) => compute.reads.contains(&buffer),
        Pass::IndirectBufferCompute(compute) => {
            compute.reads.contains(&buffer) || compute.dispatch.buffer == buffer
        }
        Pass::MixedCompute(compute) => compute.buffer_reads.contains(&buffer),
        Pass::Upload { .. }
        | Pass::BufferUpload { .. }
        | Pass::CopyTexture { .. }
        | Pass::Compute(_)
        | Pass::ExternalInference(_) => false,
    }
}

fn pass_reads_tensor(pass: &Pass, tensor: TensorId) -> bool {
    matches!(pass, Pass::ExternalInference(inference) if inference.inputs.iter().any(|binding| binding.tensor == tensor))
}
