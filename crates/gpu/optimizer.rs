//! Output validation and dependency pruning for texture, buffer and tensor selections.

use std::collections::HashSet;

use crate::{
    BufferId, GraphError, OutputBinding, OutputBindingError, OutputResource, Pass, PassId,
    PlanStep, RenderPlan, TensorConversionKind, TensorId, TextureId,
};

/// Summary of dead-pass elimination performed for one graph output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptimizationReport {
    /// Number of passes before optimization.
    pub original_passes: usize,
    /// Number of passes retained for the selected output.
    pub retained_passes: usize,
}

impl RenderPlan {
    /// Removes passes that cannot contribute to the requested logical output.
    ///
    /// The optimizer preserves pass order, resource descriptors, shader sources, and all
    /// dependencies of the selected output. Backends can execute the returned plan without
    /// knowing whether optimization was applied.
    pub fn optimize_for(self, output: TextureId) -> Result<(Self, OptimizationReport), GraphError> {
        self.optimize_for_outputs(&[OutputResource::Texture(output)])
    }

    /// Validates named output bindings against this immutable plan.
    pub fn validate_output_bindings(
        &self,
        bindings: &[OutputBinding],
    ) -> Result<(), OutputBindingError> {
        let mut names = HashSet::new();
        for binding in bindings {
            if binding.name.is_empty() {
                return Err(OutputBindingError::EmptyName);
            }
            if !names.insert(binding.name.as_str()) {
                return Err(OutputBindingError::DuplicateName {
                    name: binding.name.clone(),
                });
            }
            self.validate_output_resource(&binding.resource)?;
        }
        Ok(())
    }

    /// Removes passes that cannot contribute to any selected texture, buffer, or tensor output.
    ///
    /// Output selection is validated before pruning. External outputs select a named binding on
    /// a specific external pass, while the returned plan retains the complete transitive input
    /// chain for every selected resource. The existing [`Self::optimize_for`] method is a thin
    /// single-texture wrapper around this contract.
    pub fn optimize_for_outputs(
        self,
        outputs: &[OutputResource],
    ) -> Result<(Self, OptimizationReport), GraphError> {
        let (unforced_plan, _) = self
            .clone()
            .optimize_for_outputs_with_forced_runtime_passes(
                outputs,
                &HashSet::new(),
                &HashSet::new(),
            )?;
        let retained_pass_ids = unforced_plan
            .pass_ids
            .iter()
            .copied()
            .collect::<HashSet<_>>();
        let retained_runtime_regions = self
            .runtime_repeat_regions
            .iter()
            .filter(|region| {
                region
                    .initial_passes
                    .iter()
                    .chain(&region.passes)
                    .any(|pass_id| retained_pass_ids.contains(pass_id))
            })
            .collect::<Vec<_>>();
        let forced_runtime_passes = retained_runtime_regions
            .iter()
            .flat_map(|region| region.initial_passes.iter().chain(&region.passes).copied())
            .collect::<HashSet<_>>();
        let forced_runtime_conditions = retained_runtime_regions
            .iter()
            .map(|region| region.condition_buffer)
            .collect::<HashSet<_>>();
        self.optimize_for_outputs_with_forced_runtime_passes(
            outputs,
            &forced_runtime_passes,
            &forced_runtime_conditions,
        )
    }

    fn optimize_for_outputs_with_forced_runtime_passes(
        mut self,
        outputs: &[OutputResource],
        forced_runtime_passes: &HashSet<PassId>,
        forced_runtime_conditions: &HashSet<BufferId>,
    ) -> Result<(Self, OptimizationReport), GraphError> {
        if outputs.is_empty() {
            return Err(GraphError::EmptyOutputSelection);
        }
        for output in outputs {
            self.validate_output_resource_for_optimization(output)?;
        }

        let mut live_textures = HashSet::new();
        let mut live_buffers = HashSet::new();
        let mut live_tensors = HashSet::new();
        for output in outputs {
            match output {
                OutputResource::Texture(texture) => {
                    live_textures.insert(*texture);
                }
                OutputResource::Buffer(buffer) => {
                    live_buffers.insert(*buffer);
                }
                OutputResource::Tensor(tensor) => {
                    live_tensors.insert(*tensor);
                }
                OutputResource::External(external) => {
                    live_tensors.insert(external.tensor);
                }
            }
        }

        self.selected_textures = live_textures.iter().copied().collect();
        self.selected_textures
            .sort_unstable_by_key(|texture| texture.index());
        live_buffers.extend(forced_runtime_conditions.iter().copied());

        let mut keep_pass_ids = HashSet::new();
        let mut keep_step_ids = HashSet::new();
        for pass_id in forced_runtime_passes {
            if let Some(pass) = self.steps().find_map(|step| match step {
                PlanStep::Pass {
                    pass_id: candidate,
                    pass,
                    ..
                } if candidate == *pass_id => Some(pass),
                _ => None,
            }) {
                match pass {
                    Pass::Compute(compute) => live_textures.extend(compute.writes.iter().copied()),
                    Pass::CopyTexture { destination, .. } => {
                        live_textures.insert(*destination);
                    }
                    Pass::MixedCompute(compute) => {
                        live_textures.extend(compute.writes.iter().copied());
                        live_buffers.extend(compute.buffer_writes.iter().copied());
                    }
                    Pass::BufferCompute(compute) => {
                        live_buffers.extend(compute.writes.iter().copied())
                    }
                    Pass::IndirectBufferCompute(compute) => {
                        live_buffers.extend(compute.writes.iter().copied());
                        live_buffers.insert(compute.dispatch.buffer);
                    }
                    Pass::Upload { texture, .. } => {
                        live_textures.insert(*texture);
                    }
                    Pass::BufferUpload { buffer, .. } => {
                        live_buffers.insert(*buffer);
                    }
                    Pass::ExternalInference(_) => {}
                }
            }
        }
        for step in self.steps().rev() {
            match step {
                PlanStep::TensorConversion { id, conversion } => {
                    let keep = match conversion.kind {
                        TensorConversionKind::ImageToTensor
                            if live_tensors.contains(&conversion.tensor) =>
                        {
                            live_tensors.remove(&conversion.tensor);
                            live_textures.insert(conversion.texture);
                            true
                        }
                        TensorConversionKind::TensorToImage
                            if live_textures.contains(&conversion.texture) =>
                        {
                            live_textures.remove(&conversion.texture);
                            live_tensors.insert(conversion.tensor);
                            true
                        }
                        TensorConversionKind::ImageToTensor
                        | TensorConversionKind::TensorToImage => false,
                    };
                    if keep {
                        keep_step_ids.insert(id);
                    }
                }
                PlanStep::Pass { id, pass_id, pass } => {
                    let keep = if forced_runtime_passes.contains(&pass_id) {
                        match pass {
                            Pass::Compute(compute) => {
                                for texture in &compute.writes {
                                    live_textures.remove(texture);
                                }
                                live_textures.extend(compute.reads.iter().copied());
                            }
                            Pass::CopyTexture {
                                source,
                                destination,
                            } => {
                                live_textures.remove(destination);
                                live_textures.insert(*source);
                            }
                            Pass::MixedCompute(compute) => {
                                for texture in &compute.writes {
                                    live_textures.remove(texture);
                                }
                                live_textures.extend(compute.reads.iter().copied());
                                for buffer in &compute.buffer_writes {
                                    live_buffers.remove(buffer);
                                }
                                live_buffers.extend(compute.buffer_reads.iter().copied());
                            }
                            Pass::BufferCompute(compute) => {
                                for buffer in &compute.writes {
                                    live_buffers.remove(buffer);
                                }
                                live_buffers.extend(compute.reads.iter().copied());
                            }
                            Pass::IndirectBufferCompute(compute) => {
                                for buffer in &compute.writes {
                                    live_buffers.remove(buffer);
                                }
                                live_buffers.extend(compute.reads.iter().copied());
                                live_buffers.insert(compute.dispatch.buffer);
                            }
                            Pass::Upload { texture, .. } => {
                                live_textures.insert(*texture);
                            }
                            Pass::BufferUpload { buffer, .. } => {
                                live_buffers.insert(*buffer);
                            }
                            Pass::ExternalInference(inference) => {
                                live_tensors
                                    .extend(inference.inputs.iter().map(|binding| binding.tensor));
                            }
                        }
                        true
                    } else {
                        match pass {
                            Pass::Upload { texture, .. } => live_textures.contains(texture),
                            Pass::CopyTexture {
                                source,
                                destination,
                            } => {
                                if live_textures.remove(destination) {
                                    live_textures.insert(*source);
                                    true
                                } else {
                                    false
                                }
                            }
                            Pass::BufferUpload { buffer, .. } => live_buffers.contains(buffer),
                            Pass::Compute(compute) => {
                                if compute
                                    .writes
                                    .iter()
                                    .any(|texture| live_textures.contains(texture))
                                {
                                    for texture in &compute.writes {
                                        live_textures.remove(texture);
                                    }
                                    live_textures.extend(compute.reads.iter().copied());
                                    true
                                } else {
                                    false
                                }
                            }
                            Pass::MixedCompute(compute) => {
                                let contributes_texture = compute
                                    .writes
                                    .iter()
                                    .any(|texture| live_textures.contains(texture));
                                let contributes_buffer = compute
                                    .buffer_writes
                                    .iter()
                                    .any(|buffer| live_buffers.contains(buffer));
                                if contributes_texture || contributes_buffer {
                                    for texture in &compute.writes {
                                        live_textures.remove(texture);
                                    }
                                    live_textures.extend(compute.reads.iter().copied());
                                    for buffer in &compute.buffer_writes {
                                        live_buffers.remove(buffer);
                                    }
                                    live_buffers.extend(compute.buffer_reads.iter().copied());
                                    true
                                } else {
                                    false
                                }
                            }
                            Pass::BufferCompute(compute) => {
                                if compute
                                    .writes
                                    .iter()
                                    .any(|buffer| live_buffers.contains(buffer))
                                {
                                    for buffer in &compute.writes {
                                        live_buffers.remove(buffer);
                                    }
                                    live_buffers.extend(compute.reads.iter().copied());
                                    true
                                } else {
                                    false
                                }
                            }
                            Pass::IndirectBufferCompute(compute) => {
                                if compute
                                    .writes
                                    .iter()
                                    .any(|buffer| live_buffers.contains(buffer))
                                {
                                    for buffer in &compute.writes {
                                        live_buffers.remove(buffer);
                                    }
                                    live_buffers.extend(compute.reads.iter().copied());
                                    live_buffers.insert(compute.dispatch.buffer);
                                    true
                                } else {
                                    false
                                }
                            }
                            Pass::ExternalInference(inference) => {
                                if inference
                                    .outputs
                                    .iter()
                                    .any(|binding| live_tensors.contains(&binding.tensor))
                                {
                                    for binding in &inference.outputs {
                                        live_tensors.remove(&binding.tensor);
                                    }
                                    live_tensors.extend(
                                        inference.inputs.iter().map(|binding| binding.tensor),
                                    );
                                    true
                                } else {
                                    false
                                }
                            }
                        }
                    };
                    if keep {
                        keep_step_ids.insert(id);
                        keep_pass_ids.insert(pass_id);
                    }
                }
            }
        }

        let original_passes = self.passes.len();
        self.retain_steps(&keep_step_ids);
        self.runtime_repeat_regions.retain(|region| {
            region
                .passes
                .iter()
                .all(|pass_id| keep_pass_ids.contains(pass_id))
        });
        Ok((
            self,
            OptimizationReport {
                original_passes,
                retained_passes: keep_pass_ids.len(),
            },
        ))
    }

    fn validate_output_resource(&self, output: &OutputResource) -> Result<(), OutputBindingError> {
        match output {
            OutputResource::Texture(texture) => {
                if !self.textures.iter().any(|resource| resource.id == *texture) {
                    return Err(OutputBindingError::UnknownTexture { texture: *texture });
                }
                if self
                    .textures
                    .iter()
                    .find(|resource| resource.id == *texture)
                    .is_some_and(|resource| resource.external)
                    || self.texture_is_produced(*texture)
                {
                    Ok(())
                } else {
                    Err(OutputBindingError::TextureNotProduced { texture: *texture })
                }
            }
            OutputResource::Buffer(buffer) => {
                if !self.buffers.iter().any(|resource| resource.id == *buffer) {
                    return Err(OutputBindingError::UnknownBuffer { buffer: *buffer });
                }
                if self
                    .buffers
                    .iter()
                    .find(|resource| resource.id == *buffer)
                    .is_some_and(|resource| resource.external)
                    || self.buffer_is_produced(*buffer)
                {
                    Ok(())
                } else {
                    Err(OutputBindingError::BufferNotProduced { buffer: *buffer })
                }
            }
            OutputResource::Tensor(tensor) => {
                if !self.tensors.iter().any(|resource| resource.id == *tensor) {
                    return Err(OutputBindingError::UnknownTensor { tensor: *tensor });
                }
                if self
                    .tensors
                    .iter()
                    .find(|resource| resource.id == *tensor)
                    .is_some_and(|resource| resource.external)
                    || self.tensor_is_produced(*tensor)
                {
                    Ok(())
                } else {
                    Err(OutputBindingError::TensorNotProduced { tensor: *tensor })
                }
            }
            OutputResource::External(external) => {
                let Some(index) = self.pass_ids.iter().position(|id| *id == external.pass) else {
                    return Err(OutputBindingError::UnknownExternalPass {
                        pass: external.pass,
                    });
                };
                let Some(Pass::ExternalInference(pass)) = self.passes.get(index) else {
                    return Err(OutputBindingError::UnknownExternalPass {
                        pass: external.pass,
                    });
                };
                if pass.outputs.iter().any(|binding| {
                    binding.name == external.name && binding.tensor == external.tensor
                }) {
                    Ok(())
                } else {
                    Err(OutputBindingError::ExternalOutputNotFound {
                        pass: external.pass,
                        name: external.name.clone(),
                        tensor: external.tensor,
                    })
                }
            }
        }
    }

    fn validate_output_resource_for_optimization(
        &self,
        output: &OutputResource,
    ) -> Result<(), GraphError> {
        match self.validate_output_resource(output) {
            Ok(()) => Ok(()),
            Err(OutputBindingError::UnknownTexture { texture }) => {
                Err(GraphError::UnknownTexture { texture })
            }
            Err(OutputBindingError::UnknownBuffer { buffer }) => {
                Err(GraphError::UnknownBuffer { buffer })
            }
            Err(OutputBindingError::UnknownTensor { tensor }) => {
                Err(GraphError::UnknownTensor { tensor })
            }
            Err(OutputBindingError::TextureNotProduced { texture }) => {
                Err(GraphError::OutputNotProduced { texture })
            }
            Err(OutputBindingError::BufferNotProduced { buffer }) => {
                Err(GraphError::BufferOutputNotProduced { buffer })
            }
            Err(OutputBindingError::TensorNotProduced { tensor }) => {
                Err(GraphError::TensorOutputNotProduced { tensor })
            }
            Err(OutputBindingError::UnknownExternalPass { pass }) => {
                Err(GraphError::UnknownExternalPass { pass })
            }
            Err(OutputBindingError::ExternalOutputNotFound { pass, name, tensor }) => {
                Err(GraphError::ExternalOutputNotFound { pass, name, tensor })
            }
            Err(OutputBindingError::EmptyName | OutputBindingError::DuplicateName { .. }) => {
                unreachable!("resource validation does not validate binding names")
            }
        }
    }

    fn texture_is_produced(&self, texture: TextureId) -> bool {
        self.passes.iter().any(|pass| match pass {
            Pass::Upload {
                texture: written, ..
            } => *written == texture,
            Pass::Compute(compute) => compute.writes.contains(&texture),
            Pass::CopyTexture { destination, .. } => *destination == texture,
            Pass::MixedCompute(compute) => compute.writes.contains(&texture),
            Pass::BufferUpload { .. }
            | Pass::BufferCompute(_)
            | Pass::IndirectBufferCompute(_)
            | Pass::ExternalInference(_) => false,
        }) || self.tensor_conversions.iter().any(|conversion| {
            conversion.kind == TensorConversionKind::TensorToImage && conversion.texture == texture
        })
    }

    fn buffer_is_produced(&self, buffer: BufferId) -> bool {
        self.passes.iter().any(|pass| match pass {
            Pass::BufferUpload {
                buffer: written, ..
            } => *written == buffer,
            Pass::MixedCompute(compute) => compute.buffer_writes.contains(&buffer),
            Pass::BufferCompute(compute) => compute.writes.contains(&buffer),
            Pass::IndirectBufferCompute(compute) => compute.writes.contains(&buffer),
            Pass::Upload { .. }
            | Pass::CopyTexture { .. }
            | Pass::Compute(_)
            | Pass::ExternalInference(_) => false,
        })
    }

    fn tensor_is_produced(&self, tensor: TensorId) -> bool {
        self.passes.iter().any(|pass| {
            matches!(pass, Pass::ExternalInference(inference) if inference
                .outputs
                .iter()
                .any(|binding| binding.tensor == tensor))
        }) || self.tensor_conversions.iter().any(|conversion| {
            conversion.kind == TensorConversionKind::ImageToTensor && conversion.tensor == tensor
        })
    }

    /// Retains the complete dependency chain of a tensor, including image conversions.
    ///
    /// Equivalent to selecting one tensor with [`Self::optimize_for_outputs`].
    pub fn optimize_for_tensor(
        self,
        output: TensorId,
    ) -> Result<(Self, OptimizationReport), GraphError> {
        self.optimize_for_outputs(&[OutputResource::Tensor(output)])
    }
}
