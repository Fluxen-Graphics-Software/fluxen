//! Validation and registration of ordinary graph passes and their shaders.

use std::collections::HashSet;

use super::{GraphError, RenderGraph};
use crate::{
    Access, BufferBinding, BufferComputePass, BufferId, BufferUsage, ComputePass,
    IndirectBufferComputePass, MixedComputePass, Pass, PassId, PointwiseSemantics,
    ResourceDimension, ShaderId, TextureId, TextureUsage,
};

impl RenderGraph {
    /// Adds a compute pass after checking all referenced resources and dispatch dimensions.
    pub fn add_compute_pass(&mut self, pass: ComputePass) -> Result<PassId, GraphError> {
        if pass.workgroups.contains(&0) {
            return Err(GraphError::ZeroDispatch { label: pass.label });
        }

        for texture in pass.reads.iter().chain(pass.writes.iter()) {
            if !self.has_texture(*texture) {
                return Err(GraphError::UnknownTexture { texture: *texture });
            }
        }

        for texture in &pass.reads {
            let resource = self.texture_resource(*texture).expect("validated texture");
            if !resource.desc.usage.contains(TextureUsage::SAMPLED) {
                return Err(GraphError::MissingTextureUsage {
                    texture: *texture,
                    required: TextureUsage::SAMPLED,
                });
            }
        }
        for texture in &pass.writes {
            if self.history_textures.contains(texture) {
                return Err(GraphError::HistoryWrite { texture: *texture });
            }
            let resource = self.texture_resource(*texture).expect("validated texture");
            if !resource.desc.usage.contains(TextureUsage::STORAGE) {
                return Err(GraphError::MissingTextureUsage {
                    texture: *texture,
                    required: TextureUsage::STORAGE,
                });
            }
        }

        if pass
            .writes
            .iter()
            .any(|texture| pass.reads.contains(texture))
        {
            return Err(GraphError::ReadWriteAlias { label: pass.label });
        }

        Ok(self.push_pass(Pass::Compute(pass)))
    }

    /// Adds a storage-buffer compute pass after validating resources and binding metadata.
    pub fn add_buffer_compute_pass(
        &mut self,
        pass: BufferComputePass,
    ) -> Result<PassId, GraphError> {
        if pass.workgroups.contains(&0) {
            return Err(GraphError::ZeroDispatch { label: pass.label });
        }

        for buffer in pass.reads.iter().chain(pass.writes.iter()) {
            if !self.has_buffer(*buffer) {
                return Err(GraphError::UnknownBuffer { buffer: *buffer });
            }
        }
        let has_undeclared_readwrite_alias = pass.reads.iter().any(|buffer| {
            pass.writes.contains(buffer) && !has_single_readwrite_binding(&pass.bindings, *buffer)
        });
        if has_undeclared_readwrite_alias {
            return Err(GraphError::ReadWriteBufferAlias { label: pass.label });
        }

        let mut slots = HashSet::new();
        for binding in &pass.bindings {
            if !slots.insert(binding.slot) {
                return Err(GraphError::DuplicateBindingSlot {
                    label: pass.label,
                    slot: binding.slot,
                });
            }
            if !self.has_buffer(binding.buffer) {
                return Err(GraphError::UnknownBuffer {
                    buffer: binding.buffer,
                });
            }
            let resource = self
                .buffer_resource(binding.buffer)
                .expect("validated buffer");
            if !resource.desc.usage.contains(BufferUsage::STORAGE) {
                return Err(GraphError::MissingBufferUsage {
                    buffer: binding.buffer,
                    required: BufferUsage::STORAGE,
                });
            }
            if let Some(range) = binding.range {
                range
                    .validate(resource.desc)
                    .map_err(GraphError::InvalidBufferRange)?;
            }
            let declared = match binding.access {
                Access::Read => pass.reads.contains(&binding.buffer),
                Access::Write => pass.writes.contains(&binding.buffer),
                Access::ReadWrite => {
                    pass.reads.contains(&binding.buffer) && pass.writes.contains(&binding.buffer)
                }
            };
            if !declared {
                return Err(GraphError::BindingAccessMismatch {
                    label: pass.label,
                    buffer: binding.buffer,
                    access: binding.access,
                });
            }
        }

        Ok(self.push_pass(Pass::BufferCompute(pass)))
    }

    /// Adds a storage-buffer pass dispatched from a validated GPU-generated argument record.
    pub fn add_indirect_buffer_compute_pass(
        &mut self,
        pass: IndirectBufferComputePass,
    ) -> Result<PassId, GraphError> {
        for buffer in pass.reads.iter().chain(pass.writes.iter()) {
            if !self.has_buffer(*buffer) {
                return Err(GraphError::UnknownBuffer { buffer: *buffer });
            }
        }
        let has_undeclared_readwrite_alias = pass.reads.iter().any(|buffer| {
            pass.writes.contains(buffer) && !has_single_readwrite_binding(&pass.bindings, *buffer)
        });
        if has_undeclared_readwrite_alias || pass.writes.contains(&pass.dispatch.buffer) {
            return Err(GraphError::ReadWriteBufferAlias { label: pass.label });
        }

        let dispatch_resource =
            self.buffer_resource(pass.dispatch.buffer)
                .ok_or(GraphError::UnknownBuffer {
                    buffer: pass.dispatch.buffer,
                })?;
        if !dispatch_resource.desc.usage.contains(BufferUsage::INDIRECT) {
            return Err(GraphError::MissingBufferUsage {
                buffer: pass.dispatch.buffer,
                required: BufferUsage::INDIRECT,
            });
        }
        if !pass.dispatch.offset.is_multiple_of(4) {
            return Err(GraphError::MisalignedIndirectDispatch {
                label: pass.label,
                offset: pass.dispatch.offset,
            });
        }
        if pass
            .dispatch
            .offset
            .checked_add(12)
            .is_none_or(|end| end > dispatch_resource.desc.size)
        {
            return Err(GraphError::IndirectDispatchOutOfRange {
                label: pass.label,
                buffer: pass.dispatch.buffer,
                offset: pass.dispatch.offset,
                size: dispatch_resource.desc.size,
            });
        }

        let mut slots = HashSet::new();
        for binding in &pass.bindings {
            if binding.buffer == pass.dispatch.buffer && binding.access != Access::Read {
                return Err(GraphError::ReadWriteBufferAlias { label: pass.label });
            }
            if !slots.insert(binding.slot) {
                return Err(GraphError::DuplicateBindingSlot {
                    label: pass.label,
                    slot: binding.slot,
                });
            }
            let resource =
                self.buffer_resource(binding.buffer)
                    .ok_or(GraphError::UnknownBuffer {
                        buffer: binding.buffer,
                    })?;
            if !resource.desc.usage.contains(BufferUsage::STORAGE) {
                return Err(GraphError::MissingBufferUsage {
                    buffer: binding.buffer,
                    required: BufferUsage::STORAGE,
                });
            }
            if let Some(range) = binding.range {
                range
                    .validate(resource.desc)
                    .map_err(GraphError::InvalidBufferRange)?;
            }
            let declared = match binding.access {
                Access::Read => pass.reads.contains(&binding.buffer),
                Access::Write => pass.writes.contains(&binding.buffer),
                Access::ReadWrite => {
                    pass.reads.contains(&binding.buffer) && pass.writes.contains(&binding.buffer)
                }
            };
            if !declared {
                return Err(GraphError::BindingAccessMismatch {
                    label: pass.label,
                    buffer: binding.buffer,
                    access: binding.access,
                });
            }
        }

        Ok(self.push_pass(Pass::IndirectBufferCompute(pass)))
    }

    /// Adds a mixed texture/storage-buffer compute pass after validating every binding.
    pub fn add_mixed_compute_pass(&mut self, pass: MixedComputePass) -> Result<PassId, GraphError> {
        if pass.workgroups.contains(&0) {
            return Err(GraphError::ZeroDispatch { label: pass.label });
        }
        if pass.reads.len() > 1 || pass.writes.len() > 1 {
            return Err(GraphError::MixedTextureArity { label: pass.label });
        }
        for texture in pass.reads.iter().chain(pass.writes.iter()) {
            if !self.has_texture(*texture) {
                return Err(GraphError::UnknownTexture { texture: *texture });
            }
        }
        for texture in &pass.reads {
            let resource = self.texture_resource(*texture).expect("validated texture");
            if !resource.desc.usage.contains(TextureUsage::SAMPLED) {
                return Err(GraphError::MissingTextureUsage {
                    texture: *texture,
                    required: TextureUsage::SAMPLED,
                });
            }
        }
        for texture in &pass.writes {
            if self.history_textures.contains(texture) {
                return Err(GraphError::HistoryWrite { texture: *texture });
            }
            let resource = self.texture_resource(*texture).expect("validated texture");
            if !resource.desc.usage.contains(TextureUsage::STORAGE) {
                return Err(GraphError::MissingTextureUsage {
                    texture: *texture,
                    required: TextureUsage::STORAGE,
                });
            }
        }
        if pass
            .reads
            .iter()
            .any(|texture| pass.writes.contains(texture))
        {
            return Err(GraphError::ReadWriteAlias { label: pass.label });
        }
        let mut slots = HashSet::new();
        for binding in &pass.buffer_bindings {
            if !slots.insert(binding.slot) {
                return Err(GraphError::DuplicateBindingSlot {
                    label: pass.label,
                    slot: binding.slot,
                });
            }
            if !self.has_buffer(binding.buffer) {
                return Err(GraphError::UnknownBuffer {
                    buffer: binding.buffer,
                });
            }
            let resource = self
                .buffer_resource(binding.buffer)
                .expect("validated buffer");
            if !resource.desc.usage.contains(BufferUsage::STORAGE) {
                return Err(GraphError::MissingBufferUsage {
                    buffer: binding.buffer,
                    required: BufferUsage::STORAGE,
                });
            }
            if let Some(range) = binding.range {
                range
                    .validate(resource.desc)
                    .map_err(GraphError::InvalidBufferRange)?;
            }
            let declared = match binding.access {
                Access::Read => pass.buffer_reads.contains(&binding.buffer),
                Access::Write => pass.buffer_writes.contains(&binding.buffer),
                Access::ReadWrite => {
                    pass.buffer_reads.contains(&binding.buffer)
                        && pass.buffer_writes.contains(&binding.buffer)
                }
            };
            if !declared {
                return Err(GraphError::BindingAccessMismatch {
                    label: pass.label,
                    buffer: binding.buffer,
                    access: binding.access,
                });
            }
        }
        let expected_slot = (pass.reads.len() + pass.writes.len()) as u32;
        if pass
            .buffer_bindings
            .iter()
            .enumerate()
            .any(|(index, binding)| binding.slot != expected_slot + index as u32)
        {
            return Err(GraphError::NonSequentialBindingSlot { label: pass.label });
        }
        Ok(self.push_pass(Pass::MixedCompute(pass)))
    }

    /// Registers portable WGSL for a logical shader used by a compute pass.
    pub fn register_wgsl(
        &mut self,
        shader: ShaderId,
        source: impl Into<String>,
    ) -> Result<(), GraphError> {
        let source = source.into();
        if let Some((_, existing)) = self.shader_sources.iter().find(|(id, _)| id == &shader) {
            if existing != &source {
                return Err(GraphError::ShaderSourceConflict { shader });
            }
            return Ok(());
        }
        self.shader_sources.push((shader, source));
        Ok(())
    }

    /// Registers WGSL together with the semantic contract required for pointwise fusion.
    ///
    /// The source is retained for ordinary backend execution. Fusion never parses or
    /// concatenates it; it uses only the typed [`PointwiseSemantics`] record and generates a
    /// shader from the supported semantic operations.
    pub fn register_pointwise_wgsl(
        &mut self,
        shader: ShaderId,
        source: impl Into<String>,
        semantics: PointwiseSemantics,
    ) -> Result<(), GraphError> {
        self.register_wgsl(shader.clone(), source)?;
        if let Some((_, existing)) = self
            .pointwise_semantics
            .iter()
            .find(|(registered, _)| registered == &shader)
        {
            if existing != &semantics {
                return Err(GraphError::PointwiseSemanticsConflict { shader });
            }
            return Ok(());
        }
        self.pointwise_semantics.push((shader, semantics));
        Ok(())
    }

    /// Adds an explicit tightly packed upload operation for an RGBA8 texture.
    pub fn add_upload(&mut self, texture: TextureId, data: Vec<u8>) -> Result<PassId, GraphError> {
        let resource = self
            .textures
            .get(texture.index() as usize)
            .filter(|resource| resource.id == texture)
            .ok_or(GraphError::UnknownTexture { texture })?;
        if !resource.desc.usage.contains(TextureUsage::COPY_DST) {
            return Err(GraphError::MissingTextureUsage {
                texture,
                required: TextureUsage::COPY_DST,
            });
        }
        let expected = resource
            .desc
            .extent
            .element_count()
            .and_then(|pixels| pixels.checked_mul(resource.desc.format.bytes_per_texel()))
            .ok_or(GraphError::UploadTooLarge { texture })?;
        if data.len() != expected {
            return Err(GraphError::UploadLength {
                texture,
                expected,
                actual: data.len(),
            });
        }

        Ok(self.push_pass(Pass::Upload { texture, data }))
    }

    /// Adds a native texture copy between compatible resources.
    pub fn add_texture_copy(
        &mut self,
        source: TextureId,
        destination: TextureId,
    ) -> Result<PassId, GraphError> {
        let source_desc = self
            .texture_desc(source)
            .ok_or(GraphError::UnknownTexture { texture: source })?;
        let destination_desc =
            self.texture_desc(destination)
                .ok_or(GraphError::UnknownTexture {
                    texture: destination,
                })?;
        if !source_desc.usage.contains(TextureUsage::COPY_SRC) {
            return Err(GraphError::MissingTextureUsage {
                texture: source,
                required: TextureUsage::COPY_SRC,
            });
        }
        if !destination_desc.usage.contains(TextureUsage::COPY_DST) {
            return Err(GraphError::MissingTextureUsage {
                texture: destination,
                required: TextureUsage::COPY_DST,
            });
        }
        if source == destination {
            return Err(GraphError::ReadWriteAlias {
                label: "texture.copy".to_owned(),
            });
        }
        if source_desc.dimension != ResourceDimension::D2
            || destination_desc.dimension != ResourceDimension::D2
            || source_desc.extent != destination_desc.extent
            || source_desc.format != destination_desc.format
            || source_desc.mip_levels != destination_desc.mip_levels
            || source_desc.array_layers != destination_desc.array_layers
            || source_desc.mip_levels != 1
            || source_desc.array_layers != 1
        {
            return Err(GraphError::TextureCopyDescriptorMismatch {
                source,
                destination,
            });
        }
        Ok(self.push_pass(Pass::CopyTexture {
            source,
            destination,
        }))
    }

    /// Returns the number of graph upload passes currently targeting `texture`.
    #[doc(hidden)]
    pub fn upload_count(&self, texture: TextureId) -> usize {
        self.passes
            .iter()
            .filter(
                |pass| matches!(pass, Pass::Upload { texture: target, .. } if *target == texture),
            )
            .count()
    }

    /// Adds a tightly packed upload operation for a logical buffer.
    pub fn add_buffer_upload(
        &mut self,
        buffer: BufferId,
        data: Vec<u8>,
    ) -> Result<PassId, GraphError> {
        let resource = self
            .buffers
            .get(buffer.index() as usize)
            .filter(|resource| resource.id == buffer)
            .ok_or(GraphError::UnknownBuffer { buffer })?;
        if !resource.desc.usage.contains(BufferUsage::COPY_DST) {
            return Err(GraphError::MissingBufferUsage {
                buffer,
                required: BufferUsage::COPY_DST,
            });
        }
        let expected = usize::try_from(resource.desc.size)
            .map_err(|_| GraphError::BufferUploadTooLarge { buffer })?;
        if data.len() != expected {
            return Err(GraphError::BufferUploadLength {
                buffer,
                expected,
                actual: data.len(),
            });
        }
        Ok(self.push_pass(Pass::BufferUpload { buffer, data }))
    }
}

fn has_single_readwrite_binding(bindings: &[BufferBinding], buffer: BufferId) -> bool {
    let mut matching = bindings.iter().filter(|binding| binding.buffer == buffer);
    matching
        .next()
        .is_some_and(|binding| binding.access == Access::ReadWrite)
        && matching.next().is_none()
}
