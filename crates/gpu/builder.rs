//! Graph-local declarations and transactional node attachment.

use std::{
    collections::HashSet,
    error::Error,
    sync::atomic::{AtomicU64, Ordering},
};

use crate::{
    BufferDesc, BufferId, BufferResource, ExternalInferencePass, GraphParameterDescriptor,
    GraphParameterError, GraphParameterId, GraphParameterSlot, GraphParameterType, ImageDesc, Pass,
    PassId, PointwiseSemantics, ProviderKind, ProviderPolicy, RuntimeRepeatRegion, ScalarType,
    ShaderId, TensorConversionPass, TensorDescriptor, TensorDescriptorError, TensorId,
    TensorLayout, TensorMemory, TensorResource, TensorShape, TextureDesc, TextureId,
    TextureResource, ZeroCopyError, ZeroCopyPlan, ZeroCopyRequest,
    validate_tensor_conversion_contract,
};

mod compile;
mod error;
mod passes;
#[cfg(test)]
mod tests;

pub use error::GraphError;

static NEXT_GRAPH_ID: AtomicU64 = AtomicU64::new(1);

/// A configured operation that can validate and attach itself to a render graph.
///
/// This protocol is intentionally separate from the stateful unary `EffectNode` contract. It
/// is suitable for graph operations with named inputs and multiple outputs, including external
/// inference. A failed attachment must leave the graph observably unchanged.
pub trait GraphNode {
    /// Graph-local result returned by a successful attachment.
    type Output;
    /// Typed failure returned by validation or graph construction.
    type Error: Error + Send + Sync + 'static;

    /// Validates and attaches the configured operation to `graph`.
    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error>;
}

// The position in the append-only builder schedule is the graph-local StepId.
#[derive(Clone, Copy)]
enum GraphStep {
    Pass(PassId),
    TensorConversion(usize),
}

/// A mutable builder for graph-local resources and passes.
#[derive(Default)]
pub struct RenderGraph {
    graph_id: u64,
    textures: Vec<TextureResource>,
    buffers: Vec<BufferResource>,
    tensors: Vec<TensorResource>,
    passes: Vec<Pass>,
    parameter_slots: Vec<GraphParameterSlot>,
    steps: Vec<GraphStep>,
    tensor_conversions: Vec<TensorConversionPass>,
    shader_sources: Vec<(ShaderId, String)>,
    pointwise_semantics: Vec<(ShaderId, PointwiseSemantics)>,
    history_textures: Vec<TextureId>,
    runtime_repeat_regions: Vec<RuntimeRepeatRegion>,
}

// Every public RenderGraph mutator appends to one or more of these collections. Keeping their
// lengths avoids cloning already-declared passes and owned upload payloads for each node.
#[derive(Clone, Copy)]
struct GraphCheckpoint {
    graph_id: u64,
    texture_count: usize,
    buffer_count: usize,
    tensor_count: usize,
    pass_count: usize,
    parameter_slot_count: usize,
    step_count: usize,
    tensor_conversion_count: usize,
    shader_source_count: usize,
    pointwise_semantics_count: usize,
    history_texture_count: usize,
    runtime_repeat_region_count: usize,
}

impl GraphCheckpoint {
    fn capture(graph: &RenderGraph) -> Self {
        Self {
            graph_id: graph.graph_id,
            texture_count: graph.textures.len(),
            buffer_count: graph.buffers.len(),
            tensor_count: graph.tensors.len(),
            pass_count: graph.passes.len(),
            parameter_slot_count: graph.parameter_slots.len(),
            step_count: graph.steps.len(),
            tensor_conversion_count: graph.tensor_conversions.len(),
            shader_source_count: graph.shader_sources.len(),
            pointwise_semantics_count: graph.pointwise_semantics.len(),
            history_texture_count: graph.history_textures.len(),
            runtime_repeat_region_count: graph.runtime_repeat_regions.len(),
        }
    }

    fn restore(self, graph: &mut RenderGraph) {
        graph.graph_id = self.graph_id;
        graph.textures.truncate(self.texture_count);
        graph.buffers.truncate(self.buffer_count);
        graph.tensors.truncate(self.tensor_count);
        graph.passes.truncate(self.pass_count);
        graph.parameter_slots.truncate(self.parameter_slot_count);
        graph.steps.truncate(self.step_count);
        graph
            .tensor_conversions
            .truncate(self.tensor_conversion_count);
        graph.shader_sources.truncate(self.shader_source_count);
        graph
            .pointwise_semantics
            .truncate(self.pointwise_semantics_count);
        graph.history_textures.truncate(self.history_texture_count);
        graph
            .runtime_repeat_regions
            .truncate(self.runtime_repeat_region_count);
    }
}

impl RenderGraph {
    pub(super) fn graph_id(&self) -> u64 {
        self.graph_id
    }

    /// Creates an empty graph.
    pub const fn new() -> Self {
        Self {
            graph_id: 0,
            textures: Vec::new(),
            buffers: Vec::new(),
            tensors: Vec::new(),
            passes: Vec::new(),
            parameter_slots: Vec::new(),
            steps: Vec::new(),
            tensor_conversions: Vec::new(),
            shader_sources: Vec::new(),
            pointwise_semantics: Vec::new(),
            history_textures: Vec::new(),
            runtime_repeat_regions: Vec::new(),
        }
    }

    /// Registers a validated compute region for executor-controlled repetition.
    pub fn register_runtime_repeat_region(
        &mut self,
        region: RuntimeRepeatRegion,
    ) -> Result<(), GraphError> {
        if region.initial_passes.is_empty()
            || region.passes.is_empty()
            || region.rounds_per_chunk == 0
            || region.chunks_per_submission == 0
            || region.maximum_repeats == 0
            || self
                .runtime_repeat_regions
                .iter()
                .any(|existing| existing.condition_buffer == region.condition_buffer)
        {
            return Err(GraphError::InvalidRuntimeRepeatRegion);
        }
        let condition = self
            .buffers
            .get(region.condition_buffer.index() as usize)
            .filter(|buffer| buffer.id == region.condition_buffer)
            .ok_or(GraphError::UnknownBuffer {
                buffer: region.condition_buffer,
            })?;
        if region
            .condition_offset
            .checked_add(4)
            .is_none_or(|end| end > condition.desc.size)
        {
            return Err(GraphError::InvalidRuntimeRepeatRegion);
        }
        if region
            .initial_passes
            .iter()
            .chain(&region.passes)
            .any(|pass_id| {
                pass_id.graph_id != self.ensure_graph_id()
                    || pass_id.index as usize >= self.passes.len()
            })
        {
            return Err(GraphError::InvalidRuntimeRepeatRegion);
        }
        let initial_indices = region
            .initial_passes
            .iter()
            .map(|pass| pass.index as usize)
            .collect::<Vec<_>>();
        let repeat_indices = region
            .passes
            .iter()
            .map(|pass| pass.index as usize)
            .collect::<Vec<_>>();
        if !initial_indices.windows(2).all(|pair| pair[0] < pair[1])
            || !repeat_indices.windows(2).all(|pair| pair[0] < pair[1])
        {
            return Err(GraphError::InvalidRuntimeRepeatRegion);
        }
        let initial_end = *initial_indices.last().expect("nonempty initial pass list");
        let repeat_start = *repeat_indices.first().expect("nonempty repeat pass list");
        if initial_end.checked_add(1) != Some(repeat_start) {
            return Err(GraphError::InvalidRuntimeRepeatRegion);
        }
        if self.runtime_repeat_regions.last().is_some_and(|previous| {
            let previous_repeat_end = previous
                .passes
                .iter()
                .map(|pass| pass.index as usize)
                .max()
                .expect("registered runtime region has repeat passes");
            let next_initial_start = initial_indices[0];
            previous_repeat_end >= next_initial_start
        }) {
            return Err(GraphError::InvalidRuntimeRepeatRegion);
        }
        self.runtime_repeat_regions.push(region);
        Ok(())
    }

    /// Declares one finite F32 field in a compute pass as frame-varying.
    ///
    /// The field must be four-byte aligned, lie within the pass's existing parameter payload,
    /// and not overlap another declared slot. This does not change the pass ABI or allocate
    /// resources. The returned ID is local to this graph and is not suitable for persistence.
    pub fn register_f32_parameter(
        &mut self,
        pass: PassId,
        name: impl Into<String>,
        byte_offset: usize,
        minimum: f32,
        maximum: f32,
        unit: impl Into<String>,
    ) -> Result<GraphParameterId, GraphParameterError> {
        let name = name.into();
        let unit = unit.into();
        if name.is_empty() {
            return Err(GraphParameterError::EmptyName);
        }
        if !minimum.is_finite() || !maximum.is_finite() || minimum > maximum {
            return Err(GraphParameterError::InvalidRange { minimum, maximum });
        }
        if pass.graph_id != self.graph_id {
            return Err(GraphParameterError::ForeignGraphParameterPass { pass });
        }
        let Some(Pass::Compute(compute)) = self.passes.get(pass.index as usize) else {
            return Err(GraphParameterError::InvalidPass { pass });
        };
        if !byte_offset.is_multiple_of(std::mem::size_of::<f32>()) {
            return Err(GraphParameterError::MisalignedSlot { byte_offset });
        }
        let end = byte_offset.checked_add(std::mem::size_of::<f32>()).ok_or(
            GraphParameterError::SlotOutOfBounds {
                pass,
                byte_offset,
                parameter_bytes: compute.parameters.len(),
            },
        )?;
        if end > compute.parameters.len() {
            return Err(GraphParameterError::SlotOutOfBounds {
                pass,
                byte_offset,
                parameter_bytes: compute.parameters.len(),
            });
        }
        let id = GraphParameterId {
            graph_id: self.graph_id,
            index: u32::try_from(self.parameter_slots.len())
                .expect("graph parameter identity space exhausted"),
        };
        if let Some(existing) = self.parameter_slots.iter().find(|slot| {
            slot.pass == pass
                && byte_offset < slot.byte_offset + std::mem::size_of::<f32>()
                && slot.byte_offset < end
        }) {
            return Err(GraphParameterError::OverlappingSlots {
                pass,
                first: existing.id,
                second: id,
            });
        }
        let default = f32::from_ne_bytes(
            compute.parameters[byte_offset..end]
                .try_into()
                .expect("validated four-byte parameter range"),
        );
        if !default.is_finite() {
            return Err(GraphParameterError::NonFiniteDefault { pass, byte_offset });
        }
        if !(minimum..=maximum).contains(&default) {
            return Err(GraphParameterError::DefaultOutOfRange {
                pass,
                byte_offset,
                value: default,
                minimum,
                maximum,
            });
        }
        self.parameter_slots.push(GraphParameterSlot {
            id,
            name,
            pass,
            byte_offset,
            value_type: GraphParameterType::F32,
            unit,
            minimum_bits: minimum.to_bits(),
            maximum_bits: maximum.to_bits(),
        });
        Ok(id)
    }

    /// Returns parameter declarations that contribute to the selected output texture.
    ///
    /// Results retain graph declaration order. IDs are graph-local and must be rebound after
    /// rebuilding or loading a graph document.
    pub fn parameters_for_output(&self, output: TextureId) -> Vec<GraphParameterDescriptor> {
        if !self.has_texture(output) {
            return Vec::new();
        }
        let mut live_textures = HashSet::from([output]);
        let mut reachable_passes = HashSet::new();
        for (index, pass) in self.passes.iter().enumerate().rev() {
            let writes_live_texture = match pass {
                Pass::Upload { texture, .. } => live_textures.contains(texture),
                Pass::CopyTexture { destination, .. } => live_textures.contains(destination),
                Pass::Compute(compute) => compute
                    .writes
                    .iter()
                    .any(|texture| live_textures.contains(texture)),
                Pass::MixedCompute(compute) => compute
                    .writes
                    .iter()
                    .any(|texture| live_textures.contains(texture)),
                Pass::BufferUpload { .. }
                | Pass::BufferCompute(_)
                | Pass::IndirectBufferCompute(_)
                | Pass::ExternalInference(_) => false,
            };
            if !writes_live_texture {
                continue;
            }
            let pass_id = PassId {
                graph_id: self.graph_id,
                index: index as u32,
            };
            reachable_passes.insert(pass_id);
            match pass {
                Pass::CopyTexture {
                    source,
                    destination,
                } => {
                    live_textures.remove(destination);
                    live_textures.insert(*source);
                }
                Pass::Compute(compute) => {
                    for texture in &compute.writes {
                        live_textures.remove(texture);
                    }
                    live_textures.extend(compute.reads.iter().copied());
                }
                Pass::MixedCompute(compute) => {
                    for texture in &compute.writes {
                        live_textures.remove(texture);
                    }
                    live_textures.extend(compute.reads.iter().copied());
                }
                Pass::Upload { texture, .. } => {
                    live_textures.remove(texture);
                }
                Pass::BufferUpload { .. }
                | Pass::BufferCompute(_)
                | Pass::IndirectBufferCompute(_)
                | Pass::ExternalInference(_) => {}
            }
        }
        self.parameter_slots
            .iter()
            .filter(|slot| reachable_passes.contains(&slot.pass))
            .cloned()
            .collect()
    }

    /// Validates and attaches a configured graph operation.
    ///
    /// The operation is still represented by the graph's neutral intermediate form. Backend
    /// dispatch, pass fusion, resource lifetime analysis, and execution happen after
    /// [`Self::finish`] compiles the complete graph. A failed attachment rolls back newly appended
    /// graph state without copying resources already declared by earlier nodes.
    pub fn attach<N: GraphNode>(&mut self, node: N) -> Result<N::Output, N::Error> {
        let checkpoint = GraphCheckpoint::capture(self);
        match node.attach(self) {
            Ok(output) => Ok(output),
            Err(error) => {
                checkpoint.restore(self);
                Err(error)
            }
        }
    }

    fn ensure_graph_id(&mut self) -> u64 {
        if self.graph_id == 0 {
            let graph_id = NEXT_GRAPH_ID.fetch_add(1, Ordering::Relaxed);
            assert_ne!(graph_id, 0, "render graph identity space exhausted");
            self.graph_id = graph_id;
        }
        self.graph_id
    }

    fn next_pass_id(&mut self) -> PassId {
        PassId {
            graph_id: self.ensure_graph_id(),
            index: self.passes.len() as u32,
        }
    }

    fn push_pass(&mut self, pass: Pass) -> PassId {
        let pass_id = self.next_pass_id();
        self.passes.push(pass);
        self.steps.push(GraphStep::Pass(pass_id));
        pass_id
    }

    /// Declares a transient logical texture.
    pub fn create_texture(&mut self, desc: TextureDesc) -> Result<TextureId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId {
            graph_id: self.ensure_graph_id(),
            index: self.textures.len() as u32,
        };
        self.textures.push(TextureResource {
            id,
            desc,
            external: false,
            image: None,
        });
        Ok(id)
    }

    /// Imports a caller-owned logical texture into the graph.
    pub fn import_texture(&mut self, desc: TextureDesc) -> Result<TextureId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId {
            graph_id: self.ensure_graph_id(),
            index: self.textures.len() as u32,
        };
        self.textures.push(TextureResource {
            id,
            desc,
            external: true,
            image: None,
        });
        Ok(id)
    }

    /// Imports a logical texture resolved from a persistent temporal history binding.
    pub fn import_history_texture(&mut self, desc: TextureDesc) -> Result<TextureId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId {
            graph_id: self.ensure_graph_id(),
            index: self.textures.len() as u32,
        };
        self.textures.push(TextureResource {
            id,
            desc,
            external: true,
            image: None,
        });
        self.history_textures.push(id);
        Ok(id)
    }

    /// Declares a transient texture together with semantic image metadata.
    pub fn create_image(&mut self, image: ImageDesc) -> Result<TextureId, GraphError> {
        image
            .texture
            .validate()
            .map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId {
            graph_id: self.ensure_graph_id(),
            index: self.textures.len() as u32,
        };
        self.textures.push(TextureResource {
            id,
            desc: image.texture,
            external: false,
            image: Some(image),
        });
        Ok(id)
    }

    /// Imports a caller-owned texture together with semantic image metadata.
    pub fn import_image(&mut self, image: ImageDesc) -> Result<TextureId, GraphError> {
        image
            .texture
            .validate()
            .map_err(GraphError::InvalidDescriptor)?;
        let id = TextureId {
            graph_id: self.ensure_graph_id(),
            index: self.textures.len() as u32,
        };
        self.textures.push(TextureResource {
            id,
            desc: image.texture,
            external: true,
            image: Some(image),
        });
        Ok(id)
    }

    /// Declares a transient logical buffer.
    pub fn create_buffer(&mut self, desc: BufferDesc) -> Result<BufferId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = BufferId {
            graph_id: self.ensure_graph_id(),
            index: self.buffers.len() as u32,
        };
        self.buffers.push(BufferResource {
            id,
            desc,
            external: false,
        });
        Ok(id)
    }

    /// Imports a caller-owned logical buffer into the graph.
    pub fn import_buffer(&mut self, desc: BufferDesc) -> Result<BufferId, GraphError> {
        desc.validate().map_err(GraphError::InvalidDescriptor)?;
        let id = BufferId {
            graph_id: self.ensure_graph_id(),
            index: self.buffers.len() as u32,
        };
        self.buffers.push(BufferResource {
            id,
            desc,
            external: true,
        });
        Ok(id)
    }

    /// Declares a transient tensor for a future external operation.
    pub fn create_tensor(&mut self, mut resource: TensorResource) -> Result<TensorId, GraphError> {
        validate_graph_tensor_descriptor(&resource.descriptor)?;
        if resource.label.is_empty() {
            return Err(GraphError::EmptyTensorLabel);
        }
        let id = TensorId {
            graph_id: self.ensure_graph_id(),
            index: self.tensors.len() as u32,
        };
        resource.id = id;
        resource.external = false;
        self.tensors.push(resource);
        Ok(id)
    }

    /// Imports a caller-owned host or backend-staging tensor for a future external operation.
    pub fn import_tensor(&mut self, mut resource: TensorResource) -> Result<TensorId, GraphError> {
        validate_graph_tensor_descriptor(&resource.descriptor)?;
        if resource.label.is_empty() {
            return Err(GraphError::EmptyTensorLabel);
        }
        let id = TensorId {
            graph_id: self.ensure_graph_id(),
            index: self.tensors.len() as u32,
        };
        resource.id = id;
        resource.external = true;
        self.tensors.push(resource);
        Ok(id)
    }

    /// Returns the descriptor of a declared logical tensor.
    pub fn tensor_descriptor(&self, tensor: TensorId) -> Option<&TensorDescriptor> {
        self.tensor_resource(tensor)
            .map(|resource| &resource.descriptor)
    }

    /// Returns one graph-owned tensor resource by identifier.
    pub fn tensor(&self, tensor: TensorId) -> Option<&TensorResource> {
        self.tensor_resource(tensor)
    }

    /// Records an explicit host-staged image/tensor conversion in the graph.
    ///
    /// The conversion is deliberately not lowered to a backend compute pass. A concrete session
    /// owns the readback/upload operations and must report their completion separately.
    pub fn add_tensor_conversion_pass(
        &mut self,
        pass: TensorConversionPass,
    ) -> Result<(), GraphError> {
        if pass.label.is_empty() {
            return Err(GraphError::EmptyTensorConversionLabel);
        }
        if !self.has_texture(pass.texture) {
            return Err(GraphError::UnknownTexture {
                texture: pass.texture,
            });
        }
        if !self.has_tensor(pass.tensor) {
            return Err(GraphError::UnknownTensor {
                tensor: pass.tensor,
            });
        }
        let texture_desc = self
            .texture_desc(pass.texture)
            .expect("conversion texture was checked above");
        let tensor_desc = self
            .tensor_descriptor(pass.tensor)
            .expect("conversion tensor was checked above");
        validate_tensor_conversion_contract(&pass, texture_desc, tensor_desc)
            .map_err(GraphError::InvalidTensorConversion)?;
        self.steps
            .push(GraphStep::TensorConversion(self.tensor_conversions.len()));
        self.tensor_conversions.push(pass);
        Ok(())
    }

    /// Validates that graph tensors carry enough metadata for a future physical interop plan.
    ///
    /// This method performs no provider discovery and never claims that a native allocation is
    /// importable. A concrete adapter must still negotiate capabilities before execution.
    pub fn validate_zero_copy(&self, request: ZeroCopyRequest) -> Result<ZeroCopyPlan, GraphError> {
        if !self
            .tensors
            .iter()
            .any(|resource| resource.descriptor.memory == TensorMemory::SharedExternal)
        {
            return Err(GraphError::ZeroCopy(ZeroCopyError::CapabilityMissing {
                provider: requested_zero_copy_provider(&request),
                reason: "the graph has no shared external tensor resource".into(),
            }));
        }
        Err(GraphError::ZeroCopy(ZeroCopyError::CapabilityMissing {
            provider: requested_zero_copy_provider(&request),
            reason: "physical provider capabilities were not supplied to the neutral graph".into(),
        }))
    }

    /// Adds a validated external inference boundary to the graph.
    ///
    /// This G0 method only records graph structure. It neither creates an external runtime nor
    /// submits backend work; segmented execution begins in G1.
    pub fn add_external_inference_pass(
        &mut self,
        pass: ExternalInferencePass,
    ) -> Result<PassId, GraphError> {
        if pass.label.is_empty() {
            return Err(GraphError::EmptyExternalPassLabel);
        }
        if pass.operation.is_empty() || pass.identity.runtime_abi.is_empty() {
            return Err(GraphError::InvalidExternalOperation { label: pass.label });
        }
        if pass.inputs.is_empty() {
            return Err(GraphError::MissingExternalInputs { label: pass.label });
        }
        if pass.outputs.is_empty() {
            return Err(GraphError::MissingExternalOutputs { label: pass.label });
        }
        if matches!(&pass.provider, ProviderPolicy::Preferred(providers) if providers.is_empty()) {
            return Err(GraphError::EmptyPreferredProviders { label: pass.label });
        }

        let mut names = HashSet::new();
        let mut tensors = HashSet::new();
        for binding in pass.inputs.iter().chain(pass.outputs.iter()) {
            if binding.name.is_empty() {
                return Err(GraphError::EmptyExternalBindingName { label: pass.label });
            }
            if !names.insert(binding.name.as_str()) {
                return Err(GraphError::DuplicateExternalBindingName {
                    label: pass.label,
                    name: binding.name.clone(),
                });
            }
            let resource =
                self.tensor_resource(binding.tensor)
                    .ok_or(GraphError::UnknownTensor {
                        tensor: binding.tensor,
                    })?;
            binding
                .descriptor
                .validate()
                .map_err(GraphError::InvalidTensorDescriptor)?;
            if resource.descriptor != binding.descriptor {
                return Err(GraphError::ExternalTensorDescriptorMismatch {
                    label: pass.label,
                    tensor: binding.tensor,
                });
            }
            if !tensors.insert(binding.tensor) {
                return Err(GraphError::ExternalTensorAlias {
                    label: pass.label,
                    tensor: binding.tensor,
                });
            }
        }

        Ok(self.push_pass(Pass::ExternalInference(pass)))
    }

    /// Returns the descriptor of a declared logical buffer.
    pub fn buffer_desc(&self, buffer: BufferId) -> Option<BufferDesc> {
        self.buffers
            .get(buffer.index() as usize)
            .filter(|resource| resource.id == buffer)
            .map(|resource| resource.desc)
    }

    /// Returns the descriptor of a declared logical texture.
    pub fn texture_desc(&self, texture: TextureId) -> Option<TextureDesc> {
        self.textures
            .get(texture.index() as usize)
            .filter(|resource| resource.id == texture)
            .map(|resource| resource.desc)
    }

    /// Returns semantic image metadata for a resource when it was declared with `create_image`
    /// or `import_image`.
    pub fn image_desc(&self, texture: TextureId) -> Option<&ImageDesc> {
        self.textures
            .get(texture.index() as usize)
            .filter(|resource| resource.id == texture)
            .and_then(|resource| resource.image.as_ref())
    }

    fn has_texture(&self, id: TextureId) -> bool {
        self.textures
            .get(id.index() as usize)
            .is_some_and(|resource| resource.id == id)
    }

    fn has_buffer(&self, id: BufferId) -> bool {
        self.buffers
            .get(id.index() as usize)
            .is_some_and(|resource| resource.id == id)
    }

    fn has_tensor(&self, id: TensorId) -> bool {
        self.tensors
            .get(id.index() as usize)
            .is_some_and(|resource| resource.id == id)
    }

    fn texture_resource(&self, id: TextureId) -> Option<&TextureResource> {
        self.textures
            .get(id.index() as usize)
            .filter(|resource| resource.id == id)
    }

    fn buffer_resource(&self, id: BufferId) -> Option<&BufferResource> {
        self.buffers
            .get(id.index() as usize)
            .filter(|resource| resource.id == id)
    }

    fn tensor_resource(&self, id: TensorId) -> Option<&TensorResource> {
        self.tensors
            .get(id.index() as usize)
            .filter(|resource| resource.id == id)
    }
}

fn validate_graph_tensor_descriptor(descriptor: &TensorDescriptor) -> Result<(), GraphError> {
    match descriptor.memory {
        TensorMemory::Host | TensorMemory::BackendStaging => descriptor
            .validate()
            .map_err(GraphError::InvalidTensorDescriptor),
        TensorMemory::ProviderDevice | TensorMemory::SharedExternal => {
            let TensorShape::Static(shape) = &descriptor.shape else {
                return Err(GraphError::InvalidTensorDescriptor(
                    TensorDescriptorError::SymbolicShapeUnsupported,
                ));
            };
            if shape.is_empty() || shape.contains(&0) {
                return Err(GraphError::InvalidTensorDescriptor(if shape.is_empty() {
                    TensorDescriptorError::EmptyShape
                } else {
                    TensorDescriptorError::ZeroDimension
                }));
            }
            if descriptor.scalar != ScalarType::F32 || descriptor.layout != TensorLayout::NHWC {
                return Err(GraphError::InvalidTensorDescriptor(
                    TensorDescriptorError::UnsupportedMemory {
                        memory: descriptor.memory,
                    },
                ));
            }
            Ok(())
        }
    }
}

fn requested_zero_copy_provider(request: &ZeroCopyRequest) -> ProviderKind {
    match &request.provider {
        ProviderPolicy::Required(provider) | ProviderPolicy::RequiredWithSync { provider, .. } => {
            *provider
        }
        ProviderPolicy::Preferred(providers) => {
            providers.first().copied().unwrap_or(ProviderKind::Cpu)
        }
        ProviderPolicy::Auto => ProviderKind::Cpu,
    }
}
