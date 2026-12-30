//! Logical storage lifetimes, reuse decisions and checked payload estimates.

use std::{collections::HashSet, error::Error, fmt};

use crate::{BufferDesc, BufferId, Pass, PassId, PlanStep, RenderPlan, TextureDesc, TextureId};

/// Conservative logical lifetime of one graph resource in an immutable render plan.
///
/// Pass indices refer to the plan's execution order. An absent endpoint means that the resource
/// is declared but never referenced by an executable pass. This is a logical schedule only; it
/// does not extend the lifetime of backend allocations or synchronization leases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceLifetime {
    /// First pass that reads or writes the texture.
    pub first_use: Option<usize>,
    /// Last pass that reads or writes the texture.
    pub last_use: Option<usize>,
}

impl ResourceLifetime {
    /// Returns whether two non-empty lifetimes overlap in execution order.
    pub fn overlaps(self, other: Self) -> bool {
        match (
            self.first_use,
            self.last_use,
            other.first_use,
            other.last_use,
        ) {
            (Some(left_first), Some(left_last), Some(right_first), Some(right_last)) => {
                left_first <= right_last && right_first <= left_last
            }
            _ => false,
        }
    }
}

/// Backward-compatible name for texture-only lifetime queries.
pub type TextureLifetime = ResourceLifetime;

/// Selects a typed texture or storage-buffer resource for allocation planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AllocationResource {
    /// A logical texture allocation.
    Texture(TextureId),
    /// A logical storage-buffer allocation.
    Buffer(BufferId),
}

impl AllocationResource {
    /// Returns the selected texture, if this is a texture resource.
    pub const fn texture(self) -> Option<TextureId> {
        match self {
            Self::Texture(texture) => Some(texture),
            Self::Buffer(_) => None,
        }
    }

    /// Returns the selected buffer, if this is a buffer resource.
    pub const fn buffer(self) -> Option<BufferId> {
        match self {
            Self::Texture(_) => None,
            Self::Buffer(buffer) => Some(buffer),
        }
    }

    /// Returns whether this resource is a texture.
    pub const fn is_texture(self) -> bool {
        matches!(self, Self::Texture(_))
    }

    /// Returns whether this resource is a storage buffer.
    pub const fn is_buffer(self) -> bool {
        matches!(self, Self::Buffer(_))
    }
}

/// The level at which two transient resources may be reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AllocationReuseLevel {
    /// The neutral planner assigned both logical resources to one transient slot.
    LogicalSlot,
    /// A backend reused one resource handle across compatible non-overlapping transient uses or
    /// after a completed pooled allocation.
    ResourceHandle,
    /// A backend proved that two resources share driver-managed memory.
    PhysicalMemory,
}

/// A typed, backend-neutral decision to reuse one transient allocation slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationAliasDecision {
    /// First logical resource in declaration/lifetime order.
    pub first: AllocationResource,
    /// Second logical resource that can reuse the slot after `first` completes.
    pub second: AllocationResource,
    /// Shared logical slot selected by the deterministic planner.
    pub slot: AllocationSlotId,
    /// Reuse level proven by this decision.
    pub level: AllocationReuseLevel,
}

/// Why a requested logical alias decision is invalid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationAliasError {
    /// A resource does not belong to the allocation plan.
    UnknownResource {
        /// Logical allocation resource involved in the decision.
        resource: AllocationResource,
    },
    /// A resource cannot alias itself.
    SameResource {
        /// Logical allocation resource involved in the decision.
        resource: AllocationResource,
    },
    /// External resources are owned by the caller and cannot be transiently reused.
    ExternalResource {
        /// Logical allocation resource involved in the decision.
        resource: AllocationResource,
    },
    /// Persistent history resources cannot alias transient resources.
    HistoryResource {
        /// Logical allocation resource involved in the decision.
        resource: AllocationResource,
    },
    /// A declared resource is never used by an executable step.
    UnusedResource {
        /// Logical allocation resource involved in the decision.
        resource: AllocationResource,
    },
    /// Resource lifetimes overlap in the canonical execution order.
    OverlappingLifetimes {
        /// First logical allocation resource in the comparison.
        first: AllocationResource,
        /// Second logical allocation resource in the comparison.
        second: AllocationResource,
    },
    /// Descriptors or resource kinds are not physically compatible.
    IncompatibleDescriptors {
        /// First logical allocation resource in the comparison.
        first: AllocationResource,
        /// Second logical allocation resource in the comparison.
        second: AllocationResource,
    },
    /// The planner did not assign both resources to the same logical slot.
    DifferentSlots {
        /// First logical allocation resource in the comparison.
        first: AllocationResource,
        /// Second logical allocation resource in the comparison.
        second: AllocationResource,
    },
}

impl fmt::Display for AllocationAliasError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownResource { resource } => {
                write!(formatter, "unknown allocation resource {resource:?}")
            }
            Self::SameResource { resource } => {
                write!(formatter, "resource {resource:?} cannot alias itself")
            }
            Self::ExternalResource { resource } => write!(
                formatter,
                "external resource {resource:?} cannot be aliased"
            ),
            Self::HistoryResource { resource } => {
                write!(formatter, "history resource {resource:?} cannot be aliased")
            }
            Self::UnusedResource { resource } => {
                write!(formatter, "unused resource {resource:?} cannot be aliased")
            }
            Self::OverlappingLifetimes { first, second } => {
                write!(
                    formatter,
                    "allocation lifetimes overlap for {first:?} and {second:?}"
                )
            }
            Self::IncompatibleDescriptors { first, second } => {
                write!(
                    formatter,
                    "allocation descriptors are incompatible for {first:?} and {second:?}"
                )
            }
            Self::DifferentSlots { first, second } => {
                write!(
                    formatter,
                    "resources {first:?} and {second:?} were not assigned to one slot"
                )
            }
        }
    }
}

impl Error for AllocationAliasError {}

/// Typed physical-compatibility key used by the neutral allocation planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AllocationClass {
    /// Exact texture descriptor compatibility.
    Texture(TextureDesc),
    /// Exact storage-buffer descriptor compatibility.
    Buffer(BufferDesc),
}

/// Stable identifier for a planned transient allocation slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AllocationSlotId(u32);

impl AllocationSlotId {
    /// Returns the deterministic zero-based slot index.
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// One physical-compatibility class in a neutral allocation plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AllocationSlot {
    /// Stable slot identity assigned by the planner.
    pub id: AllocationSlotId,
    /// Exact descriptor class shared by resources assigned to this slot.
    pub class: AllocationClass,
}

/// Lifetime and assignment facts for one logical texture or buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceAllocation {
    /// Typed graph resource described by this record.
    pub resource: AllocationResource,
    /// Conservative plan-order lifetime.
    pub lifetime: ResourceLifetime,
    /// Whether the resource is supplied by the caller.
    pub external: bool,
    /// Whether the resource is persistent temporal history.
    pub history: bool,
    /// Planned transient slot, or `None` for excluded or unused resources.
    pub slot: Option<AllocationSlotId>,
}

/// Deterministic backend-neutral allocation plan for graph textures and buffers.
///
/// The planner uses exact descriptor equality and non-overlapping executable lifetimes. External
/// resources and persistent history textures are intentionally excluded from slot assignment.
/// The result is a scheduling contract for a backend; it is not proof that physical memory was
/// aliased. Backends must still account for usage compatibility, synchronization, and ownership.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocationPlan {
    resources: Vec<ResourceAllocation>,
    slots: Vec<AllocationSlot>,
    peak_live_resources: usize,
}

/// Logical payload totals derived from immutable graph descriptors.
///
/// Texture slots are counted once, imported/history/unused textures are counted individually, and
/// every buffer descriptor is counted separately. This estimate does not describe native texture
/// layout, allocator overhead, physical aliasing, or driver memory use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KnownPayloadEstimate {
    /// Packed payload of transient texture allocation-plan slots.
    pub transient_texture_slot_bytes: u64,
    /// Packed payload of textures without a transient allocation-plan slot.
    pub non_slotted_texture_bytes: u64,
    /// Packed payload of persistent history textures, counted once per session.
    pub history_texture_bytes: u64,
    /// Sum of every declared graph buffer descriptor, without assuming buffer aliasing.
    pub buffer_bytes: u64,
    /// Payload of separately allocated uniform buffers used by plan compute passes.
    pub uniform_buffer_bytes: u64,
    /// Checked sum of all five reported categories.
    pub total_bytes: u64,
}

/// Failure while summing descriptor payloads into a [`KnownPayloadEstimate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnownPayloadEstimateError {
    /// One texture descriptor's packed texel payload exceeds the `u64` domain.
    TextureSizeOverflow,
    /// A pinned output texture does not belong to this render plan.
    UnknownPinnedTexture {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// A runtime-repeat pass does not belong to this render plan.
    UnknownRuntimeRepeatPass {
        /// Identifier of the affected pass.
        pass: PassId,
    },
    /// Aligned uniform parameter payload exceeds the `u64` domain.
    UniformSizeOverflow,
    /// The sum of otherwise representable descriptor payloads exceeds the `u64` domain.
    TotalOverflow,
}

impl fmt::Display for KnownPayloadEstimateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TextureSizeOverflow => formatter.write_str("texture payload exceeds u64"),
            Self::UnknownPinnedTexture { texture } => {
                write!(
                    formatter,
                    "pinned texture {texture:?} is not in this render plan"
                )
            }
            Self::UnknownRuntimeRepeatPass { pass } => {
                write!(
                    formatter,
                    "runtime-repeat pass {pass:?} is not in this render plan"
                )
            }
            Self::UniformSizeOverflow => formatter.write_str("uniform payload exceeds u64"),
            Self::TotalOverflow => formatter.write_str("known payload total exceeds u64"),
        }
    }
}

impl Error for KnownPayloadEstimateError {}

fn texture_payload_bytes(desc: TextureDesc) -> Result<u64, KnownPayloadEstimateError> {
    let mut width = u64::from(desc.extent.width);
    let mut height = u64::from(desc.extent.height);
    let mut depth = u64::from(desc.extent.depth);
    let mut texels = 0_u64;
    for _ in 0..desc.mip_levels {
        let mip_texels = width
            .checked_mul(height)
            .and_then(|size| size.checked_mul(depth))
            .ok_or(KnownPayloadEstimateError::TextureSizeOverflow)?;
        texels = texels
            .checked_add(mip_texels)
            .ok_or(KnownPayloadEstimateError::TextureSizeOverflow)?;
        width = (width / 2).max(1);
        height = (height / 2).max(1);
        depth = (depth / 2).max(1);
    }
    let bytes_per_texel = u64::try_from(desc.format.bytes_per_texel())
        .map_err(|_| KnownPayloadEstimateError::TextureSizeOverflow)?;
    texels
        .checked_mul(u64::from(desc.array_layers))
        .and_then(|size| size.checked_mul(bytes_per_texel))
        .ok_or(KnownPayloadEstimateError::TextureSizeOverflow)
}

fn aligned_uniform_payload_bytes(size: usize) -> Result<u64, KnownPayloadEstimateError> {
    let aligned = size
        .max(16)
        .checked_add(15)
        .map(|size| size / 16 * 16)
        .ok_or(KnownPayloadEstimateError::UniformSizeOverflow)?;
    u64::try_from(aligned).map_err(|_| KnownPayloadEstimateError::UniformSizeOverflow)
}

fn pass_uniform_payload_bytes(pass: &Pass) -> Result<u64, KnownPayloadEstimateError> {
    match pass {
        Pass::Compute(compute) => aligned_uniform_payload_bytes(compute.parameters.len()),
        Pass::MixedCompute(compute) if !compute.parameters.is_empty() => {
            aligned_uniform_payload_bytes(compute.parameters.len())
        }
        _ => Ok(0),
    }
}

impl AllocationPlan {
    /// Returns resource records in stable texture-then-buffer declaration order.
    pub fn resources(&self) -> &[ResourceAllocation] {
        &self.resources
    }

    /// Returns planned transient slots in ascending deterministic slot order.
    pub fn slots(&self) -> &[AllocationSlot] {
        &self.slots
    }

    /// Returns the planned record for one logical resource.
    pub fn resource(&self, resource: impl Into<AllocationResource>) -> Option<&ResourceAllocation> {
        let resource = resource.into();
        self.resources
            .iter()
            .find(|record| record.resource == resource)
    }

    /// Returns the number of distinct transient allocation slots.
    pub const fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Returns the maximum number of simultaneously live allocatable resources.
    pub const fn peak_live_resources(&self) -> usize {
        self.peak_live_resources
    }

    /// Returns how many logical resources reuse an already assigned transient slot.
    pub fn logical_reuse_count(&self) -> usize {
        self.resources
            .iter()
            .filter(|resource| resource.slot.is_some())
            .count()
            .saturating_sub(self.slots.len())
    }

    /// Validates and returns the deterministic logical-slot reuse decision for two resources.
    pub fn logical_alias_decision(
        &self,
        first: AllocationResource,
        second: AllocationResource,
    ) -> Result<AllocationAliasDecision, AllocationAliasError> {
        if first == second {
            return Err(AllocationAliasError::SameResource { resource: first });
        }
        let first_record = self
            .resource(first)
            .ok_or(AllocationAliasError::UnknownResource { resource: first })?;
        let second_record = self
            .resource(second)
            .ok_or(AllocationAliasError::UnknownResource { resource: second })?;
        for record in [first_record, second_record] {
            if record.external {
                return Err(AllocationAliasError::ExternalResource {
                    resource: record.resource,
                });
            }
            if record.history {
                return Err(AllocationAliasError::HistoryResource {
                    resource: record.resource,
                });
            }
            if record.lifetime.first_use.is_none() || record.lifetime.last_use.is_none() {
                return Err(AllocationAliasError::UnusedResource {
                    resource: record.resource,
                });
            }
        }
        let first_slot = self.allocation_slot(first);
        let second_slot = self.allocation_slot(second);
        if first_slot.map(|slot| slot.class) != second_slot.map(|slot| slot.class) {
            return Err(AllocationAliasError::IncompatibleDescriptors { first, second });
        }
        if first_record.lifetime.overlaps(second_record.lifetime) {
            return Err(AllocationAliasError::OverlappingLifetimes { first, second });
        }
        match (first_record.slot, second_record.slot) {
            (Some(first_slot), Some(second_slot)) if first_slot == second_slot => {
                Ok(AllocationAliasDecision {
                    first,
                    second,
                    slot: first_slot,
                    level: AllocationReuseLevel::LogicalSlot,
                })
            }
            _ => Err(AllocationAliasError::DifferentSlots { first, second }),
        }
    }

    fn allocation_slot(&self, resource: AllocationResource) -> Option<&AllocationSlot> {
        self.resource(resource)
            .and_then(|record| record.slot)
            .and_then(|slot| self.slots.iter().find(|candidate| candidate.id == slot))
    }
}

impl From<TextureId> for AllocationResource {
    fn from(texture: TextureId) -> Self {
        Self::Texture(texture)
    }
}

impl From<BufferId> for AllocationResource {
    fn from(buffer: BufferId) -> Self {
        Self::Buffer(buffer)
    }
}

/// Logical allocation facts for one graph texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureAllocationInspection {
    /// Logical texture described by this record.
    pub texture: TextureId,
    /// Conservative plan-order lifetime.
    pub lifetime: TextureLifetime,
    /// Whether the texture is supplied by the caller.
    pub external: bool,
    /// Whether the texture is persistent temporal history.
    pub history: bool,
}

/// Backend-neutral allocation and lifetime inspection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocationInspection {
    textures: Vec<TextureAllocationInspection>,
    peak_live_textures: usize,
    aliasing_candidates: Vec<(TextureId, TextureId)>,
    aliasing_decisions: Vec<(TextureId, TextureId)>,
}

impl AllocationInspection {
    /// Returns logical texture allocation records in declaration order.
    pub fn textures(&self) -> &[TextureAllocationInspection] {
        &self.textures
    }

    /// Returns one logical texture allocation record.
    pub fn texture(&self, texture: TextureId) -> Option<&TextureAllocationInspection> {
        self.textures
            .iter()
            .find(|record| record.texture == texture)
    }

    /// Returns the maximum number of simultaneously live logical textures.
    pub const fn peak_live_textures(&self) -> usize {
        self.peak_live_textures
    }

    /// Returns conservative pairs of transient textures whose logical lifetimes do not overlap.
    ///
    /// These are candidates for backend-owned physical reuse, not proof that two GPU handles
    /// were aliased. A backend must still validate usage flags, allocation compatibility, and
    /// synchronization before reusing storage.
    pub fn aliasing_candidates(&self) -> &[(TextureId, TextureId)] {
        &self.aliasing_candidates
    }

    /// Returns physical alias decisions, which are absent until a backend proves them.
    pub fn aliasing_decisions(&self) -> &[(TextureId, TextureId)] {
        &self.aliasing_decisions
    }
}

impl RenderPlan {
    /// Computes conservative lifetimes for all logical textures and storage buffers.
    ///
    /// The returned order is stable: textures in declaration order followed by buffers in
    /// declaration order. Lifetimes are indexed by the canonical [`PlanStep`] sequence, so an
    /// image/tensor conversion keeps its source texture live across the explicit boundary.
    pub fn resource_lifetimes(&self) -> Vec<(AllocationResource, ResourceLifetime)> {
        let mut lifetimes = self
            .textures
            .iter()
            .map(|resource| {
                (
                    AllocationResource::Texture(resource.id),
                    ResourceLifetime {
                        first_use: None,
                        last_use: None,
                    },
                )
            })
            .chain(self.buffers.iter().map(|resource| {
                (
                    AllocationResource::Buffer(resource.id),
                    ResourceLifetime {
                        first_use: None,
                        last_use: None,
                    },
                )
            }))
            .collect::<Vec<_>>();

        for (step_index, step) in self.steps().enumerate() {
            let resources = match step {
                PlanStep::Pass { pass, .. } => pass_textures(pass)
                    .map(AllocationResource::Texture)
                    .chain(
                        pass_buffers(pass)
                            .into_iter()
                            .map(AllocationResource::Buffer),
                    )
                    .collect::<Vec<_>>(),
                PlanStep::TensorConversion { conversion, .. } => {
                    vec![AllocationResource::Texture(conversion.texture)]
                }
            };
            for resource in resources {
                if let Some((_, lifetime)) = lifetimes
                    .iter_mut()
                    .find(|(declared, _)| *declared == resource)
                {
                    lifetime.first_use.get_or_insert(step_index);
                    lifetime.last_use = Some(step_index);
                }
            }
        }

        lifetimes
    }

    /// Computes conservative lifetimes for all logical textures.
    pub fn texture_lifetimes(&self) -> Vec<(TextureId, TextureLifetime)> {
        self.resource_lifetimes()
            .into_iter()
            .filter_map(|(resource, lifetime)| match resource {
                AllocationResource::Texture(texture) => Some((texture, lifetime)),
                AllocationResource::Buffer(_) => None,
            })
            .collect()
    }

    /// Drops texture and buffer declarations unused by executable steps unless retained by the
    /// caller. Resource IDs and the order of remaining declarations stay unchanged. History
    /// textures and runtime-repeat condition buffers keep their descriptors.
    pub fn discard_unused_allocations(&mut self, retained: &[AllocationResource]) {
        let mut used = retained.iter().copied().collect::<HashSet<_>>();
        used.extend(
            self.history_textures
                .iter()
                .copied()
                .map(AllocationResource::Texture),
        );
        used.extend(
            self.runtime_repeat_regions
                .iter()
                .map(|region| AllocationResource::Buffer(region.condition_buffer)),
        );
        for step in self.steps() {
            match step {
                PlanStep::Pass { pass, .. } => {
                    used.extend(pass_textures(pass).map(AllocationResource::Texture));
                    used.extend(
                        pass_buffers(pass)
                            .into_iter()
                            .map(AllocationResource::Buffer),
                    );
                }
                PlanStep::TensorConversion { conversion, .. } => {
                    used.insert(AllocationResource::Texture(conversion.texture));
                }
            }
        }
        self.textures
            .retain(|resource| used.contains(&AllocationResource::Texture(resource.id)));
        self.buffers
            .retain(|resource| used.contains(&AllocationResource::Buffer(resource.id)));
    }

    /// Builds a deterministic transient allocation schedule for textures and storage buffers.
    ///
    /// Resources are considered in first-use order, then by resource kind and graph-local index.
    /// A resource reuses the first compatible slot whose prior lifetime ended before its first
    /// use. External resources, persistent history textures, and resources never referenced by
    /// an executable pass receive no slot and never contribute to the peak transient count.
    pub fn allocation_plan(&self) -> AllocationPlan {
        let lifetimes = self.resource_lifetimes();
        let mut resources = self
            .textures
            .iter()
            .map(|resource| ResourceAllocation {
                resource: AllocationResource::Texture(resource.id),
                lifetime: lifetime_for(&lifetimes, AllocationResource::Texture(resource.id)),
                external: resource.external,
                history: self.is_history_texture(resource.id),
                slot: None,
            })
            .chain(self.buffers.iter().map(|resource| ResourceAllocation {
                resource: AllocationResource::Buffer(resource.id),
                lifetime: lifetime_for(&lifetimes, AllocationResource::Buffer(resource.id)),
                external: resource.external,
                history: false,
                slot: None,
            }))
            .collect::<Vec<_>>();

        let mut candidates = resources
            .iter()
            .filter_map(|record| {
                record.lifetime.first_use?;
                record.lifetime.last_use?;
                if record.external || record.history {
                    return None;
                }
                Some((
                    record.resource,
                    record.lifetime,
                    self.allocation_class(record.resource),
                ))
            })
            .collect::<Vec<_>>();
        candidates.sort_by_key(|(resource, lifetime, _)| {
            (
                lifetime.first_use.unwrap_or(usize::MAX),
                allocation_resource_order(*resource),
                lifetime.last_use.unwrap_or(usize::MAX),
            )
        });

        struct SlotState {
            slot: AllocationSlot,
            last_use: usize,
        }

        let mut slot_states = Vec::<SlotState>::new();
        for (resource, lifetime, class) in candidates {
            let first_use = lifetime
                .first_use
                .expect("allocation candidates have a first use");
            let last_use = lifetime
                .last_use
                .expect("allocation candidates have a last use");
            let slot = slot_states
                .iter_mut()
                .find(|state| state.slot.class == class && state.last_use < first_use)
                .map(|state| {
                    state.last_use = last_use;
                    state.slot.id
                })
                .unwrap_or_else(|| {
                    let id = AllocationSlotId(slot_states.len() as u32);
                    slot_states.push(SlotState {
                        slot: AllocationSlot { id, class },
                        last_use,
                    });
                    id
                });
            if let Some(record) = resources
                .iter_mut()
                .find(|record| record.resource == resource)
            {
                record.slot = Some(slot);
            }
        }

        let peak_live_resources = (0..self.steps.len())
            .map(|pass| {
                resources
                    .iter()
                    .filter(|record| {
                        record.slot.is_some()
                            && record.lifetime.first_use.is_some_and(|first| first <= pass)
                            && record.lifetime.last_use.is_some_and(|last| pass <= last)
                    })
                    .count()
            })
            .max()
            .unwrap_or(0);

        AllocationPlan {
            resources,
            slots: slot_states.into_iter().map(|state| state.slot).collect(),
            peak_live_resources,
        }
    }

    /// Estimates known packed payload from the plan's texture allocation slots and descriptors.
    ///
    /// Transient texture slots are counted once. External and unused textures have no slot and are
    /// counted individually; persistent history textures are reported separately and counted once.
    /// Every buffer is counted from its descriptor because the
    /// current executor retains each graph buffer independently. This is deterministic logical
    /// payload, not a prediction of driver or allocator residency.
    pub fn known_payload_estimate(
        &self,
    ) -> Result<KnownPayloadEstimate, KnownPayloadEstimateError> {
        let allocation = self.allocation_plan();
        let mut estimate = KnownPayloadEstimate::default();

        for slot in allocation.slots() {
            if let AllocationClass::Texture(desc) = slot.class {
                estimate.transient_texture_slot_bytes = estimate
                    .transient_texture_slot_bytes
                    .checked_add(texture_payload_bytes(desc)?)
                    .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
            }
        }

        for texture in &self.textures {
            let resource = allocation
                .resource(AllocationResource::Texture(texture.id))
                .expect("every declared texture has an allocation record");
            if resource.slot.is_none() {
                let total = if resource.history {
                    &mut estimate.history_texture_bytes
                } else {
                    &mut estimate.non_slotted_texture_bytes
                };
                *total = total
                    .checked_add(texture_payload_bytes(texture.desc)?)
                    .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
            }
        }

        for buffer in &self.buffers {
            estimate.buffer_bytes = estimate
                .buffer_bytes
                .checked_add(buffer.desc.size)
                .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
        }

        estimate.total_bytes = estimate
            .transient_texture_slot_bytes
            .checked_add(estimate.non_slotted_texture_bytes)
            .and_then(|total| total.checked_add(estimate.history_texture_bytes))
            .and_then(|total| total.checked_add(estimate.buffer_bytes))
            .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
        Ok(estimate)
    }

    /// Estimates known payload for one execution of this plan with selected texture outputs.
    ///
    /// Selected textures assigned to a transient slot need separate allocations when readback
    /// pinning prevents the remaining slot members from sharing their allocation. The estimate
    /// adds exactly the additional handles needed for the selected set. It also includes the
    /// aligned uniform buffers retained for every plan pass and the maximum additional replay of
    /// runtime-repeat bodies. It is a conservative logical payload estimate; it excludes upload
    /// and readback staging, temporal-history allocations, host payloads, allocator overhead, and
    /// driver-private residency.
    pub fn known_execution_payload_estimate(
        &self,
        pinned_textures: &[TextureId],
    ) -> Result<KnownPayloadEstimate, KnownPayloadEstimateError> {
        let allocation = self.allocation_plan();
        let mut estimate = self.known_payload_estimate()?;
        let mut unique_pinned = Vec::with_capacity(pinned_textures.len());

        for texture in pinned_textures.iter().copied() {
            if unique_pinned.contains(&texture) {
                continue;
            }
            self.textures
                .iter()
                .find(|resource| resource.id == texture)
                .ok_or(KnownPayloadEstimateError::UnknownPinnedTexture { texture })?;
            unique_pinned.push(texture);
        }

        for slot in allocation.slots() {
            let AllocationClass::Texture(desc) = slot.class else {
                continue;
            };
            let members = allocation
                .resources()
                .iter()
                .filter(|resource| resource.slot == Some(slot.id))
                .collect::<Vec<_>>();
            let pinned_members = members
                .iter()
                .filter(|resource| {
                    matches!(resource.resource, AllocationResource::Texture(texture) if unique_pinned.contains(&texture))
                })
                .count();
            let additional_handles = if pinned_members == members.len() {
                pinned_members.saturating_sub(1)
            } else {
                pinned_members
            };
            if additional_handles != 0 {
                let bytes = texture_payload_bytes(desc)?
                    .checked_mul(
                        u64::try_from(additional_handles)
                            .map_err(|_| KnownPayloadEstimateError::TotalOverflow)?,
                    )
                    .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
                estimate.transient_texture_slot_bytes = estimate
                    .transient_texture_slot_bytes
                    .checked_add(bytes)
                    .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
            }
        }

        let pass_uniform_bytes = self
            .passes
            .iter()
            .map(pass_uniform_payload_bytes)
            .collect::<Result<Vec<_>, _>>()?;
        let mut uniform_bytes = pass_uniform_bytes.iter().try_fold(0_u64, |total, bytes| {
            total
                .checked_add(*bytes)
                .ok_or(KnownPayloadEstimateError::TotalOverflow)
        })?;

        for region in &self.runtime_repeat_regions {
            let repeated_bytes = region.passes.iter().try_fold(0_u64, |total, pass_id| {
                let index = self.pass_ids.iter().position(|id| id == pass_id).ok_or(
                    KnownPayloadEstimateError::UnknownRuntimeRepeatPass { pass: *pass_id },
                )?;
                let bytes = pass_uniform_bytes.get(index).ok_or(
                    KnownPayloadEstimateError::UnknownRuntimeRepeatPass { pass: *pass_id },
                )?;
                total
                    .checked_add(*bytes)
                    .ok_or(KnownPayloadEstimateError::TotalOverflow)
            })?;
            let repeated_bytes = repeated_bytes
                .checked_mul(region.maximum_repeats)
                .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
            uniform_bytes = uniform_bytes
                .checked_add(repeated_bytes)
                .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
        }

        estimate.uniform_buffer_bytes = uniform_bytes;
        estimate.total_bytes = estimate
            .transient_texture_slot_bytes
            .checked_add(estimate.non_slotted_texture_bytes)
            .and_then(|total| total.checked_add(estimate.history_texture_bytes))
            .and_then(|total| total.checked_add(estimate.buffer_bytes))
            .and_then(|total| total.checked_add(estimate.uniform_buffer_bytes))
            .ok_or(KnownPayloadEstimateError::TotalOverflow)?;
        Ok(estimate)
    }

    fn allocation_class(&self, resource: AllocationResource) -> AllocationClass {
        match resource {
            AllocationResource::Texture(texture) => AllocationClass::Texture(
                self.textures
                    .iter()
                    .find(|declared| declared.id == texture)
                    .expect("allocation resource belongs to this plan")
                    .desc,
            ),
            AllocationResource::Buffer(buffer) => AllocationClass::Buffer(
                self.buffers
                    .iter()
                    .find(|declared| declared.id == buffer)
                    .expect("allocation resource belongs to this plan")
                    .desc,
            ),
        }
    }

    /// Reports logical texture allocation facts derived from the immutable plan.
    ///
    /// The report includes conservative non-overlapping transient pairs that a backend may
    /// consider for physical reuse. It does not claim that the backend actually aliased them.
    pub fn allocation_inspection(&self) -> AllocationInspection {
        let lifetimes = self.texture_lifetimes();
        let textures = self
            .textures
            .iter()
            .map(|resource| TextureAllocationInspection {
                texture: resource.id,
                lifetime: lifetimes
                    .iter()
                    .find(|(texture, _)| *texture == resource.id)
                    .map(|(_, lifetime)| *lifetime)
                    .expect("every texture has a lifetime report"),
                external: resource.external,
                history: self.is_history_texture(resource.id),
            })
            .collect::<Vec<_>>();
        let peak_live_textures = (0..self.steps.len())
            .map(|pass| {
                textures
                    .iter()
                    .filter(|texture| {
                        texture
                            .lifetime
                            .first_use
                            .is_some_and(|first| first <= pass)
                            && texture.lifetime.last_use.is_some_and(|last| pass <= last)
                    })
                    .count()
            })
            .max()
            .unwrap_or(0);
        let aliasing_candidates = textures
            .iter()
            .enumerate()
            .flat_map(|(left_index, left)| {
                textures
                    .iter()
                    .skip(left_index + 1)
                    .filter_map(move |right| {
                        if left.external
                            || right.external
                            || left.history
                            || right.history
                            || left.lifetime.first_use.is_none()
                            || right.lifetime.first_use.is_none()
                        {
                            return None;
                        }
                        let left_resource = self
                            .textures
                            .iter()
                            .find(|resource| resource.id == left.texture)?;
                        let right_resource = self
                            .textures
                            .iter()
                            .find(|resource| resource.id == right.texture)?;
                        if left_resource.desc != right_resource.desc
                            || lifetimes_overlap(left.lifetime, right.lifetime)
                        {
                            return None;
                        }
                        Some((left.texture, right.texture))
                    })
            })
            .collect();
        AllocationInspection {
            textures,
            peak_live_textures,
            aliasing_candidates,
            aliasing_decisions: Vec::new(),
        }
    }
}

fn lifetimes_overlap(left: TextureLifetime, right: TextureLifetime) -> bool {
    left.overlaps(right)
}

fn lifetime_for(
    lifetimes: &[(AllocationResource, ResourceLifetime)],
    resource: AllocationResource,
) -> ResourceLifetime {
    lifetimes
        .iter()
        .find(|(declared, _)| *declared == resource)
        .map(|(_, lifetime)| *lifetime)
        .expect("every graph resource has a lifetime report")
}

fn allocation_resource_order(resource: AllocationResource) -> (u8, u32) {
    match resource {
        AllocationResource::Texture(texture) => (0, texture.index()),
        AllocationResource::Buffer(buffer) => (1, buffer.index()),
    }
}

fn pass_textures(pass: &Pass) -> impl Iterator<Item = TextureId> + '_ {
    match pass {
        Pass::Upload { texture, .. } => EitherTextureIter::One(std::iter::once(*texture)),
        Pass::CopyTexture {
            source,
            destination,
        } => EitherTextureIter::Pair([*source, *destination].into_iter()),
        Pass::Compute(compute) => {
            EitherTextureIter::Many(compute.reads.iter().chain(compute.writes.iter()).copied())
        }
        Pass::MixedCompute(compute) => {
            EitherTextureIter::Many(compute.reads.iter().chain(compute.writes.iter()).copied())
        }
        Pass::BufferUpload { .. }
        | Pass::BufferCompute(_)
        | Pass::IndirectBufferCompute(_)
        | Pass::ExternalInference(_) => EitherTextureIter::Empty,
    }
}

fn pass_buffers(pass: &Pass) -> Vec<BufferId> {
    match pass {
        Pass::BufferUpload { buffer, .. } => vec![*buffer],
        Pass::MixedCompute(compute) => compute
            .buffer_reads
            .iter()
            .chain(&compute.buffer_writes)
            .chain(
                compute
                    .buffer_bindings
                    .iter()
                    .map(|binding| &binding.buffer),
            )
            .copied()
            .collect(),
        Pass::BufferCompute(compute) => compute
            .reads
            .iter()
            .chain(&compute.writes)
            .chain(compute.bindings.iter().map(|binding| &binding.buffer))
            .copied()
            .collect(),
        Pass::IndirectBufferCompute(compute) => compute
            .reads
            .iter()
            .chain(&compute.writes)
            .chain(compute.bindings.iter().map(|binding| &binding.buffer))
            .copied()
            .chain(std::iter::once(compute.dispatch.buffer))
            .collect(),
        Pass::Upload { .. }
        | Pass::CopyTexture { .. }
        | Pass::Compute(_)
        | Pass::ExternalInference(_) => Vec::new(),
    }
}

enum EitherTextureIter<A, B> {
    Empty,
    One(A),
    Pair(std::array::IntoIter<TextureId, 2>),
    Many(B),
}

impl<A, B> Iterator for EitherTextureIter<A, B>
where
    A: Iterator<Item = TextureId>,
    B: Iterator<Item = TextureId>,
{
    type Item = TextureId;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::One(iterator) => iterator.next(),
            Self::Pair(iterator) => iterator.next(),
            Self::Many(iterator) => iterator.next(),
        }
    }
}
