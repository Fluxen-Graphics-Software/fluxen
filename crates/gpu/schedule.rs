//! Ordered plan steps and their mapping to the owning operation arrays.

use std::{
    collections::HashSet,
    hash::{Hash, Hasher},
};

use super::{Pass, PassId, RenderPlan, TensorConversionPass};

/// Stable identity of one ordered execution step in a render plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepId {
    graph_id: u64,
    index: u32,
}

impl Hash for StepId {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
    }
}

impl StepId {
    pub(super) const fn new(graph_id: u64, index: u32) -> Self {
        Self { graph_id, index }
    }

    /// Returns the stable graph-local index of this step.
    pub const fn index(self) -> u32 {
        self.index
    }
}

/// One ordered operation in the canonical render-plan execution view.
///
/// The compatibility [`RenderPlan::passes`] view contains only ordinary passes. Executors that
/// need to preserve image/tensor boundaries must consume [`RenderPlan::steps`] instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanStep<'a> {
    /// An ordinary graph pass with both its execution-step and legacy pass identity.
    Pass {
        /// Stable identity in the complete ordered plan.
        id: StepId,
        /// Compatibility identity used by output bindings and existing pass APIs.
        pass_id: PassId,
        /// Neutral operation to execute.
        pass: &'a Pass,
    },
    /// An explicit image/tensor boundary in the ordered plan.
    TensorConversion {
        /// Stable identity in the complete ordered plan.
        id: StepId,
        /// Conversion declaration and its copy policy.
        conversion: &'a TensorConversionPass,
    },
}

impl PlanStep<'_> {
    /// Returns the complete-plan identity of this step.
    pub const fn id(&self) -> StepId {
        match self {
            Self::Pass { id, .. } | Self::TensorConversion { id, .. } => *id,
        }
    }

    /// Returns the legacy pass identity when this is an ordinary pass.
    pub const fn pass_id(&self) -> Option<PassId> {
        match self {
            Self::Pass { pass_id, .. } => Some(*pass_id),
            Self::TensorConversion { .. } => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OperationSlot {
    Pass(usize),
    Conversion(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ScheduledStep {
    id: StepId,
    operation: OperationSlot,
}

impl ScheduledStep {
    pub(super) fn pass(id: StepId, slot: usize) -> Self {
        Self {
            id,
            operation: OperationSlot::Pass(slot),
        }
    }

    pub(super) fn conversion(id: StepId, slot: usize) -> Self {
        Self {
            id,
            operation: OperationSlot::Conversion(slot),
        }
    }

    pub(super) fn resolve(self, plan: &RenderPlan) -> PlanStep<'_> {
        match self.operation {
            OperationSlot::Pass(slot) => PlanStep::Pass {
                id: self.id,
                pass_id: plan.pass_ids[slot],
                pass: &plan.passes[slot],
            },
            OperationSlot::Conversion(slot) => PlanStep::TensorConversion {
                id: self.id,
                conversion: &plan.tensor_conversions[slot],
            },
        }
    }
}

/// A double-ended iterator over the remaining operations in execution order.
///
/// Steps borrow their payloads from the plan. Cloning the iterator copies only its cursor.
#[derive(Clone)]
pub struct PlanSteps<'a> {
    plan: &'a RenderPlan,
    remaining: std::slice::Iter<'a, ScheduledStep>,
}

impl<'a> PlanSteps<'a> {
    /// Looks up a step relative to the remaining range without advancing the iterator.
    pub fn get(&self, index: usize) -> Option<PlanStep<'a>> {
        self.remaining
            .as_slice()
            .get(index)
            .map(|step| step.resolve(self.plan))
    }

    /// Returns whether all steps have been consumed.
    pub fn is_empty(&self) -> bool {
        self.remaining.as_slice().is_empty()
    }
}

impl<'a> Iterator for PlanSteps<'a> {
    type Item = PlanStep<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        self.remaining.next().map(|step| step.resolve(self.plan))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.remaining.size_hint()
    }
}

impl DoubleEndedIterator for PlanSteps<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.remaining
            .next_back()
            .map(|step| step.resolve(self.plan))
    }
}

impl ExactSizeIterator for PlanSteps<'_> {}
impl std::iter::FusedIterator for PlanSteps<'_> {}

impl RenderPlan {
    /// Returns the canonical ordered execution steps, including tensor conversions.
    pub fn steps(&self) -> PlanSteps<'_> {
        PlanSteps {
            plan: self,
            remaining: self.steps.iter(),
        }
    }

    pub(super) fn retain_steps(&mut self, keep: &HashSet<StepId>) {
        self.steps.retain(|step| keep.contains(&step.id));
        self.compact_operations();
    }

    pub(super) fn remove_fused_passes(&mut self, index: usize, end: usize) {
        self.passes.drain(index + 1..end);
        self.pass_ids.drain(index + 1..end);
        // Later fusion candidates inspect schedule adjacency in the same loop.
        self.steps.retain_mut(|step| {
            let OperationSlot::Pass(slot) = &mut step.operation else {
                return true;
            };
            if *slot >= end {
                *slot -= end - index - 1;
                true
            } else {
                *slot <= index
            }
        });
    }

    pub(super) fn gpu_subplan(&self, start: usize, end: usize) -> Self {
        let mut plan = self.clone();
        plan.steps = self.steps[start..end].to_vec();
        plan.compact_operations();
        plan
    }

    pub(super) fn gpu_subplan_without_conversions(&self, start: usize, end: usize) -> Self {
        let mut plan = self.gpu_subplan(start, end);
        plan.steps
            .retain(|step| matches!(step.operation, OperationSlot::Pass(_)));
        plan.tensor_conversions.clear();
        plan
    }

    // After filtering steps, compact owners in their original order. Conversion
    // declaration slots can occur in any order in the execution schedule.
    fn compact_operations(&mut self) {
        let mut passes = vec![false; self.passes.len()];
        let mut conversions = vec![false; self.tensor_conversions.len()];
        for step in &self.steps {
            match step.operation {
                OperationSlot::Pass(slot) => passes[slot] = true,
                OperationSlot::Conversion(slot) => conversions[slot] = true,
            }
        }
        let mut pass_mask = passes.iter();
        self.passes.retain(|_| *pass_mask.next().unwrap());
        let mut id_mask = passes.iter();
        self.pass_ids.retain(|_| *id_mask.next().unwrap());
        let mut conversion_mask = conversions.iter();
        self.tensor_conversions
            .retain(|_| *conversion_mask.next().unwrap());

        let mut next = 0;
        let new_slots = conversions
            .into_iter()
            .map(|kept| {
                let slot = next;
                next += usize::from(kept);
                slot
            })
            .collect::<Vec<_>>();
        let mut pass_slot = 0;
        for step in &mut self.steps {
            match &mut step.operation {
                OperationSlot::Pass(slot) => {
                    *slot = pass_slot;
                    pass_slot += 1;
                }
                OperationSlot::Conversion(slot) => *slot = new_slots[*slot],
            }
        }
        self.retain_parameter_slots_for_passes();
    }

    pub(super) fn retain_parameter_slots_for_passes(&mut self) {
        self.parameter_slots
            .retain(|slot| self.pass_ids.contains(&slot.pass));
    }
}
