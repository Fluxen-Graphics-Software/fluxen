use std::collections::{HashMap, HashSet};

use crate::filtergraph::{FilterOperation, GraphInput, Syntax};
use crate::graph_document::{GraphDocument, ImagePortRole, NodeId};
use crate::keyframes::{
    AnimationSet, EXPOSURE_STOPS_PARAM_ID, Interpolation, KeyframeEdit, KeyframeError, TimeDomain,
    TrackTime,
};

const HISTORY_LIMIT: usize = 64;
const MAX_CANVAS_COORDINATE: f32 = 1_000_000.0;

/// Canvas position stored with undoable graph layout.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanvasPosition {
    pub x: f32,
    pub y: f32,
}

/// Immutable connection details for one image input displayed by a graph editor.
#[derive(Clone, Debug, PartialEq)]
pub struct CanvasInput {
    pub role: ImagePortRole,
    pub source: Option<EditorSource>,
}

/// Immutable node projection consumed by CLI canvas renderers.
#[derive(Clone, Debug, PartialEq)]
pub struct CanvasNode {
    pub id: NodeId,
    pub output_label: String,
    pub outputs: Vec<CanvasOutput>,
    pub operation_name: String,
    pub operation: FilterOperation,
    pub inputs: Vec<CanvasInput>,
    pub position: CanvasPosition,
}

/// Kind of output exposed by a CLI graph node.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EditorOutputKind {
    Image,
    Labels,
    Contours,
}

/// Stable identity of one node output port.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EditorOutputId {
    node: NodeId,
    kind: EditorOutputKind,
}

impl EditorOutputId {
    /// Creates a stable node output identity for editor interactions.
    pub fn new(node: NodeId, kind: EditorOutputKind) -> Self {
        Self { node, kind }
    }

    /// Returns the owning node identity.
    pub fn node(&self) -> &NodeId {
        &self.node
    }

    /// Returns the semantic data kind of this output.
    pub fn kind(&self) -> EditorOutputKind {
        self.kind
    }
}

/// Immutable output-port projection consumed by the TUI canvas and inspector.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CanvasOutput {
    pub id: EditorOutputId,
    pub kind: EditorOutputKind,
    pub label: String,
    pub mapped: bool,
}

/// The source that feeds a draft node's single image input.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EditorSource {
    ExternalInput(String),
    NodeOutput(NodeId),
    #[allow(
        dead_code,
        reason = "Typed data ports are retained in the editor model for precise connection rejection and future graph wiring."
    )]
    DataOutput(EditorOutputId),
}

/// The single image input owned by a graph node.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImageInput {
    node: NodeId,
    role: ImagePortRole,
}

impl ImageInput {
    /// Selects the image input belonging to `node`.
    pub fn new(node: NodeId) -> Self {
        Self {
            node,
            role: ImagePortRole::PrimaryInput,
        }
    }

    /// Selects the optional secondary image input belonging to a multi-input node.
    #[cfg(test)]
    pub fn secondary(node: NodeId) -> Self {
        Self {
            node,
            role: ImagePortRole::SecondaryInput,
        }
    }

    /// Selects the optional alpha matte input belonging to a blend node.
    #[cfg(test)]
    pub fn matte(node: NodeId) -> Self {
        Self {
            node,
            role: ImagePortRole::MatteInput,
        }
    }

    /// Selects the `index`th image input of an arbitrary-input graph node.
    pub fn indexed(node: NodeId, index: usize) -> Self {
        Self {
            node,
            role: ImagePortRole::IndexedInput(index),
        }
    }

    /// Returns the semantic role of this image input port.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "The typed image-input contract is asserted by editor model tests."
        )
    )]
    pub fn role(&self) -> ImagePortRole {
        self.role
    }
}

/// A typed edit failure that leaves editor state unchanged.
#[derive(Clone, Debug, PartialEq)]
pub enum EditorError {
    UnknownNode { node: NodeId },
    UnknownInput { label: String },
    InvalidNodeId { label: String },
    DuplicateOutputLabel { label: String },
    InvalidInputSlot { node: NodeId, slot: usize },
    InputAlreadyConnected { node: NodeId },
    DisconnectedInput { node: NodeId },
    ConnectedConsumers { node: NodeId },
    MappedOutput { node: NodeId },
    InvalidAnimation(String),
    Cycle,
    InvalidGraph(String),
}

#[derive(Clone, Debug, PartialEq)]
struct DraftNode {
    id: NodeId,
    output_label: String,
    operation: FilterOperation,
    inputs: Vec<Option<EditorSource>>,
}

#[derive(Clone, Debug, PartialEq)]
struct Snapshot {
    source_bindings: Vec<GraphInput>,
    nodes: Vec<DraftNode>,
    mapped_outputs: Vec<String>,
    positions: HashMap<NodeId, CanvasPosition>,
    animation: AnimationSet,
}

/// Mutable headless draft state used by later editor interfaces.
#[derive(Clone, Debug, PartialEq)]
pub struct EditorState {
    source_bindings: Vec<GraphInput>,
    nodes: Vec<DraftNode>,
    mapped_outputs: Vec<String>,
    positions: HashMap<NodeId, CanvasPosition>,
    animation: AnimationSet,
    selected: Option<NodeId>,
    undo: Vec<Snapshot>,
    redo: Vec<Snapshot>,
}

impl EditorState {
    /// Creates a blank editable graph with the supplied invocation-local image sources.
    pub fn new(source_bindings: Vec<GraphInput>) -> Self {
        Self {
            source_bindings,
            nodes: Vec::new(),
            mapped_outputs: Vec::new(),
            positions: HashMap::new(),
            animation: AnimationSet::default(),
            selected: None,
            undo: Vec::new(),
            redo: Vec::new(),
        }
    }

    /// Builds an editable draft from a validated invocation document.
    pub fn from_document(document: GraphDocument) -> Self {
        let node_ids = document.node_ids().to_vec();
        let graph = document.into_filter_graph();
        let source_labels = graph
            .inputs
            .iter()
            .map(|input| input.label.as_str())
            .collect::<HashSet<_>>();
        let id_by_label = graph
            .nodes
            .iter()
            .zip(&node_ids)
            .map(|(node, id)| (node.output.clone(), id.clone()))
            .collect::<HashMap<_, _>>();
        let nodes = graph
            .nodes
            .into_iter()
            .zip(node_ids)
            .map(|(node, id)| DraftNode {
                id,
                output_label: node.output,
                inputs: node
                    .inputs
                    .into_iter()
                    .map(|label| {
                        Some(if source_labels.contains(label.as_str()) {
                            EditorSource::ExternalInput(label)
                        } else {
                            EditorSource::NodeOutput(
                                id_by_label
                                    .get(&label)
                                    .cloned()
                                    .unwrap_or_else(|| NodeId::from(label)),
                            )
                        })
                    })
                    .collect::<Vec<_>>(),
                operation: node.operation,
            })
            .map(|mut node| {
                if !matches!(
                    &node.operation,
                    FilterOperation::Panorama(_) | FilterOperation::Multifocus(_)
                ) {
                    node.inputs
                        .resize_with(operation_input_count(&node.operation), || None);
                }
                node
            })
            .collect();
        Self {
            source_bindings: graph.inputs,
            nodes,
            mapped_outputs: graph
                .outputs
                .into_iter()
                .map(|output| output.label)
                .collect(),
            positions: HashMap::new(),
            animation: AnimationSet::default(),
            selected: None,
            undo: Vec::new(),
            redo: Vec::new(),
        }
    }

    /// Returns the animation tracks currently attached to stable graph-node identities.
    pub fn animation_set(&self) -> &AnimationSet {
        &self.animation
    }

    /// Loads validated host animation state without creating an undoable user edit.
    pub fn load_animation_set(&mut self, animation: AnimationSet) -> Result<(), EditorError> {
        let document = self.export()?;
        animation
            .validate_targets(&document.clone().into_filter_graph(), document.node_ids())
            .map_err(animation_error)?;
        self.animation = animation;
        self.undo.clear();
        self.redo.clear();
        Ok(())
    }

    /// Adds or replaces one Exposure key as a graph-history transaction.
    pub fn upsert_exposure_key(
        &mut self,
        node: &NodeId,
        time_domain: TimeDomain,
        time: TrackTime,
        value: f32,
        interpolation: Interpolation,
    ) -> Result<(), EditorError> {
        self.upsert_key(
            node,
            EXPOSURE_STOPS_PARAM_ID,
            time_domain,
            time,
            value,
            interpolation,
        )
    }

    /// Adds or replaces one supported scalar parameter key as a graph-history transaction.
    pub fn upsert_key(
        &mut self,
        node: &NodeId,
        param_id: &str,
        time_domain: TimeDomain,
        time: TrackTime,
        value: f32,
        interpolation: Interpolation,
    ) -> Result<(), EditorError> {
        let index = self.node_index(node)?;
        let Some((minimum, maximum, value_name)) =
            crate::keyframes::parameter_contract(&self.nodes[index].operation, param_id)
        else {
            return Err(EditorError::InvalidAnimation(format!(
                "node {:?} does not support animated parameter {param_id:?}",
                node.as_str(),
            )));
        };
        let mut candidate = self.animation.clone();
        if param_id == EXPOSURE_STOPS_PARAM_ID {
            candidate
                .upsert_exposure_key(node.as_str(), time_domain, time, value, interpolation)
                .map_err(animation_error)?;
        } else {
            candidate
                .upsert_key(KeyframeEdit {
                    node_id: node.as_str(),
                    param_id,
                    time_domain,
                    time,
                    value,
                    interpolation,
                    minimum,
                    maximum,
                    value_name,
                })
                .map_err(animation_error)?;
        }
        if candidate == self.animation {
            return Ok(());
        }
        self.push_undo_snapshot();
        self.animation = candidate;
        Ok(())
    }

    /// Removes one Exposure key as a graph-history transaction.
    pub fn remove_exposure_key(
        &mut self,
        node: &NodeId,
        time: TrackTime,
    ) -> Result<(), EditorError> {
        self.remove_key(node, EXPOSURE_STOPS_PARAM_ID, time)
    }

    /// Removes one supported scalar parameter key as a graph-history transaction.
    pub fn remove_key(
        &mut self,
        node: &NodeId,
        param_id: &str,
        time: TrackTime,
    ) -> Result<(), EditorError> {
        let mut candidate = self.animation.clone();
        candidate
            .remove_key(node.as_str(), param_id, time)
            .map_err(animation_error)?;
        self.push_undo_snapshot();
        self.animation = candidate;
        Ok(())
    }

    /// Adds a disconnected draft node and returns its stable primary-output identity.
    pub fn add_node(
        &mut self,
        operation: FilterOperation,
        position: CanvasPosition,
    ) -> Result<NodeId, EditorError> {
        validate_canvas_position(position)?;
        let id = self.first_free_node_id();
        self.push_undo_snapshot();
        let input_count = operation_input_count(&operation);
        let output_label = self.first_free_output_label(&operation);
        let default_map = if matches!(operation, FilterOperation::ObjectMarker(_)) {
            format!("{output_label}.labels")
        } else {
            output_label.clone()
        };
        self.nodes.push(DraftNode {
            id: id.clone(),
            output_label: output_label.clone(),
            inputs: vec![None; input_count],
            operation,
        });
        self.positions.insert(id.clone(), position);
        if self.mapped_outputs.is_empty() {
            self.mapped_outputs.push(default_map);
        }
        Ok(id)
    }

    /// Adds a unique invocation-local image source to the editable graph.
    pub fn add_input(
        &mut self,
        label: impl Into<String>,
        path: impl Into<String>,
    ) -> Result<(), EditorError> {
        let label = label.into();
        let path = path.into();
        if !valid_editor_label(&label) {
            return Err(EditorError::InvalidNodeId { label });
        }
        if path.is_empty() {
            return Err(EditorError::InvalidGraph(
                "source path must not be empty".into(),
            ));
        }
        if self
            .source_bindings
            .iter()
            .any(|input| input.label == label)
            || self.nodes.iter().any(|node| {
                node_output_namespace_labels(&node.operation, &node.output_label)
                    .iter()
                    .any(|output| output == &label)
            })
        {
            return Err(EditorError::DuplicateOutputLabel { label });
        }
        self.push_undo_snapshot();
        self.source_bindings.push(GraphInput { label, path });
        Ok(())
    }

    /// Appends one undoable input socket to a variable-input Panorama or Multifocus node.
    pub fn add_input_port(&mut self, node: &NodeId) -> Result<usize, EditorError> {
        let index = self.node_index(node)?;
        if !matches!(
            &self.nodes[index].operation,
            FilterOperation::Panorama(_) | FilterOperation::Multifocus(_)
        ) {
            return Err(EditorError::InvalidGraph(
                "only Panorama and Multifocus nodes accept additional image input ports".into(),
            ));
        }
        self.push_undo_snapshot();
        let slot = self.nodes[index].inputs.len();
        self.nodes[index].inputs.push(None);
        Ok(slot)
    }

    /// Connects an unconnected image input to a known source.
    pub fn connect(&mut self, source: EditorSource, target: ImageInput) -> Result<(), EditorError> {
        let index = self.node_index(&target.node)?;
        let slot = input_slot(target.role);
        let Some(input) = self.nodes[index].inputs.get(slot) else {
            return Err(EditorError::InvalidInputSlot {
                node: target.node,
                slot,
            });
        };
        if input.is_some() {
            return Err(EditorError::InputAlreadyConnected { node: target.node });
        }
        self.validate_source(&source)?;
        if self.would_create_cycle(&source, &target.node) {
            return Err(EditorError::Cycle);
        }
        self.push_undo_snapshot();
        self.nodes[index].inputs[slot] = Some(source);
        Ok(())
    }

    /// Replaces an image input's current source after validating the candidate topology.
    pub fn reconnect(
        &mut self,
        source: EditorSource,
        target: ImageInput,
    ) -> Result<(), EditorError> {
        let index = self.node_index(&target.node)?;
        let slot = input_slot(target.role);
        if slot >= self.nodes[index].inputs.len() {
            return Err(EditorError::InvalidInputSlot {
                node: target.node,
                slot,
            });
        }
        self.validate_source(&source)?;
        if self.would_create_cycle(&source, &target.node) {
            return Err(EditorError::Cycle);
        }
        if self.nodes[index].inputs[slot].as_ref() == Some(&source) {
            return Ok(());
        }
        self.push_undo_snapshot();
        self.nodes[index].inputs[slot] = Some(source);
        Ok(())
    }

    /// Disconnects a node input while keeping the incomplete draft editable.
    pub fn disconnect(&mut self, target: ImageInput) -> Result<(), EditorError> {
        let index = self.node_index(&target.node)?;
        let slot = input_slot(target.role);
        if slot >= self.nodes[index].inputs.len() {
            return Err(EditorError::InvalidInputSlot {
                node: target.node,
                slot,
            });
        }
        if self.nodes[index].inputs[slot].is_none() {
            return Ok(());
        }
        self.push_undo_snapshot();
        self.nodes[index].inputs[slot] = None;
        Ok(())
    }

    /// Changes a node's editable output label while preserving its stable identity.
    pub fn rename_node(&mut self, node: &NodeId, label: &str) -> Result<(), EditorError> {
        let index = self.node_index(node)?;
        if !valid_label(label) {
            return Err(EditorError::InvalidNodeId {
                label: label.to_owned(),
            });
        }
        let renamed = label.to_owned();
        if self.nodes[index].output_label == renamed {
            return Ok(());
        }
        let mut occupied = self
            .source_bindings
            .iter()
            .map(|input| input.label.clone())
            .collect::<HashSet<_>>();
        for (candidate_index, candidate) in self.nodes.iter().enumerate() {
            if candidate_index != index {
                occupied.extend(node_output_namespace_labels(
                    &candidate.operation,
                    &candidate.output_label,
                ));
            }
        }
        if let Some(collision) =
            node_output_namespace_labels(&self.nodes[index].operation, &renamed)
                .into_iter()
                .find(|label| occupied.contains(label))
        {
            return Err(EditorError::DuplicateOutputLabel { label: collision });
        }

        self.push_undo_snapshot();
        let previous_label =
            std::mem::replace(&mut self.nodes[index].output_label, renamed.clone());
        for output in &mut self.mapped_outputs {
            if output == &previous_label {
                *output = renamed.clone();
            } else if let Some(suffix) = output.strip_prefix(&format!("{previous_label}.")) {
                *output = format!("{renamed}.{suffix}");
            }
        }
        Ok(())
    }

    /// Deletes an unconnected, unmapped node without cascading topology changes.
    pub fn delete_node(&mut self, node: &NodeId) -> Result<(), EditorError> {
        let index = self.node_index(node)?;
        if self.nodes.iter().any(|candidate| {
            candidate
                .inputs
                .iter()
                .any(|input| input == &Some(EditorSource::NodeOutput(node.clone())))
        }) {
            return Err(EditorError::ConnectedConsumers { node: node.clone() });
        }
        let output_prefix = format!("{}.", self.nodes[index].output_label);
        if self.mapped_outputs.iter().any(|output| {
            output == &self.nodes[index].output_label || output.starts_with(&output_prefix)
        }) {
            return Err(EditorError::MappedOutput { node: node.clone() });
        }
        self.push_undo_snapshot();
        self.nodes.remove(index);
        self.positions.remove(node);
        self.animation.remove_node_tracks(node.as_str());
        if self.selected.as_ref() == Some(node) {
            self.selected = None;
        }
        Ok(())
    }

    /// Replaces a node's typed operation value.
    pub fn set_operation(
        &mut self,
        node: &NodeId,
        operation: FilterOperation,
    ) -> Result<(), EditorError> {
        let index = self.node_index(node)?;
        if self.nodes[index].operation == operation {
            return Ok(());
        }
        if self.animation.has_tracks_for_node(node.as_str())
            && !self
                .animation
                .tracks_compatible_with_operation(node.as_str(), &operation)
        {
            return Err(EditorError::InvalidAnimation(format!(
                "remove incompatible animation tracks before changing node {:?} to another operation",
                node.as_str()
            )));
        }
        if matches!(&operation, FilterOperation::ObjectMarker(settings) if !settings.contours)
            && self
                .mapped_outputs
                .iter()
                .any(|label| label == &format!("{}.contours", self.nodes[index].output_label))
        {
            return Err(EditorError::InvalidGraph(
                "unmap Object Marker contours before disabling contour output".into(),
            ));
        }
        self.push_undo_snapshot();
        let input_count = if matches!(
            (&self.nodes[index].operation, &operation),
            (FilterOperation::Panorama(_), FilterOperation::Panorama(_))
                | (
                    FilterOperation::Multifocus(_),
                    FilterOperation::Multifocus(_)
                )
        ) {
            self.nodes[index].inputs.len()
        } else {
            operation_input_count(&operation)
        };
        self.nodes[index].operation = operation;
        self.nodes[index].inputs.resize_with(input_count, || None);
        Ok(())
    }

    pub(crate) fn replace_operation_during_edit(
        &mut self,
        node: &NodeId,
        operation: FilterOperation,
    ) -> Result<(), EditorError> {
        let index = self.node_index(node)?;
        if self.nodes[index].operation == operation {
            return Ok(());
        }
        if self.animation.has_tracks_for_node(node.as_str())
            && !self
                .animation
                .tracks_compatible_with_operation(node.as_str(), &operation)
        {
            return Err(EditorError::InvalidAnimation(format!(
                "remove incompatible animation tracks before changing node {:?} to another operation",
                node.as_str()
            )));
        }
        let input_count = operation_input_count(&operation);
        self.nodes[index].operation = operation;
        self.nodes[index].inputs.resize_with(input_count, || None);
        Ok(())
    }

    pub(crate) fn record_edit_snapshot(&mut self, before: &EditorState) {
        if self.snapshot() == before.snapshot() {
            return;
        }
        self.undo.push(before.snapshot());
        if self.undo.len() > HISTORY_LIMIT {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    /// Moves a node, storing one undo snapshot for the committed position.
    pub fn move_node(
        &mut self,
        node: &NodeId,
        position: CanvasPosition,
    ) -> Result<(), EditorError> {
        validate_canvas_position(position)?;
        self.node_index(node)?;
        if self.position(node) == Some(position) {
            return Ok(());
        }
        self.push_undo_snapshot();
        self.positions.insert(node.clone(), position);
        Ok(())
    }

    /// Selects a node as transient view state without adding undo history.
    pub fn select(&mut self, node: Option<NodeId>) -> Result<(), EditorError> {
        if let Some(node) = &node {
            self.node_index(node)?;
        }
        self.selected = node;
        Ok(())
    }

    /// Returns the currently selected node.
    pub fn selected(&self) -> Option<&NodeId> {
        self.selected.as_ref()
    }

    /// Returns the canvas position assigned to a node.
    pub fn position(&self, node: &NodeId) -> Option<CanvasPosition> {
        self.positions.get(node).copied()
    }

    /// Returns invocation-local image sources in declaration order.
    pub fn sources(&self) -> &[GraphInput] {
        &self.source_bindings
    }

    /// Returns graph nodes as an immutable, stable-order canvas projection.
    pub fn canvas_nodes(&self) -> Vec<CanvasNode> {
        self.nodes
            .iter()
            .enumerate()
            .map(|(index, node)| CanvasNode {
                id: node.id.clone(),
                output_label: node.output_label.clone(),
                outputs: self.output_ports(node),
                operation_name: match &node.operation {
                    FilterOperation::GaussianBlur(_) => "Blur",
                    FilterOperation::Exposure(_) => "Exposure",
                    FilterOperation::Gamma(_) => "Gamma",
                    FilterOperation::Saturation(_) => "Saturation",
                    FilterOperation::Levels(_) => "Levels",
                    FilterOperation::WhiteBalance(_) => "White Balance",
                    FilterOperation::Vibrance(_) => "Vibrance",
                    FilterOperation::Sharpen(_) => "Sharpen",
                    FilterOperation::Warp(_) => "Warp",
                    FilterOperation::Glow(_) => "Glow",
                    FilterOperation::Bloom(_) => "Bloom",
                    FilterOperation::Sobel => "Sobel",
                    FilterOperation::Shuffle(_) => "Shuffle",
                    FilterOperation::Blend(_) => "Blend",
                    FilterOperation::LensFlare(_) => "Lens Flare",
                    FilterOperation::Panorama(_) => "Panorama",
                    FilterOperation::Multifocus(_) => "Multifocus",
                    FilterOperation::ObjectMarker(_) => "Object Marker",
                }
                .to_owned(),
                operation: node.operation.clone(),
                inputs: node
                    .inputs
                    .iter()
                    .enumerate()
                    .map(|(slot, source)| CanvasInput {
                        role: input_role(&node.operation, slot),
                        source: source.clone(),
                    })
                    .collect(),
                position: self
                    .positions
                    .get(&node.id)
                    .copied()
                    .unwrap_or_else(|| default_canvas_position(index)),
            })
            .collect()
    }

    /// Returns mapped graph outputs as labels in document order.
    pub fn mapped_output_labels(&self) -> &[String] {
        &self.mapped_outputs
    }

    /// Adds or removes a node's primary output from the invocation's output map.
    pub fn set_mapped_output(&mut self, node: &NodeId, mapped: bool) -> Result<(), EditorError> {
        let index = self.node_index(node)?;
        let kind = if matches!(
            self.nodes[index].operation,
            FilterOperation::ObjectMarker(_)
        ) {
            EditorOutputKind::Labels
        } else {
            EditorOutputKind::Image
        };
        self.set_mapped_output_port(&EditorOutputId::new(node.clone(), kind), mapped)
    }

    /// Adds or removes a typed node output from the invocation's output map.
    pub fn set_mapped_output_port(
        &mut self,
        output: &EditorOutputId,
        mapped: bool,
    ) -> Result<(), EditorError> {
        let index = self.node_index(&output.node)?;
        let label = self.output_label(index, output.kind)?;
        let present = self.mapped_outputs.iter().any(|output| output == &label);
        if present == mapped {
            return Ok(());
        }
        self.push_undo_snapshot();
        if mapped {
            self.mapped_outputs.push(label);
        } else {
            self.mapped_outputs.retain(|output| output != &label);
        }
        Ok(())
    }

    fn output_ports(&self, node: &DraftNode) -> Vec<CanvasOutput> {
        let kinds = match node.operation {
            FilterOperation::ObjectMarker(settings) => {
                let mut kinds = vec![EditorOutputKind::Labels];
                if settings.contours {
                    kinds.push(EditorOutputKind::Contours);
                }
                kinds
            }
            _ => vec![EditorOutputKind::Image],
        };
        kinds
            .into_iter()
            .map(|kind| {
                let label = self.output_label_for(node, kind);
                CanvasOutput {
                    id: EditorOutputId::new(node.id.clone(), kind),
                    mapped: self.mapped_outputs.iter().any(|output| output == &label),
                    label,
                    kind,
                }
            })
            .collect()
    }

    fn output_label(&self, index: usize, kind: EditorOutputKind) -> Result<String, EditorError> {
        let node = &self.nodes[index];
        match (&node.operation, kind) {
            (FilterOperation::ObjectMarker(_), EditorOutputKind::Labels) => {
                Ok(format!("{}.labels", node.output_label))
            }
            (FilterOperation::ObjectMarker(settings), EditorOutputKind::Contours)
                if settings.contours =>
            {
                Ok(format!("{}.contours", node.output_label))
            }
            (FilterOperation::ObjectMarker(_), EditorOutputKind::Contours) => {
                Err(EditorError::InvalidGraph(format!(
                    "Object Marker contours are disabled for node {:?}; enable contours first",
                    node.id.as_str()
                )))
            }
            (FilterOperation::ObjectMarker(_), EditorOutputKind::Image) => Err(
                EditorError::InvalidGraph("Object Marker does not produce an image output".into()),
            ),
            (_, EditorOutputKind::Image) => Ok(node.output_label.clone()),
            (_, EditorOutputKind::Labels | EditorOutputKind::Contours) => Err(
                EditorError::InvalidGraph("this node does not produce typed data outputs".into()),
            ),
        }
    }

    fn output_label_for(&self, node: &DraftNode, kind: EditorOutputKind) -> String {
        match kind {
            EditorOutputKind::Image => node.output_label.clone(),
            EditorOutputKind::Labels => format!("{}.labels", node.output_label),
            EditorOutputKind::Contours => format!("{}.contours", node.output_label),
        }
    }

    pub(super) fn restore_canvas_positions(
        &mut self,
        positions: &std::collections::BTreeMap<NodeId, CanvasPosition>,
    ) -> Vec<NodeId> {
        let ids = self
            .nodes
            .iter()
            .map(|node| node.id.clone())
            .collect::<HashSet<_>>();
        let stale = positions
            .keys()
            .filter(|id| !ids.contains(*id))
            .cloned()
            .collect::<Vec<_>>();
        self.positions.clear();
        for (index, node) in self.nodes.iter().enumerate() {
            let position = positions
                .get(&node.id)
                .copied()
                .unwrap_or_else(|| default_canvas_position(index));
            self.positions.insert(node.id.clone(), position);
        }
        stale
    }

    /// Exports a complete draft through the existing parser and graph document model.
    pub fn export(&self) -> Result<GraphDocument, EditorError> {
        let mut expression = String::new();
        for (index, node) in self.nodes.iter().enumerate() {
            if node.inputs.is_empty() || node.inputs[0].is_none() {
                return Err(EditorError::DisconnectedInput {
                    node: node.id.clone(),
                });
            }
            if index != 0 {
                expression.push(';');
            }
            for (slot, input) in node.inputs.iter().enumerate() {
                if let Some(input) = input {
                    expression.push('[');
                    expression.push_str(self.source_label(input));
                    expression.push(']');
                } else if (slot == 1 && matches!(&node.operation, FilterOperation::Shuffle(_)))
                    || (slot == 2 && matches!(&node.operation, FilterOperation::Blend(_)))
                {
                    // Optional trailing sockets are omitted from filter syntax.
                } else {
                    return Err(EditorError::DisconnectedInput {
                        node: node.id.clone(),
                    });
                }
            }
            let has_matte = node.inputs.get(2).is_some_and(Option::is_some);
            node.operation.append_canonical(&mut expression, has_matte);
            expression.push('[');
            expression.push_str(&node.output_label);
            expression.push(']');
        }
        if self.nodes.is_empty() {
            return Err(EditorError::InvalidGraph(
                "editor graph must contain at least one filter".into(),
            ));
        }
        let inputs = self
            .source_bindings
            .iter()
            .map(|input| format!("{}={}", input.label, input.path))
            .collect::<Vec<_>>();
        let maps = self
            .mapped_outputs
            .iter()
            .map(|output| format!("[{output}]"))
            .collect::<Vec<_>>();
        let graph = crate::filtergraph::parse(&inputs, &expression, Syntax::Ffmpeg, &maps, false)
            .map_err(|error| EditorError::InvalidGraph(error.to_string()))?;
        let node_ids = self.nodes.iter().map(|node| node.id.clone()).collect();
        let document = GraphDocument::with_node_ids(graph, node_ids)
            .map_err(|error| EditorError::InvalidGraph(error.to_string()))?;
        self.animation
            .validate_targets(&document.clone().into_filter_graph(), document.node_ids())
            .map_err(animation_error)?;
        Ok(document)
    }

    /// Reverts the latest graph or layout edit while keeping transient selection.
    pub fn undo(&mut self) -> bool {
        let Some(snapshot) = self.undo.pop() else {
            return false;
        };
        self.redo.push(self.snapshot());
        self.restore(snapshot);
        true
    }

    /// Reapplies the latest undone graph or layout edit.
    pub fn redo(&mut self) -> bool {
        let Some(snapshot) = self.redo.pop() else {
            return false;
        };
        self.undo.push(self.snapshot());
        self.restore(snapshot);
        true
    }

    fn node_index(&self, node: &NodeId) -> Result<usize, EditorError> {
        self.nodes
            .iter()
            .position(|candidate| &candidate.id == node)
            .ok_or_else(|| EditorError::UnknownNode { node: node.clone() })
    }

    fn validate_source(&self, source: &EditorSource) -> Result<(), EditorError> {
        match source {
            EditorSource::ExternalInput(label) => {
                if self
                    .source_bindings
                    .iter()
                    .any(|input| input.label == *label)
                {
                    Ok(())
                } else {
                    Err(EditorError::UnknownInput {
                        label: label.clone(),
                    })
                }
            }
            EditorSource::NodeOutput(node) => {
                let index = self.node_index(node)?;
                if matches!(
                    self.nodes[index].operation,
                    FilterOperation::ObjectMarker(_)
                ) {
                    Err(EditorError::InvalidGraph(
                        "Object Marker data outputs cannot connect to image inputs".into(),
                    ))
                } else {
                    Ok(())
                }
            }
            EditorSource::DataOutput(output) => {
                self.node_index(&output.node)?;
                Err(EditorError::InvalidGraph(format!(
                    "{:?} output {:?} is data, not an image input",
                    output.kind,
                    self.output_label(self.node_index(&output.node)?, output.kind)?
                )))
            }
        }
    }

    fn would_create_cycle(&self, source: &EditorSource, target: &NodeId) -> bool {
        let EditorSource::NodeOutput(source) = source else {
            return false;
        };
        let mut pending = vec![source.clone()];
        let mut visited = HashSet::new();
        while let Some(node_id) = pending.pop() {
            if &node_id == target {
                return true;
            }
            if !visited.insert(node_id.clone()) {
                continue;
            }
            if let Some(node) = self.nodes.iter().find(|node| node.id == node_id) {
                pending.extend(node.inputs.iter().filter_map(|input| match input {
                    Some(EditorSource::NodeOutput(upstream)) => Some(upstream.clone()),
                    _ => None,
                }));
            }
        }
        false
    }

    fn first_free_node_id(&self) -> NodeId {
        let occupied = self
            .nodes
            .iter()
            .map(|node| node.id.as_str())
            .collect::<HashSet<_>>();
        let mut index = 1usize;
        loop {
            let id = format!("node-{index:06}");
            if !occupied.iter().any(|existing| *existing == id) {
                return NodeId::from(id);
            }
            index += 1;
        }
    }

    fn first_free_output_label(&self, operation: &FilterOperation) -> String {
        let occupied =
            self.source_bindings
                .iter()
                .map(|input| input.label.clone())
                .chain(self.nodes.iter().flat_map(|node| {
                    node_output_namespace_labels(&node.operation, &node.output_label)
                }))
                .collect::<HashSet<_>>();
        let mut index = 1usize;
        loop {
            let label = if matches!(operation, FilterOperation::ObjectMarker(_)) {
                format!("node-{index:04}")
            } else {
                format!("node-{index:04}.image")
            };
            if node_output_namespace_labels(operation, &label)
                .iter()
                .all(|candidate| !occupied.contains(candidate))
            {
                return label;
            }
            index += 1;
        }
    }

    fn source_label<'a>(&'a self, source: &'a EditorSource) -> &'a str {
        match source {
            EditorSource::ExternalInput(label) => label,
            EditorSource::NodeOutput(id) => self
                .nodes
                .iter()
                .find(|node| &node.id == id)
                .map_or("", |node| node.output_label.as_str()),
            EditorSource::DataOutput(id) => self
                .nodes
                .iter()
                .find(|node| node.id == id.node)
                .map_or("", |node| node.output_label.as_str()),
        }
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            source_bindings: self.source_bindings.clone(),
            nodes: self.nodes.clone(),
            mapped_outputs: self.mapped_outputs.clone(),
            positions: self.positions.clone(),
            animation: self.animation.clone(),
        }
    }

    fn push_undo_snapshot(&mut self) {
        self.undo.push(self.snapshot());
        if self.undo.len() > HISTORY_LIMIT {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    fn restore(&mut self, snapshot: Snapshot) {
        self.source_bindings = snapshot.source_bindings;
        self.nodes = snapshot.nodes;
        self.mapped_outputs = snapshot.mapped_outputs;
        self.positions = snapshot.positions;
        self.animation = snapshot.animation;
        if self
            .selected
            .as_ref()
            .is_some_and(|selected| !self.nodes.iter().any(|node| &node.id == selected))
        {
            self.selected = None;
        }
    }
}

fn animation_error(error: KeyframeError) -> EditorError {
    EditorError::InvalidAnimation(error.to_string())
}

fn operation_input_count(operation: &FilterOperation) -> usize {
    match operation {
        FilterOperation::Shuffle(_) => 2,
        FilterOperation::Blend(_) => 3,
        FilterOperation::Panorama(_) => 1,
        FilterOperation::Multifocus(_) => 2,
        FilterOperation::ObjectMarker(_) => 1,
        FilterOperation::GaussianBlur(_)
        | FilterOperation::Exposure(_)
        | FilterOperation::Gamma(_)
        | FilterOperation::Saturation(_)
        | FilterOperation::Levels(_)
        | FilterOperation::WhiteBalance(_)
        | FilterOperation::Vibrance(_)
        | FilterOperation::Sharpen(_)
        | FilterOperation::Warp(_)
        | FilterOperation::Glow(_)
        | FilterOperation::Bloom(_)
        | FilterOperation::LensFlare(_)
        | FilterOperation::Sobel => 1,
    }
}

fn input_role(operation: &FilterOperation, slot: usize) -> ImagePortRole {
    if matches!(
        operation,
        FilterOperation::Panorama(_) | FilterOperation::Multifocus(_)
    ) {
        return ImagePortRole::IndexedInput(slot);
    }
    match slot {
        0 => ImagePortRole::PrimaryInput,
        1 => ImagePortRole::SecondaryInput,
        2 => ImagePortRole::MatteInput,
        _ => unreachable!("fixed-arity CLI nodes have at most three image inputs"),
    }
}

fn validate_canvas_position(position: CanvasPosition) -> Result<(), EditorError> {
    let within_bounds =
        |coordinate: f32| coordinate.is_finite() && coordinate.abs() <= MAX_CANVAS_COORDINATE;
    if within_bounds(position.x) && within_bounds(position.y) {
        Ok(())
    } else {
        Err(EditorError::InvalidGraph(format!(
            "canvas coordinates must be finite and within ±{MAX_CANVAS_COORDINATE}"
        )))
    }
}

fn valid_editor_label(label: &str) -> bool {
    !label.is_empty()
        && label
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
}

fn node_output_namespace_labels(operation: &FilterOperation, output_label: &str) -> Vec<String> {
    let mut labels = vec![output_label.to_owned()];
    if let FilterOperation::ObjectMarker(settings) = operation {
        labels.push(format!("{output_label}.labels"));
        if settings.contours {
            labels.push(format!("{output_label}.contours"));
        }
    }
    labels
}

fn default_canvas_position(index: usize) -> CanvasPosition {
    const COLUMNS: usize = 3;
    const COLUMN_SPACING: f32 = 36.0;
    const ROW_SPACING: f32 = 12.0;
    CanvasPosition {
        x: 4.0 + (index % COLUMNS) as f32 * COLUMN_SPACING,
        y: 3.0 + (index / COLUMNS) as f32 * ROW_SPACING,
    }
}

fn input_slot(role: ImagePortRole) -> usize {
    role.input_index()
        .expect("output ports are not editable inputs")
}

fn valid_label(label: &str) -> bool {
    !label.is_empty()
        && label
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
}

#[cfg(test)]
mod tests {
    use motionforge::algorithms::{ChannelShuffle, RgbaChannel, ShuffleSource};

    use crate::filtergraph::{self, FilterOperation, GraphInput, PanoramaSettings, Syntax};
    use crate::graph_document::{GraphDocument, ImagePortRole};
    use crate::keyframes::{AnimationSet, Interpolation, TimeDomain, TrackTime};

    use super::{
        CanvasPosition, EditorError, EditorOutputKind, EditorSource, EditorState, ImageInput,
        NodeId,
    };

    fn document(expression: &str, maps: &[&str]) -> GraphDocument {
        let inputs = ["base=base-missing.png", "overlay=overlay-missing.png"]
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let maps = maps.iter().map(|map| (*map).to_owned()).collect::<Vec<_>>();
        GraphDocument::from_filter_graph(
            filtergraph::parse(&inputs, expression, Syntax::Ffmpeg, &maps, false)
                .expect("editor fixture should be a valid graph"),
        )
    }

    fn one_node_editor() -> (EditorState, NodeId) {
        let mut state = EditorState::from_document(document("[base]sobel[edges]", &["[edges]"]));
        let node = node_id(&state, "edges");
        state
            .move_node(&node, CanvasPosition { x: 10.0, y: 20.0 })
            .expect("fixture node should accept a position");
        (state, node)
    }

    fn exported_text(state: &EditorState) -> String {
        state
            .export()
            .expect("editor graph should export")
            .canonical_text()
    }

    fn node_id(state: &EditorState, output: &str) -> NodeId {
        state
            .nodes
            .iter()
            .find(|node| node.output_label == output)
            .expect("fixture output label should exist")
            .id
            .clone()
    }

    #[test]
    fn object_marker_typed_outputs_map_independently_and_restore_through_history_and_sidecars() {
        let graph = document(
            "[base]object-marker=threshold=128:contours=true[split]",
            &["[split.labels]", "[split.contours]"],
        );
        let mut state = EditorState::from_document(graph);
        let marker = node_id(&state, "split");
        let node = state
            .canvas_nodes()
            .into_iter()
            .find(|node| node.id == marker)
            .expect("Object Marker should appear on the editable canvas");
        assert_eq!(node.outputs.len(), 2, "data outputs are separate ports");
        assert_eq!(node.outputs[0].label, "split.labels");
        assert_eq!(node.outputs[0].kind, EditorOutputKind::Labels);
        assert_eq!(node.outputs[1].label, "split.contours");
        assert_eq!(node.outputs[1].kind, EditorOutputKind::Contours);
        assert!(
            node.outputs
                .iter()
                .all(|output| output.kind != EditorOutputKind::Image)
        );
        assert!(node.outputs.iter().all(|output| output.mapped));
        let labels_id = node.outputs[0].id.clone();
        let contours_id = node.outputs[1].id.clone();
        assert_ne!(labels_id, contours_id);

        state
            .set_mapped_output_port(&labels_id, false)
            .expect("labels mapping should be independently editable");
        assert_eq!(state.mapped_output_labels(), ["split.contours"]);
        assert!(state.undo(), "output-map edit should be undoable");
        assert_eq!(
            state.mapped_output_labels(),
            ["split.labels", "split.contours"]
        );
        assert!(state.redo(), "output-map edit should be redoable");
        assert_eq!(state.mapped_output_labels(), ["split.contours"]);
        state
            .set_mapped_output_port(&labels_id, true)
            .expect("labels output should be mappable again");
        assert_eq!(
            state.mapped_output_labels(),
            ["split.contours", "split.labels"]
        );

        let position = CanvasPosition { x: 71.0, y: 29.0 };
        state
            .move_node(&marker, position)
            .expect("Object Marker should support ordinary canvas positioning");
        let saved = state.export().expect("typed outputs should export to .mfg");
        let serialized = saved.to_mfg();
        let reopened = GraphDocument::from_mfg(
            &serialized,
            &["base=source.png".into(), "overlay=overlay.png".into()],
            &[],
        )
        .expect("typed maps should survive .mfg round-trip with all invocation bindings");
        assert_eq!(
            reopened
                .mapped_outputs()
                .iter()
                .map(|output| output.label.as_str())
                .collect::<Vec<_>>(),
            ["split.contours", "split.labels"]
        );
        assert_eq!(reopened.node_ids(), std::slice::from_ref(&marker));

        let ui_json = crate::ui_state::UiDocument::capture(&state)
            .to_json()
            .expect("Object Marker layout should serialize independently");
        let layout = crate::ui_state::UiDocument::from_json(&ui_json)
            .expect("Object Marker layout sidecar should reload");
        let mut restored = EditorState::from_document(reopened);
        assert!(layout.apply(&mut restored).is_empty());
        assert_eq!(restored.position(&marker), Some(position));
        assert_eq!(
            restored.canvas_nodes()[0]
                .outputs
                .iter()
                .map(|output| (output.kind, output.label.as_str(), output.mapped))
                .collect::<Vec<_>>(),
            [
                (EditorOutputKind::Labels, "split.labels", true),
                (EditorOutputKind::Contours, "split.contours", true),
            ]
        );
    }

    #[test]
    fn object_marker_data_outputs_cannot_map_when_disabled_or_feed_image_inputs() {
        let graph = document(
            "[base]object-marker=threshold=128:contours=false[split]",
            &["[split.labels]"],
        );
        let mut state = EditorState::from_document(graph);
        let marker = node_id(&state, "split");
        let marker_canvas = state.canvas_nodes()[0].clone();
        assert_eq!(marker_canvas.outputs.len(), 1);
        assert_eq!(marker_canvas.outputs[0].kind, EditorOutputKind::Labels);
        let missing_contours =
            super::EditorOutputId::new(marker.clone(), EditorOutputKind::Contours);
        let before_disabled_map = state.clone();
        assert!(
            state
                .set_mapped_output_port(&missing_contours, true)
                .is_err()
        );
        assert_eq!(state, before_disabled_map);

        let consumer = state
            .add_node(FilterOperation::Sobel, CanvasPosition { x: 90.0, y: 40.0 })
            .expect("an image consumer should be addable for the port contract");
        let before_data_link = state.clone();
        assert!(
            state
                .connect(
                    EditorSource::DataOutput(marker_canvas.outputs[0].id.clone()),
                    ImageInput::new(consumer),
                )
                .is_err()
        );
        assert_eq!(
            state.nodes[1].inputs[0], None,
            "typed label output must not become an image link"
        );
        assert_eq!(
            state.undo.len(),
            before_data_link.undo.len(),
            "rejected typed connection must not add history"
        );
        assert!(matches!(
            state.export(),
            Err(EditorError::DisconnectedInput { .. })
        ));
    }

    #[test]
    fn add_allocates_stable_ids_and_disconnected_drafts_cannot_export() {
        let mut state = EditorState::from_document(document(
            "[base]sobel[node-0002.image]",
            &["[node-0002.image]"],
        ));
        let added = state
            .add_node(
                FilterOperation::GaussianBlur(
                    motionforge::algorithms::GaussianBlur::new(3, 1.25).unwrap(),
                ),
                CanvasPosition { x: 80.0, y: 40.0 },
            )
            .expect("a supported filter should be insertable as a draft");

        assert_eq!(added.as_str(), "node-000002");
        assert!(matches!(
            state.export(),
            Err(EditorError::DisconnectedInput { .. })
        ));
        assert_eq!(
            state.position(&added),
            Some(CanvasPosition { x: 80.0, y: 40.0 })
        );
        state
            .connect(
                EditorSource::ExternalInput("base".into()),
                ImageInput::new(added),
            )
            .expect("a draft can connect to a bound external image");
        assert_eq!(
            exported_text(&state),
            "[base]sobel[node-0002.image];[base]blur=radius=3:sigma=1.25[node-0001.image]\n"
        );
    }

    #[test]
    fn connect_reconnect_and_disconnect_update_one_image_input() {
        let mut state = EditorState::from_document(document(
            "[base]sobel[first];[overlay]sobel[second]",
            &["[first]", "[second]"],
        ));
        let first = node_id(&state, "first");
        let second = node_id(&state, "second");
        let target = ImageInput::new(second.clone());

        state
            .disconnect(target.clone())
            .expect("connect only fills an unconnected image input");
        state
            .connect(EditorSource::NodeOutput(first.clone()), target.clone())
            .expect("an image output should connect to the image input");
        assert_eq!(
            exported_text(&state),
            "[base]sobel[first];[first]sobel[second]\n"
        );

        state
            .reconnect(
                EditorSource::ExternalInput("overlay".into()),
                target.clone(),
            )
            .expect("an existing input should be reconnectable");
        assert_eq!(
            exported_text(&state),
            "[base]sobel[first];[overlay]sobel[second]\n"
        );

        state
            .disconnect(target)
            .expect("a graph input may be disconnected while drafting");
        assert!(matches!(
            state.export(),
            Err(EditorError::DisconnectedInput { .. })
        ));
    }

    #[test]
    fn rejected_cycle_unknown_endpoint_and_duplicate_rename_leave_state_and_history_unchanged() {
        let mut state = EditorState::from_document(document(
            "[base]sobel[first];[first]sobel[second]",
            &["[second]"],
        ));
        let first = node_id(&state, "first");
        let second = node_id(&state, "second");
        let first_input = ImageInput::new(first.clone());

        let before_cycle = state.clone();
        assert!(matches!(
            state.reconnect(
                EditorSource::NodeOutput(second.clone()),
                first_input.clone()
            ),
            Err(EditorError::Cycle)
        ));
        assert_eq!(
            state, before_cycle,
            "cycle rejection must roll back graph and history"
        );

        let before_unknown = state.clone();
        assert!(matches!(
            state.reconnect(
                EditorSource::NodeOutput(NodeId::from("missing")),
                first_input
            ),
            Err(EditorError::UnknownNode { .. })
        ));
        assert_eq!(
            state, before_unknown,
            "unknown endpoint rejection must roll back graph and history"
        );

        let before_duplicate = state.clone();
        assert!(matches!(
            state.rename_node(&first, "second"),
            Err(EditorError::DuplicateOutputLabel { .. })
        ));
        assert_eq!(
            state, before_duplicate,
            "duplicate identity rejection must roll back graph and history"
        );
    }

    #[test]
    fn rename_rewires_consumers_maps_and_canvas_position_atomically() {
        let mut state = EditorState::from_document(document(
            "[base]blur=radius=3:sigma=1.25[soft];[soft]sobel[edges]",
            &["[soft]", "[edges]"],
        ));
        let old_id = node_id(&state, "soft");
        state
            .move_node(&old_id, CanvasPosition { x: 100.0, y: 60.0 })
            .unwrap();
        state
            .rename_node(&old_id, "polished")
            .expect("unique node identities should be renameable");

        assert_eq!(
            exported_text(&state),
            "[base]blur=radius=3:sigma=1.25[polished];[polished]sobel[edges]\n"
        );
        let renamed = old_id.clone();
        assert_eq!(
            state.position(&renamed),
            Some(CanvasPosition { x: 100.0, y: 60.0 })
        );
        assert_eq!(
            state.position(&old_id),
            Some(CanvasPosition { x: 100.0, y: 60.0 })
        );
        assert_eq!(
            state.export().unwrap().mapped_outputs()[0].label,
            "polished"
        );
        assert_eq!(state.export().unwrap().mapped_outputs()[1].label, "edges");
        assert_eq!(
            state.sources(),
            &[
                crate::filtergraph::GraphInput {
                    label: "base".into(),
                    path: "base-missing.png".into(),
                },
                crate::filtergraph::GraphInput {
                    label: "overlay".into(),
                    path: "overlay-missing.png".into(),
                },
            ],
            "graph edits must preserve invocation source bindings"
        );
    }

    #[test]
    fn editor_rename_preserves_document_node_and_port_identity() {
        let graph = filtergraph::parse(
            &["base=base-missing.png".into()],
            "[base]blur=radius=3:sigma=1.25[soft];[soft]sobel[edges]",
            Syntax::Ffmpeg,
            &["[edges]".into()],
            false,
        )
        .unwrap();
        let document = GraphDocument::with_node_ids(
            graph,
            [NodeId::from("blur-node"), NodeId::from("edge-node")].into(),
        )
        .unwrap();
        let prior_ports = document.port_ids(&NodeId::from("blur-node"));
        let mut state = EditorState::from_document(document);
        state
            .rename_node(&NodeId::from("blur-node"), "polished")
            .unwrap();

        let exported = state.export().unwrap();
        assert_eq!(exported.node_ids()[0].as_str(), "blur-node");
        assert_eq!(exported.node_ids()[1].as_str(), "edge-node");
        assert_eq!(exported.port_ids(&NodeId::from("blur-node")), prior_ports);
        assert_eq!(
            exported.canonical_text(),
            "[base]blur=radius=3:sigma=1.25[polished];[polished]sobel[edges]\n"
        );
    }

    #[test]
    fn panorama_accepts_ordered_indexed_inputs_and_undoable_socket_growth() {
        let sources = (0..5)
            .map(|index| GraphInput {
                label: format!("capture{index}"),
                path: format!("still-{index}.png"),
            })
            .collect::<Vec<_>>();
        let mut state = EditorState::new(sources.clone());
        let panorama = state
            .add_node(
                FilterOperation::Panorama(PanoramaSettings::new(1600, 900, 0, 0, 48).unwrap()),
                CanvasPosition { x: 4.0, y: 3.0 },
            )
            .unwrap();

        state
            .connect(
                EditorSource::ExternalInput(sources[4].label.clone()),
                ImageInput::indexed(panorama.clone(), 0),
            )
            .unwrap();
        assert_eq!(state.add_input_port(&panorama).unwrap(), 1);
        assert!(state.undo(), "adding a socket should be undoable");
        assert_eq!(state.canvas_nodes()[0].inputs.len(), 1);
        assert!(state.redo(), "undo should restore the socket");
        for index in 1..5 {
            if index > 1 {
                assert_eq!(state.add_input_port(&panorama).unwrap(), index);
            }
            state
                .connect(
                    EditorSource::ExternalInput(sources[4 - index].label.clone()),
                    ImageInput::indexed(panorama.clone(), index),
                )
                .unwrap();
        }
        assert_eq!(state.canvas_nodes()[0].inputs.len(), 5);

        let document = state.export().unwrap();
        assert_eq!(
            document.canonical_text(),
            "[capture4][capture3][capture2][capture1][capture0]panorama=width=1600:height=900:origin-x=0:origin-y=0:feather=48[node-0001.image]\n"
        );
        let node_id = document.node_ids()[0].clone();
        let ports = document.port_ids(&node_id);
        assert_eq!(ports.len(), 6);
        assert_eq!(ports[4].role(), ImagePortRole::IndexedInput(4));
        let reloaded = GraphDocument::from_mfg(
            &document.to_mfg(),
            &sources
                .iter()
                .map(|source| format!("{}={}", source.label, source.path))
                .collect::<Vec<_>>(),
            &[],
        )
        .unwrap();
        assert_eq!(reloaded.port_ids(&node_id), ports);
        assert_eq!(reloaded.canonical_text(), document.canonical_text());
    }

    #[test]
    fn multifocus_accepts_five_ordered_inputs_save_load_and_undo_redo() {
        let sources = (0..5)
            .map(|index| GraphInput {
                label: format!("still{index}"),
                path: format!("{index}.png"),
            })
            .collect::<Vec<_>>();
        let mut state = EditorState::new(sources.clone());
        let node = state
            .add_node(
                FilterOperation::Multifocus(crate::filtergraph::MultifocusSettings::default()),
                CanvasPosition { x: 2.0, y: 3.0 },
            )
            .unwrap();
        state
            .connect(
                EditorSource::ExternalInput("still4".into()),
                ImageInput::indexed(node.clone(), 0),
            )
            .unwrap();
        assert_eq!(state.add_input_port(&node).unwrap(), 2);
        assert!(state.undo());
        assert_eq!(state.canvas_nodes()[0].inputs.len(), 2);
        assert!(state.redo());
        for slot in 1..5 {
            if slot > 2 {
                assert_eq!(state.add_input_port(&node).unwrap(), slot);
            }
            state
                .connect(
                    EditorSource::ExternalInput(format!("still{}", 4 - slot)),
                    ImageInput::indexed(node.clone(), slot),
                )
                .unwrap();
        }
        let document = state.export().unwrap();
        assert!(
            document
                .canonical_text()
                .starts_with("[still4][still3][still2][still1][still0]multifocus=")
        );
        let restored = GraphDocument::from_mfg(
            &document.to_mfg(),
            &sources
                .iter()
                .map(|s| format!("{}={}", s.label, s.path))
                .collect::<Vec<_>>(),
            &[],
        )
        .unwrap();
        assert_eq!(restored.canonical_text(), document.canonical_text());
        assert_eq!(restored.port_ids(&restored.node_ids()[0]).len(), 6);
    }

    #[test]
    fn exposure_key_edits_share_graph_undo_redo_history() {
        let mut state =
            EditorState::from_document(document("[base]exposure=stops=0[exposed]", &["[exposed]"]));
        let node = node_id(&state, "exposed");
        let empty_animation = state
            .animation_set()
            .to_json()
            .expect("empty animation should serialize");

        state
            .upsert_exposure_key(
                &node,
                TimeDomain::PresentationTimeNs,
                TrackTime::PresentationTimeNs(0),
                0.5,
                Interpolation::Linear,
            )
            .expect("a key should be added to the stable Exposure node");
        let animated = state
            .animation_set()
            .to_json()
            .expect("edited animation should serialize");
        assert_ne!(animated, empty_animation);

        assert!(
            state.undo(),
            "keyframe edit should share graph undo history"
        );
        assert_eq!(
            state.animation_set().to_json().unwrap(),
            empty_animation,
            "undo should remove the key without changing its stable target"
        );
        assert!(state.redo(), "keyframe edit should be redoable");
        assert_eq!(state.animation_set().to_json().unwrap(), animated);

        state
            .upsert_exposure_key(
                &node,
                TimeDomain::PresentationTimeNs,
                TrackTime::PresentationTimeNs(0),
                0.75,
                Interpolation::Linear,
            )
            .expect("upserting an existing time should edit that key");
        assert!(
            !state.redo(),
            "a fresh key edit after undo must invalidate the redo branch"
        );
    }

    #[test]
    fn deleting_an_exposure_node_and_its_animation_track_is_one_undoable_edit() {
        let mut state =
            EditorState::from_document(document("[base]exposure=stops=0[exposed]", &["[exposed]"]));
        let node = node_id(&state, "exposed");
        state
            .upsert_exposure_key(
                &node,
                TimeDomain::FrameIndex,
                TrackTime::FrameIndex(0),
                -0.5,
                Interpolation::Hold,
            )
            .expect("the fixture Exposure node should accept an animation track");
        let animated = state.animation_set().to_json().unwrap();
        state
            .set_mapped_output(&node, false)
            .expect("the node should be unmapped before deletion");

        state
            .delete_node(&node)
            .expect("deleting a keyed node should cascade its track");
        assert!(state.canvas_nodes().is_empty());
        assert_eq!(
            state.animation_set().to_json().unwrap(),
            AnimationSet::default().to_json().unwrap(),
            "deletion must not leave a dangling stable node ID"
        );

        assert!(state.undo(), "node deletion should be undoable");
        assert_eq!(
            state.animation_set().to_json().unwrap(),
            animated,
            "undo must restore the keyed track with its node"
        );
        assert_eq!(state.canvas_nodes()[0].id, node);
        assert!(state.redo());
        assert!(state.canvas_nodes().is_empty());
        assert_eq!(
            state.animation_set().to_json().unwrap(),
            AnimationSet::default().to_json().unwrap()
        );
    }

    #[test]
    fn typed_operation_replacement_changes_parameters_and_is_undoable() {
        let (mut state, node) = one_node_editor();
        let blur = FilterOperation::GaussianBlur(
            motionforge::algorithms::GaussianBlur::new(5, 2.0).unwrap(),
        );

        state
            .set_operation(&node, blur)
            .expect("a validated operation may replace a node operation");
        assert_eq!(
            exported_text(&state),
            "[base]blur=radius=5:sigma=2[edges]\n"
        );
        assert!(state.undo());
        assert_eq!(exported_text(&state), "[base]sobel[edges]\n");
    }

    #[test]
    fn shuffle_draft_has_two_independent_image_inputs_and_resizes_with_operation() {
        let mut state = EditorState::from_document(document("[base]sobel[edges]", &["[edges]"]));
        let config =
            ChannelShuffle::identity().with_green(ShuffleSource::Secondary(RgbaChannel::Red));
        let shuffle = state
            .add_node(
                FilterOperation::Shuffle(config),
                CanvasPosition { x: 240.0, y: 80.0 },
            )
            .expect("Shuffle should expose its secondary source socket in editor state");
        let primary_input = ImageInput::new(shuffle.clone());
        let secondary_input = ImageInput::secondary(shuffle.clone());
        assert_eq!(primary_input.role(), ImagePortRole::PrimaryInput);
        assert_eq!(secondary_input.role(), ImagePortRole::SecondaryInput);

        state
            .connect(
                EditorSource::ExternalInput("base".into()),
                primary_input.clone(),
            )
            .unwrap();
        state
            .connect(
                EditorSource::ExternalInput("overlay".into()),
                secondary_input.clone(),
            )
            .unwrap();
        assert_eq!(
            exported_text(&state),
            "[base]sobel[edges];[base][overlay]shuffle=red=primary.red:green=secondary.red:blue=primary.blue:alpha=primary.alpha[node-0001.image]\n",
            "editor export must serialize primary and secondary sockets in order"
        );
        let draft = state.nodes.iter().find(|node| node.id == shuffle).unwrap();
        assert_eq!(draft.inputs.len(), 2);
        assert_eq!(
            draft.inputs,
            [
                Some(EditorSource::ExternalInput("base".into())),
                Some(EditorSource::ExternalInput("overlay".into())),
            ]
        );

        state
            .set_operation(&shuffle, FilterOperation::Sobel)
            .expect("replacing Shuffle with a unary operation should drop its second socket");
        let draft = state.nodes.iter().find(|node| node.id == shuffle).unwrap();
        assert_eq!(draft.inputs.len(), 1);
        assert_eq!(
            draft.inputs[0],
            Some(EditorSource::ExternalInput("base".into()))
        );

        state
            .set_operation(&shuffle, FilterOperation::Shuffle(config))
            .expect("restoring a secondary-channel mapping should add the second socket");
        let draft = state.nodes.iter().find(|node| node.id == shuffle).unwrap();
        assert_eq!(draft.inputs.len(), 2);
        assert_eq!(
            draft.inputs,
            [Some(EditorSource::ExternalInput("base".into())), None]
        );
    }

    #[test]
    fn blend_editor_has_optional_semantic_matte_port_and_round_trips() {
        let graph = filtergraph::parse(
            &[
                "base=base.png".into(),
                "foreground=foreground.png".into(),
                "matte=matte.png".into(),
            ],
            "[base][foreground]blend=mode=screen:opacity=0.8[composite]",
            Syntax::Ffmpeg,
            &["[composite]".into()],
            false,
        )
        .unwrap();
        let document =
            GraphDocument::with_node_ids(graph, [NodeId::from("blend-node")].into()).unwrap();
        let mut state = EditorState::from_document(document);
        let node = NodeId::from("blend-node");
        let ports = state.canvas_nodes();
        assert_eq!(ports[0].inputs.len(), 3);
        assert_eq!(ports[0].inputs[2].role, ImagePortRole::MatteInput);
        assert_eq!(ports[0].inputs[2].source, None);
        assert_eq!(
            exported_text(&state),
            "[base][foreground]blend=mode=screen:opacity=0.8[composite]\n"
        );

        state
            .connect(
                EditorSource::ExternalInput("matte".into()),
                ImageInput::matte(node.clone()),
            )
            .unwrap();
        let exported = state.export().unwrap();
        assert_eq!(exported.node_ids()[0], node);
        assert_eq!(
            exported.port_ids(&node)[2].as_str(),
            "blend-node.image.in.matte"
        );
        assert_eq!(
            exported.canonical_text(),
            "[base][foreground][matte]blend=mode=screen:opacity=0.8:mask-fit=contain[composite]\n"
        );
        let reloaded = GraphDocument::from_mfg(
            &exported.to_mfg(),
            &["base=x".into(), "foreground=y".into(), "matte=z".into()],
            &[],
        )
        .unwrap();
        assert_eq!(reloaded.node_ids()[0], node);
        assert_eq!(
            reloaded.port_ids(&node)[2].as_str(),
            "blend-node.image.in.matte"
        );
    }

    #[test]
    fn delete_requires_disconnected_unmapped_node_and_keeps_other_nodes() {
        let mut state = EditorState::from_document(document(
            "[base]sobel[soft];[soft]sobel[edges]",
            &["[edges]"],
        ));
        let soft = node_id(&state, "soft");
        let edges = node_id(&state, "edges");

        let before_connected_delete = state.clone();
        assert!(matches!(
            state.delete_node(&soft),
            Err(EditorError::ConnectedConsumers { .. })
        ));
        assert_eq!(state, before_connected_delete);

        state
            .disconnect(ImageInput::new(edges.clone()))
            .expect("consumer should be disconnectable before deleting its producer");
        state
            .delete_node(&soft)
            .expect("unmapped node without consumers should be deletable");
        assert!(matches!(
            state.export(),
            Err(EditorError::DisconnectedInput { .. })
        ));

        let before_mapped_delete = state.clone();
        assert!(matches!(
            state.delete_node(&edges),
            Err(EditorError::MappedOutput { .. })
        ));
        assert_eq!(state, before_mapped_delete);
    }

    #[test]
    fn movement_is_undoable_but_selection_is_transient_and_not_serialized() {
        let (mut state, node) = one_node_editor();
        let graph_before = exported_text(&state);
        let position_before = state.position(&node);

        state
            .move_node(&node, CanvasPosition { x: 30.0, y: 40.0 })
            .unwrap();
        state.select(Some(node.clone())).unwrap();
        assert_eq!(state.selected(), Some(&node));
        assert_eq!(exported_text(&state), graph_before);

        assert!(state.undo());
        assert_eq!(state.position(&node), position_before);
        assert_eq!(state.selected(), Some(&node));
        assert_eq!(exported_text(&state), graph_before);
        assert!(state.redo());
        assert_eq!(
            state.position(&node),
            Some(CanvasPosition { x: 30.0, y: 40.0 })
        );
        assert_eq!(state.selected(), Some(&node));
    }

    #[test]
    fn non_finite_canvas_positions_are_rejected_without_changing_editor_state() {
        let (mut state, node) = one_node_editor();
        let before = state.clone();

        for position in [
            CanvasPosition {
                x: f32::NAN,
                y: 1.0,
            },
            CanvasPosition {
                x: 1.0,
                y: f32::INFINITY,
            },
            CanvasPosition {
                x: 1_000_001.0,
                y: 1.0,
            },
        ] {
            assert!(
                state.move_node(&node, position).is_err(),
                "canvas coordinates must be finite"
            );
            assert_eq!(
                state, before,
                "rejecting a non-finite position must preserve graph, layout, and history"
            );
        }
    }

    #[test]
    fn canvas_snapshot_projects_typed_edges_without_changing_document() {
        let state = EditorState::from_document(document(
            "[base]sobel[edges];[edges]blur=radius=2:sigma=1[soft];[overlay]sobel[mask]",
            &["[soft]", "[mask]"],
        ));
        let before = state.clone();
        let nodes = state.canvas_nodes();

        assert_eq!(nodes.len(), 3);
        assert_eq!(nodes[0].output_label, "edges");
        assert_eq!(nodes[0].operation_name, "Sobel");
        assert_eq!(nodes[0].inputs[0].role, ImagePortRole::PrimaryInput);
        assert_eq!(
            nodes[0].inputs[0].source,
            Some(EditorSource::ExternalInput("base".into()))
        );
        assert_eq!(nodes[1].operation_name, "Blur");
        assert_eq!(
            nodes[1].inputs[0].source,
            Some(EditorSource::NodeOutput(nodes[0].id.clone()))
        );
        assert_eq!(nodes[2].output_label, "mask");
        assert_eq!(
            nodes[2].inputs[0].source,
            Some(EditorSource::ExternalInput("overlay".into()))
        );
        assert_eq!(state, before, "projection must be read-only");
    }

    #[test]
    fn blank_editor_can_add_a_named_source_without_creating_a_graph_node() {
        let mut state = EditorState::new(Vec::new());
        state
            .add_input("plate", "plate.png")
            .expect("a valid named source should be addable to a blank graph");

        assert_eq!(
            state.sources(),
            &[crate::filtergraph::GraphInput {
                label: "plate".into(),
                path: "plate.png".into(),
            }]
        );
        assert!(state.canvas_nodes().is_empty());
        assert!(state.undo());
        assert!(state.sources().is_empty());
    }

    #[test]
    fn undo_redo_is_bounded_and_new_edits_invalidate_redo() {
        let (mut state, node) = one_node_editor();
        for x in 0..65 {
            state
                .move_node(
                    &node,
                    CanvasPosition {
                        x: x as f32,
                        y: 0.0,
                    },
                )
                .expect("position update should succeed");
        }
        for _ in 0..64 {
            assert!(
                state.undo(),
                "the most recent 64 snapshots should be retained"
            );
        }
        assert_eq!(
            state.position(&node),
            Some(CanvasPosition { x: 0.0, y: 0.0 })
        );
        assert!(
            !state.undo(),
            "older history must be discarded at the 64-snapshot cap"
        );

        assert!(state.redo());
        state
            .move_node(&node, CanvasPosition { x: 999.0, y: 999.0 })
            .unwrap();
        assert!(
            !state.redo(),
            "a new edit after undo should clear the redo branch"
        );
        assert_eq!(
            state.position(&node),
            Some(CanvasPosition { x: 999.0, y: 999.0 })
        );
    }
}
