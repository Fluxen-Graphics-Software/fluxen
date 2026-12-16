use std::{
    borrow::Cow,
    collections::HashSet,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

use serde::{Deserialize, Serialize};

use crate::filtergraph::{FilterGraph, GraphOutput, Syntax};

const CURRENT_SCHEMA_VERSION: u32 = 1;
const DOCUMENT_HEADER: &str = "# mforge-document: ";
const SYNTAX_HEADER: &str = "# mforge-syntax: ";
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Stable identity for a graph node, independent of its editable link label.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeId(String);

impl NodeId {
    /// Returns the stable serialized node identifier.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    fn new(value: String) -> Result<Self, GraphDocumentError> {
        if valid_node_id(&value) {
            Ok(Self(value))
        } else {
            Err(GraphDocumentError::InvalidNodeId { id: value })
        }
    }
}

impl From<&str> for NodeId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl From<String> for NodeId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

/// Semantic image-port role within a node's stable port namespace.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImagePortRole {
    PrimaryInput,
    SecondaryInput,
    MatteInput,
    IndexedInput(usize),
    Output,
}

impl ImagePortRole {
    /// Returns the slot for an image input, preserving semantic roles for the legacy sockets.
    pub const fn input_index(self) -> Option<usize> {
        match self {
            Self::PrimaryInput => Some(0),
            Self::SecondaryInput => Some(1),
            Self::MatteInput => Some(2),
            Self::IndexedInput(index) => Some(index),
            Self::Output => None,
        }
    }

    /// Returns a stable display label for this socket.
    pub fn label(self) -> String {
        match self {
            Self::PrimaryInput => "image".into(),
            Self::SecondaryInput => "secondary image".into(),
            Self::MatteInput => "alpha matte".into(),
            Self::IndexedInput(index) => format!("image {index}"),
            Self::Output => "out".into(),
        }
    }
}

/// Stable typed image port identity; it does not depend on parser labels or vector positions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImagePortId {
    node: NodeId,
    role: ImagePortRole,
}

impl ImagePortId {
    /// Returns the owning stable node identity.
    #[expect(
        dead_code,
        reason = "The typed port identity is consumed by editor/document clients outside this binary module."
    )]
    pub fn node(&self) -> &NodeId {
        &self.node
    }

    /// Returns the semantic image-port role.
    pub fn role(&self) -> ImagePortRole {
        self.role
    }

    /// Returns the deterministic textual form used by document tooling.
    pub fn as_str(&self) -> String {
        let role = match self.role {
            ImagePortRole::PrimaryInput => "image.in.primary",
            ImagePortRole::SecondaryInput => "image.in.secondary",
            ImagePortRole::MatteInput => "image.in.matte",
            ImagePortRole::IndexedInput(index) => {
                return format!("{}.image.in.{index}", self.node.as_str());
            }
            ImagePortRole::Output => "image.out.image",
        };
        format!("{}.{}", self.node.as_str(), role)
    }
}

/// A typed failure while loading or validating a persisted CLI graph document.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GraphDocumentError {
    InvalidHeader(String),
    UnsupportedVersion {
        version: u32,
    },
    InvalidNodeId {
        id: String,
    },
    DuplicateNodeId {
        id: String,
    },
    DuplicateOutputLabel {
        label: String,
    },
    InputBindingMismatch {
        expected: Vec<String>,
        actual: Vec<String>,
    },
    NodeIdentityMismatch(String),
    MissingOutputs,
    InvalidGraph(String),
    Io(String),
}

impl std::fmt::Display for GraphDocumentError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidHeader(detail) => {
                write!(formatter, "invalid mforge document header: {detail}")
            }
            Self::UnsupportedVersion { version } => {
                write!(
                    formatter,
                    "unsupported mforge document schema version {version}"
                )
            }
            Self::InvalidNodeId { id } => write!(formatter, "invalid graph node ID {id:?}"),
            Self::DuplicateNodeId { id } => write!(formatter, "duplicate graph node ID {id:?}"),
            Self::DuplicateOutputLabel { label } => {
                write!(formatter, "duplicate graph output label {label:?}")
            }
            Self::InputBindingMismatch { expected, actual } => write!(
                formatter,
                "document inputs {expected:?} do not match invocation bindings {actual:?}"
            ),
            Self::NodeIdentityMismatch(detail) => {
                write!(formatter, "invalid graph node identity: {detail}")
            }
            Self::MissingOutputs => {
                write!(formatter, "graph document must map at least one output")
            }
            Self::InvalidGraph(detail) => {
                write!(formatter, "invalid graph document graph: {detail}")
            }
            Self::Io(detail) => write!(formatter, "graph document IO failed: {detail}"),
        }
    }
}

impl std::error::Error for GraphDocumentError {}

/// Immutable validated graph document backed by the existing filtergraph representation.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphDocument {
    graph: FilterGraph,
    node_ids: Vec<NodeId>,
    saved_outputs: Vec<String>,
    schema_version: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DocumentHeader {
    schema_version: u32,
    inputs: Vec<String>,
    nodes: Vec<NodeIdentity>,
    outputs: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NodeIdentity {
    id: NodeId,
    output: String,
}

impl GraphDocument {
    /// Creates a document from a validated graph, assigning deterministic initial node identities.
    pub fn from_filter_graph(graph: FilterGraph) -> Self {
        let node_ids = (1..=graph.nodes.len())
            .map(|index| NodeId(format!("node-{index:06}")))
            .collect();
        let saved_outputs = graph
            .outputs
            .iter()
            .map(|output| output.label.clone())
            .collect();
        Self {
            graph,
            node_ids,
            saved_outputs,
            schema_version: CURRENT_SCHEMA_VERSION,
        }
    }

    /// Creates a document from a graph and existing stable node IDs in graph-node order.
    pub fn with_node_ids(
        graph: FilterGraph,
        node_ids: Vec<NodeId>,
    ) -> Result<Self, GraphDocumentError> {
        if graph.nodes.len() != node_ids.len() {
            return Err(GraphDocumentError::NodeIdentityMismatch(format!(
                "{} IDs supplied for {} graph nodes",
                node_ids.len(),
                graph.nodes.len()
            )));
        }
        validate_node_ids(&node_ids)?;
        let saved_outputs = graph
            .outputs
            .iter()
            .map(|output| output.label.clone())
            .collect();
        Ok(Self {
            graph,
            node_ids,
            saved_outputs,
            schema_version: CURRENT_SCHEMA_VERSION,
        })
    }

    /// Returns the schema version represented by this in-memory document.
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// Returns stable node IDs in graph-body order.
    pub fn node_ids(&self) -> &[NodeId] {
        &self.node_ids
    }

    /// Returns stable semantic image-port IDs for a node.
    pub fn port_ids(&self, node: &NodeId) -> Vec<ImagePortId> {
        let Some((index, graph_node)) = self
            .graph
            .nodes
            .iter()
            .enumerate()
            .find(|(index, _)| self.node_ids[*index] == *node)
        else {
            return Vec::new();
        };
        let id = self.node_ids[index].clone();
        let mut ports = if matches!(
            &graph_node.operation,
            crate::filtergraph::FilterOperation::Panorama(_)
                | crate::filtergraph::FilterOperation::Multifocus(_)
        ) {
            (0..graph_node.inputs.len())
                .map(|input_index| ImagePortId {
                    node: id.clone(),
                    role: ImagePortRole::IndexedInput(input_index),
                })
                .collect()
        } else {
            let mut ports = vec![ImagePortId {
                node: id.clone(),
                role: ImagePortRole::PrimaryInput,
            }];
            if graph_node.inputs.len() > 1 {
                ports.push(ImagePortId {
                    node: id.clone(),
                    role: ImagePortRole::SecondaryInput,
                });
            }
            if graph_node.inputs.len() > 2
                || matches!(
                    &graph_node.operation,
                    crate::filtergraph::FilterOperation::Blend(_)
                )
            {
                ports.push(ImagePortId {
                    node: id.clone(),
                    role: ImagePortRole::MatteInput,
                });
            }
            ports
        };
        ports.push(ImagePortId {
            node: id,
            role: ImagePortRole::Output,
        });
        ports
    }

    /// Returns mapped outputs in the order active for this invocation.
    pub fn mapped_outputs(&self) -> &[GraphOutput] {
        &self.graph.outputs
    }

    /// Returns the canonical filtergraph body without document metadata.
    pub fn canonical_text(&self) -> String {
        self.graph.canonical_text()
    }

    /// Returns the source bindings active for this invocation.
    pub fn input_bindings(&self) -> &[crate::filtergraph::GraphInput] {
        &self.graph.inputs
    }

    /// Serializes the versioned metadata header and canonical filtergraph body.
    pub fn to_mfg(&self) -> String {
        let header = DocumentHeader {
            schema_version: CURRENT_SCHEMA_VERSION,
            inputs: self
                .graph
                .inputs
                .iter()
                .map(|input| input.label.clone())
                .collect(),
            nodes: self
                .graph
                .nodes
                .iter()
                .zip(&self.node_ids)
                .map(|(node, id)| NodeIdentity {
                    id: id.clone(),
                    output: node.output.clone(),
                })
                .collect(),
            outputs: self.saved_outputs.clone(),
        };
        let json = serde_json::to_string(&header)
            .expect("serializing a validated graph document header cannot fail");
        format!("{DOCUMENT_HEADER}{json}\n{}", self.graph.canonical_text())
    }

    /// Loads a versioned `.mfg` document or migrates legacy filtergraph text.
    ///
    /// Source paths are supplied by this invocation and are never read from the document.
    /// Explicit maps override saved document maps for this invocation only.
    pub fn from_mfg(
        source: &str,
        input_bindings: &[String],
        map_overrides: &[String],
    ) -> Result<Self, GraphDocumentError> {
        Self::from_mfg_with_syntax(source, input_bindings, map_overrides, None)
    }

    /// Adds an optional invocation syntax selector for plain graph text.
    pub(crate) fn from_mfg_with_syntax(
        source: &str,
        input_bindings: &[String],
        map_overrides: &[String],
        requested_syntax: Option<Syntax>,
    ) -> Result<Self, GraphDocumentError> {
        let (declared_syntax, source) = parse_syntax_header(source)?;
        if matches!((requested_syntax, declared_syntax), (Some(requested), Some(declared)) if requested != declared)
        {
            return Err(GraphDocumentError::InvalidHeader(
                "syntax selector on line 1 conflicts with --filter-syntax".into(),
            ));
        }
        let syntax = declared_syntax
            .or(requested_syntax)
            .unwrap_or(Syntax::Ffmpeg);
        let (header, body) = parse_document_header(&source)?;
        if header.is_some() && syntax != Syntax::Ffmpeg {
            return Err(GraphDocumentError::InvalidHeader(
                "versioned graph documents use FFmpeg-style filter syntax".into(),
            ));
        }
        let parse_body = |maps: &[String]| match syntax {
            Syntax::Ffmpeg => crate::filtergraph::parse_saved_graph(input_bindings, body, maps),
            Syntax::Compact => crate::filtergraph::parse(input_bindings, body, syntax, maps, false),
        };
        let versioned = header.is_some();
        let (input_labels, identities, mut saved_outputs) = if let Some(header) = header {
            if header.schema_version != CURRENT_SCHEMA_VERSION {
                return Err(GraphDocumentError::UnsupportedVersion {
                    version: header.schema_version,
                });
            }
            let input_labels = header.inputs;
            let mut identities = Vec::with_capacity(header.nodes.len());
            for record in header.nodes {
                identities.push((NodeId::new(record.id.0)?, record.output));
            }
            validate_node_ids(
                &identities
                    .iter()
                    .map(|(id, _)| id.clone())
                    .collect::<Vec<_>>(),
            )?;
            let mut outputs = HashSet::new();
            for output in &header.outputs {
                if !outputs.insert(output.clone()) {
                    return Err(GraphDocumentError::DuplicateOutputLabel {
                        label: output.clone(),
                    });
                }
            }
            if header.outputs.is_empty() {
                return Err(GraphDocumentError::MissingOutputs);
            }
            (input_labels, identities, header.outputs)
        } else {
            let input_labels = binding_labels(input_bindings)?;
            let outputs = if map_overrides.is_empty() {
                Vec::new()
            } else {
                maps_to_labels(map_overrides)?
            };
            (input_labels, Vec::new(), outputs)
        };
        let actual_labels = binding_labels(input_bindings)?;
        if actual_labels != input_labels {
            return Err(GraphDocumentError::InputBindingMismatch {
                expected: input_labels,
                actual: actual_labels,
            });
        }
        if !versioned && saved_outputs.is_empty() {
            let candidate_maps = bracketed_labels(body, &input_labels)
                .into_iter()
                .map(|label| format!("[{label}]"))
                .collect::<Vec<_>>();
            let candidates = parse_body(&candidate_maps)
                .map_err(|error| GraphDocumentError::InvalidGraph(error.to_string()))?;
            let consumed = candidates
                .nodes
                .iter()
                .flat_map(|node| node.inputs.iter().cloned())
                .collect::<HashSet<_>>();
            saved_outputs = candidates
                .nodes
                .iter()
                .map(|node| node.output.clone())
                .filter(|label| !consumed.contains(label))
                .collect();
            if saved_outputs.is_empty() {
                return Err(GraphDocumentError::MissingOutputs);
            }
        }
        let active_maps = if map_overrides.is_empty() {
            saved_outputs
                .iter()
                .map(|label| format!("[{label}]"))
                .collect::<Vec<_>>()
        } else {
            map_overrides.to_vec()
        };
        let validation_maps = saved_outputs
            .iter()
            .map(|label| format!("[{label}]"))
            .collect::<Vec<_>>();
        parse_body(&validation_maps)
            .map_err(|error| GraphDocumentError::InvalidGraph(error.to_string()))?;
        let graph = parse_body(&active_maps)
            .map_err(|error| GraphDocumentError::InvalidGraph(error.to_string()))?;
        let node_ids = if identities.is_empty() {
            (1..=graph.nodes.len())
                .map(|index| NodeId(format!("node-{index:06}")))
                .collect()
        } else {
            let by_output = identities
                .into_iter()
                .map(|(id, output)| (output, id))
                .collect::<std::collections::HashMap<_, _>>();
            if by_output.len() != graph.nodes.len() {
                return Err(GraphDocumentError::NodeIdentityMismatch(
                    "metadata node count does not match graph body".into(),
                ));
            }
            graph
                .nodes
                .iter()
                .map(|node| {
                    by_output.get(&node.output).cloned().ok_or_else(|| {
                        GraphDocumentError::NodeIdentityMismatch(format!(
                            "no stable ID is recorded for output label {:?}",
                            node.output
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        validate_node_ids(&node_ids)?;
        Ok(Self {
            graph,
            node_ids,
            saved_outputs,
            schema_version: CURRENT_SCHEMA_VERSION,
        })
    }

    /// Writes this document through a sibling temporary file and atomic rename.
    pub fn save_atomic(&self, path: impl AsRef<Path>) -> Result<(), GraphDocumentError> {
        let serialized = self.to_mfg();
        self.save_atomic_with(path.as_ref(), |file| file.write_all(serialized.as_bytes()))
    }

    fn save_atomic_with(
        &self,
        path: &Path,
        write: impl FnOnce(&mut File) -> io::Result<()>,
    ) -> Result<(), GraphDocumentError> {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = path
            .file_name()
            .ok_or_else(|| GraphDocumentError::Io("target path has no file name".into()))?;
        let mut attempt = 0;
        let (temporary_path, mut file) = loop {
            let serial = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
            let name = format!(
                ".{}.{}.{}.tmp",
                file_name.to_string_lossy(),
                std::process::id(),
                serial
            );
            let temporary_path = parent.join(name);
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary_path)
            {
                Ok(file) => break (temporary_path, file),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists && attempt < 8 => {
                    attempt += 1;
                }
                Err(error) => return Err(GraphDocumentError::Io(error.to_string())),
            }
        };
        let result = write(&mut file).and_then(|()| file.sync_all());
        drop(file);
        if let Err(error) = result {
            let _ = fs::remove_file(&temporary_path);
            return Err(GraphDocumentError::Io(error.to_string()));
        }
        if let Err(error) = fs::rename(&temporary_path, path) {
            let _ = fs::remove_file(&temporary_path);
            return Err(GraphDocumentError::Io(error.to_string()));
        }
        Ok(())
    }

    /// Returns the validated graph and its active invocation bindings/maps.
    pub fn into_filter_graph(self) -> FilterGraph {
        self.graph
    }
}

fn parse_syntax_header(source: &str) -> Result<(Option<Syntax>, Cow<'_, str>), GraphDocumentError> {
    let (first_line, body) = source.split_once('\n').unwrap_or((source, ""));
    let Some(dialect) = first_line.strip_prefix(SYNTAX_HEADER) else {
        return Ok((None, Cow::Borrowed(source)));
    };
    let syntax = Syntax::parse(dialect.trim())
        .map_err(|error| GraphDocumentError::InvalidHeader(format!("line 1: {error}")))?;
    if body.trim().is_empty() {
        return Err(GraphDocumentError::InvalidHeader(
            "syntax selector on line 1 must be followed by a graph body".into(),
        ));
    }
    let prefix = " ".repeat(first_line.len());
    Ok((Some(syntax), Cow::Owned(format!("{prefix}\n{body}"))))
}

fn parse_document_header(
    source: &str,
) -> Result<(Option<DocumentHeader>, &str), GraphDocumentError> {
    let Some((first_line, body)) = source.split_once('\n') else {
        if source.starts_with(DOCUMENT_HEADER) {
            return Err(GraphDocumentError::InvalidHeader(
                "metadata header must be followed by a graph body".into(),
            ));
        }
        return Ok((None, source));
    };
    let Some(json) = first_line.strip_prefix(DOCUMENT_HEADER) else {
        if source.lines().any(|line| line.starts_with(DOCUMENT_HEADER)) {
            return Err(GraphDocumentError::InvalidHeader(
                "metadata header must be the first line".into(),
            ));
        }
        return Ok((None, source));
    };
    let header = serde_json::from_str(json)
        .map_err(|error| GraphDocumentError::InvalidHeader(error.to_string()))?;
    Ok((Some(header), body))
}

fn binding_labels(bindings: &[String]) -> Result<Vec<String>, GraphDocumentError> {
    let inputs = crate::filtergraph::parse_inputs(bindings)
        .map_err(|error| GraphDocumentError::InvalidHeader(error.to_string()))?;
    Ok(inputs.into_iter().map(|input| input.label).collect())
}

fn bracketed_labels(source: &str, excluded: &[String]) -> Vec<String> {
    let mut labels = Vec::new();
    let mut cursor = 0;
    while let Some(relative_start) = source[cursor..].find('[') {
        let start = cursor + relative_start + 1;
        let Some(relative_end) = source[start..].find(']') else {
            break;
        };
        let end = start + relative_end;
        let label = &source[start..end];
        if !excluded.iter().any(|input| input == label) && !labels.iter().any(|item| item == label)
        {
            labels.push(label.to_owned());
        }
        cursor = end + 1;
    }
    labels
}

fn maps_to_labels(maps: &[String]) -> Result<Vec<String>, GraphDocumentError> {
    maps.iter()
        .map(|map| {
            map.strip_prefix('[')
                .and_then(|label| label.strip_suffix(']'))
                .filter(|label| !label.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| {
                    GraphDocumentError::InvalidHeader(format!("invalid output map {map:?}"))
                })
        })
        .collect()
}

fn validate_node_ids(ids: &[NodeId]) -> Result<(), GraphDocumentError> {
    let mut unique = std::collections::HashSet::new();
    for id in ids {
        if !valid_node_id(id.as_str()) {
            return Err(GraphDocumentError::InvalidNodeId {
                id: id.as_str().to_owned(),
            });
        }
        if !unique.insert(id.as_str()) {
            return Err(GraphDocumentError::DuplicateNodeId {
                id: id.as_str().to_owned(),
            });
        }
    }
    Ok(())
}

fn valid_node_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use crate::filtergraph::{self, FilterGraph, FilterOperation, Syntax};

    use super::{GraphDocument, GraphDocumentError, ImagePortRole, NodeId};

    fn parse_graph(inputs: &[&str], expression: &str, maps: &[&str]) -> FilterGraph {
        let inputs = inputs
            .iter()
            .map(|value| (*value).to_owned())
            .collect::<Vec<_>>();
        let maps = maps
            .iter()
            .map(|value| (*value).to_owned())
            .collect::<Vec<_>>();
        filtergraph::parse(&inputs, expression, Syntax::Ffmpeg, &maps, false)
            .expect("fixture filtergraph should parse")
    }

    fn graph_semantics(graph: &FilterGraph) -> Vec<(Vec<String>, FilterOperation, String)> {
        graph
            .nodes
            .iter()
            .map(|node| {
                (
                    node.inputs.clone(),
                    node.operation.clone(),
                    node.output.clone(),
                )
            })
            .collect()
    }

    fn output_labels(document: &GraphDocument) -> Vec<&str> {
        document
            .mapped_outputs()
            .iter()
            .map(|output| output.label.as_str())
            .collect()
    }

    #[test]
    fn conversion_is_deterministic_and_uses_stable_node_identity() {
        let graph = parse_graph(
            &["base=first-missing.png", "overlay=second-missing.png"],
            "[base]blur=radius=3:sigma=1.25[soft];[soft]sobel[edges];[overlay]sobel[mask]",
            &["[mask]", "[edges]"],
        );
        let first = GraphDocument::from_filter_graph(graph.clone());
        let second = GraphDocument::from_filter_graph(graph);
        assert_eq!(first.node_ids(), second.node_ids());
        assert_eq!(first.node_ids()[0].as_str(), "node-000001");
        assert_eq!(
            first.port_ids(&first.node_ids()[0])[0].as_str(),
            "node-000001.image.in.primary"
        );
        assert_eq!(
            first.port_ids(&first.node_ids()[0])[1].as_str(),
            "node-000001.image.out.image"
        );
        assert_eq!(
            first.port_ids(&first.node_ids()[1])[0].role(),
            super::ImagePortRole::PrimaryInput
        );
        assert_eq!(
            first.graph.nodes[0].operation,
            FilterOperation::GaussianBlur(
                motionforge::algorithms::GaussianBlur::new(3, 1.25).unwrap()
            )
        );
        assert_eq!(first.graph.nodes[1].inputs, ["soft"]);
        assert_eq!(output_labels(&first), ["mask", "edges"]);
        assert_eq!(first.graph.nodes[0].output, "soft");
    }

    #[test]
    fn panorama_document_exposes_stable_indexed_ports_for_all_inputs() {
        let graph = parse_graph(
            &[
                "a=still-a.png",
                "b=still-b.png",
                "c=still-c.png",
                "d=still-d.png",
                "e=still-e.png",
            ],
            "[a][b][c][d][e]panorama=width=1600:height=900:origin-x=0:origin-y=0:feather=48[pano]",
            &["[pano]"],
        );
        let document = GraphDocument::from_filter_graph(graph.clone());
        let node = &document.node_ids()[0];
        let port_names = document
            .port_ids(node)
            .iter()
            .map(super::ImagePortId::as_str)
            .collect::<Vec<_>>();

        assert_eq!(
            port_names,
            [
                "node-000001.image.in.0",
                "node-000001.image.in.1",
                "node-000001.image.in.2",
                "node-000001.image.in.3",
                "node-000001.image.in.4",
                "node-000001.image.out.image",
            ]
        );

        let restored = GraphDocument::from_mfg(
            &document.to_mfg(),
            &graph
                .inputs
                .iter()
                .map(|input| format!("{}={}", input.label, input.path))
                .collect::<Vec<_>>(),
            &[],
        )
        .expect("five-input Panorama document should round-trip");
        assert_eq!(restored.node_ids(), document.node_ids());
        assert_eq!(restored.port_ids(node), document.port_ids(node));
        assert_eq!(restored.canonical_text(), document.canonical_text());
    }

    #[test]
    fn multifocus_document_round_trips_five_ordered_indexed_inputs() {
        let graph = parse_graph(
            &["a=a.png", "b=b.png", "c=c.png", "d=d.png", "e=e.png"],
            "[e][c][a][d][b]multifocus=iterations=200:auto-crop=true:crop-inset=0.015:levels=6:sharpness=1:enhance-contrast=false[focus]",
            &["[focus]"],
        );
        let document = GraphDocument::from_filter_graph(graph.clone());
        let node = &document.node_ids()[0];
        let ports = document.port_ids(node);
        assert_eq!(ports.len(), 6);
        for (index, port) in ports.iter().take(5).enumerate() {
            assert_eq!(port.role(), ImagePortRole::IndexedInput(index));
        }
        let restored = GraphDocument::from_mfg(
            &document.to_mfg(),
            &graph
                .inputs
                .iter()
                .map(|input| format!("{}={}", input.label, input.path))
                .collect::<Vec<_>>(),
            &[],
        )
        .unwrap();
        assert_eq!(restored.port_ids(node), ports);
        assert_eq!(restored.canonical_text(), document.canonical_text());
    }

    #[test]
    fn canonical_graph_text_excludes_invocation_paths_and_mapped_output_footer() {
        let document = GraphDocument::from_filter_graph(parse_graph(
            &["base=machine-local/input.png"],
            "[base]blur=radius=3:sigma=1.25[soft];[soft]sobel[edges]",
            &["[edges]"],
        ));
        let serialized = document.to_mfg();
        assert!(serialized.starts_with("# mforge-document: "));
        assert!(!serialized.contains("machine-local/input.png"));
        assert!(serialized.contains("[base]blur=radius=3:sigma=1.25[soft];[soft]sobel[edges]"));
        assert!(serialized.contains("\"outputs\":[\"edges\"]"));
        assert_eq!(output_labels(&document), ["edges"]);
    }

    #[test]
    fn versioned_document_round_trip_preserves_identity_maps_and_rebinds_sources() {
        let original = GraphDocument::from_filter_graph(parse_graph(
            &["base=/machine-a/source.png"],
            "[base]blur=radius=3:sigma=1.25[soft];[soft]sobel[edges]",
            &["[edges]", "[soft]"],
        ));
        let serialized = original.to_mfg();
        assert!(!serialized.contains("/machine-a/source.png"));
        let rebound =
            GraphDocument::from_mfg(&serialized, &["base=/machine-b/other.png".into()], &[])
                .expect("versioned document should load with invocation bindings rebound");
        assert_eq!(rebound.schema_version(), 1);
        assert_eq!(output_labels(&rebound), ["edges", "soft"]);
        assert_eq!(rebound.input_bindings()[0].path, "/machine-b/other.png");
        assert_eq!(rebound.node_ids(), original.node_ids());
        assert_eq!(
            rebound.port_ids(&rebound.node_ids()[0]),
            original.port_ids(&original.node_ids()[0])
        );
        assert_eq!(
            graph_semantics(&rebound.clone().into_filter_graph()),
            graph_semantics(&original.clone().into_filter_graph())
        );
        assert_eq!(rebound.to_mfg(), serialized);
    }

    #[test]
    fn invocation_map_override_is_ordered_and_does_not_change_saved_defaults() {
        let original = GraphDocument::from_filter_graph(parse_graph(
            &["base=source.png"],
            "[base]sobel[left];[base]blur=radius=2:sigma=0.75[right]",
            &["[left]", "[right]"],
        ));
        let serialized = original.to_mfg();
        let overridden = GraphDocument::from_mfg(
            &serialized,
            &["base=other-source.png".into()],
            &["[right]".into(), "[left]".into()],
        )
        .unwrap();
        assert_eq!(output_labels(&overridden), ["right", "left"]);
        assert_eq!(overridden.to_mfg(), serialized);
    }

    #[test]
    fn duplicate_stable_node_ids_are_rejected_before_graph_execution() {
        let duplicate = "# mforge-document: {\"schema_version\":1,\"inputs\":[\"base\"],\"nodes\":[{\"id\":\"same\",\"output\":\"left\"},{\"id\":\"same\",\"output\":\"right\"}],\"outputs\":[\"left\"]}\n[base]sobel[left];[base]sobel[right]\n";
        assert!(matches!(
            GraphDocument::from_mfg(duplicate, &["base=source.png".into()], &[]),
            Err(GraphDocumentError::DuplicateNodeId { id }) if id == "same"
        ));
    }

    #[test]
    fn invalid_ids_malformed_headers_and_wrong_binding_order_are_rejected() {
        let graph = parse_graph(&["base=source.png"], "[base]sobel[edges]", &["[edges]"]);
        assert!(matches!(
            GraphDocument::with_node_ids(graph, vec![NodeId::from("bad/id")]),
            Err(GraphDocumentError::InvalidNodeId { .. })
        ));

        let valid = GraphDocument::from_filter_graph(parse_graph(
            &["base=base.png", "detail=detail.png"],
            "[base]sobel[base_edges];[detail]sobel[detail_edges]",
            &["[base_edges]", "[detail_edges]"],
        ));
        let source = valid.to_mfg();
        assert!(matches!(
            GraphDocument::from_mfg(
                &source,
                &["detail=detail.png".into(), "base=base.png".into()],
                &[]
            ),
            Err(GraphDocumentError::InputBindingMismatch { .. })
        ));

        let malformed = source.replacen(
            "\"schema_version\":1",
            "\"schema_version\":1,\"unexpected\":true",
            1,
        );
        assert!(matches!(
            GraphDocument::from_mfg(
                &malformed,
                &["base=base.png".into(), "detail=detail.png".into()],
                &[]
            ),
            Err(GraphDocumentError::InvalidHeader(_))
        ));
    }

    #[test]
    fn legacy_filtergraph_migrates_deterministically_and_future_versions_are_rejected() {
        let legacy = "[base]blur=radius=2:sigma=0.75[soft];[soft]sobel[edges]\n";
        let inputs = ["base=/local/source.png".into()];
        let maps = ["[edges]".into()];
        let first = GraphDocument::from_mfg(legacy, &inputs, &maps).unwrap();
        let second = GraphDocument::from_mfg(legacy, &inputs, &maps).unwrap();
        assert_eq!(first.node_ids(), second.node_ids());
        assert_eq!(first.to_mfg(), second.to_mfg());
        assert_eq!(first.schema_version(), 1);

        let branched = GraphDocument::from_mfg(
            "[base]sobel[left];[base]blur=radius=2:sigma=0.75[right]\n",
            &inputs,
            &[],
        )
        .expect("legacy terminal outputs should be inferred in graph order");
        assert_eq!(output_labels(&branched), ["left", "right"]);

        let future = "# mforge-document: {\"schema_version\":99,\"inputs\":[\"base\"],\"nodes\":[],\"outputs\":[\"out\"]}\n[base]sobel[out]\n";
        assert!(matches!(
            GraphDocument::from_mfg(future, &inputs, &maps),
            Err(GraphDocumentError::UnsupportedVersion { version: 99 })
        ));
    }

    #[test]
    fn atomic_save_failure_keeps_the_existing_document_intact() {
        let document = GraphDocument::from_filter_graph(parse_graph(
            &["base=source.png"],
            "[base]sobel[edges]",
            &["[edges]"],
        ));
        let mut target = std::env::temp_dir();
        target.push(format!(
            "mforge-graph-document-atomic-{}.mfg",
            std::process::id()
        ));
        std::fs::write(&target, "previous valid document\n").unwrap();
        let result = document.save_atomic_with(&target, |file| {
            file.write_all(b"partial new document")?;
            Err(std::io::Error::other("injected write failure"))
        });
        assert!(result.is_err());
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "previous valid document\n"
        );
        let _ = std::fs::remove_file(target);
    }

    #[test]
    fn atomic_save_round_trip_persists_document_and_leaves_no_temporary_file() {
        let document = GraphDocument::from_filter_graph(parse_graph(
            &["base=source.png"],
            "[base]sobel[edges]",
            &["[edges]"],
        ));
        let directory =
            std::env::temp_dir().join(format!("mforge-document-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let target = directory.join("graph.mfg");
        document.save_atomic(&target).unwrap();
        let content = std::fs::read_to_string(&target).unwrap();
        let loaded = GraphDocument::from_mfg(&content, &["base=source.png".into()], &[]).unwrap();
        assert_eq!(loaded.node_ids(), document.node_ids());
        assert_eq!(
            loaded.port_ids(&loaded.node_ids()[0]),
            document.port_ids(&document.node_ids()[0])
        );
        assert_eq!(loaded.to_mfg(), content);
        assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 1);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn saved_output_declarations_are_validated_even_when_invocation_overrides_maps() {
        let invalid = "# mforge-document: {\"schema_version\":1,\"inputs\":[\"base\"],\"nodes\":[{\"id\":\"node-000001\",\"output\":\"edges\"}],\"outputs\":[\"missing\"]}\n[base]sobel[edges]\n";
        assert!(matches!(
            GraphDocument::from_mfg(invalid, &["base=source.png".into()], &["[edges]".into()]),
            Err(GraphDocumentError::InvalidGraph(_))
        ));
    }

    #[test]
    fn versioned_document_requires_explicit_source_bindings() {
        let document = GraphDocument::from_filter_graph(parse_graph(
            &["base=source.png"],
            "[base]sobel[edges]",
            &["[edges]"],
        ));
        assert!(matches!(
            GraphDocument::from_mfg(&document.to_mfg(), &[], &[]),
            Err(GraphDocumentError::InputBindingMismatch { .. })
        ));
    }
}
