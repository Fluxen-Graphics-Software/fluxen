use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use serde::{Deserialize, Serialize};

use crate::{editor_state::CanvasPosition, editor_state::EditorState, graph_document::NodeId};

const SCHEMA_VERSION: u32 = 1;
const MAX_COORDINATE: f32 = 1_000_000.0;
const MIN_ZOOM: f32 = 0.1;
const MAX_ZOOM: f32 = 4.0;
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Canvas viewport state stored only in the editor sidecar.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CanvasViewport {
    pub x: f32,
    pub y: f32,
    pub zoom: f32,
}

impl Default for CanvasViewport {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            zoom: 1.0,
        }
    }
}

impl CanvasViewport {
    /// Returns the horizontal offset, vertical offset, and zoom factor.
    pub fn values(self) -> (f32, f32, f32) {
        (self.x, self.y, self.zoom)
    }

    /// Updates viewport values after validation.
    pub fn set(&mut self, x: f32, y: f32, zoom: f32) -> Result<(), UiDocumentError> {
        let viewport = Self { x, y, zoom };
        validate_viewport(viewport)?;
        *self = viewport;
        Ok(())
    }
}

/// Versioned view-only state paired with a `.mfg` graph document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UiDocument {
    schema_version: u32,
    node_positions: BTreeMap<NodeId, CanvasPosition>,
    viewport: CanvasViewport,
}

/// A sidecar parsing, validation, or filesystem failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum UiDocumentError {
    Io(String),
    InvalidJson(String),
    UnsupportedVersion(u32),
    InvalidPosition { node: NodeId },
    InvalidViewport,
}

impl std::fmt::Display for UiDocumentError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(detail) => write!(formatter, "UI sidecar IO failed: {detail}"),
            Self::InvalidJson(detail) => write!(formatter, "invalid UI sidecar: {detail}"),
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported UI sidecar schema version {version}")
            }
            Self::InvalidPosition { node } => write!(
                formatter,
                "UI sidecar position for node {:?} is not finite or out of range",
                node.as_str()
            ),
            Self::InvalidViewport => {
                write!(
                    formatter,
                    "UI sidecar viewport is not finite or out of range"
                )
            }
        }
    }
}

impl std::error::Error for UiDocumentError {}

impl UiDocument {
    /// Captures node positions from the current editor projection with a default viewport.
    pub fn capture(editor: &EditorState) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            node_positions: editor
                .canvas_nodes()
                .into_iter()
                .map(|node| (node.id, node.position))
                .collect(),
            viewport: CanvasViewport::default(),
        }
    }

    /// Loads and validates a versioned UI sidecar.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, UiDocumentError> {
        let path = path.as_ref();
        let source = fs::read_to_string(path)
            .map_err(|error| UiDocumentError::Io(format!("{}: {error}", path.display())))?;
        Self::from_json(&source)
    }

    /// Parses and validates a sidecar without changing graph semantics.
    pub fn from_json(source: &str) -> Result<Self, UiDocumentError> {
        let document: Self = serde_json::from_str(source)
            .map_err(|error| UiDocumentError::InvalidJson(error.to_string()))?;
        if document.schema_version != SCHEMA_VERSION {
            return Err(UiDocumentError::UnsupportedVersion(document.schema_version));
        }
        for (node, position) in &document.node_positions {
            if !valid_coordinate(position.x) || !valid_coordinate(position.y) {
                return Err(UiDocumentError::InvalidPosition { node: node.clone() });
            }
        }
        validate_viewport(document.viewport)?;
        Ok(document)
    }

    /// Serializes the sidecar deterministically in stable node-ID order.
    pub fn to_json(&self) -> Result<String, UiDocumentError> {
        validate_viewport(self.viewport)?;
        for (node, position) in &self.node_positions {
            if !valid_coordinate(position.x) || !valid_coordinate(position.y) {
                return Err(UiDocumentError::InvalidPosition { node: node.clone() });
            }
        }
        serde_json::to_string(self).map_err(|error| UiDocumentError::InvalidJson(error.to_string()))
    }

    /// Applies sidecar positions to matching nodes and returns stale node IDs that were ignored.
    pub fn apply(&self, editor: &mut EditorState) -> Vec<NodeId> {
        editor.restore_canvas_positions(&self.node_positions)
    }

    /// Returns the stored viewport state.
    pub fn viewport(&self) -> CanvasViewport {
        self.viewport
    }

    /// Sets the viewport after checking finite offsets and a bounded zoom range.
    pub fn set_viewport(&mut self, viewport: CanvasViewport) -> Result<(), UiDocumentError> {
        validate_viewport(viewport)?;
        self.viewport = viewport;
        Ok(())
    }

    /// Writes the sidecar through a sibling temporary file and atomic rename.
    pub fn save_atomic(&self, path: impl AsRef<Path>) -> Result<(), UiDocumentError> {
        let path = path.as_ref();
        let serialized = self.to_json()?;
        write_atomic(path, serialized.as_bytes())
            .map_err(|error| UiDocumentError::Io(format!("{}: {error}", path.display())))
    }

    /// Returns the paired `.mfg.ui.json` path for a graph document.
    pub fn path_for_graph(path: impl AsRef<Path>) -> PathBuf {
        let mut sidecar = path.as_ref().as_os_str().to_os_string();
        sidecar.push(".ui.json");
        PathBuf::from(sidecar)
    }
}

fn valid_coordinate(value: f32) -> bool {
    value.is_finite() && value.abs() <= MAX_COORDINATE
}

fn validate_viewport(viewport: CanvasViewport) -> Result<(), UiDocumentError> {
    if valid_coordinate(viewport.x)
        && valid_coordinate(viewport.y)
        && viewport.zoom.is_finite()
        && (MIN_ZOOM..=MAX_ZOOM).contains(&viewport.zoom)
    {
        Ok(())
    } else {
        Err(UiDocumentError::InvalidViewport)
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let file_name = path.file_name().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "target path has no file name")
    })?;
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
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists && attempt < 16 => {
                attempt += 1;
            }
            Err(error) => return Err(error),
        }
    };
    if let Err(error) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(&temporary_path);
        return Err(error);
    }
    drop(file);
    if let Err(error) = fs::rename(&temporary_path, path) {
        let _ = fs::remove_file(&temporary_path);
        return Err(error);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };

    use crate::{
        editor_state::{CanvasPosition, EditorState},
        filtergraph::{FilterOperation, GraphInput},
        graph_document::NodeId,
    };

    use super::{CanvasViewport, UiDocument, UiDocumentError};

    static TEMP_DIRECTORY_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    fn temporary_directory() -> PathBuf {
        let sequence = TEMP_DIRECTORY_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "motionforge-ui-state-{}-{sequence}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("temporary directory should be created");
        path
    }

    fn editor() -> EditorState {
        let mut editor = EditorState::new(vec![GraphInput {
            label: "source".into(),
            path: "source.png".into(),
        }]);
        editor
            .add_node(FilterOperation::Sobel, CanvasPosition { x: 18.0, y: 27.0 })
            .expect("node fixture should be insertable");
        let node = editor.canvas_nodes()[0].id.clone();
        editor
            .connect(
                crate::editor_state::EditorSource::ExternalInput("source".into()),
                crate::editor_state::ImageInput::new(node),
            )
            .expect("fixture should connect to its source");
        editor
    }

    #[test]
    fn sidecar_round_trip_is_stable_and_uses_graph_filename_suffix() {
        let editor = editor();
        let sidecar = UiDocument::capture(&editor);
        let first = sidecar.to_json().unwrap();
        let second = sidecar.to_json().unwrap();
        assert_eq!(first, second);

        let directory = temporary_directory();
        let graph = directory.join("shot.mfg");
        let expected_path = directory.join("shot.mfg.ui.json");
        assert_eq!(UiDocument::path_for_graph(&graph), expected_path);
        sidecar.save_atomic(&expected_path).unwrap();
        let loaded = UiDocument::load(&expected_path).unwrap();
        let mut reopened = editor.clone();
        loaded.apply(&mut reopened);
        assert_eq!(
            reopened.position(&NodeId::from("node-000001")),
            Some(CanvasPosition { x: 18.0, y: 27.0 })
        );
        let _ = fs::remove_dir_all(directory);
    }

    #[test]
    fn stale_positions_are_ignored_and_missing_positions_get_deterministic_defaults() {
        let source = r#"{"schema_version":1,"node_positions":{"stale-node":{"x":9.0,"y":8.0}},"viewport":{"x":0.0,"y":0.0,"zoom":1.0}}"#;
        let sidecar = UiDocument::from_json(source).unwrap();
        let mut editor = editor();
        assert_eq!(sidecar.apply(&mut editor), vec![NodeId::from("stale-node")]);
        assert_eq!(
            editor.position(&NodeId::from("node-000001")),
            Some(CanvasPosition { x: 4.0, y: 3.0 })
        );
    }

    #[test]
    fn unsupported_schema_and_invalid_coordinates_are_typed_errors() {
        let unsupported =
            r#"{"schema_version":2,"node_positions":{},"viewport":{"x":0.0,"y":0.0,"zoom":1.0}}"#;
        assert_eq!(
            UiDocument::from_json(unsupported).unwrap_err(),
            UiDocumentError::UnsupportedVersion(2)
        );
        let non_finite = r#"{"schema_version":1,"node_positions":{"node-000001":{"x":1e7,"y":0.0}},"viewport":{"x":0.0,"y":0.0,"zoom":1.0}}"#;
        assert!(matches!(
            UiDocument::from_json(non_finite),
            Err(UiDocumentError::InvalidPosition { .. })
        ));
    }

    #[test]
    fn viewport_round_trip_rejects_invalid_zoom() {
        let mut sidecar = UiDocument::capture(&editor());
        sidecar
            .set_viewport(CanvasViewport {
                x: 12.0,
                y: 15.0,
                zoom: 1.5,
            })
            .unwrap();
        assert_eq!(
            UiDocument::from_json(&sidecar.to_json().unwrap())
                .unwrap()
                .viewport(),
            CanvasViewport {
                x: 12.0,
                y: 15.0,
                zoom: 1.5,
            }
        );
        assert!(
            sidecar
                .set_viewport(CanvasViewport {
                    x: 0.0,
                    y: 0.0,
                    zoom: 0.0,
                })
                .is_err()
        );
    }

    #[test]
    fn sidecar_write_failure_does_not_damage_the_graph_document() {
        let directory = temporary_directory();
        let graph_path = directory.join("shot.mfg");
        let editor = editor();
        let graph = editor.export().expect("connected graph should export");
        graph.save_atomic(&graph_path).unwrap();

        let sidecar_path = UiDocument::path_for_graph(&graph_path);
        fs::create_dir(&sidecar_path).unwrap();
        assert!(
            UiDocument::capture(&editor)
                .save_atomic(&sidecar_path)
                .is_err()
        );

        let loaded = fs::read_to_string(&graph_path).unwrap();
        let reopened = crate::graph_document::GraphDocument::from_mfg(
            &loaded,
            &["source=source.png".into()],
            &[],
        )
        .expect("failed UI save must leave the authoritative graph document valid");
        assert_eq!(
            reopened.canonical_text(),
            "[source]sobel[node-0001.image]\n"
        );
        let _ = fs::remove_dir_all(directory);
    }
}
