//! Sanitized one-shot TUI run summaries and no-overwrite persistence.

use std::{
    collections::HashSet,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::Path,
    time::Duration,
};

use motionforge::{
    graph::{ExecutionReport, ReportValue},
    io::{Error as IoError, FrameRate},
    prelude::Extent,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

use crate::artifact_file::write_atomic_artifact;
use crate::filtergraph::{FilterGraph, FilterOperation};

const RUN_REPORT_SCHEMA_VERSION: u32 = 1;

/// A graph description that contains only source count, node count, and built-in operation kinds.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct GraphSummary {
    input_count: usize,
    node_count: usize,
    operations: Vec<OperationKind>,
    #[serde(skip)]
    fingerprint: String,
}

impl GraphSummary {
    /// Builds a sanitized structural summary without copying user-controlled labels or paths.
    pub(crate) fn from_filter_graph(graph: &FilterGraph) -> Self {
        Self {
            input_count: graph.inputs.len(),
            node_count: graph.nodes.len(),
            operations: graph
                .nodes
                .iter()
                .map(|node| match &node.operation {
                    FilterOperation::GaussianBlur(_) => OperationKind::Blur,
                    FilterOperation::Exposure(_) => OperationKind::Exposure,
                    FilterOperation::Gamma(_) => OperationKind::Gamma,
                    FilterOperation::Saturation(_) => OperationKind::Saturation,
                    FilterOperation::Levels(_) => OperationKind::Levels,
                    FilterOperation::WhiteBalance(_) => OperationKind::WhiteBalance,
                    FilterOperation::Vibrance(_) => OperationKind::Vibrance,
                    FilterOperation::Sharpen(_) => OperationKind::Sharpen,
                    FilterOperation::Warp(_) => OperationKind::Warp,
                    FilterOperation::Glow(_) => OperationKind::Glow,
                    FilterOperation::Bloom(_) => OperationKind::Bloom,
                    FilterOperation::Sobel => OperationKind::Sobel,
                    FilterOperation::Shuffle(_) => OperationKind::Shuffle,
                    FilterOperation::Blend(_) => OperationKind::Blend,
                    FilterOperation::LensFlare(_) => OperationKind::LensFlare,
                    FilterOperation::Panorama(_) => OperationKind::Panorama,
                    FilterOperation::Multifocus(_) => OperationKind::Multifocus,
                    FilterOperation::ObjectMarker(_) => OperationKind::ObjectMarker,
                })
                .collect(),
            fingerprint: selected_graph_fingerprint(graph),
        }
    }
}

fn selected_graph_fingerprint(graph: &FilterGraph) -> String {
    let outputs = graph
        .outputs
        .iter()
        .map(|output| output.label.as_str())
        .collect::<Vec<_>>();
    let mut required = outputs.iter().copied().collect::<HashSet<_>>();
    let mut selected_nodes = Vec::new();
    for node in graph.nodes.iter().rev() {
        let selected = required.contains(node.output.as_str())
            || (matches!(node.operation, FilterOperation::ObjectMarker(_))
                && (required.contains(format!("{}.labels", node.output).as_str())
                    || required.contains(format!("{}.contours", node.output).as_str())));
        if selected {
            required.extend(node.inputs.iter().map(String::as_str));
            selected_nodes.push(node.clone());
        }
    }
    selected_nodes.reverse();
    let inputs = graph
        .inputs
        .iter()
        .map(|input| input.label.as_str())
        .filter(|label| required.contains(label))
        .collect::<Vec<_>>();
    let expression = FilterGraph {
        inputs: Vec::new(),
        nodes: selected_nodes,
        outputs: Vec::new(),
    }
    .canonical_text();
    let canonical = serde_json::to_vec(&("mforge-selected-graph-v1", inputs, expression, outputs))
        .expect("a tuple of canonical graph strings always serializes");
    format!("{:x}", Sha256::digest(canonical))
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum OperationKind {
    Blur,
    Exposure,
    Gamma,
    Saturation,
    Levels,
    WhiteBalance,
    Vibrance,
    Sharpen,
    Warp,
    Glow,
    Bloom,
    Sobel,
    Shuffle,
    Blend,
    LensFlare,
    Panorama,
    Multifocus,
    ObjectMarker,
}

/// Stable outcome categories suitable for a diagnostic report.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RunStatus {
    Succeeded,
    Cancelled,
    Failed,
    WorkerPanicked,
}

impl RunStatus {
    /// Returns the stable, human-readable status label.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Succeeded => "complete",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
            Self::WorkerPanicked => "worker panicked",
        }
    }
}

/// Safe failure categories that never contain free-form backend or filesystem text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RunErrorCode {
    Input,
    Graph,
    Execution,
    Output,
    Unknown,
}

impl RunErrorCode {
    /// Converts runtime errors without retaining caller paths or backend error messages.
    pub(crate) fn from_error(error: &IoError) -> Self {
        match error {
            IoError::Decode(_)
            | IoError::UnsupportedDecoderPixelFormat { .. }
            | IoError::InvalidFrameDimensions { .. }
            | IoError::InvalidFrameTimestamp
            | IoError::MissingFrameTimestamp
            | IoError::FramePixelDataLength { .. }
            | IoError::FrameDimensionsChanged { .. }
            | IoError::FramePixelFormatChanged { .. }
            | IoError::CachePixelFormatMismatch { .. }
            | IoError::InvalidCacheHeader { .. }
            | IoError::UnsupportedCacheFormat { .. }
            | IoError::PackedFrameRequired => Self::Input,
            IoError::InvalidArgument(_) => Self::Graph,
            IoError::EncoderUnavailable { .. }
            | IoError::UnsupportedWriterPixelFormat { .. }
            | IoError::UnsupportedSequenceFormat { .. }
            | IoError::MultipleFramesForImageOutput
            | IoError::NoFramesForImageOutput
            | IoError::OutputFrameDimensionsChanged { .. }
            | IoError::WriterFailed(_)
            | IoError::EncoderFailed(_) => Self::Output,
            IoError::Io(_)
            | IoError::Exr(_)
            | IoError::UnsupportedExrFeature(_)
            | IoError::VariableFrameRate => Self::Unknown,
            IoError::Cancelled => Self::Execution,
        }
    }
}

/// Measured host scopes within a render invocation.
pub(crate) enum HostStage {
    Decode,
    GraphPrepare,
    ExecutionReadback,
    Encode,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ExecutionEngine {
    Wgpu,
}

/// Accepts display names without permitting paths or arbitrary diagnostic text in artifacts.
pub(crate) fn safe_adapter_device_name(value: &str) -> bool {
    value.len() <= 128
        && value.bytes().any(|byte| byte.is_ascii_alphanumeric())
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b" _-.()[],+".contains(&byte))
}

fn safe_adapter_backend(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_-".contains(&byte))
}

fn deserialize_backend<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    Ok(Option::<String>::deserialize(deserializer)?.filter(|value| safe_adapter_backend(value)))
}

fn deserialize_device<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    Ok(
        Option::<String>::deserialize(deserializer)?
            .filter(|value| safe_adapter_device_name(value)),
    )
}

/// Measurements that this CLI runner may report without inference.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct RunMeasurements {
    #[serde(
        rename = "decode_ms",
        serialize_with = "serialize_duration_ms",
        deserialize_with = "deserialize_duration_ms"
    )]
    decode: Option<Duration>,
    #[serde(
        rename = "graph_prepare_ms",
        serialize_with = "serialize_duration_ms",
        deserialize_with = "deserialize_duration_ms"
    )]
    graph_prepare: Option<Duration>,
    #[serde(
        rename = "execution_readback_ms",
        serialize_with = "serialize_duration_ms",
        deserialize_with = "deserialize_duration_ms"
    )]
    execution_readback: Option<Duration>,
    #[serde(
        rename = "encode_ms",
        serialize_with = "serialize_duration_ms",
        deserialize_with = "deserialize_duration_ms"
    )]
    encode: Option<Duration>,
    execution_engine: Option<ExecutionEngine>,
    #[serde(deserialize_with = "deserialize_backend")]
    backend: Option<String>,
    #[serde(deserialize_with = "deserialize_device")]
    device: Option<String>,
    /// Width and height of the primary frame bound to the render session.
    primary_extent: Option<[u32; 2]>,
    /// Source-reported nominal rate, independent of the output clock.
    nominal_source_rate: Option<String>,
    resources: Option<RunResources>,
    #[serde(skip_serializing_if = "Option::is_none")]
    first_frame_index: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_frame_index: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    first_frame_pts_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_frame_pts_seconds: Option<f64>,
}

impl RunMeasurements {
    pub(crate) fn observe_primary_source(&mut self, extent: Extent, rate: Option<FrameRate>) {
        self.primary_extent = Some([extent.width, extent.height]);
        self.nominal_source_rate =
            rate.map(|rate| format!("{}/{}", rate.numerator(), rate.denominator()));
    }

    pub(crate) fn observe_adapter(
        &mut self,
        identity: Option<motionforge::graph::GraphAdapterIdentity>,
    ) {
        if let Some(identity) = identity {
            let device = identity.device.trim();
            self.backend = safe_adapter_backend(&identity.backend).then_some(identity.backend);
            self.device = safe_adapter_device_name(device).then(|| device.to_owned());
        }
    }

    pub(crate) fn backend(&self) -> Option<&str> {
        self.backend.as_deref()
    }

    pub(crate) fn device(&self) -> Option<&str> {
        self.device.as_deref()
    }

    pub(crate) fn observe_frame(&mut self, index: u64, pts_seconds: f64) {
        if self.first_frame_index.is_none() {
            self.first_frame_index = Some(index);
            self.first_frame_pts_seconds = pts_seconds.is_finite().then_some(pts_seconds);
        }
        self.last_frame_index = Some(index);
        self.last_frame_pts_seconds = pts_seconds.is_finite().then_some(pts_seconds);
    }
    /// Runs one host operation and records elapsed time even when its result is an error.
    pub(crate) fn measure<T>(
        measurements: Option<&mut Self>,
        stage: HostStage,
        operation: impl FnOnce() -> T,
    ) -> T {
        let Some(measurements) = measurements else {
            return operation();
        };
        let start = std::time::Instant::now();
        let result = operation();
        measurements.record(stage, start.elapsed());
        result
    }

    pub(crate) fn record(&mut self, stage: HostStage, elapsed: Duration) {
        let duration = match stage {
            HostStage::Decode => &mut self.decode,
            HostStage::GraphPrepare => &mut self.graph_prepare,
            HostStage::ExecutionReadback => &mut self.execution_readback,
            HostStage::Encode => &mut self.encode,
        };
        *duration = Some(duration.unwrap_or_default().saturating_add(elapsed));
    }

    /// Accounts for one completed batch from the CLI's wgpu GraphSession.
    pub(crate) fn observe_batch(&mut self, report: &ExecutionReport) {
        self.execution_engine = Some(ExecutionEngine::Wgpu);
        let observed = RunResources {
            submissions: observed_counter(&report.submissions),
            host_input_bytes: observed_counter(&report.host_input_bytes),
            host_output_bytes: observed_counter(&report.host_output_bytes),
            gpu_copy_count: observed_counter(&report.gpu_copy_count),
        };
        if let Some(resources) = &mut self.resources {
            resources.submissions = add_observations(resources.submissions, observed.submissions);
            resources.host_input_bytes =
                add_observations(resources.host_input_bytes, observed.host_input_bytes);
            resources.host_output_bytes =
                add_observations(resources.host_output_bytes, observed.host_output_bytes);
            resources.gpu_copy_count =
                add_observations(resources.gpu_copy_count, observed.gpu_copy_count);
        } else {
            self.resources = Some(observed);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct RunResources {
    submissions: Option<u64>,
    host_input_bytes: Option<u64>,
    host_output_bytes: Option<u64>,
    gpu_copy_count: Option<u64>,
}

fn observed_counter<T: Copy + TryInto<u64>>(value: &ReportValue<T>) -> Option<u64> {
    match value {
        ReportValue::Available(value) => (*value).try_into().ok(),
        ReportValue::Unavailable(_) => None,
    }
}

fn add_observations(first: Option<u64>, next: Option<u64>) -> Option<u64> {
    first?.checked_add(next?)
}

fn serialize_duration_ms<S: Serializer>(
    duration: &Option<Duration>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    duration
        .map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
        .serialize(serializer)
}

fn deserialize_duration_ms<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Duration>, D::Error> {
    Option::<u64>::deserialize(deserializer).map(|duration| duration.map(Duration::from_millis))
}

/// A versioned summary for one completed TUI render.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct RunReport {
    pub(crate) schema_version: u32,
    pub(crate) status: RunStatus,
    pub(crate) completed_frames: u64,
    pub(crate) total_frames: Option<u64>,
    pub(crate) elapsed_ms: u64,
    pub(crate) error_code: Option<RunErrorCode>,
    pub(crate) graph: GraphSummary,
    /// SHA-256 of the selected canonical graph, settings and ordered bindings.
    graph_fingerprint: String,
    measurements: RunMeasurements,
}

impl RunReport {
    /// Attaches the final measurements captured by the render worker.
    pub(crate) fn with_measurements(mut self, measurements: RunMeasurements) -> Self {
        self.measurements = measurements;
        self
    }

    /// Combines the immutable graph snapshot with one-shot worker outcome and host timing.
    pub(crate) fn new(
        status: RunStatus,
        completed_frames: u64,
        total_frames: Option<u64>,
        elapsed: Duration,
        graph: GraphSummary,
        error_code: Option<RunErrorCode>,
    ) -> Self {
        Self {
            schema_version: RUN_REPORT_SCHEMA_VERSION,
            status,
            completed_frames,
            total_frames,
            elapsed_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
            error_code,
            graph_fingerprint: graph.fingerprint.clone(),
            graph,
            measurements: RunMeasurements::default(),
        }
    }
}

/// Serializes and atomically publishes a report without replacing an existing destination.
pub(crate) fn write_atomic(destination: &Path, report: &RunReport) -> io::Result<()> {
    write_atomic_bytes(destination, &serialize_report(report)?)
}

/// Publishes an owned artifact without replacing an existing destination.
pub(crate) fn write_atomic_bytes(destination: &Path, bytes: &[u8]) -> io::Result<()> {
    write_staged_bytes(destination, bytes, |temporary, bytes| {
        let mut file = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(temporary)?;
        file.write_all(bytes)
    })
}

fn serialize_report(report: &RunReport) -> io::Result<Vec<u8>> {
    serde_json::to_vec_pretty(report)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

#[cfg(test)]
fn write_atomic_with(
    destination: &Path,
    report: &RunReport,
    write_staging: impl FnOnce(&Path, &[u8]) -> io::Result<()>,
) -> io::Result<()> {
    write_staged_bytes(destination, &serialize_report(report)?, write_staging)
}

fn write_staged_bytes(
    destination: &Path,
    bytes: &[u8],
    write_staging: impl FnOnce(&Path, &[u8]) -> io::Result<()>,
) -> io::Result<()> {
    write_atomic_artifact(destination, |temporary| {
        write_staging(temporary, bytes)?;
        if fs::read(temporary)? != bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "staging writer did not preserve the artifact bytes",
            ));
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use std::{
        fs, io,
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
        time::Duration,
    };

    use serde_json::{Value, json};

    use crate::{
        filtergraph::{self, Syntax},
        run_report::{GraphSummary, RunReport, RunStatus, write_atomic, write_atomic_with},
    };

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    const PATH_CANARY: &str = "/Users/private-user/Secret Samples/patient-42/frame-%06d.png";
    const LABEL_CANARY: &str = "patient-42-confidential-source";
    const ERROR_CANARY: &str = "decode failed at /private/diagnostics/patient-42";

    struct TemporaryDirectory(PathBuf);

    impl TemporaryDirectory {
        fn new(name: &str) -> Self {
            let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "motionforge-run-report-{name}-{}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("temporary report directory should be created");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TemporaryDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn graph_with_private_context() -> filtergraph::FilterGraph {
        filtergraph::parse(
            &[format!("{LABEL_CANARY}={PATH_CANARY}")],
            "[patient-42-confidential-source]blur=radius=2:sigma=1[private-soft];[private-soft]sobel[private-edges]",
            Syntax::Ffmpeg,
            &["[private-edges]".into()],
            false,
        )
        .expect("deterministic report graph should parse")
    }

    fn report(status: RunStatus, completed: u64, total: Option<u64>) -> RunReport {
        let graph = GraphSummary::from_filter_graph(&graph_with_private_context());
        RunReport::new(
            status,
            completed,
            total,
            Duration::from_millis(1_234),
            graph,
            None,
        )
    }

    fn object_keys(value: &Value) -> Vec<&str> {
        let mut keys = value
            .as_object()
            .expect("allowlisted report section should be an object")
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>();
        keys.sort_unstable();
        keys
    }

    #[test]
    fn report_serializes_only_the_allowlisted_sanitized_summary() {
        let report = report(RunStatus::Succeeded, 3, Some(3));
        let bytes = serde_json::to_vec(&report).expect("report should serialize as JSON");
        let serialized = String::from_utf8(bytes.clone()).expect("JSON is UTF-8");
        let value: Value = serde_json::from_slice(&bytes).expect("serialized report should parse");

        assert_eq!(
            object_keys(&value),
            [
                "completed_frames",
                "elapsed_ms",
                "error_code",
                "graph",
                "graph_fingerprint",
                "measurements",
                "schema_version",
                "status",
                "total_frames",
            ]
        );
        assert_eq!(value["schema_version"], json!(1));
        assert_eq!(value["status"], json!("succeeded"));
        assert_eq!(value["completed_frames"], json!(3));
        assert_eq!(value["total_frames"], json!(3));
        assert_eq!(value["elapsed_ms"], json!(1234));
        assert_eq!(value["error_code"], Value::Null);
        assert_eq!(
            object_keys(&value["graph"]),
            ["input_count", "node_count", "operations"]
        );
        assert_eq!(value["graph"]["input_count"], json!(1));
        assert_eq!(value["graph"]["node_count"], json!(2));
        assert_eq!(value["graph"]["operations"], json!(["blur", "sobel"]));
        assert_eq!(
            value["measurements"],
            json!({
                "decode_ms": null,
                "graph_prepare_ms": null,
                "execution_readback_ms": null,
                "execution_engine": null,
                "encode_ms": null,
                "backend": null,
                "device": null,
                "primary_extent": null,
                "nominal_source_rate": null,
                "resources": null
            })
        );
        assert_eq!(value["graph_fingerprint"].as_str().unwrap().len(), 64);

        for canary in [
            PATH_CANARY,
            LABEL_CANARY,
            "private-soft",
            "private-edges",
            ERROR_CANARY,
        ] {
            assert!(
                !serialized.contains(canary),
                "serialized report leaked private context {canary:?}: {serialized}"
            );
        }
    }

    #[test]
    fn report_preserves_success_cancel_failure_and_worker_panic_statuses() {
        let cases = [
            (RunStatus::Succeeded, 3, Some(3), "succeeded"),
            (RunStatus::Cancelled, 2, Some(10), "cancelled"),
            (RunStatus::Failed, 0, None, "failed"),
            (RunStatus::WorkerPanicked, 1, Some(4), "worker_panicked"),
        ];

        for (status, completed, total, expected_status) in cases {
            let value = serde_json::to_value(report(status, completed, total)).unwrap();
            assert_eq!(value["status"], json!(expected_status));
            assert_eq!(value["completed_frames"], json!(completed));
            assert_eq!(
                value["total_frames"],
                total.map_or(Value::Null, |total| json!(total))
            );
            assert_eq!(value["elapsed_ms"], json!(1234));
        }
    }

    #[test]
    fn report_includes_panorama_as_a_safe_operation_kind() {
        let graph = filtergraph::parse(
            &[
                "north=still:north.png".into(),
                "center=still:center.png".into(),
                "south=still:south.png".into(),
            ],
            "[north][center][south]panorama=width=1600:height=900:feather=48[pano]",
            Syntax::Ffmpeg,
            &["[pano]".into()],
            false,
        )
        .expect("Panorama report graph should parse");
        let summary = GraphSummary::from_filter_graph(&graph);
        let report = RunReport::new(
            RunStatus::Succeeded,
            1,
            Some(1),
            Duration::from_millis(1),
            summary,
            None,
        );
        let value = serde_json::to_value(report).expect("Panorama report should serialize");

        assert_eq!(value["graph"]["operations"], json!(["panorama"]));
        assert_eq!(value["graph"]["input_count"], json!(3));
    }

    #[test]
    fn atomic_report_write_never_overwrites_an_existing_destination() {
        let directory = TemporaryDirectory::new("no-overwrite");
        let destination = directory.path().join("diagnostic.json");
        fs::write(&destination, b"previous diagnostic").unwrap();

        let result = write_atomic(&destination, &report(RunStatus::Succeeded, 3, Some(3)));

        assert!(
            result.is_err(),
            "an existing report must not be overwritten"
        );
        assert_eq!(fs::read(&destination).unwrap(), b"previous diagnostic");
        assert_eq!(
            fs::read_dir(directory.path()).unwrap().count(),
            1,
            "rejected write must not leave a staging artifact"
        );
    }

    #[test]
    fn atomic_report_write_publishes_complete_json_and_removes_staging_file() {
        let directory = TemporaryDirectory::new("successful-write");
        let destination = directory.path().join("diagnostic.json");

        write_atomic(&destination, &report(RunStatus::Succeeded, 3, Some(3))).unwrap();

        let value: Value = serde_json::from_slice(&fs::read(&destination).unwrap()).unwrap();
        assert_eq!(value["status"], json!("succeeded"));
        assert_eq!(value["completed_frames"], json!(3));
        assert_eq!(
            fs::read_dir(directory.path()).unwrap().count(),
            1,
            "successful publication must remove its staging artifact"
        );
    }

    #[test]
    fn atomic_report_write_removes_staging_file_after_injected_write_failure() {
        let directory = TemporaryDirectory::new("write-failure");
        let destination = directory.path().join("diagnostic.json");
        fs::write(&destination, b"previous diagnostic").unwrap();

        let result = write_atomic_with(
            &destination,
            &report(RunStatus::Failed, 1, Some(4)),
            |temporary, bytes| {
                fs::write(temporary, bytes)?;
                Err(io::Error::other("injected report write failure"))
            },
        );

        assert!(result.is_err());
        assert_eq!(fs::read(&destination).unwrap(), b"previous diagnostic");
        assert_eq!(
            fs::read_dir(directory.path()).unwrap().count(),
            1,
            "failed atomic write must remove its temporary file"
        );
    }
}
