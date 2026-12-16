//! Versioned host-side benchmark records, statistics, compatibility, and export.

use std::{
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

use crate::run_report::{RunMeasurements, safe_adapter_device_name};

const BENCHMARK_SCHEMA_VERSION: u32 = 1;
const MAX_WARMUPS: u8 = 20;
const MAX_MEASURED_SAMPLES: u8 = 100;
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);
static RECORD_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Bounded protocol settings for a repeatable benchmark series.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BenchmarkConfig {
    pub warmups: u8,
    pub measured_samples: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_range: Option<BenchmarkFrameRange>,
}

/// A nonempty, half-open range of original primary decode ordinals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "[u64; 2]", into = "[u64; 2]")]
pub(crate) struct BenchmarkFrameRange {
    start: u64,
    end: u64,
}

impl BenchmarkFrameRange {
    pub(crate) fn new(start: u64, end: u64) -> Result<Self, BenchmarkConfigError> {
        if start >= end {
            return Err(BenchmarkConfigError::InvalidSelection);
        }
        Ok(Self { start, end })
    }

    pub(crate) fn start(self) -> u64 {
        self.start
    }

    pub(crate) fn end(self) -> u64 {
        self.end
    }

    pub(crate) fn frame_count(self) -> u64 {
        self.end - self.start
    }

    pub(crate) fn workload_label(self) -> String {
        format!("frames_{}_{}", self.start, self.end)
    }
}

impl TryFrom<[u64; 2]> for BenchmarkFrameRange {
    type Error = BenchmarkConfigError;

    fn try_from([start, end]: [u64; 2]) -> Result<Self, Self::Error> {
        Self::new(start, end)
    }
}

impl From<BenchmarkFrameRange> for [u64; 2] {
    fn from(range: BenchmarkFrameRange) -> Self {
        [range.start, range.end]
    }
}

impl BenchmarkConfig {
    /// Creates settings with zero to twenty warmups and one to one hundred measured samples.
    pub(crate) fn new(warmups: u8, measured_samples: u8) -> Result<Self, BenchmarkConfigError> {
        if warmups > MAX_WARMUPS {
            return Err(BenchmarkConfigError::WarmupsOutOfRange);
        }
        if !(1..=MAX_MEASURED_SAMPLES).contains(&measured_samples) {
            return Err(BenchmarkConfigError::MeasuredSamplesOutOfRange);
        }
        Ok(Self {
            warmups,
            measured_samples,
            frame_range: None,
        })
    }
}

/// A benchmark protocol setting is outside its supported bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BenchmarkConfigError {
    WarmupsOutOfRange,
    MeasuredSamplesOutOfRange,
    InvalidSelection,
}

impl std::fmt::Display for BenchmarkConfigError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WarmupsOutOfRange => formatter.write_str("warmups must be between 0 and 20"),
            Self::MeasuredSamplesOutOfRange => {
                formatter.write_str("measured samples must be between 1 and 100")
            }
            Self::InvalidSelection => {
                formatter.write_str("frame range start must be less than its exclusive end")
            }
        }
    }
}

impl std::error::Error for BenchmarkConfigError {}

/// A benchmark series cannot start with the supplied protocol or workload snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BenchmarkSeriesError {
    InvalidConfig(BenchmarkConfigError),
    UnsafeWorkloadMetadata,
}

impl std::fmt::Display for BenchmarkSeriesError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(error) => error.fmt(formatter),
            Self::UnsafeWorkloadMetadata => {
                formatter.write_str("benchmark workload metadata contains unsafe values")
            }
        }
    }
}

impl std::error::Error for BenchmarkSeriesError {}

/// Identity certainty for redacted input metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum IdentityConfidence {
    MetadataOnly,
    ContentDigest,
}

/// Explicit measurement boundary stored with a benchmark series.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum MeasurementBoundary {
    FullWorkerWithOutput,
}

/// Sanitized workload metadata used to decide whether two benchmark series can be compared.
///
/// Fingerprints must be opaque caller-generated identifiers. This model intentionally has no
/// fields for source paths, graph labels, media bytes, or free-form errors.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct WorkloadIdentity {
    pub graph_fingerprint: String,
    pub input_metadata_fingerprint: String,
    pub identity_confidence: Option<IdentityConfidence>,
    pub dimensions: Option<String>,
    pub rate: Option<String>,
    pub range: String,
    pub output_fingerprint: String,
    pub output_codec: Option<String>,
    pub boundary: MeasurementBoundary,
    pub build_mode: Option<String>,
    pub backend: Option<String>,
    pub device: Option<String>,
}

impl WorkloadIdentity {
    #[cfg(test)]
    pub(crate) fn test_fixture() -> Self {
        Self {
            graph_fingerprint: "graph-fingerprint-test".into(),
            input_metadata_fingerprint: "input-metadata-test".into(),
            identity_confidence: Some(IdentityConfidence::MetadataOnly),
            dimensions: Some("17x13".into()),
            rate: Some("25/1".into()),
            range: "full_input".into(),
            output_fingerprint: "output-fingerprint-test".into(),
            output_codec: Some("png".into()),
            boundary: MeasurementBoundary::FullWorkerWithOutput,
            build_mode: Some("test".into()),
            backend: Some("test-backend".into()),
            device: Some("test-device".into()),
        }
    }
}

/// Role of one invocation within a benchmark series.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum SampleRole {
    FirstRun,
    Warmup { index: u8 },
    Measured { index: u8 },
}

/// Safe sample outcome category.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SampleStatus {
    Succeeded,
    Failed,
    Cancelled,
}

/// One observed full-worker host wall-time sample.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct BenchmarkSample {
    pub role: SampleRole,
    pub duration_ns: Option<u64>,
    pub status: SampleStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    measurements: Option<RunMeasurements>,
}

impl BenchmarkSample {
    pub(crate) const fn new(
        role: SampleRole,
        duration_ns: Option<u64>,
        status: SampleStatus,
    ) -> Self {
        Self {
            role,
            duration_ns,
            status,
            measurements: None,
        }
    }
}

/// Summary over successful measured samples only.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct BenchmarkStatistics {
    pub sample_count: usize,
    pub samples_ns: Vec<u64>,
    pub median_ns: u64,
    pub p95_ns: u64,
    pub min_ns: u64,
    pub max_ns: u64,
    pub spread_ns: u64,
}

/// A versioned result for one complete or partial benchmark series.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct BenchmarkRecord {
    pub schema_version: u32,
    pub record_id: String,
    pub config: BenchmarkConfig,
    pub workload: WorkloadIdentity,
    pub samples: Vec<BenchmarkSample>,
    pub stop_reason: Option<BenchmarkStopReason>,
}

impl BenchmarkRecord {
    /// Validates sample roles against the configured bounds and keeps partial evidence.
    pub(crate) fn new(
        config: BenchmarkConfig,
        workload: WorkloadIdentity,
        samples: Vec<BenchmarkSample>,
    ) -> Result<Self, &'static str> {
        BenchmarkConfig::new(config.warmups, config.measured_samples)
            .map_err(|_| "benchmark configuration is invalid")?;
        validate_samples(config, &samples)?;
        if samples.is_empty() {
            return Err("a benchmark record must contain at least one sample");
        }
        validate_safe_metadata(&workload)
            .map_err(|_| "workload contains unsafe benchmark metadata")?;
        let stop_reason = match samples.last().map(|sample| sample.status) {
            Some(SampleStatus::Failed) => Some(BenchmarkStopReason::SampleFailed),
            Some(SampleStatus::Cancelled) => Some(BenchmarkStopReason::Cancelled),
            _ => None,
        };
        Ok(Self {
            schema_version: BENCHMARK_SCHEMA_VERSION,
            record_id: next_record_id(),
            config,
            workload,
            samples,
            stop_reason,
        })
    }

    fn new_empty_partial(
        config: BenchmarkConfig,
        workload: WorkloadIdentity,
        stop_reason: BenchmarkStopReason,
    ) -> Self {
        Self {
            schema_version: BENCHMARK_SCHEMA_VERSION,
            record_id: next_record_id(),
            config,
            workload,
            samples: Vec::new(),
            stop_reason: Some(stop_reason),
        }
    }

    /// Returns true if an invocation failed/cancelled or the requested protocol is incomplete.
    pub(crate) fn is_partial(&self) -> bool {
        self.stop_reason.is_some()
            || self
                .samples
                .iter()
                .any(|sample| sample.status != SampleStatus::Succeeded)
            || count_role(&self.samples, RoleKind::FirstRun) > 1
            || count_role(&self.samples, RoleKind::Warmup) != usize::from(self.config.warmups)
            || count_role(&self.samples, RoleKind::Measured)
                != usize::from(self.config.measured_samples)
    }

    /// Computes descriptive statistics over successful measured samples.
    pub(crate) fn statistics(&self) -> BenchmarkStatistics {
        let samples_ns = self
            .samples
            .iter()
            .filter(|sample| {
                matches!(sample.role, SampleRole::Measured { .. })
                    && sample.status == SampleStatus::Succeeded
            })
            .filter_map(|sample| sample.duration_ns)
            .collect::<Vec<_>>();
        let mut sorted = samples_ns.clone();
        sorted.sort_unstable();
        let min_ns = sorted.first().copied().unwrap_or(0);
        let max_ns = sorted.last().copied().unwrap_or(0);
        let median_ns = match sorted.len() {
            0 => 0,
            count if count % 2 == 1 => sorted[count / 2],
            count => {
                let middle = count / 2;
                ((u128::from(sorted[middle - 1]) + u128::from(sorted[middle])) / 2) as u64
            }
        };
        let p95_ns = if sorted.is_empty() {
            0
        } else {
            let rank = (sorted.len() * 95).div_ceil(100).max(1);
            sorted[rank - 1]
        };
        BenchmarkStatistics {
            sample_count: samples_ns.len(),
            samples_ns,
            median_ns,
            p95_ns,
            min_ns,
            max_ns,
            spread_ns: max_ns.saturating_sub(min_ns),
        }
    }
}

fn next_record_id() -> String {
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let counter = RECORD_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{time:032x}-{}-{counter:016x}", std::process::id())
}

/// Why a benchmark series stopped before completing its configured protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BenchmarkStopReason {
    WorkloadChanged,
    SampleFailed,
    Cancelled,
}

/// A benchmark series result containing its durable record.
#[derive(Clone, Debug)]
pub(crate) struct BenchmarkSeriesResult {
    pub record: BenchmarkRecord,
}

/// One attempted invocation and any measurements collected before it returned.
pub(crate) struct SampleObservation {
    pub elapsed: Result<u64, SampleStatus>,
    pub measurements: Option<RunMeasurements>,
}

#[cfg(test)]
pub(crate) fn run_series(
    config: BenchmarkConfig,
    workload: WorkloadIdentity,
    include_first_run: bool,
    mut execute: impl FnMut(SampleRole) -> Result<u64, SampleStatus>,
    validate_identity: impl FnMut() -> bool,
) -> Result<BenchmarkSeriesResult, BenchmarkSeriesError> {
    run_series_with_measurements(
        config,
        workload,
        include_first_run,
        |role| SampleObservation {
            elapsed: execute(role),
            measurements: None,
        },
        validate_identity,
    )
}

/// Runs each sample role sequentially against a caller-owned immutable workload snapshot.
///
/// `validate_identity` is checked immediately before every invocation. A failing identity
/// check stops the sequence without manufacturing a sample. Runner failures and cancellation
/// retain the attempted role with no duration and stop subsequent invocations.
pub(crate) fn run_series_with_measurements(
    config: BenchmarkConfig,
    mut workload: WorkloadIdentity,
    include_first_run: bool,
    mut execute: impl FnMut(SampleRole) -> SampleObservation,
    mut validate_identity: impl FnMut() -> bool,
) -> Result<BenchmarkSeriesResult, BenchmarkSeriesError> {
    BenchmarkConfig::new(config.warmups, config.measured_samples)
        .map_err(BenchmarkSeriesError::InvalidConfig)?;
    validate_safe_metadata(&workload).map_err(|_| BenchmarkSeriesError::UnsafeWorkloadMetadata)?;
    let mut roles = Vec::with_capacity(
        usize::from(config.warmups)
            + usize::from(config.measured_samples)
            + usize::from(include_first_run),
    );
    if include_first_run {
        roles.push(SampleRole::FirstRun);
    }
    roles.extend((0..config.warmups).map(|index| SampleRole::Warmup { index }));
    roles.extend((0..config.measured_samples).map(|index| SampleRole::Measured { index }));

    let mut samples = Vec::with_capacity(roles.len());
    let mut stop_reason = None;
    for role in roles {
        if !validate_identity() {
            stop_reason = Some(BenchmarkStopReason::WorkloadChanged);
            break;
        }
        let SampleObservation {
            elapsed,
            measurements,
        } = execute(role);
        let (duration_ns, status) = match elapsed {
            Ok(duration_ns) => (Some(duration_ns), SampleStatus::Succeeded),
            Err(SampleStatus::Cancelled) => (None, SampleStatus::Cancelled),
            Err(SampleStatus::Failed | SampleStatus::Succeeded) => (None, SampleStatus::Failed),
        };
        let mut sample = BenchmarkSample::new(role, duration_ns, status);
        sample.measurements = measurements;
        samples.push(sample);
        stop_reason = match status {
            SampleStatus::Succeeded => None,
            SampleStatus::Failed => Some(BenchmarkStopReason::SampleFailed),
            SampleStatus::Cancelled => Some(BenchmarkStopReason::Cancelled),
        };
        if stop_reason.is_some() {
            break;
        }
    }

    if samples.iter().any(|sample| sample.measurements.is_some()) {
        workload.backend = unanimous_adapter_field(&samples, RunMeasurements::backend);
        workload.device = unanimous_adapter_field(&samples, RunMeasurements::device);
    }
    let record = if samples.is_empty() {
        BenchmarkRecord::new_empty_partial(
            config,
            workload,
            stop_reason.unwrap_or(BenchmarkStopReason::WorkloadChanged),
        )
    } else {
        let mut record = BenchmarkRecord::new(config, workload, samples)
            .expect("run_series constructs a valid ordered sample sequence");
        record.stop_reason = stop_reason;
        record
    };
    Ok(BenchmarkSeriesResult { record })
}

fn unanimous_adapter_field(
    samples: &[BenchmarkSample],
    field: fn(&RunMeasurements) -> Option<&str>,
) -> Option<String> {
    let mut measured = samples
        .iter()
        .filter(|sample| {
            sample.status == SampleStatus::Succeeded
                && matches!(sample.role, SampleRole::Measured { .. })
        })
        .map(|sample| sample.measurements.as_ref().and_then(field));
    let first = measured.next().flatten()?;
    measured
        .all(|identity| identity == Some(first))
        .then(|| first.to_owned())
}

/// Field name and safe explanation for a compatibility warning or mismatch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct CompatibilityReason {
    pub field: String,
    pub message: String,
}

/// Result category for a direct benchmark comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CompatibilityStatus {
    Compatible,
    Incompatible,
    Unknown,
}

/// Field-by-field compatibility result; unknown measurements never become verified compatibility.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompatibilityResult {
    pub status: CompatibilityStatus,
    pub reasons: Vec<CompatibilityReason>,
}

/// Compares workload and protocol metadata without guessing unknown input/backend identity.
pub(crate) fn compare_records(
    left: &BenchmarkRecord,
    right: &BenchmarkRecord,
) -> CompatibilityResult {
    let mut result = CompatibilityResult {
        status: CompatibilityStatus::Compatible,
        reasons: Vec::new(),
    };
    macro_rules! compare_field {
        ($field:literal, $left:expr, $right:expr) => {
            if ($left) != ($right) {
                result.status = CompatibilityStatus::Incompatible;
                result.reasons.push(CompatibilityReason {
                    field: $field.into(),
                    message: "values differ".into(),
                });
            }
        };
    }
    compare_field!("schema_version", left.schema_version, right.schema_version);
    compare_field!(
        "graph_fingerprint",
        left.workload.graph_fingerprint,
        right.workload.graph_fingerprint
    );
    compare_field!(
        "input_metadata_fingerprint",
        left.workload.input_metadata_fingerprint,
        right.workload.input_metadata_fingerprint
    );
    compare_field!(
        "dimensions",
        left.workload.dimensions,
        right.workload.dimensions
    );
    compare_field!("rate", left.workload.rate, right.workload.rate);
    compare_field!("range", left.workload.range, right.workload.range);
    compare_field!(
        "output_fingerprint",
        left.workload.output_fingerprint,
        right.workload.output_fingerprint
    );
    compare_field!(
        "output_codec",
        left.workload.output_codec,
        right.workload.output_codec
    );
    compare_field!("boundary", left.workload.boundary, right.workload.boundary);
    compare_field!(
        "build_mode",
        left.workload.build_mode,
        right.workload.build_mode
    );
    compare_field!("warmups", left.config.warmups, right.config.warmups);
    compare_field!(
        "measured_samples",
        left.config.measured_samples,
        right.config.measured_samples
    );
    compare_field!(
        "first_run_protocol",
        count_role(&left.samples, RoleKind::FirstRun) == 1,
        count_role(&right.samples, RoleKind::FirstRun) == 1
    );
    compare_optional_identity(
        &mut result,
        "identity_confidence",
        left.workload.identity_confidence,
        right.workload.identity_confidence,
    );
    if left.workload.identity_confidence == Some(IdentityConfidence::MetadataOnly)
        && right.workload.identity_confidence == Some(IdentityConfidence::MetadataOnly)
    {
        if result.status == CompatibilityStatus::Compatible {
            result.status = CompatibilityStatus::Unknown;
        }
        result.reasons.push(CompatibilityReason {
            field: "input_content_identity".into(),
            message: "metadata identity does not prove source content equality".into(),
        });
    }
    compare_optional_identity(
        &mut result,
        "backend",
        left.workload.backend.as_deref(),
        right.workload.backend.as_deref(),
    );
    compare_optional_identity(
        &mut result,
        "device",
        left.workload.device.as_deref(),
        right.workload.device.as_deref(),
    );
    for (field, left_known, right_known) in [
        (
            "dimensions",
            left.workload.dimensions.is_some(),
            right.workload.dimensions.is_some(),
        ),
        (
            "rate",
            left.workload.rate.is_some(),
            right.workload.rate.is_some(),
        ),
        (
            "build_mode",
            left.workload.build_mode.is_some(),
            right.workload.build_mode.is_some(),
        ),
    ] {
        if (!left_known || !right_known) && result.status == CompatibilityStatus::Compatible {
            result.status = CompatibilityStatus::Unknown;
            result.reasons.push(CompatibilityReason {
                field: field.into(),
                message: "metadata was not reported".into(),
            });
        }
    }
    if left.is_partial() || right.is_partial() {
        if result.status == CompatibilityStatus::Compatible {
            result.status = CompatibilityStatus::Unknown;
        }
        result.reasons.push(CompatibilityReason {
            field: "series_status".into(),
            message: "one or both benchmark series are partial".into(),
        });
    }
    result
}

fn compare_optional_identity<T: PartialEq>(
    result: &mut CompatibilityResult,
    field: &str,
    left: Option<T>,
    right: Option<T>,
) {
    match (left, right) {
        (Some(left), Some(right)) if left != right => {
            result.status = CompatibilityStatus::Incompatible;
            result.reasons.push(CompatibilityReason {
                field: field.into(),
                message: "values differ".into(),
            });
        }
        (Some(_), Some(_)) => {}
        _ if result.status != CompatibilityStatus::Incompatible => {
            result.status = CompatibilityStatus::Unknown;
            result.reasons.push(CompatibilityReason {
                field: field.into(),
                message: "identity was not reported".into(),
            });
        }
        _ => result.reasons.push(CompatibilityReason {
            field: field.into(),
            message: "identity was not reported".into(),
        }),
    }
}

#[derive(Clone, Copy)]
enum RoleKind {
    FirstRun,
    Warmup,
    Measured,
}

fn count_role(samples: &[BenchmarkSample], role: RoleKind) -> usize {
    samples
        .iter()
        .filter(|sample| {
            matches!(
                (role, sample.role),
                (RoleKind::FirstRun, SampleRole::FirstRun)
                    | (RoleKind::Warmup, SampleRole::Warmup { .. })
                    | (RoleKind::Measured, SampleRole::Measured { .. })
            )
        })
        .count()
}

fn validate_samples(
    config: BenchmarkConfig,
    samples: &[BenchmarkSample],
) -> Result<(), &'static str> {
    let mut phase = 0_u8;
    let mut first_run = false;
    let mut warmup_indices = Vec::new();
    let mut measured_indices = Vec::new();
    for (sample_index, sample) in samples.iter().enumerate() {
        if sample.status != SampleStatus::Succeeded && sample_index + 1 != samples.len() {
            return Err("failed or cancelled sample must be the final invocation");
        }
        match (sample.status, sample.duration_ns) {
            (SampleStatus::Succeeded, Some(_))
            | (SampleStatus::Failed | SampleStatus::Cancelled, None) => {}
            (SampleStatus::Succeeded, None) => {
                return Err("successful benchmark samples require a duration");
            }
            (SampleStatus::Failed | SampleStatus::Cancelled, Some(_)) => {
                return Err("failed or cancelled benchmark samples cannot claim a duration");
            }
        }
        match sample.role {
            SampleRole::FirstRun if !first_run && sample_index == 0 && phase == 0 => {
                first_run = true;
            }
            SampleRole::FirstRun => return Err("series may contain at most one first-run sample"),
            SampleRole::Warmup { index } if phase <= 1 => {
                phase = 1;
                warmup_indices.push(index);
            }
            SampleRole::Warmup { .. } => {
                return Err("warmup samples must precede measured samples");
            }
            SampleRole::Measured { index } => {
                phase = 2;
                measured_indices.push(index);
            }
        }
    }
    validate_indices(&mut warmup_indices, config.warmups, "warmup")?;
    validate_indices(&mut measured_indices, config.measured_samples, "measured")?;
    Ok(())
}

fn validate_indices(indices: &mut [u8], limit: u8, name: &'static str) -> Result<(), &'static str> {
    if indices.len() > usize::from(limit) {
        return Err("record contains more samples than configured");
    }
    if indices
        .iter()
        .enumerate()
        .any(|(expected, actual)| u8::try_from(expected).ok() != Some(*actual))
    {
        return Err(match name {
            "warmup" => "warmup sample indices must be unique and contiguous from zero",
            _ => "measured sample indices must be unique and contiguous from zero",
        });
    }
    Ok(())
}

/// Keeps the newest `limit` records, preserving their existing oldest-to-newest order.
pub(crate) fn retain_latest(records: &mut Vec<BenchmarkRecord>, limit: usize) {
    let remove_count = records.len().saturating_sub(limit);
    records.drain(..remove_count);
}

/// Writes a sanitized JSON record atomically and refuses to replace an existing destination.
pub(crate) fn write_json(destination: &Path, record: &BenchmarkRecord) -> io::Result<()> {
    validate_record(record)?;
    let export = BenchmarkJsonExport {
        schema_version: record.schema_version,
        record_id: &record.record_id,
        config: record.config,
        workload: &record.workload,
        samples: &record.samples,
        statistics: record.statistics(),
        partial: record.is_partial(),
        stop_reason: record.stop_reason,
    };
    write_atomic(destination, &serde_json::to_vec_pretty(&export)?)
}

#[derive(Serialize)]
struct BenchmarkJsonExport<'a> {
    schema_version: u32,
    record_id: &'a str,
    config: BenchmarkConfig,
    workload: &'a WorkloadIdentity,
    samples: &'a [BenchmarkSample],
    statistics: BenchmarkStatistics,
    partial: bool,
    stop_reason: Option<BenchmarkStopReason>,
}

/// Reads a benchmark record and rejects unsupported schemas or unsafe metadata.
pub(crate) fn read_json(source: &Path) -> io::Result<BenchmarkRecord> {
    let mut file = OpenOptions::new().read(true).open(source)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    let record: BenchmarkRecord = serde_json::from_slice(&bytes)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    validate_record(&record)?;
    Ok(record)
}

/// Loads every JSON record in a history directory in record-ID order.
///
/// A missing directory is an empty history. Corrupt JSON, unsafe records, and symlinked history
/// entries are returned as errors so damaged or redirected history is not silently ignored.
pub(crate) fn load_history(directory: &Path) -> io::Result<Vec<BenchmarkRecord>> {
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry?;
        if entry
            .path()
            .extension()
            .is_none_or(|extension| extension != "json")
        {
            continue;
        }
        let file_type = entry.file_type()?;
        if !file_type.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "benchmark history contains a non-regular JSON entry",
            ));
        }
        paths.push(entry.path());
    }
    paths.sort();
    let mut records = paths
        .iter()
        .map(|path| read_json(path))
        .collect::<io::Result<Vec<_>>>()?;
    records.sort_by(|left, right| left.record_id.cmp(&right.record_id));
    Ok(records)
}

/// Appends one sanitized benchmark record and removes records older than `limit`.
///
/// The JSON file is atomically published with a no-overwrite link. Existing corrupt history is
/// reported before the new record is written.
pub(crate) fn append_history(
    directory: &Path,
    record: &BenchmarkRecord,
    limit: usize,
) -> io::Result<()> {
    if limit == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "benchmark history retention limit must be positive",
        ));
    }
    validate_record(record)?;
    let existing = load_history(directory)?;
    if existing
        .iter()
        .any(|existing| existing.record_id == record.record_id)
    {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "benchmark history already contains this record ID",
        ));
    }
    let path = directory.join(format!("{}.json", record.record_id));
    write_json(&path, record)?;
    let records = load_history(directory)?;
    let remove_count = records.len().saturating_sub(limit);
    for expired in records.iter().take(remove_count) {
        let expired_path = directory.join(format!("{}.json", expired.record_id));
        fs::remove_file(expired_path)?;
    }
    Ok(())
}

/// Writes a stable CSV header and one row for every first-run, warmup, and measured sample.
pub(crate) fn write_csv(destination: &Path, record: &BenchmarkRecord) -> io::Result<()> {
    validate_record(record)?;
    let statistics = record.statistics();
    let mut csv = String::from(
        "record_id,schema_version,graph_fingerprint,input_metadata_fingerprint,identity_confidence,dimensions,rate,input_range,output_fingerprint,output_codec,build_mode,backend,device,sample_role,sample_status,duration_ns,measured_sample_count,median_ns,p95_ns,min_ns,max_ns,spread_ns,measurement_boundary,stop_reason\n",
    );
    if record.samples.is_empty() {
        let fields = [
            record.record_id.clone(),
            record.schema_version.to_string(),
            record.workload.graph_fingerprint.clone(),
            record.workload.input_metadata_fingerprint.clone(),
            format!("{:?}", record.workload.identity_confidence).to_ascii_lowercase(),
            record.workload.dimensions.clone().unwrap_or_default(),
            record.workload.rate.clone().unwrap_or_default(),
            record.workload.range.clone(),
            record.workload.output_fingerprint.clone(),
            record.workload.output_codec.clone().unwrap_or_default(),
            record.workload.build_mode.clone().unwrap_or_default(),
            record.workload.backend.clone().unwrap_or_default(),
            record.workload.device.clone().unwrap_or_default(),
            "series_summary".to_owned(),
            "partial".to_owned(),
            String::new(),
            "0".to_owned(),
            "0".to_owned(),
            "0".to_owned(),
            "0".to_owned(),
            "0".to_owned(),
            "0".to_owned(),
            "full_worker_with_output".to_owned(),
            record
                .stop_reason
                .map(|reason| format!("{reason:?}").to_ascii_lowercase())
                .unwrap_or_default(),
        ];
        csv.push_str(
            &fields
                .iter()
                .map(|field| csv_cell(field))
                .collect::<Vec<_>>()
                .join(","),
        );
        csv.push('\n');
    }
    for sample in &record.samples {
        let role = match sample.role {
            SampleRole::FirstRun => "first_run_in_series".to_owned(),
            SampleRole::Warmup { index } => format!("warmup:{index}"),
            SampleRole::Measured { index } => format!("measured:{index}"),
        };
        let fields = [
            record.record_id.clone(),
            record.schema_version.to_string(),
            record.workload.graph_fingerprint.clone(),
            record.workload.input_metadata_fingerprint.clone(),
            format!("{:?}", record.workload.identity_confidence).to_ascii_lowercase(),
            record.workload.dimensions.clone().unwrap_or_default(),
            record.workload.rate.clone().unwrap_or_default(),
            record.workload.range.clone(),
            record.workload.output_fingerprint.clone(),
            record.workload.output_codec.clone().unwrap_or_default(),
            record.workload.build_mode.clone().unwrap_or_default(),
            record.workload.backend.clone().unwrap_or_default(),
            record.workload.device.clone().unwrap_or_default(),
            role,
            format!("{:?}", sample.status).to_ascii_lowercase(),
            sample
                .duration_ns
                .map(|duration| duration.to_string())
                .unwrap_or_default(),
            statistics.sample_count.to_string(),
            statistics.median_ns.to_string(),
            statistics.p95_ns.to_string(),
            statistics.min_ns.to_string(),
            statistics.max_ns.to_string(),
            statistics.spread_ns.to_string(),
            "full_worker_with_output".to_owned(),
            record
                .stop_reason
                .map(|reason| format!("{reason:?}").to_ascii_lowercase())
                .unwrap_or_default(),
        ];
        csv.push_str(
            &fields
                .iter()
                .map(|field| csv_cell(field))
                .collect::<Vec<_>>()
                .join(","),
        );
        csv.push('\n');
    }
    write_atomic(destination, csv.as_bytes())
}

fn validate_record(record: &BenchmarkRecord) -> io::Result<()> {
    if record.schema_version != BENCHMARK_SCHEMA_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported benchmark record schema version",
        ));
    }
    BenchmarkConfig::new(record.config.warmups, record.config.measured_samples)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    if record
        .config
        .frame_range
        .is_some_and(|range| range.workload_label() != record.workload.range)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "benchmark frame range does not match the workload range",
        ));
    }
    validate_record_id(&record.record_id)?;
    if record.samples.is_empty() && record.stop_reason.is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "benchmark record contains no samples or stop reason",
        ));
    }
    validate_samples(record.config, &record.samples)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    validate_stop_reason(record)?;
    validate_safe_metadata(&record.workload)
}

fn validate_record_id(record_id: &str) -> io::Result<()> {
    let parts = record_id.split('-').collect::<Vec<_>>();
    let is_hex = |part: &str, exact_length: usize| {
        part.len() == exact_length
            && part
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    };
    let valid = match parts.as_slice() {
        [timestamp, process_id, counter] => {
            is_hex(timestamp, 32)
                && !process_id.is_empty()
                && process_id.bytes().all(|byte| byte.is_ascii_digit())
                && is_hex(counter, 16)
        }
        _ => false,
    };
    if valid {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "benchmark record ID has an invalid format",
        ))
    }
}

fn validate_stop_reason(record: &BenchmarkRecord) -> io::Result<()> {
    let last_status = record.samples.last().map(|sample| sample.status);
    let valid = match record.stop_reason {
        Some(BenchmarkStopReason::SampleFailed) => last_status == Some(SampleStatus::Failed),
        Some(BenchmarkStopReason::Cancelled) => last_status == Some(SampleStatus::Cancelled),
        Some(BenchmarkStopReason::WorkloadChanged) => {
            last_status.is_none() || last_status == Some(SampleStatus::Succeeded)
        }
        None => !matches!(
            last_status,
            Some(SampleStatus::Failed | SampleStatus::Cancelled)
        ),
    };
    if valid {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "benchmark stop reason does not match the terminal sample status",
        ))
    }
}

fn validate_safe_metadata(workload: &WorkloadIdentity) -> io::Result<()> {
    for (field, value) in [
        (
            "graph_fingerprint",
            Some(workload.graph_fingerprint.as_str()),
        ),
        (
            "input_metadata_fingerprint",
            Some(workload.input_metadata_fingerprint.as_str()),
        ),
        (
            "output_fingerprint",
            Some(workload.output_fingerprint.as_str()),
        ),
        ("dimensions", workload.dimensions.as_deref()),
        ("rate", workload.rate.as_deref()),
        ("range", Some(workload.range.as_str())),
        ("output_codec", workload.output_codec.as_deref()),
        ("build_mode", workload.build_mode.as_deref()),
        ("backend", workload.backend.as_deref()),
        ("device", workload.device.as_deref()),
    ] {
        let Some(value) = value else {
            continue;
        };
        let safe = if field == "device" {
            safe_adapter_device_name(value)
        } else {
            !value.is_empty()
                && value.len() <= 128
                && value.bytes().all(|byte| {
                    byte.is_ascii_alphanumeric() || value_field_separators(field).contains(&byte)
                })
        };
        if !safe {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "benchmark metadata contains unsafe or oversized values",
            ));
        }
    }
    Ok(())
}

fn value_field_separators(field: &str) -> &'static [u8] {
    match field {
        "dimensions" => b"x",
        "rate" => b"/",
        _ => b"_-",
    }
}

fn csv_cell(value: &str) -> String {
    if value.contains([',', '"', '\r', '\n']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_owned()
    }
}

fn write_atomic(destination: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let staging = create_staging_path(
        parent,
        destination.file_name().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "export destination must include a file name",
            )
        })?,
    )?;
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&staging)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::hard_link(&staging, destination)?;
        Ok(())
    })();
    let cleanup = fs::remove_file(staging);
    match (result, cleanup) {
        (Err(error), _) => Err(error),
        (Ok(()), Err(error)) => Err(error),
        (Ok(()), Ok(())) => Ok(()),
    }
}

fn create_staging_path(parent: &Path, file_name: &std::ffi::OsStr) -> io::Result<PathBuf> {
    for _ in 0..100 {
        let id = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut name = std::ffi::OsString::from(".");
        name.push(file_name);
        name.push(format!(".mforge-{}-{id}.tmp", std::process::id()));
        let path = parent.join(name);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => {
                drop(file);
                return Ok(path);
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not reserve an export staging file",
    ))
}

#[cfg(test)]
mod adapter_identity_tests {
    use super::*;
    use motionforge::graph::GraphAdapterIdentity;

    fn measurements(backend: &str, device: &str) -> RunMeasurements {
        let mut metrics = RunMeasurements::default();
        metrics.observe_adapter(Some(GraphAdapterIdentity {
            backend: backend.into(),
            device: device.into(),
        }));
        metrics
    }

    #[test]
    fn benchmark_adapter_identity_uses_unanimous_successful_measured_samples() {
        let run = |second: Option<RunMeasurements>| {
            run_series_with_measurements(
                BenchmarkConfig::new(1, 2).unwrap(),
                WorkloadIdentity::test_fixture(),
                false,
                |role| SampleObservation {
                    elapsed: Ok(10),
                    measurements: match role {
                        SampleRole::Warmup { .. } => Some(measurements("Vulkan", "Warmup GPU")),
                        SampleRole::Measured { index: 0 } => {
                            Some(measurements("Metal", "Apple M1 Pro"))
                        }
                        _ => second.clone(),
                    },
                },
                || true,
            )
            .unwrap()
            .record
            .workload
        };
        let agreed = run(Some(measurements("Metal", "Apple M1 Pro")));
        assert_eq!(agreed.backend.as_deref(), Some("Metal"));
        assert_eq!(agreed.device.as_deref(), Some("Apple M1 Pro"));
        let changed_device = run(Some(measurements("Metal", "Apple M2 Pro")));
        assert_eq!(changed_device.backend.as_deref(), Some("Metal"));
        assert_eq!(changed_device.device, None);
        let missing_sample = run(None);
        assert_eq!(missing_sample.backend, None);
        assert_eq!(missing_sample.device, None);
        let unsafe_name = run(Some(measurements("Metal", "/private/device")));
        assert_eq!(unsafe_name.backend.as_deref(), Some("Metal"));
        assert_eq!(unsafe_name.device, None);
    }

    #[test]
    fn benchmark_adapter_identity_stays_unknown_without_a_successful_measured_sample() {
        let record = run_series_with_measurements(
            BenchmarkConfig::new(0, 1).unwrap(),
            WorkloadIdentity::test_fixture(),
            true,
            |role| SampleObservation {
                elapsed: match role {
                    SampleRole::FirstRun => Ok(10),
                    _ => Err(SampleStatus::Failed),
                },
                measurements: Some(measurements("Metal", "Apple M1 Pro")),
            },
            || true,
        )
        .unwrap()
        .record;
        assert_eq!(record.workload.backend, None);
        assert_eq!(record.workload.device, None);
    }
}
