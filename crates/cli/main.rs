//! Command line front end for MotionForge.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs::{self, File, OpenOptions},
    io::{IsTerminal, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
};

mod args;
mod artifact_file;
mod benchmark;
#[cfg(test)]
mod benchmark_contract_tests;
#[cfg(test)]
mod benchmark_history_contract_tests;
mod categorical_matte;
#[cfg(test)]
mod categorical_viewer_contract_tests;
mod editor_state;
mod exr_scalar_cli;
mod filter_catalogue;
mod filtergraph;
mod graph_args;
mod graph_build;
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "Graph document inspection APIs are exercised by module tests and retained for CLI graph tooling."
    )
)]
mod graph_document;
mod graph_explain;
mod graph_request;
mod headless_progress;
mod keyframes;
#[cfg(test)]
mod lens_flare_contract_tests;
mod object_marker_artifact;
#[cfg(feature = "onnx")]
mod onnx_cli;
mod output_replacement;
mod panorama_output;
#[cfg(test)]
mod preview_dependency_cache_contract_tests;
mod preview_proxy;
#[cfg(test)]
mod preview_proxy_contract_tests;
mod preview_renderer;
#[cfg(test)]
#[path = "preview_result_cache_contract_tests.rs"]
mod preview_result_cache_contract_tests;
mod preview_roi;
#[cfg(test)]
mod preview_roi_execution_contract_tests;
mod quick_commands;
mod run_output;
mod run_report;
#[cfg(feature = "scientific")]
mod scientific_cli;
mod tui;
mod ui_state;
#[cfg(test)]
mod viewer_animation_contract_tests;

use args::{
    Cli, Command, EffectArgs, GraphCli, has_graph_options, has_subcommand,
    normalize_graph_option_tokens,
};
use clap::{CommandFactory, Parser};
use filtergraph::{FilterGraph, FilterOperation};
use graph_build::{
    BlendMatteBinding, GraphBuildError, ObjectMarkerBufferKind, ObjectMarkerBufferOutput,
    PanoramaLayoutOutput, PreviewGraphInput, RenderGraphBuild, build_render_graph_with_options,
    validate_executable_graph,
};
use graph_document::{GraphDocument, NodeId};
use headless_progress::{HeadlessProgress, RenderPhase, RenderProgress};
use keyframes::{AnimationSet, LENS_FLARE_SOURCE_X_PARAM_ID, LENS_FLARE_SOURCE_Y_PARAM_ID};
use motionforge::advanced::EffectChain;
use motionforge::effects::{GaussianBlurEffect, SobelEffect};
use motionforge::graph::{
    Executor, GraphParameterId, GraphParameterSnapshot, GraphParameterType, GraphParameterUpdate,
    GraphParameterValue, GraphPreviewCache, GraphPreviewGeometry, GraphPreviewRequest,
    OutputBinding, OutputResource, RenderGraph,
};
use motionforge::io::{
    CachePaths, Error, FrameEnvelope, FramePayload, FrameRate, FrameRateSpec, FrameSequence,
    FrameStream, Input, Output, PackedImage, PixelFormat as IoPixelFormat, SequenceFormat,
    VideoCodec, read_still_rgba8,
};
use motionforge::prelude::{
    AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, ImageBuffer, Result, Timestamp,
};
use motionforge::wgpu::WgpuBackend;
use motionforge::{
    CancellationToken, GraphOutputBatch, GraphOutputValue, GraphOutputs, GraphSession,
    GraphSessionInput, KnownPayloadBudget, OutputReadbackRegion, Roi,
};
use run_output::{RunOutput, RunOutputGroup};
use run_report::{GraphSummary, HostStage, RunErrorCode, RunMeasurements, RunReport, RunStatus};
use sha2::{Digest, Sha256};

impl From<GraphBuildError> for Error {
    fn from(error: GraphBuildError) -> Self {
        Self::InvalidArgument(error.to_string())
    }
}

const PREVIEW_STILL_SOURCE_CACHE_LIMIT_BYTES: usize = 64 * 1024 * 1024;
const PREVIEW_VIDEO_FRAME_CACHE_LIMIT_BYTES: usize = 64 * 1024 * 1024;
static PREVIEW_SNAPSHOT_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Default)]
enum AudioRoute<'a> {
    #[default]
    Primary,
    None,
    Named(&'a str),
    Mix(&'a str),
}

enum AudioJob {
    Copy(PathBuf),
    Mix(Vec<PathBuf>),
}

struct RunControl<'a> {
    cancellation: Option<&'a CancellationToken>,
    report: &'a mut dyn FnMut(RenderProgress),
    measurements: Option<&'a mut RunMeasurements>,
    frame_range: Option<benchmark::BenchmarkFrameRange>,
    staged_output: bool,
    input_policies: &'a [String],
    audio: AudioRoute<'a>,
}

enum OutputWriterCollection {
    Single(Box<RunOutput>),
    Multiple(RunOutputGroup),
}

struct GraphOutputWriters<'a> {
    mapping: Vec<(String, String)>,
    outputs: OutputWriterCollection,
    layouts: Vec<PanoramaLayoutOutput>,
    measurements: Option<&'a mut RunMeasurements>,
}

impl GraphOutputWriters<'_> {
    fn new(
        labels: Vec<String>,
        outputs: Vec<Output>,
        staged: bool,
        timed_video_end: Option<f64>,
        copy_audio: bool,
    ) -> Result<Self> {
        if labels.is_empty() || labels.len() != outputs.len() {
            return Err(Error::InvalidArgument(
                "mapped image outputs and destinations must have the same non-zero count".into(),
            ));
        }
        let mapping = labels
            .into_iter()
            .enumerate()
            .map(|(index, label)| {
                let binding = if outputs.len() == 1 {
                    "output".to_owned()
                } else {
                    format!("mforge-output-{index:04}")
                };
                (label, binding)
            })
            .collect::<Vec<_>>();
        let outputs = if outputs.len() == 1 {
            let output = outputs.into_iter().next().expect("one output exists");
            OutputWriterCollection::Single(Box::new(if matches!(output, Output::VideoVfr { .. }) {
                match timed_video_end {
                    Some(end) => RunOutput::staged_timed(output, end)?,
                    None => RunOutput::staged_timed_with_deferred_end(output)?,
                }
            } else if copy_audio {
                RunOutput::staged_for_audio_copy(output)?
            } else if staged {
                RunOutput::staged(output)?
            } else {
                RunOutput::shared_sequence(output)?
            }))
        } else if staged {
            OutputWriterCollection::Multiple(RunOutputGroup::staged_for_graph(
                outputs,
                timed_video_end,
                copy_audio,
            )?)
        } else {
            return Err(Error::InvalidArgument(
                "multiple mapped outputs require staged publication".into(),
            ));
        };
        Ok(Self {
            mapping,
            outputs,
            layouts: Vec::new(),
            measurements: None,
        })
    }

    fn graph_outputs(
        &mut self,
        graph: &FilterGraph,
        output_textures: &HashMap<String, motionforge::TextureId>,
        panorama_layouts: &[PanoramaLayoutOutput],
    ) -> Result<GraphOutputs> {
        let labels = self
            .mapping
            .iter()
            .map(|(label, _)| label.clone())
            .collect::<Vec<_>>();
        let single_binding = if self.mapping.len() == 1 {
            "output"
        } else {
            "mforge-output"
        };
        let (outputs, mapping, layouts) = graph_outputs_for_mapped_textures(
            graph,
            &labels,
            single_binding,
            output_textures,
            panorama_layouts,
        )?;
        self.mapping = mapping;
        self.layouts = layouts;
        Ok(outputs)
    }

    fn write_batch(
        &mut self,
        batch: GraphOutputBatch,
        progress: &mut RenderProgress,
        report: &mut dyn FnMut(RenderProgress),
    ) -> Result<()> {
        self.observe_batch(&batch);
        let started = self.measurements.is_some().then(std::time::Instant::now);
        let result = self.write_batch_payload(batch);
        if let Some((measurements, started)) = self.measurements.as_mut().zip(started) {
            measurements.record(HostStage::Encode, started.elapsed());
        }
        result?;
        progress.completed_frames += 1;
        report(*progress);
        Ok(())
    }

    fn observe_batch(&mut self, batch: &GraphOutputBatch) {
        if let Some(measurements) = &mut self.measurements {
            measurements.observe_batch(&batch.report);
            measurements.observe_frame(batch.descriptor.index, batch.descriptor.timestamp.0);
        }
    }

    fn use_sequence_ordinal_clock(&mut self) {
        match &mut self.outputs {
            OutputWriterCollection::Single(writer) => writer.use_sequence_ordinal_clock(),
            OutputWriterCollection::Multiple(writers) => writers.use_sequence_ordinal_clock(),
        }
    }

    fn set_timed_end(&mut self, end_seconds: f64) -> Result<()> {
        match &mut self.outputs {
            OutputWriterCollection::Single(writer) => writer.set_timed_end(end_seconds),
            OutputWriterCollection::Multiple(writers) => writers.set_timed_end(end_seconds),
        }
    }

    fn write_batch_payload(&mut self, batch: GraphOutputBatch) -> Result<()> {
        panorama_output::validate_layout_batch(&batch, &self.layouts)
            .map_err(Error::InvalidArgument)?;
        let frame_index = batch.descriptor.index;
        let timestamp = batch.descriptor.timestamp.0;
        let color = batch.descriptor.color;
        let mut batch_outputs = batch.outputs;
        for (index, (label, binding)) in self.mapping.iter().enumerate() {
            let output_index = batch_outputs
                .iter()
                .position(|output| output.name == *binding)
                .ok_or_else(|| {
                    Error::InvalidArgument(format!("graph session omitted mapped output {label:?}"))
                })?;
            let output = batch_outputs.remove(output_index);
            let GraphOutputValue::Texture { descriptor, pixels } = output.value else {
                return Err(Error::InvalidArgument(format!(
                    "mapped image output {label:?} was not a texture"
                )));
            };
            let image = PackedImage::rgba8(
                descriptor.extent.width,
                descriptor.extent.height,
                pixels,
                color,
            )?;
            let frame = FrameEnvelope::new(frame_index, timestamp, FramePayload::Packed(image))?;
            match &mut self.outputs {
                OutputWriterCollection::Single(writer) => writer.write_owned(frame)?,
                OutputWriterCollection::Multiple(writers) => writers.write_owned(index, frame)?,
            }
        }
        Ok(())
    }

    fn write_frame(&mut self, index: usize, frame: &FrameEnvelope) -> Result<()> {
        match &mut self.outputs {
            OutputWriterCollection::Single(writer) if index == 0 => writer.write(frame),
            OutputWriterCollection::Single(_) => Err(Error::InvalidArgument(
                "mapped output index is invalid".into(),
            )),
            OutputWriterCollection::Multiple(writers) => writers.write(index, frame),
        }
    }

    fn finish_and_publish(&mut self, cancellation: Option<&CancellationToken>) -> Result<()> {
        match &mut self.outputs {
            OutputWriterCollection::Single(writer) => writer.finish_and_publish(),
            OutputWriterCollection::Multiple(writers) => {
                writers.finish_and_publish(cancellation, |_| Ok(()))
            }
        }
    }

    fn finish_and_publish_audio(
        &mut self,
        job: &AudioJob,
        window: motionforge::io::AudioCopyWindow,
        cancellation: Option<&CancellationToken>,
    ) -> Result<()> {
        match &mut self.outputs {
            OutputWriterCollection::Single(writer) => match job {
                AudioJob::Copy(source) => {
                    writer.finish_and_publish_audio(source, window, cancellation)
                }
                AudioJob::Mix(sources) => {
                    writer.finish_and_publish_mixed_audio(sources, window, cancellation)
                }
            },
            OutputWriterCollection::Multiple(writers) => {
                writers.finish_and_publish(cancellation, |writer| match job {
                    AudioJob::Copy(source) => writer.stage_audio(source, window, cancellation),
                    AudioJob::Mix(sources) => {
                        writer.stage_mixed_audio(sources, window, cancellation)
                    }
                })
            }
        }
    }
}

/// Executes a TUI graph with the CLI production runner and an atomically published output.
#[cfg(test)]
pub(crate) fn run_tui_graph(
    graph: FilterGraph,
    output: Output,
    cancellation: CancellationToken,
    animation_document: Option<(Vec<NodeId>, AnimationSet)>,
    mut report: impl FnMut(RenderProgress),
) -> std::result::Result<(), Error> {
    run_graph_with_control(
        graph,
        "25/1",
        output,
        None,
        None,
        RunControl {
            cancellation: Some(&cancellation),
            report: &mut report,
            measurements: None,
            frame_range: None,
            staged_output: true,
            input_policies: &[],
            audio: AudioRoute::Primary,
        },
        animation_document,
    )
}

pub(crate) fn run_tui_graph_outputs(
    graph: FilterGraph,
    outputs: Vec<(String, Output)>,
    cancellation: CancellationToken,
    animation_document: Option<(Vec<NodeId>, AnimationSet)>,
    measurements: Option<&mut RunMeasurements>,
    frame_range: Option<benchmark::BenchmarkFrameRange>,
    mut report: impl FnMut(RenderProgress),
) -> std::result::Result<(), Error> {
    run_graph_with_outputs_control(
        graph,
        "25/1",
        outputs,
        None,
        None,
        RunControl {
            cancellation: Some(&cancellation),
            report: &mut report,
            measurements,
            frame_range,
            staged_output: true,
            input_policies: &[],
            audio: AudioRoute::Primary,
        },
        animation_document,
    )
}

/// One readback from the currently selected graph output.
#[derive(Clone, Debug)]
pub(crate) struct PreviewFrame {
    pub output_label: String,
    pub width: u32,
    pub height: u32,
    pub frame_index: u64,
    pub timestamp_seconds: f64,
    pub region: Option<Roi>,
    pub quality: PreviewQuality,
    pub pixels: Vec<u8>,
    pub elapsed: std::time::Duration,
    pub timings: PreviewTimings,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PreviewQuality {
    #[default]
    Full,
    Half,
}

impl PreviewQuality {
    fn label(self) -> &'static str {
        match self {
            Self::Full => "Full",
            Self::Half => "Half",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PreviewReadback {
    region: Option<Roi>,
    quality: PreviewQuality,
}

impl PreviewReadback {
    fn localize(
        self,
        graph: &FilterGraph,
        frame: &FrameDesc,
        animated: bool,
    ) -> Option<preview_roi::LocalizedRoi> {
        let region = self.region?;
        if animated || self.quality != PreviewQuality::Full {
            return None;
        }
        preview_roi::plan(graph, frame, region)
    }

    fn graph_input(self, localized: Option<preview_roi::LocalizedRoi>) -> PreviewGraphInput {
        match (self.quality, localized) {
            (PreviewQuality::Half, _) => PreviewGraphInput::Half,
            (PreviewQuality::Full, Some(localized)) => PreviewGraphInput::Region(localized.crop),
            (PreviewQuality::Full, None) => PreviewGraphInput::Original,
        }
    }

    fn session_region(self, localized: Option<preview_roi::LocalizedRoi>) -> Option<Roi> {
        localized.map(|plan| plan.readback).or(self.region)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PreviewRequest {
    pub cache_eligible: bool,
    pub quality: PreviewQuality,
    pub region: Option<Roi>,
    pub frame_index: u64,
    pub animation_document: Option<(Vec<NodeId>, AnimationSet)>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PreviewTimings {
    pub input_setup: Option<std::time::Duration>,
    pub input_sync: Option<std::time::Duration>,
    pub graph_build: Option<std::time::Duration>,
    pub session_setup: Option<std::time::Duration>,
    pub submit_readback: Option<std::time::Duration>,
    pub output_finalization: Option<std::time::Duration>,
    pub combined_still_render: Option<std::time::Duration>,
    pub source_snapshot_read: Option<std::time::Duration>,
    pub source_metadata_check: Option<std::time::Duration>,
    pub source_cache_compare: Option<std::time::Duration>,
    pub source_snapshot_stage: Option<std::time::Duration>,
    pub source_decode: Option<std::time::Duration>,
    pub source_cache_hit: Option<bool>,
    pub source_cache_retained_bytes: Option<usize>,
    pub result_cache_hit: Option<bool>,
    pub result_cache_lookup: Option<std::time::Duration>,
    pub result_cache_retained_bytes: Option<usize>,
    pub region_processing_extent: Option<(u32, u32)>,
}

const PREVIEW_RESULT_CACHE_LIMIT_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const PREVIEW_RESULT_CACHE_LIMIT_ENTRIES: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PreviewResultKey {
    selected_graph: String,
    readback: PreviewReadback,
    pub output_label: String,
    pub source_path: PathBuf,
    pub source_sha256: [u8; 32],
}

impl PreviewResultKey {
    pub(crate) fn new(
        selected_graph: String,
        readback: PreviewReadback,
        output_label: String,
        source_path: PathBuf,
        source_sha256: [u8; 32],
    ) -> Self {
        Self {
            selected_graph,
            readback,
            output_label,
            source_path,
            source_sha256,
        }
    }

    fn retained_bytes(&self) -> Option<usize> {
        self.selected_graph
            .len()
            .checked_add(std::mem::size_of::<PreviewReadback>())?
            .checked_add(self.output_label.len())?
            .checked_add(self.source_path.to_string_lossy().len())?
            .checked_add(self.source_sha256.len())
    }
}

#[derive(Debug)]
pub(crate) struct PreviewResultCache {
    entries: GraphPreviewCache<PreviewResultKey, PreviewFrame>,
}

impl Default for PreviewResultCache {
    fn default() -> Self {
        Self::with_byte_limit(PREVIEW_RESULT_CACHE_LIMIT_BYTES)
    }
}

impl PreviewResultCache {
    fn with_byte_limit(byte_limit: usize) -> Self {
        Self::with_limits(byte_limit, PREVIEW_RESULT_CACHE_LIMIT_ENTRIES)
    }

    pub(crate) fn with_limits(byte_limit: usize, entry_limit: usize) -> Self {
        Self {
            entries: GraphPreviewCache::new(byte_limit, entry_limit),
        }
    }

    fn retained_bytes(&self) -> usize {
        self.entries.retained_bytes()
    }

    #[cfg(test)]
    fn entry_count(&self) -> usize {
        self.entries.len()
    }

    fn get_or_render_if(
        &mut self,
        eligible: bool,
        key: PreviewResultKey,
        render: impl FnOnce() -> std::result::Result<PreviewFrame, String>,
    ) -> std::result::Result<(PreviewFrame, bool), String> {
        let lookup_started = std::time::Instant::now();
        if !eligible {
            return render().map(|frame| (frame, false));
        }

        if let Some((cached, retained_bytes)) = self.entries.get(&key) {
            let mut frame = cached.clone();
            let lookup = lookup_started.elapsed();
            frame.elapsed = lookup;
            frame.timings = PreviewTimings {
                result_cache_hit: Some(true),
                result_cache_lookup: Some(lookup),
                result_cache_retained_bytes: Some(retained_bytes),
                ..PreviewTimings::default()
            };
            return Ok((frame, true));
        }

        if self.entries.oldest_key().is_some_and(|previous| {
            previous.source_path != key.source_path || previous.source_sha256 != key.source_sha256
        }) {
            self.entries.clear();
        }

        let lookup = lookup_started.elapsed();
        let mut frame = render()?;
        let retained_bytes = key
            .retained_bytes()
            .and_then(|bytes| bytes.checked_add(frame.pixels.len()));
        let cached_bytes = retained_bytes.filter(|&bytes| self.entries.can_store(bytes));
        if let Some(bytes) = cached_bytes {
            self.entries.insert(key, frame.clone(), bytes);
        }
        frame.timings.result_cache_hit = Some(false);
        frame.timings.result_cache_lookup = Some(lookup);
        frame.timings.result_cache_retained_bytes = Some(cached_bytes.unwrap_or(0));
        Ok((frame, false))
    }
}

#[derive(Debug)]
pub(crate) struct PreviewStillSourceCache {
    entry: Option<PreviewStillSourceCacheEntry>,
    byte_limit: usize,
    video_worker: Option<VideoPreviewWorker>,
}

#[derive(Debug)]
struct PreviewStillSourceCacheEntry {
    encoded_png: Vec<u8>,
    decoded_frame: Arc<FrameEnvelope>,
    retained_bytes: usize,
}

impl Default for PreviewStillSourceCache {
    fn default() -> Self {
        Self {
            entry: None,
            byte_limit: PREVIEW_STILL_SOURCE_CACHE_LIMIT_BYTES,
            video_worker: None,
        }
    }
}

impl PreviewStillSourceCache {
    #[cfg(test)]
    fn with_byte_limit(byte_limit: usize) -> Self {
        Self {
            entry: None,
            byte_limit,
            video_worker: None,
        }
    }

    fn retained_bytes(&self) -> usize {
        self.entry.as_ref().map_or(0, |entry| entry.retained_bytes)
            + self
                .video_worker
                .as_ref()
                .map_or(0, |worker| worker.stats.retained_bytes)
    }

    fn video_frame(
        &mut self,
        path: &str,
        ordinal: u64,
    ) -> std::result::Result<Option<Arc<FrameEnvelope>>, String> {
        self.entry = None;
        if self.video_worker.is_none() {
            let byte_limit = self.byte_limit.min(PREVIEW_VIDEO_FRAME_CACHE_LIMIT_BYTES);
            self.video_worker = Some(VideoPreviewWorker::start(byte_limit)?);
        }
        let worker = self
            .video_worker
            .as_mut()
            .expect("video worker initialized");
        let response = worker.request(path, ordinal);
        match response {
            Some(result) => result,
            None => {
                self.video_worker = None;
                Err("video preview decoder worker stopped".into())
            }
        }
    }
}

type VideoPreviewResult = std::result::Result<Option<Arc<FrameEnvelope>>, String>;

#[derive(Clone, Copy, Debug, Default)]
struct VideoPreviewStats {
    #[cfg(test)]
    decoded_frames: u64,
    #[cfg(test)]
    hits: u64,
    #[cfg(test)]
    reopens: u64,
    retained_bytes: usize,
}

#[derive(Debug)]
struct VideoPreviewWorker {
    requests: Option<mpsc::Sender<(String, u64)>>,
    responses: mpsc::Receiver<(VideoPreviewResult, VideoPreviewStats)>,
    handle: Option<thread::JoinHandle<()>>,
    stats: VideoPreviewStats,
}

impl VideoPreviewWorker {
    fn start(byte_limit: usize) -> std::result::Result<Self, String> {
        let (requests, request_rx) = mpsc::channel::<(String, u64)>();
        let (response_tx, responses) = mpsc::channel();
        let handle = thread::Builder::new()
            .name("mforge-video-preview".into())
            .spawn(move || {
                let mut cursor = VideoPreviewCursorCache::with_byte_limit(byte_limit);
                while let Ok((path, ordinal)) = request_rx.recv() {
                    let result = cursor.frame_at(&path, ordinal);
                    if response_tx.send((result, cursor.stats())).is_err() {
                        break;
                    }
                }
            })
            .map_err(|error| format!("failed to start video preview decoder: {error}"))?;
        Ok(Self {
            requests: Some(requests),
            responses,
            handle: Some(handle),
            stats: VideoPreviewStats::default(),
        })
    }

    fn request(&mut self, path: &str, ordinal: u64) -> Option<VideoPreviewResult> {
        self.requests
            .as_ref()?
            .send((path.to_owned(), ordinal))
            .ok()?;
        let (result, stats) = self.responses.recv().ok()?;
        self.stats = stats;
        Some(result)
    }
}

impl Drop for VideoPreviewWorker {
    fn drop(&mut self) {
        drop(self.requests.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VideoPreviewSourceIdentity {
    canonical_path: PathBuf,
    size_bytes: u64,
    modified: std::time::SystemTime,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
}

impl VideoPreviewSourceIdentity {
    fn from_path(path: &str) -> Option<Self> {
        let canonical_path = std::path::Path::new(path).canonicalize().ok()?;
        let metadata = fs::metadata(&canonical_path).ok()?;
        if !metadata.is_file() {
            return None;
        }
        let modified = metadata.modified().ok()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Some(Self {
                canonical_path,
                size_bytes: metadata.len(),
                modified,
                device: metadata.dev(),
                inode: metadata.ino(),
            })
        }
        #[cfg(not(unix))]
        {
            let _ = (canonical_path, metadata, modified);
            None
        }
    }
}

struct VideoPreviewFrameCursor {
    identity: VideoPreviewSourceIdentity,
    stream: FrameSequence,
    next_index: u64,
    frames: VecDeque<CachedVideoPreviewFrame>,
    retained_bytes: usize,
}

impl VideoPreviewFrameCursor {
    fn retain_frame(
        &mut self,
        frame: FrameEnvelope,
        byte_limit: usize,
    ) -> std::result::Result<Arc<FrameEnvelope>, String> {
        let retained_bytes = frame
            .packed()
            .map_err(|error| error.to_string())?
            .pixels
            .len();
        let frame = Arc::new(frame);
        if retained_bytes <= byte_limit {
            while self.retained_bytes.saturating_add(retained_bytes) > byte_limit {
                let Some(evicted) = self.frames.pop_front() else {
                    break;
                };
                self.retained_bytes = self.retained_bytes.saturating_sub(evicted.retained_bytes);
            }
            self.retained_bytes = self.retained_bytes.saturating_add(retained_bytes);
            self.frames.push_back(CachedVideoPreviewFrame {
                ordinal: frame.index,
                frame: Arc::clone(&frame),
                retained_bytes,
            });
        }
        Ok(frame)
    }
}

struct CachedVideoPreviewFrame {
    ordinal: u64,
    frame: Arc<FrameEnvelope>,
    retained_bytes: usize,
}

pub(crate) struct VideoPreviewCursorCache {
    cursor: Option<VideoPreviewFrameCursor>,
    byte_limit: usize,
    decoded_frame_count: u64,
    cache_hits: u64,
    reopen_count: u64,
}

impl VideoPreviewCursorCache {
    fn with_byte_limit(byte_limit: usize) -> Self {
        Self {
            cursor: None,
            byte_limit,
            decoded_frame_count: 0,
            cache_hits: 0,
            reopen_count: 0,
        }
    }

    fn frame_at(
        &mut self,
        path: &str,
        ordinal: u64,
    ) -> std::result::Result<Option<Arc<FrameEnvelope>>, String> {
        self.frame_at_with_identity(path, ordinal, VideoPreviewSourceIdentity::from_path(path))
    }

    fn frame_at_with_identity(
        &mut self,
        path: &str,
        ordinal: u64,
        identity: Option<VideoPreviewSourceIdentity>,
    ) -> std::result::Result<Option<Arc<FrameEnvelope>>, String> {
        let Some(identity) = identity else {
            self.cursor = None;
            return self.decode_without_reuse(path, ordinal);
        };

        if self
            .cursor
            .as_ref()
            .is_some_and(|cursor| cursor.identity != identity)
        {
            self.cursor = None;
            self.reopen_count = self.reopen_count.saturating_add(1);
        }

        let cached_index = self.cursor.as_ref().and_then(|cursor| {
            cursor
                .frames
                .iter()
                .position(|frame| frame.ordinal == ordinal)
        });
        if let Some(index) = cached_index {
            let cursor = self.cursor.as_mut().expect("cursor has cached frame");
            let frame = cursor
                .frames
                .remove(index)
                .expect("located cached preview frame");
            let output = Arc::clone(&frame.frame);
            cursor.frames.push_back(frame);
            self.cache_hits = self.cache_hits.saturating_add(1);
            return Ok(Some(output));
        }
        if let Some(cursor) = self.cursor.as_mut()
            && ordinal < cursor.next_index
        {
            if ordinal != 0
                && let Ok(Some((frame, decoded_count))) =
                    cursor.stream.try_seek_observed_frame(ordinal)
            {
                if VideoPreviewSourceIdentity::from_path(path).as_ref() != Some(&identity) {
                    self.cursor = None;
                    self.reopen_count = self.reopen_count.saturating_add(1);
                    return self.decode_without_reuse(path, ordinal);
                }
                cursor.next_index = frame.index.checked_add(1).ok_or_else(|| {
                    format!("video preview frame index overflow for input {path:?}")
                })?;
                self.decoded_frame_count = self.decoded_frame_count.saturating_add(decoded_count);
                return cursor.retain_frame(frame, self.byte_limit).map(Some);
            }
            self.cursor = None;
            self.reopen_count = self.reopen_count.saturating_add(1);
        }

        if self.cursor.is_none() {
            self.cursor = Some(Self::open_cursor(path, identity)?);
        }

        let cursor = self.cursor.as_mut().expect("cursor opened above");
        loop {
            let frame = match cursor.stream.next_envelope() {
                Ok(Some(frame)) => frame,
                Ok(None) => return Ok(None),
                Err(error) => {
                    self.cursor = None;
                    return Err(format!("failed to decode preview input {path:?}: {error}"));
                }
            };
            if frame.index != cursor.next_index {
                let expected = cursor.next_index;
                self.cursor = None;
                return Err(format!(
                    "video preview decoder returned frame index {}, expected {expected} for input {path:?}",
                    frame.index
                ));
            }
            let Some(next_index) = frame.index.checked_add(1) else {
                self.cursor = None;
                return Err(format!(
                    "video preview frame index overflow for input {path:?}"
                ));
            };
            cursor.next_index = next_index;
            self.decoded_frame_count = self.decoded_frame_count.saturating_add(1);
            let frame = cursor.retain_frame(frame, self.byte_limit)?;
            if frame.index == ordinal {
                return Ok(Some(frame));
            }
        }
    }

    fn open_cursor(
        path: &str,
        identity: VideoPreviewSourceIdentity,
    ) -> std::result::Result<VideoPreviewFrameCursor, String> {
        let mut stream = FrameSequence::open_with_format(
            Input::video(&identity.canonical_path),
            IoPixelFormat::Rgba8,
            None,
        )
        .map_err(|error| format!("failed to open video preview input {path:?}: {error}"))?;
        stream.enable_video_ordinal_index();
        Ok(VideoPreviewFrameCursor {
            identity,
            stream,
            next_index: 0,
            frames: VecDeque::new(),
            retained_bytes: 0,
        })
    }

    fn decode_without_reuse(&mut self, path: &str, ordinal: u64) -> VideoPreviewResult {
        let mut stream =
            FrameSequence::open_with_format(Input::video(path), IoPixelFormat::Rgba8, None)
                .map_err(|error| format!("failed to open video preview input {path:?}: {error}"))?;
        for decoded_index in 0..=ordinal {
            let Some(frame) = stream
                .next_envelope()
                .map_err(|error| format!("failed to decode preview input {path:?}: {error}"))?
            else {
                return Ok(None);
            };
            if frame.index != decoded_index {
                return Err(format!(
                    "video preview decoder returned frame index {}, expected {decoded_index} for input {path:?}",
                    frame.index
                ));
            }
            self.decoded_frame_count = self.decoded_frame_count.saturating_add(1);
            if frame.index == ordinal {
                return Ok(Some(Arc::new(frame)));
            }
        }
        unreachable!("inclusive ordinal loop returns the requested frame or errors at EOF")
    }

    #[cfg(test)]
    fn decoded_frame_count(&self) -> u64 {
        self.decoded_frame_count
    }

    #[cfg(test)]
    fn cache_hits(&self) -> u64 {
        self.cache_hits
    }

    #[cfg(test)]
    fn reopen_count(&self) -> u64 {
        self.reopen_count
    }

    fn retained_bytes(&self) -> usize {
        self.cursor
            .as_ref()
            .map_or(0, |cursor| cursor.retained_bytes)
    }

    fn stats(&self) -> VideoPreviewStats {
        VideoPreviewStats {
            #[cfg(test)]
            decoded_frames: self.decoded_frame_count(),
            #[cfg(test)]
            hits: self.cache_hits(),
            #[cfg(test)]
            reopens: self.reopen_count(),
            retained_bytes: self.retained_bytes(),
        }
    }
}

#[derive(Clone)]
struct PreparedStillPreviewSource {
    frame: Arc<FrameEnvelope>,
    canonical_path: PathBuf,
    encoded_sha256: [u8; 32],
    metadata_check: std::time::Duration,
    snapshot_read: std::time::Duration,
    cache_compare: std::time::Duration,
    snapshot_stage: Option<std::time::Duration>,
    decode: Option<std::time::Duration>,
    cache_hit: bool,
    retained_bytes: usize,
}

struct TemporaryPngSnapshot(PathBuf);

impl TemporaryPngSnapshot {
    fn create(bytes: &[u8]) -> std::io::Result<Self> {
        for _ in 0..100 {
            let id = PREVIEW_SNAPSHOT_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "motionforge-preview-snapshot-{}-{id}.png",
                std::process::id()
            ));
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            match options.open(&path) {
                Ok(mut file) => {
                    let snapshot = Self(path);
                    file.write_all(bytes)?;
                    file.flush()?;
                    drop(file);
                    return Ok(snapshot);
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not allocate a unique preview source snapshot",
        ))
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TemporaryPngSnapshot {
    fn drop(&mut self) {
        let _ = cleanup_snapshot_with(
            &self.0,
            |path| fs::remove_file(path),
            |message| {
                let _ = writeln!(std::io::stderr().lock(), "{message}");
            },
        );
    }
}

fn cleanup_snapshot_with(
    path: &std::path::Path,
    remove: impl FnOnce(&std::path::Path) -> std::io::Result<()>,
    report: impl FnOnce(&str),
) -> std::io::Result<()> {
    match remove(path) {
        Ok(()) => Ok(()),
        Err(error) => {
            report(&format!(
                "warning: failed to remove temporary preview snapshot {}: {error}",
                path.display()
            ));
            Err(error)
        }
    }
}

fn prepare_still_preview_source(
    source: &str,
    cache: &mut PreviewStillSourceCache,
) -> Option<PreparedStillPreviewSource> {
    let path = still_image_path(source)?;
    cache.video_worker = None;
    let canonical_path = std::path::Path::new(path).canonicalize().ok()?;
    if !std::path::Path::new(path)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("png"))
    {
        return None;
    }
    let metadata_started = std::time::Instant::now();
    let path_len = fs::metadata(path).ok()?.len();
    let metadata_check = metadata_started.elapsed();
    if path_len > u64::try_from(cache.byte_limit).ok()? {
        return None;
    }

    let snapshot_read_started = std::time::Instant::now();
    let byte_limit = u64::try_from(cache.byte_limit).ok()?;
    let mut encoded_png = Vec::new();
    File::open(path)
        .ok()?
        .take(byte_limit.checked_add(1)?)
        .read_to_end(&mut encoded_png)
        .ok()?;
    let snapshot_read = snapshot_read_started.elapsed();
    if encoded_png.len() > cache.byte_limit {
        return None;
    }
    let encoded_sha256 = Sha256::digest(&encoded_png).into();
    let rgba_bytes = png_rgba8_frame_bytes(&encoded_png)?;
    let maximum_retained = encoded_png.len().checked_add(rgba_bytes)?;
    if maximum_retained > cache.byte_limit {
        return None;
    }

    let compare_started = std::time::Instant::now();
    let cache_hit = cache
        .entry
        .as_ref()
        .is_some_and(|entry| entry.encoded_png == encoded_png);
    let cache_compare = compare_started.elapsed();
    if cache_hit {
        let entry = cache.entry.as_ref().expect("cache hit must have an entry");
        return Some(PreparedStillPreviewSource {
            frame: Arc::clone(&entry.decoded_frame),
            canonical_path,
            encoded_sha256,
            metadata_check,
            snapshot_read,
            cache_compare,
            snapshot_stage: None,
            decode: None,
            cache_hit: true,
            retained_bytes: entry.retained_bytes,
        });
    }

    let snapshot_stage_started = std::time::Instant::now();
    let snapshot = TemporaryPngSnapshot::create(&encoded_png).ok()?;
    let snapshot_stage = snapshot_stage_started.elapsed();
    let snapshot_source = format!("still:{}", snapshot.path().display());
    let decode_started = std::time::Instant::now();
    let decoded = open_graph_input_source(&snapshot_source, "25/1", None, None).ok()?;
    let decode = decode_started.elapsed();
    let GraphInputSource::Still(decoded_frame) = decoded else {
        return None;
    };
    let actual_bytes = decoded_frame.packed().ok()?.pixels.len();
    let retained_bytes = encoded_png.len().checked_add(actual_bytes)?;
    if retained_bytes <= cache.byte_limit {
        cache.entry = Some(PreviewStillSourceCacheEntry {
            encoded_png,
            decoded_frame: Arc::clone(&decoded_frame),
            retained_bytes,
        });
    }
    Some(PreparedStillPreviewSource {
        frame: decoded_frame,
        canonical_path,
        encoded_sha256,
        metadata_check,
        snapshot_read,
        cache_compare,
        snapshot_stage: Some(snapshot_stage),
        decode: Some(decode),
        cache_hit: false,
        retained_bytes: cache.retained_bytes(),
    })
}

fn png_rgba8_frame_bytes(encoded_png: &[u8]) -> Option<usize> {
    const SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if encoded_png.get(..8)? != SIGNATURE
        || encoded_png.get(8..12)? != 13_u32.to_be_bytes()
        || encoded_png.get(12..16)? != b"IHDR"
    {
        return None;
    }
    let width = u32::from_be_bytes(encoded_png.get(16..20)?.try_into().ok()?);
    let height = u32::from_be_bytes(encoded_png.get(20..24)?.try_into().ok()?);
    let pixels = usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)?;
    pixels.checked_mul(4)
}

#[derive(Clone, Debug, Default)]
struct StillPreviewTimings {
    input_setup: std::time::Duration,
    graph_build: std::time::Duration,
    session_setup: std::time::Duration,
    submit_readback: std::time::Duration,
    output_finalization: std::time::Duration,
    region_processing_extent: Option<(u32, u32)>,
}

struct TimestampedSubmitTiming {
    input_sync: std::time::Duration,
    submitted_at: std::time::Instant,
}

/// Executes the first synchronized frame through the production graph session and reads one named output.
#[cfg(test)]
pub(crate) fn run_tui_preview(
    graph_spec: FilterGraph,
    output_label: String,
) -> std::result::Result<PreviewFrame, String> {
    run_tui_preview_at_frame(graph_spec, output_label, 0)
}

/// Executes a TUI preview for the requested ordinal of a numbered image sequence.
#[cfg(test)]
pub(crate) fn run_tui_preview_at_frame(
    graph_spec: FilterGraph,
    output_label: String,
    frame_index: u64,
) -> std::result::Result<PreviewFrame, String> {
    run_tui_preview_impl_at_frame(
        graph_spec,
        output_label,
        None,
        PreviewReadback::default(),
        frame_index,
        None,
    )
}

/// Executes a selected-output preview using a bounded cache for identical still-PNG bytes.
#[cfg(test)]
pub(crate) fn run_tui_preview_with_source_cache(
    graph_spec: FilterGraph,
    output_label: String,
    cache: &Mutex<PreviewStillSourceCache>,
) -> std::result::Result<PreviewFrame, String> {
    run_tui_preview_impl_at_frame(
        graph_spec,
        output_label,
        Some(cache),
        PreviewReadback::default(),
        0,
        None,
    )
}

/// Executes a selected-output preview with a bounded cache for exact still-PNG results.
#[cfg(test)]
pub(crate) fn run_tui_preview_with_result_cache(
    graph_spec: FilterGraph,
    output_label: String,
    eligible: bool,
    source_cache: &Mutex<PreviewStillSourceCache>,
    result_cache: &Mutex<PreviewResultCache>,
) -> std::result::Result<PreviewFrame, String> {
    run_tui_preview_request_with_result_cache(
        graph_spec,
        output_label,
        PreviewRequest {
            cache_eligible: eligible,
            quality: PreviewQuality::Full,
            region: None,
            frame_index: 0,
            animation_document: None,
        },
        source_cache,
        result_cache,
    )
}

pub(crate) fn run_tui_preview_request_with_result_cache(
    mut graph_spec: FilterGraph,
    output_label: String,
    request: PreviewRequest,
    source_cache: &Mutex<PreviewStillSourceCache>,
    result_cache: &Mutex<PreviewResultCache>,
) -> std::result::Result<PreviewFrame, String> {
    let PreviewRequest {
        cache_eligible,
        quality,
        region,
        frame_index,
        mut animation_document,
    } = request;
    let readback = PreviewReadback { region, quality };
    if quality == PreviewQuality::Half {
        if region.is_some() {
            return Err("Viewer ROI requires Full quality".into());
        }
        if let Some((node_ids, animation)) = &mut animation_document {
            project_preview_animation(&mut graph_spec, &output_label, node_ids, animation)?;
            if !animation.tracks().is_empty() {
                return Err("Viewer animation requires Full quality".into());
            }
        }
        project_half_preview(&mut graph_spec, &output_label)?;
        animation_document = None;
    }
    let request_started = std::time::Instant::now();
    let cache_eligible = cache_eligible
        && frame_index == 0
        && animation_document.is_none()
        && graph_spec.inputs.len() == 1
        && all_explicit_still_inputs(&graph_spec)
        && still_image_path(&graph_spec.inputs[0].path).is_some_and(|path| {
            std::path::Path::new(path)
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("png"))
        })
        && object_marker_output_kind(&graph_spec, &output_label).is_none()
        && !graph_contains_panorama(&graph_spec)
        && !graph_contains_multifocus(&graph_spec);
    if !cache_eligible {
        return run_tui_preview_impl_at_frame(
            graph_spec,
            output_label,
            Some(source_cache),
            readback,
            frame_index,
            animation_document,
        );
    }
    if quality == PreviewQuality::Full {
        validate_preview_graph(&graph_spec, &output_label).map_err(|error| error.to_string())?;
        project_preview_branch(&mut graph_spec, &output_label, None)?;
    }

    let prepared_source = {
        let mut cache = source_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        prepare_still_preview_source(&graph_spec.inputs[0].path, &mut cache)
    };
    let Some(prepared_source) = prepared_source else {
        return run_tui_preview_impl_with_prepared(
            graph_spec,
            output_label,
            None,
            Some(source_cache),
            readback,
            frame_index,
            None,
        );
    };
    let key = PreviewResultKey::new(
        graph_spec.canonical_text(),
        readback,
        output_label.clone(),
        prepared_source.canonical_path.clone(),
        prepared_source.encoded_sha256,
    );
    let source_timing = prepared_source.clone();
    let mut result_cache = result_cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut preview, hit) = result_cache.get_or_render_if(true, key, || {
        run_tui_preview_impl_with_prepared(
            graph_spec,
            output_label,
            Some(prepared_source),
            Some(source_cache),
            readback,
            frame_index,
            None,
        )
    })?;
    preview.elapsed = request_started.elapsed();
    preview.timings.result_cache_hit = Some(hit);
    preview.timings.result_cache_retained_bytes = Some(result_cache.retained_bytes());
    preview.timings.source_metadata_check = Some(source_timing.metadata_check);
    preview.timings.source_snapshot_read = Some(source_timing.snapshot_read);
    preview.timings.source_cache_compare = Some(source_timing.cache_compare);
    preview.timings.source_snapshot_stage = source_timing.snapshot_stage;
    preview.timings.source_decode = source_timing.decode;
    preview.timings.source_cache_hit = Some(source_timing.cache_hit);
    preview.timings.source_cache_retained_bytes = Some(source_timing.retained_bytes);
    Ok(preview)
}

fn run_tui_preview_impl_at_frame(
    graph_spec: FilterGraph,
    output_label: String,
    source_cache: Option<&Mutex<PreviewStillSourceCache>>,
    readback: PreviewReadback,
    frame_index: u64,
    animation_document: Option<(Vec<NodeId>, AnimationSet)>,
) -> std::result::Result<PreviewFrame, String> {
    if frame_index > 0
        && graph_spec
            .inputs
            .first()
            .is_some_and(|input| still_image_path(&input.path).is_some())
    {
        return Err("preview frame navigation requires a moving primary input".into());
    }
    let prepared_source = source_cache.and_then(|cache| {
        if graph_spec.inputs.len() != 1 || !all_explicit_still_inputs(&graph_spec) {
            return None;
        }
        let mut cache = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        prepare_still_preview_source(&graph_spec.inputs[0].path, &mut cache)
    });
    run_tui_preview_impl_with_prepared(
        graph_spec,
        output_label,
        prepared_source,
        source_cache,
        readback,
        frame_index,
        animation_document,
    )
}

fn run_tui_preview_impl_with_prepared(
    mut graph_spec: FilterGraph,
    output_label: String,
    prepared_source: Option<PreparedStillPreviewSource>,
    source_cache: Option<&Mutex<PreviewStillSourceCache>>,
    readback: PreviewReadback,
    requested_frame_index: u64,
    mut animation_document: Option<(Vec<NodeId>, AnimationSet)>,
) -> std::result::Result<PreviewFrame, String> {
    let started = std::time::Instant::now();
    let PreviewReadback { region, quality } = readback;
    validate_preview_graph(&graph_spec, &output_label).map_err(|error| error.to_string())?;
    let has_label_sources = graph_spec
        .inputs
        .iter()
        .any(|input| input.label_path().is_some());
    if let Some((node_ids, animation)) = &mut animation_document {
        project_preview_animation(&mut graph_spec, &output_label, node_ids, animation)?;
        if has_label_sources {
            project_preview_branch(&mut graph_spec, &output_label, Some(node_ids))?;
        }
    } else if region.is_some() || has_label_sources {
        project_preview_branch(&mut graph_spec, &output_label, None)?;
    }
    if all_static_graph_inputs(&graph_spec) {
        if prepared_source.is_none()
            && let Some(cache) = source_cache
        {
            cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .video_worker = None;
        }
        let combined_still_started = std::time::Instant::now();
        let cached_source_frame = prepared_source
            .as_ref()
            .map(|prepared| Arc::clone(&prepared.frame));
        let (frame, mut stage_timings) = render_still_graph_with_timings(
            &graph_spec,
            &output_label,
            animation_document.as_ref(),
            None,
            cached_source_frame,
            readback,
        )
        .map_err(|error| error.to_string())?;
        if let Some(prepared) = &prepared_source {
            stage_timings.input_setup += prepared.metadata_check
                + prepared.snapshot_read
                + prepared.cache_compare
                + prepared.snapshot_stage.unwrap_or_default()
                + prepared.decode.unwrap_or_default();
        }
        let output_finalization_started = std::time::Instant::now();
        let descriptor = frame.descriptor().map_err(|error| error.to_string())?;
        let image = frame.into_packed().map_err(|error| error.to_string())?;
        stage_timings.output_finalization += output_finalization_started.elapsed();
        let elapsed = started.elapsed();
        return Ok(PreviewFrame {
            output_label,
            width: image.width,
            height: image.height,
            region,
            quality,
            frame_index: descriptor.index,
            timestamp_seconds: descriptor.timestamp.0,
            pixels: image.pixels,
            elapsed,
            timings: PreviewTimings {
                input_setup: Some(stage_timings.input_setup),
                graph_build: Some(stage_timings.graph_build),
                session_setup: Some(stage_timings.session_setup),
                submit_readback: Some(stage_timings.submit_readback),
                output_finalization: Some(stage_timings.output_finalization),
                region_processing_extent: stage_timings.region_processing_extent,
                combined_still_render: Some(combined_still_started.elapsed()),
                source_snapshot_read: prepared_source
                    .as_ref()
                    .map(|prepared| prepared.snapshot_read),
                source_metadata_check: prepared_source
                    .as_ref()
                    .map(|prepared| prepared.metadata_check),
                source_cache_compare: prepared_source
                    .as_ref()
                    .map(|prepared| prepared.cache_compare),
                source_snapshot_stage: prepared_source
                    .as_ref()
                    .and_then(|prepared| prepared.snapshot_stage),
                source_decode: prepared_source
                    .as_ref()
                    .and_then(|prepared| prepared.decode),
                source_cache_hit: prepared_source.as_ref().map(|prepared| prepared.cache_hit),
                source_cache_retained_bytes: prepared_source
                    .as_ref()
                    .map(|prepared| prepared.retained_bytes),
                ..PreviewTimings::default()
            },
        });
    }
    if graph_contains_panorama(&graph_spec) {
        return Err(
            "Panorama preview currently requires an all-still graph with explicit still:<path> inputs"
                .into(),
        );
    }
    if graph_contains_multifocus(&graph_spec) {
        return Err(
            "Multifocus preview requires external still-image inputs; moving sources and upstream graph outputs are unsupported"
                .into(),
        );
    }
    validate_moving_graph_primary(&graph_spec).map_err(|error| error.to_string())?;
    validate_multi_input_source_policy(&graph_spec).map_err(|error| error.to_string())?;
    let input_policies =
        parse_input_policies(&graph_spec, &[]).map_err(|error| error.to_string())?;
    let input_setup_started = std::time::Instant::now();
    let cached_primary = if let Some(cache) = source_cache {
        let mut cache = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if is_video_cursor_preview_graph(&graph_spec) {
            let primary = &graph_spec.inputs[0];
            let frame = cache
                .video_frame(&primary.path, requested_frame_index)?
                .ok_or_else(|| {
                    format!(
                        "preview frame {requested_frame_index} is past the end of input {:?}",
                        primary.label
                    )
                })?;
            Some(frame)
        } else {
            cache.video_worker = None;
            None
        }
    } else {
        None
    };
    let mut sources = graph_spec
        .inputs
        .iter()
        .enumerate()
        .map(|(index, binding)| {
            if index == 0
                && let Some(frame) = &cached_primary
            {
                return Ok(GraphInputSource::PreviewPrimary(Arc::clone(frame)));
            }
            open_graph_input_source(&binding.path, "25/1", None, None)
        })
        .collect::<Result<Vec<_>>>()
        .map_err(|error| error.to_string())?;
    let mut first_frames = sources
        .iter_mut()
        .map(GraphInputSource::first_frame)
        .collect::<Result<Vec<_>>>()
        .map_err(|error| error.to_string())?;
    let timestamp_synchronization = uses_timestamp_synchronization(&graph_spec);
    if requested_frame_index > 0 {
        for (input_index, source) in sources.iter_mut().enumerate() {
            if timestamp_synchronization && input_index > 0 {
                continue;
            }
            if source.is_still() || matches!(source, GraphInputSource::PreviewPrimary(_)) {
                continue;
            }
            let input_label = &graph_spec.inputs[input_index].label;
            let mut selected = first_frames[input_index].take();
            for ordinal in 1..=requested_frame_index {
                selected = source.next_frame(None).map_err(|error| error.to_string())?;
                if selected.is_none() {
                    return Err(format!(
                        "preview frame {requested_frame_index} is past the end of input {input_label:?}"
                    ));
                }
                if ordinal == requested_frame_index {
                    break;
                }
            }
            first_frames[input_index] = selected;
        }
    }
    validate_synchronized_frames(
        &graph_spec,
        &first_frames,
        &sources,
        None,
        !timestamp_synchronization,
    )
    .map_err(|error| error.to_string())?;
    let primary_descriptor = first_frames[0]
        .as_ref()
        .or(cached_primary.as_deref())
        .expect("moving primary source has a frame")
        .descriptor()
        .map_err(|error| error.to_string())?;
    let descriptors = first_frames
        .iter()
        .zip(&sources)
        .map(|(frame, source)| {
            frame
                .as_ref()
                .or_else(|| source.resident_frame())
                .expect("every graph source has a descriptor frame")
                .descriptor()
        })
        .collect::<Result<Vec<_>>>()
        .map_err(|error| error.to_string())?;
    let mut timestamp_sampler = if timestamp_synchronization {
        Some(
            TimestampSampler::new(
                &graph_spec,
                &mut sources,
                &mut first_frames,
                &input_policies,
            )
            .map_err(|error| error.to_string())?,
        )
    } else {
        None
    };
    let input_setup = input_setup_started.elapsed();
    let graph_build_started = std::time::Instant::now();
    let localized = readback.localize(
        &graph_spec,
        &primary_descriptor,
        animation_document.is_some(),
    );
    let (render_graph, graph_inputs, output_textures, _, _) = build_render_graph_for_preview(
        &graph_spec,
        &descriptors,
        animation_document.as_ref(),
        readback.graph_input(localized),
    )
    .map_err(|error| error.to_string())?;
    let bound_animation = animation_document
        .as_ref()
        .filter(|(_, animation)| !animation.tracks().is_empty())
        .map(|(node_ids, animation)| {
            bind_animation_parameters(
                &render_graph,
                &graph_spec,
                node_ids,
                &output_textures,
                animation,
            )
        })
        .transpose()
        .map_err(|error| error.to_string())?;
    let output_texture = *output_textures
        .get(&output_label)
        .ok_or_else(|| format!("selected node output {output_label:?} is not executable"))?;
    let output_extent = render_graph
        .texture_desc(output_texture)
        .ok_or_else(|| "selected preview texture is missing its descriptor".to_owned())?
        .extent;
    let (original_extent, geometry) = match (quality, region, localized) {
        (PreviewQuality::Half, _, _) => {
            (primary_descriptor.image.extent, GraphPreviewGeometry::Half)
        }
        (_, Some(source_roi), Some(localized)) => (
            primary_descriptor.image.extent,
            GraphPreviewGeometry::Region {
                source_roi,
                rendered_roi: localized.crop,
            },
        ),
        (_, Some(source_roi), None) => (
            output_extent,
            GraphPreviewGeometry::Region {
                source_roi,
                rendered_roi: Roi {
                    x: 0,
                    y: 0,
                    width: output_extent.width,
                    height: output_extent.height,
                },
            },
        ),
        (_, None, _) => (output_extent, GraphPreviewGeometry::Full),
    };
    let graph_build = graph_build_started.elapsed();
    let session_setup_started = std::time::Instant::now();
    let mut session = GraphSession::new_for_preview(
        render_graph,
        graph_inputs,
        &graph_spec.inputs[0].label,
        GraphPreviewRequest {
            texture: output_texture,
            original_extent,
            geometry,
        },
        1,
    )
    .map_err(|error| format!("failed to initialize preview graph session: {error}"))?;
    let session_setup = session_setup_started.elapsed();
    let (input_sync, submit_readback_started) = if timestamp_synchronization {
        let primary = first_frames[0]
            .take()
            .expect("timestamp graph primary has a first frame");
        let timing = submit_timestamped_frame(
            &graph_spec,
            &mut sources,
            timestamp_sampler
                .as_mut()
                .expect("timestamp preview graph has a sampler"),
            primary,
            &mut session,
            bound_animation.as_ref(),
            None,
        )
        .map_err(|error| format!("preview graph submission failed: {error}"))?;
        (Some(timing.input_sync), timing.submitted_at)
    } else {
        let packed_inputs = first_frames
            .into_iter()
            .map(|frame| {
                frame
                    .map(FrameEnvelope::into_packed)
                    .transpose()
                    .map_err(|error| error.to_string())
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let session_inputs = graph_spec
            .inputs
            .iter()
            .zip(packed_inputs.iter().zip(&sources))
            .map(|(input, (packed, source))| GraphSessionInput {
                name: &input.label,
                pixels: packed
                    .as_ref()
                    .map(|packed| packed.pixels.as_slice())
                    .or_else(|| source.resident_pixels())
                    .expect("each input has moving or still pixels"),
            })
            .collect::<Vec<_>>();
        let submit_started = std::time::Instant::now();
        submit_graph_inputs(
            &mut session,
            primary_descriptor,
            &session_inputs,
            bound_animation.as_ref(),
        )
        .map_err(|error| format!("failed to submit preview frame: {error}"))?;
        (None, submit_started)
    };
    let batch = loop {
        if let Some(batch) = session
            .poll_outputs_completed()
            .map_err(|error| format!("preview graph execution failed: {error}"))?
        {
            break batch;
        }
        std::thread::yield_now();
    };
    let submit_readback = submit_readback_started.elapsed();
    let output_finalization_started = std::time::Instant::now();
    let output = batch
        .outputs
        .into_iter()
        .next()
        .ok_or_else(|| "preview graph returned no output".to_owned())?;
    let (descriptor, pixels, output_region) = match output.value {
        GraphOutputValue::Texture { descriptor, pixels } => (descriptor, pixels, None),
        GraphOutputValue::TextureRegion {
            descriptor,
            region,
            pixels,
        } => (descriptor, pixels, Some(region)),
        _ => return Err("selected preview output is not a texture".into()),
    };
    if descriptor.format != IoPixelFormat::Rgba8 {
        return Err(format!(
            "terminal preview supports RGBA8 outputs, received {:?}",
            descriptor.format
        ));
    }
    let output_finalization = output_finalization_started.elapsed();
    let elapsed = started.elapsed();
    Ok(PreviewFrame {
        output_label,
        width: output_region.map_or(descriptor.extent.width, |region| region.width),
        height: output_region.map_or(descriptor.extent.height, |region| region.height),
        frame_index: batch.descriptor.index,
        timestamp_seconds: batch.descriptor.timestamp.0,
        region: if localized.is_some() && output_region.is_some() {
            region
        } else {
            output_region
        },
        quality,
        pixels,
        elapsed,
        timings: PreviewTimings {
            input_setup: Some(input_setup),
            input_sync,
            graph_build: Some(graph_build),
            session_setup: Some(session_setup),
            submit_readback: Some(submit_readback),
            output_finalization: Some(output_finalization),
            region_processing_extent: localized.map(|plan| (plan.crop.width, plan.crop.height)),
            combined_still_render: None,
            ..PreviewTimings::default()
        },
    })
}

fn project_half_preview(
    graph: &mut FilterGraph,
    output_label: &str,
) -> std::result::Result<(), String> {
    if graph.inputs.len() != 1 {
        return Err("Viewer Half quality requires one input".into());
    }
    project_preview_branch(graph, output_label, None)?;
    for node in &graph.nodes {
        if !matches!(
            node.operation,
            FilterOperation::Exposure(_) | FilterOperation::Sobel
        ) {
            return Err(format!(
                "Viewer Half supports Exposure and Sobel; dependency {:?} uses {}",
                node.output,
                node.operation.name()
            ));
        }
    }
    Ok(())
}

fn project_preview_branch(
    graph: &mut FilterGraph,
    output_label: &str,
    node_ids: Option<&mut Vec<NodeId>>,
) -> std::result::Result<(), String> {
    let source_span = graph
        .nodes
        .iter()
        .find(|node| node.output == output_label)
        .map(|node| node.source_span.clone())
        .ok_or_else(|| format!("selected node output {output_label:?} is not executable"))?;
    let mut required = HashSet::from([output_label]);
    let mut retained = vec![false; graph.nodes.len()];
    for (index, node) in graph.nodes.iter().enumerate().rev() {
        if required.remove(node.output.as_str()) {
            required.extend(node.inputs.iter().map(String::as_str));
            retained[index] = true;
        }
    }
    if all_static_graph_inputs(graph) {
        graph
            .inputs
            .retain(|input| required.contains(input.label.as_str()));
    }
    if let Some(node_ids) = node_ids {
        let mut keep = retained.iter();
        node_ids.retain(|_| *keep.next().expect("one retention decision per node ID"));
    }
    let mut keep = retained.into_iter();
    graph
        .nodes
        .retain(|_| keep.next().expect("one retention decision per node"));
    graph.outputs = vec![filtergraph::GraphOutput {
        label: output_label.to_owned(),
        source_span,
    }];
    Ok(())
}

fn project_preview_animation(
    graph: &mut FilterGraph,
    output_label: &str,
    node_ids: &[NodeId],
    animation: &mut AnimationSet,
) -> std::result::Result<(), String> {
    animation
        .validate_targets(graph, node_ids)
        .map_err(|error| error.to_string())?;
    let output = graph
        .nodes
        .iter()
        .find(|node| node.output == output_label)
        .ok_or_else(|| format!("selected node output {output_label:?} is not executable"))?;
    let mut required = HashSet::from([output_label]);
    let mut animated_nodes = HashSet::new();
    for (node, id) in graph.nodes.iter().zip(node_ids).rev() {
        if required.remove(node.output.as_str()) {
            animated_nodes.insert(id.as_str());
            required.extend(node.inputs.iter().map(String::as_str));
        }
    }
    animation.retain_node_tracks(&animated_nodes);
    graph.outputs = vec![filtergraph::GraphOutput {
        label: output_label.to_owned(),
        source_span: output.source_span.clone(),
    }];
    Ok(())
}

fn validate_preview_graph(graph: &FilterGraph, output_label: &str) -> Result<()> {
    if graph.inputs.is_empty() {
        return Err(Error::InvalidArgument(
            "preview requires at least one named input".into(),
        ));
    }
    if object_marker_output_kind(graph, output_label).is_some() {
        return Err(Error::InvalidArgument(format!(
            "TUI preview cannot display Object Marker output {output_label:?} because labels and contours are typed data outputs, not images"
        )));
    }
    for node in &graph.nodes {
        let arity_is_valid = match &node.operation {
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
            | FilterOperation::Sobel => node.inputs.len() == 1,
            FilterOperation::Shuffle(_) => (1..=2).contains(&node.inputs.len()),
            FilterOperation::Blend(_) => (2..=3).contains(&node.inputs.len()),
            FilterOperation::Panorama(_) => !node.inputs.is_empty(),
            FilterOperation::Multifocus(_) => node.inputs.len() >= 2,
            FilterOperation::ObjectMarker(_) => node.inputs.len() == 1,
        };
        if !arity_is_valid {
            return Err(Error::InvalidArgument(format!(
                "filter '{}' has invalid input count {} for this operation",
                node.output,
                node.inputs.len()
            )));
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let arguments = std::env::args_os().collect::<Vec<_>>();
    if arguments.len() == 1 {
        if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
            return tui::run(
                None,
                Vec::new(),
                None,
                false,
                args::TerminalImageProtocol::HalfBlock,
            )
            .map_err(Error::InvalidArgument);
        }
        println!("{}", Cli::command().render_help());
        return Ok(());
    }

    if arguments.get(1).and_then(|argument| argument.to_str()) == Some("tui") {
        let command = Cli::parse_from(arguments).command;
        let Command::Tui {
            graph,
            inputs,
            animation,
            no_mouse,
            image_protocol,
        } = command
        else {
            unreachable!("tui token parses as the TUI command")
        };
        return tui::run(graph, inputs, animation, no_mouse, image_protocol)
            .map_err(Error::InvalidArgument);
    }

    #[cfg(feature = "onnx")]
    if arguments.get(1).and_then(|argument| argument.to_str()) == Some("onnx") {
        let Command::Onnx { command } = Cli::parse_from(arguments).command else {
            unreachable!("onnx token parses as the typed ONNX command");
        };
        return onnx_cli::run(command);
    }

    #[cfg(feature = "scientific")]
    if arguments.get(1).and_then(|argument| argument.to_str()) == Some("scientific") {
        let Command::Scientific { command } = Cli::parse_from(arguments).command else {
            unreachable!("scientific token parses as the typed scientific command");
        };
        return scientific_cli::run(command);
    }

    if arguments.get(1).and_then(|argument| argument.to_str()) == Some("object-marker") {
        let command = Cli::parse_from(arguments).command;
        let Command::ObjectMarker {
            progress_options,
            overwrite,
            input,
            labels,
            contours,
            threshold,
        } = command
        else {
            unreachable!("object-marker token parses as the Object Marker command")
        };
        let mut observer = HeadlessProgress::new(&progress_options);
        return run_object_marker_command(
            input,
            labels,
            contours,
            threshold,
            overwrite,
            &mut observer,
        );
    }

    if quick_commands::matches(&arguments) {
        return quick_commands::run(arguments);
    }

    if has_graph_options(&arguments) {
        if has_subcommand(&arguments) {
            return Err(Error::InvalidArgument(
                "filtergraph options cannot be combined with a media subcommand".into(),
            ));
        }
        let graph_args = GraphCli::parse_from(normalize_graph_option_tokens(arguments)).options;
        let document = graph_request::load_document(&graph_args)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        let graph = document.clone().into_filter_graph();
        let animation_json = graph_args
            .animation
            .as_ref()
            .map(|path| {
                std::fs::read_to_string(path).map_err(|error| {
                    Error::InvalidArgument(format!(
                        "failed to read animation sidecar {}: {error}",
                        path.display()
                    ))
                })
            })
            .transpose()?;
        let animation = AnimationSet::parse(animation_json.as_deref(), &graph_args.keyframes)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        animation
            .validate_targets(&graph, document.node_ids())
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        if graph_args.explain {
            return graph_explain::print(document, graph, animation, &graph_args);
        }
        if graph_args.print_graph {
            if !graph_args.outputs.is_empty()
                && graph_args.outputs.len() != graph.outputs.len()
                && graph_contains_object_marker(&graph)
            {
                return Err(Error::InvalidArgument(format!(
                    "Object Marker requires the same number of -map and -o/--output values; received {} maps and {} output paths",
                    graph.outputs.len(),
                    graph_args.outputs.len()
                )));
            }
            print!("{}", print_graph_text(&document));
            return Ok(());
        }
        let mut progress = HeadlessProgress::new(&graph_args.progress_options);
        let sidecars = [
            graph_args.filter_complex_file.as_deref(),
            graph_args.animation.as_deref(),
        ];
        if graph_contains_object_marker(&graph) {
            if graph_args.audio_input.is_some() || graph_args.audio_mix.is_some() {
                return Err(Error::InvalidArgument(
                    "--audio-input and --audio-mix apply to video output only".into(),
                ));
            }
            if graph_args.vfr {
                return Err(Error::InvalidArgument(
                    "--vfr requires an image output from a moving video graph".into(),
                ));
            }
            if graph_args.outputs.len() != graph.outputs.len() {
                return Err(Error::InvalidArgument(format!(
                    "Object Marker requires the same number of -map and -o/--output values; received {} maps and {} output paths",
                    graph.outputs.len(),
                    graph_args.outputs.len()
                )));
            }
            if !all_explicit_still_inputs(&graph) {
                return Err(Error::InvalidArgument(
                    "Object Marker CLI output currently requires still:<path> inputs".into(),
                ));
            }
            if !animation.tracks().is_empty() {
                return Err(Error::InvalidArgument(
                    "Exposure keyframe rendering cannot be combined with typed Object Marker outputs yet".into(),
                ));
            }
            let report = if let Some(path) = graph_args.report.as_deref() {
                validate_headless_report(path, &graph, &graph_args.outputs, false)?;
                Some((path, GraphSummary::from_filter_graph(&graph)))
            } else {
                None
            };
            return headless_render_report(report, &mut progress, |report, measurements| {
                render_object_marker_artifacts(
                    graph,
                    graph_args.outputs,
                    graph_args.overwrite,
                    &sidecars,
                    measurements,
                    report,
                )
            });
        }
        let mapped_outputs =
            resolve_graph_destinations(&graph, &graph_args.outputs, graph_args.vfr)?;
        let staged_output = graph_args.vfr
            || uses_timestamp_synchronization(&graph)
            || !animation.tracks().is_empty();
        let report_path = graph_args.report.as_deref();
        if let Some(path) = report_path {
            let owns_sequence_directory =
                staged_output || mapped_outputs.len() > 1 || all_explicit_still_inputs(&graph);
            validate_headless_report(path, &graph, &graph_args.outputs, owns_sequence_directory)?;
        }
        let summary = report_path.map(|_| GraphSummary::from_filter_graph(&graph));
        return headless_render_report(
            report_path.zip(summary),
            &mut progress,
            |report, measurements| {
                let mut mapped_outputs = mapped_outputs;
                let replacements = if graph_args.overwrite {
                    prepare_graph_file_replacements(
                        &graph,
                        &sidecars,
                        mapped_outputs
                            .iter_mut()
                            .map(|(_, output)| output)
                            .collect(),
                    )?
                } else {
                    Vec::new()
                };
                let deferred = !replacements.is_empty();
                render_with_replacements(replacements, report, |report| {
                    run_graph_with_outputs_control(
                        graph,
                        &graph_args.input_frame_rate,
                        mapped_outputs,
                        None,
                        None,
                        RunControl {
                            cancellation: None,
                            report,
                            measurements,
                            frame_range: None,
                            staged_output: staged_output || deferred,
                            input_policies: &graph_args.input_policies,
                            audio: if graph_args.audio.is_some() {
                                AudioRoute::None
                            } else if let Some(labels) = graph_args.audio_mix.as_deref() {
                                AudioRoute::Mix(labels)
                            } else {
                                graph_args
                                    .audio_input
                                    .as_deref()
                                    .map_or(AudioRoute::Primary, AudioRoute::Named)
                            },
                        },
                        Some((document.node_ids().to_vec(), animation)),
                    )
                })
            },
        );
    }

    let command = match Cli::parse_from(arguments).command {
        Command::Tui { .. } => unreachable!("TUI command is handled before graph parsing"),
        #[cfg(feature = "onnx")]
        Command::Onnx { .. } => unreachable!("ONNX is handled before graph parsing"),
        #[cfg(feature = "scientific")]
        Command::Scientific { .. } => unreachable!("Scientific is handled before graph parsing"),
        Command::ObjectMarker { .. } => {
            unreachable!("Object Marker command is handled before graph parsing")
        }
        Command::Filters {
            filter,
            format,
            all,
        } => {
            return filter_catalogue::print_catalogue(filter.as_deref(), &format, all)
                .map_err(|error| Error::InvalidArgument(error.to_string()));
        }
        Command::Exr {
            input,
            layer,
            channels,
            output,
            scalar_copy,
            effects,
        } => {
            if scalar_copy {
                if effects.sobel || effects.blur.is_some() {
                    return Err(Error::InvalidArgument(
                        "EXR scalar copy cannot be combined with blur or Sobel".into(),
                    ));
                }
                return exr_scalar_cli::copy_selected_planes(&input, layer, &channels, &output);
            }
            return run_exr(input, layer, channels, output, effects);
        }
        command => command,
    };
    let (input, output_frame_rate, cache_stem, output, effect_args, progress_options, overwrite) =
        match command {
            Command::Video {
                progress_options,
                overwrite,
                input,
                cache_stem,
                output,
                effects,
            } => (
                Input::video(input),
                FrameRate::new(30, 1)?,
                cache_stem,
                Output::Video {
                    path: output,
                    frame_rate: FrameRate::new(30, 1)?,
                    codec: VideoCodec::Auto,
                },
                effects,
                progress_options,
                overwrite,
            ),
            Command::Sequence {
                progress_options,
                overwrite,
                pattern,
                fps,
                start_number,
                cache_stem,
                output,
                effects,
            } => {
                let frame_rate = parse_frame_rate(&fps)?;
                let output_frame_rate = match frame_rate {
                    FrameRateSpec::Constant(rate) => rate,
                    FrameRateSpec::Auto => FrameRate::new(25, 1)?,
                };
                (
                    Input::sequence(pattern, frame_rate, start_number),
                    output_frame_rate,
                    cache_stem,
                    Output::Sequence {
                        pattern: output,
                        format: SequenceFormat::Png,
                        frame_rate: output_frame_rate,
                        start_number,
                    },
                    effects,
                    progress_options,
                    overwrite,
                )
            }
            #[cfg(feature = "onnx")]
            Command::Onnx { .. } => unreachable!("ONNX is handled before graph parsing"),
            #[cfg(feature = "scientific")]
            Command::Scientific { .. } => {
                unreachable!("Scientific is handled before graph parsing")
            }
            Command::ObjectMarker { .. } => {
                unreachable!("Object Marker command is handled before media processing")
            }
            Command::Exr { .. } => unreachable!("EXR command is handled before packed processing"),
            Command::Filters { .. } => {
                unreachable!("filter listing is handled before media processing")
            }
            Command::Tui { .. } => unreachable!("TUI command is handled before media processing"),
            Command::Process(_)
            | Command::Blend(_)
            | Command::Multifocus(_)
            | Command::Panorama(_) => {
                unreachable!("quick commands are handled before media processing")
            }
        };

    let expression = legacy_expression(effect_args);
    let mut observer = HeadlessProgress::new(&progress_options);
    let cache = CachePaths::from_stem(cache_stem);
    let mut output = output;
    if let Output::Video { frame_rate, .. } | Output::Sequence { frame_rate, .. } = &mut output {
        *frame_rate = output_frame_rate;
    }
    let replacements = if overwrite {
        let replacements = stage_output_replacements(vec![&mut output], None)?;
        validate_replacement_sources(&replacements, std::iter::empty(), || {
            let (path, numbered) = match &input {
                Input::Video { path } => (path, false),
                Input::Sequence { pattern, .. } => (pattern, true),
            };
            let mut protected = HashMap::new();
            record_moving_input(&mut protected, path, numbered)?;
            Ok(protected)
        })?;
        replacements
    } else {
        Vec::new()
    };
    let count_progress = observer.is_enabled();
    render_with_replacements(
        replacements,
        &mut |snapshot| observer.emit(snapshot),
        |report| {
            if let Some(expression) = expression {
                let graph = filtergraph::parse(
                    &["input=unused".into()],
                    &expression,
                    filtergraph::Syntax::Ffmpeg,
                    &["[out]".into()],
                    true,
                )
                .map_err(|error| Error::InvalidArgument(error.to_string()))?;
                let input_rate = format!(
                    "{}/{}",
                    output_frame_rate.numerator(),
                    output_frame_rate.denominator()
                );
                run_graph(graph, &input_rate, output, Some(cache), Some(input), report)
            } else {
                run_passthrough(input, output, Some(cache), count_progress, report)
            }
        },
    )
}

fn graph_input(source: &str, frame_rate: &str) -> Result<Input> {
    if source.contains('%') {
        Ok(Input::sequence(source, parse_frame_rate(frame_rate)?, 1))
    } else {
        Ok(Input::video(source))
    }
}

enum GraphInputSource {
    Moving(Box<FrameSequence>),
    Inactive,
    Still(Arc<FrameEnvelope>),
    PreviewPrimary(Arc<FrameEnvelope>),
}

impl GraphInputSource {
    fn first_frame(&mut self) -> Result<Option<FrameEnvelope>> {
        match self {
            Self::Moving(stream) => next_graph_frame(stream, None),
            Self::Inactive | Self::Still(_) | Self::PreviewPrimary(_) => Ok(None),
        }
    }

    fn next_frame(
        &mut self,
        cancellation: Option<&CancellationToken>,
    ) -> Result<Option<FrameEnvelope>> {
        match self {
            Self::Moving(stream) => next_graph_frame(stream, cancellation),
            Self::Inactive | Self::Still(_) | Self::PreviewPrimary(_) => Ok(None),
        }
    }

    fn first_frame_with_cancellation(
        &mut self,
        cancellation: Option<&CancellationToken>,
    ) -> Result<Option<FrameEnvelope>> {
        match self {
            Self::Moving(stream) => next_graph_frame(stream, cancellation),
            Self::Inactive | Self::Still(_) | Self::PreviewPrimary(_) => Ok(None),
        }
    }

    fn is_still(&self) -> bool {
        matches!(self, Self::Still(_))
    }

    fn frame_rate(&self) -> Option<FrameRate> {
        match self {
            Self::Moving(stream) => stream.frame_rate(),
            Self::Inactive | Self::Still(_) | Self::PreviewPrimary(_) => None,
        }
    }

    fn resident_frame(&self) -> Option<&FrameEnvelope> {
        match self {
            Self::Moving(_) | Self::Inactive => None,
            Self::Still(frame) | Self::PreviewPrimary(frame) => Some(frame.as_ref()),
        }
    }

    fn resident_pixels(&self) -> Option<&[u8]> {
        self.resident_frame()
            .and_then(|frame| frame.packed().ok())
            .map(|image| image.pixels.as_slice())
    }
}

struct TimestampCursor {
    stream: Box<FrameSequence>,
    source_path: String,
    policy: InputPolicy,
    samples: TimestampSamples,
    first_pts: f64,
    end_pts: Option<f64>,
    last_loop_cycle: Option<f64>,
    width: u32,
    height: u32,
    pixel_format: IoPixelFormat,
    clear_pixels: Vec<u8>,
}

impl TimestampCursor {
    fn new(
        stream: Box<FrameSequence>,
        source_path: String,
        policy: InputPolicy,
        frame: FrameEnvelope,
        end_pts: Option<f64>,
        label: &str,
    ) -> Result<Self> {
        let descriptor = frame.descriptor()?;
        let pixels = frame.packed()?.pixels.len();
        let first_pts = frame.pts_seconds;
        policy.validate_source_end(label, first_pts, end_pts)?;
        Ok(Self {
            stream,
            source_path,
            policy,
            samples: TimestampSamples {
                previous: None,
                lookahead: Some(frame),
                last_decoded_pts: first_pts,
            },
            first_pts,
            end_pts,
            last_loop_cycle: None,
            width: descriptor.image.extent.width,
            height: descriptor.image.extent.height,
            pixel_format: descriptor.image.format,
            clear_pixels: vec![0; pixels],
        })
    }

    fn advance_to(
        &mut self,
        timestamp: f64,
        label: &str,
        cancellation: Option<&CancellationToken>,
    ) -> Result<()> {
        if !timestamp.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "primary input has non-finite PTS {timestamp}"
            )));
        }
        if self.policy == InputPolicy::Clear && self.end_pts.is_some_and(|end| timestamp >= end) {
            self.samples.previous = None;
            self.samples.lookahead = None;
            return Ok(());
        }
        let Some(local_timestamp) =
            source_timestamp_for_policy(self.policy, timestamp, self.first_pts, self.end_pts)
        else {
            return Ok(());
        };
        if self.policy == InputPolicy::Loop {
            let cycle = loop_cycle_index(
                timestamp,
                self.first_pts,
                self.end_pts.expect("loop policy requires end PTS"),
            )
            .expect("loop timestamp and interval were validated");
            if self
                .last_loop_cycle
                .is_some_and(|previous_cycle| cycle > previous_cycle)
            {
                self.reopen_for_loop(cancellation, label)?;
            }
            self.last_loop_cycle = Some(cycle);
        }
        advance_timestamp_samples(
            &mut self.samples,
            local_timestamp,
            TimestampSampleContext {
                end_pts: self.end_pts,
                width: self.width,
                height: self.height,
                pixel_format: self.pixel_format,
                label,
            },
            || next_graph_frame(&mut self.stream, cancellation),
        )?;
        Ok(())
    }

    fn reopen_for_loop(
        &mut self,
        cancellation: Option<&CancellationToken>,
        label: &str,
    ) -> Result<()> {
        *self.stream = FrameSequence::open_with_format(
            Input::video(&self.source_path),
            IoPixelFormat::Rgba8,
            None,
        )?;
        self.samples.previous = None;
        self.samples.lookahead = next_graph_frame(&mut self.stream, cancellation)?;
        let Some(first) = &self.samples.lookahead else {
            return Err(Error::InvalidArgument(format!(
                "input '{label}' could not be rewound for loop playback"
            )));
        };
        if first.pts_seconds != self.first_pts {
            return Err(Error::InvalidArgument(format!(
                "input '{label}' changed its first PTS while reopening for loop playback"
            )));
        }
        let descriptor = first.descriptor()?;
        if descriptor.image.extent.width != self.width
            || descriptor.image.extent.height != self.height
            || descriptor.image.format != self.pixel_format
        {
            return Err(Error::InvalidArgument(format!(
                "input '{label}' changed extent or format while reopening for loop playback"
            )));
        }
        self.samples.last_decoded_pts = self.first_pts;
        Ok(())
    }

    fn pixels_at(&self, timestamp: f64) -> &[u8] {
        if source_timestamp_for_policy(self.policy, timestamp, self.first_pts, self.end_pts)
            .is_none()
        {
            return &self.clear_pixels;
        }
        match self.policy {
            InputPolicy::Hold if timestamp < self.first_pts => self
                .samples
                .previous
                .as_ref()
                .or(self.samples.lookahead.as_ref())
                .map(|frame| {
                    frame
                        .packed()
                        .expect("timestamp frames are packed")
                        .pixels
                        .as_slice()
                })
                .unwrap_or(&self.clear_pixels),
            _ => self
                .samples
                .previous
                .as_ref()
                .map(|frame| {
                    frame
                        .packed()
                        .expect("timestamp frames are packed")
                        .pixels
                        .as_slice()
                })
                .unwrap_or(&self.clear_pixels),
        }
    }
}

fn source_timestamp_for_policy(
    policy: InputPolicy,
    timestamp: f64,
    first_pts: f64,
    end_pts: Option<f64>,
) -> Option<f64> {
    match policy {
        InputPolicy::Clear | InputPolicy::Trim => {
            end_pts.filter(|end| timestamp >= first_pts && timestamp < *end)?;
            Some(timestamp)
        }
        InputPolicy::Hold => Some(timestamp.max(first_pts)),
        InputPolicy::Loop if timestamp < first_pts => None,
        InputPolicy::Loop => end_pts.and_then(|end_pts| {
            let duration = end_pts - first_pts;
            (duration.is_finite() && duration > 0.0)
                .then(|| first_pts + (timestamp - first_pts).rem_euclid(duration))
        }),
    }
}

fn loop_cycle_index(timestamp: f64, first_pts: f64, end_pts: f64) -> Option<f64> {
    let duration = end_pts - first_pts;
    (timestamp >= first_pts && duration.is_finite() && duration > 0.0)
        .then(|| ((timestamp - first_pts) / duration).floor())
}

struct TimestampSamples {
    previous: Option<FrameEnvelope>,
    lookahead: Option<FrameEnvelope>,
    last_decoded_pts: f64,
}

struct TimestampSampleContext<'a> {
    end_pts: Option<f64>,
    width: u32,
    height: u32,
    pixel_format: IoPixelFormat,
    label: &'a str,
}

fn advance_timestamp_samples(
    samples: &mut TimestampSamples,
    timestamp: f64,
    context: TimestampSampleContext<'_>,
    mut next_frame: impl FnMut() -> Result<Option<FrameEnvelope>>,
) -> Result<()> {
    loop {
        let should_advance = samples
            .lookahead
            .as_ref()
            .is_some_and(|frame| frame.pts_seconds <= timestamp);
        if !should_advance {
            break;
        }
        samples.previous = samples.lookahead.take();
        let next = next_frame()?;
        if let Some(frame) = &next {
            if frame.pts_seconds <= samples.last_decoded_pts {
                return Err(Error::InvalidArgument(format!(
                    "input '{}' PTS must be strictly increasing; got {} after {}",
                    context.label, frame.pts_seconds, samples.last_decoded_pts
                )));
            }
            let descriptor = frame.descriptor()?;
            if descriptor.image.extent.width != context.width
                || descriptor.image.extent.height != context.height
                || descriptor.image.format != context.pixel_format
            {
                return Err(Error::InvalidArgument(format!(
                    "input '{}' changed extent or format during timestamp synchronization",
                    context.label
                )));
            }
            if context.end_pts.is_some_and(|end| frame.pts_seconds >= end) {
                return Err(Error::InvalidArgument(format!(
                    "input '{}' decoded PTS {} at or beyond declared source end {}",
                    context.label,
                    frame.pts_seconds,
                    context.end_pts.expect("checked Some above")
                )));
            }
            samples.last_decoded_pts = frame.pts_seconds;
        }
        samples.lookahead = next;
    }
    Ok(())
}

struct TimestampSampler {
    cursors: Vec<Option<TimestampCursor>>,
}

impl TimestampSampler {
    fn new(
        graph: &FilterGraph,
        sources: &mut [GraphInputSource],
        frames: &mut [Option<FrameEnvelope>],
        policies: &HashMap<String, InputPolicy>,
    ) -> Result<Self> {
        let mut cursors = Vec::with_capacity(graph.inputs.len());
        cursors.push(None);
        for index in 1..graph.inputs.len() {
            if sources[index].is_still() {
                cursors.push(None);
                continue;
            }
            let frame = frames[index].take().ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "input '{}' has no first frame for timestamp synchronization",
                    graph.inputs[index].label
                ))
            })?;
            let source = std::mem::replace(&mut sources[index], GraphInputSource::Inactive);
            let GraphInputSource::Moving(stream) = source else {
                return Err(Error::InvalidArgument(format!(
                    "input '{}' is not a moving video source",
                    graph.inputs[index].label
                )));
            };
            let policy = InputPolicy::for_secondary(policies, &graph.inputs[index].label);
            let end_pts = stream.source_end_pts_seconds();
            cursors.push(Some(TimestampCursor::new(
                stream,
                graph.inputs[index].path.clone(),
                policy,
                frame,
                end_pts,
                &graph.inputs[index].label,
            )?));
        }
        Ok(Self { cursors })
    }

    fn advance_to(
        &mut self,
        timestamp: f64,
        graph: &FilterGraph,
        cancellation: Option<&CancellationToken>,
    ) -> Result<()> {
        for index in 1..self.cursors.len() {
            let Some(cursor) = self.cursors[index].as_mut() else {
                continue;
            };
            let label = &graph.inputs[index].label;
            cursor.advance_to(timestamp, label, cancellation)?;
        }
        Ok(())
    }

    fn trim_end(&self) -> Option<f64> {
        self.cursors
            .iter()
            .flatten()
            .filter(|cursor| cursor.policy == InputPolicy::Trim)
            .filter_map(|cursor| cursor.end_pts)
            .min_by(f64::total_cmp)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputPolicy {
    Clear,
    Hold,
    Loop,
    Trim,
}

impl InputPolicy {
    fn for_secondary(policies: &HashMap<String, Self>, label: &str) -> Self {
        policies.get(label).copied().unwrap_or(Self::Clear)
    }

    fn name(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::Hold => "hold",
            Self::Loop => "loop",
            Self::Trim => "trim",
        }
    }

    fn validate_source_end(self, label: &str, first_pts: f64, end_pts: Option<f64>) -> Result<()> {
        if end_pts.is_none() && self != Self::Hold {
            return Err(Error::InvalidArgument(format!(
                "input '{label}' has no reliable source end PTS; policy {self:?} requires end metadata"
            )));
        }
        if end_pts.is_some_and(|end| !end.is_finite() || end <= first_pts) {
            return Err(Error::InvalidArgument(format!(
                "input '{label}' has invalid or unavailable end PTS {end_pts:?} for policy {self:?} and first frame at {first_pts}"
            )));
        }
        Ok(())
    }

    fn parse(value: &str) -> Option<Self> {
        match value {
            "clear" => Some(Self::Clear),
            "hold" => Some(Self::Hold),
            "loop" => Some(Self::Loop),
            "trim" => Some(Self::Trim),
            _ => None,
        }
    }
}

fn parse_input_policies(
    graph: &FilterGraph,
    values: &[String],
) -> Result<HashMap<String, InputPolicy>> {
    let mut policies = HashMap::new();
    for value in values {
        let (label, policy) = value.split_once('=').ok_or_else(|| {
            Error::InvalidArgument(format!(
                "input policy must use LABEL=clear|hold|loop|trim syntax, got {value:?}"
            ))
        })?;
        if policy.contains('=') || label.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "input policy must use LABEL=clear|hold|loop|trim syntax, got {value:?}"
            )));
        }
        let input = graph
            .inputs
            .iter()
            .find(|input| input.label == label)
            .ok_or_else(|| {
                Error::InvalidArgument(format!("input policy references unknown label {label:?}"))
            })?;
        if graph
            .inputs
            .first()
            .is_some_and(|primary| primary.label == label)
        {
            return Err(Error::InvalidArgument(
                "input policies apply to secondary inputs; the primary defines output timing"
                    .into(),
            ));
        }
        if input.label_path().is_some()
            || still_image_path(&input.path).is_some()
            || input.path.contains('%')
        {
            return Err(Error::InvalidArgument(format!(
                "input policy for '{}' requires a moving video source",
                input.label
            )));
        }
        let policy_value = InputPolicy::parse(policy).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "unknown input policy {policy:?}; expected clear, hold, loop, or trim"
            ))
        })?;
        if policies.insert(label.to_owned(), policy_value).is_some() {
            return Err(Error::InvalidArgument(format!(
                "input policy for '{label}' was specified more than once"
            )));
        }
    }
    Ok(policies)
}

fn submit_timestamped_frame(
    graph: &FilterGraph,
    sources: &mut [GraphInputSource],
    sampler: &mut TimestampSampler,
    primary: FrameEnvelope,
    session: &mut GraphSession,
    animation: Option<&BoundAnimation<'_>>,
    cancellation: Option<&CancellationToken>,
) -> Result<TimestampedSubmitTiming> {
    let input_sync_started = std::time::Instant::now();
    let timestamp = primary.pts_seconds;
    sampler.advance_to(timestamp, graph, cancellation)?;
    let primary_pixels = primary.packed()?.pixels.as_slice();
    let inputs = graph
        .inputs
        .iter()
        .enumerate()
        .map(|(index, binding)| {
            let pixels = if index == 0 {
                primary_pixels
            } else if let Some(still) = sources[index].resident_pixels() {
                still
            } else {
                sampler.cursors[index]
                    .as_ref()
                    .expect("timestamp video inputs have cursors")
                    .pixels_at(timestamp)
            };
            GraphSessionInput {
                name: &binding.label,
                pixels,
            }
        })
        .collect::<Vec<_>>();
    let submitted_at = std::time::Instant::now();
    submit_graph_inputs(session, primary.descriptor()?, &inputs, animation)?;
    Ok(TimestampedSubmitTiming {
        input_sync: submitted_at.duration_since(input_sync_started),
        submitted_at,
    })
}

struct TimestampedGraphRun<'a, 'measurements> {
    graph: &'a FilterGraph,
    sources: &'a mut [GraphInputSource],
    sampler: &'a mut TimestampSampler,
    primary_cfr_rate: Option<FrameRate>,
    session: &'a mut GraphSession,
    animation: Option<&'a BoundAnimation<'a>>,
    writer: &'a mut GraphOutputWriters<'measurements>,
    cancellation: Option<&'a CancellationToken>,
    progress: &'a mut RenderProgress,
    report: &'a mut dyn FnMut(RenderProgress),
}

fn process_timestamped_graph(
    mut run: TimestampedGraphRun<'_, '_>,
    mut primary: FrameEnvelope,
) -> Result<u64> {
    let mut processed_frames = 0_u64;
    let mut previous_primary_pts = None;
    loop {
        if run
            .sampler
            .trim_end()
            .is_some_and(|trim_end| primary.pts_seconds >= trim_end)
        {
            break;
        }
        let timestamp = primary.pts_seconds;
        if let Some(rate) = run.primary_cfr_rate {
            validate_primary_timestamp(timestamp, previous_primary_pts, rate).map_err(|error| {
                Error::InvalidArgument(format!(
                    "primary input '{}': {error}",
                    run.graph.inputs[0].label
                ))
            })?;
        } else if !timestamp.is_finite()
            || timestamp < 0.0
            || previous_primary_pts.is_some_and(|previous| timestamp <= previous)
        {
            return Err(Error::InvalidArgument(format!(
                "primary input '{}' requires finite, nonnegative, strictly increasing VFR timestamps",
                run.graph.inputs[0].label
            )));
        }
        previous_primary_pts = Some(primary.pts_seconds);
        write_timestamped_graph_frame(&mut run, primary)?;
        processed_frames += 1;
        if run
            .cancellation
            .is_some_and(CancellationToken::is_cancelled)
        {
            break;
        }
        let GraphInputSource::Moving(stream) = &mut run.sources[0] else {
            return Err(Error::InvalidArgument(
                "primary timestamp source is not a moving input".into(),
            ));
        };
        let next = RunMeasurements::measure(
            run.writer.measurements.as_deref_mut(),
            HostStage::Decode,
            || next_graph_frame(stream, run.cancellation),
        )?;
        let Some(next) = next else {
            break;
        };
        primary = next;
    }
    Ok(processed_frames)
}

fn write_timestamped_graph_frame(
    run: &mut TimestampedGraphRun<'_, '_>,
    primary: FrameEnvelope,
) -> Result<()> {
    while run.session.pending_len() >= 3 {
        if let Some(batch) = run
            .session
            .poll_outputs_completed()
            .map_err(|error| Error::InvalidArgument(format!("graph execution failed: {error}")))?
        {
            run.writer.write_batch(batch, run.progress, run.report)?;
        } else {
            std::thread::yield_now();
        }
    }
    let timing = submit_timestamped_frame(
        run.graph,
        run.sources,
        run.sampler,
        primary,
        run.session,
        run.animation,
        run.cancellation,
    )?;
    if let Some(measurements) = &mut run.writer.measurements {
        measurements.record(HostStage::Decode, timing.input_sync);
    }
    if let Some(batch) = run
        .session
        .poll_outputs_completed()
        .map_err(|error| Error::InvalidArgument(format!("graph execution failed: {error}")))?
    {
        run.writer.write_batch(batch, run.progress, run.report)?;
    }
    Ok(())
}

struct BenchmarkGraphRun<'a, 'measurements> {
    graph: &'a FilterGraph,
    sources: &'a mut [GraphInputSource],
    sampler: Option<&'a mut TimestampSampler>,
    animation: Option<&'a BoundAnimation<'a>>,
    extents: &'a [motionforge::Extent],
    session: &'a mut GraphSession,
    writer: &'a mut GraphOutputWriters<'measurements>,
    cancellation: Option<&'a CancellationToken>,
    progress: &'a mut RenderProgress,
    report: &'a mut dyn FnMut(RenderProgress),
}

fn process_benchmark_range(
    mut run: BenchmarkGraphRun<'_, '_>,
    mut frames: Vec<Option<FrameEnvelope>>,
    range: benchmark::BenchmarkFrameRange,
    timed_output: bool,
) -> Result<(f64, Option<f64>)> {
    let missing_frame = |index| {
        Error::InvalidArgument(format!(
            "benchmark range {}..{} has no primary frame at ordinal {index}",
            range.start(),
            range.end()
        ))
    };
    let trim_end = run.sampler.as_ref().and_then(|sampler| sampler.trim_end());
    let mut previous_pts = None;
    let mut start_pts = None;
    for ordinal in 0..range.end() {
        if run
            .cancellation
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err(Error::Cancelled);
        }
        let primary = frames[0].as_ref().ok_or_else(|| missing_frame(ordinal))?;
        let pts = primary.pts_seconds;
        if primary.index != ordinal || trim_end.is_some_and(|end| pts >= end) {
            return Err(missing_frame(ordinal));
        }
        if !pts.is_finite() || previous_pts.is_some_and(|previous| pts <= previous) {
            return Err(Error::InvalidArgument(
                "benchmark range requires strictly increasing finite primary PTS".into(),
            ));
        }
        previous_pts = Some(pts);
        if run.sampler.is_none() {
            validate_synchronized_frames(run.graph, &frames, run.sources, Some(run.extents), true)?;
        }
        if ordinal >= range.start() {
            start_pts.get_or_insert(pts);
            if let Some(sampler) = run.sampler.as_deref_mut() {
                write_timestamped_graph_frame(
                    &mut TimestampedGraphRun {
                        graph: run.graph,
                        sources: run.sources,
                        sampler,
                        primary_cfr_rate: None,
                        session: run.session,
                        animation: run.animation,
                        writer: run.writer,
                        cancellation: run.cancellation,
                        progress: run.progress,
                        report: run.report,
                    },
                    frames[0].take().expect("checked moving primary"),
                )?;
            } else {
                process_graph_frames(
                    GraphFrameInputs {
                        graph: run.graph,
                        sources: run.sources,
                        animation: run.animation,
                    },
                    std::mem::take(&mut frames),
                    run.session,
                    run.writer,
                    run.cancellation,
                    run.progress,
                    run.report,
                )?;
            }
        } else if let Some(sampler) = run.sampler.as_deref_mut() {
            RunMeasurements::measure(
                run.writer.measurements.as_deref_mut(),
                HostStage::Decode,
                || sampler.advance_to(pts, run.graph, run.cancellation),
            )?;
        }
        if ordinal + 1 < range.end() {
            frames = RunMeasurements::measure(
                run.writer.measurements.as_deref_mut(),
                HostStage::Decode,
                || {
                    run.sources
                        .iter_mut()
                        .map(|source| source.next_frame(run.cancellation))
                        .collect::<Result<Vec<_>>>()
                },
            )?;
        }
    }
    let start_pts = start_pts.expect("successful range is nonempty");
    let end_pts = if timed_output {
        let primary = &mut run.sources[0];
        let lookahead = RunMeasurements::measure(
            run.writer.measurements.as_deref_mut(),
            HostStage::Decode,
            || primary.next_frame(run.cancellation),
        )?;
        let last_pts = previous_pts.expect("successful range is nonempty");
        let end = if let Some(next) = lookahead {
            if next.index != range.end() {
                return Err(missing_frame(range.end()));
            }
            next.pts_seconds
        } else {
            let GraphInputSource::Moving(stream) = primary else {
                unreachable!("range primary is a moving input");
            };
            stream
                .source_end_pts_seconds()
                .or_else(|| {
                    if run.graph.inputs[0].path.contains('%') {
                        let rate = stream.frame_rate()?;
                        Some(last_pts + f64::from(rate.denominator()) / f64::from(rate.numerator()))
                    } else {
                        None
                    }
                })
                .ok_or_else(|| {
                    Error::InvalidArgument("benchmark video range has no known end PTS".into())
                })?
        };
        let end = trim_end.map_or(end, |trim_end| end.min(trim_end));
        if !end.is_finite() || end <= last_pts {
            return Err(Error::InvalidArgument(
                "benchmark video range end PTS must follow the last selected frame".into(),
            ));
        }
        Some(end)
    } else {
        None
    };
    Ok((start_pts, end_pts))
}

fn validate_primary_timestamp(
    timestamp: f64,
    previous: Option<f64>,
    output_rate: FrameRate,
) -> std::result::Result<(), String> {
    if !timestamp.is_finite() {
        return Err(format!("PTS must be finite; got {timestamp}"));
    }
    let Some(previous) = previous else {
        return Ok(());
    };
    let expected_delta = f64::from(output_rate.denominator()) / f64::from(output_rate.numerator());
    let timestamp_resolution = 2.0 * f64::EPSILON * timestamp.abs().max(previous.abs());
    let tolerance = (expected_delta * 0.0025)
        .min(1e-4)
        .max(timestamp_resolution);
    let actual_delta = timestamp - previous;
    if actual_delta <= 0.0 {
        return Err(format!(
            "PTS must be strictly increasing; got {timestamp} after {previous}"
        ));
    }
    if tolerance >= expected_delta * 0.5 || (actual_delta - expected_delta).abs() > tolerance {
        return Err(format!(
            "PTS delta {actual_delta} does not match CFR output interval {expected_delta}; VFR primary output is not supported yet"
        ));
    }
    Ok(())
}

fn open_graph_input_source(
    source: &str,
    frame_rate: &str,
    cancellation: Option<&CancellationToken>,
    cache: Option<CachePaths>,
) -> Result<GraphInputSource> {
    let Some(path) = still_image_path(source) else {
        return Ok(GraphInputSource::Moving(Box::new(
            FrameSequence::open_with_format(
                graph_input(source, frame_rate)?,
                IoPixelFormat::Rgba8,
                cache,
            )?,
        )));
    };
    if cache.is_some() {
        return Err(Error::InvalidArgument(
            "raw-frame caching is only supported for moving primary inputs".into(),
        ));
    }
    decode_still_frame(path, cancellation).map(|frame| GraphInputSource::Still(Arc::new(frame)))
}

fn decode_still_frame(
    path: &str,
    cancellation: Option<&CancellationToken>,
) -> Result<FrameEnvelope> {
    if !is_supported_still_path(path) {
        return Err(Error::InvalidArgument(format!(
            "still source must use a supported single-image extension (.png, .jpg, .jpeg, .tif, .tiff, .bmp, or .webp): {path:?}"
        )));
    }
    read_still_rgba8(path, cancellation).map_err(|error| match error {
        Error::Cancelled | Error::InvalidArgument(_) => error,
        error => Error::Decode(format!("still image {path:?}: {error}")),
    })
}

fn open_still_pair(
    [first, second]: [&str; 2],
    cancellation: Option<&CancellationToken>,
) -> Result<[FrameEnvelope; 2]> {
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(Error::Cancelled);
    }
    thread::scope(|scope| {
        let second_decode =
            thread::Builder::new().spawn_scoped(scope, || decode_still_frame(second, cancellation));
        match second_decode {
            Ok(worker) => {
                let first_frame = decode_still_frame(first, cancellation);
                let second_frame = worker.join();
                Ok([
                    first_frame?,
                    second_frame.map_err(|_| {
                        Error::Decode(format!("still image {second:?}: decoder thread panicked"))
                    })??,
                ])
            }
            Err(_) => Ok([
                decode_still_frame(first, cancellation)?,
                decode_still_frame(second, cancellation)?,
            ]),
        }
    })
}

fn open_static_graph_color_sources(
    graph_spec: &FilterGraph,
    cancellation: Option<&CancellationToken>,
) -> Result<Vec<GraphInputSource>> {
    let mut sources = graph_spec.color_inputs();
    if let (Some(first), Some(second), None) = (sources.next(), sources.next(), sources.next())
        && let (Some(first), Some(second)) = (
            still_image_path(&first.path),
            still_image_path(&second.path),
        )
        && thread::available_parallelism().is_ok_and(|count| count.get() > 1)
        && [first, second]
            .into_iter()
            .all(|path| is_supported_still_path(path) && Path::new(path).is_file())
    {
        return Ok(open_still_pair([first, second], cancellation)?
            .into_iter()
            .map(|frame| GraphInputSource::Still(Arc::new(frame)))
            .collect());
    }
    graph_spec
        .color_inputs()
        .map(|input| open_graph_input_source(&input.path, "25/1", cancellation, None))
        .collect()
}

fn is_supported_still_path(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|extension| {
            matches!(
                extension.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "tif" | "tiff" | "bmp" | "webp"
            )
        })
}

fn still_image_path(source: &str) -> Option<&str> {
    source.strip_prefix("still:")
}

fn validate_moving_graph_primary(graph: &FilterGraph) -> Result<()> {
    let Some(primary) = graph.inputs.first() else {
        return Err(Error::InvalidArgument(
            "filtergraph execution requires at least one named input".into(),
        ));
    };
    if still_image_path(&primary.path).is_some() {
        return Err(Error::InvalidArgument(
            "still image cannot be the primary graph input; a moving source must define the output timeline".into(),
        ));
    }
    Ok(())
}

fn validate_multi_input_source_policy(graph: &FilterGraph) -> Result<()> {
    if graph.inputs.len() <= 1 {
        return Ok(());
    }
    let moving_inputs = graph
        .color_inputs()
        .filter(|input| still_image_path(&input.path).is_none())
        .collect::<Vec<_>>();
    let has_sequences = moving_inputs.iter().any(|input| input.path.contains('%'));
    let has_videos = moving_inputs.iter().any(|input| !input.path.contains('%'));
    if has_sequences && has_videos {
        return Err(Error::InvalidArgument(
            "moving video and numbered-sequence inputs cannot be mixed; use all videos or synchronized numbered sequences".into(),
        ));
    }
    if has_videos {
        return Ok(());
    }
    for input in graph.color_inputs().skip(1) {
        if still_image_path(&input.path).is_some() {
            continue;
        }
        debug_assert!(input.path.contains('%'));
    }
    let counts = moving_inputs
        .iter()
        .map(|input| numbered_sequence_frame_count(&input.path))
        .collect::<Result<Vec<_>>>()?;
    if counts.windows(2).any(|pair| pair[0] != pair[1]) {
        return Err(Error::InvalidArgument(format!(
            "multi-input moving sequences have different frame counts: {}",
            moving_inputs
                .into_iter()
                .zip(counts)
                .map(|(input, count)| format!("{}={count}", input.label))
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    Ok(())
}

fn is_video_cursor_preview_graph(graph: &FilterGraph) -> bool {
    let Some((primary, secondary)) = graph.inputs.split_first() else {
        return false;
    };
    let is_playlist = std::path::Path::new(&primary.path)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|extension| {
            ["m3u", "m3u8", "mpd", "ffconcat"]
                .iter()
                .any(|playlist| extension.eq_ignore_ascii_case(playlist))
        });
    still_image_path(&primary.path).is_none()
        && !primary.path.contains('%')
        && !is_playlist
        && secondary
            .iter()
            .all(|input| still_image_path(&input.path).is_some())
}

fn uses_timestamp_synchronization(graph: &FilterGraph) -> bool {
    let moving_inputs = graph
        .inputs
        .iter()
        .filter(|input| still_image_path(&input.path).is_none())
        .collect::<Vec<_>>();
    moving_inputs.len() > 1 && moving_inputs.iter().all(|input| !input.path.contains('%'))
}

#[cfg(test)]
fn build_render_graph(
    graph_spec: &FilterGraph,
    descriptors: &[FrameDesc],
) -> Result<RenderGraphBuild> {
    build_render_graph_with_still_images(graph_spec, descriptors, None)
}

fn build_render_graph_with_still_images(
    graph_spec: &FilterGraph,
    descriptors: &[FrameDesc],
    still_images: Option<&HashMap<String, &ImageBuffer>>,
) -> Result<RenderGraphBuild> {
    build_render_graph_with_options(
        graph_spec,
        descriptors,
        still_images,
        &HashSet::new(),
        PreviewGraphInput::Original,
        None,
    )
    .map_err(Error::from)
}

fn build_render_graph_for_animation(
    graph_spec: &FilterGraph,
    descriptors: &[FrameDesc],
    still_images: Option<&HashMap<String, &ImageBuffer>>,
    animation_document: Option<&(Vec<NodeId>, AnimationSet)>,
) -> Result<RenderGraphBuild> {
    build_render_graph_for_animation_with_mattes(
        graph_spec,
        descriptors,
        still_images,
        animation_document,
        None,
    )
}

fn build_render_graph_for_animation_with_mattes<'a>(
    graph_spec: &'a FilterGraph,
    descriptors: &[FrameDesc],
    still_images: Option<&HashMap<String, &ImageBuffer>>,
    animation_document: Option<&(Vec<NodeId>, AnimationSet)>,
    matte_bindings: Option<&mut Vec<BlendMatteBinding<'a>>>,
) -> Result<RenderGraphBuild> {
    let animated_nodes = animation_document
        .filter(|(_, animation)| !animation.tracks().is_empty())
        .map(|(node_ids, animation)| animated_lens_flare_nodes(graph_spec, node_ids, animation))
        .transpose()?
        .unwrap_or_default();
    build_render_graph_with_options(
        graph_spec,
        descriptors,
        still_images,
        &animated_nodes,
        PreviewGraphInput::Original,
        matte_bindings,
    )
    .map_err(Error::from)
}

fn build_render_graph_for_preview(
    graph_spec: &FilterGraph,
    descriptors: &[FrameDesc],
    animation_document: Option<&(Vec<NodeId>, AnimationSet)>,
    input_geometry: PreviewGraphInput,
) -> Result<RenderGraphBuild> {
    match input_geometry {
        PreviewGraphInput::Original => {
            build_render_graph_for_animation(graph_spec, descriptors, None, animation_document)
        }
        PreviewGraphInput::Half | PreviewGraphInput::Region(_) => build_render_graph_with_options(
            graph_spec,
            descriptors,
            None,
            &HashSet::new(),
            input_geometry,
            None,
        )
        .map_err(Error::from),
    }
}

fn animated_lens_flare_nodes(
    graph_spec: &FilterGraph,
    node_ids: &[NodeId],
    animation: &AnimationSet,
) -> Result<HashSet<usize>> {
    if node_ids.len() != graph_spec.nodes.len() {
        return Err(Error::InvalidArgument(format!(
            "animation identity count {} does not match graph node count {}",
            node_ids.len(),
            graph_spec.nodes.len()
        )));
    }
    Ok(graph_spec
        .nodes
        .iter()
        .zip(node_ids)
        .enumerate()
        .filter_map(|(index, (node, id))| {
            let has_source_track = animation.has_track(id.as_str(), LENS_FLARE_SOURCE_X_PARAM_ID)
                || animation.has_track(id.as_str(), LENS_FLARE_SOURCE_Y_PARAM_ID);
            (matches!(node.operation, FilterOperation::LensFlare(_)) && has_source_track)
                .then_some(index)
        })
        .collect())
}

struct BoundAnimation<'a> {
    tracks: &'a AnimationSet,
    parameter_ids: HashMap<(String, String), GraphParameterId>,
}

fn bind_animation_parameters<'a>(
    graph: &RenderGraph,
    graph_spec: &FilterGraph,
    node_ids: &[NodeId],
    output_textures: &HashMap<String, motionforge::TextureId>,
    tracks: &'a AnimationSet,
) -> Result<BoundAnimation<'a>> {
    if node_ids.len() != graph_spec.nodes.len() {
        return Err(Error::InvalidArgument(format!(
            "animation identity count {} does not match graph node count {}",
            node_ids.len(),
            graph_spec.nodes.len()
        )));
    }
    if graph_spec.outputs.is_empty() {
        return Err(Error::InvalidArgument(
            "animation requires a mapped graph output".into(),
        ));
    }
    let selected_parameters = graph_spec
        .outputs
        .iter()
        .map(|selected_output| {
            output_textures
                .get(&selected_output.label)
                .copied()
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "mapped output {:?} is not executable",
                        selected_output.label
                    ))
                })
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flat_map(|texture| graph.parameters_for_output(texture))
        .map(|parameter| parameter.id)
        .collect::<HashSet<_>>();
    let mut parameter_ids = HashMap::new();
    for (node_id, node) in node_ids.iter().zip(&graph_spec.nodes) {
        let animated_params: &[(&str, &str, f32, f32, &str)] = match &node.operation {
            FilterOperation::Exposure(_) => &[(
                "motionforge.exposure.stops",
                "exposure.stops",
                -32.0,
                32.0,
                "stops",
            )],
            FilterOperation::LensFlare(_) => &[
                (
                    LENS_FLARE_SOURCE_X_PARAM_ID,
                    "lens_flare.source.x",
                    0.0,
                    1.0,
                    "normalized image coordinate",
                ),
                (
                    LENS_FLARE_SOURCE_Y_PARAM_ID,
                    "lens_flare.source.y",
                    0.0,
                    1.0,
                    "normalized image coordinate",
                ),
            ],
            _ => continue,
        };
        if !tracks
            .tracks()
            .iter()
            .any(|track| track.node_id() == node_id.as_str())
        {
            continue;
        }
        let input = output_textures
            .get(&node.inputs[0])
            .copied()
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "animated node {:?} has no lowered input texture",
                    node_id.as_str()
                ))
            })?;
        let output = output_textures.get(&node.output).copied().ok_or_else(|| {
            Error::InvalidArgument(format!(
                "animated node {:?} has no lowered output texture",
                node_id.as_str()
            ))
        })?;
        let upstream = graph
            .parameters_for_output(input)
            .into_iter()
            .map(|parameter| parameter.id)
            .collect::<HashSet<_>>();
        let new_slots = graph
            .parameters_for_output(output)
            .into_iter()
            .filter(|parameter| !upstream.contains(&parameter.id))
            .collect::<Vec<_>>();
        if new_slots.len() != animated_params.len() {
            return Err(Error::InvalidArgument(format!(
                "animated node {:?} must declare {} frame-varying parameter slots, got {}",
                node_id.as_str(),
                animated_params.len(),
                new_slots.len()
            )));
        }
        for (param_id, name, minimum, maximum, unit) in animated_params {
            let matching_slots = new_slots
                .iter()
                .filter(|slot| slot.name == *name)
                .collect::<Vec<_>>();
            let [slot] = matching_slots.as_slice() else {
                return Err(Error::InvalidArgument(format!(
                    "animated node {:?} is missing parameter slot {name:?}",
                    node_id.as_str()
                )));
            };
            if slot.value_type != GraphParameterType::F32
                || slot.unit != *unit
                || slot.minimum() != *minimum
                || slot.maximum() != *maximum
            {
                return Err(Error::InvalidArgument(format!(
                    "animated node {:?} declares incompatible parameter slot {name:?}",
                    node_id.as_str()
                )));
            }
            if selected_parameters.contains(&slot.id) {
                parameter_ids.insert(
                    (node_id.as_str().to_owned(), (*param_id).to_owned()),
                    slot.id,
                );
            }
        }
    }
    for track in tracks.tracks() {
        let target = (track.node_id().to_owned(), track.param_id().to_owned());
        if !parameter_ids.contains_key(&target) {
            return Err(Error::InvalidArgument(format!(
                "animation target {}:{} is not part of mapped output {:?}",
                target.0, target.1, graph_spec.outputs[0].label
            )));
        }
    }
    Ok(BoundAnimation {
        tracks,
        parameter_ids,
    })
}

fn animation_snapshot(
    animation: &BoundAnimation<'_>,
    descriptor: &FrameDesc,
) -> Result<GraphParameterSnapshot> {
    let updates = animation
        .tracks
        .tracks()
        .iter()
        .map(|track| {
            let target = (track.node_id().to_owned(), track.param_id().to_owned());
            let id = animation
                .parameter_ids
                .get(&target)
                .copied()
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "animation target {}:{} was not registered by the lowered graph",
                        target.0, target.1
                    ))
                })?;
            let value = track
                .evaluate(descriptor)
                .map_err(|error| Error::InvalidArgument(error.to_string()))?;
            Ok(GraphParameterUpdate::new(
                id,
                GraphParameterValue::F32(value),
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    GraphParameterSnapshot::try_new(updates)
        .map_err(|error| Error::InvalidArgument(format!("invalid animation snapshot: {error}")))
}

fn submit_graph_inputs(
    session: &mut GraphSession,
    descriptor: FrameDesc,
    inputs: &[GraphSessionInput<'_>],
    animation: Option<&BoundAnimation<'_>>,
) -> Result<()> {
    if let Some(animation) = animation {
        let snapshot = animation_snapshot(animation, &descriptor)?;
        session
            .submit_inputs_with_parameters(descriptor, inputs, snapshot)
            .map_err(|error| Error::InvalidArgument(format!("graph submission failed: {error}")))
    } else {
        session
            .submit_inputs(descriptor, inputs)
            .map_err(|error| Error::InvalidArgument(format!("graph submission failed: {error}")))
    }
}

fn run_graph(
    graph_spec: FilterGraph,
    input_rate: &str,
    output: Output,
    cache: Option<CachePaths>,
    primary_input: Option<Input>,
    report: &mut dyn FnMut(RenderProgress),
) -> Result<()> {
    let staged_output = uses_timestamp_synchronization(&graph_spec);
    run_graph_with_control(
        graph_spec,
        input_rate,
        output,
        cache,
        primary_input,
        RunControl {
            cancellation: None,
            report,
            measurements: None,
            frame_range: None,
            staged_output,
            input_policies: &[],
            audio: AudioRoute::Primary,
        },
        None,
    )
}

fn prepare_graph_file_replacements(
    graph: &FilterGraph,
    sidecars: &[Option<&Path>],
    outputs: Vec<&mut Output>,
) -> Result<Vec<output_replacement::OutputReplacement>> {
    let expected_frames = all_static_graph_inputs(graph).then_some(1);
    let replacements = stage_output_replacements(outputs, expected_frames)?;
    validate_replacement_inputs(graph, sidecars, &replacements)?;
    Ok(replacements)
}

fn stage_output_replacements(
    outputs: Vec<&mut Output>,
    expected_frames: Option<u64>,
) -> Result<Vec<output_replacement::OutputReplacement>> {
    use output_replacement::{FileReplacement, OutputReplacement, SequenceReplacement};

    validate_overwrite_destinations(outputs.iter().map(|output| match output {
        Output::Video { path, .. } | Output::VideoVfr { path, .. } | Output::Image { path, .. } => {
            path.as_path()
        }
        Output::Sequence { pattern, .. } => pattern.parent().unwrap_or_else(|| Path::new(".")),
    }))?;
    let grouped = outputs.len() > 1;
    let mut replacements = Vec::new();
    for output in outputs {
        match output {
            Output::Video { path, .. }
            | Output::VideoVfr { path, .. }
            | Output::Image { path, .. } => {
                if let Some(replacement) = FileReplacement::prepare(path, grouped)? {
                    *path = replacement.staged_file().to_path_buf();
                    replacements.push(OutputReplacement::File(replacement));
                }
            }
            Output::Sequence {
                pattern,
                start_number,
                ..
            } => {
                let sequence =
                    SequenceReplacement::prepare(pattern, *start_number, expected_frames)?;
                *pattern = sequence.staged_pattern().to_path_buf();
                replacements.push(OutputReplacement::Sequence(sequence));
            }
        }
    }
    Ok(replacements)
}

fn prepare_file_replacements(
    graph: &FilterGraph,
    sidecars: &[Option<&Path>],
    paths: Vec<&mut PathBuf>,
) -> Result<Vec<output_replacement::OutputReplacement>> {
    use output_replacement::{FileReplacement, OutputReplacement};

    validate_overwrite_destinations(paths.iter().map(|path| path.as_path()))?;
    let grouped = paths.len() > 1;
    let mut replacements = Vec::new();
    for path in paths {
        if let Some(replacement) = FileReplacement::prepare(path, grouped)? {
            *path = replacement.staged_file().to_path_buf();
            replacements.push(OutputReplacement::File(replacement));
        }
    }
    validate_replacement_inputs(graph, sidecars, &replacements)?;
    Ok(replacements)
}

fn validate_overwrite_destinations<'a>(paths: impl Iterator<Item = &'a Path>) -> Result<()> {
    let normalized = paths
        .map(run_output::normalize_path)
        .collect::<Result<Vec<_>>>()?;
    for (index, destination) in normalized.iter().enumerate() {
        if normalized[..index]
            .iter()
            .any(|peer| peer.starts_with(destination) || destination.starts_with(peer))
        {
            return Err(Error::InvalidArgument(format!(
                "overwrite output destination {} overlaps another output",
                destination.display()
            )));
        }
    }
    Ok(())
}

fn validate_replacement_inputs(
    graph: &FilterGraph,
    sidecars: &[Option<&Path>],
    replacements: &[output_replacement::OutputReplacement],
) -> Result<()> {
    validate_replacement_sources(
        replacements,
        graph
            .nodes
            .iter()
            .filter_map(|node| node.scene_dependency.as_ref()),
        || graph_replacement_inputs(graph, sidecars),
    )
}

fn validate_replacement_sources<'a>(
    replacements: &[output_replacement::OutputReplacement],
    scenes: impl Iterator<Item = &'a filtergraph::SceneDependency>,
    inputs: impl FnOnce() -> Result<HashMap<output_replacement::FileIdentity, PathBuf>>,
) -> Result<()> {
    let mut files = replacements
        .iter()
        .flat_map(|replacement| replacement.existing_files())
        .peekable();
    if files.peek().is_none() {
        return Ok(());
    }
    let protected = inputs()?;
    let scenes = scenes.collect::<Vec<_>>();
    let mut outputs = HashSet::new();
    for file in files {
        if let Some(identity) = file.original_identity()? {
            if !outputs.insert(identity) {
                return Err(Error::InvalidArgument(format!(
                    "overwrite output destination {} aliases another output",
                    file.destination().display()
                )));
            }
            if let Some(input) = protected.get(&identity) {
                return Err(Error::InvalidArgument(format!(
                    "overwrite destination aliases input {} (output {})",
                    input.display(),
                    file.destination().display()
                )));
            }
        }
        for scene in &scenes {
            file.protect_scene(scene)?;
        }
    }
    Ok(())
}

fn graph_replacement_inputs(
    graph: &FilterGraph,
    sidecars: &[Option<&Path>],
) -> Result<HashMap<output_replacement::FileIdentity, PathBuf>> {
    let mut inputs = HashMap::new();
    for dependency in sidecars.iter().flatten() {
        record_replacement_input(&mut inputs, dependency)?;
    }
    for input in &graph.inputs {
        if let Some(source) = still_image_path(&input.path).or_else(|| input.label_path()) {
            record_replacement_input(&mut inputs, Path::new(source))?;
        } else {
            record_moving_input(
                &mut inputs,
                Path::new(&input.path),
                input.path.contains('%'),
            )?;
        }
    }
    Ok(inputs)
}

fn record_moving_input(
    inputs: &mut HashMap<output_replacement::FileIdentity, PathBuf>,
    path: &Path,
    numbered: bool,
) -> Result<()> {
    if path == Path::new("-")
        || path
            .components()
            .next()
            .is_some_and(|component| component.as_os_str().to_string_lossy().contains(':'))
    {
        return Err(Error::InvalidArgument(
            "overwrite requires local input paths for existing destinations".into(),
        ));
    }
    if numbered {
        let pattern = path.to_str().ok_or_else(|| {
            Error::InvalidArgument("overwrite requires a UTF-8 numbered input pattern".into())
        })?;
        record_numbered_inputs(inputs, pattern)
    } else {
        record_replacement_input(inputs, path)
    }
}

fn render_with_replacements(
    replacements: Vec<output_replacement::OutputReplacement>,
    report: &mut dyn FnMut(RenderProgress),
    render: impl FnOnce(&mut dyn FnMut(RenderProgress)) -> Result<()>,
) -> Result<()> {
    if replacements.is_empty() {
        return render(report);
    }
    let mut completion = None;
    render(&mut |snapshot| {
        if snapshot.phase == RenderPhase::Complete {
            completion = Some(snapshot);
        } else {
            report(snapshot);
        }
    })?;
    if completion.is_some_and(|snapshot| snapshot.completed_frames == 0) {
        drop(replacements);
    } else {
        output_replacement::publish_outputs(replacements)?;
    }
    if let Some(completion) = completion {
        report(completion);
    }
    Ok(())
}

fn record_replacement_input(
    inputs: &mut HashMap<output_replacement::FileIdentity, PathBuf>,
    path: &Path,
) -> Result<()> {
    match std::fs::metadata(path) {
        Ok(metadata) => {
            if let Some(identity) = output_replacement::FileIdentity::from_metadata(&metadata) {
                inputs.entry(identity).or_insert_with(|| path.to_path_buf());
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

fn record_numbered_inputs(
    inputs: &mut HashMap<output_replacement::FileIdentity, PathBuf>,
    source: &str,
) -> Result<()> {
    let pattern = numbered_sequence_pattern(source)?;
    if pattern.directory.to_string_lossy().contains('%') || pattern.width > 20 {
        return Err(Error::InvalidArgument(
            "overwrite requires a bounded numbered input placeholder in the file name".into(),
        ));
    }
    let entries = match std::fs::read_dir(pattern.directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    let mut seen = HashSet::new();
    for entry in entries {
        let name = entry?.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        for index in pattern.candidate_indices(name) {
            if seen.insert(index) {
                record_replacement_input(
                    inputs,
                    &pattern.directory.join(pattern.frame_name(index)),
                )?;
            }
        }
    }
    Ok(())
}

fn validate_headless_report(
    destination: &Path,
    graph: &FilterGraph,
    outputs: &[PathBuf],
    owns_sequence_directory: bool,
) -> Result<()> {
    artifact_file::validate_artifact_destination(destination)?;
    let report = run_output::normalize_path(destination)?;
    for output in outputs {
        let output = run_output::normalize_path(output)?;
        let overlaps = output == report
            || output.starts_with(&report)
            || numbered_path_conflict(&report, &output)
            || (owns_sequence_directory
                && output.to_string_lossy().contains('%')
                && output
                    .parent()
                    .is_some_and(|directory| report.starts_with(directory)));
        if overlaps {
            return Err(Error::InvalidArgument(
                "render report destination overlaps a media output".into(),
            ));
        }
    }
    for input in &graph.inputs {
        let input = Path::new(still_image_path(&input.path).unwrap_or(&input.path));
        let input = run_output::normalize_path(input)?;
        if input == report || numbered_path_conflict(&report, &input) {
            return Err(Error::InvalidArgument(
                "render report destination overlaps a media input".into(),
            ));
        }
    }
    Ok(())
}

fn numbered_path_conflict(candidate: &Path, pattern: &Path) -> bool {
    if candidate.parent() != pattern.parent() {
        return false;
    }
    let pattern = pattern
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("");
    let candidate = candidate
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("");
    let Some((prefix, rest)) = pattern.split_once('%') else {
        return false;
    };
    let Some((width, suffix)) = rest.split_once('d') else {
        return false;
    };
    if !width.bytes().all(|byte| byte.is_ascii_digit()) {
        return false;
    }
    candidate
        .strip_prefix(prefix)
        .and_then(|candidate| candidate.strip_suffix(suffix))
        .is_some_and(|number| {
            !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit())
        })
}

fn headless_render_report(
    artifact: Option<(&Path, GraphSummary)>,
    observer: &mut HeadlessProgress,
    render: impl FnOnce(&mut dyn FnMut(RenderProgress), Option<&mut RunMeasurements>) -> Result<()>,
) -> Result<()> {
    let Some((destination, graph)) = artifact else {
        return render(&mut |snapshot| observer.emit(snapshot), None);
    };
    let started = std::time::Instant::now();
    let mut progress = RenderProgress::default();
    let mut measurements = RunMeasurements::default();
    let outcome = render(
        &mut |snapshot| {
            progress = snapshot;
            observer.emit(snapshot);
        },
        Some(&mut measurements),
    );
    let (status, error_code) = match &outcome {
        Ok(()) => (RunStatus::Succeeded, None),
        Err(Error::Cancelled) => (RunStatus::Cancelled, None),
        Err(error) => (RunStatus::Failed, Some(RunErrorCode::from_error(error))),
    };
    let report = RunReport::new(
        status,
        progress.completed_frames,
        progress.total_frames,
        started.elapsed(),
        graph,
        error_code,
    )
    .with_measurements(measurements);
    if let Err(error) = run_report::write_atomic(destination, &report) {
        if outcome.is_ok() {
            return Err(error.into());
        }
        eprintln!("could not save render report: {error}");
    }
    outcome
}

fn run_graph_with_control(
    graph_spec: FilterGraph,
    input_rate: &str,
    output: Output,
    cache: Option<CachePaths>,
    primary_input: Option<Input>,
    control: RunControl<'_>,
    animation_document: Option<(Vec<NodeId>, AnimationSet)>,
) -> Result<()> {
    let output_label = graph_spec
        .outputs
        .first()
        .map(|output| output.label.clone())
        .ok_or_else(|| Error::InvalidArgument("graph has no mapped output".into()))?;
    run_graph_with_outputs_control(
        graph_spec,
        input_rate,
        vec![(output_label, output)],
        cache,
        primary_input,
        control,
        animation_document,
    )
}

fn input_audio_path(input: &Input) -> Option<&std::path::Path> {
    match input {
        Input::Video { path } => Some(path),
        Input::Sequence { .. } => None,
    }
}

fn named_audio_source<'a>(graph: &'a FilterGraph, label: &str) -> Result<&'a std::path::Path> {
    let binding = graph
        .inputs
        .iter()
        .find(|input| input.label == label)
        .ok_or_else(|| Error::InvalidArgument(format!("unknown audio input {label:?}")))?;
    if still_image_path(&binding.path).is_some() || binding.path.contains('%') {
        return Err(Error::InvalidArgument(format!(
            "audio input {label:?} must be a local video"
        )));
    }
    Ok(std::path::Path::new(&binding.path))
}

fn resolve_audio_job(
    graph: &FilterGraph,
    primary_input: Option<&Input>,
    outputs: &[(String, Output)],
    route: AudioRoute<'_>,
) -> Result<Option<AudioJob>> {
    let destinations = outputs
        .iter()
        .filter_map(|(_, output)| match output {
            Output::Video { path, .. } | Output::VideoVfr { path, .. } => Some(path.as_path()),
            _ => None,
        })
        .collect::<Vec<_>>();
    let path = match route {
        AudioRoute::None => return Ok(None),
        AudioRoute::Mix(labels) => {
            if destinations.is_empty() {
                return Err(Error::InvalidArgument(
                    "--audio-mix requires a mapped video output".into(),
                ));
            }
            let sources = labels
                .split(',')
                .map(|label| {
                    named_audio_source(graph, label.trim()).map(std::path::Path::to_path_buf)
                })
                .collect::<Result<Vec<_>>>()?;
            for destination in destinations {
                motionforge::io::validate_audio_mix_inputs(&sources, destination)?;
            }
            return Ok(Some(AudioJob::Mix(sources)));
        }
        AudioRoute::Named(label) => {
            if destinations.is_empty() {
                return Err(Error::InvalidArgument(
                    "--audio-input requires a mapped video output".into(),
                ));
            }
            Some(named_audio_source(graph, label)?)
        }
        AudioRoute::Primary if !destinations.is_empty() => {
            if let Some(input) = primary_input {
                input_audio_path(input)
            } else {
                graph.inputs.first().and_then(|binding| {
                    (still_image_path(&binding.path).is_none() && !binding.path.contains('%'))
                        .then(|| std::path::Path::new(&binding.path))
                })
            }
        }
        AudioRoute::Primary => None,
    };
    if let Some(path) = path.filter(|path| path.is_file())
        && motionforge::io::has_audio_stream(path)?
    {
        return Ok(Some(AudioJob::Copy(path.to_path_buf())));
    }
    if let AudioRoute::Named(label) = route {
        return Err(Error::InvalidArgument(format!(
            "audio input {label:?} has no audio stream or is not a local video"
        )));
    }
    Ok(None)
}

fn run_graph_with_outputs_control(
    graph_spec: FilterGraph,
    input_rate: &str,
    mut mapped_outputs: Vec<(String, Output)>,
    cache: Option<CachePaths>,
    primary_input: Option<Input>,
    mut control: RunControl<'_>,
    animation_document: Option<(Vec<NodeId>, AnimationSet)>,
) -> Result<()> {
    let frame_range = control.frame_range;
    let mut progress = RenderProgress {
        phase: RenderPhase::Preparing,
        completed_frames: 0,
        total_frames: frame_range
            .map(benchmark::BenchmarkFrameRange::frame_count)
            .or_else(|| {
                let input = primary_input.as_ref()?;
                if cache.as_ref().is_some_and(CachePaths::exists) {
                    return None;
                }
                known_legacy_frames(input)
            })
            .or_else(|| known_frame_count(&graph_spec)),
    };
    (control.report)(progress);
    validate_executable_graph(&graph_spec)?;
    validate_render_output_mapping(&graph_spec, &mapped_outputs)?;
    if frame_range.is_some() {
        for (_, output) in &mut mapped_outputs {
            if let Output::Video { path, .. } = output {
                if !path
                    .extension()
                    .and_then(std::ffi::OsStr::to_str)
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("mkv"))
                {
                    return Err(Error::InvalidArgument(
                        "benchmark ranges require an FFV1 Matroska (.mkv) video or a PNG sequence"
                            .into(),
                    ));
                }
                let path = std::mem::take(path);
                *output = Output::VideoVfr {
                    path,
                    codec: VideoCodec::Ffv1,
                };
            }
        }
    }
    let timed_video = mapped_outputs
        .iter()
        .any(|(_, output)| matches!(output, Output::VideoVfr { .. }));
    if timed_video
        && frame_range.is_none()
        && (cache.is_some()
            || primary_input.is_some()
            || mapped_outputs.iter().any(|(_, output)| {
                !matches!(output, Output::VideoVfr { .. } | Output::Sequence { .. })
            })
            || graph_spec.inputs.first().is_none_or(|primary| {
                still_image_path(&primary.path).is_some() || primary.path.contains('%')
            }))
    {
        return Err(Error::InvalidArgument(
            "--vfr requires a moving video primary, Matroska video or numbered PNG destinations, and no raw-frame cache".into(),
        ));
    }

    let grouped = mapped_outputs.len() > 1;
    if grouped {
        let outputs = mapped_outputs
            .iter()
            .map(|(_, output)| output.clone())
            .collect::<Vec<_>>();
        RunOutputGroup::preflight(&outputs)?;
    }
    let single_video = !grouped
        && matches!(
            mapped_outputs[0].1,
            Output::Video { .. } | Output::VideoVfr { .. }
        );
    let preflight_before_audio =
        single_video && matches!(control.audio, AudioRoute::Primary | AudioRoute::None);
    if preflight_before_audio {
        RunOutput::preflight_new_destination(&mapped_outputs[0].1)?;
    }
    let audio_job = resolve_audio_job(
        &graph_spec,
        primary_input.as_ref(),
        &mapped_outputs,
        control.audio,
    )?;
    let staged_output = grouped
        || control.staged_output
        || audio_job.is_some()
        || timed_video
        || single_video
        || mapped_outputs
            .iter()
            .any(|(_, output)| matches!(output, Output::Image { .. }));
    if staged_output && !grouped && !preflight_before_audio {
        RunOutput::preflight_new_destination(&mapped_outputs[0].1)?;
    }
    if primary_input.is_none() && all_static_graph_inputs(&graph_spec) {
        if frame_range.is_some_and(|range| range.start() != 0 || range.end() != 1) {
            return Err(Error::InvalidArgument(
                "only benchmark range 0..1 is available for a still primary".into(),
            ));
        }
        return run_still_graph_with_outputs_control(
            graph_spec,
            mapped_outputs,
            cache,
            control,
            animation_document,
        );
    }
    if graph_contains_panorama(&graph_spec) {
        return Err(Error::InvalidArgument(
            "Panorama currently requires an all-still graph with explicit still:<path> inputs"
                .into(),
        ));
    }
    if graph_contains_multifocus(&graph_spec) {
        return Err(Error::InvalidArgument(
            "Multifocus currently requires external still-image inputs; moving sources and upstream graph outputs are unsupported".into(),
        ));
    }
    validate_moving_graph_primary(&graph_spec)?;
    validate_multi_input_source_policy(&graph_spec)?;
    let input_policies = parse_input_policies(&graph_spec, control.input_policies)?;
    let cache_hit = cache.as_ref().is_some_and(CachePaths::exists);
    let cache_enabled = cache.is_some();
    let mut primary_input = primary_input;
    let input_started = control.measurements.is_some().then(std::time::Instant::now);
    let mut sources = graph_spec
        .inputs
        .iter()
        .enumerate()
        .map(|(index, binding)| {
            if index == 0 {
                if let Some(input) = primary_input.take() {
                    return Ok(GraphInputSource::Moving(Box::new(
                        FrameSequence::open_with_format(
                            input,
                            IoPixelFormat::Rgba8,
                            cache.clone(),
                        )?,
                    )));
                }
                open_graph_input_source(
                    &binding.path,
                    input_rate,
                    control.cancellation,
                    if graph_spec.inputs.len() == 1 {
                        cache.clone()
                    } else {
                        None
                    },
                )
            } else {
                open_graph_input_source(&binding.path, input_rate, control.cancellation, None)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let nominal_source_rate = sources[0].frame_rate();
    let output_rate = nominal_source_rate.or_else(|| {
        mapped_outputs
            .iter()
            .find_map(|(_, output)| output_frame_rate(output))
    });
    if let Some(rate) = output_rate {
        for (_, output) in &mut mapped_outputs {
            set_output_frame_rate(output, rate);
        }
    }
    let mut first_frames = sources
        .iter_mut()
        .map(|source| source.first_frame_with_cancellation(control.cancellation))
        .collect::<Result<Vec<_>>>()?;
    let timestamp_synchronization = uses_timestamp_synchronization(&graph_spec);
    let primary_cfr_rate = if timestamp_synchronization && !timed_video && frame_range.is_none() {
        Some(output_rate.ok_or_else(|| {
            Error::InvalidArgument(
                "timestamp-synchronized graph output requires a known constant frame rate; VFR primary output is not supported yet".into(),
            )
        })?)
    } else {
        None
    };
    validate_synchronized_frames(
        &graph_spec,
        &first_frames,
        &sources,
        None,
        !timestamp_synchronization,
    )?;
    let primary_descriptor = first_frames[0]
        .as_ref()
        .expect("moving primary source has a frame")
        .descriptor()?;
    if cache_hit || cache_enabled {
        let rate = sources[0].frame_rate().unwrap_or(FrameRate::new(25, 1)?);
        println!(
            "{} cache: {}x{}, {:?}, output fps {}/{}, start {}",
            if cache_hit { "read" } else { "streaming into" },
            primary_descriptor.image.extent.width,
            primary_descriptor.image.extent.height,
            primary_descriptor.image.format,
            rate.numerator(),
            rate.denominator(),
            primary_descriptor.index
        );
    }
    let descriptors = first_frames
        .iter()
        .zip(&sources)
        .map(|(frame, source)| {
            frame
                .as_ref()
                .or_else(|| source.resident_frame())
                .expect("every graph source has a descriptor frame")
                .descriptor()
        })
        .collect::<Result<Vec<_>>>()?;
    let input_extents = descriptors
        .iter()
        .map(|descriptor| descriptor.image.extent)
        .collect::<Vec<_>>();
    let mut timestamp_sampler = if timestamp_synchronization {
        Some(TimestampSampler::new(
            &graph_spec,
            &mut sources,
            &mut first_frames,
            &input_policies,
        )?)
    } else {
        None
    };
    if let Some((measurements, started)) = control.measurements.as_mut().zip(input_started) {
        measurements.record(HostStage::Decode, started.elapsed());
    }
    let mut timed_video_end = if timed_video && frame_range.is_none() {
        Some(resolve_vfr_end(
            &sources[0],
            primary_descriptor.timestamp.0,
            timestamp_sampler
                .as_ref()
                .and_then(TimestampSampler::trim_end),
        )?)
    } else {
        None
    };
    let graph_started = control.measurements.is_some().then(std::time::Instant::now);
    let (render_graph, graph_inputs, output_textures, _, _) = build_render_graph_for_animation(
        &graph_spec,
        &descriptors,
        None,
        animation_document.as_ref(),
    )?;
    let bound_animation = animation_document
        .as_ref()
        .filter(|(_, animation)| !animation.tracks().is_empty())
        .map(|(node_ids, animation)| {
            bind_animation_parameters(
                &render_graph,
                &graph_spec,
                node_ids,
                &output_textures,
                animation,
            )
        })
        .transpose()?;
    if let Some((measurements, started)) = control.measurements.as_mut().zip(graph_started) {
        measurements.record(HostStage::GraphPrepare, started.elapsed());
    }
    let mapped_labels = mapped_outputs
        .iter()
        .map(|(label, _)| label.clone())
        .collect::<Vec<_>>();
    let output_destinations = mapped_outputs
        .into_iter()
        .map(|(_, output)| output)
        .collect::<Vec<_>>();
    let mut output_writers = GraphOutputWriters::new(
        mapped_labels,
        output_destinations,
        staged_output,
        timed_video_end,
        audio_job.is_some(),
    )?;
    let session_started = control.measurements.is_some().then(std::time::Instant::now);
    let outputs = output_writers.graph_outputs(&graph_spec, &output_textures, &[])?;
    let mut session = GraphSession::new_with_inputs(
        render_graph,
        graph_inputs,
        &graph_spec.inputs[0].label,
        outputs,
        3,
    )
    .map_err(|error| {
        Error::InvalidArgument(format!("failed to initialize graph session: {error}"))
    })?;
    if let Some((measurements, started)) = control.measurements.as_mut().zip(session_started) {
        measurements.record(HostStage::GraphPrepare, started.elapsed());
        measurements.observe_adapter(session.adapter_identity());
        measurements.observe_primary_source(primary_descriptor.image.extent, nominal_source_rate);
    }
    output_writers.measurements = control.measurements;
    if frame_range.is_some() {
        output_writers.use_sequence_ordinal_clock();
    }
    let mut frame_count = 0_u64;
    let mut audio_start = primary_descriptor.timestamp.0;
    progress.phase = RenderPhase::Rendering;
    (control.report)(progress);
    if let Some(range) = frame_range {
        let window = process_benchmark_range(
            BenchmarkGraphRun {
                graph: &graph_spec,
                sources: &mut sources,
                sampler: timestamp_sampler.as_mut(),
                animation: bound_animation.as_ref(),
                extents: &input_extents,
                session: &mut session,
                writer: &mut output_writers,
                cancellation: control.cancellation,
                progress: &mut progress,
                report: control.report,
            },
            first_frames,
            range,
            timed_video,
        );
        match window {
            Ok((start, end)) => {
                audio_start = start;
                timed_video_end = end;
                frame_count = range.frame_count();
            }
            Err(error) => {
                let _ = drain_graph_session(
                    &mut session,
                    &mut output_writers,
                    &mut progress,
                    control.report,
                );
                return Err(error);
            }
        }
    } else if timestamp_synchronization {
        let first_primary = first_frames[0]
            .take()
            .expect("timestamp graph primary has a first frame");
        frame_count = match process_timestamped_graph(
            TimestampedGraphRun {
                graph: &graph_spec,
                sources: &mut sources,
                sampler: timestamp_sampler
                    .as_mut()
                    .expect("timestamp graph has a sampler"),
                animation: bound_animation.as_ref(),
                primary_cfr_rate,
                session: &mut session,
                writer: &mut output_writers,
                cancellation: control.cancellation,
                progress: &mut progress,
                report: control.report,
            },
            first_primary,
        ) {
            Ok(count) => count,
            Err(error) => {
                let _ = drain_graph_session(
                    &mut session,
                    &mut output_writers,
                    &mut progress,
                    control.report,
                );
                return Err(error);
            }
        };
        if frame_count == 0 {
            let _ = drain_graph_session(
                &mut session,
                &mut output_writers,
                &mut progress,
                control.report,
            );
            return Err(Error::InvalidArgument(
                "trim policies removed every primary frame".into(),
            ));
        }
    } else {
        if let Err(error) = process_graph_frames(
            GraphFrameInputs {
                graph: &graph_spec,
                sources: &sources,
                animation: bound_animation.as_ref(),
            },
            first_frames,
            &mut session,
            &mut output_writers,
            control.cancellation,
            &mut progress,
            control.report,
        ) {
            let _ = drain_graph_session(
                &mut session,
                &mut output_writers,
                &mut progress,
                control.report,
            );
            return Err(error);
        }
        frame_count += 1;
        loop {
            if control
                .cancellation
                .is_some_and(CancellationToken::is_cancelled)
            {
                break;
            }
            let next_frames = RunMeasurements::measure(
                output_writers.measurements.as_deref_mut(),
                HostStage::Decode,
                || {
                    sources
                        .iter_mut()
                        .map(|source| source.next_frame(control.cancellation))
                        .collect::<Result<Vec<_>>>()
                },
            );
            let next_frames = match next_frames {
                Ok(frames) => frames,
                Err(error) => {
                    let _ = drain_graph_session(
                        &mut session,
                        &mut output_writers,
                        &mut progress,
                        control.report,
                    );
                    return Err(error);
                }
            };
            if next_frames
                .iter()
                .zip(&sources)
                .all(|(frame, source)| frame.is_none() || source.is_still())
            {
                break;
            }
            let has_missing_moving = next_frames
                .iter()
                .zip(&sources)
                .any(|(frame, source)| frame.is_none() && !source.is_still());
            if has_missing_moving {
                let _ = drain_graph_session(
                    &mut session,
                    &mut output_writers,
                    &mut progress,
                    control.report,
                );
                return Err(Error::InvalidArgument(
                "multi-input sequences have different frame counts; no output will be finalized"
                    .into(),
            ));
            }
            if let Err(error) = validate_synchronized_frames(
                &graph_spec,
                &next_frames,
                &sources,
                Some(&input_extents),
                true,
            ) {
                let _ = drain_graph_session(
                    &mut session,
                    &mut output_writers,
                    &mut progress,
                    control.report,
                );
                return Err(error);
            }
            match process_graph_frames(
                GraphFrameInputs {
                    graph: &graph_spec,
                    sources: &sources,
                    animation: bound_animation.as_ref(),
                },
                next_frames,
                &mut session,
                &mut output_writers,
                control.cancellation,
                &mut progress,
                control.report,
            ) {
                Ok(()) => {}
                Err(_)
                    if control
                        .cancellation
                        .is_some_and(CancellationToken::is_cancelled) =>
                {
                    break;
                }
                Err(error) => {
                    let _ = drain_graph_session(
                        &mut session,
                        &mut output_writers,
                        &mut progress,
                        control.report,
                    );
                    return Err(error);
                }
            }
            frame_count += 1;
        }
    }
    progress.phase = RenderPhase::Draining;
    (control.report)(progress);
    drain_graph_session(
        &mut session,
        &mut output_writers,
        &mut progress,
        control.report,
    )?;
    if control
        .cancellation
        .is_some_and(CancellationToken::is_cancelled)
    {
        return Err(Error::Cancelled);
    }
    progress.phase = RenderPhase::Publishing;
    (control.report)(progress);
    if frame_range.is_some()
        && let Some(end) = timed_video_end
    {
        output_writers.set_timed_end(end)?;
    }
    let output_started = output_writers
        .measurements
        .is_some()
        .then(std::time::Instant::now);
    let finished = if let Some(job) = audio_job {
        let input_origin = audio_start;
        let window = if let Some(end) = timed_video_end {
            motionforge::io::AudioCopyWindow::new(input_origin, input_origin, end - input_origin)?
        } else {
            let rate = output_rate.ok_or_else(|| {
                Error::InvalidArgument("audio copy requires a known video output frame rate".into())
            })?;
            motionforge::io::AudioCopyWindow::with_cfr_duration(
                input_origin,
                0.0,
                rate,
                frame_count,
            )?
        };
        output_writers.finish_and_publish_audio(&job, window, control.cancellation)
    } else {
        output_writers.finish_and_publish(control.cancellation)
    };
    if let Some((measurements, started)) = output_writers.measurements.as_mut().zip(output_started)
    {
        measurements.record(HostStage::Encode, started.elapsed());
    }
    finished?;
    progress.phase = RenderPhase::Complete;
    (control.report)(progress);
    Ok(())
}

fn all_explicit_still_inputs(graph: &FilterGraph) -> bool {
    !graph.inputs.is_empty()
        && graph
            .inputs
            .iter()
            .all(|input| still_image_path(&input.path).is_some())
}

fn all_static_graph_inputs(graph: &FilterGraph) -> bool {
    !graph.inputs.is_empty()
        && graph
            .color_inputs()
            .all(|input| still_image_path(&input.path).is_some())
}

pub(crate) fn validate_tui_render_graph(graph: &FilterGraph) -> std::result::Result<(), String> {
    validate_tui_image_outputs(graph, 1)
}

pub(crate) fn validate_tui_multi_image_render_graph(
    graph: &FilterGraph,
    output_count: usize,
) -> std::result::Result<(), String> {
    if output_count < 2 {
        return Err("multiple-image F5 rendering requires at least two output destinations".into());
    }
    validate_tui_image_outputs(graph, output_count)
}

fn validate_tui_image_outputs(
    graph: &FilterGraph,
    output_count: usize,
) -> std::result::Result<(), String> {
    if graph.outputs.len() != output_count {
        return Err(format!(
            "TUI F5 has {} mapped image outputs but received {output_count} destinations",
            graph.outputs.len()
        ));
    }
    if graph.outputs.is_empty() {
        return Err("TUI F5 requires at least one mapped image output".into());
    }
    for output in &graph.outputs {
        if let Some(kind) = object_marker_output_kind(graph, &output.label) {
            return Err(format!(
                "TUI F5 image render cannot publish mapped Object Marker {kind} output {:?}; map only image outputs",
                output.label
            ));
        }
    }
    Ok(())
}

fn validate_render_output_mapping(
    graph: &FilterGraph,
    mapped_outputs: &[(String, Output)],
) -> Result<()> {
    if graph.outputs.len() != mapped_outputs.len() {
        return Err(Error::InvalidArgument(format!(
            "graph has {} mapped outputs but {} image destinations were supplied",
            graph.outputs.len(),
            mapped_outputs.len()
        )));
    }
    for (declared, (requested, _)) in graph.outputs.iter().zip(mapped_outputs) {
        if declared.label != *requested {
            return Err(Error::InvalidArgument(format!(
                "mapped output order mismatch: expected {:?}, received {:?}",
                declared.label, requested
            )));
        }
        if let Some(kind) = object_marker_output_kind(graph, requested) {
            return Err(Error::InvalidArgument(format!(
                "TUI image output {:?} is typed Object Marker {kind} data",
                requested
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_tui_object_marker_render_graph(
    graph: &FilterGraph,
    path_count: usize,
) -> std::result::Result<(), String> {
    if graph.outputs.len() != path_count {
        return Err(
            "Object Marker F5 requires one destination path for every mapped output".into(),
        );
    }
    if graph.outputs.is_empty()
        || graph
            .outputs
            .iter()
            .all(|output| object_marker_output_kind(graph, &output.label).is_none())
    {
        return Err(
            "Object Marker F5 requires at least one mapped labels or contours output".into(),
        );
    }
    if !all_explicit_still_inputs(graph) {
        return Err("Object Marker F5 currently requires still-image inputs".into());
    }
    Ok(())
}

fn object_marker_output_kind(graph: &FilterGraph, label: &str) -> Option<&'static str> {
    graph.nodes.iter().find_map(|node| {
        if !matches!(&node.operation, FilterOperation::ObjectMarker(settings)
            if label == format!("{}.labels", node.output)
                || (settings.contours && label == format!("{}.contours", node.output)))
        {
            return None;
        }
        if label.ends_with(".labels") {
            Some("labels")
        } else {
            Some("contours")
        }
    })
}

fn still_artifact_extension(graph: &FilterGraph, label: &str) -> &'static str {
    match object_marker_output_kind(graph, label) {
        Some("labels") => "mflabel",
        Some("contours") => "json",
        _ => "png",
    }
}

fn graph_contains_panorama(graph: &FilterGraph) -> bool {
    graph
        .nodes
        .iter()
        .any(|node| matches!(&node.operation, FilterOperation::Panorama(_)))
}

fn graph_contains_object_marker(graph: &FilterGraph) -> bool {
    graph
        .nodes
        .iter()
        .any(|node| matches!(&node.operation, FilterOperation::ObjectMarker(_)))
}

fn run_object_marker_command(
    input: PathBuf,
    labels: PathBuf,
    contours: Option<PathBuf>,
    threshold: u8,
    overwrite: bool,
    observer: &mut HeadlessProgress,
) -> Result<()> {
    let mut destinations = vec![labels];
    if let Some(contours) = contours {
        destinations.push(contours);
    }
    if !overwrite {
        object_marker_artifact::preflight_destinations(&destinations)
            .map_err(Error::InvalidArgument)?;
    }

    let input = input.to_str().ok_or_else(|| {
        Error::InvalidArgument("Object Marker input path must be valid UTF-8".into())
    })?;
    if !is_supported_still_path(input) {
        return Err(Error::InvalidArgument(format!(
            "Object Marker command accepts one still image with a supported image extension (.png, .jpg, .jpeg, .tif, .tiff, .bmp, or .webp): {input:?}"
        )));
    }

    let include_contours = destinations.len() == 2;
    let input_binding = format!("base=still:{input}");
    let expression =
        format!("[base]object-marker=threshold={threshold}:contours={include_contours}[marker]");
    let outputs = if include_contours {
        vec!["[marker.labels]".to_owned(), "[marker.contours]".to_owned()]
    } else {
        vec!["[marker.labels]".to_owned()]
    };
    let graph = filtergraph::parse(
        &[input_binding],
        &expression,
        filtergraph::Syntax::Ffmpeg,
        &outputs,
        false,
    )
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    render_object_marker_artifacts(graph, destinations, overwrite, &[], None, &mut |snapshot| {
        observer.emit(snapshot)
    })
}

fn render_object_marker_artifacts(
    graph: FilterGraph,
    mut paths: Vec<PathBuf>,
    overwrite: bool,
    sidecars: &[Option<&Path>],
    measurements: Option<&mut RunMeasurements>,
    report: &mut dyn FnMut(RenderProgress),
) -> Result<()> {
    let replacements = if overwrite {
        for path in &paths {
            let parent = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            if !parent.is_dir() {
                return Err(Error::InvalidArgument(format!(
                    "Object Marker destination parent {} is unavailable",
                    parent.display()
                )));
            }
        }
        prepare_file_replacements(&graph, sidecars, paths.iter_mut().collect())?
    } else {
        Vec::new()
    };
    render_with_replacements(replacements, report, |report| {
        run_still_object_marker_artifacts_with_control(graph, paths, None, measurements, report)
    })
}

pub(crate) fn run_tui_object_marker_artifacts(
    graph: FilterGraph,
    paths: Vec<std::path::PathBuf>,
    cancellation: CancellationToken,
    measurements: Option<&mut RunMeasurements>,
    report: impl FnMut(RenderProgress),
) -> Result<()> {
    run_still_object_marker_artifacts_with_control(
        graph,
        paths,
        Some(&cancellation),
        measurements,
        report,
    )
}

fn preflight_still_artifact_destinations(graph: &FilterGraph, paths: &[PathBuf]) -> Result<()> {
    if graph.outputs.len() != paths.len() {
        return Err(Error::InvalidArgument(
            "Object Marker map/output count mismatch".into(),
        ));
    }
    for (output, path) in graph.outputs.iter().zip(paths) {
        let expected = still_artifact_extension(graph, &output.label);
        if !path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case(expected))
        {
            return Err(Error::InvalidArgument(format!(
                "mapped output {:?} requires the .{expected} extension",
                output.label
            )));
        }
    }
    object_marker_artifact::preflight_destinations(paths).map_err(Error::InvalidArgument)
}

enum StillArtifact<'a> {
    Png,
    Labels(&'a ObjectMarkerBufferOutput),
    Contours {
        output: &'a ObjectMarkerBufferOutput,
        labels_binding: String,
        labels: &'a ObjectMarkerBufferOutput,
    },
}

struct SelectedStillArtifacts<'a> {
    outputs: GraphOutputs,
    requested: Vec<(String, StillArtifact<'a>)>,
    required_layouts: Vec<PanoramaLayoutOutput>,
}

const MAX_TRANSFER_BYTES: u64 = 1024 * 1024 * 1024;

fn select_still_artifact_outputs<'a>(
    graph: &FilterGraph,
    render_graph: &RenderGraph,
    textures: &HashMap<String, motionforge::TextureId>,
    panorama_layouts: &[PanoramaLayoutOutput],
    typed: &'a [ObjectMarkerBufferOutput],
) -> Result<SelectedStillArtifacts<'a>> {
    let image_labels = graph
        .outputs
        .iter()
        .filter(|output| object_marker_output_kind(graph, &output.label).is_none())
        .map(|output| output.label.clone())
        .collect::<Vec<_>>();
    let (image_bindings, image_mapping, required_layouts) = if image_labels.is_empty() {
        (GraphOutputs::default(), Vec::new(), Vec::new())
    } else {
        graph_outputs_for_mapped_textures(
            graph,
            &image_labels,
            "still-artifact-image",
            textures,
            panorama_layouts,
        )?
    };
    let mut image_bindings = image_bindings.into_bindings();
    let mut bindings = Vec::new();
    let mut requested = Vec::new();
    for (index, output) in graph.outputs.iter().enumerate() {
        let output_label = &output.label;
        if let Some((_, binding_name)) = image_mapping
            .iter()
            .find(|(label, _)| label == output_label)
        {
            let binding_index = image_bindings
                .iter()
                .position(|binding| &binding.name == binding_name)
                .expect("image mapping references its generated binding");
            let binding = image_bindings.remove(binding_index);
            let OutputResource::Texture(texture) = binding.resource else {
                unreachable!("image binding selects a texture")
            };
            let descriptor = render_graph.texture_desc(texture).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "mapped image {output_label:?} has no texture descriptor"
                ))
            })?;
            if descriptor.format != IoPixelFormat::Rgba8
                || descriptor.dimension != motionforge::prelude::ResourceDimension::D2
            {
                return Err(Error::InvalidArgument(format!(
                    "mapped image {output_label:?} must be a 2D RGBA8 texture"
                )));
            }
            requested.push((binding.name.clone(), StillArtifact::Png));
            bindings.push(binding);
            continue;
        }
        let output = typed
            .iter()
            .find(|entry| entry.output_label == *output_label)
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "mapped output {output_label:?} is not an Object Marker typed output"
                ))
            })?;
        let kind = if output.kind == ObjectMarkerBufferKind::Contours {
            let labels_label = output_label
                .strip_suffix(".contours")
                .map(|node| format!("{node}.labels"))
                .ok_or_else(|| {
                    Error::InvalidArgument(format!("invalid contour output label {output_label:?}"))
                })?;
            let labels = typed
                .iter()
                .find(|entry| {
                    entry.output_label == labels_label
                        && entry.kind == ObjectMarkerBufferKind::Labels
                })
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "contours output {output_label:?} has no associated labels buffer"
                    ))
                })?;
            let hidden = format!("object-marker-hidden-label-{index}");
            bindings.push(
                OutputBinding::new(hidden.clone(), OutputResource::Buffer(labels.buffer))
                    .with_buffer_range(BufferRange::new(0, labels.byte_len)),
            );
            StillArtifact::Contours {
                output,
                labels_binding: hidden,
                labels,
            }
        } else {
            StillArtifact::Labels(output)
        };
        let binding = format!("object-marker-output-{index}");
        bindings.push(
            OutputBinding::new(binding.clone(), OutputResource::Buffer(output.buffer))
                .with_buffer_range(BufferRange::new(0, output.byte_len)),
        );
        requested.push((binding, kind));
    }
    bindings.extend(image_bindings);
    let outputs = GraphOutputs::try_new(bindings).map_err(|error| {
        Error::InvalidArgument(format!("invalid Object Marker outputs: {error}"))
    })?;
    let known_readback = outputs
        .bindings()
        .iter()
        .try_fold(0u64, |sum, binding| {
            let size = match binding.resource {
                OutputResource::Buffer(_) => binding.buffer_range?.size,
                OutputResource::Texture(texture) => {
                    u64::try_from(render_graph.texture_desc(texture)?.byte_size()?).ok()?
                }
                _ => return None,
            };
            sum.checked_add(size)
        })
        .ok_or_else(|| Error::InvalidArgument("readback size overflow".into()))?;
    if known_readback > MAX_TRANSFER_BYTES {
        return Err(Error::InvalidArgument(format!(
            "Object Marker readback requires {known_readback} logical bytes, exceeding the CLI transfer budget of {MAX_TRANSFER_BYTES}"
        )));
    }
    Ok(SelectedStillArtifacts {
        outputs,
        requested,
        required_layouts,
    })
}

fn run_still_object_marker_artifacts_with_control(
    graph: FilterGraph,
    paths: Vec<std::path::PathBuf>,
    cancellation: Option<&CancellationToken>,
    mut measurements: Option<&mut RunMeasurements>,
    mut report: impl FnMut(RenderProgress),
) -> Result<()> {
    report(RenderProgress {
        phase: RenderPhase::Preparing,
        completed_frames: 0,
        total_frames: Some(1),
    });
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(Error::Cancelled);
    }
    validate_executable_graph(&graph)?;
    if !all_explicit_still_inputs(&graph) {
        return Err(Error::InvalidArgument(
            "Object Marker typed artifact outputs currently require an all-still graph".into(),
        ));
    }
    preflight_still_artifact_destinations(&graph, &paths)?;
    let sources = RunMeasurements::measure(measurements.as_deref_mut(), HostStage::Decode, || {
        graph
            .inputs
            .iter()
            .map(|input| open_graph_input_source(&input.path, "25/1", cancellation, None))
            .collect::<Result<Vec<_>>>()
    })?;
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(Error::Cancelled);
    }
    let graph_prepare_started = measurements.is_some().then(std::time::Instant::now);
    let descriptors = sources
        .iter()
        .enumerate()
        .map(|(index, source)| {
            source
                .resident_frame()
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "input {:?} is not a still image",
                        graph.inputs[index].label
                    ))
                })?
                .descriptor()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut primary = *descriptors
        .first()
        .ok_or_else(|| Error::InvalidArgument("Object Marker graph has no inputs".into()))?;
    primary.index = 0;
    primary.timestamp = Timestamp(0.0);
    let still_images = if graph_contains_multifocus(&graph) {
        Some(
            graph
                .inputs
                .iter()
                .zip(&sources)
                .map(|(input, source)| {
                    let frame = source.resident_frame().ok_or_else(|| {
                        Error::InvalidArgument(format!(
                            "still input {:?} contains no frame",
                            input.label
                        ))
                    })?;
                    Ok((input.label.clone(), frame.packed()?))
                })
                .collect::<Result<HashMap<_, _>>>()?,
        )
    } else {
        None
    };
    let (render_graph, graph_inputs, textures, panorama_layouts, typed) =
        build_render_graph_with_still_images(&graph, &descriptors, still_images.as_ref())?;
    let SelectedStillArtifacts {
        outputs,
        requested,
        required_layouts,
    } = select_still_artifact_outputs(&graph, &render_graph, &textures, &panorama_layouts, &typed)?;
    const MAX_LOGICAL_GPU_BYTES: u64 = 2 * 1024 * 1024 * 1024;
    const MAX_HOST_BYTES: u64 = 2 * 1024 * 1024 * 1024;
    let budget = KnownPayloadBudget {
        max_active_gpu_payload_bytes: MAX_LOGICAL_GPU_BYTES,
        max_transfer_staging_bytes: MAX_TRANSFER_BYTES,
        max_host_owned_payload_bytes: MAX_HOST_BYTES,
        max_idle_backend_pool_payload_bytes: 0,
    };
    let mut session = GraphSession::new_with_inputs(
        render_graph,
        graph_inputs,
        &graph.inputs[0].label,
        outputs,
        1,
    )
    .and_then(|session| session.with_known_payload_budget(budget))
    .map_err(|error| {
        Error::InvalidArgument(format!("Object Marker output preflight failed: {error}"))
    })?;
    if let Some((measurements, started)) = measurements.as_deref_mut().zip(graph_prepare_started) {
        measurements.record(HostStage::GraphPrepare, started.elapsed());
        measurements.observe_adapter(session.adapter_identity());
        measurements.observe_primary_source(primary.image.extent, None);
    }
    let inputs = graph
        .inputs
        .iter()
        .zip(&sources)
        .map(|(input, source)| {
            Ok(GraphSessionInput {
                name: &input.label,
                pixels: source.resident_pixels().ok_or_else(|| {
                    Error::InvalidArgument(format!("still input {:?} has no pixels", input.label))
                })?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(Error::Cancelled);
    }
    report(RenderProgress {
        phase: RenderPhase::Rendering,
        completed_frames: 0,
        total_frames: Some(1),
    });
    let execution_started = measurements.is_some().then(std::time::Instant::now);
    session.submit_inputs(primary, &inputs).map_err(|error| {
        Error::InvalidArgument(format!("Object Marker submission failed: {error}"))
    })?;
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().map_err(|error| {
            Error::InvalidArgument(format!("Object Marker execution failed: {error}"))
        })? {
            break batch;
        }
        if cancellation.is_some_and(CancellationToken::is_cancelled) {
            report(RenderProgress {
                phase: RenderPhase::Draining,
                completed_frames: 0,
                total_frames: Some(1),
            });
        }
        std::thread::yield_now();
    };
    if let Some((measurements, started)) = measurements.as_deref_mut().zip(execution_started) {
        measurements.record(HostStage::ExecutionReadback, started.elapsed());
        measurements.observe_batch(&batch.report);
        measurements.observe_frame(batch.descriptor.index, batch.descriptor.timestamp.0);
    }
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(Error::Cancelled);
    }
    let encode_started = measurements.is_some().then(std::time::Instant::now);
    panorama_output::validate_layout_batch(&batch, &required_layouts)
        .map_err(Error::InvalidArgument)?;
    let values = batch
        .outputs
        .iter()
        .map(|output| (output.name.as_str(), &output.value))
        .collect::<HashMap<_, _>>();
    let value = |name: &str| {
        values.get(name).copied().ok_or_else(|| {
            Error::InvalidArgument(format!("still artifact output {name:?} was not returned"))
        })
    };
    let buffer_bytes = |name: &str| {
        let GraphOutputValue::Buffer(buffer) = value(name)? else {
            return Err(Error::InvalidArgument(format!(
                "still artifact output {name:?} was not a buffer"
            )));
        };
        Ok(buffer.as_bytes())
    };
    let mut staged = Vec::with_capacity(requested.len());
    for ((binding, kind), path) in requested.into_iter().zip(paths) {
        let bytes = match kind {
            StillArtifact::Png => {
                let GraphOutputValue::Texture { descriptor, pixels } = value(&binding)? else {
                    return Err(Error::InvalidArgument(format!(
                        "still artifact output {binding:?} was not an image"
                    )));
                };
                object_marker_artifact::encode_png(
                    descriptor.extent.width,
                    descriptor.extent.height,
                    pixels,
                )
            }
            StillArtifact::Labels(output) => {
                let words =
                    object_marker_artifact::words_from_little_endian_bytes(buffer_bytes(&binding)?)
                        .map_err(Error::InvalidArgument)?;
                object_marker_artifact::encode_labels(
                    output.extent.width,
                    output.extent.height,
                    &words,
                )
            }
            StillArtifact::Contours {
                output,
                labels_binding,
                labels,
            } => {
                let descriptor = output.contours.as_ref().ok_or_else(|| {
                    Error::InvalidArgument("contour output is missing its descriptor".into())
                })?;
                let words = object_marker_artifact::words_from_little_endian_bytes(buffer_bytes(
                    &labels_binding,
                )?)
                .map_err(Error::InvalidArgument)?;
                object_marker_artifact::validate_label_words(
                    labels.extent.width,
                    labels.extent.height,
                    &words,
                )
                .map_err(Error::InvalidArgument)?;
                let rings = object_marker_artifact::decode_contours(
                    descriptor,
                    buffer_bytes(&binding)?,
                    &words,
                )
                .map_err(Error::InvalidArgument)?;
                object_marker_artifact::encode_contours(
                    output.extent.width,
                    output.extent.height,
                    &rings,
                )
            }
        }
        .map_err(Error::InvalidArgument)?;
        staged.push((path, bytes));
    }
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(Error::Cancelled);
    }
    report(RenderProgress {
        phase: RenderPhase::Publishing,
        completed_frames: 0,
        total_frames: Some(1),
    });
    let publication =
        object_marker_artifact::publish_artifacts(&staged).map_err(Error::InvalidArgument);
    if let Some((measurements, started)) = measurements.zip(encode_started) {
        measurements.record(HostStage::Encode, started.elapsed());
    }
    publication?;
    report(RenderProgress {
        phase: RenderPhase::Complete,
        completed_frames: 1,
        total_frames: Some(1),
    });
    Ok(())
}

fn graph_contains_multifocus(graph: &FilterGraph) -> bool {
    graph
        .nodes
        .iter()
        .any(|node| matches!(&node.operation, FilterOperation::Multifocus(_)))
}

fn run_still_graph_with_outputs_control(
    graph_spec: FilterGraph,
    mapped_outputs: Vec<(String, Output)>,
    cache: Option<CachePaths>,
    mut control: RunControl<'_>,
    animation_document: Option<(Vec<NodeId>, AnimationSet)>,
) -> Result<()> {
    if cache.is_some() {
        return Err(Error::InvalidArgument(
            "raw-frame caching is not supported for one-shot still graphs".into(),
        ));
    }
    if !control.input_policies.is_empty() {
        return Err(Error::InvalidArgument(
            "input policies apply only to moving graph sources".into(),
        ));
    }
    if mapped_outputs
        .iter()
        .any(|(_, output)| !matches!(output, Output::Sequence { .. } | Output::Image { .. }))
    {
        return Err(Error::InvalidArgument(
            "all-still graph outputs require a PNG image path or a numbered image-sequence pattern"
                .into(),
        ));
    }
    validate_render_output_mapping(&graph_spec, &mapped_outputs)?;

    let mut progress = RenderProgress {
        phase: RenderPhase::Preparing,
        completed_frames: 0,
        total_frames: Some(1),
    };
    (control.report)(progress);
    let labels = mapped_outputs
        .iter()
        .map(|(label, _)| label.clone())
        .collect::<Vec<_>>();
    let destinations = mapped_outputs
        .into_iter()
        .map(|(_, output)| output)
        .collect::<Vec<_>>();
    let mut output_writers =
        GraphOutputWriters::new(labels.clone(), destinations, true, None, false)?;
    progress.phase = RenderPhase::Rendering;
    (control.report)(progress);
    let measurements = control
        .measurements
        .as_deref_mut()
        .map_or(StillMeasurements::Omit, StillMeasurements::Render);
    let (frames, _) = render_still_graph_outputs_impl(
        &graph_spec,
        &labels,
        animation_document.as_ref(),
        control.cancellation,
        measurements,
        None,
        PreviewReadback::default(),
    )?;
    if control
        .cancellation
        .is_some_and(CancellationToken::is_cancelled)
    {
        return Err(Error::Cancelled);
    }

    RunMeasurements::measure(control.measurements, HostStage::Encode, || {
        for (index, (label, frame)) in frames.into_iter().enumerate() {
            if label != labels[index] {
                return Err(Error::InvalidArgument(format!(
                    "still graph output order changed: expected {:?}, received {label:?}",
                    labels[index]
                )));
            }
            output_writers.write_frame(index, &frame)?;
        }
        progress.phase = RenderPhase::Publishing;
        (control.report)(progress);
        output_writers.finish_and_publish(control.cancellation)
    })?;
    progress.completed_frames = 1;
    progress.phase = RenderPhase::Complete;
    (control.report)(progress);
    Ok(())
}

fn render_still_graph_with_timings(
    graph_spec: &FilterGraph,
    output_label: &str,
    animation_document: Option<&(Vec<NodeId>, AnimationSet)>,
    cancellation: Option<&CancellationToken>,
    preview_source: Option<Arc<FrameEnvelope>>,
    readback: PreviewReadback,
) -> Result<(FrameEnvelope, StillPreviewTimings)> {
    render_still_graph_impl(
        graph_spec,
        output_label,
        animation_document,
        cancellation,
        true,
        preview_source,
        readback,
    )
}

fn render_still_graph_impl(
    graph_spec: &FilterGraph,
    output_label: &str,
    animation_document: Option<&(Vec<NodeId>, AnimationSet)>,
    cancellation: Option<&CancellationToken>,
    measure_timings: bool,
    preview_source: Option<Arc<FrameEnvelope>>,
    readback: PreviewReadback,
) -> Result<(FrameEnvelope, StillPreviewTimings)> {
    let labels = [output_label.to_owned()];
    let (mut frames, timings) = render_still_graph_outputs_impl(
        graph_spec,
        &labels,
        animation_document,
        cancellation,
        if measure_timings {
            StillMeasurements::Preview
        } else {
            StillMeasurements::Omit
        },
        preview_source,
        readback,
    )?;
    Ok((frames.remove(0).1, timings))
}

enum StillMeasurements<'a> {
    Omit,
    Preview,
    Render(&'a mut RunMeasurements),
}

fn render_still_graph_outputs_impl(
    graph_spec: &FilterGraph,
    output_labels: &[String],
    animation_document: Option<&(Vec<NodeId>, AnimationSet)>,
    cancellation: Option<&CancellationToken>,
    measurements: StillMeasurements<'_>,
    preview_source: Option<Arc<FrameEnvelope>>,
    readback: PreviewReadback,
) -> Result<(Vec<(String, FrameEnvelope)>, StillPreviewTimings)> {
    let (measure_timings, mut render_measurements) = match measurements {
        StillMeasurements::Omit => (false, None),
        StillMeasurements::Preview => (true, None),
        StillMeasurements::Render(measurements) => (true, Some(measurements)),
    };
    if !all_static_graph_inputs(graph_spec) {
        return Err(Error::InvalidArgument(
            "one-shot graph execution requires every input to use still:<path>".into(),
        ));
    }
    validate_executable_graph(graph_spec)?;
    validate_multi_input_source_policy(graph_spec)?;
    let input_setup_started = measure_timings.then(std::time::Instant::now);
    let sources = if let Some(frame) = preview_source {
        vec![GraphInputSource::Still(frame)]
    } else {
        open_static_graph_color_sources(graph_spec, cancellation)?
    };
    let descriptors = graph_spec
        .color_inputs()
        .zip(&sources)
        .map(|(input, source)| {
            source
                .resident_frame()
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "still graph input {:?} did not decode to one owned frame",
                        input.label
                    ))
                })?
                .descriptor()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut primary_descriptor = *descriptors
        .first()
        .ok_or_else(|| Error::InvalidArgument("still graph has no inputs".into()))?;
    primary_descriptor.index = 0;
    primary_descriptor.timestamp = Timestamp(0.0);
    let input_setup = input_setup_started
        .map(|started| started.elapsed())
        .unwrap_or_default();
    if let Some(measurements) = &mut render_measurements {
        measurements.record(HostStage::Decode, input_setup);
    }

    let localized = readback.localize(
        graph_spec,
        &primary_descriptor,
        animation_document.is_some(),
    );
    let graph_build_started = measure_timings.then(std::time::Instant::now);
    let (render_graph, graph_inputs, output_textures, panorama_layouts, _object_marker_outputs) =
        if graph_contains_multifocus(graph_spec) {
            let still_images = graph_spec
                .color_inputs()
                .zip(&sources)
                .map(|(input, source)| {
                    let frame = source.resident_frame().ok_or_else(|| {
                        Error::InvalidArgument(format!(
                            "Multifocus input {:?} must be an external still-image source",
                            input.label
                        ))
                    })?;
                    let image = frame.packed().map_err(|error| {
                        Error::InvalidArgument(format!(
                            "Multifocus input {:?} must be packed RGBA8: {error}",
                            input.label
                        ))
                    })?;
                    Ok((input.label.clone(), image))
                })
                .collect::<Result<HashMap<_, _>>>()?;
            build_render_graph_for_animation(
                graph_spec,
                &descriptors,
                Some(&still_images),
                animation_document,
            )?
        } else {
            build_render_graph_for_preview(
                graph_spec,
                &descriptors,
                animation_document,
                readback.graph_input(localized),
            )?
        };
    let (outputs, mapping, required_layouts) = graph_outputs_for_mapped_textures(
        graph_spec,
        output_labels,
        "still-output",
        &output_textures,
        &panorama_layouts,
    )?;
    let bound_animation = animation_document
        .filter(|(_, animation)| !animation.tracks().is_empty())
        .map(|(node_ids, animation)| {
            bind_animation_parameters(
                &render_graph,
                graph_spec,
                node_ids,
                &output_textures,
                animation,
            )
        })
        .transpose()?;
    let graph_build = graph_build_started
        .map(|started| started.elapsed())
        .unwrap_or_default();
    if let Some(measurements) = &mut render_measurements {
        measurements.record(HostStage::GraphPrepare, graph_build);
    }
    let session_setup_started = measure_timings.then(std::time::Instant::now);
    let mut session = GraphSession::new_with_inputs(
        render_graph,
        graph_inputs,
        &graph_spec.inputs[0].label,
        outputs,
        1,
    )
    .map_err(|error| {
        Error::InvalidArgument(format!(
            "failed to initialize one-shot graph session: {error}"
        ))
    })?;
    if let Some(region) = readback.session_region(localized) {
        let binding_name = mapping
            .first()
            .map(|(_, binding)| binding.as_str())
            .ok_or_else(|| {
                Error::InvalidArgument("regional preview has no output binding".into())
            })?;
        session
            .set_output_readback_regions(&[OutputReadbackRegion::new(binding_name, region)])
            .map_err(|error| {
                Error::InvalidArgument(format!("failed to configure preview region: {error}"))
            })?;
    }
    let session_setup = session_setup_started
        .map(|started| started.elapsed())
        .unwrap_or_default();
    if let Some(measurements) = &mut render_measurements {
        measurements.record(HostStage::GraphPrepare, session_setup);
        measurements.observe_adapter(session.adapter_identity());
        measurements.observe_primary_source(primary_descriptor.image.extent, None);
    }
    let graph_session_inputs = graph_spec
        .color_inputs()
        .zip(&sources)
        .map(|(input, source)| {
            Ok(GraphSessionInput {
                name: &input.label,
                pixels: source.resident_pixels().ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "still graph input {:?} lost its owned RGBA pixels",
                        input.label
                    ))
                })?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let submit_readback_started = measure_timings.then(std::time::Instant::now);
    if let Some(animation) = &bound_animation {
        let snapshot = animation_snapshot(animation, &primary_descriptor)?;
        session
            .submit_inputs_with_parameters(primary_descriptor, &graph_session_inputs, snapshot)
            .map_err(|error| {
                Error::InvalidArgument(format!("one-shot graph submission failed: {error}"))
            })?;
    } else {
        session
            .submit_inputs(primary_descriptor, &graph_session_inputs)
            .map_err(|error| {
                Error::InvalidArgument(format!("one-shot graph submission failed: {error}"))
            })?;
    }
    let batch = loop {
        if let Some(cancellation) = cancellation
            && cancellation.is_cancelled()
        {
            return Err(Error::Cancelled);
        }
        if let Some(batch) = session
            .poll_outputs_completed()
            .map_err(|error| Error::InvalidArgument(format!("graph execution failed: {error}")))?
        {
            break batch;
        }
        std::thread::yield_now();
    };
    let submit_readback = submit_readback_started
        .map(|started| started.elapsed())
        .unwrap_or_default();
    if let Some(measurements) = &mut render_measurements {
        measurements.record(HostStage::ExecutionReadback, submit_readback);
        measurements.observe_batch(&batch.report);
        measurements.observe_frame(batch.descriptor.index, batch.descriptor.timestamp.0);
    }
    let output_finalization_started = measure_timings.then(std::time::Instant::now);
    let frames = envelopes_from_graph_outputs(batch, &mapping, &required_layouts)?;
    let output_finalization = output_finalization_started
        .map(|started| started.elapsed())
        .unwrap_or_default();
    Ok((
        frames,
        StillPreviewTimings {
            input_setup,
            graph_build,
            session_setup,
            submit_readback,
            output_finalization,
            region_processing_extent: localized.map(|plan| (plan.crop.width, plan.crop.height)),
        },
    ))
}

fn required_panorama_layouts(
    graph: &FilterGraph,
    output_label: &str,
    layouts: &[PanoramaLayoutOutput],
) -> Vec<PanoramaLayoutOutput> {
    let mut required_labels = HashSet::from([output_label.to_owned()]);
    let mut required = Vec::new();
    for node in graph.nodes.iter().rev() {
        if !required_labels.remove(&node.output) {
            continue;
        }
        if matches!(&node.operation, FilterOperation::Panorama(_))
            && let Some(layout) = layouts
                .iter()
                .find(|layout| layout.output_label == node.output)
        {
            required.push(layout.clone());
        }
        required_labels.extend(node.inputs.iter().cloned());
    }
    required.reverse();
    required
}

type MappedGraphOutputParts = (
    GraphOutputs,
    Vec<(String, String)>,
    Vec<PanoramaLayoutOutput>,
);

fn graph_outputs_for_mapped_textures(
    graph: &FilterGraph,
    labels: &[String],
    binding_prefix: &str,
    output_textures: &HashMap<String, motionforge::TextureId>,
    panorama_layouts: &[PanoramaLayoutOutput],
) -> Result<MappedGraphOutputParts> {
    if labels.is_empty() {
        return Err(Error::InvalidArgument(
            "graph requires at least one mapped image output".into(),
        ));
    }
    let mut bindings = Vec::new();
    let mut mapping = Vec::with_capacity(labels.len());
    let mut required_layouts = Vec::new();
    let mut seen_layouts = HashSet::new();
    for (index, label) in labels.iter().enumerate() {
        let texture = output_textures.get(label).copied().ok_or_else(|| {
            Error::InvalidArgument(format!("mapped output {label:?} is not executable"))
        })?;
        let binding_name = if labels.len() == 1 {
            binding_prefix.to_owned()
        } else {
            format!("{binding_prefix}-{index:04}")
        };
        bindings.push(OutputBinding::new(
            binding_name.clone(),
            OutputResource::Texture(texture),
        ));
        mapping.push((label.clone(), binding_name));
        for layout in required_panorama_layouts(graph, label, panorama_layouts) {
            if seen_layouts.insert(layout.binding_name.clone()) {
                required_layouts.push(layout);
            }
        }
    }
    for layout in &required_layouts {
        bindings.push(panorama_output::layout_binding(layout).map_err(Error::InvalidArgument)?);
    }
    let outputs = GraphOutputs::try_new(bindings)
        .map_err(|error| Error::InvalidArgument(format!("invalid graph outputs: {error}")))?;
    Ok((outputs, mapping, required_layouts))
}

fn envelopes_from_graph_outputs(
    batch: GraphOutputBatch,
    mapping: &[(String, String)],
    layouts: &[PanoramaLayoutOutput],
) -> Result<Vec<(String, FrameEnvelope)>> {
    panorama_output::validate_layout_batch(&batch, layouts).map_err(Error::InvalidArgument)?;
    let frame_index = batch.descriptor.index;
    let timestamp = batch.descriptor.timestamp.0;
    let color = batch.descriptor.color;
    let mut outputs = batch.outputs;
    mapping
        .iter()
        .map(|(label, binding_name)| {
            let index = outputs
                .iter()
                .position(|output| output.name == *binding_name)
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "graph session omitted texture output {binding_name:?} for {label:?}"
                    ))
                })?;
            let output = outputs.remove(index);
            let (descriptor, region, pixels) = match output.value {
                GraphOutputValue::Texture { descriptor, pixels } => (descriptor, None, pixels),
                GraphOutputValue::TextureRegion {
                    descriptor,
                    region,
                    pixels,
                } => (descriptor, Some(region), pixels),
                _ => {
                    return Err(Error::InvalidArgument(format!(
                        "graph output {binding_name:?} for {label:?} was not a texture"
                    )));
                }
            };
            let image = PackedImage::rgba8(
                region.map_or(descriptor.extent.width, |region| region.width),
                region.map_or(descriptor.extent.height, |region| region.height),
                pixels,
                color,
            )?;
            let frame = FrameEnvelope::new(frame_index, timestamp, FramePayload::Packed(image))?;
            Ok((label.clone(), frame))
        })
        .collect()
}

fn drain_graph_session(
    session: &mut GraphSession,
    output_writers: &mut GraphOutputWriters,
    progress: &mut RenderProgress,
    report: &mut dyn FnMut(RenderProgress),
) -> Result<()> {
    drain_pending_outputs(session, |batch, write| {
        if write {
            output_writers.write_batch(batch, progress, report)
        } else {
            output_writers.observe_batch(&batch);
            Ok(())
        }
    })
}

trait PendingOutputQueue {
    type Item;

    fn pending_len(&self) -> usize;
    fn poll_completed(&mut self) -> Result<Option<Self::Item>>;
}

fn drain_pending_outputs<Q: PendingOutputQueue>(
    session: &mut Q,
    mut consume: impl FnMut(Q::Item, bool) -> Result<()>,
) -> Result<()> {
    let mut first_error = None;
    while session.pending_len() > 0 {
        let pending_before_poll = session.pending_len();
        match session.poll_completed() {
            Ok(Some(processed)) => {
                if let Err(error) = consume(processed, first_error.is_none())
                    && first_error.is_none()
                {
                    first_error = Some(error);
                }
            }
            Ok(None) => std::thread::yield_now(),
            Err(error) => {
                first_error.get_or_insert(error);
                if session.pending_len() >= pending_before_poll {
                    return Err(first_error.expect("an error was recorded"));
                }
            }
        }
    }
    first_error.map_or(Ok(()), Err)
}

impl PendingOutputQueue for GraphSession {
    type Item = GraphOutputBatch;

    fn pending_len(&self) -> usize {
        GraphSession::pending_len(self)
    }

    fn poll_completed(&mut self) -> Result<Option<Self::Item>> {
        GraphSession::poll_outputs_completed(self)
            .map_err(|error| Error::InvalidArgument(format!("graph execution failed: {error}")))
    }
}

fn next_graph_frame(
    stream: &mut FrameSequence,
    cancellation: Option<&CancellationToken>,
) -> Result<Option<FrameEnvelope>> {
    if let Some(cancellation) = cancellation {
        let mut report = |_| {};
        stream.next_envelope_controlled(cancellation, &mut report)
    } else {
        stream.next_envelope()
    }
}

fn known_frame_count(graph: &FilterGraph) -> Option<u64> {
    let primary = graph.inputs.first()?;
    primary
        .path
        .contains('%')
        .then(|| numbered_sequence_frame_count(&primary.path).ok())
        .flatten()
}

fn known_legacy_frames(input: &Input) -> Option<u64> {
    match input {
        Input::Sequence {
            pattern,
            start_number: 1,
            ..
        } => numbered_sequence_frame_count(pattern.to_str()?).ok(),
        _ => None,
    }
}

struct NumberedSequencePattern<'a> {
    directory: &'a Path,
    prefix: &'a str,
    suffix: &'a str,
    width: usize,
}

impl NumberedSequencePattern<'_> {
    fn index_text<'a>(&self, file_name: &'a str) -> Option<&'a str> {
        file_name
            .strip_prefix(self.prefix)?
            .strip_suffix(self.suffix)
    }

    fn candidate_indices<'a>(&'a self, file_name: &'a str) -> impl Iterator<Item = u64> + 'a {
        let prefix_digits = self
            .prefix
            .bytes()
            .rev()
            .take_while(u8::is_ascii_digit)
            .count();
        let suffix_digits = self.suffix.bytes().take_while(u8::is_ascii_digit).count();
        file_name
            .split(|character: char| !character.is_ascii_digit())
            .filter_map(move |run| {
                let digits = run.get(prefix_digits..run.len().saturating_sub(suffix_digits))?;
                (digits.len() >= self.width)
                    .then(|| digits.parse().ok())
                    .flatten()
            })
    }

    fn frame_name(&self, index: u64) -> String {
        format!(
            "{}{index:0width$}{}",
            self.prefix,
            self.suffix,
            width = self.width
        )
    }
}

fn numbered_sequence_pattern(pattern: &str) -> Result<NumberedSequencePattern<'_>> {
    let path = std::path::Path::new(pattern);
    let file_name = path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .ok_or_else(|| Error::InvalidArgument(format!("invalid sequence path: {pattern:?}")))?;
    let marker = file_name.find('%').ok_or_else(|| {
        Error::InvalidArgument(format!(
            "expected numbered image sequence pattern, got {pattern:?}"
        ))
    })?;
    let bytes = file_name.as_bytes();
    let mut conversion_end = marker + 1;
    if bytes.get(conversion_end) == Some(&b'0') {
        conversion_end += 1;
        while bytes.get(conversion_end).is_some_and(u8::is_ascii_digit) {
            conversion_end += 1;
        }
    }
    if bytes.get(conversion_end) != Some(&b'd') || file_name[conversion_end + 1..].contains('%') {
        return Err(Error::InvalidArgument(format!(
            "multi-input sequence pattern must contain one %d or %0Nd placeholder: {pattern:?}"
        )));
    }
    let width = file_name[marker + 1..conversion_end]
        .strip_prefix('0')
        .and_then(|width| width.parse::<usize>().ok())
        .unwrap_or(0);
    let prefix = &file_name[..marker];
    let suffix = &file_name[conversion_end + 1..];
    let directory = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    Ok(NumberedSequencePattern {
        directory,
        prefix,
        suffix,
        width,
    })
}

fn numbered_sequence_frame_count(pattern: &str) -> Result<u64> {
    let parsed = numbered_sequence_pattern(pattern)?;
    if parsed.width > 20 {
        return Err(Error::InvalidArgument(
            "sequence frame count requires a bounded placeholder width".into(),
        ));
    }
    let mut indices = HashSet::new();
    for entry in std::fs::read_dir(parsed.directory)? {
        let name = entry?.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        for index in parsed.candidate_indices(name).filter(|index| *index > 0) {
            if parsed.directory.join(parsed.frame_name(index)).is_file() {
                indices.insert(index);
            }
        }
    }
    let mut count = 0_u64;
    while indices.contains(&(count + 1)) {
        count += 1;
    }
    if count == 0 {
        return Err(Error::InvalidArgument(format!(
            "numbered image sequence has no frame starting at index 1: {pattern:?}"
        )));
    }
    Ok(count)
}

fn validate_synchronized_frames(
    graph: &FilterGraph,
    frames: &[Option<FrameEnvelope>],
    sources: &[GraphInputSource],
    reference_extents: Option<&[motionforge::Extent]>,
    require_lockstep: bool,
) -> Result<()> {
    let primary = frames
        .first()
        .and_then(Option::as_ref)
        .or_else(|| sources.first().and_then(GraphInputSource::resident_frame))
        .ok_or_else(|| Error::InvalidArgument("graph has no moving primary input frame".into()))?;
    let primary_descriptor = primary.descriptor()?;
    if frames.len() != graph.inputs.len() || sources.len() != graph.inputs.len() {
        return Err(Error::InvalidArgument(
            "graph input frame/source count does not match the declared graph inputs".into(),
        ));
    }
    for (index, frame) in frames.iter().enumerate().skip(1) {
        let frame = frame
            .as_ref()
            .or_else(|| sources[index].resident_frame())
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "input '{}' contains no frame",
                    graph.inputs[index].label
                ))
            })?;
        let descriptor = frame.descriptor()?;
        if require_lockstep
            && !sources[index].is_still()
            && (descriptor.index != primary_descriptor.index
                || descriptor.timestamp != primary_descriptor.timestamp)
        {
            return Err(Error::InvalidArgument(format!(
                "input '{}' is not synchronized with primary input '{}' at frame {}",
                graph.inputs[index].label, graph.inputs[0].label, primary_descriptor.index
            )));
        }
        if descriptor.image.extent != primary_descriptor.image.extent
            && !is_blend_matte_input_only(graph, &graph.inputs[index].label)
        {
            return Err(Error::InvalidArgument(format!(
                "input '{}' has extent {}x{}, expected primary extent {}x{}",
                graph.inputs[index].label,
                descriptor.image.extent.width,
                descriptor.image.extent.height,
                primary_descriptor.image.extent.width,
                primary_descriptor.image.extent.height
            )));
        }
        if descriptor.image.format != primary_descriptor.image.format {
            return Err(Error::InvalidArgument(format!(
                "input '{}' has format {:?}, expected primary format {:?}",
                graph.inputs[index].label, descriptor.image.format, primary_descriptor.image.format
            )));
        }
    }
    if let Some(reference_extents) = reference_extents {
        if reference_extents.len() != frames.len() {
            return Err(Error::InvalidArgument(
                "input descriptor count changed during graph execution".into(),
            ));
        }
        for (index, frame) in frames.iter().enumerate() {
            let frame = frame
                .as_ref()
                .or_else(|| sources[index].resident_frame())
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "input '{}' contains no frame",
                        graph.inputs[index].label
                    ))
                })?;
            let descriptor = frame.descriptor()?;
            if descriptor.image.extent != reference_extents[index] {
                return Err(Error::InvalidArgument(format!(
                    "input '{}' changed extent from {}x{} to {}x{} during graph execution",
                    graph.inputs[index].label,
                    reference_extents[index].width,
                    reference_extents[index].height,
                    descriptor.image.extent.width,
                    descriptor.image.extent.height
                )));
            }
        }
    }
    Ok(())
}

fn is_blend_matte_input_only(graph: &FilterGraph, label: &str) -> bool {
    let mut used_as_matte = false;
    for node in &graph.nodes {
        for (slot, input) in node.inputs.iter().enumerate() {
            if input != label {
                continue;
            }
            if slot != 2 || !matches!(node.operation, FilterOperation::Blend(_)) {
                return false;
            }
            used_as_matte = true;
        }
    }
    used_as_matte
}

struct GraphFrameInputs<'a> {
    graph: &'a FilterGraph,
    sources: &'a [GraphInputSource],
    animation: Option<&'a BoundAnimation<'a>>,
}

fn process_graph_frames(
    inputs: GraphFrameInputs<'_>,
    frames: Vec<Option<FrameEnvelope>>,
    session: &mut GraphSession,
    writer: &mut GraphOutputWriters,
    cancellation: Option<&CancellationToken>,
    progress: &mut RenderProgress,
    report: &mut dyn FnMut(RenderProgress),
) -> Result<()> {
    let GraphFrameInputs {
        graph,
        sources,
        animation,
    } = inputs;
    let mut payloads = Vec::with_capacity(frames.len());
    let mut frame_descriptor = None;
    for (index, frame) in frames.into_iter().enumerate() {
        if let Some(frame) = frame {
            let (descriptor, pixels) = into_session_parts(frame)?;
            if index == 0 {
                frame_descriptor = Some(descriptor);
            }
            payloads.push(Some(pixels));
        } else if sources[index].is_still() {
            payloads.push(None);
        } else {
            return Err(Error::InvalidArgument(format!(
                "moving graph input '{}' has no frame for the primary timeline",
                graph.inputs[index].label
            )));
        }
    }
    while session.pending_len() >= 3 {
        if let Some(batch) = session
            .poll_outputs_completed()
            .map_err(|error| Error::InvalidArgument(format!("graph execution failed: {error}")))?
        {
            writer.write_batch(batch, progress, report)?;
        } else {
            std::thread::yield_now();
        }
    }
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(Error::Cancelled);
    }
    let bindings = graph
        .inputs
        .iter()
        .zip(payloads.iter().zip(sources))
        .map(|(binding, (pixels, source))| GraphSessionInput {
            name: &binding.label,
            pixels: pixels
                .as_deref()
                .or_else(|| source.resident_pixels())
                .expect("each graph input has moving or still pixels"),
        })
        .collect::<Vec<_>>();
    submit_graph_inputs(
        session,
        frame_descriptor.expect("all input frames were validated"),
        &bindings,
        animation,
    )?;
    if let Some(batch) = session
        .poll_outputs_completed()
        .map_err(|error| Error::InvalidArgument(format!("graph execution failed: {error}")))?
    {
        writer.write_batch(batch, progress, report)?;
    }
    Ok(())
}

#[cfg(test)]
fn write_processed(
    processed: motionforge::ProcessedFrame,
    writer: &mut RunOutput,
    progress: &mut RenderProgress,
    report: &mut dyn FnMut(RenderProgress),
) -> Result<()> {
    let image = PackedImage::rgba8(
        processed.descriptor.image.extent.width,
        processed.descriptor.image.extent.height,
        processed.pixels,
        processed.descriptor.color,
    )?;
    let envelope = FrameEnvelope::new(
        processed.descriptor.index,
        processed.descriptor.timestamp.0,
        FramePayload::Packed(image),
    )?;
    writer.write(&envelope)?;
    progress.completed_frames += 1;
    report(*progress);
    Ok(())
}

fn run_passthrough(
    input: Input,
    mut output: Output,
    cache: Option<CachePaths>,
    count_progress: bool,
    report: &mut dyn FnMut(RenderProgress),
) -> Result<()> {
    let mut progress = RenderProgress {
        total_frames: (count_progress && !cache.as_ref().is_some_and(CachePaths::exists))
            .then(|| known_legacy_frames(&input))
            .flatten(),
        ..RenderProgress::default()
    };
    report(progress);
    let staged_video = matches!(output, Output::Video { .. });
    let audio_source = if staged_video {
        RunOutput::preflight_new_destination(&output)?;
        input_audio_path(&input)
            .filter(|path| path.is_file())
            .map(|path| {
                motionforge::io::has_audio_stream(path)
                    .map(|has_audio| has_audio.then(|| path.to_path_buf()))
            })
            .transpose()?
            .flatten()
    } else {
        None
    };
    let mut frames = FrameSequence::open_with_format(input, IoPixelFormat::Rgba8, cache)?;
    if let Some(rate) = frames.frame_rate().or_else(|| output_frame_rate(&output)) {
        set_output_frame_rate(&mut output, rate);
    }
    let audio = audio_source
        .map(|source| {
            let rate = output_frame_rate(&output).ok_or_else(|| {
                Error::InvalidArgument("audio copy requires a known frame rate".into())
            })?;
            Ok::<_, Error>((source, rate))
        })
        .transpose()?;
    progress.phase = RenderPhase::Rendering;
    report(progress);
    let Some(first) = frames.next_envelope()? else {
        if audio.is_some() {
            return Err(Error::InvalidArgument(
                "audio copy requires a decoded primary video frame".into(),
            ));
        }
        progress.phase = RenderPhase::Complete;
        progress.total_frames = Some(0);
        report(progress);
        return Ok(());
    };
    let input_origin = first.pts_seconds;
    let mut writer = if audio.is_some() {
        RunOutput::staged_for_audio_copy(output)?
    } else if staged_video {
        RunOutput::staged(output)?
    } else {
        RunOutput::shared_sequence(output)?
    };
    writer.write(&first)?;
    progress.completed_frames = 1;
    report(progress);
    while let Some(frame) = frames.next_envelope()? {
        writer.write(&frame)?;
        progress.completed_frames += 1;
        report(progress);
    }
    progress.phase = RenderPhase::Publishing;
    report(progress);
    if let Some((source, rate)) = audio {
        let window = motionforge::io::AudioCopyWindow::with_cfr_duration(
            input_origin,
            0.0,
            rate,
            progress.completed_frames,
        )?;
        writer.finish_and_publish_audio(&source, window, None)?;
    } else {
        writer.finish_and_publish()?;
    }
    progress.phase = RenderPhase::Complete;
    report(progress);
    Ok(())
}

fn resolve_vfr_end(
    source: &GraphInputSource,
    first_pts: f64,
    trim_end: Option<f64>,
) -> Result<f64> {
    let GraphInputSource::Moving(primary) = source else {
        return Err(Error::InvalidArgument(
            "VFR primary is not a video stream".into(),
        ));
    };
    let end = primary.source_end_pts_seconds().ok_or_else(|| {
        Error::InvalidArgument(
            "--vfr requires a known end timestamp for the primary video stream".into(),
        )
    })?;
    let end = trim_end.map_or(end, |trim_end| end.min(trim_end));
    if end <= first_pts {
        return Err(Error::InvalidArgument(
            "VFR output has no frames before its end timestamp".into(),
        ));
    }
    Ok(end)
}

fn resolve_graph_destinations(
    graph: &FilterGraph,
    paths: &[PathBuf],
    vfr: bool,
) -> Result<Vec<(String, Output)>> {
    if paths.is_empty() {
        return Err(Error::InvalidArgument(
            "filtergraph execution requires -o/--output".into(),
        ));
    }
    if paths.len() != graph.outputs.len() {
        return Err(Error::InvalidArgument(format!(
            "filtergraph execution requires the same number of maps and -o/--output values; received {} maps and {} output paths",
            graph.outputs.len(),
            paths.len()
        )));
    }
    let default_rate = FrameRate::new(25, 1)?;
    let mapped_outputs = graph
        .outputs
        .iter()
        .zip(paths)
        .map(|(mapping, path)| {
            let output = graph_output(path, default_rate, 1)?;
            let output = if vfr {
                match output {
                    Output::Video { path, .. }
                        if path
                            .extension()
                            .and_then(std::ffi::OsStr::to_str)
                            .is_some_and(|extension| extension.eq_ignore_ascii_case("mkv")) =>
                    {
                        Output::VideoVfr {
                            path,
                            codec: VideoCodec::Ffv1,
                        }
                    }
                    output @ Output::Sequence { .. } => output,
                    _ => {
                        return Err(Error::InvalidArgument(
                            "--vfr destinations must be .mkv videos or numbered PNG sequences"
                                .into(),
                        ));
                    }
                }
            } else {
                output
            };
            Ok((mapping.label.clone(), output))
        })
        .collect::<Result<Vec<_>>>()?;
    if vfr
        && !mapped_outputs
            .iter()
            .any(|(_, output)| matches!(output, Output::VideoVfr { .. }))
    {
        return Err(Error::InvalidArgument(
            "--vfr requires at least one .mkv video destination".into(),
        ));
    }
    Ok(mapped_outputs)
}

fn graph_output(
    path: &std::path::Path,
    frame_rate: FrameRate,
    start_number: u32,
) -> Result<Output> {
    if path.to_string_lossy().contains('%') {
        Ok(Output::Sequence {
            pattern: path.to_path_buf(),
            format: SequenceFormat::Png,
            frame_rate,
            start_number,
        })
    } else {
        let extension = path
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or_default();
        match extension.to_ascii_lowercase().as_str() {
            "png" => {
                return Ok(Output::Image {
                    path: path.to_path_buf(),
                    format: motionforge::io::StillImageFormat::Png,
                });
            }
            "jpg" | "jpeg" | "tga" | "webp" => {
                return Err(Error::InvalidArgument(
                    "single-image graph output currently supports PNG only".into(),
                ));
            }
            _ => {}
        }
        Ok(Output::Video {
            path: path.to_path_buf(),
            frame_rate,
            codec: VideoCodec::Auto,
        })
    }
}

fn output_frame_rate(output: &Output) -> Option<FrameRate> {
    match output {
        Output::Video { frame_rate, .. } | Output::Sequence { frame_rate, .. } => Some(*frame_rate),
        Output::VideoVfr { .. } | Output::Image { .. } => None,
    }
}

fn set_output_frame_rate(output: &mut Output, rate: FrameRate) {
    match output {
        Output::Video { frame_rate, .. } | Output::Sequence { frame_rate, .. } => {
            *frame_rate = rate
        }
        Output::VideoVfr { .. } | Output::Image { .. } => {}
    }
}

fn into_session_parts(frame: FrameEnvelope) -> Result<(FrameDesc, Vec<u8>)> {
    let descriptor = frame.descriptor()?;
    let pixels = frame.into_packed()?.pixels;
    Ok((descriptor, pixels))
}

fn print_graph_text(document: &GraphDocument) -> String {
    let mut text = document.canonical_text();
    text.push_str("Mapped outputs: ");
    let outputs = document.mapped_outputs();
    for (index, output) in outputs.iter().enumerate() {
        if index != 0 {
            text.push_str(", ");
        }
        text.push('[');
        text.push_str(&output.label);
        text.push(']');
    }
    text.push('\n');
    text
}

fn run_exr(
    input: std::path::PathBuf,
    layer: String,
    channels: String,
    output: std::path::PathBuf,
    effect_args: EffectArgs,
) -> Result<()> {
    let mut document = motionforge::ImageDocument::read(&input)?;
    let channel_names = channels
        .split(',')
        .filter(|channel| !channel.is_empty())
        .collect::<Vec<_>>();
    if channel_names.is_empty() {
        return Err(Error::InvalidArgument(
            "EXR channels must contain at least one name".into(),
        ));
    }
    let selection = motionforge::PlaneSelection::new(layer, channel_names);
    let plane = document.select_plane(selection.clone())?;
    if effect_args.sobel {
        return Err(Error::InvalidArgument(
            "Sobel currently requires an RGBA8 input and is not available for EXR float planes"
                .into(),
        ));
    }
    let mut effects = parse_effects(effect_args)?;
    let Some(effects) = effects.as_mut() else {
        println!(
            "validated EXR plane {}x{} as {:?}",
            document.width,
            document.height,
            plane.texture_desc().format
        );
        return document.write(output);
    };
    let mut graph = RenderGraph::new();
    let descriptor = plane.texture_desc();
    let input_texture = graph
        .import_texture(descriptor)
        .map_err(|error| Error::InvalidArgument(format!("invalid EXR plane: {error}")))?;
    graph
        .add_upload(input_texture, plane.rgba32_float_bytes())
        .map_err(|error| Error::InvalidArgument(format!("invalid EXR upload: {error}")))?;
    let output_texture = effects
        .build(&mut graph, input_texture)
        .map_err(|error| Error::InvalidArgument(format!("failed to build EXR effects: {error}")))?;
    let plan = graph
        .finish()
        .map_err(|error| Error::InvalidArgument(format!("invalid EXR render plan: {error}")))?;
    let mut executor =
        Executor::new(WgpuBackend::new().map_err(|error| {
            Error::InvalidArgument(format!("failed to initialize GPU: {error}"))
        })?);
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Straight,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    executor
        .execute(&frame, &plan)
        .map_err(|error| Error::InvalidArgument(format!("EXR GPU execution failed: {error}")))?;
    let bytes = executor
        .backend_mut()
        .readback_rgba32_float(output_texture, document.width, document.height)
        .map_err(|error| Error::InvalidArgument(format!("EXR GPU readback failed: {error}")))?;
    let processed = motionforge::ImagePlane::from_rgba32_float_bytes(
        document.width,
        document.height,
        selection.channels.clone(),
        &bytes,
    )?;
    document.replace_plane(&selection, &processed)?;
    println!(
        "processed EXR plane {}x{} as {:?}",
        document.width,
        document.height,
        plane.texture_desc().format
    );
    document.write(output)
}

fn legacy_expression(args: EffectArgs) -> Option<String> {
    let mut filters = Vec::new();
    if args.sobel {
        filters.push("sobel".to_owned());
    }
    if let Some(blur) = args.blur {
        filters.push(format!("blur=radius={}:sigma={}", blur.radius, blur.sigma));
    }
    (!filters.is_empty()).then(|| filters.join(","))
}

fn parse_effects(args: EffectArgs) -> Result<Option<EffectChain>> {
    let mut chain = EffectChain::new();
    if args.sobel {
        chain.push(SobelEffect);
    }
    if let Some(blur) = args.blur {
        chain.push(GaussianBlurEffect::new(blur));
    }
    Ok((!chain.is_empty()).then_some(chain))
}

fn parse_frame_rate(value: &str) -> Result<FrameRateSpec> {
    if value.eq_ignore_ascii_case("auto") {
        return Ok(FrameRateSpec::Auto);
    }
    let (numerator, denominator) = value.split_once('/').ok_or_else(|| {
        Error::InvalidArgument("fps must be auto or a fraction such as 24/1 or 24000/1001".into())
    })?;
    let numerator = numerator
        .parse()
        .map_err(|_| Error::InvalidArgument("fps numerator must be a u32".into()))?;
    let denominator = denominator
        .parse()
        .map_err(|_| Error::InvalidArgument("fps denominator must be a u32".into()))?;
    FrameRate::new(numerator, denominator).map(FrameRateSpec::Constant)
}

#[cfg(test)]
mod tests {
    use super::*;
    use motionforge::ProcessedFrame;
    use motionforge::algorithms::{Blend, BlendMode, Exposure, blend_rgba8, exposure_rgba8};
    use motionforge::graph::GraphOutputs;
    use motionforge::io::{FrameSink, FrameWriter};
    use motionforge::prelude::{FrameDesc, TextureDesc, TextureUsage, Timestamp};
    use motionforge::{GraphOutputValue, GraphSessionInput, sobel_rgba8};
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    #[test]
    fn overwrite_zero_frame_completion_preserves_the_destination() {
        use crate::output_replacement::{FileReplacement, OutputReplacement};

        let directory = crate::artifact_file::create_temporary_directory(
            &std::env::temp_dir(),
            std::ffi::OsStr::new("motionforge-empty-replacement"),
        )
        .unwrap();
        let destination = directory.join("render.mkv");
        fs::write(&destination, b"existing output").unwrap();
        let replacement = FileReplacement::prepare(&destination, false)
            .unwrap()
            .unwrap();
        let expected = RenderProgress {
            phase: RenderPhase::Complete,
            total_frames: Some(0),
            ..RenderProgress::default()
        };
        let mut observations = Vec::new();
        let result = render_with_replacements(
            vec![OutputReplacement::File(replacement)],
            &mut |snapshot| observations.push(snapshot),
            |observe| {
                observe(expected);
                Ok(())
            },
        );
        let contents = fs::read(&destination).unwrap();
        let entries = fs::read_dir(&directory).unwrap().count();
        fs::remove_dir_all(&directory).unwrap();
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(contents, b"existing output");
        assert_eq!(observations, [expected]);
        assert_eq!(entries, 1);
    }

    fn preview_test_descriptor() -> TextureDesc {
        TextureDesc::rgba8_2d(
            17,
            13,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        )
    }

    fn preview_test_frame() -> FrameDesc {
        FrameDesc {
            image: preview_test_descriptor(),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        }
    }

    fn preview_test_pixels(seed: u8) -> Vec<u8> {
        (0..17 * 13)
            .flat_map(|pixel| {
                let value = seed.wrapping_add((pixel * 37 % 251) as u8);
                [value, value.wrapping_add(53), value.wrapping_add(109), 255]
            })
            .collect()
    }

    fn timestamp_test_frame(index: u64, pts: f64, value: u8) -> FrameEnvelope {
        FrameEnvelope::new(
            index,
            pts,
            FramePayload::Packed(
                PackedImage::rgba8(
                    1,
                    1,
                    vec![value, value, value, 255],
                    ColorMetadata {
                        color_space: ColorSpace::Srgb,
                        alpha_mode: AlphaMode::Straight,
                    },
                )
                .unwrap(),
            ),
        )
        .unwrap()
    }

    pub(super) fn write_tui_video_fixture(
        path: &std::path::Path,
        frames: &[Vec<u8>],
        setpts: Option<&str>,
    ) {
        write_tui_video_fixture_with_extent(path, frames, 17, 13, setpts);
    }

    fn write_tui_video_fixture_with_extent(
        path: &std::path::Path,
        frames: &[Vec<u8>],
        width: u32,
        height: u32,
        setpts: Option<&str>,
    ) {
        let mut command = std::process::Command::new("ffmpeg");
        let video_size = format!("{width}x{height}");
        command.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            &video_size,
            "-framerate",
            "4",
            "-i",
            "pipe:0",
        ]);
        if let Some(setpts) = setpts {
            command.args(["-vf", setpts, "-fps_mode", "vfr", "-enc_time_base", "1/4"]);
        } else {
            command.args(["-frames:v", &frames.len().to_string()]);
        }
        let mut child = command
            .args(["-c:v", "ffv1", "-pix_fmt", "rgba"])
            .arg(path)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("FFmpeg is required for timestamp preview fixtures");
        let mut stdin = child.stdin.take().expect("FFmpeg stdin should be piped");
        use std::io::Write;
        for frame in frames {
            stdin.write_all(frame).expect("FFmpeg should accept pixels");
        }
        drop(stdin);
        let output = child.wait_with_output().expect("FFmpeg should finish");
        assert!(
            output.status.success(),
            "FFmpeg preview fixture failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn selected_output(name: &str, texture: motionforge::TextureId) -> GraphOutputs {
        GraphOutputs::try_new(vec![OutputBinding::new(
            name,
            OutputResource::Texture(texture),
        )])
        .unwrap()
    }

    fn next_preview_batch(session: &mut GraphSession) -> motionforge::GraphOutputBatch {
        loop {
            if let Some(batch) = session.poll_outputs_completed().unwrap() {
                return batch;
            }
            std::thread::yield_now();
        }
    }

    fn assert_preview_pixels(actual: &[u8], expected: &[u8], label: &str) -> u8 {
        assert_eq!(actual.len(), expected.len(), "{label} byte length");
        let mut max_error = 0;
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let error = actual.abs_diff(*expected);
            max_error = max_error.max(error);
            assert!(
                error <= 2,
                "{label} byte {index}: GPU={actual}, CPU={expected}, tolerance=2"
            );
        }
        max_error
    }

    pub(super) fn is_gpu_unavailable_error(error: &str) -> bool {
        let error = error.to_ascii_lowercase();
        [
            "no adapter",
            "no suitable gpu adapters",
            "failed to find a suitable adapter",
        ]
        .iter()
        .any(|marker| error.contains(marker))
    }

    fn assert_preview_frames_equal(left: &PreviewFrame, right: &PreviewFrame, label: &str) {
        assert_eq!(
            left.output_label, right.output_label,
            "{label} output label"
        );
        assert_eq!(left.width, right.width, "{label} width");
        assert_eq!(left.height, right.height, "{label} height");
        assert_eq!(left.frame_index, right.frame_index, "{label} frame index");
        assert_eq!(
            left.timestamp_seconds, right.timestamp_seconds,
            "{label} timestamp"
        );
        assert_eq!(left.pixels, right.pixels, "{label} readback pixels");
    }

    #[test]
    fn tui_loads_object_marker_for_editing_and_reports_preview_and_render_limits() {
        let parsed = filtergraph::parse(
            &["base=still:unused.png".to_owned()],
            "[base]object-marker=threshold=128[split]",
            filtergraph::Syntax::Ffmpeg,
            &["[split.labels]".to_owned()],
            false,
        )
        .unwrap();
        let document = GraphDocument::from_filter_graph(parsed);
        let serialized = document.to_mfg();
        let loaded =
            GraphDocument::from_mfg(&serialized, &["base=still:unused.png".to_owned()], &[])
                .unwrap();
        let editor = editor_state::EditorState::from_document(loaded);
        let exported = editor.export().unwrap();
        let editable_graph = exported.into_filter_graph();
        let preview_error = validate_preview_graph(&editable_graph, "split.labels")
            .unwrap_err()
            .to_string();
        assert!(preview_error.contains("typed data outputs, not images"));
        let render_error = validate_tui_render_graph(&editable_graph).unwrap_err();
        assert!(render_error.contains("Object Marker labels output"));
        assert!(render_error.contains("map only image outputs"));
    }

    #[test]
    fn mixed_object_marker_graph_can_preview_its_selected_image_branch() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-tui-object-marker-image-preview-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).expect("preview fixture directory should be created");
        let input_path = directory.join("input.png");
        let source = preview_test_pixels(19);
        image::save_buffer(&input_path, &source, 17, 13, image::ColorType::Rgba8)
            .expect("deterministic preview input should be written");
        let graph = filtergraph::parse(
            &[format!("base=still:{}", input_path.display())],
            "[base]object-marker=threshold=128:contours=true[split];[base]sobel[edges]",
            filtergraph::Syntax::Ffmpeg,
            &["[edges]".into()],
            false,
        )
        .expect("mixed typed-data/image graph should parse");

        let preview = match run_tui_preview(graph.clone(), "edges".into()) {
            Ok(preview) => preview,
            Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
                eprintln!("SKIP required Metal mixed-branch preview: {error}");
                let _ = std::fs::remove_dir_all(&directory);
                return;
            }
            Err(error) => panic!("required Metal image-branch preview failed: {error}"),
        };
        assert_eq!(preview.output_label, "edges");
        assert_eq!((preview.width, preview.height), (17, 13));
        assert_preview_pixels(
            &preview.pixels,
            &sobel_rgba8(&source, 17, 13).unwrap(),
            "Object Marker mixed-graph selected image branch",
        );

        let typed_error = run_tui_preview(graph, "split.labels".into())
            .expect_err("a typed labels output must not be displayed as an image");
        assert!(
            typed_error.contains("split.labels") || typed_error.contains("typed"),
            "typed selected-output error should identify the output kind: {typed_error}"
        );
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn f5_accepts_a_mixed_graph_when_its_mapped_output_is_an_image() {
        let graph = filtergraph::parse(
            &["base=still:unused.png".into()],
            "[base]object-marker=threshold=128:contours=true[split];[base]sobel[edges]",
            filtergraph::Syntax::Ffmpeg,
            &["[edges]".into()],
            false,
        )
        .expect("mixed typed-data/image graph should parse");

        assert!(
            validate_tui_render_graph(&graph).is_ok(),
            "F5 should render the mapped image branch even when another branch emits Object Marker data"
        );
    }

    #[test]
    fn f5_rejects_a_mapped_object_marker_data_output() {
        let graph = filtergraph::parse(
            &["base=still:unused.png".into()],
            "[base]object-marker=threshold=128:contours=true[split];[base]sobel[edges]",
            filtergraph::Syntax::Ffmpeg,
            &["[split.labels]".into()],
            false,
        )
        .expect("typed mapped output should parse for a user-facing preflight rejection");

        let error = validate_tui_render_graph(&graph)
            .expect_err("F5 must not try to encode a typed labels buffer as an image");
        assert!(
            error.contains("split.labels") || error.contains("labels"),
            "F5 diagnostic should identify the mapped typed output: {error}"
        );
    }

    #[test]
    fn tui_object_marker_artifact_runner_honors_cancellation_before_input_setup() {
        let graph = filtergraph::parse(
            &["base=still:missing-input.png".into()],
            "[base]object-marker=threshold=128[split]",
            filtergraph::Syntax::Ffmpeg,
            &["[split.labels]".into()],
            false,
        )
        .expect("typed output graph should parse before cancellation");
        let cancellation = CancellationToken::new();
        cancellation.cancel();

        let result = run_tui_object_marker_artifacts(
            graph,
            vec![std::env::temp_dir().join("cancelled.mflabel")],
            cancellation,
            None,
            |_| {},
        );

        assert!(matches!(result, Err(Error::Cancelled)), "got {result:?}");
    }

    #[test]
    fn tui_object_marker_artifact_runner_drains_cancelled_gpu_work_without_publishing() {
        if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
            eprintln!(
                "SKIP Object Marker cancellation after submit: run with MOTIONFORGE_REQUIRE_GPU=1"
            );
            return;
        }
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "motionforge-object-marker-cancel-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let input = directory.join("empty.png");
        let width = 320_u32;
        let height = 180_u32;
        let mut pixels = vec![0; width as usize * height as usize * 4];
        for pixel in pixels.as_chunks_mut::<4>().0 {
            pixel[3] = 255;
        }
        image::save_buffer(&input, &pixels, width, height, image::ColorType::Rgba8).unwrap();
        let output = directory.join("labels.mflabel");
        let graph = filtergraph::parse(
            &[format!("base=still:{}", input.display())],
            "[base]object-marker=threshold=128[split]",
            filtergraph::Syntax::Ffmpeg,
            &["[split.labels]".into()],
            false,
        )
        .unwrap();
        let cancellation = CancellationToken::new();
        let cancel_from_progress = cancellation.clone();
        let mut phases = Vec::new();

        let result = run_tui_object_marker_artifacts(
            graph,
            vec![output.clone()],
            cancellation,
            None,
            |progress| {
                phases.push(progress.phase);
                if progress.phase == RenderPhase::Rendering {
                    cancel_from_progress.cancel();
                }
            },
        );

        assert!(matches!(result, Err(Error::Cancelled)), "got {result:?}");
        assert!(phases.contains(&RenderPhase::Rendering));
        assert!(!phases.contains(&RenderPhase::Publishing));
        assert!(!output.exists(), "cancelled artifact must not be published");
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn selected_nonterminal_preview_reads_the_requested_branch_without_changing_mapped_output() {
        let graph_spec = filtergraph::parse(
            &["base=unused.png".into()],
            "[base]sobel[edges];[base]blur=radius=1:sigma=0.75[final]",
            filtergraph::Syntax::Ffmpeg,
            &["[final]".into()],
            false,
        )
        .unwrap();
        let descriptors = [preview_test_frame()];
        let (render_graph, graph_inputs, output_textures, _, _) =
            build_render_graph(&graph_spec, &descriptors).unwrap();
        let selected_texture = *output_textures
            .get("edges")
            .expect("all lowered node outputs should remain addressable for preview");
        assert_eq!(graph_spec.outputs[0].label, "final");

        let mut session = match GraphSession::new_with_inputs(
            render_graph,
            graph_inputs,
            "base",
            selected_output("preview", selected_texture),
            1,
        ) {
            Ok(session) => session,
            Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
                eprintln!("SKIP selected intermediate preview: GPU unavailable: {error}");
                return;
            }
            Err(error) => panic!("required GPU preview session construction failed: {error}"),
        };
        let source = preview_test_pixels(7);
        session
            .submit_inputs(
                preview_test_frame(),
                &[GraphSessionInput {
                    name: "base",
                    pixels: &source,
                }],
            )
            .unwrap();
        let batch = next_preview_batch(&mut session);

        assert_eq!(batch.descriptor, preview_test_frame());
        assert_eq!(batch.outputs.len(), 1);
        assert_eq!(batch.outputs[0].name, "preview");
        assert_eq!(
            batch.outputs[0].resource,
            OutputResource::Texture(selected_texture)
        );
        let GraphOutputValue::Texture { pixels, .. } = &batch.outputs[0].value else {
            panic!("selected graph texture must be returned as pixels");
        };
        assert_preview_pixels(
            pixels,
            &sobel_rgba8(&source, 17, 13).unwrap(),
            "selected edges branch",
        );
    }

    #[test]
    fn selected_multi_input_shuffle_preview_uses_both_named_sources() {
        let graph_spec = filtergraph::parse(
            &["base=unused-a.png".into(), "overlay=unused-b.png".into()],
            "[base][overlay]shuffle=red=secondary.blue[combined]",
            filtergraph::Syntax::Ffmpeg,
            &["[combined]".into()],
            false,
        )
        .unwrap();
        let descriptors = [preview_test_frame(), preview_test_frame()];
        let (render_graph, graph_inputs, output_textures, _, _) =
            build_render_graph(&graph_spec, &descriptors).unwrap();
        let selected_texture = *output_textures
            .get("combined")
            .expect("multi-input node output should be addressable for preview");
        let mut session = match GraphSession::new_with_inputs(
            render_graph,
            graph_inputs,
            "base",
            selected_output("preview", selected_texture),
            1,
        ) {
            Ok(session) => session,
            Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
                eprintln!("SKIP selected multi-input preview: GPU unavailable: {error}");
                return;
            }
            Err(error) => panic!("required GPU preview session construction failed: {error}"),
        };
        let primary = preview_test_pixels(7);
        let secondary = preview_test_pixels(29);
        session
            .submit_inputs(
                preview_test_frame(),
                &[
                    GraphSessionInput {
                        name: "base",
                        pixels: &primary,
                    },
                    GraphSessionInput {
                        name: "overlay",
                        pixels: &secondary,
                    },
                ],
            )
            .unwrap();
        let batch = next_preview_batch(&mut session);

        assert_eq!(
            batch.outputs[0].resource,
            OutputResource::Texture(selected_texture)
        );
        let GraphOutputValue::Texture { pixels, .. } = &batch.outputs[0].value else {
            panic!("selected Shuffle texture must be returned as pixels");
        };
        let expected = primary
            .as_chunks::<4>()
            .0
            .iter()
            .zip(secondary.as_chunks::<4>().0)
            .flat_map(|(base, overlay)| [overlay[2], base[1], base[2], base[3]])
            .collect::<Vec<_>>();
        assert_preview_pixels(pixels, &expected, "selected multi-input Shuffle");
    }

    #[test]
    fn tui_preview_broadcasts_still_foreground_over_moving_primary() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-tui-still-preview-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let sequence_pattern = directory.join("base-%03d.png");
        let still_path = directory.join("overlay.png");
        let primary = preview_test_pixels(7);
        let second_primary = preview_test_pixels(41);
        let mut still = preview_test_pixels(29);
        for (index, pixel) in still.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            pixel[3] = [0, 64, 128, 192, 255][index % 5];
        }
        for (index, pixels) in [primary.clone(), second_primary].into_iter().enumerate() {
            image::save_buffer(
                directory.join(format!("base-{:03}.png", index + 1)),
                &pixels,
                17,
                13,
                image::ColorType::Rgba8,
            )
            .expect("primary preview sequence frame should be saved");
        }
        image::save_buffer(&still_path, &still, 17, 13, image::ColorType::Rgba8)
            .expect("still preview source should be saved");

        let graph = filtergraph::parse(
            &[
                format!("base={}", sequence_pattern.display()),
                format!("overlay=still:{}", still_path.display()),
            ],
            "[base][overlay]blend=mode=normal:opacity=1[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .expect("still-image preview graph should parse");
        let preview = match run_tui_preview(graph, "out".into()) {
            Ok(preview) => preview,
            Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
                eprintln!("SKIP still-image TUI preview: GPU unavailable: {error}");
                let _ = std::fs::remove_dir_all(&directory);
                return;
            }
            Err(error) => panic!("required GPU still-image TUI preview failed: {error}"),
        };

        assert_eq!(preview.output_label, "out");
        assert_eq!((preview.width, preview.height), (17, 13));
        assert_eq!(
            preview.frame_index, 0,
            "preview uses the primary first frame"
        );
        assert_eq!(preview.timestamp_seconds, 0.0);
        assert!(preview.timings.input_setup.is_some());
        assert!(preview.timings.graph_build.is_some());
        assert!(preview.timings.session_setup.is_some());
        assert!(preview.timings.submit_readback.is_some());
        assert!(preview.timings.combined_still_render.is_none());
        let config =
            motionforge::algorithms::Blend::new(motionforge::algorithms::BlendMode::Normal, 1.0)
                .unwrap();
        let expected = motionforge::algorithms::blend_rgba8(&primary, &still, 17, 13, config)
            .expect("CPU Blend oracle should accept preview fixtures");
        assert_preview_pixels(&preview.pixels, &expected, "still-image TUI Blend preview");

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn video_cursor_excludes_manifests_and_synchronized_moving_inputs() {
        for (primary, secondary, expected) in [
            ("clip.mkv", None, true),
            ("clip.mkv", Some("still:overlay.png"), true),
            ("clip.mkv", Some("second.mov"), false),
            ("frame-%03d.png", None, false),
            ("playlist.M3U8", None, false),
            ("manifest.mpd", None, false),
            ("segments.ffconcat", None, false),
        ] {
            let mut bindings = vec![format!("base={primary}")];
            if let Some(secondary) = secondary {
                bindings.push(format!("overlay={secondary}"));
            }
            let operation = if secondary.is_some() {
                "[base][overlay]blend=mode=normal[out]"
            } else {
                "[base]sobel[out]"
            };
            let graph = filtergraph::parse(
                &bindings,
                operation,
                filtergraph::Syntax::Ffmpeg,
                &["[out]".into()],
                false,
            )
            .expect("video cache eligibility graph should parse");
            assert_eq!(
                is_video_cursor_preview_graph(&graph),
                expected,
                "{bindings:?}"
            );
        }
    }

    #[test]
    fn tui_video_cursor_preserves_still_broadcast_and_recovers_after_eof() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-tui-video-cursor-still-preview-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let video_path = directory.join("base.mkv");
        let still_path = directory.join("overlay.png");
        let frames = [preview_test_pixels(7), preview_test_pixels(41)];
        let mut still = preview_test_pixels(29);
        for (index, pixel) in still.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            pixel[3] = [0, 64, 128, 192, 255][index % 5];
        }
        write_tui_video_fixture(&video_path, &frames, None);
        image::save_buffer(&still_path, &still, 17, 13, image::ColorType::Rgba8)
            .expect("still preview source should be saved");

        let graph = filtergraph::parse(
            &[
                format!("base={}", video_path.display()),
                format!("overlay=still:{}", still_path.display()),
            ],
            "[base][overlay]blend=mode=normal:opacity=1[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .expect("still-image preview graph should parse");
        let source_cache = Mutex::new(PreviewStillSourceCache::default());
        let result_cache = Mutex::new(PreviewResultCache::default());
        let run = |frame_index| {
            run_tui_preview_request_with_result_cache(
                graph.clone(),
                "out".into(),
                PreviewRequest {
                    cache_eligible: true,
                    quality: PreviewQuality::Full,
                    region: None,
                    frame_index,
                    animation_document: None,
                },
                &source_cache,
                &result_cache,
            )
        };
        let config =
            motionforge::algorithms::Blend::new(motionforge::algorithms::BlendMode::Normal, 1.0)
                .unwrap();
        assert!(run(2).unwrap_err().contains("past the end of input"));
        for ordinal in [1, 0, 1] {
            let preview = match run(ordinal) {
                Ok(preview) => preview,
                Err(error)
                    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1")
                        && is_gpu_unavailable_error(&error) =>
                {
                    eprintln!("SKIP video cursor still broadcast: GPU unavailable: {error}");
                    return;
                }
                Err(error) => panic!("video cursor still broadcast failed: {error}"),
            };
            assert_eq!((preview.width, preview.height), (17, 13));
            assert_eq!(preview.frame_index, ordinal);
            assert_eq!(preview.timestamp_seconds, ordinal as f64 / 4.0);
            let expected = motionforge::algorithms::blend_rgba8(
                &frames[ordinal as usize],
                &still,
                17,
                13,
                config,
            )
            .unwrap();
            assert_preview_pixels(&preview.pixels, &expected, "video cursor still broadcast");
        }
        let stats = source_cache
            .lock()
            .unwrap()
            .video_worker
            .as_ref()
            .unwrap()
            .stats;
        assert_eq!(stats.decoded_frames, 2);
        assert_eq!(stats.hits, 3);

        let all_stills = filtergraph::parse(
            &[
                format!("base=still:{}", still_path.display()),
                format!("overlay=still:{}", still_path.display()),
            ],
            "[base][overlay]blend=mode=normal[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .unwrap();
        run_tui_preview_with_source_cache(all_stills, "out".into(), &source_cache).unwrap();
        assert!(source_cache.lock().unwrap().video_worker.is_none());

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn still_preview_full_hd_timing_baseline() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-preview-full-hd-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let input_path = directory.join("input.png");
        let source = (0..1920 * 1080)
            .flat_map(|index| {
                let x = index % 1920;
                let y = index / 1920;
                [
                    (x * 13 + y * 7) as u8,
                    (x * 3 + y * 17) as u8,
                    (x * 19 + y * 5) as u8,
                    255,
                ]
            })
            .collect::<Vec<_>>();
        image::save_buffer(&input_path, &source, 1920, 1080, image::ColorType::Rgba8)
            .expect("full-HD deterministic preview fixture should be saved");
        let graph = || {
            filtergraph::parse(
                &[format!("base=still:{}", input_path.display())],
                "[base]sobel[out]",
                filtergraph::Syntax::Ffmpeg,
                &["[out]".into()],
                false,
            )
            .expect("full-HD Sobel preview graph should parse")
        };
        let run_sample = |sample: &str| {
            let preview = match run_tui_preview(graph(), "out".into()) {
                Ok(preview) => preview,
                Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
                    eprintln!("SKIP full-HD preview timing baseline: GPU unavailable: {error}");
                    let _ = std::fs::remove_dir_all(&directory);
                    return None;
                }
                Err(error) => panic!("required full-HD preview timing baseline failed: {error}"),
            };
            assert_eq!((preview.width, preview.height), (1920, 1080));
            assert!(preview.timings.combined_still_render.is_some());
            assert!(preview.timings.input_setup.is_some());
            assert!(preview.timings.graph_build.is_some());
            assert!(preview.timings.session_setup.is_some());
            assert!(preview.timings.submit_readback.is_some());
            assert_preview_pixels(
                &preview.pixels,
                &sobel_rgba8(&source, 1920, 1080).unwrap(),
                "full-HD preview Sobel",
            );
            eprintln!(
                "preview-baseline {sample}: input={:?}; graph={:?}; session={:?}; submit_readback={:?}; output_finalization={:?}; still_combined_host={:?}; total_host={:?}; viewer_worker=not-measured (headless baseline); transfer_counters=unavailable",
                preview.timings.input_setup,
                preview.timings.graph_build,
                preview.timings.session_setup,
                preview.timings.submit_readback,
                preview.timings.output_finalization,
                preview.timings.combined_still_render,
                preview.elapsed,
            );
            Some(preview)
        };

        let Some(_) = run_sample("warmup") else {
            return;
        };
        for sample in 1..=3 {
            let Some(_) = run_sample(&format!("sample-{sample}")) else {
                return;
            };
        }
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn moving_sequence_preview_records_stage_timing_with_cpu_parity() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-moving-preview-timing-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let sequence_pattern = directory.join("frame-%03d.png");
        let source = (0..640 * 360)
            .flat_map(|index| {
                let x = index % 640;
                let y = index / 640;
                [
                    (x * 13 + y * 7) as u8,
                    (x * 3 + y * 17) as u8,
                    (x * 19 + y * 5) as u8,
                    255,
                ]
            })
            .collect::<Vec<_>>();
        for frame_index in 1..=2 {
            let pixels = if frame_index == 1 {
                source.clone()
            } else {
                source
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|pixel| [pixel[2], pixel[0], pixel[1], pixel[3]])
                    .collect()
            };
            image::save_buffer(
                directory.join(format!("frame-{frame_index:03}.png")),
                &pixels,
                640,
                360,
                image::ColorType::Rgba8,
            )
            .expect("moving preview sequence fixture should be saved");
        }
        let graph = || {
            filtergraph::parse(
                &[format!("base={}", sequence_pattern.display())],
                "[base]sobel[out]",
                filtergraph::Syntax::Ffmpeg,
                &["[out]".into()],
                false,
            )
            .expect("moving preview Sobel graph should parse")
        };
        let mut oracle = None;
        for sample in 0..=3 {
            let preview = match run_tui_preview(graph(), "out".into()) {
                Ok(preview) => preview,
                Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
                    eprintln!("SKIP moving preview timing: GPU unavailable: {error}");
                    let _ = std::fs::remove_dir_all(&directory);
                    return;
                }
                Err(error) => panic!("required moving preview timing failed: {error}"),
            };
            assert_eq!(preview.output_label, "out");
            assert_eq!((preview.width, preview.height), (640, 360));
            assert_eq!(preview.frame_index, 0);
            assert_eq!(preview.timestamp_seconds, 0.0);
            assert!(preview.timings.input_setup.is_some());
            assert!(preview.timings.graph_build.is_some());
            assert!(preview.timings.session_setup.is_some());
            assert!(preview.timings.submit_readback.is_some());
            assert!(preview.timings.output_finalization.is_some());
            assert!(preview.timings.combined_still_render.is_none());
            let expected = sobel_rgba8(&source, 640, 360).unwrap();
            assert_preview_pixels(&preview.pixels, &expected, "moving sequence Sobel preview");
            let label = if sample == 0 {
                "warmup".to_owned()
            } else {
                format!("sample-{sample}")
            };
            eprintln!(
                "moving-preview {label}: input={:?}; graph={:?}; session={:?}; submit_readback={:?}; output_finalization={:?}; render_worker={:?}; output_bytes={}; transfer_counters=unavailable",
                preview.timings.input_setup,
                preview.timings.graph_build,
                preview.timings.session_setup,
                preview.timings.submit_readback,
                preview.timings.output_finalization,
                preview.elapsed,
                preview.pixels.len(),
            );
            oracle = Some(expected);
        }
        assert!(oracle.is_some());
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn moving_sequence_preview_selects_requested_non_first_frame_with_cpu_parity() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-moving-preview-frame-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let sequence_pattern = directory.join("frame-%03d.png");
        let frames = [
            preview_test_pixels(7),
            preview_test_pixels(41),
            preview_test_pixels(89),
        ];
        for (frame_index, pixels) in frames.iter().enumerate() {
            image::save_buffer(
                directory.join(format!("frame-{:03}.png", frame_index + 1)),
                pixels,
                17,
                13,
                image::ColorType::Rgba8,
            )
            .expect("moving preview frame fixture should be saved");
        }
        let graph = filtergraph::parse(
            &[format!("base={}", sequence_pattern.display())],
            "[base]sobel[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .expect("moving preview graph should parse");

        let preview = match run_tui_preview_at_frame(graph, "out".into(), 1) {
            Ok(preview) => preview,
            Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
                eprintln!("SKIP requested-frame preview: GPU unavailable: {error}");
                let _ = std::fs::remove_dir_all(&directory);
                return;
            }
            Err(error) => panic!("required GPU requested-frame preview failed: {error}"),
        };

        assert_eq!(preview.output_label, "out");
        assert_eq!((preview.width, preview.height), (17, 13));
        assert_eq!(
            preview.frame_index, 1,
            "preview reports the requested ordinal"
        );
        assert_eq!(
            preview.timestamp_seconds, 0.04,
            "preview path currently declares 25 fps"
        );
        let expected = sobel_rgba8(&frames[1], 17, 13).unwrap();
        assert_preview_pixels(
            &preview.pixels,
            &expected,
            "requested sequence frame Sobel preview",
        );

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn moving_sequence_preview_rejects_frame_past_end_without_returning_another_frame() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-moving-preview-frame-end-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let sequence_pattern = directory.join("frame-%03d.png");
        for frame_index in 0..2 {
            image::save_buffer(
                directory.join(format!("frame-{:03}.png", frame_index + 1)),
                &preview_test_pixels(7 + frame_index as u8),
                17,
                13,
                image::ColorType::Rgba8,
            )
            .expect("moving preview frame fixture should be saved");
        }
        let graph = filtergraph::parse(
            &[format!("base={}", sequence_pattern.display())],
            "[base]sobel[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .expect("moving preview graph should parse");

        let result = run_tui_preview_at_frame(graph, "out".into(), 2);
        assert!(
            result.is_err(),
            "a frame past sequence EOF must not silently show the last decoded frame"
        );
        let error = result.unwrap_err();
        assert!(error.contains("frame") || error.contains("end"), "{error}");

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn requested_preview_cache_rejects_nonzero_still_frame_before_returning_cached_frame_zero() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-preview-still-frame-cache-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let still_path = directory.join("input.png");
        image::save_buffer(
            &still_path,
            &preview_test_pixels(31),
            17,
            13,
            image::ColorType::Rgba8,
        )
        .expect("still preview fixture should be saved");
        let graph = || {
            filtergraph::parse(
                &[format!("base=still:{}", still_path.display())],
                "[base]sobel[out]",
                filtergraph::Syntax::Ffmpeg,
                &["[out]".into()],
                false,
            )
            .expect("still preview graph should parse")
        };
        let request = |frame_index| PreviewRequest {
            cache_eligible: true,
            quality: PreviewQuality::Full,
            region: None,
            frame_index,
            animation_document: None,
        };
        let source_cache = Mutex::new(PreviewStillSourceCache::default());
        let result_cache = Mutex::new(PreviewResultCache::default());
        let cached = match run_tui_preview_request_with_result_cache(
            graph(),
            "out".into(),
            request(0),
            &source_cache,
            &result_cache,
        ) {
            Ok(preview) => preview,
            Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
                eprintln!("SKIP still preview cache contract: GPU unavailable: {error}");
                let _ = std::fs::remove_dir_all(&directory);
                return;
            }
            Err(error) => panic!("required GPU frame-zero cache priming failed: {error}"),
        };
        assert_eq!(cached.frame_index, 0);
        assert_eq!(cached.timings.result_cache_hit, Some(false));
        assert_eq!(result_cache.lock().unwrap().entry_count(), 1);

        let nonzero = run_tui_preview_request_with_result_cache(
            graph(),
            "out".into(),
            request(1),
            &source_cache,
            &result_cache,
        );
        let error = match nonzero {
            Err(error) => error,
            Ok(preview) => panic!(
                "still-image frame 1 must be rejected before cache lookup; got frame {} with cache hit {:?}",
                preview.frame_index, preview.timings.result_cache_hit
            ),
        };
        assert!(error.contains("moving primary input"), "{error}");
        assert_eq!(
            result_cache.lock().unwrap().entry_count(),
            1,
            "rejected frame navigation must preserve the prepopulated cache entry"
        );

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn moving_sequence_preview_selects_last_ordinal_with_cpu_parity() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-moving-preview-last-frame-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let sequence_pattern = directory.join("frame-%03d.png");
        let frames = [
            preview_test_pixels(13),
            preview_test_pixels(47),
            preview_test_pixels(97),
        ];
        for (index, pixels) in frames.iter().enumerate() {
            image::save_buffer(
                directory.join(format!("frame-{:03}.png", index + 1)),
                pixels,
                17,
                13,
                image::ColorType::Rgba8,
            )
            .expect("last-frame sequence fixture should be saved");
        }
        let graph = filtergraph::parse(
            &[format!("base={}", sequence_pattern.display())],
            "[base]sobel[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .expect("last-frame preview graph should parse");

        let preview = match run_tui_preview_at_frame(graph, "out".into(), 2) {
            Ok(preview) => preview,
            Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
                eprintln!("SKIP last-frame preview: GPU unavailable: {error}");
                let _ = std::fs::remove_dir_all(&directory);
                return;
            }
            Err(error) => panic!("required GPU last-frame preview failed: {error}"),
        };

        assert_eq!(preview.frame_index, 2);
        assert_eq!(preview.timestamp_seconds, 0.08);
        let expected = sobel_rgba8(&frames[2], 17, 13).unwrap();
        assert_preview_pixels(
            &preview.pixels,
            &expected,
            "last sequence frame Sobel preview",
        );

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn tui_video_ordinal_preview_selects_nonfirst_and_final_frames_with_cpu_parity() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-tui-video-ordinal-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let video_path = directory.join("three-frames.mkv");
        let frames = [
            preview_test_pixels(17),
            preview_test_pixels(63),
            preview_test_pixels(121),
        ];
        write_tui_video_fixture(&video_path, &frames, None);
        let graph = filtergraph::parse(
            &[format!("base={}", video_path.display())],
            "[base]sobel[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .expect("video ordinal preview graph should parse");

        for (ordinal, expected_pts) in [(1, 0.25), (2, 0.5)] {
            let preview = match run_tui_preview_at_frame(graph.clone(), "out".into(), ordinal) {
                Ok(preview) => preview,
                Err(error)
                    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1")
                        && is_gpu_unavailable_error(&error) =>
                {
                    eprintln!("SKIP video ordinal preview: GPU unavailable: {error}");
                    let _ = std::fs::remove_dir_all(&directory);
                    return;
                }
                Err(error) => panic!("required GPU video ordinal preview failed: {error}"),
            };

            assert_eq!(preview.output_label, "out");
            assert_eq!((preview.width, preview.height), (17, 13));
            assert_eq!(preview.frame_index, ordinal, "actual decoded frame index");
            assert_eq!(
                preview.timestamp_seconds, expected_pts,
                "actual decoded PTS"
            );
            let expected = sobel_rgba8(&frames[ordinal as usize], 17, 13).unwrap();
            assert_preview_pixels(
                &preview.pixels,
                &expected,
                &format!("video ordinal {ordinal} Sobel preview"),
            );
        }

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    #[ignore = "release performance matrix for repeated video preview navigation"]
    fn tui_video_preview_navigation_paired_release_matrix() {
        const WIDTH: u32 = 640;
        const HEIGHT: u32 = 360;
        const FRAME_COUNT: usize = 62;
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-tui-video-navigation-baseline-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let video_path = directory.join("navigation.mkv");
        let frames = (0..FRAME_COUNT)
            .map(|frame_index| {
                (0..WIDTH as usize * HEIGHT as usize)
                    .flat_map(|pixel_index| {
                        let x = pixel_index % WIDTH as usize;
                        let y = pixel_index / WIDTH as usize;
                        let frame = frame_index as u8;
                        [
                            (x * 13 + y * 7 + frame as usize * 17) as u8,
                            (x * 3 + y * 17 + frame as usize * 29) as u8,
                            (x * 19 + y * 5 + frame as usize * 43) as u8,
                            255,
                        ]
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        write_tui_video_fixture_with_extent(&video_path, &frames, WIDTH, HEIGHT, None);
        let graph = || {
            filtergraph::parse(
                &[format!("base={}", video_path.display())],
                "[base]sobel[out]",
                filtergraph::Syntax::Ffmpeg,
                &["[out]".into()],
                false,
            )
            .expect("navigation baseline graph should parse")
        };
        let requests = [0_u64, 60, 61, 60, 5];
        let expected =
            requests.map(|ordinal| sobel_rgba8(&frames[ordinal as usize], WIDTH, HEIGHT).unwrap());
        let pilot = std::env::var("MOTIONFORGE_VIDEO_PREVIEW_PILOT").as_deref() == Ok("1");
        let (warmup_pairs, measured_pairs) = if pilot { (1, 3) } else { (5, 31) };
        let mut trip_ratios = Vec::new();
        let mut cold_ratios = Vec::new();
        let run = |cached: bool| {
            let cache = Mutex::new(PreviewStillSourceCache::default());
            let previews = requests.map(|ordinal| {
                run_tui_preview_impl_at_frame(
                    graph(),
                    "out".into(),
                    cached.then_some(&cache),
                    PreviewReadback::default(),
                    ordinal,
                    None,
                )
                .unwrap_or_else(|error| panic!("required GPU navigation failed: {error}"))
            });
            let cache = cache.lock().unwrap();
            if cached {
                let stats = cache.video_worker.as_ref().unwrap().stats;
                assert_eq!(stats.decoded_frames, FRAME_COUNT as u64);
                assert_eq!(stats.hits, 2);
                assert_eq!(stats.reopens, 0);
                assert_eq!(
                    cache.retained_bytes(),
                    FRAME_COUNT * WIDTH as usize * HEIGHT as usize * 4
                );
                assert!(cache.retained_bytes() <= PREVIEW_VIDEO_FRAME_CACHE_LIMIT_BYTES);
            }
            (previews, cache.retained_bytes())
        };
        for pair in 0..warmup_pairs + measured_pairs {
            let ((baseline, _), (candidate, retained)) = if pair % 2 == 0 {
                (run(false), run(true))
            } else {
                let candidate = run(true);
                (run(false), candidate)
            };
            for (step, ((before, after), expected)) in
                baseline.iter().zip(&candidate).zip(&expected).enumerate()
            {
                assert_eq!((before.width, before.height), (WIDTH, HEIGHT));
                assert_eq!((before.width, before.height), (after.width, after.height));
                assert_eq!(before.frame_index, requests[step]);
                assert_eq!(before.frame_index, after.frame_index);
                assert_eq!(before.timestamp_seconds, requests[step] as f64 / 4.0);
                assert_eq!(before.timestamp_seconds, after.timestamp_seconds);
                assert_eq!(before.pixels, after.pixels, "pair {pair}, step {step}");
                assert_preview_pixels(&after.pixels, expected, "navigation CPU reference");
                eprintln!(
                    "navigation pair={pair} step={step} retained={retained} baseline={:?} candidate={:?} baseline_stages={:?} candidate_stages={:?}",
                    before.elapsed, after.elapsed, before.timings, after.timings,
                );
            }
            if pair >= warmup_pairs {
                let total = |previews: &[PreviewFrame]| {
                    previews
                        .iter()
                        .map(|frame| frame.elapsed.as_secs_f64())
                        .sum::<f64>()
                };
                trip_ratios.push(total(&candidate) / total(&baseline));
                cold_ratios
                    .push(candidate[0].elapsed.as_secs_f64() / baseline[0].elapsed.as_secs_f64());
            }
        }
        trip_ratios.sort_by(f64::total_cmp);
        cold_ratios.sort_by(f64::total_cmp);
        let trip_median = trip_ratios[measured_pairs / 2];
        let cold_median = cold_ratios[measured_pairs / 2];
        eprintln!(
            "navigation pairs={measured_pairs} trip_median={trip_median:.4} cold_median={cold_median:.4} trip_ratios={trip_ratios:?} cold_ratios={cold_ratios:?}"
        );
        assert!(
            trip_median <= 0.95,
            "trip ratio {trip_median:.4} exceeds 0.95"
        );
        assert!(
            cold_median <= 1.05,
            "cold ratio {cold_median:.4} exceeds 1.05"
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn video_preview_cursor_reuses_forward_and_recent_backward_ordinals_with_pts() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-video-preview-cursor-reuse-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let video_path = directory.join("cursor.mkv");
        let frames = (0..6)
            .map(|index| preview_test_pixels(19 + index * 23))
            .collect::<Vec<_>>();
        write_tui_video_fixture(&video_path, &frames, None);
        let path = video_path.to_str().unwrap();
        let mut cache = VideoPreviewCursorCache::with_byte_limit(16 * 1024);

        let frame_three = cache.frame_at(path, 3).unwrap().unwrap();
        assert_eq!(frame_three.descriptor().unwrap().index, 3);
        assert_eq!(frame_three.pts_seconds, 0.75);
        assert_eq!(frame_three.packed().unwrap().pixels, frames[3]);
        assert_eq!(cache.decoded_frame_count(), 4);

        let frame_four = cache.frame_at(path, 4).unwrap().unwrap();
        assert_eq!(frame_four.descriptor().unwrap().index, 4);
        assert_eq!(frame_four.pts_seconds, 1.0);
        assert_eq!(frame_four.packed().unwrap().pixels, frames[4]);
        assert_eq!(
            cache.decoded_frame_count(),
            5,
            "forward step decodes only its delta"
        );

        let repeated_three = cache.frame_at(path, 3).unwrap().unwrap();
        assert_eq!(repeated_three.descriptor().unwrap().index, 3);
        assert_eq!(repeated_three.pts_seconds, 0.75);
        assert_eq!(repeated_three.packed().unwrap().pixels, frames[3]);
        assert_eq!(
            cache.decoded_frame_count(),
            5,
            "cache hit must not decode again"
        );
        assert_eq!(cache.cache_hits(), 1);

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn video_preview_cursor_evicts_by_payload_bytes_and_reopens_for_evicted_frames() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-video-preview-cursor-budget-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let video_path = directory.join("budget.mkv");
        let frames = (0..5)
            .map(|index| preview_test_pixels(31 + index * 29))
            .collect::<Vec<_>>();
        write_tui_video_fixture(&video_path, &frames, None);
        let path = video_path.to_str().unwrap();
        let frame_bytes = 17 * 13 * 4;
        let mut cache = VideoPreviewCursorCache::with_byte_limit(frame_bytes * 2);

        for ordinal in 0..3 {
            cache.frame_at(path, ordinal).unwrap().unwrap();
        }
        assert!(
            cache.retained_bytes() <= frame_bytes * 2,
            "retained payload must never exceed the configured byte budget"
        );
        assert_eq!(cache.retained_bytes(), frame_bytes * 2);

        cache.frame_at(path, 1).unwrap().unwrap();
        assert_eq!(
            cache.cache_hits(),
            1,
            "the cache hit promotes frame one in the LRU"
        );
        let evicted_zero = cache.frame_at(path, 0).unwrap().unwrap();
        assert_eq!(evicted_zero.descriptor().unwrap().index, 0);
        assert_eq!(evicted_zero.pts_seconds, 0.0);
        assert_eq!(evicted_zero.packed().unwrap().pixels, frames[0]);
        assert_eq!(
            cache.reopen_count(),
            1,
            "an evicted backward request reopens the decoder"
        );
        assert!(cache.retained_bytes() <= frame_bytes * 2);

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn video_preview_cursor_seeks_an_evicted_observed_ordinal() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-video-preview-cursor-seek-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("indexed.mkv");
        let output = std::process::Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=80x48:r=8:d=24",
                "-vf",
                "setpts=PTS+2/TB+floor(N/5)",
                "-fps_mode",
                "passthrough",
                "-g",
                "8",
                "-c:v",
                "ffv1",
            ])
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );

        let frame_bytes = 80 * 48 * 4;
        let mut cache = VideoPreviewCursorCache::with_byte_limit(2 * frame_bytes);
        let path_text = path.to_str().unwrap();
        assert_eq!(cache.frame_at(path_text, 185).unwrap().unwrap().index, 185);
        let mut truth =
            FrameSequence::open_with_format(Input::video(&path), IoPixelFormat::Rgba8, None)
                .unwrap();
        let expected = (0..=140)
            .filter_map(|index| {
                let frame = truth.next_envelope().unwrap().unwrap();
                (index >= 139).then_some(frame)
            })
            .collect::<Vec<_>>();

        let count_before_seek = cache.decoded_frame_count();
        for expected in expected {
            let actual = cache.frame_at(path_text, expected.index).unwrap().unwrap();
            assert_eq!(actual.descriptor().unwrap(), expected.descriptor().unwrap());
            assert_eq!(
                actual.packed().unwrap().pixels,
                expected.packed().unwrap().pixels
            );
        }
        assert_eq!(
            cache.reopen_count(),
            0,
            "observed backward seek keeps its decoder"
        );
        let seek_work = cache.decoded_frame_count() - count_before_seek;
        assert!(seek_work < 32, "indexed seek decoded {seek_work} frames");
        assert!(cache.retained_bytes() <= 2 * frame_bytes);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn video_preview_cursor_invalidates_replaced_source_files() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-video-preview-cursor-replaced-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let video_path = directory.join("source.mkv");
        let replacement_path = directory.join("replacement.mkv");
        let original = [preview_test_pixels(43), preview_test_pixels(79)];
        let replacement = [preview_test_pixels(131), preview_test_pixels(177)];
        write_tui_video_fixture(&video_path, &original, None);
        write_tui_video_fixture(&replacement_path, &replacement, None);
        let path = video_path.to_str().unwrap();
        let mut cache = VideoPreviewCursorCache::with_byte_limit(16 * 1024);

        let original_frame = cache.frame_at(path, 0).unwrap().unwrap();
        assert_eq!(original_frame.packed().unwrap().pixels, original[0]);
        std::fs::rename(&replacement_path, &video_path).unwrap();

        let replacement_frame = cache.frame_at(path, 0).unwrap().unwrap();
        assert_eq!(replacement_frame.descriptor().unwrap().index, 0);
        assert_eq!(replacement_frame.pts_seconds, 0.0);
        assert_eq!(replacement_frame.packed().unwrap().pixels, replacement[0]);
        assert_eq!(
            cache.cache_hits(),
            0,
            "replaced source must not reuse old pixels"
        );

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn video_preview_cursor_bypasses_reuse_when_source_identity_is_unavailable() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-video-preview-cursor-no-identity-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let video_path = directory.join("source.mkv");
        let frames = [preview_test_pixels(53), preview_test_pixels(101)];
        write_tui_video_fixture(&video_path, &frames, None);
        let path = video_path.to_str().unwrap();
        let mut cache = VideoPreviewCursorCache::with_byte_limit(16 * 1024);

        let first = cache
            .frame_at_with_identity(path, 0, None)
            .unwrap()
            .unwrap();
        let second = cache
            .frame_at_with_identity(path, 0, None)
            .unwrap()
            .unwrap();
        assert_eq!(first.descriptor().unwrap().index, 0);
        assert_eq!(second.descriptor().unwrap().index, 0);
        assert_eq!(first.packed().unwrap().pixels, frames[0]);
        assert_eq!(second.packed().unwrap().pixels, frames[0]);
        assert_eq!(cache.retained_bytes(), 0);
        assert_eq!(cache.cache_hits(), 0);
        assert_eq!(cache.decoded_frame_count(), 2);

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn video_preview_cursor_recovers_after_eof_when_requested_frame_was_evicted() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-video-preview-cursor-eof-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let video_path = directory.join("eof.mkv");
        let frames = [
            preview_test_pixels(61),
            preview_test_pixels(89),
            preview_test_pixels(117),
        ];
        write_tui_video_fixture(&video_path, &frames, None);
        let path = video_path.to_str().unwrap();
        let mut cache = VideoPreviewCursorCache::with_byte_limit(frames[0].len());

        let last = cache.frame_at(path, 2).unwrap().unwrap();
        assert_eq!(last.descriptor().unwrap().index, 2);
        assert_eq!(last.pts_seconds, 0.5);
        assert!(cache.frame_at(path, 3).unwrap().is_none(), "expected EOF");

        let recovered = cache.frame_at(path, 0).unwrap().unwrap();
        assert_eq!(recovered.descriptor().unwrap().index, 0);
        assert_eq!(recovered.pts_seconds, 0.0);
        assert_eq!(recovered.packed().unwrap().pixels, frames[0]);
        assert_eq!(cache.reopen_count(), 1);
        assert!(cache.retained_bytes() <= frames[0].len());

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn tui_video_ordinal_past_eof_fails_before_gpu_setup() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-tui-video-ordinal-eof-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let video_path = directory.join("three-frames.mkv");
        let frames = [
            preview_test_pixels(17),
            preview_test_pixels(63),
            preview_test_pixels(121),
        ];
        write_tui_video_fixture(&video_path, &frames, None);
        let graph = filtergraph::parse(
            &[format!("base={}", video_path.display())],
            "[base]sobel[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .expect("video ordinal preview graph should parse");

        let error = run_tui_preview_at_frame(graph, "out".into(), 3)
            .expect_err("video ordinal past EOF must not produce a preview");
        assert!(error.contains("past the end of input \"base\""), "{error}");

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn tui_video_ordinal_uses_primary_pts_for_vfr_secondary_and_broadcasts_still() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-tui-video-ordinal-sync-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let primary_path = directory.join("primary.mkv");
        let secondary_path = directory.join("secondary-vfr.mkv");
        let still_path = directory.join("still.png");
        let primary_frames = [
            preview_test_pixels(11),
            preview_test_pixels(51),
            preview_test_pixels(111),
        ];
        let secondary_frames = [
            preview_test_pixels(29),
            preview_test_pixels(79),
            preview_test_pixels(169),
        ];
        let still_pixels = preview_test_pixels(203);
        write_tui_video_fixture(&primary_path, &primary_frames, None);
        write_tui_video_fixture(
            &secondary_path,
            &secondary_frames,
            Some("setpts='if(eq(N,0),0,if(eq(N,1),1,4))'"),
        );
        image::save_buffer(&still_path, &still_pixels, 17, 13, image::ColorType::Rgba8)
            .expect("still secondary fixture should be saved");
        let graph = filtergraph::parse(
            &[
                format!("base={}", primary_path.display()),
                format!("overlay={}", secondary_path.display()),
                format!("matte=still:{}", still_path.display()),
            ],
            "[base][overlay]blend=mode=normal:opacity=1[merged];[merged][matte]blend=mode=normal:opacity=1[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .expect("timestamp-synchronized ordinal graph should parse");

        let preview = match run_tui_preview_at_frame(graph, "out".into(), 2) {
            Ok(preview) => preview,
            Err(error)
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1")
                    && is_gpu_unavailable_error(&error) =>
            {
                eprintln!(
                    "SKIP timestamp-synchronized video ordinal preview: GPU unavailable: {error}"
                );
                let _ = std::fs::remove_dir_all(&directory);
                return;
            }
            Err(error) => {
                panic!("required GPU timestamp-synchronized ordinal preview failed: {error}")
            }
        };

        assert_eq!(preview.frame_index, 2, "primary decoded ordinal");
        assert_eq!(preview.timestamp_seconds, 0.5, "primary decoded PTS");
        let blend = Blend::new(BlendMode::Normal, 1.0).unwrap();
        let primary_and_secondary =
            blend_rgba8(&primary_frames[2], &secondary_frames[1], 17, 13, blend).unwrap();
        let expected = blend_rgba8(&primary_and_secondary, &still_pixels, 17, 13, blend).unwrap();
        assert_preview_pixels(
            &preview.pixels,
            &expected,
            "primary PTS selects latest VFR secondary at or before target and broadcasts still",
        );

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn requested_sequence_preview_keeps_secondary_sequence_on_matching_ordinal() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-moving-preview-lockstep-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let base_pattern = directory.join("base-%03d.png");
        let overlay_pattern = directory.join("overlay-%03d.png");
        let base_frames = [preview_test_pixels(7), preview_test_pixels(41)];
        let overlay_frames = [preview_test_pixels(29), preview_test_pixels(83)];
        for (index, pixels) in base_frames.iter().enumerate() {
            image::save_buffer(
                directory.join(format!("base-{:03}.png", index + 1)),
                pixels,
                17,
                13,
                image::ColorType::Rgba8,
            )
            .expect("base sequence fixture should be saved");
        }
        for (index, pixels) in overlay_frames.iter().enumerate() {
            image::save_buffer(
                directory.join(format!("overlay-{:03}.png", index + 1)),
                pixels,
                17,
                13,
                image::ColorType::Rgba8,
            )
            .expect("overlay sequence fixture should be saved");
        }
        let graph = filtergraph::parse(
            &[
                format!("base={}", base_pattern.display()),
                format!("overlay={}", overlay_pattern.display()),
            ],
            "[base][overlay]blend=mode=normal:opacity=1[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .expect("lockstep Blend preview graph should parse");

        let preview = match run_tui_preview_at_frame(graph, "out".into(), 1) {
            Ok(preview) => preview,
            Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
                eprintln!("SKIP lockstep preview: GPU unavailable: {error}");
                let _ = std::fs::remove_dir_all(&directory);
                return;
            }
            Err(error) => panic!("required GPU lockstep preview failed: {error}"),
        };

        assert_eq!(preview.frame_index, 1);
        assert_eq!(preview.timestamp_seconds, 0.04);
        let config =
            motionforge::algorithms::Blend::new(motionforge::algorithms::BlendMode::Normal, 1.0)
                .unwrap();
        let expected = motionforge::algorithms::blend_rgba8(
            &base_frames[1],
            &overlay_frames[1],
            17,
            13,
            config,
        )
        .expect("CPU Blend oracle should accept matching sequence frames");
        assert_preview_pixels(
            &preview.pixels,
            &expected,
            "lockstep requested-frame Blend preview",
        );

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn moving_multifocus_preview_is_rejected_before_opening_sources() {
        let graph = filtergraph::parse(
            &[
                "near=missing-near-%03d.png".into(),
                "far=missing-far-%03d.png".into(),
            ],
            "[near][far]multifocus[focus]",
            filtergraph::Syntax::Ffmpeg,
            &["[focus]".into()],
            false,
        )
        .expect("Multifocus preview graph should parse");

        let error = run_tui_preview(graph, "focus".into())
            .expect_err("moving-source Multifocus preview is outside the still-only contract");
        assert_eq!(
            error,
            "Multifocus preview requires external still-image inputs; moving sources and upstream graph outputs are unsupported"
        );
    }

    #[test]
    fn tui_video_secondary_preview_matches_headless_primary_clock_sample() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-tui-video-preview-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let primary_path = directory.join("primary.mkv");
        let secondary_path = directory.join("secondary-vfr.mkv");
        let output_pattern = directory.join("headless/frame-%03d.png");
        let primary_frames = [preview_test_pixels(7), preview_test_pixels(41)];
        let secondary_frames = [preview_test_pixels(93), preview_test_pixels(157)];
        write_tui_video_fixture(&primary_path, &primary_frames, None);
        write_tui_video_fixture(
            &secondary_path,
            &secondary_frames,
            Some("setpts='if(eq(N,0),1,if(eq(N,1),2))'"),
        );
        let graph = filtergraph::parse(
            &[
                format!("base={}", primary_path.display()),
                format!("overlay={}", secondary_path.display()),
            ],
            "[base][overlay]blend=mode=normal:opacity=1[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .unwrap();
        let preview = match run_tui_preview(graph.clone(), "out".into()) {
            Ok(preview) => preview,
            Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
                eprintln!("SKIP video timestamp preview: GPU unavailable: {error}");
                let _ = std::fs::remove_dir_all(&directory);
                return;
            }
            Err(error) => panic!("required GPU video timestamp preview failed: {error}"),
        };
        let frame_rate = FrameRate::new(4, 1).unwrap();
        run_tui_graph(
            graph,
            Output::Sequence {
                pattern: output_pattern.clone(),
                format: SequenceFormat::Png,
                frame_rate,
                start_number: 1,
            },
            CancellationToken::new(),
            None,
            |_| {},
        )
        .expect("TUI render should use the same timestamp sampler as preview");
        let mut headless = FrameSequence::open_with_format(
            Input::sequence(&output_pattern, frame_rate, 1),
            IoPixelFormat::Rgba8,
            None,
        )
        .unwrap();
        let output = headless.next_envelope().unwrap().unwrap();
        assert_eq!(preview.frame_index, output.index);
        assert_eq!(preview.timestamp_seconds, output.pts_seconds);
        assert_eq!(preview.timestamp_seconds, 0.0);
        assert_eq!(preview.pixels, output.packed().unwrap().pixels);
        let clear = vec![0; 17 * 13 * 4];
        let expected = blend_rgba8(
            &primary_frames[0],
            &clear,
            17,
            13,
            Blend::new(BlendMode::Normal, 1.0).unwrap(),
        )
        .unwrap();
        assert_preview_pixels(
            &preview.pixels,
            &expected,
            "pre-start video secondary clear",
        );
        let _ = std::fs::remove_dir_all(&directory);
    }

    struct TestOutputQueue {
        outputs: VecDeque<std::result::Result<u8, Error>>,
        error_retires_output: bool,
    }

    impl PendingOutputQueue for TestOutputQueue {
        type Item = u8;

        fn pending_len(&self) -> usize {
            self.outputs.len()
        }

        fn poll_completed(&mut self) -> Result<Option<Self::Item>> {
            if !self.error_retires_output
                && self
                    .outputs
                    .front()
                    .is_some_and(std::result::Result::is_err)
            {
                return Err(Error::InvalidArgument("injected stuck poll error".into()));
            }
            self.outputs
                .pop_front()
                .map(|result| result.map(Some))
                .unwrap_or(Ok(None))
        }
    }

    #[test]
    fn drain_retires_remaining_outputs_after_writer_failure() {
        let mut queue = TestOutputQueue {
            outputs: VecDeque::from([Ok(1), Ok(2), Ok(3)]),
            error_retires_output: true,
        };
        let mut retired = Vec::new();

        let result = drain_pending_outputs(&mut queue, |item, write| {
            if !write {
                return Ok(());
            }
            retired.push(item);
            Err(Error::InvalidArgument("injected output failure".into()))
        });

        assert!(result.is_err());
        assert_eq!(queue.pending_len(), 0);
        assert_eq!(retired, [1]);
    }

    #[test]
    fn drain_continues_after_poll_error_that_retires_a_submission() {
        let mut queue = TestOutputQueue {
            outputs: VecDeque::from([
                Err(Error::InvalidArgument("injected poll failure".into())),
                Ok(2),
            ]),
            error_retires_output: true,
        };
        let mut retired = Vec::new();

        let result = drain_pending_outputs(&mut queue, |item, write| {
            if !write {
                return Ok(());
            }
            retired.push(item);
            Ok(())
        });

        assert!(result.is_err());
        assert_eq!(queue.pending_len(), 0);
        assert!(
            retired.is_empty(),
            "outputs after a poll failure are discarded"
        );
    }

    #[test]
    fn drain_returns_when_poll_error_does_not_retire_pending_work() {
        let mut queue = TestOutputQueue {
            outputs: VecDeque::from([Err(Error::InvalidArgument(
                "injected stuck poll error".into(),
            ))]),
            error_retires_output: false,
        };

        let result = drain_pending_outputs(&mut queue, |_, _| Ok(()));

        assert!(result.is_err());
        assert_eq!(queue.pending_len(), 1);
    }

    #[test]
    fn completed_frame_progress_is_monotonic_and_advances_after_successful_writes() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pattern = std::env::temp_dir().join(format!(
            "motionforge-progress-{}-{id}-%03d.png",
            std::process::id()
        ));
        let mut writer = RunOutput::direct(Output::Sequence {
            pattern: pattern.clone(),
            format: SequenceFormat::Png,
            frame_rate: FrameRate::new(25, 1).unwrap(),
            start_number: 1,
        });
        let mut progress = RenderProgress {
            phase: RenderPhase::Rendering,
            completed_frames: 0,
            total_frames: Some(2),
        };
        let mut snapshots = Vec::new();
        {
            let mut report = |snapshot| snapshots.push(snapshot);
            for index in 0..2 {
                write_processed(
                    ProcessedFrame {
                        descriptor: FrameDesc {
                            image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
                            color: ColorMetadata {
                                color_space: ColorSpace::Srgb,
                                alpha_mode: AlphaMode::Straight,
                            },
                            timestamp: Timestamp(index as f64 / 25.0),
                            index,
                        },
                        pixels: vec![index as u8, 20, 40, 255],
                        temporal: None,
                    },
                    &mut writer,
                    &mut progress,
                    &mut report,
                )
                .unwrap();
            }
        }
        writer.finish_and_publish().unwrap();

        assert_eq!(
            snapshots
                .iter()
                .map(|snapshot| snapshot.completed_frames)
                .collect::<Vec<_>>(),
            [1, 2]
        );
        assert!(
            snapshots
                .iter()
                .all(|snapshot| snapshot.total_frames == Some(2))
        );
        for index in 1..=2 {
            let frame = pattern.with_file_name(format!(
                "motionforge-progress-{}-{id}-{index:03}.png",
                std::process::id()
            ));
            std::fs::remove_file(frame).unwrap();
        }
    }

    #[test]
    fn progress_reports_known_sequence_totals_and_unknown_video_totals() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-progress-total-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        for index in 1..=4 {
            std::fs::write(directory.join(format!("frame-{index:03}.png")), []).unwrap();
        }
        let sequence_pattern = directory.join("frame-%03d.png");
        let sequence = filtergraph::parse(
            &[format!("base={}", sequence_pattern.display())],
            "sobel",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            true,
        )
        .unwrap();
        let video = filtergraph::parse(
            &["base=source.mp4".into()],
            "sobel",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            true,
        )
        .unwrap();

        assert_eq!(known_frame_count(&sequence), Some(4));
        assert_eq!(known_frame_count(&video), None);

        let video_with_still = filtergraph::parse(
            &["base=source.mp4".into(), "overlay=still:overlay.png".into()],
            "[base][overlay]blend=mode=normal[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .unwrap();
        assert_eq!(known_frame_count(&video_with_still), None);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn tui_video_timestamp_cancellation_removes_staged_sequence_output() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-tui-video-cancel-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let primary_path = directory.join("primary.mkv");
        let secondary_path = directory.join("secondary-vfr.mkv");
        let output_directory = directory.join("cancelled");
        let output_pattern = output_directory.join("frame-%03d.png");
        let primary_frames = (0..8)
            .map(|index| preview_test_pixels(11 + index * 9))
            .collect::<Vec<_>>();
        let secondary_frames = [preview_test_pixels(83), preview_test_pixels(149)];
        write_tui_video_fixture(&primary_path, &primary_frames, None);
        write_tui_video_fixture(
            &secondary_path,
            &secondary_frames,
            Some("setpts='if(eq(N,0),1,if(eq(N,1),2))'"),
        );
        let graph = filtergraph::parse(
            &[
                format!("base={}", primary_path.display()),
                format!("overlay={}", secondary_path.display()),
            ],
            "[base][overlay]blend=mode=normal:opacity=1[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .unwrap();
        let token = CancellationToken::new();
        let callback_token = token.clone();
        let result = run_tui_graph(
            graph,
            Output::Sequence {
                pattern: output_pattern,
                format: SequenceFormat::Png,
                frame_rate: FrameRate::new(4, 1).unwrap(),
                start_number: 1,
            },
            token,
            None,
            move |progress| {
                if progress.completed_frames == 1 {
                    callback_token.cancel();
                }
            },
        );
        assert!(matches!(result, Err(Error::Cancelled)), "got {result:?}");
        assert!(
            !output_directory.exists(),
            "cancelled timestamp render must not publish its sequence directory"
        );
        let staged_prefix = format!(".cancelled.mforge-{}-", std::process::id());
        assert!(
            std::fs::read_dir(&directory)
                .unwrap()
                .filter_map(std::result::Result::ok)
                .all(|entry| !entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(&staged_prefix)),
            "cancelled timestamp render must remove its staged sequence directory"
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn tui_runtime_applies_stable_node_exposure_keyframes_to_a_still_capture() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-tui-keyframe-runtime-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let input_pattern = directory.join("source-%03d.png");
        let input_path = directory.join("source-001.png");
        let output_pattern = directory.join("rendered/rendered-%03d.png");
        let width = 17;
        let height = 13;
        let pixels = preview_test_pixels(41);
        let input_frame = FrameEnvelope::new(
            0,
            0.0,
            FramePayload::Packed(
                PackedImage::rgba8(
                    width,
                    height,
                    pixels.clone(),
                    ColorMetadata {
                        color_space: ColorSpace::Srgb,
                        alpha_mode: AlphaMode::Straight,
                    },
                )
                .unwrap(),
            ),
        )
        .unwrap();
        let mut input_writer = FrameWriter::open(Output::Sequence {
            pattern: input_pattern,
            format: SequenceFormat::Png,
            frame_rate: FrameRate::new(25, 1).unwrap(),
            start_number: 1,
        })
        .unwrap();
        input_writer.write_envelope(&input_frame).unwrap();
        input_writer.finish().unwrap();
        assert!(input_path.is_file(), "still PNG fixture should be written");

        let graph = filtergraph::parse(
            &[format!("base=still:{}", input_path.display())],
            "exposure=stops=0",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            true,
        )
        .unwrap();
        let document = GraphDocument::from_filter_graph(graph.clone());
        let node_ids = document.node_ids().to_vec();
        assert_eq!(node_ids.len(), 1);
        let key = format!(
            "{}:motionforge.exposure.stops@0frame=0.5:linear",
            node_ids[0].as_str()
        );
        let animation = AnimationSet::parse(None, &[key]).unwrap();
        let result = run_tui_graph(
            graph,
            Output::Sequence {
                pattern: output_pattern.clone(),
                format: SequenceFormat::Png,
                frame_rate: FrameRate::new(25, 1).unwrap(),
                start_number: 1,
            },
            CancellationToken::new(),
            Some((node_ids.clone(), animation)),
            |_| {},
        );
        result.expect("TUI runtime should execute Exposure from its stable-ID animation track");

        let mut output = FrameSequence::open_with_format(
            Input::sequence(&output_pattern, FrameRate::new(25, 1).unwrap(), 1),
            IoPixelFormat::Rgba8,
            None,
        )
        .unwrap();
        let frame = output.next_envelope().unwrap().unwrap();
        let image = frame.packed().unwrap();
        let extent = (image.width, image.height);
        let frame_index = frame.index;
        let timestamp = frame.pts_seconds;
        let output_pixels = image.pixels.clone();
        assert_eq!(extent, (width, height));
        assert_eq!(frame_index, 0);
        assert_eq!(timestamp, 0.0);
        assert!(
            output.next_envelope().unwrap().is_none(),
            "still capture execution should publish exactly one frame"
        );
        let expected = exposure_rgba8(&pixels, width, height, Exposure::new(0.5).unwrap()).unwrap();
        for (index, (actual, expected)) in output_pixels.iter().zip(&expected).enumerate() {
            assert!(
                actual.abs_diff(*expected) <= 1,
                "TUI animated Exposure output byte {index}: GPU={actual}, CPU={expected}, tolerance=1"
            );
            if index % 4 == 3 {
                assert_eq!(
                    actual, expected,
                    "Exposure must preserve alpha at byte {index}"
                );
            }
        }
        assert!(
            output_pattern.with_file_name("rendered-001.png").is_file(),
            "the rendered capture must be published as an image artifact"
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn tui_vfr_primary_is_rejected_without_publishing_sequence_output() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-tui-vfr-primary-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let primary_path = directory.join("primary-vfr.mkv");
        let secondary_path = directory.join("secondary.mkv");
        let output_directory = directory.join("vfr-output");
        let output_pattern = output_directory.join("frame-%03d.png");
        let primary_frames = [
            preview_test_pixels(13),
            preview_test_pixels(47),
            preview_test_pixels(89),
        ];
        let secondary_frames = [preview_test_pixels(131), preview_test_pixels(197)];
        write_tui_video_fixture(
            &primary_path,
            &primary_frames,
            Some("setpts='if(eq(N,0),0,if(eq(N,1),1,3))'"),
        );
        write_tui_video_fixture(&secondary_path, &secondary_frames, None);
        let graph = filtergraph::parse(
            &[
                format!("base={}", primary_path.display()),
                format!("overlay={}", secondary_path.display()),
            ],
            "[base][overlay]blend=mode=normal:opacity=1[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .unwrap();
        let result = run_tui_graph(
            graph,
            Output::Sequence {
                pattern: output_pattern,
                format: SequenceFormat::Png,
                frame_rate: FrameRate::new(4, 1).unwrap(),
                start_number: 1,
            },
            CancellationToken::new(),
            None,
            |_| {},
        );
        assert!(
            matches!(result, Err(Error::InvalidArgument(ref message)) if message.contains("VFR primary output is not supported")),
            "expected explicit VFR-primary error, got {result:?}"
        );
        assert!(
            !output_directory.exists(),
            "VFR primary rejection must not publish its staged sequence directory"
        );
        let staged_prefix = format!(".vfr-output.mforge-{}-", std::process::id());
        assert!(
            std::fs::read_dir(&directory)
                .unwrap()
                .filter_map(std::result::Result::ok)
                .all(|entry| !entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(&staged_prefix)),
            "VFR primary rejection must remove its staged sequence directory"
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn primary_timestamp_validation_rejects_vfr_and_non_increasing_pts() {
        let output_rate = FrameRate::new(4, 1).unwrap();
        assert!(validate_primary_timestamp(0.0, None, output_rate).is_ok());
        assert!(validate_primary_timestamp(0.25, Some(0.0), output_rate).is_ok());
        assert!(validate_primary_timestamp(0.5, Some(0.25), output_rate).is_ok());
        assert!(validate_primary_timestamp(0.5, Some(0.5), output_rate).is_err());
        assert!(validate_primary_timestamp(0.25, Some(0.5), output_rate).is_err());
        assert!(validate_primary_timestamp(0.75, Some(0.25), output_rate).is_err());
    }

    #[test]
    fn parallel_still_pair_preserves_exact_payloads_and_declaration_order() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-parallel-still-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&directory).unwrap();
        let first = directory.join("first.png");
        let second = directory.join("second.png");
        let paths = [first.to_str().unwrap(), second.to_str().unwrap()];
        image::save_buffer(
            &first,
            &[11, 23, 37, 19].repeat(15),
            5,
            3,
            image::ColorType::Rgba8,
        )
        .unwrap();
        image::save_buffer(
            &second,
            &[47, 53, 67, 181].repeat(7),
            7,
            1,
            image::ColorType::Rgba8,
        )
        .unwrap();

        let parallel = open_still_pair(paths, None).unwrap();
        let sequential = paths.map(|path| decode_still_frame(path, None).unwrap());
        assert_eq!(parallel, sequential);
        assert_eq!(parallel[0].descriptor().unwrap().image.extent.width, 5);
        assert_eq!(parallel[1].descriptor().unwrap().image.extent.width, 7);

        fs::write(&first, b"malformed first image").unwrap();
        fs::write(&second, b"malformed second image").unwrap();
        let error = open_still_pair(paths, None).unwrap_err().to_string();
        assert!(error.contains(paths[0]), "{error}");
        assert!(!error.contains(paths[1]), "{error}");

        let cancellation = CancellationToken::new();
        cancellation.cancel();
        assert!(matches!(
            open_still_pair(paths, Some(&cancellation)),
            Err(Error::Cancelled)
        ));
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn still_source_classification_is_explicit_and_secondary_only() {
        assert_eq!(still_image_path("still:overlay.png"), Some("overlay.png"));
        assert_eq!(still_image_path("source.mp4"), None);
        assert_eq!(still_image_path("still:"), Some(""));

        let still_primary = filtergraph::parse(
            &["base=still:background.png".into()],
            "sobel",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            true,
        )
        .unwrap();
        assert!(validate_moving_graph_primary(&still_primary).is_err());

        let moving_video_with_still = filtergraph::parse(
            &["base=source.mp4".into(), "overlay=still:overlay.png".into()],
            "[base][overlay]blend=mode=normal[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .unwrap();
        assert!(validate_moving_graph_primary(&moving_video_with_still).is_ok());
        assert!(validate_multi_input_source_policy(&moving_video_with_still).is_ok());

        let moving_video_pair = filtergraph::parse(
            &["base=source.mp4".into(), "overlay=overlay.mp4".into()],
            "[base][overlay]blend=mode=normal[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .unwrap();
        assert!(validate_multi_input_source_policy(&moving_video_pair).is_ok());
        assert!(uses_timestamp_synchronization(&moving_video_pair));

        let mixed_video_sequence = filtergraph::parse(
            &[
                "base=source.mp4".into(),
                "overlay=frames/overlay-%03d.png".into(),
            ],
            "[base][overlay]blend=mode=normal[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .unwrap();
        assert!(validate_multi_input_source_policy(&mixed_video_sequence).is_err());
    }

    #[test]
    fn timestamp_source_policies_define_bounds_and_loop_interval() {
        assert_eq!(
            source_timestamp_for_policy(InputPolicy::Clear, 0.0, 0.25, Some(1.25)),
            None
        );
        assert_eq!(
            source_timestamp_for_policy(InputPolicy::Clear, 0.5, 0.25, Some(1.25)),
            Some(0.5)
        );
        assert_eq!(
            source_timestamp_for_policy(InputPolicy::Clear, 1.25, 0.25, Some(1.25)),
            None
        );
        assert_eq!(
            source_timestamp_for_policy(InputPolicy::Hold, 0.0, 0.25, None),
            Some(0.25)
        );
        assert_eq!(
            source_timestamp_for_policy(InputPolicy::Hold, 4.0, 0.25, None),
            Some(4.0)
        );
        assert_eq!(
            source_timestamp_for_policy(InputPolicy::Loop, 0.0, 0.25, Some(1.25)),
            None
        );
        assert_eq!(
            source_timestamp_for_policy(InputPolicy::Loop, 1.25, 0.25, Some(1.25)),
            Some(0.25)
        );
        assert_eq!(
            source_timestamp_for_policy(InputPolicy::Loop, 1.5, 0.25, Some(1.25)),
            Some(0.5)
        );
        assert_eq!(loop_cycle_index(0.25, 0.25, 1.25), Some(0.0));
        assert_eq!(loop_cycle_index(1.25, 0.25, 1.25), Some(1.0));
        assert_eq!(
            source_timestamp_for_policy(InputPolicy::Trim, 1.25, 0.25, Some(1.25)),
            None
        );
    }

    #[test]
    fn timestamp_cursor_keeps_at_most_previous_and_lookahead_frames() {
        let mut samples = TimestampSamples {
            previous: None,
            lookahead: Some(timestamp_test_frame(0, 0.0, 10)),
            last_decoded_pts: 0.0,
        };
        let mut remaining = (1..=10)
            .map(|index| timestamp_test_frame(index, index as f64, index as u8))
            .collect::<VecDeque<_>>();
        for timestamp in [0.0, 0.5, 2.5, 5.5, 9.5] {
            advance_timestamp_samples(
                &mut samples,
                timestamp,
                TimestampSampleContext {
                    end_pts: Some(11.0),
                    width: 1,
                    height: 1,
                    pixel_format: IoPixelFormat::Rgba8,
                    label: "secondary",
                },
                || Ok(remaining.pop_front()),
            )
            .unwrap();
            let retained =
                usize::from(samples.previous.is_some()) + usize::from(samples.lookahead.is_some());
            assert!(
                retained <= 2,
                "retained {retained} frames at PTS {timestamp}"
            );
            let selected_pts = samples
                .previous
                .as_ref()
                .map(|frame: &FrameEnvelope| frame.pts_seconds);
            let expected_pts = timestamp.floor();
            assert_eq!(selected_pts, Some(expected_pts));
        }
    }

    #[test]
    fn timestamp_sampler_rejects_equal_and_decreasing_secondary_pts() {
        for (first_pts, next_pts) in [(0.0, 0.0), (1.0, 0.5)] {
            let mut samples = TimestampSamples {
                previous: None,
                lookahead: Some(timestamp_test_frame(0, first_pts, 10)),
                last_decoded_pts: first_pts,
            };
            let mut remaining = VecDeque::from([timestamp_test_frame(1, next_pts, 11)]);
            let result = advance_timestamp_samples(
                &mut samples,
                first_pts,
                TimestampSampleContext {
                    end_pts: Some(2.0),
                    width: 1,
                    height: 1,
                    pixel_format: IoPixelFormat::Rgba8,
                    label: "secondary",
                },
                || Ok(remaining.pop_front()),
            );
            assert!(
                matches!(result, Err(Error::InvalidArgument(ref message)) if message.contains("PTS must be strictly increasing")),
                "PTS {next_pts} after {first_pts} should be rejected: {result:?}"
            );
        }
    }

    #[test]
    fn parses_explicit_per_secondary_video_policies_and_rejects_ambiguous_entries() {
        let graph = filtergraph::parse(
            &["base=base.mkv".into(), "overlay=overlay.mkv".into()],
            "[base][overlay]blend=mode=normal[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .unwrap();
        for policy in ["clear", "hold", "loop", "trim"] {
            let parsed = parse_input_policies(&graph, &[format!("overlay={policy}")]).unwrap();
            assert_eq!(parsed.get("overlay").copied(), InputPolicy::parse(policy));
        }
        assert!(parse_input_policies(&graph, &["missing=hold".into()]).is_err());
        assert!(parse_input_policies(&graph, &["base=hold".into()]).is_err());
        assert!(
            parse_input_policies(&graph, &["overlay=hold".into(), "overlay=loop".into()]).is_err()
        );
        assert!(parse_input_policies(&graph, &["overlay=nearest".into()]).is_err());
    }

    #[test]
    fn accepts_auto_frame_rate() {
        assert_eq!(parse_frame_rate("auto").unwrap(), FrameRateSpec::Auto);
        assert_eq!(parse_frame_rate("AUTO").unwrap(), FrameRateSpec::Auto);
    }

    #[test]
    fn moving_frame_into_session_preserves_pixel_allocation_and_timing() {
        let pixels = vec![17; 16];
        let allocation = pixels.as_ptr();
        let frame = FrameEnvelope::new(
            9,
            3.75,
            FramePayload::Packed(
                PackedImage::rgba8(
                    2,
                    2,
                    pixels,
                    ColorMetadata {
                        color_space: ColorSpace::Srgb,
                        alpha_mode: AlphaMode::Straight,
                    },
                )
                .unwrap(),
            ),
        )
        .unwrap();

        let (descriptor, pixels) = into_session_parts(frame).unwrap();

        assert_eq!(pixels.as_ptr(), allocation);
        assert_eq!(descriptor.index, 9);
        assert_eq!(descriptor.timestamp, Timestamp(3.75));
        assert_eq!(descriptor.image.extent.width, 2);
        assert_eq!(descriptor.image.extent.height, 2);
    }

    #[test]
    fn still_png_byte_snapshot_decodes_identically_through_frame_sequence() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-preview-snapshot-parity-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let original_path = directory.join("original.png");
        let snapshot_path = directory.join("snapshot.png");
        let pixels = (0..17 * 13)
            .flat_map(|index| {
                let x = index % 17;
                let y = index / 17;
                [
                    (x * 13 + y * 7) as u8,
                    (x * 3 + y * 17) as u8,
                    (x * 19 + y * 5) as u8,
                    255,
                ]
            })
            .collect::<Vec<_>>();
        image::save_buffer(&original_path, &pixels, 17, 13, image::ColorType::Rgba8).unwrap();
        std::fs::copy(&original_path, &snapshot_path).unwrap();

        let decode = |path: &std::path::Path| match open_graph_input_source(
            &format!("still:{}", path.display()),
            "25/1",
            None,
            None,
        )
        .unwrap()
        {
            GraphInputSource::Still(frame) => frame,
            GraphInputSource::Moving(_)
            | GraphInputSource::Inactive
            | GraphInputSource::PreviewPrimary(_) => {
                panic!("single PNG should decode as a still source")
            }
        };
        let original = decode(&original_path);
        let snapshot = decode(&snapshot_path);
        assert_eq!(
            snapshot, original,
            "decoded byte snapshot must preserve all frame metadata and pixels"
        );

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn still_png_preview_source_cache_hit_reuses_source_but_rerenders_graph() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-preview-source-cache-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let input_path = directory.join("input.png");
        let source = (0..17 * 13)
            .flat_map(|index| {
                let x = index % 17;
                let y = index / 17;
                [
                    (x * 13 + y * 7) as u8,
                    (x * 3 + y * 17) as u8,
                    (x * 19 + y * 5) as u8,
                    255,
                ]
            })
            .collect::<Vec<_>>();
        image::save_buffer(&input_path, &source, 17, 13, image::ColorType::Rgba8).unwrap();
        let graph = || {
            filtergraph::parse(
                &[format!("base=still:{}", input_path.display())],
                "[base]sobel[out]",
                filtergraph::Syntax::Ffmpeg,
                &["[out]".into()],
                false,
            )
            .unwrap()
        };
        let cache = Mutex::new(PreviewStillSourceCache::default());
        let cold = run_tui_preview_with_source_cache(graph(), "out".into(), &cache).unwrap();
        let warm = run_tui_preview_with_source_cache(graph(), "out".into(), &cache).unwrap();

        assert_eq!(cold.timings.source_cache_hit, Some(false));
        assert!(cold.timings.source_metadata_check.is_some());
        assert!(cold.timings.source_snapshot_read.is_some());
        assert!(cold.timings.source_snapshot_stage.is_some());
        assert!(cold.timings.source_cache_compare.is_some());
        assert!(cold.timings.source_decode.is_some());
        assert_eq!(warm.timings.source_cache_hit, Some(true));
        assert!(warm.timings.source_metadata_check.is_some());
        assert!(warm.timings.source_snapshot_read.is_some());
        assert!(warm.timings.source_cache_compare.is_some());
        assert_eq!(warm.timings.source_snapshot_stage, None);
        assert_eq!(warm.timings.source_decode, None);
        let retained_bytes = cache.lock().unwrap().retained_bytes();
        assert_eq!(
            warm.timings.source_cache_retained_bytes,
            Some(retained_bytes)
        );
        assert!(warm.timings.submit_readback.is_some());
        assert_eq!(warm.output_label, cold.output_label);
        assert_eq!((warm.width, warm.height), (cold.width, cold.height));
        assert_eq!(warm.frame_index, cold.frame_index);
        assert_eq!(warm.timestamp_seconds, cold.timestamp_seconds);
        assert_eq!(warm.pixels, cold.pixels);
        assert_preview_pixels(
            &warm.pixels,
            &sobel_rgba8(&source, 17, 13).unwrap(),
            "cached still PNG Sobel preview",
        );

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn temporary_png_snapshot_removes_exact_byte_staging_file_on_drop() {
        let snapshot = TemporaryPngSnapshot::create(b"snapshot bytes").unwrap();
        let path = snapshot.path().to_path_buf();
        assert_eq!(std::fs::read(&path).unwrap(), b"snapshot bytes");
        drop(snapshot);
        assert!(
            !path.exists(),
            "temporary source snapshot must be cleaned up"
        );
    }

    #[test]
    fn temporary_snapshot_cleanup_failure_returns_error_and_reports_path() {
        let path = std::env::temp_dir().join("injected-preview-snapshot-cleanup-failure.png");
        let mut diagnostic = None;
        let error = cleanup_snapshot_with(
            &path,
            |_| Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied)),
            |message| diagnostic = Some(message.to_owned()),
        )
        .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::PermissionDenied);
        assert!(diagnostic.unwrap().contains(&path.display().to_string()));
    }

    #[test]
    fn still_png_preview_source_cache_misses_after_same_path_snapshot_changes() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-preview-source-cache-mutation-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let input_path = directory.join("input.png");
        let mut state = 0x5eed_u32;
        let original_pixels = (0..17 * 13)
            .flat_map(|_| {
                let mut pixel = [0; 4];
                for channel in &mut pixel[..3] {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    *channel = state as u8;
                }
                pixel[3] = 255;
                pixel
            })
            .collect::<Vec<_>>();
        image::save_buffer(
            &input_path,
            &original_pixels,
            17,
            13,
            image::ColorType::Rgba8,
        )
        .unwrap();
        let original_metadata = std::fs::metadata(&input_path).unwrap();
        let original_modified = original_metadata.modified().unwrap();
        let original_len = original_metadata.len();
        let graph = || {
            filtergraph::parse(
                &[format!("base=still:{}", input_path.display())],
                "[base]sobel[out]",
                filtergraph::Syntax::Ffmpeg,
                &["[out]".into()],
                false,
            )
            .unwrap()
        };
        let cache = Mutex::new(PreviewStillSourceCache::default());
        let first = run_tui_preview_with_source_cache(graph(), "out".into(), &cache).unwrap();
        assert_eq!(first.timings.source_cache_hit, Some(false));

        let center = (6 * 17 + 8) * 4;
        let mut replacement = None;
        for value in 0..=u8::MAX {
            let mut candidate = original_pixels.clone();
            candidate[center] = value;
            candidate[center + 1] = value.wrapping_add(37);
            candidate[center + 2] = value.wrapping_add(91);
            let candidate_path = directory.join("candidate.png");
            image::save_buffer(&candidate_path, &candidate, 17, 13, image::ColorType::Rgba8)
                .unwrap();
            let bytes = std::fs::read(&candidate_path).unwrap();
            let preview_oracle = sobel_rgba8(&candidate, 17, 13).unwrap();
            if bytes.len() as u64 == original_len
                && candidate != original_pixels
                && preview_oracle != sobel_rgba8(&original_pixels, 17, 13).unwrap()
            {
                replacement = Some((candidate, bytes));
                break;
            }
        }
        let (replacement_pixels, replacement_bytes) = replacement
            .expect("test should find a same-size PNG mutation that changes Sobel output");
        std::fs::write(&input_path, replacement_bytes).unwrap();
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&input_path)
            .unwrap();
        file.set_times(std::fs::FileTimes::new().set_modified(original_modified))
            .unwrap();
        let replaced_metadata = std::fs::metadata(&input_path).unwrap();
        assert_eq!(replaced_metadata.len(), original_len);
        assert_eq!(replaced_metadata.modified().unwrap(), original_modified);

        let replaced = run_tui_preview_with_source_cache(graph(), "out".into(), &cache).unwrap();
        assert_eq!(replaced.timings.source_cache_hit, Some(false));
        assert!(replaced.timings.source_decode.is_some());
        assert_preview_pixels(
            &replaced.pixels,
            &sobel_rgba8(&replacement_pixels, 17, 13).unwrap(),
            "mutated same-path PNG Sobel preview",
        );
        assert_ne!(replaced.pixels, first.pixels);

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn still_png_preview_source_cache_oversize_uses_uncached_decoder() {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-preview-source-cache-limit-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let input_path = directory.join("input.png");
        let source = vec![31; 17 * 13 * 4];
        image::save_buffer(&input_path, &source, 17, 13, image::ColorType::Rgba8).unwrap();
        let graph = filtergraph::parse(
            &[format!("base=still:{}", input_path.display())],
            "[base]sobel[out]",
            filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .unwrap();
        let cache = Mutex::new(PreviewStillSourceCache::with_byte_limit(1));
        let preview = run_tui_preview_with_source_cache(graph, "out".into(), &cache).unwrap();
        assert_eq!(preview.timings.source_cache_hit, None);
        assert_eq!(preview.timings.source_cache_retained_bytes, None);
        assert!(preview.timings.input_setup.is_some());
        assert_eq!(cache.lock().unwrap().retained_bytes(), 0);
        assert_preview_pixels(
            &preview.pixels,
            &sobel_rgba8(&source, 17, 13).unwrap(),
            "over-budget still PNG Sobel preview",
        );

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn still_png_source_cache_exploratory_full_request_pilot() {
        if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
            eprintln!("SKIP exploratory cache pilot: run with MOTIONFORGE_REQUIRE_GPU=1");
            return;
        }
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-preview-source-cache-pilot-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let input_path = directory.join("input.png");
        let source = (0..640 * 360)
            .flat_map(|index| {
                let x = index % 640;
                let y = index / 640;
                [
                    (x * 13 + y * 7) as u8,
                    (x * 3 + y * 17) as u8,
                    (x * 19 + y * 5) as u8,
                    255,
                ]
            })
            .collect::<Vec<_>>();
        image::save_buffer(&input_path, &source, 640, 360, image::ColorType::Rgba8).unwrap();
        let graph = || {
            filtergraph::parse(
                &[format!("base=still:{}", input_path.display())],
                "[base]sobel[out]",
                filtergraph::Syntax::Ffmpeg,
                &["[out]".into()],
                false,
            )
            .unwrap()
        };
        let cache = Mutex::new(PreviewStillSourceCache::default());
        let run_uncached = || run_tui_preview(graph(), "out".into());
        let run_cached = || run_tui_preview_with_source_cache(graph(), "out".into(), &cache);
        let run = |preview: std::result::Result<PreviewFrame, String>, label: &str| match preview {
            Ok(preview) => preview,
            Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
                eprintln!("SKIP still-PNG source cache pilot: GPU unavailable: {error}");
                panic!("pilot is required only with a Metal adapter; set MOTIONFORGE_REQUIRE_GPU=1")
            }
            Err(error) => panic!("required GPU {label} preview failed: {error}"),
        };

        let baseline_warmup = run(run_uncached(), "baseline warmup");
        let candidate_warmup = run(run_cached(), "candidate warmup");
        assert_eq!(baseline_warmup.pixels, candidate_warmup.pixels);
        assert_eq!(candidate_warmup.timings.source_cache_hit, Some(false));
        let miss_costs = (
            candidate_warmup.timings.source_snapshot_read,
            candidate_warmup.timings.source_snapshot_stage,
            candidate_warmup.timings.source_decode,
        );

        let mut baseline = Vec::with_capacity(3);
        let mut candidate = Vec::with_capacity(3);
        let mut hit_costs = Vec::with_capacity(3);
        for sample in 0..3 {
            let (baseline_preview, candidate_preview) = if sample % 2 == 0 {
                (
                    run(run_uncached(), "baseline"),
                    run(run_cached(), "candidate"),
                )
            } else {
                let candidate_preview = run(run_cached(), "candidate");
                let baseline_preview = run(run_uncached(), "baseline");
                (baseline_preview, candidate_preview)
            };
            assert_eq!(baseline_preview.pixels, candidate_preview.pixels);
            assert_eq!(candidate_preview.timings.source_cache_hit, Some(true));
            hit_costs.push((
                candidate_preview.timings.source_snapshot_read,
                candidate_preview.timings.source_cache_compare,
            ));
            assert_preview_pixels(
                &candidate_preview.pixels,
                &sobel_rgba8(&source, 640, 360).unwrap(),
                "cache pilot Sobel preview",
            );
            baseline.push(baseline_preview.elapsed);
            candidate.push(candidate_preview.elapsed);
        }
        baseline.sort_unstable();
        candidate.sort_unstable();
        let baseline_median = baseline[1];
        let candidate_median = candidate[1];
        let gain = 1.0 - candidate_median.as_secs_f64() / baseline_median.as_secs_f64();
        eprintln!(
            "exploratory still-PNG source-cache pilot, 640x360 Sobel, Metal, complete preview call including source read/snapshot/compare, graph build/session/submit/readback/output finalization: warmup baseline={:?} (input {:?}, graph {:?}, session {:?}, submit/readback {:?}, output {:?}); cache-miss={:?} (input {:?}, graph {:?}, session {:?}, submit/readback {:?}, output {:?}; read/stage/decode={miss_costs:?}); baseline-pairs={baseline:?}; cache-hit-pairs={candidate:?}; medians={baseline_median:?}/{candidate_median:?}; gain={:.1}%; cache-hit read/byte-compare={hit_costs:?}; transfers/counters=unavailable",
            baseline_warmup.elapsed,
            baseline_warmup.timings.input_setup,
            baseline_warmup.timings.graph_build,
            baseline_warmup.timings.session_setup,
            baseline_warmup.timings.submit_readback,
            baseline_warmup.timings.output_finalization,
            candidate_warmup.elapsed,
            candidate_warmup.timings.input_setup,
            candidate_warmup.timings.graph_build,
            candidate_warmup.timings.session_setup,
            candidate_warmup.timings.submit_readback,
            candidate_warmup.timings.output_finalization,
            gain * 100.0,
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn still_png_source_cache_required_metal_release_matrix() {
        if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
            eprintln!("SKIP cache release matrix: run with MOTIONFORGE_REQUIRE_GPU=1");
            return;
        }
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-preview-source-cache-release-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let input_path = directory.join("input.png");
        let source = (0..640 * 360)
            .flat_map(|index| {
                let x = index % 640;
                let y = index / 640;
                [
                    (x * 13 + y * 7) as u8,
                    (x * 3 + y * 17) as u8,
                    (x * 19 + y * 5) as u8,
                    255,
                ]
            })
            .collect::<Vec<_>>();
        image::save_buffer(&input_path, &source, 640, 360, image::ColorType::Rgba8).unwrap();
        let graph = || {
            filtergraph::parse(
                &[format!("base=still:{}", input_path.display())],
                "[base]sobel[out]",
                filtergraph::Syntax::Ffmpeg,
                &["[out]".into()],
                false,
            )
            .unwrap()
        };
        let cache = Mutex::new(PreviewStillSourceCache::default());
        let run = |result: std::result::Result<PreviewFrame, String>, label: &str| match result {
            Ok(preview) => preview,
            Err(error) => panic!("required Metal {label} preview failed: {error}"),
        };
        let mut warmup_baseline = Vec::with_capacity(5);
        let mut warmup_candidate = Vec::with_capacity(5);
        for sample in 0..5 {
            let baseline = run(run_tui_preview(graph(), "out".into()), "baseline warmup");
            let candidate = run(
                run_tui_preview_with_source_cache(graph(), "out".into(), &cache),
                "cache warmup",
            );
            assert_eq!(
                candidate.timings.source_cache_hit,
                Some(sample != 0),
                "first candidate warmup should populate cache; later warmups must hit"
            );
            assert_preview_frames_equal(&baseline, &candidate, "warmup outputs");
            warmup_baseline.push(baseline.elapsed);
            warmup_candidate.push(candidate.elapsed);
        }

        let mut baseline = Vec::with_capacity(31);
        let mut candidate = Vec::with_capacity(31);
        let mut candidate_metadata_check = Vec::with_capacity(31);
        let mut candidate_source_read = Vec::with_capacity(31);
        let mut candidate_compare = Vec::with_capacity(31);
        let mut max_cpu_error = 0;
        for sample in 0..31 {
            let (baseline_preview, candidate_preview) = if sample % 2 == 0 {
                (
                    run(run_tui_preview(graph(), "out".into()), "baseline"),
                    run(
                        run_tui_preview_with_source_cache(graph(), "out".into(), &cache),
                        "cache candidate",
                    ),
                )
            } else {
                let candidate_preview = run(
                    run_tui_preview_with_source_cache(graph(), "out".into(), &cache),
                    "cache candidate",
                );
                let baseline_preview = run(run_tui_preview(graph(), "out".into()), "baseline");
                (baseline_preview, candidate_preview)
            };
            assert_eq!(candidate_preview.timings.source_cache_hit, Some(true));
            assert_preview_frames_equal(&baseline_preview, &candidate_preview, "paired outputs");
            max_cpu_error = max_cpu_error.max(assert_preview_pixels(
                &candidate_preview.pixels,
                &sobel_rgba8(&source, 640, 360).unwrap(),
                "release matrix candidate Sobel CPU oracle",
            ));
            candidate_source_read.push(candidate_preview.timings.source_snapshot_read.unwrap());
            candidate_metadata_check.push(candidate_preview.timings.source_metadata_check.unwrap());
            candidate_compare.push(candidate_preview.timings.source_cache_compare.unwrap());
            baseline.push(baseline_preview.elapsed);
            candidate.push(candidate_preview.elapsed);
            assert!(
                cache.lock().unwrap().retained_bytes() <= PREVIEW_STILL_SOURCE_CACHE_LIMIT_BYTES,
                "cache entry must remain within its 64 MiB encoded-plus-decoded budget"
            );
        }
        let baseline_sorted = {
            let mut values = baseline.clone();
            values.sort_unstable();
            values
        };
        let candidate_sorted = {
            let mut values = candidate.clone();
            values.sort_unstable();
            values
        };
        let baseline_median = baseline_sorted[baseline_sorted.len() / 2];
        let candidate_median = candidate_sorted[candidate_sorted.len() / 2];
        let gain = 1.0 - candidate_median.as_secs_f64() / baseline_median.as_secs_f64();
        eprintln!(
            "required-Metal still-PNG cache render-worker matrix, 640x360 Sobel: warmups=5 baseline={warmup_baseline:?}, candidate={warmup_candidate:?}; 31 counterbalanced worker-path pairs baseline={baseline:?}; cache-hit={candidate:?}; medians={baseline_median:?}/{candidate_median:?}; gain={:.1}%; hit metadata={candidate_metadata_check:?}; source-read={candidate_source_read:?}; byte-compare={candidate_compare:?}; retained={} bytes / 67108864 max; frame/metadata parity exact; CPU Sobel max byte error={max_cpu_error} (accepted tolerance <=2); adapter=Metal; transfer counters=unavailable",
            gain * 100.0,
            cache.lock().unwrap().retained_bytes(),
        );
        assert!(
            gain >= 0.10,
            "reject still-source cache candidate: release-matrix full render-path median gain is below 10%"
        );
        std::fs::remove_dir_all(directory).unwrap();
    }
}
