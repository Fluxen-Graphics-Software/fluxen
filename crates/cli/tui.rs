use std::{
    collections::HashMap,
    fs::{self, OpenOptions},
    io::{self, IsTerminal, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant, UNIX_EPOCH},
};

use crossterm::{
    event::{self, Event, KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEventKind},
    event::{DisableMouseCapture, EnableMouseCapture},
    execute,
};
use motionforge::algorithms::{
    Blend, BlendMode, ChannelShuffle, Exposure, FlareColor, FlareElement, FlareElementId,
    FlareElementSpec, FlareSource, GaussianBlur, MAX_FLARE_SOURCES, MAX_GPU_FLARE_ELEMENTS,
};
use motionforge::graph::BlendMaskFit;
use motionforge::io::{Error as IoError, FrameRate, Output, SequenceFormat, VideoCodec};
use motionforge::{CancellationToken, Roi};
use ratatui::{
    DefaultTerminal,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph, Wrap},
};
use ratatui_image::picker::{Picker, ProtocolType};
use sha2::{Digest, Sha256};

use crate::benchmark::{
    BenchmarkConfig, BenchmarkFrameRange, BenchmarkRecord, BenchmarkSeriesError,
    BenchmarkStopReason, CompatibilityResult, SampleObservation, SampleRole, SampleStatus,
    WorkloadIdentity, append_history, compare_records, load_history, retain_latest,
    run_series_with_measurements, write_csv, write_json,
};
use crate::{
    PreviewFrame, PreviewQuality, PreviewRequest, PreviewResultCache, PreviewStillSourceCache,
    PreviewTimings, RenderPhase, RenderProgress,
    editor_state::{CanvasPosition, EditorOutputKind, EditorSource, EditorState, ImageInput},
    filtergraph::{
        BlendMaskChannel, BlendSettings, FilterOperation, GraphInput, ObjectMarkerSettings,
    },
    graph_document::{GraphDocument, NodeId},
    keyframes::{
        AnimationSet, EXPOSURE_STOPS_PARAM_ID, Interpolation, LENS_FLARE_SOURCE_X_PARAM_ID,
        LENS_FLARE_SOURCE_Y_PARAM_ID, TimeDomain, TrackTime,
    },
    preview_renderer::PreviewRenderer,
    run_report::{GraphSummary, RunErrorCode, RunMeasurements, RunReport, RunStatus, write_atomic},
    run_tui_graph_outputs, run_tui_object_marker_artifacts,
    ui_state::{CanvasViewport, UiDocument},
    validate_tui_multi_image_render_graph, validate_tui_object_marker_render_graph,
    validate_tui_render_graph,
};

#[cfg(test)]
#[path = "benchmark_tui_contract_tests.rs"]
mod benchmark_tui_contract_tests;
#[cfg(test)]
#[path = "lens_flare_tui_contract_tests.rs"]
mod lens_flare_tui_contract_tests;
#[cfg(test)]
#[path = "tui_roi_contract_tests.rs"]
mod tui_roi_contract_tests;

const NODE_WIDTH: u16 = 30;
const MAX_FRAME_ORDINAL_DIGITS: usize = 20;
static BENCHMARK_SCRATCH_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq)]
enum Modal {
    None,
    AddInput(String),
    RenameNode(String),
    SaveAs(String),
    RunOutput(String),
    RunImageDestinations {
        labels: Vec<String>,
        index: usize,
        paths: Vec<PathBuf>,
        value: String,
    },
    RunArtifactDestinations {
        outputs: Vec<(String, EditorOutputKind)>,
        index: usize,
        paths: Vec<PathBuf>,
        value: String,
    },
    SaveReport(String),
    BenchmarkSettings(String),
    BenchmarkHistory,
    BenchmarkExport {
        format: BenchmarkExportFormat,
        record_index: usize,
        value: String,
    },
    KeyframeEntry(String),
    FilterSettings {
        target: Option<(NodeId, &'static str)>,
        value: String,
    },
    ViewerFrame {
        value: String,
        invalid: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BenchmarkExportFormat {
    Json,
    Csv,
}

#[derive(Clone, Debug)]
struct BenchmarkExportRequest {
    record: BenchmarkRecord,
    format: BenchmarkExportFormat,
    destination: PathBuf,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum RenderRequest {
    Image(PathBuf),
    ImageOutputs(Vec<PathBuf>),
    ObjectMarkerArtifacts(Vec<PathBuf>),
}

#[derive(Clone, Copy, Debug)]
struct ViewerPlayback {
    generation: u64,
    starts_at: Instant,
    start_pts: f64,
}

impl ViewerPlayback {
    fn deadline(self, next_pts: f64, previous_pts: f64) -> Option<Instant> {
        if next_pts <= previous_pts {
            return None;
        }
        let offset = Duration::try_from_secs_f64(next_pts - self.start_pts).ok()?;
        self.starts_at.checked_add(offset)
    }
}

#[derive(Clone, Debug, PartialEq)]
enum DragState {
    Node {
        id: NodeId,
        screen_origin: (u16, u16),
        position_origin: CanvasPosition,
        current: CanvasPosition,
    },
    Cable {
        source: EditorSource,
    },
    PreviewRegion {
        start: (u16, u16),
        current: (u16, u16),
    },
}

#[derive(Clone, Debug)]
struct App {
    editor: EditorState,
    graph_path: Option<PathBuf>,
    saved_graph_path: Option<PathBuf>,
    animation_path: Option<PathBuf>,
    animation_path_explicit: bool,
    saved_animation: AnimationSet,
    keyframes_visible: bool,
    keyframe_selection: usize,
    keyframe_param_id: String,
    viewport: CanvasViewport,
    selected_source: Option<String>,
    selected_node: Option<NodeId>,
    selected_cable: Option<ImageInput>,
    target_role: usize,
    pending_source: Option<EditorSource>,
    drag: Option<DragState>,
    modal: Modal,
    message: String,
    quit: bool,
    auto_layout: bool,
    run_requested: Option<RenderRequest>,
    preview_requested: bool,
    preview_requested_at: Option<Instant>,
    preview_request_elapsed: Option<Duration>,
    preview_source_cache: Arc<Mutex<PreviewStillSourceCache>>,
    preview_result_cache: Arc<Mutex<PreviewResultCache>>,
    preview: Option<PreviewFrame>,
    preview_visible: bool,
    preview_frame_index: u64,
    preview_quality: PreviewQuality,
    playback: Option<ViewerPlayback>,
    playback_generation: u64,
    preview_region: Option<Roi>,
    preview_region_armed: bool,
    cancel_requested: bool,
    run_progress: RenderProgress,
    run_elapsed: Duration,
    run_active: bool,
    run_report: Option<RunReport>,
    pending_benchmark_config: Option<BenchmarkConfig>,
    benchmark_record: Option<BenchmarkRecord>,
    benchmark_current_sample: Option<SampleRole>,
    benchmark_active: bool,
    benchmark_history: Vec<BenchmarkRecord>,
    benchmark_history_selected: usize,
    benchmark_compare_selection: [Option<usize>; 2],
    benchmark_comparison: Option<CompatibilityResult>,
    benchmark_export_requested: Option<BenchmarkExportRequest>,
    report_requested: Option<PathBuf>,
    lens_flare_inspector: Option<LensFlareInspector>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LensFlareList {
    Sources,
    Elements,
}

#[derive(Clone, Debug)]
struct LensFlareInspector {
    node: NodeId,
    list: LensFlareList,
    selected: usize,
    field: usize,
    editing: bool,
    before: EditorState,
}

impl App {
    fn new(editor: EditorState, graph_path: Option<PathBuf>, viewport: CanvasViewport) -> Self {
        let selected_node = editor.canvas_nodes().first().map(|node| node.id.clone());
        let selected_source = editor.sources().first().map(|input| input.label.clone());
        Self {
            editor,
            saved_graph_path: graph_path.clone(),
            graph_path,
            animation_path: None,
            animation_path_explicit: false,
            saved_animation: AnimationSet::default(),
            keyframes_visible: false,
            keyframe_selection: 0,
            keyframe_param_id: EXPOSURE_STOPS_PARAM_ID.into(),
            viewport,
            selected_source,
            selected_node,
            selected_cable: None,
            target_role: 0,
            pending_source: None,
            drag: None,
            modal: Modal::None,
            message: "Ready · n blur  e sobel  h shuffle  c connect  w save".into(),
            quit: false,
            auto_layout: false,
            run_requested: None,
            preview_requested: false,
            preview_requested_at: None,
            preview_request_elapsed: None,
            preview_source_cache: Arc::new(Mutex::new(PreviewStillSourceCache::default())),
            preview_result_cache: Arc::new(Mutex::new(PreviewResultCache::default())),
            preview: None,
            preview_visible: false,
            preview_frame_index: 0,
            preview_quality: PreviewQuality::Full,
            playback: None,
            playback_generation: 0,
            preview_region: None,
            preview_region_armed: false,
            cancel_requested: false,
            run_progress: RenderProgress::default(),
            run_elapsed: Duration::ZERO,
            run_active: false,
            run_report: None,
            pending_benchmark_config: None,
            benchmark_record: None,
            benchmark_current_sample: None,
            benchmark_active: false,
            benchmark_history: Vec::new(),
            benchmark_history_selected: 0,
            benchmark_compare_selection: [None, None],
            benchmark_comparison: None,
            benchmark_export_requested: None,
            report_requested: None,
            lens_flare_inspector: None,
        }
    }

    fn reduce(&mut self, key: KeyEvent) {
        if self.modal == Modal::BenchmarkHistory {
            self.reduce_benchmark_history(key);
            return;
        }
        if let Modal::BenchmarkExport {
            format,
            record_index,
            value,
        } = &mut self.modal
        {
            match key.code {
                KeyCode::Esc => self.modal = Modal::BenchmarkHistory,
                KeyCode::Enter => self.finish_modal(),
                KeyCode::Backspace => {
                    value.pop();
                }
                KeyCode::Char('a') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    value.clear();
                }
                KeyCode::Char(character) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    value.push(character);
                }
                _ => {
                    let _ = (format, record_index);
                }
            }
            return;
        }
        if matches!(
            self.modal,
            Modal::RunArtifactDestinations { .. } | Modal::RunImageDestinations { .. }
        ) {
            match key.code {
                KeyCode::Esc => {
                    self.modal = Modal::None;
                    self.pending_benchmark_config = None;
                }
                KeyCode::Enter => self.finish_modal(),
                KeyCode::Backspace => {
                    if let Some(value) = destination_value_mut(&mut self.modal) {
                        value.pop();
                    }
                }
                KeyCode::Char('a') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    if let Some(value) = destination_value_mut(&mut self.modal) {
                        value.clear();
                    }
                }
                KeyCode::Char(character) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    if let Some(value) = destination_value_mut(&mut self.modal) {
                        value.push(character);
                    }
                }
                _ => {}
            }
            return;
        }
        let max_entry_chars = match self.modal {
            Modal::KeyframeEntry(_) | Modal::FilterSettings { .. } => 128,
            Modal::ViewerFrame { .. } => MAX_FRAME_ORDINAL_DIGITS + 1,
            _ => usize::MAX,
        };
        if let Modal::AddInput(value)
        | Modal::RenameNode(value)
        | Modal::SaveAs(value)
        | Modal::RunOutput(value)
        | Modal::SaveReport(value)
        | Modal::BenchmarkSettings(value)
        | Modal::KeyframeEntry(value)
        | Modal::FilterSettings { value, .. }
        | Modal::ViewerFrame { value, .. } = &mut self.modal
        {
            match key.code {
                KeyCode::Esc => {
                    self.modal = Modal::None;
                    self.pending_benchmark_config = None;
                }
                KeyCode::Enter => self.finish_modal(),
                KeyCode::Backspace => {
                    value.pop();
                }
                KeyCode::Char('a') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    value.clear();
                }
                KeyCode::Char(character)
                    if !key.modifiers.contains(KeyModifiers::CONTROL)
                        && value.chars().count() < max_entry_chars =>
                {
                    value.push(character);
                }
                _ => {}
            }
            return;
        }
        if self.lens_flare_inspector.is_some() {
            self.reduce_lens_flare_inspector(key);
            return;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('z') => self.history(false),
                KeyCode::Char('y') => self.history(true),
                _ => {}
            }
            return;
        }
        if self.keyframes_visible {
            self.reduce_keyframes(key);
            return;
        }
        if !self.preview_visible && key.modifiers.contains(KeyModifiers::ALT) {
            let offset = match key.code {
                KeyCode::Left => Some((-4.0, 0.0)),
                KeyCode::Right => Some((4.0, 0.0)),
                KeyCode::Up => Some((0.0, -4.0)),
                KeyCode::Down => Some((0.0, 4.0)),
                _ => None,
            };
            if let Some((x, y)) = offset {
                self.pan(x, y);
                return;
            }
        }
        if self.playback.is_some()
            && matches!(
                key.code,
                KeyCode::Esc
                    | KeyCode::Tab
                    | KeyCode::BackTab
                    | KeyCode::F(5..=8)
                    | KeyCode::Char('q' | 'p' | 'r' | 'G' | '[' | ']' | 'k' | 'R')
            )
        {
            self.stop_playback();
        }
        match key.code {
            KeyCode::Esc if self.preview_visible && self.preview_region.is_some() => {
                self.preview_region = None;
                self.preview_region_armed = false;
                self.drag = None;
                self.preview_requested = true;
                self.preview_requested_at = Some(Instant::now());
                self.message = "ROI cleared · requesting the full output".into();
            }
            KeyCode::Esc if self.preview_region_armed => {
                self.preview_region_armed = false;
                self.drag = None;
                self.preview_visible = false;
            }
            KeyCode::Esc if self.preview_visible => self.preview_visible = false,
            KeyCode::Esc | KeyCode::Char('q') => self.quit = true,
            KeyCode::F(5) => self.begin_render_request(),
            KeyCode::F(6) => self.cancel_requested = true,
            KeyCode::F(7) => {
                if self.run_active {
                    self.message = "Wait for the active render before starting a benchmark".into();
                } else {
                    self.modal = Modal::BenchmarkSettings("2,10".into());
                }
            }
            KeyCode::F(8) => {
                if self.benchmark_history.is_empty() {
                    self.message = "Benchmark history is empty".into();
                } else {
                    self.benchmark_history_selected = self.benchmark_history.len() - 1;
                    self.benchmark_compare_selection = [None, None];
                    self.benchmark_comparison = None;
                    self.modal = Modal::BenchmarkHistory;
                }
            }
            KeyCode::Char('R') => {
                if self.run_report.is_some() {
                    self.modal = Modal::SaveReport(String::new());
                } else {
                    self.message = "Run a graph before saving its report".into();
                }
            }
            KeyCode::Char('k') => self.open_keyframes(),
            KeyCode::Char('p') => {
                if self.selected_node.is_some() {
                    self.preview_frame_index = 0;
                    self.preview_requested = true;
                    self.preview_requested_at = Some(Instant::now());
                    self.message = "Preview requested · first synchronized frame".into();
                } else {
                    self.message = "Select a graph node before requesting a preview".into();
                }
            }
            KeyCode::Char('f') if self.preview_visible => self.toggle_preview_quality(),
            KeyCode::Char('r') if self.preview_visible => {
                if self.preview_quality == PreviewQuality::Half {
                    self.message = "Viewer ROI requires Full quality".into();
                } else if self.preview.is_some() {
                    self.preview_region_armed = true;
                    self.message = "ROI marquee armed · drag across the Viewer image".into();
                } else {
                    self.message = "Wait for a preview image before selecting an ROI".into();
                }
            }
            KeyCode::Char(' ') if self.preview_visible => self.toggle_playback(Instant::now()),
            KeyCode::Char('G') if self.preview_visible => {
                self.drag = None;
                self.modal = Modal::ViewerFrame {
                    value: String::new(),
                    invalid: false,
                };
            }
            KeyCode::Char(']') if self.preview_visible => {
                self.request_preview_frame(self.preview_frame_index.saturating_add(1));
            }
            KeyCode::Char('[') if self.preview_visible => {
                if self.preview_frame_index == 0 {
                    self.message = "Preview is already at the first frame".into();
                } else {
                    self.request_preview_frame(self.preview_frame_index - 1);
                }
            }
            KeyCode::Tab => self.select_next(1),
            KeyCode::BackTab => self.select_next(-1),
            KeyCode::Up => self.nudge_selected(0.0, -2.0),
            KeyCode::Down => self.nudge_selected(0.0, 2.0),
            KeyCode::Left => self.nudge_selected(-2.0, 0.0),
            KeyCode::Right => self.nudge_selected(2.0, 0.0),
            KeyCode::Char('i') => self.open_selected_inspector_or_input(),
            KeyCode::Char('N') if !self.preview_visible => {
                self.modal = Modal::FilterSettings {
                    target: None,
                    value: String::new(),
                };
                self.message = "Enter one unary filter, for example gamma=gamma=1.4".into();
            }
            KeyCode::Char('l') => self.begin_rename(),
            KeyCode::Char('O') => self.add_operation(FilterOperation::LensFlare(
                crate::filtergraph::LensFlareSettings::default(),
            )),
            KeyCode::Char('D') => self.add_operation(FilterOperation::ObjectMarker(
                ObjectMarkerSettings::default(),
            )),
            KeyCode::Char('n') => self.add_operation(FilterOperation::GaussianBlur(
                GaussianBlur::new(3, 1.2).expect("built-in blur defaults are valid"),
            )),
            KeyCode::Char('U') => self.add_operation(FilterOperation::Bloom(Default::default())),
            KeyCode::Char('H') => self.add_operation(FilterOperation::Glow(Default::default())),
            KeyCode::Char('g') => self.add_operation(FilterOperation::Exposure(
                Exposure::new(0.0).expect("built-in Exposure default is valid"),
            )),
            KeyCode::Char('e') => self.add_operation(FilterOperation::Sobel),
            KeyCode::Char('h') => {
                self.add_operation(FilterOperation::Shuffle(ChannelShuffle::identity()))
            }
            KeyCode::Char('b') => self.add_operation(FilterOperation::Blend(BlendSettings::new(
                Blend::new(BlendMode::Normal, 1.0).expect("built-in blend defaults are valid"),
            ))),
            KeyCode::Char('P') => self.add_operation(FilterOperation::Panorama(
                crate::filtergraph::PanoramaSettings::new(896, 896, 0, 0, 48)
                    .expect("built-in Panorama defaults are valid"),
            )),
            KeyCode::Char('M') => self.add_operation(FilterOperation::Multifocus(
                crate::filtergraph::MultifocusSettings::default(),
            )),
            KeyCode::Char('[') => self.adjust_selected_operation(-1),
            KeyCode::Char(']') => self.adjust_selected_operation(1),
            KeyCode::Char('B') => self.cycle_blend_mode(),
            KeyCode::Char('F') => self.cycle_blend_mask_fit(),
            KeyCode::Char('A') => self.toggle_blend_mask_channel(),
            KeyCode::Char('J') => self.offset_blend_mask(-1, 0),
            KeyCode::Char('L') => self.offset_blend_mask(1, 0),
            KeyCode::Char('K') => self.offset_blend_mask(0, -1),
            KeyCode::Char('I') => self.offset_blend_mask(0, 1),
            KeyCode::Char(',') => self.adjust_blur(-0.1),
            KeyCode::Char('.') => self.adjust_blur(0.1),
            KeyCode::Char('o') => self.begin_link_from_selected(),
            KeyCode::Char('s') => self.select_next_source(),
            KeyCode::Char('1'..='9') => {
                self.target_role = match key.code {
                    KeyCode::Char(digit) => digit.to_digit(10).unwrap_or(1) as usize - 1,
                    _ => 0,
                }
            }
            KeyCode::Char('t') => self.cycle_target_input(),
            KeyCode::Char('c') => self.connect_selected(false),
            KeyCode::Char('r') => self.connect_selected(true),
            KeyCode::Char('x') => self.disconnect_selected(),
            KeyCode::Char('d') => self.delete_selected(),
            KeyCode::Delete | KeyCode::Backspace => {
                if self.selected_cable.is_some() {
                    self.delete_selected_cable();
                } else {
                    self.delete_selected();
                }
            }
            KeyCode::Char('z') => self.history(false),
            KeyCode::Char('y') => self.history(true),
            KeyCode::Char('w') => self.save(),
            KeyCode::Char('S') => self.modal = Modal::SaveAs(String::new()),
            KeyCode::Char('v') => self.validate(),
            KeyCode::Char('m') => self.toggle_mapping(),
            KeyCode::Char('C') => self.toggle_contour_mapping(),
            KeyCode::Char('V') => self.toggle_object_marker_contours(),
            KeyCode::Char('a') => self.auto_layout = true,
            KeyCode::Char('+') => {
                if let Some(node) = self.selected_variable_input_node() {
                    match self.editor.add_input_port(&node) {
                        Ok(index) => {
                            self.target_role = index;
                            self.message = format!("Added input {} · connect with c", index + 1);
                        }
                        Err(error) => self.show_error(error),
                    }
                } else {
                    let (x, y, zoom) = self.viewport.values();
                    if let Err(error) = self.viewport.set(x, y, zoom * 1.2) {
                        self.show_error(error);
                    }
                }
            }
            KeyCode::Char('-') => {
                let (x, y, zoom) = self.viewport.values();
                if let Err(error) = self.viewport.set(x, y, zoom / 1.2) {
                    self.show_error(error);
                }
            }
            _ => {}
        }
    }

    fn reduce_benchmark_history(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc => {
                self.modal = Modal::None;
                self.benchmark_comparison = None;
            }
            KeyCode::Up => {
                self.benchmark_history_selected = self.benchmark_history_selected.saturating_sub(1);
                self.benchmark_comparison = None;
            }
            KeyCode::Down => {
                self.benchmark_history_selected = self
                    .benchmark_history_selected
                    .saturating_add(1)
                    .min(self.benchmark_history.len().saturating_sub(1));
                self.benchmark_comparison = None;
            }
            KeyCode::Char('a') => {
                self.benchmark_compare_selection[0] = Some(self.benchmark_history_selected);
                self.message = format!(
                    "Selected history record {} as A",
                    self.benchmark_history_selected + 1
                );
            }
            KeyCode::Char('b') => {
                self.benchmark_compare_selection[1] = Some(self.benchmark_history_selected);
                self.message = format!(
                    "Selected history record {} as B",
                    self.benchmark_history_selected + 1
                );
            }
            KeyCode::Enter => {
                if let [Some(left), Some(right)] = self.benchmark_compare_selection {
                    if left == right {
                        self.message = "Choose two different history records to compare".into();
                        self.benchmark_comparison = None;
                    } else {
                        let result = compare_records(
                            &self.benchmark_history[left],
                            &self.benchmark_history[right],
                        );
                        let status = match result.status {
                            crate::benchmark::CompatibilityStatus::Compatible => "compatible",
                            crate::benchmark::CompatibilityStatus::Incompatible => "incompatible",
                            crate::benchmark::CompatibilityStatus::Unknown => "unknown",
                        };
                        let reasons = result
                            .reasons
                            .iter()
                            .map(|reason| format!("{}: {}", reason.field, reason.message))
                            .collect::<Vec<_>>()
                            .join("; ");
                        self.message = if reasons.is_empty() {
                            format!("Benchmark comparison: {status}")
                        } else {
                            format!("Benchmark comparison: {status} · {reasons}")
                        };
                        self.benchmark_comparison = Some(result);
                    }
                } else {
                    self.message = "Mark records with a and b before comparing".into();
                }
            }
            KeyCode::Char('e') | KeyCode::Char('c')
                if self
                    .benchmark_history
                    .get(self.benchmark_history_selected)
                    .is_some() =>
            {
                let format = if key.code == KeyCode::Char('e') {
                    BenchmarkExportFormat::Json
                } else {
                    BenchmarkExportFormat::Csv
                };
                self.modal = Modal::BenchmarkExport {
                    format,
                    record_index: self.benchmark_history_selected,
                    value: String::new(),
                };
            }
            _ => {}
        }
    }

    fn open_keyframes(&mut self) {
        let Some(node) = self.selected_node.as_ref() else {
            self.message = "Select an Exposure or Lens Flare node before opening keyframes".into();
            return;
        };
        if self.selected_is_exposure(node) {
            self.keyframe_param_id = EXPOSURE_STOPS_PARAM_ID.into();
            self.message = "Exposure keyframes · a add · e edit · d delete · k close".into();
        } else if self.selected_is_lens_flare(node) {
            self.keyframe_param_id = LENS_FLARE_SOURCE_X_PARAM_ID.into();
            self.message =
                "Lens Flare source X · Left/Right select X/Y · a add · e edit · d delete".into();
        } else {
            self.message = "Keyframes are available for Exposure and Lens Flare nodes".into();
            return;
        }
        self.keyframes_visible = true;
        self.keyframe_selection = 0;
    }

    fn open_selected_inspector_or_input(&mut self) {
        let selected = self
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| self.selected_node.as_ref() == Some(&node.id));
        let Some(node) = selected else {
            self.open_lens_flare_inspector_or_input();
            return;
        };
        if !offers_filter_settings(&node.operation) {
            self.open_lens_flare_inspector_or_input();
            return;
        }
        let mut value = String::new();
        node.operation.append_canonical(&mut value, false);
        self.modal = Modal::FilterSettings {
            target: Some((node.id, node.operation.name())),
            value,
        };
    }

    fn open_lens_flare_inspector_or_input(&mut self) {
        let selected_scene = self.selected_node.as_ref().and_then(|id| {
            self.editor
                .canvas_nodes()
                .into_iter()
                .find(|node| &node.id == id)
                .and_then(|node| match node.operation {
                    FilterOperation::LensFlare(scene) => Some((id.clone(), scene)),
                    _ => None,
                })
        });
        if let Some((node, _)) = selected_scene {
            self.lens_flare_inspector = Some(LensFlareInspector {
                node,
                list: LensFlareList::Sources,
                selected: 0,
                field: 0,
                editing: false,
                before: self.editor.clone(),
            });
            self.message =
                "Lens Flare inspector · Tab sources/elements · Enter edit · Esc commit".into();
        } else {
            self.modal = Modal::AddInput(String::new());
        }
    }

    fn reduce_lens_flare_inspector(&mut self, key: KeyEvent) {
        let Some(mut inspector) = self.lens_flare_inspector.take() else {
            return;
        };
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            if matches!(key.code, KeyCode::Char('z' | 'y')) {
                self.editor.record_edit_snapshot(&inspector.before);
                self.lens_flare_inspector = None;
                self.history(matches!(key.code, KeyCode::Char('y')));
            } else {
                self.lens_flare_inspector = Some(inspector);
            }
            return;
        }
        match key.code {
            KeyCode::Esc => {
                self.editor.record_edit_snapshot(&inspector.before);
                self.lens_flare_inspector = None;
                self.message = "Lens Flare scene edit committed".into();
                return;
            }
            KeyCode::Tab => {
                inspector.list = match inspector.list {
                    LensFlareList::Sources => LensFlareList::Elements,
                    LensFlareList::Elements => LensFlareList::Sources,
                };
                inspector.selected = 0;
                inspector.field = 0;
                inspector.editing = false;
            }
            KeyCode::Enter => {
                inspector.editing = !inspector.editing;
                inspector.field = 0;
            }
            KeyCode::Up | KeyCode::Down if key.modifiers.contains(KeyModifiers::SHIFT) => {
                self.reorder_lens_flare_item(&mut inspector, matches!(key.code, KeyCode::Up));
            }
            KeyCode::Up | KeyCode::Down if inspector.editing => {
                let count = self.lens_flare_field_count(&inspector);
                if count > 0 {
                    inspector.field = if matches!(key.code, KeyCode::Up) {
                        inspector.field.saturating_sub(1)
                    } else {
                        (inspector.field + 1).min(count - 1)
                    };
                }
            }
            KeyCode::Up | KeyCode::Down => {
                let count = self.lens_flare_item_count(&inspector);
                if count > 0 {
                    inspector.selected = if matches!(key.code, KeyCode::Up) {
                        inspector.selected.saturating_sub(1)
                    } else {
                        (inspector.selected + 1).min(count - 1)
                    };
                    inspector.field = 0;
                }
            }
            KeyCode::Left | KeyCode::Right if inspector.editing => {
                self.adjust_lens_flare_field(
                    &inspector,
                    if matches!(key.code, KeyCode::Right) {
                        1.0
                    } else {
                        -1.0
                    },
                );
            }
            KeyCode::Char('a') => self.add_lens_flare_item(&mut inspector),
            KeyCode::Char('d') | KeyCode::Delete => self.delete_lens_flare_item(&mut inspector),
            KeyCode::Char('t') if inspector.list == LensFlareList::Elements => {
                self.cycle_lens_flare_element(&inspector);
                inspector.field = 0;
                inspector.editing = false;
            }
            _ => {}
        }
        self.lens_flare_inspector = Some(inspector);
    }

    fn lens_flare_scene(
        &self,
        inspector: &LensFlareInspector,
    ) -> Option<crate::filtergraph::LensFlareSettings> {
        self.editor.canvas_nodes().into_iter().find_map(|node| {
            (node.id == inspector.node)
                .then_some(node.operation)
                .and_then(|operation| match operation {
                    FilterOperation::LensFlare(scene) => Some(scene),
                    _ => None,
                })
        })
    }

    fn lens_flare_item_count(&self, inspector: &LensFlareInspector) -> usize {
        self.lens_flare_scene(inspector)
            .map_or(0, |scene| match inspector.list {
                LensFlareList::Sources => scene.sources.len(),
                LensFlareList::Elements => scene.elements.len(),
            })
    }

    fn lens_flare_field_count(&self, inspector: &LensFlareInspector) -> usize {
        let Some(scene) = self.lens_flare_scene(inspector) else {
            return 0;
        };
        match inspector.list {
            LensFlareList::Sources => 2,
            LensFlareList::Elements => scene
                .elements
                .get(inspector.selected)
                .map_or(0, |item| flare_element_fields(item.element).len()),
        }
    }

    fn replace_lens_flare_scene(
        &mut self,
        inspector: &LensFlareInspector,
        scene: crate::filtergraph::LensFlareSettings,
    ) {
        if let Err(error) = scene.to_lens_flare() {
            self.message = format!("Invalid Lens Flare edit · {error}");
            return;
        }
        match self
            .editor
            .replace_operation_during_edit(&inspector.node, FilterOperation::LensFlare(scene))
        {
            Ok(()) => {}
            Err(error) => self.show_error(error),
        }
    }

    fn adjust_lens_flare_field(&mut self, inspector: &LensFlareInspector, direction: f32) {
        let Some(mut scene) = self.lens_flare_scene(inspector) else {
            return;
        };
        let step = 0.01;
        match inspector.list {
            LensFlareList::Sources => {
                if let Some(source) = scene.sources.get_mut(inspector.selected) {
                    let coordinate = if inspector.field == 0 {
                        &mut source.x
                    } else {
                        &mut source.y
                    };
                    *coordinate = (*coordinate + direction * step).clamp(0.0, 1.0);
                }
            }
            LensFlareList::Elements => {
                if let Some(item) = scene.elements.get_mut(inspector.selected) {
                    adjust_flare_element(&mut item.element, inspector.field, direction);
                }
            }
        }
        self.replace_lens_flare_scene(inspector, scene);
    }

    fn add_lens_flare_item(&mut self, inspector: &mut LensFlareInspector) {
        let Some(mut scene) = self.lens_flare_scene(inspector) else {
            return;
        };
        match inspector.list {
            LensFlareList::Sources if scene.sources.len() < MAX_FLARE_SOURCES => {
                scene.sources.push(FlareSource { x: 0.5, y: 0.5 });
                inspector.selected = scene.sources.len() - 1;
            }
            LensFlareList::Elements if scene.elements.len() < MAX_GPU_FLARE_ELEMENTS => {
                let mut id = 0_u64;
                while scene.elements.iter().any(|item| item.id.get() == id) {
                    id = id.saturating_add(1);
                }
                scene.elements.push(FlareElementSpec {
                    id: FlareElementId::new(id),
                    element: default_flare_element(0),
                });
                inspector.selected = scene.elements.len() - 1;
            }
            _ => {
                self.message = "Lens Flare list is at its eight-item limit".into();
                return;
            }
        }
        inspector.field = 0;
        self.replace_lens_flare_scene(inspector, scene);
    }

    fn delete_lens_flare_item(&mut self, inspector: &mut LensFlareInspector) {
        let Some(mut scene) = self.lens_flare_scene(inspector) else {
            return;
        };
        let (len, removed) = match inspector.list {
            LensFlareList::Sources => (
                scene.sources.len(),
                if scene.sources.len() > 1 && inspector.selected < scene.sources.len() {
                    scene.sources.remove(inspector.selected);
                    true
                } else {
                    false
                },
            ),
            LensFlareList::Elements => (
                scene.elements.len(),
                if scene.elements.len() > 1 && inspector.selected < scene.elements.len() {
                    scene.elements.remove(inspector.selected);
                    true
                } else {
                    false
                },
            ),
        };
        if removed {
            inspector.selected = inspector.selected.min(len.saturating_sub(2));
            inspector.field = 0;
            self.replace_lens_flare_scene(inspector, scene);
        } else {
            self.message = "Lens Flare scenes must retain at least one source and element".into();
        }
    }

    fn cycle_lens_flare_element(&mut self, inspector: &LensFlareInspector) {
        let Some(mut scene) = self.lens_flare_scene(inspector) else {
            return;
        };
        let Some(item) = scene.elements.get_mut(inspector.selected) else {
            return;
        };
        let kind = match item.element {
            FlareElement::Glow { .. } => 1,
            FlareElement::Halo { .. } => 2,
            FlareElement::Ring { .. } => 3,
            FlareElement::Streak { .. } => 4,
            FlareElement::Ghost { .. } => 5,
            FlareElement::Iris { .. } => 6,
            FlareElement::Starburst { .. } => 0,
        };
        item.element = default_flare_element(kind);
        self.replace_lens_flare_scene(inspector, scene);
    }

    fn reorder_lens_flare_item(&mut self, inspector: &mut LensFlareInspector, up: bool) {
        let Some(mut scene) = self.lens_flare_scene(inspector) else {
            return;
        };
        let len = match inspector.list {
            LensFlareList::Sources => scene.sources.len(),
            LensFlareList::Elements => scene.elements.len(),
        };
        let target = if up {
            inspector.selected.checked_sub(1)
        } else {
            (inspector.selected + 1 < len).then_some(inspector.selected + 1)
        };
        if let Some(target) = target {
            match inspector.list {
                LensFlareList::Sources => scene.sources.swap(inspector.selected, target),
                LensFlareList::Elements => scene.elements.swap(inspector.selected, target),
            }
            inspector.selected = target;
            self.replace_lens_flare_scene(inspector, scene);
        }
    }

    fn reduce_keyframes(&mut self, key: KeyEvent) {
        let key_count = self
            .selected_keyframes()
            .map_or(0, |track| track.keys().len());
        match key.code {
            KeyCode::Esc | KeyCode::Char('k') => self.keyframes_visible = false,
            KeyCode::Left | KeyCode::Right
                if self
                    .selected_node
                    .as_ref()
                    .is_some_and(|node| self.selected_is_lens_flare(node)) =>
            {
                self.keyframe_param_id = if self.keyframe_param_id == LENS_FLARE_SOURCE_X_PARAM_ID {
                    LENS_FLARE_SOURCE_Y_PARAM_ID.into()
                } else {
                    LENS_FLARE_SOURCE_X_PARAM_ID.into()
                };
                self.keyframe_selection = 0;
                self.message = format!(
                    "Lens Flare source {} · Left/Right select X/Y · a add · e edit · d delete",
                    if self.keyframe_param_id == LENS_FLARE_SOURCE_X_PARAM_ID {
                        "X"
                    } else {
                        "Y"
                    }
                );
            }
            KeyCode::Up if key_count > 0 => {
                self.keyframe_selection = self.keyframe_selection.saturating_sub(1);
            }
            KeyCode::Down if key_count > 0 => {
                self.keyframe_selection = (self.keyframe_selection + 1).min(key_count - 1);
            }
            KeyCode::Char('a') => self.modal = Modal::KeyframeEntry(String::new()),
            KeyCode::Char('e') if key_count > 0 => {
                if let Some(track) = self.selected_keyframes() {
                    let key = track.keys()[self.keyframe_selection.min(track.keys().len() - 1)];
                    self.modal = Modal::KeyframeEntry(format!(
                        "{}={}:{}",
                        format_track_time(key.time),
                        key.value,
                        interpolation_name(track.interpolation())
                    ));
                }
            }
            KeyCode::Char('d') | KeyCode::Delete if key_count > 0 => {
                if let (Some(node), Some(track)) =
                    (self.selected_node.clone(), self.selected_keyframes())
                {
                    let selected =
                        track.keys()[self.keyframe_selection.min(track.keys().len() - 1)].time;
                    let result = if self.keyframe_param_id == EXPOSURE_STOPS_PARAM_ID {
                        self.editor.remove_exposure_key(&node, selected)
                    } else {
                        self.editor
                            .remove_key(&node, &self.keyframe_param_id, selected)
                    };
                    match result {
                        Ok(()) => {
                            self.keyframe_selection = self.keyframe_selection.saturating_sub(1);
                            self.message = format!("Removed {} keyframe", self.keyframe_label());
                        }
                        Err(error) => self.show_error(error),
                    }
                }
            }
            _ => {}
        }
    }

    fn selected_is_exposure(&self, id: &NodeId) -> bool {
        self.editor
            .canvas_nodes()
            .iter()
            .any(|node| &node.id == id && matches!(node.operation, FilterOperation::Exposure(_)))
    }

    fn selected_is_lens_flare(&self, id: &NodeId) -> bool {
        self.editor
            .canvas_nodes()
            .iter()
            .any(|node| &node.id == id && matches!(node.operation, FilterOperation::LensFlare(_)))
    }

    fn selected_keyframes(&self) -> Option<&crate::keyframes::AnimationTrack> {
        let id = self.selected_node.as_ref()?;
        self.editor
            .animation_set()
            .track_for_target(id.as_str(), &self.keyframe_param_id)
    }

    fn commit_keyframe_entry(&mut self, source: &str) {
        let Some(node) = self.selected_node.clone() else {
            self.message = "Select an Exposure or Lens Flare node before editing keyframes".into();
            return;
        };
        match AnimationSet::parse_editor_key(source) {
            Ok((domain, time, value, interpolation)) => {
                let result = if self.keyframe_param_id == EXPOSURE_STOPS_PARAM_ID {
                    self.editor
                        .upsert_exposure_key(&node, domain, time, value, interpolation)
                } else {
                    self.editor.upsert_key(
                        &node,
                        &self.keyframe_param_id,
                        domain,
                        time,
                        value,
                        interpolation,
                    )
                };
                match result {
                    Ok(()) => {
                        self.keyframe_selection = self
                            .selected_keyframes()
                            .and_then(|track| {
                                track
                                    .keys()
                                    .binary_search_by_key(&time, |key| key.time)
                                    .ok()
                                    .map(|index| index.min(track.keys().len().saturating_sub(1)))
                            })
                            .unwrap_or(0);
                        self.message = format!("Updated {} keyframe", self.keyframe_label());
                    }
                    Err(error) => self.show_error(error),
                }
            }
            Err(error) => self.message = format!("Invalid keyframe · {error}"),
        }
    }

    fn keyframe_label(&self) -> &str {
        match self.keyframe_param_id.as_str() {
            LENS_FLARE_SOURCE_X_PARAM_ID => "Lens Flare source X",
            LENS_FLARE_SOURCE_Y_PARAM_ID => "Lens Flare source Y",
            _ => "Exposure",
        }
    }

    fn begin_render_request(&mut self) {
        let labels = self.editor.mapped_output_labels().to_vec();
        if labels.is_empty() {
            self.message =
                "F5 needs a mapped output · add a node and map one of its outputs".into();
            return;
        }

        let projected_outputs = self
            .editor
            .canvas_nodes()
            .into_iter()
            .flat_map(|node| node.outputs)
            .map(|output| (output.label, output.kind))
            .collect::<HashMap<_, _>>();
        let mut outputs = Vec::with_capacity(labels.len());
        for label in &labels {
            match projected_outputs.get(label) {
                Some(kind) => outputs.push((label.clone(), *kind)),
                None => {
                    self.message = format!("F5 cannot resolve mapped output {label:?}");
                    return;
                }
            }
        }
        if outputs
            .iter()
            .any(|(_, kind)| *kind != EditorOutputKind::Image)
        {
            self.message = format!(
                "Artifact output 1 of {} · enter destination path",
                outputs.len()
            );
            self.modal = Modal::RunArtifactDestinations {
                outputs,
                index: 0,
                paths: Vec::new(),
                value: String::new(),
            };
            return;
        }
        if labels.len() > 1 {
            self.message = format!(
                "Image output 1 of {} · enter destination path",
                labels.len()
            );
            self.modal = Modal::RunImageDestinations {
                labels,
                index: 0,
                paths: Vec::new(),
                value: String::new(),
            };
            return;
        }
        self.modal = Modal::RunOutput(String::new());
    }

    fn toggle_preview_quality(&mut self) {
        if self.preview_region.is_some() {
            self.message = "Clear the ROI before switching Viewer quality".into();
            return;
        }
        self.stop_playback();
        self.preview_region_armed = false;
        self.drag = None;
        self.preview_quality = match self.preview_quality {
            PreviewQuality::Full => PreviewQuality::Half,
            PreviewQuality::Half => PreviewQuality::Full,
        };
        self.request_preview_frame(self.preview_frame_index);
        self.message = format!(
            "Preview requested · {} quality",
            self.preview_quality.label()
        );
    }

    fn toggle_playback(&mut self, now: Instant) {
        if self.playback.is_some() {
            self.stop_playback();
            self.message = "Playback paused".into();
            return;
        }
        if self
            .editor
            .sources()
            .first()
            .is_none_or(|source| crate::still_image_path(&source.path).is_some())
        {
            self.message = "Playback requires a moving primary input".into();
            return;
        }
        let Some(frame) = &self.preview else {
            self.message = "Wait for a preview image before starting playback".into();
            return;
        };
        if frame.quality != self.preview_quality {
            self.message = "Wait for the selected Viewer quality before starting playback".into();
            return;
        }
        if !frame.timestamp_seconds.is_finite() {
            self.message = "Playback requires a valid starting timestamp".into();
            return;
        }
        self.preview_requested = false;
        self.preview_requested_at = None;
        self.preview_frame_index = frame.frame_index;
        self.preview_region_armed = false;
        self.drag = None;
        self.playback_generation = self.playback_generation.wrapping_add(1);
        self.playback = Some(ViewerPlayback {
            generation: self.playback_generation,
            starts_at: now,
            start_pts: frame.timestamp_seconds,
        });
        self.message = "Playing selected output".into();
    }

    fn stop_playback(&mut self) {
        if self.playback.take().is_some() {
            self.preview_requested = false;
            self.preview_requested_at = None;
            if let Some(frame) = &self.preview {
                self.preview_frame_index = frame.frame_index;
            }
        }
    }

    fn request_next_playback_frame(&mut self) {
        let Some(ordinal) = self.preview_frame_index.checked_add(1) else {
            self.stop_playback();
            self.message = "Playback ended at the last frame ordinal".into();
            return;
        };
        self.request_preview_frame(ordinal);
        self.message = format!("Playing · requesting frame {ordinal}");
    }

    fn request_preview_frame(&mut self, ordinal: u64) {
        self.preview_frame_index = ordinal;
        self.preview_requested = true;
        self.preview_requested_at = Some(Instant::now());
        self.message = format!("Preview frame {ordinal} requested");
    }

    fn finish_modal(&mut self) {
        match std::mem::replace(&mut self.modal, Modal::None) {
            Modal::AddInput(value) => match value.split_once('=') {
                Some((label, path)) if !label.is_empty() && !path.is_empty() => {
                    if let Err(error) = self.editor.add_input(label, path) {
                        self.show_error(error);
                    } else {
                        self.selected_source = Some(label.to_owned());
                        self.message = format!("Added source {label}");
                    }
                }
                _ => self.message = "Input must use LABEL=PATH".into(),
            },
            Modal::RenameNode(label) => {
                let Some(node) = self.selected_node.clone() else {
                    self.message = "Select a node before renaming it".into();
                    return;
                };
                match self.editor.rename_node(&node, &label) {
                    Ok(()) => self.message = format!("Renamed node output to {label}"),
                    Err(error) => self.show_error(error),
                }
            }
            Modal::SaveAs(path) => {
                if path.is_empty() {
                    self.message = "Save cancelled: no path supplied".into();
                } else {
                    self.graph_path = Some(PathBuf::from(path));
                    self.save();
                }
            }
            Modal::RunOutput(path) => {
                if path.is_empty() {
                    self.message = "Render cancelled: no output path supplied".into();
                    self.pending_benchmark_config = None;
                } else {
                    self.run_requested = Some(RenderRequest::Image(PathBuf::from(path)));
                }
            }
            Modal::RunImageDestinations {
                labels,
                index,
                mut paths,
                value,
            } => {
                if value.is_empty() {
                    self.message = format!(
                        "Destination path for mapped image output {:?} cannot be empty",
                        labels[index]
                    );
                    self.modal = Modal::RunImageDestinations {
                        labels,
                        index,
                        paths,
                        value,
                    };
                } else {
                    let path = normalize_destination_path(Path::new(&value));
                    if paths
                        .iter()
                        .any(|existing| normalize_destination_path(existing) == path)
                    {
                        self.message = format!(
                            "Destination path {:?} duplicates an earlier mapped output",
                            path
                        );
                        self.modal = Modal::RunImageDestinations {
                            labels,
                            index,
                            paths,
                            value,
                        };
                        return;
                    }
                    paths.push(path);
                    if index + 1 < labels.len() {
                        self.message = format!(
                            "Image output {} of {} · enter destination path",
                            index + 2,
                            labels.len()
                        );
                        self.modal = Modal::RunImageDestinations {
                            labels,
                            index: index + 1,
                            paths,
                            value: String::new(),
                        };
                    } else {
                        self.run_requested = Some(RenderRequest::ImageOutputs(paths));
                    }
                }
            }
            Modal::RunArtifactDestinations {
                outputs,
                index,
                mut paths,
                value,
            } => {
                let (label, kind) = &outputs[index];
                if value.is_empty() {
                    self.message =
                        format!("Destination path for mapped output {label:?} cannot be empty");
                    self.modal = Modal::RunArtifactDestinations {
                        outputs,
                        index,
                        paths,
                        value,
                    };
                } else {
                    let expected_extension = still_artifact_extension(*kind);
                    let mut path = PathBuf::from(&value);
                    let extension = path.extension().and_then(|extension| extension.to_str());
                    if extension.is_none_or(str::is_empty) {
                        path.set_extension(expected_extension);
                    } else if !extension
                        .is_some_and(|extension| extension.eq_ignore_ascii_case(expected_extension))
                    {
                        self.message = format!(
                            "Mapped output {label:?} requires the .{expected_extension} extension"
                        );
                        self.modal = Modal::RunArtifactDestinations {
                            outputs,
                            index,
                            paths,
                            value,
                        };
                        return;
                    }
                    let path = normalize_destination_path(&path);
                    if paths
                        .iter()
                        .any(|existing| normalize_destination_path(existing) == path)
                    {
                        self.message = format!(
                            "Destination path {:?} duplicates an earlier mapped output",
                            path
                        );
                        self.modal = Modal::RunArtifactDestinations {
                            outputs,
                            index,
                            paths,
                            value,
                        };
                        return;
                    }
                    paths.push(path);
                    if index + 1 < outputs.len() {
                        self.message = format!(
                            "Artifact output {} of {} · enter destination path",
                            index + 2,
                            outputs.len()
                        );
                        self.modal = Modal::RunArtifactDestinations {
                            outputs,
                            index: index + 1,
                            paths,
                            value: String::new(),
                        };
                    } else {
                        self.run_requested = Some(RenderRequest::ObjectMarkerArtifacts(paths));
                    }
                }
            }
            Modal::FilterSettings { target, value } => {
                let operation = parse_filter_settings(&value);
                match (operation, &target) {
                    (Ok(operation), None) => self.add_operation(operation),
                    (Ok(operation), Some((node, filter))) if operation.name() == *filter => {
                        if let Err(error) = self.editor.set_operation(node, operation) {
                            self.show_error(error);
                            self.modal = Modal::FilterSettings { target, value };
                        } else {
                            self.message = format!("{filter} settings updated");
                        }
                    }
                    (Ok(_), Some((_, filter))) => {
                        self.message = format!("Enter a single {filter} operation");
                        self.modal = Modal::FilterSettings { target, value };
                    }
                    (Err(error), _) => {
                        self.message = error;
                        self.modal = Modal::FilterSettings { target, value };
                    }
                }
            }
            Modal::ViewerFrame { value, .. } => {
                if value.len() <= MAX_FRAME_ORDINAL_DIGITS
                    && value.bytes().all(|byte| byte.is_ascii_digit())
                    && let Ok(ordinal) = value.parse()
                {
                    self.request_preview_frame(ordinal);
                } else {
                    self.modal = Modal::ViewerFrame {
                        value,
                        invalid: true,
                    };
                }
            }
            Modal::KeyframeEntry(source) => self.commit_keyframe_entry(&source),
            Modal::BenchmarkSettings(value) => match parse_benchmark_config(&value) {
                Ok(config) => {
                    self.pending_benchmark_config = Some(config);
                    self.begin_render_request();
                    if self.modal == Modal::None && self.run_requested.is_none() {
                        self.pending_benchmark_config = None;
                    }
                }
                Err(error) => {
                    self.message = format!("Benchmark settings rejected · {error}");
                    self.modal = Modal::BenchmarkSettings(value);
                }
            },
            Modal::BenchmarkExport {
                format,
                record_index,
                value,
            } => {
                if value.is_empty() {
                    self.message = "Benchmark export needs a destination file".into();
                    self.modal = Modal::BenchmarkExport {
                        format,
                        record_index,
                        value,
                    };
                } else if let Some(record) = self.benchmark_history.get(record_index).cloned() {
                    self.benchmark_export_requested = Some(BenchmarkExportRequest {
                        record,
                        format,
                        destination: PathBuf::from(value),
                    });
                } else {
                    self.message = "Selected benchmark history record is unavailable".into();
                    self.modal = Modal::BenchmarkHistory;
                }
            }
            Modal::SaveReport(path) => {
                if path.is_empty() {
                    self.message = "Report save cancelled: no path supplied".into();
                } else if self.run_report.is_none() {
                    self.message = "No completed run report is available".into();
                } else {
                    self.report_requested = Some(PathBuf::from(path));
                }
            }
            Modal::BenchmarkHistory => {
                self.modal = Modal::BenchmarkHistory;
            }
            Modal::None => {}
        }
    }

    fn begin_rename(&mut self) {
        let Some(id) = self.selected_node.as_ref() else {
            self.message = "Select a node before renaming it".into();
            return;
        };
        let label = self
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| &node.id == id)
            .map(|node| node.output_label)
            .unwrap_or_default();
        self.modal = Modal::RenameNode(label);
    }

    fn add_operation(&mut self, operation: FilterOperation) {
        let index = self.editor.canvas_nodes().len();
        let position = CanvasPosition {
            x: 4.0 + (index % 3) as f32 * 35.0,
            y: 3.0 + (index / 3) as f32 * 9.0,
        };
        match self.editor.add_node(operation, position) {
            Ok(id) => {
                let source = self
                    .selected_node
                    .as_ref()
                    .filter(|node| self.has_image_output(node))
                    .cloned()
                    .map(EditorSource::NodeOutput)
                    .or_else(|| {
                        self.selected_source
                            .clone()
                            .map(EditorSource::ExternalInput)
                    });
                if let Some(source) = source
                    && let Err(error) = self.editor.connect(source, ImageInput::new(id.clone()))
                {
                    self.show_error(error);
                }
                let _ = self.editor.select(Some(id.clone()));
                self.selected_node = Some(id.clone());
                self.message = format!(
                    "Added {} · {}",
                    id.as_str(),
                    operation_name(&self.editor, &id)
                );
            }
            Err(error) => self.show_error(error),
        }
    }

    fn selected_variable_input_node(&self) -> Option<NodeId> {
        let selected = self.selected_node.as_ref()?;
        self.editor
            .canvas_nodes()
            .into_iter()
            .find(|node| {
                &node.id == selected
                    && matches!(
                        &node.operation,
                        FilterOperation::Panorama(_) | FilterOperation::Multifocus(_)
                    )
            })
            .map(|node| node.id)
    }

    fn cycle_target_input(&mut self) {
        let Some(selected) = self.selected_node.as_ref() else {
            self.message = "Select a node before choosing an input".into();
            return;
        };
        let Some(node) = self
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| &node.id == selected)
        else {
            return;
        };
        if node.inputs.is_empty() {
            return;
        }
        self.target_role = (self.target_role + 1) % node.inputs.len();
        self.message = format!(
            "Selected input {} of {}",
            self.target_role + 1,
            node.inputs.len()
        );
    }

    fn begin_link_from_selected(&mut self) {
        self.pending_source = self
            .selected_node
            .as_ref()
            .filter(|node| self.has_image_output(node))
            .cloned()
            .map(EditorSource::NodeOutput)
            .or_else(|| {
                self.selected_source
                    .clone()
                    .map(EditorSource::ExternalInput)
            });
        self.message = if self.pending_source.is_some() {
            "Link source selected · choose target, then c connect or r reconnect; Esc cancels"
                .into()
        } else {
            "Select a source or node first".into()
        };
    }

    fn has_image_output(&self, node: &NodeId) -> bool {
        self.editor
            .canvas_nodes()
            .into_iter()
            .find(|candidate| &candidate.id == node)
            .is_some_and(|candidate| {
                candidate
                    .outputs
                    .iter()
                    .any(|output| output.kind == EditorOutputKind::Image)
            })
    }

    fn connect_selected(&mut self, replace: bool) {
        let Some(target) = self.selected_node.clone() else {
            self.message = "Select a target node first".into();
            return;
        };
        let source = self.pending_source.clone().or_else(|| {
            self.selected_source
                .clone()
                .map(EditorSource::ExternalInput)
        });
        let Some(source) = source else {
            self.begin_link_from_selected();
            return;
        };
        let input = input_for_role(target, self.target_role);
        let result = if replace {
            self.editor.reconnect(source, input)
        } else {
            self.editor.connect(source, input)
        };
        match result {
            Ok(()) => {
                self.pending_source = None;
                self.message = if replace {
                    "Input reconnected"
                } else {
                    "Input connected"
                }
                .into();
            }
            Err(error) => self.show_error(error),
        }
    }

    fn disconnect_selected(&mut self) {
        if self.selected_cable.is_some() {
            self.delete_selected_cable();
            return;
        }
        let Some(target) = self.selected_node.clone() else {
            self.message = "Select a node first".into();
            return;
        };
        let input = input_for_role(target, self.target_role);
        match self.editor.disconnect(input) {
            Ok(()) => self.message = "Input disconnected".into(),
            Err(error) => self.show_error(error),
        }
    }

    fn delete_selected_cable(&mut self) {
        let Some(target) = self.selected_cable.clone() else {
            self.message = "Select a cable first".into();
            return;
        };
        match self.editor.disconnect(target.clone()) {
            Ok(()) => {
                self.selected_cable = None;
                self.message = "Cable disconnected · Ctrl+Z to undo".into();
            }
            Err(error) => self.show_error(error),
        }
    }

    fn delete_selected(&mut self) {
        let Some(id) = self.selected_node.clone() else {
            self.message = "Select a node first".into();
            return;
        };
        match self.editor.delete_node(&id) {
            Ok(()) => {
                self.selected_node = self
                    .editor
                    .canvas_nodes()
                    .first()
                    .map(|node| node.id.clone());
                let _ = self.editor.select(self.selected_node.clone());
                self.message = format!("Deleted {}", id.as_str());
            }
            Err(error) => self.show_error(error),
        }
    }

    fn nudge_selected(&mut self, dx: f32, dy: f32) {
        let Some(id) = self.selected_node.clone() else {
            return;
        };
        let current = self
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| node.id == id)
            .map(|node| node.position)
            .unwrap_or(CanvasPosition { x: 0.0, y: 0.0 });
        match self.editor.move_node(
            &id,
            CanvasPosition {
                x: current.x + dx,
                y: current.y + dy,
            },
        ) {
            Ok(()) => self.message = format!("Moved {}", id.as_str()),
            Err(error) => self.show_error(error),
        }
    }

    fn select_next(&mut self, direction: isize) {
        let nodes = self.editor.canvas_nodes();
        if nodes.is_empty() {
            return;
        }
        let current = self
            .selected_node
            .as_ref()
            .and_then(|id| nodes.iter().position(|node| &node.id == id))
            .unwrap_or(0) as isize;
        let next = (current + direction).rem_euclid(nodes.len() as isize) as usize;
        self.selected_node = Some(nodes[next].id.clone());
        let _ = self.editor.select(self.selected_node.clone());
    }

    fn select_next_source(&mut self) {
        let sources = self.editor.sources();
        if sources.is_empty() {
            self.message = "No source inputs · press i to add LABEL=PATH".into();
            return;
        }
        let current = self
            .selected_source
            .as_ref()
            .and_then(|label| sources.iter().position(|source| &source.label == label))
            .unwrap_or(0);
        let next = (current + 1) % sources.len();
        self.selected_source = Some(sources[next].label.clone());
        self.pending_source = self
            .selected_source
            .clone()
            .map(EditorSource::ExternalInput);
        self.message = format!("Selected source {}", sources[next].label);
    }

    fn history(&mut self, redo: bool) {
        let changed = if redo {
            self.editor.redo()
        } else {
            self.editor.undo()
        };
        if changed {
            self.selected_node = self.editor.selected().cloned();
            self.message = if redo { "Redo" } else { "Undo" }.into();
        } else {
            self.message = if redo {
                "Nothing to redo"
            } else {
                "Nothing to undo"
            }
            .into();
        }
    }

    fn validate(&mut self) {
        match self.editor.export() {
            Ok(_) => self.message = "Graph validates and is ready to save/run".into(),
            Err(error) => self.show_error(error),
        }
    }

    fn adjust_selected_operation(&mut self, direction: i32) {
        let Some(id) = self.selected_node.clone() else {
            self.message = "Select a node first".into();
            return;
        };
        let operation = self
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| node.id == id)
            .map(|node| node.operation);
        let operation = match operation {
            Some(FilterOperation::GaussianBlur(blur)) => {
                let radius = (blur.radius as i32 + direction).clamp(1, 31) as u32;
                match GaussianBlur::new(radius, blur.sigma) {
                    Ok(blur) => FilterOperation::GaussianBlur(blur),
                    Err(error) => {
                        self.show_error(error);
                        return;
                    }
                }
            }
            Some(FilterOperation::Exposure(exposure)) => FilterOperation::Exposure(
                Exposure::new((exposure.stops + direction as f32 * 0.25).clamp(-32.0, 32.0))
                    .expect("clamped Exposure stops are valid"),
            ),
            Some(FilterOperation::ObjectMarker(settings)) => {
                FilterOperation::ObjectMarker(ObjectMarkerSettings {
                    threshold: (i16::from(settings.threshold) + direction as i16).clamp(0, 255)
                        as u8,
                    ..settings
                })
            }
            Some(FilterOperation::Blend(blend)) => {
                let opacity = (blend.config.opacity + direction as f32 * 0.05).clamp(0.0, 1.0);
                let mut updated = blend;
                updated.config =
                    Blend::new(blend.config.mode, opacity).expect("clamped blend opacity is valid");
                FilterOperation::Blend(updated)
            }
            _ => {
                self.message =
                    "Select Blur, Exposure, Blend, or Object Marker to adjust with [/]".into();
                return;
            }
        };
        match self.editor.set_operation(&id, operation) {
            Ok(()) => self.message = "Updated selected node parameter".into(),
            Err(error) => self.show_error(error),
        }
    }

    fn adjust_blur(&mut self, sigma_delta: f32) {
        let Some(id) = self.selected_node.clone() else {
            self.message = "Select a Blur node first".into();
            return;
        };
        let blur = self
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| node.id == id)
            .and_then(|node| match node.operation {
                FilterOperation::GaussianBlur(blur) => Some(blur),
                _ => None,
            });
        let Some(blur) = blur else {
            self.message = "Select a Blur node · ,/. sigma".into();
            return;
        };
        let sigma = (blur.sigma + sigma_delta).clamp(0.1, 10.0);
        let updated = GaussianBlur::new(blur.radius, sigma);
        match updated {
            Ok(blur) => match self
                .editor
                .set_operation(&id, FilterOperation::GaussianBlur(blur))
            {
                Ok(()) => self.message = format!("Blur sigma · {sigma:.1}"),
                Err(error) => self.show_error(error),
            },
            Err(error) => self.show_error(error),
        }
    }

    fn cycle_blend_mode(&mut self) {
        const MODES: &[BlendMode] = &[
            BlendMode::Normal,
            BlendMode::Dissolve,
            BlendMode::Behind,
            BlendMode::Clear,
            BlendMode::Add,
            BlendMode::Multiply,
            BlendMode::Screen,
            BlendMode::Darken,
            BlendMode::Lighten,
            BlendMode::ColorBurn,
            BlendMode::LinearBurn,
            BlendMode::DarkerColor,
            BlendMode::ColorDodge,
            BlendMode::LinearDodge,
            BlendMode::LighterColor,
            BlendMode::Overlay,
            BlendMode::SoftLight,
            BlendMode::HardLight,
            BlendMode::VividLight,
            BlendMode::LinearLight,
            BlendMode::PinLight,
            BlendMode::HardMix,
            BlendMode::Difference,
            BlendMode::Exclusion,
            BlendMode::Subtract,
            BlendMode::Divide,
            BlendMode::Hue,
            BlendMode::Saturation,
            BlendMode::Color,
            BlendMode::Luminosity,
        ];
        let Some(id) = self.selected_node.clone() else {
            self.message = "Select a Blend node first".into();
            return;
        };
        let blend = self
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| node.id == id)
            .and_then(|node| match node.operation {
                FilterOperation::Blend(blend) => Some(blend),
                _ => None,
            });
        let Some(blend) = blend else {
            self.message = "Select a Blend node to cycle its mode".into();
            return;
        };
        let index = MODES
            .iter()
            .position(|mode| *mode == blend.config.mode)
            .unwrap_or(0);
        let mode = MODES[(index + 1) % MODES.len()];
        let mut updated = blend;
        updated.config =
            Blend::new(mode, blend.config.opacity).expect("existing blend opacity is valid");
        match self
            .editor
            .set_operation(&id, FilterOperation::Blend(updated))
        {
            Ok(()) => self.message = format!("Blend mode · {mode:?}"),
            Err(error) => self.show_error(error),
        }
    }

    fn cycle_blend_mask_fit(&mut self) {
        let Some(id) = self.selected_node.clone() else {
            self.message = "Select a Blend node first".into();
            return;
        };
        let Some(mut settings) = self
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| node.id == id)
            .and_then(|node| match node.operation {
                FilterOperation::Blend(settings) => Some(settings),
                _ => None,
            })
        else {
            self.message = "Select a Blend node to change mask fit".into();
            return;
        };
        settings.mask_fit = match settings.mask_fit {
            BlendMaskFit::Native => BlendMaskFit::Contain,
            BlendMaskFit::Contain => BlendMaskFit::Cover,
            BlendMaskFit::Cover => BlendMaskFit::Stretch,
            BlendMaskFit::Stretch => BlendMaskFit::Native,
        };
        match self
            .editor
            .set_operation(&id, FilterOperation::Blend(settings))
        {
            Ok(()) => self.message = format!("Blend matte fit · {:?}", settings.mask_fit),
            Err(error) => self.show_error(error),
        }
    }

    fn toggle_blend_mask_channel(&mut self) {
        let Some(node) = self
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| self.selected_node.as_ref() == Some(&node.id))
        else {
            self.message = "Select a Blend node with a connected matte".into();
            return;
        };
        let FilterOperation::Blend(mut settings) = node.operation else {
            self.message = "Select a Blend node with a connected matte".into();
            return;
        };
        if !node.inputs.get(2).is_some_and(|port| port.source.is_some()) {
            self.message = "Connect a Blend matte before changing its channel".into();
            return;
        }
        settings.mask_channel = match settings.mask_channel {
            BlendMaskChannel::Alpha => BlendMaskChannel::Gray,
            BlendMaskChannel::Gray => BlendMaskChannel::Alpha,
        };
        match self
            .editor
            .set_operation(&node.id, FilterOperation::Blend(settings))
        {
            Ok(()) => self.message = format!("Blend matte channel · {:?}", settings.mask_channel),
            Err(error) => self.show_error(error),
        }
    }

    fn offset_blend_mask(&mut self, dx: i32, dy: i32) {
        let Some(id) = self.selected_node.clone() else {
            self.message = "Select a Blend node first".into();
            return;
        };
        let Some(mut settings) = self
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| node.id == id)
            .and_then(|node| match node.operation {
                FilterOperation::Blend(settings) => Some(settings),
                _ => None,
            })
        else {
            self.message = "Select a Blend node to move its matte".into();
            return;
        };
        settings.mask_x = settings.mask_x.saturating_add(dx);
        settings.mask_y = settings.mask_y.saturating_add(dy);
        match self
            .editor
            .set_operation(&id, FilterOperation::Blend(settings))
        {
            Ok(()) => {
                self.message = format!(
                    "Blend matte offset · {}, {}",
                    settings.mask_x, settings.mask_y
                )
            }
            Err(error) => self.show_error(error),
        }
    }

    fn toggle_mapping(&mut self) {
        let Some(id) = self.selected_node.clone() else {
            self.message = "Select a node first".into();
            return;
        };
        let Some(output) = self
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| node.id == id)
            .and_then(|node| {
                let kind = if matches!(node.operation, FilterOperation::ObjectMarker(_)) {
                    EditorOutputKind::Labels
                } else {
                    EditorOutputKind::Image
                };
                node.outputs.into_iter().find(|output| output.kind == kind)
            })
        else {
            return;
        };
        let result = if output.kind == EditorOutputKind::Image {
            self.editor.set_mapped_output(&id, !output.mapped)
        } else {
            self.editor
                .set_mapped_output_port(&output.id, !output.mapped)
        };
        match result {
            Ok(()) => {
                self.message = if output.mapped {
                    format!("Unmapped [{}]", output.label)
                } else {
                    format!("Mapped [{}] as graph output", output.label)
                };
            }
            Err(error) => self.show_error(error),
        }
    }

    fn toggle_contour_mapping(&mut self) {
        let Some(node) = self.selected_node.clone() else {
            self.message = "Select an Object Marker node first".into();
            return;
        };
        let output = self
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|canvas_node| canvas_node.id == node)
            .and_then(|canvas_node| {
                canvas_node
                    .outputs
                    .into_iter()
                    .find(|output| output.kind == EditorOutputKind::Contours)
            });
        let Some(output) = output else {
            self.message = "Enable Object Marker contours with V first".into();
            return;
        };
        match self
            .editor
            .set_mapped_output_port(&output.id, !output.mapped)
        {
            Ok(()) => {
                self.message = if output.mapped {
                    format!("Unmapped [{}]", output.label)
                } else {
                    format!("Mapped [{}]", output.label)
                };
            }
            Err(error) => self.show_error(error),
        }
    }

    fn toggle_object_marker_contours(&mut self) {
        let Some(id) = self.selected_node.clone() else {
            self.message = "Select an Object Marker node first".into();
            return;
        };
        let Some(mut settings) = self
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| node.id == id)
            .and_then(|node| match node.operation {
                FilterOperation::ObjectMarker(settings) => Some(settings),
                _ => None,
            })
        else {
            self.message = "Select an Object Marker node first".into();
            return;
        };
        settings.contours = !settings.contours;
        match self
            .editor
            .set_operation(&id, FilterOperation::ObjectMarker(settings))
        {
            Ok(()) => {
                self.message = format!(
                    "Object Marker contours {}",
                    if settings.contours {
                        "enabled"
                    } else {
                        "disabled"
                    }
                )
            }
            Err(error) => self.show_error(error),
        }
    }

    fn animation_path_is_explicit(&self) -> bool {
        if self.animation_path_explicit {
            return true;
        }
        match (&self.animation_path, &self.saved_graph_path) {
            (Some(path), Some(graph_path)) => path != &animation_path_for_graph(graph_path),
            (Some(_), None) => true,
            (None, _) => false,
        }
    }

    fn save(&mut self) {
        let Some(path) = self.graph_path.clone() else {
            self.modal = Modal::SaveAs(String::new());
            return;
        };
        let document = match self.editor.export() {
            Ok(document) => document,
            Err(error) => {
                self.show_error(error);
                return;
            }
        };
        match document.save_atomic(&path) {
            Ok(()) => {
                let animation = self.editor.animation_set().clone();
                let save_as = self.saved_graph_path.as_ref() != Some(&path);
                let explicit_animation_path = self.animation_path_is_explicit();
                let sidecar_path = if explicit_animation_path {
                    self.animation_path
                        .clone()
                        .unwrap_or_else(|| animation_path_for_graph(&path))
                } else {
                    animation_path_for_graph(&path)
                };
                let should_save_animation = animation != self.saved_animation
                    || (save_as && !animation.tracks().is_empty());
                let mut saved_animation_path = None;
                if should_save_animation {
                    let serialized = match animation.to_json() {
                        Ok(serialized) => serialized,
                        Err(error) => {
                            self.message = format!(
                                "Graph saved to {}; animation not saved: {error}",
                                path.display()
                            );
                            return;
                        }
                    };
                    if let Err(error) = write_atomic_replace(&sidecar_path, serialized.as_bytes()) {
                        self.message = format!(
                            "Graph saved to {}; animation not saved: {error}",
                            path.display()
                        );
                        return;
                    }
                    self.saved_animation = animation;
                    saved_animation_path = Some(sidecar_path);
                }
                if !explicit_animation_path {
                    self.animation_path = Some(animation_path_for_graph(&path));
                }
                self.saved_graph_path = Some(path.clone());
                let mut layout = UiDocument::capture(&self.editor);
                if let Err(error) = layout.set_viewport(self.viewport) {
                    self.message = format!(
                        "Graph saved to {}{}; invalid canvas view: {error}",
                        path.display(),
                        saved_animation_path
                            .as_ref()
                            .map(|path| format!(" and animation sidecar {}", path.display()))
                            .unwrap_or_default()
                    );
                    return;
                }
                match layout.save_atomic(UiDocument::path_for_graph(&path)) {
                    Ok(()) => {
                        let animation = saved_animation_path
                            .as_ref()
                            .map(|path| format!(" and animation sidecar {}", path.display()))
                            .unwrap_or_default();
                        self.message =
                            format!("Saved {}{} and canvas layout", path.display(), animation);
                    }
                    Err(error) => {
                        self.message = format!(
                            "Graph saved to {}{}; layout not saved: {error}",
                            path.display(),
                            saved_animation_path
                                .as_ref()
                                .map(|path| format!(" and animation sidecar {}", path.display()))
                                .unwrap_or_default()
                        )
                    }
                }
            }
            Err(error) => self.message = format!("Could not save graph: {error}"),
        }
    }

    fn apply_preview_mouse(&mut self, kind: MouseEventKind, column: u16, row: u16, area: Rect) {
        if !self.preview_region_armed {
            return;
        }
        let (_, image_area) = preview_areas(area);
        match kind {
            MouseEventKind::Down(MouseButton::Left) if point_in_rect(image_area, column, row) => {
                self.drag = Some(DragState::PreviewRegion {
                    start: (column, row),
                    current: (column, row),
                });
                self.message = "Selecting Viewer ROI · release to render".into();
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                if let Some(DragState::PreviewRegion { start, .. }) = &self.drag {
                    let start = *start;
                    self.drag = Some(DragState::PreviewRegion {
                        start,
                        current: (column, row),
                    });
                }
            }
            MouseEventKind::Up(MouseButton::Left) => {
                let Some(DragState::PreviewRegion { start, .. }) = self.drag.take() else {
                    return;
                };
                let Some(preview) = &self.preview else {
                    self.preview_region_armed = false;
                    self.message = "Preview image was cleared before the ROI was selected".into();
                    return;
                };
                let (source_width, source_height, source_region) =
                    (preview.width, preview.height, preview.region);
                let region = map_preview_drag_to_roi(
                    start,
                    (column, row),
                    fit_preview_rect(source_width, source_height, image_area).unwrap_or_default(),
                    source_width,
                    source_height,
                    source_region,
                );
                self.preview_region_armed = false;
                let Some(region) = region else {
                    self.message = "ROI selection did not overlap the preview image".into();
                    return;
                };
                self.preview_region = Some(region);
                self.preview_requested = true;
                self.preview_requested_at = Some(Instant::now());
                self.message = format!(
                    "Preview ROI · ({}, {}) {}×{} · rendering",
                    region.x, region.y, region.width, region.height
                );
            }
            _ => {}
        }
    }

    fn apply_mouse(&mut self, kind: MouseEventKind, column: u16, row: u16, area: Rect) {
        if matches!(
            self.modal,
            Modal::ViewerFrame { .. } | Modal::FilterSettings { .. }
        ) {
            return;
        }
        if self.preview_visible {
            self.apply_preview_mouse(kind, column, row, area);
            return;
        }
        let canvas = canvas_area(area);
        match kind {
            MouseEventKind::Down(MouseButton::Left) => {
                let source_panel = source_area(area);
                if let Some(source_label) =
                    source_at(column, row, source_panel, self.editor.sources())
                {
                    self.selected_cable = None;
                    self.selected_source = Some(source_label.to_owned());
                    self.pending_source =
                        Some(EditorSource::ExternalInput(source_label.to_owned()));
                    self.drag = Some(DragState::Cable {
                        source: EditorSource::ExternalInput(source_label.to_owned()),
                    });
                    self.message =
                        format!("Selected source {source_label} · click an input socket");
                    return;
                }
                if let Some((id, socket)) =
                    socket_at(column, row, canvas, self.viewport, &self.editor)
                {
                    self.selected_cable = None;
                    match socket {
                        Socket::Output => {
                            self.selected_node = Some(id.clone());
                            let _ = self.editor.select(Some(id.clone()));
                            self.pending_source = Some(EditorSource::NodeOutput(id.clone()));
                            self.drag = Some(DragState::Cable {
                                source: EditorSource::NodeOutput(id),
                            });
                            self.message = "Drag to an input socket to connect".into();
                        }
                        Socket::Input(role) => {
                            self.selected_node = Some(id.clone());
                            let _ = self.editor.select(Some(id.clone()));
                            self.target_role = role;
                            self.drag = self
                                .pending_source
                                .clone()
                                .map(|source| DragState::Cable { source });
                            if self.drag.is_none() {
                                let position = self
                                    .editor
                                    .canvas_nodes()
                                    .into_iter()
                                    .find(|node| node.id == id)
                                    .map(|node| node.position)
                                    .unwrap_or(CanvasPosition { x: 0.0, y: 0.0 });
                                self.drag = Some(DragState::Node {
                                    id,
                                    screen_origin: (column, row),
                                    position_origin: position,
                                    current: position,
                                });
                            }
                        }
                    }
                    return;
                }
                if let Some((target, target_node, target_role)) =
                    cable_at(column, row, canvas, self.viewport, &self.editor)
                {
                    self.selected_node = Some(target_node.clone());
                    self.target_role = target_role;
                    let _ = self.editor.select(Some(target_node));
                    self.selected_cable = Some(target);
                    self.pending_source = None;
                    self.drag = None;
                    self.message =
                        "Cable selected · Delete to disconnect · drag output to reconnect".into();
                    return;
                }
                if let Some(node) = node_at(column, row, canvas, self.viewport, &self.editor) {
                    self.selected_cable = None;
                    self.selected_node = Some(node.id.clone());
                    let _ = self.editor.select(Some(node.id.clone()));
                    self.drag = Some(DragState::Node {
                        id: node.id,
                        screen_origin: (column, row),
                        position_origin: node.position,
                        current: node.position,
                    });
                } else {
                    self.selected_cable = None;
                }
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                if let Some(DragState::Node {
                    id,
                    screen_origin,
                    position_origin,
                    ..
                }) = &self.drag
                {
                    let position = CanvasPosition {
                        x: position_origin.x + f32::from(column) - f32::from(screen_origin.0),
                        y: position_origin.y + f32::from(row) - f32::from(screen_origin.1),
                    };
                    self.drag = Some(DragState::Node {
                        id: id.clone(),
                        screen_origin: *screen_origin,
                        position_origin: *position_origin,
                        current: position,
                    });
                }
            }
            MouseEventKind::Up(MouseButton::Left) => {
                if let Some(DragState::Cable { source }) = self.drag.take() {
                    if let Some((target, Socket::Input(role))) =
                        socket_at(column, row, canvas, self.viewport, &self.editor)
                    {
                        self.selected_node = Some(target.clone());
                        self.target_role = role;
                        let is_connected = self
                            .editor
                            .canvas_nodes()
                            .into_iter()
                            .find(|node| node.id == target)
                            .and_then(|node| node.inputs.into_iter().nth(role))
                            .is_some_and(|input| input.source.is_some());
                        let input = ImageInput::indexed(target, role);
                        let result = if is_connected {
                            self.editor.reconnect(source, input)
                        } else {
                            self.editor.connect(source, input)
                        };
                        match result {
                            Ok(()) => {
                                self.pending_source = None;
                                self.message = "Cable connected".into();
                            }
                            Err(error) => self.show_error(error),
                        }
                    }
                } else if let Some(DragState::Node {
                    id,
                    current,
                    position_origin,
                    ..
                }) = self.drag.take()
                    && current != position_origin
                    && let Err(error) = self.editor.move_node(&id, current)
                {
                    self.show_error(error);
                }
            }
            MouseEventKind::ScrollUp => self.pan(0.0, -2.0),
            MouseEventKind::ScrollDown => self.pan(0.0, 2.0),
            MouseEventKind::ScrollLeft => self.pan(-2.0, 0.0),
            MouseEventKind::ScrollRight => self.pan(2.0, 0.0),
            _ => {}
        }
    }

    fn pan(&mut self, x: f32, y: f32) {
        let (old_x, old_y, zoom) = self.viewport.values();
        if let Err(error) = self.viewport.set(old_x + x, old_y + y, zoom) {
            self.show_error(error);
        }
    }

    fn show_error(&mut self, error: impl std::fmt::Debug) {
        self.message = format!("Edit rejected · {error:?}");
    }
}

fn destination_value_mut(modal: &mut Modal) -> Option<&mut String> {
    match modal {
        Modal::RunArtifactDestinations { value, .. }
        | Modal::RunImageDestinations { value, .. } => Some(value),
        _ => None,
    }
}

/// Opens the interactive graph editor without creating a GPU executor.
pub fn run(
    graph_path: Option<PathBuf>,
    input_bindings: Vec<String>,
    animation_path: Option<PathBuf>,
    no_mouse: bool,
    image_protocol: crate::args::TerminalImageProtocol,
) -> Result<(), String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err("the mforge TUI requires an interactive terminal on stdin and stdout".into());
    }
    let mut editor = if let Some(path) = &graph_path {
        let source = std::fs::read_to_string(path)
            .map_err(|error| format!("could not read graph {}: {error}", path.display()))?;
        let document = GraphDocument::from_mfg(&source, &input_bindings, &[])
            .map_err(|error| format!("could not load graph: {error}"))?;
        EditorState::from_document(document)
    } else {
        EditorState::new(parse_input_bindings(&input_bindings)?)
    };
    let mut viewport = CanvasViewport::default();
    if let Some(path) = graph_path.as_deref() {
        let ui_path = UiDocument::path_for_graph(path);
        match UiDocument::load(&ui_path) {
            Ok(layout) => {
                let stale = layout.apply(&mut editor);
                if !stale.is_empty() {
                    eprintln!("ignored {} stale canvas positions", stale.len());
                }
                viewport = layout.viewport();
            }
            Err(error) if ui_path.exists() => {
                eprintln!("ignored canvas sidecar {}: {error}", ui_path.display());
            }
            Err(_) => {}
        }
    }
    let mut app = App::new(editor, graph_path.clone(), viewport);
    match benchmark_history_directory() {
        Some(directory) => match load_history(&directory) {
            Ok(history) => app.benchmark_history = history,
            Err(_) => {
                app.message =
                    "Benchmark history could not be loaded; inspect its JSON records".into()
            }
        },
        None => app.message = "Benchmark history storage is unavailable on this platform".into(),
    }
    let explicit_animation_path = animation_path.is_some();
    app.animation_path_explicit = explicit_animation_path;
    app.animation_path =
        animation_path.or_else(|| graph_path.as_deref().map(animation_path_for_graph));
    if let Some(path) = app.animation_path.as_ref()
        && (explicit_animation_path || path.exists())
    {
        let source = std::fs::read_to_string(path).map_err(|error| {
            format!(
                "could not read animation sidecar {}: {error}",
                path.display()
            )
        })?;
        let animation = AnimationSet::parse(Some(&source), &[]).map_err(|error| {
            format!(
                "could not load animation sidecar {}: {error}",
                path.display()
            )
        })?;
        app.editor.load_animation_set(animation).map_err(|error| {
            format!(
                "could not bind animation sidecar {}: {error:?}",
                path.display()
            )
        })?;
    }
    app.saved_animation = app.editor.animation_set().clone();
    with_terminal(no_mouse, |terminal, mouse_capture| {
        if !no_mouse && !mouse_capture {
            app.message = "Mouse capture unavailable · use keyboard controls".into();
        }
        let mut preview_renderer = PreviewRenderer::new(preview_picker(image_protocol));
        event_loop(&mut app, terminal, &mut preview_renderer, mouse_capture)
    })
}

fn with_terminal(
    no_mouse: bool,
    run: impl FnOnce(&mut DefaultTerminal, bool) -> Result<(), String>,
) -> Result<(), String> {
    install_mouse_restore_panic_hook();
    let mut terminal =
        ratatui::try_init().map_err(|error| format!("could not initialize terminal: {error}"))?;
    let mut guard = RestorationGuard::new(restore_terminal_state);
    let mouse_capture = !no_mouse && execute!(terminal.backend_mut(), EnableMouseCapture).is_ok();
    let result = run(&mut terminal, mouse_capture);
    guard.restore();
    result
}

fn preview_picker(requested: crate::args::TerminalImageProtocol) -> Picker {
    use crate::args::TerminalImageProtocol;

    let protocol = match requested {
        TerminalImageProtocol::HalfBlock => ProtocolType::Halfblocks,
        TerminalImageProtocol::Kitty => ProtocolType::Kitty,
        TerminalImageProtocol::Sixel => ProtocolType::Sixel,
        TerminalImageProtocol::Iterm2 => ProtocolType::Iterm2,
        TerminalImageProtocol::Auto => {
            let term = std::env::var("TERM").unwrap_or_default();
            let program = std::env::var("TERM_PROGRAM").ok();
            passive_image_protocol(&term, program.as_deref())
        }
    };
    let mut picker = Picker::halfblocks();
    picker.set_protocol_type(protocol);
    picker
}

fn passive_image_protocol(terminal: &str, program: Option<&str>) -> ProtocolType {
    if terminal.starts_with("tmux") || terminal.starts_with("screen") {
        ProtocolType::Halfblocks
    } else if terminal == "xterm-kitty" || terminal.starts_with("kitty-") {
        ProtocolType::Kitty
    } else if terminal.contains("sixel") {
        ProtocolType::Sixel
    } else if matches!(program, Some("iTerm.app" | "WezTerm")) {
        ProtocolType::Iterm2
    } else {
        ProtocolType::Halfblocks
    }
}

fn restore_terminal_state() {
    let mut stdout = io::stdout();
    let _ = execute!(stdout, DisableMouseCapture);
    ratatui::restore();
}

fn benchmark_history_directory() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        return std::env::var_os("HOME").map(|home| {
            PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("motionforge")
                .join("benchmark-history")
        });
    }
    #[cfg(target_os = "windows")]
    {
        return std::env::var_os("APPDATA").map(|app_data| {
            PathBuf::from(app_data)
                .join("motionforge")
                .join("benchmark-history")
        });
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(state) = std::env::var_os("XDG_STATE_HOME") {
            return Some(
                PathBuf::from(state)
                    .join("motionforge")
                    .join("benchmark-history"),
            );
        }
        return std::env::var_os("HOME").map(|home| {
            PathBuf::from(home)
                .join(".local")
                .join("state")
                .join("motionforge")
                .join("benchmark-history")
        });
    }
    #[allow(unreachable_code)]
    None
}

fn install_mouse_restore_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic| {
        let mut stdout = io::stdout();
        let _ = execute!(stdout, DisableMouseCapture);
        previous(panic);
    }));
}

struct RestorationGuard<F: FnMut()> {
    restore: Option<F>,
}

impl<F: FnMut()> RestorationGuard<F> {
    fn new(restore: F) -> Self {
        Self {
            restore: Some(restore),
        }
    }

    fn restore(&mut self) {
        if let Some(mut restore) = self.restore.take() {
            restore();
        }
    }
}

impl<F: FnMut()> Drop for RestorationGuard<F> {
    fn drop(&mut self) {
        self.restore();
    }
}

fn event_loop(
    app: &mut App,
    terminal: &mut DefaultTerminal,
    preview_renderer: &mut PreviewRenderer,
    mouse_capture: bool,
) -> Result<(), String> {
    let mut worker = None;
    let mut benchmark_worker = None;
    let mut report_worker = None;
    let mut preview_worker = None;
    let mut quit_after_render = false;
    let mut quit_after_benchmark = false;
    let mut quit_after_report = false;
    let mut quit_after_preview = false;
    while !app.quit {
        refresh_worker(app, &mut worker, &mut quit_after_render);
        refresh_benchmark_worker(app, &mut benchmark_worker, &mut quit_after_benchmark);
        refresh_report_worker(app, &mut report_worker, &mut quit_after_report);
        preview_renderer.poll();
        refresh_preview_worker(
            app,
            &mut preview_worker,
            preview_renderer,
            &mut quit_after_preview,
        );
        terminal
            .draw(|frame| draw_with_preview(frame, app, preview_renderer, &mut preview_worker))
            .map_err(|error| format!("terminal draw failed: {error}"))?;
        let poll_interval = if app.playback.is_some() { 10 } else { 100 };
        if event::poll(Duration::from_millis(poll_interval)).map_err(|error| error.to_string())? {
            match event::read().map_err(|error| error.to_string())? {
                Event::Key(key) if key.kind != crossterm::event::KeyEventKind::Release => {
                    let before = preview_editor_snapshot(&app.editor);
                    app.reduce(key);
                    invalidate_preview_after_edit(app, before);
                }
                Event::Mouse(mouse) if mouse_capture => {
                    let size = terminal.size().map_err(|error| error.to_string())?;
                    let area = Rect::new(0, 0, size.width, size.height);
                    let before = preview_editor_snapshot(&app.editor);
                    app.apply_mouse(mouse.kind, mouse.column, mouse.row, area);
                    invalidate_preview_after_edit(app, before);
                }
                Event::Resize(_, _) => {}
                _ => {}
            }
        }
        if app.cancel_requested {
            app.cancel_requested = false;
            if let Some(worker) = &worker {
                worker.cancellation.cancel();
                app.message = "Cancellation requested · draining submitted GPU work".into();
            } else if let Some(worker) = &benchmark_worker {
                worker.cancellation.cancel();
                app.message = "Benchmark cancellation requested · draining current sample".into();
            } else {
                app.message = "No render or benchmark is running".into();
            }
        }
        if let Some(request) = app.run_requested.take() {
            if worker.is_some() || benchmark_worker.is_some() {
                app.message = "A render or benchmark is already running".into();
            } else if preview_worker.is_some() {
                app.message =
                    "Wait for the selected-output preview to finish before rendering".into();
            } else if let Some(config) = app.pending_benchmark_config.take() {
                if let Err(error) = start_benchmark(app, config, request, &mut benchmark_worker) {
                    app.pending_benchmark_config = None;
                    app.message = format!("Benchmark could not start · {error}");
                }
            } else if let Err(error) = start_render(app, request, &mut worker) {
                app.message = format!("Render could not start · {error}");
            }
        }
        if let Some(path) = app.report_requested.take() {
            if report_worker.is_some() {
                app.message = "A report is already being saved".into();
            } else if let Err(error) = start_report_save(app, path, &mut report_worker) {
                app.message = format!("Report could not be saved · {error}");
            }
        }
        if let Some(request) = app.benchmark_export_requested.take() {
            if report_worker.is_some() {
                app.message = "Wait for the active report/export to finish".into();
            } else if let Err(error) = start_benchmark_export(request, &mut report_worker) {
                app.message = format!("Benchmark export could not start · {error}");
            } else {
                app.message = "Saving benchmark export".into();
            }
        }
        if app.playback.is_some() {
            if preview_renderer.has_failed() {
                app.stop_playback();
                app.message = "Playback stopped · terminal image unavailable".into();
            } else if !app.quit
                && preview_renderer.has_presented_image()
                && preview_worker.is_none()
                && worker.is_none()
                && benchmark_worker.is_none()
            {
                app.request_next_playback_frame();
            }
        }
        if app.preview_requested {
            if worker.is_some() || benchmark_worker.is_some() {
                app.preview_requested = false;
                reject_preview_request(
                    app,
                    "Wait for the render to finish before requesting a preview",
                );
            } else if preview_worker.is_none() {
                app.preview_requested = false;
                if let Err(error) = start_preview(app, &mut preview_worker) {
                    app.stop_playback();
                    app.message = format!("Preview could not start · {error}");
                }
            }
        }
        if app.quit
            && let Some(worker) = &worker
        {
            worker.cancellation.cancel();
            app.message = "Stopping render before exit · draining submitted GPU work".into();
            app.quit = false;
            quit_after_render = true;
        }
        if app.quit
            && let Some(worker) = &benchmark_worker
        {
            worker.cancellation.cancel();
            app.message = "Stopping benchmark before exit · saving completed samples".into();
            app.quit = false;
            quit_after_benchmark = true;
        }
        if app.quit && report_worker.is_some() {
            app.message = "Waiting for the report file to finish saving".into();
            app.quit = false;
            quit_after_report = true;
        }
        if app.quit && preview_worker.is_some() {
            app.message = "Waiting for the submitted preview to finish before exit".into();
            app.quit = false;
            quit_after_preview = true;
        }
    }
    Ok(())
}

type PreviewCompletion = (std::result::Result<PreviewFrame, String>, Duration);

struct PreviewWorker {
    graph_snapshot: String,
    animation: AnimationSet,
    selected_node: NodeId,
    region: Option<Roi>,
    requested_frame_index: u64,
    quality: PreviewQuality,
    playback_generation: Option<u64>,
    handle: Option<JoinHandle<PreviewCompletion>>,
    ready: Option<PreviewCompletion>,
    staged: Option<(PreviewFrame, Duration)>,
}

fn reject_preview_request(app: &mut App, message: &str) {
    app.preview_requested_at = None;
    app.message = message.into();
}

fn graph_snapshot(editor: &EditorState) -> Option<String> {
    editor.export().ok().map(|document| document.to_mfg())
}

fn preview_editor_snapshot(editor: &EditorState) -> (Option<String>, AnimationSet) {
    (graph_snapshot(editor), editor.animation_set().clone())
}

fn invalidate_preview_after_edit(app: &mut App, before: (Option<String>, AnimationSet)) {
    let (graph, animation) = before;
    if (app.preview.is_some() || app.preview_visible)
        && (graph_snapshot(&app.editor) != graph || app.editor.animation_set() != &animation)
    {
        app.stop_playback();
        app.preview = None;
        app.preview_visible = false;
        app.preview_region = None;
        app.preview_region_armed = false;
        app.drag = None;
        app.message = "Graph or animation changed · previous preview cleared".into();
    }
}

fn start_preview(app: &mut App, worker_slot: &mut Option<PreviewWorker>) -> Result<(), String> {
    start_preview_impl(
        app,
        worker_slot,
        crate::run_tui_preview_request_with_result_cache,
    )
}

#[cfg(test)]
fn start_preview_with_runner(
    app: &mut App,
    worker_slot: &mut Option<PreviewWorker>,
    runner: fn(
        crate::filtergraph::FilterGraph,
        String,
        &Mutex<PreviewStillSourceCache>,
    ) -> std::result::Result<PreviewFrame, String>,
) -> Result<(), String> {
    start_preview_impl(
        app,
        worker_slot,
        move |graph, output, _request, source_cache, _result_cache| {
            runner(graph, output, source_cache)
        },
    )
}

fn start_preview_impl<R>(
    app: &mut App,
    worker_slot: &mut Option<PreviewWorker>,
    runner: R,
) -> Result<(), String>
where
    R: FnOnce(
            crate::filtergraph::FilterGraph,
            String,
            PreviewRequest,
            &Mutex<PreviewStillSourceCache>,
            &Mutex<PreviewResultCache>,
        ) -> std::result::Result<PreviewFrame, String>
        + Send
        + 'static,
{
    let request_started_at = app.preview_requested_at.take().unwrap_or_else(Instant::now);
    let document = app
        .editor
        .export()
        .map_err(|error| format!("graph validation failed: {error:?}"))?;
    let node_id = app
        .selected_node
        .as_ref()
        .ok_or_else(|| "no graph node is selected".to_owned())?;
    let output_label = app
        .editor
        .canvas_nodes()
        .into_iter()
        .find(|node| &node.id == node_id)
        .map(|node| node.output_label)
        .ok_or_else(|| format!("selected graph node {} no longer exists", node_id.as_str()))?;
    let selected_node = node_id.clone();
    let graph_snapshot = document.to_mfg();
    let animation = app.editor.animation_set().clone();
    let cache_eligible = animation.tracks().is_empty();
    let animation_document =
        (!cache_eligible).then(|| (document.node_ids().to_vec(), animation.clone()));
    let graph = document.into_filter_graph();
    let preview_region = app.preview_region;
    let requested_frame_index = app.preview_frame_index;
    let source_cache = Arc::clone(&app.preview_source_cache);
    let result_cache = Arc::clone(&app.preview_result_cache);
    let preview_request = PreviewRequest {
        cache_eligible,
        quality: app.preview_quality,
        region: preview_region,
        frame_index: requested_frame_index,
        animation_document,
    };
    let handle = thread::spawn(move || {
        let preview = runner(
            graph,
            output_label,
            preview_request,
            &source_cache,
            &result_cache,
        );
        (preview, request_started_at.elapsed())
    });
    *worker_slot = Some(PreviewWorker {
        graph_snapshot,
        animation,
        selected_node,
        region: preview_region,
        requested_frame_index,
        quality: app.preview_quality,
        playback_generation: app.playback.map(|playback| playback.generation),
        handle: Some(handle),
        ready: None,
        staged: None,
    });
    app.preview_visible = true;
    app.message = if app.playback.is_some() {
        format!("Playing · rendering frame {requested_frame_index}")
    } else {
        format!("Preview rendering · selected frame {requested_frame_index}")
    };
    Ok(())
}

fn refresh_preview_worker(
    app: &mut App,
    worker_slot: &mut Option<PreviewWorker>,
    preview_renderer: &mut PreviewRenderer,
    quit_after_preview: &mut bool,
) {
    let Some(worker) = worker_slot.as_mut() else {
        return;
    };
    if worker
        .handle
        .as_ref()
        .is_some_and(|handle| !handle.is_finished())
    {
        return;
    }
    if let Some(handle) = worker.handle.take() {
        worker.ready = Some(
            handle
                .join()
                .unwrap_or_else(|_| (Err("Preview worker panicked".into()), Duration::ZERO)),
        );
    }
    let canceled = *quit_after_preview
        || worker.playback_generation != app.playback.map(|playback| playback.generation);
    let stale = !app.preview_visible
        || graph_snapshot(&app.editor).as_deref() != Some(worker.graph_snapshot.as_str())
        || app.editor.animation_set() != &worker.animation
        || app.selected_node.as_ref() != Some(&worker.selected_node)
        || app.preview_region != worker.region
        || app.preview_frame_index != worker.requested_frame_index
        || app.preview_quality != worker.quality;
    let terminal_failed = worker.staged.is_some() && preview_renderer.has_failed();
    if worker.staged.is_some() && !stale && !canceled && !terminal_failed {
        return;
    }
    if !stale
        && !canceled
        && let Some(playback) = app.playback
        && let Some((Ok(next), _)) = &worker.ready
    {
        let deadline = app.preview.as_ref().and_then(|current| {
            playback.deadline(next.timestamp_seconds, current.timestamp_seconds)
        });
        match deadline {
            Some(deadline) if Instant::now() < deadline => return,
            Some(_) => {}
            None => {
                worker.ready = Some((
                    Err("frame timestamps must be finite and increasing".into()),
                    Duration::ZERO,
                ));
            }
        }
    }
    let mut worker = worker_slot.take().expect("finished preview worker exists");
    if worker.staged.is_some() {
        preview_renderer.cancel_pending_image();
    }
    if stale && !canceled {
        app.stop_playback();
        app.message =
            "Preview discarded · graph, animation, selection, or frame changed while it was rendering".into();
    } else if terminal_failed && !canceled {
        finish_preview_failure(app, "terminal image unavailable");
    } else if !canceled {
        let (result, request_elapsed) = worker
            .ready
            .take()
            .expect("completed preview result exists");
        match result {
            Ok(mut preview) => {
                if let Err(error) = preview_renderer.set_image(
                    preview.width,
                    preview.height,
                    std::mem::take(&mut preview.pixels),
                ) {
                    finish_preview_failure(app, &error);
                } else {
                    worker.staged = Some((preview, request_elapsed));
                    *worker_slot = Some(worker);
                    return;
                }
            }
            Err(error) => finish_preview_failure(app, &error),
        }
    }
    if *quit_after_preview {
        app.quit = true;
        *quit_after_preview = false;
    }
}

fn finish_preview_failure(app: &mut App, error: &str) {
    let was_playing = app.playback.is_some();
    app.stop_playback();
    if let Some(preview) = &app.preview {
        app.preview_frame_index = preview.frame_index;
        app.preview_quality = preview.quality;
    }
    app.message = if was_playing && error.contains("past the end of input") {
        format!("Playback ended · frame {}", app.preview_frame_index)
    } else if was_playing {
        format!("Playback stopped · {error}")
    } else {
        format!("Preview failed · {error}")
    };
}

struct RunWorker {
    cancellation: CancellationToken,
    progress: Arc<Mutex<RenderProgress>>,
    started: Instant,
    graph: GraphSummary,
    handle: Option<JoinHandle<RunCompletion>>,
}

struct RunCompletion {
    outcome: std::result::Result<(), IoError>,
    measurements: RunMeasurements,
}

#[derive(Clone, Copy, Debug, Default)]
struct BenchmarkProgressSnapshot {
    role: Option<SampleRole>,
    progress: RenderProgress,
}

type BenchmarkWorkerResult = Result<(BenchmarkRecord, Option<String>), String>;

struct BenchmarkWorker {
    cancellation: CancellationToken,
    progress: Arc<Mutex<BenchmarkProgressSnapshot>>,
    started: Instant,
    handle: Option<JoinHandle<BenchmarkWorkerResult>>,
}

impl Drop for BenchmarkWorker {
    fn drop(&mut self) {
        self.cancellation.cancel();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for RunWorker {
    fn drop(&mut self) {
        self.cancellation.cancel();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn start_render(
    app: &mut App,
    request: RenderRequest,
    worker_slot: &mut Option<RunWorker>,
) -> Result<(), String> {
    let document = app
        .editor
        .export()
        .map_err(|error| format!("graph validation failed: {error:?}"))?;
    let node_ids = document.node_ids().to_vec();
    let animation = app.editor.animation_set().clone();
    let graph = document.into_filter_graph();
    let image_output = match &request {
        RenderRequest::Image(path) => {
            validate_tui_render_graph(&graph)?;
            Some(output_for_tui_path(path.clone())?)
        }
        RenderRequest::ObjectMarkerArtifacts(paths) => {
            validate_tui_object_marker_render_graph(&graph, paths.len())?;
            if !animation.tracks().is_empty() {
                return Err(
                    "Object Marker artifact rendering cannot use Exposure keyframes yet".into(),
                );
            }
            None
        }
        RenderRequest::ImageOutputs(paths) => {
            validate_tui_multi_image_render_graph(&graph, paths.len())?;
            None
        }
    };
    let graph_summary = GraphSummary::from_filter_graph(&graph);
    let cancellation = CancellationToken::new();
    let progress = Arc::new(Mutex::new(RenderProgress {
        phase: RenderPhase::Preparing,
        completed_frames: 0,
        total_frames: None,
    }));
    let worker_progress = Arc::clone(&progress);
    let worker_cancellation = cancellation.clone();
    let handle = thread::spawn(move || {
        let report = |snapshot| {
            if let Ok(mut progress) = worker_progress.lock() {
                *progress = snapshot;
            }
        };
        let mut measurements = RunMeasurements::default();
        let outcome = (|| match request {
            RenderRequest::Image(_) => {
                let label = graph.outputs[0].label.clone();
                run_tui_graph_outputs(
                    graph,
                    vec![(
                        label,
                        image_output.expect("image render request has an image output"),
                    )],
                    worker_cancellation,
                    Some((node_ids, animation)),
                    Some(&mut measurements),
                    None,
                    report,
                )
            }
            RenderRequest::ImageOutputs(paths) => {
                let outputs = graph
                    .outputs
                    .iter()
                    .zip(paths)
                    .map(|(mapped, path)| Ok((mapped.label.clone(), output_for_tui_path(path)?)))
                    .collect::<std::result::Result<Vec<_>, String>>()
                    .map_err(IoError::InvalidArgument)?;
                run_tui_graph_outputs(
                    graph,
                    outputs,
                    worker_cancellation,
                    Some((node_ids, animation)),
                    Some(&mut measurements),
                    None,
                    report,
                )
            }
            RenderRequest::ObjectMarkerArtifacts(paths) => run_tui_object_marker_artifacts(
                graph,
                paths,
                worker_cancellation,
                Some(&mut measurements),
                report,
            ),
        })();
        RunCompletion {
            outcome,
            measurements,
        }
    });
    *worker_slot = Some(RunWorker {
        cancellation,
        progress,
        started: Instant::now(),
        graph: graph_summary,
        handle: Some(handle),
    });
    app.run_progress = RenderProgress {
        phase: RenderPhase::Preparing,
        completed_frames: 0,
        total_frames: None,
    };
    app.run_elapsed = Duration::ZERO;
    app.run_active = true;
    app.run_report = None;
    app.message = "Render started".into();
    Ok(())
}

fn parse_benchmark_config(value: &str) -> Result<BenchmarkConfig, String> {
    let mut fields = value.split(',');
    let warmups = fields.next().unwrap_or_default();
    let samples = fields.next().ok_or("enter warmups,samples[,start..end]")?;
    let range = fields.next();
    if fields.next().is_some() {
        return Err("enter warmups,samples[,start..end]".into());
    }
    let warmups = warmups
        .trim()
        .parse::<u8>()
        .map_err(|_| "warmups must be an integer from 0 to 20".to_owned())?;
    let samples = samples
        .trim()
        .parse::<u8>()
        .map_err(|_| "samples must be an integer from 1 to 100".to_owned())?;
    let mut config = BenchmarkConfig::new(warmups, samples).map_err(|error| error.to_string())?;
    if let Some(range) = range {
        let (start, end) = range
            .split_once("..")
            .ok_or("enter a finite frame range start..end")?;
        let parse_ordinal = |value: &str| {
            value
                .trim()
                .parse::<u64>()
                .map_err(|_| "frame ordinals must be nonnegative integers")
        };
        config.frame_range = Some(
            BenchmarkFrameRange::new(parse_ordinal(start)?, parse_ordinal(end)?)
                .map_err(|error| error.to_string())?,
        );
    }
    Ok(config)
}

fn start_benchmark(
    app: &mut App,
    config: BenchmarkConfig,
    request: RenderRequest,
    worker_slot: &mut Option<BenchmarkWorker>,
) -> Result<(), String> {
    if worker_slot.is_some() {
        return Err("a benchmark is already running".into());
    }
    let document = app
        .editor
        .export()
        .map_err(|error| format!("graph validation failed: {error:?}"))?;
    let node_ids = document.node_ids().to_vec();
    let animation = app.editor.animation_set().clone();
    let graph = document.into_filter_graph();
    match &request {
        RenderRequest::Image(_) => validate_tui_render_graph(&graph)?,
        RenderRequest::ImageOutputs(paths) => {
            validate_tui_multi_image_render_graph(&graph, paths.len())?;
        }
        RenderRequest::ObjectMarkerArtifacts(paths) => {
            validate_tui_object_marker_render_graph(&graph, paths.len())?;
            if !animation.tracks().is_empty() {
                return Err(
                    "Object Marker artifact benchmarking cannot use Exposure keyframes yet".into(),
                );
            }
        }
    }
    let (workload, input_fingerprint) =
        benchmark_workload(&graph, &animation, &request, config.frame_range);
    let scratch = BenchmarkScratch::new().map_err(|error| {
        format!("could not create an isolated benchmark output directory: {error}")
    })?;
    let cancellation = CancellationToken::new();
    let progress = Arc::new(Mutex::new(BenchmarkProgressSnapshot::default()));
    let worker_progress = Arc::clone(&progress);
    let worker_cancellation = cancellation.clone();
    let handle = thread::spawn(move || {
        let _scratch = scratch;
        let graph_inputs = graph.inputs.clone();
        let result = run_series_with_measurements(
            config,
            workload,
            true,
            |role| {
                if let Ok(mut state) = worker_progress.lock() {
                    *state = BenchmarkProgressSnapshot {
                        role: Some(role),
                        progress: RenderProgress {
                            phase: RenderPhase::Preparing,
                            completed_frames: 0,
                            total_frames: None,
                        },
                    };
                }
                let started = Instant::now();
                let request = match benchmark_request_for_sample(_scratch.path(), &request, role) {
                    Ok(request) => request,
                    Err(_) => {
                        return SampleObservation {
                            elapsed: Err(SampleStatus::Failed),
                            measurements: None,
                        };
                    }
                };
                let report_progress = |snapshot| {
                    if let Ok(mut state) = worker_progress.lock() {
                        state.role = Some(role);
                        state.progress = snapshot;
                    }
                };
                let mut measurements = RunMeasurements::default();
                let outcome = execute_benchmark_render(
                    graph.clone(),
                    node_ids.clone(),
                    animation.clone(),
                    request,
                    BenchmarkRenderControl {
                        cancellation: worker_cancellation.clone(),
                        measurements: Some(&mut measurements),
                        frame_range: config.frame_range,
                    },
                    report_progress,
                );
                let elapsed = match outcome {
                    Ok(()) => Ok(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)),
                    Err(IoError::Cancelled) => Err(SampleStatus::Cancelled),
                    Err(_) => Err(SampleStatus::Failed),
                };
                SampleObservation {
                    elapsed,
                    measurements: (measurements != RunMeasurements::default())
                        .then_some(measurements),
                }
            },
            || input_metadata_fingerprint(&graph_inputs).0 == input_fingerprint,
        )
        .map_err(|error: BenchmarkSeriesError| error.to_string())?;
        let record = result.record;
        let persistence_error = match benchmark_history_directory() {
            Some(directory) => append_history(&directory, &record, 50).err().map(|_| {
                "benchmark result completed but could not be saved to local history".to_owned()
            }),
            None => {
                Some("benchmark result completed but local history storage is unavailable".into())
            }
        };
        Ok((record, persistence_error))
    });
    *worker_slot = Some(BenchmarkWorker {
        cancellation,
        progress,
        started: Instant::now(),
        handle: Some(handle),
    });
    app.run_progress = RenderProgress {
        phase: RenderPhase::Preparing,
        completed_frames: 0,
        total_frames: None,
    };
    app.run_elapsed = Duration::ZERO;
    app.run_active = true;
    app.benchmark_active = true;
    app.benchmark_record = None;
    app.benchmark_current_sample = Some(SampleRole::FirstRun);
    app.run_report = None;
    app.message = "Benchmark started · first run, warmups, then measured samples".into();
    Ok(())
}

struct BenchmarkRenderControl<'a> {
    cancellation: CancellationToken,
    measurements: Option<&'a mut RunMeasurements>,
    frame_range: Option<BenchmarkFrameRange>,
}

fn execute_benchmark_render(
    graph: crate::filtergraph::FilterGraph,
    node_ids: Vec<NodeId>,
    animation: AnimationSet,
    request: RenderRequest,
    control: BenchmarkRenderControl<'_>,
    report: impl FnMut(RenderProgress),
) -> Result<(), IoError> {
    let outputs = match request {
        RenderRequest::Image(path) => {
            let output = output_for_tui_path(path).map_err(IoError::InvalidArgument)?;
            let label = graph
                .outputs
                .first()
                .ok_or_else(|| IoError::InvalidArgument("graph has no mapped output".into()))?
                .label
                .clone();
            vec![(label, output)]
        }
        RenderRequest::ImageOutputs(paths) => graph
            .outputs
            .iter()
            .zip(paths)
            .map(|(mapped, path)| {
                output_for_tui_path(path).map(|output| (mapped.label.clone(), output))
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(IoError::InvalidArgument)?,
        RenderRequest::ObjectMarkerArtifacts(paths) => {
            if control.frame_range.is_some() {
                return Err(IoError::InvalidArgument(
                    "benchmark frame ranges require mapped image outputs".into(),
                ));
            }
            return run_tui_object_marker_artifacts(
                graph,
                paths,
                control.cancellation,
                control.measurements,
                report,
            );
        }
    };
    run_tui_graph_outputs(
        graph,
        outputs,
        control.cancellation,
        Some((node_ids, animation)),
        control.measurements,
        control.frame_range,
        report,
    )
}

struct BenchmarkScratch(PathBuf);

impl BenchmarkScratch {
    fn new() -> io::Result<Self> {
        let root = std::env::temp_dir();
        for _ in 0..100 {
            let id = BENCHMARK_SCRATCH_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = root.join(format!("motionforge-benchmark-{}-{id}", std::process::id()));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "could not reserve a benchmark output directory",
        ))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for BenchmarkScratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn benchmark_request_for_sample(
    scratch: &Path,
    request: &RenderRequest,
    role: SampleRole,
) -> Result<RenderRequest, String> {
    let directory = scratch.join(match role {
        SampleRole::FirstRun => "first-run".into(),
        SampleRole::Warmup { index } => format!("warmup-{index:03}"),
        SampleRole::Measured { index } => format!("measured-{index:03}"),
    });
    fs::create_dir(&directory).map_err(|error| error.to_string())?;
    let path_for = |original: &Path, index: usize, typed: bool| {
        if typed {
            let extension = original
                .extension()
                .and_then(std::ffi::OsStr::to_str)
                .unwrap_or("json");
            directory.join(format!("artifact-{index}.{extension}"))
        } else if is_video_output(original) {
            let extension = original
                .extension()
                .and_then(std::ffi::OsStr::to_str)
                .unwrap_or("mp4");
            directory.join(format!("image-{index}.{extension}"))
        } else {
            directory.join(format!("image-{index}"))
        }
    };
    Ok(match request {
        RenderRequest::Image(path) => RenderRequest::Image(path_for(path, 0, false)),
        RenderRequest::ImageOutputs(paths) => RenderRequest::ImageOutputs(
            paths
                .iter()
                .enumerate()
                .map(|(index, path)| path_for(path, index, false))
                .collect(),
        ),
        RenderRequest::ObjectMarkerArtifacts(paths) => RenderRequest::ObjectMarkerArtifacts(
            paths
                .iter()
                .enumerate()
                .map(|(index, path)| path_for(path, index, true))
                .collect(),
        ),
    })
}

fn is_video_output(path: &Path) -> bool {
    path.extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|extension| {
            ["mp4", "mov", "mkv", "webm", "avi", "m4v"]
                .contains(&extension.to_ascii_lowercase().as_str())
        })
}

fn benchmark_workload(
    graph: &crate::filtergraph::FilterGraph,
    animation: &AnimationSet,
    request: &RenderRequest,
    range: Option<BenchmarkFrameRange>,
) -> (WorkloadIdentity, String) {
    let graph_fingerprint =
        fingerprint(format!("{}\n{animation:?}", graph.canonical_text()).as_bytes());
    let (input_metadata_fingerprint, known_input_metadata) =
        input_metadata_fingerprint(&graph.inputs);
    let output_profile = output_profile(request, range.is_some());
    let output_fingerprint = fingerprint(output_profile.as_bytes());
    let dimensions = graph
        .inputs
        .iter()
        .map(|input| still_image_dimensions(&input.path))
        .collect::<Option<Vec<_>>>()
        .filter(|dimensions| dimensions.windows(2).all(|pair| pair[0] == pair[1]))
        .and_then(|dimensions| dimensions.first().copied())
        .map(|(width, height)| format!("{width}x{height}"));
    let all_inputs_still = graph
        .inputs
        .iter()
        .all(|input| input.path.starts_with("still:"));
    let workload = WorkloadIdentity {
        graph_fingerprint,
        input_metadata_fingerprint: input_metadata_fingerprint.clone(),
        identity_confidence: known_input_metadata
            .then_some(crate::benchmark::IdentityConfidence::MetadataOnly),
        dimensions,
        rate: all_inputs_still.then(|| "still".into()),
        range: range.map_or_else(|| "full_input".into(), BenchmarkFrameRange::workload_label),
        output_fingerprint,
        output_codec: Some(output_profile),
        boundary: crate::benchmark::MeasurementBoundary::FullWorkerWithOutput,
        build_mode: Some(
            if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            }
            .into(),
        ),
        backend: None,
        device: None,
    };
    (workload, input_metadata_fingerprint)
}

fn still_image_dimensions(path: &str) -> Option<(u32, u32)> {
    let path = path.strip_prefix("still:").unwrap_or(path);
    if path.contains('%') {
        return None;
    }
    image::image_dimensions(path).ok()
}

fn input_metadata_fingerprint(inputs: &[GraphInput]) -> (String, bool) {
    let mut metadata = String::new();
    let mut known = true;
    for (index, input) in inputs.iter().enumerate() {
        let source = input.path.strip_prefix("still:").unwrap_or(&input.path);
        if source.contains('%') {
            known = false;
            metadata.push_str(&format!("{index}:sequence-unavailable;"));
            continue;
        }
        match fs::metadata(source) {
            Ok(file) => {
                let modified = file
                    .modified()
                    .ok()
                    .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                    .map(|duration| duration.as_nanos());
                if let Some(modified) = modified {
                    metadata.push_str(&format!("{index}:{}:{modified};", file.len()));
                } else {
                    known = false;
                    metadata.push_str(&format!("{index}:{}:mtime-unavailable;", file.len()));
                }
            }
            Err(_) => {
                known = false;
                metadata.push_str(&format!("{index}:unavailable;"));
            }
        }
    }
    (fingerprint(metadata.as_bytes()), known)
}

fn output_profile(request: &RenderRequest, ranged: bool) -> String {
    let values = match request {
        RenderRequest::Image(path) => vec![output_kind(path, false)],
        RenderRequest::ImageOutputs(paths) => {
            paths.iter().map(|path| output_kind(path, false)).collect()
        }
        RenderRequest::ObjectMarkerArtifacts(paths) => {
            paths.iter().map(|path| output_kind(path, true)).collect()
        }
    };
    values
        .into_iter()
        .map(|kind| {
            if ranged && kind == "auto_video_mkv" {
                "ffv1_mkv".into()
            } else {
                kind
            }
        })
        .collect::<Vec<_>>()
        .join("_")
}

fn output_kind(path: &Path, typed: bool) -> String {
    if typed {
        path.extension()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or("json")
            .to_ascii_lowercase()
    } else if is_video_output(path) {
        let extension = path
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or("video")
            .to_ascii_lowercase();
        format!("auto_video_{extension}")
    } else {
        "png_sequence".into()
    }
}

fn fingerprint(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn refresh_benchmark_worker(
    app: &mut App,
    worker_slot: &mut Option<BenchmarkWorker>,
    quit_after_benchmark: &mut bool,
) {
    let Some(worker) = worker_slot.as_ref() else {
        return;
    };
    if let Ok(snapshot) = worker.progress.lock() {
        app.run_progress = snapshot.progress;
        app.benchmark_current_sample = snapshot.role;
    }
    app.run_elapsed = worker.started.elapsed();
    if !worker.handle.as_ref().is_some_and(JoinHandle::is_finished) {
        return;
    }
    let mut worker = worker_slot
        .take()
        .expect("finished benchmark worker exists");
    let result = worker
        .handle
        .take()
        .expect("benchmark handle exists")
        .join();
    app.run_elapsed = worker.started.elapsed();
    app.run_active = false;
    app.benchmark_active = false;
    app.benchmark_current_sample = None;
    match result {
        Ok(Ok((record, persistence_error))) => {
            let stats = record.statistics();
            let partial = record.is_partial();
            let identity_note = match record.workload.identity_confidence {
                Some(crate::benchmark::IdentityConfidence::MetadataOnly) => {
                    " · source identity is metadata-only; same-size/same-mtime content changes may be missed"
                }
                Some(crate::benchmark::IdentityConfidence::ContentDigest) => "",
                None => " · source identity unavailable; direct comparisons are unverified",
            };
            let stop_note = match record.stop_reason {
                Some(BenchmarkStopReason::WorkloadChanged) => {
                    " · stopped because input metadata changed"
                }
                Some(BenchmarkStopReason::SampleFailed) => " · stopped after a failed sample",
                Some(BenchmarkStopReason::Cancelled) => {
                    " · cancelled after preserving completed samples"
                }
                None => "",
            };
            let message = if stats.sample_count == 0 {
                format!(
                    "Benchmark {} · no measured samples completed{stop_note}{identity_note}",
                    if partial { "partial" } else { "complete" }
                )
            } else {
                format!(
                    "Benchmark {} · {} samples · median {:.3} ms · p95 {:.3} ms · spread {:.3} ms{stop_note}{identity_note}",
                    if partial { "partial" } else { "complete" },
                    stats.sample_count,
                    stats.median_ns as f64 / 1_000_000.0,
                    stats.p95_ns as f64 / 1_000_000.0,
                    stats.spread_ns as f64 / 1_000_000.0,
                )
            };
            app.message = if stats.sample_count < 20 {
                format!("{message} · p95 descriptive (fewer than 20 samples)")
            } else {
                message
            };
            if let Some(error) = persistence_error {
                app.message = format!("{} · {error}", app.message);
            }
            app.benchmark_history.push(record.clone());
            app.benchmark_history
                .sort_by(|left, right| left.record_id.cmp(&right.record_id));
            retain_latest(&mut app.benchmark_history, 50);
            app.benchmark_record = Some(record);
        }
        Ok(Err(error)) => app.message = format!("Benchmark could not start · {error}"),
        Err(_) => app.message = "Benchmark worker panicked".into(),
    }
    if *quit_after_benchmark {
        app.quit = true;
        *quit_after_benchmark = false;
    }
}

fn benchmark_sample_label(role: SampleRole) -> String {
    match role {
        SampleRole::FirstRun => "first run".into(),
        SampleRole::Warmup { index } => format!("warmup {}/{}", index + 1, 20),
        SampleRole::Measured { index } => format!("sample {}", index + 1),
    }
}

fn output_for_tui_path(path: PathBuf) -> Result<Output, String> {
    let extension = path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or_default()
        .to_ascii_lowercase();
    let rate = FrameRate::new(25, 1).map_err(|error| error.to_string())?;
    if ["mp4", "mov", "mkv", "webm", "avi", "m4v"].contains(&extension.as_str()) {
        if path.is_dir() {
            return Err("video output path is an existing directory".into());
        }
        Ok(Output::Video {
            path,
            frame_rate: rate,
            codec: VideoCodec::Auto,
        })
    } else {
        Ok(Output::Sequence {
            pattern: path.join("frame-%06d.png"),
            format: SequenceFormat::Png,
            frame_rate: rate,
            start_number: 1,
        })
    }
}

fn normalize_destination_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if normalized.file_name().is_some() {
                    normalized.pop();
                } else if !normalized.has_root() {
                    normalized.push("..");
                }
            }
            component => normalized.push(component.as_os_str()),
        }
    }
    if normalized.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        normalized
    }
}

fn refresh_worker(
    app: &mut App,
    worker_slot: &mut Option<RunWorker>,
    quit_after_render: &mut bool,
) {
    let Some(worker) = worker_slot.as_ref() else {
        return;
    };
    if let Ok(progress) = worker.progress.lock() {
        app.run_progress = *progress;
    }
    app.run_elapsed = worker.started.elapsed();
    if !worker.handle.as_ref().is_some_and(JoinHandle::is_finished) {
        return;
    }
    let mut worker = worker_slot.take().expect("completed worker exists");
    let result = worker.handle.take().expect("worker handle exists").join();
    if let Ok(progress) = worker.progress.lock() {
        app.run_progress = *progress;
    }
    app.run_elapsed = worker.started.elapsed();
    let (status, error_code, detail, measurements) = match result {
        Ok(RunCompletion {
            outcome,
            measurements,
        }) => match outcome {
            Ok(()) => (RunStatus::Succeeded, None, None, measurements),
            Err(IoError::Cancelled) => (RunStatus::Cancelled, None, None, measurements),
            Err(error) => (
                RunStatus::Failed,
                Some(RunErrorCode::from_error(&error)),
                Some(error.to_string()),
                measurements,
            ),
        },
        Err(_) => (
            RunStatus::WorkerPanicked,
            None,
            None,
            RunMeasurements::default(),
        ),
    };
    app.run_report = Some(
        RunReport::new(
            status,
            app.run_progress.completed_frames,
            app.run_progress.total_frames,
            app.run_elapsed,
            worker.graph.clone(),
            error_code,
        )
        .with_measurements(measurements),
    );
    app.run_active = false;
    let total = app
        .run_progress
        .total_frames
        .map(|total| format!(" / {total}"))
        .unwrap_or_default();
    app.message = format!(
        "Render {} · {}{} frames · {:.1}s{}",
        status.label(),
        app.run_progress.completed_frames,
        total,
        app.run_elapsed.as_secs_f64(),
        detail
            .map(|detail| format!(" · {detail}"))
            .unwrap_or_default()
    );
    if *quit_after_render {
        app.quit = true;
    }
}

struct ReportWorker {
    handle: Option<JoinHandle<std::result::Result<(), String>>>,
    success_message: String,
}

impl Drop for ReportWorker {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn start_report_save(
    app: &mut App,
    path: PathBuf,
    worker_slot: &mut Option<ReportWorker>,
) -> Result<(), String> {
    let report = app
        .run_report
        .clone()
        .ok_or_else(|| "no completed run report is available".to_owned())?;
    let handle =
        thread::spawn(move || write_atomic(&path, &report).map_err(|error| error.to_string()));
    *worker_slot = Some(ReportWorker {
        handle: Some(handle),
        success_message: "Run report saved".into(),
    });
    app.message = "Saving run report".into();
    Ok(())
}

fn start_benchmark_export(
    request: BenchmarkExportRequest,
    worker_slot: &mut Option<ReportWorker>,
) -> Result<(), String> {
    if worker_slot.is_some() {
        return Err("another report or export is already running".into());
    }
    let handle = thread::spawn(move || {
        let result = match request.format {
            BenchmarkExportFormat::Json => write_json(&request.destination, &request.record),
            BenchmarkExportFormat::Csv => write_csv(&request.destination, &request.record),
        };
        result.map_err(|_| "could not write benchmark export; destination may exist".to_owned())
    });
    *worker_slot = Some(ReportWorker {
        handle: Some(handle),
        success_message: "Benchmark export saved".into(),
    });
    Ok(())
}

fn refresh_report_worker(
    app: &mut App,
    worker_slot: &mut Option<ReportWorker>,
    quit_after_report: &mut bool,
) {
    let Some(worker) = worker_slot.as_ref() else {
        return;
    };
    if !worker.handle.as_ref().is_some_and(JoinHandle::is_finished) {
        return;
    }
    let mut worker = worker_slot.take().expect("finished report worker exists");
    match worker
        .handle
        .take()
        .expect("report worker handle exists")
        .join()
    {
        Ok(Ok(())) => app.message = worker.success_message.clone(),
        Ok(Err(error)) => app.message = format!("Report not saved · {error}"),
        Err(_) => app.message = "Report worker panicked".into(),
    }
    if *quit_after_report {
        app.quit = true;
        *quit_after_report = false;
    }
}

#[cfg(test)]
fn draw(frame: &mut ratatui::Frame<'_>, app: &mut App) {
    draw_content(frame, app, None);
}

fn draw_with_preview(
    frame: &mut ratatui::Frame<'_>,
    app: &mut App,
    preview_renderer: &mut PreviewRenderer,
    worker_slot: &mut Option<PreviewWorker>,
) {
    if !app.preview_visible {
        preview_renderer.clear();
        app.preview = None;
        app.preview_request_elapsed = None;
    } else if matches!(app.modal, Modal::None)
        && preview_renderer.prepare_for_draw(preview_areas(frame.area()).1)
    {
        let (preview, request_elapsed) = worker_slot
            .take()
            .and_then(|worker| worker.staged)
            .expect("presented preview metadata exists");
        let label = if app.playback.is_some() {
            "Playing"
        } else {
            "Preview ready"
        };
        app.message = format!(
            "{label} · [{}] · frame {} · {:.3}s",
            preview.output_label,
            preview.frame_index,
            preview.elapsed.as_secs_f64()
        );
        app.preview_request_elapsed = Some(request_elapsed);
        app.preview = Some(preview);
    }
    draw_content(frame, app, Some(preview_renderer));
}

fn main_rows(area: Rect) -> (Rect, Rect, Rect) {
    let constraints = if area.height < 16 {
        [
            Constraint::Length(4),
            Constraint::Min(0),
            Constraint::Length(2),
        ]
    } else {
        [
            Constraint::Length(4),
            Constraint::Min(8),
            Constraint::Length(4),
        ]
    };
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(area);
    (rows[0], rows[1], rows[2])
}

fn main_columns(area: Rect) -> (Rect, Rect, Rect) {
    let columns = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Length(22),
            Constraint::Min(28),
            Constraint::Length(28),
        ])
        .split(area);
    (columns[0], columns[1], columns[2])
}

fn preview_areas(outer: Rect) -> (Rect, Rect) {
    let (_, middle, _) = main_rows(outer);
    let (_, viewer, _) = main_columns(middle);
    (viewer, preview_image_area(viewer))
}

fn preview_image_area(viewer: Rect) -> Rect {
    preview_content_areas(viewer).1
}

fn preview_content_areas(viewer: Rect) -> (Rect, Rect) {
    let compact = viewer.height < 12;
    let content = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(if compact { 3 } else { 8 }),
            Constraint::Min(2),
        ])
        .split(viewer);
    (content[0], inset(content[1], 1))
}

fn fit_preview_rect(source_width: u32, source_height: u32, area: Rect) -> Option<Rect> {
    const HALF_BLOCK_ROWS: u64 = 2;
    if source_width == 0 || source_height == 0 || area.width == 0 || area.height == 0 {
        return None;
    }

    let source_width = u64::from(source_width);
    let source_height = u64::from(source_height);
    let area_width = u64::from(area.width);
    let area_height = u64::from(area.height);
    let source_is_wider =
        source_width * area_height * HALF_BLOCK_ROWS >= source_height * area_width;
    let (width, height) = if source_is_wider {
        let width = area_width;
        let pixel_height = (width * source_height).div_ceil(source_width);
        let height = pixel_height.div_ceil(HALF_BLOCK_ROWS).min(area_height);
        (width, height)
    } else {
        let height = area_height;
        let width = (height * HALF_BLOCK_ROWS * source_width / source_height).min(area_width);
        (width, height)
    };
    let width = u16::try_from(width.max(1)).ok()?;
    let height = u16::try_from(height.max(1)).ok()?;
    let x = area.x.checked_add((area.width - width) / 2)?;
    let y = area.y.checked_add((area.height - height) / 2)?;
    Some(Rect::new(x, y, width, height))
}

fn map_preview_drag_to_roi(
    start: (u16, u16),
    end: (u16, u16),
    fitted_image: Rect,
    source_width: u32,
    source_height: u32,
    source_region: Option<Roi>,
) -> Option<Roi> {
    if fitted_image.width == 0
        || fitted_image.height == 0
        || source_width == 0
        || source_height == 0
    {
        return None;
    }
    let image_left = i64::from(fitted_image.x);
    let image_top = i64::from(fitted_image.y);
    let image_right = image_left + i64::from(fitted_image.width);
    let image_bottom = image_top + i64::from(fitted_image.height);
    let selection_left = i64::from(start.0.min(end.0)).max(image_left);
    let selection_top = i64::from(start.1.min(end.1)).max(image_top);
    let selection_right = (i64::from(start.0.max(end.0)) + 1).min(image_right);
    let selection_bottom = (i64::from(start.1.max(end.1)) + 1).min(image_bottom);
    if selection_right <= selection_left || selection_bottom <= selection_top {
        return None;
    }

    let x0 = u64::try_from(selection_left - image_left).ok()?;
    let y0 = u64::try_from(selection_top - image_top).ok()?;
    let x1 = u64::try_from(selection_right - image_left).ok()?;
    let y1 = u64::try_from(selection_bottom - image_top).ok()?;
    let source_width = u64::from(source_width);
    let source_height = u64::from(source_height);
    let fitted_width = u64::from(fitted_image.width);
    let fitted_height = u64::from(fitted_image.height);
    let local_x = x0 * source_width / fitted_width;
    let local_y = y0 * source_height / fitted_height;
    let local_right = (x1 * source_width).div_ceil(fitted_width);
    let local_bottom = (y1 * source_height).div_ceil(fitted_height);
    let base = source_region.unwrap_or(Roi {
        x: 0,
        y: 0,
        width: u32::try_from(source_width).ok()?,
        height: u32::try_from(source_height).ok()?,
    });
    let x = base.x.checked_add(u32::try_from(local_x).ok()?)?;
    let y = base.y.checked_add(u32::try_from(local_y).ok()?)?;
    let right = base.x.checked_add(u32::try_from(local_right).ok()?)?;
    let bottom = base.y.checked_add(u32::try_from(local_bottom).ok()?)?;
    Roi::new(x, y, right.checked_sub(x)?, bottom.checked_sub(y)?).ok()
}

fn point_in_rect(area: Rect, x: u16, y: u16) -> bool {
    u32::from(x) >= u32::from(area.x)
        && u32::from(y) >= u32::from(area.y)
        && u32::from(x) < u32::from(area.x) + u32::from(area.width)
        && u32::from(y) < u32::from(area.y) + u32::from(area.height)
}

fn draw_content(
    frame: &mut ratatui::Frame<'_>,
    app: &mut App,
    preview_renderer: Option<&mut PreviewRenderer>,
) {
    let outer = frame.area();
    let (header_area, middle_area, footer_area) = main_rows(outer);
    let (sources_area, center_area, inspector_area) = main_columns(middle_area);
    let progress_status = format_render_progress(
        app.run_progress,
        app.run_elapsed,
        app.run_active,
        header_area.width.saturating_sub(2),
    );
    let progress_status = if app.benchmark_active {
        format!(
            "Benchmark {} · {progress_status}",
            app.benchmark_current_sample
                .map(benchmark_sample_label)
                .unwrap_or_else(|| "preparing".into())
        )
    } else {
        progress_status
    };
    frame.render_widget(
        Paragraph::new(format!("mforge · Node Graph\n{progress_status}"))
            .block(Block::default().borders(Borders::ALL).title("MotionForge")),
        header_area,
    );
    if let Modal::ViewerFrame { value, invalid } = &app.modal {
        let hint = if *invalid {
            "Invalid ordinal · enter a whole number from 0"
        } else {
            "Enter jump · Esc cancel"
        };
        frame.render_widget(
            Paragraph::new(format!("Frame ordinal: {value}_\n{hint}"))
                .block(Block::default().borders(Borders::ALL).title("Go to frame")),
            middle_area,
        );
        return;
    }
    if let Modal::FilterSettings { value, target } = &app.modal {
        let title = target.as_ref().map_or_else(
            || "Add filter".to_owned(),
            |(_, filter)| format!("{filter} settings"),
        );
        frame.render_widget(
            Paragraph::new(format!(
                "{value}_\nCtrl+A replace · Enter apply · Esc cancel\n{}",
                app.message
            ))
            .block(Block::default().borders(Borders::ALL).title(title)),
            middle_area,
        );
        return;
    }
    draw_sources(frame, app, sources_area);
    if app.modal == Modal::BenchmarkHistory {
        draw_benchmark_history(frame, app, center_area);
    } else if app.preview_visible {
        draw_preview(frame, app, preview_renderer, center_area);
    } else if app.keyframes_visible {
        draw_keyframes(frame, app, center_area);
    } else {
        draw_canvas(frame, app, center_area);
    }
    draw_inspector(frame, app, inspector_area);
    let footer = if app.preview_visible {
        format!(
            "{}\nViewer: [/] prev/next · G jump · Space play/pause · f quality · r ROI · Esc back",
            app.message
        )
    } else if app.lens_flare_inspector.is_some() {
        format!(
            "{}\nLens Flare: Tab list · Up/Down select · Enter edit · Left/Right adjust · a add · d delete · t kind · Shift+Up/Down reorder · Esc commit · Ctrl-Z/Y undo/redo",
            app.message
        )
    } else if !matches!(app.modal, Modal::None) {
        match &app.modal {
            Modal::AddInput(value) => {
                format!("Add source LABEL=PATH: {value}_  · Enter accept · Esc cancel")
            }
            Modal::RenameNode(value) => {
                format!(
                    "Rename selected output: {value}_  · Ctrl+A replace · Enter accept · Esc cancel"
                )
            }
            Modal::SaveAs(value) => format!("Save graph path: {value}_  · Enter save · Esc cancel"),
            Modal::RunOutput(value) => format!(
                "Output path (video file or new sequence directory): {value}_  · Enter run · Esc cancel"
            ),
            Modal::RunArtifactDestinations {
                outputs,
                index,
                value,
                ..
            } => {
                let (label, kind) = &outputs[*index];
                let extension = still_artifact_extension(*kind);
                format!(
                    "Destination {}/{} for {label} (.{extension}): {value}_ · Enter next/submit · Esc cancel",
                    index + 1,
                    outputs.len()
                )
            }
            Modal::RunImageDestinations {
                labels,
                index,
                value,
                ..
            } => format!(
                "Image output {}/{} for {}: {value}_ · Enter next/submit · Esc cancel",
                index + 1,
                labels.len(),
                labels[*index]
            ),
            Modal::SaveReport(value) => {
                format!("Report path (new JSON file): {value}_  · Enter save · Esc cancel")
            }
            Modal::BenchmarkSettings(value) => format!(
                "Benchmark warmups,samples[,start..end]: {value}_ · Enter continue · Esc cancel"
            ),
            Modal::BenchmarkHistory => format!(
                "Benchmark history · Up/Down select · a/b mark compare pair · Enter compare · e JSON · c CSV · Esc close · {}",
                app.message
            ),
            Modal::BenchmarkExport { format, value, .. } => format!(
                "Export benchmark {} path (new file): {value}_ · Enter export · Esc back",
                match format {
                    BenchmarkExportFormat::Json => "JSON",
                    BenchmarkExportFormat::Csv => "CSV",
                }
            ),
            Modal::KeyframeEntry(value) => format!(
                "Exposure key TIME=VALUE[:MODE] (e.g. 0.5s=1.25:linear): {value}_ · Enter commit · Esc cancel"
            ),
            Modal::None | Modal::ViewerFrame { .. } | Modal::FilterSettings { .. } => {
                unreachable!()
            }
        }
    } else {
        format!(
            "{}\nF5 render · F7 benchmark · F6 cancel · R report · p preview · Viewer [/] prev/next frame · Esc back · Tab select · arrows move · Alt+arrows pan · o output · s source · 1-9 input · t next input · c/r connect · x disconnect · l rename · O Lens Flare · m map image/labels · C map contours · D Object Marker · V toggle contours · Object Marker [/] threshold · d delete · Ctrl-Z/Y undo/redo · +/- zoom or add input · ,/. sigma · B blend · F matte fit · I/J/K/L matte offset · w save · S save as · i settings/input · N add filter · n/e/h/b/P/M add · k keyframes · v validate · q quit",
            app.message
        )
    };
    frame.render_widget(
        Paragraph::new(footer)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title("Status / Controls"),
            )
            .wrap(Wrap { trim: true }),
        footer_area,
    );
    if app.auto_layout {
        apply_auto_layout(&mut app.editor);
        app.auto_layout = false;
    }
}

fn draw_preview(
    frame: &mut ratatui::Frame<'_>,
    app: &App,
    renderer: Option<&mut PreviewRenderer>,
    area: Rect,
) {
    let compact = area.height < 12;
    let (header_area, image_area) = preview_content_areas(area);
    if let Some(preview) = &app.preview {
        let viewer_resize_encode = renderer
            .as_deref()
            .and_then(PreviewRenderer::resize_encode_elapsed);
        let timing_summary = if compact {
            format_preview_timing_summary_compact(
                &preview.timings,
                preview.elapsed,
                app.preview_request_elapsed,
            )
        } else {
            format_preview_timing_summary(
                &preview.timings,
                preview.elapsed,
                app.preview_request_elapsed,
                viewer_resize_encode,
            )
        };
        let mut region_summary = preview.region.map_or_else(
            || "full frame".to_owned(),
            |region| {
                format!(
                    "ROI ({},{}) {}×{}",
                    region.x, region.y, region.width, region.height
                )
            },
        );
        if let Some((width, height)) = preview.timings.region_processing_extent {
            region_summary.push_str(&format!(" · graph {width}×{height}"));
        }
        frame.render_widget(
            Paragraph::new(format!(
                "[{}] · {}×{} · {} · frame {} @ {:.3}s · {} quality\n{}",
                preview.output_label,
                preview.width,
                preview.height,
                region_summary,
                preview.frame_index,
                preview.timestamp_seconds,
                preview.quality.label(),
                timing_summary
            ))
            .block(Block::default().borders(Borders::ALL).title("Viewer")),
            header_area,
        );
        if let Some(renderer) = renderer {
            renderer.draw_committed(frame, image_area);
        } else {
            frame.render_widget(
                Paragraph::new("Terminal image renderer unavailable"),
                image_area,
            );
        }
        draw_preview_marquee(frame, app, image_area);
    } else {
        frame.render_widget(
            Paragraph::new("Rendering selected graph output…")
                .block(Block::default().borders(Borders::ALL).title("Viewer")),
            area,
        );
    }
}

fn draw_preview_marquee(frame: &mut ratatui::Frame<'_>, app: &App, area: Rect) {
    let Some(DragState::PreviewRegion { start, current }) = &app.drag else {
        return;
    };
    let left = start.0.min(current.0).max(area.x);
    let top = start.1.min(current.1).max(area.y);
    let right = start
        .0
        .max(current.0)
        .min(area.x.saturating_add(area.width).saturating_sub(1));
    let bottom = start
        .1
        .max(current.1)
        .min(area.y.saturating_add(area.height).saturating_sub(1));
    if right < left || bottom < top {
        return;
    }
    let style = Style::default()
        .fg(Color::Yellow)
        .add_modifier(Modifier::BOLD);
    for x in left..=right {
        set_preview_marquee_cell(frame, x, top, "─", style);
        set_preview_marquee_cell(frame, x, bottom, "─", style);
    }
    for y in top..=bottom {
        set_preview_marquee_cell(frame, left, y, "│", style);
        set_preview_marquee_cell(frame, right, y, "│", style);
    }
    set_preview_marquee_cell(frame, left, top, "┌", style);
    set_preview_marquee_cell(frame, right, top, "┐", style);
    set_preview_marquee_cell(frame, left, bottom, "└", style);
    set_preview_marquee_cell(frame, right, bottom, "┘", style);
}

fn set_preview_marquee_cell(
    frame: &mut ratatui::Frame<'_>,
    x: u16,
    y: u16,
    symbol: &str,
    style: Style,
) {
    if let Some(cell) = frame.buffer_mut().cell_mut((x, y)) {
        cell.set_symbol(symbol).set_style(style);
    }
}

fn format_preview_timing_summary(
    timings: &PreviewTimings,
    render_worker_path: Duration,
    request_to_readback: Option<Duration>,
    viewer_resize_encode: Option<Duration>,
) -> String {
    let format_ms = |duration: Duration| format!("{:.0}ms", duration.as_secs_f64() * 1000.0);
    let viewer = viewer_resize_encode
        .map(|duration| format!("viewer resize/encode worker {}", format_ms(duration)))
        .unwrap_or_else(|| "viewer resize/encode unavailable".into());
    let request = request_to_readback
        .map(|duration| {
            let boundary = if timings.result_cache_hit == Some(true) {
                "request→preview-ready"
            } else {
                "request→readback"
            };
            format!("{boundary} {}", format_ms(duration))
        })
        .unwrap_or_else(|| {
            if timings.result_cache_hit == Some(true) {
                "request→preview-ready unavailable".into()
            } else {
                "request→readback unavailable".into()
            }
        });
    let source_cache = timings.source_cache_hit.map(|hit| {
        format!(
            "still PNG cache {} · metadata {} · read {} · compare {} · stage {} · decode {}",
            if hit { "hit" } else { "miss" },
            stage_duration(timings.source_metadata_check),
            stage_duration(timings.source_snapshot_read),
            stage_duration(timings.source_cache_compare),
            stage_duration(timings.source_snapshot_stage),
            stage_duration(timings.source_decode),
        )
    });
    let source_cache = source_cache.map(|source| {
        let retained = timings
            .source_cache_retained_bytes
            .map(|bytes| format!(" · retained {} KiB", bytes.div_ceil(1024)))
            .unwrap_or_default();
        format!("{source}{retained}")
    });
    if timings.result_cache_hit == Some(true) {
        let lookup = timings
            .result_cache_lookup
            .map(format_ms)
            .unwrap_or_else(|| "unavailable".into());
        let retained = timings
            .result_cache_retained_bytes
            .map(|bytes| format!("{} KiB", bytes.div_ceil(1024)))
            .unwrap_or_else(|| "unavailable".into());
        return format!(
            "still result cache hit · lookup {lookup} · retained {retained}\n{}\n{viewer}",
            request
        );
    }
    if let Some(combined) = timings.combined_still_render {
        return format!(
            "still path combined {}\ninput {} · graph {} · session {}\nsubmit/readback {} · output finalization {}\n{}\nrender worker path {} · {request}\n{viewer}",
            format_ms(combined),
            stage_duration(timings.input_setup),
            stage_duration(timings.graph_build),
            stage_duration(timings.session_setup),
            stage_duration(timings.submit_readback),
            stage_duration(timings.output_finalization),
            source_cache.unwrap_or_else(|| "still PNG cache unavailable".into()),
            format_ms(render_worker_path)
        );
    }
    let stage = |name: &str, duration: Option<Duration>| {
        duration
            .map(|duration| format!("{name} {}", format_ms(duration)))
            .unwrap_or_else(|| format!("{name} unavailable"))
    };
    let input_sync = timings
        .input_sync
        .map(|duration| format!(" · sync {}", format_ms(duration)))
        .unwrap_or_default();
    format!(
        "{}{} · {} · {}\n{} · output {}\n{}\nrender worker path {} · {request}\n{viewer}",
        stage("input", timings.input_setup),
        input_sync,
        stage("graph", timings.graph_build),
        stage("session", timings.session_setup),
        stage("submit/readback", timings.submit_readback),
        stage("output finalization", timings.output_finalization),
        source_cache.unwrap_or_else(|| "still PNG cache unavailable".into()),
        format_ms(render_worker_path)
    )
}

fn stage_duration(duration: Option<Duration>) -> String {
    duration
        .map(|duration| format!("{:.0}ms", duration.as_secs_f64() * 1000.0))
        .unwrap_or_else(|| "unavailable".into())
}

fn format_preview_timing_summary_compact(
    timings: &PreviewTimings,
    render_worker_path: Duration,
    request_to_readback: Option<Duration>,
) -> String {
    let format_ms = |duration: Duration| format!("{:.0}ms", duration.as_secs_f64() * 1000.0);
    if timings.result_cache_hit == Some(true) {
        let lookup = timings
            .result_cache_lookup
            .map(format_ms)
            .unwrap_or_else(|| "n/a".into());
        return format!("cache hit · lookup {lookup}");
    }
    let request = request_to_readback
        .map(format_ms)
        .unwrap_or_else(|| "n/a".into());
    if let Some(combined) = timings.combined_still_render {
        format!("still {} · request {}", format_ms(combined), request)
    } else {
        let readback = timings
            .submit_readback
            .map(format_ms)
            .unwrap_or_else(|| "n/a".into());
        format!(
            "readback {} · request {} · render {}",
            readback,
            request,
            format_ms(render_worker_path)
        )
    }
}

fn phase_label(phase: RenderPhase) -> &'static str {
    match phase {
        RenderPhase::Preparing => "Preparing",
        RenderPhase::Rendering => "Rendering",
        RenderPhase::Draining => "Draining",
        RenderPhase::Publishing => "Publishing",
        RenderPhase::Complete => "Complete",
    }
}

fn format_render_progress(
    progress: RenderProgress,
    elapsed: Duration,
    active: bool,
    available_width: u16,
) -> String {
    let phase = phase_label(progress.phase);
    let elapsed_label = format!("{:.1}s", elapsed.as_secs_f64());
    let elapsed_seconds = elapsed.as_secs_f64();
    let compact = available_width < 48;
    if let Some(total) = progress.total_frames.filter(|total| *total > 0) {
        let percent = if progress.phase == RenderPhase::Complete {
            100
        } else {
            (u128::from(progress.completed_frames.min(total)) * 100 / u128::from(total)) as u8
        };
        let bar_width = if compact || available_width < 80 {
            3
        } else {
            10
        };
        let filled = usize::from(percent) * bar_width / 100;
        let bar = format!("{}{}", "#".repeat(filled), "-".repeat(bar_width - filled));
        let compact_status = format!(
            "{} {}/{} [{bar}] {percent}% {elapsed_label}",
            phase.chars().next().unwrap_or('R'),
            progress.completed_frames,
            total
        );
        let throughput = if progress.completed_frames > 0 && elapsed_seconds > 0.0 {
            let rate = progress.completed_frames as f64 / elapsed_seconds;
            format!(" · {rate:.1} frames/s")
        } else {
            String::new()
        };
        let eta = if active
            && progress.phase != RenderPhase::Complete
            && progress.completed_frames < total
            && elapsed_seconds > 0.0
            && progress.completed_frames > 0
        {
            let rate = progress.completed_frames as f64 / elapsed_seconds;
            let remaining = (total - progress.completed_frames) as f64 / rate;
            format!(" · ETA ~{remaining:.1}s")
        } else {
            String::new()
        };
        let full_status = format!(
            "{phase} · {} completed / {total} · [{bar}] {percent}% · {elapsed_label}{throughput}{eta}",
            progress.completed_frames
        );
        let core_status = format!(
            "{phase} · {} completed / {total} · [{bar}] {percent}% · {elapsed_label}",
            progress.completed_frames
        );
        if !compact && full_status.chars().count() <= usize::from(available_width) {
            return full_status;
        }
        if !compact && core_status.chars().count() <= usize::from(available_width) {
            return core_status;
        }
        return compact_status;
    }

    if active {
        let spinner = ["|", "/", "-", "\\"][(elapsed.as_millis() / 125) as usize % 4];
        if compact {
            format!(
                "{} {} Working {spinner} {elapsed_label}",
                phase.chars().next().unwrap_or('R'),
                progress.completed_frames
            )
        } else {
            let full_status = format!(
                "{phase} · {} completed · Working {spinner} · {elapsed_label}",
                progress.completed_frames
            );
            if full_status.chars().count() <= usize::from(available_width) {
                full_status
            } else {
                format!(
                    "{} {} Working {spinner} {elapsed_label}",
                    phase.chars().next().unwrap_or('R'),
                    progress.completed_frames
                )
            }
        }
    } else {
        let full_status = format!(
            "{phase} · {} completed · {elapsed_label}",
            progress.completed_frames
        );
        if full_status.chars().count() <= usize::from(available_width) {
            full_status
        } else {
            format!(
                "{} {} · {elapsed_label}",
                phase.chars().next().unwrap_or('R'),
                progress.completed_frames
            )
        }
    }
}

fn draw_benchmark_history(frame: &mut ratatui::Frame<'_>, app: &App, area: Rect) {
    let mut lines = vec![
        Line::from(Span::styled(
            "Benchmark history · oldest to newest",
            Style::default().add_modifier(Modifier::BOLD),
        )),
        Line::from("Select two records with a and b, then press Enter to compare."),
    ];
    let visible_rows = usize::from(area.height.saturating_sub(8).max(1));
    let first_visible = app
        .benchmark_history_selected
        .saturating_sub(visible_rows.saturating_sub(1));
    for (index, record) in app
        .benchmark_history
        .iter()
        .enumerate()
        .skip(first_visible)
        .take(visible_rows)
    {
        let stats = record.statistics();
        let status = if record.is_partial() {
            "partial"
        } else {
            "complete"
        };
        let median = if stats.sample_count == 0 {
            "n/a".into()
        } else {
            format!("{:.3} ms", stats.median_ns as f64 / 1_000_000.0)
        };
        let p95 = if stats.sample_count == 0 {
            "n/a".into()
        } else {
            format!("{:.3} ms", stats.p95_ns as f64 / 1_000_000.0)
        };
        let markers = format!(
            "{}{}{}",
            if index == app.benchmark_history_selected {
                ">"
            } else {
                " "
            },
            if app.benchmark_compare_selection[0] == Some(index) {
                " A"
            } else {
                ""
            },
            if app.benchmark_compare_selection[1] == Some(index) {
                " B"
            } else {
                ""
            },
        );
        let line = format!(
            "{markers} #{:02} {} · {} · n={} · median {} · p95 {}",
            index + 1,
            &record.record_id[..record.record_id.len().min(8)],
            status,
            stats.sample_count,
            median,
            p95,
        );
        let style = if index == app.benchmark_history_selected {
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
        lines.push(Line::from(Span::styled(line, style)));
    }
    if let Some(index) = app.benchmark_history.get(app.benchmark_history_selected) {
        lines.push(Line::from("─".repeat(24)));
        lines.push(Line::from(format!(
            "Boundary: full worker with output · Build: {} · Backend/device: unavailable",
            index.workload.build_mode.as_deref().unwrap_or("unknown")
        )));
        lines.push(Line::from(format!(
            "Input identity: {} · content equality is not proven",
            if index.workload.identity_confidence
                == Some(crate::benchmark::IdentityConfidence::MetadataOnly)
            {
                "metadata-only"
            } else {
                "unknown"
            }
        )));
    }
    if let Some(comparison) = &app.benchmark_comparison {
        let status = match comparison.status {
            crate::benchmark::CompatibilityStatus::Compatible => "compatible",
            crate::benchmark::CompatibilityStatus::Incompatible => "incompatible",
            crate::benchmark::CompatibilityStatus::Unknown => "unknown",
        };
        lines.push(Line::from(format!("Comparison: {status}")));
        for reason in comparison.reasons.iter().take(4) {
            lines.push(Line::from(format!(
                "  {} · {}",
                reason.field, reason.message
            )));
        }
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title("Benchmark History"),
            )
            .wrap(Wrap { trim: false }),
        area,
    );
}

fn draw_sources(frame: &mut ratatui::Frame<'_>, app: &App, area: Rect) {
    let mut lines = vec![Line::from(Span::styled(
        "Sources",
        Style::default().add_modifier(Modifier::BOLD),
    ))];
    for source in app.editor.sources() {
        let selected = app.selected_source.as_deref() == Some(source.label.as_str());
        lines.push(Line::from(Span::styled(
            format!("{} {}", if selected { "›" } else { " " }, source.label),
            if selected {
                Style::default().fg(Color::Yellow)
            } else {
                Style::default()
            },
        )));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "Filters",
        Style::default().add_modifier(Modifier::BOLD),
    )));
    lines.extend([
        Line::from("n · Blur"),
        Line::from("g · Exposure"),
        Line::from("H · Glow"),
        Line::from("U · Bloom"),
        Line::from("e · Sobel"),
        Line::from("h · Shuffle"),
        Line::from("P · Panorama"),
        Line::from("M · Multifocus"),
        Line::from("i · Add input"),
    ]);
    frame.render_widget(
        Paragraph::new(lines).block(Block::default().borders(Borders::ALL)),
        area,
    );
}

fn draw_keyframes(frame: &mut ratatui::Frame<'_>, app: &App, area: Rect) {
    let node_name = app
        .selected_node
        .as_ref()
        .map(|id| id.as_str())
        .unwrap_or("none");
    let mut lines = vec![Line::from(format!(
        "{} · {node_name}",
        app.keyframe_label()
    ))];
    if let Some(track) = app.selected_keyframes() {
        let domain = match track.time_domain() {
            TimeDomain::PresentationTimeNs => "presentation time",
            TimeDomain::FrameIndex => "frame index",
        };
        lines.push(Line::from(format!(
            "Interpolation: {} · {domain}",
            interpolation_name(track.interpolation())
        )));
        for (index, key) in track.keys().iter().enumerate() {
            let marker = if index == app.keyframe_selection {
                ">"
            } else {
                " "
            };
            lines.push(Line::from(format!(
                "{marker} {}  {} {}",
                format_track_time(key.time),
                key.value,
                if app.keyframe_param_id == EXPOSURE_STOPS_PARAM_ID {
                    "stops"
                } else {
                    "normalized"
                }
            )));
        }
    } else {
        lines.push(Line::from("No keys · press a to add"));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title("Exposure Keyframes"),
            )
            .wrap(Wrap { trim: true }),
        area,
    );
}

fn format_track_time(time: TrackTime) -> String {
    match time {
        TrackTime::FrameIndex(index) => format!("{index}frame"),
        TrackTime::PresentationTimeNs(nanoseconds) => {
            let seconds = nanoseconds as f64 / 1_000_000_000.0;
            let mut text = format!("{seconds:.9}");
            while text.ends_with('0') {
                text.pop();
            }
            if text.ends_with('.') {
                text.push('0');
            }
            format!("{text}s")
        }
    }
}

fn interpolation_name(interpolation: Interpolation) -> &'static str {
    match interpolation {
        Interpolation::Linear => "linear",
        Interpolation::Hold => "hold",
        Interpolation::Smooth => "smooth",
    }
}

fn animation_path_for_graph(path: &Path) -> PathBuf {
    let mut sidecar = path.as_os_str().to_os_string();
    sidecar.push(".anim.json");
    PathBuf::from(sidecar)
}

fn write_atomic_replace(path: &Path, contents: &[u8]) -> io::Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let file_name = path.file_name().unwrap_or_default().to_string_lossy();
    let temp_path = parent.join(format!(
        ".{file_name}.{}.{}.tmp",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)?;
        file.write_all(contents)?;
        file.sync_all()?;
        std::fs::rename(&temp_path, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temp_path);
    }
    result
}

fn draw_canvas(frame: &mut ratatui::Frame<'_>, app: &App, area: Rect) {
    frame.render_widget(
        Block::default()
            .borders(Borders::ALL)
            .title("Node Canvas · drag nodes and cables"),
        area,
    );
    let inner = inset(area, 1);
    let nodes = app.editor.canvas_nodes();
    let (view_x, view_y, zoom) = app.viewport.values();
    let scale = zoom.clamp(0.25, 4.0);
    let transform = |position: CanvasPosition| -> (i32, i32) {
        (
            ((position.x - view_x) * scale) as i32 + inner.x as i32,
            ((position.y - view_y) * scale) as i32 + inner.y as i32,
        )
    };
    let buffer = frame.buffer_mut();
    for node in &nodes {
        let (x, y) = transform(node.position);
        for (input_index, input) in node.inputs.iter().enumerate() {
            let Some(source) = &input.source else {
                continue;
            };
            let source_pos = match source {
                EditorSource::ExternalInput(_) => None,
                EditorSource::NodeOutput(source_id) => nodes
                    .iter()
                    .find(|source| &source.id == source_id)
                    .map(|source| source.position),
                EditorSource::DataOutput(_) => None,
            };
            let cable_selected = app.selected_cable.as_ref()
                == Some(&ImageInput::indexed(node.id.clone(), input_index));
            if let Some(source_pos) = source_pos {
                let (sx, sy) = transform(source_pos);
                let start_x = sx + i32::from(NODE_WIDTH) - 1;
                let end_x = x - 1;
                let input_y = y + 2 + input_index as i32;
                draw_cable(
                    buffer,
                    inner,
                    start_x,
                    sy + 2,
                    end_x,
                    input_y,
                    cable_selected,
                );
            } else if matches!(source, EditorSource::ExternalInput(_)) {
                let input_y = y + 2 + input_index as i32;
                draw_horizontal(
                    buffer,
                    inner,
                    inner.x as i32,
                    input_y,
                    x - 1,
                    cable_selected,
                );
            }
        }
    }
    for node in &nodes {
        let (x, y) = transform(node.position);
        let selected = app.selected_node.as_ref() == Some(&node.id);
        let style = if selected {
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::White)
        };
        put(
            buffer,
            inner,
            x,
            y,
            &format!("┌{}┐", "─".repeat(NODE_WIDTH.saturating_sub(2) as usize)),
            style,
        );
        let title = format!("{} {}", node.operation_name, node.output_label);
        put(
            buffer,
            inner,
            x,
            y + 1,
            &format!(
                "│{title:<width$}│",
                width = NODE_WIDTH.saturating_sub(2) as usize
            ),
            style,
        );
        for (index, input) in node.inputs.iter().enumerate() {
            let role = input.role.label();
            let source = input
                .source
                .as_ref()
                .map(source_name)
                .unwrap_or_else(|| "<unconnected>".into());
            let text = truncate(
                &format!("○ {role}: {source}"),
                NODE_WIDTH.saturating_sub(4) as usize,
            );
            put(
                buffer,
                inner,
                x,
                y + 2 + index as i32,
                &format!(
                    "│{text:<width$}│",
                    width = NODE_WIDTH.saturating_sub(2) as usize
                ),
                style,
            );
        }
        if node
            .outputs
            .iter()
            .any(|output| output.kind == EditorOutputKind::Image)
        {
            put(
                buffer,
                inner,
                x + i32::from(NODE_WIDTH) - 1,
                y + 2,
                "●",
                style.fg(Color::Cyan),
            );
        }
        for (index, output) in node
            .outputs
            .iter()
            .filter(|output| output.kind != EditorOutputKind::Image)
            .enumerate()
        {
            let state = if output.mapped { "mapped" } else { "unmapped" };
            let label = match output.kind {
                EditorOutputKind::Labels => "labels",
                EditorOutputKind::Contours => "contours",
                EditorOutputKind::Image => unreachable!(),
            };
            let text = truncate(
                &format!("◇ {label}: {state}"),
                NODE_WIDTH.saturating_sub(4) as usize,
            );
            put(
                buffer,
                inner,
                x + 1,
                y + 2 + node.inputs.len() as i32 + index as i32,
                &format!(
                    "│{text:<width$}│",
                    width = NODE_WIDTH.saturating_sub(2) as usize
                ),
                style.fg(Color::Magenta),
            );
        }
        let output_rows = node
            .outputs
            .iter()
            .filter(|output| output.kind != EditorOutputKind::Image)
            .count();
        put(
            buffer,
            inner,
            x,
            y + 2 + (node.inputs.len() + output_rows) as i32,
            &format!("└{}┘", "─".repeat(NODE_WIDTH.saturating_sub(2) as usize)),
            style,
        );
    }
}

fn draw_inspector(frame: &mut ratatui::Frame<'_>, app: &App, area: Rect) {
    if let Some(inspector) = &app.lens_flare_inspector {
        let mut lines = vec![Line::from(Span::styled(
            format!(
                "Lens Flare · {}",
                match inspector.list {
                    LensFlareList::Sources => "Sources",
                    LensFlareList::Elements => "Elements",
                }
            ),
            Style::default().add_modifier(Modifier::BOLD),
        ))];
        if let Some(scene) = app.lens_flare_scene(inspector) {
            match inspector.list {
                LensFlareList::Sources => {
                    for (index, source) in scene.sources.iter().enumerate() {
                        let marker = if index == inspector.selected {
                            ">"
                        } else {
                            " "
                        };
                        lines.push(Line::from(format!(
                            "{marker} Source {index}: x={:.2} y={:.2}",
                            source.x, source.y
                        )));
                        if index == inspector.selected && inspector.editing {
                            lines.push(Line::from(format!(
                                "    Field: {}",
                                if inspector.field == 0 { "x" } else { "y" }
                            )));
                        }
                    }
                }
                LensFlareList::Elements => {
                    for (index, item) in scene.elements.iter().enumerate() {
                        let marker = if index == inspector.selected {
                            ">"
                        } else {
                            " "
                        };
                        lines.push(Line::from(format!(
                            "{marker} {} #{}",
                            flare_kind_name(item.element),
                            item.id.get()
                        )));
                        if index == inspector.selected {
                            let values = flare_element_field_values(item.element);
                            for (field_index, field) in
                                flare_element_fields(item.element).iter().enumerate()
                            {
                                lines.push(Line::from(format!(
                                    "    {}{}: {}",
                                    if inspector.editing && inspector.field == field_index {
                                        "> "
                                    } else {
                                        "  "
                                    },
                                    field,
                                    values[field_index]
                                )));
                            }
                        }
                    }
                }
            }
        }
        lines.push(Line::from(
            "Tab list · Enter edit · a add · d delete · t kind · Shift+↑/↓ reorder · Esc commit",
        ));
        frame.render_widget(
            Paragraph::new(lines)
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title("Lens Flare Inspector"),
                )
                .wrap(Wrap { trim: true }),
            area,
        );
        return;
    }
    let selected = app.selected_node.as_ref().and_then(|id| {
        app.editor
            .canvas_nodes()
            .into_iter()
            .find(|node| &node.id == id)
    });
    let mut lines = vec![Line::from(Span::styled(
        "Inspector",
        Style::default().add_modifier(Modifier::BOLD),
    ))];
    if let Some(node) = selected {
        lines.extend([
            Line::from(format!("Node: {}", node.id.as_str())),
            Line::from(format!("Type: {}", node.operation_name)),
        ]);
        if matches!(node.operation, FilterOperation::ObjectMarker(_)) {
            lines.push(Line::from(format!("Node label: [{}]", node.output_label)));
            for output in &node.outputs {
                lines.push(Line::from(format!(
                    "{} · {} · {}",
                    output.label,
                    match output.kind {
                        EditorOutputKind::Labels => "label data",
                        EditorOutputKind::Contours => "contour data",
                        EditorOutputKind::Image => "image",
                    },
                    if output.mapped {
                        "mapped"
                    } else {
                        "not mapped"
                    }
                )));
            }
        } else {
            let mapped = app
                .editor
                .mapped_output_labels()
                .iter()
                .any(|output| output == &node.output_label);
            lines.extend([
                Line::from(format!("Output: [{}]", node.output_label)),
                Line::from(format!("Mapped output: {mapped}")),
            ]);
        }
        lines.push(Line::from("Inputs:"));
        if let FilterOperation::GaussianBlur(blur) = node.operation {
            lines.push(Line::from(format!("Radius: {} px", blur.radius)));
            lines.push(Line::from(format!("Sigma: {:.2}", blur.sigma)));
        }
        if let FilterOperation::Exposure(exposure) = node.operation {
            lines.push(Line::from(format!("Exposure: {:.2} stops", exposure.stops)));
        }
        if offers_filter_settings(&node.operation) {
            let mut text = String::new();
            node.operation.append_canonical(&mut text, false);
            lines.push(Line::from(text));
            lines.push(Line::from("i · Edit filter"));
        }
        if let FilterOperation::Blend(blend) = node.operation {
            lines.push(Line::from(format!("Mode: {:?}", blend.config.mode)));
            lines.push(Line::from(format!("Opacity: {:.2}", blend.config.opacity)));
            lines.push(Line::from(format!("Matte fit: {:?}", blend.mask_fit)));
            lines.push(Line::from(format!(
                "Matte channel: {:?} · A toggles",
                blend.mask_channel
            )));
            lines.push(Line::from(format!(
                "Matte offset: {}, {} px",
                blend.mask_x, blend.mask_y
            )));
            lines.push(Line::from(
                "Matte coverage is bilinear and zero outside its fit",
            ));
        }
        if let FilterOperation::ObjectMarker(settings) = node.operation {
            lines.push(Line::from(format!("Threshold: {}", settings.threshold)));
            lines.push(Line::from(format!("Contours: {}", settings.contours)));
            for output in node
                .outputs
                .iter()
                .filter(|output| output.kind != EditorOutputKind::Image)
            {
                lines.push(Line::from(format!(
                    "{}: {} · {}",
                    output.label,
                    if output.mapped {
                        "mapped"
                    } else {
                        "not mapped"
                    },
                    if output.kind == EditorOutputKind::Labels {
                        "label data"
                    } else {
                        "contour data"
                    }
                )));
            }
            lines.push(Line::from(
                "[/] threshold · V contours · m labels map · C contours map",
            ));
        }
        if let FilterOperation::LensFlare(ref scene) = node.operation {
            lines.push(Line::from(format!(
                "Static Lens Flare: {} sources · {} elements",
                scene.sources.len(),
                scene.elements.len()
            )));
            lines.push(Line::from(
                "Scene settings are preserved in the graph document",
            ));
        }
        if let FilterOperation::Panorama(panorama) = node.operation {
            let extent = panorama.canvas.extent();
            let origin = panorama.canvas.origin();
            lines.push(Line::from(format!(
                "Canvas: {}×{} at {}, {}",
                extent.width, extent.height, origin.0, origin.1
            )));
            lines.push(Line::from(format!(
                "Feather: {} px",
                panorama.feather_width
            )));
            lines.push(Line::from("Press + to add another image input"));
        }
        if let FilterOperation::Multifocus(settings) = node.operation {
            lines.push(Line::from(format!("Iterations: {}", settings.iterations)));
            lines.push(Line::from(format!(
                "Levels: {} · Sharpness: {:.3}",
                settings.levels, settings.sharpness
            )));
            lines.push(Line::from(format!(
                "Automatic crop: {} · inset: {:.3}",
                settings.automatic_crop, settings.crop_inset
            )));
            lines.push(Line::from(format!(
                "Enhance contrast: {}",
                settings.enhance_contrast
            )));
        }
        for input in node.inputs {
            lines.push(Line::from(format!(
                "  {:?} ← {}",
                input.role,
                input
                    .source
                    .as_ref()
                    .map(source_name)
                    .unwrap_or_else(|| "unconnected".into())
            )));
        }
    } else {
        lines.push(Line::from("No node selected"));
    }
    lines.push(Line::from(""));
    lines.push(Line::from("Graph: CPU idle"));
    frame.render_widget(
        Paragraph::new(lines)
            .block(Block::default().borders(Borders::ALL).title("Properties"))
            .wrap(Wrap { trim: true }),
        area,
    );
}

fn flare_kind_name(element: FlareElement) -> &'static str {
    match element {
        FlareElement::Glow { .. } => "Glow",
        FlareElement::Halo { .. } => "Halo",
        FlareElement::Ring { .. } => "Ring",
        FlareElement::Streak { .. } => "Streak",
        FlareElement::Ghost { .. } => "Ghost",
        FlareElement::Iris { .. } => "Iris",
        FlareElement::Starburst { .. } => "Starburst",
    }
}

fn flare_element_fields(element: FlareElement) -> Vec<&'static str> {
    let mut fields = match element {
        FlareElement::Glow { .. } => vec!["radius", "intensity"],
        FlareElement::Halo { .. } => vec!["inner radius", "outer radius", "intensity"],
        FlareElement::Ring { .. } => vec!["radius", "thickness", "intensity"],
        FlareElement::Streak { .. } => vec!["length", "width", "rotation", "intensity"],
        FlareElement::Ghost { .. } => vec!["offset", "radius", "intensity"],
        FlareElement::Iris { .. } => vec!["radius", "softness", "blades", "intensity"],
        FlareElement::Starburst { .. } => vec!["radius", "rays", "rotation", "intensity"],
    };
    fields.extend(["red", "green", "blue"]);
    fields
}

fn flare_element_field_values(element: FlareElement) -> Vec<String> {
    let (values, color) = match element {
        FlareElement::Glow {
            radius,
            intensity,
            color,
        } => (vec![radius, intensity], color),
        FlareElement::Halo {
            inner_radius,
            outer_radius,
            intensity,
            color,
        } => (vec![inner_radius, outer_radius, intensity], color),
        FlareElement::Ring {
            radius,
            thickness,
            intensity,
            color,
        } => (vec![radius, thickness, intensity], color),
        FlareElement::Streak {
            length,
            width,
            rotation,
            intensity,
            color,
        } => (vec![length, width, rotation, intensity], color),
        FlareElement::Ghost {
            offset,
            radius,
            intensity,
            color,
        } => (vec![offset, radius, intensity], color),
        FlareElement::Iris {
            radius,
            softness,
            blades,
            intensity,
            color,
        } => (vec![radius, softness, blades as f32, intensity], color),
        FlareElement::Starburst {
            radius,
            rays,
            rotation,
            intensity,
            color,
        } => (vec![radius, rays as f32, rotation, intensity], color),
    };
    values
        .into_iter()
        .map(|value| format!("{value:.3}"))
        .chain([
            format!("{:.3}", color.r),
            format!("{:.3}", color.g),
            format!("{:.3}", color.b),
        ])
        .collect()
}

fn default_flare_element(kind: usize) -> FlareElement {
    let color = FlareColor::WARM_WHITE;
    match kind % 7 {
        0 => FlareElement::Glow {
            radius: 0.12,
            intensity: 0.6,
            color,
        },
        1 => FlareElement::Halo {
            inner_radius: 0.1,
            outer_radius: 0.25,
            intensity: 0.5,
            color,
        },
        2 => FlareElement::Ring {
            radius: 0.3,
            thickness: 0.03,
            intensity: 0.5,
            color,
        },
        3 => FlareElement::Streak {
            length: 0.5,
            width: 0.02,
            rotation: 0.0,
            intensity: 0.5,
            color,
        },
        4 => FlareElement::Ghost {
            offset: -0.5,
            radius: 0.1,
            intensity: 0.5,
            color,
        },
        5 => FlareElement::Iris {
            radius: 0.25,
            softness: 0.04,
            blades: 6,
            intensity: 0.5,
            color,
        },
        _ => FlareElement::Starburst {
            radius: 0.6,
            rays: 8,
            rotation: 0.0,
            intensity: 0.5,
            color,
        },
    }
}

fn adjust_flare_element(element: &mut FlareElement, field: usize, direction: f32) {
    fn scalar(value: &mut f32, direction: f32, min: f32, max: f32) {
        let step = 0.01_f32.max(value.abs() * 0.01);
        *value = (*value + direction * step).clamp(min, max);
    }
    fn color_field(color: &mut FlareColor, field: usize, direction: f32) {
        let value = match field {
            0 => &mut color.r,
            1 => &mut color.g,
            _ => &mut color.b,
        };
        scalar(value, direction, 0.0, 64.0);
    }
    match element {
        FlareElement::Glow {
            radius,
            intensity,
            color,
        } => match field {
            0 => scalar(radius, direction, 0.001, 64.0),
            1 => scalar(intensity, direction, 0.0, 1000.0),
            2..=4 => color_field(color, field - 2, direction),
            _ => {}
        },
        FlareElement::Halo {
            inner_radius,
            outer_radius,
            intensity,
            color,
        } => match field {
            0 => scalar(
                inner_radius,
                direction,
                0.0,
                f32::from_bits(outer_radius.to_bits().saturating_sub(1)),
            ),
            1 => scalar(
                outer_radius,
                direction,
                f32::from_bits(inner_radius.to_bits().saturating_add(1)),
                f32::MAX,
            ),
            2 => scalar(intensity, direction, 0.0, 1000.0),
            3..=5 => color_field(color, field - 3, direction),
            _ => {}
        },
        FlareElement::Ring {
            radius,
            thickness,
            intensity,
            color,
        } => match field {
            0 => scalar(radius, direction, 0.001, 64.0),
            1 => scalar(thickness, direction, 0.001, 64.0),
            2 => scalar(intensity, direction, 0.0, 1000.0),
            3..=5 => color_field(color, field - 3, direction),
            _ => {}
        },
        FlareElement::Streak {
            length,
            width,
            rotation,
            intensity,
            color,
        } => match field {
            0 => scalar(length, direction, 0.001, 64.0),
            1 => scalar(width, direction, 0.001, 64.0),
            2 => scalar(
                rotation,
                direction,
                -std::f32::consts::TAU,
                std::f32::consts::TAU,
            ),
            3 => scalar(intensity, direction, 0.0, 1000.0),
            4..=6 => color_field(color, field - 4, direction),
            _ => {}
        },
        FlareElement::Ghost {
            offset,
            radius,
            intensity,
            color,
        } => match field {
            0 => scalar(offset, direction, -64.0, 64.0),
            1 => scalar(radius, direction, 0.001, 64.0),
            2 => scalar(intensity, direction, 0.0, 1000.0),
            3..=5 => color_field(color, field - 3, direction),
            _ => {}
        },
        FlareElement::Iris {
            radius,
            softness,
            blades,
            intensity,
            color,
        } => match field {
            0 => scalar(radius, direction, 0.001, 64.0),
            1 => scalar(softness, direction, 0.001, 64.0),
            2 => {
                *blades = if direction > 0.0 {
                    (*blades + 1).min(32)
                } else {
                    (*blades).saturating_sub(1).max(3)
                }
            }
            3 => scalar(intensity, direction, 0.0, 1000.0),
            4..=6 => color_field(color, field - 4, direction),
            _ => {}
        },
        FlareElement::Starburst {
            radius,
            rays,
            rotation,
            intensity,
            color,
        } => match field {
            0 => scalar(radius, direction, 0.001, 64.0),
            1 => {
                *rays = if direction > 0.0 {
                    (*rays + 1).min(64)
                } else {
                    (*rays).saturating_sub(1).max(2)
                }
            }
            2 => scalar(
                rotation,
                direction,
                -std::f32::consts::TAU,
                std::f32::consts::TAU,
            ),
            3 => scalar(intensity, direction, 0.0, 1000.0),
            4..=6 => color_field(color, field - 4, direction),
            _ => {}
        },
    }
}

fn draw_cable(
    buffer: &mut ratatui::buffer::Buffer,
    area: Rect,
    sx: i32,
    sy: i32,
    tx: i32,
    ty: i32,
    selected: bool,
) {
    let mid_x = (sx + tx) / 2;
    draw_horizontal(buffer, area, sx, sy, mid_x, selected);
    let (low, high) = if sy <= ty { (sy, ty) } else { (ty, sy) };
    let clipped_low = low.max(area.y as i32);
    let clipped_high = high.min((area.y + area.height).saturating_sub(1) as i32);
    if mid_x >= area.x as i32 && mid_x < (area.x + area.width) as i32 {
        for y in clipped_low..=clipped_high {
            put(
                buffer,
                area,
                mid_x,
                y,
                "│",
                Style::default().fg(if selected { Color::Yellow } else { Color::Cyan }),
            );
        }
    }
    draw_horizontal(buffer, area, mid_x, ty, tx, selected);
    put(
        buffer,
        area,
        mid_x,
        sy,
        if ty >= sy { "┐" } else { "┘" },
        Style::default().fg(if selected { Color::Yellow } else { Color::Cyan }),
    );
    put(
        buffer,
        area,
        mid_x,
        ty,
        if ty >= sy { "└" } else { "┌" },
        Style::default().fg(if selected { Color::Yellow } else { Color::Cyan }),
    );
}

fn draw_horizontal(
    buffer: &mut ratatui::buffer::Buffer,
    area: Rect,
    x1: i32,
    y: i32,
    x2: i32,
    selected: bool,
) {
    if y < area.y as i32 || y >= (area.y + area.height) as i32 {
        return;
    }
    let left = x1.min(x2).max(area.x as i32);
    let right = x1
        .max(x2)
        .min((area.x + area.width).saturating_sub(1) as i32);
    for x in left..=right {
        put(
            buffer,
            area,
            x,
            y,
            "─",
            Style::default().fg(if selected { Color::Yellow } else { Color::Cyan }),
        );
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Socket {
    Input(usize),
    Output,
}

fn socket_at(
    column: u16,
    row: u16,
    area: Rect,
    viewport: CanvasViewport,
    editor: &EditorState,
) -> Option<(NodeId, Socket)> {
    editor.canvas_nodes().into_iter().find_map(|node| {
        let (x, y) = screen_position(node.position, area, viewport);
        if node
            .outputs
            .iter()
            .any(|output| output.kind == EditorOutputKind::Image)
            && column as i32 == x + i32::from(NODE_WIDTH) - 1
            && row as i32 == y + 2
        {
            return Some((node.id, Socket::Output));
        }
        node.inputs.iter().enumerate().find_map(|(index, input)| {
            (column as i32 == x && row as i32 == y + 2 + index as i32).then_some((
                node.id.clone(),
                Socket::Input(
                    input
                        .role
                        .input_index()
                        .expect("only image input ports are drawn on the left edge"),
                ),
            ))
        })
    })
}

fn cable_at(
    column: u16,
    row: u16,
    area: Rect,
    viewport: CanvasViewport,
    editor: &EditorState,
) -> Option<(ImageInput, NodeId, usize)> {
    if column < area.x
        || column >= area.x.saturating_add(area.width)
        || row < area.y
        || row >= area.y.saturating_add(area.height)
    {
        return None;
    }
    let nodes = editor.canvas_nodes();
    let point = (i32::from(column), i32::from(row));
    nodes.iter().find_map(|target| {
        let (target_x, target_y) = screen_position(target.position, area, viewport);
        target.inputs.iter().enumerate().find_map(|(index, input)| {
            let source = input.source.as_ref()?;
            let target_y = target_y + 2 + index as i32;
            let hits = match source {
                EditorSource::ExternalInput(_) => {
                    point_on_horizontal_segment(point, area.x as i32, target_x - 1, target_y)
                }
                EditorSource::NodeOutput(source_id) => {
                    let source = nodes.iter().find(|node| &node.id == source_id)?;
                    let (source_x, source_y) = screen_position(source.position, area, viewport);
                    let start = (source_x + i32::from(NODE_WIDTH) - 1, source_y + 2);
                    let end = (target_x - 1, target_y);
                    let mid_x = (start.0 + end.0) / 2;
                    point_on_horizontal_segment(point, start.0, mid_x, start.1)
                        || point_on_vertical_segment(point, mid_x, start.1, end.1)
                        || point_on_horizontal_segment(point, mid_x, end.0, end.1)
                }
                EditorSource::DataOutput(_) => false,
            };
            hits.then(|| {
                (
                    ImageInput::indexed(target.id.clone(), index),
                    target.id.clone(),
                    index,
                )
            })
        })
    })
}

fn point_on_horizontal_segment(point: (i32, i32), x1: i32, x2: i32, y: i32) -> bool {
    point.1 == y && (x1.min(x2)..=x1.max(x2)).contains(&point.0)
}

fn point_on_vertical_segment(point: (i32, i32), x: i32, y1: i32, y2: i32) -> bool {
    point.0 == x && (y1.min(y2)..=y1.max(y2)).contains(&point.1)
}

fn node_at(
    column: u16,
    row: u16,
    area: Rect,
    viewport: CanvasViewport,
    editor: &EditorState,
) -> Option<crate::editor_state::CanvasNode> {
    editor.canvas_nodes().into_iter().find(|node| {
        let (x, y) = screen_position(node.position, area, viewport);
        let data_outputs = node
            .outputs
            .iter()
            .filter(|output| output.kind != EditorOutputKind::Image)
            .count();
        (column as i32) >= x
            && (column as i32) < x + i32::from(NODE_WIDTH)
            && (row as i32) >= y
            && (row as i32) <= y + 2 + (node.inputs.len() + data_outputs) as i32
    })
}

fn screen_position(position: CanvasPosition, area: Rect, viewport: CanvasViewport) -> (i32, i32) {
    let (view_x, view_y, zoom) = viewport.values();
    let scale = zoom.clamp(0.25, 4.0);
    (
        ((position.x - view_x) * scale) as i32 + area.x as i32,
        ((position.y - view_y) * scale) as i32 + area.y as i32,
    )
}

fn source_at(column: u16, row: u16, area: Rect, sources: &[GraphInput]) -> Option<&str> {
    if column < area.x || column >= area.x + area.width {
        return None;
    }
    let index = row.saturating_sub(area.y + 2) as usize;
    sources.get(index).map(|source| source.label.as_str())
}

fn canvas_area(area: Rect) -> Rect {
    let columns = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Length(22),
            Constraint::Min(28),
            Constraint::Length(28),
        ])
        .split(area);
    inset(columns[1], 1)
}

fn source_area(area: Rect) -> Rect {
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Length(22),
            Constraint::Min(28),
            Constraint::Length(28),
        ])
        .split(area)[0]
}

fn inset(area: Rect, amount: u16) -> Rect {
    Rect {
        x: area.x.saturating_add(amount),
        y: area.y.saturating_add(amount),
        width: area.width.saturating_sub(amount * 2),
        height: area.height.saturating_sub(amount * 2),
    }
}

fn put(buffer: &mut ratatui::buffer::Buffer, area: Rect, x: i32, y: i32, text: &str, style: Style) {
    if x >= area.x as i32
        && y >= area.y as i32
        && x < (area.x + area.width) as i32
        && y < (area.y + area.height) as i32
    {
        buffer.set_string(x as u16, y as u16, text, style);
    }
}

fn source_name(source: &EditorSource) -> String {
    match source {
        EditorSource::ExternalInput(label) => label.clone(),
        EditorSource::NodeOutput(id) => id.as_str().to_owned(),
        EditorSource::DataOutput(output) => {
            format!("{:?}({})", output.kind(), output.node().as_str())
        }
    }
}

fn still_artifact_extension(kind: EditorOutputKind) -> &'static str {
    match kind {
        EditorOutputKind::Image => "png",
        EditorOutputKind::Labels => "mflabel",
        EditorOutputKind::Contours => "json",
    }
}

fn truncate(value: &str, max: usize) -> String {
    value.chars().take(max).collect()
}

fn offers_filter_settings(operation: &FilterOperation) -> bool {
    matches!(
        operation,
        FilterOperation::Gamma(_)
            | FilterOperation::Saturation(_)
            | FilterOperation::Levels(_)
            | FilterOperation::WhiteBalance(_)
            | FilterOperation::Vibrance(_)
            | FilterOperation::Sharpen(_)
            | FilterOperation::Warp(_)
            | FilterOperation::Glow(_)
            | FilterOperation::Bloom(_)
    )
}

fn parse_filter_settings(value: &str) -> Result<FilterOperation, String> {
    let graph = crate::filtergraph::parse(
        &["input=still:preview.png".into()],
        value,
        crate::filtergraph::Syntax::Ffmpeg,
        &["[out]".into()],
        true,
    )
    .map_err(|error| error.to_string())?;
    let mut nodes = graph.nodes.into_iter();
    let operation = nodes
        .next()
        .ok_or_else(|| "Enter one unary filter".to_owned())?;
    if nodes.next().is_some() {
        return Err("Enter one unary filter".into());
    }
    Ok(operation.operation)
}

fn operation_name(editor: &EditorState, id: &NodeId) -> String {
    editor
        .canvas_nodes()
        .into_iter()
        .find(|node| &node.id == id)
        .map(|node| node.operation_name)
        .unwrap_or_else(|| "node".into())
}

fn input_for_role(node: NodeId, role: usize) -> ImageInput {
    ImageInput::indexed(node, role)
}

fn parse_input_bindings(bindings: &[String]) -> Result<Vec<GraphInput>, String> {
    crate::filtergraph::parse_inputs(bindings).map_err(|error| error.to_string())
}

fn apply_auto_layout(editor: &mut EditorState) {
    for (index, node) in editor.canvas_nodes().into_iter().enumerate() {
        let _ = editor.move_node(
            &node.id,
            CanvasPosition {
                x: 4.0 + (index % 3) as f32 * 35.0,
                y: 3.0 + (index / 3) as f32 * 9.0,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::PathBuf,
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicU64, Ordering},
        },
        time::{SystemTime, UNIX_EPOCH},
    };

    use motionforge::sobel_rgba8;
    use ratatui::{Terminal, backend::TestBackend};

    use super::*;

    static TEST_DIRECTORY_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TestDirectory(PathBuf);

    impl TestDirectory {
        fn new() -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock should be after Unix epoch")
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "mforge-tui-keyframes-{}-{nonce}-{}",
                std::process::id(),
                TEST_DIRECTORY_COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).expect("test directory should be created");
            Self(path)
        }

        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for TestDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn two_exposure_editor() -> (EditorState, Vec<NodeId>) {
        let graph = crate::filtergraph::parse(
            &["base=base.png".into()],
            "[base]exposure=stops=0[first];[base]exposure=stops=0[second]",
            crate::filtergraph::Syntax::Ffmpeg,
            &["[first]".into(), "[second]".into()],
            false,
        )
        .expect("two-Exposure graph fixture should parse");
        let document = GraphDocument::from_filter_graph(graph);
        let node_ids = document.node_ids().to_vec();
        (EditorState::from_document(document), node_ids)
    }

    fn two_track_sidecar(node_ids: &[NodeId]) -> String {
        format!(
            r#"{{"schema_version":1,"tracks":[{{"node_id":"{}","param_id":"motionforge.exposure.stops","time_domain":"presentation_time_ns","interpolation":"linear","keys":[{{"time":0,"value":0.0}}]}},{{"node_id":"{}","param_id":"motionforge.exposure.stops","time_domain":"presentation_time_ns","interpolation":"hold","keys":[{{"time":0,"value":0.25}}]}}]}}"#,
            node_ids[0].as_str(),
            node_ids[1].as_str()
        )
    }

    fn test_app() -> App {
        let input = GraphInput {
            label: "plate".into(),
            path: "plate.png".into(),
        };
        let mut editor = EditorState::new(vec![input]);
        let node = editor
            .add_node(FilterOperation::Sobel, CanvasPosition { x: 4.0, y: 3.0 })
            .unwrap();
        editor
            .connect(
                EditorSource::ExternalInput("plate".into()),
                ImageInput::new(node.clone()),
            )
            .unwrap();
        editor.select(Some(node.clone())).unwrap();
        App::new(editor, None, CanvasViewport::default())
    }

    #[test]
    fn tui_controls_only_auto_selects_graphics_for_recognized_terminal_hints() {
        assert_eq!(
            passive_image_protocol("xterm-kitty", None),
            ProtocolType::Kitty
        );
        assert_eq!(
            passive_image_protocol("xterm-sixel", None),
            ProtocolType::Sixel
        );
        assert_eq!(
            passive_image_protocol("xterm-256color", Some("iTerm.app")),
            ProtocolType::Iterm2
        );
        assert_eq!(
            passive_image_protocol("tmux-256color", Some("WezTerm")),
            ProtocolType::Halfblocks
        );
        assert_eq!(
            passive_image_protocol("xterm-256color", None),
            ProtocolType::Halfblocks
        );
    }

    #[test]
    fn tui_controls_alt_arrows_pan_without_moving_selected_nodes() {
        let mut app = test_app();
        let before = app.editor.canvas_nodes()[0].position;
        let selected = app.selected_node.clone();
        let (x, y, zoom) = app.viewport.values();
        app.reduce(KeyEvent::new(KeyCode::Right, KeyModifiers::ALT));
        app.reduce(KeyEvent::new(KeyCode::Up, KeyModifiers::ALT));
        assert_eq!(app.viewport.values(), (x + 4.0, y - 4.0, zoom));
        assert_eq!(app.editor.canvas_nodes()[0].position, before);
        assert_eq!(app.selected_node, selected);
        app.reduce(KeyEvent::new(KeyCode::Left, KeyModifiers::ALT));
        app.reduce(KeyEvent::new(KeyCode::Down, KeyModifiers::ALT));
        assert_eq!(app.viewport.values(), (x, y, zoom));
    }

    #[test]
    fn object_marker_tui_maps_data_outputs_independently_without_image_socket() {
        let mut app = test_app();
        app.reduce(KeyEvent::new(KeyCode::Char('D'), KeyModifiers::NONE));
        let marker = app.selected_node.clone().expect("new marker is selected");
        assert!(matches!(
            app.editor.canvas_nodes()[1].operation,
            FilterOperation::ObjectMarker(_)
        ));

        app.reduce(KeyEvent::new(KeyCode::Char('m'), KeyModifiers::NONE));
        assert!(
            app.editor
                .mapped_output_labels()
                .iter()
                .any(|label| label == "node-0001.labels")
        );
        app.reduce(KeyEvent::new(KeyCode::Char('V'), KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Char('C'), KeyModifiers::NONE));
        assert!(
            app.editor
                .mapped_output_labels()
                .iter()
                .any(|label| label == "node-0001.contours")
        );

        let settings = match app.editor.canvas_nodes()[1].operation {
            FilterOperation::ObjectMarker(settings) => settings,
            _ => unreachable!(),
        };
        assert!(settings.contours);
        app.reduce(KeyEvent::new(KeyCode::Char(']'), KeyModifiers::NONE));
        let settings = match app.editor.canvas_nodes()[1].operation {
            FilterOperation::ObjectMarker(settings) => settings,
            _ => unreachable!(),
        };
        assert_eq!(
            settings.threshold,
            ObjectMarkerSettings::default().threshold + 1
        );

        let marker_node = app
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| node.id == marker)
            .expect("marker remains on canvas");
        let right_socket = socket_at(
            (screen_position(
                marker_node.position,
                Rect::new(0, 0, 120, 50),
                CanvasViewport::default(),
            )
            .0 + i32::from(NODE_WIDTH)
                - 1) as u16,
            (screen_position(
                marker_node.position,
                Rect::new(0, 0, 120, 50),
                CanvasViewport::default(),
            )
            .1 + 2) as u16,
            Rect::new(0, 0, 120, 50),
            CanvasViewport::default(),
            &app.editor,
        );
        assert_eq!(
            right_socket, None,
            "data outputs must not expose image cable sockets"
        );

        let canvas_text = {
            let mut terminal = Terminal::new(TestBackend::new(120, 50)).unwrap();
            terminal
                .draw(|frame| draw_canvas(frame, &app, Rect::new(0, 0, 120, 50)))
                .unwrap();
            terminal
                .backend()
                .buffer()
                .content()
                .iter()
                .map(|cell| cell.symbol())
                .collect::<String>()
        };
        assert!(canvas_text.contains("labels: mapped"), "{canvas_text:?}");
        assert!(canvas_text.contains("contours: mapped"), "{canvas_text:?}");
    }

    fn object_marker_app_with_maps(maps: &[&str]) -> App {
        let graph = crate::filtergraph::parse(
            &["plate=plate.png".into()],
            "[plate]object-marker=threshold=128:contours=true[split];[plate]sobel[edges]",
            crate::filtergraph::Syntax::Ffmpeg,
            &maps
                .iter()
                .map(|map| format!("[{map}]"))
                .collect::<Vec<_>>(),
            false,
        )
        .expect("Object Marker F5 graph should parse");
        App::new(
            EditorState::from_document(GraphDocument::from_filter_graph(graph)),
            None,
            CanvasViewport::default(),
        )
    }

    fn two_object_marker_labels_app() -> App {
        let graph = crate::filtergraph::parse(
            &["plate=plate.png".into()],
            "[plate]object-marker=threshold=128[first];[plate]object-marker=threshold=128[second]",
            crate::filtergraph::Syntax::Ffmpeg,
            &["[first.labels]".into(), "[second.labels]".into()],
            false,
        )
        .expect("two Object Marker F5 graph should parse");
        App::new(
            EditorState::from_document(GraphDocument::from_filter_graph(graph)),
            None,
            CanvasViewport::default(),
        )
    }

    fn type_prompt_text(app: &mut App, value: &str) {
        for character in value.chars() {
            app.reduce(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE));
        }
    }

    #[test]
    fn f5_collects_object_marker_destinations_in_mapped_output_order() {
        let mut app = object_marker_app_with_maps(&["split.contours", "split.labels"]);
        app.reduce(KeyEvent::new(KeyCode::F(5), KeyModifiers::NONE));
        assert!(matches!(
            &app.modal,
            Modal::RunArtifactDestinations { outputs, index: 0, paths, .. }
                if outputs == &[(String::from("split.contours"), EditorOutputKind::Contours), (String::from("split.labels"), EditorOutputKind::Labels)] && paths.is_empty()
        ));

        for character in "/tmp/contours.json".chars() {
            app.reduce(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE));
        }
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(matches!(
            &app.modal,
            Modal::RunArtifactDestinations { outputs, index: 1, paths, .. }
                if outputs == &[(String::from("split.contours"), EditorOutputKind::Contours), (String::from("split.labels"), EditorOutputKind::Labels)]
                    && paths == &[PathBuf::from("/tmp/contours.json")]
        ));

        for character in "/tmp/labels.mflabel".chars() {
            app.reduce(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE));
        }
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(
            app.run_requested,
            Some(RenderRequest::ObjectMarkerArtifacts(vec![
                PathBuf::from("/tmp/contours.json"),
                PathBuf::from("/tmp/labels.mflabel"),
            ]))
        );
    }

    #[test]
    fn f5_prompts_for_mixed_image_and_object_marker_artifacts_by_mapped_kind() {
        let mut app = object_marker_app_with_maps(&["split.contours", "edges", "split.labels"]);
        app.reduce(KeyEvent::new(KeyCode::F(5), KeyModifiers::NONE));
        assert!(
            matches!(&app.modal, Modal::RunArtifactDestinations { outputs, index: 0, .. }
            if outputs == &[(String::from("split.contours"), EditorOutputKind::Contours), (String::from("edges"), EditorOutputKind::Image), (String::from("split.labels"), EditorOutputKind::Labels)])
        );
        for path in [
            "/tmp/mixed-contours",
            "/tmp/mixed-image",
            "/tmp/mixed-labels",
        ] {
            for character in path.chars() {
                app.reduce(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE));
            }
            app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        }
        assert_eq!(
            app.run_requested,
            Some(RenderRequest::ObjectMarkerArtifacts(vec![
                PathBuf::from("/tmp/mixed-contours.json"),
                PathBuf::from("/tmp/mixed-image.png"),
                PathBuf::from("/tmp/mixed-labels.mflabel"),
            ]))
        );
    }

    #[test]
    fn f5_without_mapped_outputs_reports_actionable_message_without_opening_prompt() {
        let mut app = App::new(
            EditorState::new(Vec::new()),
            None,
            CanvasViewport::default(),
        );
        app.reduce(KeyEvent::new(KeyCode::F(5), KeyModifiers::NONE));
        assert_eq!(app.modal, Modal::None);
        assert!(app.message.contains("mapped output"));
        assert!(app.run_requested.is_none());
    }

    #[test]
    fn f5_typed_artifact_request_publishes_gpu_results_in_map_order() {
        if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
            eprintln!("SKIP TUI Object Marker F5 execution: run with MOTIONFORGE_REQUIRE_GPU=1");
            return;
        }
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "motionforge-tui-object-marker-f5-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let input = directory.join("empty.png");
        let width = 17;
        let height = 13;
        let mut pixels = vec![0; width * height * 4];
        for pixel in pixels.as_chunks_mut::<4>().0 {
            pixel[3] = 255;
        }
        image::save_buffer(
            &input,
            &pixels,
            width as u32,
            height as u32,
            image::ColorType::Rgba8,
        )
        .unwrap();
        let labels = directory.join("labels");
        let contours = directory.join("contours");
        let graph = crate::filtergraph::parse(
            &[format!("base=still:{}", input.display())],
            "[base]object-marker=threshold=128:contours=true[split]",
            crate::filtergraph::Syntax::Ffmpeg,
            &["[split.contours]".into(), "[split.labels]".into()],
            false,
        )
        .unwrap();
        let mut app = App::new(
            EditorState::from_document(GraphDocument::from_filter_graph(graph)),
            None,
            CanvasViewport::default(),
        );

        app.reduce(KeyEvent::new(KeyCode::F(5), KeyModifiers::NONE));
        for character in contours.to_string_lossy().chars() {
            app.reduce(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE));
        }
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        for character in labels.to_string_lossy().chars() {
            app.reduce(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE));
        }
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(
            app.run_requested,
            Some(RenderRequest::ObjectMarkerArtifacts(vec![
                contours.with_extension("json"),
                labels.with_extension("mflabel"),
            ]))
        );

        let mut worker = None;
        let request = app.run_requested.take().unwrap();
        start_render(&mut app, request, &mut worker).unwrap();
        let mut worker = worker.unwrap();
        let RunCompletion {
            outcome: result,
            measurements,
        } = worker.handle.take().unwrap().join().unwrap();
        assert!(
            result.is_ok(),
            "TUI typed artifact worker failed: {result:?}"
        );
        let measurements = serde_json::to_value(measurements).unwrap();
        assert!(measurements["execution_readback_ms"].is_u64());
        assert_eq!(measurements["execution_engine"], "wgpu");
        assert_eq!(
            measurements["primary_extent"],
            serde_json::json!([width, height])
        );

        let label_bytes = std::fs::read(labels.with_extension("mflabel")).unwrap();
        let mut expected_labels = b"MFLABEL\0".to_vec();
        for value in [1_u32, width as u32, height as u32, 0] {
            expected_labels.extend_from_slice(&value.to_le_bytes());
        }
        for _ in 0..(width * height) {
            expected_labels.extend_from_slice(&1_u32.to_le_bytes());
        }
        assert_eq!(label_bytes, expected_labels);
        let contour_document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(contours.with_extension("json")).unwrap())
                .unwrap();
        assert_eq!(contour_document["schema_version"], 1);
        assert_eq!(contour_document["width"], width);
        assert_eq!(contour_document["height"], height);
        assert_eq!(contour_document["rings"], serde_json::json!([]));
        assert_eq!(worker.progress.lock().unwrap().phase, RenderPhase::Complete);

        let benchmark_labels = directory.join("benchmark-labels.mflabel");
        let benchmark_contours = directory.join("benchmark-contours.json");
        let mut benchmark_measurements = RunMeasurements::default();
        let document = app.editor.export().unwrap();
        let node_ids = document.node_ids().to_vec();
        execute_benchmark_render(
            document.into_filter_graph(),
            node_ids,
            app.editor.animation_set().clone(),
            RenderRequest::ObjectMarkerArtifacts(vec![
                benchmark_contours,
                benchmark_labels.clone(),
            ]),
            BenchmarkRenderControl {
                cancellation: CancellationToken::new(),
                measurements: Some(&mut benchmark_measurements),
                frame_range: None,
            },
            |_| {},
        )
        .expect("render one typed benchmark sample");
        assert_eq!(std::fs::read(benchmark_labels).unwrap(), expected_labels);
        let benchmark_measurements = serde_json::to_value(benchmark_measurements).unwrap();
        assert!(benchmark_measurements["execution_readback_ms"].is_u64());
        assert_eq!(
            benchmark_measurements["resources"],
            measurements["resources"]
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn f5_adds_the_typed_artifact_extension_when_path_has_none() {
        let mut app = object_marker_app_with_maps(&["split.labels"]);
        app.reduce(KeyEvent::new(KeyCode::F(5), KeyModifiers::NONE));
        type_prompt_text(&mut app, "/tmp/labels");
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(
            app.run_requested,
            Some(RenderRequest::ObjectMarkerArtifacts(vec![PathBuf::from(
                "/tmp/labels.mflabel"
            )]))
        );
    }

    #[test]
    fn f5_rejects_wrong_typed_artifact_extension_and_keeps_prompt_open() {
        let mut app = object_marker_app_with_maps(&["split.labels"]);
        app.reduce(KeyEvent::new(KeyCode::F(5), KeyModifiers::NONE));
        type_prompt_text(&mut app, "/tmp/labels.png");
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(matches!(
            &app.modal,
            Modal::RunArtifactDestinations { index: 0, paths, .. } if paths.is_empty()
        ));
        assert!(app.message.contains(".mflabel"));
        assert!(app.run_requested.is_none());
    }

    #[test]
    fn f5_rejects_duplicate_lexically_normalized_artifact_paths() {
        let mut app = two_object_marker_labels_app();
        app.reduce(KeyEvent::new(KeyCode::F(5), KeyModifiers::NONE));
        type_prompt_text(&mut app, "artifacts/../labels.mflabel");
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        type_prompt_text(&mut app, "labels.mflabel");
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(matches!(
            &app.modal,
            Modal::RunArtifactDestinations { index: 1, paths, .. }
                if paths == &[PathBuf::from("labels.mflabel")]
        ));
        assert!(app.message.contains("duplicate"));
        assert!(app.run_requested.is_none());
    }

    fn preview_test_app_with_input(path: PathBuf) -> App {
        let mut app = test_app();
        app.editor = EditorState::new(vec![GraphInput {
            label: "plate".into(),
            path: format!("still:{}", path.display()),
        }]);
        let node = app
            .editor
            .add_node(FilterOperation::Sobel, CanvasPosition { x: 4.0, y: 3.0 })
            .unwrap();
        app.editor
            .connect(
                EditorSource::ExternalInput("plate".into()),
                ImageInput::new(node.clone()),
            )
            .unwrap();
        app.editor.select(Some(node.clone())).unwrap();
        app.selected_source = Some("plate".into());
        app.selected_node = Some(node);
        app
    }

    fn branch_preview_test_app_with_input(path: &Path) -> (App, NodeId, NodeId) {
        let graph = crate::filtergraph::parse(
            &[format!("plate=still:{}", path.display())],
            "[plate]exposure=stops=0.5[lit];[plate]sobel[edges]",
            crate::filtergraph::Syntax::Ffmpeg,
            &["[lit]".into(), "[edges]".into()],
            false,
        )
        .expect("branched preview graph should parse");
        let document = GraphDocument::from_filter_graph(graph);
        let node_ids = document.node_ids().to_vec();
        let mut app = App::new(
            EditorState::from_document(document),
            None,
            CanvasViewport::default(),
        );
        app.selected_node = node_ids.first().cloned();
        (app, node_ids[0].clone(), node_ids[1].clone())
    }

    type BenchmarkPreviewRunner = fn(
        crate::filtergraph::FilterGraph,
        String,
        &Mutex<PreviewStillSourceCache>,
    ) -> std::result::Result<PreviewFrame, String>;

    fn run_preview_request_with_runner(
        app: &mut App,
        uncached_runner: Option<BenchmarkPreviewRunner>,
    ) -> Result<(PreviewFrame, Duration), String> {
        app.preview_requested_at = Some(Instant::now());
        let mut worker_slot = None;
        if let Some(runner) = uncached_runner {
            start_preview_with_runner(app, &mut worker_slot, runner)?;
        } else {
            start_preview(app, &mut worker_slot)?;
        }
        let mut worker = worker_slot.expect("preview request must start a worker");
        let joined = worker
            .handle
            .take()
            .expect("preview worker should own a join handle")
            .join()
            .map_err(|_| "preview worker panicked".to_owned())?;
        let (preview, request_elapsed) = joined;
        preview.map(|preview| (preview, request_elapsed))
    }

    fn uncached_preview_runner_for_test(
        graph: crate::filtergraph::FilterGraph,
        output: String,
        _cache: &Mutex<PreviewStillSourceCache>,
    ) -> std::result::Result<PreviewFrame, String> {
        crate::run_tui_preview(graph, output)
    }

    fn source_cached_preview_runner_for_test(
        graph: crate::filtergraph::FilterGraph,
        output: String,
        cache: &Mutex<PreviewStillSourceCache>,
    ) -> std::result::Result<PreviewFrame, String> {
        crate::run_tui_preview_with_source_cache(graph, output, cache)
    }

    fn assert_preview_frames_match(left: &PreviewFrame, right: &PreviewFrame, label: &str) {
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
        assert_eq!(left.pixels, right.pixels, "{label} output pixels");
    }

    fn sorted_durations(durations: &[Duration]) -> Vec<Duration> {
        let mut sorted = durations.to_vec();
        sorted.sort_unstable();
        sorted
    }

    fn assert_preview_sobel_with_tolerance(actual: &[u8], expected: &[u8], label: &str) -> u8 {
        assert_eq!(actual.len(), expected.len(), "{label} output length");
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

    #[test]
    fn preview_request_runner_measures_export_conversion_spawn_and_readback() {
        if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
            eprintln!("SKIP preview request boundary test: run with MOTIONFORGE_REQUIRE_GPU=1");
            return;
        }
        let directory = TestDirectory::new();
        let input_path = directory.path().join("input.png");
        let pixels = vec![80; 17 * 13 * 4];
        image::save_buffer(&input_path, &pixels, 17, 13, image::ColorType::Rgba8).unwrap();
        let mut app = preview_test_app_with_input(input_path);
        let (preview, request_elapsed) =
            run_preview_request_with_runner(&mut app, Some(uncached_preview_runner_for_test))
                .unwrap();
        assert_eq!((preview.width, preview.height), (17, 13));
        assert!(request_elapsed >= preview.elapsed);
        assert!(app.preview_source_cache.lock().unwrap().retained_bytes() == 0);
    }

    #[test]
    fn tui_request_boundary_required_metal_release_matrix() {
        if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
            eprintln!("SKIP TUI request release matrix: run with MOTIONFORGE_REQUIRE_GPU=1");
            return;
        }
        let directory = TestDirectory::new();
        let input_path = directory.path().join("input.png");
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
        let mut app = preview_test_app_with_input(input_path);
        let run = |app: &mut App, uncached_runner| {
            run_preview_request_with_runner(app, uncached_runner).unwrap_or_else(|error| {
                panic!("required Metal TUI preview request failed: {error}")
            })
        };

        let mut warmup_baseline_request = Vec::with_capacity(5);
        let mut warmup_candidate_request = Vec::with_capacity(5);
        let mut warmup_baseline_worker = Vec::with_capacity(5);
        let mut warmup_candidate_worker = Vec::with_capacity(5);
        for sample in 0..5 {
            let (baseline, baseline_request) =
                run(&mut app, Some(source_cached_preview_runner_for_test));
            let (candidate, candidate_request) = run(&mut app, None);
            assert_eq!(
                candidate.timings.source_cache_hit,
                Some(true),
                "source-cache baseline should populate the shared decoded source before the candidate"
            );
            assert_eq!(
                candidate.timings.result_cache_hit,
                Some(sample != 0),
                "first result-cache warmup should render, then later warmups should hit"
            );
            if sample != 0 {
                assert_eq!(candidate.timings.session_setup, None);
                assert_eq!(candidate.timings.submit_readback, None);
            }
            assert_preview_frames_match(&baseline, &candidate, "request warmup outputs");
            warmup_baseline_request.push(baseline_request);
            warmup_candidate_request.push(candidate_request);
            warmup_baseline_worker.push(baseline.elapsed);
            warmup_candidate_worker.push(candidate.elapsed);
        }

        let mut baseline_request = Vec::with_capacity(31);
        let mut candidate_request = Vec::with_capacity(31);
        let mut baseline_worker = Vec::with_capacity(31);
        let mut candidate_worker = Vec::with_capacity(31);
        let mut cache_metadata = Vec::with_capacity(31);
        let mut cache_read = Vec::with_capacity(31);
        let mut cache_compare = Vec::with_capacity(31);
        let mut result_cache_bytes = Vec::with_capacity(31);
        let mut result_cache_lookup = Vec::with_capacity(31);
        let mut max_cpu_error = 0;
        for sample in 0..31 {
            let (baseline, candidate) = if sample % 2 == 0 {
                let baseline = run(&mut app, Some(source_cached_preview_runner_for_test));
                let candidate = run(&mut app, None);
                (baseline, candidate)
            } else {
                let candidate = run(&mut app, None);
                let baseline = run(&mut app, Some(source_cached_preview_runner_for_test));
                (baseline, candidate)
            };
            let (baseline_frame, baseline_elapsed) = baseline;
            let (candidate_frame, candidate_elapsed) = candidate;
            assert_eq!(candidate_frame.timings.source_cache_hit, Some(true));
            assert_eq!(candidate_frame.timings.result_cache_hit, Some(true));
            assert_eq!(
                candidate_frame.timings.session_setup, None,
                "a result-cache hit must skip GraphSession setup"
            );
            assert_eq!(
                candidate_frame.timings.submit_readback, None,
                "a result-cache hit must skip graph submission and readback"
            );
            assert_preview_frames_match(
                &baseline_frame,
                &candidate_frame,
                "paired request outputs",
            );
            max_cpu_error = max_cpu_error.max(assert_preview_sobel_with_tolerance(
                &candidate_frame.pixels,
                &sobel_rgba8(&source, 640, 360).unwrap(),
                "TUI request release-matrix Sobel CPU oracle",
            ));
            baseline_request.push(baseline_elapsed);
            candidate_request.push(candidate_elapsed);
            baseline_worker.push(baseline_frame.elapsed);
            candidate_worker.push(candidate_frame.elapsed);
            cache_metadata.push(candidate_frame.timings.source_metadata_check.unwrap());
            cache_read.push(candidate_frame.timings.source_snapshot_read.unwrap());
            cache_compare.push(candidate_frame.timings.source_cache_compare.unwrap());
            result_cache_bytes.push(candidate_frame.timings.result_cache_retained_bytes.unwrap());
            result_cache_lookup.push(candidate_frame.timings.result_cache_lookup.unwrap());
            assert!(
                app.preview_source_cache.lock().unwrap().retained_bytes()
                    <= crate::PREVIEW_STILL_SOURCE_CACHE_LIMIT_BYTES,
                "cached decoded source must remain within the 64 MiB cap"
            );
        }

        let baseline_sorted = sorted_durations(&baseline_request);
        let candidate_sorted = sorted_durations(&candidate_request);
        let baseline_median = baseline_sorted[baseline_sorted.len() / 2];
        let candidate_median = candidate_sorted[candidate_sorted.len() / 2];
        let request_gain = 1.0 - candidate_median.as_secs_f64() / baseline_median.as_secs_f64();
        let maximum_hit_regression = baseline_request
            .iter()
            .zip(&candidate_request)
            .map(|(baseline, candidate)| candidate.as_secs_f64() / baseline.as_secs_f64() - 1.0)
            .fold(f64::NEG_INFINITY, f64::max);
        let baseline_worker_median = sorted_durations(&baseline_worker)[baseline_worker.len() / 2];
        let candidate_worker_median =
            sorted_durations(&candidate_worker)[candidate_worker.len() / 2];
        eprintln!(
            "required-Metal TUI result-cache request-to-preview-ready release matrix, 640x360 Sobel; baseline is the exact-byte decoded-source-cache path and still runs a fresh graph/session submit/readback; candidate adds exact result reuse and still reads/hashes the exact source bytes. Request boundary begins before `start_preview` document export and includes export, graph conversion, worker spawn, source metadata/read/hash compare, result-key lookup, and either cache-copy or graph/session submit/readback/finalize; viewer resize/encode excluded. 5 warmups request baseline={warmup_baseline_request:?}, candidate={warmup_candidate_request:?}; 31 counterbalanced request pairs baseline={baseline_request:?}; candidate={candidate_request:?}; request medians={baseline_median:?}/{candidate_median:?}; median request gain={:.1}%; maximum paired hit regression={:.1}%; separate render-worker baseline={baseline_worker:?} median={baseline_worker_median:?}; result-cache hit candidate={candidate_worker:?} median={candidate_worker_median:?}; CPU Sobel oracle max byte error={max_cpu_error} (accepted tolerance ≤2); source-cache metadata={cache_metadata:?}; source read={cache_read:?}; source byte compare={cache_compare:?}; result-cache lookup={result_cache_lookup:?}; result-cache retained bytes={result_cache_bytes:?}; source-cache retained={} / 67108864 bytes; exact pixels+metadata; Metal; transfer counters unavailable",
            request_gain * 100.0,
            maximum_hit_regression * 100.0,
            app.preview_source_cache.lock().unwrap().retained_bytes(),
        );
        assert!(
            request_gain >= 0.05,
            "reject result-cache candidate: request-to-preview median gain is below 5%"
        );
        assert!(
            maximum_hit_regression <= 0.05,
            "reject result-cache candidate: a paired cache-hit sample regressed by more than 5%"
        );
    }

    #[test]
    fn required_metal_tui_preview_lru_reuses_selected_branch_after_a_b_a_switch() {
        if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
            eprintln!("SKIP branched preview LRU contract: run with MOTIONFORGE_REQUIRE_GPU=1");
            return;
        }
        let directory = TestDirectory::new();
        let input_path = directory.path().join("input.png");
        let source = (0..17 * 13)
            .flat_map(|index| {
                let x = index % 17;
                let y = index / 17;
                [
                    (x * 13 + y * 7 + 19) as u8,
                    (x * 5 + y * 17 + 31) as u8,
                    (x * 23 + y * 3 + 11) as u8,
                    255,
                ]
            })
            .collect::<Vec<_>>();
        image::save_buffer(&input_path, &source, 17, 13, image::ColorType::Rgba8).unwrap();
        let (mut app, exposure_node, sobel_node) = branch_preview_test_app_with_input(&input_path);
        let exposure_label = app
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| node.id == exposure_node)
            .unwrap()
            .output_label;
        let sobel_label = app
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| node.id == sobel_node)
            .unwrap()
            .output_label;
        app.preview_result_cache = Arc::new(Mutex::new(PreviewResultCache::with_limits(
            crate::PREVIEW_RESULT_CACHE_LIMIT_BYTES,
            crate::PREVIEW_RESULT_CACHE_LIMIT_ENTRIES,
        )));

        let request = |app: &mut App, node: &NodeId| {
            app.editor
                .select(Some(node.clone()))
                .expect("the selected preview node should remain present");
            app.selected_node = Some(node.clone());
            run_preview_request_with_runner(app, None)
                .unwrap_or_else(|error| panic!("required-Metal preview request failed: {error}"))
                .0
        };
        let exposure_first = request(&mut app, &exposure_node);
        let sobel = request(&mut app, &sobel_node);
        let exposure_again = request(&mut app, &exposure_node);

        assert_eq!(exposure_first.output_label, exposure_label);
        assert_eq!(sobel.output_label, sobel_label);
        assert_eq!(exposure_again.output_label, exposure_label);
        assert_eq!(exposure_first.timings.result_cache_hit, Some(false));
        assert_eq!(sobel.timings.result_cache_hit, Some(false));
        assert_eq!(exposure_again.timings.result_cache_hit, Some(true));
        assert_eq!(exposure_again.pixels, exposure_first.pixels);
        assert_eq!(exposure_again.frame_index, exposure_first.frame_index);
        assert_eq!(
            exposure_again.timestamp_seconds,
            exposure_first.timestamp_seconds
        );
        assert_eq!(exposure_again.timings.session_setup, None);
        assert_eq!(exposure_again.timings.submit_readback, None);

        let expected_exposure =
            motionforge::exposure_rgba8(&source, 17, 13, motionforge::Exposure::new(0.5).unwrap())
                .unwrap();
        let expected_sobel = sobel_rgba8(&source, 17, 13).unwrap();
        for (actual, expected, label) in [
            (
                &exposure_first.pixels,
                &expected_exposure,
                "Exposure branch",
            ),
            (&sobel.pixels, &expected_sobel, "Sobel branch"),
        ] {
            assert_eq!(actual.len(), expected.len(), "{label} output length");
            for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    actual.abs_diff(*expected) <= 2,
                    "{label} byte {index}: GPU={actual}, CPU={expected}, tolerance=2"
                );
            }
        }
    }

    #[test]
    fn required_metal_tui_branch_cache_release_matrix() {
        if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
            eprintln!(
                "SKIP branched preview LRU release matrix: run with MOTIONFORGE_REQUIRE_GPU=1"
            );
            return;
        }
        let directory = TestDirectory::new();
        let input_path = directory.path().join("input.png");
        let source = (0..640 * 360)
            .flat_map(|index| {
                let x = index % 640;
                let y = index / 640;
                [
                    (x * 13 + y * 7 + 19) as u8,
                    (x * 5 + y * 17 + 31) as u8,
                    (x * 23 + y * 3 + 11) as u8,
                    255,
                ]
            })
            .collect::<Vec<_>>();
        image::save_buffer(&input_path, &source, 640, 360, image::ColorType::Rgba8).unwrap();
        let (mut one_entry, one_a, one_b) = branch_preview_test_app_with_input(&input_path);
        let (mut lru, lru_a, lru_b) = branch_preview_test_app_with_input(&input_path);
        one_entry.preview_result_cache = Arc::new(Mutex::new(PreviewResultCache::with_limits(
            crate::PREVIEW_RESULT_CACHE_LIMIT_BYTES,
            1,
        )));
        lru.preview_result_cache = Arc::new(Mutex::new(PreviewResultCache::with_limits(
            crate::PREVIEW_RESULT_CACHE_LIMIT_BYTES,
            crate::PREVIEW_RESULT_CACHE_LIMIT_ENTRIES,
        )));

        let run_triplet = |app: &mut App, a: &NodeId, b: &NodeId| {
            let mut elapsed = Duration::ZERO;
            let mut hits = Vec::with_capacity(3);
            for node in [a, b, a] {
                app.editor.select(Some(node.clone())).unwrap();
                app.selected_node = Some(node.clone());
                let (frame, request_elapsed) = run_preview_request_with_runner(app, None)
                    .unwrap_or_else(|error| {
                        panic!("required Metal branch preview failed: {error}")
                    });
                elapsed += request_elapsed;
                hits.push(frame.timings.result_cache_hit.unwrap_or(false));
                let expected = if node == a {
                    motionforge::exposure_rgba8(
                        &source,
                        640,
                        360,
                        motionforge::Exposure::new(0.5).unwrap(),
                    )
                    .unwrap()
                } else {
                    sobel_rgba8(&source, 640, 360).unwrap()
                };
                assert_eq!(frame.pixels.len(), expected.len());
                for (index, (actual, expected)) in frame.pixels.iter().zip(expected).enumerate() {
                    assert!(
                        actual.abs_diff(expected) <= 2,
                        "branch output byte {index}: GPU={actual}, CPU={expected}, tolerance=2"
                    );
                }
            }
            (elapsed, hits)
        };

        for warmup in 0..5 {
            let (baseline, _) = run_triplet(&mut one_entry, &one_a, &one_b);
            let (candidate, hits) = run_triplet(&mut lru, &lru_a, &lru_b);
            assert!(baseline > Duration::ZERO && candidate > Duration::ZERO);
            assert_eq!(
                hits,
                if warmup == 0 {
                    [false, false, true]
                } else {
                    [true; 3]
                }
            );
        }

        let mut baseline_samples = Vec::with_capacity(31);
        let mut candidate_samples = Vec::with_capacity(31);
        let mut maximum_candidate_ratio = 0.0f64;
        let mut candidate_hits = Vec::with_capacity(31);
        for sample in 0..31 {
            let (baseline, candidate, hits) = if sample % 2 == 0 {
                let (baseline, baseline_hits) = run_triplet(&mut one_entry, &one_a, &one_b);
                assert_eq!(baseline_hits, [true, false, false]);
                let (candidate, hits) = run_triplet(&mut lru, &lru_a, &lru_b);
                (baseline, candidate, hits)
            } else {
                let (candidate, hits) = run_triplet(&mut lru, &lru_a, &lru_b);
                let (baseline, baseline_hits) = run_triplet(&mut one_entry, &one_a, &one_b);
                assert_eq!(baseline_hits, [true, false, false]);
                (baseline, candidate, hits)
            };
            assert_eq!(hits, [true, true, true]);
            maximum_candidate_ratio =
                maximum_candidate_ratio.max(candidate.as_secs_f64() / baseline.as_secs_f64());
            baseline_samples.push(baseline);
            candidate_samples.push(candidate);
            candidate_hits.push(hits);
        }

        let baseline_sorted = sorted_durations(&baseline_samples);
        let candidate_sorted = sorted_durations(&candidate_samples);
        let baseline_median = baseline_sorted[baseline_sorted.len() / 2];
        let candidate_median = candidate_sorted[candidate_sorted.len() / 2];
        let median_gain = 1.0 - candidate_median.as_secs_f64() / baseline_median.as_secs_f64();
        eprintln!(
            "required-Metal TUI branched A→B→A result-cache release matrix, 640x360 Exposure+Sobel; baseline one-entry cache and candidate 64-entry LRU; 5 warmup triplets, 31 counterbalanced triplet pairs; baseline triplets={baseline_samples:?}; candidate triplets={candidate_samples:?}; medians={baseline_median:?}/{candidate_median:?}; candidate median gain={:.1}%; max paired candidate/baseline={maximum_candidate_ratio:.3}; candidate hit pattern={candidate_hits:?}; all GPU pixels checked against independent CPU Exposure/Sobel references (tolerance ≤2); source input reused by exact-byte source caches; Metal; no transfer counters",
            median_gain * 100.0,
        );
        assert!(
            median_gain >= 0.05,
            "branch LRU median gain must be at least 5%"
        );
        assert!(
            maximum_candidate_ratio <= 1.05,
            "a paired branched LRU triplet must not regress by more than 5%"
        );
    }

    fn exposure_app() -> (App, NodeId) {
        let mut editor = EditorState::new(vec![GraphInput {
            label: "plate".into(),
            path: "plate.png".into(),
        }]);
        let node = editor
            .add_node(
                FilterOperation::Exposure(Exposure::new(0.0).unwrap()),
                CanvasPosition { x: 4.0, y: 3.0 },
            )
            .unwrap();
        editor
            .connect(
                EditorSource::ExternalInput("plate".into()),
                ImageInput::new(node.clone()),
            )
            .unwrap();
        editor.select(Some(node.clone())).unwrap();
        (App::new(editor, None, CanvasViewport::default()), node)
    }

    fn rendered_text(app: &mut App) -> String {
        let mut terminal = Terminal::new(TestBackend::new(140, 42)).unwrap();
        terminal.draw(|frame| draw(frame, app)).unwrap();
        terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>()
    }

    fn type_text(app: &mut App, text: &str) {
        for character in text.chars() {
            app.reduce(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE));
        }
    }

    #[test]
    fn blend_controls_adjust_opacity_and_cycle_mode_in_tui() {
        let mut editor = EditorState::new(vec![
            GraphInput {
                label: "base".into(),
                path: "base.png".into(),
            },
            GraphInput {
                label: "foreground".into(),
                path: "foreground.png".into(),
            },
            GraphInput {
                label: "matte".into(),
                path: "matte.png".into(),
            },
        ]);
        let blend = editor
            .add_node(
                FilterOperation::Blend(BlendSettings::new(
                    Blend::new(BlendMode::Normal, 1.0).unwrap(),
                )),
                CanvasPosition { x: 4.0, y: 3.0 },
            )
            .unwrap();
        editor
            .connect(
                EditorSource::ExternalInput("base".into()),
                ImageInput::new(blend.clone()),
            )
            .unwrap();
        editor
            .connect(
                EditorSource::ExternalInput("foreground".into()),
                ImageInput::secondary(blend.clone()),
            )
            .unwrap();
        editor
            .connect(
                EditorSource::ExternalInput("matte".into()),
                ImageInput::matte(blend.clone()),
            )
            .unwrap();
        let mut app = App::new(editor, None, CanvasViewport::default());
        app.selected_node = Some(blend);

        app.reduce(KeyEvent::new(KeyCode::Char('['), KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Char('B'), KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Char('F'), KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Char('A'), KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Char('J'), KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Char('I'), KeyModifiers::NONE));
        let FilterOperation::Blend(config) = app.editor.canvas_nodes()[0].operation else {
            panic!("selected operation should remain Blend");
        };
        assert_eq!(config.config.opacity, 0.95);
        assert_eq!(config.config.mode, BlendMode::Dissolve);
        assert_eq!(config.mask_fit, BlendMaskFit::Cover);
        assert_eq!(config.mask_channel, BlendMaskChannel::Gray);
        assert_eq!((config.mask_x, config.mask_y), (-1, 1));
        let exported = app.editor.export().unwrap();
        assert!(
            exported
                .canonical_text()
                .contains("mask-fit=cover:mask-channel=gray:mask-x=-1:mask-y=1")
        );
    }

    #[test]
    fn restoration_guard_runs_cleanup_after_event_loop_error() {
        let restored = Arc::new(AtomicBool::new(false));
        let result: Result<(), &str> = {
            let restored = Arc::clone(&restored);
            let _guard = RestorationGuard::new(move || {
                restored.store(true, Ordering::SeqCst);
            });
            Err("event read failed")
        };

        assert_eq!(result, Err("event read failed"));
        assert!(restored.load(Ordering::SeqCst));
    }

    #[test]
    fn restoration_guard_runs_cleanup_during_unwinding() {
        let restored = Arc::new(AtomicBool::new(false));
        let result = std::panic::catch_unwind({
            let restored = Arc::clone(&restored);
            std::panic::AssertUnwindSafe(move || {
                let _guard = RestorationGuard::new(move || {
                    restored.store(true, Ordering::SeqCst);
                });
                panic!("simulated terminal event panic");
            })
        });

        assert!(result.is_err());
        assert!(restored.load(Ordering::SeqCst));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn tui_real_pty_restores_terminal_after_panic() {
        use std::process::{Command, Stdio};

        const TEST: &str = "tui::tests::tui_real_pty_restores_terminal_after_panic";
        const CHILD: &str = "MOTIONFORGE_TEST_PANIC_PTY_CHILD";
        const SENTINEL: &str = "motionforge intentional PTY panic diagnostic";
        const ECHO_AND_ICANON: u32 = 0x0108;
        const PENDIN: u32 = 0x2000_0000;

        fn tty_attributes(snapshot: &str) -> (u32, &str, &str) {
            let (first, local_flags) = snapshot.split_once(":lflag=").expect("Darwin stty lflag");
            let (local_flags, rest) = local_flags.split_once(':').expect("remaining tty fields");
            let local_flags = u32::from_str_radix(local_flags, 16).expect("hexadecimal lflag");
            (local_flags, first, rest)
        }

        if std::env::var_os(CHILD).is_some() {
            assert!(io::stdin().is_terminal() && io::stdout().is_terminal());
            with_terminal(false, |terminal, mouse_capture| {
                assert!(mouse_capture, "the test must activate mouse capture");
                terminal.draw(|_| {}).expect("draw to hide the cursor");
                let state = Command::new("/bin/stty")
                    .arg("-g")
                    .stdin(Stdio::inherit())
                    .output()
                    .expect("read the active PTY state");
                assert!(state.status.success(), "active stty failed: {state:?}");
                println!(
                    "\nTUI_TTY_ACTIVE={}",
                    String::from_utf8_lossy(&state.stdout).trim()
                );
                panic!("{SENTINEL}");
            })
            .expect("activate the real TUI terminal");
            unreachable!("the activated terminal test must panic");
        }

        let mut child = Command::new("/usr/bin/script")
            .args([
                "-q",
                "/dev/null",
                "/bin/sh",
                "-c",
                r#"
                    /bin/stty rows 30 columns 100 || exit 20
                    before=$(/bin/stty -g) || exit 21
                    printf '\nTUI_TTY_BEFORE=%s\n' "$before"
                    "$1" --exact "$2" --nocapture
                    test_status=$?
                    after=$(/bin/stty -g) || exit 22
                    printf '\nTUI_TTY_AFTER=%s\nTUI_TEST_EXIT=%s\n' "$after" "$test_status"
                "#,
                "sh",
            ])
            .arg(std::env::current_exe().expect("find the current unit-test executable"))
            .arg(TEST)
            .env(CHILD, "1")
            .env("RUST_BACKTRACE", "0")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start the panic test in a macOS pseudo-terminal");
        let started = Instant::now();
        while child
            .try_wait()
            .expect("poll the panic PTY process")
            .is_none()
        {
            if started.elapsed() >= Duration::from_secs(10) {
                let _ = child.kill();
                let output = child
                    .wait_with_output()
                    .expect("collect timed-out panic trace");
                panic!("panic PTY process timed out: {output:?}");
            }
            thread::sleep(Duration::from_millis(10));
        }
        let output = child
            .wait_with_output()
            .expect("collect the panic PTY trace");
        let transcript = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success(), "PTY harness failed: {output:?}");
        let field = |prefix: &str| {
            transcript
                .lines()
                .find_map(|line| line.trim().strip_prefix(prefix))
                .unwrap_or_else(|| panic!("missing {prefix} in the PTY trace: {transcript}"))
        };
        let (before_flags, before_first, before_rest) = tty_attributes(field("TUI_TTY_BEFORE="));
        let (active_flags, _, _) = tty_attributes(field("TUI_TTY_ACTIVE="));
        let (after_flags, after_first, after_rest) = tty_attributes(field("TUI_TTY_AFTER="));
        assert_eq!(
            before_flags & ECHO_AND_ICANON,
            ECHO_AND_ICANON,
            "test PTY must start with input echo and canonical processing"
        );
        assert_eq!(
            active_flags & ECHO_AND_ICANON,
            0,
            "TUI did not enter raw mode"
        );
        // Darwin can set PENDIN when switching back to canonical input with pending PTY data.
        assert_eq!(
            (after_flags & !PENDIN, after_first, after_rest),
            (before_flags & !PENDIN, before_first, before_rest),
            "tty attributes were not restored"
        );
        assert_eq!(
            field("TUI_TEST_EXIT="),
            "101",
            "the child must exit after panicking"
        );

        let position = |marker: &str| {
            transcript
                .find(marker)
                .unwrap_or_else(|| panic!("missing {marker:?} in the PTY trace: {transcript}"))
        };
        let diagnostic = position(SENTINEL);
        for (enabled, restored) in [
            ("\x1b[?1049h", "\x1b[?1049l"),
            ("\x1b[?1006h", "\x1b[?1006l"),
        ] {
            assert!(position(enabled) < position(restored) && position(restored) < diagnostic);
        }
        assert!(position("\x1b[?25l") < diagnostic);
        assert!(position("\x1b[?25l") < position("\x1b[?25h"));
        assert!(position("\x1b[?25h") < position("TUI_TEST_EXIT="));
    }

    #[test]
    fn canvas_draws_node_ports_and_source_connection() {
        let mut terminal = Terminal::new(TestBackend::new(110, 30)).unwrap();
        let mut app = test_app();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let buffer = terminal.backend().buffer();
        let rendered = buffer
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>();
        assert!(
            rendered.contains("Sobel"),
            "rendered graph omitted node: {rendered}"
        );
        assert!(
            rendered.contains("image: plate"),
            "rendered graph omitted typed input: {rendered}"
        );
        assert!(
            rendered.contains("Sources"),
            "rendered graph omitted source panel: {rendered}"
        );
        assert!(
            rendered.contains("Properties"),
            "rendered graph omitted inspector: {rendered}"
        );
    }

    #[test]
    fn panorama_tui_exposes_late_input_ports_and_routes_their_socket_index() {
        let mut app = test_app();
        app.reduce(KeyEvent::new(KeyCode::Char('P'), KeyModifiers::NONE));
        let panorama = app
            .selected_node
            .clone()
            .expect("Panorama should be selected");
        let nodes = app.editor.canvas_nodes();
        assert!(matches!(&nodes[1].operation, FilterOperation::Panorama(_)));

        for _ in 0..4 {
            app.reduce(KeyEvent::new(KeyCode::Char('+'), KeyModifiers::NONE));
        }
        let panorama_node = app
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| node.id == panorama)
            .unwrap();
        assert_eq!(panorama_node.inputs.len(), 5);
        assert_eq!(app.target_role, 4);
        let socket_area = Rect::new(0, 0, 100, 100);
        let (node_x, node_y) = screen_position(
            panorama_node.position,
            socket_area,
            CanvasViewport::default(),
        );
        let socket = socket_at(
            node_x as u16,
            (node_y + 2 + 4) as u16,
            socket_area,
            CanvasViewport::default(),
            &app.editor,
        );
        assert_eq!(socket, Some((panorama, Socket::Input(4))));

        let mut terminal = Terminal::new(TestBackend::new(110, 30)).unwrap();
        terminal
            .draw(|frame| draw_canvas(frame, &app, Rect::new(0, 0, 110, 30)))
            .unwrap();
        let rendered = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>();
        assert!(
            rendered.contains("image 4"),
            "late Panorama socket was truncated: {rendered}"
        );
    }

    #[test]
    fn multifocus_tui_adds_node_and_routes_late_input_socket() {
        let mut app = test_app();
        app.reduce(KeyEvent::new(KeyCode::Char('M'), KeyModifiers::NONE));
        let node = app
            .selected_node
            .clone()
            .expect("Multifocus should be selected");
        assert!(matches!(
            &app.editor.canvas_nodes()[1].operation,
            FilterOperation::Multifocus(_)
        ));
        for _ in 0..3 {
            app.reduce(KeyEvent::new(KeyCode::Char('+'), KeyModifiers::NONE));
        }
        app.target_role = 4;
        app.selected_source = Some("plate".into());
        app.reduce(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::NONE));
        let projected = app
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|n| n.id == node)
            .unwrap();
        assert_eq!(projected.inputs.len(), 5);
        assert_eq!(
            projected.inputs[4].source,
            Some(EditorSource::ExternalInput("plate".into()))
        );
    }

    #[test]
    fn render_status_draws_known_and_unknown_totals_with_elapsed_time() {
        let mut terminal = Terminal::new(TestBackend::new(110, 30)).unwrap();
        let mut app = test_app();
        app.run_active = true;
        app.run_progress = RenderProgress {
            phase: RenderPhase::Rendering,
            completed_frames: 3,
            total_frames: Some(20),
        };
        app.run_elapsed = Duration::from_millis(1_250);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let known = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>();
        assert!(known.contains("Rendering"));
        assert!(known.contains("3 completed / 20"));
        assert!(known.contains("1.2s"));
        assert!(
            known.contains("15%"),
            "known totals need a percent label: {known}"
        );
        assert!(
            known.contains("2.4 frames/s"),
            "known work should show whole-job throughput: {known}"
        );
        assert!(
            known.contains("ETA"),
            "known incomplete work should estimate remaining time: {known}"
        );

        app.run_progress.total_frames = None;
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let unknown = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>();
        assert!(unknown.contains("3 completed"));
        assert!(!unknown.contains("3 completed /"));
        assert!(
            unknown.contains("Working"),
            "unknown totals need an activity indicator: {unknown}"
        );
        assert!(!unknown.contains('%'));
        assert!(!unknown.contains("ETA"));

        app.run_elapsed = Duration::from_millis(125);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let first_spinner = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>();
        app.run_elapsed = Duration::from_millis(250);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let next_spinner = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>();
        assert_ne!(
            first_spinner, next_spinner,
            "activity indicator should animate"
        );
    }

    #[test]
    fn render_status_clamps_visual_progress_without_clamping_observed_frames() {
        let mut terminal = Terminal::new(TestBackend::new(110, 30)).unwrap();
        let mut app = test_app();
        app.run_active = true;
        app.run_progress = RenderProgress {
            phase: RenderPhase::Rendering,
            completed_frames: 25,
            total_frames: Some(20),
        };
        app.run_elapsed = Duration::from_secs(5);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let rendered = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>();
        assert!(rendered.contains("25 completed / 20"));
        assert!(rendered.contains("100%"));
    }

    #[test]
    fn render_status_treats_zero_total_as_indeterminate() {
        let mut terminal = Terminal::new(TestBackend::new(110, 30)).unwrap();
        let mut app = test_app();
        app.run_active = true;
        app.run_progress = RenderProgress {
            phase: RenderPhase::Rendering,
            completed_frames: 0,
            total_frames: Some(0),
        };
        app.run_elapsed = Duration::from_millis(250);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let rendered = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>();
        assert!(rendered.contains("Working"));
        assert!(!rendered.contains('%'));
        assert!(!rendered.contains("ETA"));
        assert!(rendered.contains("0 completed"));
    }

    #[test]
    fn render_status_marks_completed_runs_full_and_hides_eta() {
        let mut terminal = Terminal::new(TestBackend::new(110, 30)).unwrap();
        let mut app = test_app();
        app.run_progress = RenderProgress {
            phase: RenderPhase::Complete,
            completed_frames: 20,
            total_frames: Some(20),
        };
        app.run_elapsed = Duration::from_secs(4);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let rendered = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>();
        assert!(rendered.contains("100%"));
        assert!(!rendered.contains("ETA"));
    }

    #[test]
    fn render_status_stays_compact_at_narrow_terminal_width() {
        let mut terminal = Terminal::new(TestBackend::new(28, 8)).unwrap();
        let mut app = test_app();
        app.run_active = true;
        app.run_progress = RenderProgress {
            phase: RenderPhase::Rendering,
            completed_frames: 3,
            total_frames: Some(20),
        };
        app.run_elapsed = Duration::from_millis(1_250);
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let rendered = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>();
        assert!(
            rendered.contains("3/20"),
            "compact count should stay visible: {rendered:?}"
        );
        assert!(
            rendered.contains("1.2s"),
            "elapsed time should stay visible: {rendered:?}"
        );
        assert!(
            rendered.contains("15%"),
            "percentage should stay visible: {rendered:?}"
        );
    }

    #[test]
    fn low_progress_does_not_overstate_meter_fill_at_wide_or_compact_widths() {
        let progress = RenderProgress {
            phase: RenderPhase::Rendering,
            completed_frames: 1,
            total_frames: Some(100),
        };
        let wide = format_render_progress(progress, Duration::from_secs(1), true, 108);
        let compact = format_render_progress(progress, Duration::from_secs(1), true, 26);

        assert!(
            wide.contains("[----------] 1%"),
            "wide meter overstated progress: {wide}"
        );
        assert!(
            compact.contains("[---] 1%"),
            "compact meter overstated progress: {compact}"
        );
    }

    #[test]
    fn medium_width_status_falls_back_before_estimates_are_clipped() {
        let progress = RenderProgress {
            phase: RenderPhase::Rendering,
            completed_frames: 3,
            total_frames: Some(20),
        };
        let status = format_render_progress(progress, Duration::from_millis(1250), true, 62);

        assert!(status.chars().count() <= 62, "status is clipped: {status}");
        assert!(
            status.ends_with("1.2s"),
            "elapsed time should stay visible: {status}"
        );
        assert!(
            !status.contains("frames/s"),
            "partial estimates should be omitted: {status}"
        );
        assert!(
            !status.contains("ETA"),
            "partial ETA should be omitted: {status}"
        );
    }

    #[test]
    fn known_progress_hides_estimates_until_rate_is_measurable() {
        let progress = RenderProgress {
            phase: RenderPhase::Rendering,
            completed_frames: 3,
            total_frames: Some(20),
        };
        let zero_elapsed = format_render_progress(progress, Duration::ZERO, true, 108);
        assert!(!zero_elapsed.contains("frames/s"));
        assert!(!zero_elapsed.contains("ETA"));

        let no_completed_frames = format_render_progress(
            RenderProgress {
                completed_frames: 0,
                ..progress
            },
            Duration::from_secs(1),
            true,
            108,
        );
        assert!(!no_completed_frames.contains("frames/s"));
        assert!(!no_completed_frames.contains("ETA"));
    }

    #[test]
    fn preview_timing_summary_distinguishes_measured_and_combined_host_stages() {
        let staged = PreviewTimings {
            input_setup: Some(Duration::from_millis(12)),
            input_sync: Some(Duration::from_millis(2)),
            graph_build: Some(Duration::from_millis(3)),
            session_setup: Some(Duration::from_millis(8)),
            submit_readback: Some(Duration::from_millis(22)),
            output_finalization: Some(Duration::from_millis(1)),
            combined_still_render: None,
            ..PreviewTimings::default()
        };
        let summary = format_preview_timing_summary(
            &staged,
            Duration::from_millis(51),
            Some(Duration::from_millis(55)),
            Some(Duration::from_millis(4)),
        );
        assert!(summary.contains("input 12ms · sync 2ms"), "{summary}");
        assert!(summary.contains("graph 3ms"), "{summary}");
        assert!(summary.contains("session 8ms"), "{summary}");
        assert!(summary.contains("submit/readback 22ms"), "{summary}");
        assert!(summary.contains("output finalization 1ms"), "{summary}");
        assert!(summary.contains("render worker path 51ms"), "{summary}");
        assert!(summary.contains("request→readback 55ms"), "{summary}");
        assert!(
            summary.contains("viewer resize/encode worker 4ms"),
            "{summary}"
        );
        assert!(
            !summary.to_ascii_lowercase().contains("gpu time"),
            "{summary}"
        );

        let still = PreviewTimings {
            input_setup: Some(Duration::from_millis(4)),
            graph_build: Some(Duration::from_millis(1)),
            session_setup: Some(Duration::from_millis(2)),
            submit_readback: Some(Duration::from_millis(25)),
            output_finalization: Some(Duration::from_millis(3)),
            combined_still_render: Some(Duration::from_millis(35)),
            ..PreviewTimings::default()
        };
        let summary = format_preview_timing_summary(
            &still,
            Duration::from_millis(38),
            Some(Duration::from_millis(40)),
            None,
        );
        assert!(summary.contains("still path combined 35ms"), "{summary}");
        assert!(
            summary.contains("input 4ms · graph 1ms · session 2ms"),
            "{summary}"
        );
        assert!(
            summary.contains("submit/readback 25ms · output finalization 3ms"),
            "{summary}"
        );
        assert!(
            summary.contains("viewer resize/encode unavailable"),
            "{summary}"
        );
    }

    #[test]
    fn preview_keeps_ready_image_visible_at_minimum_editor_height() {
        let mut app = test_app();
        app.preview = Some(PreviewFrame {
            output_label: "edges".into(),
            width: 2,
            height: 2,
            frame_index: 0,
            timestamp_seconds: 0.0,
            region: None,
            quality: crate::PreviewQuality::Full,
            pixels: vec![
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
            ],
            elapsed: Duration::from_millis(12),
            timings: PreviewTimings {
                input_setup: Some(Duration::from_millis(2)),
                graph_build: Some(Duration::from_millis(2)),
                session_setup: Some(Duration::from_millis(2)),
                submit_readback: Some(Duration::from_millis(6)),
                ..PreviewTimings::default()
            },
        });
        let mut renderer = PreviewRenderer::new(ratatui_image::picker::Picker::halfblocks());
        renderer
            .set_image(2, 2, app.preview.as_ref().unwrap().pixels.clone())
            .unwrap();
        let mut terminal = Terminal::new(TestBackend::new(28, 8)).unwrap();
        for _ in 0..20 {
            renderer.poll();
            terminal
                .draw(|frame| {
                    renderer.prepare_for_draw(preview_image_area(frame.area()));
                    draw_preview(frame, &app, Some(&mut renderer), frame.area());
                })
                .unwrap();
            if renderer.resize_encode_elapsed().is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        let rendered = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>();
        assert!(
            rendered.contains("Viewer"),
            "viewer heading missing: {rendered:?}"
        );
        assert!(
            rendered.contains("edges"),
            "output metadata missing: {rendered:?}"
        );
        assert!(
            !rendered.contains("Terminal area is too small"),
            "minimum preview layout hid the image: {rendered:?}"
        );
        assert!(
            rendered.contains("▀"),
            "ready image pixels missing: {rendered:?}"
        );
    }

    #[test]
    fn preview_shortcut_requests_the_selected_unsaved_node_output() {
        let mut app = test_app();
        app.reduce(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::NONE));

        assert!(app.preview_requested);
        assert!(app.preview_requested_at.is_some());
        assert!(app.run_requested.is_none());
        assert!(app.message.contains("first synchronized frame"));
    }

    #[test]
    fn rejected_preview_request_does_not_leak_its_timestamp_into_the_next_request() {
        let mut app = test_app();
        let rejected_timestamp = Instant::now() - Duration::from_secs(2);
        app.preview_requested = true;
        app.preview_requested_at = Some(rejected_timestamp);

        reject_preview_request(&mut app, "A selected-output preview is already running");

        assert_eq!(app.preview_requested_at, None);
        app.reduce(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::NONE));

        let next_timestamp = app
            .preview_requested_at
            .expect("new request should capture its own start time");
        assert!(next_timestamp > rejected_timestamp);
    }

    #[test]
    fn report_save_requires_an_explicit_path_and_escape_cancels() {
        let mut app = test_app();
        let graph = app.editor.export().unwrap().into_filter_graph();
        app.run_report = Some(RunReport::new(
            RunStatus::Succeeded,
            1,
            Some(1),
            Duration::from_millis(1),
            GraphSummary::from_filter_graph(&graph),
            None,
        ));
        assert!(app.report_requested.is_none());

        app.reduce(KeyEvent::new(KeyCode::Char('R'), KeyModifiers::NONE));
        assert_eq!(app.modal, Modal::SaveReport(String::new()));
        for character in "/tmp/mforge-report.json".chars() {
            app.reduce(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE));
        }
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(
            app.report_requested,
            Some(PathBuf::from("/tmp/mforge-report.json"))
        );

        let mut cancelled = test_app();
        cancelled.run_report = app.run_report.clone();
        cancelled.reduce(KeyEvent::new(KeyCode::Char('R'), KeyModifiers::NONE));
        cancelled.reduce(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE));
        cancelled.reduce(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert!(cancelled.report_requested.is_none());
        assert_eq!(cancelled.modal, Modal::None);
    }

    #[test]
    fn completed_worker_retains_run_snapshot_and_shows_one_shot_summary() {
        let mut app = test_app();
        let graph = app.editor.export().unwrap().into_filter_graph();
        let cancellation = CancellationToken::new();
        let progress = Arc::new(Mutex::new(RenderProgress {
            phase: RenderPhase::Complete,
            completed_frames: 2,
            total_frames: Some(2),
        }));
        let mut worker = Some(RunWorker {
            cancellation,
            progress,
            started: Instant::now() - Duration::from_millis(1_500),
            graph: GraphSummary::from_filter_graph(&graph),
            handle: Some(thread::spawn(|| RunCompletion {
                outcome: Ok(()),
                measurements: RunMeasurements::default(),
            })),
        });
        let mut quit_after_render = false;
        let deadline = Instant::now() + Duration::from_secs(1);
        while worker
            .as_ref()
            .and_then(|worker| worker.handle.as_ref())
            .is_some_and(|handle| !handle.is_finished())
            && Instant::now() < deadline
        {
            thread::yield_now();
        }
        assert!(
            worker
                .as_ref()
                .and_then(|worker| worker.handle.as_ref())
                .is_some_and(JoinHandle::is_finished),
            "test render worker should finish before refreshing its result"
        );

        refresh_worker(&mut app, &mut worker, &mut quit_after_render);

        let report = app.run_report.as_ref().expect("completed run report");
        assert!(matches!(report.status, RunStatus::Succeeded));
        assert_eq!(report.completed_frames, 2);
        assert_eq!(report.total_frames, Some(2));
        let serialized = serde_json::to_value(report).unwrap();
        assert_eq!(serialized["graph"]["node_count"], 1);
        assert_eq!(
            serialized["graph"]["operations"],
            serde_json::json!(["sobel"])
        );
        assert!(app.message.contains("Render complete"));
        assert!(app.message.contains("2 / 2 frames"));
        assert!(app.message.contains("1.5s"));
    }

    #[test]
    fn cancellation_request_does_not_reclassify_an_execution_error() {
        let mut app = test_app();
        let graph = app.editor.export().unwrap().into_filter_graph();
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let progress = Arc::new(Mutex::new(RenderProgress {
            phase: RenderPhase::Rendering,
            completed_frames: 0,
            total_frames: None,
        }));
        let handle = thread::spawn(|| RunCompletion {
            outcome: Err(IoError::InvalidArgument("injected graph failure".into())),
            measurements: RunMeasurements::default(),
        });
        while !handle.is_finished() {
            thread::yield_now();
        }
        let mut worker = Some(RunWorker {
            cancellation,
            progress,
            started: Instant::now(),
            graph: GraphSummary::from_filter_graph(&graph),
            handle: Some(handle),
        });
        let mut quit_after_render = false;

        refresh_worker(&mut app, &mut worker, &mut quit_after_render);

        let report = app.run_report.as_ref().expect("failed run report");
        assert!(matches!(report.status, RunStatus::Failed));
        assert_eq!(report.error_code, Some(RunErrorCode::Graph));
        assert!(app.message.contains("Render failed"));
        assert!(app.message.contains("injected graph failure"));
    }

    #[test]
    fn graph_edit_clears_visible_preview_and_stale_output() {
        let mut app = test_app();
        let selected = app.selected_node.clone().unwrap();
        app.preview = Some(PreviewFrame {
            output_label: "sobel".into(),
            width: 1,
            height: 1,
            frame_index: 0,
            timestamp_seconds: 0.0,
            region: None,
            quality: crate::PreviewQuality::Full,
            pixels: vec![0, 0, 0, 255],
            elapsed: Duration::ZERO,
            timings: PreviewTimings::default(),
        });
        app.preview_visible = true;
        let before = preview_editor_snapshot(&app.editor);
        app.editor.rename_node(&selected, "edges").unwrap();

        invalidate_preview_after_edit(&mut app, before);

        assert!(app.preview.is_none());
        assert!(!app.preview_visible);
        assert!(app.message.contains("preview cleared"));
    }

    #[test]
    fn viewer_draws_selected_output_metadata_and_escape_returns_to_canvas() {
        let mut app = test_app();
        app.preview = Some(PreviewFrame {
            output_label: "edges".into(),
            width: 17,
            height: 13,
            frame_index: 4,
            timestamp_seconds: 0.16,
            region: None,
            quality: crate::PreviewQuality::Full,
            pixels: Vec::new(),
            elapsed: Duration::from_millis(12),
            timings: PreviewTimings::default(),
        });
        app.preview_visible = true;
        app.preview_request_elapsed = Some(Duration::from_millis(18));
        let mut terminal = Terminal::new(TestBackend::new(110, 30)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let viewer = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>();
        assert!(viewer.contains("Viewer"));
        assert!(
            viewer.contains("edges"),
            "viewer omitted output label: {viewer:?}"
        );
        assert!(
            viewer.contains("17×13"),
            "viewer omitted extent: {viewer:?}"
        );
        assert!(
            viewer.contains("frame 4"),
            "viewer omitted frame: {viewer:?}"
        );
        assert!(
            viewer.contains("request→readback 18ms"),
            "viewer omitted request-to-readback timing: {viewer:?}"
        );
        assert!(
            viewer.contains("render worker path 12ms"),
            "viewer omitted render worker timing: {viewer:?}"
        );

        app.reduce(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));

        assert!(!app.preview_visible);
        assert!(!app.quit);
    }

    #[test]
    fn preview_result_is_discarded_when_graph_changed_while_worker_ran() {
        let mut app = test_app();
        let snapshot = graph_snapshot(&app.editor).unwrap();
        let selected = app.selected_node.clone().unwrap();
        let handle = thread::spawn(|| {
            (
                Ok(PreviewFrame {
                    output_label: "stale".into(),
                    width: 1,
                    height: 1,
                    frame_index: 0,
                    timestamp_seconds: 0.0,
                    region: None,
                    quality: crate::PreviewQuality::Full,
                    pixels: vec![0, 0, 0, 255],
                    elapsed: Duration::ZERO,
                    timings: PreviewTimings::default(),
                }),
                Duration::from_millis(3),
            )
        });
        let mut worker = Some(PreviewWorker {
            graph_snapshot: snapshot,
            animation: AnimationSet::default(),
            selected_node: selected.clone(),
            region: None,
            requested_frame_index: 0,
            quality: PreviewQuality::Full,
            playback_generation: None,
            handle: Some(handle),
            ready: None,
            staged: None,
        });
        let mut renderer = PreviewRenderer::new(ratatui_image::picker::Picker::halfblocks());
        let mut quit_after_preview = false;
        app.editor.rename_node(&selected, "new-output").unwrap();
        while !worker
            .as_ref()
            .and_then(|worker| worker.handle.as_ref())
            .is_some_and(JoinHandle::is_finished)
        {
            thread::yield_now();
        }
        refresh_preview_worker(
            &mut app,
            &mut worker,
            &mut renderer,
            &mut quit_after_preview,
        );

        assert!(worker.is_none());
        assert!(app.preview.is_none());
        assert!(!app.preview_visible);
        assert!(app.message.contains("Preview discarded"));
    }

    #[test]
    fn preview_result_is_discarded_when_selected_node_changes_while_worker_ran() {
        let (editor, nodes) = two_exposure_editor();
        let mut app = App::new(editor, None, CanvasViewport::default());
        app.selected_node = Some(nodes[0].clone());
        let snapshot = graph_snapshot(&app.editor).unwrap();
        let handle = thread::spawn(|| {
            (
                Ok(PreviewFrame {
                    output_label: "first".into(),
                    width: 1,
                    height: 1,
                    frame_index: 0,
                    timestamp_seconds: 0.0,
                    region: None,
                    quality: crate::PreviewQuality::Full,
                    pixels: vec![0, 0, 0, 255],
                    elapsed: Duration::ZERO,
                    timings: PreviewTimings::default(),
                }),
                Duration::from_millis(3),
            )
        });
        let mut worker = Some(PreviewWorker {
            graph_snapshot: snapshot,
            animation: AnimationSet::default(),
            selected_node: nodes[0].clone(),
            region: None,
            requested_frame_index: 0,
            quality: PreviewQuality::Full,
            playback_generation: None,
            handle: Some(handle),
            ready: None,
            staged: None,
        });
        let mut renderer = PreviewRenderer::new(ratatui_image::picker::Picker::halfblocks());
        let mut quit_after_preview = false;
        app.selected_node = Some(nodes[1].clone());
        while !worker
            .as_ref()
            .and_then(|worker| worker.handle.as_ref())
            .is_some_and(JoinHandle::is_finished)
        {
            thread::yield_now();
        }
        refresh_preview_worker(
            &mut app,
            &mut worker,
            &mut renderer,
            &mut quit_after_preview,
        );

        assert!(worker.is_none());
        assert!(app.preview.is_none());
        assert!(!app.preview_visible);
        assert!(app.message.contains("Preview discarded"));
    }

    #[test]
    fn preview_result_is_installed_when_selected_node_is_unchanged() {
        let (editor, nodes) = two_exposure_editor();
        let mut app = App::new(editor, None, CanvasViewport::default());
        app.selected_node = Some(nodes[0].clone());
        app.preview_visible = true;
        let snapshot = graph_snapshot(&app.editor).unwrap();
        let handle = thread::spawn(|| {
            (
                Ok(PreviewFrame {
                    output_label: "first".into(),
                    width: 1,
                    height: 1,
                    frame_index: 0,
                    timestamp_seconds: 0.0,
                    region: None,
                    quality: crate::PreviewQuality::Full,
                    pixels: vec![0, 0, 0, 255],
                    elapsed: Duration::ZERO,
                    timings: PreviewTimings::default(),
                }),
                Duration::from_millis(18),
            )
        });
        let mut worker = Some(PreviewWorker {
            graph_snapshot: snapshot,
            animation: AnimationSet::default(),
            selected_node: nodes[0].clone(),
            region: None,
            requested_frame_index: 0,
            quality: PreviewQuality::Full,
            playback_generation: None,
            handle: Some(handle),
            ready: None,
            staged: None,
        });
        let mut renderer = PreviewRenderer::new(ratatui_image::picker::Picker::halfblocks());
        let mut quit_after_preview = false;
        while !worker
            .as_ref()
            .and_then(|worker| worker.handle.as_ref())
            .is_some_and(JoinHandle::is_finished)
        {
            thread::yield_now();
        }
        refresh_preview_worker(
            &mut app,
            &mut worker,
            &mut renderer,
            &mut quit_after_preview,
        );

        assert!(
            worker
                .as_ref()
                .is_some_and(|worker| worker.staged.is_some())
        );
        assert!(app.preview.is_none());
        let mut terminal = Terminal::new(TestBackend::new(110, 30)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while worker.is_some() && Instant::now() < deadline {
            renderer.poll();
            terminal
                .draw(|frame| draw_with_preview(frame, &mut app, &mut renderer, &mut worker))
                .unwrap();
            thread::sleep(Duration::from_millis(1));
        }
        assert!(worker.is_none());
        assert!(renderer.has_presented_image());
        assert!(app.preview.is_some());
        assert!(app.preview_visible);
        assert_eq!(app.preview_request_elapsed, Some(Duration::from_millis(18)));
        assert!(app.message.contains("Preview ready"));
    }

    #[test]
    fn viewer_next_frame_requests_the_next_preview_ordinal() {
        let mut app = test_app();
        app.preview_visible = true;
        app.preview_frame_index = 4;
        app.reduce(KeyEvent::new(KeyCode::Char(']'), KeyModifiers::NONE));

        assert_eq!(app.preview_frame_index, 5);
        assert!(app.preview_requested);
        assert!(app.preview_requested_at.is_some());
    }

    #[test]
    fn viewer_playback_uses_original_clock_and_rejects_invalid_pts() {
        let starts_at = Instant::now();
        let clock = ViewerPlayback {
            generation: 1,
            starts_at,
            start_pts: 0.5,
        };
        assert_eq!(
            clock.deadline(0.75, 0.5),
            Some(starts_at + Duration::from_millis(250))
        );
        assert_eq!(
            clock.deadline(1.25, 0.75),
            Some(starts_at + Duration::from_millis(750))
        );
        assert_eq!(clock.deadline(0.75, 0.75), None);
        assert_eq!(clock.deadline(0.25, 0.75), None);
        assert_eq!(clock.deadline(f64::NAN, 0.75), None);
        assert_eq!(clock.deadline(f64::INFINITY, 0.75), None);
    }

    #[test]
    fn viewer_playback_canceled_generation_cannot_install_same_ordinal() {
        let mut app = test_app();
        app.preview_visible = true;
        app.preview_frame_index = 4;
        let mut worker = Some(PreviewWorker {
            graph_snapshot: graph_snapshot(&app.editor).unwrap(),
            animation: app.editor.animation_set().clone(),
            selected_node: app.selected_node.clone().unwrap(),
            region: None,
            requested_frame_index: 4,
            quality: PreviewQuality::Full,
            playback_generation: Some(1),
            handle: None,
            ready: Some((
                Ok(PreviewFrame {
                    output_label: "canceled playback".into(),
                    width: 1,
                    height: 1,
                    frame_index: 4,
                    timestamp_seconds: 0.16,
                    region: None,
                    quality: crate::PreviewQuality::Full,
                    pixels: vec![0, 0, 0, 255],
                    elapsed: Duration::ZERO,
                    timings: PreviewTimings::default(),
                }),
                Duration::ZERO,
            )),
            staged: None,
        });
        let mut renderer = PreviewRenderer::new(ratatui_image::picker::Picker::halfblocks());
        refresh_preview_worker(&mut app, &mut worker, &mut renderer, &mut false);
        assert!(worker.is_none());
        assert!(app.preview.is_none());
        assert_eq!(app.preview_frame_index, 4);
    }

    #[test]
    fn viewer_controls_keep_the_presented_ordinal_during_terminal_encoding() {
        for key in [KeyCode::Char(' '), KeyCode::Char('f'), KeyCode::Esc] {
            let mut app = test_app();
            app.preview_visible = true;
            app.preview_frame_index = 5;
            let current = PreviewFrame {
                output_label: "playback".into(),
                width: 2,
                height: 2,
                frame_index: 4,
                timestamp_seconds: 1.0,
                region: None,
                quality: PreviewQuality::Full,
                pixels: Vec::new(),
                elapsed: Duration::ZERO,
                timings: PreviewTimings::default(),
            };
            let next = PreviewFrame {
                frame_index: 5,
                timestamp_seconds: 1.04,
                pixels: [0, 255, 0, 255].repeat(4),
                ..current.clone()
            };
            app.preview = Some(current);
            app.playback = Some(ViewerPlayback {
                generation: 1,
                starts_at: Instant::now() - Duration::from_secs(1),
                start_pts: 1.0,
            });
            let mut worker = Some(PreviewWorker {
                graph_snapshot: graph_snapshot(&app.editor).unwrap(),
                animation: app.editor.animation_set().clone(),
                selected_node: app.selected_node.clone().unwrap(),
                region: None,
                requested_frame_index: 5,
                quality: PreviewQuality::Full,
                playback_generation: Some(1),
                handle: None,
                ready: Some((Ok(next), Duration::ZERO)),
                staged: None,
            });
            let mut renderer = PreviewRenderer::new(ratatui_image::picker::Picker::halfblocks());
            refresh_preview_worker(&mut app, &mut worker, &mut renderer, &mut false);
            assert!(
                worker
                    .as_ref()
                    .is_some_and(|worker| worker.staged.is_some())
            );
            assert_eq!(app.preview.as_ref().unwrap().frame_index, 4);
            let mut terminal = Terminal::new(TestBackend::new(110, 30)).unwrap();
            terminal
                .draw(|frame| draw_with_preview(frame, &mut app, &mut renderer, &mut worker))
                .unwrap();
            app.reduce(KeyEvent::new(key, KeyModifiers::NONE));
            refresh_preview_worker(&mut app, &mut worker, &mut renderer, &mut false);

            assert!(worker.is_none(), "{key:?} must discard the staged frame");
            assert!(app.playback.is_none(), "{key:?} must stop playback");
            assert_eq!(
                app.preview_frame_index, 4,
                "{key:?} must preserve the playhead"
            );
            assert_eq!(app.preview.as_ref().unwrap().frame_index, 4);
            match key {
                KeyCode::Esc => assert!(!app.preview_visible),
                KeyCode::Char('f') => {
                    assert!(app.preview_requested);
                    assert_eq!(app.preview_quality, PreviewQuality::Half);
                }
                _ => assert!(!app.preview_requested),
            }
        }
    }

    #[test]
    fn viewer_playback_space_starts_and_pauses_a_ready_moving_preview() {
        let mut app = test_app();
        app.preview_visible = true;
        app.preview_frame_index = 2;
        app.preview = Some(PreviewFrame {
            output_label: "playback".into(),
            width: 1,
            height: 1,
            frame_index: 2,
            timestamp_seconds: 0.080,
            region: None,
            quality: crate::PreviewQuality::Full,
            pixels: Vec::new(),
            elapsed: Duration::ZERO,
            timings: PreviewTimings::default(),
        });
        app.reduce(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE));
        assert!(app.message.contains("Playing"));
        assert_eq!(app.preview_frame_index, 2);
        app.reduce(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE));
        assert!(app.message.contains("paused"));
        assert_eq!(app.preview_frame_index, 2);
        assert!(!app.preview_requested);
    }

    #[test]
    fn viewer_quality_toggle_stops_playback_and_preserves_the_displayed_ordinal() {
        let mut app = test_app();
        app.preview_visible = true;
        app.preview = Some(PreviewFrame {
            output_label: "playback".into(),
            width: 17,
            height: 13,
            frame_index: 2,
            timestamp_seconds: 0.080,
            region: None,
            quality: PreviewQuality::Full,
            pixels: Vec::new(),
            elapsed: Duration::ZERO,
            timings: PreviewTimings::default(),
        });
        app.toggle_playback(Instant::now());
        app.request_next_playback_frame();
        app.reduce(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::NONE));
        assert!(app.playback.is_none());
        assert!(app.preview_requested);
        assert_eq!(app.preview_frame_index, 2);
        assert_eq!(app.preview_quality, PreviewQuality::Half);
        assert_eq!(app.preview.as_ref().unwrap().quality, PreviewQuality::Full);

        app.reduce(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE));
        assert!(!app.preview_region_armed);
        assert!(app.message.contains("Full quality"));
        app.reduce(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::NONE));
        assert_eq!(app.preview_quality, PreviewQuality::Full);
    }

    #[test]
    fn filter_palette_adds_and_edits_color_settings_with_graph_document_parity() {
        let mut app = test_app();
        let type_entry = |app: &mut App, text: &str| {
            app.reduce(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::CONTROL));
            for character in text.chars() {
                app.reduce(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE));
            }
            app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        };
        app.reduce(KeyEvent::new(KeyCode::Char('N'), KeyModifiers::SHIFT));
        type_entry(&mut app, "gamma=gamma=1.4");
        let selected = app.selected_node.clone().unwrap();
        assert!(matches!(
            app.editor.canvas_nodes().last().unwrap().operation,
            FilterOperation::Gamma(gamma) if gamma.gamma == 1.4
        ));
        let initial = app.editor.export().unwrap();

        app.reduce(KeyEvent::new(KeyCode::Char('i'), KeyModifiers::NONE));
        type_entry(&mut app, "gamma=gamma=0");
        assert_eq!(app.editor.export().unwrap().to_mfg(), initial.to_mfg());
        type_entry(&mut app, "gamma=gamma=2.1");
        let edited = app.editor.export().unwrap();
        assert!(edited.to_mfg().contains("gamma=gamma=2.1"));
        assert_eq!(app.selected_node, Some(selected));
        assert_eq!(edited.node_ids(), initial.node_ids());

        app.reduce(KeyEvent::new(KeyCode::Char('z'), KeyModifiers::CONTROL));
        assert_eq!(app.editor.export().unwrap().to_mfg(), initial.to_mfg());
        app.reduce(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::CONTROL));
        assert_eq!(app.editor.export().unwrap().to_mfg(), edited.to_mfg());
    }

    #[test]
    fn bloom_inspector_applies_validated_settings_and_supports_undo() {
        let mut app = test_app();
        app.reduce(KeyEvent::new(KeyCode::Char('U'), KeyModifiers::SHIFT));
        let before = graph_snapshot(&app.editor).unwrap();
        assert!(before.contains("bloom=radius=8"));
        app.reduce(KeyEvent::new(KeyCode::Char('i'), KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::CONTROL));
        for character in "bloom=radius=4:threshold=0.3".chars() {
            app.reduce(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE));
        }
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(
            graph_snapshot(&app.editor)
                .unwrap()
                .contains("bloom=radius=4")
        );
        app.reduce(KeyEvent::new(KeyCode::Char('z'), KeyModifiers::CONTROL));
        assert_eq!(graph_snapshot(&app.editor), Some(before));
    }

    #[test]
    fn viewer_frame_entry_queues_the_selected_ordinal_and_preserves_roi() {
        let mut app = test_app();
        app.preview_visible = true;
        app.preview_frame_index = 4;
        let region = Roi {
            x: 1,
            y: 2,
            width: 3,
            height: 4,
        };
        app.preview_region = Some(region);
        app.reduce(KeyEvent::new(KeyCode::Char('G'), KeyModifiers::SHIFT));
        assert_ne!(app.modal, Modal::None);
        for digit in "42".chars() {
            app.reduce(KeyEvent::new(KeyCode::Char(digit), KeyModifiers::NONE));
        }
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));

        assert_eq!(app.modal, Modal::None);
        assert_eq!(app.preview_frame_index, 42);
        assert_eq!(app.preview_region, Some(region));
        assert!(app.preview_requested);
        assert!(app.preview_requested_at.is_some());
    }

    #[test]
    fn viewer_frame_entry_rejects_invalid_ordinals_and_escape_preserves_playhead() {
        let mut app = test_app();
        app.preview_visible = true;
        app.preview_frame_index = 4;
        app.reduce(KeyEvent::new(KeyCode::Char('G'), KeyModifiers::SHIFT));
        for character in "18446744073709551616".chars() {
            app.reduce(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE));
        }
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_ne!(app.modal, Modal::None);
        assert!(matches!(
            app.modal,
            Modal::ViewerFrame { invalid: true, .. }
        ));
        let mut terminal = Terminal::new(TestBackend::new(45, 12)).unwrap();
        terminal.draw(|frame| draw(frame, &mut app)).unwrap();
        let rendered: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        assert!(rendered.contains("Invalid ordinal"));
        assert_eq!(app.preview_frame_index, 4);
        assert!(!app.preview_requested);
        app.reduce(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert_eq!(app.modal, Modal::None);
        assert!(app.preview_visible);
        assert_eq!(app.preview_frame_index, 4);
    }

    #[test]
    fn viewer_frame_entry_does_not_truncate_leading_zeros_to_a_valid_ordinal() {
        let mut app = test_app();
        app.preview_visible = true;
        app.preview_frame_index = 4;
        app.reduce(KeyEvent::new(KeyCode::Char('G'), KeyModifiers::SHIFT));
        for digit in "0000000000000000000001".chars() {
            app.reduce(KeyEvent::new(KeyCode::Char(digit), KeyModifiers::NONE));
        }
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(matches!(
            app.modal,
            Modal::ViewerFrame { invalid: true, .. }
        ));
        assert_eq!(app.preview_frame_index, 4);
        assert!(!app.preview_requested);
    }

    #[test]
    fn viewer_animation_edit_invalidates_playhead_and_discards_inflight_result() {
        let mut app = test_app();
        app.reduce(KeyEvent::new(KeyCode::Char('g'), KeyModifiers::NONE));
        let exposure = app.selected_node.clone().unwrap();
        let set_key = |app: &mut App, value| {
            app.editor
                .upsert_exposure_key(
                    &exposure,
                    TimeDomain::FrameIndex,
                    TrackTime::FrameIndex(0),
                    value,
                    Interpolation::Linear,
                )
                .unwrap();
        };
        set_key(&mut app, 0.5);
        let graph = graph_snapshot(&app.editor);
        let mut worker = None;
        start_preview_impl(&mut app, &mut worker, |_, output_label, request, _, _| {
            assert!(request.animation_document.is_some());
            assert!(!request.cache_eligible);
            Ok(PreviewFrame {
                output_label,
                width: 1,
                height: 1,
                frame_index: 0,
                timestamp_seconds: 0.0,
                region: None,
                quality: crate::PreviewQuality::Full,
                pixels: vec![0, 0, 0, 255],
                elapsed: Duration::ZERO,
                timings: PreviewTimings::default(),
            })
        })
        .unwrap();
        let before = preview_editor_snapshot(&app.editor);
        set_key(&mut app, 1.0);
        assert_eq!(graph_snapshot(&app.editor), graph);
        invalidate_preview_after_edit(&mut app, before);
        assert!(!app.preview_visible);
        assert!(app.message.contains("preview cleared"));

        let mut renderer = PreviewRenderer::new(ratatui_image::picker::Picker::halfblocks());
        let mut quit_after_preview = false;
        while !worker
            .as_ref()
            .and_then(|worker| worker.handle.as_ref())
            .is_some_and(JoinHandle::is_finished)
        {
            thread::yield_now();
        }
        refresh_preview_worker(
            &mut app,
            &mut worker,
            &mut renderer,
            &mut quit_after_preview,
        );
        assert!(app.preview.is_none());
        assert!(!app.preview_visible);
        assert!(app.message.contains("discarded"));
    }

    #[test]
    fn preview_result_is_discarded_when_requested_frame_changes_while_worker_ran() {
        let mut app = test_app();
        let snapshot = graph_snapshot(&app.editor).unwrap();
        let selected = app.selected_node.clone().unwrap();
        app.preview_frame_index = 2;
        let handle = thread::spawn(|| {
            (
                Ok(PreviewFrame {
                    output_label: "stale-frame".into(),
                    width: 1,
                    height: 1,
                    frame_index: 1,
                    timestamp_seconds: 0.04,
                    region: None,
                    quality: crate::PreviewQuality::Full,
                    pixels: vec![0, 0, 0, 255],
                    elapsed: Duration::ZERO,
                    timings: PreviewTimings::default(),
                }),
                Duration::from_millis(3),
            )
        });
        let mut worker = Some(PreviewWorker {
            graph_snapshot: snapshot,
            animation: AnimationSet::default(),
            selected_node: selected,
            region: None,
            requested_frame_index: 1,
            quality: PreviewQuality::Full,
            playback_generation: None,
            handle: Some(handle),
            ready: None,
            staged: None,
        });
        let mut renderer = PreviewRenderer::new(ratatui_image::picker::Picker::halfblocks());
        let mut quit_after_preview = false;
        while !worker
            .as_ref()
            .and_then(|worker| worker.handle.as_ref())
            .is_some_and(JoinHandle::is_finished)
        {
            thread::yield_now();
        }
        refresh_preview_worker(
            &mut app,
            &mut worker,
            &mut renderer,
            &mut quit_after_preview,
        );

        assert!(worker.is_none());
        assert!(app.preview.is_none());
        assert!(!app.preview_visible);
        assert!(app.message.contains("Preview discarded"));
    }

    #[test]
    fn keyboard_connection_reducer_uses_editor_commands_and_is_undoable() {
        let input = GraphInput {
            label: "plate".into(),
            path: "plate.png".into(),
        };
        let mut editor = EditorState::new(vec![input]);
        let first = editor
            .add_node(FilterOperation::Sobel, CanvasPosition { x: 4.0, y: 3.0 })
            .unwrap();
        editor
            .connect(
                EditorSource::ExternalInput("plate".into()),
                ImageInput::new(first.clone()),
            )
            .unwrap();
        let second = editor
            .add_node(FilterOperation::Sobel, CanvasPosition { x: 40.0, y: 3.0 })
            .unwrap();
        let mut app = App::new(editor, None, CanvasViewport::default());
        app.selected_node = Some(first);
        app.reduce(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::NONE));
        app.selected_node = Some(second.clone());
        app.reduce(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::NONE));
        assert_eq!(
            app.editor.canvas_nodes()[1].inputs[0].source,
            Some(EditorSource::NodeOutput(
                app.editor.canvas_nodes()[0].id.clone()
            ))
        );
        app.history(false);
        assert_eq!(app.editor.canvas_nodes()[1].inputs[0].source, None);
    }

    #[test]
    fn source_selection_shortcut_adds_a_connected_branch() {
        let mut app = test_app();
        app.selected_node = None;
        app.reduce(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE));
        app.add_operation(FilterOperation::Sobel);
        let nodes = app.editor.canvas_nodes();
        assert_eq!(nodes.len(), 2);
        assert_eq!(
            nodes[1].inputs[0].source,
            Some(EditorSource::ExternalInput("plate".into()))
        );
    }

    #[test]
    fn mouse_cable_drag_connects_and_reconnects_image_inputs() {
        let mut app = test_app();
        let first = app.editor.canvas_nodes()[0].id.clone();
        let second = app
            .editor
            .add_node(FilterOperation::Sobel, CanvasPosition { x: 40.0, y: 3.0 })
            .unwrap();
        app.editor
            .connect(
                EditorSource::ExternalInput("plate".into()),
                ImageInput::new(second.clone()),
            )
            .unwrap();
        let third = app
            .editor
            .add_node(FilterOperation::Sobel, CanvasPosition { x: 76.0, y: 3.0 })
            .unwrap();
        let canvas = canvas_area(Rect::new(0, 0, 110, 30));
        let view = CanvasViewport::default();
        let (out_x, out_y) = screen_position(app.editor.canvas_nodes()[0].position, canvas, view);
        app.apply_mouse(
            MouseEventKind::Down(MouseButton::Left),
            (out_x + i32::from(NODE_WIDTH) - 1) as u16,
            (out_y + 2) as u16,
            Rect::new(0, 0, 110, 30),
        );
        let (in_x, in_y) = screen_position(app.editor.canvas_nodes()[2].position, canvas, view);
        app.apply_mouse(
            MouseEventKind::Up(MouseButton::Left),
            in_x as u16,
            (in_y + 2) as u16,
            Rect::new(0, 0, 110, 30),
        );
        assert_eq!(
            app.editor.canvas_nodes()[2].inputs[0].source,
            Some(EditorSource::NodeOutput(first.clone()))
        );

        let (second_x, second_y) =
            screen_position(app.editor.canvas_nodes()[1].position, canvas, view);
        app.apply_mouse(
            MouseEventKind::Down(MouseButton::Left),
            (second_x + i32::from(NODE_WIDTH) - 1) as u16,
            (second_y + 2) as u16,
            Rect::new(0, 0, 110, 30),
        );
        let (target_x, target_y) =
            screen_position(app.editor.canvas_nodes()[2].position, canvas, view);
        app.apply_mouse(
            MouseEventKind::Up(MouseButton::Left),
            target_x as u16,
            (target_y + 2) as u16,
            Rect::new(0, 0, 110, 30),
        );
        assert_eq!(
            app.editor.canvas_nodes()[2].inputs[0].source,
            Some(EditorSource::NodeOutput(second))
        );
        assert_eq!(app.editor.canvas_nodes()[2].id, third);
    }

    #[test]
    fn mouse_cable_selection_disconnects_exact_input_and_supports_undo_redo() {
        let mut app = test_app();
        let source = app.editor.canvas_nodes()[0].id.clone();
        let source_position = app.editor.canvas_nodes()[0].position;
        let target = app
            .editor
            .add_node(
                FilterOperation::Sobel,
                CanvasPosition {
                    x: source_position.x + 50.0,
                    y: source_position.y + 12.0,
                },
            )
            .unwrap();
        app.editor
            .connect(
                EditorSource::NodeOutput(source.clone()),
                ImageInput::new(target.clone()),
            )
            .unwrap();
        let adjacent = app
            .editor
            .add_node(
                FilterOperation::Sobel,
                CanvasPosition {
                    x: source_position.x + 90.0,
                    y: source_position.y + 20.0,
                },
            )
            .unwrap();
        app.editor
            .connect(
                EditorSource::ExternalInput("plate".into()),
                ImageInput::new(adjacent.clone()),
            )
            .unwrap();

        let canvas = canvas_area(Rect::new(0, 0, 110, 30));
        app.viewport
            .set(source_position.x - 3.0, source_position.y - 2.0, 1.1)
            .unwrap();
        let (source_x, source_y) = screen_position(source_position, canvas, app.viewport);
        let target_position = app
            .editor
            .canvas_nodes()
            .into_iter()
            .find(|node| node.id == target)
            .unwrap()
            .position;
        let (target_x, _target_y) = screen_position(target_position, canvas, app.viewport);
        let cable_x = (source_x + i32::from(NODE_WIDTH) - 1 + target_x - 1) / 2;
        let cable_y = source_y + 5;
        app.apply_mouse(
            MouseEventKind::Down(MouseButton::Left),
            cable_x as u16,
            cable_y as u16,
            Rect::new(0, 0, 110, 30),
        );
        assert_eq!(
            app.selected_cable,
            Some(ImageInput::indexed(target.clone(), 0))
        );
        assert_eq!(app.selected_node, Some(target.clone()));
        let draw_area = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Length(22),
                Constraint::Min(28),
                Constraint::Length(28),
            ])
            .split(Rect::new(0, 0, 110, 30))[1];
        let mut terminal = Terminal::new(TestBackend::new(110, 30)).unwrap();
        terminal
            .draw(|frame| draw_canvas(frame, &app, draw_area))
            .unwrap();
        assert_eq!(
            terminal
                .backend()
                .buffer()
                .cell((cable_x as u16, cable_y as u16))
                .unwrap()
                .fg,
            Color::Yellow,
            "selected cable should be visibly highlighted"
        );

        app.reduce(KeyEvent::new(KeyCode::Delete, KeyModifiers::NONE));
        let inputs = app.editor.canvas_nodes();
        assert_eq!(inputs[1].inputs[0].source, None);
        assert_eq!(
            inputs[2].inputs[0].source,
            Some(EditorSource::ExternalInput("plate".into()))
        );
        app.reduce(KeyEvent::new(KeyCode::Char('z'), KeyModifiers::CONTROL));
        assert_eq!(
            app.editor.canvas_nodes()[1].inputs[0].source,
            Some(EditorSource::NodeOutput(source))
        );
        app.reduce(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::CONTROL));
        assert_eq!(app.editor.canvas_nodes()[1].inputs[0].source, None);
        assert_eq!(
            app.editor.canvas_nodes()[2].inputs[0].source,
            Some(EditorSource::ExternalInput("plate".into()))
        );
    }

    #[test]
    fn operation_menu_reports_save_controls_and_quit() {
        let mut app = test_app();
        app.reduce(KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE));
        assert!(app.quit);
    }

    #[test]
    fn rename_action_changes_output_label_and_keeps_node_identity() {
        let mut app = test_app();
        let node = app.editor.canvas_nodes()[0].id.clone();
        app.selected_node = Some(node.clone());
        app.reduce(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::CONTROL));
        app.reduce(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        let renamed = app.editor.canvas_nodes().remove(0);
        assert_eq!(renamed.id, node);
        assert_eq!(renamed.output_label, "ed");
    }

    #[test]
    fn keyframes_view_lists_existing_exposure_keys_and_rejects_other_nodes() {
        let (mut app, node) = exposure_app();
        app.editor
            .upsert_exposure_key(
                &node,
                crate::keyframes::TimeDomain::PresentationTimeNs,
                crate::keyframes::TrackTime::PresentationTimeNs(500_000_000),
                0.75,
                crate::keyframes::Interpolation::Linear,
            )
            .unwrap();

        app.reduce(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE));
        let rendered = rendered_text(&mut app);
        assert!(
            rendered.contains("Keyframes"),
            "k should open a visible key list for the selected Exposure node:\n{rendered}"
        );
        assert!(
            rendered.contains("500ms") || rendered.contains("0.5s"),
            "the list should show the explicitly authored key time:\n{rendered}"
        );

        let mut other = test_app();
        other.reduce(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE));
        assert!(
            !other.keyframes_visible,
            "k must not open keyframes for a node without an animated parameter"
        );
        assert!(
            other.message.contains("Exposure") && other.message.contains("Lens Flare"),
            "unsupported selection should name the node types with keyframe support"
        );
    }

    #[test]
    fn keyframe_add_edit_delete_commit_and_escape_are_transactional() {
        let (mut app, node) = exposure_app();
        let empty_animation = app.editor.animation_set().to_json().unwrap();

        app.reduce(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
        type_text(&mut app, "0.5s=0.5:linear");
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        let first_key = app.editor.animation_set().to_json().unwrap();
        assert_ne!(
            first_key, empty_animation,
            "Enter should commit a valid key edit"
        );

        app.reduce(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::CONTROL));
        type_text(&mut app, "0.5s=1.25:smooth");
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        let edited_key = app.editor.animation_set().to_json().unwrap();
        assert_ne!(edited_key, first_key, "e should edit the selected key");
        assert!(
            edited_key.contains("smooth"),
            "the editor should change the track-level interpolation"
        );

        app.reduce(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
        type_text(&mut app, "not-a-time=NaN:linear");
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(
            app.editor.animation_set().to_json().unwrap(),
            edited_key,
            "invalid time/value must not change the animation state"
        );

        app.reduce(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
        type_text(&mut app, "1s=2.0:linear");
        app.reduce(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert_eq!(
            app.editor.animation_set().to_json().unwrap(),
            edited_key,
            "Escape must cancel without changing the track"
        );

        app.selected_node = Some(node);
        app.reduce(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE));
        assert_eq!(
            app.editor.animation_set().to_json().unwrap(),
            empty_animation,
            "d should remove the selected key"
        );
    }

    #[test]
    fn editing_a_key_prefills_its_time_value_and_track_interpolation() {
        let (mut app, node) = exposure_app();
        app.editor
            .upsert_exposure_key(
                &node,
                crate::keyframes::TimeDomain::PresentationTimeNs,
                crate::keyframes::TrackTime::PresentationTimeNs(500_000_000),
                0.75,
                crate::keyframes::Interpolation::Hold,
            )
            .unwrap();
        app.reduce(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE));

        app.reduce(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE));

        let Modal::KeyframeEntry(value) = &app.modal else {
            panic!("e should open the key editor");
        };
        assert_eq!(
            value, "0.5s=0.75:hold",
            "the selected key's time, value, and track interpolation should be visible for editing"
        );
    }

    #[test]
    fn adding_a_key_at_the_end_keeps_selection_on_an_existing_row() {
        let (mut app, _) = exposure_app();
        let node = app.selected_node.clone().unwrap();
        app.editor
            .upsert_exposure_key(
                &node,
                crate::keyframes::TimeDomain::PresentationTimeNs,
                crate::keyframes::TrackTime::PresentationTimeNs(500_000_000),
                0.5,
                crate::keyframes::Interpolation::Linear,
            )
            .unwrap();
        app.reduce(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
        type_text(&mut app, "1s=1.0:linear");

        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));

        let key_count = app.selected_keyframes().unwrap().keys().len();
        assert_eq!(key_count, 2, "the new unique key should be added");
        assert_eq!(
            app.keyframe_selection, 1,
            "the selected row must remain within the key list after adding its final key"
        );
    }

    #[test]
    fn keyframe_editor_input_is_bounded() {
        let (mut app, _) = exposure_app();
        app.reduce(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
        type_text(&mut app, &"9".repeat(1024));

        assert!(
            format!("{:?}", app.modal).len() < 256,
            "keyframe input should stop growing after its documented bound"
        );
    }

    #[test]
    fn saving_edited_animation_atomically_preserves_other_tracks_and_node_ids() {
        let directory = TestDirectory::new();
        let graph_path = directory.path().join("scene.mfg");
        let animation_path = directory.path().join("scene.mfg.anim.json");
        let (mut editor, node_ids) = two_exposure_editor();
        let initial_graph = editor.export().unwrap().to_mfg();
        let sidecar = two_track_sidecar(&node_ids);
        fs::write(&animation_path, &sidecar).unwrap();
        let animation = crate::keyframes::AnimationSet::parse(Some(&sidecar), &[]).unwrap();
        editor
            .load_animation_set(animation)
            .expect("existing tracks should validate against the stable graph IDs");
        editor
            .rename_node(&node_ids[0], "renamed-first")
            .expect("changing an output label should preserve the node identity");
        editor
            .upsert_exposure_key(
                &node_ids[0],
                crate::keyframes::TimeDomain::PresentationTimeNs,
                crate::keyframes::TrackTime::PresentationTimeNs(0),
                1.5,
                crate::keyframes::Interpolation::Linear,
            )
            .expect("the first Exposure key should be editable");

        let mut app = App::new(editor, Some(graph_path.clone()), CanvasViewport::default());
        app.save();
        let first_save = fs::read_to_string(&animation_path)
            .expect("save should atomically replace the existing animation sidecar");
        let serialized: serde_json::Value = serde_json::from_str(&first_save).unwrap();
        let tracks = serialized["tracks"].as_array().unwrap();
        assert_eq!(tracks.len(), 2, "unrelated tracks must be preserved");
        let first_track = tracks
            .iter()
            .find(|track| track["node_id"] == node_ids[0].as_str())
            .unwrap();
        let second_track = tracks
            .iter()
            .find(|track| track["node_id"] == node_ids[1].as_str())
            .unwrap();
        assert_eq!(first_track["keys"][0]["value"], 1.5);
        assert_eq!(second_track["keys"][0]["value"], 0.25);
        let saved_graph = fs::read_to_string(&graph_path).unwrap();
        let reopened = GraphDocument::from_mfg(&saved_graph, &["base=base.png".into()], &[])
            .expect("saved graph should reload");
        assert_eq!(reopened.node_ids(), node_ids);
        assert_ne!(
            initial_graph, saved_graph,
            "the graph should be saved normally"
        );

        app.save();
        assert_eq!(
            fs::read_to_string(&animation_path).unwrap(),
            first_save,
            "serializing unchanged animation state should be deterministic"
        );
    }

    #[test]
    fn tui_keyframe_edit_save_reload_and_render_matches_cpu_oracle() {
        use motionforge::algorithms::exposure_rgba8;
        use motionforge::io::{
            FrameEnvelope, FramePayload, FrameSequence, FrameSink, FrameStream, FrameWriter, Input,
            PackedImage, PixelFormat,
        };
        use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace};

        let directory = TestDirectory::new();
        let input_pattern = directory.path().join("source-%03d.png");
        let input_path = directory.path().join("source-001.png");
        let graph_path = directory.path().join("scene.mfg");
        let output_pattern = directory.path().join("rendered/frame-%03d.png");
        let width = 17;
        let height = 13;
        let pixels = (0..width * height)
            .flat_map(|index| {
                let value = (index * 37 % 251) as u8;
                [value, value.wrapping_add(53), value.wrapping_add(109), 255]
            })
            .collect::<Vec<_>>();
        let frame = FrameEnvelope::new(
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
        let mut writer = FrameWriter::open(Output::Sequence {
            pattern: input_pattern,
            format: SequenceFormat::Png,
            frame_rate: FrameRate::new(25, 1).unwrap(),
            start_number: 1,
        })
        .unwrap();
        writer.write_envelope(&frame).unwrap();
        writer.finish().unwrap();
        assert!(
            input_path.is_file(),
            "still input fixture should be written"
        );

        let graph = crate::filtergraph::parse(
            &[format!("plate=still:{}", input_path.display())],
            "[plate]exposure=stops=0[out]",
            crate::filtergraph::Syntax::Ffmpeg,
            &["[out]".into()],
            false,
        )
        .unwrap();
        let document = GraphDocument::from_filter_graph(graph);
        let node_ids = document.node_ids().to_vec();
        assert_eq!(node_ids.len(), 1);
        let mut editor = EditorState::from_document(document);
        editor.select(Some(node_ids[0].clone())).unwrap();
        let mut app = App::new(editor, Some(graph_path.clone()), CanvasViewport::default());

        app.reduce(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
        type_text(&mut app, "0frame=0.5:linear");
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        let edited_animation = app.editor.animation_set().clone();
        assert_eq!(edited_animation.tracks().len(), 1);
        app.save();
        assert!(graph_path.is_file(), "the authored graph should be saved");
        let sidecar_path = animation_path_for_graph(&graph_path);
        assert!(
            sidecar_path.is_file(),
            "the companion sidecar should be saved"
        );

        let saved_graph = fs::read_to_string(&graph_path).unwrap();
        let reopened_document = GraphDocument::from_mfg(
            &saved_graph,
            &[format!("plate=still:{}", input_path.display())],
            &[],
        )
        .expect("saved graph should reload with the invocation source binding");
        let reopened_node_ids = reopened_document.node_ids().to_vec();
        assert_eq!(
            reopened_node_ids, node_ids,
            "stable node identity must survive reload"
        );
        let sidecar = fs::read_to_string(&sidecar_path).unwrap();
        let reopened_animation =
            AnimationSet::parse(Some(&sidecar), &[]).expect("saved sidecar should reload");
        assert_eq!(reopened_animation, edited_animation);

        crate::run_tui_graph(
            reopened_document.into_filter_graph(),
            Output::Sequence {
                pattern: output_pattern.clone(),
                format: SequenceFormat::Png,
                frame_rate: FrameRate::new(25, 1).unwrap(),
                start_number: 1,
            },
            CancellationToken::new(),
            Some((reopened_node_ids, reopened_animation)),
            |_| {},
        )
        .expect("reloaded graph and sidecar should render through the TUI graph runner");

        let mut output = FrameSequence::open_with_format(
            Input::sequence(&output_pattern, FrameRate::new(25, 1).unwrap(), 1),
            PixelFormat::Rgba8,
            None,
        )
        .unwrap();
        let rendered = output.next_envelope().unwrap().unwrap();
        let actual = rendered.packed().unwrap().pixels.clone();
        let expected = exposure_rgba8(&pixels, width, height, Exposure::new(0.5).unwrap()).unwrap();
        assert_eq!((rendered.index, rendered.pts_seconds), (0, 0.0));
        assert!(output.next_envelope().unwrap().is_none());
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                actual.abs_diff(*expected) <= 1,
                "saved TUI keyframe output byte {index}: GPU={actual}, CPU={expected}, tolerance=1"
            );
            if index % 4 == 3 {
                assert_eq!(
                    actual, expected,
                    "Exposure must preserve alpha at byte {index}"
                );
            }
        }
        assert!(
            output_pattern.with_file_name("frame-001.png").is_file(),
            "rendered sequence artifact should be published"
        );
    }

    #[test]
    fn save_as_writes_unchanged_default_animation_to_new_graph_companion() {
        let directory = TestDirectory::new();
        let old_graph_path = directory.path().join("old.mfg");
        let new_graph_path = directory.path().join("new.mfg");
        let new_animation_path = animation_path_for_graph(&new_graph_path);
        let (mut editor, node_ids) = two_exposure_editor();
        let sidecar = two_track_sidecar(&node_ids);
        let animation = crate::keyframes::AnimationSet::parse(Some(&sidecar), &[]).unwrap();
        editor.load_animation_set(animation.clone()).unwrap();
        let mut app = App::new(editor, Some(old_graph_path), CanvasViewport::default());
        app.saved_animation = animation;
        app.modal = Modal::SaveAs(new_graph_path.to_string_lossy().into_owned());

        app.finish_modal();

        assert!(
            new_graph_path.exists(),
            "Save As should write the new graph"
        );
        let saved_animation = fs::read_to_string(&new_animation_path).expect(
            "the unchanged default sidecar should follow Save As to the new graph companion",
        );
        let parsed = crate::keyframes::AnimationSet::parse(Some(&saved_animation), &[]).unwrap();
        assert_eq!(parsed, *app.editor.animation_set());
    }

    #[test]
    fn save_as_keeps_an_explicit_animation_path_fixed() {
        let directory = TestDirectory::new();
        let new_graph_path = directory.path().join("new.mfg");
        let new_animation_path = animation_path_for_graph(&new_graph_path);
        let explicit_animation_path = directory.path().join("custom.anim.json");
        let (mut editor, node_ids) = two_exposure_editor();
        let sidecar = two_track_sidecar(&node_ids);
        let animation = crate::keyframes::AnimationSet::parse(Some(&sidecar), &[]).unwrap();
        editor.load_animation_set(animation).unwrap();
        editor
            .upsert_exposure_key(
                &node_ids[0],
                crate::keyframes::TimeDomain::PresentationTimeNs,
                crate::keyframes::TrackTime::PresentationTimeNs(1_000_000_000),
                1.5,
                crate::keyframes::Interpolation::Linear,
            )
            .unwrap();
        let mut app = App::new(editor, None, CanvasViewport::default());
        app.animation_path = Some(explicit_animation_path.clone());
        app.modal = Modal::SaveAs(new_graph_path.to_string_lossy().into_owned());

        app.finish_modal();

        assert!(
            new_graph_path.exists(),
            "Save As should write the new graph"
        );
        assert!(
            explicit_animation_path.exists(),
            "an explicitly configured animation path should receive the sidecar"
        );
        assert!(
            !new_animation_path.exists(),
            "Save As must not replace an explicitly configured sidecar path"
        );
    }

    #[test]
    fn animation_save_failure_reports_that_the_graph_was_saved() {
        let directory = TestDirectory::new();
        let graph_path = directory.path().join("scene.mfg");
        let (mut editor, node_ids) = two_exposure_editor();
        let sidecar = two_track_sidecar(&node_ids);
        editor
            .load_animation_set(crate::keyframes::AnimationSet::parse(Some(&sidecar), &[]).unwrap())
            .unwrap();
        let mut app = App::new(editor, Some(graph_path.clone()), CanvasViewport::default());
        app.animation_path = Some(directory.path().join("missing/scene.mfg.anim.json"));

        app.save();

        assert!(
            graph_path.exists(),
            "the graph file should save before the sidecar error"
        );
        let message = app.message.to_lowercase();
        assert!(
            message.contains("graph saved"),
            "partial status should state that the graph was saved: {}",
            app.message
        );
        assert!(
            message.contains("animation")
                && (message.contains("not saved")
                    || message.contains("failed")
                    || message.contains("could not")),
            "partial status should state that animation saving failed: {}",
            app.message
        );
    }
}
