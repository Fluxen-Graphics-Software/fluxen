use std::{ffi::OsString, path::PathBuf};

use clap::{Args, Parser, Subcommand};
use motionforge::algorithms::GaussianBlur;

pub(crate) use crate::graph_args::{GraphCli, GraphOptions, normalize_graph_option_tokens};

fn parse_blur(value: &str) -> Result<GaussianBlur, String> {
    let (radius, sigma) = value
        .split_once(',')
        .ok_or_else(|| "blur must be RADIUS,SIGMA".to_owned())?;
    if sigma.contains(',') {
        return Err("blur must be RADIUS,SIGMA".into());
    }
    let radius = radius
        .parse()
        .map_err(|_| "blur radius must be a u32".to_owned())?;
    let sigma = sigma
        .parse()
        .map_err(|_| "blur sigma must be a number".to_owned())?;
    GaussianBlur::new(radius, sigma).map_err(|error| error.to_string())
}

/// Command-line interface definition for MotionForge.
#[derive(Debug, Parser)]
#[command(
    name = "mforge",
    version,
    about = "GPU-accelerated temporal video processing"
)]
pub struct Cli {
    /// Selected input mode and its processing options.
    #[command(subcommand)]
    pub command: Command,
    /// Optional root-level graph options, intentionally not global to subcommands.
    #[command(flatten)]
    pub graph: GraphOptions,
}

/// Returns whether command-line tokens select the root filtergraph interface.
pub fn has_graph_options(arguments: &[OsString]) -> bool {
    scan_graph_options(arguments).0
}

/// Returns whether the invocation starts with an existing media/listing subcommand.
pub fn has_subcommand(arguments: &[OsString]) -> bool {
    matches!(
        arguments.get(1).and_then(|argument| argument.to_str()),
        Some(
            "tui"
                | "video"
                | "sequence"
                | "exr"
                | "filters"
                | "object-marker"
                | "process"
                | "blend"
                | "multifocus"
                | "panorama"
        )
    )
}

fn scan_graph_options(arguments: &[OsString]) -> (bool, bool) {
    let mut has_graph_option = false;
    let mut after_options = false;
    let mut value_follows = false;
    for argument in arguments.iter().skip(1) {
        if after_options {
            continue;
        }
        let token = argument.to_str();
        if value_follows {
            value_follows = false;
            continue;
        }
        if token == Some("--") {
            after_options = true;
            continue;
        }
        if matches!(
            token,
            Some(
                "-i" | "--input"
                    | "--input-policy"
                    | "-vf"
                    | "--vf"
                    | "-filter-complex"
                    | "--filter-complex"
                    | "--filter-complex-file"
                    | "--filter-syntax"
                    | "-map"
                    | "--map"
                    | "--animation"
                    | "--keyframe"
                    | "--print-graph"
                    | "--dry-run"
                    | "--report"
                    | "--vfr"
                    | "--audio"
                    | "--audio-input"
                    | "--audio-mix"
                    | "--explain"
                    | "--explain-format"
            )
        ) {
            has_graph_option = true;
        }
        value_follows = matches!(
            token,
            Some(
                "-i" | "--input"
                    | "--input-policy"
                    | "-vf"
                    | "--vf"
                    | "-filter-complex"
                    | "--filter-complex"
                    | "--filter-complex-file"
                    | "--filter-syntax"
                    | "-map"
                    | "--map"
                    | "--animation"
                    | "--keyframe"
                    | "-r"
                    | "--fps"
                    | "-o"
                    | "--output"
                    | "--report"
                    | "--progress"
                    | "--blur"
                    | "--audio"
                    | "--audio-input"
                    | "--audio-mix"
                    | "--explain-format"
                    | "--layer"
                    | "--channels"
            )
        );
    }
    (has_graph_option, after_options)
}

/// Terminal image protocol requested by the Viewer host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum TerminalImageProtocol {
    HalfBlock,
    Auto,
    Kitty,
    Sixel,
    Iterm2,
}

/// Supported media input modes.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Apply a filter chain to one image, numbered sequence, or video.
    Process(ProcessArgs),
    /// Composite a foreground over a base with an optional alpha matte.
    Blend(BlendArgs),
    /// Combine an ordered stack of two or more still images.
    Multifocus(MultifocusArgs),
    /// Register still captures onto a fixed panorama canvas.
    Panorama(PanoramaArgs),
    /// Open the interactive graph canvas without initializing a GPU.
    Tui {
        /// Optional saved graph document to edit.
        graph: Option<PathBuf>,
        /// Invocation-local media input as LABEL=PATH or a bare path; repeatable.
        #[arg(short = 'i', long = "input", value_name = "INPUT", action = clap::ArgAction::Append)]
        inputs: Vec<String>,
        /// Load and edit a versioned Exposure animation sidecar.
        #[arg(long = "animation", value_name = "PATH")]
        animation: Option<PathBuf>,
        /// Disable mouse capture and use keyboard canvas controls.
        #[arg(long)]
        no_mouse: bool,
        /// Viewer image protocol. Auto uses terminal environment hints.
        #[arg(long, value_enum, default_value = "half-block")]
        image_protocol: TerminalImageProtocol,
    },
    /// List filters or inspect one filter's contract.
    Filters {
        /// Optional filter name to inspect.
        filter: Option<String>,
        /// Catalogue output format.
        #[arg(long, value_name = "FORMAT", default_value = "text", value_parser = ["text", "json"])]
        format: String,
        /// Include known operations that lack an executable CLI contract.
        #[arg(long)]
        all: bool,
    },
    /// Segment one still image and write its typed label and optional contour artifacts.
    ObjectMarker {
        #[command(flatten)]
        progress_options: crate::headless_progress::ProgressOptions,
        /// Replace existing regular artifacts after successful rendering.
        #[arg(long)]
        overwrite: bool,
        /// Still image to segment.
        #[arg(short = 'i', long = "input", value_name = "PATH")]
        input: PathBuf,
        /// Required typed label artifact destination (.mflabel).
        #[arg(long, value_name = "PATH")]
        labels: PathBuf,
        /// Optional ordered contour JSON destination.
        #[arg(long, value_name = "PATH")]
        contours: Option<PathBuf>,
        /// Foreground threshold in 0..=255.
        #[arg(long, value_name = "VALUE", default_value_t = motionforge::graph::ObjectMarkerConfig::default().threshold)]
        threshold: u8,
    },
    /// Decode a video file and write a processed video.
    Video {
        #[command(flatten)]
        progress_options: crate::headless_progress::ProgressOptions,
        /// Replace an existing regular video after successful encoding.
        #[arg(long)]
        overwrite: bool,
        /// Input video path.
        input: PathBuf,
        /// Raw-frame cache stem.
        cache_stem: PathBuf,
        /// Output video path.
        #[arg(short, long)]
        output: PathBuf,
        /// Effect options.
        #[command(flatten)]
        effects: EffectArgs,
    },
    /// Decode an image sequence and write a processed image sequence.
    Sequence {
        #[command(flatten)]
        progress_options: crate::headless_progress::ProgressOptions,
        /// Replace regular frames emitted by the current render.
        #[arg(long)]
        overwrite: bool,
        /// Input pattern, such as `frames/frame_%05d.png`.
        pattern: PathBuf,
        /// Input frame rate, such as `24/1`, or `auto` to use the demuxer default.
        fps: String,
        /// First input frame number.
        start_number: u32,
        /// Raw-frame cache stem.
        cache_stem: PathBuf,
        /// Output pattern, such as `out/frame_%05d.png`.
        #[arg(short, long)]
        output: PathBuf,
        /// Effect options.
        #[command(flatten)]
        effects: EffectArgs,
    },
    /// Run typed ONNX inference on the CPU.
    #[cfg(feature = "onnx")]
    Onnx {
        #[command(subcommand)]
        command: crate::onnx_cli::OnnxCommand,
    },
    /// Process typed scientific data on the CPU.
    #[cfg(feature = "scientific")]
    Scientific {
        #[command(subcommand)]
        command: crate::scientific_cli::ScientificCommand,
    },
    /// Read and write a flat EXR document while validating a selected GPU plane.
    Exr {
        /// Input EXR document.
        input: PathBuf,
        /// Layer to select for validation.
        #[arg(long)]
        layer: String,
        /// Comma-separated channels to select, for example `R,G,B`.
        #[arg(long)]
        channels: String,
        /// Output EXR document.
        #[arg(short, long)]
        output: PathBuf,
        /// Copy selected native Half/Float scalar channels through the graph.
        #[arg(long)]
        scalar_copy: bool,
        /// Effect options. Only the float-capable blur path is supported for EXR.
        #[command(flatten)]
        effects: EffectArgs,
    },
}

/// Single-input filter chain options.
#[derive(Debug, Args)]
pub struct ProcessArgs {
    #[command(flatten)]
    pub(crate) progress_options: crate::headless_progress::ProgressOptions,
    /// Replace an existing regular output after successful rendering.
    #[arg(long)]
    pub(crate) overwrite: bool,
    /// Source path or numbered image pattern.
    #[arg(short, long, value_name = "SOURCE")]
    pub input: PathBuf,
    /// FFmpeg-style chain with implicit input and output labels.
    #[arg(long = "vf", value_name = "FILTERS")]
    pub filters: String,
    /// Frame rate for a numbered image source.
    #[arg(short = 'r', long, default_value = "25/1", value_name = "RATE")]
    pub fps: String,
    /// Destination path or numbered PNG pattern.
    #[arg(short, long, value_name = "PATH")]
    pub output: PathBuf,
}

/// Blend source, compositing and output options.
#[derive(Debug, Args)]
pub struct BlendArgs {
    #[command(flatten)]
    pub(crate) progress_options: crate::headless_progress::ProgressOptions,
    /// Replace an existing regular output after successful rendering.
    #[arg(long)]
    pub(crate) overwrite: bool,
    /// Base source, which determines output extent and timing.
    #[arg(long, value_name = "SOURCE")]
    pub base: PathBuf,
    /// Foreground source.
    #[arg(long, value_name = "SOURCE")]
    pub foreground: PathBuf,
    /// Optional matte source for foreground coverage.
    #[arg(long, value_name = "SOURCE")]
    pub mask: Option<PathBuf>,
    /// Standalone blend mode. Run `mforge filters blend` for details.
    #[arg(long, default_value = "normal")]
    pub mode: String,
    /// Foreground opacity from 0 to 1.
    #[arg(long, default_value_t = 1.0)]
    pub opacity: f32,
    /// Fit the matte to the base. The default is centered contain.
    #[arg(long, requires = "mask", value_parser = ["native", "contain", "cover", "stretch"])]
    pub mask_fit: Option<String>,
    /// Use alpha coverage (default), red-channel gray coverage, or exact labels.
    #[arg(long, requires = "mask", value_parser = ["alpha", "gray", "labels"])]
    pub mask_channel: Option<String>,
    /// Select one exact class when the matte channel is labels.
    #[arg(long, requires_all = ["mask", "mask_channel"])]
    pub mask_label: Option<u32>,
    /// Horizontal matte offset in output pixels.
    #[arg(long, requires = "mask", allow_negative_numbers = true)]
    pub mask_x: Option<i32>,
    /// Vertical matte offset in output pixels.
    #[arg(long, requires = "mask", allow_negative_numbers = true)]
    pub mask_y: Option<i32>,
    /// Frame rate for numbered image sources.
    #[arg(short = 'r', long, default_value = "25/1", value_name = "RATE")]
    pub fps: String,
    /// Destination path or numbered PNG pattern.
    #[arg(short, long, value_name = "PATH")]
    pub output: PathBuf,
}

/// Multifocus capture and rendering options.
#[derive(Debug, Args)]
pub struct MultifocusArgs {
    #[command(flatten)]
    pub(crate) progress_options: crate::headless_progress::ProgressOptions,
    /// Replace an existing regular output after successful rendering.
    #[arg(long)]
    pub(crate) overwrite: bool,
    /// Still capture in stack order, or one contiguous numbered image pattern starting at 1.
    #[arg(short, long, required = true, value_name = "IMAGE_OR_PATTERN")]
    pub input: Vec<PathBuf>,
    /// Maximum iterations for alignment.
    #[arg(long, default_value_t = crate::filtergraph::MultifocusSettings::default().iterations)]
    pub iterations: usize,
    /// Crop to the common valid region.
    #[arg(long, action = clap::ArgAction::Set, default_value_t = crate::filtergraph::MultifocusSettings::default().automatic_crop)]
    pub auto_crop: bool,
    /// Fractional inset applied to the automatic crop.
    #[arg(long, default_value_t = crate::filtergraph::MultifocusSettings::default().crop_inset)]
    pub crop_inset: f32,
    /// Number of levels in the focus pyramid.
    #[arg(long, default_value_t = crate::filtergraph::MultifocusSettings::default().levels)]
    pub levels: u32,
    /// Sharpening strength after fusion.
    #[arg(long, default_value_t = crate::filtergraph::MultifocusSettings::default().sharpness)]
    pub sharpness: f32,
    /// Enhance local contrast after fusion.
    #[arg(long)]
    pub enhance_contrast: bool,
    /// Destination PNG path or numbered PNG pattern.
    #[arg(short, long, value_name = "PATH")]
    pub output: PathBuf,
}

/// Panorama capture and fixed canvas options.
#[derive(Debug, Args)]
pub struct PanoramaArgs {
    #[command(flatten)]
    pub(crate) progress_options: crate::headless_progress::ProgressOptions,
    /// Replace an existing regular output after successful rendering.
    #[arg(long)]
    pub(crate) overwrite: bool,
    /// Still capture. Repeat to add captures.
    #[arg(short, long, required = true, value_name = "IMAGE")]
    pub input: Vec<PathBuf>,
    /// Canvas width in pixels.
    #[arg(long)]
    pub width: u32,
    /// Canvas height in pixels.
    #[arg(long)]
    pub height: u32,
    /// Horizontal world origin of the canvas in pixels.
    #[arg(long, default_value_t = 0, allow_negative_numbers = true)]
    pub origin_x: i32,
    /// Vertical world origin of the canvas in pixels.
    #[arg(long, default_value_t = 0, allow_negative_numbers = true)]
    pub origin_y: i32,
    /// Feather width in pixels.
    #[arg(long, default_value_t = 48)]
    pub feather: u32,
    /// Destination PNG path or numbered PNG pattern.
    #[arg(short, long, value_name = "PATH")]
    pub output: PathBuf,
}

/// Effects accepted by the first CLI vertical slice.
#[derive(Debug, Args)]
pub struct EffectArgs {
    /// Apply a Sobel gradient.
    #[arg(long)]
    pub sobel: bool,
    /// Apply Gaussian blur using `RADIUS,SIGMA`.
    #[arg(long, value_name = "RADIUS,SIGMA", value_parser = parse_blur)]
    pub blur: Option<GaussianBlur>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tui_controls_accept_keyboard_only_and_explicit_image_protocol() {
        for protocol in ["half-block", "kitty", "sixel", "iterm2", "auto"] {
            assert!(
                Cli::try_parse_from(["mforge", "tui", "--no-mouse", "--image-protocol", protocol])
                    .is_ok()
            );
        }
        assert!(Cli::try_parse_from(["mforge", "tui", "--image-protocol", "unknown"]).is_err());
    }

    #[test]
    fn subcommand_output_flags_do_not_select_root_filtergraph_mode() {
        let arguments = [
            "mforge",
            "sequence",
            "frames-%03d.png",
            "24/1",
            "1",
            "cache/stem",
            "--output",
            "out-%03d.png",
            "--blur",
            "3,1.2",
        ]
        .into_iter()
        .map(OsString::from)
        .collect::<Vec<_>>();

        assert!(has_subcommand(&arguments));
        assert!(!has_graph_options(&arguments));
    }

    #[test]
    fn tui_accepts_an_explicit_animation_sidecar_path() {
        let cli = Cli::try_parse_from([
            "mforge",
            "tui",
            "shot.mfg",
            "--animation",
            "shot.animation.mfg.anim.json",
        ])
        .expect("TUI should accept an explicit animation sidecar");

        match cli.command {
            Command::Tui { animation, .. } => assert_eq!(
                animation.as_deref(),
                Some(std::path::Path::new("shot.animation.mfg.anim.json"))
            ),
            _ => panic!("expected TUI command"),
        }
    }

    #[test]
    fn parses_sequence_output_and_effects() {
        let cli = Cli::try_parse_from([
            "motionforge",
            "sequence",
            "before/%03d.png",
            "24/1",
            "1",
            "cache/stem",
            "--output",
            "after/%03d.png",
            "--sobel",
            "--blur",
            "2,1.2",
        ])
        .unwrap();

        let Command::Sequence {
            output, effects, ..
        } = cli.command
        else {
            panic!("expected sequence command");
        };
        assert_eq!(output, PathBuf::from("after/%03d.png"));
        assert!(effects.sobel);
        assert_eq!(
            effects.blur,
            Some(motionforge::algorithms::GaussianBlur::new(2, 1.2).unwrap())
        );
    }

    #[test]
    fn requires_an_output_path() {
        let result = Cli::try_parse_from(["motionforge", "video", "input.mkv", "cache/stem"]);
        assert!(result.is_err());
    }

    #[test]
    fn parses_exr_plane_selection() {
        let cli = Cli::try_parse_from([
            "motionforge",
            "exr",
            "input.exr",
            "--layer",
            "beauty",
            "--channels",
            "R,G,B",
            "--output",
            "output.exr",
            "--blur",
            "2,1.2",
        ])
        .unwrap();

        assert!(
            matches!(cli.command, Command::Exr { effects, .. } if effects.blur == Some(motionforge::algorithms::GaussianBlur::new(2, 1.2).unwrap()))
        );
    }

    #[test]
    fn filter_complex_file_selects_graph_mode_and_accepts_invocation_bindings() {
        let arguments = [
            "mforge",
            "--filter-complex-file",
            "graphs/main.mfg",
            "-i",
            "base=frame_%04d.png",
            "-o",
            "out_%04d.png",
        ]
        .into_iter()
        .map(OsString::from)
        .collect::<Vec<_>>();
        assert!(has_graph_options(&arguments));
        let parsed = GraphCli::try_parse_from(normalize_graph_option_tokens(arguments)).unwrap();
        assert_eq!(
            parsed.options.filter_complex_file,
            Some(PathBuf::from("graphs/main.mfg"))
        );
        assert_eq!(parsed.options.inputs, ["base=frame_%04d.png"]);
    }

    #[test]
    fn rejects_invalid_blur_settings_during_argument_parsing() {
        let result = Cli::try_parse_from([
            "motionforge",
            "sequence",
            "before/%03d.png",
            "24/1",
            "1",
            "cache/stem",
            "--output",
            "after/%03d.png",
            "--blur",
            "2,0",
        ]);

        assert!(result.is_err());
    }
}
