//! Command-line graph options shared by both executable entry points.

use std::{ffi::OsString, path::PathBuf};

use clap::{Args, Parser};

/// Root-level arguments for syntax-only filtergraph inspection.
#[derive(Debug, Args)]
pub struct GraphOptions {
    #[command(flatten)]
    pub(crate) progress_options: crate::headless_progress::ProgressOptions,
    /// Use LABEL=PATH or let the CLI assign a label to a bare PATH.
    #[arg(short = 'i', long = "input", value_name = "INPUT", action = clap::ArgAction::Append)]
    pub inputs: Vec<String>,
    /// Per-secondary video boundary policy as LABEL=clear|hold|loop|trim; repeatable.
    #[arg(long = "input-policy", value_name = "LABEL=POLICY", action = clap::ArgAction::Append)]
    pub input_policies: Vec<String>,
    /// Single-input filter chain using implicit input and output labels.
    #[arg(long = "vf", value_name = "FILTERS", conflicts_with = "filter_complex")]
    pub video_filter: Option<String>,
    /// Named filtergraph expression.
    #[arg(
        long = "filter-complex",
        value_name = "GRAPH",
        conflicts_with = "video_filter"
    )]
    pub filter_complex: Option<String>,
    /// Load a versioned graph document or migrate a legacy filtergraph text file.
    #[arg(long = "filter-complex-file", value_name = "PATH", conflicts_with_all = ["video_filter", "filter_complex"])]
    pub filter_complex_file: Option<PathBuf>,
    /// Filtergraph syntax dialect. Inline and legacy graphs default to ffmpeg.
    #[arg(long = "filter-syntax", value_name = "DIALECT")]
    pub filter_syntax: Option<String>,
    /// Frame rate used to interpret numbered image-sequence inputs; ignored for video inputs.
    #[arg(short = 'r', long = "fps", value_name = "RATE", default_value = "25/1")]
    pub input_frame_rate: String,
    /// Select a filtergraph output label. Repeat to select multiple outputs.
    #[arg(long = "map", value_name = "[LABEL]", action = clap::ArgAction::Append)]
    pub maps: Vec<String>,
    /// Output path paired with the corresponding -map, in order. Repeat for each mapped output.
    #[arg(short = 'o', long = "output", value_name = "PATH", action = clap::ArgAction::Append)]
    pub outputs: Vec<PathBuf>,
    /// Replace an existing regular output file after successful rendering.
    #[arg(long, conflicts_with_all = ["print_graph", "explain"])]
    pub overwrite: bool,
    /// Write a sanitized JSON render report to a new file.
    #[arg(long, value_name = "FILE", conflicts_with_all = ["print_graph", "explain"])]
    pub report: Option<PathBuf>,
    /// Suppress audio in all mapped video outputs. The default copies it from the primary video.
    #[arg(long, value_parser = ["none"], conflicts_with_all = ["audio_input", "audio_mix"], value_name = "POLICY")]
    pub audio: Option<String>,
    /// Copy audio from the named input into each mapped video.
    #[arg(long, conflicts_with = "audio_mix", value_name = "LABEL")]
    pub audio_input: Option<String>,
    /// Mix matching PCM audio tracks from two or more named video inputs at equal gain.
    #[arg(long, value_name = "LABEL[,LABEL...]")]
    pub audio_mix: Option<String>,
    /// Preserve native VFR timestamps in each FFV1 Matroska video. Numbered PNGs keep frame order.
    #[arg(long, conflicts_with = "print_graph")]
    pub vfr: bool,
    /// Inspect real input descriptors and the selected logical plan without starting a GPU.
    #[arg(long, visible_alias = "dry-run", conflicts_with = "print_graph")]
    pub explain: bool,
    /// Output format for graph inspection.
    #[arg(long, requires = "explain", value_parser = ["text", "json"], default_value = "text")]
    pub explain_format: String,
    /// Parse and validate the graph, then print its canonical form without processing media.
    #[arg(long = "print-graph")]
    pub print_graph: bool,
    /// Load versioned animation tracks keyed by stable graph node IDs.
    #[arg(long = "animation", value_name = "PATH")]
    pub animation: Option<PathBuf>,
    /// Add one key as NODE_ID:PARAM_ID@TIME=VALUE[:MODE]; inline tracks replace matching sidecar tracks.
    #[arg(long = "keyframe", value_name = "NODE:PARAM@TIME=VALUE[:MODE]", action = clap::ArgAction::Append)]
    pub keyframes: Vec<String>,
}

/// Argument parser for filtergraph-only invocations.
#[derive(Debug, Parser)]
#[command(
    name = "mforge",
    about = "Parse and validate a MotionForge filtergraph"
)]
pub struct GraphCli {
    #[command(flatten)]
    pub options: GraphOptions,
}

/// Normalizes only the agreed single-dash FFmpeg-style option tokens before Clap parsing.
pub fn normalize_graph_option_tokens(arguments: Vec<OsString>) -> Vec<OsString> {
    let mut normalized = Vec::with_capacity(arguments.len());
    let mut after_options = false;
    let mut value_follows = false;

    for argument in arguments {
        if after_options {
            normalized.push(argument);
            continue;
        }
        let token = argument.to_str();
        if value_follows {
            value_follows = false;
            normalized.push(argument);
            continue;
        }
        if token == Some("--") {
            after_options = true;
            normalized.push(argument);
            continue;
        }
        let replacement = match token {
            Some("-vf") => Some("--vf"),
            Some("-filter-complex") => Some("--filter-complex"),
            Some("-map") => Some("--map"),
            Some("-o") => Some("--output"),
            _ => None,
        };
        if let Some(replacement) = replacement {
            normalized.push(OsString::from(replacement));
            value_follows = true;
            continue;
        }
        value_follows = matches!(
            token,
            Some(
                "-i" | "--input"
                    | "--input-policy"
                    | "--vf"
                    | "--filter-complex"
                    | "--filter-complex-file"
                    | "--filter-syntax"
                    | "--map"
                    | "--animation"
                    | "--keyframe"
                    | "-o"
                    | "--output"
                    | "--report"
                    | "--progress"
            )
        );
        normalized.push(argument);
    }
    normalized
}
