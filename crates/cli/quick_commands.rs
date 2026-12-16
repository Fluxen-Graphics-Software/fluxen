//! Convenience commands that lower to the same filtergraph runner as explicit graphs.

use std::{
    collections::BTreeMap,
    ffi::OsString,
    path::{Path, PathBuf},
};

use clap::Parser;
use motionforge::io::{Error, FrameRate, FrameRateSpec, Result};

use crate::{
    RunControl,
    args::{
        BlendArgs, Cli, Command, MultifocusArgs, PanoramaArgs, ProcessArgs,
        normalize_graph_option_tokens,
    },
    filtergraph::{self, FilterGraph, Syntax},
    graph_contains_object_marker, graph_output,
    headless_progress::{HeadlessProgress, ProgressOptions},
    is_supported_still_path, numbered_sequence_pattern, parse_frame_rate,
    prepare_graph_file_replacements, render_with_replacements, run_graph_with_control,
    still_image_path,
};

const DEFAULT_FRAME_RATE: &str = "25/1";

/// Reports whether the invocation starts with a convenience graph command.
pub(crate) fn matches(arguments: &[OsString]) -> bool {
    matches!(
        arguments.get(1).and_then(|argument| argument.to_str()),
        Some("process" | "blend" | "multifocus" | "panorama")
    )
}

/// Parses and executes one convenience command through the production graph runner.
pub(crate) fn run(arguments: Vec<OsString>) -> Result<()> {
    let arguments = if arguments.get(1).and_then(|argument| argument.to_str()) == Some("process") {
        normalize_graph_option_tokens(arguments)
    } else {
        arguments
    };
    match Cli::parse_from(arguments).command {
        Command::Process(args) => process(args),
        Command::Blend(args) => blend(args),
        Command::Multifocus(args) => multifocus(args),
        Command::Panorama(args) => panorama(args),
        _ => unreachable!("quick command dispatch checks the subcommand token"),
    }
}

fn process(args: ProcessArgs) -> Result<()> {
    let inputs = [source_binding("input", &args.input)?];
    let graph = parse_graph(&inputs, &args.filters, true)?;
    if graph_contains_object_marker(&graph) {
        return Err(Error::InvalidArgument(
            "process produces a single image stream; use object-marker or an explicit graph for typed outputs".into(),
        ));
    }
    render(
        graph,
        &args.output,
        &args.fps,
        args.overwrite,
        &args.progress_options,
    )
}

fn blend(args: BlendArgs) -> Result<()> {
    // Validate the token before writing it into graph syntax; the filtergraph validates the mode.
    if args.mode.is_empty()
        || !args
            .mode
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte == b'-')
    {
        return Err(Error::InvalidArgument(format!(
            "unsupported blend mode {:?}",
            args.mode
        )));
    }
    let mut inputs = vec![
        source_binding("base", &args.base)?,
        source_binding("foreground", &args.foreground)?,
    ];
    if let Some(mask) = &args.mask {
        if args.mask_channel.as_deref() == Some("labels") {
            let path = input_path_text(mask)?;
            let path = path.strip_prefix("labels:").unwrap_or(path);
            inputs.push(format!("mask=labels:{path}"));
        } else {
            inputs.push(source_binding("mask", mask)?);
        }
    }
    let ports = if args.mask.is_some() {
        "[base][foreground][mask]"
    } else {
        "[base][foreground]"
    };
    let mut expression = format!("{ports}blend=mode={}:opacity={}", args.mode, args.opacity);
    if let Some(fit) = args.mask_fit {
        expression.push_str(&format!(":mask-fit={fit}"));
    }
    if let Some(channel) = args.mask_channel {
        expression.push_str(&format!(":mask-channel={channel}"));
    }
    if let Some(label) = args.mask_label {
        expression.push_str(&format!(":mask-label={label}"));
    }
    if let Some(x) = args.mask_x {
        expression.push_str(&format!(":mask-x={x}"));
    }
    if let Some(y) = args.mask_y {
        expression.push_str(&format!(":mask-y={y}"));
    }
    expression.push_str("[out]");
    render(
        parse_graph(&inputs, &expression, false)?,
        &args.output,
        &args.fps,
        args.overwrite,
        &args.progress_options,
    )
}

fn multifocus(args: MultifocusArgs) -> Result<()> {
    let paths = if let [path] = args.input.as_slice()
        && let source = input_path_text(path)?
        && still_image_path(source).is_none()
        && source.contains('%')
    {
        numbered_capture_stack(source)?
    } else {
        args.input
    };
    if paths.len() < 2 {
        return Err(Error::InvalidArgument(
            "multifocus requires at least two still input images (-i), including in a numbered stack".into(),
        ));
    }
    let (inputs, ports) = still_stack(&paths, "multifocus")?;
    let expression = format!(
        "{ports}multifocus=iterations={}:auto-crop={}:crop-inset={}:levels={}:sharpness={}:enhance-contrast={}[out]",
        args.iterations,
        args.auto_crop,
        args.crop_inset,
        args.levels,
        args.sharpness,
        args.enhance_contrast
    );
    render(
        parse_graph(&inputs, &expression, false)?,
        &args.output,
        DEFAULT_FRAME_RATE,
        args.overwrite,
        &args.progress_options,
    )
}

fn numbered_capture_stack(source: &str) -> Result<Vec<PathBuf>> {
    if !is_supported_still_path(source) {
        return Err(Error::InvalidArgument(format!(
            "multifocus requires a numbered still image pattern, got {source:?}"
        )));
    }
    let pattern = numbered_sequence_pattern(source)?;
    let mut captures = BTreeMap::new();
    for entry in std::fs::read_dir(pattern.directory)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(digits) = name.to_str().and_then(|name| pattern.index_text(name)) else {
            continue;
        };
        let Ok(index) = digits.parse::<usize>() else {
            continue;
        };
        if index > 0
            && digits.len() >= pattern.width
            && format!("{index:0width$}", width = pattern.width) == digits
            && entry.path().is_file()
        {
            captures.insert(index, entry.path());
        }
    }
    for (expected, actual) in (1..).zip(captures.keys().copied()) {
        if expected != actual {
            return Err(Error::InvalidArgument(format!(
                "multifocus numbered stack is missing capture {expected} in {source:?}"
            )));
        }
    }
    Ok(captures.into_values().collect())
}

fn panorama(args: PanoramaArgs) -> Result<()> {
    let (inputs, ports) = still_stack(&args.input, "panorama")?;
    let expression = format!(
        "{ports}panorama=width={}:height={}:origin-x={}:origin-y={}:feather={}[out]",
        args.width, args.height, args.origin_x, args.origin_y, args.feather
    );
    render(
        parse_graph(&inputs, &expression, false)?,
        &args.output,
        DEFAULT_FRAME_RATE,
        args.overwrite,
        &args.progress_options,
    )
}

fn still_stack(paths: &[std::path::PathBuf], operation: &str) -> Result<(Vec<String>, String)> {
    use std::fmt::Write as _;

    let mut inputs = Vec::with_capacity(paths.len());
    let mut ports = String::new();
    for (index, path) in paths.iter().enumerate() {
        let source = input_path_text(path)?;
        let explicit_still = still_image_path(source);
        let path = explicit_still.unwrap_or(source);
        if (explicit_still.is_none() && path.contains('%')) || !is_supported_still_path(path) {
            return Err(Error::InvalidArgument(format!(
                "{operation} requires still image inputs; unsupported source {path:?}"
            )));
        }
        let label = format!("capture{}", index + 1);
        write!(ports, "[{label}]").expect("writing into a String should succeed");
        inputs.push(format!("{label}=still:{path}"));
    }
    Ok((inputs, ports))
}

fn input_path_text(path: &Path) -> Result<&str> {
    path.to_str().ok_or_else(|| {
        Error::InvalidArgument(format!(
            "graph input path must be valid UTF-8: {}",
            path.display()
        ))
    })
}

fn source_binding(label: &str, path: &Path) -> Result<String> {
    let path = input_path_text(path)?;
    if still_image_path(path).is_none() && !path.contains('%') && is_supported_still_path(path) {
        Ok(format!("{label}=still:{path}"))
    } else {
        Ok(format!("{label}={path}"))
    }
}

fn parse_graph(inputs: &[String], expression: &str, implicit_io: bool) -> Result<FilterGraph> {
    filtergraph::parse(
        inputs,
        expression,
        Syntax::Ffmpeg,
        &["[out]".into()],
        implicit_io,
    )
    .map_err(|error| Error::InvalidArgument(error.to_string()))
}

fn render(
    graph: FilterGraph,
    path: &Path,
    rate: &str,
    overwrite: bool,
    options: &ProgressOptions,
) -> Result<()> {
    let frame_rate = if graph
        .inputs
        .iter()
        .any(|input| still_image_path(&input.path).is_none() && input.path.contains('%'))
        && let FrameRateSpec::Constant(rate) = parse_frame_rate(rate)?
    {
        rate
    } else {
        FrameRate::new(25, 1)?
    };
    let mut output = graph_output(path, frame_rate, 1)?;
    let replacements = if overwrite {
        prepare_graph_file_replacements(&graph, &[], vec![&mut output])?
    } else {
        Vec::new()
    };
    let mut progress = HeadlessProgress::new(options);
    render_with_replacements(
        replacements,
        &mut |snapshot| progress.emit(snapshot),
        |report| {
            run_graph_with_control(
                graph,
                rate,
                output,
                None,
                None,
                RunControl {
                    cancellation: None,
                    report,
                    measurements: None,
                    frame_range: None,
                    staged_output: true,
                    input_policies: &[],
                    audio: crate::AudioRoute::Primary,
                },
                None,
            )
        },
    )
}
