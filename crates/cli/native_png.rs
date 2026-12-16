//! Internal still worker. Its standalone build uses no FFmpeg media feature.

use std::{
    collections::HashSet,
    env,
    ffi::{OsStr, OsString},
    fmt, fs, io,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
};

use clap::Parser;
use motionforge::{
    GraphOutputValue, GraphSession,
    algorithms::BlendMode,
    graph::{GraphOutputs, GraphSessionInput, OutputBinding, OutputResource},
    prelude::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
    },
};

mod artifact_file;
mod categorical_matte;
#[allow(dead_code)]
mod filter_catalogue;
#[allow(dead_code)]
mod filtergraph;
#[allow(dead_code)]
mod graph_args;
#[allow(dead_code)]
mod graph_build;
#[allow(dead_code)]
mod graph_document;
mod graph_request;
mod headless_progress;
mod panorama_output;
mod preview_proxy;
#[allow(dead_code)]
mod preview_roi;

use headless_progress::{HeadlessProgress, RenderPhase, RenderProgress};

const MAX_PNG_BYTES: usize = 64 * 1024 * 1024;
const MAX_PANORAMA_INPUT_BYTES: usize = 8 * 1024 * 1024;
const MAX_PANORAMA_INPUTS: usize = 16;
const NEEDS_MEDIA: u8 = 78;
const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
const HD_PROFILE: png::CodingIndependentCodePoints = png::CodingIndependentCodePoints {
    color_primaries: 1,
    transfer_function: 1,
    matrix_coefficients: 0,
    is_video_full_range_image: true,
};
const PIXEL_DIMENSIONS: png::PixelDimensions = png::PixelDimensions {
    xppu: 0,
    yppu: 1,
    unit: png::Unit::Unspecified,
};

#[derive(Debug)]
enum NativeError {
    RequiresMedia(&'static str),
    Failed(String),
}

impl From<io::Error> for NativeError {
    fn from(error: io::Error) -> Self {
        failed(error)
    }
}

type Result<T> = std::result::Result<T, NativeError>;

fn failed(error: impl fmt::Display) -> NativeError {
    NativeError::Failed(error.to_string())
}

fn main() -> ExitCode {
    let original = env::args_os().collect::<Vec<_>>();
    let companion = media_companion();
    let command = graph_args::normalize_graph_option_tokens(original.clone());
    let options = match graph_args::GraphCli::try_parse_from(command) {
        Ok(cli) => cli.options,
        Err(_) if let Some(media) = &companion => return delegate(media, &original),
        Err(error) => error.exit(),
    };
    match render(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(NativeError::RequiresMedia(reason)) => {
            if let Some(media) = &companion {
                return delegate(media, &original);
            }
            eprintln!("mforge-png: media runner required: {reason}");
            ExitCode::from(NEEDS_MEDIA)
        }
        Err(NativeError::Failed(message)) => {
            eprintln!("mforge-png: {message}");
            ExitCode::FAILURE
        }
    }
}

fn media_companion() -> Option<PathBuf> {
    let launcher = env::current_exe().ok()?.canonicalize().ok()?;
    (launcher.file_stem() == Some(OsStr::new("mforge")))
        .then(|| launcher.with_file_name(format!("mforge-media{}", env::consts::EXE_SUFFIX)))
}

fn delegate(media: &Path, original: &[OsString]) -> ExitCode {
    let mut command = Command::new(media);
    command.args(original.iter().skip(1));
    #[cfg(unix)]
    let error = {
        use std::os::unix::process::CommandExt;

        if let Some(argv0) = original.first() {
            command.arg0(argv0);
        }
        command.exec()
    };
    #[cfg(not(unix))]
    let error = match command.status() {
        Ok(status) => std::process::exit(status.code().unwrap_or(1)),
        Err(error) => error,
    };
    eprintln!(
        "mforge: could not start media runner {}: {error}",
        media.display()
    );
    ExitCode::FAILURE
}

fn render(options: &graph_args::GraphOptions) -> Result<()> {
    if options.audio.is_some()
        || options.audio_input.is_some()
        || options.audio_mix.is_some()
        || options.animation.is_some()
        || !options.keyframes.is_empty()
        || !options.input_policies.is_empty()
        || options.report.is_some()
        || options.overwrite
        || options.vfr
        || options.explain
        || options.print_graph
        || options.filter_complex_file.is_some()
    {
        return Err(NativeError::RequiresMedia("graph invocation options"));
    }
    let [destination] = options.outputs.as_slice() else {
        return Err(NativeError::RequiresMedia("expected one output"));
    };
    let expression = options
        .filter_complex
        .as_deref()
        .filter(|expression| !expression.contains([',', ';']))
        .ok_or(NativeError::RequiresMedia("expected one inline node"))?;
    let (arity, operation) = inline_operation(expression)
        .ok_or(NativeError::RequiresMedia("expected a named inline node"))?;
    let is_panorama =
        (2..=MAX_PANORAMA_INPUTS).contains(&arity) && operation.starts_with("panorama=");
    let is_lens_flare = arity == 1 && operation.starts_with("lens-flare=");
    let destination = NativeDestination::parse(destination, is_panorama)?;
    let (graph, images) = if is_panorama || (arity == 3 && operation.starts_with("blend=")) {
        let graph = graph_request::load_document(options)
            .map_err(|_| NativeError::RequiresMedia("graph document validation"))?
            .into_filter_graph();
        graph_build::validate_executable_graph(&graph)
            .map_err(|_| NativeError::RequiresMedia("graph binding validation"))?;
        let images = if is_panorama {
            decode_panorama_inputs(&graph)?
        } else {
            decode_blend_inputs(&graph)?
        };
        (graph, images)
    } else {
        let parameters = operation
            .strip_prefix("lens-flare=")
            .filter(|_| arity == 1)
            .ok_or(NativeError::RequiresMedia("unsupported inline node"))?;
        load_static_flare(options, expression, parameters)?
    };
    let ([node], [output]) = (graph.nodes.as_slice(), graph.outputs.as_slice()) else {
        return Err(NativeError::RequiresMedia("graph structure"));
    };
    if output.label != node.output {
        return Err(NativeError::RequiresMedia(
            "expected the node's mapped output",
        ));
    }
    let mut progress = HeadlessProgress::new(&options.progress_options);
    let mut snapshot = RenderProgress {
        total_frames: Some(1),
        ..RenderProgress::default()
    };
    progress.emit(snapshot);
    let descriptors = images.iter().map(Image::descriptor).collect::<Vec<_>>();
    let session_inputs = graph
        .color_inputs()
        .zip(&images)
        .map(|(input, image)| GraphSessionInput {
            name: &input.label,
            pixels: &image.pixels,
        })
        .collect::<Vec<_>>();
    let primary = session_inputs[0].name;
    artifact_file::validate_artifact_destination(destination.target())?;
    let (graph, inputs, labels, layouts, markers) = graph_build::build_render_graph_with_options(
        &graph,
        &descriptors,
        None,
        &Default::default(),
        graph_build::PreviewGraphInput::Original,
        None,
    )
    .map_err(failed)?;
    debug_assert!(markers.is_empty());
    let texture = *labels
        .get(&output.label)
        .ok_or_else(|| failed("mapped output texture is missing"))?;
    let mut bindings = vec![OutputBinding::new(
        "still-output",
        OutputResource::Texture(texture),
    )];
    for layout in &layouts {
        bindings.push(panorama_output::layout_binding(layout).map_err(failed)?);
    }
    let outputs = GraphOutputs::try_new(bindings).map_err(failed)?;
    snapshot.phase = RenderPhase::Rendering;
    progress.emit(snapshot);
    let mut session =
        GraphSession::new_with_inputs(graph, inputs, primary, outputs, 1).map_err(failed)?;
    session
        .submit_inputs(descriptors[0], &session_inputs)
        .map_err(failed)?;
    snapshot.phase = RenderPhase::Draining;
    progress.emit(snapshot);
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().map_err(failed)? {
            break batch;
        }
        std::thread::yield_now();
    };
    panorama_output::validate_layout_batch(&batch, &layouts).map_err(failed)?;
    let GraphOutputValue::Texture { descriptor, pixels } = &batch.outputs[0].value else {
        return Err(failed("mapped output did not return a texture"));
    };
    snapshot.phase = RenderPhase::Publishing;
    snapshot.completed_frames = 1;
    progress.emit(snapshot);
    if is_lens_flare {
        let prepare = || {
            let encoded = encode(descriptor.extent.width, descriptor.extent.height, pixels)?;
            Ok::<_, NativeError>(artifact_file::stage_artifact_bytes(
                destination.target(),
                &encoded,
            )?)
        };
        let staged = std::thread::scope(|scope| {
            let worker = std::thread::Builder::new().spawn_scoped(scope, prepare);
            drop(session);
            match worker {
                Ok(worker) => worker
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
                Err(_) => prepare(),
            }
        })?;
        staged.publish()?;
    } else {
        let encoded = encode(descriptor.extent.width, descriptor.extent.height, pixels)?;
        destination.publish(&encoded)?;
    }
    snapshot.phase = RenderPhase::Complete;
    progress.emit(snapshot);
    Ok(())
}

enum NativeDestination<'a> {
    Image(&'a Path),
    Sequence {
        directory: &'a Path,
        first_frame: String,
    },
}

impl<'a> NativeDestination<'a> {
    fn parse(path: &'a Path, allow_numbered: bool) -> Result<Self> {
        let unsupported = NativeError::RequiresMedia("output is not an eligible PNG destination");
        if !is_png(path) {
            return Err(unsupported);
        }
        if !path.to_string_lossy().contains('%') {
            return Ok(Self::Image(path));
        }
        if !allow_numbered || !cfg!(any(target_os = "linux", target_vendor = "apple")) {
            return Err(unsupported);
        }
        let Some(directory) = path.parent().filter(|parent| {
            !parent.as_os_str().is_empty() && !parent.to_string_lossy().contains('%')
        }) else {
            return Err(unsupported);
        };
        let first_frame = path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(first_frame_filename)
            .ok_or(unsupported)?;
        Ok(Self::Sequence {
            directory,
            first_frame,
        })
    }

    fn target(&self) -> &Path {
        match self {
            Self::Image(path) => path,
            Self::Sequence { directory, .. } => directory,
        }
    }

    fn publish(self, encoded: &[u8]) -> Result<()> {
        match self {
            Self::Image(path) => artifact_file::write_atomic_artifact(path, |temporary| {
                fs::write(temporary, encoded)?;
                Ok(())
            }),
            Self::Sequence {
                directory,
                first_frame,
            } => artifact_file::write_atomic_directory(directory, |temporary| {
                fs::write(temporary.join(first_frame), encoded)?;
                Ok(())
            }),
        }
    }
}

fn first_frame_filename(pattern: &str) -> Option<String> {
    let (prefix, placeholder) = pattern.split_once('%')?;
    let (format, suffix) = placeholder.split_once('d')?;
    let width = match format.as_bytes() {
        [] => 1,
        [b'0', digit @ b'1'..=b'9'] => usize::from(digit - b'0'),
        _ => return None,
    };
    (!suffix.contains('%')).then(|| format!("{prefix}{:0width$}{suffix}", 1))
}

fn decode_blend_inputs(graph: &filtergraph::FilterGraph) -> Result<Vec<Image>> {
    let [node] = graph.nodes.as_slice() else {
        return Err(NativeError::RequiresMedia("graph structure"));
    };
    if !matches!(&node.operation, filtergraph::FilterOperation::Blend(settings)
        if settings.mask_label.is_some() && settings.config.mode == BlendMode::Normal)
    {
        return Err(NativeError::RequiresMedia("expected a categorical Blend"));
    }
    let mut colors = graph.color_inputs();
    let (Some(base), Some(front), None) = (colors.next(), colors.next(), colors.next()) else {
        return Err(NativeError::RequiresMedia("expected two still PNG inputs"));
    };
    if node.inputs.first() != Some(&base.label) || node.inputs.get(1) != Some(&front.label) {
        return Err(NativeError::RequiresMedia("noncanonical still input order"));
    }
    let base_path = still_png(&base.path)?;
    let front_path = still_png(&front.path)?;
    let (base_decode, front_decode) = std::thread::scope(|scope| {
        let auxiliary = scope.spawn(|| decode(front_path));
        let primary = decode(base_path);
        let auxiliary = auxiliary
            .join()
            .unwrap_or_else(|_| Err(failed("PNG worker panicked")));
        (primary, auxiliary)
    });
    Ok(vec![base_decode?, front_decode?])
}

fn load_static_flare(
    options: &graph_args::GraphOptions,
    expression: &str,
    parameters: &str,
) -> Result<(filtergraph::FilterGraph, Vec<Image>)> {
    let inputs = filtergraph::parse_inputs(&options.inputs)
        .map_err(|_| NativeError::RequiresMedia("input binding validation"))?;
    let [plate] = inputs.as_slice() else {
        return Err(NativeError::RequiresMedia("expected one still PNG input"));
    };
    let syntax = options
        .filter_syntax
        .as_deref()
        .map(filtergraph::Syntax::parse)
        .transpose()
        .map_err(|_| NativeError::RequiresMedia("filter syntax"))?
        .unwrap_or(filtergraph::Syntax::Ffmpeg);
    let plate = decode(still_png(&plate.path)?)
        .map_err(|_| NativeError::RequiresMedia("ineligible Lens Flare input PNG"))?;
    let prepared;
    let expression = if parameters.starts_with("scene-json=") {
        expression
    } else {
        prepared = inline_regular_scene(expression, parameters)?;
        &prepared
    };
    let graph = graph_request::parse_inline_document(options, expression, syntax)
        .map_err(|_| NativeError::RequiresMedia("Lens Flare graph validation"))?
        .into_filter_graph();
    graph_build::validate_executable_graph(&graph)
        .map_err(|_| NativeError::RequiresMedia("graph binding validation"))?;
    Ok((graph, vec![plate]))
}

fn inline_regular_scene(expression: &str, parameters: &str) -> Result<String> {
    use std::fmt::Write as _;

    let unsupported = NativeError::RequiresMedia("expected a bounded regular Lens Flare scene");
    let Some((path, output)) = parameters
        .strip_prefix("scene=")
        .and_then(|value| value.split_once('['))
    else {
        return Err(unsupported);
    };
    // Quoted or escaped path expressions still use the full media parser.
    if path.is_empty()
        || !path
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"/._-".contains(&byte))
        || !Path::new(path).is_file()
    {
        return Err(unsupported);
    }
    let file = open_nonblocking(Path::new(path))
        .map_err(|_| NativeError::RequiresMedia("could not open Lens Flare scene"))?;
    let limit = filtergraph::MAX_LENS_FLARE_SCENE_BYTES;
    if !file
        .metadata()
        .is_ok_and(|metadata| metadata.is_file() && metadata.len() <= limit)
    {
        return Err(unsupported);
    }
    let bytes = snapshot(&file, limit as usize + 1)
        .map_err(|_| NativeError::RequiresMedia("could not read Lens Flare scene"))?;
    if bytes.len() as u64 > limit {
        return Err(unsupported);
    }
    let mut inline = expression[..expression.len() - parameters.len()].to_owned();
    inline.push_str("scene-json=");
    for byte in bytes {
        write!(inline, "{byte:02x}").expect("writing to a String cannot fail");
    }
    inline.push('[');
    inline.push_str(output);
    Ok(inline)
}

fn inline_operation(expression: &str) -> Option<(usize, &str)> {
    let mut operation = expression.trim_start();
    let mut count = 0;
    while let Some(after_bracket) = operation.strip_prefix('[') {
        let (_, rest) = after_bracket.split_once(']')?;
        operation = rest.trim_start();
        count += 1;
    }
    (count != 0).then_some((count, operation))
}

fn decode_panorama_inputs(graph: &filtergraph::FilterGraph) -> Result<Vec<Image>> {
    if !matches!(graph.nodes.as_slice(), [node]
        if matches!(node.operation, filtergraph::FilterOperation::Panorama(_)))
    {
        return Err(NativeError::RequiresMedia("expected one Panorama node"));
    }
    let paths = graph
        .color_inputs()
        .map(|input| still_png(&input.path))
        .collect::<Result<Vec<_>>>()?;
    if !(2..=MAX_PANORAMA_INPUTS).contains(&paths.len()) {
        return Err(NativeError::RequiresMedia(
            "unsupported native Panorama source count",
        ));
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, |count| count.get())
        .min(8);
    let mut images = Vec::with_capacity(paths.len());
    for batch in paths.chunks(workers) {
        std::thread::scope(|scope| {
            let jobs = batch
                .iter()
                .map(|path| {
                    std::thread::Builder::new()
                        .spawn_scoped(scope, || decode_bounded(path, MAX_PANORAMA_INPUT_BYTES))
                })
                .collect::<io::Result<Vec<_>>>()?;
            for job in jobs {
                let image = job
                    .join()
                    .map_err(|_| failed("PNG worker panicked"))?
                    .map_err(|_| {
                        NativeError::RequiresMedia("ineligible native Panorama input PNG")
                    })?;
                images.push(image);
            }
            Ok::<(), NativeError>(())
        })?;
    }
    Ok(images)
}

fn is_png(path: &Path) -> bool {
    path.extension()
        .and_then(|value| value.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
}

fn still_png(source: &str) -> Result<&Path> {
    source
        .strip_prefix("still:")
        .filter(|source| !has_media_protocol(source))
        .map(Path::new)
        .filter(|path| is_png(path))
        .ok_or(NativeError::RequiresMedia("non-PNG or moving input"))
}

fn has_media_protocol(source: &str) -> bool {
    if Path::new(source).is_absolute() {
        return false;
    }
    source.split_once(':').is_some_and(|(prefix, _)| {
        let mut characters = prefix.bytes();
        characters
            .next()
            .is_some_and(|first| first.is_ascii_alphabetic())
            && characters.all(|byte| byte.is_ascii_alphanumeric() || b"+.-".contains(&byte))
    })
}

struct Image {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl Image {
    fn descriptor(&self) -> FrameDesc {
        FrameDesc {
            image: TextureDesc::rgba8_2d(
                self.width,
                self.height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Straight,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        }
    }
}

fn decode(path: &Path) -> Result<Image> {
    decode_bounded(path, MAX_PNG_BYTES)
}

fn decode_bounded(path: &Path, byte_budget: usize) -> Result<Image> {
    if !path.is_file() {
        return Err(NativeError::RequiresMedia("input is not a regular file"));
    }
    let file = open_nonblocking(path).map_err(failed)?;
    if !file.metadata().map_err(failed)?.is_file() {
        return Err(NativeError::RequiresMedia("input is not a regular file"));
    }
    let bytes = snapshot(&file, byte_budget + 1).map_err(failed)?;
    if bytes.len() > byte_budget || !single_png(&bytes) {
        return Err(NativeError::RequiresMedia(
            "input is not a bounded single PNG",
        ));
    }
    let mut reader = png::Decoder::new(std::io::Cursor::new(bytes))
        .read_info()
        .map_err(failed)?;
    let info = reader.info();
    if info.color_type != png::ColorType::Rgba
        || info.bit_depth != png::BitDepth::Eight
        || info.coding_independent_code_points != Some(HD_PROFILE)
        || info.gama_chunk != Some(png::ScaledFloat::from_scaled(45455))
        || info.chrm_chunk != Some(hd_chromaticities())
        || !matches!(
            info.pixel_dims,
            Some(png::PixelDimensions {
                xppu: 0,
                yppu: 1,
                unit: png::Unit::Unspecified
            })
        )
        || info.icc_profile.is_some()
        || info.srgb.is_some()
    {
        return Err(NativeError::RequiresMedia("PNG format or color metadata"));
    }
    let length = reader
        .output_buffer_size()
        .filter(|&length| length <= byte_budget)
        .ok_or(NativeError::RequiresMedia(
            "decoded PNG exceeds the worker budget",
        ))?;
    let mut pixels = vec![0; length];
    let frame = reader.next_frame(&mut pixels).map_err(failed)?;
    reader.finish().map_err(failed)?;
    pixels.truncate(frame.buffer_size());
    Ok(Image {
        width: frame.width,
        height: frame.height,
        pixels,
    })
}

fn open_nonblocking(path: &Path) -> std::io::Result<fs::File> {
    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    {
        use rustix::fs::{Mode, OFlags, open};

        open(
            path,
            OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map(fs::File::from)
        .map_err(std::io::Error::from)
    }
    #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
    fs::File::open(path)
}

fn snapshot(mut file: &fs::File, limit: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    #[cfg(unix)]
    {
        use std::{io::Seek, os::unix::fs::FileExt};

        // A descriptor alias can share the inherited stdin offset with the media runner.
        let start = file.stream_position()?;
        let mut buffer = [0; 16 * 1024];
        while bytes.len() < limit {
            let length = buffer.len().min(limit - bytes.len());
            match file.read_at(&mut buffer[..length], start + bytes.len() as u64) {
                Ok(0) => break,
                Ok(count) => bytes.extend_from_slice(&buffer[..count]),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
    }
    #[cfg(not(unix))]
    {
        use io::Read;

        (&mut file).take(limit as u64).read_to_end(&mut bytes)?;
    }
    Ok(bytes)
}

fn single_png(bytes: &[u8]) -> bool {
    let Some(mut chunks) = bytes.strip_prefix(PNG_SIGNATURE) else {
        return false;
    };
    let mut seen = HashSet::new();
    while let Some(header) = chunks.first_chunk::<8>() {
        let length = u32::from_be_bytes(header[..4].try_into().unwrap()) as usize;
        let Some(rest) = length.checked_add(12).and_then(|size| chunks.get(size..)) else {
            return false;
        };
        let kind = &header[4..];
        match kind {
            b"IEND" => return length == 0 && rest.is_empty() && seen.len() == 6,
            b"IDAT" => {
                seen.insert(kind);
            }
            b"IHDR" | b"pHYs" | b"cICP" | b"cHRM" | b"gAMA" if seen.insert(kind) => {}
            _ => return false,
        }
        chunks = rest;
    }
    false
}

fn hd_chromaticities() -> png::SourceChromaticities {
    let xy = |x, y| {
        (
            png::ScaledFloat::from_scaled(x),
            png::ScaledFloat::from_scaled(y),
        )
    };
    png::SourceChromaticities {
        white: xy(31270, 32900),
        red: xy(64000, 33000),
        green: xy(30000, 60000),
        blue: xy(15000, 6000),
    }
}

fn encode(width: u32, height: u32, pixels: &[u8]) -> Result<Vec<u8>> {
    let mut info = png::Info::with_size(width, height);
    info.color_type = png::ColorType::Rgba;
    info.bit_depth = png::BitDepth::Eight;
    info.source_gamma = Some(png::ScaledFloat::from_scaled(45455));
    info.source_chromaticities = Some(hd_chromaticities());
    info.pixel_dims = Some(PIXEL_DIMENSIONS);
    let mut encoded = Vec::new();
    let mut encoder = png::Encoder::with_info(&mut encoded, info).map_err(failed)?;
    encoder.set_deflate_compression(png::DeflateCompression::FdeflateUltraFast);
    encoder.set_filter(png::Filter::Up);
    let mut writer = encoder.write_header().map_err(failed)?;
    writer
        .write_chunk(png::chunk::ChunkType(*b"cICP"), &[1, 1, 0, 1])
        .map_err(failed)?;
    writer.write_image_data(pixels).map_err(failed)?;
    writer.finish().map_err(failed)?;
    Ok(encoded)
}
