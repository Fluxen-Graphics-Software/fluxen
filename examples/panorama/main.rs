use std::{path::PathBuf, process::Command, time::Instant};

use motionforge::{
    AlphaMode, ColorMetadata, Extent, FrameDesc, FrameEnvelope, FramePayload, FrameRate,
    FrameSequence, FrameSink, FrameStream, FrameWriter, Input, Output, SequenceFormat, TextureDesc,
    TextureUsage, Timestamp,
    algorithms::{PanoramaCanvas, PanoramaDiagnostics, PanoramaReadback},
    graph::PanoramaNode,
    io::PackedImage,
    wgpu::{OutputReadback, OutputReadbackRequest, WgpuBackend},
};

const SOURCE_COUNT: usize = 9;
const CANVAS_WIDTH: u32 = 896;
const CANVAS_HEIGHT: u32 = 896;
const INPUT_ORDER: [usize; SOURCE_COUNT] = [0, 8, 1, 6, 3, 5, 2, 7, 4];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("panorama");
    let input_pattern = root.join("input/frame-%03d.png");
    let output_pattern = root.join("output/frame-%03d.png");
    let mut stream = FrameSequence::open_auto(
        Input::sequence(&input_pattern, FrameRate::new(1, 1)?, 1),
        None,
    )?;
    let mut decoded_frames = Vec::new();
    while let Some(frame) = stream.next_envelope()? {
        decoded_frames.push(frame.packed()?.clone());
    }
    if decoded_frames.len() != SOURCE_COUNT {
        return Err(format!(
            "panorama example expects {SOURCE_COUNT} ordered inputs, got {}",
            decoded_frames.len()
        )
        .into());
    }
    let reference = &decoded_frames[0];
    if reference.width != 512 || reference.height != 512 {
        return Err("panorama fixtures must be 512x512 RGBA8 images".into());
    }
    if decoded_frames.iter().any(|frame| {
        frame.width != reference.width
            || frame.height != reference.height
            || frame.pixel_format != reference.pixel_format
            || frame.color != reference.color
    }) {
        return Err("panorama fixtures must have matching dimensions and pixel metadata".into());
    }
    let frames = INPUT_ORDER
        .into_iter()
        .map(|index| decoded_frames[index].clone())
        .collect::<Vec<_>>();

    let width = reference.width;
    let height = reference.height;
    let texture_desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let descriptor = FrameDesc {
        image: texture_desc,
        color: reference.color,
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut graph = motionforge::graph::RenderGraph::new();
    let sources = (0..SOURCE_COUNT)
        .map(|_| {
            graph
                .import_texture(texture_desc)
                .expect("valid source descriptor")
        })
        .collect::<Vec<_>>();
    for (&texture, frame) in sources.iter().zip(&frames) {
        graph.add_upload(texture, frame.pixels.clone())?;
    }
    let panorama = graph.attach(
        PanoramaNode::new(sources)
            .canvas(PanoramaCanvas::new(
                Extent::new_2d(CANVAS_WIDTH, CANVAS_HEIGHT),
                (0, 0),
            )?)
            .feather_width(48),
    )?;
    let plan = graph.finish()?;
    let graph_upload_bytes = frames
        .iter()
        .map(|frame| frame.pixels.len() as u64)
        .sum::<u64>();
    let layout_bytes = 16 + SOURCE_COUNT as u64 * 8;
    let requests = [
        OutputReadbackRequest::Buffer {
            buffer: panorama.layout,
            range: 0..layout_bytes,
        },
        OutputReadbackRequest::Texture {
            texture: panorama.texture,
            width: panorama.extent.width,
            height: panorama.extent.height,
        },
    ];

    let mut backend = WgpuBackend::new()?;
    eprintln!(
        "panorama plan: passes={}, allocation_slots={}, peak_live_resources={}",
        plan.passes().len(),
        plan.allocation_plan().slots().len(),
        plan.allocation_plan().peak_live_resources()
    );
    let execution_start = Instant::now();
    let (_submission, mut tickets) =
        backend.execute_with_output_readbacks(&descriptor, &plan, &requests)?;
    let mut layout = None;
    let mut output_pixels = None;
    while layout.is_none() || output_pixels.is_none() {
        for (index, ticket) in tickets.iter_mut().enumerate() {
            if (index == 0 && layout.is_some()) || (index == 1 && output_pixels.is_some()) {
                continue;
            }
            let readback = backend.poll_output_readback(ticket).map_err(|error| {
                format!("panorama output readback ticket {index} failed: {error}")
            })?;
            match (index, readback) {
                (0, Some(OutputReadback::Buffer(buffer))) => {
                    layout = Some(buffer.as_bytes().to_vec())
                }
                (1, Some(OutputReadback::Texture(pixels))) => output_pixels = Some(pixels),
                _ => {}
            }
        }
        if layout.is_none() || output_pixels.is_none() {
            std::thread::yield_now();
        }
    }
    let layout = layout.expect("completed panorama layout readback");
    let decoded = PanoramaReadback::decode_buffer(&layout, SOURCE_COUNT)?;
    if decoded.status != PanoramaDiagnostics::Ready {
        return Err(format!("panorama registration failed: {:?}", decoded.status).into());
    }
    let output_pixels = output_pixels.expect("completed panorama readback");
    let elapsed = execution_start.elapsed();

    let mut output = FrameWriter::open(Output::Sequence {
        pattern: output_pattern,
        format: SequenceFormat::Png,
        frame_rate: FrameRate::new(1, 1)?,
        start_number: 1,
    })?;
    output.write_envelope(&FrameEnvelope::new(
        0,
        0.0,
        FramePayload::Packed(PackedImage {
            pixels: output_pixels,
            width: panorama.extent.width,
            height: panorama.extent.height,
            pixel_format: reference.pixel_format,
            color: ColorMetadata {
                color_space: reference.color.color_space,
                alpha_mode: AlphaMode::Straight,
            },
        }),
    )?)?;
    output.finish()?;
    run_cli_panorama(&root)?;

    println!(
        "panorama: sources={}, output={}x{}, origin={:?}, graph_passes={}, submissions=1, input_upload_bytes={}, status_layout_readback_bytes={}, elapsed_ms={:.3}",
        panorama.source_count,
        panorama.extent.width,
        panorama.extent.height,
        panorama.origin,
        plan.passes().len(),
        graph_upload_bytes,
        layout_bytes,
        elapsed.as_secs_f64() * 1_000.0
    );
    println!("output={}", root.join("output/frame-001.png").display());
    Ok(())
}

fn run_cli_panorama(root: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let executable = std::env::var_os("MFORGE_BIN")
        .ok_or("set MFORGE_BIN to a built mforge executable to run the CLI Panorama example")?;
    let output_directory = root.join("cli-output");
    if output_directory.exists() {
        std::fs::remove_dir_all(&output_directory)?;
    }
    let mut arguments = Vec::with_capacity(SOURCE_COUNT * 2 + 5);
    for (input_index, source_index) in INPUT_ORDER.into_iter().enumerate() {
        arguments.push("-i".to_owned());
        arguments.push(format!(
            "capture{input_index}=still:{}",
            root.join(format!("input/frame-{:03}.png", source_index + 1))
                .display()
        ));
    }
    arguments.extend([
        "-filter-complex".to_owned(),
        "[capture0][capture1][capture2][capture3][capture4][capture5][capture6][capture7][capture8]panorama=width=896:height=896:origin-x=0:origin-y=0:feather=48[pano];[pano]sobel[edges]".to_owned(),
        "-map".to_owned(),
        "[edges]".to_owned(),
        "-o".to_owned(),
        root.join("cli-output/frame-%03d.png")
            .to_string_lossy()
            .into_owned(),
    ]);
    let workspace = root
        .parent()
        .and_then(std::path::Path::parent)
        .expect("Panorama example is inside the workspace");
    let status = Command::new(executable)
        .args(arguments)
        .current_dir(workspace)
        .status()?;
    if !status.success() {
        return Err(format!("mforge Panorama example exited with {status}").into());
    }
    Ok(())
}
