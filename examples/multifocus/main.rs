use std::{
    error::Error,
    fs::{self, File},
    io::Write,
    path::Path,
    time::Instant,
};

use motionforge::{
    FrameDesc, FrameEnvelope, FramePayload, FrameRate, FrameSequence, FrameSink, FrameStream,
    FrameWriter, ImageBuffer, Input, Output, SequenceFormat, TextureDesc, TextureUsage,
    graph::{Executor, MultifocusNode, RenderGraph},
    io::PackedImage,
    wgpu::WgpuBackend,
};

const SOURCE_WIDTH: u32 = 1280;
const SOURCE_HEIGHT: u32 = 960;
const FRAME_COUNT: usize = 15;

fn main() -> Result<(), Box<dyn Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("multifocus");
    let input = root.join("input/frame-%03d.jpg");
    let output_path = root.join("output/frame-%03d.png");
    let manifest_path = root.join("output/registration.csv");
    fs::create_dir_all(root.join("output"))?;

    let mut stream =
        FrameSequence::open_auto(Input::sequence(&input, FrameRate::new(1, 1)?, 1), None)?;
    let mut images = Vec::with_capacity(FRAME_COUNT);
    while let Some(frame) = stream.next_envelope()? {
        let image = frame.packed()?.clone();
        images.push(ImageBuffer::from_raw(
            image.width,
            image.height,
            image.pixel_format,
            image.pixels,
            image.color,
        )?);
    }
    if images.len() != FRAME_COUNT {
        return Err(format!(
            "multifocus expected {FRAME_COUNT} source JPEGs, decoded {}",
            images.len()
        )
        .into());
    }
    for (index, image) in images.iter().enumerate() {
        if (image.width, image.height) != (SOURCE_WIDTH, SOURCE_HEIGHT) {
            return Err(format!(
                "multifocus frame {:03} is {}x{}, expected {}x{}",
                index + 1,
                image.width,
                image.height,
                SOURCE_WIDTH,
                SOURCE_HEIGHT
            )
            .into());
        }
    }

    let source_color = images[0].color;
    let source_desc = TextureDesc::rgba8_2d(
        SOURCE_WIDTH,
        SOURCE_HEIGHT,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let attachment_start = Instant::now();
    let output = graph.attach(
        MultifocusNode::new(images)
            .with_maximum_iterations(200)
            .with_automatic_crop(true)
            .with_crop_inset_fraction(0.015)
            .with_focus_levels(6)
            .with_sharpness(1.0)
            .with_contrast_enhancement(false),
    )?;
    let attachment_elapsed = attachment_start.elapsed();
    let plan = graph.finish()?;
    let pass_count = plan.passes().len();
    let allocations = plan.allocation_plan();
    let slot_count = allocations.slot_count();
    let peak_resources = allocations.peak_live_resources();

    let backend = WgpuBackend::new()?;
    let mut executor = Executor::new(backend);
    let start = Instant::now();
    let mut submission = executor.execute(
        &FrameDesc {
            image: source_desc,
            color: source_color,
            timestamp: motionforge::Timestamp(0.0),
            index: 0,
        },
        &plan,
    )?;
    let pixels = executor.backend_mut().readback_rgba8(
        output.texture,
        output.extent.width,
        output.extent.height,
    )?;
    while executor.poll_submission(&mut submission)? != motionforge::SubmissionStatus::Ready {}
    let gpu_elapsed = start.elapsed();

    let mut writer = FrameWriter::open(Output::Sequence {
        pattern: output_path,
        format: SequenceFormat::Png,
        frame_rate: FrameRate::new(1, 1)?,
        start_number: 1,
    })?;
    writer.write_envelope(&FrameEnvelope::new(
        0,
        0.0,
        FramePayload::Packed(PackedImage {
            pixels,
            width: output.extent.width,
            height: output.extent.height,
            pixel_format: motionforge::PixelFormat::Rgba8,
            color: output.color,
        }),
    )?)?;
    writer.finish()?;
    write_manifest(
        &manifest_path,
        &output.registrations,
        output.extent.width,
        output.extent.height,
    )?;

    println!(
        "multifocus fused {FRAME_COUNT} native 1280x960 frames into {}x{}; {pass_count} passes, {slot_count} planned slots, peak {peak_resources} live resources",
        output.extent.width, output.extent.height
    );
    println!(
        "CPU proxy, registration, and crop preparation {:.3}s; full graph attachment {:.3}s; GPU execution {:.3}s; crop origin=({:.2},{:.2}), safe scale={:.5}",
        output.preparation_duration.as_secs_f64(),
        attachment_elapsed.as_secs_f64(),
        gpu_elapsed.as_secs_f64(),
        output.crop_origin[0],
        output.crop_origin[1],
        output.safe_scale
    );
    Ok(())
}

fn write_manifest(
    path: &Path,
    registrations: &[motionforge::graph::MultifocusRegistration],
    width: u32,
    height: u32,
) -> Result<(), Box<dyn Error>> {
    let mut manifest = File::create(path)?;
    writeln!(
        manifest,
        "frame,confidence,overlap,iterations_used,x0,x1,x2,y0,y1,y2,output_width,output_height"
    )?;
    for (index, registration) in registrations.iter().enumerate() {
        let warp = registration.output_to_input;
        writeln!(
            manifest,
            "{},{:.6},{:.6},{},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{width},{height}",
            index + 1,
            registration.confidence,
            registration.overlap_ratio,
            registration.iterations_used,
            warp.x[0],
            warp.x[1],
            warp.x[2],
            warp.y[0],
            warp.y[1],
            warp.y[2]
        )?;
    }
    Ok(())
}
