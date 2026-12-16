use motionforge::algorithms::{
    BinaryMorphologyConfig, GaussianAdaptiveThreshold, HslThreshold, MorphologyOperation,
    MorphologyRadius, MorphologyTransform, ObjectMarkerOutOfCorePageOrder, ScratchIoByteCounts,
    StitchedContourRing,
};
use motionforge::graph::{
    ObjectMarkerCleanupShape, ObjectMarkerConfig, ObjectMarkerMaskSource, ObjectMarkerNode,
    ObjectMarkerOutOfCoreEvent, ObjectMarkerOutOfCoreOptions, ObjectMarkerOutOfCorePageSource,
    ObjectMarkerOutOfCoreResultSink, ObjectMarkerWatershedPageShape,
};
use motionforge::{
    AlphaMode, CancellationToken, ColorMetadata, ColorSpace, Error, Extent, FrameEnvelope,
    FramePayload, FrameRate, FrameSink, FrameStream, FrameWriter, GraphSession, ImageBuffer,
    Output, RenderGraph, Result, SequenceFormat,
};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("object_marker");
    fs::create_dir_all(root.join("input"))?;
    fs::create_dir_all(root.join("output"))?;
    let (width, height) = (17, 9);
    let mut pixels = [0, 120, 0, 255].repeat((width * height) as usize);
    for y in 2..7 {
        for x in 3..14 {
            let i = ((y * width + x) * 4) as usize;
            pixels[i..i + 4].copy_from_slice(&[220, 20, 20, 255]);
        }
    }
    let center = ((4 * width + 8) * 4) as usize;
    pixels[center..center + 4].copy_from_slice(&[0, 120, 0, 255]);
    write_sequence(
        &root.join("input/frame-%03d.png"),
        pixels.clone(),
        width,
        height,
    )?;
    let image = ImageBuffer::rgba8(width, height, pixels.clone(), color())?;
    let descriptor = image.as_frame_desc();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor.image)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    graph
        .add_upload(input, pixels.clone())
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    let output = HslThreshold::new([350.0, 10.0], [0.5, 1.0], [0.2, 0.8])
        .unwrap()
        .add_to_graph(&mut graph, input)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    let mut session = GraphSession::new(graph, input, output, 1)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    let result = session
        .process(descriptor, pixels)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    let gpu_contours = gpu_contour_summary(width, height, &result.pixels)?;
    fs::write(root.join("output/gpu-mask-contours.txt"), gpu_contours)?;
    write_sequence(
        &root.join("output/mask-%03d.png"),
        result.pixels,
        width,
        height,
    )?;

    let mut showcase = motionforge::FrameDecoder::open(motionforge::Input::sequence(
        root.join("input/showcase-%03d.png"),
        motionforge::FrameRate::new(1, 1)?,
        1,
    ))?;
    let showcase = showcase
        .next_envelope()?
        .ok_or_else(|| Error::InvalidArgument("missing object marker showcase input".into()))?
        .into_packed()?;
    let (showcase_width, showcase_height, showcase_pixels) =
        (showcase.width, showcase.height, showcase.pixels);
    let showcase_image = ImageBuffer::rgba8(
        showcase_width,
        showcase_height,
        showcase_pixels.clone(),
        color(),
    )?;
    let showcase_descriptor = showcase_image.as_frame_desc();
    let mut showcase_graph = RenderGraph::new();
    let showcase_input = showcase_graph
        .import_texture(showcase_descriptor.image)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    showcase_graph
        .add_upload(showcase_input, showcase_pixels.clone())
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let showcase_output = HslThreshold::new([350.0, 10.0], [0.5, 1.0], [0.2, 0.8])
        .unwrap()
        .add_to_graph(&mut showcase_graph, showcase_input)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let mut showcase_session =
        GraphSession::new(showcase_graph, showcase_input, showcase_output, 1)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let showcase_mask = showcase_session
        .process(showcase_descriptor, showcase_pixels)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    write_sequence(
        &root.join("output/showcase-mask-%03d.png"),
        showcase_mask.pixels,
        showcase_width,
        showcase_height,
    )?;
    let mut grayscale = [200, 200, 200, 255].repeat((width * height) as usize);
    let center = ((4 * width + 8) * 4) as usize;
    grayscale[center..center + 4].copy_from_slice(&[0, 0, 0, 255]);
    write_sequence(
        &root.join("input/adaptive-%03d.png"),
        grayscale.clone(),
        width,
        height,
    )?;
    let image = ImageBuffer::rgba8(width, height, grayscale.clone(), color())?;
    let descriptor = image.as_frame_desc();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor.image)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    graph
        .add_upload(input, grayscale.clone())
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    let output = GaussianAdaptiveThreshold::new(1, 1.0)
        .unwrap()
        .add_to_graph(&mut graph, input)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    let mut session = GraphSession::new(graph, input, output, 1)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    let result = session
        .process(descriptor, grayscale)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    write_sequence(
        &root.join("output/adaptive-%03d.png"),
        result.pixels,
        width,
        height,
    )?;
    let mut morphology = [0, 0, 0, 255].repeat((width * height) as usize);
    morphology[center..center + 4].copy_from_slice(&[255, 255, 255, 255]);
    write_sequence(
        &root.join("input/ellipse-%03d.png"),
        morphology.clone(),
        width,
        height,
    )?;
    let image = ImageBuffer::rgba8(width, height, morphology.clone(), color())?;
    let descriptor = image.as_frame_desc();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor.image)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    graph
        .add_upload(input, morphology.clone())
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    let config = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap());
    let output = config
        .add_elliptical_to_graph(
            &mut graph,
            input,
            MorphologyTransform::Primitive(MorphologyOperation::Dilate),
        )
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    let mut session = GraphSession::new(graph, input, output, 1)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    let result = session
        .process(descriptor, morphology)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    write_sequence(
        &root.join("output/ellipse-%03d.png"),
        result.pixels,
        width,
        height,
    )?;
    let mut distance_source = [255, 255, 255, 255].repeat((width * height) as usize);
    distance_source[center..center + 4].copy_from_slice(&[0, 0, 0, 255]);
    write_sequence(
        &root.join("input/distance-%03d.png"),
        distance_source.clone(),
        width,
        height,
    )?;
    let image = ImageBuffer::rgba8(width, height, distance_source.clone(), color())?;
    let descriptor = image.as_frame_desc();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor.image)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    graph
        .add_upload(input, distance_source.clone())
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    let output = motionforge::algorithms::add_object_distance_to_graph(&mut graph, input)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    let mut session = GraphSession::new(graph, input, output, 1)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    let result = session
        .process(descriptor, distance_source)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    let display = result
        .pixels
        .as_chunks::<16>()
        .0
        .iter()
        .flat_map(|pixel| {
            let distance = f32::from_ne_bytes(pixel[0..4].try_into().unwrap());
            let value = (distance * 25.0).round().clamp(0.0, 255.0) as u8;
            [value, value, value, 255]
        })
        .collect();
    write_sequence(
        &root.join("output/distance-%03d.png"),
        display,
        width,
        height,
    )?;
    let mut hole = vec![false; (width * height) as usize];
    for y in 2..7 {
        for x in 4..13 {
            hole[(y * width + x) as usize] = true;
        }
    }
    hole[(4 * width + 8) as usize] = false;
    let hole_mask = motionforge::scientific::BinaryMask::from_bools(width, height, hole)
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
    let to_pixels = |mask: &motionforge::scientific::BinaryMask| {
        mask.values()
            .iter()
            .flat_map(|v| {
                let c = v * 255;
                [c, c, c, 255]
            })
            .collect::<Vec<_>>()
    };
    write_sequence(
        &root.join("input/holes-%03d.png"),
        to_pixels(&hole_mask),
        width,
        height,
    )?;
    let text = gpu_contour_summary(width, height, &to_pixels(&hole_mask))?;
    fs::write(root.join("output/contours.txt"), text)?;
    {
        use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource};
        let pixels = to_pixels(&hole_mask);
        let image = ImageBuffer::rgba8(width, height, pixels.clone(), color())?;
        let descriptor = image.as_frame_desc();
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(descriptor.image)
            .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        graph
            .add_upload(input, pixels.clone())
            .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        let (filled, status) =
            motionforge::algorithms::add_object_fill_holes_to_graph(&mut graph, input, 32)
                .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        let boundary = motionforge::algorithms::add_object_boundary_to_graph(&mut graph, filled)
            .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        let outputs = GraphOutputs::try_new(vec![
            OutputBinding::new("image", OutputResource::Texture(filled)),
            OutputBinding::new("status", OutputResource::Buffer(status)),
            OutputBinding::new("boundary", OutputResource::Texture(boundary)),
        ])
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        let mut session = GraphSession::new_outputs(graph, input, outputs, 1)
            .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        session
            .submit_outputs(descriptor, pixels)
            .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        let batch = loop {
            if let Some(result) = session
                .poll_outputs_completed()
                .map_err(|e| Error::InvalidArgument(e.to_string()))?
            {
                break result;
            }
            std::thread::yield_now();
        };
        let motionforge::GraphOutputValue::Texture { pixels, .. } = &batch.outputs[0].value else {
            return Err(Error::InvalidArgument("missing hole-fill image".into()));
        };
        let motionforge::GraphOutputValue::Buffer(status) = &batch.outputs[1].value else {
            return Err(Error::InvalidArgument("missing hole-fill status".into()));
        };
        let values = status.as_bytes();
        let index = (width * height * 4) as usize;
        let code = u32::from_ne_bytes(values[index..index + 4].try_into().unwrap());
        if code != 0 {
            return Err(Error::InvalidArgument(format!("hole-fill status {code}")));
        }
        write_sequence(
            &root.join("output/holes-%03d.png"),
            pixels.clone(),
            width,
            height,
        )?;
        let motionforge::GraphOutputValue::Texture { pixels, .. } = &batch.outputs[2].value else {
            return Err(Error::InvalidArgument("missing boundary image".into()));
        };
        write_sequence(
            &root.join("output/boundary-%03d.png"),
            pixels.clone(),
            width,
            height,
        )?;
    }
    {
        use motionforge::graph::{ObjectMarkerComponentSolver, ObjectMarkerConfig};
        let (w, h) = (640, 360);
        let mut source = [0, 0, 0, 255].repeat((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let inside = (x as i32 - 280).pow(2) + (y as i32 - 180).pow(2) <= 48_i32.pow(2)
                    || (x as i32 - 360).pow(2) + (y as i32 - 180).pow(2) <= 48_i32.pow(2);
                if inside {
                    let index = ((y * w + x) * 4) as usize;
                    source[index..index + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
        write_sequence(&root.join("input/autosplit-%03d.png"), source.clone(), w, h)?;
        let component_solver =
            match std::env::var("MOTIONFORGE_OBJECT_MARKER_COMPONENT_SOLVER").as_deref() {
                Ok("synchronous") => ObjectMarkerComponentSolver::Synchronous,
                Err(std::env::VarError::NotPresent) => ObjectMarkerComponentSolver::PointerJumping,
                Ok("pointer-jump") => ObjectMarkerComponentSolver::PointerJumping,
                Ok(value) => {
                    return Err(Error::InvalidArgument(format!(
                        "unsupported Object Marker component solver: {value}"
                    )));
                }
                Err(error) => return Err(Error::InvalidArgument(error.to_string())),
            };
        let default_component_budget = match component_solver {
            ObjectMarkerComponentSolver::Synchronous => 256,
            ObjectMarkerComponentSolver::PointerJumping => 64,
            _ => 256,
        };
        let component_iteration_budget = std::env::var(
            "MOTIONFORGE_OBJECT_MARKER_COMPONENT_ITERATIONS",
        )
        .map_or(Ok(default_component_budget), |value| {
            value.parse::<u32>().map_err(|error| {
                Error::InvalidArgument(format!(
                    "invalid Object Marker component iteration budget: {error}"
                ))
            })
        })?;
        let node_config = ObjectMarkerConfig {
            component_solver,
            component_iteration_budget,
            watershed_iteration_budget: 256,
            include_contours: false,
            ..ObjectMarkerConfig::default()
        };
        let autosplit_temp_path = create_unique_temp_dir(&root.join("output"), "autosplit")?;
        let _autosplit_temp_guard = ScratchDirectoryGuard(autosplit_temp_path.clone());
        let label_reference_path = autosplit_temp_path.join("labels.raw");
        let marker_image = ImageBuffer::rgba8(w, h, source.clone(), color())?;
        let mut label_reference = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&label_reference_path)?;
        let (display, rings, first, second) = gpu_object_marker_contour_stream(
            marker_image,
            node_config,
            [280, 180],
            [360, 180],
            Some(LabelReference::Record(&mut label_reference)),
        )?;
        let ring_labels: std::collections::BTreeSet<_> =
            rings.iter().filter_map(|ring| ring.label).collect();
        if ring_labels.len() != 2 {
            return Err(Error::InvalidArgument(format!(
                "expected two per-label contour cycles, got {}",
                ring_labels.len()
            )));
        }
        fs::write(
            root.join("output/autosplit-contours.txt"),
            rings
                .iter()
                .map(|ring| {
                    format!(
                        "{} {} {}\n",
                        ring.label.unwrap(),
                        ring.signed_area2,
                        ring.vertices.len()
                    )
                })
                .collect::<String>(),
        )?;
        write_sequence(
            &root.join("output/autosplit-%03d.png"),
            display.clone(),
            w,
            h,
        )?;
        let overlay = draw_contour_overlay(w, h, display, &rings);
        write_sequence(
            &root.join("output/autosplit-contours-%03d.png"),
            overlay,
            w,
            h,
        )?;

        let float_bytes = source
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|pixel| {
                pixel
                    .iter()
                    .flat_map(|channel| (f32::from(*channel) / 255.0).to_ne_bytes())
            })
            .collect::<Vec<_>>();
        let float_image = ImageBuffer::from_raw(
            w,
            h,
            motionforge::prelude::PixelFormat::Rgba32Float,
            float_bytes.clone(),
            color(),
        )?;
        label_reference.flush()?;
        drop(label_reference);
        let (float_display, float_rings, float_first, float_second) =
            gpu_object_marker_contour_stream(
                float_image,
                node_config,
                [280, 180],
                [360, 180],
                Some(LabelReference::Compare(&mut fs::File::open(
                    &label_reference_path,
                )?)),
            )?;
        if float_first != first || float_second != second || float_rings != rings {
            return Err(Error::InvalidArgument(
                "floating-point Object Marker labels or contours differ from the RGBA8 reference"
                    .into(),
            ));
        }
        write_sequence(
            &root.join("output/autosplit-float-%03d.png"),
            float_display,
            w,
            h,
        )?;
        fs::copy(
            &label_reference_path,
            root.join("output/autosplit-library-labels.raw"),
        )?;
        run_cli_autosplit(&root)?;
    }
    run_out_of_core_object_marker_example(&root)?;
    Ok(())
}

fn run_cli_autosplit(root: &Path) -> Result<()> {
    let executable = std::env::var_os("MFORGE_BIN").ok_or_else(|| {
        Error::InvalidArgument(
            "set MFORGE_BIN to a built mforge executable to run the CLI Object Marker example"
                .into(),
        )
    })?;
    let output_directory = root.join("output/cli-autosplit");
    if output_directory.exists() {
        fs::remove_dir_all(&output_directory)?;
    }
    fs::create_dir_all(&output_directory)?;
    let input_path = root.join("input/autosplit-001.png");
    let arguments = [
        "-i".to_owned(),
        format!("base=still:{}", input_path.display()),
        "--filter-complex".to_owned(),
        "[base]object-marker=threshold=128:contours=true[split]".to_owned(),
        "-map".to_owned(),
        "[split.labels]".to_owned(),
        "-o".to_owned(),
        output_directory
            .join("labels.mflabel")
            .to_string_lossy()
            .into_owned(),
        "-map".to_owned(),
        "[split.contours]".to_owned(),
        "-o".to_owned(),
        output_directory
            .join("contours.json")
            .to_string_lossy()
            .into_owned(),
    ];
    let output = Command::new(executable)
        .args(arguments)
        .output()
        .map_err(|error| Error::InvalidArgument(format!("failed to start mforge: {error}")))?;
    if !output.status.success() {
        return Err(Error::InvalidArgument(format!(
            "mforge Object Marker example failed with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    println!(
        "mforge Object Marker CLI exported label and contour artifacts to {}",
        output_directory.display()
    );
    Ok(())
}

fn run_out_of_core_object_marker_example(root: &Path) -> Result<()> {
    const WIDTH: u32 = 33;
    const HEIGHT: u32 = 17;
    const RECTANGLE: [u32; 4] = [6, 5, 26, 15];
    const PAGE_WIDTH: u32 = 8;
    const PAGE_HEIGHT: u32 = 8;

    let mut pixels = [0, 0, 0, 255].repeat((WIDTH * HEIGHT) as usize);
    for y in RECTANGLE[1]..RECTANGLE[3] {
        for x in RECTANGLE[0]..RECTANGLE[2] {
            let offset = ((y * WIDTH + x) * 4) as usize;
            pixels[offset..offset + 4].copy_from_slice(&[220, 0, 0, 255]);
        }
    }
    for y in 5..15 {
        for x in 0..5 {
            let offset = ((y * WIDTH + x) * 4) as usize;
            pixels[offset..offset + 4].copy_from_slice(&[0, 220, 0, 255]);
        }
    }
    write_sequence(
        &root.join("input/out-of-core-%03d.png"),
        pixels.clone(),
        WIDTH,
        HEIGHT,
    )?;

    let image = ImageBuffer::rgba8(WIDTH, HEIGHT, pixels.clone(), color())?;
    let descriptor = image.as_frame_desc();
    let config = ObjectMarkerConfig {
        mask_source: ObjectMarkerMaskSource::RedChannel,
        cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
        include_contours: true,
        ..ObjectMarkerConfig::default()
    };
    let (preflight_graph, preflight_input, preflight_output) =
        out_of_core_graph(descriptor.image, config)?;
    let scratch_path = create_unique_temp_dir(&root.join("output"), "out-of-core-scratch")?;
    let _scratch_guard = ScratchDirectoryGuard(scratch_path.clone());
    let scratch_io_counts = ScratchIoByteCounts::default();
    let mut options = ObjectMarkerOutOfCoreOptions {
        page_width: PAGE_WIDTH,
        page_height: PAGE_HEIGHT,
        page_order: ObjectMarkerOutOfCorePageOrder::Reverse,
        watershed_page_shape: Some(ObjectMarkerWatershedPageShape::new(16, 16)),
        scratch_directory: scratch_path,
        maximum_scratch_payload_bytes: u64::MAX,
        maximum_host_payload_bytes: u64::MAX,
        maximum_gpu_payload_bytes: u64::MAX,
        maximum_transfer_staging_bytes: u64::MAX,
        maximum_contour_scratch_bytes: u64::MAX,
        maximum_contour_result_bytes: u64::MAX,
        maximum_total_known_payload_bytes: u64::MAX,
        shared_resource_budget: None,
        scratch_io_counts: Some(scratch_io_counts.clone()),
    };
    let estimate = GraphSession::preflight_object_marker_out_of_core(
        preflight_graph,
        preflight_input,
        preflight_output,
        descriptor,
        options.clone(),
    )
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    options.maximum_scratch_payload_bytes = estimate.scratch_bytes;
    options.maximum_host_payload_bytes = estimate.host_bytes;
    options.maximum_gpu_payload_bytes = estimate.gpu_bytes;
    options.maximum_transfer_staging_bytes = estimate.transfer_staging_bytes;
    options.maximum_contour_scratch_bytes = estimate.contour_scratch_bytes;
    options.maximum_contour_result_bytes = estimate.contour_result_bytes;
    options.maximum_total_known_payload_bytes = estimate.total_known_payload_bytes;
    options.shared_resource_budget = Some(
        motionforge::graph::ObjectMarkerOutOfCoreResourceBudget::new(
            estimate.total_known_payload_bytes,
        ),
    );

    let (graph, input, output) = out_of_core_graph(descriptor.image, config)?;
    let result = Arc::new(Mutex::new(OutOfCoreExampleResult::default()));
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph,
        input,
        output,
        descriptor,
        OutOfCoreRgbaSource {
            pixels,
            width: WIDTH,
        },
        OutOfCoreExampleSink(result.clone()),
        options,
    )
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;

    let (label_pages, contour_rings) = loop {
        match session
            .poll_object_marker_out_of_core()
            .map_err(|error| Error::InvalidArgument(error.to_string()))?
        {
            Some(ObjectMarkerOutOfCoreEvent::Complete {
                label_pages,
                contour_rings,
            }) => break (label_pages, contour_rings),
            Some(ObjectMarkerOutOfCoreEvent::Progress { .. }) | None => {
                std::thread::yield_now();
            }
        }
    };
    drop(session);
    let scratch_read_bytes = scratch_io_counts.bytes_read();
    let scratch_written_bytes = scratch_io_counts.bytes_written();
    if scratch_io_counts.overflowed() || scratch_read_bytes == 0 || scratch_written_bytes == 0 {
        return Err(Error::InvalidArgument(
            "Object Marker OOC scratch-I/O counters did not report exact transfers".into(),
        ));
    }
    println!(
        "Object Marker OOC logical scratch I/O: {} bytes read, {} bytes written",
        scratch_read_bytes, scratch_written_bytes
    );

    let mut result = result
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !result.committed
        || result.labels.len() != (WIDTH * HEIGHT) as usize
        || result.rings.len() as u64 != contour_rings
        || label_pages != WIDTH.div_ceil(PAGE_WIDTH) as u64 * HEIGHT.div_ceil(PAGE_HEIGHT) as u64
    {
        return Err(Error::InvalidArgument(
            "out-of-core Object Marker did not commit every label page and contour ring".into(),
        ));
    }
    let labels = std::mem::take(&mut result.labels);
    let rings = std::mem::take(&mut result.rings);
    drop(result);
    write_sequence(
        &root.join("output/out-of-core-labels-%03d.png"),
        colorize_out_of_core_labels(&labels),
        WIDTH,
        HEIGHT,
    )?;
    fs::write(
        root.join("output/out-of-core-contours.txt"),
        rings
            .iter()
            .map(|ring| {
                format!(
                    "{} {} {}\n",
                    ring.label.unwrap_or(0),
                    ring.signed_area2,
                    ring.vertices.len()
                )
            })
            .collect::<String>(),
    )?;
    Ok(())
}

fn out_of_core_graph(
    descriptor: motionforge::TextureDesc,
    config: ObjectMarkerConfig,
) -> Result<(
    RenderGraph,
    motionforge::graph::TextureId,
    motionforge::graph::ObjectMarkerOutput,
)> {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let output = graph
        .attach(ObjectMarkerNode::with_config(input, config))
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    Ok((graph, input, output))
}

struct OutOfCoreRgbaSource {
    pixels: Vec<u8>,
    width: u32,
}

impl ObjectMarkerOutOfCorePageSource for OutOfCoreRgbaSource {
    fn read_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        destination: &mut [u8],
        cancellation: &CancellationToken,
    ) -> std::io::Result<usize> {
        let expected = extent[0] as usize * extent[1] as usize * 4;
        if destination.len() != expected {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "out-of-core source received a page with the wrong byte length",
            ));
        }
        for row in 0..extent[1] {
            if cancellation.is_cancelled() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "out-of-core example source cancelled",
                ));
            }
            let source_start = ((origin[1] + row) * self.width + origin[0]) as usize * 4;
            let destination_start = row as usize * extent[0] as usize * 4;
            let row_bytes = extent[0] as usize * 4;
            destination[destination_start..destination_start + row_bytes]
                .copy_from_slice(&self.pixels[source_start..source_start + row_bytes]);
        }
        Ok(expected)
    }
}

#[derive(Default)]
struct OutOfCoreExampleResult {
    width: u32,
    height: u32,
    expected_pages: u64,
    pages_written: u64,
    labels: Vec<u32>,
    rings: Vec<StitchedContourRing>,
    active: bool,
    committed: bool,
}

struct OutOfCoreExampleSink(Arc<Mutex<OutOfCoreExampleResult>>);

impl ObjectMarkerOutOfCoreResultSink for OutOfCoreExampleSink {
    fn begin(&mut self, extent: Extent, expected_label_pages: u64) -> std::io::Result<()> {
        let mut result = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if result.active || result.committed || extent.depth != 1 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "invalid out-of-core example output transaction",
            ));
        }
        result.width = extent.width;
        result.height = extent.height;
        result.expected_pages = expected_label_pages;
        result
            .labels
            .resize((extent.width * extent.height) as usize, 0);
        result.active = true;
        Ok(())
    }

    fn write_label_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        labels: &[u32],
        cancellation: &CancellationToken,
    ) -> std::io::Result<()> {
        let mut result = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !result.active
            || cancellation.is_cancelled()
            || page_index != result.pages_written
            || labels.len() != (extent[0] * extent[1]) as usize
            || origin[0] + extent[0] > result.width
            || origin[1] + extent[1] > result.height
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "invalid or cancelled out-of-core example label page",
            ));
        }
        for row in 0..extent[1] {
            let source_start = (row * extent[0]) as usize;
            let destination_start = ((origin[1] + row) * result.width + origin[0]) as usize;
            let row_len = extent[0] as usize;
            result.labels[destination_start..destination_start + row_len]
                .copy_from_slice(&labels[source_start..source_start + row_len]);
        }
        result.pages_written += 1;
        Ok(())
    }

    fn write_contour_ring(
        &mut self,
        ring: StitchedContourRing,
        cancellation: &CancellationToken,
    ) -> std::io::Result<()> {
        if cancellation.is_cancelled() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "out-of-core example contour write cancelled",
            ));
        }
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .rings
            .push(ring);
        Ok(())
    }

    fn commit(&mut self) -> std::io::Result<()> {
        let mut result = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !result.active || result.pages_written != result.expected_pages {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "out-of-core example transaction is incomplete",
            ));
        }
        result.active = false;
        result.committed = true;
        Ok(())
    }

    fn abort(&mut self) -> std::io::Result<()> {
        let mut result = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        result.active = false;
        result.committed = false;
        result.labels.clear();
        result.rings.clear();
        Ok(())
    }
}

fn colorize_out_of_core_labels(labels: &[u32]) -> Vec<u8> {
    labels
        .iter()
        .flat_map(|label| match *label {
            0 | 1 => [0, 0, 0, 255],
            u32::MAX => [255, 255, 255, 255],
            _ => [220, 64, 64, 255],
        })
        .collect()
}

struct ScratchDirectoryGuard(PathBuf);

impl Drop for ScratchDirectoryGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

static NEXT_EXAMPLE_TEMP_DIR_ID: AtomicU64 = AtomicU64::new(0);

fn create_unique_temp_dir(parent: &Path, prefix: &str) -> Result<PathBuf> {
    for _ in 0..32 {
        let sequence = NEXT_EXAMPLE_TEMP_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!(".{prefix}-{}-{sequence}", std::process::id()));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }
    Err(Error::InvalidArgument(
        "could not allocate a unique Object Marker temporary directory".into(),
    ))
}

fn color() -> ColorMetadata {
    ColorMetadata {
        color_space: ColorSpace::Srgb,
        alpha_mode: AlphaMode::Opaque,
    }
}

fn validate_autosplit_labels(first: u32, second: u32) -> Result<()> {
    if first <= 1 || second <= 1 || first == second || first == u32::MAX || second == u32::MAX {
        return Err(Error::InvalidArgument(
            "autosplit did not separate both objects".into(),
        ));
    }
    Ok(())
}

enum LabelReference<'a> {
    Record(&'a mut fs::File),
    Compare(&'a mut fs::File),
}

fn gpu_object_marker_contour_stream(
    image: ImageBuffer,
    config: motionforge::graph::ObjectMarkerConfig,
    first_point: [u32; 2],
    second_point: [u32; 2],
    mut label_reference: Option<LabelReference<'_>>,
) -> Result<(
    Vec<u8>,
    Vec<motionforge::algorithms::StitchedContourRing>,
    u32,
    u32,
)> {
    use motionforge::algorithms::{
        ContourEdgeStitcher, ContourStitchBudget, ObjectContourLabelBandAssembler,
        add_object_contour_edge_page_to_graph,
    };
    use motionforge::graph::ObjectMarkerNode;
    use motionforge::prelude::{FrameDesc, TextureDesc, TextureUsage};
    use motionforge::{BufferOutputStreamEvent, BufferRange, Timestamp};

    const MAX_CORE_ROWS: u32 = 64;
    let width = image.width;
    let height = image.height;
    let pixels = image.pixels.clone();
    let descriptor = image.as_frame_desc();
    let pixel_count = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| Error::InvalidArgument("Object Marker pixel count overflow".into()))?;
    let label_bytes = pixel_count
        .checked_mul(4)
        .ok_or_else(|| Error::InvalidArgument("Object Marker label size overflow".into()))?;
    let total_bytes = label_bytes
        .checked_add(4)
        .ok_or_else(|| Error::InvalidArgument("Object Marker status size overflow".into()))?;
    let row_bytes = u64::from(width)
        .checked_mul(4)
        .filter(|bytes| *bytes != 0)
        .ok_or_else(|| Error::InvalidArgument("Object Marker row size is invalid".into()))?;
    let core_rows = height.clamp(1, MAX_CORE_ROWS);
    let input_page_bytes = row_bytes
        .checked_mul(u64::from(core_rows))
        .ok_or_else(|| Error::InvalidArgument("Object Marker page size overflow".into()))?;
    let retained_label_bytes = 4_u64
        .checked_mul(u64::from(width))
        .and_then(|value| value.checked_mul(u64::from(core_rows + 1)))
        .ok_or_else(|| Error::InvalidArgument("Object Marker assembler budget overflow".into()))?;
    let padded_width = width.checked_add(2).ok_or_else(|| {
        Error::InvalidArgument("Object Marker contour page width overflow".into())
    })?;
    let padded_height = core_rows.checked_add(2).ok_or_else(|| {
        Error::InvalidArgument("Object Marker contour page height overflow".into())
    })?;
    let padded_page_bytes = 4_u64
        .checked_mul(u64::from(padded_width))
        .and_then(|value| value.checked_mul(u64::from(padded_height)))
        .ok_or_else(|| Error::InvalidArgument("Object Marker contour page size overflow".into()))?;
    let assembler_host_budget = input_page_bytes
        .checked_add(retained_label_bytes)
        .and_then(|value| value.checked_add(padded_page_bytes))
        .ok_or_else(|| Error::InvalidArgument("Object Marker assembler budget overflow".into()))?;

    let page_texture = TextureDesc::rgba8_2d(
        padded_width,
        padded_height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut page_graph = RenderGraph::new();
    let page_input = page_graph
        .import_texture(page_texture)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    page_graph
        .add_upload(
            page_input,
            vec![
                0;
                page_texture.byte_size().ok_or_else(|| {
                    Error::InvalidArgument("Object Marker page texture size overflow".into())
                })?
            ],
        )
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let gpu_page = add_object_contour_edge_page_to_graph(&mut page_graph, page_input, 16 << 20)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let mut page_session = GraphSession::new_buffer_output(
        page_graph,
        page_input,
        gpu_page.buffer,
        BufferRange::new(0, gpu_page.byte_len),
        1,
    )
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor.image)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    graph
        .add_upload(input, pixels.clone())
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let marker = graph
        .attach(
            ObjectMarkerNode::for_contour_stream(input, config)
                .map_err(|error| Error::InvalidArgument(error.to_string()))?,
        )
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let mut label_session = GraphSession::new_buffer_output_stream(
        graph,
        input,
        marker.labels_and_status,
        BufferRange::new(0, total_bytes),
        input_page_bytes,
        1,
    )
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;

    let mut assembler = ObjectContourLabelBandAssembler::new(
        width,
        height,
        core_rows,
        input_page_bytes,
        assembler_host_budget,
    )
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let mut stitcher = ContourEdgeStitcher::new(
        width,
        height,
        width,
        core_rows,
        ContourStitchBudget {
            scratch_bytes: 64 * 1024 * 1024,
            result_bytes: 64 * 1024 * 1024,
        },
    )
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let page_descriptor = FrameDesc {
        image: page_texture,
        color: color(),
        timestamp: Timestamp(descriptor.timestamp.0),
        index: descriptor.index,
    };
    let mut contour_pages = MarkerContourBandDrain {
        gpu_page: &gpu_page,
        page_session: &mut page_session,
        stitcher: &mut stitcher,
        page_texture,
        image_extent: [width, height],
        descriptor: page_descriptor,
        next_output_y: 0,
    };

    let mut display = vec![
        0_u8;
        usize::try_from(pixel_count * 4).map_err(|_| Error::InvalidArgument(
            "Object Marker display size overflow".into()
        ))?
    ];
    let mut first_label = None;
    let mut first_center = None;
    let mut second_center = None;
    let mut labels_consumed = 0_u64;
    let mut bytes_seen = 0_u64;
    let mut page_count = 0_u64;
    let mut status = None;
    label_session
        .submit_buffer(descriptor, pixels)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;

    loop {
        match label_session
            .poll_buffer_page()
            .map_err(|error| Error::InvalidArgument(error.to_string()))?
        {
            Some(BufferOutputStreamEvent::Page(mut page)) => {
                if page.descriptor != descriptor
                    || page.range.offset != bytes_seen
                    || page.range.size != page.bytes.len() as u64
                {
                    return Err(Error::InvalidArgument(
                        "Object Marker label stream returned a gap or mismatched frame".into(),
                    ));
                }
                let page_end = page
                    .range
                    .offset
                    .checked_add(page.range.size)
                    .ok_or_else(|| Error::InvalidArgument("label page range overflow".into()))?;
                if page_end > total_bytes {
                    return Err(Error::InvalidArgument(
                        "Object Marker label stream exceeded its selected range".into(),
                    ));
                }
                let status_bytes = if page.range.offset <= label_bytes && page_end > label_bytes {
                    let start = usize::try_from(label_bytes - page.range.offset).map_err(|_| {
                        Error::InvalidArgument("status page offset overflow".into())
                    })?;
                    Some(
                        page.bytes[start..start + 4]
                            .try_into()
                            .map_err(|_| Error::InvalidArgument("malformed status bytes".into()))?,
                    )
                } else {
                    None
                };
                let label_end = page_end.min(label_bytes);
                if page.range.offset < label_end {
                    if page.range.offset != labels_consumed {
                        return Err(Error::InvalidArgument(
                            "Object Marker label stream duplicated or skipped label bytes".into(),
                        ));
                    }
                    let label_len =
                        usize::try_from(label_end - page.range.offset).map_err(|_| {
                            Error::InvalidArgument("Object Marker label page size overflow".into())
                        })?;
                    if !label_len.is_multiple_of(4) || !page.range.offset.is_multiple_of(row_bytes)
                    {
                        return Err(Error::InvalidArgument(
                            "Object Marker label stream page is not row aligned".into(),
                        ));
                    }
                    let label_slice = &page.bytes[..label_len];
                    for (offset, word) in label_slice.as_chunks::<4>().0.iter().enumerate() {
                        let index = page.range.offset / 4 + offset as u64;
                        let label = u32::from_ne_bytes(*word);
                        if label > 1 && label != u32::MAX {
                            let first = *first_label.get_or_insert(label);
                            let pixel = if label == first {
                                [220, 64, 64, 255]
                            } else {
                                [64, 160, 255, 255]
                            };
                            let display_offset = usize::try_from(index * 4).map_err(|_| {
                                Error::InvalidArgument(
                                    "Object Marker display offset overflow".into(),
                                )
                            })?;
                            display[display_offset..display_offset + 4].copy_from_slice(&pixel);
                        } else if label == u32::MAX {
                            let display_offset = usize::try_from(index * 4).map_err(|_| {
                                Error::InvalidArgument(
                                    "Object Marker display offset overflow".into(),
                                )
                            })?;
                            display[display_offset..display_offset + 4]
                                .copy_from_slice(&[255, 255, 255, 255]);
                        }
                        if index
                            == u64::from(first_point[1]) * u64::from(width)
                                + u64::from(first_point[0])
                        {
                            first_center = Some(label);
                        }
                        if index
                            == u64::from(second_point[1]) * u64::from(width)
                                + u64::from(second_point[0])
                        {
                            second_center = Some(label);
                        }
                    }
                    match label_reference.as_mut() {
                        Some(LabelReference::Record(file)) => file.write_all(label_slice)?,
                        Some(LabelReference::Compare(file)) => {
                            let mut reference_chunk = [0_u8; 4096];
                            for chunk in label_slice.chunks(reference_chunk.len()) {
                                file.read_exact(&mut reference_chunk[..chunk.len()])?;
                                if reference_chunk[..chunk.len()] != *chunk {
                                    return Err(Error::InvalidArgument(
                                        "floating-point Object Marker labels differ from the RGBA8 reference".into(),
                                    ));
                                }
                            }
                        }
                        None => {}
                    }
                    page.bytes.truncate(label_len);
                    assembler
                        .push_range(page.range.offset, page.bytes)
                        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
                    labels_consumed = label_end;
                    contour_pages.drain(&mut assembler)?;
                }
                let status_start = page.range.offset.max(label_bytes);
                let status_end = page_end.min(total_bytes);
                if status_start < status_end {
                    if status_start != label_bytes || status_end != total_bytes || status.is_some()
                    {
                        return Err(Error::InvalidArgument(
                            "Object Marker label stream returned malformed status bytes".into(),
                        ));
                    }
                    let code =
                        u32::from_ne_bytes(status_bytes.ok_or_else(|| {
                            Error::InvalidArgument("missing status bytes".into())
                        })?);
                    if code != 0 {
                        return Err(Error::InvalidArgument(format!(
                            "Object Marker label status {code}"
                        )));
                    }
                    status = Some(code);
                }
                bytes_seen = page_end;
                page_count += 1;
            }
            Some(BufferOutputStreamEvent::Complete {
                descriptor: completed_descriptor,
                total_bytes: completed_bytes,
                page_count: completed_pages,
                graph_submissions,
                continuation_submissions: _,
                readback_submissions,
            }) => {
                let expected_pages = total_bytes.div_ceil(input_page_bytes);
                if completed_descriptor != descriptor
                    || completed_bytes != total_bytes
                    || completed_pages != page_count
                    || completed_pages != expected_pages
                    || readback_submissions != page_count
                    || graph_submissions == 0
                    || bytes_seen != total_bytes
                    || labels_consumed != label_bytes
                    || status != Some(0)
                {
                    return Err(Error::InvalidArgument(
                        "Object Marker label stream completed without exact labels and status"
                            .into(),
                    ));
                }
                if let Some(LabelReference::Compare(file)) = label_reference.as_mut() {
                    let mut trailing = [0_u8; 1];
                    if file.read(&mut trailing)? != 0 {
                        return Err(Error::InvalidArgument(
                            "floating-point Object Marker label stream is longer than RGBA8 reference".into(),
                        ));
                    }
                }
                break;
            }
            Some(BufferOutputStreamEvent::Cancelled { .. }) => {
                return Err(Error::InvalidArgument(
                    "Object Marker label stream was unexpectedly cancelled".into(),
                ));
            }
            None => std::thread::yield_now(),
        }
    }

    assembler
        .finish()
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    contour_pages.drain(&mut assembler)?;
    if contour_pages.next_output_y != height {
        return Err(Error::InvalidArgument(
            "Object Marker contour bands did not cover the full image".into(),
        ));
    }
    let first = first_center
        .ok_or_else(|| Error::InvalidArgument("first autosplit label is missing".into()))?;
    let second = second_center
        .ok_or_else(|| Error::InvalidArgument("second autosplit label is missing".into()))?;
    validate_autosplit_labels(first, second)?;
    if first_label != Some(first) {
        return Err(Error::InvalidArgument(
            "first streamed component did not match the left autosplit object".into(),
        ));
    }
    Ok((
        display,
        stitcher
            .finish()
            .map_err(|error| Error::InvalidArgument(error.to_string()))?,
        first,
        second,
    ))
}

struct MarkerContourBandDrain<'a> {
    gpu_page: &'a motionforge::algorithms::GpuObjectContourEdgePage,
    page_session: &'a mut GraphSession,
    stitcher: &'a mut motionforge::algorithms::ContourEdgeStitcher,
    page_texture: motionforge::TextureDesc,
    image_extent: [u32; 2],
    descriptor: motionforge::prelude::FrameDesc,
    next_output_y: u32,
}

impl MarkerContourBandDrain<'_> {
    fn drain(
        &mut self,
        assembler: &mut motionforge::algorithms::ObjectContourLabelBandAssembler,
    ) -> Result<()> {
        while let Some(page) = assembler.next_page() {
            let page = page.map_err(|error| Error::InvalidArgument(error.to_string()))?;
            if page.origin[1] != self.next_output_y
                || page.texture_extent[0] != self.page_texture.extent.width
            {
                return Err(Error::InvalidArgument(
                    "assembled Object Marker contour band is out of order or has a wrong width"
                        .into(),
                ));
            }
            let target_stride = usize::try_from(self.page_texture.extent.width * 4)
                .map_err(|_| Error::InvalidArgument("contour page row size overflow".into()))?;
            let source_stride = usize::try_from(page.texture_extent[0] * 4)
                .map_err(|_| Error::InvalidArgument("assembled page row size overflow".into()))?;
            let target_height = usize::try_from(self.page_texture.extent.height)
                .map_err(|_| Error::InvalidArgument("contour page height overflow".into()))?;
            let source_height = usize::try_from(page.texture_extent[1])
                .map_err(|_| Error::InvalidArgument("assembled page height overflow".into()))?;
            let mut padded_pixels = vec![0_u8; target_stride * target_height];
            for row in 0..source_height {
                let source_start = row * source_stride;
                let target_start = row * target_stride;
                padded_pixels[target_start..target_start + source_stride]
                    .copy_from_slice(&page.pixels[source_start..source_start + source_stride]);
            }
            self.page_session
                .submit_buffer(self.descriptor, padded_pixels)
                .map_err(|error| Error::InvalidArgument(error.to_string()))?;
            let words = loop {
                if let Some((_, readback)) = self
                    .page_session
                    .poll_buffer_completed()
                    .map_err(|error| Error::InvalidArgument(error.to_string()))?
                {
                    break readback
                        .into_u32s()
                        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
                }
                std::thread::yield_now();
            };
            let records = self
                .gpu_page
                .decode(&words, self.image_extent, page.origin, page.valid_extent)
                .map_err(|error| Error::InvalidArgument(error.to_string()))?;
            self.stitcher
                .push_page(page.origin, page.valid_extent, &records)
                .map_err(|error| Error::InvalidArgument(error.to_string()))?;
            self.next_output_y = self
                .next_output_y
                .checked_add(page.valid_extent[1])
                .ok_or_else(|| Error::InvalidArgument("contour output row overflow".into()))?;
        }
        Ok(())
    }
}

fn gpu_contour_summary(width: u32, height: u32, pixels: &[u8]) -> Result<String> {
    let labels = pixels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| if pixel[0] >= 128 { 2 } else { 0 })
        .collect::<Vec<_>>();
    let rings = gpu_label_contours(width, height, &labels)?;
    Ok(rings
        .iter()
        .map(|ring| format!("{} {}\n", ring.signed_area2, ring.vertices.len()))
        .collect())
}

fn gpu_label_contours(
    width: u32,
    height: u32,
    labels: &[u32],
) -> Result<Vec<motionforge::algorithms::StitchedContourRing>> {
    use motionforge::algorithms::{
        ContourEdgeStitcher, ContourStitchBudget, ObjectContourLabelPages,
        add_object_contour_edge_page_to_graph,
    };
    use motionforge::{BufferRange, FrameDesc, Timestamp};

    let (page_width, page_height) = (128_u32, 128_u32);
    let mut pages =
        ObjectContourLabelPages::new(width, height, page_width, page_height, labels, 1 << 20)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let page_texture = motionforge::TextureDesc::rgba8_2d(
        page_width + 2,
        page_height + 2,
        motionforge::TextureUsage::SAMPLED | motionforge::TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(page_texture)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    graph
        .add_upload(
            input,
            vec![
                0;
                page_texture.byte_size().ok_or_else(|| {
                    Error::InvalidArgument("contour page texture size overflow".into())
                })?
            ],
        )
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let page_output = add_object_contour_edge_page_to_graph(&mut graph, input, 16 << 20)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let mut session = GraphSession::new_buffer_output(
        graph,
        input,
        page_output.buffer,
        BufferRange::new(0, page_output.byte_len),
        1,
    )
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let page_descriptor = FrameDesc {
        image: page_texture,
        color: color(),
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let mut stitcher = ContourEdgeStitcher::new(
        width,
        height,
        page_width,
        page_height,
        ContourStitchBudget {
            scratch_bytes: 64 * 1024 * 1024,
            result_bytes: 64 * 1024 * 1024,
        },
    )
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    for page in &mut pages {
        let page = page.map_err(|error| Error::InvalidArgument(error.to_string()))?;
        session
            .submit_buffer(page_descriptor, page.pixels)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        let words = loop {
            if let Some((_, readback)) = session
                .poll_buffer_completed()
                .map_err(|error| Error::InvalidArgument(error.to_string()))?
            {
                break readback
                    .into_u32s()
                    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
            }
            std::thread::yield_now();
        };
        let records = page_output
            .decode(&words, [width, height], page.origin, page.valid_extent)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
        stitcher
            .push_page(page.origin, page.valid_extent, &records)
            .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    }
    let rings = stitcher
        .finish()
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    Ok(rings)
}

fn draw_contour_overlay(
    width: u32,
    height: u32,
    mut pixels: Vec<u8>,
    rings: &[motionforge::algorithms::StitchedContourRing],
) -> Vec<u8> {
    const COLORS: [[u8; 3]; 2] = [[255, 32, 32], [32, 255, 96]];
    for (ring_index, ring) in rings.iter().enumerate() {
        let color = COLORS[ring_index % COLORS.len()];
        for index in 0..ring.vertices.len() {
            let start = ring.vertices[index];
            let end = ring.vertices[(index + 1) % ring.vertices.len()];
            let (mut x, mut y) = (start.x as i32, start.y as i32);
            let (end_x, end_y) = (end.x as i32, end.y as i32);
            let dx = (end_x - x).abs();
            let step_x = if x < end_x { 1 } else { -1 };
            let dy = -(end_y - y).abs();
            let step_y = if y < end_y { 1 } else { -1 };
            let mut error = dx + dy;
            loop {
                if x >= 0 && y >= 0 && x < width as i32 && y < height as i32 {
                    let offset = (y as usize * width as usize + x as usize) * 4;
                    pixels[offset..offset + 4]
                        .copy_from_slice(&[color[0], color[1], color[2], 255]);
                }
                if x == end_x && y == end_y {
                    break;
                }
                let doubled = 2 * error;
                if doubled >= dy {
                    error += dy;
                    x += step_x;
                }
                if doubled <= dx {
                    error += dx;
                    y += step_y;
                }
            }
        }
    }
    pixels
}

fn write_sequence(pattern: &Path, pixels: Vec<u8>, width: u32, height: u32) -> Result<()> {
    let image = ImageBuffer::rgba8(width, height, pixels, color())?;
    let envelope = FrameEnvelope::new(0, 0.0, FramePayload::Packed(image))?;
    let mut writer = FrameWriter::open(Output::Sequence {
        pattern: pattern.to_path_buf(),
        format: SequenceFormat::Png,
        frame_rate: FrameRate::new(1, 1)?,
        start_number: 1,
    })?;
    writer.write_envelope(&envelope)?;
    writer.finish()?;
    Ok(())
}
