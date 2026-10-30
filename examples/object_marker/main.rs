use motionforge::algorithms::{
    BinaryMorphologyConfig, GaussianAdaptiveThreshold, HslThreshold, MorphologyOperation,
    MorphologyRadius, MorphologyTransform,
};
use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, Error, FrameEnvelope, FramePayload, FrameRate, FrameSink,
    FrameStream, FrameWriter, GraphSession, ImageBuffer, Output, RenderGraph, Result,
    SequenceFormat,
};
use std::{
    fs,
    path::{Path, PathBuf},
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
        use motionforge::graph::{
            GraphOutputs, ObjectMarkerComponentSolver, ObjectMarkerConfig, ObjectMarkerNode,
            OutputBinding, OutputResource,
        };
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
        let image = ImageBuffer::rgba8(w, h, source.clone(), color())?;
        let descriptor = image.as_frame_desc();
        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(descriptor.image)
            .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        graph
            .add_upload(input, source.clone())
            .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        let component_solver =
            match std::env::var("MOTIONFORGE_OBJECT_MARKER_COMPONENT_SOLVER").as_deref() {
                Ok("synchronous") | Err(std::env::VarError::NotPresent) => {
                    ObjectMarkerComponentSolver::Synchronous
                }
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
        let marker_output = graph
            .attach(ObjectMarkerNode::with_config(
                input,
                ObjectMarkerConfig {
                    component_solver,
                    component_iteration_budget,
                    watershed_iteration_budget: 256,
                    ..ObjectMarkerConfig::default()
                },
            ))
            .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        let labels = marker_output.labels_and_status;
        let contours = marker_output
            .contours
            .ok_or_else(|| Error::InvalidArgument("missing configured contour output".into()))?;
        let outputs = GraphOutputs::try_new(vec![
            OutputBinding::new("contours", OutputResource::Buffer(contours.buffer))
                .with_buffer_range(motionforge::BufferRange::new(0, contours.byte_len)),
            OutputBinding::new("labels", OutputResource::Buffer(labels)),
        ])
        .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        let mut session = GraphSession::new_outputs(graph, input, outputs, 1)
            .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        session
            .submit_outputs(descriptor, source)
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
        let mut output_values = batch.outputs.into_iter();
        let motionforge::GraphOutputValue::Buffer(edge_readback) =
            output_values.next().unwrap().value
        else {
            return Err(Error::InvalidArgument("missing contour edge output".into()));
        };
        let motionforge::GraphOutputValue::Buffer(label_readback) =
            output_values.next().unwrap().value
        else {
            return Err(Error::InvalidArgument(
                "missing watershed label output".into(),
            ));
        };
        let edge_words = edge_readback
            .into_u32s()
            .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        let values = label_readback
            .into_u32s()
            .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        let rings = contours
            .decode(&edge_words, Some(&values))
            .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        if values[(w * h) as usize] != 0 {
            return Err(Error::InvalidArgument(format!(
                "autosplit status {}",
                values[(w * h) as usize]
            )));
        }
        let first = values[(180 * w + 280) as usize];
        let second = values[(180 * w + 360) as usize];
        if first <= 1 || second <= 1 || first == second || first == u32::MAX || second == u32::MAX {
            return Err(Error::InvalidArgument(
                "autosplit did not separate both objects".into(),
            ));
        }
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
        let display: Vec<u8> = values[..(w * h) as usize]
            .iter()
            .flat_map(|&label| match label {
                0 | 1 => [0, 0, 0, 255],
                u32::MAX => [255, 255, 255, 255],
                value if value == first => [220, 64, 64, 255],
                _ => [64, 160, 255, 255],
            })
            .collect();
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
    }
    Ok(())
}

fn color() -> ColorMetadata {
    ColorMetadata {
        color_space: ColorSpace::Srgb,
        alpha_mode: AlphaMode::Opaque,
    }
}

fn gpu_contour_summary(width: u32, height: u32, pixels: &[u8]) -> Result<String> {
    use motionforge::BufferRange;
    use motionforge::algorithms::add_object_contour_edges_to_graph;
    let image = ImageBuffer::rgba8(width, height, pixels.to_vec(), color())?;
    let descriptor = image.as_frame_desc();
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor.image)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    graph
        .add_upload(input, pixels.to_vec())
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let contours = add_object_contour_edges_to_graph(&mut graph, input)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let mut session = GraphSession::new_buffer_output(
        graph,
        input,
        contours.buffer,
        BufferRange::new(0, contours.byte_len),
        1,
    )
    .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    session
        .submit_buffer(descriptor, pixels.to_vec())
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
    let rings = contours
        .decode(&words, None)
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    Ok(rings
        .iter()
        .map(|ring| format!("{} {}\n", ring.signed_area2, ring.vertices.len()))
        .collect())
}

fn draw_contour_overlay(
    width: u32,
    height: u32,
    mut pixels: Vec<u8>,
    rings: &[motionforge::algorithms::GpuContourRing],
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
