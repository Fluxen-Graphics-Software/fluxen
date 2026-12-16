//! Stream mixed Half/Float EXR channels through scalar graph textures.

use std::{fs, path::PathBuf};

use motionforge::graph::{
    GraphInputs, GraphSessionInput, InputBinding, InputResource, OutputBinding, OutputResource,
    RenderGraph, TextureCopyNode,
};
use motionforge::io::{ExrSampleType, ImageChannel, ImageDocument, ImageLayer, PlaneSelection};
use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, Extent, FrameDesc, GraphOutputValue, GraphOutputs,
    GraphSession, PixelFormat, ResourceDimension, TextureDesc, TextureUsage, Timestamp,
};

fn main() -> Result<(), String> {
    let output_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("aov_exr/output");
    fs::create_dir_all(&output_dir).map_err(|error| error.to_string())?;
    let input_path = output_dir.join("mixed-aov-input.exr");
    let output_path = output_dir.join("mixed-aov-output.exr");

    let source = source_document()?;
    source
        .write(&input_path)
        .map_err(|error| error.to_string())?;
    let mut document = ImageDocument::read(&input_path).map_err(|error| error.to_string())?;
    let mut planes = document
        .select_scalar_planes(PlaneSelection::new("beauty", ["Z", "confidence"]))
        .map_err(|error| error.to_string())?;

    let mut graph = RenderGraph::new();
    let mut graph_inputs = Vec::with_capacity(planes.len());
    let mut graph_outputs = Vec::with_capacity(planes.len());
    let mut textures = Vec::with_capacity(planes.len());
    let mut copies = Vec::with_capacity(planes.len());
    for plane in &planes {
        let descriptor = scalar_texture(plane.width, plane.height, plane.format);
        let texture = graph
            .import_texture(descriptor)
            .map_err(|error| error.to_string())?;
        let copy = graph
            .attach(TextureCopyNode::new(texture))
            .map_err(|error| error.to_string())?;
        graph_inputs.push(InputBinding::new(
            plane.channel_name.clone(),
            InputResource::Texture(texture),
        ));
        graph_outputs.push(OutputBinding::new(
            plane.channel_name.clone(),
            OutputResource::Texture(copy),
        ));
        textures.push(texture);
        copies.push(copy);
    }

    let inputs = GraphInputs::try_new(graph_inputs).map_err(|error| error.to_string())?;
    let outputs = GraphOutputs::try_new(graph_outputs).map_err(|error| error.to_string())?;
    let primary = planes
        .first()
        .ok_or_else(|| "EXR AOV selection unexpectedly returned no channels".to_owned())?;
    let primary_descriptor = scalar_texture(primary.width, primary.height, primary.format);
    let mut session = GraphSession::new_with_inputs(graph, inputs, "Z", outputs, 1)
        .map_err(|error| error.to_string())?;
    let borrowed_inputs = planes
        .iter()
        .map(|plane| GraphSessionInput {
            name: &plane.channel_name,
            pixels: &plane.pixels,
        })
        .collect::<Vec<_>>();
    session
        .submit_inputs(
            FrameDesc {
                image: primary_descriptor,
                color: ColorMetadata {
                    color_space: ColorSpace::Linear,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            },
            &borrowed_inputs,
        )
        .map_err(|error| error.to_string())?;

    let batch = loop {
        if let Some(batch) = session
            .poll_outputs_completed()
            .map_err(|error| error.to_string())?
        {
            break batch;
        }
        std::thread::yield_now();
    };
    if batch.descriptor.index != 0 || batch.outputs.len() != planes.len() {
        return Err("GraphSession returned unexpected AOV frame metadata or output count".into());
    }
    for (index, output) in batch.outputs.into_iter().enumerate() {
        let expected_format = planes[index].format;
        let GraphOutputValue::Texture { descriptor, pixels } = output.value else {
            return Err(format!("AOV output {} was not a texture", output.name));
        };
        if output.name != planes[index].channel_name || descriptor.format != expected_format {
            return Err(format!("AOV output binding mismatch at index {index}"));
        }
        if pixels != planes[index].pixels {
            return Err(format!(
                "identity copy changed bytes in EXR channel {}",
                planes[index].channel_name
            ));
        }
        planes[index].pixels = pixels;
        document
            .replace_scalar_plane("beauty", &planes[index])
            .map_err(|error| error.to_string())?;
    }
    document
        .write(&output_path)
        .map_err(|error| error.to_string())?;

    println!(
        "wrote mixed Half/Float EXR AOV round trip: {} declared inputs, {} copy outputs, textures {:?}",
        planes.len(),
        copies.len(),
        textures
            .iter()
            .map(|texture| texture.index())
            .collect::<Vec<_>>()
    );
    Ok(())
}

fn source_document() -> Result<ImageDocument, String> {
    ImageDocument::new(
        2,
        2,
        vec![ImageLayer::new(
            "beauty",
            2,
            2,
            vec![
                ImageChannel::new("Z", ExrSampleType::Half, vec![1.25, -2.0, 3.5, 0.5]),
                ImageChannel::new(
                    "confidence",
                    ExrSampleType::Float,
                    vec![0.125, 0.25, 0.5, 1.0],
                ),
                ImageChannel::new("untouched", ExrSampleType::Half, vec![8.0, 4.0, 2.0, 1.0]),
            ],
        )],
    )
    .map_err(|error| error.to_string())
}

fn scalar_texture(width: u32, height: u32, format: PixelFormat) -> TextureDesc {
    TextureDesc {
        dimension: ResourceDimension::D2,
        extent: Extent::new_2d(width, height),
        format,
        usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        mip_levels: 1,
        array_layers: 1,
    }
}
