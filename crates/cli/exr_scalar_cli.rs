//! Graph-backed copying of selected native Half and Float EXR planes.

use std::path::Path;

use motionforge::{
    GraphOutputValue, GraphSession,
    graph::{
        GraphInputs, GraphOutputs, GraphSessionInput, InputBinding, InputResource, OutputBinding,
        OutputResource, RenderGraph, TextureCopyNode,
    },
    io::{Error, ImageDocument, PlaneSelection, Result},
    prelude::{
        AlphaMode, ColorMetadata, ColorSpace, Extent, FrameDesc, ResourceDimension, TextureDesc,
        TextureUsage, Timestamp,
    },
};

pub(crate) fn copy_selected_planes(
    input: &Path,
    layer: String,
    channels: &str,
    output: &Path,
) -> Result<()> {
    crate::artifact_file::validate_artifact_destination(output)?;
    let channel_names = channels.split(',').collect::<Vec<_>>();
    if channel_names.iter().any(|name| name.is_empty()) {
        return Err(Error::InvalidArgument(
            "EXR scalar copy requires a nonempty name for each channel".into(),
        ));
    }
    let mut document = ImageDocument::read(input)?;
    let mut planes = document.select_scalar_planes(PlaneSelection::new(&layer, channel_names))?;
    let mut graph = RenderGraph::new();
    let mut inputs = Vec::with_capacity(planes.len());
    let mut outputs = Vec::with_capacity(planes.len());
    let descriptors = planes
        .iter()
        .map(|plane| TextureDesc {
            dimension: ResourceDimension::D2,
            extent: Extent::new_2d(plane.width, plane.height),
            format: plane.format,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
            mip_levels: 1,
            array_layers: 1,
        })
        .collect::<Vec<_>>();
    for (plane, descriptor) in planes.iter().zip(&descriptors) {
        let input = graph.import_texture(*descriptor).map_err(exr_graph_error)?;
        let copy = graph
            .attach(TextureCopyNode::new(input))
            .map_err(exr_graph_error)?;
        inputs.push(InputBinding::new(
            plane.channel_name.clone(),
            InputResource::Texture(input),
        ));
        outputs.push(OutputBinding::new(
            plane.channel_name.clone(),
            OutputResource::Texture(copy),
        ));
    }
    let primary = planes.first().ok_or_else(|| {
        Error::InvalidArgument("EXR scalar copy did not select any channels".into())
    })?;
    let mut session = GraphSession::new_with_inputs(
        graph,
        GraphInputs::try_new(inputs).map_err(exr_graph_error)?,
        &primary.channel_name,
        GraphOutputs::try_new(outputs).map_err(exr_graph_error)?,
        1,
    )
    .map_err(exr_graph_error)?;
    let payloads = planes
        .iter()
        .map(|plane| GraphSessionInput {
            name: &plane.channel_name,
            pixels: &plane.pixels,
        })
        .collect::<Vec<_>>();
    session
        .submit_inputs(
            FrameDesc {
                image: descriptors[0],
                color: ColorMetadata {
                    color_space: ColorSpace::Linear,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            },
            &payloads,
        )
        .map_err(exr_graph_error)?;
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().map_err(exr_graph_error)? {
            break batch;
        }
        std::thread::yield_now();
    };
    if batch.outputs.len() != planes.len() {
        return Err(exr_graph_error("unexpected output count"));
    }
    for (plane, output) in planes.iter_mut().zip(batch.outputs) {
        let GraphOutputValue::Texture { descriptor, pixels } = output.value else {
            return Err(exr_graph_error(format!(
                "output {} is not a scalar texture",
                output.name
            )));
        };
        if output.name != plane.channel_name
            || descriptor.format != plane.format
            || descriptor.extent != Extent::new_2d(plane.width, plane.height)
        {
            return Err(exr_graph_error(format!(
                "output {} does not match the selected EXR plane",
                output.name
            )));
        }
        plane.pixels = pixels;
        document.replace_scalar_plane(&layer, plane)?;
    }
    crate::artifact_file::write_atomic_artifact(output, |temporary| document.write(temporary))
}

fn exr_graph_error(error: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("EXR scalar copy: {error}"))
}
