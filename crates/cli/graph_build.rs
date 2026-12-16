//! CLI graph validation and lowering over host frame descriptors.

use std::{
    collections::{HashMap, HashSet},
    fmt,
};

use motionforge::algorithms::GpuObjectContourEdges;
use motionforge::graph::{
    BlendNode, BloomNode, BlurNode, ExposureNode, GammaNode, GlowNode, GraphInputs, InputBinding,
    InputResource, LevelsNode, MultifocusNode, ObjectMarkerConfig, ObjectMarkerNode,
    OpticalFlareNode, PanoramaNode, RenderGraph, SaturationNode, SharpenNode, ShuffleNode,
    SobelNode, VibranceNode, WarpNode, WhiteBalanceNode,
};
use motionforge::prelude::{FrameDesc, ImageBuffer};
use motionforge::{BufferId, Roi};

use crate::{
    categorical_matte,
    filtergraph::{self, FilterGraph, FilterOperation},
    preview_proxy, preview_roi,
};

pub(crate) type Result<T> = std::result::Result<T, GraphBuildError>;

#[derive(Debug)]
pub(crate) struct GraphBuildError(String);

impl GraphBuildError {
    pub(crate) fn new(message: String) -> Self {
        Self(message)
    }
}

impl fmt::Display for GraphBuildError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl std::error::Error for GraphBuildError {}

#[derive(Clone, Copy)]
pub(crate) enum PreviewGraphInput {
    Original,
    Half,
    Region(Roi),
}

#[derive(Clone, Debug)]
pub(crate) struct PanoramaLayoutOutput {
    pub(crate) output_label: String,
    pub(crate) binding_name: String,
    pub(crate) buffer: BufferId,
    pub(crate) input_labels: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectMarkerBufferKind {
    Labels,
    Contours,
}

#[derive(Clone, Debug)]
pub(crate) struct ObjectMarkerBufferOutput {
    pub(crate) output_label: String,
    pub(crate) buffer: BufferId,
    pub(crate) byte_len: u64,
    pub(crate) extent: motionforge::Extent,
    pub(crate) kind: ObjectMarkerBufferKind,
    pub(crate) contours: Option<GpuObjectContourEdges>,
}

pub(crate) type RenderGraphBuild = (
    RenderGraph,
    GraphInputs,
    HashMap<String, motionforge::TextureId>,
    Vec<PanoramaLayoutOutput>,
    Vec<ObjectMarkerBufferOutput>,
);

pub(crate) struct BlendMatteBinding<'a> {
    pub(crate) output_label: &'a str,
    pub(crate) input_label: &'a str,
    pub(crate) output: motionforge::TextureId,
    pub(crate) source_extent: motionforge::Extent,
    pub(crate) output_extent: motionforge::Extent,
    pub(crate) settings: filtergraph::BlendSettings,
}

/// Checks bindings and arity before any node inputs are indexed during lowering.
pub(crate) fn validate_executable_graph(graph: &FilterGraph) -> Result<()> {
    graph
        .validate_categorical_bindings()
        .map_err(|error| GraphBuildError::new(error.to_string()))?;
    if graph.inputs.is_empty() {
        return Err(GraphBuildError::new(
            "filtergraph execution requires at least one named input".into(),
        ));
    }
    if graph.outputs.is_empty() {
        return Err(GraphBuildError::new(
            "filtergraph execution requires at least one mapped output".into(),
        ));
    }
    for node in &graph.nodes {
        let arity_is_valid = match &node.operation {
            FilterOperation::GaussianBlur(_)
            | FilterOperation::Exposure(_)
            | FilterOperation::Gamma(_)
            | FilterOperation::Saturation(_)
            | FilterOperation::Levels(_)
            | FilterOperation::WhiteBalance(_)
            | FilterOperation::Vibrance(_)
            | FilterOperation::Sharpen(_)
            | FilterOperation::Warp(_)
            | FilterOperation::Glow(_)
            | FilterOperation::Bloom(_)
            | FilterOperation::LensFlare(_)
            | FilterOperation::Sobel => node.inputs.len() == 1,
            FilterOperation::Shuffle(_) => (1..=2).contains(&node.inputs.len()),
            FilterOperation::Blend(_) => (2..=3).contains(&node.inputs.len()),
            FilterOperation::Panorama(_) => !node.inputs.is_empty(),
            FilterOperation::Multifocus(_) => node.inputs.len() >= 2,
            FilterOperation::ObjectMarker(_) => node.inputs.len() == 1,
        };
        if !arity_is_valid {
            return Err(GraphBuildError::new(format!(
                "filter '{}' has invalid input count {} for this operation",
                node.output,
                node.inputs.len()
            )));
        }
    }
    Ok(())
}

/// Lowers a validated CLI graph against caller-supplied host frame descriptors.
pub(crate) fn build_render_graph_with_options<'a>(
    graph_spec: &'a FilterGraph,
    descriptors: &[FrameDesc],
    still_images: Option<&HashMap<String, &ImageBuffer>>,
    animated_lens_flare_nodes: &HashSet<usize>,
    input_geometry: PreviewGraphInput,
    mut matte_bindings: Option<&mut Vec<BlendMatteBinding<'a>>>,
) -> Result<RenderGraphBuild> {
    let color_input_count = graph_spec.color_inputs().count();
    if color_input_count != descriptors.len() {
        return Err(GraphBuildError::new(format!(
            "{color_input_count} graph image inputs require {color_input_count} frame descriptors, received {}",
            descriptors.len()
        )));
    }
    validate_halo_source_colors(graph_spec, descriptors)?;
    let mut graph = RenderGraph::new();
    let mut labels = HashMap::new();
    let mut panorama_layouts = Vec::new();
    let mut object_marker_outputs = Vec::new();
    let mut bindings = Vec::with_capacity(color_input_count);
    let label_sources = categorical_matte::read_sources(graph_spec)
        .map_err(|error| GraphBuildError::new(error.to_string()))?;
    let label_buffers = categorical_matte::attach_sources(&mut graph, label_sources)
        .map_err(|error| GraphBuildError::new(error.to_string()))?;
    for (source, descriptor) in graph_spec.color_inputs().zip(descriptors) {
        let texture = graph
            .import_texture(descriptor.image)
            .map_err(|error| GraphBuildError::new(format!("invalid input texture: {error}")))?;
        let graph_source = match input_geometry {
            PreviewGraphInput::Original => texture,
            PreviewGraphInput::Half => {
                preview_proxy::add_half_resolution(&mut graph, texture, descriptor)?
            }
            PreviewGraphInput::Region(region) => {
                preview_roi::add_crop(&mut graph, texture, region)?
            }
        };
        labels.insert(source.label.clone(), graph_source);
        bindings.push(InputBinding::new(
            source.label.clone(),
            InputResource::Texture(texture),
        ));
    }
    for (node_index, node) in graph_spec.nodes.iter().enumerate() {
        let categorical = matches!(
            node.operation,
            FilterOperation::Blend(filtergraph::BlendSettings {
                mask_label: Some(_),
                ..
            })
        );
        let node_inputs = node
            .inputs
            .iter()
            .take(if categorical { 2 } else { node.inputs.len() })
            .map(|label| {
                labels.get(label).copied().ok_or_else(|| {
                    GraphBuildError::new(format!("unresolved filter input label {label:?}"))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if let FilterOperation::ObjectMarker(settings) = &node.operation {
            let config = ObjectMarkerConfig {
                threshold: settings.threshold,
                include_contours: settings.contours,
                ..ObjectMarkerConfig::default()
            };
            let output = graph
                .attach(ObjectMarkerNode::with_config(node_inputs[0], config))
                .map_err(|error| {
                    GraphBuildError::new(format!("invalid Object Marker node: {error}"))
                })?;
            let pixels = u64::from(output.extent.width)
                .checked_mul(u64::from(output.extent.height))
                .ok_or_else(|| GraphBuildError::new("Object Marker extent overflow".into()))?;
            let label_bytes = pixels
                .checked_add(1)
                .and_then(|words| words.checked_mul(4))
                .ok_or_else(|| {
                    GraphBuildError::new("Object Marker label buffer size overflow".into())
                })?;
            if graph
                .buffer_desc(output.labels_and_status)
                .is_none_or(|descriptor| descriptor.size != label_bytes)
            {
                return Err(GraphBuildError::new(
                    "Object Marker labels/status buffer does not match the declared extent".into(),
                ));
            }
            object_marker_outputs.push(ObjectMarkerBufferOutput {
                output_label: format!("{}.labels", node.output),
                buffer: output.labels_and_status,
                byte_len: label_bytes,
                extent: output.extent,
                kind: ObjectMarkerBufferKind::Labels,
                contours: None,
            });
            if let Some(contours) = output.contours {
                if contours.label_buffer != Some(output.labels_and_status)
                    || contours.width != output.extent.width
                    || contours.height != output.extent.height
                    || graph
                        .buffer_desc(contours.buffer)
                        .is_none_or(|descriptor| descriptor.size != contours.byte_len)
                {
                    return Err(GraphBuildError::new(
                        "Object Marker contour storage does not match its graph labels or extent"
                            .into(),
                    ));
                }
                object_marker_outputs.push(ObjectMarkerBufferOutput {
                    output_label: format!("{}.contours", node.output),
                    buffer: contours.buffer,
                    byte_len: contours.byte_len,
                    extent: output.extent,
                    kind: ObjectMarkerBufferKind::Contours,
                    contours: Some(contours),
                });
            }
            continue;
        }
        let output = match &node.operation {
            FilterOperation::GaussianBlur(blur) => graph
                .attach(BlurNode::new(node_inputs[0], *blur))
                .map_err(|error| GraphBuildError::new(format!("invalid blur node: {error}")))?,
            FilterOperation::Exposure(config) => graph
                .attach(ExposureNode::with_animatable_stops(node_inputs[0], *config))
                .map_err(|error| GraphBuildError::new(format!("invalid Exposure node: {error}")))?,
            FilterOperation::Gamma(config) => graph
                .attach(GammaNode::new(node_inputs[0], *config))
                .map_err(|error| GraphBuildError::new(format!("invalid Gamma node: {error}")))?,
            FilterOperation::Saturation(config) => graph
                .attach(SaturationNode::new(node_inputs[0], *config))
                .map_err(|error| {
                    GraphBuildError::new(format!("invalid Saturation node: {error}"))
                })?,
            FilterOperation::Levels(config) => graph
                .attach(LevelsNode::new(node_inputs[0], *config))
                .map_err(|error| GraphBuildError::new(format!("invalid Levels node: {error}")))?,
            FilterOperation::WhiteBalance(config) => graph
                .attach(WhiteBalanceNode::new(node_inputs[0], *config))
                .map_err(|error| {
                    GraphBuildError::new(format!("invalid White Balance node: {error}"))
                })?,
            FilterOperation::Vibrance(config) => graph
                .attach(VibranceNode::new(node_inputs[0], *config))
                .map_err(|error| GraphBuildError::new(format!("invalid Vibrance node: {error}")))?,
            FilterOperation::Sharpen(config) => graph
                .attach(SharpenNode::new(node_inputs[0], *config))
                .map_err(|error| GraphBuildError::new(format!("invalid Sharpen node: {error}")))?,
            FilterOperation::Warp(config) => {
                graph
                    .attach(WarpNode::new(node_inputs[0], *config))
                    .map_err(|error| GraphBuildError::new(format!("invalid Warp node: {error}")))?
            }
            FilterOperation::Glow(settings) => {
                let config = settings
                    .config()
                    .map_err(|error| GraphBuildError::new(error.to_string()))?;
                graph
                    .attach(GlowNode::new(node_inputs[0], config))
                    .map_err(|error| GraphBuildError::new(format!("invalid Glow node: {error}")))?
            }
            FilterOperation::Bloom(settings) => {
                let config = settings
                    .config()
                    .map_err(|error| GraphBuildError::new(error.to_string()))?;
                graph
                    .attach(BloomNode::new(node_inputs[0], config))
                    .map_err(|error| GraphBuildError::new(format!("invalid Bloom node: {error}")))?
            }
            FilterOperation::Sobel => graph
                .attach(SobelNode::new(node_inputs[0]))
                .map_err(|error| GraphBuildError::new(format!("invalid Sobel node: {error}")))?,
            FilterOperation::Shuffle(config) => {
                let mut shuffle = ShuffleNode::new(node_inputs[0], *config);
                if let Some(secondary) = node_inputs.get(1) {
                    shuffle = shuffle.with_secondary(*secondary);
                }
                graph.attach(shuffle).map_err(|error| {
                    GraphBuildError::new(format!("invalid Shuffle node: {error}"))
                })?
            }
            FilterOperation::Blend(settings) => {
                let mut blend = BlendNode::new(node_inputs[0], node_inputs[1], settings.config);
                let mut source_extent = None;
                if let Some(category) = settings.mask_label {
                    let labels = node
                        .inputs
                        .get(2)
                        .and_then(|name| label_buffers.get(name.as_str()))
                        .ok_or_else(|| {
                            GraphBuildError::new(
                                "categorical Blend requires a typed label source on its matte pad"
                                    .into(),
                            )
                        })?;
                    source_extent = Some(labels.extent);
                    let output_extent = graph
                        .texture_desc(node_inputs[0])
                        .ok_or_else(|| {
                            GraphBuildError::new(
                                "categorical Blend background texture is missing".into(),
                            )
                        })?
                        .extent;
                    let mask = categorical_matte::add_coverage(
                        &mut graph,
                        labels,
                        output_extent,
                        *settings,
                        category,
                    )
                    .map_err(|error| GraphBuildError::new(error.to_string()))?;
                    blend = blend.with_mask(mask);
                } else if let Some(mask) = node_inputs.get(2) {
                    if matte_bindings.is_some() {
                        source_extent = graph
                            .texture_desc(*mask)
                            .map(|descriptor| descriptor.extent);
                    }
                    let mask = if settings.mask_channel == filtergraph::BlendMaskChannel::Gray {
                        use motionforge::algorithms::{ChannelShuffle, RgbaChannel, ShuffleSource};
                        let gray_to_alpha = ChannelShuffle::identity()
                            .with_alpha(ShuffleSource::Primary(RgbaChannel::Red));
                        graph
                            .attach(ShuffleNode::new(*mask, gray_to_alpha))
                            .map_err(|error| {
                                GraphBuildError::new(format!("invalid Blend gray matte: {error}"))
                            })?
                    } else {
                        *mask
                    };
                    blend = blend
                        .with_mask(mask)
                        .with_mask_fit(settings.mask_fit)
                        .with_mask_offset(settings.mask_x, settings.mask_y);
                }
                let output = graph.attach(blend).map_err(|error| {
                    GraphBuildError::new(format!("invalid Blend node: {error}"))
                })?;
                if let (Some(bindings), Some(source_extent)) =
                    (matte_bindings.as_mut(), source_extent)
                {
                    bindings.push(BlendMatteBinding {
                        output_label: &node.output,
                        input_label: &node.inputs[2],
                        output,
                        source_extent,
                        output_extent: graph
                            .texture_desc(output)
                            .expect("Blend attached its output texture")
                            .extent,
                        settings: *settings,
                    });
                }
                output
            }
            FilterOperation::LensFlare(settings) => {
                let flare = settings.to_lens_flare().map_err(|error| {
                    GraphBuildError::new(format!("invalid Lens Flare scene: {error}"))
                })?;
                let flare_node = if animated_lens_flare_nodes.contains(&node_index) {
                    OpticalFlareNode::with_animatable_source(node_inputs[0], flare)
                } else {
                    OpticalFlareNode::new(node_inputs[0], flare)
                };
                graph.attach(flare_node).map_err(|error| {
                    GraphBuildError::new(format!("invalid Lens Flare node: {error}"))
                })?
            }
            FilterOperation::Panorama(settings) => {
                let panorama = graph
                    .attach(
                        PanoramaNode::new(node_inputs.clone())
                            .canvas(settings.canvas)
                            .feather_width(settings.feather_width),
                    )
                    .map_err(|error| {
                        GraphBuildError::new(format!(
                            "invalid Panorama node {:?} for inputs {:?}: {error}",
                            node.output, node.inputs
                        ))
                    })?;
                let index = panorama_layouts.len();
                panorama_layouts.push(PanoramaLayoutOutput {
                    output_label: node.output.clone(),
                    binding_name: format!("__mforge_panorama_layout_{index:04}"),
                    buffer: panorama.layout,
                    input_labels: node.inputs.clone(),
                });
                panorama.texture
            }
            FilterOperation::Multifocus(settings) => {
                let still_images = still_images.ok_or_else(|| {
                    GraphBuildError::new(
                        "Multifocus requires external still-image inputs; moving sources and upstream graph outputs are unsupported".into(),
                    )
                })?;
                let images = node
                    .inputs
                    .iter()
                    .map(|label| {
                        still_images.get(label).copied().ok_or_else(|| {
                            GraphBuildError::new(format!(
                                "Multifocus input {label:?} must be an external still-image source"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                graph
                    .attach(
                        MultifocusNode::from_borrowed_images(images)
                            .with_input_textures(node_inputs.clone())
                            .with_maximum_iterations(settings.iterations)
                            .with_automatic_crop(settings.automatic_crop)
                            .with_crop_inset_fraction(settings.crop_inset)
                            .with_focus_levels(settings.levels)
                            .with_sharpness(settings.sharpness)
                            .with_contrast_enhancement(settings.enhance_contrast),
                    )
                    .map_err(|error| {
                        GraphBuildError::new(format!("invalid Multifocus node: {error}"))
                    })?
                    .texture
            }
            FilterOperation::ObjectMarker(_) => {
                unreachable!("Object Marker was attached as typed buffer outputs")
            }
        };
        labels.insert(node.output.clone(), output);
    }
    let graph_inputs = GraphInputs::try_new(bindings)
        .map_err(|error| GraphBuildError::new(format!("invalid graph inputs: {error}")))?;
    Ok((
        graph,
        graph_inputs,
        labels,
        panorama_layouts,
        object_marker_outputs,
    ))
}

fn validate_halo_source_colors(graph: &FilterGraph, descriptors: &[FrameDesc]) -> Result<()> {
    if !graph.nodes.iter().any(|node| {
        matches!(
            node.operation,
            FilterOperation::Glow(_) | FilterOperation::Bloom(_)
        )
    }) {
        return Ok(());
    }
    let mut compatible = graph
        .color_inputs()
        .zip(descriptors)
        .filter(|(_, descriptor)| {
            descriptor.color.color_space == motionforge::ColorSpace::Srgb
                && matches!(
                    descriptor.color.alpha_mode,
                    motionforge::AlphaMode::Straight | motionforge::AlphaMode::Opaque
                )
        })
        .map(|(input, _)| input.label.as_str())
        .collect::<HashSet<_>>();
    compatible.extend(
        graph
            .inputs
            .iter()
            .filter(|input| input.label_path().is_some())
            .map(|input| input.label.as_str()),
    );
    for node in &graph.nodes {
        if node
            .inputs
            .iter()
            .all(|input| compatible.contains(input.as_str()))
        {
            compatible.insert(node.output.as_str());
        } else if matches!(
            node.operation,
            FilterOperation::Glow(_) | FilterOperation::Bloom(_)
        ) {
            return Err(GraphBuildError::new(format!(
                "Halo filter output {:?} requires sRGB sources with straight or opaque alpha",
                node.output
            )));
        }
    }
    Ok(())
}
