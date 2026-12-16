//! Graph-local processing for the Viewer half-resolution policy.

use crate::graph_build::{GraphBuildError, Result};
use motionforge::ChannelRole;
use motionforge::graph::{ComputePass, RenderGraph, ShaderId, TextureId};
use motionforge::prelude::{
    AlphaMode, FrameDesc, ImageDesc, ImageKind, PixelFormat, ResourceDimension, TextureDesc,
    TextureUsage,
};

const HALF_SHADER: &str = "mforge.viewer.half";
const HALF_WGSL: &str = include_str!("shaders/preview_half.wgsl");

/// Reduces a full-resolution straight-alpha or opaque RGBA8 source to a ceil-half Viewer texture.
/// The input texture and its frame descriptor stay intact for the original upload and clock.
pub(crate) fn add_half_resolution(
    graph: &mut RenderGraph,
    source: TextureId,
    frame: &FrameDesc,
) -> Result<TextureId> {
    let source_desc = graph.texture_desc(source).ok_or_else(|| {
        GraphBuildError::new("half-resolution proxy requires a declared source texture".into())
    })?;
    if source_desc != frame.image {
        return Err(GraphBuildError::new(
            "half-resolution proxy source does not match the original frame descriptor".into(),
        ));
    }
    if source_desc.dimension != ResourceDimension::D2
        || source_desc.format != PixelFormat::Rgba8
        || source_desc.mip_levels != 1
        || source_desc.array_layers != 1
        || !source_desc.usage.contains(TextureUsage::SAMPLED)
    {
        return Err(GraphBuildError::new(
            "half-resolution proxy requires a sampled single-mip, single-layer 2D RGBA8 source"
                .into(),
        ));
    }
    let opaque = match frame.color.alpha_mode {
        AlphaMode::Straight => false,
        AlphaMode::Opaque => true,
        AlphaMode::Premultiplied => {
            return Err(GraphBuildError::new(
                "half-resolution proxy requires straight or opaque alpha; use Full for premultiplied input"
                    .into(),
            ));
        }
    };

    let width = source_desc.extent.width.div_ceil(2);
    let height = source_desc.extent.height.div_ceil(2);
    let output_desc =
        TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED | TextureUsage::STORAGE);
    let graph_error = |error| GraphBuildError::new(format!("half-resolution proxy: {error}"));
    let shader = ShaderId::new(HALF_SHADER);
    graph
        .register_wgsl(shader.clone(), HALF_WGSL)
        .map_err(graph_error)?;
    let output = graph
        .create_image(ImageDesc {
            texture: output_desc,
            color: frame.color,
            kind: ImageKind::Color,
            channels: vec![
                ChannelRole::Red,
                ChannelRole::Green,
                ChannelRole::Blue,
                ChannelRole::Alpha,
            ],
        })
        .map_err(graph_error)?;
    graph
        .add_compute_pass(ComputePass {
            label: "Viewer half-resolution input".into(),
            shader,
            reads: vec![source],
            writes: vec![output],
            workgroups: [width.div_ceil(16), height.div_ceil(16), 1],
            parameters: [
                source_desc.extent.width,
                source_desc.extent.height,
                u32::from(opaque),
                0,
            ]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect(),
        })
        .map_err(graph_error)?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use motionforge::algorithms::Exposure;
    use motionforge::graph::{ExposureNode, Pass, SobelNode};
    use motionforge::prelude::{ColorMetadata, ColorSpace, Extent, Timestamp};

    fn frame(width: u32, height: u32, alpha_mode: AlphaMode) -> FrameDesc {
        FrameDesc {
            image: TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ),
            color: ColorMetadata {
                color_space: ColorSpace::Rec709,
                alpha_mode,
            },
            timestamp: Timestamp(0.375),
            index: 9,
        }
    }

    #[test]
    fn viewer_half_graph_dispatches_selected_effects_at_reduced_extent() {
        let frame = frame(17, 13, AlphaMode::Straight);
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(frame.image).unwrap();
        let proxy = add_half_resolution(&mut graph, input, &frame).unwrap();
        let exposure = graph
            .attach(ExposureNode::with_animatable_stops(
                proxy,
                Exposure::new(1.0).unwrap(),
            ))
            .unwrap();
        let edges = graph.attach(SobelNode::new(exposure)).unwrap();

        let plan = graph.finish().unwrap();
        let (plan, _) = plan.optimize_for(edges).unwrap();
        let [
            Pass::Compute(reduce),
            Pass::Compute(expose),
            Pass::Compute(sobel),
        ] = plan.passes()
        else {
            panic!("proxy graph must reduce before Exposure and Sobel");
        };
        assert_eq!(reduce.shader.as_str(), HALF_SHADER);
        assert_eq!(expose.shader.as_str(), "motionforge.exposure");
        assert_eq!(sobel.shader.as_str(), "motionforge.sobel.gradient");
        assert_eq!(reduce.reads, [input]);
        assert_eq!(reduce.writes, [proxy]);
        assert_eq!(expose.reads, [proxy]);
        assert_eq!(expose.writes, [exposure]);
        assert_eq!(sobel.reads, [exposure]);
        assert_eq!(sobel.writes, [edges]);
        for id in [proxy, exposure, edges] {
            let resource = plan
                .textures()
                .iter()
                .find(|resource| resource.id == id)
                .unwrap();
            assert_eq!(resource.desc.extent, Extent::new_2d(9, 7));
            assert_eq!(resource.desc.format, PixelFormat::Rgba8);
        }
        let resource = plan
            .textures()
            .iter()
            .find(|resource| resource.id == input)
            .unwrap();
        assert!(resource.external, "GraphInputs must bind the full source");
        assert_eq!(resource.desc, frame.image);
        for pass in [reduce, expose, sobel] {
            assert_eq!(pass.workgroups, [1, 1, 1], "actual grid for {}", pass.label);
        }
        assert_eq!(
            reduce.parameters,
            [17_u32, 13, 0, 0]
                .into_iter()
                .flat_map(u32::to_ne_bytes)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn viewer_half_alpha_mode_is_part_of_the_graph_contract() {
        let mut graph = RenderGraph::new();
        let opaque = frame(1, 1, AlphaMode::Opaque);
        let input = graph.import_texture(opaque.image).unwrap();
        let proxy = add_half_resolution(&mut graph, input, &opaque).unwrap();
        assert_eq!(graph.image_desc(proxy).unwrap().color, opaque.color);
        let plan = graph.finish().unwrap();
        let [Pass::Compute(reduce)] = plan.passes() else {
            panic!("opaque proxy should declare exactly one reduction");
        };
        assert_eq!(
            reduce.parameters,
            [1_u32, 1, 1, 0]
                .into_iter()
                .flat_map(u32::to_ne_bytes)
                .collect::<Vec<_>>()
        );

        let mut graph = RenderGraph::new();
        let premultiplied = frame(17, 13, AlphaMode::Premultiplied);
        let input = graph.import_texture(premultiplied.image).unwrap();
        let error = add_half_resolution(&mut graph, input, &premultiplied)
            .expect_err("Half cannot reinterpret a premultiplied frame");
        assert!(error.to_string().contains("premultiplied"));
        let plan = graph.finish().unwrap();
        assert!(plan.passes().is_empty());
        assert_eq!(plan.textures().len(), 1);
    }
}
