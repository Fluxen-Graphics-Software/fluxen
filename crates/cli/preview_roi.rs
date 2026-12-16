//! Exact graph geometry for localized Viewer regional execution.

use crate::graph_build::{GraphBuildError, Result};
use motionforge::Roi;
use motionforge::algorithms::AffineWarp;
use motionforge::graph::{AffineWarpNode, RenderGraph, TextureId};
use motionforge::prelude::{
    Extent, FrameDesc, PixelFormat, ResourceDimension, TextureDesc, TextureUsage,
};

use crate::filtergraph::{FilterGraph, FilterOperation};

// The affine shader represents integer source coordinates in f32.
const MAX_EXACT_IMAGE_EXTENT: u32 = 1 << 24;

/// Source crop to process and the requested readback relative to that crop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LocalizedRoi {
    /// Processing bounds in the original source image.
    pub crop: Roi,
    /// Requested output bounds in the compact texture.
    pub readback: Roi,
}

/// Plans a validated ROI on an already selected single-source Exposure/Sobel chain.
pub(crate) fn plan(
    graph: &FilterGraph,
    descriptor: &FrameDesc,
    region: Roi,
) -> Option<LocalizedRoi> {
    let [source] = graph.inputs.as_slice() else {
        return None;
    };
    let [output] = graph.outputs.as_slice() else {
        return None;
    };
    let extent = exact_source_extent(descriptor.image)?;
    let (right, bottom) = contained_end(region, extent)?;

    let mut previous = &source.label;
    let mut has_exposure = false;
    let mut has_sobel = false;
    for node in &graph.nodes {
        let [input] = node.inputs.as_slice() else {
            return None;
        };
        if input != previous {
            return None;
        }
        match &node.operation {
            FilterOperation::Exposure(_) => has_exposure = true,
            FilterOperation::Sobel if !has_sobel => has_sobel = true,
            _ => return None,
        }
        previous = &node.output;
    }
    if !has_exposure || previous != &output.label {
        return None;
    }

    let halo = u32::from(has_sobel);
    let x = region.x.saturating_sub(halo);
    let y = region.y.saturating_sub(halo);
    let width = (right + halo).min(extent.width) - x;
    let height = (bottom + halo).min(extent.height) - y;
    if width == extent.width && height == extent.height {
        return None;
    }
    Some(LocalizedRoi {
        crop: Roi {
            x,
            y,
            width,
            height,
        },
        readback: Roi {
            x: region.x - x,
            y: region.y - y,
            width: region.width,
            height: region.height,
        },
    })
}

/// Materializes a strictly in-bounds integer crop as a compact graph texture.
pub(crate) fn add_crop(graph: &mut RenderGraph, input: TextureId, crop: Roi) -> Result<TextureId> {
    let source_extent = graph
        .texture_desc(input)
        .and_then(exact_source_extent)
        .ok_or_else(|| {
            GraphBuildError::new("localized ROI requires a sampled 2D RGBA8 input".into())
        })?;
    contained_end(crop, source_extent).ok_or_else(|| {
        GraphBuildError::new("localized ROI crop exceeds its source texture".into())
    })?;

    // These translations are integral and in bounds, so the affine filter has zero blend weights.
    let transform = AffineWarp::new([1.0, 0.0, crop.x as f32], [0.0, 1.0, crop.y as f32]);
    graph
        .attach(
            AffineWarpNode::new(input, transform)
                .with_output_extent(Extent::new_2d(crop.width, crop.height)),
        )
        .map_err(|error| GraphBuildError::new(format!("localized ROI crop: {error}")))
}

fn exact_source_extent(descriptor: TextureDesc) -> Option<Extent> {
    let extent = descriptor.extent;
    (descriptor.dimension == ResourceDimension::D2
        && descriptor.format == PixelFormat::Rgba8
        && descriptor.mip_levels == 1
        && descriptor.array_layers == 1
        && descriptor.usage.contains(TextureUsage::SAMPLED)
        && (1..=MAX_EXACT_IMAGE_EXTENT).contains(&extent.width)
        && (1..=MAX_EXACT_IMAGE_EXTENT).contains(&extent.height)
        && extent.depth == 1)
        .then_some(extent)
}

fn contained_end(region: Roi, extent: Extent) -> Option<(u32, u32)> {
    let end = region.end().ok()?;
    (region.width > 0 && region.height > 0 && end.0 <= extent.width && end.1 <= extent.height)
        .then_some(end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filtergraph::{self, Syntax};
    use motionforge::algorithms::Exposure;
    use motionforge::graph::{ExposureNode, Pass, RenderPlan, SobelNode};
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, Timestamp};

    fn frame(width: u32, height: u32) -> FrameDesc {
        FrameDesc {
            image: TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ),
            color: ColorMetadata {
                color_space: ColorSpace::Rec709,
                alpha_mode: AlphaMode::Straight,
            },
            timestamp: Timestamp(0.04),
            index: 1,
        }
    }

    fn filter_graph(expression: &str) -> FilterGraph {
        filtergraph::parse(
            &["plate=still:unused.png".into()],
            expression,
            Syntax::Ffmpeg,
            &["[view]".into()],
            false,
        )
        .unwrap()
    }

    fn exposure_sobel_plan(
        frame: &FrameDesc,
        crop: Option<Roi>,
    ) -> (TextureId, TextureId, TextureId, TextureId, RenderPlan) {
        let mut graph = RenderGraph::new();
        let source = graph.import_texture(frame.image).unwrap();
        let effects_input = match crop {
            Some(crop) => add_crop(&mut graph, source, crop).unwrap(),
            None => source,
        };
        let lit = graph
            .attach(ExposureNode::with_animatable_stops(
                effects_input,
                Exposure::new(0.5).unwrap(),
            ))
            .unwrap();
        let edged = graph.attach(SobelNode::new(lit)).unwrap();
        let (plan, _) = graph.finish().unwrap().optimize_for(edged).unwrap();
        (source, effects_input, lit, edged, plan)
    }

    #[test]
    fn exact_roi_graph_keeps_full_import_and_dispatches_a_compact_exposure_sobel_chain() {
        let frame = frame(65, 49);
        let selected = filter_graph("[plate]exposure=stops=0.5[lit];[lit]sobel[view]");
        let region = Roi::new(19, 15, 17, 9).unwrap();
        let localized = plan(&selected, &frame, region).unwrap();
        assert_eq!(localized.crop, Roi::new(18, 14, 19, 11).unwrap());
        assert_eq!(localized.readback, Roi::new(1, 1, 17, 9).unwrap());

        let (source, crop, lit, edged, compact_plan) =
            exposure_sobel_plan(&frame, Some(localized.crop));
        let [
            Pass::Compute(warp),
            Pass::Compute(exposure),
            Pass::Compute(sobel),
        ] = compact_plan.passes()
        else {
            panic!("localized graph must crop before the selected effects");
        };
        assert_eq!(warp.shader.as_str(), "motionforge.warp.affine");
        assert_eq!(exposure.shader.as_str(), "motionforge.exposure");
        assert_eq!(sobel.shader.as_str(), "motionforge.sobel.gradient");
        for (pass, reads, writes) in [
            (warp, source, crop),
            (exposure, crop, lit),
            (sobel, lit, edged),
        ] {
            assert_ne!(reads, writes, "dependent passes own distinct textures");
            assert_eq!(pass.reads, [reads]);
            assert_eq!(pass.writes, [writes]);
            assert_eq!(pass.workgroups, [2, 1, 1], "{}", pass.label);
        }
        let source_resource = compact_plan
            .textures()
            .iter()
            .find(|texture| texture.id == source)
            .unwrap();
        assert!(source_resource.external);
        assert_eq!(source_resource.desc, frame.image);
        for id in [crop, lit, edged] {
            let resource = compact_plan
                .textures()
                .iter()
                .find(|texture| texture.id == id)
                .unwrap();
            assert!(!resource.external);
            assert_eq!(resource.desc.extent, Extent::new_2d(19, 11));
            assert_eq!(resource.desc.format, PixelFormat::Rgba8);
        }
        let warp_words = warp.parameters.as_chunks::<4>().0;
        assert_eq!(warp.parameters.len(), 40);
        let dimension_words = warp_words[..4]
            .iter()
            .copied()
            .map(u32::from_ne_bytes)
            .collect::<Vec<_>>();
        assert_eq!(dimension_words, [65, 49, 19, 11]);
        let transform = warp_words[4..]
            .iter()
            .copied()
            .map(f32::from_ne_bytes)
            .collect::<Vec<_>>();
        assert_eq!(transform, [1.0, 0.0, 18.0, 0.0, 1.0, 14.0]);
        assert_eq!(
            &sobel.parameters[..8],
            &[19_u32.to_ne_bytes(), 11_u32.to_ne_bytes()].concat()
        );

        let (_, _, _, _, full_plan) = exposure_sobel_plan(&frame, None);
        let [Pass::Compute(full_exposure), Pass::Compute(full_sobel)] = full_plan.passes() else {
            panic!("full graph must contain the unchanged selected effects");
        };
        assert_eq!(full_exposure.shader, exposure.shader);
        assert_eq!(full_sobel.shader, sobel.shader);
        assert_eq!(full_exposure.parameters, exposure.parameters);
        assert_eq!(full_exposure.workgroups, [5, 4, 1]);
        assert_eq!(full_sobel.workgroups, [5, 4, 1]);
    }

    #[test]
    fn exact_roi_geometry_uses_no_halo_for_pointwise_and_rejects_unrepresentable_regions() {
        let graph = filter_graph("[plate]exposure=stops=0.5[view]");
        let descriptor = frame(65, 49);
        let region = Roi::new(64, 48, 1, 1).unwrap();
        let localized = plan(&graph, &descriptor, region).unwrap();
        assert_eq!(localized.crop, region);
        assert_eq!(localized.readback, Roi::new(0, 0, 1, 1).unwrap());
        assert!(plan(&graph, &descriptor, Roi::new(65, 48, 1, 1).unwrap()).is_none());
        assert!(plan(&graph, &descriptor, Roi::new(0, 0, 65, 49).unwrap()).is_none());
        assert!(plan(&graph, &frame(MAX_EXACT_IMAGE_EXTENT + 1, 1), region).is_none());
    }
}
