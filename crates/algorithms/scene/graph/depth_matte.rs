//! Convert camera depth directly into a straight-alpha matte.
use super::{SceneGraphError, geometry, output_usage, sampled_metric_depth, workgroups};
use fluxen_core::{
    AlphaMode, ChannelRole, ColorMetadata, ColorSpace, ImageDesc, ImageKind, TextureDesc,
};
use fluxen_gpu::{ComputePass, GraphError, GraphNode, RenderGraph, ShaderId, TextureId};
use std::fmt;

/// Invalid depth matte controls or graph attachment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DepthMatteError {
    /// Near and far must satisfy 0.001 ≤ near < far ≤ 100000 meters.
    Limits,
    /// Feather must be finite and nonnegative, at most half the interval,
    /// and a nonzero feather must be distinguishable at each endpoint.
    Feather,
    /// The input resource or compute pass is invalid.
    Graph(SceneGraphError),
}

impl fmt::Display for DepthMatteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Limits => f.write_str("Expected 0.001 ≤ near < far ≤ 100000 meters"),
            Self::Feather => {
                f.write_str("Expected a representable feather within half the depth interval")
            }
            Self::Graph(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for DepthMatteError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

/// A distance-band selection on a camera depth plane in meters.
///
/// Zero feather selects both inclusive endpoints. A positive feather eases
/// inward from zero at each endpoint to full coverage at the end of the
/// feather using cubic smoothstep. Inversion applies only to positive
/// depth. Zero and negative finite samples produce zero alpha.
/// Supply finite depths for portable results. Handling of nonfinite and
/// subnormal input follows the GPU backend's floating-point behavior.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthMatte {
    near_m: f32,
    far_m: f32,
    feather_m: f32,
    invert: bool,
}

impl DepthMatte {
    /// Validate the interval and the width of each inward transition in meters.
    ///
    /// Returns [DepthMatteError::Limits] for invalid endpoints or
    /// [DepthMatteError::Feather] for an invalid or unrepresentable transition.
    pub fn new(
        near_m: f32,
        far_m: f32,
        feather_m: f32,
        invert: bool,
    ) -> Result<Self, DepthMatteError> {
        if !geometry::valid_depth_limits(near_m, far_m) {
            return Err(DepthMatteError::Limits);
        }
        let half_width = (f64::from(far_m) - f64::from(near_m)) * 0.5;
        if !(0.0..=half_width).contains(&f64::from(feather_m))
            || (feather_m > 0. && (near_m + feather_m == near_m || far_m - feather_m == far_m))
        {
            return Err(DepthMatteError::Feather);
        }
        Ok(Self {
            near_m,
            far_m,
            feather_m,
            invert,
        })
    }

    /// Attach one compute pass reading a sampled, typed D2 R32Float depth plane.
    ///
    /// The source must have Depth kind, a single Depth channel and Linear/Opaque
    /// metadata. Depth samples are camera distances in meters.
    ///
    /// The output is a Linear/Straight RGBA8 Mask with zero RGB and coverage in
    /// Alpha. It preserves extent and rounds to the nearest byte, with ties up.
    ///
    /// # Errors
    ///
    /// Reject incompatible metadata, texture layout or graph operations without
    /// retaining partial resources.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        depth: TextureId,
    ) -> Result<TextureId, DepthMatteError> {
        graph
            .attach(MattePass { depth, matte: self })
            .map_err(DepthMatteError::Graph)
    }
}

struct MattePass {
    depth: TextureId,
    matte: DepthMatte,
}

impl GraphNode for MattePass {
    type Output = TextureId;
    type Error = SceneGraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<TextureId, SceneGraphError> {
        let extent = sampled_metric_depth(graph, self.depth)?.extent;
        let shader = ShaderId::new("fluxen.depth-matte.v1");
        graph.register_wgsl(
            shader.clone(),
            include_str!("../../shaders/depth_matte.wgsl"),
        )?;
        let image = ImageDesc::new(
            TextureDesc::rgba8_2d(extent.width, extent.height, output_usage()),
            ImageKind::Mask,
            ColorMetadata {
                color_space: ColorSpace::Linear,
                alpha_mode: AlphaMode::Straight,
            },
            vec![
                ChannelRole::Red,
                ChannelRole::Green,
                ChannelRole::Blue,
                ChannelRole::Alpha,
            ],
        )
        .map_err(GraphError::InvalidDescriptor)?;
        let output = graph.create_image(image)?;
        let config = self.matte;
        let parameters = [
            config.near_m,
            config.far_m,
            config.feather_m,
            if config.invert { 1. } else { 0. },
        ]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect();
        graph.add_compute_pass(ComputePass {
            label: "Depth matte".into(),
            shader,
            reads: vec![self.depth],
            writes: vec![output],
            workgroups: workgroups(extent.width, extent.height),
            parameters,
        })?;
        Ok(output)
    }
}
