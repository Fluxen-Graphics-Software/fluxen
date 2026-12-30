//! Single-pass radial warp for packed RGBA8 surfaces.
use super::{CalibrationError, RadialDirection, RadialWarp};
use fluxen_core::{Extent, PixelFormat, ResourceDimension, TextureDesc, TextureUsage};
use fluxen_gpu::{ComputePass, GraphError, RenderGraph, ShaderId, TextureId};
use std::fmt;

/// Why the radial pass could not be prepared.
#[derive(Debug)]
pub enum RadialGraphError {
    /// The full raster failed calibration validation.
    Calibration(CalibrationError),
    /// The nonidentity mapping exceeds the supported f32 domain.
    Precision,
    /// The input dimensions differ from the lens raster.
    ExtentMismatch,
    /// A graph resource or shader could not be registered.
    Graph(GraphError),
}

impl fmt::Display for RadialGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Calibration(error) => fmt::Display::fmt(error, f),
            Self::Precision => f.write_str("Radial warp outside the supported GPU precision range"),
            Self::ExtentMismatch => {
                f.write_str("Radial warp input differs from the calibrated extent")
            }
            Self::Graph(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for RadialGraphError {}

impl RadialWarp {
    /// Check the f64 calibration and the narrower f32 shader domain.
    ///
    /// A nonidentity map requires a principal point within the first and last
    /// pixel centers and a normal f32 coefficient. At the farthest center
    /// k1 * radius² / focal_px² must lie in [-0.125, 4] before and after
    /// packing. The negative bound keeps the inverse away from its fold.
    pub fn validate_gpu(self) -> Result<(), RadialGraphError> {
        self.uniform().map(|_| ())
    }

    fn uniform(self) -> Result<[f32; 3], RadialGraphError> {
        let lens = self.lens;
        lens.validate().map_err(RadialGraphError::Calibration)?;
        if lens.k1 == 0. {
            return Ok([0.; 3]);
        }
        let principal = lens.principal_px;
        if !(0..2).all(|i| (0.5..=f64::from(lens.extent[i]) - 0.5).contains(&principal[i])) {
            return Err(RadialGraphError::Precision);
        }
        let coefficient = lens.k1 / lens.focal_px / lens.focal_px;
        let packed = coefficient as f32;
        if !packed.is_normal() {
            return Err(RadialGraphError::Precision);
        }
        let center = principal.map(|v| v as f32);
        for (point, factor) in [
            (principal, coefficient),
            (center.map(f64::from), f64::from(packed)),
        ] {
            let far =
                [0, 1].map(|i| (point[i] - 0.5).max(f64::from(lens.extent[i]) - 0.5 - point[i]));
            let q = factor * (far[0] * far[0] + far[1] * far[1]);
            if !(-0.125..=4.).contains(&q) {
                return Err(RadialGraphError::Precision);
            }
        }
        Ok([center[0], center[1], packed])
    }

    /// Add a single fixed-extent RGBA8 pass and return the output texture.
    ///
    /// The shader samples each channel independently with transparent black
    /// beyond the input. Its f32 interpolation can differ from the host near
    /// byte rounding boundaries. No transfer or alpha conversion is applied.
    /// Calibration, precision, descriptor and extent checks precede allocation.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, RadialGraphError> {
        let [cx, cy, coefficient] = self.uniform()?;
        let [width, height] = self.lens.extent;
        let desc = graph.texture_desc(input).ok_or(RadialGraphError::Graph(
            GraphError::UnknownTexture { texture: input },
        ))?;
        if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba8 {
            return Err(RadialGraphError::Graph(
                GraphError::UnsupportedTextureFormat { texture: input },
            ));
        }
        if desc.extent != Extent::new_2d(width, height) {
            return Err(RadialGraphError::ExtentMismatch);
        }
        let tag = match self.direction {
            RadialDirection::Undistort => 0,
            RadialDirection::Redistort => 1,
        };
        let mut parameters = Vec::with_capacity(32);
        parameters.extend(
            [width, height, tag, 0]
                .into_iter()
                .flat_map(u32::to_ne_bytes),
        );
        parameters.extend(
            [cx, cy, coefficient, 0.]
                .into_iter()
                .flat_map(f32::to_ne_bytes),
        );
        let output = graph
            .create_texture(TextureDesc::rgba8_2d(
                width,
                height,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ))
            .map_err(RadialGraphError::Graph)?;
        let shader = ShaderId::new("fluxen.warp.radial.v1");
        graph
            .register_wgsl(shader.clone(), include_str!("../shaders/warp_radial.wgsl"))
            .map_err(RadialGraphError::Graph)?;
        graph
            .add_compute_pass(ComputePass {
                label: "radial warp".into(),
                shader,
                reads: vec![input],
                writes: vec![output],
                workgroups: [width.div_ceil(16), height.div_ceil(16), 1],
                parameters,
            })
            .map_err(RadialGraphError::Graph)?;
        Ok(output)
    }
}
