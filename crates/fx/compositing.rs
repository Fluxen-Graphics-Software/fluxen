use super::*;
use motionforge_algorithms::APPLY_MASK_WGSL;

/// A two-input Photoshop-style layer compositing effect.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendEffect {
    /// Layer compositing configuration.
    pub config: Blend,
}

impl BlendEffect {
    /// Creates a blend effect from validated configuration.
    pub const fn new(config: Blend) -> Self {
        Self { config }
    }

    fn validate_layers(
        context: &EffectContext<'_>,
        background: TextureId,
        foreground: TextureId,
    ) -> Result<(), EffectError> {
        let background_desc =
            context
                .graph
                .texture_desc(background)
                .ok_or(GraphError::UnknownTexture {
                    texture: background,
                })?;
        let foreground_desc =
            context
                .graph
                .texture_desc(foreground)
                .ok_or(GraphError::UnknownTexture {
                    texture: foreground,
                })?;
        if background_desc.dimension != ResourceDimension::D2
            || foreground_desc.dimension != ResourceDimension::D2
            || background_desc.format != PixelFormat::Rgba8
            || foreground_desc.format != PixelFormat::Rgba8
            || background_desc.extent != foreground_desc.extent
        {
            return Err(GraphError::UnsupportedTextureFormat {
                texture: foreground,
            }
            .into());
        }
        Ok(())
    }

    /// Builds the blend using explicit background and foreground resources.
    pub fn build_layers(
        &mut self,
        context: &mut EffectContext<'_>,
        background: TextureId,
        foreground: TextureId,
    ) -> Result<TextureId, EffectError> {
        Self::validate_layers(context, background, foreground)?;
        context.add_shader_pass(
            ShaderPass::new(
                "motionforge.blend",
                "motionforge.blend",
                BLEND_WGSL,
                background,
                self.config.parameters(),
                DispatchShape::new([16, 16, 1])?,
            )
            .with_sampled(foreground),
        )
    }

    /// Builds a blend after multiplying the foreground alpha by an external RGBA8 mask.
    ///
    /// The mask is a separate graph pass so every existing blend mode keeps exactly the same
    /// shader semantics and the mask remains reusable by other layer operations.
    pub fn build_layers_with_mask(
        &mut self,
        context: &mut EffectContext<'_>,
        background: TextureId,
        foreground: TextureId,
        mask: TextureId,
    ) -> Result<TextureId, EffectError> {
        Self::validate_layers(context, background, foreground)?;
        let foreground_desc =
            context
                .graph
                .texture_desc(foreground)
                .ok_or(GraphError::UnknownTexture {
                    texture: foreground,
                })?;
        let mask_desc = context
            .graph
            .texture_desc(mask)
            .ok_or(GraphError::UnknownTexture { texture: mask })?;
        if mask_desc.dimension != ResourceDimension::D2
            || mask_desc.format != PixelFormat::Rgba8
            || mask_desc.extent != foreground_desc.extent
        {
            return Err(GraphError::UnsupportedTextureFormat { texture: mask }.into());
        }
        let masked_foreground = context.add_shader_pass(
            ShaderPass::new(
                "motionforge.apply-mask",
                "motionforge.apply-mask",
                APPLY_MASK_WGSL,
                foreground,
                vec![0; 16],
                DispatchShape::new([16, 16, 1])?,
            )
            .with_sampled(mask),
        )?;
        self.build_layers(context, background, masked_foreground)
    }
}
