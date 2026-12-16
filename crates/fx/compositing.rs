use super::*;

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
        Self::build_blend_pass(context, background, foreground, None, self.config)
    }

    fn build_blend_pass(
        context: &mut EffectContext<'_>,
        background: TextureId,
        foreground: TextureId,
        mask: Option<(TextureId, BlendMaskFit, [i32; 2])>,
        config: Blend,
    ) -> Result<TextureId, EffectError> {
        let parameters = config.parameters_with_mask(mask.map(|(_, fit, offset)| (fit, offset)));
        let mut pass = ShaderPass::new(
            "motionforge.blend",
            "motionforge.blend",
            BLEND_WGSL,
            background,
            parameters,
            DispatchShape::new([16, 16, 1])?,
        )
        .with_sampled(foreground);
        pass = match mask {
            Some((mask, _, _)) => pass.with_sampled(mask),
            None => pass.with_sampled(foreground),
        };
        context.add_shader_pass(pass)
    }

    /// Builds a blend after multiplying the foreground alpha by an external RGBA8 mask.
    ///
    /// The mask is sampled by the blend shader, avoiding an intermediate foreground texture.
    pub fn build_layers_with_mask(
        &mut self,
        context: &mut EffectContext<'_>,
        background: TextureId,
        foreground: TextureId,
        mask: TextureId,
    ) -> Result<TextureId, EffectError> {
        self.build_layers_with_mask_transform(
            context,
            background,
            foreground,
            mask,
            BlendMaskFit::Native,
            [0, 0],
        )
    }

    /// Builds the blend with a fitted and translated alpha matte on the GPU.
    pub fn build_layers_with_mask_transform(
        &mut self,
        context: &mut EffectContext<'_>,
        background: TextureId,
        foreground: TextureId,
        mask: TextureId,
        fit: BlendMaskFit,
        offset: [i32; 2],
    ) -> Result<TextureId, EffectError> {
        Self::validate_layers(context, background, foreground)?;
        let mask_desc = context
            .graph
            .texture_desc(mask)
            .ok_or(GraphError::UnknownTexture { texture: mask })?;
        if mask_desc.dimension != ResourceDimension::D2 || mask_desc.format != PixelFormat::Rgba8 {
            return Err(GraphError::UnsupportedTextureFormat { texture: mask }.into());
        }
        Self::build_blend_pass(
            context,
            background,
            foreground,
            Some((mask, fit, offset)),
            self.config,
        )
    }
}
