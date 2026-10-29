use super::*;

/// A history-aware temporal denoise effect with a configurable rejection threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalDenoiseEffect {
    /// Denoise configuration.
    pub config: TemporalDenoise,
}

impl TemporalDenoiseEffect {
    /// Creates a temporal denoise effect.
    pub const fn new(config: TemporalDenoise) -> Self {
        Self { config }
    }
}

impl EffectNode for TemporalDenoiseEffect {
    fn reset(&mut self) {}

    fn temporal_requirements(&self) -> TemporalRequirements {
        TemporalRequirements::new(1, 0, 0, DiscontinuityPolicy::ResetHistory)
    }

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        let history = context
            .history_texture()
            .ok_or(EffectError::MissingHistory)?;
        let expected = context
            .graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        let actual = context
            .graph
            .texture_desc(history)
            .ok_or(GraphError::UnknownTexture { texture: history })?;
        if expected.dimension != actual.dimension
            || expected.extent != actual.extent
            || expected.format != actual.format
        {
            return Err(EffectError::HistoryMismatch { expected, actual });
        }
        context.add_shader_pass(
            ShaderPass::new(
                "motionforge.temporal-denoise",
                "motionforge.temporal-denoise",
                TEMPORAL_DENOISE_WGSL,
                input,
                self.config.parameters(),
                DispatchShape::new([16, 16, 1])?,
            )
            .with_sampled(history),
        )
    }
}

/// A two-input linear interpolation graph operation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameInterpolationEffect {
    /// Interpolation position between the two inputs.
    pub config: FrameInterpolation,
}

impl FrameInterpolationEffect {
    /// Creates an interpolation effect.
    pub const fn new(config: FrameInterpolation) -> Self {
        Self { config }
    }

    /// Builds an interpolation pass from two matching frame resources.
    pub fn build_pair(
        &mut self,
        context: &mut EffectContext<'_>,
        first: TextureId,
        second: TextureId,
    ) -> Result<TextureId, EffectError> {
        let first_desc = context
            .graph
            .texture_desc(first)
            .ok_or(GraphError::UnknownTexture { texture: first })?;
        let second_desc = context
            .graph
            .texture_desc(second)
            .ok_or(GraphError::UnknownTexture { texture: second })?;
        if first_desc != second_desc {
            return Err(GraphError::UnsupportedTextureFormat { texture: second }.into());
        }
        context.add_shader_pass(
            ShaderPass::new(
                "motionforge.interpolate",
                "motionforge.interpolate",
                INTERPOLATE_WGSL,
                first,
                self.config.parameters(),
                DispatchShape::new([16, 16, 1])?,
            )
            .with_sampled(second),
        )
    }
}

/// A motion-independent temporal accumulation effect.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalBlendEffect {
    /// Temporal accumulation configuration.
    pub config: TemporalBlend,
}

impl TemporalBlendEffect {
    /// Creates a temporal blend effect.
    pub const fn new(config: TemporalBlend) -> Self {
        Self { config }
    }
}

impl EffectNode for TemporalBlendEffect {
    fn reset(&mut self) {}

    fn temporal_requirements(&self) -> TemporalRequirements {
        TemporalRequirements::new(1, 0, 0, DiscontinuityPolicy::ResetHistory)
    }

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        let history = context
            .history_texture()
            .ok_or(EffectError::MissingHistory)?;
        let expected = context
            .graph
            .texture_desc(input)
            .ok_or(GraphError::UnknownTexture { texture: input })?;
        let actual = context
            .graph
            .texture_desc(history)
            .ok_or(GraphError::UnknownTexture { texture: history })?;
        if expected.dimension != actual.dimension
            || expected.extent != actual.extent
            || expected.format != actual.format
        {
            return Err(EffectError::HistoryMismatch { expected, actual });
        }
        context.add_shader_pass(
            ShaderPass::new(
                "motionforge.temporal-blend",
                "motionforge.temporal-blend",
                TEMPORAL_BLEND_WGSL,
                input,
                self.config.parameters(),
                DispatchShape::new([16, 16, 1])?,
            )
            .with_sampled(history),
        )
    }
}
