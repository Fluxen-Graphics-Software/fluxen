use super::*;

/// A typed levels adjustment effect.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelsEffect {
    /// Levels configuration.
    pub config: Levels,
}

impl LevelsEffect {
    /// Creates a levels effect.
    pub const fn new(config: Levels) -> Self {
        Self { config }
    }
}

impl EffectNode for LevelsEffect {
    fn reset(&mut self) {}

    fn color_grade_fragment(&self) -> Option<(u8, ColorGrade)> {
        Some((0, ColorGrade::builder().levels(self.config).build()))
    }

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        context.add_shader(
            "motionforge.levels",
            "motionforge.levels",
            LEVELS_WGSL,
            input,
            self.config.parameters(),
            [16, 16, 1],
        )
    }
}

/// A typed exposure adjustment effect.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExposureEffect {
    /// Exposure configuration.
    pub config: Exposure,
}

impl ExposureEffect {
    /// Creates an exposure effect.
    pub const fn new(config: Exposure) -> Self {
        Self { config }
    }

    #[doc(hidden)]
    pub fn build_animatable_stops(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        self.build_with_parameter_mode(context, input, true)
    }

    fn build_with_parameter_mode(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
        animatable_stops: bool,
    ) -> Result<TextureId, EffectError> {
        if animatable_stops {
            let shape = DispatchShape::new([16, 16, 1])?;
            let pass = ShaderPass::new(
                "motionforge.exposure",
                "motionforge.exposure",
                EXPOSURE_WGSL,
                input,
                self.config.parameters(),
                shape,
            );
            context.add_shader_with_dynamic_f32_parameter(
                pass,
                DynamicF32ParameterSlot::new("exposure.stops", 0, -32.0, 32.0, "stops"),
            )
        } else {
            context.add_shader(
                "motionforge.exposure",
                "motionforge.exposure",
                EXPOSURE_WGSL,
                input,
                self.config.parameters(),
                [16, 16, 1],
            )
        }
    }
}

/// Applies a host-measured temporal luminance correction to one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeflickerEffect {
    /// Deflicker target and correction strength.
    pub config: Deflicker,
    /// Mean luminance measured for the current frame in normalized units.
    pub measured_luminance: f32,
}

impl DeflickerEffect {
    /// Creates a deflicker effect from a temporal measurement supplied by the host scheduler.
    pub fn new(config: Deflicker, measured_luminance: f32) -> Result<Self, EffectError> {
        config
            .exposure(measured_luminance)
            .map_err(|error| EffectError::InvalidParameters(error.to_string()))?;
        Ok(Self {
            config,
            measured_luminance,
        })
    }
}

impl EffectNode for DeflickerEffect {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        let exposure = self
            .config
            .exposure(self.measured_luminance)
            .map_err(|error| EffectError::InvalidParameters(error.to_string()))?;
        context.add_shader(
            "motionforge.deflicker",
            "motionforge.deflicker",
            EXPOSURE_WGSL,
            input,
            exposure.parameters(),
            [16, 16, 1],
        )
    }
}

impl EffectNode for ExposureEffect {
    fn reset(&mut self) {}

    fn color_grade_fragment(&self) -> Option<(u8, ColorGrade)> {
        Some((1, ColorGrade::builder().exposure(self.config).build()))
    }

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        self.build_with_parameter_mode(context, input, false)
    }
}

/// A typed brightness and contrast adjustment effect.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrightnessContrastEffect {
    /// Brightness and contrast configuration.
    pub config: BrightnessContrast,
}

impl BrightnessContrastEffect {
    /// Creates a brightness and contrast effect.
    pub const fn new(config: BrightnessContrast) -> Self {
        Self { config }
    }
}

impl EffectNode for BrightnessContrastEffect {
    fn reset(&mut self) {}

    fn color_grade_fragment(&self) -> Option<(u8, ColorGrade)> {
        Some((
            2,
            ColorGrade::builder()
                .brightness_contrast(self.config)
                .build(),
        ))
    }

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        context.add_shader(
            "motionforge.brightness-contrast",
            "motionforge.brightness-contrast",
            BRIGHTNESS_CONTRAST_WGSL,
            input,
            self.config.parameters(),
            [16, 16, 1],
        )
    }
}

macro_rules! typed_color_effect {
    ($effect:ident, $config:ty, $shader:expr, $label:expr, $stage:expr, $fragment:expr) => {
        /// A typed color-correction effect.
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $effect {
            /// Effect configuration.
            pub config: $config,
        }

        impl $effect {
            /// Creates the effect from validated configuration.
            pub const fn new(config: $config) -> Self {
                Self { config }
            }
        }

        impl EffectNode for $effect {
            fn reset(&mut self) {}

            fn color_grade_fragment(&self) -> Option<(u8, ColorGrade)> {
                ($fragment)(self.config).map(|grade| ($stage, grade))
            }

            fn build(
                &mut self,
                context: &mut EffectContext<'_>,
                input: TextureId,
            ) -> Result<TextureId, EffectError> {
                context.add_shader(
                    $label,
                    $label,
                    $shader,
                    input,
                    self.config.parameters(),
                    [16, 16, 1],
                )
            }
        }
    };
}

typed_color_effect!(
    GammaEffect,
    Gamma,
    GAMMA_WGSL,
    "motionforge.gamma",
    3,
    |config: Gamma| Some(ColorGrade::builder().gamma(config).build())
);
typed_color_effect!(
    CurvesEffect,
    Curves,
    CURVES_WGSL,
    "motionforge.curves",
    255,
    |_: Curves| None
);
typed_color_effect!(
    SharpenEffect,
    Sharpen,
    SHARPEN_WGSL,
    "motionforge.sharpen",
    255,
    |_: Sharpen| None
);
/// A fused professional color grade, optionally followed by a 3D LUT lookup.
#[derive(Clone, Debug, PartialEq)]
pub struct ColorGradeEffect {
    /// Primary color-grade controls.
    pub config: ColorGrade,
    lut: Option<Lut3d>,
    quantize_intermediates: bool,
}

impl ColorGradeEffect {
    /// Creates a color grade without a LUT.
    pub const fn new(config: ColorGrade) -> Self {
        Self {
            config,
            lut: None,
            quantize_intermediates: false,
        }
    }

    pub(crate) const fn new_quantized(config: ColorGrade) -> Self {
        Self {
            config,
            lut: None,
            quantize_intermediates: true,
        }
    }

    /// Adds a 3D LUT applied after the primary grade in the same compute pass.
    pub fn with_lut(mut self, lut: Lut3d) -> Self {
        self.lut = Some(lut);
        self
    }
}

impl EffectNode for ColorGradeEffect {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        let Some(lut) = self.lut.clone() else {
            let shader = if self.quantize_intermediates {
                "motionforge.color-grade-chain"
            } else {
                "motionforge.color-grade"
            };
            return context.add_shader(
                shader,
                shader,
                if self.quantize_intermediates {
                    COLOR_GRADE_CHAIN_WGSL
                } else {
                    COLOR_GRADE_WGSL
                },
                input,
                self.config.parameters(),
                [16, 16, 1],
            );
        };
        let texture = context.graph.create_texture(TextureDesc::rgba8_3d(
            lut.size(),
            lut.size(),
            lut.size(),
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))?;
        context
            .graph
            .add_upload(texture, lut.rgba8_data().to_vec())?;
        let mut parameters = self.config.parameters();
        parameters[124..128].copy_from_slice(&(lut.size() as f32).to_ne_bytes());
        let (domain_min, domain_max) = lut.domain();
        parameters.extend(
            [domain_min[0], domain_min[1], domain_min[2], 0.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes),
        );
        parameters.extend(
            [domain_max[0], domain_max[1], domain_max[2], 0.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes),
        );
        context.add_shader_pass(
            ShaderPass::new(
                "motionforge.color-grade-lut",
                "motionforge.color-grade-lut",
                COLOR_GRADE_LUT_WGSL,
                input,
                parameters,
                DispatchShape::new([16, 16, 1])?,
            )
            .with_sampled(texture),
        )
    }
}

/// A 3D LUT color transform for a 2D RGBA8 image.
#[derive(Clone, Debug, PartialEq)]
pub struct Lut3dEffect {
    /// Lookup table configuration and packed data.
    pub config: Lut3d,
    /// Transfer function used to decode input values.
    pub input_transfer: TransferFunction,
    /// Transfer function used to encode output values.
    pub output_transfer: TransferFunction,
}

impl Lut3dEffect {
    /// Creates a 3D LUT effect.
    pub const fn new(config: Lut3d) -> Self {
        Self {
            config,
            input_transfer: TransferFunction::Linear,
            output_transfer: TransferFunction::Linear,
        }
    }

    /// Sets explicit transfer functions around the LUT lookup.
    pub const fn with_transfer_functions(
        mut self,
        input: TransferFunction,
        output: TransferFunction,
    ) -> Self {
        self.input_transfer = input;
        self.output_transfer = output;
        self
    }
}

impl EffectNode for Lut3dEffect {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        context: &mut EffectContext<'_>,
        input: TextureId,
    ) -> Result<TextureId, EffectError> {
        let lut = context.graph.create_texture(TextureDesc::rgba8_3d(
            self.config.size(),
            self.config.size(),
            self.config.size(),
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))?;
        context
            .graph
            .add_upload(lut, self.config.rgba8_data().to_vec())?;
        context.add_shader_pass(
            ShaderPass::new(
                "motionforge.lut3d",
                "motionforge.lut3d",
                LUT3D_WGSL,
                input,
                self.config
                    .parameters_with_transfer(self.input_transfer, self.output_transfer),
                DispatchShape::new([16, 16, 1])?,
            )
            .with_sampled(lut),
        )
    }
}

typed_color_effect!(
    WhiteBalanceEffect,
    WhiteBalance,
    WHITE_BALANCE_WGSL,
    "motionforge.white-balance",
    4,
    |config: WhiteBalance| Some(ColorGrade::builder().white_balance(config).build())
);
typed_color_effect!(
    LiftGammaGainEffect,
    LiftGammaGain,
    LIFT_GAMMA_GAIN_WGSL,
    "motionforge.lift-gamma-gain",
    5,
    |config: LiftGammaGain| Some(ColorGrade::builder().lift_gamma_gain(config).build())
);
typed_color_effect!(
    SaturationEffect,
    Saturation,
    SATURATION_WGSL,
    "motionforge.saturation",
    6,
    |config: Saturation| Some(ColorGrade::builder().saturation(config).build())
);
typed_color_effect!(
    VibranceEffect,
    Vibrance,
    VIBRANCE_WGSL,
    "motionforge.vibrance",
    7,
    |config: Vibrance| Some(ColorGrade::builder().vibrance(config).build())
);
typed_color_effect!(
    HueRotateEffect,
    HueRotate,
    HUE_ROTATE_WGSL,
    "motionforge.hue-rotate",
    8,
    |config: HueRotate| Some(ColorGrade::builder().hue_rotate(config).build())
);
