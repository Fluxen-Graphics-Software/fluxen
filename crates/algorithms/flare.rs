//! Portable lens-flare configuration and deterministic reference rendering.

use std::fmt;

use fluxen_core::PixelFormat;

/// Maximum number of independently positioned sources in one procedural pass.
pub const MAX_FLARE_SOURCES: usize = 8;

/// Maximum number of procedural flare elements supported by the current GPU shaders.
///
/// CPU reference rendering accepts more elements; graph effects return a typed error above this
/// limit rather than silently omitting configured elements.
pub const MAX_GPU_FLARE_ELEMENTS: usize = 8;

/// Storage precision used by the flare output resource.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FlareOutput {
    /// Display-oriented normalized RGBA8 output.
    #[default]
    Rgba8,
    /// HDR accumulation with half-precision components.
    Rgba16Float,
    /// HDR accumulation with single-precision components.
    Rgba32Float,
}

/// Stable user-owned identity for one procedural flare element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FlareElementId(u64);

impl FlareElementId {
    /// Creates an element identity from an application-owned value.
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Returns the application-owned identity value.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// A flare element paired with a stable application-owned identity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlareElementSpec {
    /// Stable identity used by animation and document hosts.
    pub id: FlareElementId,
    /// Procedural element parameters.
    pub element: FlareElement,
}

/// Frame metadata supplied to deterministic flare animation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlareFrame {
    /// Monotonic frame number chosen by the host.
    pub index: u64,
    /// Presentation time in seconds.
    pub timestamp: f64,
}

impl FlareFrame {
    /// Creates frame metadata and rejects non-finite timestamps.
    pub fn new(index: u64, timestamp: f64) -> Result<Self, FlareError> {
        if !timestamp.is_finite() || timestamp < 0.0 {
            return Err(FlareError::InvalidValue {
                name: "flare frame timestamp",
                value: timestamp as f32,
            });
        }
        Ok(Self { index, timestamp })
    }
}

/// Waveform used by deterministic intensity flicker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FlareFlickerMode {
    /// Smooth periodic modulation, useful for reproducible previews.
    #[default]
    Sine,
    /// Seeded value noise sampled at the configured frequency.
    ValueNoise,
}

/// Deterministic animation controls for a flare scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlareAnimation {
    /// Application-owned seed; no global random state is consulted.
    pub seed: u64,
    /// Flicker amplitude in `[0, 1]`.
    pub flicker_amount: f32,
    /// Flicker frequency in cycles per second.
    pub flicker_frequency: f32,
    /// Flicker waveform.
    pub flicker_mode: FlareFlickerMode,
    /// Shimmer amplitude in `[0, 1]`, phase-shifted per element ID.
    pub shimmer_amount: f32,
    /// Shimmer phase speed in cycles per second.
    pub shimmer_speed: f32,
    /// Additional intensity when the source approaches the image border.
    pub border_trigger: f32,
}

impl Default for FlareAnimation {
    fn default() -> Self {
        Self {
            seed: 0,
            flicker_amount: 0.0,
            flicker_frequency: 1.0,
            flicker_mode: FlareFlickerMode::Sine,
            shimmer_amount: 0.0,
            shimmer_speed: 1.0,
            border_trigger: 0.0,
        }
    }
}

impl FlareAnimation {
    /// Creates disabled animation controls with a deterministic seed.
    pub const fn new(seed: u64) -> Self {
        Self {
            seed,
            ..Self {
                seed: 0,
                flicker_amount: 0.0,
                flicker_frequency: 1.0,
                flicker_mode: FlareFlickerMode::Sine,
                shimmer_amount: 0.0,
                shimmer_speed: 1.0,
                border_trigger: 0.0,
            }
        }
    }

    /// Configures seeded flicker and validates its normalized amplitude.
    pub fn with_flicker(
        mut self,
        amount: f32,
        frequency: f32,
        mode: FlareFlickerMode,
    ) -> Result<Self, FlareError> {
        validate_unit("flicker amount", amount)?;
        validate_non_negative("flicker frequency", frequency)?;
        self.flicker_amount = amount;
        self.flicker_frequency = frequency;
        self.flicker_mode = mode;
        Ok(self)
    }

    /// Configures per-element shimmer and validates its normalized amplitude.
    pub fn with_shimmer(mut self, amount: f32, speed: f32) -> Result<Self, FlareError> {
        validate_unit("shimmer amount", amount)?;
        validate_finite("shimmer speed", speed)?;
        self.shimmer_amount = amount;
        self.shimmer_speed = speed;
        Ok(self)
    }

    /// Configures the border trigger intensity and validates its range.
    pub fn with_border_trigger(mut self, amount: f32) -> Result<Self, FlareError> {
        validate_non_negative("border trigger", amount)?;
        self.border_trigger = amount;
        Ok(self)
    }

    fn multiplier(self, source: FlareSource, id: FlareElementId, frame: FlareFrame) -> f32 {
        let time = frame.timestamp as f32;
        let flicker_phase = time * self.flicker_frequency * std::f32::consts::TAU;
        let flicker = match self.flicker_mode {
            FlareFlickerMode::Sine => (flicker_phase + seeded_phase(self.seed)).sin(),
            FlareFlickerMode::ValueNoise => {
                seeded_value(self.seed ^ frame.index.wrapping_mul(0x9E37_79B9_7F4A_7C15)) * 2.0
                    - 1.0
            }
        };
        let shimmer_phase =
            time * self.shimmer_speed * std::f32::consts::TAU + seeded_phase(self.seed ^ id.get());
        let shimmer = shimmer_phase.sin();
        let border_distance = source
            .x
            .min(1.0 - source.x)
            .min(source.y.min(1.0 - source.y));
        let border = (1.0 - border_distance * 2.0).clamp(0.0, 1.0) * self.border_trigger;
        (1.0 + flicker * self.flicker_amount + shimmer * self.shimmer_amount + border).max(0.0)
    }
}

/// Channel used to interpret an external occlusion matte.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FlareOcclusionChannel {
    /// Use linearized RGB luminance from the matte texture.
    #[default]
    Luminance,
    /// Use the matte texture alpha channel.
    Alpha,
}

/// Policy for reducing an external matte into flare visibility.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlareOcclusion {
    /// Matte value at which occlusion starts, in `[0, 1]`.
    pub threshold: f32,
    /// Soft transition width above the threshold.
    pub softness: f32,
    /// Matte channel used for the reduction.
    pub channel: FlareOcclusionChannel,
}

impl FlareOcclusion {
    /// Creates an occlusion policy with a validated threshold and transition width.
    pub fn new(
        threshold: f32,
        softness: f32,
        channel: FlareOcclusionChannel,
    ) -> Result<Self, FlareError> {
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(FlareError::InvalidValue {
                name: "occlusion threshold",
                value: threshold,
            });
        }
        if !softness.is_finite() || softness < 0.0 {
            return Err(FlareError::InvalidValue {
                name: "occlusion softness",
                value: softness,
            });
        }
        Ok(Self {
            threshold,
            softness,
            channel,
        })
    }

    /// Converts a normalized matte value to a visibility factor.
    pub fn visibility(self, matte: f32) -> f32 {
        let upper = (self.threshold + self.softness).min(1.0);
        if matte <= self.threshold {
            1.0
        } else if matte >= upper || self.softness == 0.0 {
            0.0
        } else {
            1.0 - smoothstep(self.threshold, upper, matte)
        }
    }
}

impl FlareOutput {
    /// Returns the neutral graph pixel format represented by this policy.
    pub const fn pixel_format(self) -> PixelFormat {
        match self {
            Self::Rgba8 => PixelFormat::Rgba8,
            Self::Rgba16Float => PixelFormat::Rgba16Float,
            Self::Rgba32Float => PixelFormat::Rgba32Float,
        }
    }
}

/// A normalized screen-space point used as the center of a flare.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlareSource {
    /// Horizontal position in normalized image coordinates.
    pub x: f32,
    /// Vertical position in normalized image coordinates.
    pub y: f32,
}

/// Validated collection of source points for one batched flare render.
#[derive(Clone, Debug, PartialEq)]
pub struct FlareSourceSet {
    sources: Vec<FlareSource>,
}

impl FlareSourceSet {
    /// Creates a non-empty source set bounded to the one-pass GPU limit.
    pub fn new(sources: Vec<FlareSource>) -> Result<Self, FlareError> {
        if sources.is_empty() {
            return Err(FlareError::EmptySources);
        }
        if sources.len() > MAX_FLARE_SOURCES {
            return Err(FlareError::TooManySources {
                actual: sources.len(),
                maximum: MAX_FLARE_SOURCES,
            });
        }
        Ok(Self { sources })
    }

    /// Returns source points in stable render order.
    pub fn as_slice(&self) -> &[FlareSource] {
        &self.sources
    }
}

impl FlareSource {
    /// Creates a source point and rejects coordinates outside normalized image space.
    pub fn new(x: f32, y: f32) -> Result<Self, FlareError> {
        if !x.is_finite()
            || !y.is_finite()
            || !(0.0..=1.0).contains(&x)
            || !(0.0..=1.0).contains(&y)
        {
            return Err(FlareError::InvalidSource { x, y });
        }
        Ok(Self { x, y })
    }
}

/// Linear RGB color used by a flare element.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlareColor {
    /// Red intensity.
    pub r: f32,
    /// Green intensity.
    pub g: f32,
    /// Blue intensity.
    pub b: f32,
}

impl FlareColor {
    /// Warm neutral color suitable for a default optical glow.
    pub const WARM_WHITE: Self = Self {
        r: 1.0,
        g: 0.72,
        b: 0.42,
    };

    fn validate(self) -> Result<(), FlareError> {
        if [self.r, self.g, self.b]
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(FlareError::InvalidColor(self));
        }
        Ok(())
    }
}

/// Procedural lens-flare primitive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FlareElement {
    /// A soft radial emission around the source point.
    Glow {
        /// Radius in normalized image coordinates.
        radius: f32,
        /// Linear emission strength.
        intensity: f32,
        /// Emission color.
        color: FlareColor,
    },
    /// An annular emission around the source point.
    Halo {
        /// Inner radius in normalized image coordinates.
        inner_radius: f32,
        /// Outer radius in normalized image coordinates.
        outer_radius: f32,
        /// Linear emission strength.
        intensity: f32,
        /// Emission color.
        color: FlareColor,
    },
    /// A narrow circular reflection ring.
    Ring {
        /// Ring radius.
        radius: f32,
        /// Ring thickness.
        thickness: f32,
        /// Linear emission strength.
        intensity: f32,
        /// Emission color.
        color: FlareColor,
    },
    /// A directional anamorphic streak.
    Streak {
        /// Half-length of the streak.
        length: f32,
        /// Half-width of the streak.
        width: f32,
        /// Rotation in radians.
        rotation: f32,
        /// Linear emission strength.
        intensity: f32,
        /// Emission color.
        color: FlareColor,
    },
    /// A reflection displaced along the source-to-center axis.
    Ghost {
        /// Signed position along the flare axis.
        offset: f32,
        /// Ghost radius.
        radius: f32,
        /// Linear emission strength.
        intensity: f32,
        /// Emission color.
        color: FlareColor,
    },
    /// A soft polygonal aperture response.
    Iris {
        /// Iris radius.
        radius: f32,
        /// Edge softness.
        softness: f32,
        /// Number of aperture blades.
        blades: u32,
        /// Linear emission strength.
        intensity: f32,
        /// Emission color.
        color: FlareColor,
    },
    /// A radial starburst with a configurable ray count.
    Starburst {
        /// Burst radius.
        radius: f32,
        /// Number of rays.
        rays: u32,
        /// Rotation in radians.
        rotation: f32,
        /// Linear emission strength.
        intensity: f32,
        /// Emission color.
        color: FlareColor,
    },
}

impl FlareElement {
    fn with_intensity_multiplier(self, multiplier: f32) -> Self {
        match self {
            Self::Glow {
                radius,
                intensity,
                color,
            } => Self::Glow {
                radius,
                intensity: intensity * multiplier,
                color,
            },
            Self::Halo {
                inner_radius,
                outer_radius,
                intensity,
                color,
            } => Self::Halo {
                inner_radius,
                outer_radius,
                intensity: intensity * multiplier,
                color,
            },
            Self::Ring {
                radius,
                thickness,
                intensity,
                color,
            } => Self::Ring {
                radius,
                thickness,
                intensity: intensity * multiplier,
                color,
            },
            Self::Streak {
                length,
                width,
                rotation,
                intensity,
                color,
            } => Self::Streak {
                length,
                width,
                rotation,
                intensity: intensity * multiplier,
                color,
            },
            Self::Ghost {
                offset,
                radius,
                intensity,
                color,
            } => Self::Ghost {
                offset,
                radius,
                intensity: intensity * multiplier,
                color,
            },
            Self::Iris {
                radius,
                softness,
                blades,
                intensity,
                color,
            } => Self::Iris {
                radius,
                softness,
                blades,
                intensity: intensity * multiplier,
                color,
            },
            Self::Starburst {
                radius,
                rays,
                rotation,
                intensity,
                color,
            } => Self::Starburst {
                radius,
                rays,
                rotation,
                intensity: intensity * multiplier,
                color,
            },
        }
    }

    fn validate(self) -> Result<(), FlareError> {
        match self {
            Self::Glow {
                radius,
                intensity,
                color,
            } => {
                validate_positive("glow radius", radius)?;
                validate_non_negative("glow intensity", intensity)?;
                color.validate()
            }
            Self::Halo {
                inner_radius,
                outer_radius,
                intensity,
                color,
            } => {
                validate_non_negative("halo inner radius", inner_radius)?;
                validate_positive("halo outer radius", outer_radius)?;
                if inner_radius >= outer_radius {
                    return Err(FlareError::InvalidRadius {
                        name: "halo radii",
                        value: inner_radius,
                    });
                }
                validate_non_negative("halo intensity", intensity)?;
                color.validate()
            }
            Self::Ring {
                radius,
                thickness,
                intensity,
                color,
            } => {
                validate_positive("ring radius", radius)?;
                validate_positive("ring thickness", thickness)?;
                validate_non_negative("ring intensity", intensity)?;
                color.validate()
            }
            Self::Streak {
                length,
                width,
                rotation,
                intensity,
                color,
            } => {
                validate_positive("streak length", length)?;
                validate_positive("streak width", width)?;
                validate_finite("streak rotation", rotation)?;
                validate_non_negative("streak intensity", intensity)?;
                color.validate()
            }
            Self::Ghost {
                offset,
                radius,
                intensity,
                color,
            } => {
                validate_finite("ghost offset", offset)?;
                validate_positive("ghost radius", radius)?;
                validate_non_negative("ghost intensity", intensity)?;
                color.validate()
            }
            Self::Iris {
                radius,
                softness,
                blades,
                intensity,
                color,
            } => {
                validate_positive("iris radius", radius)?;
                validate_non_negative("iris softness", softness)?;
                if blades < 3 {
                    return Err(FlareError::InvalidValue {
                        name: "iris blades",
                        value: blades as f32,
                    });
                }
                validate_non_negative("iris intensity", intensity)?;
                color.validate()
            }
            Self::Starburst {
                radius,
                rays,
                rotation,
                intensity,
                color,
            } => {
                validate_positive("starburst radius", radius)?;
                if rays < 2 {
                    return Err(FlareError::InvalidValue {
                        name: "starburst rays",
                        value: rays as f32,
                    });
                }
                validate_finite("starburst rotation", rotation)?;
                validate_non_negative("starburst intensity", intensity)?;
                color.validate()
            }
        }
    }
}

/// A validated declarative flare scene for the first procedural rendering slice.
#[derive(Clone, Debug, PartialEq)]
pub struct LensFlare {
    source: FlareSource,
    sources: FlareSourceSet,
    elements: Vec<FlareElement>,
    element_ids: Vec<FlareElementId>,
    output: FlareOutput,
}

impl LensFlare {
    /// Creates a flare scene with one source and at least one element.
    pub fn new(source: FlareSource, elements: Vec<FlareElement>) -> Result<Self, FlareError> {
        let identified = elements
            .into_iter()
            .enumerate()
            .map(|(index, element)| FlareElementSpec {
                id: FlareElementId::new(index as u64),
                element,
            })
            .collect();
        Self::new_with_ids(source, identified)
    }

    /// Creates a flare scene with application-owned stable element identities.
    pub fn new_with_ids(
        source: FlareSource,
        elements: Vec<FlareElementSpec>,
    ) -> Result<Self, FlareError> {
        if elements.is_empty() {
            return Err(FlareError::EmptyElements);
        }
        let mut ids = Vec::with_capacity(elements.len());
        let mut values = Vec::with_capacity(elements.len());
        for spec in elements {
            if ids.contains(&spec.id) {
                return Err(FlareError::DuplicateElementId(spec.id));
            }
            spec.element.validate()?;
            ids.push(spec.id);
            values.push(spec.element);
        }
        Ok(Self {
            source,
            sources: FlareSourceSet {
                sources: vec![source],
            },
            elements: values,
            element_ids: ids,
            output: FlareOutput::default(),
        })
    }

    /// Returns the normalized flare source.
    pub const fn source(&self) -> FlareSource {
        self.source
    }

    /// Returns all batched source points in render order.
    pub fn sources(&self) -> &[FlareSource] {
        self.sources.as_slice()
    }

    /// Returns the validated source collection for graph-side source reduction.
    pub fn source_set(&self) -> &FlareSourceSet {
        &self.sources
    }

    /// Returns a copy of this scene using multiple independently positioned sources.
    pub fn with_sources(mut self, sources: FlareSourceSet) -> Self {
        self.source = sources.as_slice()[0];
        self.sources = sources;
        self
    }

    /// Returns a copy of this scene with a host-provided source position.
    pub const fn with_source(mut self, source: FlareSource) -> Self {
        self.source = source;
        self
    }

    /// Returns the configured procedural elements in render order.
    pub fn elements(&self) -> &[FlareElement] {
        &self.elements
    }

    /// Returns stable identities aligned with [`Self::elements`].
    pub fn element_ids(&self) -> &[FlareElementId] {
        &self.element_ids
    }

    /// Returns the stable identity of an element by render-order index.
    pub fn element_id(&self, index: usize) -> Option<FlareElementId> {
        self.element_ids.get(index).copied()
    }

    /// Evaluates deterministic animation for a host-provided frame.
    pub fn animated(&self, animation: FlareAnimation, frame: FlareFrame) -> Self {
        let elements = self
            .elements
            .iter()
            .zip(&self.element_ids)
            .map(|(element, id)| {
                element.with_intensity_multiplier(animation.multiplier(self.source, *id, frame))
            })
            .collect();
        Self {
            source: self.source,
            sources: self.sources.clone(),
            elements,
            element_ids: self.element_ids.clone(),
            output: self.output,
        }
    }

    /// Returns the requested graph output precision.
    pub const fn output(&self) -> FlareOutput {
        self.output
    }

    /// Selects the output precision while preserving the validated scene.
    pub const fn with_output(mut self, output: FlareOutput) -> Self {
        self.output = output;
        self
    }
}

/// Errors returned by lens-flare configuration and reference rendering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FlareError {
    /// Source coordinates are not finite normalized values.
    InvalidSource {
        /// Horizontal component supplied to the operation.
        x: f32,
        /// Vertical component supplied to the operation.
        y: f32,
    },
    /// No procedural element was supplied.
    EmptyElements,
    /// No source point was supplied.
    EmptySources,
    /// The one-pass renderer cannot encode more than the supported source count.
    TooManySources {
        /// Number of sources supplied.
        actual: usize,
        /// Maximum number of sources supported.
        maximum: usize,
    },
    /// Two elements used the same stable identity.
    DuplicateElementId(FlareElementId),
    /// A radius or intensity is invalid.
    InvalidRadius {
        /// Name of the invalid parameter.
        name: &'static str,
        /// Invalid value supplied for the named parameter.
        value: f32,
    },
    /// A non-negative value is invalid.
    InvalidValue {
        /// Name of the invalid parameter.
        name: &'static str,
        /// Invalid value supplied for the named parameter.
        value: f32,
    },
    /// A color component is invalid.
    InvalidColor(FlareColor),
    /// The input byte length does not match the requested extent.
    InvalidInputLength {
        /// Required input length in bytes.
        expected: usize,
        /// Actual input length in bytes.
        actual: usize,
    },
}

impl fmt::Display for FlareError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSource { x, y } => write!(formatter, "invalid flare source ({x}, {y})"),
            Self::EmptyElements => formatter.write_str("a flare must contain an element"),
            Self::EmptySources => formatter.write_str("a flare must contain a source"),
            Self::TooManySources { actual, maximum } => {
                write!(
                    formatter,
                    "flare has {actual} sources, maximum is {maximum}"
                )
            }
            Self::DuplicateElementId(id) => {
                write!(formatter, "duplicate flare element ID: {}", id.get())
            }
            Self::InvalidRadius { name, value } | Self::InvalidValue { name, value } => {
                write!(formatter, "invalid {name}: {value}")
            }
            Self::InvalidColor(color) => write!(formatter, "invalid flare color: {color:?}"),
            Self::InvalidInputLength { expected, actual } => {
                write!(
                    formatter,
                    "flare input has {actual} bytes, expected {expected}"
                )
            }
        }
    }
}

impl std::error::Error for FlareError {}

fn validate_positive(name: &'static str, value: f32) -> Result<(), FlareError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(FlareError::InvalidRadius { name, value });
    }
    Ok(())
}

fn validate_non_negative(name: &'static str, value: f32) -> Result<(), FlareError> {
    if !value.is_finite() || value < 0.0 {
        return Err(FlareError::InvalidValue { name, value });
    }
    Ok(())
}

fn validate_finite(name: &'static str, value: f32) -> Result<(), FlareError> {
    if !value.is_finite() {
        return Err(FlareError::InvalidValue { name, value });
    }
    Ok(())
}

fn validate_unit(name: &'static str, value: f32) -> Result<(), FlareError> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(FlareError::InvalidValue { name, value });
    }
    Ok(())
}

fn seeded_phase(seed: u64) -> f32 {
    seeded_value(seed) * std::f32::consts::TAU
}

fn seeded_value(mut value: u64) -> f32 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^= value >> 31;
    (value as u32) as f32 / u32::MAX as f32
}

/// Renders a flare over an RGBA8 image using the deterministic CPU reference equations.
pub fn lens_flare_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    flare: &LensFlare,
) -> Result<Vec<u8>, FlareError> {
    let expected = width as usize * height as usize * 4;
    if input.len() != expected {
        return Err(FlareError::InvalidInputLength {
            expected,
            actual: input.len(),
        });
    }
    let mut output = input.to_vec();
    let aspect = width as f32 / height.max(1) as f32;
    for y in 0..height {
        for x in 0..width {
            let uv = (
                (x as f32 + 0.5) / width.max(1) as f32,
                (y as f32 + 0.5) / height.max(1) as f32,
            );
            let dx = (uv.0 - flare.source.x) * aspect;
            let dy = uv.1 - flare.source.y;
            let radius = (dx * dx + dy * dy).sqrt();
            let mut emission = [0.0; 3];
            for element in &flare.elements {
                match *element {
                    FlareElement::Glow {
                        radius: scale,
                        intensity,
                        color,
                    } => {
                        let value = (-radius * radius / (scale * scale)).exp() * intensity;
                        add_color(&mut emission, color, value);
                    }
                    FlareElement::Halo {
                        inner_radius,
                        outer_radius,
                        intensity,
                        color,
                    } => {
                        let width = (outer_radius - inner_radius).max(f32::EPSILON);
                        let distance = ((radius - inner_radius).abs() / width).min(1.0);
                        let value = (1.0 - distance).powi(2) * intensity;
                        add_color(&mut emission, color, value);
                    }
                    FlareElement::Ring {
                        radius: ring_radius,
                        thickness,
                        intensity,
                        color,
                    } => {
                        let distance = ((radius - ring_radius).abs() / thickness).min(1.0);
                        add_color(&mut emission, color, (1.0 - distance).powi(2) * intensity);
                    }
                    FlareElement::Streak {
                        length,
                        width,
                        rotation,
                        intensity,
                        color,
                    } => {
                        let (sin, cos) = rotation.sin_cos();
                        let local_x = dx * cos + dy * sin;
                        let local_y = -dx * sin + dy * cos;
                        let along = (local_x.abs() / length).min(1.0);
                        let across = (local_y.abs() / width).min(1.0);
                        add_color(
                            &mut emission,
                            color,
                            (1.0 - along).powi(2) * (1.0 - across).powi(2) * intensity,
                        );
                    }
                    FlareElement::Ghost {
                        offset,
                        radius: ghost_radius,
                        intensity,
                        color,
                    } => {
                        let center_x = 0.5 + (flare.source.x - 0.5) * offset;
                        let center_y = 0.5 + (flare.source.y - 0.5) * offset;
                        let ghost_dx = (uv.0 - center_x) * aspect;
                        let ghost_dy = uv.1 - center_y;
                        let distance = (ghost_dx * ghost_dx + ghost_dy * ghost_dy).sqrt();
                        add_color(
                            &mut emission,
                            color,
                            (-distance * distance / (ghost_radius * ghost_radius)).exp()
                                * intensity,
                        );
                    }
                    FlareElement::Iris {
                        radius: iris_radius,
                        softness,
                        blades,
                        intensity,
                        color,
                    } => {
                        let angle = dy.atan2(dx);
                        let blade = ((angle * blades as f32 / std::f32::consts::TAU).cos().abs()
                            * 0.5
                            + 0.5)
                            * iris_radius;
                        let edge = ((blade - radius) / softness.max(0.0001)).clamp(0.0, 1.0);
                        add_color(&mut emission, color, edge * intensity);
                    }
                    FlareElement::Starburst {
                        radius: burst_radius,
                        rays,
                        rotation,
                        intensity,
                        color,
                    } => {
                        let angle = dy.atan2(dx) + rotation;
                        let ray = (angle * rays as f32 / std::f32::consts::TAU).cos().abs();
                        let radial = (1.0 - radius / burst_radius).clamp(0.0, 1.0);
                        add_color(&mut emission, color, ray.powi(8) * radial * intensity);
                    }
                }
            }
            let index = ((y * width + x) * 4) as usize;
            for channel in 0..3 {
                output[index + channel] =
                    ((input[index + channel] as f32 / 255.0 + emission[channel]).min(1.0) * 255.0)
                        .round() as u8;
            }
        }
    }
    Ok(output)
}

/// Renders one deterministic animated flare frame using the RGBA8 reference path.
pub fn lens_flare_animated_rgba8(
    input: &[u8],
    width: u32,
    height: u32,
    flare: &LensFlare,
    animation: FlareAnimation,
    frame: FlareFrame,
) -> Result<Vec<u8>, FlareError> {
    lens_flare_rgba8(input, width, height, &flare.animated(animation, frame))
}

/// Applies an RGBA8 occlusion matte to a linear flare emission value.
pub fn occluded_flare_emission_rgba8(
    emission: [f32; 3],
    matte_pixel: [u8; 4],
    policy: FlareOcclusion,
) -> [f32; 3] {
    let matte = match policy.channel {
        FlareOcclusionChannel::Luminance => {
            (0.2126 * f32::from(matte_pixel[0])
                + 0.7152 * f32::from(matte_pixel[1])
                + 0.0722 * f32::from(matte_pixel[2]))
                / 255.0
        }
        FlareOcclusionChannel::Alpha => f32::from(matte_pixel[3]) / 255.0,
    };
    let visibility = policy.visibility(matte);
    emission.map(|value| value * visibility)
}

fn add_color(target: &mut [f32; 3], color: FlareColor, amount: f32) {
    target[0] += color.r * amount;
    target[1] += color.g * amount;
    target[2] += color.b * amount;
}

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let normalized = ((value - edge0) / (edge1 - edge0).max(f32::EPSILON)).clamp(0.0, 1.0);
    normalized * normalized * (3.0 - 2.0 * normalized)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glow() -> FlareElement {
        FlareElement::Glow {
            radius: 0.2,
            intensity: 0.5,
            color: FlareColor::WARM_WHITE,
        }
    }

    #[test]
    fn validates_flare_shape_and_values() {
        assert_eq!(
            LensFlare::new(FlareSource::new(0.5, 0.5).unwrap(), Vec::new()),
            Err(FlareError::EmptyElements)
        );
        assert!(FlareSource::new(f32::NAN, 0.5).is_err());
        assert!(
            LensFlare::new(
                FlareSource::new(0.5, 0.5).unwrap(),
                vec![FlareElement::Glow {
                    radius: 0.0,
                    intensity: 1.0,
                    color: FlareColor::WARM_WHITE,
                }]
            )
            .is_err()
        );
    }

    #[test]
    fn reference_is_deterministic_and_brightest_at_source() {
        let flare = LensFlare::new(FlareSource::new(0.5, 0.5).unwrap(), vec![glow()]).unwrap();
        let input = vec![0; 8 * 8 * 4];
        let first = lens_flare_rgba8(&input, 8, 8, &flare).unwrap();
        let second = lens_flare_rgba8(&input, 8, 8, &flare).unwrap();
        assert_eq!(first, second);
        let center = ((4 * 8 + 4) * 4) as usize;
        let corner = 0;
        assert!(first[center] > first[corner]);
    }

    #[test]
    fn validates_and_renders_the_complete_procedural_element_family() {
        let elements = vec![
            FlareElement::Ring {
                radius: 0.2,
                thickness: 0.03,
                intensity: 0.4,
                color: FlareColor::WARM_WHITE,
            },
            FlareElement::Streak {
                length: 0.4,
                width: 0.02,
                rotation: 0.3,
                intensity: 0.2,
                color: FlareColor::WARM_WHITE,
            },
            FlareElement::Ghost {
                offset: -0.8,
                radius: 0.08,
                intensity: 0.3,
                color: FlareColor::WARM_WHITE,
            },
            FlareElement::Iris {
                radius: 0.15,
                softness: 0.03,
                blades: 6,
                intensity: 0.2,
                color: FlareColor::WARM_WHITE,
            },
            FlareElement::Starburst {
                radius: 0.3,
                rays: 8,
                rotation: 0.1,
                intensity: 0.2,
                color: FlareColor::WARM_WHITE,
            },
        ];
        let flare = LensFlare::new(FlareSource::new(0.65, 0.35).unwrap(), elements).unwrap();
        let output = lens_flare_rgba8(&vec![0; 32 * 24 * 4], 32, 24, &flare).unwrap();
        assert!(output.iter().any(|channel| *channel != 0));
        assert!(
            LensFlare::new(
                FlareSource::new(0.5, 0.5).unwrap(),
                vec![FlareElement::Iris {
                    radius: 0.2,
                    softness: 0.1,
                    blades: 2,
                    intensity: 1.0,
                    color: FlareColor::WARM_WHITE,
                }]
            )
            .is_err()
        );
    }

    #[test]
    fn occlusion_is_monotonic_and_supports_alpha_mattes() {
        let policy = FlareOcclusion::new(0.25, 0.5, FlareOcclusionChannel::Luminance).unwrap();
        let clear = policy.visibility(0.0);
        let partial = policy.visibility(0.5);
        let blocked = policy.visibility(1.0);
        assert_eq!(clear, 1.0);
        assert!(clear > partial && partial > blocked);

        let alpha_policy = FlareOcclusion::new(0.5, 0.0, FlareOcclusionChannel::Alpha).unwrap();
        assert_eq!(
            occluded_flare_emission_rgba8([2.0, 1.0, 0.5], [255, 255, 255, 0], alpha_policy),
            [2.0, 1.0, 0.5]
        );
        assert_eq!(
            occluded_flare_emission_rgba8([2.0, 1.0, 0.5], [0, 0, 0, 255], alpha_policy),
            [0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn user_owned_ids_are_stable_and_duplicates_are_rejected() {
        let elements = vec![
            FlareElementSpec {
                id: FlareElementId::new(42),
                element: glow(),
            },
            FlareElementSpec {
                id: FlareElementId::new(9001),
                element: glow(),
            },
        ];
        let flare = LensFlare::new_with_ids(FlareSource::new(0.5, 0.5).unwrap(), elements).unwrap();
        assert_eq!(
            flare.element_ids(),
            &[FlareElementId::new(42), FlareElementId::new(9001)]
        );
        assert_eq!(flare.element_id(1), Some(FlareElementId::new(9001)));

        let duplicate = vec![
            FlareElementSpec {
                id: FlareElementId::new(7),
                element: glow(),
            },
            FlareElementSpec {
                id: FlareElementId::new(7),
                element: glow(),
            },
        ];
        assert!(matches!(
            LensFlare::new_with_ids(FlareSource::new(0.5, 0.5).unwrap(), duplicate),
            Err(FlareError::DuplicateElementId(FlareElementId(7)))
        ));
    }

    #[test]
    fn animation_is_deterministic_and_frame_sensitive() {
        let flare = LensFlare::new_with_ids(
            FlareSource::new(0.5, 0.5).unwrap(),
            vec![FlareElementSpec {
                id: FlareElementId::new(42),
                element: glow(),
            }],
        )
        .unwrap();
        let animation = FlareAnimation::new(123)
            .with_flicker(0.5, 2.0, FlareFlickerMode::ValueNoise)
            .unwrap()
            .with_shimmer(0.25, 3.0)
            .unwrap();
        let frame = FlareFrame::new(10, 0.5).unwrap();
        let first = flare.animated(animation, frame);
        let second = flare.animated(animation, frame);
        assert_eq!(first, second);
        assert_ne!(
            first.elements(),
            flare
                .animated(animation, FlareFrame::new(11, 0.5).unwrap())
                .elements()
        );
    }
}
