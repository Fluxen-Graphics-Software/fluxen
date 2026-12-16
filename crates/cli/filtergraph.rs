use std::{
    collections::HashSet,
    fs::{File, Metadata},
    io::{self, Read},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use std::{fmt::Display, str::FromStr};

use motionforge::algorithms::{Bloom, BloomError, Glow, GlowError, GlowMode, TranslationWarp};
use motionforge::algorithms::{
    ChannelShuffle, Exposure, FlareColor, FlareElement, FlareElementId, FlareElementSpec,
    FlareSource, FlareSourceSet, Gamma, GaussianBlur, LensFlare, Levels, MAX_FLARE_SOURCES,
    MAX_GPU_FLARE_ELEMENTS, PanoramaCanvas, RgbaChannel, Saturation, ShuffleSource,
};
use motionforge::color::{Sharpen, Vibrance, WhiteBalance};
use motionforge::graph::{BlendMaskFit, ObjectMarkerConfig};
use motionforge::prelude::Extent;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Syntax {
    Ffmpeg,
    Compact,
}

impl Syntax {
    pub fn parse(value: &str) -> Result<Self, GraphError> {
        match value {
            "ffmpeg" => Ok(Self::Ffmpeg),
            "compact" => Ok(Self::Compact),
            _ => Err(GraphError::argument(format!(
                "filter syntax must be 'ffmpeg' or 'compact', got {value:?}"
            ))),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceSpan {
    pub start_byte: usize,
    pub end_byte: usize,
    pub line: usize,
    pub column: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphErrorKind {
    Argument,
    Syntax,
    DialectMismatch,
    UnknownFilter,
    UnavailableFilter,
    UnknownParameter,
    InvalidParameter,
    InvalidArity,
    InvalidLabel,
    DuplicateOutput,
    DuplicateMap,
    UnresolvedInput,
    UnresolvedMap,
}

impl GraphErrorKind {
    fn label(self) -> &'static str {
        match self {
            Self::Argument => "filtergraph argument error",
            Self::Syntax | Self::DialectMismatch => "filtergraph syntax error",
            Self::UnknownFilter => "filtergraph unknown filter",
            Self::UnavailableFilter => "filtergraph unavailable filter",
            Self::UnknownParameter => "filtergraph unknown parameter",
            Self::InvalidParameter => "filtergraph invalid parameter",
            Self::InvalidArity => "filtergraph invalid arity",
            Self::InvalidLabel => "filtergraph invalid label",
            Self::DuplicateOutput => "filtergraph duplicate output",
            Self::DuplicateMap => "filtergraph duplicate map",
            Self::UnresolvedInput => "filtergraph unresolved input",
            Self::UnresolvedMap => "filtergraph unresolved map",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GraphError {
    pub kind: GraphErrorKind,
    pub detail: String,
    pub span: Option<SourceSpan>,
}

impl GraphError {
    fn argument(detail: impl Into<String>) -> Self {
        Self {
            kind: GraphErrorKind::Argument,
            detail: detail.into(),
            span: None,
        }
    }

    fn at(
        source: &str,
        start: usize,
        end: usize,
        kind: GraphErrorKind,
        detail: impl Into<String>,
    ) -> Self {
        let start = start.min(source.len());
        let before = &source[..start];
        let line = before.bytes().filter(|byte| *byte == b'\n').count() + 1;
        let line_start = before.rfind('\n').map_or(0, |index| index + 1);
        let column = source[line_start..start].chars().count() + 1;
        Self {
            kind,
            detail: detail.into(),
            span: Some(SourceSpan {
                start_byte: start,
                end_byte: end.min(source.len()).max(start),
                line,
                column,
            }),
        }
    }

    fn dialect_mismatch(source: &str, start: usize, end: usize, detail: impl Into<String>) -> Self {
        let mut error = Self::at(source, start, end, GraphErrorKind::Syntax, detail);
        error.kind = GraphErrorKind::DialectMismatch;
        error
    }
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(span) = &self.span {
            write!(
                formatter,
                "{} at line {}, column {}: {}",
                self.kind.label(),
                span.line,
                span.column,
                self.detail
            )
        } else {
            write!(formatter, "{}: {}", self.kind.label(), self.detail)
        }
    }
}

impl std::error::Error for GraphError {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GraphInput {
    pub label: String,
    pub path: String,
}

impl GraphInput {
    pub(crate) fn label_path(&self) -> Option<&str> {
        self.path.strip_prefix("labels:")
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum FilterOperation {
    GaussianBlur(GaussianBlur),
    Exposure(Exposure),
    Gamma(Gamma),
    Saturation(Saturation),
    Levels(Levels),
    WhiteBalance(WhiteBalance),
    Vibrance(Vibrance),
    Sharpen(Sharpen),
    Warp(TranslationWarp),
    Glow(GlowSettings),
    Bloom(BloomSettings),
    Sobel,
    Shuffle(ChannelShuffle),
    Blend(BlendSettings),
    LensFlare(LensFlareSettings),
    Panorama(PanoramaSettings),
    Multifocus(MultifocusSettings),
    ObjectMarker(ObjectMarkerSettings),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlowSettings {
    radius: u32,
    intensity: f32,
    gate: Option<f32>,
    mode: GlowMode,
}

impl Default for GlowSettings {
    fn default() -> Self {
        Self {
            radius: 9,
            intensity: 1.0,
            gate: None,
            mode: GlowMode::Add,
        }
    }
}

impl GlowSettings {
    pub(crate) fn config(self) -> Result<Glow, GlowError> {
        Glow::new(self.radius, self.intensity, self.gate, self.mode)
    }
}

pub(crate) fn append_glow_settings(text: &mut String, settings: GlowSettings) {
    use std::fmt::Write as _;
    let mode = match settings.mode {
        GlowMode::Add => "add",
        GlowMode::Screen => "screen",
    };
    write!(
        text,
        "glow=radius={}:intensity={}:mode={mode}",
        settings.radius, settings.intensity
    )
    .expect("writing into a String should succeed");
    if let Some(gate) = settings.gate {
        write!(text, ":gate={gate}").expect("writing into a String should succeed");
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BloomSettings {
    radius: u32,
    intensity: f32,
    threshold: f32,
    knee: f32,
}

impl Default for BloomSettings {
    fn default() -> Self {
        Self {
            radius: 8,
            intensity: 1.0,
            threshold: 0.6,
            knee: 0.15,
        }
    }
}

impl BloomSettings {
    pub(crate) fn config(self) -> Result<Bloom, BloomError> {
        Bloom::new(self.radius, self.intensity, self.threshold, self.knee)
    }
}

pub(crate) fn append_bloom_settings(text: &mut String, settings: BloomSettings) {
    use std::fmt::Write as _;
    write!(
        text,
        "bloom=radius={}:intensity={}:threshold={}:knee={}",
        settings.radius, settings.intensity, settings.threshold, settings.knee
    )
    .expect("writing into a String should succeed");
}

const LENS_FLARE_SCENE_SCHEMA_VERSION: u32 = 1;
pub(crate) const MAX_LENS_FLARE_SCENE_BYTES: u64 = 64 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct LensFlareSettings {
    pub sources: Vec<FlareSource>,
    pub elements: Vec<FlareElementSpec>,
}

impl Default for LensFlareSettings {
    fn default() -> Self {
        Self {
            sources: vec![FlareSource { x: 0.5, y: 0.5 }],
            elements: vec![FlareElementSpec {
                id: FlareElementId::new(0),
                element: FlareElement::Glow {
                    radius: 0.12,
                    intensity: 0.6,
                    color: FlareColor::WARM_WHITE,
                },
            }],
        }
    }
}

impl LensFlareSettings {
    pub fn to_lens_flare(&self) -> Result<LensFlare, String> {
        if self.sources.is_empty() {
            return Err("Lens Flare scene must contain at least one source".into());
        }
        if self.sources.len() > MAX_FLARE_SOURCES {
            return Err(format!(
                "Lens Flare scene has {} sources; the GPU limit is {MAX_FLARE_SOURCES}",
                self.sources.len()
            ));
        }
        if self.elements.is_empty() {
            return Err("Lens Flare scene must contain at least one element".into());
        }
        if self.elements.len() > MAX_GPU_FLARE_ELEMENTS {
            return Err(format!(
                "Lens Flare scene has {} elements; the GPU limit is {MAX_GPU_FLARE_ELEMENTS}",
                self.elements.len()
            ));
        }

        let validated_sources = self
            .sources
            .iter()
            .map(|source| FlareSource::new(source.x, source.y).map_err(|error| error.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let source_set =
            FlareSourceSet::new(validated_sources).map_err(|error| error.to_string())?;
        LensFlare::new_with_ids(self.sources[0], self.elements.clone())
            .map(|flare| flare.with_sources(source_set))
            .map_err(|error| error.to_string())
    }

    fn to_scene_json(&self) -> Result<Vec<u8>, String> {
        let scene = LensFlareSceneDto {
            schema_version: LENS_FLARE_SCENE_SCHEMA_VERSION,
            sources: self
                .sources
                .iter()
                .map(|source| FlareSourceDto {
                    x: source.x,
                    y: source.y,
                })
                .collect(),
            elements: self
                .elements
                .iter()
                .map(|spec| FlareElementDto::from_spec(*spec))
                .collect(),
        };
        serde_json::to_vec(&scene)
            .map_err(|error| format!("could not encode Lens Flare scene: {error}"))
    }

    fn from_scene_json(json: &[u8]) -> Result<Self, String> {
        let scene: LensFlareSceneDto = serde_json::from_slice(json)
            .map_err(|error| format!("invalid Lens Flare scene JSON: {error}"))?;
        if scene.schema_version != LENS_FLARE_SCENE_SCHEMA_VERSION {
            return Err(format!(
                "unsupported Lens Flare scene schema version {}; supported version is {}",
                scene.schema_version, LENS_FLARE_SCENE_SCHEMA_VERSION
            ));
        }

        let sources = scene
            .sources
            .into_iter()
            .map(|source| FlareSource::new(source.x, source.y).map_err(|error| error.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let elements = scene
            .elements
            .into_iter()
            .map(FlareElementDto::into_spec)
            .collect::<Result<Vec<_>, _>>()?;
        let settings = Self { sources, elements };
        settings.to_lens_flare()?;
        Ok(settings)
    }

    fn to_scene_hex(&self) -> Result<String, String> {
        let bytes = self.to_scene_json()?;
        let mut encoded = String::with_capacity(bytes.len() * 2);
        for byte in bytes {
            use std::fmt::Write as _;
            write!(encoded, "{byte:02x}").expect("writing to a String cannot fail");
        }
        Ok(encoded)
    }

    fn from_scene_hex(hex: &str) -> Result<Self, String> {
        if !hex.len().is_multiple_of(2) {
            return Err(
                "Lens Flare scene-json must contain an even number of hexadecimal digits".into(),
            );
        }
        if hex.len() as u64 > MAX_LENS_FLARE_SCENE_BYTES * 2 {
            return Err(format!(
                "Lens Flare scene-json exceeds the {} byte scene limit",
                MAX_LENS_FLARE_SCENE_BYTES
            ));
        }
        let mut bytes = Vec::with_capacity(hex.len() / 2);
        for pair in hex.as_bytes().as_chunks::<2>().0 {
            let digit = |value: u8| match value {
                b'0'..=b'9' => Some(value - b'0'),
                b'a'..=b'f' => Some(value - b'a' + 10),
                b'A'..=b'F' => Some(value - b'A' + 10),
                _ => None,
            };
            let high = digit(pair[0]).ok_or_else(|| {
                "Lens Flare scene-json contains a non-hexadecimal digit".to_owned()
            })?;
            let low = digit(pair[1]).ok_or_else(|| {
                "Lens Flare scene-json contains a non-hexadecimal digit".to_owned()
            })?;
            bytes.push((high << 4) | low);
        }
        Self::from_scene_json(&bytes)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LensFlareSceneDto {
    schema_version: u32,
    sources: Vec<FlareSourceDto>,
    elements: Vec<FlareElementDto>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FlareSourceDto {
    x: f32,
    y: f32,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum FlareElementDto {
    Glow {
        id: u64,
        radius: f32,
        intensity: f32,
        color: FlareColorDto,
    },
    Halo {
        id: u64,
        inner_radius: f32,
        outer_radius: f32,
        intensity: f32,
        color: FlareColorDto,
    },
    Ring {
        id: u64,
        radius: f32,
        thickness: f32,
        intensity: f32,
        color: FlareColorDto,
    },
    Streak {
        id: u64,
        length: f32,
        width: f32,
        rotation: f32,
        intensity: f32,
        color: FlareColorDto,
    },
    Ghost {
        id: u64,
        offset: f32,
        radius: f32,
        intensity: f32,
        color: FlareColorDto,
    },
    Iris {
        id: u64,
        radius: f32,
        softness: f32,
        blades: u32,
        intensity: f32,
        color: FlareColorDto,
    },
    Starburst {
        id: u64,
        radius: f32,
        rays: u32,
        rotation: f32,
        intensity: f32,
        color: FlareColorDto,
    },
}

impl FlareElementDto {
    fn from_spec(spec: FlareElementSpec) -> Self {
        let id = spec.id.get();
        match spec.element {
            FlareElement::Glow {
                radius,
                intensity,
                color,
            } => Self::Glow {
                id,
                radius,
                intensity,
                color: color.into(),
            },
            FlareElement::Halo {
                inner_radius,
                outer_radius,
                intensity,
                color,
            } => Self::Halo {
                id,
                inner_radius,
                outer_radius,
                intensity,
                color: color.into(),
            },
            FlareElement::Ring {
                radius,
                thickness,
                intensity,
                color,
            } => Self::Ring {
                id,
                radius,
                thickness,
                intensity,
                color: color.into(),
            },
            FlareElement::Streak {
                length,
                width,
                rotation,
                intensity,
                color,
            } => Self::Streak {
                id,
                length,
                width,
                rotation,
                intensity,
                color: color.into(),
            },
            FlareElement::Ghost {
                offset,
                radius,
                intensity,
                color,
            } => Self::Ghost {
                id,
                offset,
                radius,
                intensity,
                color: color.into(),
            },
            FlareElement::Iris {
                radius,
                softness,
                blades,
                intensity,
                color,
            } => Self::Iris {
                id,
                radius,
                softness,
                blades,
                intensity,
                color: color.into(),
            },
            FlareElement::Starburst {
                radius,
                rays,
                rotation,
                intensity,
                color,
            } => Self::Starburst {
                id,
                radius,
                rays,
                rotation,
                intensity,
                color: color.into(),
            },
        }
    }

    fn into_spec(self) -> Result<FlareElementSpec, String> {
        let (id, element) = match self {
            Self::Glow {
                id,
                radius,
                intensity,
                color,
            } => (
                id,
                FlareElement::Glow {
                    radius,
                    intensity,
                    color: color.into(),
                },
            ),
            Self::Halo {
                id,
                inner_radius,
                outer_radius,
                intensity,
                color,
            } => (
                id,
                FlareElement::Halo {
                    inner_radius,
                    outer_radius,
                    intensity,
                    color: color.into(),
                },
            ),
            Self::Ring {
                id,
                radius,
                thickness,
                intensity,
                color,
            } => (
                id,
                FlareElement::Ring {
                    radius,
                    thickness,
                    intensity,
                    color: color.into(),
                },
            ),
            Self::Streak {
                id,
                length,
                width,
                rotation,
                intensity,
                color,
            } => (
                id,
                FlareElement::Streak {
                    length,
                    width,
                    rotation,
                    intensity,
                    color: color.into(),
                },
            ),
            Self::Ghost {
                id,
                offset,
                radius,
                intensity,
                color,
            } => (
                id,
                FlareElement::Ghost {
                    offset,
                    radius,
                    intensity,
                    color: color.into(),
                },
            ),
            Self::Iris {
                id,
                radius,
                softness,
                blades,
                intensity,
                color,
            } => (
                id,
                FlareElement::Iris {
                    radius,
                    softness,
                    blades,
                    intensity,
                    color: color.into(),
                },
            ),
            Self::Starburst {
                id,
                radius,
                rays,
                rotation,
                intensity,
                color,
            } => (
                id,
                FlareElement::Starburst {
                    radius,
                    rays,
                    rotation,
                    intensity,
                    color: color.into(),
                },
            ),
        };
        Ok(FlareElementSpec {
            id: FlareElementId::new(id),
            element,
        })
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FlareColorDto {
    r: f32,
    g: f32,
    b: f32,
}

impl From<FlareColor> for FlareColorDto {
    fn from(color: FlareColor) -> Self {
        Self {
            r: color.r,
            g: color.g,
            b: color.b,
        }
    }
}

impl From<FlareColorDto> for FlareColor {
    fn from(color: FlareColorDto) -> Self {
        Self {
            r: color.r,
            g: color.g,
            b: color.b,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerSettings {
    pub threshold: u8,
    pub contours: bool,
}

impl Default for ObjectMarkerSettings {
    fn default() -> Self {
        Self {
            threshold: ObjectMarkerConfig::default().threshold,
            contours: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultifocusSettings {
    pub iterations: usize,
    pub automatic_crop: bool,
    pub crop_inset: f32,
    pub levels: u32,
    pub sharpness: f32,
    pub enhance_contrast: bool,
}

impl Default for MultifocusSettings {
    fn default() -> Self {
        Self {
            iterations: 200,
            automatic_crop: true,
            crop_inset: 0.015,
            levels: 6,
            sharpness: 1.0,
            enhance_contrast: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanoramaSettings {
    pub canvas: PanoramaCanvas,
    pub feather_width: u32,
}

impl PanoramaSettings {
    pub fn new(
        width: u32,
        height: u32,
        origin_x: i32,
        origin_y: i32,
        feather_width: u32,
    ) -> Result<Self, motionforge::algorithms::PanoramaError> {
        Ok(Self {
            canvas: PanoramaCanvas::new(Extent::new_2d(width, height), (origin_x, origin_y))?,
            feather_width,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendSettings {
    pub config: motionforge::algorithms::Blend,
    pub mask_fit: BlendMaskFit,
    pub(crate) mask_channel: BlendMaskChannel,
    pub(crate) mask_label: Option<u32>,
    pub mask_x: i32,
    pub mask_y: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlendMaskChannel {
    Alpha,
    Gray,
}

impl BlendSettings {
    pub const fn new(config: motionforge::algorithms::Blend) -> Self {
        Self {
            config,
            mask_fit: BlendMaskFit::Contain,
            mask_channel: BlendMaskChannel::Alpha,
            mask_label: None,
            mask_x: 0,
            mask_y: 0,
        }
    }
}

impl FilterOperation {
    /// Gives the filter's canonical spelling in a graph document.
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::GaussianBlur(_) => "blur",
            Self::Exposure(_) => "exposure",
            Self::Gamma(_) => "gamma",
            Self::Saturation(_) => "saturation",
            Self::Levels(_) => "levels",
            Self::WhiteBalance(_) => "white-balance",
            Self::Vibrance(_) => "vibrance",
            Self::Sharpen(_) => "sharpen",
            Self::Warp(_) => "warp",
            Self::Glow(_) => "glow",
            Self::Bloom(_) => "bloom",
            Self::Sobel => "sobel",
            Self::Shuffle(_) => "shuffle",
            Self::Blend(_) => "blend",
            Self::LensFlare(_) => "lens-flare",
            Self::Panorama(_) => "panorama",
            Self::Multifocus(_) => "multifocus",
            Self::ObjectMarker(_) => "object-marker",
        }
    }

    /// Writes the canonical filter name and parameter values.
    pub(crate) fn append_canonical(&self, expression: &mut String, has_matte: bool) {
        match self {
            Self::GaussianBlur(blur) => {
                expression.push_str("blur=radius=");
                expression.push_str(&blur.radius.to_string());
                expression.push_str(":sigma=");
                expression.push_str(&blur.sigma.to_string());
            }
            Self::Exposure(exposure) => {
                expression.push_str("exposure=stops=");
                expression.push_str(&exposure.stops.to_string());
            }
            Self::Gamma(config) => {
                expression.push_str(&format!("gamma=gamma={}", config.gamma));
            }
            Self::Saturation(config) => {
                expression.push_str(&format!("saturation=amount={}", config.amount));
            }
            Self::Levels(config) => {
                expression.push_str(&format!(
                    "levels=black={}:white={}:gamma={}",
                    config.input_black, config.input_white, config.gamma
                ));
            }
            Self::WhiteBalance(config) => expression.push_str(&format!(
                "white-balance=temperature={}:tint={}",
                config.temperature_kelvin, config.tint
            )),
            Self::Vibrance(config) => {
                expression.push_str(&format!("vibrance=amount={}", config.amount))
            }
            Self::Sharpen(config) => {
                expression.push_str(&format!("sharpen=amount={}", config.amount))
            }
            Self::Warp(config) => {
                expression.push_str(&format!("warp=dx={}:dy={}", config.dx, config.dy))
            }
            Self::Glow(settings) => append_glow_settings(expression, *settings),
            Self::Bloom(settings) => append_bloom_settings(expression, *settings),
            Self::Sobel => expression.push_str("sobel"),
            Self::Shuffle(config) => append_shuffle(expression, config),
            Self::Blend(settings) => append_blend_settings(expression, *settings, has_matte),
            Self::LensFlare(settings) => append_lens_flare_settings(expression, settings),
            Self::Panorama(settings) => append_panorama_settings(expression, *settings),
            Self::Multifocus(settings) => append_multifocus_settings(expression, *settings),
            Self::ObjectMarker(settings) => append_object_marker_settings(expression, *settings),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FilterNode {
    /// Ordered image inputs. The first entry is the primary input.
    pub inputs: Vec<String>,
    /// The primary input, retained as a convenient unary-operation view.
    pub input: String,
    pub operation: FilterOperation,
    pub output: String,
    pub source_span: SourceSpan,
    output_span: SourceSpan,
    pub(crate) scene_dependency: Option<SceneDependency>,
}

/// Invocation-local identity of a scene read from disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SceneDependency {
    path: PathBuf,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
}

impl SceneDependency {
    fn from_file(path: &str, file: &File) -> io::Result<Self> {
        let metadata = file.metadata()?;
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        #[cfg(not(unix))]
        let _ = metadata;
        Ok(Self {
            path: PathBuf::from(path),
            #[cfg(unix)]
            device: metadata.dev(),
            #[cfg(unix)]
            inode: metadata.ino(),
        })
    }

    /// Provides the invocation path for a diagnostic.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Tests identity against the descriptor of a candidate output file.
    #[cfg(unix)]
    pub(crate) fn matches(&self, candidate: &Metadata) -> bool {
        use std::os::unix::fs::MetadataExt;
        self.device == candidate.dev() && self.inode == candidate.ino()
    }

    #[cfg(not(unix))]
    pub(crate) fn matches(&self, _candidate: &Metadata) -> bool {
        false
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GraphOutput {
    pub label: String,
    pub source_span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FilterGraph {
    pub inputs: Vec<GraphInput>,
    pub nodes: Vec<FilterNode>,
    pub outputs: Vec<GraphOutput>,
}

impl FilterGraph {
    pub(crate) fn color_inputs(&self) -> impl Iterator<Item = &GraphInput> {
        self.inputs
            .iter()
            .filter(|input| input.label_path().is_none())
    }

    pub(crate) fn validate_categorical_bindings(&self) -> Result<(), GraphError> {
        let labels = self
            .inputs
            .iter()
            .filter(|input| input.label_path().is_some())
            .map(|input| input.label.as_str())
            .collect::<HashSet<_>>();
        let mut bound_labels = HashSet::new();
        for node in &self.nodes {
            let categorical = matches!(
                node.operation,
                FilterOperation::Blend(BlendSettings {
                    mask_label: Some(_),
                    ..
                })
            );
            if categorical
                && node
                    .inputs
                    .get(2)
                    .is_none_or(|matte| !labels.contains(matte.as_str()))
            {
                return Err(GraphError::argument(format!(
                    "Blend {:?} requires a labels:<path> source on its categorical matte pad",
                    node.output
                )));
            }
            for (pad, input) in node.inputs.iter().enumerate() {
                if labels.contains(input.as_str()) {
                    if !categorical || pad != 2 {
                        return Err(GraphError::argument(format!(
                            "categorical label source {input:?} may only connect to a Blend labels matte pad"
                        )));
                    }
                    bound_labels.insert(input.as_str());
                }
            }
        }
        if labels.is_empty() {
            return Ok(());
        }
        for input in &self.inputs {
            if let Some(path) = input.label_path()
                && (path.is_empty() || !bound_labels.contains(input.label.as_str()))
            {
                return Err(GraphError::argument(format!(
                    "categorical label source {:?} requires a nonempty path and a Blend labels matte pad",
                    input.label
                )));
            }
        }
        if self.inputs[0].label_path().is_some()
            || self
                .color_inputs()
                .any(|input| !input.path.starts_with("still:"))
        {
            return Err(GraphError::argument(
                "categorical label mattes require a primary image and only explicit still:<path> image inputs",
            ));
        }
        if self
            .outputs
            .iter()
            .any(|output| labels.contains(output.label.as_str()))
        {
            return Err(GraphError::argument(
                "categorical label sources must be consumed through a Blend matte pad",
            ));
        }
        Ok(())
    }

    pub fn canonical_text(&self) -> String {
        let mut text = String::new();
        for (index, node) in self.nodes.iter().enumerate() {
            if index != 0 {
                text.push(';');
            }
            for input in &node.inputs {
                text.push('[');
                text.push_str(input);
                text.push(']');
            }
            node.operation
                .append_canonical(&mut text, node.inputs.len() == 3);
            text.push('[');
            text.push_str(&node.output);
            text.push(']');
        }
        text.push('\n');
        text
    }
}

pub fn parse(
    input_specs: &[String],
    expression: &str,
    syntax: Syntax,
    maps: &[String],
    video_filter: bool,
) -> Result<FilterGraph, GraphError> {
    parse_with_mask_default(
        input_specs,
        expression,
        syntax,
        maps,
        video_filter,
        BlendMaskFit::Contain,
    )
}

pub(crate) fn parse_saved_graph(
    input_specs: &[String],
    expression: &str,
    maps: &[String],
) -> Result<FilterGraph, GraphError> {
    parse_with_mask_default(
        input_specs,
        expression,
        Syntax::Ffmpeg,
        maps,
        false,
        BlendMaskFit::Native,
    )
}

fn parse_with_mask_default(
    input_specs: &[String],
    expression: &str,
    syntax: Syntax,
    maps: &[String],
    video_filter: bool,
    default_mask_fit: BlendMaskFit,
) -> Result<FilterGraph, GraphError> {
    let inputs = parse_inputs(input_specs)?;
    if video_filter && inputs.len() != 1 {
        return Err(GraphError::argument("-vf requires exactly one -i input"));
    }
    if video_filter
        && expression
            .chars()
            .any(|character| matches!(character, '[' | ']'))
    {
        return Err(GraphError::argument(
            "-vf uses implicit input and output labels; bracket labels are not allowed",
        ));
    }
    if inputs.is_empty() {
        return Err(GraphError::argument(
            "filtergraph requires at least one -i input",
        ));
    }

    let graph_expression = if video_filter {
        format!("[{}]{}[out]", inputs[0].label, expression)
    } else {
        expression.to_owned()
    };
    let prefix_len = if video_filter {
        inputs[0].label.len() + 2
    } else {
        0
    };
    let mut reserved_labels = bracket_labels(&graph_expression);
    reserved_labels.extend(inputs.iter().map(|input| input.label.clone()));
    for map in maps {
        if let Ok(label) = unbracket_map(map) {
            reserved_labels.insert(label.to_owned());
        }
    }
    let nodes = parse_nodes(&graph_expression, syntax, reserved_labels, default_mask_fit).map_err(
        |mut error| {
            if video_filter && let Some(span) = &mut error.span {
                span.start_byte = span
                    .start_byte
                    .saturating_sub(prefix_len)
                    .min(expression.len());
                span.end_byte = span
                    .end_byte
                    .saturating_sub(prefix_len)
                    .min(expression.len());
                let corrected = span_for(expression, span.start_byte, span.end_byte);
                span.line = corrected.line;
                span.column = corrected.column;
            }
            error
        },
    )?;
    validate_output_namespaces(&graph_expression, &inputs, &nodes)?;
    let mut available = HashSet::new();
    let mut auxiliary_outputs = HashSet::new();
    for input in &inputs {
        available.insert(input.label.clone());
    }
    for node in &nodes {
        for input in &node.inputs {
            if !available.contains(input) {
                return Err(GraphError::at(
                    &graph_expression,
                    node.source_span.start_byte,
                    node.source_span.end_byte,
                    GraphErrorKind::UnresolvedInput,
                    format!("input label {input:?} has no source or producer"),
                ));
            }
        }
        if available.contains(&node.output) {
            return Err(GraphError::at(
                &graph_expression,
                node.output_span.start_byte,
                node.output_span.end_byte,
                GraphErrorKind::DuplicateOutput,
                format!("output label {:?} already has a producer", node.output),
            ));
        }
        if let FilterOperation::ObjectMarker(settings) = &node.operation {
            auxiliary_outputs.insert(format!("{}.labels", node.output));
            if settings.contours {
                auxiliary_outputs.insert(format!("{}.contours", node.output));
            }
        } else {
            available.insert(node.output.clone());
        }
    }

    let outputs = if video_filter && maps.is_empty() {
        vec![GraphOutput {
            label: "out".into(),
            source_span: span_for(
                &graph_expression,
                graph_expression.len(),
                graph_expression.len(),
            ),
        }]
    } else {
        if video_filter && (maps.len() != 1 || unbracket_map(&maps[0])? != "out") {
            return Err(GraphError::argument(
                "-vf accepts only the implicit -map [out] output",
            ));
        }
        if maps.is_empty() {
            return Err(GraphError::argument(
                "filtergraph requires at least one -map [label] output",
            ));
        }
        let mut mapped = HashSet::new();
        let mut outputs = Vec::with_capacity(maps.len());
        for map in maps {
            let label = unbracket_map(map)?;
            if let Some(node_label) = label.strip_suffix(".contours")
                && nodes.iter().any(|node| {
                    node.output == node_label
                        && matches!(
                            node.operation,
                            FilterOperation::ObjectMarker(ObjectMarkerSettings {
                                contours: false,
                                ..
                            })
                        )
                })
            {
                return Err(GraphError::at(
                    map,
                    0,
                    map.len(),
                    GraphErrorKind::UnresolvedMap,
                    format!(
                        "mapped Object Marker contour output {label:?} is disabled; set contours=true"
                    ),
                ));
            }
            if (!available.contains(label) && !auxiliary_outputs.contains(label))
                || inputs.iter().any(|input| input.label == label)
            {
                return Err(GraphError::at(
                    map,
                    0,
                    map.len(),
                    GraphErrorKind::UnresolvedMap,
                    format!("mapped label {label:?} has no filter output"),
                ));
            }
            if !mapped.insert(label.to_owned()) {
                return Err(GraphError::at(
                    map,
                    0,
                    map.len(),
                    GraphErrorKind::DuplicateMap,
                    format!("output label {label:?} is mapped more than once"),
                ));
            }
            outputs.push(GraphOutput {
                label: label.to_owned(),
                source_span: span_for(map, 0, map.len()),
            });
        }
        outputs
    };

    let graph = FilterGraph {
        inputs,
        nodes,
        outputs,
    };
    graph.validate_categorical_bindings()?;
    Ok(graph)
}

fn validate_output_namespaces(
    source: &str,
    inputs: &[GraphInput],
    nodes: &[FilterNode],
) -> Result<(), GraphError> {
    let mut labels = inputs
        .iter()
        .map(|input| input.label.clone())
        .collect::<HashSet<_>>();
    for node in nodes {
        let mut node_labels = vec![node.output.clone()];
        if let FilterOperation::ObjectMarker(settings) = &node.operation {
            node_labels.push(format!("{}.labels", node.output));
            if settings.contours {
                node_labels.push(format!("{}.contours", node.output));
            }
        }
        for label in node_labels {
            if !labels.insert(label.clone()) {
                return Err(GraphError::at(
                    source,
                    node.output_span.start_byte,
                    node.output_span.end_byte,
                    GraphErrorKind::DuplicateOutput,
                    format!(
                        "graph output label {label:?} conflicts with another image or Object Marker output"
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn bracket_labels(source: &str) -> HashSet<String> {
    let mut labels = HashSet::new();
    let mut cursor = 0;
    while let Some(relative_start) = source[cursor..].find('[') {
        let start = cursor + relative_start + 1;
        let Some(relative_end) = source[start..].find(']') else {
            break;
        };
        let end = start + relative_end;
        let label = &source[start..end];
        if valid_label(label) {
            labels.insert(label.to_owned());
        }
        cursor = end + 1;
    }
    labels
}

fn explicit_input(spec: &str) -> Option<(&str, &str)> {
    let (label, path) = spec.split_once('=')?;
    (!label.contains(['/', '\\', ':'])).then_some((label, path))
}

pub(crate) fn parse_inputs(specs: &[String]) -> Result<Vec<GraphInput>, GraphError> {
    let reserved = specs
        .iter()
        .map(String::as_str)
        .filter_map(explicit_input)
        .map(|(label, _)| label)
        .collect::<HashSet<_>>();
    let mut inputs = Vec::with_capacity(specs.len());
    let mut labels = HashSet::new();
    let mut next = 1_usize..;
    for spec in specs {
        let (label, path) = match explicit_input(spec) {
            Some((label, path)) => (label.to_owned(), path),
            None if specs.len() == 1 => ("in".to_owned(), spec.as_str()),
            None => (
                next.by_ref()
                    .map(|index| format!("in{index}"))
                    .find(|label| !reserved.contains(label.as_str()))
                    .expect("a finite set of explicit names leaves unnamed labels"),
                spec.as_str(),
            ),
        };
        if !valid_label(&label) || path.is_empty() {
            return Err(GraphError::argument(format!(
                "input {spec:?} must be a non-empty PATH or a valid LABEL=PATH binding"
            )));
        }
        if !labels.insert(label.clone()) {
            return Err(GraphError::argument(format!(
                "input label {label:?} is declared more than once"
            )));
        }
        inputs.push(GraphInput {
            label,
            path: path.to_owned(),
        });
    }
    Ok(inputs)
}

fn parse_nodes(
    source: &str,
    syntax: Syntax,
    mut reserved_labels: HashSet<String>,
    default_mask_fit: BlendMaskFit,
) -> Result<Vec<FilterNode>, GraphError> {
    if source.trim().is_empty() {
        return Err(GraphError::at(
            source,
            0,
            0,
            GraphErrorKind::Syntax,
            "graph is empty",
        ));
    }
    let chains = split_top_level(source, b';')?;
    let mut chains_of_nodes = Vec::new();
    for (chain_start, chain_end) in chains {
        if source[chain_start..chain_end].trim().is_empty() {
            return Err(GraphError::at(
                source,
                chain_start,
                chain_end,
                GraphErrorKind::Syntax,
                "empty chain",
            ));
        }
        let stages = if syntax == Syntax::Ffmpeg {
            split_top_level_range(source, chain_start, chain_end, b',')?
        } else {
            vec![(chain_start, chain_end)]
        };
        let mut chain_nodes = Vec::new();
        for (stage_start, stage_end) in stages {
            let (node, explicit_inputs) =
                parse_node(source, stage_start, stage_end, syntax, default_mask_fit)?;
            if explicit_inputs.len() > 1
                && !matches!(
                    &node.operation,
                    FilterOperation::Shuffle(_)
                        | FilterOperation::Blend(_)
                        | FilterOperation::Panorama(_)
                        | FilterOperation::Multifocus(_)
                        | FilterOperation::ObjectMarker(_)
                )
            {
                return Err(GraphError::at(
                    source,
                    stage_start,
                    stage_end,
                    GraphErrorKind::InvalidArity,
                    "unary filters require exactly one input label",
                ));
            }
            if matches!(&node.operation, FilterOperation::Shuffle(_)) && explicit_inputs.len() > 2 {
                return Err(GraphError::at(
                    source,
                    stage_start,
                    stage_end,
                    GraphErrorKind::InvalidArity,
                    "shuffle accepts one primary and one optional secondary input",
                ));
            }
            if matches!(&node.operation, FilterOperation::Blend(_))
                && !(2..=3).contains(&explicit_inputs.len())
            {
                return Err(GraphError::at(
                    source,
                    stage_start,
                    stage_end,
                    GraphErrorKind::InvalidArity,
                    "blend requires background and foreground with an optional third matte input",
                ));
            }
            if matches!(&node.operation, FilterOperation::Panorama(_))
                && explicit_inputs.is_empty()
                && chain_nodes.is_empty()
            {
                return Err(GraphError::at(
                    source,
                    stage_start,
                    stage_end,
                    GraphErrorKind::InvalidArity,
                    "panorama requires at least one image input",
                ));
            }
            if matches!(&node.operation, FilterOperation::Multifocus(_))
                && explicit_inputs.len() < 2
            {
                return Err(GraphError::at(
                    source,
                    stage_start,
                    stage_end,
                    GraphErrorKind::InvalidArity,
                    "multifocus requires at least two image inputs",
                ));
            }
            if matches!(&node.operation, FilterOperation::ObjectMarker(_))
                && explicit_inputs.len() != 1
            {
                return Err(GraphError::at(
                    source,
                    stage_start,
                    stage_end,
                    GraphErrorKind::InvalidArity,
                    "object-marker requires exactly one image input",
                ));
            }
            if let FilterOperation::Shuffle(config) = &node.operation
                && config.uses_secondary()
                && explicit_inputs.len() < 2
            {
                return Err(GraphError::at(
                    source,
                    stage_start,
                    stage_end,
                    GraphErrorKind::InvalidArity,
                    "shuffle selects a secondary channel but has no secondary input label",
                ));
            }
            if !node.output.is_empty() {
                reserved_labels.insert(node.output.clone());
            }
            chain_nodes.push((node, explicit_inputs.is_empty()));
        }
        chains_of_nodes.push(chain_nodes);
    }
    if chains_of_nodes.iter().all(Vec::is_empty) {
        return Err(GraphError::at(
            source,
            0,
            source.len(),
            GraphErrorKind::Syntax,
            "graph has no filters",
        ));
    }

    let mut nodes = Vec::new();
    let mut generated_index = 1;
    for mut chain in chains_of_nodes {
        let mut previous_output: Option<String> = None;
        let chain_length = chain.len();
        for (index, (node, implicit_input)) in chain.iter_mut().enumerate() {
            if *implicit_input {
                let Some(previous) = previous_output.clone() else {
                    return Err(GraphError::at(
                        source,
                        node.source_span.start_byte,
                        node.source_span.end_byte,
                        GraphErrorKind::Syntax,
                        "the first filter in a chain must name an input label",
                    ));
                };
                node.input = previous.clone();
                node.inputs = vec![previous];
            }

            if node.output.is_empty() {
                if syntax != Syntax::Ffmpeg || index + 1 == chain_length {
                    return Err(GraphError::at(
                        source,
                        node.source_span.end_byte,
                        node.source_span.end_byte,
                        GraphErrorKind::Syntax,
                        "expected an output label in brackets",
                    ));
                }
                let output = next_generated_label(&mut reserved_labels, &mut generated_index);
                node.output = output;
                let end = node.source_span.end_byte;
                node.output_span = span_for(source, end, end);
            }

            previous_output = Some(node.output.clone());
            nodes.push(node.clone());
        }
    }
    Ok(nodes)
}

fn next_generated_label(reserved: &mut HashSet<String>, index: &mut usize) -> String {
    loop {
        let node_id = format!("node-{index:04}");
        *index += 1;
        let label = format!("{node_id}.image");
        let namespace_prefix = format!("{node_id}.");
        if reserved
            .iter()
            .any(|existing| existing == &node_id || existing.starts_with(&namespace_prefix))
        {
            continue;
        }
        reserved.insert(label.clone());
        return label;
    }
}

fn parse_node(
    source: &str,
    start: usize,
    end: usize,
    syntax: Syntax,
    default_mask_fit: BlendMaskFit,
) -> Result<(FilterNode, Vec<String>), GraphError> {
    let bytes = source.as_bytes();
    let mut cursor = start;
    skip_space(bytes, &mut cursor, end);
    let node_start = cursor;
    let mut inputs = Vec::new();
    while cursor < end && bytes[cursor] == b'[' {
        inputs.push(parse_label(source, &mut cursor, end)?);
        skip_space(bytes, &mut cursor, end);
    }

    let name_start = cursor;
    while cursor < end && is_name_byte(bytes[cursor]) {
        cursor += 1;
    }
    if cursor == name_start {
        return Err(GraphError::at(
            source,
            cursor,
            cursor.saturating_add(1),
            GraphErrorKind::Syntax,
            "expected filter name",
        ));
    }
    let name = &source[name_start..cursor];
    let output_start = bytes[cursor..end]
        .iter()
        .position(|byte| *byte == b'[')
        .map(|offset| cursor + offset);
    if output_start.is_none() {
        if syntax == Syntax::Ffmpeg
            && cursor < end
            && bytes[cursor] == b'='
            && source[cursor + 1..end].contains(':')
            && source[cursor + 1..end]
                .split(':')
                .any(|option| !option.contains('='))
        {
            return Err(GraphError::dialect_mismatch(
                source,
                cursor + 1,
                end,
                "compact key:value delimiters require --filter-syntax compact",
            ));
        }
        if syntax == Syntax::Compact {
            return Err(GraphError::at(
                source,
                end,
                end,
                GraphErrorKind::Syntax,
                "expected an output label in brackets",
            ));
        }
    }
    let options_end = output_start.unwrap_or(end);
    let options_start = if cursor < options_end && bytes[cursor] == b'=' {
        cursor + 1
    } else {
        cursor
    };
    let has_options = options_start != cursor;
    let options = if has_options {
        &source[options_start..options_end]
    } else {
        &source[cursor..options_end]
    };
    let (operation, scene_dependency) = if name == "blend" {
        (
            parse_blend(
                source,
                options,
                options_start,
                has_options,
                syntax,
                (inputs.len() == 3).then_some(default_mask_fit),
            )?,
            None,
        )
    } else if name == "lens-flare" {
        parse_lens_flare(source, options, options_start, has_options, syntax)?
    } else {
        (
            parse_operation(
                source,
                name,
                name_start,
                options,
                options_start,
                has_options,
                syntax,
            )?,
            None,
        )
    };
    cursor = output_start.unwrap_or(end);
    let mut outputs = Vec::new();
    while cursor < end && bytes[cursor] == b'[' {
        let label_start = cursor;
        let label = parse_label(source, &mut cursor, end)?;
        outputs.push((label, span_for(source, label_start, cursor)));
        skip_space(bytes, &mut cursor, end);
    }
    if cursor < end {
        return Err(GraphError::at(
            source,
            cursor,
            end,
            GraphErrorKind::Syntax,
            "unexpected text after output label",
        ));
    }
    if outputs.len() > 1 {
        return Err(GraphError::at(
            source,
            output_start.unwrap_or(end),
            end,
            GraphErrorKind::InvalidArity,
            "blur and sobel each require exactly one output label",
        ));
    }
    let output_span = outputs
        .first()
        .map(|(_, span)| span.clone())
        .unwrap_or_else(|| span_for(source, end, end));
    let output = outputs
        .first()
        .map(|(label, _)| label.clone())
        .unwrap_or_default();
    let input = inputs.first().cloned().unwrap_or_default();
    Ok((
        FilterNode {
            inputs: inputs.clone(),
            input,
            operation,
            output,
            source_span: span_for(source, node_start, end),
            output_span,
            scene_dependency,
        },
        inputs,
    ))
}

fn parse_operation(
    source: &str,
    name: &str,
    name_start: usize,
    options: &str,
    options_start: usize,
    has_options: bool,
    syntax: Syntax,
) -> Result<FilterOperation, GraphError> {
    match name {
        "sobel" => {
            if has_options {
                return Err(GraphError::at(
                    source,
                    options_start,
                    options_start + options.len(),
                    GraphErrorKind::InvalidParameter,
                    "sobel does not accept parameters",
                ));
            }
            Ok(FilterOperation::Sobel)
        }
        "shuffle" => {
            let config = parse_shuffle(source, options, options_start, has_options, syntax)?;
            Ok(FilterOperation::Shuffle(config))
        }
        "panorama" => parse_panorama(source, options, options_start, has_options, syntax),
        "multifocus" => parse_multifocus(source, options, options_start, has_options, syntax),
        "object-marker" => parse_object_marker(source, options, options_start, has_options, syntax),
        "glow" => parse_glow(source, options, options_start, syntax),
        "bloom" => parse_bloom(source, options, options_start, syntax),
        "gamma" | "saturation" | "levels" | "white-balance" | "vibrance" | "sharpen" => {
            parse_color_adjustment(source, name, name_start, options, options_start, syntax)
        }
        "warp" => {
            let parsed = parse_options(source, options, options_start, syntax)?;
            let [dx, dy] = numeric_option_values(source, name, parsed, ["dx", "dy"], [0, 0])?;
            Ok(FilterOperation::Warp(TranslationWarp::new(dx, dy)))
        }
        "exposure" => {
            let options = parse_options(source, options, options_start, syntax)?;
            let mut stops = None;
            let mut stops_span = None;
            for option in options {
                if option.key != "stops" {
                    return Err(GraphError::at(
                        source,
                        option.key_span.start_byte,
                        option.key_span.end_byte,
                        GraphErrorKind::UnknownParameter,
                        format!("unknown exposure parameter {:?}", option.key),
                    ));
                }
                if stops.is_some() {
                    return Err(GraphError::at(
                        source,
                        option.key_span.start_byte,
                        option.key_span.end_byte,
                        GraphErrorKind::InvalidParameter,
                        "exposure parameter stops is specified more than once",
                    ));
                }
                let parsed = option.value.parse::<f32>().map_err(|_| {
                    GraphError::at(
                        source,
                        option.value_span.start_byte,
                        option.value_span.end_byte,
                        GraphErrorKind::InvalidParameter,
                        "exposure stops must be a finite number from -32 through 32",
                    )
                })?;
                stops = Some(parsed);
                stops_span = Some(option.value_span);
            }
            let stops = stops.unwrap_or(0.0);
            Exposure::new(stops)
                .map(FilterOperation::Exposure)
                .map_err(|error| {
                    let (start, end) = stops_span
                        .map(|span| (span.start_byte, span.end_byte))
                        .unwrap_or((name_start, name_start + name.len()));
                    GraphError::at(
                        source,
                        start,
                        end,
                        GraphErrorKind::InvalidParameter,
                        format!("invalid exposure settings: {error}"),
                    )
                })
        }
        "blur" => {
            let options = parse_options(source, options, options_start, syntax)?;
            let mut radius = None;
            let mut sigma = None;
            let mut radius_span = None;
            let mut sigma_span = None;
            for option in options {
                match option.key.as_str() {
                    "radius" => {
                        if radius.is_some() {
                            return Err(GraphError::at(
                                source,
                                option.key_span.start_byte,
                                option.key_span.end_byte,
                                GraphErrorKind::InvalidParameter,
                                "blur parameter radius is specified more than once",
                            ));
                        }
                        let parsed = option.value.parse::<u32>().map_err(|_| {
                            GraphError::at(
                                source,
                                option.value_span.start_byte,
                                option.value_span.end_byte,
                                GraphErrorKind::InvalidParameter,
                                "radius must be a positive integer from 1 through 31",
                            )
                        })?;
                        radius = Some(parsed);
                        radius_span = Some(option.value_span);
                    }
                    "sigma" => {
                        if sigma.is_some() {
                            return Err(GraphError::at(
                                source,
                                option.key_span.start_byte,
                                option.key_span.end_byte,
                                GraphErrorKind::InvalidParameter,
                                "blur parameter sigma is specified more than once",
                            ));
                        }
                        let parsed = option.value.parse::<f32>().map_err(|_| {
                            GraphError::at(
                                source,
                                option.value_span.start_byte,
                                option.value_span.end_byte,
                                GraphErrorKind::InvalidParameter,
                                "sigma must be a positive finite number",
                            )
                        })?;
                        sigma = Some(parsed);
                        sigma_span = Some(option.value_span);
                    }
                    _ => {
                        return Err(GraphError::at(
                            source,
                            option.key_span.start_byte,
                            option.key_span.end_byte,
                            GraphErrorKind::UnknownParameter,
                            format!("unknown blur parameter {:?}", option.key),
                        ));
                    }
                }
            }
            let radius = radius.ok_or_else(|| {
                GraphError::at(
                    source,
                    name_start,
                    name_start + name.len(),
                    GraphErrorKind::InvalidParameter,
                    "blur requires radius",
                )
            })?;
            let sigma = sigma.ok_or_else(|| {
                GraphError::at(
                    source,
                    name_start,
                    name_start + name.len(),
                    GraphErrorKind::InvalidParameter,
                    "blur requires sigma",
                )
            })?;
            let blur = GaussianBlur::new(radius, sigma).map_err(|error| {
                let value_span = if error.to_string().contains("sigma") {
                    sigma_span.as_ref()
                } else {
                    radius_span.as_ref()
                };
                let (start, end) = value_span
                    .map(|span| (span.start_byte, span.end_byte))
                    .unwrap_or((name_start, name_start + name.len()));
                GraphError::at(
                    source,
                    start,
                    end,
                    GraphErrorKind::InvalidParameter,
                    format!("invalid blur settings: {error}"),
                )
            })?;
            Ok(FilterOperation::GaussianBlur(blur))
        }
        _ if let Some(filter) = crate::filter_catalogue::unavailable_filter(name) => {
            Err(GraphError::at(
                source,
                name_start,
                name_start + name.len(),
                GraphErrorKind::UnavailableFilter,
                filter.diagnostic(),
            ))
        }
        _ => Err(GraphError::at(
            source,
            name_start,
            name_start + name.len(),
            GraphErrorKind::UnknownFilter,
            format!("unknown filter {name:?}"),
        )),
    }
}

fn parse_color_adjustment(
    source: &str,
    name: &str,
    name_start: usize,
    options: &str,
    options_start: usize,
    syntax: Syntax,
) -> Result<FilterOperation, GraphError> {
    let parsed = parse_options(source, options, options_start, syntax)?;
    let result = match name {
        "gamma" => {
            let [gamma] = numeric_option_values(source, name, parsed, ["gamma"], [1.0])?;
            Gamma::new(gamma).map(FilterOperation::Gamma)
        }
        "saturation" => {
            let [amount] = numeric_option_values(source, name, parsed, ["amount"], [1.0])?;
            Saturation::new(amount).map(FilterOperation::Saturation)
        }
        "levels" => {
            let [black, white, gamma] = numeric_option_values(
                source,
                name,
                parsed,
                ["black", "white", "gamma"],
                [0.0, 1.0, 1.0],
            )?;
            Levels::new(black, white, gamma, 0.0, 1.0).map(FilterOperation::Levels)
        }
        "white-balance" => {
            let [temperature, tint] = numeric_option_values(
                source,
                name,
                parsed,
                ["temperature", "tint"],
                [6500.0, 0.0],
            )?;
            WhiteBalance::new(temperature, tint).map(FilterOperation::WhiteBalance)
        }
        "vibrance" => {
            let [amount] = numeric_option_values(source, name, parsed, ["amount"], [0.0])?;
            Vibrance::new(amount).map(FilterOperation::Vibrance)
        }
        "sharpen" => {
            let [amount] = numeric_option_values(source, name, parsed, ["amount"], [0.0])?;
            Sharpen::new(amount).map(FilterOperation::Sharpen)
        }
        _ => unreachable!("only supported color adjustments reach this parser"),
    };
    result.map_err(|error| {
        GraphError::at(
            source,
            name_start,
            options_start + options.len(),
            GraphErrorKind::InvalidParameter,
            format!("invalid {name} settings: {error}"),
        )
    })
}

fn numeric_option_values<T: Copy + FromStr, const N: usize>(
    source: &str,
    filter: &str,
    options: Vec<FilterOption>,
    names: [&str; N],
    mut values: [T; N],
) -> Result<[T; N], GraphError>
where
    T::Err: Display,
{
    let mut seen = [false; N];
    for option in options {
        let index = names
            .iter()
            .position(|name| *name == option.key)
            .ok_or_else(|| {
                GraphError::at(
                    source,
                    option.key_span.start_byte,
                    option.key_span.end_byte,
                    GraphErrorKind::UnknownParameter,
                    format!("unknown {filter} parameter {:?}", option.key),
                )
            })?;
        if seen[index] {
            return Err(GraphError::at(
                source,
                option.key_span.start_byte,
                option.key_span.end_byte,
                GraphErrorKind::InvalidParameter,
                format!("duplicate {filter} parameter {:?}", option.key),
            ));
        }
        seen[index] = true;
        values[index] = option.value.parse::<T>().map_err(|error| {
            GraphError::at(
                source,
                option.value_span.start_byte,
                option.value_span.end_byte,
                GraphErrorKind::InvalidParameter,
                format!("invalid {filter} parameter {:?}: {error}", option.key),
            )
        })?;
    }
    Ok(values)
}

fn parse_glow(
    source: &str,
    options: &str,
    options_start: usize,
    syntax: Syntax,
) -> Result<FilterOperation, GraphError> {
    let mut settings = GlowSettings::default();
    let mut seen = HashSet::new();
    for option in parse_options(source, options, options_start, syntax)? {
        if !seen.insert(option.key.clone()) {
            return Err(GraphError::at(
                source,
                option.key_span.start_byte,
                option.key_span.end_byte,
                GraphErrorKind::InvalidParameter,
                format!("duplicate Glow parameter {:?}", option.key),
            ));
        }
        let invalid = |expected: &str| {
            GraphError::at(
                source,
                option.value_span.start_byte,
                option.value_span.end_byte,
                GraphErrorKind::InvalidParameter,
                format!("Glow {} requires {expected}", option.key),
            )
        };
        match option.key.as_str() {
            "radius" => {
                settings.radius = option
                    .value
                    .parse()
                    .map_err(|_| invalid("an integer radius"))?
            }
            "intensity" => {
                settings.intensity = option
                    .value
                    .parse()
                    .map_err(|_| invalid("a numeric intensity"))?
            }
            "gate" => {
                settings.gate = Some(
                    option
                        .value
                        .parse()
                        .map_err(|_| invalid("a numeric luminance gate"))?,
                )
            }
            "mode" => {
                settings.mode = match option.value.as_str() {
                    "add" => GlowMode::Add,
                    "screen" => GlowMode::Screen,
                    _ => return Err(invalid("add or screen")),
                }
            }
            _ => {
                return Err(GraphError::at(
                    source,
                    option.key_span.start_byte,
                    option.key_span.end_byte,
                    GraphErrorKind::UnknownParameter,
                    format!("unknown Glow parameter {:?}", option.key),
                ));
            }
        }
    }
    settings.config().map_err(|error| {
        GraphError::at(
            source,
            options_start,
            options_start + options.len(),
            GraphErrorKind::InvalidParameter,
            error.to_string(),
        )
    })?;
    Ok(FilterOperation::Glow(settings))
}

fn parse_bloom(
    source: &str,
    options: &str,
    options_start: usize,
    syntax: Syntax,
) -> Result<FilterOperation, GraphError> {
    let mut settings = BloomSettings::default();
    let mut seen = HashSet::new();
    for option in parse_options(source, options, options_start, syntax)? {
        if !seen.insert(option.key.clone()) {
            return Err(GraphError::at(
                source,
                option.key_span.start_byte,
                option.key_span.end_byte,
                GraphErrorKind::InvalidParameter,
                format!("duplicate Bloom parameter {:?}", option.key),
            ));
        }
        let invalid = || {
            GraphError::at(
                source,
                option.value_span.start_byte,
                option.value_span.end_byte,
                GraphErrorKind::InvalidParameter,
                format!("Bloom {} requires a numeric value", option.key),
            )
        };
        match option.key.as_str() {
            "radius" => settings.radius = option.value.parse().map_err(|_| invalid())?,
            "intensity" => settings.intensity = option.value.parse().map_err(|_| invalid())?,
            "threshold" => settings.threshold = option.value.parse().map_err(|_| invalid())?,
            "knee" => settings.knee = option.value.parse().map_err(|_| invalid())?,
            _ => {
                return Err(GraphError::at(
                    source,
                    option.key_span.start_byte,
                    option.key_span.end_byte,
                    GraphErrorKind::UnknownParameter,
                    format!("unknown Bloom parameter {:?}", option.key),
                ));
            }
        }
    }
    settings.config().map_err(|error| {
        GraphError::at(
            source,
            options_start,
            options_start + options.len(),
            GraphErrorKind::InvalidParameter,
            error.to_string(),
        )
    })?;
    Ok(FilterOperation::Bloom(settings))
}

fn parse_shuffle(
    source: &str,
    options: &str,
    options_start: usize,
    has_options: bool,
    syntax: Syntax,
) -> Result<ChannelShuffle, GraphError> {
    if !has_options {
        return Ok(ChannelShuffle::identity());
    }
    let parsed = parse_options(source, options, options_start, syntax)?;
    let mut config = ChannelShuffle::identity();
    let mut seen = [false; 4];
    for option in parsed {
        let channel = match option.key.as_str() {
            "red" => RgbaChannel::Red,
            "green" => RgbaChannel::Green,
            "blue" => RgbaChannel::Blue,
            "alpha" => RgbaChannel::Alpha,
            _ => {
                return Err(GraphError::at(
                    source,
                    option.key_span.start_byte,
                    option.key_span.end_byte,
                    GraphErrorKind::UnknownParameter,
                    format!("unknown shuffle output channel {:?}", option.key),
                ));
            }
        };
        let channel_index = match channel {
            RgbaChannel::Red => 0,
            RgbaChannel::Green => 1,
            RgbaChannel::Blue => 2,
            RgbaChannel::Alpha => 3,
        };
        if seen[channel_index] {
            return Err(GraphError::at(
                source,
                option.key_span.start_byte,
                option.key_span.end_byte,
                GraphErrorKind::InvalidParameter,
                format!(
                    "shuffle output channel {:?} is specified more than once",
                    option.key
                ),
            ));
        }
        seen[channel_index] = true;
        let value = option
            .value
            .strip_prefix("primary.")
            .map(|channel| (false, channel))
            .or_else(|| {
                option
                    .value
                    .strip_prefix("secondary.")
                    .map(|channel| (true, channel))
            });
        let source_channel = match option.value.as_str() {
            "black" => ShuffleSource::Black,
            "white" => ShuffleSource::White,
            _ => {
                let Some((secondary, channel)) = value else {
                    return Err(GraphError::at(
                        source,
                        option.value_span.start_byte,
                        option.value_span.end_byte,
                        GraphErrorKind::InvalidParameter,
                        "shuffle source must be primary.CHANNEL, secondary.CHANNEL, black, or white",
                    ));
                };
                let channel = parse_rgba_channel(channel).ok_or_else(|| {
                    GraphError::at(
                        source,
                        option.value_span.start_byte,
                        option.value_span.end_byte,
                        GraphErrorKind::InvalidParameter,
                        "shuffle source channel must be red, green, blue, or alpha",
                    )
                })?;
                if secondary {
                    ShuffleSource::Secondary(channel)
                } else {
                    ShuffleSource::Primary(channel)
                }
            }
        };
        config = match channel {
            RgbaChannel::Red => config.with_red(source_channel),
            RgbaChannel::Green => config.with_green(source_channel),
            RgbaChannel::Blue => config.with_blue(source_channel),
            RgbaChannel::Alpha => config.with_alpha(source_channel),
        };
    }
    Ok(config)
}

fn parse_panorama(
    source: &str,
    options_source: &str,
    options_start: usize,
    has_options: bool,
    syntax: Syntax,
) -> Result<FilterOperation, GraphError> {
    let options = parse_options(source, options_source, options_start, syntax)?;
    let mut width = None;
    let mut height = None;
    let mut origin_x = None;
    let mut origin_y = None;
    let mut feather_width = None;
    for option in options {
        let duplicate = match option.key.as_str() {
            "width" => width.is_some(),
            "height" => height.is_some(),
            "origin-x" => origin_x.is_some(),
            "origin-y" => origin_y.is_some(),
            "feather" => feather_width.is_some(),
            _ => {
                return Err(GraphError::at(
                    source,
                    option.key_span.start_byte,
                    option.key_span.end_byte,
                    GraphErrorKind::UnknownParameter,
                    format!("unknown panorama parameter {:?}", option.key),
                ));
            }
        };
        if duplicate {
            return Err(GraphError::at(
                source,
                option.key_span.start_byte,
                option.key_span.end_byte,
                GraphErrorKind::InvalidParameter,
                format!(
                    "panorama parameter {} is specified more than once",
                    option.key
                ),
            ));
        }
        match option.key.as_str() {
            "width" | "height" | "feather" => {
                let parsed = option.value.parse::<u32>().map_err(|_| {
                    GraphError::at(
                        source,
                        option.value_span.start_byte,
                        option.value_span.end_byte,
                        GraphErrorKind::InvalidParameter,
                        format!("panorama {} must be an unsigned 32-bit integer", option.key),
                    )
                })?;
                match option.key.as_str() {
                    "width" => width = Some(parsed),
                    "height" => height = Some(parsed),
                    _ => feather_width = Some(parsed),
                }
            }
            "origin-x" | "origin-y" => {
                let parsed = option.value.parse::<i32>().map_err(|_| {
                    GraphError::at(
                        source,
                        option.value_span.start_byte,
                        option.value_span.end_byte,
                        GraphErrorKind::InvalidParameter,
                        format!("panorama {} must be a signed 32-bit integer", option.key),
                    )
                })?;
                if option.key == "origin-x" {
                    origin_x = Some(parsed);
                } else {
                    origin_y = Some(parsed);
                }
            }
            _ => unreachable!("unknown parameters were rejected above"),
        }
    }
    if !has_options {
        return Err(GraphError::at(
            source,
            options_start,
            options_start,
            GraphErrorKind::InvalidParameter,
            "panorama requires an explicit output canvas (width and height)",
        ));
    }
    let width = width.ok_or_else(|| {
        GraphError::at(
            source,
            options_start,
            options_start + options_source.len(),
            GraphErrorKind::InvalidParameter,
            "panorama requires width",
        )
    })?;
    let height = height.ok_or_else(|| {
        GraphError::at(
            source,
            options_start,
            options_start + options_source.len(),
            GraphErrorKind::InvalidParameter,
            "panorama requires height",
        )
    })?;
    let settings = PanoramaSettings::new(
        width,
        height,
        origin_x.unwrap_or(0),
        origin_y.unwrap_or(0),
        feather_width.unwrap_or(48),
    )
    .map_err(|error| {
        GraphError::at(
            source,
            options_start,
            options_start + options_source.len(),
            GraphErrorKind::InvalidParameter,
            format!("invalid panorama canvas: {error}"),
        )
    })?;
    Ok(FilterOperation::Panorama(settings))
}

fn parse_lens_flare(
    source: &str,
    options_source: &str,
    options_start: usize,
    has_options: bool,
    syntax: Syntax,
) -> Result<(FilterOperation, Option<SceneDependency>), GraphError> {
    let options = parse_options(source, options_source, options_start, syntax)?;
    if !has_options {
        return Err(GraphError::at(
            source,
            options_start,
            options_start,
            GraphErrorKind::InvalidParameter,
            "lens-flare requires scene=PATH or scene-json=HEX",
        ));
    }

    let mut scene_option = None;
    for option in options {
        if !matches!(option.key.as_str(), "scene" | "scene-json") {
            return Err(GraphError::at(
                source,
                option.key_span.start_byte,
                option.key_span.end_byte,
                GraphErrorKind::UnknownParameter,
                format!("unknown lens-flare parameter {:?}", option.key),
            ));
        }
        if scene_option.is_some() {
            return Err(GraphError::at(
                source,
                option.key_span.start_byte,
                option.key_span.end_byte,
                GraphErrorKind::InvalidParameter,
                "lens-flare accepts exactly one scene or scene-json parameter",
            ));
        }
        scene_option = Some(option);
    }

    let scene_option = scene_option.ok_or_else(|| {
        GraphError::at(
            source,
            options_start,
            options_start + options_source.len(),
            GraphErrorKind::InvalidParameter,
            "lens-flare requires scene=PATH or scene-json=HEX",
        )
    })?;
    let (scene, dependency) = match scene_option.key.as_str() {
        "scene" => {
            let path = &scene_option.value;
            let mut file = File::open(path).map_err(|error| {
                GraphError::at(
                    source,
                    scene_option.value_span.start_byte,
                    scene_option.value_span.end_byte,
                    GraphErrorKind::InvalidParameter,
                    format!("could not open Lens Flare scene {path:?}: {error}"),
                )
            })?;
            let mut contents = Vec::new();
            file.by_ref()
                .take(MAX_LENS_FLARE_SCENE_BYTES + 1)
                .read_to_end(&mut contents)
                .map_err(|error| {
                    GraphError::at(
                        source,
                        scene_option.value_span.start_byte,
                        scene_option.value_span.end_byte,
                        GraphErrorKind::InvalidParameter,
                        format!("could not read Lens Flare scene {path:?}: {error}"),
                    )
                })?;
            if contents.len() as u64 > MAX_LENS_FLARE_SCENE_BYTES {
                return Err(GraphError::at(
                    source,
                    scene_option.value_span.start_byte,
                    scene_option.value_span.end_byte,
                    GraphErrorKind::InvalidParameter,
                    format!(
                        "Lens Flare scene exceeds the {} byte limit",
                        MAX_LENS_FLARE_SCENE_BYTES
                    ),
                ));
            }
            let dependency = SceneDependency::from_file(path, &file).map_err(|error| {
                GraphError::at(
                    source,
                    scene_option.value_span.start_byte,
                    scene_option.value_span.end_byte,
                    GraphErrorKind::InvalidParameter,
                    format!("could not identify Lens Flare scene {path:?}: {error}"),
                )
            })?;
            (
                LensFlareSettings::from_scene_json(&contents),
                Some(dependency),
            )
        }
        "scene-json" => (LensFlareSettings::from_scene_hex(&scene_option.value), None),
        _ => unreachable!("Lens Flare option names were validated above"),
    };
    let scene = scene.map_err(|error| {
        GraphError::at(
            source,
            scene_option.value_span.start_byte,
            scene_option.value_span.end_byte,
            GraphErrorKind::InvalidParameter,
            format!("invalid lens-flare scene: {error}"),
        )
    })?;

    Ok((FilterOperation::LensFlare(scene), dependency))
}

fn parse_multifocus(
    source: &str,
    options_source: &str,
    options_start: usize,
    has_options: bool,
    syntax: Syntax,
) -> Result<FilterOperation, GraphError> {
    let mut settings = MultifocusSettings::default();
    let mut seen = HashSet::new();
    for option in parse_options(source, options_source, options_start, syntax)? {
        if !seen.insert(option.key.clone()) {
            return Err(GraphError::at(
                source,
                option.key_span.start_byte,
                option.key_span.end_byte,
                GraphErrorKind::InvalidParameter,
                format!(
                    "multifocus parameter {} is specified more than once",
                    option.key
                ),
            ));
        }
        match option.key.as_str() {
            "iterations" => {
                settings.iterations = option.value.parse::<usize>().map_err(|_| {
                    GraphError::at(
                        source,
                        option.value_span.start_byte,
                        option.value_span.end_byte,
                        GraphErrorKind::InvalidParameter,
                        "multifocus iterations must be a positive integer",
                    )
                })?
            }
            "auto-crop" => {
                settings.automatic_crop = parse_multifocus_bool(source, &option, "auto-crop")?
            }
            "crop-inset" => {
                settings.crop_inset = option.value.parse::<f32>().map_err(|_| {
                    GraphError::at(
                        source,
                        option.value_span.start_byte,
                        option.value_span.end_byte,
                        GraphErrorKind::InvalidParameter,
                        "crop-inset must be finite and in [0, 0.5)",
                    )
                })?
            }
            "levels" => {
                settings.levels = option.value.parse::<u32>().map_err(|_| {
                    GraphError::at(
                        source,
                        option.value_span.start_byte,
                        option.value_span.end_byte,
                        GraphErrorKind::InvalidParameter,
                        "multifocus levels must be a positive integer",
                    )
                })?
            }
            "sharpness" => {
                settings.sharpness = option.value.parse::<f32>().map_err(|_| {
                    GraphError::at(
                        source,
                        option.value_span.start_byte,
                        option.value_span.end_byte,
                        GraphErrorKind::InvalidParameter,
                        "sharpness must be finite and in [0, 4]",
                    )
                })?
            }
            "enhance-contrast" => {
                settings.enhance_contrast =
                    parse_multifocus_bool(source, &option, "enhance-contrast")?
            }
            _ => {
                return Err(GraphError::at(
                    source,
                    option.key_span.start_byte,
                    option.key_span.end_byte,
                    GraphErrorKind::UnknownParameter,
                    format!("unknown multifocus parameter {:?}", option.key),
                ));
            }
        }
    }
    let _ = has_options;
    if settings.iterations == 0
        || settings.levels == 0
        || !settings.crop_inset.is_finite()
        || !(0.0..0.5).contains(&settings.crop_inset)
        || !settings.sharpness.is_finite()
        || !(0.0..=4.0).contains(&settings.sharpness)
    {
        return Err(GraphError::at(
            source,
            options_start,
            options_start + options_source.len(),
            GraphErrorKind::InvalidParameter,
            "invalid multifocus settings: iterations and levels must be positive; crop-inset must be in [0, 0.5); sharpness must be in [0, 4]",
        ));
    }
    Ok(FilterOperation::Multifocus(settings))
}

fn parse_multifocus_bool(
    source: &str,
    option: &FilterOption,
    name: &str,
) -> Result<bool, GraphError> {
    match option.value.as_str() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(GraphError::at(
            source,
            option.value_span.start_byte,
            option.value_span.end_byte,
            GraphErrorKind::InvalidParameter,
            format!("multifocus {name} must be true or false"),
        )),
    }
}

fn parse_object_marker(
    source: &str,
    options_source: &str,
    options_start: usize,
    has_options: bool,
    syntax: Syntax,
) -> Result<FilterOperation, GraphError> {
    let mut settings = ObjectMarkerSettings::default();
    let mut seen = HashSet::new();
    for option in parse_options(source, options_source, options_start, syntax)? {
        if !seen.insert(option.key.clone()) {
            return Err(GraphError::at(
                source,
                option.key_span.start_byte,
                option.key_span.end_byte,
                GraphErrorKind::InvalidParameter,
                format!(
                    "object-marker parameter {} is specified more than once",
                    option.key
                ),
            ));
        }
        match option.key.as_str() {
            "threshold" => {
                settings.threshold = option.value.parse::<u8>().map_err(|_| {
                    GraphError::at(
                        source,
                        option.value_span.start_byte,
                        option.value_span.end_byte,
                        GraphErrorKind::InvalidParameter,
                        "object-marker threshold must be an integer from 0 through 255",
                    )
                })?;
            }
            "contours" => {
                settings.contours = match option.value.as_str() {
                    "true" => true,
                    "false" => false,
                    _ => {
                        return Err(GraphError::at(
                            source,
                            option.value_span.start_byte,
                            option.value_span.end_byte,
                            GraphErrorKind::InvalidParameter,
                            "object-marker contours must be true or false",
                        ));
                    }
                };
            }
            _ => {
                return Err(GraphError::at(
                    source,
                    option.key_span.start_byte,
                    option.key_span.end_byte,
                    GraphErrorKind::UnknownParameter,
                    format!("unknown object-marker parameter {:?}", option.key),
                ));
            }
        }
    }
    let _ = has_options;
    Ok(FilterOperation::ObjectMarker(settings))
}

fn parse_blend(
    source: &str,
    options: &str,
    options_start: usize,
    has_options: bool,
    syntax: Syntax,
    matte_default_fit: Option<BlendMaskFit>,
) -> Result<FilterOperation, GraphError> {
    use motionforge::algorithms::Blend;

    let mut mode = None;
    let mut opacity = 1.0_f32;
    let mut has_opacity = false;
    let mut mask_fit = None;
    let mut mask_channel = None;
    let mut mask_label_channel = false;
    let mut mask_label = None;
    let mut mask_x = 0_i32;
    let mut has_mask_x = false;
    let mut mask_y = 0_i32;
    let mut has_mask_y = false;
    if has_options {
        for option in parse_options(source, options, options_start, syntax)? {
            match option.key.as_str() {
                "mode" => {
                    if mode.is_some() {
                        return Err(GraphError::at(
                            source,
                            option.key_span.start_byte,
                            option.key_span.end_byte,
                            GraphErrorKind::InvalidParameter,
                            "blend parameter mode is specified more than once",
                        ));
                    }
                    mode = Some(parse_blend_mode(&option.value).ok_or_else(|| {
                        GraphError::at(
                            source,
                            option.value_span.start_byte,
                            option.value_span.end_byte,
                            GraphErrorKind::InvalidParameter,
                            format!("unsupported blend mode {:?}", option.value),
                        )
                    })?);
                }
                "opacity" => {
                    if has_opacity {
                        return Err(GraphError::at(
                            source,
                            option.key_span.start_byte,
                            option.key_span.end_byte,
                            GraphErrorKind::InvalidParameter,
                            "blend parameter opacity is specified more than once",
                        ));
                    }
                    opacity = option.value.parse::<f32>().map_err(|_| {
                        GraphError::at(
                            source,
                            option.value_span.start_byte,
                            option.value_span.end_byte,
                            GraphErrorKind::InvalidParameter,
                            "blend opacity must be a finite number from 0 through 1",
                        )
                    })?;
                    has_opacity = true;
                }
                "mask-fit" => {
                    if mask_fit.is_some() {
                        return Err(GraphError::at(
                            source,
                            option.key_span.start_byte,
                            option.key_span.end_byte,
                            GraphErrorKind::InvalidParameter,
                            "blend parameter mask-fit is specified more than once",
                        ));
                    }
                    mask_fit = Some(match option.value.as_str() {
                        "native" => BlendMaskFit::Native,
                        "contain" => BlendMaskFit::Contain,
                        "cover" => BlendMaskFit::Cover,
                        "stretch" => BlendMaskFit::Stretch,
                        _ => {
                            return Err(GraphError::at(
                                source,
                                option.value_span.start_byte,
                                option.value_span.end_byte,
                                GraphErrorKind::InvalidParameter,
                                format!("unsupported mask-fit value {:?}", option.value),
                            ));
                        }
                    });
                }
                "mask-channel" => {
                    if mask_channel.is_some() {
                        return Err(GraphError::at(
                            source,
                            option.key_span.start_byte,
                            option.key_span.end_byte,
                            GraphErrorKind::InvalidParameter,
                            "blend parameter mask-channel is specified more than once",
                        ));
                    }
                    mask_channel = Some(match option.value.as_str() {
                        "alpha" => BlendMaskChannel::Alpha,
                        "gray" => BlendMaskChannel::Gray,
                        "labels" => {
                            mask_label_channel = true;
                            BlendMaskChannel::Alpha
                        }
                        _ => {
                            return Err(GraphError::at(
                                source,
                                option.value_span.start_byte,
                                option.value_span.end_byte,
                                GraphErrorKind::InvalidParameter,
                                format!("unsupported mask-channel value {:?}", option.value),
                            ));
                        }
                    });
                }
                "mask-label" => {
                    if mask_label.is_some() {
                        return Err(GraphError::at(
                            source,
                            option.key_span.start_byte,
                            option.key_span.end_byte,
                            GraphErrorKind::InvalidParameter,
                            "blend parameter mask-label is specified more than once",
                        ));
                    }
                    mask_label = Some(option.value.parse::<u32>().map_err(|_| {
                        GraphError::at(
                            source,
                            option.value_span.start_byte,
                            option.value_span.end_byte,
                            GraphErrorKind::InvalidParameter,
                            "blend mask-label must be an unsigned 32-bit integer",
                        )
                    })?);
                }
                "mask-x" | "mask-y" => {
                    let parsed = option.value.parse::<i32>().map_err(|_| {
                        GraphError::at(
                            source,
                            option.value_span.start_byte,
                            option.value_span.end_byte,
                            GraphErrorKind::InvalidParameter,
                            format!("blend {} must be a signed 32-bit integer", option.key),
                        )
                    })?;
                    if option.key == "mask-x" {
                        if has_mask_x {
                            return Err(GraphError::at(
                                source,
                                option.key_span.start_byte,
                                option.key_span.end_byte,
                                GraphErrorKind::InvalidParameter,
                                "blend parameter mask-x is specified more than once",
                            ));
                        }
                        mask_x = parsed;
                        has_mask_x = true;
                    } else {
                        if has_mask_y {
                            return Err(GraphError::at(
                                source,
                                option.key_span.start_byte,
                                option.key_span.end_byte,
                                GraphErrorKind::InvalidParameter,
                                "blend parameter mask-y is specified more than once",
                            ));
                        }
                        mask_y = parsed;
                        has_mask_y = true;
                    }
                }
                _ => {
                    return Err(GraphError::at(
                        source,
                        option.key_span.start_byte,
                        option.key_span.end_byte,
                        GraphErrorKind::UnknownParameter,
                        format!("unknown blend parameter {:?}", option.key),
                    ));
                }
            }
        }
    }
    let mode = mode.ok_or_else(|| {
        GraphError::at(
            source,
            options_start,
            options_start + options.len(),
            GraphErrorKind::InvalidParameter,
            "blend requires mode",
        )
    })?;
    let config = Blend::new(mode, opacity).map_err(|_| {
        GraphError::at(
            source,
            options_start,
            options_start + options.len(),
            GraphErrorKind::InvalidParameter,
            "blend opacity must be a finite number from 0 through 1",
        )
    })?;
    if matte_default_fit.is_none()
        && (mask_channel.is_some()
            || mask_label.is_some()
            || mask_fit.is_some()
            || has_mask_x
            || has_mask_y)
    {
        return Err(GraphError::at(
            source,
            options_start,
            options_start + options.len(),
            GraphErrorKind::InvalidArity,
            "mask-fit, mask-channel, mask-label, and mask offsets require a third matte input",
        ));
    }
    if mask_label_channel != mask_label.is_some() {
        return Err(GraphError::at(
            source,
            options_start,
            options_start + options.len(),
            GraphErrorKind::InvalidParameter,
            "mask-channel=labels requires a mask-label selector, and other mask channels may not specify one",
        ));
    }
    Ok(FilterOperation::Blend(BlendSettings {
        config,
        mask_fit: mask_fit
            .or(matte_default_fit)
            .unwrap_or(BlendMaskFit::Contain),
        mask_channel: mask_channel.unwrap_or(BlendMaskChannel::Alpha),
        mask_label,
        mask_x,
        mask_y,
    }))
}

fn parse_blend_mode(value: &str) -> Option<motionforge::algorithms::BlendMode> {
    use motionforge::algorithms::BlendMode as M;
    Some(match value {
        "normal" => M::Normal,
        "dissolve" => M::Dissolve,
        "behind" => M::Behind,
        "clear" => M::Clear,
        "add" => M::Add,
        "multiply" => M::Multiply,
        "screen" => M::Screen,
        "darken" => M::Darken,
        "lighten" => M::Lighten,
        "color-burn" => M::ColorBurn,
        "linear-burn" => M::LinearBurn,
        "darker-color" => M::DarkerColor,
        "color-dodge" => M::ColorDodge,
        "linear-dodge" => M::LinearDodge,
        "lighter-color" => M::LighterColor,
        "overlay" => M::Overlay,
        "soft-light" => M::SoftLight,
        "hard-light" => M::HardLight,
        "vivid-light" => M::VividLight,
        "linear-light" => M::LinearLight,
        "pin-light" => M::PinLight,
        "hard-mix" => M::HardMix,
        "difference" => M::Difference,
        "exclusion" => M::Exclusion,
        "subtract" => M::Subtract,
        "divide" => M::Divide,
        "hue" => M::Hue,
        "saturation" => M::Saturation,
        "color" => M::Color,
        "luminosity" => M::Luminosity,
        // PassThrough has group-only meaning and no standalone blend contract.
        _ => return None,
    })
}

fn blend_mode_name(mode: motionforge::algorithms::BlendMode) -> &'static str {
    use motionforge::algorithms::BlendMode as M;
    match mode {
        M::Normal => "normal",
        M::Dissolve => "dissolve",
        M::Behind => "behind",
        M::Clear => "clear",
        M::Add => "add",
        M::Multiply => "multiply",
        M::Screen => "screen",
        M::Darken => "darken",
        M::Lighten => "lighten",
        M::ColorBurn => "color-burn",
        M::LinearBurn => "linear-burn",
        M::DarkerColor => "darker-color",
        M::ColorDodge => "color-dodge",
        M::LinearDodge => "linear-dodge",
        M::LighterColor => "lighter-color",
        M::Overlay => "overlay",
        M::SoftLight => "soft-light",
        M::HardLight => "hard-light",
        M::VividLight => "vivid-light",
        M::LinearLight => "linear-light",
        M::PinLight => "pin-light",
        M::HardMix => "hard-mix",
        M::Difference => "difference",
        M::Exclusion => "exclusion",
        M::Subtract => "subtract",
        M::Divide => "divide",
        M::Hue => "hue",
        M::Saturation => "saturation",
        M::Color => "color",
        M::Luminosity => "luminosity",
        M::PassThrough => unreachable!("standalone filtergraphs reject group-only PassThrough"),
    }
}

pub(crate) fn append_blend(text: &mut String, config: motionforge::algorithms::Blend) {
    text.push_str("blend=mode=");
    text.push_str(blend_mode_name(config.mode));
    text.push_str(":opacity=");
    text.push_str(&config.opacity.to_string());
}

fn append_blend_settings(text: &mut String, settings: BlendSettings, has_matte: bool) {
    append_blend(text, settings.config);
    if !has_matte {
        return;
    }
    text.push_str(":mask-fit=");
    text.push_str(match settings.mask_fit {
        BlendMaskFit::Native => "native",
        BlendMaskFit::Contain => "contain",
        BlendMaskFit::Cover => "cover",
        BlendMaskFit::Stretch => "stretch",
    });
    if let Some(label) = settings.mask_label {
        text.push_str(":mask-channel=labels:mask-label=");
        text.push_str(&label.to_string());
    } else if settings.mask_channel == BlendMaskChannel::Gray {
        text.push_str(":mask-channel=gray");
    }
    if settings.mask_x != 0 {
        text.push_str(":mask-x=");
        text.push_str(&settings.mask_x.to_string());
    }
    if settings.mask_y != 0 {
        text.push_str(":mask-y=");
        text.push_str(&settings.mask_y.to_string());
    }
}

pub(crate) fn append_lens_flare_settings(text: &mut String, settings: &LensFlareSettings) {
    text.push_str("lens-flare=scene-json=");
    match settings.to_scene_hex() {
        Ok(encoded) => text.push_str(&encoded),
        Err(error) => {
            for byte in error.as_bytes() {
                use std::fmt::Write as _;
                write!(text, "{byte:02x}").expect("writing to a String cannot fail");
            }
        }
    }
}

pub(crate) fn append_panorama_settings(text: &mut String, settings: PanoramaSettings) {
    let extent = settings.canvas.extent();
    let origin = settings.canvas.origin();
    text.push_str("panorama=width=");
    text.push_str(&extent.width.to_string());
    text.push_str(":height=");
    text.push_str(&extent.height.to_string());
    text.push_str(":origin-x=");
    text.push_str(&origin.0.to_string());
    text.push_str(":origin-y=");
    text.push_str(&origin.1.to_string());
    text.push_str(":feather=");
    text.push_str(&settings.feather_width.to_string());
}

pub(crate) fn append_multifocus_settings(text: &mut String, settings: MultifocusSettings) {
    text.push_str("multifocus=iterations=");
    text.push_str(&settings.iterations.to_string());
    text.push_str(":auto-crop=");
    text.push_str(if settings.automatic_crop {
        "true"
    } else {
        "false"
    });
    text.push_str(":crop-inset=");
    text.push_str(&settings.crop_inset.to_string());
    text.push_str(":levels=");
    text.push_str(&settings.levels.to_string());
    text.push_str(":sharpness=");
    text.push_str(&settings.sharpness.to_string());
    text.push_str(":enhance-contrast=");
    text.push_str(if settings.enhance_contrast {
        "true"
    } else {
        "false"
    });
}

pub(crate) fn append_object_marker_settings(text: &mut String, settings: ObjectMarkerSettings) {
    text.push_str("object-marker=threshold=");
    text.push_str(&settings.threshold.to_string());
    text.push_str(":contours=");
    text.push_str(if settings.contours { "true" } else { "false" });
}

fn parse_rgba_channel(value: &str) -> Option<RgbaChannel> {
    match value {
        "red" => Some(RgbaChannel::Red),
        "green" => Some(RgbaChannel::Green),
        "blue" => Some(RgbaChannel::Blue),
        "alpha" => Some(RgbaChannel::Alpha),
        _ => None,
    }
}

pub(crate) fn append_shuffle(text: &mut String, config: &ChannelShuffle) {
    text.push_str("shuffle");
    // Source accessors are deliberately used here so canonical text always reflects the typed
    // configuration, including values edited in the node editor.
    let outputs = [
        RgbaChannel::Red,
        RgbaChannel::Green,
        RgbaChannel::Blue,
        RgbaChannel::Alpha,
    ];
    let names = ["red", "green", "blue", "alpha"];
    let mapped = outputs.map(|output| config.source_for(output));
    if outputs
        .into_iter()
        .zip(mapped)
        .all(|(output, source)| ChannelShuffle::identity().source_for(output) == source)
    {
        return;
    }
    text.push('=');
    for (index, (name, source)) in names.into_iter().zip(mapped).enumerate() {
        if index != 0 {
            text.push(':');
        }
        text.push_str(name);
        text.push('=');
        match source {
            ShuffleSource::Primary(channel) => {
                text.push_str("primary.");
                text.push_str(channel_name(channel));
            }
            ShuffleSource::Secondary(channel) => {
                text.push_str("secondary.");
                text.push_str(channel_name(channel));
            }
            ShuffleSource::Black => text.push_str("black"),
            ShuffleSource::White => text.push_str("white"),
        }
    }
}

#[cfg(test)]
mod panorama_tests {
    use super::{GraphErrorKind, Syntax, parse};

    fn parse_panorama(expression: &str) -> Result<super::FilterGraph, super::GraphError> {
        parse(
            &[
                "first=still:first.png".into(),
                "second=still:second.png".into(),
                "third=still:third.png".into(),
            ],
            expression,
            Syntax::Ffmpeg,
            &["[pano]".into()],
            false,
        )
    }

    #[test]
    fn panorama_rejects_missing_zero_or_duplicate_dimensions_and_unknown_options() {
        for (expression, detail, kind) in [
            (
                "[first][second]panorama=height=900[pano]",
                "panorama requires width",
                GraphErrorKind::InvalidParameter,
            ),
            (
                "[first][second]panorama=width=0:height=900[pano]",
                "invalid panorama canvas",
                GraphErrorKind::InvalidParameter,
            ),
            (
                "[first][second]panorama=width=1600[pano]",
                "panorama requires height",
                GraphErrorKind::InvalidParameter,
            ),
            (
                "[first][second]panorama=width=1600:width=1800:height=900[pano]",
                "specified more than once",
                GraphErrorKind::InvalidParameter,
            ),
            (
                "[first][second]panorama=width=1600:height=900:blend=multi[pano]",
                "unknown panorama parameter",
                GraphErrorKind::UnknownParameter,
            ),
            (
                "[first][second]panorama=width=1600:height=900:origin-x=2147483648[pano]",
                "signed 32-bit integer",
                GraphErrorKind::InvalidParameter,
            ),
        ] {
            let error =
                parse_panorama(expression).expect_err("invalid Panorama setting should fail");
            assert_eq!(error.kind, kind);
            assert!(
                error.detail.contains(detail),
                "expected diagnostic {detail:?}, got {:?}",
                error.detail
            );
        }
    }
}

fn channel_name(channel: RgbaChannel) -> &'static str {
    match channel {
        RgbaChannel::Red => "red",
        RgbaChannel::Green => "green",
        RgbaChannel::Blue => "blue",
        RgbaChannel::Alpha => "alpha",
    }
}

#[derive(Clone, Debug)]
struct FilterOption {
    key: String,
    value: String,
    key_span: SourceSpan,
    value_span: SourceSpan,
}

fn parse_options(
    source: &str,
    options: &str,
    start: usize,
    syntax: Syntax,
) -> Result<Vec<FilterOption>, GraphError> {
    if options.is_empty() {
        return Ok(Vec::new());
    }
    let delimiter = match syntax {
        Syntax::Ffmpeg => b':',
        Syntax::Compact => b',',
    };
    let mut parsed = Vec::new();
    let mut offset = 0;
    for part in options.split(|character| character as u8 == delimiter) {
        let part_start = start + offset;
        offset += part.len() + 1;
        let (key, value, value_offset) = match syntax {
            Syntax::Ffmpeg => {
                let Some((key, value)) = part.split_once('=') else {
                    let hint = if part.contains(':') {
                        "compact key:value delimiters require --filter-syntax compact"
                    } else {
                        "FFmpeg options must use key=value pairs"
                    };
                    if part.contains(':') {
                        return Err(GraphError::dialect_mismatch(
                            source,
                            part_start,
                            part_start + part.len(),
                            hint,
                        ));
                    }
                    return Err(GraphError::at(
                        source,
                        part_start,
                        part_start + part.len(),
                        GraphErrorKind::Syntax,
                        hint,
                    ));
                };
                (key, value, key.len() + 1)
            }
            Syntax::Compact => {
                let Some((key, value)) = part.split_once(':') else {
                    let hint = if part.contains('=') {
                        "FFmpeg key=value delimiters are not valid in compact mode"
                    } else {
                        "compact options must use key:value pairs"
                    };
                    if part.contains('=') {
                        return Err(GraphError::dialect_mismatch(
                            source,
                            part_start,
                            part_start + part.len(),
                            hint,
                        ));
                    }
                    return Err(GraphError::at(
                        source,
                        part_start,
                        part_start + part.len(),
                        GraphErrorKind::Syntax,
                        hint,
                    ));
                };
                if key.contains('=') {
                    return Err(GraphError::dialect_mismatch(
                        source,
                        part_start,
                        part_start + part.len(),
                        "FFmpeg key=value delimiters are not valid in compact mode",
                    ));
                }
                (key, value, key.len() + 1)
            }
        };
        let (key, value) = (key.trim(), value.trim());
        if key.is_empty() || value.is_empty() {
            return Err(GraphError::at(
                source,
                part_start,
                part_start + part.len(),
                GraphErrorKind::Syntax,
                "filter options require non-empty names and values",
            ));
        }
        let key_offset = part.find(key).unwrap_or(0);
        let value_offset = part.find(value).unwrap_or(value_offset);
        parsed.push(FilterOption {
            key: key.to_owned(),
            value: value.to_owned(),
            key_span: span_for(
                source,
                part_start + key_offset,
                part_start + key_offset + key.len(),
            ),
            value_span: span_for(
                source,
                part_start + value_offset,
                part_start + value_offset + value.len(),
            ),
        });
    }
    Ok(parsed)
}

fn parse_label(source: &str, cursor: &mut usize, end: usize) -> Result<String, GraphError> {
    let start = *cursor;
    *cursor += 1;
    let label_start = *cursor;
    while *cursor < end && source.as_bytes()[*cursor] != b']' {
        *cursor += 1;
    }
    if *cursor == end {
        return Err(GraphError::at(
            source,
            end,
            end,
            GraphErrorKind::Syntax,
            "expected closing ']' for label",
        ));
    }
    let label = &source[label_start..*cursor];
    *cursor += 1;
    if !valid_label(label) {
        return Err(GraphError::at(
            source,
            start,
            *cursor,
            GraphErrorKind::InvalidLabel,
            format!("invalid label {label:?}"),
        ));
    }
    Ok(label.to_owned())
}

fn valid_label(label: &str) -> bool {
    !label.is_empty()
        && label
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
}

fn is_name_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'
}

fn skip_space(bytes: &[u8], cursor: &mut usize, end: usize) {
    while *cursor < end && bytes[*cursor].is_ascii_whitespace() {
        *cursor += 1;
    }
}

fn split_top_level(source: &str, delimiter: u8) -> Result<Vec<(usize, usize)>, GraphError> {
    split_top_level_range(source, 0, source.len(), delimiter)
}

fn split_top_level_range(
    source: &str,
    start: usize,
    end: usize,
    delimiter: u8,
) -> Result<Vec<(usize, usize)>, GraphError> {
    let bytes = source.as_bytes();
    let mut ranges = Vec::new();
    let mut segment_start = start;
    let mut bracket_start = None;
    let mut depth = 0_u32;
    let mut cursor = start;
    while cursor < end {
        match bytes[cursor] {
            b'[' => {
                if depth == 0 {
                    bracket_start = Some(cursor);
                }
                depth += 1;
            }
            b']' => {
                if depth == 0 {
                    return Err(GraphError::at(
                        source,
                        cursor,
                        cursor + 1,
                        GraphErrorKind::Syntax,
                        "unexpected closing ']'",
                    ));
                }
                depth -= 1;
            }
            byte if byte == delimiter && depth == 0 => {
                ranges.push((segment_start, cursor));
                segment_start = cursor + 1;
            }
            _ => {}
        }
        cursor += 1;
    }
    if depth != 0 {
        return Err(GraphError::at(
            source,
            end,
            end,
            GraphErrorKind::Syntax,
            "expected closing ']' for label",
        ));
    }
    let _ = bracket_start;
    ranges.push((segment_start, end));
    Ok(ranges)
}

fn span_for(source: &str, start: usize, end: usize) -> SourceSpan {
    let start = start.min(source.len());
    let before = &source[..start];
    let line = before.bytes().filter(|byte| *byte == b'\n').count() + 1;
    let line_start = before.rfind('\n').map_or(0, |index| index + 1);
    SourceSpan {
        start_byte: start,
        end_byte: end.min(source.len()).max(start),
        line,
        column: source[line_start..start].chars().count() + 1,
    }
}

fn unbracket_map(map: &str) -> Result<&str, GraphError> {
    let Some(label) = map
        .strip_prefix('[')
        .and_then(|label| label.strip_suffix(']'))
    else {
        return Err(GraphError::argument(format!(
            "map {map:?} must use bracket syntax [label]"
        )));
    };
    if !valid_label(label) {
        return Err(GraphError::argument(format!(
            "invalid mapped label {label:?}"
        )));
    }
    Ok(label)
}
