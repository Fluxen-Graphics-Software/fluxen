use std::fmt;

use serde::Serialize;

#[derive(Debug)]
pub(crate) enum FilterCatalogueError {
    Serialization(serde_json::Error),
    UnknownFilter(String),
}

impl fmt::Display for FilterCatalogueError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Serialization(error) => {
                write!(formatter, "could not encode filter catalogue: {error}")
            }
            Self::UnknownFilter(name) => write!(
                formatter,
                "unknown filter {name:?}; run 'mforge filters' to list filters"
            ),
        }
    }
}

impl std::error::Error for FilterCatalogueError {}

type Result<T> = std::result::Result<T, FilterCatalogueError>;

#[derive(Serialize)]
struct FilterInfo {
    name: &'static str,
    display_name: &'static str,
    description: &'static str,
    inputs: Vec<&'static str>,
    outputs: Vec<&'static str>,
    parameters: Vec<ParameterInfo>,
    media: Vec<&'static str>,
    temporal: &'static str,
    backend: &'static str,
    example: &'static str,
}

#[derive(Serialize)]
struct ParameterInfo {
    name: &'static str,
    default: &'static str,
    constraints: &'static str,
}

fn parameter(
    name: &'static str,
    default: &'static str,
    constraints: &'static str,
) -> ParameterInfo {
    ParameterInfo {
        name,
        default,
        constraints,
    }
}

fn filters() -> Vec<FilterInfo> {
    let packed_image = "RGBA8 image";
    let gpu = "MotionForge RenderGraph through the CLI wgpu executor";
    vec![
        FilterInfo {
            name: "blur",
            display_name: "Gaussian Blur",
            description: "Apply a Gaussian blur (radius, sigma)",
            inputs: vec!["image: RGBA8"],
            outputs: vec!["image: RGBA8"],
            parameters: vec![
                parameter("radius", "required", "integer in 1..=31 pixels"),
                parameter("sigma", "required", "positive finite value in pixels"),
            ],
            media: vec![packed_image, "synchronized frame sequences"],
            temporal: "Stateless; applied independently to each submitted frame.",
            backend: gpu,
            example: "mforge -i base='frames/frame-%03d.png' -vf 'blur=radius=3:sigma=1.2' -o 'output/frame-%03d.png'",
        },
        FilterInfo {
            name: "exposure",
            display_name: "Exposure",
            description: "Adjust RGB exposure in stops",
            inputs: vec!["image: RGBA8"],
            outputs: vec!["image: RGBA8"],
            parameters: vec![parameter("stops", "0", "finite value in -32..=32 stops")],
            media: vec![packed_image, "synchronized frame sequences and CFR video"],
            temporal: "Stateless; optional animation is evaluated from each frame descriptor.",
            backend: gpu,
            example: "mforge -i base='frames/frame-%03d.png' -vf 'exposure=stops=0.5' -o 'output/frame-%03d.png'",
        },
        FilterInfo {
            name: "gamma",
            display_name: "Gamma",
            description: "Adjust encoded RGB midtones with a reciprocal gamma exponent",
            inputs: vec!["image: RGBA8"],
            outputs: vec!["image: RGBA8"],
            parameters: vec![parameter("gamma", "1", "finite value in 0.01..=8")],
            media: vec![packed_image, "synchronized frame sequences and video"],
            temporal: "Stateless; applied independently to each submitted frame.",
            backend: gpu,
            example: "mforge -i base=still:plate.png -vf 'gamma=gamma=1.35' -o gamma.png",
        },
        FilterInfo {
            name: "saturation",
            display_name: "Saturation",
            description: "Adjust RGB saturation around encoded luminance",
            inputs: vec!["image: RGBA8"],
            outputs: vec!["image: RGBA8"],
            parameters: vec![parameter("amount", "1", "finite multiplier in 0..=4")],
            media: vec![packed_image, "synchronized frame sequences and video"],
            temporal: "Stateless; applied independently to each submitted frame.",
            backend: gpu,
            example: "mforge -i base=still:plate.png -vf 'saturation=amount=0.55' -o saturation.png",
        },
        FilterInfo {
            name: "levels",
            display_name: "Levels",
            description: "Adjust encoded RGB black point, white point and gamma",
            inputs: vec!["image: RGBA8"],
            outputs: vec!["image: RGBA8"],
            parameters: vec![
                parameter(
                    "black",
                    "0",
                    "finite input point in 0..=1; must be below white",
                ),
                parameter(
                    "white",
                    "1",
                    "finite input point in 0..=1; must be above black",
                ),
                parameter("gamma", "1", "positive finite gamma"),
            ],
            media: vec![packed_image, "synchronized frame sequences and video"],
            temporal: "Stateless; applied independently to each submitted frame.",
            backend: gpu,
            example: "mforge -i base=still:plate.png -vf 'levels=black=0.08:white=0.93:gamma=1.2' -o levels.png",
        },
        FilterInfo {
            name: "white-balance",
            display_name: "White Balance",
            description: "Adjust color temperature and tint",
            inputs: vec!["image: RGBA8"],
            outputs: vec!["image: RGBA8"],
            parameters: vec![
                parameter(
                    "temperature",
                    "6500",
                    "finite temperature in 2000..=12000 K",
                ),
                parameter("tint", "0", "finite green/magenta offset in -1..=1"),
            ],
            media: vec![packed_image, "synchronized frame sequences and video"],
            temporal: "Stateless; applied independently to each submitted frame.",
            backend: gpu,
            example: "mforge -i base=still:plate.png -vf 'white-balance=temperature=8100:tint=-0.28' -o balanced.png",
        },
        FilterInfo {
            name: "vibrance",
            display_name: "Vibrance",
            description: "Adjust saturation with stronger effect on muted colors",
            inputs: vec!["image: RGBA8"],
            outputs: vec!["image: RGBA8"],
            parameters: vec![parameter("amount", "0", "finite adjustment in -1..=1")],
            media: vec![packed_image, "synchronized frame sequences and video"],
            temporal: "Stateless; applied independently to each submitted frame.",
            backend: gpu,
            example: "mforge -i base=still:plate.png -vf 'vibrance=amount=0.65' -o vivid.png",
        },
        FilterInfo {
            name: "sharpen",
            display_name: "Sharpen",
            description: "Sharpen luminance with a clamped 3×3 unsharp mask",
            inputs: vec!["image: RGBA8"],
            outputs: vec!["image: RGBA8"],
            parameters: vec![parameter(
                "amount",
                "0",
                "finite sharpening amount in 0..=4",
            )],
            media: vec![packed_image, "synchronized frame sequences and video"],
            temporal: "Stateless; applied independently to each submitted frame.",
            backend: gpu,
            example: "mforge -i base=still:plate.png -vf 'sharpen=amount=0.65' -o sharp.png",
        },
        FilterInfo {
            name: "warp",
            display_name: "Warp",
            description: "Translate sampling by integer pixels with a transparent border",
            inputs: vec!["image: RGBA8"],
            outputs: vec!["image: RGBA8"],
            parameters: vec![
                parameter(
                    "dx",
                    "0",
                    "signed 32-bit horizontal source sampling offset in pixels",
                ),
                parameter(
                    "dy",
                    "0",
                    "signed 32-bit vertical source sampling offset in pixels",
                ),
            ],
            media: vec![packed_image, "synchronized frame sequences and video"],
            temporal: "Stateless; applied independently to each submitted frame.",
            backend: gpu,
            example: "mforge -i base=still:plate.png -vf 'warp=dx=-2:dy=3' -o translated.png",
        },
        FilterInfo {
            name: "glow",
            display_name: "Glow",
            description: "Create a coverage-preserving Gaussian halo in linear light",
            inputs: vec!["image: sRGB RGBA8"],
            outputs: vec!["image: sRGB RGBA8 with original alpha"],
            parameters: vec![
                parameter("radius", "9", "integer in 1..=31 source pixels"),
                parameter("intensity", "1", "finite linear gain in 0..=16"),
                parameter("gate", "none", "optional linear luminance minimum in 0..=1"),
                parameter("mode", "add", "add or screen"),
            ],
            media: vec!["sRGB RGBA8 with straight or opaque alpha"],
            temporal: "Stateless; applied independently to each submitted frame.",
            backend: gpu,
            example: "mforge -i base=still:plate.png -vf 'glow=radius=9:intensity=1.5:gate=0.25:mode=screen' -o halo.png",
        },
        FilterInfo {
            name: "bloom",
            display_name: "Bloom",
            description: "Spread selected highlights through a linear-light pyramid",
            inputs: vec!["image: sRGB RGBA8"],
            outputs: vec!["image: sRGB RGBA8 with original alpha"],
            parameters: vec![
                parameter("radius", "8", "integer scale budget in 2..=32"),
                parameter("intensity", "1", "finite linear gain in 0..=16"),
                parameter(
                    "threshold",
                    "0.6",
                    "finite linear luminance threshold in 0..=1",
                ),
                parameter(
                    "knee",
                    "0.15",
                    "finite soft-knee width in 0..=1; zero selects hard threshold",
                ),
            ],
            media: vec!["sRGB RGBA8 with straight or opaque alpha"],
            temporal: "Stateless; applied independently to each submitted frame.",
            backend: gpu,
            example: "mforge -i base=still:plate.png -vf 'bloom=radius=8:threshold=0.6:knee=0.15' -o bloom.png",
        },
        FilterInfo {
            name: "sobel",
            display_name: "Sobel",
            description: "Compute image gradients",
            inputs: vec!["image: RGBA8"],
            outputs: vec!["image: RGBA8"],
            parameters: vec![],
            media: vec![packed_image, "synchronized frame sequences and CFR video"],
            temporal: "Stateless; applied independently to each submitted frame.",
            backend: gpu,
            example: "mforge -i base='frames/frame-%03d.png' -vf 'sobel' -o 'output/frame-%03d.png'",
        },
        FilterInfo {
            name: "shuffle",
            display_name: "Shuffle",
            description: "Route RGBA channels from synchronized inputs",
            inputs: vec![
                "primary: RGBA8",
                "secondary: RGBA8 (optional when every channel uses primary/constants)",
            ],
            outputs: vec!["image: RGBA8"],
            parameters: vec![parameter(
                "red/green/blue/alpha",
                "identity mapping",
                "source is primary.CHANNEL, secondary.CHANNEL, black, or white",
            )],
            media: vec![packed_image, "synchronized sequences or CFR video inputs"],
            temporal: "Stateless; multiple moving inputs follow CLI synchronization policy.",
            backend: gpu,
            example: "mforge -i base='frames/frame-%03d.png' -vf 'shuffle=red=primary.blue:blue=primary.red' -o 'output/frame-%03d.png'",
        },
        FilterInfo {
            name: "blend",
            display_name: "Blend",
            description: "Composite background and foreground with an optional alpha, gray or label matte",
            inputs: vec![
                "background: RGBA8",
                "foreground: RGBA8",
                "matte: RGBA8 coverage or U32 .mflabel class for all-still graphs (optional)",
            ],
            outputs: vec!["image: RGBA8"],
            parameters: vec![
                parameter(
                    "mode",
                    "required",
                    "one of the supported standalone blend modes",
                ),
                parameter("opacity", "1", "finite value in 0..=1"),
                parameter(
                    "mask-fit",
                    "contain",
                    "native, contain, cover, or stretch; requires matte",
                ),
                parameter(
                    "mask-channel",
                    "alpha",
                    "alpha, gray (red-channel coverage), or labels (exact class); requires matte",
                ),
                parameter(
                    "mask-label",
                    "required for labels",
                    "unsigned 32-bit class value",
                ),
                parameter(
                    "mask-x/mask-y",
                    "0",
                    "signed 32-bit output-pixel offsets; require matte",
                ),
            ],
            media: vec![
                packed_image,
                "synchronized frame sequences and CFR video; still inputs may broadcast",
            ],
            temporal: "Stateless; secondary moving inputs use the selected input boundary policy.",
            backend: gpu,
            example: "mforge -i base=main.mp4 -i foreground=logo.png -i matte=mask.png -filter-complex '[base][foreground][matte]blend=mode=screen:mask-fit=contain:mask-x=40:mask-y=-12[out]' -map '[out]' -o result.mp4",
        },
        FilterInfo {
            name: "lens-flare",
            display_name: "Lens Flare",
            description: "Add a configured procedural optical flare",
            inputs: vec!["image: RGBA8"],
            outputs: vec!["image: RGBA8"],
            parameters: vec![parameter(
                "scene",
                "required",
                "path to a valid Lens Flare scene JSON",
            )],
            media: vec![packed_image, "synchronized frame sequences and CFR video"],
            temporal: "Static scene; animated scene parameters are not currently exposed by the CLI.",
            backend: gpu,
            example: "mforge -i base='still:input.png' --filter-complex '[base]lens-flare=scene=scene.json[out]' -map '[out]' -o output.png",
        },
        FilterInfo {
            name: "panorama",
            display_name: "Panorama",
            description: "Register and feather an unordered still-image set",
            inputs: vec!["images: two or more same-size RGBA8 still images"],
            outputs: vec!["image: RGBA8 fixed canvas"],
            parameters: vec![
                parameter("width", "required", "positive canvas width in pixels"),
                parameter("height", "required", "positive canvas height in pixels"),
                parameter(
                    "origin-x/origin-y",
                    "0",
                    "signed 32-bit canvas origin in pixels",
                ),
                parameter("feather", "0", "overlap feather width in pixels"),
            ],
            media: vec!["explicit still-image inputs only"],
            temporal: "One-shot; the operation emits one panorama frame.",
            backend: gpu,
            example: "mforge -i north='still:north.png' -i south='still:south.png' -filter-complex '[north][south]panorama=width=1600:height=900:origin-x=0:origin-y=0:feather=48[out]' -map '[out]' -o panorama.png",
        },
        FilterInfo {
            name: "multifocus",
            display_name: "Multifocus",
            description: "Combine registered still images with different focus distances",
            inputs: vec!["images: two or more RGBA8 still images"],
            outputs: vec!["image: RGBA8"],
            parameters: vec![
                parameter("iterations", "200", "positive integer"),
                parameter("auto-crop", "true", "boolean"),
                parameter("crop-inset", "0.015", "finite fraction in 0..0.5"),
                parameter("levels", "6", "positive integer"),
                parameter("sharpness", "1", "finite value in 0..=4"),
                parameter("enhance-contrast", "false", "boolean"),
            ],
            media: vec!["explicit still-image inputs only"],
            temporal: "One-shot; input order is retained for registration and combination.",
            backend: gpu,
            example: "mforge -i near='still:near.png' -i far='still:far.png' -filter-complex '[near][far]multifocus=iterations=200:auto-crop=true:crop-inset=0.015:levels=6:sharpness=1:enhance-contrast=false[out]' -map '[out]' -o multifocus.png",
        },
        FilterInfo {
            name: "object-marker",
            display_name: "Object Marker",
            description: "Export GPU-generated labels and optional contours",
            inputs: vec!["image: RGBA8 still image"],
            outputs: vec!["labels: .mflabel", "contours: JSON (optional)"],
            parameters: vec![
                parameter("threshold", "128", "integer in 0..=255"),
                parameter(
                    "contours",
                    "false",
                    "boolean; enables the optional contours output",
                ),
            ],
            media: vec!["one explicit still-image input only"],
            temporal: "One-shot; labels are not tracked across frames.",
            backend: gpu,
            example: "mforge object-marker -i input.png --labels labels.mflabel --contours contours.json --threshold 128",
        },
    ]
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum UnavailableReason {
    #[serde(rename = "cli_binding_required")]
    CliBinding,
    #[serde(rename = "history_required")]
    History,
    #[serde(rename = "frame_analysis_required")]
    FrameAnalysis,
    #[serde(rename = "typed_input_required")]
    TypedInput,
    #[serde(rename = "runtime_required")]
    Runtime,
}

impl UnavailableReason {
    const fn code(self) -> &'static str {
        match self {
            Self::CliBinding => "cli_binding_required",
            Self::History => "history_required",
            Self::FrameAnalysis => "frame_analysis_required",
            Self::TypedInput => "typed_input_required",
            Self::Runtime => "runtime_required",
        }
    }
}

#[derive(Serialize)]
pub(crate) struct UnavailableFilter {
    name: &'static str,
    reason: UnavailableReason,
    detail: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    standalone: Option<StandaloneCommand>,
}

#[derive(Serialize)]
struct StandaloneCommand {
    command: &'static str,
    feature: &'static str,
    compiled: bool,
    runtime: Option<&'static str>,
}

impl UnavailableFilter {
    const fn new(name: &'static str, reason: UnavailableReason, detail: &'static str) -> Self {
        Self {
            name,
            reason,
            detail,
            standalone: None,
        }
    }

    const fn with_standalone(mut self, standalone: StandaloneCommand) -> Self {
        self.standalone = Some(standalone);
        self
    }

    pub(crate) fn diagnostic(&self) -> String {
        format!("{} ({}): {}", self.name, self.reason.code(), self.detail)
    }
}

const UNAVAILABLE_FILTERS: &[UnavailableFilter] = {
    use UnavailableReason::*;
    &[
        UnavailableFilter::new(
            "brightness-contrast",
            CliBinding,
            "The public brightness/contrast effect has no packed CLI settings schema.",
        ),
        UnavailableFilter::new(
            "hue-rotate",
            CliBinding,
            "The public hue rotation effect has no packed CLI settings schema.",
        ),
        UnavailableFilter::new(
            "lift-gamma-gain",
            CliBinding,
            "The public lift/gamma/gain effect has no packed CLI settings schema.",
        ),
        UnavailableFilter::new(
            "curves",
            CliBinding,
            "The CLI needs a schema for normalized per-channel control points.",
        ),
        UnavailableFilter::new(
            "lut3d",
            CliBinding,
            "The CLI needs validated 3D LUT import and a saved graph resource policy.",
        ),
        UnavailableFilter::new(
            "grade",
            CliBinding,
            "The CLI needs a typed grade schema with explicit operation order.",
        ),
        UnavailableFilter::new(
            "resize",
            CliBinding,
            "The CLI needs a graph resampling operation with an extent and border contract.",
        ),
        UnavailableFilter::new(
            "morphology",
            TypedInput,
            "The CLI needs to distinguish grayscale images from categorical and binary mask data.",
        ),
        UnavailableFilter::new(
            "temporal-blend",
            History,
            "The CLI needs a history session with frame ordering and discontinuity handling.",
        ),
        UnavailableFilter::new(
            "temporal-denoise",
            History,
            "The CLI needs a history session with frame ordering and reset behavior.",
        ),
        UnavailableFilter::new(
            "deflicker",
            FrameAnalysis,
            "The CLI needs per-frame luminance measurement and compensation.",
        ),
        UnavailableFilter::new(
            "stabilization",
            FrameAnalysis,
            "The CLI needs trajectory estimation and frame-scoped transforms.",
        ),
        UnavailableFilter::new(
            "rolling-shutter",
            CliBinding,
            "The CLI needs explicit motion-model parameters.",
        ),
        UnavailableFilter::new(
            "frame-interpolate",
            CliBinding,
            "The CLI needs synchronized source binding for interpolation and a separate schedule for retiming.",
        ),
        UnavailableFilter::new(
            "watershed",
            TypedInput,
            "The CLI needs typed seed labels, a foreground buffer and labeled output.",
        ),
        UnavailableFilter::new(
            "onnx",
            Runtime,
            if cfg!(feature = "onnx") {
                "Use the separate onnx run command with named tensor bindings and ONNX Runtime."
            } else {
                "The packed graph has no ONNX tensor binding. Build with the onnx feature for the separate CPU command."
            },
        )
        .with_standalone(StandaloneCommand {
            command: "onnx run",
            feature: "onnx",
            compiled: cfg!(feature = "onnx"),
            runtime: Some("onnxruntime"),
        }),
        UnavailableFilter::new(
            "scientific",
            TypedInput,
            if cfg!(feature = "scientific") {
                "Scientific measurements use the separate scientific command and typed inputs."
            } else {
                "The packed graph has no scientific dataset binding. Build with the scientific feature for regional measurements."
            },
        )
        .with_standalone(StandaloneCommand {
            command: "scientific regions",
            feature: "scientific",
            compiled: cfg!(feature = "scientific"),
            runtime: None,
        }),
    ]
};

/// Finds a known operation whose required CLI workflow is unavailable.
pub(crate) fn unavailable_filter(name: &str) -> Option<&'static UnavailableFilter> {
    UNAVAILABLE_FILTERS
        .iter()
        .find(|filter| filter.name == name)
}

#[derive(Serialize)]
#[serde(tag = "availability", rename_all = "snake_case")]
enum FullCatalogueRecord<'a> {
    Executable(&'a FilterInfo),
    Unavailable(&'a UnavailableFilter),
}

fn print_json(value: &impl Serialize) -> Result<()> {
    let json = serde_json::to_string_pretty(value).map_err(FilterCatalogueError::Serialization)?;
    println!("{json}");
    Ok(())
}

pub(crate) fn print_catalogue(filter_name: Option<&str>, format: &str, all: bool) -> Result<()> {
    let catalogue = filters();
    let selected = if let Some(name) = filter_name {
        if let Some(filter) = unavailable_filter(name) {
            return match format {
                "json" => print_json(&[FullCatalogueRecord::Unavailable(filter)]),
                "text" => {
                    println!("Unavailable filter · {}", filter.diagnostic());
                    Ok(())
                }
                _ => unreachable!("Clap validates filter catalogue output formats"),
            };
        }
        vec![
            catalogue
                .iter()
                .find(|filter| filter.name == name)
                .ok_or_else(|| FilterCatalogueError::UnknownFilter(name.into()))?,
        ]
    } else {
        catalogue.iter().collect()
    };

    match format {
        "json" if all => {
            let records = selected
                .into_iter()
                .map(FullCatalogueRecord::Executable)
                .chain(
                    UNAVAILABLE_FILTERS
                        .iter()
                        .filter(|_| filter_name.is_none())
                        .map(FullCatalogueRecord::Unavailable),
                )
                .collect::<Vec<_>>();
            return print_json(&records);
        }
        "json" => return print_json(&selected),
        "text" => {
            if filter_name.is_none() {
                println!("Available filters:");
                for filter in selected {
                    println!("  {:<14} {}", filter.display_name, filter.description);
                }
                if all {
                    println!("Known unavailable filters:");
                    for filter in UNAVAILABLE_FILTERS {
                        println!("  {}", filter.diagnostic());
                    }
                }
            } else if let Some(filter) = selected.first() {
                println!(
                    "{} ({})\n{}",
                    filter.display_name, filter.name, filter.description
                );
                print_list("Inputs", &filter.inputs);
                print_list("Outputs", &filter.outputs);
                println!("Parameters:");
                if filter.parameters.is_empty() {
                    println!("  None");
                } else {
                    for parameter in &filter.parameters {
                        println!(
                            "  {} (default: {}): {}",
                            parameter.name, parameter.default, parameter.constraints
                        );
                    }
                }
                print_list("Media", &filter.media);
                println!("Temporal: {}", filter.temporal);
                println!("Backend: {}", filter.backend);
                println!("Example: {}", filter.example);
            }
        }
        _ => unreachable!("Clap validates filter catalogue output formats"),
    }
    Ok(())
}

fn print_list(title: &str, entries: &[&str]) {
    println!("{title}:");
    for entry in entries {
        println!("  - {entry}");
    }
}
