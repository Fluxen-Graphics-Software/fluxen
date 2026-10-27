use std::{
    fmt, fs,
    path::{Path, PathBuf},
};

use motionforge::graph::{AutoLevelsNode, GraphNode};
use motionforge::{
    AdaptiveThreshold, AlphaMode, AutoLevelsConfig, AutoLevelsGpuConfig, Backend,
    BinaryMorphologyConfig, BinaryWatershedLabel, BinaryWatershedOptions, BorderPolicy,
    ClassicError, ColorMetadata, ColorSpace, CropRect, FlipAxis, FrameDesc, FrameEnvelope,
    FramePayload, FrameRate, FrameSink, FrameWriter, GpuStatisticsGraphBuilder,
    GrayscaleMorphologyConfig, HistogramAlphaPolicy, HistogramDomain, HistogramRange, ImageBuffer,
    MorphologyConfig, MorphologyError, MorphologyRadius, Output, PercentileRange,
    PseudocolorPalette, QuarterTurn, RenderGraph, ResizeFilter, SequenceFormat, StatisticsError,
    SubmissionStatus, TextureDesc, TextureUsage, WatershedConnectivity, WgpuBackend,
    adaptive_threshold_rgba8, align_brightness_rgba8, auto_contrast_rgba8, auto_levels_rgba8,
    binary_watershed, black_hat_rgba8, brightness_histogram_rgba8, closing_rgba8, crop_rgba8,
    dilate_rgba8, equalize_brightness_rgba8, equalize_rgb_rgba8, erode_rgba8, flip_rgba8,
    grayscale_rgba8, laplacian_rgba8, morphological_gradient_rgba8, negative_rgba8, opening_rgba8,
    pseudocolor_rgba8, resize_rgba8, rotate_quarter_rgba8, threshold_rgba8, top_hat_rgba8,
};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 180;

#[derive(Debug)]
struct ExampleError(String);

impl fmt::Display for ExampleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for ExampleError {}

impl From<String> for ExampleError {
    fn from(error: String) -> Self {
        Self(error)
    }
}

impl From<ClassicError> for ExampleError {
    fn from(error: ClassicError) -> Self {
        Self(error.to_string())
    }
}

impl From<MorphologyError> for ExampleError {
    fn from(error: MorphologyError) -> Self {
        Self(error.to_string())
    }
}

impl From<StatisticsError> for ExampleError {
    fn from(error: StatisticsError) -> Self {
        Self(error.to_string())
    }
}

fn main() -> Result<(), ExampleError> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let output = root.join("classic_processing/output");
    fs::create_dir_all(&output).map_err(|error| error.to_string())?;
    let input = fixture(WIDTH, HEIGHT);
    write_png(&output, "input", &input, WIDTH, HEIGHT)?;

    write_png(
        &output,
        "grayscale",
        &grayscale_rgba8(&input, WIDTH, HEIGHT)?,
        WIDTH,
        HEIGHT,
    )?;
    write_png(
        &output,
        "negative",
        &negative_rgba8(&input, WIDTH, HEIGHT)?,
        WIDTH,
        HEIGHT,
    )?;
    write_png(
        &output,
        "threshold",
        &threshold_rgba8(&input, WIDTH, HEIGHT, 128)?,
        WIDTH,
        HEIGHT,
    )?;
    let adaptive = AdaptiveThreshold::new(5, 4, BorderPolicy::Clamp)?;
    write_png(
        &output,
        "adaptive-threshold",
        &adaptive_threshold_rgba8(&input, WIDTH, HEIGHT, adaptive)?,
        WIDTH,
        HEIGHT,
    )?;
    write_png(
        &output,
        "laplacian",
        &laplacian_rgba8(&input, WIDTH, HEIGHT, BorderPolicy::Clamp)?,
        WIDTH,
        HEIGHT,
    )?;
    write_png(
        &output,
        "pseudocolor",
        &pseudocolor_rgba8(&input, WIDTH, HEIGHT, PseudocolorPalette::Viridis)?,
        WIDTH,
        HEIGHT,
    )?;

    let crop = crop_rgba8(&input, WIDTH, HEIGHT, CropRect::new(40, 25, 240, 130))?;
    write_png(&output, "crop", &crop.pixels, crop.width, crop.height)?;
    let resized = resize_rgba8(&input, WIDTH, HEIGHT, 480, 270, ResizeFilter::Bilinear)?;
    write_png(
        &output,
        "resize",
        &resized.pixels,
        resized.width,
        resized.height,
    )?;
    let flipped = flip_rgba8(&input, WIDTH, HEIGHT, FlipAxis::Horizontal)?;
    write_png(
        &output,
        "flip",
        &flipped.pixels,
        flipped.width,
        flipped.height,
    )?;
    let rotated = rotate_quarter_rgba8(&input, WIDTH, HEIGHT, QuarterTurn::Clockwise90)?;
    write_png(
        &output,
        "rotate",
        &rotated.pixels,
        rotated.width,
        rotated.height,
    )?;

    let radius = MorphologyRadius::square(2)?;
    let grayscale_morphology = MorphologyConfig::from(GrayscaleMorphologyConfig::new(radius));
    write_png(
        &output,
        "dilate",
        &dilate_rgba8(&input, WIDTH, HEIGHT, grayscale_morphology)?,
        WIDTH,
        HEIGHT,
    )?;
    write_png(
        &output,
        "erode",
        &erode_rgba8(&input, WIDTH, HEIGHT, grayscale_morphology)?,
        WIDTH,
        HEIGHT,
    )?;
    write_png(
        &output,
        "opening",
        &opening_rgba8(&input, WIDTH, HEIGHT, grayscale_morphology)?,
        WIDTH,
        HEIGHT,
    )?;
    write_png(
        &output,
        "closing",
        &closing_rgba8(&input, WIDTH, HEIGHT, grayscale_morphology)?,
        WIDTH,
        HEIGHT,
    )?;
    write_png(
        &output,
        "gradient",
        &morphological_gradient_rgba8(&input, WIDTH, HEIGHT, grayscale_morphology)?,
        WIDTH,
        HEIGHT,
    )?;
    write_png(
        &output,
        "top-hat",
        &top_hat_rgba8(&input, WIDTH, HEIGHT, grayscale_morphology)?,
        WIDTH,
        HEIGHT,
    )?;
    write_png(
        &output,
        "black-hat",
        &black_hat_rgba8(&input, WIDTH, HEIGHT, grayscale_morphology)?,
        WIDTH,
        HEIGHT,
    )?;
    let binary = MorphologyConfig::from(BinaryMorphologyConfig::new(128, radius));
    write_png(
        &output,
        "binary-dilate",
        &dilate_rgba8(&input, WIDTH, HEIGHT, binary)?,
        WIDTH,
        HEIGHT,
    )?;

    let histogram_config = motionforge::HistogramConfig::new(
        256,
        HistogramDomain::Encoded,
        HistogramRange::normalized(),
        HistogramAlphaPolicy::IncludeAll,
    )?;
    let histogram = brightness_histogram_rgba8(&input, WIDTH, HEIGHT, histogram_config)?;
    fs::write(
        output.join("histogram.txt"),
        format!(
            "bins={} observed={} underflow={} overflow={}\n",
            histogram.bins.len(),
            histogram.observed_samples(),
            histogram.underflow,
            histogram.overflow
        ),
    )
    .map_err(|error| error.to_string())?;
    let gpu_statistics = GpuStatisticsGraphBuilder::new(
        motionforge::Extent::new_2d(WIDTH, HEIGHT),
        motionforge::PixelFormat::Rgba8,
    )
    .build_equalization(Default::default())
    .map_err(|error| error.to_string())?;
    fs::write(
        output.join("gpu-statistics.txt"),
        format!(
            "stages={} format={:?}\n",
            gpu_statistics.stages().len(),
            gpu_statistics.format()
        ),
    )
    .map_err(|error| error.to_string())?;
    let (gpu_graph, gpu_output) = gpu_statistics
        .into_equalization_graph(input.clone())
        .map_err(|error| error.to_string())?;
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(WIDTH, HEIGHT, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: motionforge::Timestamp(0.0),
        index: 0,
    };
    let mut backend = WgpuBackend::new().map_err(|error| error.to_string())?;
    let (mut submission, mut readback) = backend
        .execute_with_readback(&frame, &gpu_graph, gpu_output, WIDTH, HEIGHT)
        .map_err(|error| error.to_string())?;
    let mut gpu_equalized = Vec::new();
    while !backend
        .poll_readback_into(&mut readback, &mut gpu_equalized)
        .map_err(|error| error.to_string())?
    {
        std::thread::yield_now();
    }
    while backend
        .poll_submission(&mut submission)
        .map_err(|error| error.to_string())?
        != SubmissionStatus::Ready
    {
        std::thread::yield_now();
    }
    write_png(&output, "gpu-equalize", &gpu_equalized, WIDTH, HEIGHT)?;
    let gpu_levels_config =
        AutoLevelsGpuConfig::new(0.05, 0.95).map_err(|error| ExampleError(error.to_string()))?;
    let mut gpu_levels_graph = RenderGraph::new();
    let gpu_levels_input = gpu_levels_graph
        .create_texture(TextureDesc::rgba8_2d(
            WIDTH,
            HEIGHT,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .map_err(|error| ExampleError(error.to_string()))?;
    gpu_levels_graph
        .add_upload(gpu_levels_input, input.clone())
        .map_err(|error| ExampleError(error.to_string()))?;
    let gpu_levels_output = AutoLevelsNode::new(
        gpu_levels_input,
        motionforge::Extent::new_2d(WIDTH, HEIGHT),
        motionforge::PixelFormat::Rgba8,
        gpu_levels_config,
    )
    .map_err(|error| ExampleError(error.to_string()))?
    .attach(&mut gpu_levels_graph)
    .map_err(|error| ExampleError(error.to_string()))?;
    let gpu_levels_plan = gpu_levels_graph
        .finish()
        .map_err(|error| ExampleError(error.to_string()))?;
    let mut gpu_levels_backend =
        WgpuBackend::new().map_err(|error| ExampleError(error.to_string()))?;
    let (mut gpu_levels_submission, mut gpu_levels_readback) = gpu_levels_backend
        .execute_with_readback(
            &frame,
            &gpu_levels_plan,
            gpu_levels_output.image,
            WIDTH,
            HEIGHT,
        )
        .map_err(|error| ExampleError(error.to_string()))?;
    let mut gpu_levels_pixels = Vec::new();
    while !gpu_levels_backend
        .poll_readback_into(&mut gpu_levels_readback, &mut gpu_levels_pixels)
        .map_err(|error| ExampleError(error.to_string()))?
    {
        std::thread::yield_now();
    }
    while gpu_levels_backend
        .poll_submission(&mut gpu_levels_submission)
        .map_err(|error| ExampleError(error.to_string()))?
        != SubmissionStatus::Ready
    {
        std::thread::yield_now();
    }
    write_png(
        &output,
        "gpu-auto-levels",
        &gpu_levels_pixels,
        WIDTH,
        HEIGHT,
    )?;
    let percentiles = PercentileRange::new(0.01, 0.99)?;
    let levels = AutoLevelsConfig {
        percentiles,
        alpha: HistogramAlphaPolicy::IncludeAll,
    };
    write_png(
        &output,
        "equalize-brightness",
        &equalize_brightness_rgba8(&input, WIDTH, HEIGHT, HistogramAlphaPolicy::IncludeAll)?,
        WIDTH,
        HEIGHT,
    )?;
    write_png(
        &output,
        "equalize-rgb",
        &equalize_rgb_rgba8(&input, WIDTH, HEIGHT, HistogramAlphaPolicy::IncludeAll)?,
        WIDTH,
        HEIGHT,
    )?;
    write_png(
        &output,
        "auto-levels",
        &auto_levels_rgba8(&input, WIDTH, HEIGHT, levels)?,
        WIDTH,
        HEIGHT,
    )?;
    write_png(
        &output,
        "auto-contrast",
        &auto_contrast_rgba8(
            &input,
            WIDTH,
            HEIGHT,
            percentiles,
            HistogramAlphaPolicy::IncludeAll,
        )?,
        WIDTH,
        HEIGHT,
    )?;
    write_png(
        &output,
        "aligned-brightness",
        &align_brightness_rgba8(
            &input,
            WIDTH,
            HEIGHT,
            0.5,
            HistogramDomain::Encoded,
            HistogramAlphaPolicy::IncludeAll,
        )?,
        WIDTH,
        HEIGHT,
    )?;

    let mask = watershed_mask(32, 20);
    let mut markers = vec![0_u32; (32 * 20) as usize];
    markers[8 * 32 + 8] = 1;
    markers[11 * 32 + 23] = 2;
    let watershed = binary_watershed(
        &mask,
        &markers,
        32,
        20,
        BinaryWatershedOptions::new(64, WatershedConnectivity::Eight)?,
    )?;
    let labels = watershed
        .labels
        .iter()
        .flat_map(|label| match label {
            BinaryWatershedLabel::Background => [0, 0, 0, 255],
            BinaryWatershedLabel::Basin(1) => [255, 64, 32, 255],
            BinaryWatershedLabel::Basin(_) => [32, 128, 255, 255],
            BinaryWatershedLabel::Boundary => [255, 255, 255, 255],
            BinaryWatershedLabel::Unreached => [96, 96, 96, 255],
        })
        .collect::<Vec<_>>();
    write_png(&output, "watershed-labels", &labels, 32, 20)?;
    fs::write(
        output.join("watershed.txt"),
        format!(
            "iterations={} converged={}\n",
            watershed.iterations, watershed.converged
        ),
    )
    .map_err(|error| error.to_string())?;
    println!(
        "wrote classic processing showcase outputs to {}",
        output.display()
    );
    Ok(())
}

fn write_png(
    root: &Path,
    name: &str,
    pixels: &[u8],
    width: u32,
    height: u32,
) -> Result<(), String> {
    let image = ImageBuffer::rgba8(
        width,
        height,
        pixels.to_vec(),
        ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
    )
    .map_err(|error| error.to_string())?;
    let frame = FrameEnvelope::new(0, 0.0, FramePayload::Packed(image))
        .map_err(|error| error.to_string())?;
    let mut writer = FrameWriter::open(Output::Sequence {
        pattern: root.join(format!("{name}-%03d.png")),
        format: SequenceFormat::Png,
        frame_rate: FrameRate::new(1, 1).map_err(|error| error.to_string())?,
        start_number: 1,
    })
    .map_err(|error| error.to_string())?;
    writer
        .write_envelope(&frame)
        .map_err(|error| error.to_string())?;
    writer.finish().map_err(|error| error.to_string())
}

fn fixture(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let checker = ((x / 24 + y / 24) % 2) as u8;
            pixels.extend_from_slice(&[
                (x * 255 / (width - 1)) as u8,
                (y * 255 / (height - 1)) as u8,
                48 + checker * 120,
                255,
            ]);
        }
    }
    pixels
}

fn watershed_mask(width: u32, height: u32) -> Vec<u8> {
    (0..height)
        .flat_map(|y| {
            (0..width).map(move |x| {
                let left =
                    (i32::from(x as u16) - 8).pow(2) + (i32::from(y as u16) - 10).pow(2) < 64;
                let right =
                    (i32::from(x as u16) - 23).pow(2) + (i32::from(y as u16) - 10).pow(2) < 64;
                u8::from(left || right)
            })
        })
        .collect()
}
