use motionforge::algorithms::{
    ObjectMarkerOutOfCoreCleanupShape, ObjectMarkerOutOfCoreMaskConfig,
    ObjectMarkerOutOfCoreMaskOptions, ObjectMarkerOutOfCoreMaskPageSink,
    ObjectMarkerOutOfCoreMaskPageSource, ObjectMarkerOutOfCoreMaskPlan,
    ObjectMarkerOutOfCorePageOrder, ObjectMaskChannel,
};
use motionforge::prelude::PixelFormat;
use std::io;

const WIDTH: usize = 33;
const HEIGHT: usize = 17;
const PAGE_WIDTH: usize = 16;
const PAGE_HEIGHT: usize = 16;
const THRESHOLD: u8 = 128;

struct RawSource {
    width: usize,
    height: usize,
    format: PixelFormat,
    bytes: Vec<u8>,
    reads: Vec<u64>,
}

impl ObjectMarkerOutOfCoreMaskPageSource for RawSource {
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        destination: &mut [u8],
    ) -> io::Result<usize> {
        assert!(origin[0] + extent[0] <= self.width as u32);
        assert!(origin[1] + extent[1] <= self.height as u32);
        self.reads.push(page_index);
        let bytes_per_pixel = self.format.bytes_per_texel();
        for y in 0..extent[1] {
            for x in 0..extent[0] {
                let global = (origin[1] + y) as usize * self.width + (origin[0] + x) as usize;
                let local = y as usize * extent[0] as usize + x as usize;
                let source_start = global * bytes_per_pixel;
                let destination_start = local * bytes_per_pixel;
                destination[destination_start..destination_start + bytes_per_pixel]
                    .copy_from_slice(&self.bytes[source_start..source_start + bytes_per_pixel]);
            }
        }
        Ok(destination.len())
    }
}

struct IncompleteRawSource {
    format: PixelFormat,
}

impl ObjectMarkerOutOfCoreMaskPageSource for IncompleteRawSource {
    fn read_page(
        &mut self,
        _page_index: u64,
        _origin: [u32; 2],
        extent: [u32; 2],
        _destination: &mut [u8],
    ) -> io::Result<usize> {
        let actual_bytes = (extent[0] * extent[1]) as usize * self.format.bytes_per_texel() - 1;
        Ok(actual_bytes)
    }
}

#[derive(Default)]
struct MaskSink {
    begins: usize,
    commits: usize,
    aborts: usize,
    pages: Vec<u64>,
    staged: Option<Vec<u8>>,
    published: Option<Vec<u8>>,
    fail_abort: bool,
    width: usize,
}

impl ObjectMarkerOutOfCoreMaskPageSink for MaskSink {
    fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
        self.begins += 1;
        self.width = extent[0] as usize;
        self.staged = Some(vec![u8::MAX; (extent[0] * extent[1]) as usize]);
        Ok(())
    }

    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        mask: &[u8],
    ) -> io::Result<()> {
        self.pages.push(page_index);
        let staged = self.staged.as_mut().unwrap();
        for y in 0..extent[1] {
            for x in 0..extent[0] {
                let global = (origin[1] + y) as usize * self.width + (origin[0] + x) as usize;
                let local = y as usize * extent[0] as usize + x as usize;
                staged[global] = mask[local];
            }
        }
        Ok(())
    }

    fn commit(&mut self) -> io::Result<()> {
        self.commits += 1;
        self.published = self.staged.take();
        Ok(())
    }

    fn abort(&mut self) -> io::Result<()> {
        self.aborts += 1;
        self.staged = None;
        if self.fail_abort {
            Err(io::Error::other("injected abort failure"))
        } else {
            Ok(())
        }
    }
}

fn scratch_directory() -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_DIRECTORY: AtomicU64 = AtomicU64::new(0);
    let unique = NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "motionforge-object-mask-ooc-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir(&path).unwrap();
    path
}

fn source_fixture(format: PixelFormat) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(WIDTH * HEIGHT * format.bytes_per_texel());
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let mut rgb = [0.0_f32; 3];
            if (4..29).contains(&x) && (3..14).contains(&y) {
                rgb = [1.0; 3];
            }
            if (x + 3 * y) % 31 == 0 {
                rgb = [1.0, 0.0, 0.0];
            } else if (2 * x + y) % 37 == 0 {
                rgb = [0.0, 1.0, 0.0];
            } else if (x + y) % 19 == 0 {
                rgb = [
                    f32::from(THRESHOLD - 1) / 255.0,
                    f32::from(THRESHOLD - 1) / 255.0,
                    f32::from(THRESHOLD - 1) / 255.0,
                ];
            }
            if matches!(format, PixelFormat::Rgba16Float | PixelFormat::Rgba32Float)
                && (x, y) == (10, 8)
            {
                rgb = [1.5, -0.5, 0.3];
            }
            let alpha = if (x + y) % 2 == 0 { 0.0 } else { 1.0 };
            append_pixel(format, [rgb[0], rgb[1], rgb[2], alpha], &mut bytes);
        }
    }
    bytes
}

fn append_pixel(format: PixelFormat, pixel: [f32; 4], bytes: &mut Vec<u8>) {
    match format {
        PixelFormat::Rgba8 => {
            for channel in pixel {
                bytes.push((channel.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
        PixelFormat::Rgba16 => {
            for channel in pixel {
                let value = (channel.clamp(0.0, 1.0) * 65535.0).round() as u16;
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        PixelFormat::Rgba16Float => {
            for channel in pixel {
                bytes.extend_from_slice(&f32_to_f16_bits(channel).to_le_bytes());
            }
        }
        PixelFormat::Rgba32Float => {
            for channel in pixel {
                bytes.extend_from_slice(&channel.to_le_bytes());
            }
        }
        PixelFormat::R16Float | PixelFormat::R32Float => {
            panic!("scalar formats are not RGBA object-marker fixtures")
        }
    }
}

fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    if exponent <= 0 {
        if exponent < -10 {
            return sign;
        }
        let significand = mantissa | 0x80_0000;
        let shift = (14 - exponent) as u32;
        let rounded = (significand + (1 << (shift - 1))) >> shift;
        return sign | rounded as u16;
    }
    if exponent >= 31 {
        return sign | 0x7c00;
    }
    let rounded_mantissa = mantissa + 0x1000;
    if rounded_mantissa & 0x80_0000 != 0 {
        let next_exponent = exponent + 1;
        if next_exponent >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((next_exponent as u16) << 10);
    }
    sign | ((exponent as u16) << 10) | ((rounded_mantissa >> 13) as u16)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = u32::from(bits & 0x03ff);
    let value = match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            let mut normalized = mantissa;
            let mut exponent_adjustment = 0_u32;
            while normalized & 0x0400 == 0 {
                normalized <<= 1;
                exponent_adjustment += 1;
            }
            normalized &= 0x03ff;
            sign | ((127 - 15 - exponent_adjustment) << 23) | (normalized << 13)
        }
        0x1f => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | ((u32::from(exponent) + 127 - 15) << 23) | (mantissa << 13),
    };
    f32::from_bits(value)
}

fn decode_pixel(format: PixelFormat, bytes: &[u8]) -> [f32; 4] {
    match format {
        PixelFormat::Rgba8 => std::array::from_fn(|channel| f32::from(bytes[channel]) / 255.0),
        PixelFormat::Rgba16 => std::array::from_fn(|channel| {
            let offset = channel * 2;
            let value = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
            f32::from(value) / 65535.0
        }),
        PixelFormat::Rgba16Float => std::array::from_fn(|channel| {
            let offset = channel * 2;
            f16_bits_to_f32(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]))
        }),
        PixelFormat::Rgba32Float => std::array::from_fn(|channel| {
            let offset = channel * 4;
            f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
        }),
        PixelFormat::R16Float | PixelFormat::R32Float => {
            panic!("scalar formats are not RGBA object-marker fixtures")
        }
    }
}

fn threshold_pixel(
    format: PixelFormat,
    pixel: [f32; 4],
    config: ObjectMarkerOutOfCoreMaskConfig,
) -> bool {
    let threshold = f32::from(config.threshold) / 255.0;
    let value = match config.channel {
        ObjectMaskChannel::Red => pixel[0].clamp(0.0, 1.0),
        ObjectMaskChannel::Luminance => {
            let weighted = pixel[0] * 54.0 + pixel[1] * 183.0 + pixel[2] * 19.0;
            if format == PixelFormat::Rgba8 {
                (weighted * 255.0 / 256.0 + 0.5).floor() / 255.0
            } else {
                (weighted / 256.0).clamp(0.0, 1.0)
            }
        }
    };
    value >= threshold
}

fn ellipse_row_radius(radius: i32, dy: i32) -> i32 {
    if radius == 0 {
        return 0;
    }
    let relative = dy as f32 / radius as f32;
    (radius as f32 * (1.0 - relative * relative).max(0.0).sqrt()).round() as i32
}

fn morphology_pass(
    input: &[u8],
    operation_is_erosion: bool,
    shape: ObjectMarkerOutOfCoreCleanupShape,
    radius: i32,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let mut output = vec![0; input.len()];
    for y in 0..height as i32 {
        for x in 0..width as i32 {
            let mut value = operation_is_erosion;
            for dy in -radius..=radius {
                let row_radius = match shape {
                    ObjectMarkerOutOfCoreCleanupShape::Rectangle => radius,
                    ObjectMarkerOutOfCoreCleanupShape::Ellipse => ellipse_row_radius(radius, dy),
                };
                for dx in -row_radius..=row_radius {
                    let sample_x = (x + dx).clamp(0, width as i32 - 1) as usize;
                    let sample_y = (y + dy).clamp(0, height as i32 - 1) as usize;
                    let foreground = input[sample_y * width + sample_x] != 0;
                    if operation_is_erosion {
                        value &= foreground;
                    } else {
                        value |= foreground;
                    }
                }
            }
            output[y as usize * width + x as usize] = u8::from(value);
        }
    }
    output
}

fn whole_frame_reference(
    format: PixelFormat,
    bytes: &[u8],
    config: ObjectMarkerOutOfCoreMaskConfig,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let bytes_per_pixel = format.bytes_per_texel();
    let thresholded = bytes
        .chunks_exact(bytes_per_pixel)
        .map(|pixel| u8::from(threshold_pixel(format, decode_pixel(format, pixel), config)))
        .collect::<Vec<_>>();
    let eroded = morphology_pass(
        &thresholded,
        true,
        config.cleanup_shape,
        config.cleanup_radius as i32,
        width,
        height,
    );
    morphology_pass(
        &eroded,
        false,
        config.cleanup_shape,
        config.cleanup_radius as i32,
        width,
        height,
    )
}

fn config(
    channel: ObjectMaskChannel,
    shape: ObjectMarkerOutOfCoreCleanupShape,
    radius: u32,
) -> ObjectMarkerOutOfCoreMaskConfig {
    ObjectMarkerOutOfCoreMaskConfig {
        threshold: THRESHOLD,
        channel,
        cleanup_shape: shape,
        cleanup_radius: radius,
    }
}

#[test]
fn ellipse_radius_one_zero_width_rows_preserve_page_and_image_edges() {
    let width = WIDTH;
    let height = HEIGHT;
    let format = PixelFormat::Rgba8;
    let config = config(
        ObjectMaskChannel::Red,
        ObjectMarkerOutOfCoreCleanupShape::Ellipse,
        1,
    );
    let mut bytes = Vec::with_capacity(width * height * format.bytes_per_texel());
    for y in 0..height {
        for x in 0..width {
            let foreground = x == 0
                || x == width - 1
                || x == PAGE_WIDTH - 1
                || x == PAGE_WIDTH
                || y == 0
                || y == height - 1
                || y == PAGE_HEIGHT - 1
                || y == PAGE_HEIGHT
                || (x * 11 + y * 7) % 23 == 0;
            let value = if foreground { 255 } else { 0 };
            bytes.extend_from_slice(&[value, 0, 0, 255]);
        }
    }
    let expected = whole_frame_reference(format, &bytes, config, width, height);
    let plan = ObjectMarkerOutOfCoreMaskPlan::new(
        width as u32,
        height as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
        format,
        config,
    )
    .unwrap();

    for page_order in [
        ObjectMarkerOutOfCorePageOrder::RowMajor,
        ObjectMarkerOutOfCorePageOrder::Reverse,
    ] {
        let scratch = scratch_directory();
        let options = ObjectMarkerOutOfCoreMaskOptions {
            scratch_directory: scratch.clone(),
            maximum_scratch_bytes: plan.scratch_bytes(),
            maximum_page_working_bytes: plan.maximum_page_working_bytes(),
            page_order,
        };
        let mut source = RawSource {
            width,
            height,
            format,
            bytes: bytes.clone(),
            reads: Vec::new(),
        };
        let mut sink = MaskSink::default();
        plan.execute(&mut source, &mut sink, &options, |_| false)
            .unwrap();

        assert_eq!(sink.pages, [0, 1, 2, 3, 4, 5]);
        assert_eq!((sink.begins, sink.commits, sink.aborts), (1, 1, 0));
        assert_eq!(sink.published.unwrap(), expected);
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
        std::fs::remove_dir(scratch).unwrap();
    }
}

#[test]
fn raw_rgba_pages_match_independent_threshold_and_opening_reference() {
    let cases = [
        (
            PixelFormat::Rgba8,
            config(
                ObjectMaskChannel::Luminance,
                ObjectMarkerOutOfCoreCleanupShape::Ellipse,
                2,
            ),
        ),
        (
            PixelFormat::Rgba8,
            config(
                ObjectMaskChannel::Red,
                ObjectMarkerOutOfCoreCleanupShape::Rectangle,
                1,
            ),
        ),
        (
            PixelFormat::Rgba16,
            config(
                ObjectMaskChannel::Luminance,
                ObjectMarkerOutOfCoreCleanupShape::Rectangle,
                2,
            ),
        ),
        (
            PixelFormat::Rgba16,
            config(
                ObjectMaskChannel::Red,
                ObjectMarkerOutOfCoreCleanupShape::Ellipse,
                1,
            ),
        ),
        (
            PixelFormat::Rgba16Float,
            config(
                ObjectMaskChannel::Luminance,
                ObjectMarkerOutOfCoreCleanupShape::Ellipse,
                2,
            ),
        ),
        (
            PixelFormat::Rgba16Float,
            config(
                ObjectMaskChannel::Red,
                ObjectMarkerOutOfCoreCleanupShape::Rectangle,
                1,
            ),
        ),
        (
            PixelFormat::Rgba32Float,
            config(
                ObjectMaskChannel::Luminance,
                ObjectMarkerOutOfCoreCleanupShape::Rectangle,
                2,
            ),
        ),
        (
            PixelFormat::Rgba32Float,
            config(
                ObjectMaskChannel::Red,
                ObjectMarkerOutOfCoreCleanupShape::Ellipse,
                1,
            ),
        ),
    ];

    for (case_index, (format, config)) in cases.into_iter().enumerate() {
        let bytes = source_fixture(format);
        if matches!(format, PixelFormat::Rgba16Float | PixelFormat::Rgba32Float) {
            let offset = (8 * WIDTH + 10) * format.bytes_per_texel();
            let sample = decode_pixel(format, &bytes[offset..offset + format.bytes_per_texel()]);
            assert!(sample[0] > 1.0 && sample[1] < 0.0);
        }
        let expected = whole_frame_reference(format, &bytes, config, WIDTH, HEIGHT);
        assert!(
            expected.contains(&0),
            "fixture must retain background for case {case_index}, {format:?}"
        );
        assert!(
            expected.contains(&1),
            "fixture must retain foreground for case {case_index}, {format:?}"
        );
        let plan = ObjectMarkerOutOfCoreMaskPlan::new(
            WIDTH as u32,
            HEIGHT as u32,
            PAGE_WIDTH as u32,
            PAGE_HEIGHT as u32,
            format,
            config,
        )
        .unwrap();
        assert_eq!(plan.page_count(), 6);
        assert_eq!(plan.scratch_bytes(), 2 * (WIDTH * HEIGHT) as u64);

        for page_order in [
            ObjectMarkerOutOfCorePageOrder::RowMajor,
            ObjectMarkerOutOfCorePageOrder::Reverse,
        ] {
            let scratch = scratch_directory();
            let options = ObjectMarkerOutOfCoreMaskOptions {
                scratch_directory: scratch.clone(),
                maximum_scratch_bytes: plan.scratch_bytes(),
                maximum_page_working_bytes: plan.maximum_page_working_bytes(),
                page_order,
            };
            let mut source = RawSource {
                width: WIDTH,
                height: HEIGHT,
                format,
                bytes: bytes.clone(),
                reads: Vec::new(),
            };
            let mut sink = MaskSink::default();
            let report = plan
                .execute(&mut source, &mut sink, &options, |_| false)
                .unwrap_or_else(|error| {
                    panic!("case {case_index}, {format:?}, {config:?}: {error}")
                });

            assert_eq!(report.page_count, 6, "case {case_index}");
            assert_eq!(report.peak_scratch_bytes, plan.scratch_bytes());
            assert_eq!(
                report.peak_page_working_bytes,
                plan.maximum_page_working_bytes()
            );
            assert_eq!(source.reads.len(), 6, "each raw source page is read once");
            assert_eq!(
                source.reads,
                match page_order {
                    ObjectMarkerOutOfCorePageOrder::RowMajor => vec![0, 1, 2, 3, 4, 5],
                    ObjectMarkerOutOfCorePageOrder::Reverse => vec![5, 4, 3, 2, 1, 0],
                },
                "case {case_index} source order"
            );
            assert_eq!(sink.pages, [0, 1, 2, 3, 4, 5], "row-major output pages");
            assert_eq!((sink.begins, sink.commits, sink.aborts), (1, 1, 0));
            assert!(sink.staged.is_none());
            let actual = sink.published.unwrap();
            assert!(actual.iter().all(|sample| *sample <= 1));
            assert_eq!(actual, expected, "case {case_index}: {format:?} {config:?}");
            assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
            std::fs::remove_dir(scratch).unwrap();
        }
    }
}

#[test]
fn maximum_rectangle_radius_matches_clamped_whole_frame_reference() {
    let width = 7;
    let height = 5;
    let format = PixelFormat::Rgba8;
    let mut bytes = Vec::with_capacity(width * height * format.bytes_per_texel());
    for y in 0..height {
        for x in 0..width {
            let red = if (x + 2 * y) % 5 < 3 { 255.0 } else { 0.0 };
            append_pixel(format, [red / 255.0, 0.0, 0.0, 1.0], &mut bytes);
        }
    }
    let config = config(
        ObjectMaskChannel::Red,
        ObjectMarkerOutOfCoreCleanupShape::Rectangle,
        250,
    );
    let expected = whole_frame_reference(format, &bytes, config, width, height);
    let plan =
        ObjectMarkerOutOfCoreMaskPlan::new(width as u32, height as u32, 3, 2, format, config)
            .unwrap();
    let scratch = scratch_directory();
    let options = ObjectMarkerOutOfCoreMaskOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        page_order: ObjectMarkerOutOfCorePageOrder::Reverse,
    };
    let mut source = RawSource {
        width,
        height,
        format,
        bytes,
        reads: Vec::new(),
    };
    let mut sink = MaskSink::default();

    plan.execute(&mut source, &mut sink, &options, |_| false)
        .unwrap();
    assert_eq!(sink.published.unwrap(), expected);
    assert_eq!(sink.pages, (0..9).collect::<Vec<_>>());
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn rgba8_luminance_rounding_matches_shader_float_order_at_ties() {
    let format = PixelFormat::Rgba8;
    let bytes = vec![0, 1, 51, 255];
    let config = ObjectMarkerOutOfCoreMaskConfig {
        threshold: 5,
        channel: ObjectMaskChannel::Luminance,
        cleanup_shape: ObjectMarkerOutOfCoreCleanupShape::Rectangle,
        cleanup_radius: 1,
    };
    let expected = whole_frame_reference(format, &bytes, config, 1, 1);
    assert_eq!(expected, [0]);
    let plan = ObjectMarkerOutOfCoreMaskPlan::new(1, 1, 1, 1, format, config).unwrap();
    let scratch = scratch_directory();
    let options = ObjectMarkerOutOfCoreMaskOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
    };
    let mut source = RawSource {
        width: 1,
        height: 1,
        format,
        bytes,
        reads: Vec::new(),
    };
    let mut sink = MaskSink::default();

    plan.execute(&mut source, &mut sink, &options, |_| false)
        .unwrap();
    assert_eq!(sink.published.unwrap(), expected);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn raw_rgba_page_budgets_reject_before_source_or_sink_activity() {
    let format = PixelFormat::Rgba32Float;
    let config = config(
        ObjectMaskChannel::Luminance,
        ObjectMarkerOutOfCoreCleanupShape::Ellipse,
        2,
    );
    let plan = ObjectMarkerOutOfCoreMaskPlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
        format,
        config,
    )
    .unwrap();
    let bytes = source_fixture(format);

    for (maximum_scratch_bytes, maximum_page_working_bytes) in [
        (plan.scratch_bytes() - 1, plan.maximum_page_working_bytes()),
        (plan.scratch_bytes(), plan.maximum_page_working_bytes() - 1),
    ] {
        let scratch = scratch_directory();
        let options = ObjectMarkerOutOfCoreMaskOptions {
            scratch_directory: scratch.clone(),
            maximum_scratch_bytes,
            maximum_page_working_bytes,
            page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
        };
        let mut source = RawSource {
            width: WIDTH,
            height: HEIGHT,
            format,
            bytes: bytes.clone(),
            reads: Vec::new(),
        };
        let mut sink = MaskSink::default();

        assert!(
            plan.execute(&mut source, &mut sink, &options, |_| false)
                .is_err()
        );
        assert!(
            source.reads.is_empty(),
            "quota rejection must precede source reads"
        );
        assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
        assert!(sink.published.is_none());
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
        std::fs::remove_dir(scratch).unwrap();
    }
}

#[test]
fn incomplete_raw_page_is_rejected_before_sink_begin() {
    let format = PixelFormat::Rgba32Float;
    let config = config(
        ObjectMaskChannel::Luminance,
        ObjectMarkerOutOfCoreCleanupShape::Rectangle,
        1,
    );
    let plan = ObjectMarkerOutOfCoreMaskPlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
        format,
        config,
    )
    .unwrap();
    let scratch = scratch_directory();
    let options = ObjectMarkerOutOfCoreMaskOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
    };
    let mut source = IncompleteRawSource { format };
    let mut sink = MaskSink::default();

    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(motionforge::algorithms::ObjectMarkerOutOfCoreMaskError::IncompletePage {
            page_index: 0,
            expected_bytes,
            actual_bytes,
        }) if expected_bytes == PAGE_WIDTH * PAGE_HEIGHT * format.bytes_per_texel()
            && actual_bytes + 1 == expected_bytes
    ));
    assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn cancellation_aborts_only_after_sink_transaction_begins() {
    use motionforge::algorithms::ObjectMarkerOutOfCoreMaskPhase as Phase;

    let format = PixelFormat::Rgba8;
    let config = config(
        ObjectMaskChannel::Luminance,
        ObjectMarkerOutOfCoreCleanupShape::Rectangle,
        1,
    );
    let plan = ObjectMarkerOutOfCoreMaskPlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
        format,
        config,
    )
    .unwrap();
    let bytes = source_fixture(format);

    for (target, phase) in [
        (Phase::ReadThresholdPages, Phase::ReadThresholdPages),
        (Phase::ErodePages, Phase::ErodePages),
        (Phase::DilatePages, Phase::DilatePages),
        (Phase::EmitPages, Phase::EmitPages),
    ] {
        let scratch = scratch_directory();
        let options = ObjectMarkerOutOfCoreMaskOptions {
            scratch_directory: scratch.clone(),
            maximum_scratch_bytes: plan.scratch_bytes(),
            maximum_page_working_bytes: plan.maximum_page_working_bytes(),
            page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
        };
        let mut source = RawSource {
            width: WIDTH,
            height: HEIGHT,
            format,
            bytes: bytes.clone(),
            reads: Vec::new(),
        };
        let mut sink = MaskSink::default();
        assert!(matches!(
            plan.execute(&mut source, &mut sink, &options, |current| current == target),
            Err(motionforge::algorithms::ObjectMarkerOutOfCoreMaskError::Cancelled {
                phase: actual
            }) if actual == phase
        ));
        assert_eq!(sink.begins, usize::from(target == Phase::EmitPages));
        assert_eq!(sink.aborts, usize::from(target == Phase::EmitPages));
        assert_eq!(sink.commits, 0);
        assert!(sink.published.is_none());
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
        std::fs::remove_dir(scratch).unwrap();
    }
}

#[test]
fn abort_failure_preserves_the_primary_sink_error() {
    let format = PixelFormat::Rgba8;
    let config = config(
        ObjectMaskChannel::Red,
        ObjectMarkerOutOfCoreCleanupShape::Ellipse,
        1,
    );
    let plan = ObjectMarkerOutOfCoreMaskPlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
        format,
        config,
    )
    .unwrap();
    let scratch = scratch_directory();
    let options = ObjectMarkerOutOfCoreMaskOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
    };
    let bytes = source_fixture(format);
    let mut source = RawSource {
        width: WIDTH,
        height: HEIGHT,
        format,
        bytes,
        reads: Vec::new(),
    };
    let mut sink = MaskSink {
        fail_abort: true,
        ..MaskSink::default()
    };

    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |phase| {
            phase == motionforge::algorithms::ObjectMarkerOutOfCoreMaskPhase::EmitPages
        }),
        Err(motionforge::algorithms::ObjectMarkerOutOfCoreMaskError::AbortFailed {
            failure,
            ..
        }) if matches!(
            *failure,
            motionforge::algorithms::ObjectMarkerOutOfCoreMaskError::Cancelled {
                phase: motionforge::algorithms::ObjectMarkerOutOfCoreMaskPhase::EmitPages
            }
        )
    ));
    assert_eq!((sink.begins, sink.commits, sink.aborts), (1, 0, 1));
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}
