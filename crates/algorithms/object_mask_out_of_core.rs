//! File-backed thresholding and binary opening for page-supplied RGBA images.

use super::object_marker_out_of_core::ObjectMarkerOutOfCorePageOrder;
use super::scratch_io::{ScratchIoByteCounts, create_counted_scratch_file};
use crate::ObjectMaskChannel;
use fluxen_core::PixelFormat;
use std::{
    error::Error,
    fmt,
    fs::{self, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const MAX_CLEANUP_RADIUS: u32 = 255;

/// Structuring-element shape for the binary cleanup opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerOutOfCoreCleanupShape {
    /// Complete square neighborhood.
    Rectangle,
    /// Rounded elliptical neighborhood matching Object Marker morphology WGSL.
    Ellipse,
}

/// Threshold and binary-opening settings for page-supplied RGBA input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreMaskConfig {
    /// Threshold in the 8-bit Object Marker range.
    pub threshold: u8,
    /// Selects red only or the encoded luminance of RGB.
    pub channel: ObjectMaskChannel,
    /// Shape of the binary opening neighborhood.
    pub cleanup_shape: ObjectMarkerOutOfCoreCleanupShape,
    /// Square neighborhood radius. Zero makes opening an identity operation.
    pub cleanup_radius: u32,
}

/// Payload category rejected by mask-preprocessing preflight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerOutOfCoreMaskBudgetKind {
    /// Peak logical temporary-file payload.
    ScratchPayload,
    /// Peak accounted resident page-working payload.
    PageWorkingSet,
}

/// Processing phase surfaced to cancellation callbacks and typed failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerOutOfCoreMaskPhase {
    /// Raw RGBA pages are read and thresholded.
    ReadThresholdPages,
    /// Erosion pages are computed.
    ErodePages,
    /// Dilation pages are computed.
    DilatePages,
    /// Final normalized mask pages are emitted.
    EmitPages,
}

/// Typed error returned by a raw page-supplied mask execution.
#[derive(Debug)]
pub enum ObjectMarkerOutOfCoreMaskError {
    /// Image and page extents must be nonzero.
    InvalidExtent,
    /// Pixel count exceeds the nonzero u32 Object Marker label domain.
    ExtentOverflow,
    /// Cleanup radius exceeds the supported morphology radius.
    InvalidCleanupRadius {
        /// Requested radius in pixels.
        radius: u32,
        /// Largest supported value.
        maximum: u32,
    },
    /// Checked payload arithmetic overflowed.
    SizeOverflow,
    /// Caller quota is smaller than the planned peak payload.
    BudgetExceeded {
        /// Rejected payload category.
        kind: ObjectMarkerOutOfCoreMaskBudgetKind,
        /// Required logical bytes.
        required_bytes: u64,
        /// Caller-provided quota.
        maximum_bytes: u64,
    },
    /// The configured scratch directory is not an existing directory.
    InvalidScratchDirectory,
    /// Temporary-file creation, access, or cleanup failed.
    ScratchIo(io::Error),
    /// A source page failed to load.
    SourceIo {
        /// Index of the source page that failed to load.
        page_index: u64,
        /// Underlying I/O error.
        source: io::Error,
    },
    /// A source reported fewer or more initialized bytes than requested.
    IncompletePage {
        /// Source page index.
        page_index: u64,
        /// Exact required byte count.
        expected_bytes: usize,
        /// Number of bytes reported as initialized.
        actual_bytes: usize,
    },
    /// A floating-point RGB sample is not finite.
    NonFiniteSample {
        /// Source page index.
        page_index: u64,
        /// Pixel offset within the page.
        pixel_index: usize,
        /// RGB channel index.
        channel_index: usize,
        /// Rejected decoded sample.
        value: f32,
    },
    /// A sink operation failed.
    SinkIo {
        /// Processing phase.
        phase: ObjectMarkerOutOfCoreMaskPhase,
        /// Output page index, if the operation was page-specific.
        page_index: Option<u64>,
        /// Underlying sink error.
        source: io::Error,
    },
    /// Cancellation was observed during the named phase.
    Cancelled {
        /// Processing phase in which the operation failed or was cancelled.
        phase: ObjectMarkerOutOfCoreMaskPhase,
    },
    /// A page buffer could not be allocated.
    AllocationFailure,
    /// A primary failure and scratch cleanup failure both occurred.
    CleanupFailed {
        /// Primary failure.
        failure: Box<Self>,
        /// Cleanup failure.
        cleanup: io::Error,
    },
    /// Sink abort failed after the primary operation failed.
    AbortFailed {
        /// Primary failure.
        failure: Box<Self>,
        /// Sink abort failure.
        abort: io::Error,
    },
}

impl fmt::Display for ObjectMarkerOutOfCoreMaskError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidExtent => formatter.write_str("image and page extents must be nonzero"),
            Self::ExtentOverflow => {
                formatter.write_str("image exceeds the u32 Object Marker label domain")
            }
            Self::InvalidCleanupRadius { radius, maximum } => {
                write!(formatter, "cleanup radius {radius} exceeds {maximum}")
            }
            Self::SizeOverflow => {
                formatter.write_str("mask-preprocessing size calculation overflowed")
            }
            Self::BudgetExceeded {
                kind,
                required_bytes,
                maximum_bytes,
            } => write!(
                formatter,
                "mask preprocessing {kind:?} requires {required_bytes} bytes; quota is {maximum_bytes}"
            ),
            Self::InvalidScratchDirectory => {
                formatter.write_str("scratch directory is not an existing directory")
            }
            Self::ScratchIo(error) => write!(formatter, "mask-preprocessing scratch I/O: {error}"),
            Self::SourceIo { page_index, source } => {
                write!(formatter, "source page {page_index}: {source}")
            }
            Self::IncompletePage {
                page_index,
                expected_bytes,
                actual_bytes,
            } => write!(
                formatter,
                "source page {page_index} initialized {actual_bytes} bytes; expected {expected_bytes}"
            ),
            Self::NonFiniteSample {
                page_index,
                pixel_index,
                channel_index,
                value,
            } => write!(
                formatter,
                "source page {page_index} pixel {pixel_index} channel {channel_index} is non-finite: {value}"
            ),
            Self::SinkIo {
                phase,
                page_index,
                source,
            } => {
                write!(formatter, "sink {phase:?} page {page_index:?}: {source}")
            }
            Self::Cancelled { phase } => {
                write!(formatter, "mask preprocessing cancelled during {phase:?}")
            }
            Self::AllocationFailure => {
                formatter.write_str("mask-preprocessing page allocation failed")
            }
            Self::CleanupFailed { failure, cleanup } => write!(
                formatter,
                "mask preprocessing failed ({failure}) and scratch cleanup failed: {cleanup}"
            ),
            Self::AbortFailed { failure, abort } => write!(
                formatter,
                "mask preprocessing failed ({failure}) and sink abort failed: {abort}"
            ),
        }
    }
}

impl Error for ObjectMarkerOutOfCoreMaskError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::ScratchIo(error)
            | Self::SourceIo { source: error, .. }
            | Self::SinkIo { source: error, .. } => Some(error),
            Self::CleanupFailed { failure, .. } | Self::AbortFailed { failure, .. } => {
                Some(failure.as_ref())
            }
            _ => None,
        }
    }
}

/// Source of tightly packed raw RGBA pages.
pub trait ObjectMarkerOutOfCoreMaskPageSource {
    /// Reads one page and returns the number of initialized destination bytes.
    ///
    /// The destination is synchronous and has exactly one packed source page's byte length.
    /// Implementations must not retain it. Returning a byte count other than its full length is a
    /// typed incomplete-page error.
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        destination: &mut [u8],
    ) -> io::Result<usize>;
}

/// Transactional consumer of normalized binary foreground pages.
pub trait ObjectMarkerOutOfCoreMaskPageSink {
    /// Begins an unpublished output transaction.
    fn begin(&mut self, extent: [u32; 2], page_count: u64) -> io::Result<()>;
    /// Consumes one tightly packed page containing only zero or one.
    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        mask: &[u8],
    ) -> io::Result<()>;
    /// Atomically publishes all staged output pages.
    fn commit(&mut self) -> io::Result<()>;
    /// Discards all staged output pages after a failure.
    fn abort(&mut self) -> io::Result<()>;
}

/// Caller-owned quotas, scratch directory, and page visitation order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreMaskOptions {
    /// Existing directory in which private temporary files may be created.
    pub scratch_directory: PathBuf,
    /// Maximum simultaneous logical scratch-file payload.
    pub maximum_scratch_bytes: u64,
    /// Maximum accounted resident page-working payload.
    pub maximum_page_working_bytes: u64,
    /// Input visitation order. Output pages are always row-major.
    pub page_order: ObjectMarkerOutOfCorePageOrder,
}

/// Successful mask-preprocessing payload accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreMaskReport {
    /// Number of input and output pages.
    pub page_count: u64,
    /// Peak logical temporary-file payload.
    pub peak_scratch_bytes: u64,
    /// Peak accounted resident page-working payload.
    pub peak_page_working_bytes: u64,
}

/// Checked scratch and page-working plan for threshold plus binary opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreMaskPlan {
    width: u32,
    height: u32,
    page_width: u32,
    page_height: u32,
    format: PixelFormat,
    config: ObjectMarkerOutOfCoreMaskConfig,
    page_count: u64,
    maximum_page_pixels: u64,
    maximum_halo_pixels: u64,
    maximum_halo_width: u64,
    scratch_bytes: u64,
    maximum_page_working_bytes: u64,
}

impl ObjectMarkerOutOfCoreMaskPlan {
    /// Creates a checked plan for raw-page thresholding and binary opening.
    pub fn new(
        width: u32,
        height: u32,
        page_width: u32,
        page_height: u32,
        format: PixelFormat,
        config: ObjectMarkerOutOfCoreMaskConfig,
    ) -> Result<Self, ObjectMarkerOutOfCoreMaskError> {
        if width == 0 || height == 0 || page_width == 0 || page_height == 0 {
            return Err(ObjectMarkerOutOfCoreMaskError::InvalidExtent);
        }
        if config.cleanup_radius > MAX_CLEANUP_RADIUS {
            return Err(ObjectMarkerOutOfCoreMaskError::InvalidCleanupRadius {
                radius: config.cleanup_radius,
                maximum: MAX_CLEANUP_RADIUS,
            });
        }
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or(ObjectMarkerOutOfCoreMaskError::ExtentOverflow)?;
        if pixels > u64::from(u32::MAX) {
            return Err(ObjectMarkerOutOfCoreMaskError::ExtentOverflow);
        }
        let page_width = width.min(page_width);
        let page_height = height.min(page_height);
        let page_count = u64::from(width.div_ceil(page_width))
            .checked_mul(u64::from(height.div_ceil(page_height)))
            .ok_or(ObjectMarkerOutOfCoreMaskError::SizeOverflow)?;
        let maximum_page_pixels = u64::from(page_width)
            .checked_mul(u64::from(page_height))
            .ok_or(ObjectMarkerOutOfCoreMaskError::SizeOverflow)?;
        let radius = u64::from(config.cleanup_radius);
        let halo_width = u64::from(width).min(
            u64::from(page_width)
                .checked_add(
                    radius
                        .checked_mul(2)
                        .ok_or(ObjectMarkerOutOfCoreMaskError::SizeOverflow)?,
                )
                .ok_or(ObjectMarkerOutOfCoreMaskError::SizeOverflow)?,
        );
        let halo_height = u64::from(height).min(
            u64::from(page_height)
                .checked_add(
                    radius
                        .checked_mul(2)
                        .ok_or(ObjectMarkerOutOfCoreMaskError::SizeOverflow)?,
                )
                .ok_or(ObjectMarkerOutOfCoreMaskError::SizeOverflow)?,
        );
        let maximum_halo_pixels = halo_width
            .checked_mul(halo_height)
            .ok_or(ObjectMarkerOutOfCoreMaskError::SizeOverflow)?;
        let scratch_bytes = pixels
            .checked_mul(2)
            .ok_or(ObjectMarkerOutOfCoreMaskError::SizeOverflow)?;
        let sample_bytes = maximum_page_pixels
            .checked_mul(
                u64::try_from(format.bytes_per_texel())
                    .map_err(|_| ObjectMarkerOutOfCoreMaskError::SizeOverflow)?,
            )
            .and_then(|bytes| bytes.checked_add(maximum_page_pixels))
            .ok_or(ObjectMarkerOutOfCoreMaskError::SizeOverflow)?;
        let morphology_bytes = maximum_halo_pixels
            .checked_add(maximum_page_pixels)
            .ok_or(ObjectMarkerOutOfCoreMaskError::SizeOverflow)?;
        let prefix_bytes = halo_width
            .checked_add(1)
            .and_then(|width| width.checked_mul(4))
            .ok_or(ObjectMarkerOutOfCoreMaskError::SizeOverflow)?;
        let morphology_bytes = morphology_bytes
            .checked_add(prefix_bytes)
            .ok_or(ObjectMarkerOutOfCoreMaskError::SizeOverflow)?;
        let maximum_page_working_bytes = sample_bytes.max(morphology_bytes);
        Ok(Self {
            width,
            height,
            page_width,
            page_height,
            format,
            config,
            page_count,
            maximum_page_pixels,
            maximum_halo_pixels,
            maximum_halo_width: halo_width,
            scratch_bytes,
            maximum_page_working_bytes,
        })
    }

    /// Returns the number of core pages covering the image.
    pub const fn page_count(self) -> u64 {
        self.page_count
    }

    /// Returns the peak logical scratch-file payload.
    pub const fn scratch_bytes(self) -> u64 {
        self.scratch_bytes
    }

    /// Returns the maximum number of core pixels in one page.
    pub const fn maximum_page_pixels(self) -> u64 {
        self.maximum_page_pixels
    }

    /// Returns the maximum number of halo pixels in one morphology page.
    pub const fn maximum_halo_pixels(self) -> u64 {
        self.maximum_halo_pixels
    }

    /// Returns the peak accounted resident page-working payload.
    pub const fn maximum_page_working_bytes(self) -> u64 {
        self.maximum_page_working_bytes
    }

    /// Executes threshold and opening, then atomically publishes normalized row-major mask pages.
    pub fn execute<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCoreMaskOptions,
        mut is_cancelled: C,
    ) -> Result<ObjectMarkerOutOfCoreMaskReport, ObjectMarkerOutOfCoreMaskError>
    where
        S: ObjectMarkerOutOfCoreMaskPageSource,
        K: ObjectMarkerOutOfCoreMaskPageSink,
        C: FnMut(ObjectMarkerOutOfCoreMaskPhase) -> bool,
    {
        let mut scratch_factory = |path, bytes| create_file(path, bytes);
        self.execute_with_scratch_factory(
            source,
            sink,
            options,
            &mut is_cancelled,
            &mut scratch_factory,
        )
    }

    /// Executes the mask stage while counting bytes transferred through its scratch files.
    pub fn execute_with_scratch_io_counts<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCoreMaskOptions,
        mut is_cancelled: C,
        counts: ScratchIoByteCounts,
    ) -> Result<ObjectMarkerOutOfCoreMaskReport, ObjectMarkerOutOfCoreMaskError>
    where
        S: ObjectMarkerOutOfCoreMaskPageSource,
        K: ObjectMarkerOutOfCoreMaskPageSink,
        C: FnMut(ObjectMarkerOutOfCoreMaskPhase) -> bool,
    {
        let mut scratch_factory = |path, bytes| {
            create_counted_scratch_file(path, bytes, counts.clone())
                .map(|file| Box::new(file) as ScratchFile)
        };
        self.execute_with_scratch_factory(
            source,
            sink,
            options,
            &mut is_cancelled,
            &mut scratch_factory,
        )
    }

    fn execute_with_scratch_factory<S, K, C, F>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCoreMaskOptions,
        is_cancelled: &mut C,
        scratch_factory: &mut F,
    ) -> Result<ObjectMarkerOutOfCoreMaskReport, ObjectMarkerOutOfCoreMaskError>
    where
        S: ObjectMarkerOutOfCoreMaskPageSource,
        K: ObjectMarkerOutOfCoreMaskPageSink,
        C: FnMut(ObjectMarkerOutOfCoreMaskPhase) -> bool,
        F: FnMut(PathBuf, u64) -> io::Result<ScratchFile>,
    {
        check_budget(
            ObjectMarkerOutOfCoreMaskBudgetKind::ScratchPayload,
            self.scratch_bytes,
            options.maximum_scratch_bytes,
        )?;
        check_budget(
            ObjectMarkerOutOfCoreMaskBudgetKind::PageWorkingSet,
            self.maximum_page_working_bytes,
            options.maximum_page_working_bytes,
        )?;
        if !options.scratch_directory.is_dir() {
            return Err(ObjectMarkerOutOfCoreMaskError::InvalidScratchDirectory);
        }
        let mut temporary = TemporaryScratch::create(&options.scratch_directory)
            .map_err(ObjectMarkerOutOfCoreMaskError::ScratchIo)?;
        let mut files = match MaskFiles::create(self, temporary.path(), scratch_factory) {
            Ok(files) => files,
            Err(error) => {
                let failure = ObjectMarkerOutOfCoreMaskError::ScratchIo(error);
                return Err(cleanup_before_sink(&mut temporary, failure));
            }
        };
        if let Err(failure) =
            self.read_and_threshold(source, &mut files.mask, options.page_order, is_cancelled)
        {
            drop(files);
            return Err(cleanup_before_sink(&mut temporary, failure));
        }
        let maximum_page_pixels = usize::try_from(self.maximum_page_pixels)
            .map_err(|_| ObjectMarkerOutOfCoreMaskError::AllocationFailure)?;
        let maximum_halo_pixels = usize::try_from(self.maximum_halo_pixels)
            .map_err(|_| ObjectMarkerOutOfCoreMaskError::AllocationFailure)?;
        let mut halo = allocate::<u8>(maximum_halo_pixels)?;
        let mut output_page = allocate::<u8>(maximum_page_pixels)?;
        let prefix_capacity = usize::try_from(self.maximum_halo_width)
            .ok()
            .and_then(|width| width.checked_add(1))
            .ok_or(ObjectMarkerOutOfCoreMaskError::AllocationFailure)?;
        let mut row_prefix = allocate::<u32>(prefix_capacity)?;
        if let Err(failure) = self.morphology_pass(
            &mut files.mask,
            &mut files.eroded,
            &mut MorphologyBuffers {
                halo: &mut halo,
                output_page: &mut output_page,
                row_prefix: &mut row_prefix,
            },
            true,
            ObjectMarkerOutOfCoreMaskPhase::ErodePages,
            is_cancelled,
        ) {
            drop(files);
            return Err(cleanup_before_sink(&mut temporary, failure));
        }
        if let Err(failure) = self.morphology_pass(
            &mut files.eroded,
            &mut files.mask,
            &mut MorphologyBuffers {
                halo: &mut halo,
                output_page: &mut output_page,
                row_prefix: &mut row_prefix,
            },
            false,
            ObjectMarkerOutOfCoreMaskPhase::DilatePages,
            is_cancelled,
        ) {
            drop(files);
            return Err(cleanup_before_sink(&mut temporary, failure));
        }
        drop(halo);
        drop(output_page);
        drop(row_prefix);
        if let Err(source) = sink.begin([self.width, self.height], self.page_count) {
            drop(files);
            return Err(cleanup_before_sink(
                &mut temporary,
                ObjectMarkerOutOfCoreMaskError::SinkIo {
                    phase: ObjectMarkerOutOfCoreMaskPhase::EmitPages,
                    page_index: None,
                    source,
                },
            ));
        }
        let emit_result = self.emit(&mut files.mask, sink, is_cancelled);
        if let Err(failure) = emit_result {
            drop(files);
            return Err(cleanup_after_abort(
                &mut temporary,
                abort_sink(sink, failure),
            ));
        }
        drop(files);
        if let Err(cleanup) = temporary.cleanup() {
            return Err(abort_sink(
                sink,
                ObjectMarkerOutOfCoreMaskError::ScratchIo(cleanup),
            ));
        }
        if let Err(source) = sink.commit() {
            return Err(abort_sink(
                sink,
                ObjectMarkerOutOfCoreMaskError::SinkIo {
                    phase: ObjectMarkerOutOfCoreMaskPhase::EmitPages,
                    page_index: None,
                    source,
                },
            ));
        }
        Ok(ObjectMarkerOutOfCoreMaskReport {
            page_count: self.page_count,
            peak_scratch_bytes: self.scratch_bytes,
            peak_page_working_bytes: self.maximum_page_working_bytes,
        })
    }

    fn read_and_threshold<S, C>(
        self,
        source: &mut S,
        mask_file: &mut dyn ScratchIo,
        page_order: ObjectMarkerOutOfCorePageOrder,
        is_cancelled: &mut C,
    ) -> Result<(), ObjectMarkerOutOfCoreMaskError>
    where
        S: ObjectMarkerOutOfCoreMaskPageSource,
        C: FnMut(ObjectMarkerOutOfCoreMaskPhase) -> bool,
    {
        let page_pixels = usize::try_from(self.maximum_page_pixels)
            .map_err(|_| ObjectMarkerOutOfCoreMaskError::AllocationFailure)?;
        let bytes_per_pixel = self.format.bytes_per_texel();
        let raw_len = page_pixels
            .checked_mul(bytes_per_pixel)
            .ok_or(ObjectMarkerOutOfCoreMaskError::SizeOverflow)?;
        let mut raw_page = allocate::<u8>(raw_len)?;
        let mut mask_page = allocate::<u8>(page_pixels)?;
        for ordinal in 0..self.page_count {
            check_cancelled(
                is_cancelled,
                ObjectMarkerOutOfCoreMaskPhase::ReadThresholdPages,
            )?;
            let page_index = match page_order {
                ObjectMarkerOutOfCorePageOrder::RowMajor => ordinal,
                ObjectMarkerOutOfCorePageOrder::Reverse => self.page_count - 1 - ordinal,
            };
            let page = self.page(page_index);
            let count = page.extent[0] as usize * page.extent[1] as usize;
            let byte_count = count
                .checked_mul(bytes_per_pixel)
                .ok_or(ObjectMarkerOutOfCoreMaskError::SizeOverflow)?;
            let actual_bytes = source
                .read_page(
                    page_index,
                    page.origin,
                    page.extent,
                    &mut raw_page[..byte_count],
                )
                .map_err(|source| ObjectMarkerOutOfCoreMaskError::SourceIo {
                    page_index,
                    source,
                })?;
            if actual_bytes != byte_count {
                return Err(ObjectMarkerOutOfCoreMaskError::IncompletePage {
                    page_index,
                    expected_bytes: byte_count,
                    actual_bytes,
                });
            }
            for (pixel, mask_value) in mask_page.iter_mut().take(count).enumerate() {
                let start = pixel * bytes_per_pixel;
                *mask_value = u8::from(self.threshold_pixel(
                    &raw_page[start..start + bytes_per_pixel],
                    page_index,
                    pixel,
                )?);
            }
            write_u8_page(mask_file, self.width, page, &mask_page[..count])
                .map_err(ObjectMarkerOutOfCoreMaskError::ScratchIo)?;
        }
        Ok(())
    }

    fn threshold_pixel(
        self,
        bytes: &[u8],
        page_index: u64,
        pixel_index: usize,
    ) -> Result<bool, ObjectMarkerOutOfCoreMaskError> {
        if self.format == PixelFormat::Rgba8 {
            return Ok(match self.config.channel {
                ObjectMaskChannel::Red => bytes[0] >= self.config.threshold,
                ObjectMaskChannel::Luminance => {
                    let red = f32::from(bytes[0]) / 255.0;
                    let green = f32::from(bytes[1]) / 255.0;
                    let blue = f32::from(bytes[2]) / 255.0;
                    let weighted = red * 54.0 + green * 183.0 + blue * 19.0;
                    let quantized = (weighted * 255.0 / 256.0 + 0.5).floor();
                    quantized >= f32::from(self.config.threshold)
                }
            });
        }
        let mut rgb = [0.0_f32; 3];
        for (channel, value) in rgb.iter_mut().enumerate() {
            *value = decode_channel(self.format, bytes, channel)
                .ok_or(ObjectMarkerOutOfCoreMaskError::SizeOverflow)?;
            if !value.is_finite() {
                return Err(ObjectMarkerOutOfCoreMaskError::NonFiniteSample {
                    page_index,
                    pixel_index,
                    channel_index: channel,
                    value: *value,
                });
            }
            *value = value.clamp(0.0, 1.0);
        }
        let value = match self.config.channel {
            ObjectMaskChannel::Red => rgb[0],
            ObjectMaskChannel::Luminance => {
                (rgb[0] * 54.0 + rgb[1] * 183.0 + rgb[2] * 19.0) / 256.0
            }
        };
        Ok(value >= f32::from(self.config.threshold) / 255.0)
    }

    fn morphology_pass<C>(
        self,
        source_file: &mut dyn ScratchIo,
        destination_file: &mut dyn ScratchIo,
        buffers: &mut MorphologyBuffers<'_>,
        erosion: bool,
        phase: ObjectMarkerOutOfCoreMaskPhase,
        is_cancelled: &mut C,
    ) -> Result<(), ObjectMarkerOutOfCoreMaskError>
    where
        C: FnMut(ObjectMarkerOutOfCoreMaskPhase) -> bool,
    {
        let radius = i64::from(self.config.cleanup_radius);
        for page_index in 0..self.page_count {
            check_cancelled(is_cancelled, phase)?;
            let page = self.page(page_index);
            let halo_x = page.origin[0].saturating_sub(self.config.cleanup_radius);
            let halo_y = page.origin[1].saturating_sub(self.config.cleanup_radius);
            let halo_right = (u64::from(page.origin[0])
                + u64::from(page.extent[0])
                + u64::from(self.config.cleanup_radius))
            .min(u64::from(self.width)) as u32;
            let halo_bottom = (u64::from(page.origin[1])
                + u64::from(page.extent[1])
                + u64::from(self.config.cleanup_radius))
            .min(u64::from(self.height)) as u32;
            let halo_page = Page {
                origin: [halo_x, halo_y],
                extent: [halo_right - halo_x, halo_bottom - halo_y],
            };
            let halo_count = halo_page.extent[0] as usize * halo_page.extent[1] as usize;
            read_u8_page(
                source_file,
                self.width,
                halo_page,
                &mut buffers.halo[..halo_count],
            )
            .map_err(ObjectMarkerOutOfCoreMaskError::ScratchIo)?;
            let page_count = page.extent[0] as usize * page.extent[1] as usize;
            buffers.output_page[..page_count].fill(u8::from(erosion));
            let halo_width = halo_page.extent[0] as usize;
            let halo_height = halo_page.extent[1] as usize;
            for local_y in 0..page.extent[1] {
                let global_y = page.origin[1] + local_y;
                for dy in -radius..=radius {
                    let row_radius = i64::from(self.row_radius(dy));
                    let sample_y =
                        (i64::from(global_y) + dy).clamp(0, i64::from(self.height) - 1) as u32;
                    let source_row = (sample_y - halo_y) as usize;
                    if source_row >= halo_height {
                        return Err(ObjectMarkerOutOfCoreMaskError::SizeOverflow);
                    }
                    let row_start = source_row * halo_width;
                    if row_radius != 0 {
                        buffers.row_prefix[0] = 0;
                        for x in 0..halo_width {
                            buffers.row_prefix[x + 1] =
                                buffers.row_prefix[x] + u32::from(buffers.halo[row_start + x] != 0);
                        }
                    }
                    for local_x in 0..page.extent[0] {
                        let global_x = page.origin[0] + local_x;
                        let left = (i64::from(global_x) - row_radius).max(0) as u32;
                        let right = (i64::from(global_x) + row_radius)
                            .min(i64::from(self.width) - 1)
                            as u32;
                        if left < halo_x || right >= halo_x + halo_page.extent[0] {
                            return Err(ObjectMarkerOutOfCoreMaskError::SizeOverflow);
                        }
                        let prefix_start = (left - halo_x) as usize;
                        let prefix_end = (right - halo_x + 1) as usize;
                        let foreground_count = if row_radius == 0 {
                            u32::from(buffers.halo[row_start + prefix_start] != 0)
                        } else {
                            buffers.row_prefix[prefix_end] - buffers.row_prefix[prefix_start]
                        };
                        let foreground = if erosion {
                            foreground_count == right - left + 1
                        } else {
                            foreground_count != 0
                        };
                        let output_index =
                            local_y as usize * page.extent[0] as usize + local_x as usize;
                        if erosion {
                            buffers.output_page[output_index] &= u8::from(foreground);
                        } else {
                            buffers.output_page[output_index] |= u8::from(foreground);
                        }
                    }
                }
            }
            write_u8_page(
                destination_file,
                self.width,
                page,
                &buffers.output_page[..page_count],
            )
            .map_err(ObjectMarkerOutOfCoreMaskError::ScratchIo)?;
        }
        Ok(())
    }

    fn row_radius(self, dy: i64) -> u32 {
        let radius = i64::from(self.config.cleanup_radius);
        match self.config.cleanup_shape {
            ObjectMarkerOutOfCoreCleanupShape::Rectangle => self.config.cleanup_radius,
            ObjectMarkerOutOfCoreCleanupShape::Ellipse if radius == 0 => 0,
            ObjectMarkerOutOfCoreCleanupShape::Ellipse => {
                let relative = dy as f32 / radius as f32;
                (radius as f32 * (1.0 - relative * relative).max(0.0).sqrt()).round() as u32
            }
        }
    }

    fn emit<K, C>(
        self,
        mask_file: &mut dyn ScratchIo,
        sink: &mut K,
        is_cancelled: &mut C,
    ) -> Result<(), ObjectMarkerOutOfCoreMaskError>
    where
        K: ObjectMarkerOutOfCoreMaskPageSink,
        C: FnMut(ObjectMarkerOutOfCoreMaskPhase) -> bool,
    {
        let capacity = usize::try_from(self.maximum_page_pixels)
            .map_err(|_| ObjectMarkerOutOfCoreMaskError::AllocationFailure)?;
        let mut mask = allocate::<u8>(capacity)?;
        for page_index in 0..self.page_count {
            check_cancelled(is_cancelled, ObjectMarkerOutOfCoreMaskPhase::EmitPages)?;
            let page = self.page(page_index);
            let count = page.extent[0] as usize * page.extent[1] as usize;
            read_u8_page(mask_file, self.width, page, &mut mask[..count])
                .map_err(ObjectMarkerOutOfCoreMaskError::ScratchIo)?;
            sink.write_page(page_index, page.origin, page.extent, &mask[..count])
                .map_err(|source| ObjectMarkerOutOfCoreMaskError::SinkIo {
                    phase: ObjectMarkerOutOfCoreMaskPhase::EmitPages,
                    page_index: Some(page_index),
                    source,
                })?;
        }
        Ok(())
    }

    fn page(self, index: u64) -> Page {
        let pages_x = self.width.div_ceil(self.page_width);
        let x = (index as u32 % pages_x) * self.page_width;
        let y = (index as u32 / pages_x) * self.page_height;
        Page {
            origin: [x, y],
            extent: [
                self.page_width.min(self.width - x),
                self.page_height.min(self.height - y),
            ],
        }
    }
}

#[derive(Clone, Copy)]
struct Page {
    origin: [u32; 2],
    extent: [u32; 2],
}

struct MorphologyBuffers<'a> {
    halo: &'a mut [u8],
    output_page: &'a mut [u8],
    row_prefix: &'a mut [u32],
}

struct MaskFiles {
    mask: ScratchFile,
    eroded: ScratchFile,
}

impl MaskFiles {
    fn create<F>(
        plan: ObjectMarkerOutOfCoreMaskPlan,
        directory: &Path,
        factory: &mut F,
    ) -> io::Result<Self>
    where
        F: FnMut(PathBuf, u64) -> io::Result<ScratchFile>,
    {
        let pixels = u64::from(plan.width) * u64::from(plan.height);
        Ok(Self {
            mask: factory(directory.join("mask.bin"), pixels)?,
            eroded: factory(directory.join("eroded.bin"), pixels)?,
        })
    }
}

trait ScratchIo: Read + Write + Seek {}
impl<T: Read + Write + Seek> ScratchIo for T {}
type ScratchFile = Box<dyn ScratchIo>;

fn create_file(path: PathBuf, bytes: u64) -> io::Result<ScratchFile> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(path)?;
    file.set_len(bytes)?;
    Ok(Box::new(file))
}

fn write_u8_page(
    file: &mut dyn ScratchIo,
    width: u32,
    page: Page,
    values: &[u8],
) -> io::Result<()> {
    for row in 0..page.extent[1] {
        let offset = u64::from(page.origin[1] + row) * u64::from(width) + u64::from(page.origin[0]);
        let start = row as usize * page.extent[0] as usize;
        file.seek(SeekFrom::Start(offset))?;
        file.write_all(&values[start..start + page.extent[0] as usize])?;
    }
    Ok(())
}

fn read_u8_page(
    file: &mut dyn ScratchIo,
    width: u32,
    page: Page,
    values: &mut [u8],
) -> io::Result<()> {
    for row in 0..page.extent[1] {
        let offset = u64::from(page.origin[1] + row) * u64::from(width) + u64::from(page.origin[0]);
        let start = row as usize * page.extent[0] as usize;
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut values[start..start + page.extent[0] as usize])?;
    }
    Ok(())
}

fn decode_channel(format: PixelFormat, pixel: &[u8], channel: usize) -> Option<f32> {
    match format {
        PixelFormat::Rgba8 => Some(f32::from(pixel[channel]) / 255.0),
        PixelFormat::Rgba16 => {
            let offset = channel * 2;
            Some(
                f32::from(u16::from_le_bytes([
                    *pixel.get(offset)?,
                    *pixel.get(offset + 1)?,
                ])) / 65535.0,
            )
        }
        PixelFormat::Rgba16Float => {
            let offset = channel * 2;
            let bits = u16::from_le_bytes([*pixel.get(offset)?, *pixel.get(offset + 1)?]);
            Some(f16_to_f32(bits))
        }
        PixelFormat::Rgba32Float => {
            let offset = channel * 4;
            Some(f32::from_le_bytes(
                pixel.get(offset..offset + 4)?.try_into().ok()?,
            ))
        }
        PixelFormat::R16Float | PixelFormat::R32Float => None,
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = u32::from(bits & 0x03ff);
    let value = match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            let leading = 31 - mantissa.leading_zeros();
            let exponent = leading + 103;
            let normalized = mantissa << (10 - leading);
            sign | (exponent << 23) | ((normalized & 0x03ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | ((u32::from(exponent) + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(value)
}

fn allocate<T: Default + Clone>(capacity: usize) -> Result<Vec<T>, ObjectMarkerOutOfCoreMaskError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| ObjectMarkerOutOfCoreMaskError::AllocationFailure)?;
    values.resize(capacity, T::default());
    Ok(values)
}

fn check_budget(
    kind: ObjectMarkerOutOfCoreMaskBudgetKind,
    required_bytes: u64,
    maximum_bytes: u64,
) -> Result<(), ObjectMarkerOutOfCoreMaskError> {
    if required_bytes > maximum_bytes {
        return Err(ObjectMarkerOutOfCoreMaskError::BudgetExceeded {
            kind,
            required_bytes,
            maximum_bytes,
        });
    }
    Ok(())
}

fn check_cancelled<C: FnMut(ObjectMarkerOutOfCoreMaskPhase) -> bool>(
    callback: &mut C,
    phase: ObjectMarkerOutOfCoreMaskPhase,
) -> Result<(), ObjectMarkerOutOfCoreMaskError> {
    if callback(phase) {
        Err(ObjectMarkerOutOfCoreMaskError::Cancelled { phase })
    } else {
        Ok(())
    }
}

fn abort_sink<K: ObjectMarkerOutOfCoreMaskPageSink>(
    sink: &mut K,
    failure: ObjectMarkerOutOfCoreMaskError,
) -> ObjectMarkerOutOfCoreMaskError {
    match sink.abort() {
        Ok(()) => failure,
        Err(abort) => ObjectMarkerOutOfCoreMaskError::AbortFailed {
            failure: Box::new(failure),
            abort,
        },
    }
}

fn cleanup_before_sink(
    temporary: &mut TemporaryScratch,
    failure: ObjectMarkerOutOfCoreMaskError,
) -> ObjectMarkerOutOfCoreMaskError {
    match temporary.cleanup() {
        Ok(()) => failure,
        Err(cleanup) => ObjectMarkerOutOfCoreMaskError::CleanupFailed {
            failure: Box::new(failure),
            cleanup,
        },
    }
}

fn cleanup_after_abort(
    temporary: &mut TemporaryScratch,
    failure: ObjectMarkerOutOfCoreMaskError,
) -> ObjectMarkerOutOfCoreMaskError {
    match temporary.cleanup() {
        Ok(()) => failure,
        Err(cleanup) => ObjectMarkerOutOfCoreMaskError::CleanupFailed {
            failure: Box::new(failure),
            cleanup,
        },
    }
}

static SCRATCH_SEQUENCE: AtomicU64 = AtomicU64::new(0);

struct TemporaryScratch {
    path: Option<PathBuf>,
}

impl TemporaryScratch {
    fn create(parent: &Path) -> io::Result<Self> {
        for _ in 0..32 {
            let sequence = SCRATCH_SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(
                "motionforge-object-mask-{}-{sequence}",
                std::process::id()
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self { path: Some(path) }),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "unable to allocate a unique scratch directory",
        ))
    }
    fn path(&self) -> &Path {
        self.path.as_deref().expect("scratch directory is present")
    }
    fn cleanup(&mut self) -> io::Result<()> {
        if let Some(path) = &self.path {
            fs::remove_dir_all(path)?;
            self.path = None;
        }
        Ok(())
    }
}

impl Drop for TemporaryScratch {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_dir_all(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;

    #[derive(Clone, Copy)]
    enum ScratchFault {
        CreateEroded,
        WriteMask,
        ReadMaskAfterOne,
    }

    struct FaultScratch {
        file: File,
        fail_write: bool,
        fail_read_after: Option<usize>,
        reads: usize,
    }

    impl Read for FaultScratch {
        fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
            if self
                .fail_read_after
                .is_some_and(|limit| self.reads >= limit)
            {
                return Err(io::Error::other("injected mask scratch read failure"));
            }
            self.reads += 1;
            self.file.read(bytes)
        }
    }

    impl Write for FaultScratch {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.fail_write {
                return Err(io::Error::other("injected mask scratch write failure"));
            }
            self.file.write(bytes)
        }
        fn flush(&mut self) -> io::Result<()> {
            self.file.flush()
        }
    }

    impl Seek for FaultScratch {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            self.file.seek(position)
        }
    }

    struct MemorySource {
        width: usize,
        format: PixelFormat,
        bytes: Vec<u8>,
        fail: bool,
        short: bool,
        reads: usize,
    }

    impl ObjectMarkerOutOfCoreMaskPageSource for MemorySource {
        fn read_page(
            &mut self,
            _page_index: u64,
            origin: [u32; 2],
            extent: [u32; 2],
            destination: &mut [u8],
        ) -> io::Result<usize> {
            self.reads += 1;
            if self.fail {
                return Err(io::Error::other("injected raw page read failure"));
            }
            let bpp = self.format.bytes_per_texel();
            for y in 0..extent[1] as usize {
                for x in 0..extent[0] as usize {
                    let global = (origin[1] as usize + y) * self.width + origin[0] as usize + x;
                    let local = y * extent[0] as usize + x;
                    destination[local * bpp..(local + 1) * bpp]
                        .copy_from_slice(&self.bytes[global * bpp..(global + 1) * bpp]);
                }
            }
            Ok(destination.len() - usize::from(self.short))
        }
    }

    #[derive(Default)]
    struct MemorySink {
        begins: usize,
        writes: usize,
        commits: usize,
        aborts: usize,
        fail_write: bool,
        fail_commit: bool,
        fail_abort: bool,
    }

    impl ObjectMarkerOutOfCoreMaskPageSink for MemorySink {
        fn begin(&mut self, _extent: [u32; 2], _page_count: u64) -> io::Result<()> {
            self.begins += 1;
            Ok(())
        }
        fn write_page(
            &mut self,
            _page_index: u64,
            _origin: [u32; 2],
            _extent: [u32; 2],
            _mask: &[u8],
        ) -> io::Result<()> {
            self.writes += 1;
            if self.fail_write {
                Err(io::Error::other("injected sink write failure"))
            } else {
                Ok(())
            }
        }
        fn commit(&mut self) -> io::Result<()> {
            self.commits += 1;
            if self.fail_commit {
                Err(io::Error::other("injected sink commit failure"))
            } else {
                Ok(())
            }
        }
        fn abort(&mut self) -> io::Result<()> {
            self.aborts += 1;
            if self.fail_abort {
                Err(io::Error::other("injected sink abort failure"))
            } else {
                Ok(())
            }
        }
    }

    fn temp_parent() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "motionforge-object-mask-unit-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        path
    }

    fn config(_format: PixelFormat, radius: u32) -> ObjectMarkerOutOfCoreMaskConfig {
        ObjectMarkerOutOfCoreMaskConfig {
            threshold: 128,
            channel: ObjectMaskChannel::Luminance,
            cleanup_shape: ObjectMarkerOutOfCoreCleanupShape::Ellipse,
            cleanup_radius: radius,
        }
    }

    fn plan(radius: u32) -> ObjectMarkerOutOfCoreMaskPlan {
        ObjectMarkerOutOfCoreMaskPlan::new(
            1,
            1,
            1,
            1,
            PixelFormat::Rgba8,
            config(PixelFormat::Rgba8, radius),
        )
        .unwrap()
    }

    fn options(
        plan: ObjectMarkerOutOfCoreMaskPlan,
        directory: &Path,
    ) -> ObjectMarkerOutOfCoreMaskOptions {
        ObjectMarkerOutOfCoreMaskOptions {
            scratch_directory: directory.to_path_buf(),
            maximum_scratch_bytes: plan.scratch_bytes(),
            maximum_page_working_bytes: plan.maximum_page_working_bytes(),
            page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
        }
    }

    fn source(bytes: Vec<u8>) -> MemorySource {
        MemorySource {
            width: 1,
            format: PixelFormat::Rgba8,
            bytes,
            fail: false,
            short: false,
            reads: 0,
        }
    }

    fn fault_factory(fault: ScratchFault) -> impl FnMut(PathBuf, u64) -> io::Result<ScratchFile> {
        move |path, length| {
            if matches!(fault, ScratchFault::CreateEroded)
                && path.file_name().is_some_and(|name| name == "eroded.bin")
            {
                return Err(io::Error::other("injected eroded spool create failure"));
            }
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default();
            let is_mask = name == "mask.bin";
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(path)?;
            file.set_len(length)?;
            Ok(Box::new(FaultScratch {
                file,
                fail_write: matches!(fault, ScratchFault::WriteMask) && is_mask,
                fail_read_after: matches!(fault, ScratchFault::ReadMaskAfterOne)
                    .then_some(1)
                    .filter(|_| is_mask),
                reads: 0,
            }))
        }
    }

    #[test]
    fn half_float_decoder_matches_subnormal_and_normal_values() {
        assert_eq!(f16_to_f32(0x0001), 2.0_f32.powi(-24));
        assert_eq!(f16_to_f32(0x0200), 2.0_f32.powi(-15));
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn source_failure_short_page_and_nonfinite_rgb_precede_sink_begin() {
        let directory = temp_parent();
        let plan = plan(0);
        let options = options(plan, &directory);
        for (mut source, expected_read_count) in [
            (
                MemorySource {
                    fail: true,
                    ..source(vec![0, 0, 0, 255])
                },
                1,
            ),
            (
                MemorySource {
                    short: true,
                    ..source(vec![0, 0, 0, 255])
                },
                1,
            ),
        ] {
            let mut sink = MemorySink::default();
            let error = plan
                .execute(&mut source, &mut sink, &options, |_| false)
                .unwrap_err();
            match error {
                ObjectMarkerOutOfCoreMaskError::SourceIo { .. }
                | ObjectMarkerOutOfCoreMaskError::IncompletePage { .. } => {}
                other => panic!("unexpected source error: {other}"),
            }
            assert_eq!(source.reads, expected_read_count);
            assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
            assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
        }
        let mut bytes = Vec::new();
        for channel in [f32::NAN, 0.0, 0.0, f32::NAN] {
            bytes.extend(channel.to_le_bytes());
        }
        let mut source = MemorySource {
            width: 1,
            format: PixelFormat::Rgba32Float,
            bytes,
            fail: false,
            short: false,
            reads: 0,
        };
        let wide_plan = ObjectMarkerOutOfCoreMaskPlan::new(
            1,
            1,
            1,
            1,
            PixelFormat::Rgba32Float,
            config(PixelFormat::Rgba32Float, 0),
        )
        .unwrap();
        let wide_options = ObjectMarkerOutOfCoreMaskOptions {
            scratch_directory: directory.clone(),
            maximum_scratch_bytes: wide_plan.scratch_bytes(),
            maximum_page_working_bytes: wide_plan.maximum_page_working_bytes(),
            page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
        };
        let mut sink = MemorySink::default();
        assert!(matches!(
            wide_plan.execute(&mut source, &mut sink, &wide_options, |_| false),
            Err(ObjectMarkerOutOfCoreMaskError::NonFiniteSample {
                channel_index: 0,
                ..
            })
        ));
        assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
        fs::remove_dir(directory).unwrap();
    }

    #[test]
    fn scratch_create_and_write_failures_cleanup_before_sink_begin() {
        let plan = plan(0);
        for fault in [ScratchFault::CreateEroded, ScratchFault::WriteMask] {
            let directory = temp_parent();
            let mut source = source(vec![0, 0, 0, 255]);
            let mut sink = MemorySink::default();
            let mut factory = fault_factory(fault);
            let error = plan
                .execute_with_scratch_factory(
                    &mut source,
                    &mut sink,
                    &options(plan, &directory),
                    &mut |_| false,
                    &mut factory,
                )
                .unwrap_err();
            assert!(matches!(
                error,
                ObjectMarkerOutOfCoreMaskError::ScratchIo(_)
            ));
            assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
            assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
            fs::remove_dir(directory).unwrap();
        }
    }

    #[test]
    fn scratch_read_and_sink_write_failures_abort_or_clean_at_the_correct_boundary() {
        let plan = plan(0);
        {
            let fault = ScratchFault::ReadMaskAfterOne;
            let directory = temp_parent();
            let mut source = source(vec![0, 0, 0, 255]);
            let mut sink = MemorySink::default();
            let mut factory = fault_factory(fault);
            let error = plan
                .execute_with_scratch_factory(
                    &mut source,
                    &mut sink,
                    &options(plan, &directory),
                    &mut |_| false,
                    &mut factory,
                )
                .unwrap_err();
            assert!(matches!(
                error,
                ObjectMarkerOutOfCoreMaskError::ScratchIo(_)
            ));
            assert_eq!((sink.begins, sink.commits, sink.aborts), (1, 0, 1));
            assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
            fs::remove_dir(directory).unwrap();
        }

        let directory = temp_parent();
        let mut source = source(vec![0, 0, 0, 255]);
        let mut sink = MemorySink {
            fail_write: true,
            ..MemorySink::default()
        };
        let error = plan
            .execute(&mut source, &mut sink, &options(plan, &directory), |_| {
                false
            })
            .unwrap_err();
        assert!(matches!(
            error,
            ObjectMarkerOutOfCoreMaskError::SinkIo {
                page_index: Some(0),
                ..
            }
        ));
        assert_eq!((sink.begins, sink.commits, sink.aborts), (1, 0, 1));
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
        fs::remove_dir(directory).unwrap();
    }
}
