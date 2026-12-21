//! File-backed Gaussian distance blur and rounded-ellipse peak detection.

use super::scratch_io::ScratchIoByteCounts;

use super::object_marker_out_of_core::ObjectMarkerOutOfCorePageOrder;
use std::{
    error::Error,
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const BLUR_RADIUS: usize = 4;
const PEAK_RADIUS_MAX: u32 = 250;

/// Checked plan for Gaussian smoothing and rounded-ellipse peak extraction.
///
/// Resident row windows scale with image width and peak radius, even when pages are smaller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCorePeaksPlan {
    width: u32,
    height: u32,
    page_width: u32,
    page_height: u32,
    peak_radius: u32,
    page_count: u64,
    maximum_page_pixels: u64,
    scratch_bytes: u64,
    maximum_page_working_bytes: u64,
}

/// Payload category rejected by peak-stage preflight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerOutOfCorePeaksBudgetKind {
    /// Peak simultaneous logical scratch-file payload.
    ScratchPayload,
    /// Peak accounted resident buffers and line data.
    PageWorkingSet,
}

/// Peak-stage phase surfaced to cancellation callbacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerOutOfCorePeaksPhase {
    /// Distance and foreground pages are being read.
    ReadPages,
    /// Horizontal Gaussian convolution is running.
    HorizontalBlur,
    /// Vertical Gaussian convolution is running.
    VerticalBlur,
    /// Rounded-ellipse peak reduction is running.
    PeakReduction,
    /// Transactional peak pages are being emitted.
    EmitPages,
}

/// Typed planning and execution errors for the file-backed peak stage.
#[derive(Debug)]
pub enum ObjectMarkerOutOfCorePeaksError {
    /// Image and page extents must be nonzero.
    InvalidExtent,
    /// Pixel count exceeds the supported nonzero u32 domain.
    ExtentOverflow,
    /// Peak radius must lie in `1..=250`.
    InvalidPeakRadius {
        /// Requested radius in pixels.
        radius: u32,
        /// Largest supported value.
        maximum: u32,
    },
    /// Checked size arithmetic overflowed.
    SizeOverflow,
    /// Caller quota is smaller than the planned resource payload.
    BudgetExceeded {
        /// Resource category rejected by preflight.
        kind: ObjectMarkerOutOfCorePeaksBudgetKind,
        /// Required bytes.
        required_bytes: u64,
        /// Caller quota.
        maximum_bytes: u64,
    },
    /// Scratch directory is absent or is not a directory.
    InvalidScratchDirectory,
    /// Scratch creation, read, write, or cleanup failed.
    ScratchIo(io::Error),
    /// Reading a source page failed.
    SourceIo {
        /// Index of the source page that failed to load.
        page_index: u64,
        /// Underlying I/O error.
        source: io::Error,
    },
    /// Source reported a page with an incomplete initialized sample count.
    IncompletePage {
        /// Page index.
        page_index: u64,
        /// Required sample count.
        expected_pixels: usize,
        /// Reported initialized sample count.
        actual_pixels: usize,
    },
    /// Distance is NaN, negative infinity, or a negative finite value.
    InvalidDistanceValue {
        /// Page index.
        page_index: u64,
        /// Pixel index within the page.
        pixel_index: usize,
        /// Invalid distance value.
        value: f32,
    },
    /// Foreground mask is not normalized to zero or one.
    InvalidMaskValue {
        /// Page index.
        page_index: u64,
        /// Pixel index within the page.
        pixel_index: usize,
        /// Invalid mask byte.
        value: u8,
    },
    /// A sink operation failed.
    SinkIo {
        /// Output page index when applicable.
        page_index: Option<u64>,
        /// Underlying failure.
        source: io::Error,
    },
    /// Cancellation was observed during the named phase.
    Cancelled {
        /// Phase at cancellation.
        phase: ObjectMarkerOutOfCorePeaksPhase,
    },
    /// A host buffer allocation failed.
    AllocationFailure,
    /// Primary operation failed and scratch cleanup also failed.
    CleanupFailed {
        /// Primary error.
        failure: Box<Self>,
        /// Cleanup error.
        cleanup: io::Error,
    },
    /// Sink abort failed after the primary operation failed.
    AbortFailed {
        /// Primary error.
        failure: Box<Self>,
        /// Abort error.
        abort: io::Error,
    },
}

impl fmt::Display for ObjectMarkerOutOfCorePeaksError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidExtent => formatter.write_str("image and page extents must be nonzero"),
            Self::ExtentOverflow => formatter.write_str("image exceeds the supported pixel domain"),
            Self::InvalidPeakRadius { radius, maximum } => {
                write!(formatter, "peak radius {radius} must be in 1..={maximum}")
            }
            Self::SizeOverflow => formatter.write_str("peak-stage size calculation overflowed"),
            Self::BudgetExceeded {
                kind,
                required_bytes,
                maximum_bytes,
            } => write!(
                formatter,
                "peak stage {kind:?} requires {required_bytes} bytes; quota is {maximum_bytes}"
            ),
            Self::InvalidScratchDirectory => formatter.write_str("scratch directory is invalid"),
            Self::ScratchIo(error) => write!(formatter, "peak-stage scratch I/O: {error}"),
            Self::SourceIo { page_index, source } => {
                write!(formatter, "source page {page_index}: {source}")
            }
            Self::IncompletePage {
                page_index,
                expected_pixels,
                actual_pixels,
            } => write!(
                formatter,
                "source page {page_index} initialized {actual_pixels} pixels; expected {expected_pixels}"
            ),
            Self::InvalidDistanceValue {
                page_index,
                pixel_index,
                value,
            } => write!(
                formatter,
                "source page {page_index} pixel {pixel_index} has invalid distance {value}"
            ),
            Self::InvalidMaskValue {
                page_index,
                pixel_index,
                value,
            } => write!(
                formatter,
                "source page {page_index} pixel {pixel_index} has invalid foreground value {value}"
            ),
            Self::SinkIo { page_index, source } => {
                write!(formatter, "sink page {page_index:?}: {source}")
            }
            Self::Cancelled { phase } => write!(formatter, "peak stage cancelled during {phase:?}"),
            Self::AllocationFailure => formatter.write_str("peak-stage buffer allocation failed"),
            Self::CleanupFailed { failure, cleanup } => write!(
                formatter,
                "peak stage failed ({failure}) and cleanup failed: {cleanup}"
            ),
            Self::AbortFailed { failure, abort } => write!(
                formatter,
                "peak stage failed ({failure}) and sink abort failed: {abort}"
            ),
        }
    }
}

impl Error for ObjectMarkerOutOfCorePeaksError {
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

/// Page source for distance values and a normalized foreground mask.
pub trait ObjectMarkerOutOfCorePeaksPageSource {
    /// Fills both page slices and returns the number of initialized pixels in each.
    ///
    /// Both slices have equal length. Implementations must initialize every element and must not
    /// retain either slice after returning.
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        distance: &mut [f32],
        foreground: &mut [u8],
    ) -> io::Result<usize>;
}

/// Transactional consumer of normalized page peak masks.
pub trait ObjectMarkerOutOfCorePeaksPageSink {
    /// Begins an unpublished output transaction.
    fn begin(&mut self, extent: [u32; 2], page_count: u64) -> io::Result<()>;
    /// Consumes a tightly packed page before returning.
    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        peaks: &[u8],
    ) -> io::Result<()>;
    /// Returns whether this sink consumes the Gaussian-smoothed distance plane.
    ///
    /// The default avoids an additional scratch read and page callback for peak-only consumers.
    fn wants_smoothed_distance(&self) -> bool {
        false
    }
    /// Consumes a tightly packed Gaussian-smoothed distance page when requested.
    fn write_smoothed_distance_page(
        &mut self,
        _page_index: u64,
        _origin: [u32; 2],
        _extent: [u32; 2],
        _distance: &[f32],
    ) -> io::Result<()> {
        Ok(())
    }
    /// Atomically publishes all staged pages.
    fn commit(&mut self) -> io::Result<()>;
    /// Discards staged pages after a failure.
    fn abort(&mut self) -> io::Result<()>;
}

/// Caller-owned budgets, scratch location, and source page order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCorePeaksOptions {
    /// Existing directory for private temporary files.
    pub scratch_directory: PathBuf,
    /// Maximum simultaneous logical scratch-file payload.
    pub maximum_scratch_bytes: u64,
    /// Maximum accounted resident working payload.
    pub maximum_page_working_bytes: u64,
    /// Source visitation order. Output remains row-major.
    pub page_order: ObjectMarkerOutOfCorePageOrder,
}

/// Successful stage payload accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCorePeaksReport {
    /// Number of source and output pages.
    pub page_count: u64,
    /// Peak simultaneous logical scratch bytes.
    pub peak_scratch_bytes: u64,
    /// Peak accounted resident working bytes.
    pub peak_page_working_bytes: u64,
}

impl ObjectMarkerOutOfCorePeaksPlan {
    /// Creates a checked plan for the fixed radius-four, sigma-one Gaussian and ellipse peaks.
    pub fn new(
        width: u32,
        height: u32,
        page_width: u32,
        page_height: u32,
        peak_radius: u32,
    ) -> Result<Self, ObjectMarkerOutOfCorePeaksError> {
        if width == 0 || height == 0 || page_width == 0 || page_height == 0 {
            return Err(ObjectMarkerOutOfCorePeaksError::InvalidExtent);
        }
        if !(1..=PEAK_RADIUS_MAX).contains(&peak_radius) {
            return Err(ObjectMarkerOutOfCorePeaksError::InvalidPeakRadius {
                radius: peak_radius,
                maximum: PEAK_RADIUS_MAX,
            });
        }
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or(ObjectMarkerOutOfCorePeaksError::ExtentOverflow)?;
        if pixels > u64::from(u32::MAX) {
            return Err(ObjectMarkerOutOfCorePeaksError::ExtentOverflow);
        }
        let page_width = width.min(page_width);
        let page_height = height.min(page_height);
        let page_count = u64::from(width.div_ceil(page_width))
            .checked_mul(u64::from(height.div_ceil(page_height)))
            .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
        let maximum_page_pixels = u64::from(page_width)
            .checked_mul(u64::from(page_height))
            .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
        let scratch_bytes = pixels
            .checked_mul(9)
            .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
        let width_bytes = u64::from(width)
            .checked_mul(48)
            .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
        let blur_weights = 9 * std::mem::size_of::<f32>() as u64;
        let peak_window_rows = u64::from(peak_radius)
            .checked_mul(2)
            .and_then(|rows| rows.checked_add(1))
            .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
        let peak_window_bytes = u64::from(width)
            .checked_mul(peak_window_rows)
            .and_then(|bytes| bytes.checked_mul(std::mem::size_of::<f32>() as u64))
            .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
        let vertical_window_bytes = u64::from(width)
            .checked_mul((2 * BLUR_RADIUS + 1) as u64)
            .and_then(|bytes| bytes.checked_mul(std::mem::size_of::<f32>() as u64))
            .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
        let peak_line_bytes = u64::from(width)
            .checked_mul(26)
            .and_then(|bytes| bytes.checked_add(u64::from(2 * PEAK_RADIUS_MAX + 1) * 4))
            .and_then(|bytes| bytes.checked_add(peak_window_bytes))
            .and_then(|bytes| bytes.checked_add(vertical_window_bytes))
            .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
        let page_bytes = maximum_page_pixels
            .checked_mul(5)
            .and_then(|bytes| bytes.checked_add(u64::from(page_width) * 4))
            .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
        let maximum_page_working_bytes = page_bytes
            .max(
                width_bytes
                    .checked_add(blur_weights)
                    .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?,
            )
            .max(peak_line_bytes);
        Ok(Self {
            width,
            height,
            page_width,
            page_height,
            peak_radius,
            page_count,
            maximum_page_pixels,
            scratch_bytes,
            maximum_page_working_bytes,
        })
    }

    /// Returns the number of source and output pages.
    pub const fn page_count(self) -> u64 {
        self.page_count
    }
    /// Returns the planned peak scratch payload.
    pub const fn scratch_bytes(self) -> u64 {
        self.scratch_bytes
    }
    /// Returns the planned peak resident page and line payload, including width-scaled line data.
    pub const fn maximum_page_working_bytes(self) -> u64 {
        self.maximum_page_working_bytes
    }

    /// Executes smoothing and peak reduction, then transactionally emits row-major peak pages.
    pub fn execute<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCorePeaksOptions,
        mut is_cancelled: C,
    ) -> Result<ObjectMarkerOutOfCorePeaksReport, ObjectMarkerOutOfCorePeaksError>
    where
        S: ObjectMarkerOutOfCorePeaksPageSource,
        K: ObjectMarkerOutOfCorePeaksPageSink,
        C: FnMut(ObjectMarkerOutOfCorePeaksPhase) -> bool,
    {
        self.execute_inner(source, sink, options, &mut is_cancelled, None)
    }

    /// Executes the peaks stage while counting bytes transferred through its scratch files.
    pub fn execute_with_scratch_io_counts<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCorePeaksOptions,
        mut is_cancelled: C,
        counts: ScratchIoByteCounts,
    ) -> Result<ObjectMarkerOutOfCorePeaksReport, ObjectMarkerOutOfCorePeaksError>
    where
        S: ObjectMarkerOutOfCorePeaksPageSource,
        K: ObjectMarkerOutOfCorePeaksPageSink,
        C: FnMut(ObjectMarkerOutOfCorePeaksPhase) -> bool,
    {
        self.execute_inner(source, sink, options, &mut is_cancelled, Some(&counts))
    }

    fn execute_inner<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCorePeaksOptions,
        is_cancelled: &mut C,
        counts: Option<&ScratchIoByteCounts>,
    ) -> Result<ObjectMarkerOutOfCorePeaksReport, ObjectMarkerOutOfCorePeaksError>
    where
        S: ObjectMarkerOutOfCorePeaksPageSource,
        K: ObjectMarkerOutOfCorePeaksPageSink,
        C: FnMut(ObjectMarkerOutOfCorePeaksPhase) -> bool,
    {
        check_budget(
            ObjectMarkerOutOfCorePeaksBudgetKind::ScratchPayload,
            self.scratch_bytes,
            options.maximum_scratch_bytes,
        )?;
        check_budget(
            ObjectMarkerOutOfCorePeaksBudgetKind::PageWorkingSet,
            self.maximum_page_working_bytes,
            options.maximum_page_working_bytes,
        )?;
        if !options.scratch_directory.is_dir() {
            return Err(ObjectMarkerOutOfCorePeaksError::InvalidScratchDirectory);
        }
        let mut temp = TempDirectory::create(&options.scratch_directory)
            .map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?;
        let result = self.prepare(source, &temp.path, options.page_order, is_cancelled, counts);
        let (peaks, blurred_distance) = match result {
            Ok(files) => files,
            Err(error) => return Err(cleanup_before_sink(&mut temp, error)),
        };
        if let Err(source) = sink.begin([self.width, self.height], self.page_count) {
            drop(peaks);
            return Err(cleanup_before_sink(
                &mut temp,
                ObjectMarkerOutOfCorePeaksError::SinkIo {
                    page_index: None,
                    source,
                },
            ));
        }
        if let Err(error) = self.emit(&peaks, &blurred_distance, sink, is_cancelled, counts) {
            drop(peaks);
            let error = abort_sink(sink, error);
            return Err(cleanup_after_abort(&mut temp, error));
        }
        drop(peaks);
        if let Err(error) = temp.cleanup() {
            return Err(abort_sink(
                sink,
                ObjectMarkerOutOfCorePeaksError::ScratchIo(error),
            ));
        }
        if let Err(source) = sink.commit() {
            return Err(abort_sink(
                sink,
                ObjectMarkerOutOfCorePeaksError::SinkIo {
                    page_index: None,
                    source,
                },
            ));
        }
        Ok(ObjectMarkerOutOfCorePeaksReport {
            page_count: self.page_count,
            peak_scratch_bytes: self.scratch_bytes,
            peak_page_working_bytes: self.maximum_page_working_bytes,
        })
    }

    fn prepare<S, C>(
        self,
        source: &mut S,
        directory: &Path,
        order: ObjectMarkerOutOfCorePageOrder,
        cancelled: &mut C,
        counts: Option<&ScratchIoByteCounts>,
    ) -> Result<(File, File), ObjectMarkerOutOfCorePeaksError>
    where
        S: ObjectMarkerOutOfCorePeaksPageSource,
        C: FnMut(ObjectMarkerOutOfCorePeaksPhase) -> bool,
    {
        let pixels = u64::from(self.width) * u64::from(self.height);
        let distance_path = directory.join("source-distance.bin");
        let foreground_path = directory.join("foreground.bin");
        let horizontal_path = directory.join("horizontal.bin");
        let blurred_path = directory.join("blurred.bin");
        let peaks_path = directory.join("peaks.bin");
        let mut distance_file = create_sized(&distance_path, pixels * 4)?;
        let mut foreground_file = create_sized(&foreground_path, pixels)?;
        let capacity = usize::try_from(self.maximum_page_pixels)
            .map_err(|_| ObjectMarkerOutOfCorePeaksError::AllocationFailure)?;
        let mut distance_page = allocate::<f32>(capacity)?;
        let mut foreground_page = allocate::<u8>(capacity)?;
        let page_row_bytes_len = usize::try_from(self.page_width)
            .ok()
            .and_then(|width| width.checked_mul(4))
            .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
        let mut page_row_bytes = allocate::<u8>(page_row_bytes_len)?;
        for ordinal in 0..self.page_count {
            check_cancelled(cancelled, ObjectMarkerOutOfCorePeaksPhase::ReadPages)?;
            let index = page_order_index(order, ordinal, self.page_count);
            let page = self.page(index);
            let count = page.pixels();
            distance_page[..count].fill(f32::NAN);
            foreground_page[..count].fill(u8::MAX);
            let actual = source
                .read_page(
                    index,
                    page.origin,
                    page.extent,
                    &mut distance_page[..count],
                    &mut foreground_page[..count],
                )
                .map_err(|source| ObjectMarkerOutOfCorePeaksError::SourceIo {
                    page_index: index,
                    source,
                })?;
            if actual != count {
                return Err(ObjectMarkerOutOfCorePeaksError::IncompletePage {
                    page_index: index,
                    expected_pixels: count,
                    actual_pixels: actual,
                });
            }
            for pixel in 0..count {
                let value = distance_page[pixel];
                if value.is_nan()
                    || value == f32::NEG_INFINITY
                    || (value.is_finite() && value < 0.0)
                {
                    return Err(ObjectMarkerOutOfCorePeaksError::InvalidDistanceValue {
                        page_index: index,
                        pixel_index: pixel,
                        value,
                    });
                }
                let mask = foreground_page[pixel];
                if mask > 1 {
                    return Err(ObjectMarkerOutOfCorePeaksError::InvalidMaskValue {
                        page_index: index,
                        pixel_index: pixel,
                        value: mask,
                    });
                }
            }
            write_f32_page(
                &mut distance_file,
                self.width,
                page,
                &distance_page[..count],
                counts,
                &mut page_row_bytes,
            )?;
            write_u8_page(
                &mut foreground_file,
                self.width,
                page,
                &foreground_page[..count],
                counts,
            )?;
        }
        drop(distance_page);
        drop(foreground_page);
        drop(page_row_bytes);

        let weights = gaussian_weights();
        let width = usize::try_from(self.width)
            .map_err(|_| ObjectMarkerOutOfCorePeaksError::AllocationFailure)?;
        let mut input_line = allocate::<f32>(width)?;
        let mut output_line = allocate::<f32>(width)?;
        let mut row_bytes = allocate::<u8>(
            width
                .checked_mul(4)
                .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?,
        )?;
        let mut horizontal_file = create_sized(&horizontal_path, pixels * 4)?;
        for y in 0..self.height {
            check_cancelled(cancelled, ObjectMarkerOutOfCorePeaksPhase::HorizontalBlur)?;
            read_f32_row(
                &mut distance_file,
                self.width,
                y,
                &mut input_line,
                &mut row_bytes,
                counts,
            )?;
            if self.width == 1 {
                output_line[0] = input_line[0];
            } else {
                for (x, output_value) in output_line.iter_mut().enumerate() {
                    let mut sum = 0.0_f32;
                    for offset in -(BLUR_RADIUS as i32)..=BLUR_RADIUS as i32 {
                        let sample_x = (x as i64 + i64::from(offset))
                            .clamp(0, i64::from(self.width) - 1)
                            as usize;
                        sum +=
                            input_line[sample_x] * weights[(offset + BLUR_RADIUS as i32) as usize];
                    }
                    *output_value = sum;
                }
            }
            write_f32_row(
                &mut horizontal_file,
                self.width,
                y,
                &output_line,
                &mut row_bytes,
                counts,
            )?;
        }
        drop(distance_file);
        fs::remove_file(distance_path).map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?;
        drop(input_line);

        let mut blurred_file = create_sized(&blurred_path, pixels * 4)?;
        let vertical_window_rows = 2 * BLUR_RADIUS + 1;
        let mut vertical_window = F32RowWindow::new(self.width, self.height, BLUR_RADIUS as u32)?;
        let peak_window_rows = usize::try_from(2 * self.peak_radius + 1)
            .map_err(|_| ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
        let peak_window_len = width
            .checked_mul(peak_window_rows)
            .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
        let mut peak_window = allocate::<f32>(peak_window_len)?;
        let mut peaks_file = create_sized(&peaks_path, pixels)?;
        let mut foreground_file = OpenOptions::new()
            .read(true)
            .open(&foreground_path)
            .map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?;
        let mut peak_reducer = PeakRowReducer::new(
            self.width,
            self.height,
            self.peak_radius,
            peak_window_rows,
            &mut foreground_file,
            &mut peaks_file,
            counts,
        )?;
        for y in 0..self.height {
            check_cancelled(cancelled, ObjectMarkerOutOfCorePeaksPhase::VerticalBlur)?;
            if y == 0 {
                vertical_window.load(&mut horizontal_file, &mut row_bytes, counts)?;
            } else {
                vertical_window.advance(&mut horizontal_file, y - 1, &mut row_bytes, counts)?;
            }
            if self.height == 1 {
                output_line.copy_from_slice(vertical_window.row(BLUR_RADIUS));
            } else {
                for (x, output_value) in output_line.iter_mut().enumerate() {
                    let mut sum = 0.0_f32;
                    for (tap, &weight) in weights.iter().enumerate() {
                        let row = (vertical_window.head + tap) % vertical_window_rows;
                        sum += vertical_window.row(row)[x] * weight;
                    }
                    *output_value = sum;
                }
            }
            write_f32_row(
                &mut blurred_file,
                self.width,
                y,
                &output_line,
                &mut row_bytes,
                counts,
            )?;
            let slot = y as usize % peak_window_rows;
            let start = slot * width;
            peak_window[start..start + width].copy_from_slice(&output_line);
            if y >= self.peak_radius {
                peak_reducer.write_row(y - self.peak_radius, &peak_window, cancelled)?;
            }
        }
        for stream_y in u64::from(self.height)..u64::from(self.height) + u64::from(self.peak_radius)
        {
            let source_slot = (self.height as usize - 1) % peak_window_rows;
            let destination_slot = (stream_y % peak_window_rows as u64) as usize;
            let source_start = source_slot * width;
            let destination_start = destination_slot * width;
            peak_window.copy_within(source_start..source_start + width, destination_start);
            if stream_y >= u64::from(self.peak_radius) {
                peak_reducer.write_row(
                    (stream_y - u64::from(self.peak_radius)) as u32,
                    &peak_window,
                    cancelled,
                )?;
            }
        }
        drop(horizontal_file);
        fs::remove_file(horizontal_path).map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?;
        drop(vertical_window);
        drop(output_line);
        drop(peak_reducer);
        drop(foreground_file);
        Ok((peaks_file, blurred_file))
    }

    fn emit<K, C>(
        self,
        peaks: &File,
        blurred_distance: &File,
        sink: &mut K,
        cancelled: &mut C,
        counts: Option<&ScratchIoByteCounts>,
    ) -> Result<(), ObjectMarkerOutOfCorePeaksError>
    where
        K: ObjectMarkerOutOfCorePeaksPageSink,
        C: FnMut(ObjectMarkerOutOfCorePeaksPhase) -> bool,
    {
        let capacity = usize::try_from(self.maximum_page_pixels)
            .map_err(|_| ObjectMarkerOutOfCorePeaksError::AllocationFailure)?;
        let mut page_data = allocate::<u8>(capacity)?;
        let mut file = peaks
            .try_clone()
            .map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?;
        let mut blurred_file = if sink.wants_smoothed_distance() {
            Some(
                blurred_distance
                    .try_clone()
                    .map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?,
            )
        } else {
            None
        };
        let mut smoothed_distance = if blurred_file.is_some() {
            Some(allocate::<f32>(capacity)?)
        } else {
            None
        };
        let mut row_bytes = if blurred_file.is_some() {
            Some(allocate::<u8>(
                usize::try_from(self.page_width)
                    .ok()
                    .and_then(|width| width.checked_mul(4))
                    .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?,
            )?)
        } else {
            None
        };
        for index in 0..self.page_count {
            check_cancelled(cancelled, ObjectMarkerOutOfCorePeaksPhase::EmitPages)?;
            let page = self.page(index);
            read_u8_page(
                &mut file,
                self.width,
                page,
                &mut page_data[..page.pixels()],
                counts,
            )?;
            sink.write_page(index, page.origin, page.extent, &page_data[..page.pixels()])
                .map_err(|source| ObjectMarkerOutOfCorePeaksError::SinkIo {
                    page_index: Some(index),
                    source,
                })?;
            if let (Some(file), Some(values), Some(bytes)) = (
                blurred_file.as_mut(),
                smoothed_distance.as_mut(),
                row_bytes.as_mut(),
            ) {
                read_f32_page(
                    file,
                    self.width,
                    page,
                    &mut values[..page.pixels()],
                    bytes,
                    counts,
                )?;
                sink.write_smoothed_distance_page(
                    index,
                    page.origin,
                    page.extent,
                    &values[..page.pixels()],
                )
                .map_err(|source| ObjectMarkerOutOfCorePeaksError::SinkIo {
                    page_index: Some(index),
                    source,
                })?;
            }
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
impl Page {
    fn pixels(self) -> usize {
        self.extent[0] as usize * self.extent[1] as usize
    }
}

fn gaussian_weights() -> [f32; 9] {
    let scale = 1.0_f32 / (2.0_f32 * 1.0_f32 * 1.0_f32);
    let mut weights = std::array::from_fn(|index| {
        let offset = index as i32 - BLUR_RADIUS as i32;
        (-(offset * offset) as f32 * scale).exp()
    });
    let sum = weights.iter().sum::<f32>();
    for weight in &mut weights {
        *weight /= sum;
    }
    weights
}

fn matches_local_maximum(center: f32, maximum: f32) -> bool {
    center >= maximum || maximum - center <= 1.0e-6 * maximum.abs().clamp(1.0, 1.0e20)
}

fn ellipse_row_radius(radius: u32, dy: i32) -> usize {
    let radius = radius as f32;
    let relative = dy as f32 / radius;
    (radius * (1.0 - relative * relative).max(0.0).sqrt()).round() as usize
}

/// Computes every clipped centered window maximum in O(n), returning comparison work.
fn sliding_max(input: &[f32], radius: usize, output: &mut [f32], queue: &mut [usize]) -> usize {
    let mut head = 0;
    let mut tail = 0;
    let mut next = 0;
    let mut operations = 0;
    for (center, output_value) in output.iter_mut().enumerate() {
        let right = center.saturating_add(radius).min(input.len() - 1);
        while next <= right {
            while tail > head && input[queue[tail - 1]] <= input[next] {
                tail -= 1;
                operations += 1;
            }
            queue[tail] = next;
            tail += 1;
            next += 1;
            operations += 1;
        }
        let left = center.saturating_sub(radius);
        while tail > head && queue[head] < left {
            head += 1;
            operations += 1;
        }
        *output_value = input[queue[head]];
    }
    operations
}

fn check_budget(
    kind: ObjectMarkerOutOfCorePeaksBudgetKind,
    required_bytes: u64,
    maximum_bytes: u64,
) -> Result<(), ObjectMarkerOutOfCorePeaksError> {
    if required_bytes > maximum_bytes {
        return Err(ObjectMarkerOutOfCorePeaksError::BudgetExceeded {
            kind,
            required_bytes,
            maximum_bytes,
        });
    }
    Ok(())
}
fn check_cancelled<C: FnMut(ObjectMarkerOutOfCorePeaksPhase) -> bool>(
    callback: &mut C,
    phase: ObjectMarkerOutOfCorePeaksPhase,
) -> Result<(), ObjectMarkerOutOfCorePeaksError> {
    if callback(phase) {
        return Err(ObjectMarkerOutOfCorePeaksError::Cancelled { phase });
    }
    Ok(())
}
fn page_order_index(order: ObjectMarkerOutOfCorePageOrder, ordinal: u64, count: u64) -> u64 {
    match order {
        ObjectMarkerOutOfCorePageOrder::RowMajor => ordinal,
        ObjectMarkerOutOfCorePageOrder::Reverse => count - 1 - ordinal,
    }
}
fn allocate<T: Default + Clone>(len: usize) -> Result<Vec<T>, ObjectMarkerOutOfCorePeaksError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| ObjectMarkerOutOfCorePeaksError::AllocationFailure)?;
    values.resize(len, T::default());
    Ok(values)
}
fn create_sized(path: &Path, length: u64) -> Result<File, ObjectMarkerOutOfCorePeaksError> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?;
    file.set_len(length)
        .map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?;
    Ok(file)
}
fn write_f32_page(
    file: &mut File,
    width: u32,
    page: Page,
    values: &[f32],
    counts: Option<&ScratchIoByteCounts>,
    bytes: &mut [u8],
) -> Result<(), ObjectMarkerOutOfCorePeaksError> {
    let row_len = page.extent[0] as usize;
    let byte_len = row_len
        .checked_mul(4)
        .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
    if bytes.len() < byte_len {
        return Err(ObjectMarkerOutOfCorePeaksError::SizeOverflow);
    }
    let bytes = &mut bytes[..byte_len];
    for row in 0..page.extent[1] as usize {
        let offset = (u64::from(page.origin[1]) + row as u64) * u64::from(width) * 4
            + u64::from(page.origin[0]) * 4;
        let start = row * row_len;
        let (chunks, _) = bytes.as_chunks_mut::<4>();
        for (value, chunk) in values[start..start + row_len].iter().zip(chunks) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        file.seek(SeekFrom::Start(offset))
            .and_then(|_| file.write_all(bytes))
            .map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?;
        if let Some(counts) = counts {
            counts.record_written(bytes.len() as u64);
        }
    }
    Ok(())
}
fn write_u8_page(
    file: &mut File,
    width: u32,
    page: Page,
    values: &[u8],
    counts: Option<&ScratchIoByteCounts>,
) -> Result<(), ObjectMarkerOutOfCorePeaksError> {
    for row in 0..page.extent[1] as usize {
        let offset =
            (u64::from(page.origin[1]) + row as u64) * u64::from(width) + u64::from(page.origin[0]);
        let start = row * page.extent[0] as usize;
        file.seek(SeekFrom::Start(offset))
            .and_then(|_| file.write_all(&values[start..start + page.extent[0] as usize]))
            .map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?;
        if let Some(counts) = counts {
            counts.record_written(page.extent[0] as u64);
        }
    }
    Ok(())
}
fn read_f32_row(
    file: &mut File,
    width: u32,
    y: u32,
    output: &mut [f32],
    bytes: &mut [u8],
    counts: Option<&ScratchIoByteCounts>,
) -> Result<(), ObjectMarkerOutOfCorePeaksError> {
    let len = output
        .len()
        .checked_mul(4)
        .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
    if bytes.len() < len {
        return Err(ObjectMarkerOutOfCorePeaksError::SizeOverflow);
    }
    let bytes = &mut bytes[..len];
    let offset = u64::from(y) * u64::from(width) * 4;
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.read_exact(bytes))
        .map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?;
    if let Some(counts) = counts {
        counts.record_read(len as u64);
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    for (value, chunk) in output.iter_mut().zip(chunks) {
        *value = f32::from_le_bytes(*chunk);
    }
    Ok(())
}

struct PeakRowReducer<'a> {
    width: u32,
    height: u32,
    radius: u32,
    row_count: usize,
    foreground: &'a mut File,
    peaks: &'a mut File,
    counts: Option<&'a ScratchIoByteCounts>,
    sliding: Vec<f32>,
    maxima: Vec<f32>,
    queue: Vec<usize>,
    foreground_row: Vec<u8>,
    output_row: Vec<u8>,
}

impl<'a> PeakRowReducer<'a> {
    fn new(
        width: u32,
        height: u32,
        radius: u32,
        row_count: usize,
        foreground: &'a mut File,
        peaks: &'a mut File,
        counts: Option<&'a ScratchIoByteCounts>,
    ) -> Result<Self, ObjectMarkerOutOfCorePeaksError> {
        let width = usize::try_from(width)
            .map_err(|_| ObjectMarkerOutOfCorePeaksError::AllocationFailure)?;
        Ok(Self {
            width: width as u32,
            height,
            radius,
            row_count,
            foreground,
            peaks,
            counts,
            sliding: allocate::<f32>(width)?,
            maxima: allocate::<f32>(width)?,
            queue: allocate::<usize>(width)?,
            foreground_row: allocate::<u8>(width)?,
            output_row: allocate::<u8>(width)?,
        })
    }

    fn write_row<C>(
        &mut self,
        center_y: u32,
        blurred_rows: &[f32],
        cancelled: &mut C,
    ) -> Result<(), ObjectMarkerOutOfCorePeaksError>
    where
        C: FnMut(ObjectMarkerOutOfCorePeaksPhase) -> bool,
    {
        check_cancelled(cancelled, ObjectMarkerOutOfCorePeaksPhase::PeakReduction)?;
        let radius = self.radius as i32;
        self.maxima.fill(0.0);
        for dy in -radius..=radius {
            let sample_y =
                (i64::from(center_y) + i64::from(dy)).clamp(0, i64::from(self.height) - 1) as usize;
            let slot = sample_y % self.row_count;
            let start = slot * self.width as usize;
            let row = &blurred_rows[start..start + self.width as usize];
            sliding_max(
                row,
                ellipse_row_radius(self.radius, dy),
                &mut self.sliding,
                &mut self.queue,
            );
            for x in 0..self.width as usize {
                self.maxima[x] = self.maxima[x].max(self.sliding[x]);
            }
        }
        let center_slot = center_y as usize % self.row_count;
        let center_start = center_slot * self.width as usize;
        let center_line = &blurred_rows[center_start..center_start + self.width as usize];
        read_u8_row(
            self.foreground,
            self.width,
            center_y,
            &mut self.foreground_row,
            self.counts,
        )?;
        for (x, &center) in center_line.iter().enumerate() {
            self.output_row[x] = u8::from(
                center >= 0.5
                    && matches_local_maximum(center, self.maxima[x])
                    && self.foreground_row[x] == 1,
            );
        }
        write_u8_row(
            self.peaks,
            self.width,
            center_y,
            &self.output_row,
            self.counts,
        )
    }
}

struct F32RowWindow {
    width: u32,
    height: u32,
    radius: u32,
    rows: Vec<f32>,
    head: usize,
}

impl F32RowWindow {
    fn new(width: u32, height: u32, radius: u32) -> Result<Self, ObjectMarkerOutOfCorePeaksError> {
        let row_count = 2 * radius as usize + 1;
        let row_capacity = (width as usize)
            .checked_mul(row_count)
            .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
        Ok(Self {
            width,
            height,
            radius,
            rows: allocate::<f32>(row_capacity)?,
            head: 0,
        })
    }

    fn load(
        &mut self,
        file: &mut File,
        row_bytes: &mut [u8],
        counts: Option<&ScratchIoByteCounts>,
    ) -> Result<(), ObjectMarkerOutOfCorePeaksError> {
        let width = self.width as usize;
        let row_count = 2 * self.radius as usize + 1;
        let mut previous_row = None;
        for slot in 0..row_count {
            let offset = slot as i64 - i64::from(self.radius);
            let source_row = offset.clamp(0, i64::from(self.height) - 1) as u32;
            let start = slot * width;
            if previous_row == Some(source_row) {
                let previous_start = (slot - 1) * width;
                self.rows
                    .copy_within(previous_start..previous_start + width, start);
            } else {
                read_f32_row(
                    file,
                    self.width,
                    source_row,
                    &mut self.rows[start..start + width],
                    row_bytes,
                    counts,
                )?;
            }
            previous_row = Some(source_row);
        }
        Ok(())
    }

    fn advance(
        &mut self,
        file: &mut File,
        center_y: u32,
        row_bytes: &mut [u8],
        counts: Option<&ScratchIoByteCounts>,
    ) -> Result<(), ObjectMarkerOutOfCorePeaksError> {
        let width = self.width as usize;
        let row_count = 2 * self.radius as usize + 1;
        if self.rows.len() != width * row_count || self.head >= row_count {
            return Err(ObjectMarkerOutOfCorePeaksError::SizeOverflow);
        }
        let old_tail = (self.head + row_count - 1) % row_count;
        let next_head = (self.head + 1) % row_count;
        let next_tail = (next_head + row_count - 1) % row_count;
        let previous_source = (i64::from(center_y) + i64::from(self.radius))
            .clamp(0, i64::from(self.height) - 1) as u32;
        let next_source = (i64::from(center_y) + i64::from(self.radius) + 1)
            .clamp(0, i64::from(self.height) - 1) as u32;
        let start = next_tail * width;
        if previous_source == next_source {
            let previous_start = old_tail * width;
            self.rows
                .copy_within(previous_start..previous_start + width, start);
        } else {
            read_f32_row(
                file,
                self.width,
                next_source,
                &mut self.rows[start..start + width],
                row_bytes,
                counts,
            )?;
        }
        self.head = next_head;
        Ok(())
    }

    fn row(&self, slot: usize) -> &[f32] {
        let start = slot * self.width as usize;
        &self.rows[start..start + self.width as usize]
    }
}

fn read_f32_page(
    file: &mut File,
    width: u32,
    page: Page,
    output: &mut [f32],
    bytes: &mut [u8],
    counts: Option<&ScratchIoByteCounts>,
) -> Result<(), ObjectMarkerOutOfCorePeaksError> {
    let row_bytes = (page.extent[0] as usize)
        .checked_mul(4)
        .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
    if output.len() != page.pixels() || bytes.len() < row_bytes {
        return Err(ObjectMarkerOutOfCorePeaksError::SizeOverflow);
    }
    let bytes = &mut bytes[..row_bytes];
    for local_y in 0..page.extent[1] as usize {
        let offset = (u64::from(page.origin[1]) + local_y as u64) * u64::from(width) * 4
            + u64::from(page.origin[0]) * 4;
        file.seek(SeekFrom::Start(offset))
            .and_then(|_| file.read_exact(bytes))
            .map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?;
        if let Some(counts) = counts {
            counts.record_read(row_bytes as u64);
        }
        let (chunks, _) = bytes.as_chunks::<4>();
        let start = local_y * page.extent[0] as usize;
        for (value, chunk) in output[start..start + page.extent[0] as usize]
            .iter_mut()
            .zip(chunks)
        {
            *value = f32::from_le_bytes(*chunk);
        }
    }
    Ok(())
}
fn write_f32_row(
    file: &mut File,
    width: u32,
    y: u32,
    values: &[f32],
    bytes: &mut [u8],
    counts: Option<&ScratchIoByteCounts>,
) -> Result<(), ObjectMarkerOutOfCorePeaksError> {
    let len = values
        .len()
        .checked_mul(4)
        .ok_or(ObjectMarkerOutOfCorePeaksError::SizeOverflow)?;
    if bytes.len() < len {
        return Err(ObjectMarkerOutOfCorePeaksError::SizeOverflow);
    }
    let bytes = &mut bytes[..len];
    let (chunks, _) = bytes.as_chunks_mut::<4>();
    for (value, chunk) in values.iter().zip(chunks) {
        chunk.copy_from_slice(&value.to_le_bytes());
    }
    let offset = u64::from(y) * u64::from(width) * 4;
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.write_all(bytes))
        .map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?;
    if let Some(counts) = counts {
        counts.record_written(len as u64);
    }
    Ok(())
}
fn read_u8_row(
    file: &mut File,
    width: u32,
    y: u32,
    output: &mut [u8],
    counts: Option<&ScratchIoByteCounts>,
) -> Result<(), ObjectMarkerOutOfCorePeaksError> {
    let offset = u64::from(y) * u64::from(width);
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.read_exact(output))
        .map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?;
    if let Some(counts) = counts {
        counts.record_read(output.len() as u64);
    }
    Ok(())
}
fn write_u8_row(
    file: &mut File,
    width: u32,
    y: u32,
    values: &[u8],
    counts: Option<&ScratchIoByteCounts>,
) -> Result<(), ObjectMarkerOutOfCorePeaksError> {
    let offset = u64::from(y) * u64::from(width);
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.write_all(values))
        .map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?;
    if let Some(counts) = counts {
        counts.record_written(values.len() as u64);
    }
    Ok(())
}
fn read_u8_page(
    file: &mut File,
    width: u32,
    page: Page,
    values: &mut [u8],
    counts: Option<&ScratchIoByteCounts>,
) -> Result<(), ObjectMarkerOutOfCorePeaksError> {
    for row in 0..page.extent[1] as usize {
        let offset =
            (u64::from(page.origin[1]) + row as u64) * u64::from(width) + u64::from(page.origin[0]);
        let start = row * page.extent[0] as usize;
        file.seek(SeekFrom::Start(offset))
            .and_then(|_| file.read_exact(&mut values[start..start + page.extent[0] as usize]))
            .map_err(ObjectMarkerOutOfCorePeaksError::ScratchIo)?;
        if let Some(counts) = counts {
            counts.record_read(page.extent[0] as u64);
        }
    }
    Ok(())
}

struct TempDirectory {
    path: PathBuf,
}
impl TempDirectory {
    fn create(parent: &Path) -> io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        for _ in 0..32 {
            let path = parent.join(format!(
                "motionforge-peaks-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "unable to reserve scratch directory",
        ))
    }
    fn cleanup(&mut self) -> io::Result<()> {
        fs::remove_dir_all(&self.path)
    }
}
impl Drop for TempDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}
fn cleanup_before_sink(
    temp: &mut TempDirectory,
    failure: ObjectMarkerOutOfCorePeaksError,
) -> ObjectMarkerOutOfCorePeaksError {
    match temp.cleanup() {
        Ok(()) => failure,
        Err(cleanup) => ObjectMarkerOutOfCorePeaksError::CleanupFailed {
            failure: Box::new(failure),
            cleanup,
        },
    }
}
fn cleanup_after_abort(
    temp: &mut TempDirectory,
    failure: ObjectMarkerOutOfCorePeaksError,
) -> ObjectMarkerOutOfCorePeaksError {
    match temp.cleanup() {
        Ok(()) => failure,
        Err(cleanup) => ObjectMarkerOutOfCorePeaksError::CleanupFailed {
            failure: Box::new(failure),
            cleanup,
        },
    }
}
fn abort_sink<K: ObjectMarkerOutOfCorePeaksPageSink>(
    sink: &mut K,
    failure: ObjectMarkerOutOfCorePeaksError,
) -> ObjectMarkerOutOfCorePeaksError {
    match sink.abort() {
        Ok(()) => failure,
        Err(abort) => ObjectMarkerOutOfCorePeaksError::AbortFailed {
            failure: Box::new(failure),
            abort,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct PartialSource;

    impl ObjectMarkerOutOfCorePeaksPageSource for PartialSource {
        fn read_page(
            &mut self,
            _page_index: u64,
            _origin: [u32; 2],
            _extent: [u32; 2],
            distance: &mut [f32],
            _foreground: &mut [u8],
        ) -> io::Result<usize> {
            distance.fill(1.0);
            Ok(distance.len())
        }
    }

    #[derive(Default)]
    struct CountingSink {
        begins: usize,
    }

    impl ObjectMarkerOutOfCorePeaksPageSink for CountingSink {
        fn begin(&mut self, _extent: [u32; 2], _page_count: u64) -> io::Result<()> {
            self.begins += 1;
            Ok(())
        }
        fn write_page(
            &mut self,
            _page_index: u64,
            _origin: [u32; 2],
            _extent: [u32; 2],
            _peaks: &[u8],
        ) -> io::Result<()> {
            Ok(())
        }
        fn commit(&mut self) -> io::Result<()> {
            Ok(())
        }
        fn abort(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn source_that_leaves_a_claimed_sample_uninitialized_is_rejected() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let scratch_directory = std::env::temp_dir().join(format!(
            "motionforge-peaks-partial-source-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&scratch_directory).unwrap();
        let plan = ObjectMarkerOutOfCorePeaksPlan::new(1, 1, 1, 1, 1).unwrap();
        let options = ObjectMarkerOutOfCorePeaksOptions {
            scratch_directory: scratch_directory.clone(),
            maximum_scratch_bytes: plan.scratch_bytes(),
            maximum_page_working_bytes: plan.maximum_page_working_bytes(),
            page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
        };
        let mut source = PartialSource;
        let mut sink = CountingSink::default();
        assert!(matches!(
            plan.execute(&mut source, &mut sink, &options, |_| false),
            Err(ObjectMarkerOutOfCorePeaksError::InvalidMaskValue {
                page_index: 0,
                pixel_index: 0,
                value: u8::MAX,
            })
        ));
        assert_eq!(sink.begins, 0);
        assert_eq!(fs::read_dir(&scratch_directory).unwrap().count(), 0);
        fs::remove_dir(scratch_directory).unwrap();
    }

    #[test]
    fn sliding_window_comparison_work_is_linear_in_line_length() {
        for len in [1, 7, 33, 257] {
            let input = (0..len)
                .map(|index| ((index * 37) % 101) as f32)
                .collect::<Vec<_>>();
            let mut output = vec![0.0; len];
            let mut queue = vec![0; len];
            let operations = sliding_max(&input, 250, &mut output, &mut queue);
            assert!(operations <= 3 * len, "len={len}, operations={operations}");
            for (center, &actual) in output.iter().enumerate() {
                let left = center.saturating_sub(250);
                let right = center.saturating_add(250).min(len - 1);
                assert_eq!(
                    actual,
                    input[left..=right]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max)
                );
            }
        }
    }
}
