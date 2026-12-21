//! File-backed exact Euclidean distance transform over page-supplied binary masks.

use super::object_marker_out_of_core::ObjectMarkerOutOfCorePageOrder;
use super::scratch_io::{ScratchIoByteCounts, create_counted_scratch_file};
use std::{
    error::Error,
    fmt,
    fs::{self, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const MAX_VERTICAL_TILE_WIDTH: u32 = 512;
const MAX_VERTICAL_TILE_PIXELS: u64 = 1_048_576;

/// Checked scratch and working-set plan for a page-supplied exact distance transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreDistancePlan {
    width: u32,
    height: u32,
    page_width: u32,
    page_height: u32,
    page_count: u64,
    maximum_page_pixels: u64,
    vertical_chunk_width: u32,
    scratch_bytes: u64,
    maximum_page_working_bytes: u64,
}

/// Payload category rejected by distance-transform preflight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerOutOfCoreDistanceBudgetKind {
    /// Peak logical temporary-file payload.
    ScratchPayload,
    /// Peak accounted resident line and page buffers.
    PageWorkingSet,
}

/// Stage surfaced to the cancellation callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerOutOfCoreDistancePhase {
    /// Source mask pages are being read into the scratch spool.
    ReadPages,
    /// Horizontal nearest-background sites are being computed.
    HorizontalTransform,
    /// Vertical lower envelopes are being evaluated.
    VerticalTransform,
    /// Final distance pages are being written to the sink.
    EmitPages,
}

/// Typed failure while planning or executing a page-supplied distance transform.
#[derive(Debug)]
pub enum ObjectMarkerOutOfCoreDistanceError {
    /// Image and page dimensions must be nonzero.
    InvalidExtent,
    /// The pixel count exceeds the nonzero u32 component-label domain.
    ExtentOverflow,
    /// Checked scratch or working-set arithmetic overflowed.
    SizeOverflow,
    /// The caller quota is smaller than the planned peak payload.
    BudgetExceeded {
        /// Rejected payload category.
        kind: ObjectMarkerOutOfCoreDistanceBudgetKind,
        /// Required logical bytes.
        required_bytes: u64,
        /// Caller-provided quota.
        maximum_bytes: u64,
    },
    /// The supplied scratch directory does not exist or is not a directory.
    InvalidScratchDirectory,
    /// Scratch file creation, access, or cleanup failed.
    ScratchIo(io::Error),
    /// A source page failed to load.
    SourceIo {
        /// Index of the source page that failed to load.
        page_index: u64,
        /// Underlying I/O error.
        source: io::Error,
    },
    /// A sink operation failed.
    SinkIo {
        /// Output page index, or `None` for an operation not specific to a page.
        page_index: Option<u64>,
        /// Underlying I/O error.
        source: io::Error,
    },
    /// A source left an invalid sentinel or non-binary value in the page.
    InvalidMaskValue {
        /// Index of the source page containing the invalid mask byte.
        page_index: u64,
        /// Zero-based pixel offset within the source page.
        pixel_index: usize,
        /// Invalid value supplied by the source page.
        value: u8,
    },
    /// Cancellation was observed during the named stage.
    Cancelled {
        /// Processing phase in which the operation failed or was cancelled.
        phase: ObjectMarkerOutOfCoreDistancePhase,
    },
    /// A host page buffer could not be allocated.
    AllocationFailure,
    /// A primary failure and subsequent cleanup failure both occurred.
    CleanupFailed {
        /// Original failure preserved alongside the subsequent error.
        failure: Box<Self>,
        /// I/O error produced while cleaning up scratch resources.
        cleanup: io::Error,
    },
    /// The sink abort also failed after the primary operation failed.
    AbortFailed {
        /// Original failure preserved alongside the subsequent error.
        failure: Box<Self>,
        /// I/O error returned while aborting the sink transaction.
        abort: io::Error,
    },
}

impl fmt::Display for ObjectMarkerOutOfCoreDistanceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidExtent => formatter.write_str("image and page extents must be nonzero"),
            Self::ExtentOverflow => {
                formatter.write_str("image exceeds the u32 Object Marker label domain")
            }
            Self::SizeOverflow => {
                formatter.write_str("distance-transform size calculation overflowed")
            }
            Self::BudgetExceeded {
                kind,
                required_bytes,
                maximum_bytes,
            } => write!(
                formatter,
                "distance transform {kind:?} requires {required_bytes} bytes; quota is {maximum_bytes}"
            ),
            Self::InvalidScratchDirectory => {
                formatter.write_str("scratch directory is not an existing directory")
            }
            Self::ScratchIo(error) => write!(formatter, "distance-transform scratch I/O: {error}"),
            Self::SourceIo { page_index, source } => {
                write!(formatter, "source page {page_index}: {source}")
            }
            Self::SinkIo { page_index, source } => {
                write!(formatter, "sink page {page_index:?}: {source}")
            }
            Self::InvalidMaskValue {
                page_index,
                pixel_index,
                value,
            } => write!(
                formatter,
                "source page {page_index} pixel {pixel_index} contains invalid mask value {value}"
            ),
            Self::Cancelled { phase } => {
                write!(formatter, "distance transform cancelled during {phase:?}")
            }
            Self::AllocationFailure => {
                formatter.write_str("distance-transform page allocation failed")
            }
            Self::CleanupFailed { failure, cleanup } => write!(
                formatter,
                "distance transform failed ({failure}) and scratch cleanup failed: {cleanup}"
            ),
            Self::AbortFailed { failure, abort } => write!(
                formatter,
                "distance transform failed ({failure}) and sink abort failed: {abort}"
            ),
        }
    }
}

impl Error for ObjectMarkerOutOfCoreDistanceError {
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

/// Source of tightly packed normalized binary mask pages.
pub trait ObjectMarkerOutOfCoreDistancePageSource {
    /// Reads one requested page. The destination is initialized to an invalid sentinel.
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        destination: &mut [u8],
    ) -> io::Result<()>;
}

/// Transactional consumer of distance and foreground pages.
pub trait ObjectMarkerOutOfCoreDistancePageSink {
    /// Begins an unpublished image transaction.
    fn begin(&mut self, extent: [u32; 2], page_count: u64) -> io::Result<()>;
    /// Consumes a tightly packed page before returning.
    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        distance: &[f32],
        foreground: &[u8],
    ) -> io::Result<()>;
    /// Atomically publishes every staged page.
    fn commit(&mut self) -> io::Result<()>;
    /// Discards staged pages after a failure.
    fn abort(&mut self) -> io::Result<()>;
}

/// Caller-owned limits and temporary-file location for one execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreDistanceOptions {
    /// Existing directory in which private temporary files may be created.
    pub scratch_directory: PathBuf,
    /// Maximum simultaneous logical scratch-file payload.
    pub maximum_scratch_bytes: u64,
    /// Maximum accounted resident line and page-buffer payload.
    pub maximum_page_working_bytes: u64,
    /// Source page visitation order. Sink pages remain row-major.
    pub page_order: ObjectMarkerOutOfCorePageOrder,
}

/// Successful execution accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreDistanceReport {
    /// Number of read and emitted pages.
    pub page_count: u64,
    /// Peak logical scratch-file payload.
    pub peak_scratch_bytes: u64,
    /// Peak accounted resident line and page-buffer payload.
    pub peak_page_working_bytes: u64,
}

impl ObjectMarkerOutOfCoreDistancePlan {
    /// Creates a checked plan for the exact separable Euclidean distance transform.
    pub fn new(
        width: u32,
        height: u32,
        page_width: u32,
        page_height: u32,
    ) -> Result<Self, ObjectMarkerOutOfCoreDistanceError> {
        if width == 0 || height == 0 || page_width == 0 || page_height == 0 {
            return Err(ObjectMarkerOutOfCoreDistanceError::InvalidExtent);
        }
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or(ObjectMarkerOutOfCoreDistanceError::ExtentOverflow)?;
        if pixels > u64::from(u32::MAX) {
            return Err(ObjectMarkerOutOfCoreDistanceError::ExtentOverflow);
        }
        let page_width = width.min(page_width);
        let page_height = height.min(page_height);
        let page_count = u64::from(width.div_ceil(page_width))
            .checked_mul(u64::from(height.div_ceil(page_height)))
            .ok_or(ObjectMarkerOutOfCoreDistanceError::SizeOverflow)?;
        let maximum_page_pixels = u64::from(page_width)
            .checked_mul(u64::from(page_height))
            .ok_or(ObjectMarkerOutOfCoreDistanceError::SizeOverflow)?;
        let memory_limited_chunk = (MAX_VERTICAL_TILE_PIXELS / u64::from(height))
            .max(1)
            .min(u64::from(MAX_VERTICAL_TILE_WIDTH)) as u32;
        let vertical_chunk_width = width.min(page_width.max(memory_limited_chunk));
        let scratch_bytes = pixels
            .checked_mul(9)
            .ok_or(ObjectMarkerOutOfCoreDistanceError::SizeOverflow)?;
        let horizontal_bytes = u64::from(width)
            .checked_mul(5)
            .ok_or(ObjectMarkerOutOfCoreDistanceError::SizeOverflow)?;
        let envelope_entry_bytes = u64::try_from(std::mem::size_of::<EnvelopeEntry>())
            .map_err(|_| ObjectMarkerOutOfCoreDistanceError::SizeOverflow)?;
        let vertical_bytes = u64::from(height)
            .checked_mul(
                u64::from(vertical_chunk_width)
                    .checked_mul(8)
                    .and_then(|bytes| bytes.checked_add(envelope_entry_bytes))
                    .ok_or(ObjectMarkerOutOfCoreDistanceError::SizeOverflow)?,
            )
            .and_then(|bytes| bytes.checked_add(u64::from(vertical_chunk_width) * 4))
            .ok_or(ObjectMarkerOutOfCoreDistanceError::SizeOverflow)?;
        let page_bytes = maximum_page_pixels
            .checked_mul(9)
            .ok_or(ObjectMarkerOutOfCoreDistanceError::SizeOverflow)?;
        let maximum_page_working_bytes = horizontal_bytes.max(vertical_bytes).max(page_bytes);

        Ok(Self {
            width,
            height,
            page_width,
            page_height,
            page_count,
            maximum_page_pixels,
            vertical_chunk_width,
            scratch_bytes,
            maximum_page_working_bytes,
        })
    }

    /// Returns the planned number of pages.
    pub const fn page_count(self) -> u64 {
        self.page_count
    }

    /// Returns the peak logical scratch-file payload.
    pub const fn scratch_bytes(self) -> u64 {
        self.scratch_bytes
    }

    /// Returns the peak accounted resident line and page-buffer payload.
    pub const fn maximum_page_working_bytes(self) -> u64 {
        self.maximum_page_working_bytes
    }

    /// Executes the exact transform and atomically publishes row-major output pages.
    pub fn execute<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCoreDistanceOptions,
        mut is_cancelled: C,
    ) -> Result<ObjectMarkerOutOfCoreDistanceReport, ObjectMarkerOutOfCoreDistanceError>
    where
        S: ObjectMarkerOutOfCoreDistancePageSource,
        K: ObjectMarkerOutOfCoreDistancePageSink,
        C: FnMut(ObjectMarkerOutOfCoreDistancePhase) -> bool,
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

    /// Executes the distance stage while counting bytes transferred through its scratch files.
    pub fn execute_with_scratch_io_counts<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCoreDistanceOptions,
        mut is_cancelled: C,
        counts: ScratchIoByteCounts,
    ) -> Result<ObjectMarkerOutOfCoreDistanceReport, ObjectMarkerOutOfCoreDistanceError>
    where
        S: ObjectMarkerOutOfCoreDistancePageSource,
        K: ObjectMarkerOutOfCoreDistancePageSink,
        C: FnMut(ObjectMarkerOutOfCoreDistancePhase) -> bool,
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
        options: &ObjectMarkerOutOfCoreDistanceOptions,
        is_cancelled: &mut C,
        scratch_factory: &mut F,
    ) -> Result<ObjectMarkerOutOfCoreDistanceReport, ObjectMarkerOutOfCoreDistanceError>
    where
        S: ObjectMarkerOutOfCoreDistancePageSource,
        K: ObjectMarkerOutOfCoreDistancePageSink,
        C: FnMut(ObjectMarkerOutOfCoreDistancePhase) -> bool,
        F: FnMut(PathBuf, u64) -> io::Result<ScratchFile>,
    {
        check_budget(
            ObjectMarkerOutOfCoreDistanceBudgetKind::ScratchPayload,
            self.scratch_bytes,
            options.maximum_scratch_bytes,
        )?;
        check_budget(
            ObjectMarkerOutOfCoreDistanceBudgetKind::PageWorkingSet,
            self.maximum_page_working_bytes,
            options.maximum_page_working_bytes,
        )?;
        if !options.scratch_directory.is_dir() {
            return Err(ObjectMarkerOutOfCoreDistanceError::InvalidScratchDirectory);
        }
        let mut temporary = TemporaryScratch::create(&options.scratch_directory)
            .map_err(ObjectMarkerOutOfCoreDistanceError::ScratchIo)?;
        let mut files = match DistanceFiles::create(self, temporary.path(), scratch_factory) {
            Ok(files) => files,
            Err(error) => {
                let failure = ObjectMarkerOutOfCoreDistanceError::ScratchIo(error);
                return Err(cleanup_before_sink(&mut temporary, failure));
            }
        };
        if let Err(failure) =
            self.compute(source, &mut files, options.page_order, &mut *is_cancelled)
        {
            drop(files);
            return Err(cleanup_before_sink(&mut temporary, failure));
        }
        if let Err(source) = sink.begin([self.width, self.height], self.page_count) {
            drop(files);
            let failure = ObjectMarkerOutOfCoreDistanceError::SinkIo {
                page_index: None,
                source,
            };
            return Err(cleanup_before_sink(&mut temporary, failure));
        }
        if let Err(failure) = self.emit(&mut files, sink, &mut *is_cancelled) {
            drop(files);
            let failure = abort_sink(sink, failure);
            return Err(cleanup_after_abort(&mut temporary, failure));
        }
        drop(files);
        if let Err(cleanup) = temporary.cleanup() {
            return Err(abort_sink(
                sink,
                ObjectMarkerOutOfCoreDistanceError::ScratchIo(cleanup),
            ));
        }
        if let Err(source) = sink.commit() {
            return Err(abort_sink(
                sink,
                ObjectMarkerOutOfCoreDistanceError::SinkIo {
                    page_index: None,
                    source,
                },
            ));
        }
        Ok(ObjectMarkerOutOfCoreDistanceReport {
            page_count: self.page_count,
            peak_scratch_bytes: self.scratch_bytes,
            peak_page_working_bytes: self.maximum_page_working_bytes,
        })
    }

    fn compute<S, C>(
        self,
        source: &mut S,
        files: &mut DistanceFiles,
        page_order: ObjectMarkerOutOfCorePageOrder,
        is_cancelled: &mut C,
    ) -> Result<(), ObjectMarkerOutOfCoreDistanceError>
    where
        S: ObjectMarkerOutOfCoreDistancePageSource,
        C: FnMut(ObjectMarkerOutOfCoreDistancePhase) -> bool,
    {
        let maximum_page_pixels = usize::try_from(self.maximum_page_pixels)
            .map_err(|_| ObjectMarkerOutOfCoreDistanceError::AllocationFailure)?;
        let mut mask_page = allocate::<u8>(maximum_page_pixels)?;
        for ordinal in 0..self.page_count {
            check_cancelled(is_cancelled, ObjectMarkerOutOfCoreDistancePhase::ReadPages)?;
            let page_index = match page_order {
                ObjectMarkerOutOfCorePageOrder::RowMajor => ordinal,
                ObjectMarkerOutOfCorePageOrder::Reverse => self.page_count - 1 - ordinal,
            };
            let page = self.page(page_index);
            let page_pixels = (page.extent[0] as usize)
                .checked_mul(page.extent[1] as usize)
                .ok_or(ObjectMarkerOutOfCoreDistanceError::SizeOverflow)?;
            mask_page[..page_pixels].fill(u8::MAX);
            source
                .read_page(
                    page_index,
                    page.origin,
                    page.extent,
                    &mut mask_page[..page_pixels],
                )
                .map_err(|source| ObjectMarkerOutOfCoreDistanceError::SourceIo {
                    page_index,
                    source,
                })?;
            for (pixel_index, &value) in mask_page[..page_pixels].iter().enumerate() {
                if value > 1 {
                    return Err(ObjectMarkerOutOfCoreDistanceError::InvalidMaskValue {
                        page_index,
                        pixel_index,
                        value,
                    });
                }
            }
            write_u8_page(&mut files.mask, self.width, page, &mask_page[..page_pixels])
                .map_err(ObjectMarkerOutOfCoreDistanceError::ScratchIo)?;
        }

        drop(mask_page);
        let width = usize::try_from(self.width)
            .map_err(|_| ObjectMarkerOutOfCoreDistanceError::AllocationFailure)?;
        let mut mask_row = allocate::<u8>(width)?;
        let site_bytes_len = width
            .checked_mul(4)
            .ok_or(ObjectMarkerOutOfCoreDistanceError::SizeOverflow)?;
        let mut site_bytes = allocate::<u8>(site_bytes_len)?;
        for y in 0..self.height {
            check_cancelled(
                is_cancelled,
                ObjectMarkerOutOfCoreDistancePhase::HorizontalTransform,
            )?;
            let row_offset = u64::from(y)
                .checked_mul(u64::from(self.width))
                .ok_or(ObjectMarkerOutOfCoreDistanceError::SizeOverflow)?;
            files
                .mask
                .seek(SeekFrom::Start(row_offset))
                .and_then(|_| files.mask.read_exact(&mut mask_row))
                .map_err(ObjectMarkerOutOfCoreDistanceError::ScratchIo)?;
            let mut nearest_left = None;
            for (x, &value) in mask_row.iter().enumerate() {
                if value == 0 {
                    nearest_left = Some(x as u32);
                }
                let site = nearest_left.unwrap_or(u32::MAX);
                site_bytes[x * 4..x * 4 + 4].copy_from_slice(&site.to_le_bytes());
            }
            let mut nearest_right = None;
            for x in (0..width).rev() {
                if mask_row[x] == 0 {
                    nearest_right = Some(x as u32);
                }
                let right = nearest_right.unwrap_or(u32::MAX);
                let left = u32::from_le_bytes(site_bytes[x * 4..x * 4 + 4].try_into().unwrap());
                let site = if left != u32::MAX
                    && (right == u32::MAX || x as u32 - left <= right - x as u32)
                {
                    left
                } else {
                    right
                };
                site_bytes[x * 4..x * 4 + 4].copy_from_slice(&site.to_le_bytes());
            }
            let horizontal_offset = row_offset
                .checked_mul(4)
                .ok_or(ObjectMarkerOutOfCoreDistanceError::SizeOverflow)?;
            files
                .horizontal
                .seek(SeekFrom::Start(horizontal_offset))
                .and_then(|_| files.horizontal.write_all(&site_bytes))
                .map_err(ObjectMarkerOutOfCoreDistanceError::ScratchIo)?;
        }
        drop(mask_row);
        drop(site_bytes);
        let chunk_width = self.vertical_chunk_width as usize;
        let height = self.height as usize;
        let block_count = height
            .checked_mul(chunk_width)
            .ok_or(ObjectMarkerOutOfCoreDistanceError::SizeOverflow)?;
        let mut site_block = allocate::<u32>(block_count)?;
        let mut distance_block = allocate::<f32>(block_count)?;
        let mut row_bytes = allocate::<u8>(
            chunk_width
                .checked_mul(4)
                .ok_or(ObjectMarkerOutOfCoreDistanceError::SizeOverflow)?,
        )?;
        let mut envelope = allocate::<EnvelopeEntry>(height)?;
        for x_start in (0..self.width).step_by(chunk_width) {
            check_cancelled(
                is_cancelled,
                ObjectMarkerOutOfCoreDistancePhase::VerticalTransform,
            )?;
            let columns = self.vertical_chunk_width.min(self.width - x_start) as usize;
            for y in 0..self.height {
                let source_offset = (u64::from(y) * u64::from(self.width) + u64::from(x_start)) * 4;
                files
                    .horizontal
                    .seek(SeekFrom::Start(source_offset))
                    .and_then(|_| files.horizontal.read_exact(&mut row_bytes[..columns * 4]))
                    .map_err(ObjectMarkerOutOfCoreDistanceError::ScratchIo)?;
                let row = y as usize * chunk_width;
                for column in 0..columns {
                    let offset = column * 4;
                    site_block[row + column] =
                        u32::from_le_bytes(row_bytes[offset..offset + 4].try_into().unwrap());
                }
            }
            for column in 0..columns {
                let count = build_envelope(
                    x_start + column as u32,
                    height,
                    chunk_width,
                    column,
                    &site_block,
                    &mut envelope,
                );
                evaluate_envelope(
                    x_start + column as u32,
                    height,
                    chunk_width,
                    column,
                    count,
                    &envelope,
                    &mut distance_block,
                );
            }
            for y in 0..self.height {
                let row = y as usize * chunk_width;
                let file_offset = (u64::from(y) * u64::from(self.width) + u64::from(x_start)) * 4;
                files
                    .distance
                    .seek(SeekFrom::Start(file_offset))
                    .map_err(ObjectMarkerOutOfCoreDistanceError::ScratchIo)?;
                for column in 0..columns {
                    row_bytes[column * 4..column * 4 + 4]
                        .copy_from_slice(&distance_block[row + column].to_le_bytes());
                }
                files
                    .distance
                    .write_all(&row_bytes[..columns * 4])
                    .map_err(ObjectMarkerOutOfCoreDistanceError::ScratchIo)?;
            }
        }
        Ok(())
    }

    fn emit<K, C>(
        self,
        files: &mut DistanceFiles,
        sink: &mut K,
        is_cancelled: &mut C,
    ) -> Result<(), ObjectMarkerOutOfCoreDistanceError>
    where
        K: ObjectMarkerOutOfCoreDistancePageSink,
        C: FnMut(ObjectMarkerOutOfCoreDistancePhase) -> bool,
    {
        let max_page = usize::try_from(self.maximum_page_pixels)
            .map_err(|_| ObjectMarkerOutOfCoreDistanceError::AllocationFailure)?;
        let mut foreground = allocate::<u8>(max_page)?;
        let mut distance = allocate::<f32>(max_page)?;
        let row_byte_count = (self.page_width as usize)
            .checked_mul(4)
            .ok_or(ObjectMarkerOutOfCoreDistanceError::SizeOverflow)?;
        let mut row_bytes = allocate::<u8>(row_byte_count)?;
        for page_index in 0..self.page_count {
            check_cancelled(is_cancelled, ObjectMarkerOutOfCoreDistancePhase::EmitPages)?;
            let page = self.page(page_index);
            let count = page.extent[0] as usize * page.extent[1] as usize;
            read_u8_page(&mut files.mask, self.width, page, &mut foreground[..count])
                .and_then(|_| {
                    read_f32_page(
                        &mut files.distance,
                        self.width,
                        page,
                        &mut distance[..count],
                        &mut row_bytes,
                    )
                })
                .map_err(ObjectMarkerOutOfCoreDistanceError::ScratchIo)?;
            sink.write_page(
                page_index,
                page.origin,
                page.extent,
                &distance[..count],
                &foreground[..count],
            )
            .map_err(|source| ObjectMarkerOutOfCoreDistanceError::SinkIo {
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

#[derive(Clone, Copy, Default)]
struct EnvelopeEntry {
    site_y: u32,
    site_x: u32,
    start: i64,
}

struct DistanceFiles {
    mask: ScratchFile,
    horizontal: ScratchFile,
    distance: ScratchFile,
}

impl DistanceFiles {
    fn create<F>(
        plan: ObjectMarkerOutOfCoreDistancePlan,
        directory: &Path,
        scratch_factory: &mut F,
    ) -> io::Result<Self>
    where
        F: FnMut(PathBuf, u64) -> io::Result<ScratchFile>,
    {
        let pixels = u64::from(plan.width) * u64::from(plan.height);
        Ok(Self {
            mask: scratch_factory(directory.join("mask.bin"), pixels)?,
            horizontal: scratch_factory(directory.join("horizontal.bin"), pixels * 4)?,
            distance: scratch_factory(directory.join("distance.bin"), pixels * 4)?,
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

fn read_f32_page(
    file: &mut dyn ScratchIo,
    width: u32,
    page: Page,
    values: &mut [f32],
    row_bytes: &mut [u8],
) -> io::Result<()> {
    for row in 0..page.extent[1] {
        let offset =
            (u64::from(page.origin[1] + row) * u64::from(width) + u64::from(page.origin[0])) * 4;
        let start = row as usize * page.extent[0] as usize;
        file.seek(SeekFrom::Start(offset))?;
        let byte_count = page.extent[0] as usize * 4;
        file.read_exact(&mut row_bytes[..byte_count])?;
        for (index, value) in values[start..start + page.extent[0] as usize]
            .iter_mut()
            .enumerate()
        {
            let offset = index * 4;
            *value = f32::from_le_bytes(row_bytes[offset..offset + 4].try_into().unwrap());
        }
    }
    Ok(())
}

fn build_envelope(
    x: u32,
    height: usize,
    stride: usize,
    column: usize,
    sites: &[u32],
    envelope: &mut [EnvelopeEntry],
) -> usize {
    let mut count = 0;
    for y in 0..height {
        let site_x = sites[y * stride + column];
        if site_x == u32::MAX {
            continue;
        }
        let mut start = i64::MIN;
        while count > 0 {
            let previous = envelope[count - 1];
            let numerator = squared_delta(x, site_x) as i128 + y as i128 * y as i128
                - squared_delta(x, previous.site_x) as i128
                - previous.site_y as i128 * previous.site_y as i128;
            let denominator = 2_i128 * (y as i128 - previous.site_y as i128);
            start = div_ceil(numerator, denominator).clamp(-1, height as i128) as i64;
            if start > previous.start {
                break;
            }
            count -= 1;
        }
        if count == 0 {
            start = i64::MIN;
        }
        envelope[count] = EnvelopeEntry {
            site_y: y as u32,
            site_x,
            start,
        };
        count += 1;
    }
    count
}

fn evaluate_envelope(
    x: u32,
    height: usize,
    stride: usize,
    column: usize,
    count: usize,
    envelope: &[EnvelopeEntry],
    distances: &mut [f32],
) {
    if count == 0 {
        for y in 0..height {
            distances[y * stride + column] = f32::INFINITY;
        }
        return;
    }
    let mut active = 0;
    for y in 0..height {
        while active + 1 < count && (y as i64) >= envelope[active + 1].start {
            active += 1;
        }
        let site = envelope[active];
        let squared =
            squared_delta(x, site.site_x) + u128::from((y as u32).abs_diff(site.site_y)).pow(2);
        distances[y * stride + column] = (squared as f32).sqrt();
    }
}

fn squared_delta(left: u32, right: u32) -> u128 {
    let delta = i128::from(left) - i128::from(right);
    (delta * delta) as u128
}

fn div_ceil(numerator: i128, denominator: i128) -> i128 {
    let quotient = numerator.div_euclid(denominator);
    if numerator.rem_euclid(denominator) == 0 {
        quotient
    } else {
        quotient + 1
    }
}

fn allocate<T: Default + Clone>(
    capacity: usize,
) -> Result<Vec<T>, ObjectMarkerOutOfCoreDistanceError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| ObjectMarkerOutOfCoreDistanceError::AllocationFailure)?;
    values.resize(capacity, T::default());
    Ok(values)
}

fn check_budget(
    kind: ObjectMarkerOutOfCoreDistanceBudgetKind,
    required_bytes: u64,
    maximum_bytes: u64,
) -> Result<(), ObjectMarkerOutOfCoreDistanceError> {
    if required_bytes > maximum_bytes {
        return Err(ObjectMarkerOutOfCoreDistanceError::BudgetExceeded {
            kind,
            required_bytes,
            maximum_bytes,
        });
    }
    Ok(())
}

fn check_cancelled<C: FnMut(ObjectMarkerOutOfCoreDistancePhase) -> bool>(
    callback: &mut C,
    phase: ObjectMarkerOutOfCoreDistancePhase,
) -> Result<(), ObjectMarkerOutOfCoreDistanceError> {
    if callback(phase) {
        Err(ObjectMarkerOutOfCoreDistanceError::Cancelled { phase })
    } else {
        Ok(())
    }
}

fn abort_sink<K: ObjectMarkerOutOfCoreDistancePageSink>(
    sink: &mut K,
    failure: ObjectMarkerOutOfCoreDistanceError,
) -> ObjectMarkerOutOfCoreDistanceError {
    match sink.abort() {
        Ok(()) => failure,
        Err(abort) => ObjectMarkerOutOfCoreDistanceError::AbortFailed {
            failure: Box::new(failure),
            abort,
        },
    }
}

fn cleanup_before_sink(
    temporary: &mut TemporaryScratch,
    failure: ObjectMarkerOutOfCoreDistanceError,
) -> ObjectMarkerOutOfCoreDistanceError {
    match temporary.cleanup() {
        Ok(()) => failure,
        Err(cleanup) => ObjectMarkerOutOfCoreDistanceError::CleanupFailed {
            failure: Box::new(failure),
            cleanup,
        },
    }
}

fn cleanup_after_abort(
    temporary: &mut TemporaryScratch,
    failure: ObjectMarkerOutOfCoreDistanceError,
) -> ObjectMarkerOutOfCoreDistanceError {
    match temporary.cleanup() {
        Ok(()) => failure,
        Err(cleanup) => ObjectMarkerOutOfCoreDistanceError::CleanupFailed {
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
            let id = SCRATCH_SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(
                "motionforge-object-distance-{}-{id}",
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
        Create,
        Read,
        Write,
    }

    struct FaultScratch {
        file: File,
        fail_read: bool,
        fail_write: bool,
    }

    impl Read for FaultScratch {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            if self.fail_read {
                return Err(io::Error::other("injected scratch read failure"));
            }
            self.file.read(buffer)
        }
    }

    impl Write for FaultScratch {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            if self.fail_write {
                return Err(io::Error::other("injected scratch write failure"));
            }
            self.file.write(buffer)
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
        mask: Vec<u8>,
        fail: bool,
        requests: usize,
    }

    impl ObjectMarkerOutOfCoreDistancePageSource for MemorySource {
        fn read_page(
            &mut self,
            _page_index: u64,
            origin: [u32; 2],
            extent: [u32; 2],
            destination: &mut [u8],
        ) -> io::Result<()> {
            self.requests += 1;
            if self.fail {
                return Err(io::Error::other("injected source failure"));
            }
            for y in 0..extent[1] as usize {
                for x in 0..extent[0] as usize {
                    let local = y * extent[0] as usize + x;
                    let global = (origin[1] as usize + y) * self.width + origin[0] as usize + x;
                    destination[local] = self.mask[global];
                }
            }
            Ok(())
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
        width: usize,
        distances: Vec<f32>,
        foreground: Vec<u8>,
    }

    impl ObjectMarkerOutOfCoreDistancePageSink for MemorySink {
        fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
            self.begins += 1;
            self.width = extent[0] as usize;
            let pixels = extent[0] as usize * extent[1] as usize;
            self.distances = vec![f32::NAN; pixels];
            self.foreground = vec![u8::MAX; pixels];
            Ok(())
        }

        fn write_page(
            &mut self,
            _page_index: u64,
            origin: [u32; 2],
            extent: [u32; 2],
            distance: &[f32],
            foreground: &[u8],
        ) -> io::Result<()> {
            self.writes += 1;
            if self.fail_write {
                return Err(io::Error::other("injected sink failure"));
            }
            for y in 0..extent[1] as usize {
                for x in 0..extent[0] as usize {
                    let local = y * extent[0] as usize + x;
                    let global = (origin[1] as usize + y) * self.width + origin[0] as usize + x;
                    self.distances[global] = distance[local];
                    self.foreground[global] = foreground[local];
                }
            }
            Ok(())
        }

        fn commit(&mut self) -> io::Result<()> {
            self.commits += 1;
            if self.fail_commit {
                Err(io::Error::other("injected commit failure"))
            } else {
                Ok(())
            }
        }

        fn abort(&mut self) -> io::Result<()> {
            self.aborts += 1;
            if self.fail_abort {
                Err(io::Error::other("injected abort failure"))
            } else {
                Ok(())
            }
        }
    }

    fn temp_parent() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "motionforge-object-distance-unit-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        path
    }

    fn options(
        plan: ObjectMarkerOutOfCoreDistancePlan,
        directory: &Path,
    ) -> ObjectMarkerOutOfCoreDistanceOptions {
        ObjectMarkerOutOfCoreDistanceOptions {
            scratch_directory: directory.to_path_buf(),
            maximum_scratch_bytes: plan.scratch_bytes(),
            maximum_page_working_bytes: plan.maximum_page_working_bytes(),
            page_order: ObjectMarkerOutOfCorePageOrder::Reverse,
        }
    }

    fn fault_factory(fault: ScratchFault) -> impl FnMut(PathBuf, u64) -> io::Result<ScratchFile> {
        move |path, bytes| {
            if matches!(fault, ScratchFault::Create)
                && path
                    .file_name()
                    .is_some_and(|name| name == "horizontal.bin")
            {
                return Err(io::Error::other("injected scratch create failure"));
            }
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(path.clone())?;
            file.set_len(bytes)?;
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default();
            Ok(Box::new(FaultScratch {
                file,
                fail_read: matches!(fault, ScratchFault::Read) && name == "distance.bin",
                fail_write: matches!(fault, ScratchFault::Write) && name == "mask.bin",
            }))
        }
    }

    fn reference(mask: &[u8], width: usize) -> Vec<f32> {
        let backgrounds = mask
            .iter()
            .enumerate()
            .filter_map(|(index, &value)| (value == 0).then_some((index % width, index / width)))
            .collect::<Vec<_>>();
        mask.iter()
            .enumerate()
            .map(|(index, &value)| {
                if value == 0 {
                    return 0.0;
                }
                if backgrounds.is_empty() {
                    return f32::INFINITY;
                }
                let x = index % width;
                let y = index / width;
                backgrounds
                    .iter()
                    .map(|&(bx, by)| {
                        let dx = x.abs_diff(bx) as f32;
                        let dy = y.abs_diff(by) as f32;
                        (dx * dx + dy * dy).sqrt()
                    })
                    .fold(f32::INFINITY, f32::min)
            })
            .collect()
    }

    #[test]
    fn squared_axis_delta_is_widened_before_multiplication() {
        let maximum = u128::from(u32::MAX);
        assert_eq!(squared_delta(0, u32::MAX), maximum * maximum);
    }

    #[test]
    fn planner_accepts_the_full_nonzero_u32_label_domain() {
        let plan = ObjectMarkerOutOfCoreDistancePlan::new(u32::MAX, 1, u32::MAX, 1).unwrap();
        assert_eq!(plan.page_count(), 1);
        assert_eq!(plan.scratch_bytes(), u64::from(u32::MAX) * 9);
    }

    #[test]
    fn every_three_by_three_mask_matches_independent_nearest_background_reference() {
        let directory = temp_parent();
        let plan = ObjectMarkerOutOfCoreDistancePlan::new(3, 3, 2, 2).unwrap();
        for bits in 0..1_u16 << 9 {
            let mask = (0..9)
                .map(|index| ((bits >> index) & 1) as u8)
                .collect::<Vec<_>>();
            let mut source = MemorySource {
                width: 3,
                mask: mask.clone(),
                fail: false,
                requests: 0,
            };
            let mut sink = MemorySink::default();
            plan.execute(&mut source, &mut sink, &options(plan, &directory), |_| {
                false
            })
            .unwrap();
            assert_eq!(source.requests, 4, "mask pattern {bits:#05x}");
            assert_eq!(
                sink.foreground, mask,
                "foreground for mask pattern {bits:#05x}"
            );
            assert_eq!(
                sink.distances,
                reference(&mask, 3),
                "mask pattern {bits:#05x}"
            );
            assert_eq!((sink.begins, sink.commits, sink.aborts), (1, 1, 0));
        }
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
        fs::remove_dir(directory).unwrap();
    }

    #[test]
    fn source_failure_and_pre_emit_cancellation_do_not_publish_partial_pages() {
        let directory = temp_parent();
        let plan = ObjectMarkerOutOfCoreDistancePlan::new(3, 3, 2, 2).unwrap();
        let mut source = MemorySource {
            width: 3,
            mask: vec![0; 9],
            fail: true,
            requests: 0,
        };
        let mut sink = MemorySink::default();
        let error = plan
            .execute(&mut source, &mut sink, &options(plan, &directory), |_| {
                false
            })
            .unwrap_err();
        assert!(matches!(
            error,
            ObjectMarkerOutOfCoreDistanceError::SourceIo { page_index: 3, .. }
        ));
        assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);

        source.fail = false;
        sink = MemorySink::default();
        let error = plan
            .execute(
                &mut source,
                &mut sink,
                &options(plan, &directory),
                |phase| phase == ObjectMarkerOutOfCoreDistancePhase::EmitPages,
            )
            .unwrap_err();
        assert!(matches!(
            error,
            ObjectMarkerOutOfCoreDistanceError::Cancelled {
                phase: ObjectMarkerOutOfCoreDistancePhase::EmitPages
            }
        ));
        assert_eq!((sink.begins, sink.commits, sink.aborts), (1, 0, 1));
        assert_eq!(sink.writes, 0);
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
        fs::remove_dir(directory).unwrap();
    }

    #[test]
    fn sink_write_failure_aborts_once_and_cleans_scratch() {
        let directory = temp_parent();
        let plan = ObjectMarkerOutOfCoreDistancePlan::new(3, 3, 2, 2).unwrap();
        let mut source = MemorySource {
            width: 3,
            mask: vec![0; 9],
            fail: false,
            requests: 0,
        };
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
            ObjectMarkerOutOfCoreDistanceError::SinkIo {
                page_index: Some(0),
                ..
            }
        ));
        assert_eq!((sink.begins, sink.commits, sink.aborts), (1, 0, 1));
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
        fs::remove_dir(directory).unwrap();
    }

    #[test]
    fn invalid_mask_is_rejected_before_sink_begin() {
        let directory = temp_parent();
        let plan = ObjectMarkerOutOfCoreDistancePlan::new(3, 3, 2, 2).unwrap();
        let mut source = MemorySource {
            width: 3,
            mask: vec![2; 9],
            fail: false,
            requests: 0,
        };
        let mut sink = MemorySink::default();
        let error = plan
            .execute(&mut source, &mut sink, &options(plan, &directory), |_| {
                false
            })
            .unwrap_err();
        assert!(matches!(
            error,
            ObjectMarkerOutOfCoreDistanceError::InvalidMaskValue {
                page_index: 3,
                pixel_index: 0,
                value: 2
            }
        ));
        assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
        fs::remove_dir(directory).unwrap();
    }

    #[test]
    fn commit_and_abort_failures_are_both_preserved() {
        let directory = temp_parent();
        let plan = ObjectMarkerOutOfCoreDistancePlan::new(1, 1, 1, 1).unwrap();
        let mut source = MemorySource {
            width: 1,
            mask: vec![0],
            fail: false,
            requests: 0,
        };
        let mut sink = MemorySink {
            fail_commit: true,
            fail_abort: true,
            ..MemorySink::default()
        };
        let error = plan
            .execute(&mut source, &mut sink, &options(plan, &directory), |_| {
                false
            })
            .unwrap_err();
        assert!(matches!(
            error,
            ObjectMarkerOutOfCoreDistanceError::AbortFailed {
                failure,
                ..
            } if matches!(
                *failure,
                ObjectMarkerOutOfCoreDistanceError::SinkIo {
                    page_index: None,
                    ..
                }
            )
        ));
        assert_eq!((sink.begins, sink.commits, sink.aborts), (1, 1, 1));
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
        fs::remove_dir(directory).unwrap();
    }

    #[test]
    fn scratch_create_and_write_failures_clean_partial_files_before_sink_begin() {
        let plan = ObjectMarkerOutOfCoreDistancePlan::new(3, 3, 2, 2).unwrap();
        for fault in [ScratchFault::Create, ScratchFault::Write] {
            let directory = temp_parent();
            let mut source = MemorySource {
                width: 3,
                mask: vec![0; 9],
                fail: false,
                requests: 0,
            };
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
                ObjectMarkerOutOfCoreDistanceError::ScratchIo(_)
            ));
            assert_eq!((sink.begins, sink.commits, sink.aborts), (0, 0, 0));
            assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
            fs::remove_dir(directory).unwrap();
        }
    }

    #[test]
    fn scratch_read_failure_after_begin_aborts_and_cleans_files() {
        let directory = temp_parent();
        let plan = ObjectMarkerOutOfCoreDistancePlan::new(3, 3, 2, 2).unwrap();
        let mut source = MemorySource {
            width: 3,
            mask: vec![0; 9],
            fail: false,
            requests: 0,
        };
        let mut sink = MemorySink::default();
        let mut factory = fault_factory(ScratchFault::Read);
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
            ObjectMarkerOutOfCoreDistanceError::ScratchIo(_)
        ));
        assert_eq!((sink.begins, sink.commits, sink.aborts), (1, 0, 1));
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
        fs::remove_dir(directory).unwrap();
    }
}
