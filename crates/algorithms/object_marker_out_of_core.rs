//! Checked storage planning for page-supplied Object Marker component labeling.

use super::scratch_io::{ScratchIoByteCounts, create_counted_scratch_file};

use std::{
    error::Error,
    fmt,
    fs::{self, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const U32_IO_CHUNK_WORDS: usize = 1024;
const U32_IO_BUFFER_BYTES: usize = U32_IO_CHUNK_WORDS * 4;
const MARKER_STATS_RECORD_BYTES: usize = 12;
const MARKER_STATS_RANGE_RECORDS: usize = U32_IO_BUFFER_BYTES / MARKER_STATS_RECORD_BYTES;
const MARKER_STATS_RANGE_BYTES: usize = MARKER_STATS_RANGE_RECORDS * MARKER_STATS_RECORD_BYTES;
const MARKER_STATS_EXPLICIT_PEAK: u32 = 1;
const MARKER_STATS_INITIALIZED: u32 = 1 << 31;

/// A checked upper bound for scratch required by page-local labels, global parents, and seam pairs.
///
/// This plan does not imply that the full Object Marker pipeline is out-of-core: callers must
/// still provide a page-supplied binary mask, and distance/threshold/watershed stages are separate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreCclPlan {
    width: u32,
    height: u32,
    page_width: u32,
    page_height: u32,
    page_count: u64,
    maximum_page_pixels: u64,
    maximum_page_working_bytes: u64,
    canonical_label_count: u64,
    label_scratch_bytes: u64,
    parent_scratch_bytes: u64,
    seam_scratch_bytes: u64,
    scratch_bytes: u64,
}

/// Errors returned while validating an out-of-core CCL plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerOutOfCoreError {
    /// Image or page dimensions must be nonzero.
    InvalidExtent,
    /// The number of pixels cannot be represented by canonical nonzero `u32` component IDs.
    ExtentOverflow,
    /// A checked scratch-size calculation overflowed `u64`.
    ScratchSizeOverflow,
    /// The required persistent scratch exceeds the caller's quota.
    ScratchQuotaExceeded {
        /// Bytes required for the planned allocation or payload.
        required_bytes: u64,
        /// Maximum bytes allowed by the caller's budget.
        maximum_bytes: u64,
    },
}

impl fmt::Display for ObjectMarkerOutOfCoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidExtent => formatter.write_str("image and page extents must be nonzero"),
            Self::ExtentOverflow => formatter
                .write_str("image extent exceeds the nonzero u32 canonical component-label range"),
            Self::ScratchSizeOverflow => {
                formatter.write_str("out-of-core CCL scratch size overflowed")
            }
            Self::ScratchQuotaExceeded {
                required_bytes,
                maximum_bytes,
            } => write!(
                formatter,
                "out-of-core CCL requires {required_bytes} scratch bytes; quota is {maximum_bytes}"
            ),
        }
    }
}

impl Error for ObjectMarkerOutOfCoreError {}

/// Foreground connectivity used by page-local labeling and global seam unions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerConnectivity {
    /// Pixels are connected through horizontal and vertical neighbors only.
    Four,
    /// Diagonal neighbors also connect components, including diagonal tile-corner contacts.
    Eight,
}

/// Deterministic order in which the executor requests source pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerOutOfCorePageOrder {
    /// Request pages from top-left to bottom-right.
    RowMajor,
    /// Request pages from bottom-right to top-left.
    Reverse,
}

/// Payload category rejected by the out-of-core execution budget preflight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerOutOfCoreBudgetKind {
    /// Persistent label, parent, and seam-log file payload.
    ScratchPayload,
    /// Peak accounted resident page-working buffers.
    PageWorkingSet,
}

/// One exact page request; coordinates and extent are derived from the CCL plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCorePage {
    /// Row-major page identity.
    pub index: u64,
    /// Global image coordinate of the page core's upper-left pixel.
    pub origin: [u32; 2],
    /// Core width and height, clipped at the image's right and bottom edges.
    pub extent: [u32; 2],
}

/// Source of tightly packed binary mask pages.
///
/// The executor requests each row-major page exactly once in the configured order. Implementors
/// must fill every destination byte with `0` or `1`; the executor initializes the destination with
/// an invalid sentinel and rejects incomplete or non-binary writes.
pub trait ObjectMarkerOutOfCorePageSource {
    /// Reads one requested mask page into the provided tightly packed row-major buffer.
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        destination: &mut [u8],
    ) -> io::Result<()>;
}

/// Transactional consumer of complete, canonical label pages.
///
/// `write_page` must consume the borrowed page before returning. `commit` must publish all pages
/// atomically; an error must leave the transaction abortable and unpublished.
pub trait ObjectMarkerOutOfCorePageSink {
    /// Begins an unpublished output transaction for the complete image.
    ///
    /// An error must leave no transaction or staged output behind.
    fn begin(&mut self, extent: [u32; 2], page_count: u64) -> io::Result<()>;
    /// Writes one borrowed page of canonical labels.
    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        labels: &[u32],
    ) -> io::Result<()>;
    /// Atomically publishes all pages written in this transaction.
    fn commit(&mut self) -> io::Result<()>;
    /// Discards all pages written since `begin`.
    fn abort(&mut self) -> io::Result<()>;
}

/// Caller-owned limits and temporary-file location for one out-of-core CCL execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreCclOptions {
    /// Existing directory in which exclusive temporary scratch files may be created.
    pub scratch_directory: PathBuf,
    /// Maximum logical payload size of all simultaneously reserved scratch files.
    pub maximum_scratch_bytes: u64,
    /// Maximum accounted resident page-buffer payload.
    pub maximum_page_working_bytes: u64,
    /// Pixel connectivity for the page-local and seam phases.
    pub connectivity: ObjectMarkerConnectivity,
    /// Source visitation order. Final sink pages are always emitted row-major.
    pub page_order: ObjectMarkerOutOfCorePageOrder,
}

/// Successful out-of-core CCL execution accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreCclReport {
    /// Number of globally connected foreground components.
    pub component_count: u64,
    /// Number of requested and emitted pages.
    pub page_count: u64,
    /// Reserved persistent scratch payload bytes.
    pub scratch_bytes: u64,
    /// Maximum accounted resident page-buffer payload bytes.
    pub page_working_bytes: u64,
    /// Number of foreground pixel-adjacency pairs recorded across page boundaries.
    pub seam_pair_count: u64,
}

/// Phase reported when a transactional sink abort also fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectMarkerOutOfCorePhase {
    /// A source page was being read or labeled.
    ReadPages,
    /// Cross-page equivalences were being discovered or resolved.
    ResolveSeams,
    /// Canonical labels were being remapped and written.
    RemapPages,
    /// Temporary scratch cleanup was running before output commit.
    Cleanup,
    /// The sink commit operation failed.
    Commit,
    /// Global component marker statistics are being accumulated.
    CollectStatistics,
    /// Canonical marker pages are being written.
    EmitFallback,
}

/// Failure in one stage of out-of-core CCL before transactional output was published.
#[derive(Debug)]
pub enum ObjectMarkerOutOfCoreFailure {
    /// Scratch creation, access, or cleanup failed.
    ScratchIo(io::Error),
    /// A source page read failed.
    SourceIo {
        /// Index of the source page that failed to load.
        page_index: u64,
        /// Underlying I/O error.
        source: io::Error,
    },
    /// A sink operation failed.
    SinkIo {
        /// Processing phase in which the operation failed or was cancelled.
        phase: ObjectMarkerOutOfCorePhase,
        /// Output page index, or `None` for an operation not specific to a page.
        page_index: Option<u64>,
        /// Underlying I/O error.
        source: io::Error,
    },
    /// The source left a byte unwritten or supplied a value other than zero or one.
    InvalidMaskValue {
        /// Index of the source page containing the invalid mask byte.
        page_index: u64,
        /// Zero-based pixel offset within the source page.
        pixel_index: usize,
        /// Invalid value supplied by the source page.
        value: u8,
    },
    /// Cancellation was observed during the reported phase.
    Cancelled {
        /// Processing phase in which the operation failed or was cancelled.
        phase: ObjectMarkerOutOfCorePhase,
    },
    /// The number of recorded seam edges exceeded the checked plan bound.
    SeamCapacityExceeded,
    /// Scratch state contained an invalid ID, pointer, or parent cycle.
    CorruptScratch,
    /// A page-sized host buffer could not be reserved.
    AllocationFailure,
    /// A source label is outside the nonzero canonical ID range.
    InvalidCanonicalLabel {
        /// Index of the source page containing the invalid label.
        page_index: u64,
        /// Zero-based pixel offset within the source page.
        pixel_index: usize,
        /// Source label outside the canonical nonzero ID range.
        label: u32,
    },
    /// An explicit-peak byte is not zero or one.
    InvalidPeakValue {
        /// Index of the source page containing the invalid peak byte.
        page_index: u64,
        /// Zero-based pixel offset within the source page.
        pixel_index: usize,
        /// Invalid value supplied by the source page.
        value: u8,
    },
    /// A foreground pixel has a NaN or negative-infinity distance value.
    NonFiniteDistance {
        /// Index of the source page containing the non-finite distance.
        page_index: u64,
        /// Zero-based pixel offset within the source page.
        pixel_index: usize,
        /// Invalid value supplied by the source page.
        value: f32,
    },
}

/// Errors returned by an out-of-core CCL execution.
#[derive(Debug)]
pub enum ObjectMarkerOutOfCoreRunError {
    /// A plan or memory budget was rejected before reading a page or beginning a sink transaction.
    BudgetExceeded {
        /// Payload category whose budget was exceeded.
        kind: ObjectMarkerOutOfCoreBudgetKind,
        /// Bytes required for the planned allocation or payload.
        required_bytes: u64,
        /// Maximum bytes allowed by the caller's budget.
        maximum_bytes: u64,
    },
    /// The scratch directory does not exist or is not a directory.
    InvalidScratchDirectory,
    /// The sink rejected transaction setup; no output was published.
    Begin(io::Error),
    /// Execution failed and the sink transaction was successfully aborted.
    Failed(ObjectMarkerOutOfCoreFailure),
    /// Execution failed and sink abort also failed; both typed I/O causes are preserved.
    AbortFailed {
        /// Original failure preserved alongside the subsequent error.
        failure: ObjectMarkerOutOfCoreFailure,
        /// I/O error returned while aborting the sink transaction.
        abort: io::Error,
    },
}

impl fmt::Display for ObjectMarkerOutOfCoreRunError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BudgetExceeded {
                kind,
                required_bytes,
                maximum_bytes,
            } => write!(
                formatter,
                "out-of-core CCL {kind:?} requires {required_bytes} bytes; configured budget is {maximum_bytes}"
            ),
            Self::InvalidScratchDirectory => {
                formatter.write_str("out-of-core CCL scratch path must be an existing directory")
            }
            Self::Begin(error) => write!(formatter, "out-of-core CCL sink begin failed: {error}"),
            Self::Failed(failure) => write!(formatter, "out-of-core CCL failed: {failure}"),
            Self::AbortFailed { failure, abort } => write!(
                formatter,
                "out-of-core CCL failed ({failure}) and sink abort also failed: {abort}"
            ),
        }
    }
}

impl Error for ObjectMarkerOutOfCoreRunError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Begin(error) => Some(error),
            Self::Failed(failure) => Some(failure),
            Self::AbortFailed { failure, .. } => Some(failure),
            _ => None,
        }
    }
}

impl fmt::Display for ObjectMarkerOutOfCoreFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ScratchIo(error) => write!(formatter, "scratch I/O: {error}"),
            Self::SourceIo { page_index, source } => {
                write!(formatter, "source page {page_index}: {source}")
            }
            Self::SinkIo {
                phase,
                page_index,
                source,
            } => {
                write!(formatter, "sink {phase:?} page {page_index:?}: {source}")
            }
            Self::InvalidMaskValue {
                page_index,
                pixel_index,
                value,
            } => write!(
                formatter,
                "source page {page_index} pixel {pixel_index} contains non-binary value {value}"
            ),
            Self::Cancelled { phase } => write!(formatter, "cancelled during {phase:?}"),
            Self::SeamCapacityExceeded => formatter.write_str("seam equivalence capacity exceeded"),
            Self::CorruptScratch => formatter.write_str("scratch CCL state is corrupt"),
            Self::AllocationFailure => {
                formatter.write_str("out-of-core CCL page allocation failed")
            }
            Self::InvalidCanonicalLabel {
                page_index,
                pixel_index,
                label,
            } => write!(
                formatter,
                "page {page_index} pixel {pixel_index} has invalid canonical label {label}"
            ),
            Self::InvalidPeakValue {
                page_index,
                pixel_index,
                value,
            } => write!(
                formatter,
                "page {page_index} pixel {pixel_index} has invalid explicit-peak value {value}"
            ),
            Self::NonFiniteDistance {
                page_index,
                pixel_index,
                value,
            } => write!(
                formatter,
                "page {page_index} pixel {pixel_index} has invalid distance {value}"
            ),
        }
    }
}

impl Error for ObjectMarkerOutOfCoreFailure {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::ScratchIo(error) | Self::SourceIo { source: error, .. } => Some(error),
            Self::SinkIo { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl ObjectMarkerOutOfCoreCclPlan {
    /// Computes a checked persistent-scratch and page-working-set plan for arbitrary page dimensions.
    ///
    /// Scratch includes one `u32` provisional label per image pixel, one `u32` global parent
    /// slot per possible nonzero label plus the background slot, and two `u32` IDs per possible
    /// cross-page 8-neighbor edge. A real execution must reserve this full amount before reading
    /// the source or beginning publication.
    pub fn new(
        width: u32,
        height: u32,
        page_width: u32,
        page_height: u32,
    ) -> Result<Self, ObjectMarkerOutOfCoreError> {
        if width == 0 || height == 0 || page_width == 0 || page_height == 0 {
            return Err(ObjectMarkerOutOfCoreError::InvalidExtent);
        }
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or(ObjectMarkerOutOfCoreError::ExtentOverflow)?;
        if pixels > u64::from(u32::MAX) {
            return Err(ObjectMarkerOutOfCoreError::ExtentOverflow);
        }
        let page_count = u64::from(width.div_ceil(page_width))
            .checked_mul(u64::from(height.div_ceil(page_height)))
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let maximum_page_pixels = u64::from(width.min(page_width))
            .checked_mul(u64::from(height.min(page_height)))
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let maximum_halo_width = u64::from(width.min(page_width))
            .checked_add(2)
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let maximum_halo_height = u64::from(height.min(page_height))
            .checked_add(2)
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let halo_bytes = maximum_halo_width
            .checked_mul(maximum_halo_height)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let halo_row_bytes = maximum_halo_width
            .checked_mul(4)
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let local_labeling_bytes = maximum_page_pixels
            .checked_mul(9)
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let remap_bytes = maximum_page_pixels
            .checked_mul(8)
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let seam_bytes = halo_bytes
            .checked_add(halo_row_bytes)
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let maximum_page_working_bytes = local_labeling_bytes
            .max(remap_bytes)
            .max(seam_bytes)
            .checked_add(U32_IO_BUFFER_BYTES as u64)
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let seam_pairs = seam_edge_capacity(width, height, page_width, page_height)
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let label_scratch_bytes = pixels
            .checked_mul(4)
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let parent_scratch_bytes = pixels
            .checked_add(1)
            .and_then(|count| count.checked_mul(4))
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let seam_scratch_bytes = seam_pairs
            .checked_mul(8)
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let scratch_bytes = label_scratch_bytes
            .checked_add(parent_scratch_bytes)
            .and_then(|bytes| bytes.checked_add(seam_scratch_bytes))
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;

        Ok(Self {
            width,
            height,
            page_width,
            page_height,
            page_count,
            maximum_page_pixels,
            maximum_page_working_bytes,
            canonical_label_count: pixels,
            label_scratch_bytes,
            parent_scratch_bytes,
            seam_scratch_bytes,
            scratch_bytes,
        })
    }

    /// Returns image width and height.
    pub const fn extent(self) -> (u32, u32) {
        (self.width, self.height)
    }
    /// Returns page width and height.
    pub const fn page_extent(self) -> (u32, u32) {
        (self.page_width, self.page_height)
    }
    /// Returns the number of row-major pages.
    pub const fn page_count(self) -> u64 {
        self.page_count
    }
    /// Returns the maximum number of pixels held by one page.
    pub const fn maximum_page_pixels(self) -> u64 {
        self.maximum_page_pixels
    }
    /// Returns the accounted peak buffers for page labeling, seed-index remapping, and seam work.
    pub const fn maximum_page_working_bytes(self) -> u64 {
        self.maximum_page_working_bytes
    }
    /// Returns the maximum number of nonzero canonical IDs, including sparse IDs.
    pub const fn canonical_label_count(self) -> u64 {
        self.canonical_label_count
    }
    /// Returns the provisional label-file payload size.
    pub const fn label_scratch_bytes(self) -> u64 {
        self.label_scratch_bytes
    }
    /// Returns the global parent-file payload size, including slot zero.
    pub const fn parent_scratch_bytes(self) -> u64 {
        self.parent_scratch_bytes
    }
    /// Returns the worst-case seam-equivalence log payload size.
    pub const fn seam_scratch_bytes(self) -> u64 {
        self.seam_scratch_bytes
    }
    /// Returns total persistent scratch payload bytes, excluding filesystem metadata.
    pub const fn scratch_bytes(self) -> u64 {
        self.scratch_bytes
    }

    /// Checks the full scratch requirement against a caller-owned quota.
    pub fn check_scratch_quota(self, maximum_bytes: u64) -> Result<(), ObjectMarkerOutOfCoreError> {
        if self.scratch_bytes > maximum_bytes {
            return Err(ObjectMarkerOutOfCoreError::ScratchQuotaExceeded {
                required_bytes: self.scratch_bytes,
                maximum_bytes,
            });
        }
        Ok(())
    }

    /// Labels a page-supplied binary mask with exact global canonical IDs and transactional output.
    ///
    /// The source is called once per row-major page in the selected order. Labels are not sent to
    /// the sink until all cross-page equivalences have been resolved. Scratch files are exclusively
    /// created below `options.scratch_directory` and removed before commit. The logical payload
    /// budgets exclude filesystem metadata, OS page cache, allocator slack, and driver memory.
    pub fn execute<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCoreCclOptions,
        is_cancelled: C,
    ) -> Result<ObjectMarkerOutOfCoreCclReport, ObjectMarkerOutOfCoreRunError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCorePageSink,
        C: FnMut(ObjectMarkerOutOfCorePhase) -> bool,
    {
        self.execute_with_scratch_factory(
            source,
            sink,
            options,
            is_cancelled,
            &mut create_scratch_file,
        )
    }

    /// Executes CCL while counting bytes transferred through its scratch files.
    pub fn execute_with_scratch_io_counts<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCoreCclOptions,
        is_cancelled: C,
        counts: ScratchIoByteCounts,
    ) -> Result<ObjectMarkerOutOfCoreCclReport, ObjectMarkerOutOfCoreRunError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCorePageSink,
        C: FnMut(ObjectMarkerOutOfCorePhase) -> bool,
    {
        let mut factory = |path, bytes| {
            create_counted_scratch_file(path, bytes, counts.clone())
                .map(|file| Box::new(file) as Box<dyn ScratchIo>)
        };
        self.execute_with_scratch_factory(source, sink, options, is_cancelled, &mut factory)
    }

    fn execute_with_scratch_factory<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCoreCclOptions,
        mut is_cancelled: C,
        scratch_factory: &mut dyn FnMut(PathBuf, u64) -> io::Result<Box<dyn ScratchIo>>,
    ) -> Result<ObjectMarkerOutOfCoreCclReport, ObjectMarkerOutOfCoreRunError>
    where
        S: ObjectMarkerOutOfCorePageSource,
        K: ObjectMarkerOutOfCorePageSink,
        C: FnMut(ObjectMarkerOutOfCorePhase) -> bool,
    {
        if self.scratch_bytes > options.maximum_scratch_bytes {
            return Err(ObjectMarkerOutOfCoreRunError::BudgetExceeded {
                kind: ObjectMarkerOutOfCoreBudgetKind::ScratchPayload,
                required_bytes: self.scratch_bytes,
                maximum_bytes: options.maximum_scratch_bytes,
            });
        }
        if self.maximum_page_working_bytes > options.maximum_page_working_bytes {
            return Err(ObjectMarkerOutOfCoreRunError::BudgetExceeded {
                kind: ObjectMarkerOutOfCoreBudgetKind::PageWorkingSet,
                required_bytes: self.maximum_page_working_bytes,
                maximum_bytes: options.maximum_page_working_bytes,
            });
        }
        if !options.scratch_directory.is_dir() {
            return Err(ObjectMarkerOutOfCoreRunError::InvalidScratchDirectory);
        }

        let mut temporary =
            TemporaryScratch::create(&options.scratch_directory).map_err(|error| {
                ObjectMarkerOutOfCoreRunError::Failed(ObjectMarkerOutOfCoreFailure::ScratchIo(
                    error,
                ))
            })?;
        let mut files =
            ScratchFiles::create(self, temporary.path(), scratch_factory).map_err(|error| {
                ObjectMarkerOutOfCoreRunError::Failed(ObjectMarkerOutOfCoreFailure::ScratchIo(
                    error,
                ))
            })?;
        sink.begin([self.width, self.height], self.page_count)
            .map_err(ObjectMarkerOutOfCoreRunError::Begin)?;

        let execution =
            execute_after_begin(self, source, sink, options, &mut is_cancelled, &mut files);
        drop(files);
        match execution {
            Ok(report) => {
                temporary.cleanup().map_err(|error| {
                    abort_after_failure(sink, ObjectMarkerOutOfCoreFailure::ScratchIo(error))
                })?;
                if is_cancelled(ObjectMarkerOutOfCorePhase::Commit) {
                    return Err(abort_after_failure(
                        sink,
                        ObjectMarkerOutOfCoreFailure::Cancelled {
                            phase: ObjectMarkerOutOfCorePhase::Commit,
                        },
                    ));
                }
                sink.commit().map_err(|source| {
                    abort_after_failure(
                        sink,
                        ObjectMarkerOutOfCoreFailure::SinkIo {
                            phase: ObjectMarkerOutOfCorePhase::Commit,
                            page_index: None,
                            source,
                        },
                    )
                })?;
                Ok(report)
            }
            Err(failure) => Err(abort_after_failure(sink, failure)),
        }
    }
}

/// Replay-free source of canonical labels, distances, and explicit peak flags for global fallback.
///
/// Each page is requested exactly once. Labels must already be canonical IDs produced by a
/// converged CCL stage; explicit peak bytes are restricted to zero or one. Positive-infinity
/// distances are valid and rank above finite values, matching the GPU marker fallback when an
/// image has no in-image background. NaN and negative infinity are rejected; finite negative
/// values are clamped to zero. Equal maxima use the first global row-major pixel.
pub trait ObjectMarkerOutOfCoreStatsPageSource {
    /// Reads all statistics inputs for one requested page into tightly packed row-major buffers.
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        labels: &mut [u32],
        distances: &mut [f32],
        explicit_peaks: &mut [u8],
    ) -> io::Result<()>;
}

/// Transactional sink for the final binary marker mask.
///
/// The output page contains `0` or `1` marker values; background and unselected foreground are zero.
/// The implementation must consume the borrowed page synchronously, publish all output atomically
/// in `commit`, and leave no staged output when `begin` fails.
pub trait ObjectMarkerOutOfCoreStatsPageSink {
    /// Begins an unpublished marker-mask transaction.
    fn begin(&mut self, extent: [u32; 2], page_count: u64) -> io::Result<()>;
    /// Writes one borrowed row-major binary marker page.
    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        markers: &[u8],
    ) -> io::Result<()>;
    /// Atomically publishes the complete marker mask.
    fn commit(&mut self) -> io::Result<()>;
    /// Discards all staged marker pages.
    fn abort(&mut self) -> io::Result<()>;
}

/// Caller-owned limits and scratch location for global fallback-statistics reduction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreFallbackOptions {
    /// Existing directory for exclusive temporary scratch files.
    pub scratch_directory: PathBuf,
    /// Maximum logical payload bytes for canonical labels, explicit peaks, and global statistics.
    pub maximum_scratch_bytes: u64,
    /// Maximum accounted input/output page-buffer payload.
    pub maximum_page_working_bytes: u64,
    /// Source visitation order; final marker pages are always row-major.
    pub page_order: ObjectMarkerOutOfCorePageOrder,
    /// Status of the upstream canonical CCL pass. A nonzero status suppresses fallback output.
    pub upstream_ccl_status: u32,
}

/// Checked storage and page-memory plan for one global fallback-statistics reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreFallbackPlan {
    width: u32,
    height: u32,
    page_width: u32,
    page_height: u32,
    page_count: u64,
    pixels: u64,
    maximum_page_pixels: u64,
    scratch_bytes: u64,
    maximum_page_working_bytes: u64,
}

/// Successful global marker-fallback reduction report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreFallbackReport {
    /// Number of pages consumed and emitted.
    pub page_count: u64,
    /// Number of foreground components observed in canonical labels.
    pub component_count: u64,
    /// Number of components containing at least one explicit peak.
    pub seeded_component_count: u64,
    /// Number of unseeded components receiving one deterministic fallback marker.
    pub fallback_component_count: u64,
    /// Reserved logical scratch payload bytes.
    pub scratch_bytes: u64,
    /// Maximum accounted resident page-buffer payload bytes.
    pub page_working_bytes: u64,
}

/// Errors returned by global fallback-statistics reduction.
#[derive(Debug)]
pub enum ObjectMarkerOutOfCoreFallbackError {
    /// A scratch or page-working payload budget was exceeded before source access or sink begin.
    BudgetExceeded {
        /// Payload category whose budget was exceeded.
        kind: ObjectMarkerOutOfCoreBudgetKind,
        /// Bytes required for the planned allocation or payload.
        required_bytes: u64,
        /// Maximum bytes allowed by the caller's budget.
        maximum_bytes: u64,
    },
    /// Scratch path does not refer to an existing directory.
    InvalidScratchDirectory,
    /// Sink begin failed without creating a transaction.
    Begin(io::Error),
    /// Upstream component labeling did not converge; fallback output is suppressed.
    UpstreamCclStatus {
        /// Nonzero status returned by the upstream component-labeling stage.
        status: u32,
    },
    /// Reduction failed and the sink was successfully aborted.
    Failed(ObjectMarkerOutOfCoreFailure),
    /// Reduction failed and sink abort also failed; both failures are preserved.
    AbortFailed {
        /// Original failure preserved alongside the subsequent error.
        failure: ObjectMarkerOutOfCoreFailure,
        /// I/O error returned while aborting the sink transaction.
        abort: io::Error,
    },
}

impl fmt::Display for ObjectMarkerOutOfCoreFallbackError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BudgetExceeded {
                kind,
                required_bytes,
                maximum_bytes,
            } => write!(
                formatter,
                "out-of-core marker fallback {kind:?} requires {required_bytes} bytes; budget is {maximum_bytes}"
            ),
            Self::InvalidScratchDirectory => formatter.write_str(
                "out-of-core marker fallback scratch path must be an existing directory",
            ),
            Self::Begin(error) => write!(formatter, "marker fallback sink begin failed: {error}"),
            Self::UpstreamCclStatus { status } => write!(
                formatter,
                "marker fallback suppressed because upstream CCL status is {status}"
            ),
            Self::Failed(failure) => write!(formatter, "marker fallback failed: {failure}"),
            Self::AbortFailed { failure, abort } => write!(
                formatter,
                "marker fallback failed ({failure}) and sink abort also failed: {abort}"
            ),
        }
    }
}

impl Error for ObjectMarkerOutOfCoreFallbackError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Begin(error) => Some(error),
            Self::Failed(failure) => Some(failure),
            Self::AbortFailed { failure, .. } => Some(failure),
            _ => None,
        }
    }
}

impl ObjectMarkerOutOfCoreFallbackPlan {
    /// Creates a checked plan for canonical IDs indexed by `label - 1`, matching the GPU fallback.
    pub fn new(
        width: u32,
        height: u32,
        page_width: u32,
        page_height: u32,
    ) -> Result<Self, ObjectMarkerOutOfCoreError> {
        if width == 0 || height == 0 || page_width == 0 || page_height == 0 {
            return Err(ObjectMarkerOutOfCoreError::InvalidExtent);
        }
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or(ObjectMarkerOutOfCoreError::ExtentOverflow)?;
        if pixels > u64::from(u32::MAX) {
            return Err(ObjectMarkerOutOfCoreError::ExtentOverflow);
        }
        let page_count = u64::from(width.div_ceil(page_width))
            .checked_mul(u64::from(height.div_ceil(page_height)))
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let maximum_page_pixels = u64::from(width.min(page_width))
            .checked_mul(u64::from(height.min(page_height)))
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let scratch_bytes = pixels
            .checked_mul(17)
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        let maximum_page_working_bytes = maximum_page_pixels
            .checked_mul(25)
            .and_then(|bytes| bytes.checked_add(U32_IO_BUFFER_BYTES as u64))
            .ok_or(ObjectMarkerOutOfCoreError::ScratchSizeOverflow)?;
        Ok(Self {
            width,
            height,
            page_width,
            page_height,
            page_count,
            pixels,
            maximum_page_pixels,
            scratch_bytes,
            maximum_page_working_bytes,
        })
    }

    /// Returns image width and height.
    pub const fn extent(self) -> (u32, u32) {
        (self.width, self.height)
    }
    /// Returns the number of pages.
    pub const fn page_count(self) -> u64 {
        self.page_count
    }
    /// Returns the maximum number of pixels in a page.
    pub const fn maximum_page_pixels(self) -> u64 {
        self.maximum_page_pixels
    }
    /// Returns persistent scratch payload bytes for labels, peak flags, and three-word statistics.
    pub const fn scratch_bytes(self) -> u64 {
        self.scratch_bytes
    }
    /// Returns the peak accounted page input/output working payload bytes.
    pub const fn maximum_page_working_bytes(self) -> u64 {
        self.maximum_page_working_bytes
    }

    /// Reduces global peak presence, distance maxima, and row-major argmax before publishing pages.
    pub fn execute<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCoreFallbackOptions,
        is_cancelled: C,
    ) -> Result<ObjectMarkerOutOfCoreFallbackReport, ObjectMarkerOutOfCoreFallbackError>
    where
        S: ObjectMarkerOutOfCoreStatsPageSource,
        K: ObjectMarkerOutOfCoreStatsPageSink,
        C: FnMut(ObjectMarkerOutOfCorePhase) -> bool,
    {
        self.execute_with_scratch_factory(
            source,
            sink,
            options,
            is_cancelled,
            &mut create_scratch_file,
        )
    }

    /// Executes fallback reduction while counting bytes transferred through its scratch files.
    pub fn execute_with_scratch_io_counts<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCoreFallbackOptions,
        is_cancelled: C,
        counts: ScratchIoByteCounts,
    ) -> Result<ObjectMarkerOutOfCoreFallbackReport, ObjectMarkerOutOfCoreFallbackError>
    where
        S: ObjectMarkerOutOfCoreStatsPageSource,
        K: ObjectMarkerOutOfCoreStatsPageSink,
        C: FnMut(ObjectMarkerOutOfCorePhase) -> bool,
    {
        let mut factory = |path, bytes| {
            create_counted_scratch_file(path, bytes, counts.clone())
                .map(|file| Box::new(file) as Box<dyn ScratchIo>)
        };
        self.execute_with_scratch_factory(source, sink, options, is_cancelled, &mut factory)
    }

    fn execute_with_scratch_factory<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCoreFallbackOptions,
        mut is_cancelled: C,
        scratch_factory: &mut dyn FnMut(PathBuf, u64) -> io::Result<Box<dyn ScratchIo>>,
    ) -> Result<ObjectMarkerOutOfCoreFallbackReport, ObjectMarkerOutOfCoreFallbackError>
    where
        S: ObjectMarkerOutOfCoreStatsPageSource,
        K: ObjectMarkerOutOfCoreStatsPageSink,
        C: FnMut(ObjectMarkerOutOfCorePhase) -> bool,
    {
        if options.upstream_ccl_status != 0 {
            return Err(ObjectMarkerOutOfCoreFallbackError::UpstreamCclStatus {
                status: options.upstream_ccl_status,
            });
        }
        if self.scratch_bytes > options.maximum_scratch_bytes {
            return Err(ObjectMarkerOutOfCoreFallbackError::BudgetExceeded {
                kind: ObjectMarkerOutOfCoreBudgetKind::ScratchPayload,
                required_bytes: self.scratch_bytes,
                maximum_bytes: options.maximum_scratch_bytes,
            });
        }
        if self.maximum_page_working_bytes > options.maximum_page_working_bytes {
            return Err(ObjectMarkerOutOfCoreFallbackError::BudgetExceeded {
                kind: ObjectMarkerOutOfCoreBudgetKind::PageWorkingSet,
                required_bytes: self.maximum_page_working_bytes,
                maximum_bytes: options.maximum_page_working_bytes,
            });
        }
        if !options.scratch_directory.is_dir() {
            return Err(ObjectMarkerOutOfCoreFallbackError::InvalidScratchDirectory);
        }
        let mut temporary =
            TemporaryScratch::create(&options.scratch_directory).map_err(|error| {
                ObjectMarkerOutOfCoreFallbackError::Failed(ObjectMarkerOutOfCoreFailure::ScratchIo(
                    error,
                ))
            })?;
        let mut files = FallbackScratchFiles::create(self, temporary.path(), scratch_factory)
            .map_err(|error| {
                ObjectMarkerOutOfCoreFallbackError::Failed(ObjectMarkerOutOfCoreFailure::ScratchIo(
                    error,
                ))
            })?;
        sink.begin([self.width, self.height], self.page_count)
            .map_err(ObjectMarkerOutOfCoreFallbackError::Begin)?;

        let execution = execute_fallback_after_begin(
            self,
            source,
            sink,
            options,
            &mut is_cancelled,
            &mut files,
        );
        drop(files);
        match execution {
            Ok(report) => {
                temporary.cleanup().map_err(|error| {
                    abort_fallback(sink, ObjectMarkerOutOfCoreFailure::ScratchIo(error))
                })?;
                if is_cancelled(ObjectMarkerOutOfCorePhase::Commit) {
                    return Err(abort_fallback(
                        sink,
                        ObjectMarkerOutOfCoreFailure::Cancelled {
                            phase: ObjectMarkerOutOfCorePhase::Commit,
                        },
                    ));
                }
                sink.commit().map_err(|source| {
                    abort_fallback(
                        sink,
                        ObjectMarkerOutOfCoreFailure::SinkIo {
                            phase: ObjectMarkerOutOfCorePhase::Commit,
                            page_index: None,
                            source,
                        },
                    )
                })?;
                Ok(report)
            }
            Err(failure) => Err(abort_fallback(sink, failure)),
        }
    }

    fn page(self, index: u64) -> Option<ObjectMarkerOutOfCorePage> {
        if index >= self.page_count {
            return None;
        }
        let pages_x = u64::from(self.width.div_ceil(self.page_width));
        let page_x = u32::try_from(index % pages_x).ok()?;
        let page_y = u32::try_from(index / pages_x).ok()?;
        let x = page_x.checked_mul(self.page_width)?;
        let y = page_y.checked_mul(self.page_height)?;
        Some(ObjectMarkerOutOfCorePage {
            index,
            origin: [x, y],
            extent: [
                self.page_width.min(self.width - x),
                self.page_height.min(self.height - y),
            ],
        })
    }
}

trait ScratchIo: Read + Write + Seek {}

impl<T: Read + Write + Seek> ScratchIo for T {}

type ScratchFile = Box<dyn ScratchIo>;

struct FallbackScratchFiles {
    labels: ScratchFile,
    peaks: ScratchFile,
    statistics: ScratchFile,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LocalFallbackStatistic {
    label: u32,
    maximum_distance_bits: u32,
    argmax: u32,
    has_explicit_peak: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CachedFallbackStatistic {
    label: u32,
    has_explicit_peak: u32,
    argmax: u32,
}

impl FallbackScratchFiles {
    fn create(
        plan: ObjectMarkerOutOfCoreFallbackPlan,
        directory: &Path,
        scratch_factory: &mut dyn FnMut(PathBuf, u64) -> io::Result<ScratchFile>,
    ) -> io::Result<Self> {
        let label_bytes = plan.pixels.checked_mul(4).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "canonical label scratch overflow",
            )
        })?;
        let statistic_bytes = plan.pixels.checked_mul(12).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "marker statistic scratch overflow",
            )
        })?;
        Ok(Self {
            labels: scratch_factory(directory.join("canonical-labels.bin"), label_bytes)?,
            peaks: scratch_factory(directory.join("explicit-peaks.bin"), plan.pixels)?,
            statistics: scratch_factory(directory.join("marker-statistics.bin"), statistic_bytes)?,
        })
    }
}

fn abort_fallback<K: ObjectMarkerOutOfCoreStatsPageSink>(
    sink: &mut K,
    failure: ObjectMarkerOutOfCoreFailure,
) -> ObjectMarkerOutOfCoreFallbackError {
    match sink.abort() {
        Ok(()) => ObjectMarkerOutOfCoreFallbackError::Failed(failure),
        Err(abort) => ObjectMarkerOutOfCoreFallbackError::AbortFailed { failure, abort },
    }
}

fn execute_fallback_after_begin<S, K, C>(
    plan: ObjectMarkerOutOfCoreFallbackPlan,
    source: &mut S,
    sink: &mut K,
    options: &ObjectMarkerOutOfCoreFallbackOptions,
    is_cancelled: &mut C,
    files: &mut FallbackScratchFiles,
) -> Result<ObjectMarkerOutOfCoreFallbackReport, ObjectMarkerOutOfCoreFailure>
where
    S: ObjectMarkerOutOfCoreStatsPageSource,
    K: ObjectMarkerOutOfCoreStatsPageSink,
    C: FnMut(ObjectMarkerOutOfCorePhase) -> bool,
{
    let maximum_page_pixels = usize::try_from(plan.maximum_page_pixels)
        .map_err(|_| ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
    let mut labels = allocate_vec::<u32>(maximum_page_pixels)
        .map_err(|_| ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
    let mut distances = allocate_vec::<f32>(maximum_page_pixels)
        .map_err(|_| ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
    let mut peaks = allocate_vec::<u8>(maximum_page_pixels)
        .map_err(|_| ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
    let mut local_statistics = allocate_vec::<LocalFallbackStatistic>(maximum_page_pixels)
        .map_err(|_| ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
    let mut component_count = 0_u64;
    let mut seeded_component_count = 0_u64;
    for ordinal in 0..plan.page_count {
        check_fallback_cancelled(is_cancelled, ObjectMarkerOutOfCorePhase::CollectStatistics)?;
        let page_index = match options.page_order {
            ObjectMarkerOutOfCorePageOrder::RowMajor => ordinal,
            ObjectMarkerOutOfCorePageOrder::Reverse => plan.page_count - 1 - ordinal,
        };
        let page = plan
            .page(page_index)
            .ok_or(ObjectMarkerOutOfCoreFailure::CorruptScratch)?;
        let page_pixels = (page.extent[0] as usize)
            .checked_mul(page.extent[1] as usize)
            .ok_or(ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
        labels.resize(page_pixels, u32::MAX);
        distances.resize(page_pixels, f32::NAN);
        peaks.resize(page_pixels, u8::MAX);
        labels.fill(u32::MAX);
        distances.fill(f32::NAN);
        peaks.fill(u8::MAX);
        source
            .read_page(
                page_index,
                page.origin,
                page.extent,
                &mut labels,
                &mut distances,
                &mut peaks,
            )
            .map_err(|source| ObjectMarkerOutOfCoreFailure::SourceIo { page_index, source })?;
        local_statistics.clear();
        for pixel_index in 0..page_pixels {
            if pixel_index & 1023 == 0 {
                check_fallback_cancelled(
                    is_cancelled,
                    ObjectMarkerOutOfCorePhase::CollectStatistics,
                )?;
            }
            let label = labels[pixel_index];
            let peak = peaks[pixel_index];
            if label > plan.pixels as u32 {
                return Err(ObjectMarkerOutOfCoreFailure::InvalidCanonicalLabel {
                    page_index,
                    pixel_index,
                    label,
                });
            }
            if peak > 1 {
                return Err(ObjectMarkerOutOfCoreFailure::InvalidPeakValue {
                    page_index,
                    pixel_index,
                    value: peak,
                });
            }
            if label == 0 {
                continue;
            }
            let distance = distances[pixel_index];
            if distance.is_nan() || distance == f32::NEG_INFINITY {
                return Err(ObjectMarkerOutOfCoreFailure::NonFiniteDistance {
                    page_index,
                    pixel_index,
                    value: distance,
                });
            }
            let global_index = u64::from(page.origin[1] + pixel_index as u32 / page.extent[0])
                .checked_mul(u64::from(plan.width))
                .and_then(|index| {
                    index.checked_add(u64::from(
                        page.origin[0] + pixel_index as u32 % page.extent[0],
                    ))
                })
                .ok_or(ObjectMarkerOutOfCoreFailure::CorruptScratch)?;
            let distance = if distance <= 0.0 { 0.0 } else { distance };
            local_statistics.push(LocalFallbackStatistic {
                label,
                maximum_distance_bits: distance.to_bits(),
                argmax: global_index as u32,
                has_explicit_peak: u32::from(peak == 1),
            });
        }
        local_statistics.sort_unstable_by_key(|statistic| (statistic.label, statistic.argmax));
        let mut cursor = 0;
        let mut unique_count = 0;
        while cursor < local_statistics.len() {
            let label = local_statistics[cursor].label;
            let mut merged = local_statistics[cursor];
            cursor += 1;
            while cursor < local_statistics.len() && local_statistics[cursor].label == label {
                let statistic = local_statistics[cursor];
                if statistic.maximum_distance_bits > merged.maximum_distance_bits {
                    merged.maximum_distance_bits = statistic.maximum_distance_bits;
                    merged.argmax = statistic.argmax;
                } else if statistic.maximum_distance_bits == merged.maximum_distance_bits {
                    merged.argmax = merged.argmax.min(statistic.argmax);
                }
                merged.has_explicit_peak |= statistic.has_explicit_peak;
                cursor += 1;
            }
            local_statistics[unique_count] = merged;
            unique_count += 1;
        }
        local_statistics.truncate(unique_count);
        let mut io_buffer = [0_u8; MARKER_STATS_RANGE_BYTES];
        let mut start = 0;
        while start < local_statistics.len() {
            check_fallback_cancelled(is_cancelled, ObjectMarkerOutOfCorePhase::CollectStatistics)?;
            let end = statistic_range_end(&local_statistics, start);
            let range = &local_statistics[start..end];
            let first = range[0].label - 1;
            let last = range[range.len() - 1].label - 1;
            if should_batch_statistics_range(range.len(), first + 1, last + 1, 4) {
                batch_statistics_range(
                    &mut files.statistics,
                    range,
                    &mut io_buffer,
                    &mut component_count,
                    &mut seeded_component_count,
                )
                .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
            } else {
                for statistic in range {
                    let stats_offset = u64::from(statistic.label - 1) * 12;
                    let mut record = read_stat_record(&mut files.statistics, stats_offset)
                        .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
                    let flags = u32::from_le_bytes(record[4..8].try_into().unwrap());
                    let initialized = flags & MARKER_STATS_INITIALIZED != 0;
                    let has_peak = flags & MARKER_STATS_EXPLICIT_PEAK != 0;
                    if !initialized {
                        component_count += 1;
                    }
                    if statistic.has_explicit_peak != 0 && !has_peak {
                        seeded_component_count += 1;
                    }
                    record[4..8].copy_from_slice(
                        &(MARKER_STATS_INITIALIZED
                            | u32::from(has_peak || statistic.has_explicit_peak != 0))
                        .to_le_bytes(),
                    );
                    let old_distance = u32::from_le_bytes(record[0..4].try_into().unwrap());
                    let old_argmax = u32::from_le_bytes(record[8..12].try_into().unwrap());
                    if !initialized
                        || statistic.maximum_distance_bits > old_distance
                        || (statistic.maximum_distance_bits == old_distance
                            && statistic.argmax < old_argmax)
                    {
                        record[0..4]
                            .copy_from_slice(&statistic.maximum_distance_bits.to_le_bytes());
                        record[8..12].copy_from_slice(&statistic.argmax.to_le_bytes());
                    }
                    files
                        .statistics
                        .seek(SeekFrom::Start(stats_offset))
                        .and_then(|_| files.statistics.write_all(&record))
                        .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
                }
            }
            start = end;
        }
        write_u32_page(&mut files.labels, plan.width, page, &labels)
            .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
        write_u8_page(&mut files.peaks, plan.width, page, &peaks)
            .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
    }
    drop(distances);
    drop(local_statistics);

    let mut markers = allocate_vec::<u8>(maximum_page_pixels)
        .map_err(|_| ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
    let mut cached_statistics = allocate_vec::<CachedFallbackStatistic>(maximum_page_pixels)
        .map_err(|_| ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
    let mut unique_labels = allocate_vec::<u32>(maximum_page_pixels)
        .map_err(|_| ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
    for page_index in 0..plan.page_count {
        check_fallback_cancelled(is_cancelled, ObjectMarkerOutOfCorePhase::EmitFallback)?;
        let page = plan
            .page(page_index)
            .ok_or(ObjectMarkerOutOfCoreFailure::CorruptScratch)?;
        let page_pixels = page.extent[0] as usize * page.extent[1] as usize;
        labels.resize(page_pixels, 0);
        peaks.resize(page_pixels, 0);
        markers.resize(page_pixels, 0);
        read_u32_page(&mut files.labels, plan.width, page, &mut labels)
            .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
        read_u8_page(&mut files.peaks, plan.width, page, &mut peaks)
            .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
        unique_labels.clear();
        unique_labels.extend(labels.iter().copied().filter(|label| *label != 0));
        unique_labels.sort_unstable();
        unique_labels.dedup();
        cached_statistics.clear();
        read_batched_statistic_cache(
            &mut files.statistics,
            &unique_labels,
            &mut cached_statistics,
        )
        .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
        for pixel_index in 0..page_pixels {
            if pixel_index & 1023 == 0 {
                check_fallback_cancelled(is_cancelled, ObjectMarkerOutOfCorePhase::EmitFallback)?;
            }
            let label = labels[pixel_index];
            if label == 0 {
                markers[pixel_index] = 0;
                continue;
            }
            if peaks[pixel_index] == 1 {
                markers[pixel_index] = 1;
                continue;
            }
            let cache_index = cached_statistics
                .binary_search_by_key(&label, |statistic| statistic.label)
                .map_err(|_| ObjectMarkerOutOfCoreFailure::CorruptScratch)?;
            let statistic = cached_statistics[cache_index];
            let global_index = (u64::from(page.origin[1] + pixel_index as u32 / page.extent[0])
                * u64::from(plan.width)
                + u64::from(page.origin[0] + pixel_index as u32 % page.extent[0]))
                as u32;
            markers[pixel_index] =
                u8::from(statistic.has_explicit_peak == 0 && statistic.argmax == global_index);
        }
        sink.write_page(page.index, page.origin, page.extent, &markers)
            .map_err(|source| ObjectMarkerOutOfCoreFailure::SinkIo {
                phase: ObjectMarkerOutOfCorePhase::EmitFallback,
                page_index: Some(page.index),
                source,
            })?;
    }
    let fallback_component_count = component_count - seeded_component_count;

    Ok(ObjectMarkerOutOfCoreFallbackReport {
        page_count: plan.page_count,
        component_count,
        seeded_component_count,
        fallback_component_count,
        scratch_bytes: plan.scratch_bytes,
        page_working_bytes: plan.maximum_page_working_bytes,
    })
}

fn check_fallback_cancelled<C: FnMut(ObjectMarkerOutOfCorePhase) -> bool>(
    is_cancelled: &mut C,
    phase: ObjectMarkerOutOfCorePhase,
) -> Result<(), ObjectMarkerOutOfCoreFailure> {
    if is_cancelled(phase) {
        Err(ObjectMarkerOutOfCoreFailure::Cancelled { phase })
    } else {
        Ok(())
    }
}

fn read_stat_record(file: &mut dyn ScratchIo, offset: u64) -> io::Result<[u8; 12]> {
    file.seek(SeekFrom::Start(offset))?;
    let mut record = [0; 12];
    file.read_exact(&mut record)?;
    Ok(record)
}

fn statistic_range_end(statistics: &[LocalFallbackStatistic], start: usize) -> usize {
    let range = (statistics[start].label - 1) as usize / MARKER_STATS_RANGE_RECORDS;
    statistics[start..]
        .iter()
        .position(|statistic| (statistic.label - 1) as usize / MARKER_STATS_RANGE_RECORDS != range)
        .map_or(statistics.len(), |offset| start + offset)
}

fn should_batch_statistics_range(
    count: usize,
    first_label: u32,
    last_label: u32,
    minimum_fill_denominator: usize,
) -> bool {
    let span = (last_label - first_label + 1) as usize;
    count >= 2 && count >= span.div_ceil(minimum_fill_denominator)
}

fn batch_statistics_range(
    file: &mut dyn ScratchIo,
    statistics: &[LocalFallbackStatistic],
    buffer: &mut [u8; MARKER_STATS_RANGE_BYTES],
    component_count: &mut u64,
    seeded_component_count: &mut u64,
) -> io::Result<()> {
    let first = statistics.first().expect("nonempty range").label - 1;
    let last = statistics.last().expect("nonempty range").label - 1;
    let span = (last - first + 1) as usize * MARKER_STATS_RECORD_BYTES;
    let offset = u64::from(first) * MARKER_STATS_RECORD_BYTES as u64;
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(&mut buffer[..span])?;
    for statistic in statistics {
        let start = ((statistic.label - 1 - first) as usize) * MARKER_STATS_RECORD_BYTES;
        let record = &mut buffer[start..start + MARKER_STATS_RECORD_BYTES];
        let flags = u32::from_le_bytes(record[4..8].try_into().unwrap());
        let initialized = flags & MARKER_STATS_INITIALIZED != 0;
        if !initialized {
            *component_count += 1;
        }
        let has_peak = flags & MARKER_STATS_EXPLICIT_PEAK != 0;
        let has_explicit_peak = statistic.has_explicit_peak != 0;
        if has_explicit_peak && !has_peak {
            *seeded_component_count += 1;
        }
        record[4..8].copy_from_slice(
            &(MARKER_STATS_INITIALIZED | u32::from(has_peak || has_explicit_peak)).to_le_bytes(),
        );
        let old_distance = u32::from_le_bytes(record[0..4].try_into().unwrap());
        let old_argmax = u32::from_le_bytes(record[8..12].try_into().unwrap());
        if !initialized
            || statistic.maximum_distance_bits > old_distance
            || (statistic.maximum_distance_bits == old_distance && statistic.argmax < old_argmax)
        {
            record[0..4].copy_from_slice(&statistic.maximum_distance_bits.to_le_bytes());
            record[8..12].copy_from_slice(&statistic.argmax.to_le_bytes());
        }
    }
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(&buffer[..span])
}

fn read_batched_statistic_cache(
    file: &mut dyn ScratchIo,
    labels: &[u32],
    cached: &mut Vec<CachedFallbackStatistic>,
) -> io::Result<()> {
    let mut buffer = [0_u8; MARKER_STATS_RANGE_BYTES];
    let mut start = 0;
    while start < labels.len() {
        let range = (labels[start] - 1) as usize / MARKER_STATS_RANGE_RECORDS;
        let mut end = start + 1;
        while end < labels.len() && (labels[end] - 1) as usize / MARKER_STATS_RANGE_RECORDS == range
        {
            end += 1;
        }
        let first = labels[start] - 1;
        let last = labels[end - 1] - 1;
        let span = (last - first + 1) as usize * MARKER_STATS_RECORD_BYTES;
        if should_batch_statistics_range(end - start, first + 1, last + 1, 2) {
            let offset = u64::from(first) * MARKER_STATS_RECORD_BYTES as u64;
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(&mut buffer[..span])?;
            for &label in &labels[start..end] {
                let record_start = ((label - 1 - first) as usize) * MARKER_STATS_RECORD_BYTES;
                let record = &buffer[record_start..record_start + MARKER_STATS_RECORD_BYTES];
                cached.push(CachedFallbackStatistic {
                    label,
                    has_explicit_peak: u32::from(
                        u32::from_le_bytes(record[4..8].try_into().unwrap())
                            & MARKER_STATS_EXPLICIT_PEAK
                            != 0,
                    ),
                    argmax: u32::from_le_bytes(record[8..12].try_into().unwrap()),
                });
            }
        } else {
            for &label in &labels[start..end] {
                let record = read_stat_record(file, u64::from(label - 1) * 12)?;
                cached.push(CachedFallbackStatistic {
                    label,
                    has_explicit_peak: u32::from(
                        u32::from_le_bytes(record[4..8].try_into().unwrap())
                            & MARKER_STATS_EXPLICIT_PEAK
                            != 0,
                    ),
                    argmax: u32::from_le_bytes(record[8..12].try_into().unwrap()),
                });
            }
        }
        start = end;
    }
    Ok(())
}

fn write_u32_page(
    file: &mut dyn ScratchIo,
    image_width: u32,
    page: ObjectMarkerOutOfCorePage,
    values: &[u32],
) -> io::Result<()> {
    let mut io_buffer = [0_u8; U32_IO_BUFFER_BYTES];
    for y in 0..page.extent[1] {
        let row_offset = (u64::from(page.origin[1] + y) * u64::from(image_width)
            + u64::from(page.origin[0]))
            * 4;
        let row_start = y as usize * page.extent[0] as usize;
        let row = &values[row_start..row_start + page.extent[0] as usize];
        for (chunk_index, chunk) in row.chunks(U32_IO_CHUNK_WORDS).enumerate() {
            let chunk_bytes = chunk.len() * 4;
            let (encoded_words, _) = io_buffer[..chunk_bytes].as_chunks_mut::<4>();
            for (value, bytes) in chunk.iter().zip(encoded_words) {
                bytes.copy_from_slice(&value.to_le_bytes());
            }
            let offset = row_offset + (chunk_index * U32_IO_BUFFER_BYTES) as u64;
            file.seek(SeekFrom::Start(offset))?;
            file.write_all(&io_buffer[..chunk_bytes])?;
        }
    }
    Ok(())
}

fn read_u32_page(
    file: &mut dyn ScratchIo,
    image_width: u32,
    page: ObjectMarkerOutOfCorePage,
    values: &mut [u32],
) -> io::Result<()> {
    let mut io_buffer = [0_u8; U32_IO_BUFFER_BYTES];
    for y in 0..page.extent[1] {
        let row_offset = (u64::from(page.origin[1] + y) * u64::from(image_width)
            + u64::from(page.origin[0]))
            * 4;
        let row_start = y as usize * page.extent[0] as usize;
        let row = &mut values[row_start..row_start + page.extent[0] as usize];
        for (chunk_index, chunk) in row.chunks_mut(U32_IO_CHUNK_WORDS).enumerate() {
            let chunk_bytes = chunk.len() * 4;
            let offset = row_offset + (chunk_index * U32_IO_BUFFER_BYTES) as u64;
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(&mut io_buffer[..chunk_bytes])?;
            let (encoded_words, _) = io_buffer[..chunk_bytes].as_chunks::<4>();
            for (value, bytes) in chunk.iter_mut().zip(encoded_words) {
                *value = u32::from_le_bytes(*bytes);
            }
        }
    }
    Ok(())
}

fn write_u8_page(
    file: &mut dyn ScratchIo,
    image_width: u32,
    page: ObjectMarkerOutOfCorePage,
    values: &[u8],
) -> io::Result<()> {
    for y in 0..page.extent[1] {
        let offset =
            u64::from(page.origin[1] + y) * u64::from(image_width) + u64::from(page.origin[0]);
        file.seek(SeekFrom::Start(offset))?;
        let row = y as usize * page.extent[0] as usize;
        file.write_all(&values[row..row + page.extent[0] as usize])?;
    }
    Ok(())
}

fn read_u8_page(
    file: &mut dyn ScratchIo,
    image_width: u32,
    page: ObjectMarkerOutOfCorePage,
    values: &mut [u8],
) -> io::Result<()> {
    for y in 0..page.extent[1] {
        let offset =
            u64::from(page.origin[1] + y) * u64::from(image_width) + u64::from(page.origin[0]);
        file.seek(SeekFrom::Start(offset))?;
        let row = y as usize * page.extent[0] as usize;
        file.read_exact(&mut values[row..row + page.extent[0] as usize])?;
    }
    Ok(())
}

fn abort_after_failure<K: ObjectMarkerOutOfCorePageSink>(
    sink: &mut K,
    failure: ObjectMarkerOutOfCoreFailure,
) -> ObjectMarkerOutOfCoreRunError {
    match sink.abort() {
        Ok(()) => ObjectMarkerOutOfCoreRunError::Failed(failure),
        Err(abort) => ObjectMarkerOutOfCoreRunError::AbortFailed { failure, abort },
    }
}

static SCRATCH_DIRECTORY_SEQUENCE: AtomicU64 = AtomicU64::new(0);

struct TemporaryScratch {
    path: Option<PathBuf>,
}

impl TemporaryScratch {
    fn create(parent: &Path) -> io::Result<Self> {
        for _ in 0..32 {
            let sequence = SCRATCH_DIRECTORY_SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(
                "motionforge-object-marker-{}-{sequence}",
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
        if let Some(path) = self.path.as_ref() {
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

struct ScratchFiles {
    labels: ScratchFile,
    parents: ScratchFile,
    seams: ScratchFile,
    seam_capacity: u64,
}

impl ScratchFiles {
    fn create(
        plan: ObjectMarkerOutOfCoreCclPlan,
        directory: &Path,
        scratch_factory: &mut dyn FnMut(PathBuf, u64) -> io::Result<ScratchFile>,
    ) -> io::Result<Self> {
        let labels = scratch_factory(directory.join("labels.bin"), plan.label_scratch_bytes)?;
        let parents = scratch_factory(directory.join("parents.bin"), plan.parent_scratch_bytes)?;
        let seams = scratch_factory(directory.join("seams.bin"), plan.seam_scratch_bytes)?;
        Ok(Self {
            labels,
            parents,
            seams,
            seam_capacity: plan.seam_scratch_bytes / 8,
        })
    }
}

fn create_scratch_file(path: PathBuf, bytes: u64) -> io::Result<ScratchFile> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(path)?;
    file.set_len(bytes)?;
    Ok(Box::new(file))
}

fn execute_after_begin<S, K, C>(
    plan: ObjectMarkerOutOfCoreCclPlan,
    source: &mut S,
    sink: &mut K,
    options: &ObjectMarkerOutOfCoreCclOptions,
    is_cancelled: &mut C,
    files: &mut ScratchFiles,
) -> Result<ObjectMarkerOutOfCoreCclReport, ObjectMarkerOutOfCoreFailure>
where
    S: ObjectMarkerOutOfCorePageSource,
    K: ObjectMarkerOutOfCorePageSink,
    C: FnMut(ObjectMarkerOutOfCorePhase) -> bool,
{
    let max_page_pixels = usize::try_from(plan.maximum_page_pixels)
        .map_err(|_| ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
    let mut mask = allocate_vec::<u8>(max_page_pixels)?;
    let mut labels = allocate_vec::<u32>(max_page_pixels)?;
    let mut queue = allocate_vec::<u32>(max_page_pixels)?;
    let mut component_count = 0_u64;

    for ordinal in 0..plan.page_count {
        check_cancelled(is_cancelled, ObjectMarkerOutOfCorePhase::ReadPages)?;
        let page_index = match options.page_order {
            ObjectMarkerOutOfCorePageOrder::RowMajor => ordinal,
            ObjectMarkerOutOfCorePageOrder::Reverse => plan.page_count - 1 - ordinal,
        };
        let page = plan
            .page(page_index)
            .ok_or(ObjectMarkerOutOfCoreFailure::CorruptScratch)?;
        let page_pixels = (page.extent[0] as usize)
            .checked_mul(page.extent[1] as usize)
            .ok_or(ObjectMarkerOutOfCoreFailure::CorruptScratch)?;
        mask.resize(page_pixels, u8::MAX);
        mask.fill(u8::MAX);
        source
            .read_page(page.index, page.origin, page.extent, &mut mask)
            .map_err(|source| ObjectMarkerOutOfCoreFailure::SourceIo { page_index, source })?;
        for (pixel_index, value) in mask.iter().copied().enumerate() {
            if value > 1 {
                return Err(ObjectMarkerOutOfCoreFailure::InvalidMaskValue {
                    page_index,
                    pixel_index,
                    value,
                });
            }
        }

        labels.resize(page_pixels, 0);
        labels.fill(0);
        queue.clear();
        for local_index in 0..page_pixels {
            if local_index & 1023 == 0 {
                check_cancelled(is_cancelled, ObjectMarkerOutOfCorePhase::ReadPages)?;
            }
            if mask[local_index] == 0 || labels[local_index] != 0 {
                continue;
            }
            let local_x = local_index as u32 % page.extent[0];
            let local_y = local_index as u32 / page.extent[0];
            let global_index = u64::from(page.origin[1] + local_y)
                .checked_mul(u64::from(plan.width))
                .and_then(|index| index.checked_add(u64::from(page.origin[0] + local_x)))
                .ok_or(ObjectMarkerOutOfCoreFailure::CorruptScratch)?;
            let component_id = u32::try_from(global_index + 1)
                .map_err(|_| ObjectMarkerOutOfCoreFailure::CorruptScratch)?;
            component_count = component_count
                .checked_add(1)
                .ok_or(ObjectMarkerOutOfCoreFailure::CorruptScratch)?;
            write_u32_at(
                &mut files.parents,
                u64::from(component_id) * 4,
                component_id,
            )
            .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
            labels[local_index] = component_id;
            queue.push(local_index as u32);
            let mut queue_head = 0;
            while queue_head < queue.len() {
                if queue_head & 1023 == 0 {
                    check_cancelled(is_cancelled, ObjectMarkerOutOfCorePhase::ReadPages)?;
                }
                let current = queue[queue_head] as usize;
                queue_head += 1;
                let x = current as u32 % page.extent[0];
                let y = current as u32 / page.extent[0];
                for dy in -1_i32..=1 {
                    for dx in -1_i32..=1 {
                        if (dx == 0 && dy == 0)
                            || (options.connectivity == ObjectMarkerConnectivity::Four
                                && dx != 0
                                && dy != 0)
                        {
                            continue;
                        }
                        let nx = i64::from(x) + i64::from(dx);
                        let ny = i64::from(y) + i64::from(dy);
                        if nx < 0
                            || ny < 0
                            || nx >= i64::from(page.extent[0])
                            || ny >= i64::from(page.extent[1])
                        {
                            continue;
                        }
                        let neighbor = ny as usize * page.extent[0] as usize + nx as usize;
                        if mask[neighbor] == 1 && labels[neighbor] == 0 {
                            labels[neighbor] = component_id;
                            queue.push(neighbor as u32);
                        }
                    }
                }
            }
        }
        write_label_page(&mut files.labels, plan, page, &labels)
            .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
    }
    drop(mask);
    drop(labels);
    drop(queue);

    let seam_pair_count =
        record_seam_equivalences(plan, options.connectivity, is_cancelled, files)?;
    for seam_index in 0..seam_pair_count {
        if seam_index & 1023 == 0 {
            check_cancelled(is_cancelled, ObjectMarkerOutOfCorePhase::ResolveSeams)?;
        }
        let pair_offset = seam_index * 8;
        let first = read_u32_at(&mut files.seams, pair_offset)
            .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
        let second = read_u32_at(&mut files.seams, pair_offset + 4)
            .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
        let first_root = find_root(
            &mut files.parents,
            first,
            plan.canonical_label_count,
            is_cancelled,
            ObjectMarkerOutOfCorePhase::ResolveSeams,
        )?;
        let second_root = find_root(
            &mut files.parents,
            second,
            plan.canonical_label_count,
            is_cancelled,
            ObjectMarkerOutOfCorePhase::ResolveSeams,
        )?;
        if first_root == 0 || second_root == 0 {
            return Err(ObjectMarkerOutOfCoreFailure::CorruptScratch);
        }
        if first_root != second_root {
            let low = first_root.min(second_root);
            let high = first_root.max(second_root);
            write_u32_at(&mut files.parents, u64::from(high) * 4, low)
                .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
            component_count = component_count
                .checked_sub(1)
                .ok_or(ObjectMarkerOutOfCoreFailure::CorruptScratch)?;
        }
    }

    let max_page_pixels = usize::try_from(plan.maximum_page_pixels)
        .map_err(|_| ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
    let mut page_labels = allocate_vec::<u32>(max_page_pixels)?;
    let mut roots_by_seed_page_index = allocate_vec::<u32>(max_page_pixels)?;
    roots_by_seed_page_index.resize(max_page_pixels, 0);
    for page_index in 0..plan.page_count {
        check_cancelled(is_cancelled, ObjectMarkerOutOfCorePhase::RemapPages)?;
        let page = plan
            .page(page_index)
            .ok_or(ObjectMarkerOutOfCoreFailure::CorruptScratch)?;
        let page_pixels = page.extent[0] as usize * page.extent[1] as usize;
        page_labels.resize(page_pixels, 0);
        read_label_page(&mut files.labels, plan, page, &mut page_labels)
            .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
        roots_by_seed_page_index[..page_pixels].fill(0);
        let mut cached_label = 0;
        let mut cached_root = 0;
        for (pixel_index, label) in page_labels.iter_mut().enumerate() {
            if pixel_index & 1023 == 0 {
                check_cancelled(is_cancelled, ObjectMarkerOutOfCorePhase::RemapPages)?;
            }
            if *label == 0 {
                continue;
            }
            if *label == cached_label {
                *label = cached_root;
                continue;
            }
            let seed_pixel_index = u64::from(*label - 1);
            if seed_pixel_index >= plan.canonical_label_count {
                return Err(ObjectMarkerOutOfCoreFailure::CorruptScratch);
            }
            let seed_x = (seed_pixel_index % u64::from(plan.width)) as u32;
            let seed_y = (seed_pixel_index / u64::from(plan.width)) as u32;
            if seed_x < page.origin[0]
                || seed_y < page.origin[1]
                || seed_x >= page.origin[0] + page.extent[0]
                || seed_y >= page.origin[1] + page.extent[1]
            {
                return Err(ObjectMarkerOutOfCoreFailure::CorruptScratch);
            }
            let root_index = (seed_y - page.origin[1]) as usize * page.extent[0] as usize
                + (seed_x - page.origin[0]) as usize;
            let root = if roots_by_seed_page_index[root_index] == 0 {
                let root = find_root(
                    &mut files.parents,
                    *label,
                    plan.canonical_label_count,
                    is_cancelled,
                    ObjectMarkerOutOfCorePhase::RemapPages,
                )?;
                if root == 0 {
                    return Err(ObjectMarkerOutOfCoreFailure::CorruptScratch);
                }
                roots_by_seed_page_index[root_index] = root;
                root
            } else {
                roots_by_seed_page_index[root_index]
            };
            cached_label = *label;
            cached_root = root;
            *label = root;
        }
        sink.write_page(page.index, page.origin, page.extent, &page_labels)
            .map_err(|source| ObjectMarkerOutOfCoreFailure::SinkIo {
                phase: ObjectMarkerOutOfCorePhase::RemapPages,
                page_index: Some(page.index),
                source,
            })?;
    }

    Ok(ObjectMarkerOutOfCoreCclReport {
        component_count,
        page_count: plan.page_count,
        scratch_bytes: plan.scratch_bytes,
        page_working_bytes: plan.maximum_page_working_bytes,
        seam_pair_count,
    })
}

fn allocate_vec<T: Default + Clone>(
    capacity: usize,
) -> Result<Vec<T>, ObjectMarkerOutOfCoreFailure> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
    Ok(values)
}

fn check_cancelled<C: FnMut(ObjectMarkerOutOfCorePhase) -> bool>(
    is_cancelled: &mut C,
    phase: ObjectMarkerOutOfCorePhase,
) -> Result<(), ObjectMarkerOutOfCoreFailure> {
    if is_cancelled(phase) {
        Err(ObjectMarkerOutOfCoreFailure::Cancelled { phase })
    } else {
        Ok(())
    }
}

impl ObjectMarkerOutOfCoreCclPlan {
    fn page(self, index: u64) -> Option<ObjectMarkerOutOfCorePage> {
        if index >= self.page_count {
            return None;
        }
        let pages_x = u64::from(self.width.div_ceil(self.page_width));
        let page_x = u32::try_from(index % pages_x).ok()?;
        let page_y = u32::try_from(index / pages_x).ok()?;
        let x = page_x.checked_mul(self.page_width)?;
        let y = page_y.checked_mul(self.page_height)?;
        Some(ObjectMarkerOutOfCorePage {
            index,
            origin: [x, y],
            extent: [
                self.page_width.min(self.width - x),
                self.page_height.min(self.height - y),
            ],
        })
    }
}

fn write_label_page(
    labels_file: &mut dyn ScratchIo,
    plan: ObjectMarkerOutOfCoreCclPlan,
    page: ObjectMarkerOutOfCorePage,
    labels: &[u32],
) -> io::Result<()> {
    write_u32_page(labels_file, plan.width, page, labels)
}

fn read_label_page(
    labels_file: &mut dyn ScratchIo,
    plan: ObjectMarkerOutOfCoreCclPlan,
    page: ObjectMarkerOutOfCorePage,
    labels: &mut [u32],
) -> io::Result<()> {
    read_u32_page(labels_file, plan.width, page, labels)
}

fn record_seam_equivalences<C: FnMut(ObjectMarkerOutOfCorePhase) -> bool>(
    plan: ObjectMarkerOutOfCoreCclPlan,
    connectivity: ObjectMarkerConnectivity,
    is_cancelled: &mut C,
    files: &mut ScratchFiles,
) -> Result<u64, ObjectMarkerOutOfCoreFailure> {
    if files.seam_capacity == 0 {
        return Ok(0);
    }
    let max_halo_width = usize::try_from(plan.width.min(plan.page_width))
        .ok()
        .and_then(|width| width.checked_add(2))
        .ok_or(ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
    let max_halo_height = usize::try_from(plan.height.min(plan.page_height))
        .ok()
        .and_then(|height| height.checked_add(2))
        .ok_or(ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
    let halo_capacity = max_halo_width
        .checked_mul(max_halo_height)
        .ok_or(ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
    let mut halo = allocate_vec::<u32>(halo_capacity)?;
    let row_byte_capacity = max_halo_width
        .checked_mul(4)
        .ok_or(ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
    let mut row_bytes = allocate_vec::<u8>(row_byte_capacity)?;
    let offsets: &[(i32, i32)] = match connectivity {
        ObjectMarkerConnectivity::Four => &[(1, 0), (0, 1)],
        ObjectMarkerConnectivity::Eight => &[(1, 0), (-1, 1), (0, 1), (1, 1)],
    };
    let mut seam_count = 0_u64;
    let mut scanned_pixels = 0_u64;
    for page_index in 0..plan.page_count {
        check_cancelled(is_cancelled, ObjectMarkerOutOfCorePhase::ResolveSeams)?;
        let page = plan
            .page(page_index)
            .ok_or(ObjectMarkerOutOfCoreFailure::CorruptScratch)?;
        let halo_origin = [
            page.origin[0].saturating_sub(1),
            page.origin[1].saturating_sub(1),
        ];
        let halo_end = [
            page.origin[0]
                .saturating_add(page.extent[0])
                .saturating_add(1)
                .min(plan.width),
            page.origin[1]
                .saturating_add(page.extent[1])
                .saturating_add(1)
                .min(plan.height),
        ];
        let halo_extent = [halo_end[0] - halo_origin[0], halo_end[1] - halo_origin[1]];
        let halo_width = usize::try_from(halo_extent[0])
            .map_err(|_| ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
        let halo_height = usize::try_from(halo_extent[1])
            .map_err(|_| ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
        let halo_pixels = halo_width
            .checked_mul(halo_height)
            .ok_or(ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
        halo.resize(halo_pixels, 0);
        for y in 0..halo_extent[1] {
            check_cancelled(is_cancelled, ObjectMarkerOutOfCorePhase::ResolveSeams)?;
            let row_start = (u64::from(halo_origin[1] + y) * u64::from(plan.width)
                + u64::from(halo_origin[0]))
                * 4;
            let row_length = halo_width
                .checked_mul(4)
                .ok_or(ObjectMarkerOutOfCoreFailure::AllocationFailure)?;
            row_bytes.resize(row_length, 0);
            files
                .labels
                .seek(SeekFrom::Start(row_start))
                .and_then(|_| files.labels.read_exact(&mut row_bytes))
                .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
            for x in 0..halo_extent[0] as usize {
                let byte = x * 4;
                let word = row_bytes[byte..byte + 4]
                    .try_into()
                    .map_err(|_| ObjectMarkerOutOfCoreFailure::CorruptScratch)?;
                halo[y as usize * halo_width + x] = u32::from_le_bytes(word);
            }
        }
        for y in 0..page.extent[1] {
            for x in 0..page.extent[0] {
                if scanned_pixels & 1023 == 0 {
                    check_cancelled(is_cancelled, ObjectMarkerOutOfCorePhase::ResolveSeams)?;
                }
                scanned_pixels += 1;
                let global_x = page.origin[0] + x;
                let global_y = page.origin[1] + y;
                let global_index =
                    u64::from(global_y) * u64::from(plan.width) + u64::from(global_x);
                let halo_x = (global_x - halo_origin[0]) as usize;
                let halo_y = (global_y - halo_origin[1]) as usize;
                let first = halo[halo_y * halo_width + halo_x];
                if first == 0 {
                    continue;
                }
                for &(dx, dy) in offsets {
                    let neighbor_x = i64::from(global_x) + i64::from(dx);
                    let neighbor_y = i64::from(global_y) + i64::from(dy);
                    if neighbor_x < 0
                        || neighbor_y < 0
                        || neighbor_x >= i64::from(plan.width)
                        || neighbor_y >= i64::from(plan.height)
                    {
                        continue;
                    }
                    let neighbor_x = neighbor_x as u32;
                    let neighbor_y = neighbor_y as u32;
                    if global_x / plan.page_width == neighbor_x / plan.page_width
                        && global_y / plan.page_height == neighbor_y / plan.page_height
                    {
                        continue;
                    }
                    let neighbor_index =
                        u64::from(neighbor_y) * u64::from(plan.width) + u64::from(neighbor_x);
                    if global_index >= neighbor_index {
                        continue;
                    }
                    let neighbor_halo_x = (neighbor_x - halo_origin[0]) as usize;
                    let neighbor_halo_y = (neighbor_y - halo_origin[1]) as usize;
                    let second = halo[neighbor_halo_y * halo_width + neighbor_halo_x];
                    if second != 0 && first != second {
                        if seam_count >= files.seam_capacity {
                            return Err(ObjectMarkerOutOfCoreFailure::SeamCapacityExceeded);
                        }
                        let offset = seam_count * 8;
                        write_u32_at(&mut files.seams, offset, first)
                            .and_then(|_| write_u32_at(&mut files.seams, offset + 4, second))
                            .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
                        seam_count += 1;
                    }
                }
            }
        }
    }
    Ok(seam_count)
}

fn find_root<C: FnMut(ObjectMarkerOutOfCorePhase) -> bool>(
    parents: &mut dyn ScratchIo,
    id: u32,
    max_steps: u64,
    is_cancelled: &mut C,
    phase: ObjectMarkerOutOfCorePhase,
) -> Result<u32, ObjectMarkerOutOfCoreFailure> {
    if id == 0 || u64::from(id) > max_steps {
        return Ok(0);
    }
    let mut root = id;
    let mut steps = 0;
    loop {
        if steps & 255 == 0 {
            check_cancelled(is_cancelled, phase)?;
        }
        let parent = read_u32_at(parents, u64::from(root) * 4)
            .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
        if parent == 0 || u64::from(parent) > max_steps {
            return Ok(0);
        }
        if parent == root {
            break;
        }
        root = parent;
        steps += 1;
        if steps > max_steps {
            return Ok(0);
        }
    }
    let mut current = id;
    let mut compression_steps = 0;
    while current != root {
        if compression_steps & 255 == 0 {
            check_cancelled(is_cancelled, phase)?;
        }
        let parent = read_u32_at(parents, u64::from(current) * 4)
            .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
        write_u32_at(parents, u64::from(current) * 4, root)
            .map_err(ObjectMarkerOutOfCoreFailure::ScratchIo)?;
        current = parent;
        compression_steps += 1;
        if compression_steps > max_steps {
            return Ok(0);
        }
    }
    Ok(root)
}

fn read_u32_at(file: &mut dyn ScratchIo, offset: u64) -> io::Result<u32> {
    file.seek(SeekFrom::Start(offset))?;
    let mut word = [0; 4];
    file.read_exact(&mut word)?;
    Ok(u32::from_le_bytes(word))
}

fn write_u32_at(file: &mut dyn ScratchIo, offset: u64, value: u32) -> io::Result<()> {
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(&value.to_le_bytes())
}

fn seam_edge_capacity(width: u32, height: u32, page_width: u32, page_height: u32) -> Option<u64> {
    let vertical_boundaries = u64::from((width - 1) / page_width);
    let horizontal_boundaries = u64::from((height - 1) / page_height);
    let width = u64::from(width);
    let height = u64::from(height);
    let straight_edges = vertical_boundaries
        .checked_mul(height)?
        .checked_add(horizontal_boundaries.checked_mul(width)?)?;
    let diagonal_edges_per_direction = vertical_boundaries
        .checked_mul(height - 1)?
        .checked_add(horizontal_boundaries.checked_mul(width - 1)?)?
        .checked_sub(vertical_boundaries.checked_mul(horizontal_boundaries)?)?;
    straight_edges.checked_add(diagonal_edges_per_direction.checked_mul(2)?)
}

/// One-shot source of the normalized scalar pages required by out-of-core CCL and marker fallback.
///
/// Mask and explicit-peak values must be `0` or `1`. Distances are finite `f32` values for
/// foreground pixels; negative foreground values are clamped to zero by marker fallback. The
/// operation requests each page once and spools the distance and peak fields for the second phase.
pub trait ObjectMarkerOutOfCoreCclFallbackPageSource {
    /// Reads one page of binary mask, distance, and explicit-peak values.
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        mask: &mut [u8],
        distances: &mut [f32],
        explicit_peaks: &mut [u8],
    ) -> io::Result<()>;
}

/// Atomic output transaction for canonical labels and fallback marker pages.
///
/// Both page-writing methods stage unpublished output. A successful `commit` publishes both
/// complete planes atomically. The operation writes canonical-label pages first, in row-major
/// order, then marker pages in row-major order. Implementations must consume each borrowed page
/// before returning and discard all staged data from `abort`.
pub trait ObjectMarkerOutOfCoreCclFallbackPageSink {
    /// Starts an unpublished transaction for both output planes.
    fn begin(&mut self, extent: [u32; 2], page_count: u64) -> io::Result<()>;
    /// Stages one page of canonical minimum-global-row-major labels.
    fn write_labels_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        labels: &[u32],
    ) -> io::Result<()>;
    /// Stages one binary marker-mask page.
    fn write_markers_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        markers: &[u8],
    ) -> io::Result<()>;
    /// Atomically publishes both complete planes.
    fn commit(&mut self) -> io::Result<()>;
    /// Discards both staged planes.
    fn abort(&mut self) -> io::Result<()>;
}

/// Caller-owned scratch and resident page-working limits for one combined host execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreCclFallbackOptions {
    /// Existing directory for exclusive temporary files.
    pub scratch_directory: PathBuf,
    /// Maximum simultaneous logical scratch payload across the CCL and fallback phases.
    pub maximum_scratch_bytes: u64,
    /// Maximum accounted internal page-working payload.
    pub maximum_page_working_bytes: u64,
    /// Pixel connectivity for canonical labeling.
    pub connectivity: ObjectMarkerConnectivity,
    /// Input source visitation order. Both output planes are always emitted row-major.
    pub page_order: ObjectMarkerOutOfCorePageOrder,
}

/// Peak logical storage and page-working plan for page-supplied CCL followed by marker fallback.
///
/// This is a host algorithm boundary that accepts already-computed scalar mask, distance, and peak
/// pages. It is not a claim that the complete `ObjectMarkerNode` threshold/distance/watershed/
/// contour pipeline is out-of-core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreCclFallbackPlan {
    ccl: ObjectMarkerOutOfCoreCclPlan,
    fallback: ObjectMarkerOutOfCoreFallbackPlan,
    peak_scratch_bytes: u64,
    peak_page_working_bytes: u64,
}

/// Successful CCL and marker-fallback execution accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectMarkerOutOfCoreCclFallbackReport {
    /// Number of pages read and emitted per output plane.
    pub page_count: u64,
    /// Number of globally connected foreground components.
    pub component_count: u64,
    /// Number of components containing one or more explicit peaks.
    pub seeded_component_count: u64,
    /// Number of components receiving a deterministic fallback peak.
    pub fallback_component_count: u64,
    /// Number of cross-page foreground adjacencies recorded by CCL.
    pub seam_pair_count: u64,
    /// Peak simultaneous logical scratch payload reserved by the plan.
    pub peak_scratch_bytes: u64,
    /// Peak internal page-working payload reserved by the plan.
    pub peak_page_working_bytes: u64,
}

/// Failure from the combined CCL and fallback transaction before output publication.
#[derive(Debug)]
pub enum ObjectMarkerOutOfCoreCclFallbackFailure {
    /// Failure reported by the CCL phase.
    Ccl(ObjectMarkerOutOfCoreRunError),
    /// Failure reported by the global fallback phase.
    Fallback(ObjectMarkerOutOfCoreFallbackError),
    /// A top-level or adapter-owned scratch operation failed.
    ScratchIo(io::Error),
    /// The outer transactional sink rejected a page or commit operation.
    SinkIo {
        /// Processing phase in which the operation failed or was cancelled.
        phase: ObjectMarkerOutOfCorePhase,
        /// Output page index, or `None` for an operation not specific to a page.
        page_index: Option<u64>,
        /// Underlying I/O error.
        source: io::Error,
    },
    /// Cancellation was observed during the reported phase.
    Cancelled {
        /// Processing phase in which the operation failed or was cancelled.
        phase: ObjectMarkerOutOfCorePhase,
    },
    /// Page input buffers could not be reserved before the sink transaction began.
    AllocationFailure,
    /// Cleanup failed while another failure was already being preserved.
    Cleanup {
        /// Original failure preserved alongside the subsequent error.
        failure: Box<ObjectMarkerOutOfCoreCclFallbackFailure>,
        /// I/O error returned while cleaning up workspace resources.
        source: io::Error,
    },
}

impl fmt::Display for ObjectMarkerOutOfCoreCclFallbackFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ccl(error) => write!(formatter, "out-of-core CCL phase: {error}"),
            Self::Fallback(error) => write!(formatter, "out-of-core fallback phase: {error}"),
            Self::ScratchIo(error) => write!(formatter, "combined scratch I/O: {error}"),
            Self::SinkIo {
                phase,
                page_index,
                source,
            } => write!(
                formatter,
                "combined sink {phase:?} page {page_index:?}: {source}"
            ),
            Self::Cancelled { phase } => write!(formatter, "cancelled during {phase:?}"),
            Self::AllocationFailure => {
                formatter.write_str("combined out-of-core page allocation failed")
            }
            Self::Cleanup { failure, source } => {
                write!(
                    formatter,
                    "{failure}; workspace cleanup also failed: {source}"
                )
            }
        }
    }
}

impl Error for ObjectMarkerOutOfCoreCclFallbackFailure {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Ccl(error) => Some(error),
            Self::Fallback(error) => Some(error),
            Self::ScratchIo(error) | Self::SinkIo { source: error, .. } => Some(error),
            Self::Cleanup { failure, .. } => Some(failure),
            Self::Cancelled { .. } | Self::AllocationFailure => None,
        }
    }
}

/// Errors returned by the combined CCL and fallback transaction.
#[derive(Debug)]
pub enum ObjectMarkerOutOfCoreCclFallbackError {
    /// Image or page extents could not be represented by the underlying checked plans.
    Plan(ObjectMarkerOutOfCoreError),
    /// Aggregate scratch or page working set exceeded its caller-supplied budget.
    BudgetExceeded {
        /// Payload category whose budget was exceeded.
        kind: ObjectMarkerOutOfCoreBudgetKind,
        /// Bytes required for the planned allocation or payload.
        required_bytes: u64,
        /// Maximum bytes allowed by the caller's budget.
        maximum_bytes: u64,
    },
    /// The scratch path does not refer to an existing directory.
    InvalidScratchDirectory,
    /// External sink begin failed; no abort is issued for a failed begin.
    Begin(io::Error),
    /// Sink begin and workspace cleanup both failed.
    BeginCleanupFailed {
        /// I/O error returned when the sink transaction began.
        begin: io::Error,
        /// I/O error produced while cleaning up scratch resources.
        cleanup: io::Error,
    },
    /// Execution failed; the outer sink was successfully aborted.
    Failed(ObjectMarkerOutOfCoreCclFallbackFailure),
    /// Execution failed and outer sink abort also failed; both causes are preserved.
    AbortFailed {
        /// Original failure preserved alongside the subsequent error.
        failure: ObjectMarkerOutOfCoreCclFallbackFailure,
        /// I/O error returned while aborting the sink transaction.
        abort: io::Error,
    },
}

impl fmt::Display for ObjectMarkerOutOfCoreCclFallbackError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Plan(error) => write!(formatter, "combined Object Marker plan: {error}"),
            Self::BudgetExceeded {
                kind,
                required_bytes,
                maximum_bytes,
            } => write!(
                formatter,
                "combined Object Marker {kind:?} requires {required_bytes} bytes; budget is {maximum_bytes}"
            ),
            Self::InvalidScratchDirectory => formatter
                .write_str("combined Object Marker scratch path must be an existing directory"),
            Self::Begin(error) => write!(
                formatter,
                "combined output transaction begin failed: {error}"
            ),
            Self::BeginCleanupFailed { begin, cleanup } => write!(
                formatter,
                "combined output transaction begin failed ({begin}) and workspace cleanup also failed: {cleanup}"
            ),
            Self::Failed(failure) => write!(
                formatter,
                "combined Object Marker execution failed: {failure}"
            ),
            Self::AbortFailed { failure, abort } => write!(
                formatter,
                "combined Object Marker execution failed ({failure}) and output abort also failed: {abort}"
            ),
        }
    }
}

impl Error for ObjectMarkerOutOfCoreCclFallbackError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Plan(error) => Some(error),
            Self::Begin(error) => Some(error),
            Self::BeginCleanupFailed { begin, .. } => Some(begin),
            Self::Failed(failure) => Some(failure),
            Self::AbortFailed { failure, .. } => Some(failure),
            Self::BudgetExceeded { .. } | Self::InvalidScratchDirectory => None,
        }
    }
}

impl ObjectMarkerOutOfCoreCclFallbackPlan {
    /// Creates a checked peak-residency plan for the supplied image and page extents.
    pub fn new(
        width: u32,
        height: u32,
        page_width: u32,
        page_height: u32,
    ) -> Result<Self, ObjectMarkerOutOfCoreCclFallbackError> {
        let ccl = ObjectMarkerOutOfCoreCclPlan::new(width, height, page_width, page_height)
            .map_err(ObjectMarkerOutOfCoreCclFallbackError::Plan)?;
        let fallback =
            ObjectMarkerOutOfCoreFallbackPlan::new(width, height, page_width, page_height)
                .map_err(ObjectMarkerOutOfCoreCclFallbackError::Plan)?;
        let pixels = u64::from(width).checked_mul(u64::from(height)).ok_or(
            ObjectMarkerOutOfCoreCclFallbackError::Plan(
                ObjectMarkerOutOfCoreError::ScratchSizeOverflow,
            ),
        )?;
        let persistent_spool_bytes =
            pixels
                .checked_mul(9)
                .ok_or(ObjectMarkerOutOfCoreCclFallbackError::Plan(
                    ObjectMarkerOutOfCoreError::ScratchSizeOverflow,
                ))?;
        let ccl_peak = persistent_spool_bytes
            .checked_add(ccl.scratch_bytes())
            .ok_or(ObjectMarkerOutOfCoreCclFallbackError::Plan(
                ObjectMarkerOutOfCoreError::ScratchSizeOverflow,
            ))?;
        let reused_fallback_bytes =
            pixels
                .checked_mul(5)
                .ok_or(ObjectMarkerOutOfCoreCclFallbackError::Plan(
                    ObjectMarkerOutOfCoreError::ScratchSizeOverflow,
                ))?;
        let fallback_increment = fallback
            .scratch_bytes()
            .checked_sub(reused_fallback_bytes)
            .ok_or(ObjectMarkerOutOfCoreCclFallbackError::Plan(
                ObjectMarkerOutOfCoreError::ScratchSizeOverflow,
            ))?;
        let fallback_peak = persistent_spool_bytes
            .checked_add(fallback_increment)
            .ok_or(ObjectMarkerOutOfCoreCclFallbackError::Plan(
                ObjectMarkerOutOfCoreError::ScratchSizeOverflow,
            ))?;
        let peak_scratch_bytes = ccl_peak.max(fallback_peak);

        let page_pixels = ccl.maximum_page_pixels();
        let ccl_local_with_channels =
            page_pixels
                .checked_mul(14)
                .ok_or(ObjectMarkerOutOfCoreCclFallbackError::Plan(
                    ObjectMarkerOutOfCoreError::ScratchSizeOverflow,
                ))?;
        let ccl_remap =
            page_pixels
                .checked_mul(8)
                .ok_or(ObjectMarkerOutOfCoreCclFallbackError::Plan(
                    ObjectMarkerOutOfCoreError::ScratchSizeOverflow,
                ))?;
        let halo_width = u64::from(width.min(page_width)).checked_add(2).ok_or(
            ObjectMarkerOutOfCoreCclFallbackError::Plan(
                ObjectMarkerOutOfCoreError::ScratchSizeOverflow,
            ),
        )?;
        let halo_height = u64::from(height.min(page_height)).checked_add(2).ok_or(
            ObjectMarkerOutOfCoreCclFallbackError::Plan(
                ObjectMarkerOutOfCoreError::ScratchSizeOverflow,
            ),
        )?;
        let ccl_seam = halo_width
            .checked_mul(halo_height)
            .and_then(|pixels| pixels.checked_mul(4))
            .and_then(|bytes| bytes.checked_add(halo_width.checked_mul(4)?))
            .ok_or(ObjectMarkerOutOfCoreCclFallbackError::Plan(
                ObjectMarkerOutOfCoreError::ScratchSizeOverflow,
            ))?;
        let peak_page_working_bytes = ccl_local_with_channels
            .max(ccl_remap)
            .max(ccl_seam)
            .max(fallback.maximum_page_working_bytes());

        Ok(Self {
            ccl,
            fallback,
            peak_scratch_bytes,
            peak_page_working_bytes,
        })
    }

    /// Returns the image width and height.
    pub const fn extent(self) -> (u32, u32) {
        self.ccl.extent()
    }

    /// Returns the number of pages.
    pub const fn page_count(self) -> u64 {
        self.ccl.page_count()
    }

    /// Returns the peak simultaneous logical scratch payload across both phases.
    pub const fn scratch_bytes(self) -> u64 {
        self.peak_scratch_bytes
    }

    /// Returns the peak internal page-working payload across both phases.
    pub const fn maximum_page_working_bytes(self) -> u64 {
        self.peak_page_working_bytes
    }

    /// Runs canonical CCL then global fallback from a one-shot page source in one atomic sink
    /// transaction.
    ///
    /// Every source page is read once in `options.page_order`. Canonical labels are staged in
    /// row-major order after global seam resolution; marker pages follow in row-major order after
    /// global fallback statistics. The outer sink is committed once after all workspace files are
    /// removed. Any failure after successful `begin`, including cancellation or cleanup failure,
    /// aborts the outer transaction.
    pub fn execute<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCoreCclFallbackOptions,
        is_cancelled: C,
    ) -> Result<ObjectMarkerOutOfCoreCclFallbackReport, ObjectMarkerOutOfCoreCclFallbackError>
    where
        S: ObjectMarkerOutOfCoreCclFallbackPageSource,
        K: ObjectMarkerOutOfCoreCclFallbackPageSink,
        C: FnMut(ObjectMarkerOutOfCorePhase) -> bool,
    {
        self.execute_with_scratch_factory(
            source,
            sink,
            options,
            is_cancelled,
            &mut create_scratch_file,
        )
    }

    fn execute_with_scratch_factory<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCoreCclFallbackOptions,
        mut is_cancelled: C,
        scratch_factory: &mut dyn FnMut(PathBuf, u64) -> io::Result<ScratchFile>,
    ) -> Result<ObjectMarkerOutOfCoreCclFallbackReport, ObjectMarkerOutOfCoreCclFallbackError>
    where
        S: ObjectMarkerOutOfCoreCclFallbackPageSource,
        K: ObjectMarkerOutOfCoreCclFallbackPageSink,
        C: FnMut(ObjectMarkerOutOfCorePhase) -> bool,
    {
        if self.peak_scratch_bytes > options.maximum_scratch_bytes {
            return Err(ObjectMarkerOutOfCoreCclFallbackError::BudgetExceeded {
                kind: ObjectMarkerOutOfCoreBudgetKind::ScratchPayload,
                required_bytes: self.peak_scratch_bytes,
                maximum_bytes: options.maximum_scratch_bytes,
            });
        }
        if self.peak_page_working_bytes > options.maximum_page_working_bytes {
            return Err(ObjectMarkerOutOfCoreCclFallbackError::BudgetExceeded {
                kind: ObjectMarkerOutOfCoreBudgetKind::PageWorkingSet,
                required_bytes: self.peak_page_working_bytes,
                maximum_bytes: options.maximum_page_working_bytes,
            });
        }
        if !options.scratch_directory.is_dir() {
            return Err(ObjectMarkerOutOfCoreCclFallbackError::InvalidScratchDirectory);
        }
        if is_cancelled(ObjectMarkerOutOfCorePhase::ReadPages) {
            return Err(ObjectMarkerOutOfCoreCclFallbackError::Failed(
                ObjectMarkerOutOfCoreCclFallbackFailure::Cancelled {
                    phase: ObjectMarkerOutOfCorePhase::ReadPages,
                },
            ));
        }

        let mut workspace =
            TemporaryScratch::create(&options.scratch_directory).map_err(|error| {
                ObjectMarkerOutOfCoreCclFallbackError::Failed(
                    ObjectMarkerOutOfCoreCclFallbackFailure::ScratchIo(error),
                )
            })?;
        let mut scratch =
            match CombinedScratchFiles::create(self, workspace.path(), scratch_factory) {
                Ok(scratch) => scratch,
                Err(error) => {
                    return match workspace.cleanup() {
                        Ok(()) => Err(ObjectMarkerOutOfCoreCclFallbackError::Failed(
                            ObjectMarkerOutOfCoreCclFallbackFailure::ScratchIo(error),
                        )),
                        Err(cleanup) => Err(ObjectMarkerOutOfCoreCclFallbackError::Failed(
                            ObjectMarkerOutOfCoreCclFallbackFailure::Cleanup {
                                failure: Box::new(
                                    ObjectMarkerOutOfCoreCclFallbackFailure::ScratchIo(error),
                                ),
                                source: cleanup,
                            },
                        )),
                    };
                }
            };
        let page_buffers = match CombinedCclPageBuffers::new(self.ccl.maximum_page_pixels()) {
            Ok(buffers) => buffers,
            Err(failure) => {
                drop(scratch);
                return match workspace.cleanup() {
                    Ok(()) => Err(ObjectMarkerOutOfCoreCclFallbackError::Failed(failure)),
                    Err(cleanup) => Err(ObjectMarkerOutOfCoreCclFallbackError::Failed(
                        ObjectMarkerOutOfCoreCclFallbackFailure::Cleanup {
                            failure: Box::new(failure),
                            source: cleanup,
                        },
                    )),
                };
            }
        };
        let (width, height) = self.ccl.extent();
        if let Err(begin) = sink.begin([width, height], self.ccl.page_count()) {
            drop(page_buffers);
            drop(scratch);
            return match workspace.cleanup() {
                Ok(()) => Err(ObjectMarkerOutOfCoreCclFallbackError::Begin(begin)),
                Err(cleanup) => Err(ObjectMarkerOutOfCoreCclFallbackError::BeginCleanupFailed {
                    begin,
                    cleanup,
                }),
            };
        }

        let execution = self.execute_after_begin(
            source,
            sink,
            options,
            &mut is_cancelled,
            workspace.path(),
            &mut scratch,
            page_buffers,
        );
        drop(scratch);
        match execution {
            Ok(report) => {
                if let Err(cleanup) = workspace.cleanup() {
                    return Err(abort_combined(
                        sink,
                        ObjectMarkerOutOfCoreCclFallbackFailure::ScratchIo(cleanup),
                    ));
                }
                if is_cancelled(ObjectMarkerOutOfCorePhase::Commit) {
                    return Err(abort_combined(
                        sink,
                        ObjectMarkerOutOfCoreCclFallbackFailure::Cancelled {
                            phase: ObjectMarkerOutOfCorePhase::Commit,
                        },
                    ));
                }
                if let Err(source) = sink.commit() {
                    return Err(abort_combined(
                        sink,
                        ObjectMarkerOutOfCoreCclFallbackFailure::SinkIo {
                            phase: ObjectMarkerOutOfCorePhase::Commit,
                            page_index: None,
                            source,
                        },
                    ));
                }
                Ok(report)
            }
            Err(failure) => {
                let failure = match workspace.cleanup() {
                    Ok(()) => failure,
                    Err(source) => ObjectMarkerOutOfCoreCclFallbackFailure::Cleanup {
                        failure: Box::new(failure),
                        source,
                    },
                };
                Err(abort_combined(sink, failure))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_after_begin<S, K, C>(
        self,
        source: &mut S,
        sink: &mut K,
        options: &ObjectMarkerOutOfCoreCclFallbackOptions,
        is_cancelled: &mut C,
        workspace: &Path,
        scratch: &mut CombinedScratchFiles,
        page_buffers: CombinedCclPageBuffers,
    ) -> Result<ObjectMarkerOutOfCoreCclFallbackReport, ObjectMarkerOutOfCoreCclFallbackFailure>
    where
        S: ObjectMarkerOutOfCoreCclFallbackPageSource,
        K: ObjectMarkerOutOfCoreCclFallbackPageSink,
        C: FnMut(ObjectMarkerOutOfCorePhase) -> bool,
    {
        let ccl_options = ObjectMarkerOutOfCoreCclOptions {
            scratch_directory: workspace.to_path_buf(),
            maximum_scratch_bytes: self.ccl.scratch_bytes(),
            maximum_page_working_bytes: self.ccl.maximum_page_working_bytes(),
            connectivity: options.connectivity,
            page_order: options.page_order,
        };
        let ccl_report = {
            let mut page_source = CombinedCclPageSource {
                source,
                width: self.ccl.extent().0,
                page_count: self.ccl.page_count(),
                distances: &mut scratch.distances,
                peaks: &mut scratch.peaks,
                page_buffers,
                pages_read: 0,
                failure: None,
            };
            let mut page_sink = CombinedCclPageSink {
                plan: self.ccl,
                labels: &mut scratch.labels,
                outer: sink,
                failure: None,
            };
            let result = self.ccl.execute_with_scratch_factory(
                &mut page_source,
                &mut page_sink,
                &ccl_options,
                &mut *is_cancelled,
                &mut create_scratch_file,
            );
            if let Some(failure) = page_source.failure.take() {
                return Err(failure);
            }
            if let Some(failure) = page_sink.failure.take() {
                return Err(failure);
            }
            result.map_err(ObjectMarkerOutOfCoreCclFallbackFailure::Ccl)?
        };

        let fallback_options = ObjectMarkerOutOfCoreFallbackOptions {
            scratch_directory: workspace.to_path_buf(),
            maximum_scratch_bytes: self.fallback.scratch_bytes(),
            maximum_page_working_bytes: self.fallback.maximum_page_working_bytes(),
            page_order: options.page_order,
            upstream_ccl_status: 0,
        };
        let labels_path = workspace.join("canonical-labels.bin");
        let peaks_path = workspace.join("explicit-peaks.bin");
        let mut fallback_scratch_factory =
            |path: PathBuf, bytes: u64| match path.file_name().and_then(|name| name.to_str()) {
                Some("canonical-labels.bin") => {
                    reopen_sized_scratch(&labels_path, self.ccl.label_scratch_bytes())
                }
                Some("explicit-peaks.bin") => reopen_sized_scratch(
                    &peaks_path,
                    u64::from(self.ccl.extent().0) * u64::from(self.ccl.extent().1),
                ),
                _ => create_scratch_file(path, bytes),
            };
        let fallback_report = {
            let mut page_source = CombinedFallbackPageSource {
                plan: self.ccl,
                labels: &mut scratch.labels,
                distances: &mut scratch.distances,
                peaks: &mut scratch.peaks,
                failure: None,
            };
            let mut page_sink = CombinedFallbackPageSink {
                outer: sink,
                failure: None,
            };
            let result = self.fallback.execute_with_scratch_factory(
                &mut page_source,
                &mut page_sink,
                &fallback_options,
                &mut *is_cancelled,
                &mut fallback_scratch_factory,
            );
            if let Some(failure) = page_source.failure.take() {
                return Err(failure);
            }
            if let Some(failure) = page_sink.failure.take() {
                return Err(failure);
            }
            result.map_err(|error| match error {
                ObjectMarkerOutOfCoreFallbackError::Failed(
                    ObjectMarkerOutOfCoreFailure::Cancelled { phase },
                ) => ObjectMarkerOutOfCoreCclFallbackFailure::Cancelled { phase },
                other => ObjectMarkerOutOfCoreCclFallbackFailure::Fallback(other),
            })?
        };

        Ok(ObjectMarkerOutOfCoreCclFallbackReport {
            page_count: self.ccl.page_count(),
            component_count: ccl_report.component_count,
            seeded_component_count: fallback_report.seeded_component_count,
            fallback_component_count: fallback_report.fallback_component_count,
            seam_pair_count: ccl_report.seam_pair_count,
            peak_scratch_bytes: self.peak_scratch_bytes,
            peak_page_working_bytes: self.peak_page_working_bytes,
        })
    }
}

struct CombinedScratchFiles {
    labels: ScratchFile,
    distances: ScratchFile,
    peaks: ScratchFile,
}

impl CombinedScratchFiles {
    fn create(
        plan: ObjectMarkerOutOfCoreCclFallbackPlan,
        directory: &Path,
        scratch_factory: &mut dyn FnMut(PathBuf, u64) -> io::Result<ScratchFile>,
    ) -> io::Result<Self> {
        let pixels = u64::from(plan.ccl.extent().0) * u64::from(plan.ccl.extent().1);
        Ok(Self {
            labels: scratch_factory(
                directory.join("canonical-labels.bin"),
                plan.ccl.label_scratch_bytes(),
            )?,
            distances: scratch_factory(
                directory.join("distances.bin"),
                pixels.checked_mul(4).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "distance spool overflow")
                })?,
            )?,
            peaks: scratch_factory(directory.join("explicit-peaks.bin"), pixels)?,
        })
    }
}

struct CombinedCclPageBuffers {
    distances: Vec<f32>,
    peaks: Vec<u8>,
}

impl CombinedCclPageBuffers {
    fn new(maximum_page_pixels: u64) -> Result<Self, ObjectMarkerOutOfCoreCclFallbackFailure> {
        let capacity = usize::try_from(maximum_page_pixels)
            .map_err(|_| ObjectMarkerOutOfCoreCclFallbackFailure::AllocationFailure)?;
        let distances = allocate_vec::<f32>(capacity)
            .map_err(|_| ObjectMarkerOutOfCoreCclFallbackFailure::AllocationFailure)?;
        let peaks = allocate_vec::<u8>(capacity)
            .map_err(|_| ObjectMarkerOutOfCoreCclFallbackFailure::AllocationFailure)?;
        Ok(Self { distances, peaks })
    }
}

struct CombinedCclPageSource<'a, S> {
    source: &'a mut S,
    width: u32,
    page_count: u64,
    distances: &'a mut ScratchFile,
    peaks: &'a mut ScratchFile,
    page_buffers: CombinedCclPageBuffers,
    pages_read: u64,
    failure: Option<ObjectMarkerOutOfCoreCclFallbackFailure>,
}

impl<S: ObjectMarkerOutOfCoreCclFallbackPageSource> ObjectMarkerOutOfCorePageSource
    for CombinedCclPageSource<'_, S>
{
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        mask: &mut [u8],
    ) -> io::Result<()> {
        let page = ObjectMarkerOutOfCorePage {
            index: page_index,
            origin,
            extent,
        };
        let page_pixels = mask.len();
        self.page_buffers.distances.resize(page_pixels, f32::NAN);
        self.page_buffers.distances.fill(f32::NAN);
        self.page_buffers.peaks.resize(page_pixels, u8::MAX);
        self.page_buffers.peaks.fill(u8::MAX);
        self.source.read_page(
            page_index,
            origin,
            extent,
            mask,
            &mut self.page_buffers.distances,
            &mut self.page_buffers.peaks,
        )?;
        if let Err(error) = write_f32_page(
            &mut **self.distances,
            self.width,
            page,
            &self.page_buffers.distances,
        ) {
            self.failure = Some(ObjectMarkerOutOfCoreCclFallbackFailure::ScratchIo(
                io::Error::new(error.kind(), error.to_string()),
            ));
            return Err(error);
        }
        if let Err(error) = write_u8_page(
            &mut **self.peaks,
            self.width,
            page,
            &self.page_buffers.peaks,
        ) {
            self.failure = Some(ObjectMarkerOutOfCoreCclFallbackFailure::ScratchIo(
                io::Error::new(error.kind(), error.to_string()),
            ));
            return Err(error);
        }
        self.pages_read += 1;
        if self.pages_read == self.page_count {
            self.page_buffers.distances = Vec::new();
            self.page_buffers.peaks = Vec::new();
        }
        Ok(())
    }
}

struct CombinedCclPageSink<'a, K> {
    plan: ObjectMarkerOutOfCoreCclPlan,
    labels: &'a mut ScratchFile,
    outer: &'a mut K,
    failure: Option<ObjectMarkerOutOfCoreCclFallbackFailure>,
}

impl<K: ObjectMarkerOutOfCoreCclFallbackPageSink> ObjectMarkerOutOfCorePageSink
    for CombinedCclPageSink<'_, K>
{
    fn begin(&mut self, _extent: [u32; 2], _page_count: u64) -> io::Result<()> {
        Ok(())
    }

    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        labels: &[u32],
    ) -> io::Result<()> {
        let page = ObjectMarkerOutOfCorePage {
            index: page_index,
            origin,
            extent,
        };
        if let Err(error) = write_label_page(&mut **self.labels, self.plan, page, labels) {
            self.failure = Some(ObjectMarkerOutOfCoreCclFallbackFailure::ScratchIo(
                io::Error::new(error.kind(), error.to_string()),
            ));
            return Err(error);
        }
        if let Err(source) = self
            .outer
            .write_labels_page(page_index, origin, extent, labels)
        {
            self.failure = Some(ObjectMarkerOutOfCoreCclFallbackFailure::SinkIo {
                phase: ObjectMarkerOutOfCorePhase::RemapPages,
                page_index: Some(page_index),
                source: io::Error::new(source.kind(), source.to_string()),
            });
            return Err(source);
        }
        Ok(())
    }

    fn commit(&mut self) -> io::Result<()> {
        Ok(())
    }

    fn abort(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct CombinedFallbackPageSource<'a> {
    plan: ObjectMarkerOutOfCoreCclPlan,
    labels: &'a mut ScratchFile,
    distances: &'a mut ScratchFile,
    peaks: &'a mut ScratchFile,
    failure: Option<ObjectMarkerOutOfCoreCclFallbackFailure>,
}

impl ObjectMarkerOutOfCoreStatsPageSource for CombinedFallbackPageSource<'_> {
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        labels: &mut [u32],
        distances: &mut [f32],
        explicit_peaks: &mut [u8],
    ) -> io::Result<()> {
        let page = ObjectMarkerOutOfCorePage {
            index: page_index,
            origin,
            extent,
        };
        let result = read_label_page(&mut **self.labels, self.plan, page, labels)
            .and_then(|_| read_f32_page(&mut **self.distances, self.plan.width, page, distances))
            .and_then(|_| read_u8_page(&mut **self.peaks, self.plan.width, page, explicit_peaks));
        if let Err(error) = result {
            self.failure = Some(ObjectMarkerOutOfCoreCclFallbackFailure::ScratchIo(
                io::Error::new(error.kind(), error.to_string()),
            ));
            return Err(error);
        }
        Ok(())
    }
}

struct CombinedFallbackPageSink<'a, K> {
    outer: &'a mut K,
    failure: Option<ObjectMarkerOutOfCoreCclFallbackFailure>,
}

impl<K: ObjectMarkerOutOfCoreCclFallbackPageSink> ObjectMarkerOutOfCoreStatsPageSink
    for CombinedFallbackPageSink<'_, K>
{
    fn begin(&mut self, _extent: [u32; 2], _page_count: u64) -> io::Result<()> {
        Ok(())
    }

    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        markers: &[u8],
    ) -> io::Result<()> {
        if let Err(source) = self
            .outer
            .write_markers_page(page_index, origin, extent, markers)
        {
            self.failure = Some(ObjectMarkerOutOfCoreCclFallbackFailure::SinkIo {
                phase: ObjectMarkerOutOfCorePhase::EmitFallback,
                page_index: Some(page_index),
                source: io::Error::new(source.kind(), source.to_string()),
            });
            return Err(source);
        }
        Ok(())
    }

    fn commit(&mut self) -> io::Result<()> {
        Ok(())
    }

    fn abort(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn reopen_sized_scratch(path: &Path, expected_bytes: u64) -> io::Result<ScratchFile> {
    let file = OpenOptions::new().read(true).write(true).open(path)?;
    let actual_bytes = file.metadata()?.len();
    if actual_bytes != expected_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("shared scratch file has {actual_bytes} bytes, expected {expected_bytes}"),
        ));
    }
    Ok(Box::new(file))
}

fn write_f32_page(
    file: &mut dyn ScratchIo,
    image_width: u32,
    page: ObjectMarkerOutOfCorePage,
    values: &[f32],
) -> io::Result<()> {
    for y in 0..page.extent[1] {
        let offset = (u64::from(page.origin[1] + y) * u64::from(image_width)
            + u64::from(page.origin[0]))
            * 4;
        file.seek(SeekFrom::Start(offset))?;
        let row = y as usize * page.extent[0] as usize;
        for value in &values[row..row + page.extent[0] as usize] {
            file.write_all(&value.to_le_bytes())?;
        }
    }
    Ok(())
}

fn read_f32_page(
    file: &mut dyn ScratchIo,
    image_width: u32,
    page: ObjectMarkerOutOfCorePage,
    values: &mut [f32],
) -> io::Result<()> {
    for y in 0..page.extent[1] {
        let offset = (u64::from(page.origin[1] + y) * u64::from(image_width)
            + u64::from(page.origin[0]))
            * 4;
        file.seek(SeekFrom::Start(offset))?;
        let row = y as usize * page.extent[0] as usize;
        for value in &mut values[row..row + page.extent[0] as usize] {
            let mut bytes = [0; 4];
            file.read_exact(&mut bytes)?;
            *value = f32::from_le_bytes(bytes);
        }
    }
    Ok(())
}

fn abort_combined<K: ObjectMarkerOutOfCoreCclFallbackPageSink>(
    sink: &mut K,
    failure: ObjectMarkerOutOfCoreCclFallbackFailure,
) -> ObjectMarkerOutOfCoreCclFallbackError {
    match sink.abort() {
        Ok(()) => ObjectMarkerOutOfCoreCclFallbackError::Failed(failure),
        Err(abort) => ObjectMarkerOutOfCoreCclFallbackError::AbortFailed { failure, abort },
    }
}

#[cfg(test)]
mod injected_scratch_tests {
    use super::*;
    use std::fs::File;

    #[derive(Clone, Copy)]
    enum FailurePoint {
        Read,
        Write,
    }

    struct FailingFile {
        file: File,
        failure: FailurePoint,
    }

    impl Read for FailingFile {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            if matches!(self.failure, FailurePoint::Read) {
                return Err(io::Error::other("injected scratch read"));
            }
            self.file.read(buffer)
        }
    }

    impl Write for FailingFile {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            if matches!(self.failure, FailurePoint::Write) {
                return Err(io::Error::other("injected scratch write"));
            }
            self.file.write(buffer)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.file.flush()
        }
    }

    impl Seek for FailingFile {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            self.file.seek(position)
        }
    }

    struct Source;

    impl ObjectMarkerOutOfCorePageSource for Source {
        fn read_page(
            &mut self,
            _page_index: u64,
            _origin: [u32; 2],
            _extent: [u32; 2],
            destination: &mut [u8],
        ) -> io::Result<()> {
            destination.fill(1);
            Ok(())
        }
    }

    #[derive(Default)]
    struct Sink {
        begun: bool,
        aborted: bool,
        committed: bool,
    }

    impl ObjectMarkerOutOfCorePageSink for Sink {
        fn begin(&mut self, _extent: [u32; 2], _page_count: u64) -> io::Result<()> {
            self.begun = true;
            Ok(())
        }

        fn write_page(
            &mut self,
            _page_index: u64,
            _origin: [u32; 2],
            _extent: [u32; 2],
            _labels: &[u32],
        ) -> io::Result<()> {
            Ok(())
        }

        fn commit(&mut self) -> io::Result<()> {
            self.committed = true;
            Ok(())
        }

        fn abort(&mut self) -> io::Result<()> {
            self.aborted = true;
            Ok(())
        }
    }

    fn scratch_directory() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "motionforge-injected-scratch-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).expect("create isolated scratch root");
        path
    }

    #[test]
    fn ccl_scratch_io_failures_abort_and_remove_temporary_files() {
        for failure in [FailurePoint::Read, FailurePoint::Write] {
            let scratch = scratch_directory();
            let plan = ObjectMarkerOutOfCoreCclPlan::new(1, 1, 1, 1).unwrap();
            let options = ObjectMarkerOutOfCoreCclOptions {
                scratch_directory: scratch.clone(),
                maximum_scratch_bytes: plan.scratch_bytes(),
                maximum_page_working_bytes: plan.maximum_page_working_bytes(),
                connectivity: ObjectMarkerConnectivity::Four,
                page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
            };
            let mut factory = |path: PathBuf, bytes: u64| -> io::Result<Box<dyn ScratchIo>> {
                let file = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .open(&path)?;
                file.set_len(bytes)?;
                let fail_this_file = path.file_name().is_some_and(|name| name == "labels.bin");
                if fail_this_file {
                    Ok(Box::new(FailingFile { file, failure }))
                } else {
                    Ok(Box::new(file))
                }
            };
            let mut source = Source;
            let mut sink = Sink::default();
            let error = plan
                .execute_with_scratch_factory(
                    &mut source,
                    &mut sink,
                    &options,
                    |_| false,
                    &mut factory,
                )
                .expect_err("injected scratch I/O failure must abort the transaction");
            assert!(sink.begun, "scratch access occurs after transaction begin");
            assert!(sink.aborted);
            assert!(!sink.committed);
            assert!(matches!(
                error,
                ObjectMarkerOutOfCoreRunError::Failed(ObjectMarkerOutOfCoreFailure::ScratchIo(_))
            ));
            assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);
            fs::remove_dir(scratch).unwrap();
        }
    }

    #[test]
    fn partial_scratch_creation_failure_precedes_sink_begin_and_cleans_up() {
        let scratch = scratch_directory();
        let plan = ObjectMarkerOutOfCoreCclPlan::new(1, 1, 1, 1).unwrap();
        let options = ObjectMarkerOutOfCoreCclOptions {
            scratch_directory: scratch.clone(),
            maximum_scratch_bytes: plan.scratch_bytes(),
            maximum_page_working_bytes: plan.maximum_page_working_bytes(),
            connectivity: ObjectMarkerConnectivity::Four,
            page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
        };
        let mut factory = |path: PathBuf, bytes: u64| -> io::Result<Box<dyn ScratchIo>> {
            if path.file_name().is_some_and(|name| name == "parents.bin") {
                return Err(io::Error::other("injected create failure"));
            }
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(path)?;
            file.set_len(bytes)?;
            Ok(Box::new(file))
        };
        let mut source = Source;
        let mut sink = Sink::default();
        let error = plan
            .execute_with_scratch_factory(&mut source, &mut sink, &options, |_| false, &mut factory)
            .expect_err("partial scratch setup must fail before publication begins");
        assert!(matches!(
            error,
            ObjectMarkerOutOfCoreRunError::Failed(ObjectMarkerOutOfCoreFailure::ScratchIo(_))
        ));
        assert!(!sink.begun);
        assert!(!sink.aborted);
        assert!(!sink.committed);
        assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);
        fs::remove_dir(scratch).unwrap();
    }

    struct StatsSource;

    impl ObjectMarkerOutOfCoreStatsPageSource for StatsSource {
        fn read_page(
            &mut self,
            _page_index: u64,
            _origin: [u32; 2],
            _extent: [u32; 2],
            labels: &mut [u32],
            distances: &mut [f32],
            explicit_peaks: &mut [u8],
        ) -> io::Result<()> {
            labels.fill(1);
            distances.fill(1.0);
            explicit_peaks.fill(0);
            Ok(())
        }
    }

    #[derive(Default)]
    struct StatsSink {
        begun: bool,
        aborted: bool,
        committed: bool,
    }

    impl ObjectMarkerOutOfCoreStatsPageSink for StatsSink {
        fn begin(&mut self, _extent: [u32; 2], _page_count: u64) -> io::Result<()> {
            self.begun = true;
            Ok(())
        }

        fn write_page(
            &mut self,
            _page_index: u64,
            _origin: [u32; 2],
            _extent: [u32; 2],
            _markers: &[u8],
        ) -> io::Result<()> {
            Ok(())
        }

        fn commit(&mut self) -> io::Result<()> {
            self.committed = true;
            Ok(())
        }

        fn abort(&mut self) -> io::Result<()> {
            self.aborted = true;
            Ok(())
        }
    }

    #[test]
    fn fallback_scratch_io_failures_abort_and_remove_temporary_files() {
        for failure in [FailurePoint::Read, FailurePoint::Write] {
            let scratch = scratch_directory();
            let plan = ObjectMarkerOutOfCoreFallbackPlan::new(1, 1, 1, 1).unwrap();
            let options = ObjectMarkerOutOfCoreFallbackOptions {
                scratch_directory: scratch.clone(),
                maximum_scratch_bytes: plan.scratch_bytes(),
                maximum_page_working_bytes: plan.maximum_page_working_bytes(),
                page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
                upstream_ccl_status: 0,
            };
            let mut factory = |path: PathBuf, bytes: u64| -> io::Result<Box<dyn ScratchIo>> {
                let file = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .open(&path)?;
                file.set_len(bytes)?;
                let fail_this_file = path
                    .file_name()
                    .is_some_and(|name| name == "marker-statistics.bin");
                if fail_this_file {
                    Ok(Box::new(FailingFile { file, failure }))
                } else {
                    Ok(Box::new(file))
                }
            };
            let mut source = StatsSource;
            let mut sink = StatsSink::default();
            let error = plan
                .execute_with_scratch_factory(
                    &mut source,
                    &mut sink,
                    &options,
                    |_| false,
                    &mut factory,
                )
                .expect_err("injected statistics scratch failure must abort publication");
            assert!(sink.begun);
            assert!(sink.aborted);
            assert!(!sink.committed);
            assert!(matches!(
                error,
                ObjectMarkerOutOfCoreFallbackError::Failed(
                    ObjectMarkerOutOfCoreFailure::ScratchIo(_)
                )
            ));
            assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);
            fs::remove_dir(scratch).unwrap();
        }
    }
}

#[cfg(test)]
mod io_batch_tests {
    use super::*;
    use std::{io::Cursor, time::SystemTime};

    #[test]
    fn statistics_batch_predicate_enforces_quarter_density_and_minimum_cardinality() {
        assert!(!should_batch_statistics_range(1, 1, 1, 4));
        assert!(should_batch_statistics_range(2, 1, 8, 4));
        assert!(!should_batch_statistics_range(1, 1, 8, 4));
        assert!(!should_batch_statistics_range(2, 1, 9, 4));
        assert!(!should_batch_statistics_range(2, 1, 8, 2));
    }

    #[derive(Clone, Copy, Debug, Default)]
    struct StatsIoCallCounts {
        seeks: usize,
        reads: usize,
        writes: usize,
        bytes_read: usize,
        bytes_written: usize,
    }

    #[derive(Clone, Default)]
    struct SharedStatsIoCounts(std::sync::Arc<std::sync::Mutex<StatsIoCallCounts>>);

    struct CountedStatsFile {
        file: fs::File,
        counts: SharedStatsIoCounts,
    }

    impl Read for CountedStatsFile {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            let count = self.file.read(buffer)?;
            let mut metrics = self.counts.0.lock().unwrap();
            metrics.reads += 1;
            metrics.bytes_read += count;
            Ok(count)
        }
    }

    impl Write for CountedStatsFile {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            let count = self.file.write(buffer)?;
            let mut metrics = self.counts.0.lock().unwrap();
            metrics.writes += 1;
            metrics.bytes_written += count;
            Ok(count)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.file.flush()
        }
    }

    impl Seek for CountedStatsFile {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            let offset = self.file.seek(position)?;
            self.counts.0.lock().unwrap().seeks += 1;
            Ok(offset)
        }
    }

    struct IsolatedStatsSource {
        width: u32,
        stride: u32,
        reads: Vec<u64>,
    }

    impl ObjectMarkerOutOfCoreStatsPageSource for IsolatedStatsSource {
        fn read_page(
            &mut self,
            page_index: u64,
            origin: [u32; 2],
            extent: [u32; 2],
            labels: &mut [u32],
            distances: &mut [f32],
            explicit_peaks: &mut [u8],
        ) -> io::Result<()> {
            self.reads.push(page_index);
            labels.fill(0);
            distances.fill(0.0);
            explicit_peaks.fill(0);
            for x in 0..extent[0] {
                let global_x = origin[0] + x;
                if global_x.is_multiple_of(self.stride) {
                    let index = x as usize;
                    let global_index =
                        u64::from(origin[1]) * u64::from(self.width) + u64::from(global_x);
                    labels[index] = global_index as u32 + 1;
                    distances[index] = (global_index % 13) as f32;
                    explicit_peaks[index] = u8::from(global_index.is_multiple_of(64));
                }
            }
            Ok(())
        }
    }

    #[derive(Default)]
    struct MarkerCollectingSink {
        width: u32,
        output: Vec<u8>,
        began: bool,
        aborted: bool,
        committed: bool,
    }

    impl ObjectMarkerOutOfCoreStatsPageSink for MarkerCollectingSink {
        fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
            self.width = extent[0];
            self.output = vec![u8::MAX; (extent[0] * extent[1]) as usize];
            self.began = true;
            Ok(())
        }

        fn write_page(
            &mut self,
            _page_index: u64,
            origin: [u32; 2],
            extent: [u32; 2],
            markers: &[u8],
        ) -> io::Result<()> {
            for y in 0..extent[1] {
                let source = (y * extent[0]) as usize;
                let destination = ((origin[1] + y) * self.width + origin[0]) as usize;
                let count = extent[0] as usize;
                self.output[destination..destination + count]
                    .copy_from_slice(&markers[source..source + count]);
            }
            Ok(())
        }

        fn commit(&mut self) -> io::Result<()> {
            self.committed = true;
            Ok(())
        }

        fn abort(&mut self) -> io::Result<()> {
            self.output.clear();
            self.aborted = true;
            Ok(())
        }
    }

    fn execute_isolated_stats_case(
        stride: u32,
        page_order: ObjectMarkerOutOfCorePageOrder,
    ) -> (
        Vec<u8>,
        ObjectMarkerOutOfCoreFallbackReport,
        StatsIoCallCounts,
        Vec<u64>,
    ) {
        let width = 8192_u32;
        let height = 1_u32;
        let page_width = 4096_u32;
        let plan = ObjectMarkerOutOfCoreFallbackPlan::new(width, height, page_width, 1).unwrap();
        assert_eq!(plan.scratch_bytes(), u64::from(width) * 17);
        assert_eq!(
            plan.maximum_page_working_bytes(),
            u64::from(page_width) * 25 + 4096
        );
        let scratch = std::env::temp_dir().join(format!(
            "motionforge-fallback-range-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&scratch).unwrap();
        let options = ObjectMarkerOutOfCoreFallbackOptions {
            scratch_directory: scratch.clone(),
            maximum_scratch_bytes: plan.scratch_bytes(),
            maximum_page_working_bytes: plan.maximum_page_working_bytes(),
            page_order,
            upstream_ccl_status: 0,
        };
        let counts = SharedStatsIoCounts::default();
        let factory_counts = counts.clone();
        let mut factory = move |path: PathBuf, bytes: u64| -> io::Result<ScratchFile> {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)?;
            file.set_len(bytes)?;
            if path
                .file_name()
                .is_some_and(|name| name == "marker-statistics.bin")
            {
                Ok(Box::new(CountedStatsFile {
                    file,
                    counts: factory_counts.clone(),
                }))
            } else {
                Ok(Box::new(file))
            }
        };
        let mut source = IsolatedStatsSource {
            width,
            stride,
            reads: Vec::new(),
        };
        let mut sink = MarkerCollectingSink::default();
        let report = plan
            .execute_with_scratch_factory(&mut source, &mut sink, &options, |_| false, &mut factory)
            .unwrap();
        assert!(sink.began && sink.committed && !sink.aborted);
        assert_eq!(
            sink.output,
            (0..width)
                .map(|x| u8::from(x.is_multiple_of(stride)))
                .collect::<Vec<_>>()
        );
        let components = u64::from(width.div_ceil(stride));
        let seeded = (0..width)
            .filter(|x| x.is_multiple_of(stride) && x.is_multiple_of(64))
            .count() as u64;
        assert_eq!(report.component_count, components);
        assert_eq!(report.seeded_component_count, seeded);
        assert_eq!(report.fallback_component_count, components - seeded);
        assert_eq!(report.page_working_bytes, plan.maximum_page_working_bytes());
        assert_eq!(
            source.reads,
            match page_order {
                ObjectMarkerOutOfCorePageOrder::RowMajor => vec![0, 1],
                ObjectMarkerOutOfCorePageOrder::Reverse => vec![1, 0],
            }
        );
        assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);
        fs::remove_dir(scratch).unwrap();
        let metrics = *counts.0.lock().unwrap();
        (sink.output, report, metrics, source.reads)
    }

    #[test]
    fn fallback_statistics_ranges_batch_dense_ids_and_leave_sparse_ids_unbatched() {
        let components = 4096_usize;
        let (dense_output, dense_report, dense_counts, _) =
            execute_isolated_stats_case(2, ObjectMarkerOutOfCorePageOrder::RowMajor);
        assert_eq!(dense_output.len(), 8192);
        assert_eq!(dense_report.component_count, components as u64);
        assert!(
            dense_counts.seeks * 8 < components * 3,
            "dense stats ranges should use fewer seeks than per-record RMW: {dense_counts:?}"
        );
        assert!(
            dense_counts.bytes_read + dense_counts.bytes_written <= components * 36 * 2,
            "range I/O amplification must stay at or below 2x: {dense_counts:?}"
        );

        let (_, sparse_report, sparse_counts, _) =
            execute_isolated_stats_case(8, ObjectMarkerOutOfCorePageOrder::Reverse);
        assert_eq!(sparse_report.component_count, 1024);
        assert_eq!(sparse_counts.seeks, 3 * 1024);
        assert_eq!(sparse_counts.reads, 2 * 1024);
        assert_eq!(sparse_counts.writes, 1024);
        assert_eq!(
            sparse_counts.bytes_read + sparse_counts.bytes_written,
            36 * 1024
        );
    }

    #[test]
    fn fallback_statistics_ranges_batch_quarter_density_with_bounded_amplification() {
        let (_, report, counts, _) =
            execute_isolated_stats_case(4, ObjectMarkerOutOfCorePageOrder::RowMajor);
        assert_eq!(report.component_count, 2048);
        assert!(
            counts.seeks < 3 * 2048,
            "quarter-density ranges should avoid one seek triplet per component: {counts:?}"
        );
        assert!(
            counts.bytes_read + counts.bytes_written <= 4 * 36 * 2048,
            "quarter-density logical I/O amplification must stay at or below 4x: {counts:?}"
        );
    }

    #[derive(Default)]
    struct CountingScratch {
        bytes: Cursor<Vec<u8>>,
        read_calls: usize,
        write_calls: usize,
    }

    impl Read for CountingScratch {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            self.read_calls += 1;
            self.bytes.read(buffer)
        }
    }

    impl Write for CountingScratch {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            self.write_calls += 1;
            self.bytes.write(buffer)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.bytes.flush()
        }
    }

    impl Seek for CountingScratch {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            self.bytes.seek(position)
        }
    }

    #[test]
    fn u32_page_io_batches_records_into_bounded_row_chunks() {
        let page = ObjectMarkerOutOfCorePage {
            index: 0,
            origin: [0, 0],
            extent: [1500, 2],
        };
        let expected = (0..3000).map(|value| value * 17).collect::<Vec<_>>();
        let mut scratch = CountingScratch::default();

        write_u32_page(&mut scratch, 1500, page, &expected).unwrap();

        assert_eq!(scratch.write_calls, 4, "two bounded writes per row");
        let mut actual = vec![0; expected.len()];
        read_u32_page(&mut scratch, 1500, page, &mut actual).unwrap();
        assert_eq!(scratch.read_calls, 4, "two bounded reads per row");
        assert_eq!(actual, expected);
    }
}
