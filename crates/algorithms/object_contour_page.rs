//! Bounded GPU page emission for contours assembled by `ContourEdgeStitcher`.

use super::OBJECT_CONTOUR_PAGE_EDGES_WGSL;
use super::object_contour_stream::{ContourEdgeIdentity, ContourEdgeRecord};
use std::{error::Error, fmt};

use fluxen_core::{BufferDesc, BufferUsage, PixelFormat, ResourceDimension};
use fluxen_gpu::{
    Access, BufferBinding, GraphError, MixedComputePass, RenderGraph, ShaderId, TextureId,
};

/// Error returned while building or decoding a contour page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObjectContourPageError {
    /// Page or image extents are zero or inconsistent.
    InvalidExtent,
    /// Input is not an RGBA8 2D label page with a one-pixel halo.
    UnsupportedInput,
    /// Readback size differs from the page graph's declared capacity.
    WordCount {
        /// Number of words required by the graph-declared readback capacity.
        expected: usize,
        /// Number of words received in the readback.
        actual: usize,
    },
    /// GPU record is malformed or contains a reserved label.
    InvalidRecord {
        /// Index of the affected record in the readback buffer.
        slot: usize,
        /// Invalid or reserved label found in the GPU record.
        label: u32,
    },
    /// Label input length does not match the declared image extent.
    LabelCount {
        /// Number of labels required by the image extent.
        expected: usize,
        /// Number of labels supplied by the source.
        actual: usize,
    },
    /// Reusable input/output/staging allocations exceed the caller's per-page GPU residency limit.
    GpuBudgetExceeded {
        /// Bytes required for the planned allocation or payload.
        required_bytes: u64,
        /// Maximum bytes allowed by the caller's budget.
        maximum_bytes: u64,
    },
    /// A checked contour-page host payload exceeds the caller's byte budget.
    HostPageBudgetExceeded {
        /// Bytes required for the planned allocation or payload.
        required_bytes: u64,
        /// Maximum bytes allowed by the caller's budget.
        maximum_bytes: u64,
    },
    /// A streamed label range does not begin at the next expected byte offset.
    NonContiguousRange {
        /// Next required byte offset in the input stream.
        expected_offset: u64,
        /// Byte offset supplied for this range.
        actual_offset: u64,
    },
    /// A streamed label range does not contain an integral number of rows.
    MisalignedRange {
        /// Number of bytes supplied in the range.
        byte_len: u64,
        /// Number of bytes in one complete input row.
        row_bytes: u64,
    },
    /// A streamed label range exceeds the declared image or per-input-page extent.
    RangeOutOfBounds {
        /// Exclusive byte offset at the end of the supplied range.
        end_offset: u64,
        /// Total number of bytes in the declared image.
        total_bytes: u64,
        /// Maximum number of bytes accepted in one input page.
        maximum_page_bytes: u64,
    },
    /// The stream ended before every declared label byte was received.
    IncompleteInput {
        /// Number of input bytes required to complete the stream.
        expected_bytes: u64,
        /// Number of input bytes received before the stream ended.
        actual_bytes: u64,
    },
    /// A ready output page must be taken before more input can be consumed.
    OutputPagePending,
    /// Input was supplied after the assembler was finished.
    StreamFinished,
    /// Host memory for a page could not be reserved.
    AllocationFailure,
    /// Graph construction failed.
    Graph(GraphError),
}

impl fmt::Display for ObjectContourPageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidExtent => write!(formatter, "contour page extent is invalid"),
            Self::UnsupportedInput => write!(formatter, "contour page input must be RGBA8 2D"),
            Self::WordCount { expected, actual } => write!(
                formatter,
                "contour page readback has {actual} words; expected {expected}"
            ),
            Self::InvalidRecord { slot, label } => {
                write!(
                    formatter,
                    "contour page record {slot} is invalid with label {label}"
                )
            }
            Self::LabelCount { expected, actual } => write!(
                formatter,
                "contour page source has {actual} labels; expected {expected}"
            ),
            Self::GpuBudgetExceeded {
                required_bytes,
                maximum_bytes,
            } => write!(
                formatter,
                "contour page estimates {required_bytes} live GPU bytes; budget is {maximum_bytes}"
            ),
            Self::HostPageBudgetExceeded {
                required_bytes,
                maximum_bytes,
            } => write!(
                formatter,
                "contour page requires {required_bytes} host payload bytes; budget is {maximum_bytes}"
            ),
            Self::NonContiguousRange {
                expected_offset,
                actual_offset,
            } => write!(
                formatter,
                "label stream range starts at {actual_offset}; expected {expected_offset}"
            ),
            Self::MisalignedRange {
                byte_len,
                row_bytes,
            } => write!(
                formatter,
                "label stream range has {byte_len} bytes; expected a multiple of row size {row_bytes}"
            ),
            Self::RangeOutOfBounds {
                end_offset,
                total_bytes,
                maximum_page_bytes,
            } => write!(
                formatter,
                "label stream range ends at {end_offset}; image size is {total_bytes} bytes and input-page limit is {maximum_page_bytes}"
            ),
            Self::IncompleteInput {
                expected_bytes,
                actual_bytes,
            } => write!(
                formatter,
                "label stream ended at {actual_bytes} bytes; expected {expected_bytes}"
            ),
            Self::OutputPagePending => {
                formatter.write_str("take the ready label band before pushing another range")
            }
            Self::StreamFinished => formatter.write_str("label band stream is already finished"),
            Self::AllocationFailure => write!(formatter, "contour page allocation failed"),
            Self::Graph(error) => write!(formatter, "contour page graph: {error}"),
        }
    }
}

impl Error for ObjectContourPageError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GraphError> for ObjectContourPageError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

/// One padded RGBA8 label page ready for upload to the GPU edge emitter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectContourLabelPage {
    /// Global image coordinate of the non-halo core's upper-left pixel.
    pub origin: [u32; 2],
    /// Valid, non-padding core extent for right and bottom edge pages.
    pub valid_extent: [u32; 2],
    /// Padded texture extent, including a one-pixel halo on every side.
    pub texture_extent: [u32; 2],
    /// Tightly packed little-endian label bytes in RGBA channel order.
    pub pixels: Vec<u8>,
}

/// Lazily packs an image label array into bounded one-pixel-halo pages.
pub struct ObjectContourLabelPages<'a> {
    width: u32,
    height: u32,
    page_width: u32,
    page_height: u32,
    pages_x: u32,
    page_count: u64,
    next_page: u64,
    labels: &'a [u32],
}

impl<'a> ObjectContourLabelPages<'a> {
    /// Creates a row-major page iterator with a checked maximum host allocation per page.
    pub fn new(
        width: u32,
        height: u32,
        page_width: u32,
        page_height: u32,
        labels: &'a [u32],
        maximum_host_page_bytes: u64,
    ) -> Result<Self, ObjectContourPageError> {
        if width == 0 || height == 0 || page_width == 0 || page_height == 0 {
            return Err(ObjectContourPageError::InvalidExtent);
        }
        let expected_labels = usize::try_from(width)
            .ok()
            .and_then(|width| {
                usize::try_from(height)
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        if labels.len() != expected_labels {
            return Err(ObjectContourPageError::LabelCount {
                expected: expected_labels,
                actual: labels.len(),
            });
        }
        let padded_width = page_width
            .checked_add(2)
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        let padded_height = page_height
            .checked_add(2)
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        let page_bytes = u64::from(padded_width)
            .checked_mul(u64::from(padded_height))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        if page_bytes > maximum_host_page_bytes {
            return Err(ObjectContourPageError::HostPageBudgetExceeded {
                required_bytes: page_bytes,
                maximum_bytes: maximum_host_page_bytes,
            });
        }
        let pages_x = width.div_ceil(page_width);
        let pages_y = height.div_ceil(page_height);
        let page_count = u64::from(pages_x)
            .checked_mul(u64::from(pages_y))
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        Ok(Self {
            width,
            height,
            page_width,
            page_height,
            pages_x,
            page_count,
            next_page: 0,
            labels,
        })
    }
}

impl Iterator for ObjectContourLabelPages<'_> {
    type Item = Result<ObjectContourLabelPage, ObjectContourPageError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_page >= self.page_count {
            return None;
        }
        let page_x = u32::try_from(self.next_page % u64::from(self.pages_x)).ok()?;
        let page_y = u32::try_from(self.next_page / u64::from(self.pages_x)).ok()?;
        let origin = [
            page_x.checked_mul(self.page_width)?,
            page_y.checked_mul(self.page_height)?,
        ];
        let valid_extent = [
            self.page_width.min(self.width - origin[0]),
            self.page_height.min(self.height - origin[1]),
        ];
        let texture_extent = [self.page_width + 2, self.page_height + 2];
        let byte_count = usize::try_from(texture_extent[0])
            .ok()
            .and_then(|width| {
                usize::try_from(texture_extent[1])
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .and_then(|pixels| pixels.checked_mul(4));
        let Some(byte_count) = byte_count else {
            self.next_page = self.page_count;
            return Some(Err(ObjectContourPageError::InvalidExtent));
        };
        let mut pixels = Vec::new();
        if pixels.try_reserve_exact(byte_count).is_err() {
            self.next_page = self.page_count;
            return Some(Err(ObjectContourPageError::AllocationFailure));
        }
        for tile_y in 0..texture_extent[1] {
            let image_y = i64::from(origin[1]) + i64::from(tile_y) - 1;
            for tile_x in 0..texture_extent[0] {
                let image_x = i64::from(origin[0]) + i64::from(tile_x) - 1;
                let label = if image_x >= 0
                    && image_y >= 0
                    && image_x < i64::from(self.width)
                    && image_y < i64::from(self.height)
                {
                    self.labels[image_y as usize * self.width as usize + image_x as usize]
                } else {
                    0
                };
                pixels.extend_from_slice(&label.to_le_bytes());
            }
        }
        self.next_page += 1;
        Some(Ok(ObjectContourLabelPage {
            origin,
            valid_extent,
            texture_extent,
            pixels,
        }))
    }
}

/// Incrementally assembles full-width label bands with a one-pixel halo.
///
/// Input ranges are owned, contiguous, row-aligned native-endian `u32` labels. A completed band
/// is held until the next input row supplies its bottom halo; [`finish`](Self::finish) flushes the
/// final band with a zero bottom halo. The assembler retains at most one output page; pages kept
/// by the caller are outside its host payload budget.
pub struct ObjectContourLabelBandAssembler {
    width: u32,
    height: u32,
    core_rows: u32,
    input_page_bytes: u64,
    row_bytes: u64,
    total_bytes: u64,
    next_offset: u64,
    origin_y: u32,
    current_rows: u32,
    core_labels: Vec<u32>,
    top_halo: Vec<u32>,
    has_top_halo: bool,
    pending_input: Option<Vec<u8>>,
    pending_input_offset: usize,
    ready_page: Option<ObjectContourLabelPage>,
    finished: bool,
}

impl ObjectContourLabelBandAssembler {
    /// Creates an assembler with a checked peak host payload budget for one input chunk, the
    /// current core band plus one retained seam row, and one halo-padded output page. This counts
    /// payload lengths, not allocator overhead or pages retained by the caller.
    pub fn new(
        width: u32,
        height: u32,
        core_rows: u32,
        input_page_bytes: u64,
        maximum_host_bytes: u64,
    ) -> Result<Self, ObjectContourPageError> {
        if width == 0 || height == 0 || core_rows == 0 || core_rows > height {
            return Err(ObjectContourPageError::InvalidExtent);
        }
        let row_bytes = u64::from(width)
            .checked_mul(4)
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        let total_bytes = row_bytes
            .checked_mul(u64::from(height))
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        let padded_width = width
            .checked_add(2)
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        let padded_rows = core_rows
            .checked_add(2)
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        if input_page_bytes == 0 || !input_page_bytes.is_multiple_of(row_bytes) {
            return Err(ObjectContourPageError::InvalidExtent);
        }
        let retained_rows = u64::from(core_rows)
            .checked_add(1)
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        let retained_bytes = row_bytes
            .checked_mul(retained_rows)
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        let padded_bytes = u64::from(padded_width)
            .checked_mul(u64::from(padded_rows))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        let required_bytes = input_page_bytes
            .checked_add(retained_bytes)
            .and_then(|bytes| bytes.checked_add(padded_bytes))
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        if required_bytes > maximum_host_bytes {
            return Err(ObjectContourPageError::HostPageBudgetExceeded {
                required_bytes,
                maximum_bytes: maximum_host_bytes,
            });
        }
        let max_core_labels = usize::try_from(
            u64::from(width)
                .checked_mul(u64::from(core_rows))
                .ok_or(ObjectContourPageError::InvalidExtent)?,
        )
        .map_err(|_| ObjectContourPageError::InvalidExtent)?;
        let mut core_labels = Vec::new();
        core_labels
            .try_reserve_exact(max_core_labels)
            .map_err(|_| ObjectContourPageError::AllocationFailure)?;
        let mut top_halo = Vec::new();
        top_halo
            .try_reserve_exact(width as usize)
            .map_err(|_| ObjectContourPageError::AllocationFailure)?;
        Ok(Self {
            width,
            height,
            core_rows,
            input_page_bytes,
            row_bytes,
            total_bytes,
            next_offset: 0,
            origin_y: 0,
            current_rows: 0,
            core_labels,
            top_halo,
            has_top_halo: false,
            pending_input: None,
            pending_input_offset: 0,
            ready_page: None,
            finished: false,
        })
    }

    /// Appends an owned contiguous range of row-aligned native-endian `u32` labels.
    pub fn push_range(
        &mut self,
        byte_offset: u64,
        bytes: Vec<u8>,
    ) -> Result<(), ObjectContourPageError> {
        if self.finished {
            return Err(ObjectContourPageError::StreamFinished);
        }
        if self.ready_page.is_some() || self.pending_input.is_some() {
            return Err(ObjectContourPageError::OutputPagePending);
        }
        if byte_offset != self.next_offset {
            return Err(ObjectContourPageError::NonContiguousRange {
                expected_offset: self.next_offset,
                actual_offset: byte_offset,
            });
        }
        let byte_len =
            u64::try_from(bytes.len()).map_err(|_| ObjectContourPageError::InvalidExtent)?;
        let end_offset = byte_offset
            .checked_add(byte_len)
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        if byte_len > self.input_page_bytes || end_offset > self.total_bytes {
            return Err(ObjectContourPageError::RangeOutOfBounds {
                end_offset,
                total_bytes: self.total_bytes,
                maximum_page_bytes: self.input_page_bytes,
            });
        }
        if byte_len % self.row_bytes != 0 {
            return Err(ObjectContourPageError::MisalignedRange {
                byte_len,
                row_bytes: self.row_bytes,
            });
        }
        self.next_offset = end_offset;
        self.pending_input = Some(bytes);
        self.pending_input_offset = 0;
        let result = self.process_pending_input();
        if result.is_err() {
            self.finished = true;
        }
        result
    }

    /// Finishes the stream after all declared label bytes have been supplied and drained.
    pub fn finish(&mut self) -> Result<(), ObjectContourPageError> {
        if self.finished {
            return Err(ObjectContourPageError::StreamFinished);
        }
        if self.ready_page.is_some() || self.pending_input.is_some() {
            return Err(ObjectContourPageError::OutputPagePending);
        }
        if self.next_offset != self.total_bytes {
            return Err(ObjectContourPageError::IncompleteInput {
                expected_bytes: self.total_bytes,
                actual_bytes: self.next_offset,
            });
        }
        if self.origin_y.checked_add(self.current_rows) != Some(self.height) {
            return Err(ObjectContourPageError::InvalidExtent);
        }
        if let Err(error) = self.emit_page(None) {
            self.finished = true;
            return Err(error);
        }
        self.finished = true;
        Ok(())
    }

    /// Takes the next assembled band, processing already-owned input as needed.
    pub fn next_page(&mut self) -> Option<Result<ObjectContourLabelPage, ObjectContourPageError>> {
        if let Some(page) = self.ready_page.take() {
            return Some(Ok(page));
        }
        match self.process_pending_input() {
            Ok(()) => self.ready_page.take().map(Ok),
            Err(error) => {
                self.finished = true;
                Some(Err(error))
            }
        }
    }

    fn process_pending_input(&mut self) -> Result<(), ObjectContourPageError> {
        let row_bytes =
            usize::try_from(self.row_bytes).map_err(|_| ObjectContourPageError::InvalidExtent)?;
        let Some(bytes) = self.pending_input.take() else {
            return Ok(());
        };
        let mut offset = self.pending_input_offset;
        while self.ready_page.is_none() && offset < bytes.len() {
            let row_start = offset;
            let row_end = row_start
                .checked_add(row_bytes)
                .ok_or(ObjectContourPageError::InvalidExtent)?;
            let input_row = &bytes[row_start..row_end];
            if self.current_rows == self.core_rows {
                let next_origin_y = self
                    .origin_y
                    .checked_add(self.current_rows)
                    .ok_or(ObjectContourPageError::InvalidExtent)?;
                self.emit_page(Some(input_row))?;
                let start = self.core_labels.len() - self.width as usize;
                self.top_halo.clear();
                self.top_halo.extend_from_slice(&self.core_labels[start..]);
                self.has_top_halo = true;
                self.core_labels.clear();
                self.origin_y = next_origin_y;
                self.current_rows = 0;
            }
            for label in input_row.as_chunks::<4>().0 {
                self.core_labels.push(u32::from_ne_bytes(*label));
            }
            self.current_rows += 1;
            offset = row_end;
        }
        if offset == bytes.len() {
            self.pending_input_offset = 0;
            self.pending_input = None;
        } else {
            self.pending_input_offset = offset;
            self.pending_input = Some(bytes);
        }
        Ok(())
    }

    fn emit_page(&mut self, bottom_halo: Option<&[u8]>) -> Result<(), ObjectContourPageError> {
        let padded_width = self
            .width
            .checked_add(2)
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        let padded_height = self
            .current_rows
            .checked_add(2)
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        let byte_count = usize::try_from(
            u64::from(padded_width)
                .checked_mul(u64::from(padded_height))
                .and_then(|pixels| pixels.checked_mul(4))
                .ok_or(ObjectContourPageError::InvalidExtent)?,
        )
        .map_err(|_| ObjectContourPageError::InvalidExtent)?;
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(byte_count)
            .map_err(|_| ObjectContourPageError::AllocationFailure)?;
        let width = self.width as usize;
        let mut append_row = |row: Option<&[u32]>| {
            pixels.extend_from_slice(&0_u32.to_le_bytes());
            if let Some(row) = row {
                for label in row {
                    pixels.extend_from_slice(&label.to_le_bytes());
                }
            } else {
                pixels.resize(pixels.len() + width * 4, 0);
            }
            pixels.extend_from_slice(&0_u32.to_le_bytes());
        };
        append_row(self.has_top_halo.then_some(self.top_halo.as_slice()));
        for row in self.core_labels.chunks_exact(width) {
            append_row(Some(row));
        }
        pixels.extend_from_slice(&0_u32.to_le_bytes());
        if let Some(row) = bottom_halo {
            for label in row.as_chunks::<4>().0 {
                let label = u32::from_ne_bytes(*label);
                pixels.extend_from_slice(&label.to_le_bytes());
            }
        } else {
            pixels.resize(pixels.len() + width * 4, 0);
        }
        pixels.extend_from_slice(&0_u32.to_le_bytes());
        self.ready_page = Some(ObjectContourLabelPage {
            origin: [0, self.origin_y],
            valid_extent: [self.width, self.current_rows],
            texture_extent: [padded_width, padded_height],
            pixels,
        });
        Ok(())
    }
}

/// Fixed-capacity raw directed edge records emitted for one haloed input page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuObjectContourEdgePage {
    /// Storage buffer with one `u32` edge-direction mask and one `u32` label per core pixel.
    pub buffer: fluxen_gpu::BufferId,
    /// Number of bytes in the fixed-capacity edge-record buffer.
    pub byte_len: u64,
    /// Width of the page's non-halo core.
    pub core_width: u32,
    /// Height of the page's non-halo core.
    pub core_height: u32,
    /// Estimated live bytes for the page texture/upload, edge buffer, and readback staging.
    pub estimated_resident_bytes: u64,
}

impl GpuObjectContourEdgePage {
    /// Decodes one page readback into globally owned raw edges.
    ///
    /// `origin` is the image coordinate of the page core's upper-left pixel. `valid_extent`
    /// trims padding from right and bottom pages. Input texels encode one little-endian `u32`
    /// watershed label in RGBA8; labels 0, 1, and `u32::MAX` are excluded.
    pub fn decode(
        &self,
        words: &[u32],
        image_extent: [u32; 2],
        origin: [u32; 2],
        valid_extent: [u32; 2],
    ) -> Result<Vec<ContourEdgeRecord>, ObjectContourPageError> {
        if image_extent.contains(&0)
            || valid_extent.contains(&0)
            || valid_extent[0] > self.core_width
            || valid_extent[1] > self.core_height
            || origin[0]
                .checked_add(valid_extent[0])
                .is_none_or(|end| end > image_extent[0])
            || origin[1]
                .checked_add(valid_extent[1])
                .is_none_or(|end| end > image_extent[1])
        {
            return Err(ObjectContourPageError::InvalidExtent);
        }
        if !self.byte_len.is_multiple_of(4) {
            return Err(ObjectContourPageError::InvalidExtent);
        }
        let expected_words = usize::try_from(self.byte_len / 4)
            .map_err(|_| ObjectContourPageError::InvalidExtent)?;
        let descriptor_words = usize::try_from(self.core_width)
            .ok()
            .and_then(|width| {
                usize::try_from(self.core_height)
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .and_then(|pixels| pixels.checked_mul(2))
            .ok_or(ObjectContourPageError::InvalidExtent)?;
        if words.len() != expected_words || expected_words != descriptor_words {
            return Err(ObjectContourPageError::WordCount {
                expected: expected_words,
                actual: words.len(),
            });
        }

        let mut edge_count = 0_usize;
        for local_y in 0..valid_extent[1] {
            for local_x in 0..valid_extent[0] {
                let pixel = local_y as usize * self.core_width as usize + local_x as usize;
                let record = pixel * 2;
                let edge_mask = words[record];
                if edge_mask & !0x0f != 0 {
                    return Err(ObjectContourPageError::InvalidRecord {
                        slot: pixel * 4 + edge_mask.trailing_zeros() as usize,
                        label: words[record + 1],
                    });
                }
                if edge_mask != 0 {
                    let label = words[record + 1];
                    if label <= 1 || label == u32::MAX {
                        return Err(ObjectContourPageError::InvalidRecord {
                            slot: pixel * 4 + edge_mask.trailing_zeros() as usize,
                            label,
                        });
                    }
                    edge_count = edge_count
                        .checked_add(edge_mask.count_ones() as usize)
                        .ok_or(ObjectContourPageError::InvalidExtent)?;
                }
            }
        }

        let mut edges = Vec::new();
        edges
            .try_reserve_exact(edge_count)
            .map_err(|_| ObjectContourPageError::AllocationFailure)?;
        for local_y in 0..valid_extent[1] {
            for local_x in 0..valid_extent[0] {
                let pixel = local_y as usize * self.core_width as usize + local_x as usize;
                let record = pixel * 2;
                let edge_mask = words[record];
                let label = words[record + 1];
                for direction in 0..4_u8 {
                    if edge_mask & (1 << direction) == 0 {
                        continue;
                    }
                    edges.push(ContourEdgeRecord {
                        edge: ContourEdgeIdentity {
                            x: origin[0] + local_x,
                            y: origin[1] + local_y,
                            direction,
                        },
                        label: Some(label),
                    });
                }
            }
        }
        Ok(edges)
    }
}

/// Declares bounded GPU emission of raw contour edges for a haloed label page.
///
/// The input is RGBA8 with a one-pixel halo on all sides and a non-halo core. Each texel stores
/// one little-endian `u32` label in its four bytes. The returned fixed-capacity buffer stores one
/// four-direction edge mask and label per core pixel; the caller decodes active edges and passes
/// their records to `ContourEdgeStitcher` to close cycles across page seams.
/// `max_gpu_resident_bytes` covers the page texture, a possible upload staging allocation using
/// 256-byte row alignment, edge buffer, and one same-sized readback staging allocation for one
/// in-flight page. Backend allocator metadata and pool fragmentation are excluded.
pub fn add_object_contour_edge_page_to_graph(
    graph: &mut RenderGraph,
    input: TextureId,
    max_gpu_resident_bytes: u64,
) -> Result<GpuObjectContourEdgePage, ObjectContourPageError> {
    let desc = graph
        .texture_desc(input)
        .ok_or(GraphError::UnknownTexture { texture: input })?;
    if desc.dimension != ResourceDimension::D2
        || desc.format != PixelFormat::Rgba8
        || desc.extent.width < 3
        || desc.extent.height < 3
    {
        return Err(ObjectContourPageError::UnsupportedInput);
    }
    let core_width = desc.extent.width - 2;
    let core_height = desc.extent.height - 2;
    let core_pixels = core_width
        .checked_mul(core_height)
        .ok_or(ObjectContourPageError::InvalidExtent)?;
    let byte_len = u64::from(core_pixels)
        .checked_mul(8)
        .ok_or(ObjectContourPageError::InvalidExtent)?;
    let texture_bytes = u64::try_from(
        desc.byte_size()
            .ok_or(ObjectContourPageError::InvalidExtent)?,
    )
    .map_err(|_| ObjectContourPageError::InvalidExtent)?;
    let upload_row_bytes = u64::from(desc.extent.width)
        .checked_mul(4)
        .ok_or(ObjectContourPageError::InvalidExtent)?;
    let aligned_upload_row_bytes = upload_row_bytes
        .div_ceil(256)
        .checked_mul(256)
        .ok_or(ObjectContourPageError::InvalidExtent)?;
    let upload_staging_bytes = aligned_upload_row_bytes
        .checked_mul(u64::from(desc.extent.height))
        .ok_or(ObjectContourPageError::InvalidExtent)?;
    let estimated_resident_bytes = texture_bytes
        .checked_add(upload_staging_bytes)
        .and_then(|texture_and_upload| {
            byte_len
                .checked_mul(2)
                .and_then(|output_and_readback| texture_and_upload.checked_add(output_and_readback))
        })
        .ok_or(ObjectContourPageError::InvalidExtent)?;
    if estimated_resident_bytes > max_gpu_resident_bytes {
        return Err(ObjectContourPageError::GpuBudgetExceeded {
            required_bytes: estimated_resident_bytes,
            maximum_bytes: max_gpu_resident_bytes,
        });
    }
    let output = graph.create_buffer(BufferDesc::new(
        byte_len,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    ))?;
    let shader = ShaderId::new("motionforge.object_contour.page_edges");
    graph.register_wgsl(shader.clone(), OBJECT_CONTOUR_PAGE_EDGES_WGSL)?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "emit object contour page edges".into(),
        shader,
        reads: vec![input],
        writes: vec![],
        buffer_bindings: vec![BufferBinding::storage(1, output, Access::Write)],
        buffer_reads: vec![],
        buffer_writes: vec![output],
        workgroups: [core_width.div_ceil(16), core_height.div_ceil(16), 1],
        parameters: [core_width, core_height, 0, 0]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect(),
    })?;
    Ok(GpuObjectContourEdgePage {
        buffer: output,
        byte_len,
        core_width,
        core_height,
        estimated_resident_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_band_assembler_emits_full_width_pages_with_exact_seam_halos() {
        let (width, height, core_rows) = (7_u32, 5_u32, 2_u32);
        let labels = (0..height)
            .flat_map(|y| (0..width).map(move |x| 2 + 257 * x + 4099 * y))
            .collect::<Vec<u32>>();
        let bytes = labels
            .iter()
            .flat_map(|label| label.to_ne_bytes())
            .collect::<Vec<_>>();
        let row_bytes = width as u64 * 4;
        let mut assembler = ObjectContourLabelBandAssembler::new(
            width,
            height,
            core_rows,
            row_bytes * core_rows as u64,
            284,
        )
        .expect("budget covers one input page, core band, and padded output page");

        assembler
            .push_range(0, bytes[0..row_bytes as usize].to_vec())
            .expect("first irregular chunk contains one complete row");
        assert!(
            assembler.next_page().is_none(),
            "the first core band needs the following row for its bottom halo"
        );
        assembler
            .push_range(
                row_bytes,
                bytes[row_bytes as usize..(row_bytes * 3) as usize].to_vec(),
            )
            .expect("second irregular chunk contains two complete rows");
        let first = assembler
            .next_page()
            .expect("one full-width core band is ready")
            .expect("first band is valid");
        assert_eq!(first, expected_band_page(width, height, 0, 2, &labels));
        assert!(assembler.next_page().is_none());

        assembler
            .push_range(row_bytes * 3, bytes[(row_bytes * 3) as usize..].to_vec())
            .expect("last irregular chunk contains the final two rows");
        let second = assembler
            .next_page()
            .expect("next core band uses the real adjacent rows")
            .expect("second band is valid");
        assert_eq!(second, expected_band_page(width, height, 2, 2, &labels));
        assert!(assembler.next_page().is_none());

        assembler
            .finish()
            .expect("all 7x5 labels were supplied exactly once");
        let last = assembler
            .next_page()
            .expect("finish flushes the final short core band")
            .expect("last partial band is valid");
        assert_eq!(last, expected_band_page(width, height, 4, 1, &labels));
        assert!(assembler.next_page().is_none());
    }

    #[test]
    fn label_band_assembler_handles_unit_extents_with_exact_halos() {
        let one = 0xfedc_ba98_u32;
        let mut single = ObjectContourLabelBandAssembler::new(1, 1, 1, 4, 48).unwrap();
        single.push_range(0, one.to_ne_bytes().to_vec()).unwrap();
        single.finish().unwrap();
        let single_page = single.next_page().unwrap().unwrap();
        assert_eq!(single_page.origin, [0, 0]);
        assert_eq!(single_page.valid_extent, [1, 1]);
        assert_eq!(single_page.texture_extent, [3, 3]);
        assert_eq!(
            unpack_page(&single_page),
            [0, 0, 0, 0, one, 0, 0, 0, 0],
            "1x1 input has one label surrounded by global-zero halo"
        );
        assert!(single.next_page().is_none());

        let vertical = [0x1020_3040_u32, 2, 0xaabb_ccdd];
        let mut one_by_many = ObjectContourLabelBandAssembler::new(1, 3, 1, 4, 48).unwrap();
        for (row, label) in vertical.into_iter().enumerate() {
            one_by_many
                .push_range((row * 4) as u64, label.to_ne_bytes().to_vec())
                .unwrap();
            if row == 0 {
                assert!(one_by_many.next_page().is_none());
            } else {
                let page = one_by_many.next_page().unwrap().unwrap();
                assert_eq!(page, expected_band_page(1, 3, row as u32 - 1, 1, &vertical));
            }
        }
        one_by_many.finish().unwrap();
        let vertical_last = one_by_many.next_page().unwrap().unwrap();
        assert_eq!(vertical_last, expected_band_page(1, 3, 2, 1, &vertical));
        assert!(one_by_many.next_page().is_none());

        let horizontal = [4_u32, 0x0102_0304, 0xaabb_ccdd];
        let horizontal_bytes = horizontal
            .iter()
            .flat_map(|label| label.to_ne_bytes())
            .collect::<Vec<_>>();
        let mut many_by_one = ObjectContourLabelBandAssembler::new(3, 1, 1, 12, 96).unwrap();
        many_by_one.push_range(0, horizontal_bytes).unwrap();
        many_by_one.finish().unwrap();
        let horizontal_page = many_by_one.next_page().unwrap().unwrap();
        assert_eq!(horizontal_page.origin, [0, 0]);
        assert_eq!(horizontal_page.valid_extent, [3, 1]);
        assert_eq!(horizontal_page.texture_extent, [5, 3]);
        assert_eq!(
            unpack_page(&horizontal_page),
            [
                0,
                0,
                0,
                0,
                0,
                0,
                4,
                0x0102_0304,
                0xaabb_ccdd,
                0,
                0,
                0,
                0,
                0,
                0
            ],
            "Nx1 input has global-zero top/bottom rows and left/right columns"
        );
        assert!(many_by_one.next_page().is_none());
    }

    #[test]
    fn label_band_assembler_checks_extent_ranges_budget_and_complete_input() {
        let row_bytes = 7_u64 * 4;
        let constructor = |maximum_host_bytes| {
            ObjectContourLabelBandAssembler::new(7, 5, 2, row_bytes * 2, maximum_host_bytes)
        };
        assert!(matches!(
            ObjectContourLabelBandAssembler::new(0, 5, 2, row_bytes * 2, 256),
            Err(ObjectContourPageError::InvalidExtent)
        ));
        assert!(matches!(
            ObjectContourLabelBandAssembler::new(7, 5, 0, row_bytes * 2, 256),
            Err(ObjectContourPageError::InvalidExtent)
        ));
        assert!(matches!(
            ObjectContourLabelBandAssembler::new(u32::MAX, u32::MAX, u32::MAX, u64::MAX, u64::MAX),
            Err(ObjectContourPageError::InvalidExtent)
        ));
        assert!(matches!(
            ObjectContourLabelBandAssembler::new(7, 5, 2, 55, 256),
            Err(ObjectContourPageError::InvalidExtent)
        ));
        assert!(matches!(
            constructor(283),
            Err(ObjectContourPageError::HostPageBudgetExceeded {
                required_bytes: 284,
                maximum_bytes: 283
            })
        ));
        assert!(constructor(284).is_ok());

        let mut gap = constructor(284).unwrap();
        assert!(matches!(
            gap.push_range(row_bytes, vec![0; 28]),
            Err(ObjectContourPageError::NonContiguousRange {
                expected_offset: 0,
                actual_offset: 28
            })
        ));

        let mut partial_row = constructor(284).unwrap();
        assert!(matches!(
            partial_row.push_range(0, vec![0; 27]),
            Err(ObjectContourPageError::MisalignedRange { .. })
        ));

        let mut duplicate = constructor(284).unwrap();
        duplicate.push_range(0, vec![0; 28]).unwrap();
        assert!(matches!(
            duplicate.push_range(0, vec![0; 28]),
            Err(ObjectContourPageError::NonContiguousRange {
                expected_offset: 28,
                actual_offset: 0
            })
        ));

        let mut overlong = ObjectContourLabelBandAssembler::new(7, 5, 2, 140, 368).unwrap();
        assert!(matches!(
            overlong.push_range(0, vec![0; 144]),
            Err(ObjectContourPageError::RangeOutOfBounds { .. })
        ));

        let mut oversized_input_page = constructor(284).unwrap();
        assert!(matches!(
            oversized_input_page.push_range(0, vec![0; 84]),
            Err(ObjectContourPageError::RangeOutOfBounds {
                maximum_page_bytes: 56,
                ..
            })
        ));

        let mut incomplete = constructor(284).unwrap();
        incomplete.push_range(0, vec![0; 56]).unwrap();
        assert!(matches!(
            incomplete.finish(),
            Err(ObjectContourPageError::IncompleteInput {
                expected_bytes: 140,
                actual_bytes: 56
            })
        ));
    }

    fn expected_band_page(
        width: u32,
        height: u32,
        origin_y: u32,
        core_height: u32,
        labels: &[u32],
    ) -> ObjectContourLabelPage {
        let texture_extent = [width + 2, core_height + 2];
        let mut pixels =
            Vec::with_capacity(texture_extent[0] as usize * texture_extent[1] as usize * 4);
        for page_y in 0..texture_extent[1] {
            let global_y = origin_y as i64 + page_y as i64 - 1;
            for page_x in 0..texture_extent[0] {
                let global_x = page_x as i64 - 1;
                let label = if global_x >= 0
                    && global_y >= 0
                    && global_x < i64::from(width)
                    && global_y < i64::from(height)
                {
                    labels[global_y as usize * width as usize + global_x as usize]
                } else {
                    0
                };
                pixels.extend_from_slice(&label.to_le_bytes());
            }
        }
        ObjectContourLabelPage {
            origin: [0, origin_y],
            valid_extent: [width, core_height],
            texture_extent,
            pixels,
        }
    }

    #[test]
    fn label_pages_pack_halos_and_partial_cores_in_row_major_order() {
        let labels = [2, 3, 4, 5, 6, 7];
        let mut pages = ObjectContourLabelPages::new(3, 2, 2, 1, &labels, 1 << 20).unwrap();
        let first = pages.next().unwrap().unwrap();
        assert_eq!(first.origin, [0, 0]);
        assert_eq!(first.valid_extent, [2, 1]);
        assert_eq!(first.texture_extent, [4, 3]);
        assert_eq!(unpack_page(&first), [0, 0, 0, 0, 0, 2, 3, 4, 0, 5, 6, 7]);

        let second = pages.next().unwrap().unwrap();
        assert_eq!(second.origin, [2, 0]);
        assert_eq!(second.valid_extent, [1, 1]);
        assert_eq!(unpack_page(&second), [0, 0, 0, 0, 3, 4, 0, 0, 6, 7, 0, 0]);

        let third = pages.next().unwrap().unwrap();
        assert_eq!(third.origin, [0, 1]);
        assert_eq!(third.valid_extent, [2, 1]);
        assert_eq!(unpack_page(&third), [0, 2, 3, 4, 0, 5, 6, 7, 0, 0, 0, 0]);

        let fourth = pages.next().unwrap().unwrap();
        assert_eq!(fourth.origin, [2, 1]);
        assert_eq!(fourth.valid_extent, [1, 1]);
        assert_eq!(unpack_page(&fourth), [3, 4, 0, 0, 6, 7, 0, 0, 0, 0, 0, 0]);
        assert!(pages.next().is_none());
    }

    #[test]
    fn label_pages_reject_wrong_source_and_page_budgets() {
        assert!(matches!(
            ObjectContourLabelPages::new(2, 2, 1, 1, &[2, 3, 4], 1024),
            Err(ObjectContourPageError::LabelCount {
                expected: 4,
                actual: 3
            })
        ));
        assert!(matches!(
            ObjectContourLabelPages::new(2, 2, 1, 1, &[2; 4], 35),
            Err(ObjectContourPageError::HostPageBudgetExceeded {
                required_bytes: 36,
                maximum_bytes: 35
            })
        ));
    }

    fn unpack_page(page: &ObjectContourLabelPage) -> Vec<u32> {
        page.pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| u32::from_le_bytes(*bytes))
            .collect()
    }
}
