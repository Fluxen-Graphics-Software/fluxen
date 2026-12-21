use crate::{BufferRange, GraphSession, ProcessingSessionError};
#[cfg(feature = "internal-candidate-tests")]
use fluxen_algorithms::add_object_watershed_frontier_page_to_graph;
use fluxen_algorithms::add_object_watershed_jacobi_page_to_graph;
use fluxen_algorithms::{CountedScratchIo, ScratchIoByteCounts};
use fluxen_core::{
    AlphaMode, CancellationToken, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage,
    Timestamp,
};
use fluxen_gpu::{GraphError, RenderGraph, TextureId};
use fluxen_wgpu::{BufferReadback, WgpuBackend};
use std::{
    error::Error,
    fmt,
    fs::{self, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const MIN_PAGE_EXTENT: u32 = 16;
const MAX_PAGE_EXTENT: u32 = 2048;
const SCRATCH_IO_WORDS: usize = 4096;
const LABEL_BYTES: u64 = 4;
static NEXT_SCRATCH_DIRECTORY_ID: AtomicU64 = AtomicU64::new(0);

pub(crate) fn preflight_object_marker_page_graph(
    page_width: u32,
    page_height: u32,
    backend: &WgpuBackend,
) -> Result<(), ObjectWatershedPagedSessionError> {
    if !(MIN_PAGE_EXTENT..=MAX_PAGE_EXTENT).contains(&page_width)
        || !(MIN_PAGE_EXTENT..=MAX_PAGE_EXTENT).contains(&page_height)
    {
        return Err(ObjectWatershedPagedSessionError::InvalidInput);
    }
    let texture = TextureDesc::rgba8_2d(
        page_width + 2,
        page_height + 2,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input: TextureId = graph.import_texture(texture)?;
    graph.add_upload(
        input,
        zeroed_payload(page_input_bytes(page_width, page_height) as usize)?,
    )?;
    let output =
        add_object_watershed_jacobi_page_to_graph(&mut graph, input, page_width, page_height)?;
    let output_bytes = page_output_bytes(page_width, page_height);
    GraphSession::preflight_buffer_output_with_backend(
        graph,
        input,
        output,
        BufferRange::new(0, output_bytes),
        backend,
    )?;
    Ok(())
}

#[cfg(feature = "internal-candidate-tests")]
pub(crate) fn preflight_object_marker_frontier_page_graph(
    page_width: u32,
    page_height: u32,
    backend: &WgpuBackend,
) -> Result<(), ObjectWatershedPagedSessionError> {
    if !(MIN_PAGE_EXTENT..=MAX_PAGE_EXTENT).contains(&page_width)
        || !(MIN_PAGE_EXTENT..=MAX_PAGE_EXTENT).contains(&page_height)
    {
        return Err(ObjectWatershedPagedSessionError::InvalidInput);
    }
    let input_width = page_width
        .checked_add(2)
        .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
    let input_height = page_height
        .checked_add(2)
        .and_then(|height| height.checked_mul(2))
        .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
    let texture = TextureDesc::rgba8_2d(
        input_width,
        input_height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(texture)?;
    let input_bytes = u64::from(input_width)
        .checked_mul(u64::from(input_height))
        .and_then(|pixels| pixels.checked_mul(4))
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    graph.add_upload(input, zeroed_payload(input_bytes)?)?;
    let output =
        add_object_watershed_frontier_page_to_graph(&mut graph, input, page_width, page_height)?;
    let output_bytes = u64::from(page_width)
        .checked_mul(u64::from(page_height))
        .and_then(|pixels| pixels.checked_mul(8))
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    GraphSession::preflight_buffer_output_with_backend(
        graph,
        input,
        output,
        BufferRange::new(0, output_bytes),
        backend,
    )?;
    Ok(())
}

trait ScratchIo: Read + Write + Seek {}

impl<T: Read + Write + Seek> ScratchIo for T {}

struct ScratchGenerationStore {
    directory: Option<PathBuf>,
    current: Option<Box<dyn ScratchIo>>,
    next: Option<Box<dyn ScratchIo>>,
    generation_bytes: u64,
    current_cursor_offset: Option<u64>,
    next_cursor_offset: Option<u64>,
}

#[derive(Default)]
struct GenerationSummary {
    changed: bool,
    contains_zero: bool,
}

#[cfg(test)]
impl GenerationSummary {
    fn observe_page(
        &mut self,
        previous: &[u32],
        next: &[u32],
    ) -> Result<(), ObjectWatershedPagedSessionError> {
        if previous.len() != next.len() {
            return Err(ObjectWatershedPagedSessionError::InvalidPageReadback);
        }
        for (&previous, &next) in previous.iter().zip(next) {
            self.changed |= previous != next;
            self.contains_zero |= next == 0;
        }
        Ok(())
    }
}

struct PackedStatePage {
    bytes: Vec<u8>,
    previous_labels: Vec<u32>,
}

#[cfg(feature = "internal-candidate-tests")]
#[derive(Debug)]
pub(crate) struct WatershedFrontierPageSchedule {
    width: u32,
    height: u32,
    page_width: u32,
    page_height: u32,
    columns: usize,
    rows: usize,
    active: Vec<u64>,
}

#[cfg(feature = "internal-candidate-tests")]
impl WatershedFrontierPageSchedule {
    #[cfg(test)]
    pub(crate) fn from_frontier(
        width: u32,
        height: u32,
        page_width: u32,
        page_height: u32,
        frontier: &[u32],
    ) -> Result<Self, ObjectWatershedPagedSessionError> {
        let pixel_count = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|count| usize::try_from(count).ok())
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        if width == 0
            || height == 0
            || page_width == 0
            || page_height == 0
            || frontier.len() != pixel_count
        {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        let mut schedule = Self::empty(width, height, page_width, page_height)?;
        for (page_index, row) in frontier.chunks(width as usize).enumerate() {
            let y = page_index as u32;
            schedule.include_frontier_row(0, y, row)?;
        }
        Ok(schedule)
    }

    #[cfg(test)]
    pub(crate) fn from_frontier_rows<F>(
        width: u32,
        height: u32,
        page_width: u32,
        page_height: u32,
        mut read_row: F,
    ) -> Result<Self, ObjectWatershedPagedSessionError>
    where
        F: FnMut(u32) -> Result<Vec<u32>, ObjectWatershedPagedSessionError>,
    {
        let mut schedule = Self::empty(width, height, page_width, page_height)?;
        for y in 0..height {
            let row = read_row(y)?;
            if row.len() != width as usize {
                return Err(ObjectWatershedPagedSessionError::InvalidPageReadback);
            }
            schedule.include_frontier_row(0, y, &row)?;
        }
        Ok(schedule)
    }

    pub(crate) fn empty(
        width: u32,
        height: u32,
        page_width: u32,
        page_height: u32,
    ) -> Result<Self, ObjectWatershedPagedSessionError> {
        if width == 0 || height == 0 || page_width == 0 || page_height == 0 {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        let columns = usize::try_from(width.div_ceil(page_width))
            .map_err(|_| ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        let rows = usize::try_from(height.div_ceil(page_height))
            .map_err(|_| ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        let page_count = columns
            .checked_mul(rows)
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        let word_count = page_count
            .checked_add(u64::BITS as usize - 1)
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?
            / u64::BITS as usize;
        let mut active = Vec::new();
        active
            .try_reserve_exact(word_count)
            .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
        active.resize(word_count, 0);
        Ok(Self {
            width,
            height,
            page_width,
            page_height,
            columns,
            rows,
            active,
        })
    }

    pub(crate) fn include_frontier_row(
        &mut self,
        origin_x: u32,
        y: u32,
        row: &[u32],
    ) -> Result<(), ObjectWatershedPagedSessionError> {
        let end_x = origin_x
            .checked_add(
                u32::try_from(row.len())
                    .map_err(|_| ObjectWatershedPagedSessionError::HostPayloadOverflow)?,
            )
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        if y >= self.height || end_x > self.width {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        for (offset, label) in row.iter().copied().enumerate() {
            if label == 0 {
                continue;
            }
            let x = origin_x
                .checked_add(
                    u32::try_from(offset)
                        .map_err(|_| ObjectWatershedPagedSessionError::HostPayloadOverflow)?,
                )
                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
            self.mark_coordinate(x, y);
            if x > 0 {
                self.mark_coordinate(x - 1, y);
            }
            if x + 1 < self.width {
                self.mark_coordinate(x + 1, y);
            }
            if y > 0 {
                self.mark_coordinate(x, y - 1);
            }
            if y + 1 < self.height {
                self.mark_coordinate(x, y + 1);
            }
        }
        Ok(())
    }

    fn mark_coordinate(&mut self, x: u32, y: u32) {
        let page = (y / self.page_height) as usize * self.columns + (x / self.page_width) as usize;
        self.active[page / u64::BITS as usize] |= 1_u64 << (page % u64::BITS as usize);
    }

    pub(crate) fn page_count(&self) -> usize {
        self.columns * self.rows
    }

    pub(crate) fn next_active_page_index(&self, start: usize) -> Option<usize> {
        (start..self.page_count()).find(|page| self.contains(*page))
    }

    pub(crate) fn previous_active_page_index(&self, before: usize) -> Option<usize> {
        (0..before.min(self.page_count()))
            .rev()
            .find(|page| self.contains(*page))
    }

    pub(crate) fn clear(&mut self) {
        self.active.fill(0);
    }

    #[cfg(test)]
    pub(crate) fn metadata_bytes(&self) -> usize {
        self.active.capacity() * std::mem::size_of::<u64>()
    }

    pub(crate) fn contains(&self, page_index: usize) -> bool {
        page_index < self.page_count()
            && self.active[page_index / u64::BITS as usize]
                & (1_u64 << (page_index % u64::BITS as usize))
                != 0
    }
}

#[cfg(feature = "internal-candidate-tests")]
pub(crate) struct WatershedFrontierScratchStore {
    directory: PathBuf,
    state: Option<Box<dyn ScratchIo>>,
    current_frontier: Option<Box<dyn ScratchIo>>,
    next_frontier: Option<Box<dyn ScratchIo>>,
    pixel_count: usize,
    plane_bytes: u64,
}

#[cfg(feature = "internal-candidate-tests")]
impl WatershedFrontierScratchStore {
    #[cfg(test)]
    pub(crate) fn create(
        parent: &Path,
        width: u32,
        height: u32,
        maximum_payload_bytes: u64,
    ) -> Result<Self, ObjectWatershedPagedSessionError> {
        Self::create_with_counts(parent, width, height, maximum_payload_bytes, None)
    }

    fn create_with_counts(
        parent: &Path,
        width: u32,
        height: u32,
        maximum_payload_bytes: u64,
        counts: Option<ScratchIoByteCounts>,
    ) -> Result<Self, ObjectWatershedPagedSessionError> {
        let pixel_count = u64::from(width)
            .checked_mul(u64::from(height))
            .filter(|count| *count > 0 && *count <= u64::from(u32::MAX))
            .and_then(|count| usize::try_from(count).ok())
            .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
        let plane_bytes = u64::try_from(pixel_count)
            .ok()
            .and_then(|pixels| pixels.checked_mul(LABEL_BYTES))
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        let required_payload_bytes = plane_bytes
            .checked_mul(3)
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        if required_payload_bytes > maximum_payload_bytes {
            return Err(ObjectWatershedPagedSessionError::ScratchBudgetExceeded {
                limit_bytes: maximum_payload_bytes,
                required_bytes: required_payload_bytes,
            });
        }
        if !parent.is_dir() {
            return Err(ObjectWatershedPagedSessionError::ScratchDirectoryUnavailable);
        }

        let directory = create_scratch_directory(parent)?;
        let created = (|| {
            let mut planes = Vec::new();
            for file_name in ["state.bin", "frontier-a.bin", "frontier-b.bin"] {
                let path = directory.join(file_name);
                let file = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .open(path)?;
                file.set_len(plane_bytes)?;
                if let Some(counts) = counts.as_ref() {
                    planes
                        .push(Box::new(CountedScratchIo::new(file, counts.clone()))
                            as Box<dyn ScratchIo>);
                } else {
                    planes.push(Box::new(file) as Box<dyn ScratchIo>);
                }
            }
            Ok::<_, io::Error>(planes)
        })();
        let mut planes = match created {
            Ok(planes) => planes,
            Err(source) => {
                let operation = scratch_error("create frontier generations", source);
                return match fs::remove_dir_all(&directory) {
                    Ok(()) => Err(operation),
                    Err(source) => Err(ObjectWatershedPagedSessionError::ScratchCleanup {
                        operation: Box::new(operation),
                        source,
                    }),
                };
            }
        };
        let next_frontier = planes
            .pop()
            .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?;
        let current_frontier = planes
            .pop()
            .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?;
        let state = planes
            .pop()
            .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?;
        Ok(Self {
            directory,
            state: Some(state),
            current_frontier: Some(current_frontier),
            next_frontier: Some(next_frontier),
            pixel_count,
            plane_bytes,
        })
    }

    #[cfg(test)]
    pub(crate) fn initialize(
        &mut self,
        state: &[u32],
        frontier: &[u32],
    ) -> Result<(), ObjectWatershedPagedSessionError> {
        if state.len() != self.pixel_count || frontier.len() != self.pixel_count {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        Self::write_words(
            self.state
                .as_mut()
                .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?,
            self.plane_bytes,
            0,
            state,
        )?;
        Self::write_words(
            self.current_frontier
                .as_mut()
                .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?,
            self.plane_bytes,
            0,
            frontier,
        )
    }

    pub(crate) fn read_state(
        &mut self,
        offset: usize,
        count: usize,
    ) -> Result<Vec<u32>, ObjectWatershedPagedSessionError> {
        Self::read_words(
            self.state
                .as_mut()
                .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?,
            self.pixel_count,
            offset,
            count,
        )
    }

    pub(crate) fn write_state(
        &mut self,
        offset: usize,
        words: &[u32],
    ) -> Result<(), ObjectWatershedPagedSessionError> {
        Self::write_words(
            self.state
                .as_mut()
                .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?,
            self.plane_bytes,
            offset,
            words,
        )
    }

    pub(crate) fn read_current_frontier(
        &mut self,
        offset: usize,
        count: usize,
    ) -> Result<Vec<u32>, ObjectWatershedPagedSessionError> {
        Self::read_words(
            self.current_frontier
                .as_mut()
                .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?,
            self.pixel_count,
            offset,
            count,
        )
    }

    pub(crate) fn write_current_frontier(
        &mut self,
        offset: usize,
        words: &[u32],
    ) -> Result<(), ObjectWatershedPagedSessionError> {
        Self::write_words(
            self.current_frontier
                .as_mut()
                .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?,
            self.plane_bytes,
            offset,
            words,
        )
    }

    #[cfg(test)]
    pub(crate) fn read_next_frontier(
        &mut self,
        offset: usize,
        count: usize,
    ) -> Result<Vec<u32>, ObjectWatershedPagedSessionError> {
        Self::read_words(
            self.next_frontier
                .as_mut()
                .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?,
            self.pixel_count,
            offset,
            count,
        )
    }

    pub(crate) fn write_next_frontier(
        &mut self,
        offset: usize,
        words: &[u32],
    ) -> Result<(), ObjectWatershedPagedSessionError> {
        Self::write_words(
            self.next_frontier
                .as_mut()
                .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?,
            self.plane_bytes,
            offset,
            words,
        )
    }

    pub(crate) fn swap_frontiers(&mut self) -> Result<(), ObjectWatershedPagedSessionError> {
        let current = self
            .current_frontier
            .as_mut()
            .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?;
        let next = self
            .next_frontier
            .as_mut()
            .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?;
        std::mem::swap(current, next);
        Ok(())
    }

    fn read_boundary_page(
        &mut self,
        width: usize,
        height: usize,
        origin: [u32; 2],
        extent: [u32; 2],
    ) -> Result<Vec<u32>, ObjectWatershedPagedSessionError> {
        let origin_x = usize::try_from(origin[0])
            .map_err(|_| ObjectWatershedPagedSessionError::InvalidInput)?;
        let origin_y = usize::try_from(origin[1])
            .map_err(|_| ObjectWatershedPagedSessionError::InvalidInput)?;
        let core_width = usize::try_from(extent[0])
            .map_err(|_| ObjectWatershedPagedSessionError::InvalidInput)?;
        let core_height = usize::try_from(extent[1])
            .map_err(|_| ObjectWatershedPagedSessionError::InvalidInput)?;
        let halo_origin_x = origin_x.saturating_sub(1);
        let halo_origin_y = origin_y.saturating_sub(1);
        let halo_end_x = origin_x
            .saturating_add(core_width)
            .saturating_add(1)
            .min(width);
        let halo_end_y = origin_y
            .saturating_add(core_height)
            .saturating_add(1)
            .min(height);
        let halo_width = halo_end_x
            .checked_sub(halo_origin_x)
            .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
        let halo_height = halo_end_y
            .checked_sub(halo_origin_y)
            .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
        let mut halo = Vec::new();
        halo.try_reserve_exact(
            halo_width
                .checked_mul(halo_height)
                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?,
        )
        .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
        for row in 0..halo_height {
            let pixel_offset = (halo_origin_y + row)
                .checked_mul(width)
                .and_then(|offset| offset.checked_add(halo_origin_x))
                .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
            halo.extend(self.read_state(pixel_offset, halo_width)?);
        }
        let mut output = Vec::new();
        output
            .try_reserve_exact(
                core_width
                    .checked_mul(core_height)
                    .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?,
            )
            .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
        let core_offset_x = origin_x - halo_origin_x;
        let core_offset_y = origin_y - halo_origin_y;
        for local_y in 0..core_height {
            for local_x in 0..core_width {
                let halo_x = core_offset_x + local_x;
                let halo_y = core_offset_y + local_y;
                let index = halo_y * halo_width + halo_x;
                let value = halo[index];
                let has_lower_neighbor = value > 1
                    && value != u32::MAX
                    && ((halo_x > 0 && is_lower_watershed_neighbor(halo[index - 1], value))
                        || (halo_x + 1 < halo_width
                            && is_lower_watershed_neighbor(halo[index + 1], value))
                        || (halo_y > 0
                            && is_lower_watershed_neighbor(halo[index - halo_width], value))
                        || (halo_y + 1 < halo_height
                            && is_lower_watershed_neighbor(halo[index + halo_width], value)));
                output.push(if has_lower_neighbor { u32::MAX } else { value });
            }
        }
        Ok(output)
    }

    pub(crate) fn try_cleanup(&mut self) -> Result<(), ObjectWatershedPagedSessionError> {
        self.state = None;
        self.current_frontier = None;
        self.next_frontier = None;
        if !self.directory.exists() {
            return Ok(());
        }
        fs::remove_dir_all(&self.directory)
            .map_err(|error| scratch_error("remove frontier generation directory", error))
    }

    fn read_words(
        file: &mut Box<dyn ScratchIo>,
        pixel_count: usize,
        offset: usize,
        count: usize,
    ) -> Result<Vec<u32>, ObjectWatershedPagedSessionError> {
        let _end = offset
            .checked_add(count)
            .filter(|end| *end <= pixel_count)
            .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
        let byte_length = count
            .checked_mul(4)
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(byte_length)
            .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
        bytes.resize(byte_length, 0);
        let byte_offset = u64::try_from(offset)
            .ok()
            .and_then(|offset| offset.checked_mul(LABEL_BYTES))
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        file.seek(SeekFrom::Start(byte_offset))
            .map_err(|error| scratch_error("seek frontier generation", error))?;
        file.read_exact(&mut bytes)
            .map_err(|error| scratch_error("read frontier generation", error))?;
        let mut words = Vec::new();
        words
            .try_reserve_exact(count)
            .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
        words.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| u32::from_le_bytes(*bytes)),
        );
        Ok(words)
    }

    fn write_words(
        file: &mut Box<dyn ScratchIo>,
        plane_bytes: u64,
        offset: usize,
        words: &[u32],
    ) -> Result<(), ObjectWatershedPagedSessionError> {
        let byte_offset = u64::try_from(offset)
            .ok()
            .and_then(|offset| offset.checked_mul(LABEL_BYTES))
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        let byte_length = words
            .len()
            .checked_mul(4)
            .and_then(|length| u64::try_from(length).ok())
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        let _end = byte_offset
            .checked_add(byte_length)
            .filter(|end| *end <= plane_bytes)
            .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
        let byte_length = usize::try_from(byte_length)
            .map_err(|_| ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(byte_length)
            .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
        for word in words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        file.seek(SeekFrom::Start(byte_offset))
            .map_err(|error| scratch_error("seek frontier generation", error))?;
        file.write_all(&bytes)
            .map_err(|error| scratch_error("write frontier generation", error))?;
        Ok(())
    }
}

#[cfg(feature = "internal-candidate-tests")]
impl Drop for WatershedFrontierScratchStore {
    fn drop(&mut self) {
        let _ = self.try_cleanup();
    }
}

pub(crate) struct PagedWatershedOptions<'a> {
    pub(crate) generation_limit: u32,
    pub(crate) maximum_host_payload_bytes: u64,
    pub(crate) scratch_directory: &'a Path,
    pub(crate) maximum_scratch_payload_bytes: u64,
    pub(crate) scratch_io_counts: Option<ScratchIoByteCounts>,
}

struct PagedWatershedInitialization {
    width: u32,
    height: u32,
    component_status: u32,
    marker_status: u32,
    initial_bytes: u64,
    stream_converged_pages: bool,
    page_shape: Option<(u32, u32)>,
}

pub(crate) fn page_shape_for(width: u32, height: u32) -> (u32, u32) {
    (
        width.clamp(MIN_PAGE_EXTENT, MAX_PAGE_EXTENT),
        height.clamp(MIN_PAGE_EXTENT, MAX_PAGE_EXTENT),
    )
}

pub(crate) fn configured_page_shape(
    width: u32,
    height: u32,
    requested: Option<(u32, u32)>,
) -> Option<(u32, u32)> {
    if width == 0 || height == 0 {
        return None;
    }
    let Some((requested_width, requested_height)) = requested else {
        return Some(page_shape_for(width, height));
    };
    if !(MIN_PAGE_EXTENT..=MAX_PAGE_EXTENT).contains(&requested_width)
        || !(MIN_PAGE_EXTENT..=MAX_PAGE_EXTENT).contains(&requested_height)
    {
        return None;
    }
    Some((
        width.min(requested_width).max(MIN_PAGE_EXTENT),
        height.min(requested_height).max(MIN_PAGE_EXTENT),
    ))
}

fn page_input_bytes(page_width: u32, page_height: u32) -> u64 {
    u64::from(page_width + 2) * u64::from(page_height + 2) * 4
}

fn page_output_bytes(page_width: u32, page_height: u32) -> u64 {
    u64::from(page_width) * u64::from(page_height) * 4
}

impl ScratchGenerationStore {
    fn create_in_memory(
        pixel_count: usize,
        maximum_host_payload_bytes: u64,
    ) -> Result<Self, ObjectWatershedPagedSessionError> {
        let generation_bytes = u64::try_from(pixel_count)
            .ok()
            .and_then(|pixels| pixels.checked_mul(LABEL_BYTES))
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        let required_host_bytes = generation_bytes
            .checked_mul(2)
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        if required_host_bytes > maximum_host_payload_bytes {
            return Err(
                ObjectWatershedPagedSessionError::HostPayloadBudgetExceeded {
                    limit_bytes: maximum_host_payload_bytes,
                    required_bytes: required_host_bytes,
                },
            );
        }
        let allocation_bytes = usize::try_from(generation_bytes)
            .map_err(|_| ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        let mut current_bytes = Vec::new();
        current_bytes
            .try_reserve_exact(allocation_bytes)
            .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
        current_bytes.resize(allocation_bytes, 0);
        let mut next_bytes = Vec::new();
        next_bytes
            .try_reserve_exact(allocation_bytes)
            .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
        next_bytes.resize(allocation_bytes, 0);
        Ok(Self {
            directory: None,
            current: Some(Box::new(io::Cursor::new(current_bytes))),
            next: Some(Box::new(io::Cursor::new(next_bytes))),
            generation_bytes,
            current_cursor_offset: None,
            next_cursor_offset: None,
        })
    }

    #[cfg(test)]
    fn create(
        parent: &Path,
        pixel_count: usize,
        maximum_payload_bytes: u64,
    ) -> Result<Self, ObjectWatershedPagedSessionError> {
        Self::create_with_counts(parent, pixel_count, maximum_payload_bytes, None)
    }

    fn create_with_counts(
        parent: &Path,
        pixel_count: usize,
        maximum_payload_bytes: u64,
        counts: Option<ScratchIoByteCounts>,
    ) -> Result<Self, ObjectWatershedPagedSessionError> {
        Self::create_with(parent, pixel_count, maximum_payload_bytes, |path, bytes| {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(path)?;
            file.set_len(bytes)?;
            if let Some(counts) = counts.as_ref() {
                Ok(Box::new(CountedScratchIo::new(file, counts.clone())) as Box<dyn ScratchIo>)
            } else {
                Ok(Box::new(file) as Box<dyn ScratchIo>)
            }
        })
    }

    fn create_with<F>(
        parent: &Path,
        pixel_count: usize,
        maximum_payload_bytes: u64,
        mut create_file: F,
    ) -> Result<Self, ObjectWatershedPagedSessionError>
    where
        F: FnMut(&Path, u64) -> io::Result<Box<dyn ScratchIo>>,
    {
        let generation_bytes = u64::try_from(pixel_count)
            .ok()
            .and_then(|pixels| pixels.checked_mul(LABEL_BYTES))
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        let required_payload_bytes = generation_bytes
            .checked_mul(2)
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        if required_payload_bytes > maximum_payload_bytes {
            return Err(ObjectWatershedPagedSessionError::ScratchBudgetExceeded {
                limit_bytes: maximum_payload_bytes,
                required_bytes: required_payload_bytes,
            });
        }
        if !parent.is_dir() {
            return Err(ObjectWatershedPagedSessionError::ScratchDirectoryUnavailable);
        }

        let directory = create_scratch_directory(parent)?;
        let current_path = directory.join("generation-a.bin");
        let next_path = directory.join("generation-b.bin");
        let created = (|| {
            let current = create_file(&current_path, generation_bytes)
                .map_err(|error| scratch_error("create current generation", error))?;
            let next = create_file(&next_path, generation_bytes)
                .map_err(|error| scratch_error("create next generation", error))?;
            Ok::<_, ObjectWatershedPagedSessionError>((current, next))
        })();
        let (current, next) = match created {
            Ok(files) => files,
            Err(error) => {
                let cleanup = fs::remove_dir_all(&directory);
                return match cleanup {
                    Ok(()) => Err(error),
                    Err(cleanup_error) => Err(ObjectWatershedPagedSessionError::ScratchCleanup {
                        operation: Box::new(error),
                        source: cleanup_error,
                    }),
                };
            }
        };
        Ok(Self {
            directory: Some(directory),
            current: Some(current),
            next: Some(next),
            generation_bytes,
            current_cursor_offset: None,
            next_cursor_offset: None,
        })
    }

    fn initialize_current(
        &mut self,
        labels: &[u32],
    ) -> Result<(), ObjectWatershedPagedSessionError> {
        if u64::try_from(labels.len())
            .ok()
            .and_then(|length| length.checked_mul(LABEL_BYTES))
            != Some(self.generation_bytes)
        {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        let current = self
            .current
            .as_mut()
            .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?;
        current
            .seek(SeekFrom::Start(0))
            .map_err(|error| scratch_error("seek current generation", error))?;
        let mut bytes = [0_u8; SCRATCH_IO_WORDS * 4];
        for chunk in labels.chunks(SCRATCH_IO_WORDS) {
            let length = chunk.len() * 4;
            let (output_words, _) = bytes[..length].as_chunks_mut::<4>();
            for (word, output) in chunk.iter().zip(output_words) {
                *output = word.to_le_bytes();
            }
            current
                .write_all(&bytes[..length])
                .map_err(|error| scratch_error("write initial generation", error))?;
        }
        current
            .flush()
            .map_err(|error| scratch_error("flush initial generation", error))?;
        self.current_cursor_offset = Some(self.generation_bytes);
        Ok(())
    }

    fn initialize_current_from_pages<F>(
        &mut self,
        width: u32,
        height: u32,
        page_width: u32,
        page_height: u32,
        mut read_page: F,
    ) -> Result<(bool, bool), ObjectWatershedPagedSessionError>
    where
        F: FnMut([u32; 2], [u32; 2]) -> Result<Vec<u32>, ObjectWatershedPagedSessionError>,
    {
        let mut has_foreground = false;
        let mut has_marker = false;
        let mut page_y = 0;
        while page_y < height {
            let mut page_x = 0;
            while page_x < width {
                let extent = [
                    width.saturating_sub(page_x).min(page_width),
                    height.saturating_sub(page_y).min(page_height),
                ];
                let labels = read_page([page_x, page_y], extent)?;
                let expected_pixels = usize::try_from(u64::from(extent[0]) * u64::from(extent[1]))
                    .map_err(|_| ObjectWatershedPagedSessionError::InvalidInput)?;
                if labels.len() != expected_pixels {
                    return Err(ObjectWatershedPagedSessionError::InvalidInput);
                }
                for label in &labels {
                    has_foreground |= *label != 1;
                    has_marker |= *label > 1 && *label != u32::MAX;
                }
                for local_y in 0..extent[1] {
                    let row_start = (local_y * extent[0]) as usize;
                    let row = &labels[row_start..row_start + extent[0] as usize];
                    let pixel_offset = u64::from(page_y + local_y)
                        .checked_mul(u64::from(width))
                        .and_then(|offset| offset.checked_add(u64::from(page_x)))
                        .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
                    let byte_offset = pixel_offset
                        .checked_mul(LABEL_BYTES)
                        .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
                    let current = self
                        .current
                        .as_mut()
                        .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?;
                    current
                        .seek(SeekFrom::Start(byte_offset))
                        .map_err(|error| scratch_error("seek initial page", error))?;
                    let mut bytes = [0_u8; MAX_PAGE_EXTENT as usize * 4];
                    let row_bytes = row
                        .len()
                        .checked_mul(4)
                        .filter(|length| *length <= bytes.len())
                        .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
                    let (words, _) = bytes[..row_bytes].as_chunks_mut::<4>();
                    for (label, word) in row.iter().zip(words) {
                        *word = label.to_le_bytes();
                    }
                    current
                        .write_all(&bytes[..row_bytes])
                        .map_err(|error| scratch_error("write initial page", error))?;
                }
                page_x = page_x
                    .checked_add(extent[0])
                    .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
            }
            page_y = page_y
                .checked_add(height.saturating_sub(page_y).min(page_height))
                .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
        }
        self.current
            .as_mut()
            .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?
            .flush()
            .map_err(|error| scratch_error("flush initial pages", error))?;
        self.current_cursor_offset = None;
        Ok((has_foreground, has_marker))
    }

    fn read_current_words(
        &mut self,
        pixel_offset: usize,
        output: &mut [u32],
    ) -> Result<(), ObjectWatershedPagedSessionError> {
        let byte_offset = u64::try_from(pixel_offset)
            .ok()
            .and_then(|offset| offset.checked_mul(LABEL_BYTES))
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        let byte_length = output
            .len()
            .checked_mul(4)
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        let mut bytes = [0_u8; SCRATCH_IO_WORDS * 4];
        if byte_length > bytes.len() {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        let current = self
            .current
            .as_mut()
            .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?;
        if self.current_cursor_offset != Some(byte_offset) {
            current
                .seek(SeekFrom::Start(byte_offset))
                .map_err(|error| scratch_error("seek current generation", error))?;
        }
        current
            .read_exact(&mut bytes[..byte_length])
            .map_err(|error| scratch_error("read current generation", error))?;
        self.current_cursor_offset = Some(
            byte_offset
                .checked_add(byte_length as u64)
                .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?,
        );
        let (input_words, _) = bytes[..byte_length].as_chunks::<4>();
        for (word, bytes) in output.iter_mut().zip(input_words) {
            *word = u32::from_le_bytes(*bytes);
        }
        Ok(())
    }

    #[cfg(test)]
    fn write_next_words(
        &mut self,
        pixel_offset: usize,
        input: &[u32],
    ) -> Result<(), ObjectWatershedPagedSessionError> {
        let byte_offset = u64::try_from(pixel_offset)
            .ok()
            .and_then(|offset| offset.checked_mul(LABEL_BYTES))
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        let byte_length = input
            .len()
            .checked_mul(4)
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        let mut bytes = [0_u8; SCRATCH_IO_WORDS * 4];
        if byte_length > bytes.len() {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        let (output_words, _) = bytes[..byte_length].as_chunks_mut::<4>();
        for (word, output) in input.iter().zip(output_words) {
            *output = word.to_le_bytes();
        }
        let next = self
            .next
            .as_mut()
            .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?;
        if self.next_cursor_offset != Some(byte_offset) {
            next.seek(SeekFrom::Start(byte_offset))
                .map_err(|error| scratch_error("seek next generation", error))?;
        }
        if let Err(error) = next.write_all(&bytes[..byte_length]) {
            self.next_cursor_offset = None;
            return Err(scratch_error("write next generation", error));
        }
        self.next_cursor_offset = Some(
            byte_offset
                .checked_add(byte_length as u64)
                .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?,
        );
        Ok(())
    }

    fn write_next_bytes(
        &mut self,
        pixel_offset: usize,
        input: &[u8],
    ) -> Result<(), ObjectWatershedPagedSessionError> {
        if !input.len().is_multiple_of(4) || input.len() > SCRATCH_IO_WORDS * 4 {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        let byte_offset = u64::try_from(pixel_offset)
            .ok()
            .and_then(|offset| offset.checked_mul(LABEL_BYTES))
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        let next = self
            .next
            .as_mut()
            .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?;
        if self.next_cursor_offset != Some(byte_offset) {
            next.seek(SeekFrom::Start(byte_offset))
                .map_err(|error| scratch_error("seek next generation", error))?;
        }
        if let Err(error) = next.write_all(input) {
            self.next_cursor_offset = None;
            return Err(scratch_error("write next generation", error));
        }
        self.next_cursor_offset = Some(
            byte_offset
                .checked_add(input.len() as u64)
                .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?,
        );
        Ok(())
    }

    #[cfg(test)]
    fn inspect_generations(&mut self) -> Result<(bool, bool), ObjectWatershedPagedSessionError> {
        let current = self
            .current
            .as_mut()
            .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?;
        current
            .seek(SeekFrom::Start(0))
            .map_err(|error| scratch_error("seek current generation", error))?;
        let next = self
            .next
            .as_mut()
            .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?;
        next.seek(SeekFrom::Start(0))
            .map_err(|error| scratch_error("seek next generation", error))?;
        let mut current_bytes = [0_u8; 4096];
        let mut next_bytes = [0_u8; 4096];
        let mut remaining = usize::try_from(self.generation_bytes)
            .map_err(|_| ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        let mut differs = false;
        let mut contains_zero = false;
        while remaining > 0 {
            let length = remaining.min(current_bytes.len());
            current
                .read_exact(&mut current_bytes[..length])
                .map_err(|error| scratch_error("read current generation", error))?;
            next.read_exact(&mut next_bytes[..length])
                .map_err(|error| scratch_error("read next generation", error))?;
            differs |= current_bytes[..length] != next_bytes[..length];
            contains_zero |= next_bytes[..length]
                .as_chunks::<4>()
                .0
                .contains(&[0, 0, 0, 0]);
            remaining -= length;
        }
        self.current_cursor_offset = Some(self.generation_bytes);
        Ok((differs, contains_zero))
    }

    fn read_current_all(
        &mut self,
        pixel_count: usize,
    ) -> Result<Vec<u32>, ObjectWatershedPagedSessionError> {
        let current = self
            .current
            .as_mut()
            .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?;
        current
            .seek(SeekFrom::Start(0))
            .map_err(|error| scratch_error("seek current generation", error))?;
        let mut labels = Vec::new();
        labels
            .try_reserve_exact(pixel_count)
            .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
        let mut bytes = [0_u8; SCRATCH_IO_WORDS * 4];
        let mut remaining = pixel_count;
        while remaining > 0 {
            let words = remaining.min(SCRATCH_IO_WORDS);
            let byte_length = words * 4;
            current
                .read_exact(&mut bytes[..byte_length])
                .map_err(|error| scratch_error("read converged generation", error))?;
            labels.extend(
                bytes[..byte_length]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| u32::from_le_bytes(*word)),
            );
            remaining -= words;
        }
        self.current_cursor_offset = Some(self.generation_bytes);
        Ok(labels)
    }

    fn read_boundary_page(
        &mut self,
        width: usize,
        height: usize,
        origin: [u32; 2],
        extent: [u32; 2],
    ) -> Result<Vec<u32>, ObjectWatershedPagedSessionError> {
        let origin_x = origin[0] as usize;
        let origin_y = origin[1] as usize;
        let core_width = extent[0] as usize;
        let core_height = extent[1] as usize;
        let halo_origin_x = origin_x.saturating_sub(1);
        let halo_origin_y = origin_y.saturating_sub(1);
        let halo_end_x = origin_x
            .saturating_add(core_width)
            .saturating_add(1)
            .min(width);
        let halo_end_y = origin_y
            .saturating_add(core_height)
            .saturating_add(1)
            .min(height);
        let halo_width = halo_end_x - halo_origin_x;
        let halo_height = halo_end_y - halo_origin_y;
        let halo_len = halo_width
            .checked_mul(halo_height)
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        let core_len = core_width
            .checked_mul(core_height)
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        let mut halo = Vec::new();
        halo.try_reserve_exact(halo_len)
            .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
        halo.resize(halo_len, 0);
        for row in 0..halo_height {
            let pixel_offset = (halo_origin_y + row)
                .checked_mul(width)
                .and_then(|offset| offset.checked_add(halo_origin_x))
                .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
            let row_start = row * halo_width;
            self.read_current_words(pixel_offset, &mut halo[row_start..row_start + halo_width])?;
        }
        let mut output = Vec::new();
        output
            .try_reserve_exact(core_len)
            .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
        output.resize(core_len, 0);
        let core_offset_x = origin_x - halo_origin_x;
        let core_offset_y = origin_y - halo_origin_y;
        for local_y in 0..core_height {
            for local_x in 0..core_width {
                let halo_x = core_offset_x + local_x;
                let halo_y = core_offset_y + local_y;
                let index = halo_y * halo_width + halo_x;
                let value = halo[index];
                let lower_neighbor = value > 1
                    && value != u32::MAX
                    && ((halo_x > 0 && is_lower_watershed_neighbor(halo[index - 1], value))
                        || (halo_x + 1 < halo_width
                            && is_lower_watershed_neighbor(halo[index + 1], value))
                        || (halo_y > 0
                            && is_lower_watershed_neighbor(halo[index - halo_width], value))
                        || (halo_y + 1 < halo_height
                            && is_lower_watershed_neighbor(halo[index + halo_width], value)));
                output[local_y * core_width + local_x] =
                    if lower_neighbor { u32::MAX } else { value };
            }
        }
        Ok(output)
    }

    fn swap(&mut self) -> Result<(), ObjectWatershedPagedSessionError> {
        self.current
            .as_mut()
            .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?
            .flush()
            .map_err(|error| scratch_error("flush current generation", error))?;
        self.next
            .as_mut()
            .ok_or(ObjectWatershedPagedSessionError::ScratchClosed)?
            .flush()
            .map_err(|error| scratch_error("flush next generation", error))?;
        std::mem::swap(&mut self.current, &mut self.next);
        self.current_cursor_offset = None;
        self.next_cursor_offset = None;
        Ok(())
    }

    fn cleanup(&mut self) -> Result<(), ObjectWatershedPagedSessionError> {
        self.current = None;
        self.next = None;
        self.current_cursor_offset = None;
        self.next_cursor_offset = None;
        let Some(directory) = &self.directory else {
            return Ok(());
        };
        if !directory.exists() {
            return Ok(());
        }
        fs::remove_dir_all(directory)
            .map_err(|error| scratch_error("remove generation directory", error))
    }
}

impl Drop for ScratchGenerationStore {
    fn drop(&mut self) {
        self.current = None;
        self.next = None;
        if let Some(directory) = &self.directory {
            let _ = fs::remove_dir_all(directory);
        }
    }
}

fn create_scratch_directory(parent: &Path) -> Result<PathBuf, ObjectWatershedPagedSessionError> {
    for _ in 0..128 {
        let id = NEXT_SCRATCH_DIRECTORY_ID.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!("motionforge-watershed-{}-{id}", std::process::id()));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(scratch_error("create generation directory", error)),
        }
    }
    Err(ObjectWatershedPagedSessionError::ScratchDirectoryUnavailable)
}

fn scratch_error(operation: &'static str, source: io::Error) -> ObjectWatershedPagedSessionError {
    ObjectWatershedPagedSessionError::ScratchIo { operation, source }
}

pub(crate) fn known_page_gpu_payload_bytes(
    page_width: u32,
    page_height: u32,
) -> Result<u64, ProcessingSessionError> {
    let descriptor = TextureDesc::rgba8_2d(
        page_width + 2,
        page_height + 2,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor)?;
    graph.add_upload(
        input,
        zeroed_payload(page_input_bytes(page_width, page_height) as usize)?,
    )?;
    add_object_watershed_jacobi_page_to_graph(&mut graph, input, page_width, page_height)
        .map_err(ObjectWatershedPagedSessionError::from)?;
    graph
        .finish()?
        .known_execution_payload_estimate(&[])
        .map(|estimate| estimate.total_bytes)
        .map_err(ProcessingSessionError::PayloadEstimate)
}

#[cfg(feature = "internal-candidate-tests")]
pub(crate) fn known_frontier_page_gpu_payload_bytes(
    page_width: u32,
    page_height: u32,
) -> Result<u64, ObjectWatershedPagedSessionError> {
    if page_width == 0 || page_height == 0 {
        return Err(ObjectWatershedPagedSessionError::InvalidInput);
    }
    let input_width = page_width
        .checked_add(2)
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let input_height = page_height
        .checked_add(2)
        .and_then(|height| height.checked_mul(2))
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let input_bytes = u64::from(input_width)
        .checked_mul(u64::from(input_height))
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let texture = TextureDesc::rgba8_2d(
        input_width,
        input_height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(texture)?;
    graph.add_upload(
        input,
        zeroed_payload(
            usize::try_from(input_bytes)
                .map_err(|_| ObjectWatershedPagedSessionError::HostPayloadOverflow)?,
        )?,
    )?;
    add_object_watershed_frontier_page_to_graph(&mut graph, input, page_width, page_height)?;
    graph
        .finish()?
        .known_execution_payload_estimate(&[])
        .map(|estimate| estimate.total_bytes)
        .map_err(|error| {
            ObjectWatershedPagedSessionError::Session(ProcessingSessionError::PayloadEstimate(
                error,
            ))
        })
}

#[cfg(feature = "internal-candidate-tests")]
pub(crate) fn frontier_page_host_payload_bytes(
    width: u32,
    height: u32,
    page_width: u32,
    page_height: u32,
) -> Result<u64, ObjectWatershedPagedSessionError> {
    if width == 0 || height == 0 || page_width == 0 || page_height == 0 {
        return Err(ObjectWatershedPagedSessionError::InvalidInput);
    }
    u64::from(width)
        .checked_mul(u64::from(height))
        .filter(|pixels| *pixels <= u64::from(u32::MAX))
        .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
    let page_count = u64::from(width.div_ceil(page_width))
        .checked_mul(u64::from(height.div_ceil(page_height)))
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let bitset_words = page_count
        .checked_add(u64::BITS as u64 - 1)
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?
        / u64::BITS as u64;
    let bitset_bytes = bitset_words
        .checked_mul(std::mem::size_of::<u64>() as u64)
        .and_then(|bytes| bytes.checked_mul(2))
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let input_bytes = u64::from(page_width)
        .checked_add(2)
        .and_then(|width| {
            u64::from(page_height)
                .checked_add(2)
                .and_then(|height| height.checked_mul(2))
                .and_then(|height| width.checked_mul(height))
        })
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let output_bytes = u64::from(page_width)
        .checked_mul(u64::from(page_height))
        .and_then(|pixels| pixels.checked_mul(8))
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let initial_page_bytes = u64::from(width.min(page_width))
        .checked_mul(u64::from(height.min(page_height)))
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let row_bytes = u64::from(width)
        .checked_mul(4)
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    input_bytes
        .checked_mul(3)
        .and_then(|bytes| {
            output_bytes
                .checked_mul(3)
                .and_then(|outputs| bytes.checked_add(outputs))
        })
        .and_then(|bytes| bytes.checked_add(bitset_bytes))
        .and_then(|bytes| bytes.checked_add(initial_page_bytes))
        .and_then(|bytes| bytes.checked_add(row_bytes))
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)
}

/// GPU page session for exact synchronous Object Marker watershed propagation.
///
/// Each global Jacobi generation reads an immutable host `current` image, submits every page to
/// one reusable GPU page graph, and writes page cores into a separate host `next` image. It swaps
/// generations only after complete page coverage. GPU working resources are fixed to one page,
/// while host state remains O(width × height); this is not out-of-core execution or a total
/// process-memory bound. The caller supplies the initialized watershed labels and the two upstream
/// convergence status words.
pub struct ObjectWatershedPagedSession {
    width: usize,
    height: usize,
    page_width: u32,
    page_height: u32,
    generations: ScratchGenerationStore,
    graph_session: GraphSession,
    generation_limit: u32,
    completed_generations: u32,
    completed_page_count: u64,
    next_page_index: usize,
    pending_page: Option<(usize, usize, Vec<u32>)>,
    generation_summary: GenerationSummary,
    maximum_host_payload_bytes: u64,
    #[cfg(feature = "internal-candidate-tests")]
    known_host_payload_bound_bytes: u64,
    #[cfg(feature = "internal-candidate-tests")]
    fail_next_page_readback_for_test: bool,
    full_frame_final_host_bytes: u64,
    graph_input_pool_capacity_bytes: u64,
    has_foreground: bool,
    has_marker: bool,
    stream_converged_pages: bool,
    converged: bool,
    next_frame_index: u64,
}

#[cfg(feature = "internal-candidate-tests")]
pub(crate) struct ObjectWatershedFrontierPagedSession {
    width: usize,
    height: usize,
    page_width: u32,
    page_height: u32,
    generations: WatershedFrontierScratchStore,
    schedule: WatershedFrontierPageSchedule,
    next_schedule: WatershedFrontierPageSchedule,
    graph_session: GraphSession,
    generation_limit: u32,
    completed_generations: u32,
    completed_page_count: u64,
    next_page_scan_index: usize,
    pending_page: Option<(usize, usize, Vec<u32>)>,
    generation_summary: GenerationSummary,
    zero_count: u64,
    has_foreground: bool,
    has_marker: bool,
    maximum_host_payload_bytes: u64,
    known_host_payload_bound_bytes: u64,
    packed_page_input_bytes: u64,
    converged: bool,
    next_frame_index: u64,
    reverse_page_order: bool,
    fail_next_page_readback_for_test: bool,
}

/// Failure while creating or running paged Object Marker watershed processing.
#[derive(Debug)]
pub enum ObjectWatershedPagedSessionError {
    /// The extent, state length, or checked page/storage arithmetic is invalid.
    InvalidInput,
    /// The caller's host payload cap is below the checked state/page estimate.
    HostPayloadBudgetExceeded {
        /// Maximum known host payload permitted by the caller, in bytes.
        limit_bytes: u64,
        /// Checked host payload estimate required for the operation, in bytes.
        required_bytes: u64,
    },
    /// The caller's scratch quota is below the two checked generation files.
    ScratchBudgetExceeded {
        /// Maximum scratch payload permitted by the caller, in bytes.
        limit_bytes: u64,
        /// Checked scratch payload required for the generation files, in bytes.
        required_bytes: u64,
    },
    /// The scratch payload size overflowed.
    ScratchPayloadOverflow,
    /// The caller-selected scratch path is not an existing directory or cannot be used.
    ScratchDirectoryUnavailable,
    /// The scratch generation files have already been closed.
    ScratchClosed,
    /// A scratch operation failed.
    ScratchIo {
        /// Name of the scratch operation that failed.
        operation: &'static str,
        /// Underlying I/O error from the scratch operation.
        source: io::Error,
    },
    /// Scratch cleanup failed after another terminal error.
    ScratchCleanup {
        /// Original terminal error that preceded the cleanup failure.
        operation: Box<Self>,
        /// I/O error encountered while cleaning up scratch files.
        source: io::Error,
    },
    /// Host payload arithmetic overflowed.
    HostPayloadOverflow,
    /// The allocator could not reserve a required page/state buffer.
    HostAllocationFailed,
    /// GPU execution or readback failed.
    Session(ProcessingSessionError),
    /// The backend-neutral page graph could not be declared.
    Algorithm(fluxen_algorithms::ObjectThresholdError),
    /// A nonzero upstream CCL or marker status prevents watershed publication.
    UpstreamStatus {
        /// Nonzero upstream convergence status that prevented publication.
        status: u32,
    },
    /// Cancellation was observed between page submissions; no partial generation is returned.
    Cancelled,
    /// The generation limit was reached before an unchanged generation was observed.
    GenerationExhausted {
        /// Maximum number of generations allowed for the recurrence.
        limit: u32,
    },
    /// The page readback did not contain aligned `u32` labels.
    InvalidPageReadback,
    /// The converged recurrence has an unreached foreground pixel or no marker for foreground.
    RuntimeStatus {
        /// Status word reported for the converged recurrence.
        status: u32,
    },
}

impl fmt::Display for ObjectWatershedPagedSessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput => f.write_str("invalid paged watershed extent or state"),
            Self::HostPayloadBudgetExceeded {
                limit_bytes,
                required_bytes,
            } => write!(
                f,
                "paged watershed needs {required_bytes} known host bytes; limit is {limit_bytes}"
            ),
            Self::ScratchBudgetExceeded {
                limit_bytes,
                required_bytes,
            } => write!(
                f,
                "paged watershed needs {required_bytes} scratch bytes; limit is {limit_bytes}"
            ),
            Self::ScratchPayloadOverflow => f.write_str("paged watershed scratch size overflowed"),
            Self::ScratchDirectoryUnavailable => {
                f.write_str("paged watershed scratch directory is unavailable")
            }
            Self::ScratchClosed => f.write_str("paged watershed scratch files are closed"),
            Self::ScratchIo { operation, source } => {
                write!(f, "paged watershed scratch {operation}: {source}")
            }
            Self::ScratchCleanup { operation, source } => {
                write!(f, "{operation}; scratch cleanup also failed: {source}")
            }
            Self::HostPayloadOverflow => f.write_str("paged watershed host payload overflowed"),
            Self::HostAllocationFailed => f.write_str("paged watershed host allocation failed"),
            Self::Session(error) => write!(f, "paged watershed GPU session: {error}"),
            Self::Algorithm(error) => write!(f, "paged watershed graph: {error}"),
            Self::UpstreamStatus { status } => {
                write!(f, "paged watershed upstream status is {status}")
            }
            Self::Cancelled => f.write_str("paged watershed was cancelled"),
            Self::GenerationExhausted { limit } => {
                write!(
                    f,
                    "paged watershed did not converge within {limit} generations"
                )
            }
            Self::InvalidPageReadback => f.write_str("paged watershed returned an invalid page"),
            Self::RuntimeStatus { status } => {
                write!(f, "paged watershed completed with status {status}")
            }
        }
    }
}

impl Error for ObjectWatershedPagedSessionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Session(error) => Some(error),
            Self::Algorithm(error) => Some(error),
            Self::ScratchIo { source, .. } => Some(source),
            Self::ScratchCleanup { operation, .. } => Some(operation.as_ref()),
            _ => None,
        }
    }
}

impl From<ProcessingSessionError> for ObjectWatershedPagedSessionError {
    fn from(error: ProcessingSessionError) -> Self {
        Self::Session(error)
    }
}

impl From<fluxen_algorithms::ObjectThresholdError> for ObjectWatershedPagedSessionError {
    fn from(error: fluxen_algorithms::ObjectThresholdError) -> Self {
        Self::Algorithm(error)
    }
}

impl From<GraphError> for ObjectWatershedPagedSessionError {
    fn from(error: GraphError) -> Self {
        Self::Session(ProcessingSessionError::Graph(error))
    }
}

#[cfg(feature = "internal-candidate-tests")]
impl ObjectWatershedFrontierPagedSession {
    pub(crate) fn new_from_initial_pages_with_backend<F>(
        width: u32,
        height: u32,
        options: PagedWatershedOptions<'_>,
        page_shape: (u32, u32),
        backend: WgpuBackend,
        mut read_page: F,
    ) -> Result<Self, ObjectWatershedPagedSessionError>
    where
        F: FnMut([u32; 2], [u32; 2]) -> Result<Vec<u32>, ObjectWatershedPagedSessionError>,
    {
        let PagedWatershedOptions {
            generation_limit,
            maximum_host_payload_bytes,
            scratch_directory,
            maximum_scratch_payload_bytes,
            scratch_io_counts,
        } = options;
        let pixel_count = u64::from(width)
            .checked_mul(u64::from(height))
            .filter(|count| *count > 0 && *count <= u64::from(u32::MAX))
            .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
        if page_shape.0 < MIN_PAGE_EXTENT
            || page_shape.1 < MIN_PAGE_EXTENT
            || page_shape.0 > MAX_PAGE_EXTENT
            || page_shape.1 > MAX_PAGE_EXTENT
            || generation_limit == 0
            || u64::from(generation_limit) > pixel_count
        {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        let host_bound =
            frontier_page_host_payload_bytes(width, height, page_shape.0, page_shape.1)?;
        if host_bound > maximum_host_payload_bytes {
            return Err(
                ObjectWatershedPagedSessionError::HostPayloadBudgetExceeded {
                    limit_bytes: maximum_host_payload_bytes,
                    required_bytes: host_bound,
                },
            );
        }
        let scratch_required_bytes = pixel_count
            .checked_mul(12)
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        if scratch_required_bytes > maximum_scratch_payload_bytes {
            return Err(ObjectWatershedPagedSessionError::ScratchBudgetExceeded {
                limit_bytes: maximum_scratch_payload_bytes,
                required_bytes: scratch_required_bytes,
            });
        }
        if !scratch_directory.is_dir() {
            return Err(ObjectWatershedPagedSessionError::ScratchDirectoryUnavailable);
        }

        let input_width = page_shape
            .0
            .checked_add(2)
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        let state_page_height = page_shape
            .1
            .checked_add(2)
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        let input_height = state_page_height
            .checked_mul(2)
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        let input_bytes = u64::from(input_width)
            .checked_mul(u64::from(input_height))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        let output_bytes = u64::from(page_shape.0)
            .checked_mul(u64::from(page_shape.1))
            .and_then(|pixels| pixels.checked_mul(8))
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        let texture = TextureDesc::rgba8_2d(
            input_width,
            input_height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(texture)?;
        let initial_upload = zeroed_payload(
            usize::try_from(input_bytes)
                .map_err(|_| ObjectWatershedPagedSessionError::HostPayloadOverflow)?,
        )?;
        graph.add_upload(input, initial_upload)?;
        let output = add_object_watershed_frontier_page_to_graph(
            &mut graph,
            input,
            page_shape.0,
            page_shape.1,
        )?;
        let mut graph_session = GraphSession::new_buffer_output_with_backend(
            graph,
            input,
            output,
            BufferRange::new(0, output_bytes),
            1,
            backend,
        )?;
        graph_session.set_idle_pool_budget_bytes(Some(0))?;

        let mut generations = WatershedFrontierScratchStore::create_with_counts(
            scratch_directory,
            width,
            height,
            maximum_scratch_payload_bytes,
            scratch_io_counts.clone(),
        )?;
        let mut schedule =
            WatershedFrontierPageSchedule::empty(width, height, page_shape.0, page_shape.1)?;
        let columns = width.div_ceil(page_shape.0);
        let rows = height.div_ceil(page_shape.1);
        let mut zero_count = 0_u64;
        let mut has_foreground = false;
        let mut has_marker = false;
        let initialize = (|| {
            for page_y in 0..rows {
                for page_x in 0..columns {
                    let origin = [page_x * page_shape.0, page_y * page_shape.1];
                    let extent = [
                        width.saturating_sub(origin[0]).min(page_shape.0),
                        height.saturating_sub(origin[1]).min(page_shape.1),
                    ];
                    let labels = read_page(origin, extent)?;
                    let expected = usize::try_from(u64::from(extent[0]) * u64::from(extent[1]))
                        .map_err(|_| ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
                    if labels.len() != expected {
                        return Err(ObjectWatershedPagedSessionError::InvalidInput);
                    }
                    for local_y in 0..extent[1] as usize {
                        let row_start = local_y * extent[0] as usize;
                        let state_row = &labels[row_start..row_start + extent[0] as usize];
                        let mut frontier_row = Vec::new();
                        frontier_row
                            .try_reserve_exact(extent[0] as usize)
                            .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
                        for label in state_row.iter().copied() {
                            has_foreground |= label != 1;
                            has_marker |= label > 1 && label != u32::MAX;
                            zero_count = zero_count
                                .checked_add(u64::from(label == 0))
                                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
                            frontier_row.push(if label > 1 && label != u32::MAX {
                                label
                            } else {
                                0
                            });
                        }
                        let global_y = origin[1] + local_y as u32;
                        let offset = usize::try_from(
                            u64::from(global_y) * u64::from(width) + u64::from(origin[0]),
                        )
                        .map_err(|_| ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
                        generations.write_state(offset, state_row)?;
                        generations.write_current_frontier(offset, &frontier_row)?;
                        schedule.include_frontier_row(origin[0], global_y, &frontier_row)?;
                    }
                }
            }
            Ok::<_, ObjectWatershedPagedSessionError>(())
        })();
        if let Err(operation) = initialize {
            return Err(cleanup_frontier_store_after(&mut generations, operation));
        }
        let next_schedule =
            WatershedFrontierPageSchedule::empty(width, height, page_shape.0, page_shape.1)?;
        Ok(Self {
            width: usize::try_from(width)
                .map_err(|_| ObjectWatershedPagedSessionError::InvalidInput)?,
            height: usize::try_from(height)
                .map_err(|_| ObjectWatershedPagedSessionError::InvalidInput)?,
            page_width: page_shape.0,
            page_height: page_shape.1,
            generations,
            schedule,
            next_schedule,
            graph_session,
            generation_limit,
            completed_generations: 0,
            completed_page_count: 0,
            next_page_scan_index: 0,
            pending_page: None,
            generation_summary: GenerationSummary::default(),
            zero_count,
            has_foreground,
            has_marker,
            maximum_host_payload_bytes,
            known_host_payload_bound_bytes: host_bound,
            packed_page_input_bytes: input_bytes,
            converged: false,
            next_frame_index: 0,
            reverse_page_order: false,
            fail_next_page_readback_for_test: false,
        })
    }

    pub(crate) fn poll(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<Vec<u32>>, ObjectWatershedPagedSessionError> {
        match self.poll_inner(cancellation) {
            Ok(result) => Ok(result),
            Err(error) => self.terminal_error(error),
        }
    }

    fn poll_inner(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<Vec<u32>>, ObjectWatershedPagedSessionError> {
        if self.converged {
            return Ok(None);
        }
        if self.pending_page.is_some() {
            if cancellation.is_cancelled() {
                if self.graph_session.poll_buffer_completed()?.is_none() {
                    return Ok(None);
                }
                self.pending_page = None;
                return self.terminal_error(ObjectWatershedPagedSessionError::Cancelled);
            }
            #[cfg(feature = "internal-candidate-tests")]
            if self.fail_next_page_readback_for_test {
                self.graph_session
                    .inject_next_output_readback_failure_for_test();
                self.fail_next_page_readback_for_test = false;
            }
            let Some((_, readback)) = self.graph_session.poll_buffer_completed()? else {
                return Ok(None);
            };
            let (page_x, page_y, previous_labels) = self
                .pending_page
                .take()
                .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
            self.merge_page_readback(page_x, page_y, &previous_labels, &readback)?;
            self.completed_page_count = self
                .completed_page_count
                .checked_add(1)
                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
            return Ok(None);
        }
        if cancellation.is_cancelled() {
            return self.terminal_error(ObjectWatershedPagedSessionError::Cancelled);
        }

        let page_index = if self.reverse_page_order {
            self.schedule
                .previous_active_page_index(self.next_page_scan_index)
        } else {
            self.schedule
                .next_active_page_index(self.next_page_scan_index)
        };
        if let Some(page_index) = page_index {
            self.next_page_scan_index = if self.reverse_page_order {
                page_index
            } else {
                page_index + 1
            };
            let columns = self.width.div_ceil(self.page_width as usize);
            let page_x = page_index % columns * self.page_width as usize;
            let page_y = page_index / columns * self.page_height as usize;
            let packed = pack_frontier_state_page(
                &mut self.generations,
                self.width,
                self.height,
                self.page_width as usize,
                self.page_height as usize,
                page_x,
                page_y,
            )?;
            let actual_bound = self
                .known_host_payload_bound_bytes
                .checked_sub(self.packed_page_input_bytes)
                .and_then(|bytes| {
                    u64::try_from(packed.bytes.capacity())
                        .ok()
                        .and_then(|capacity| bytes.checked_add(capacity))
                })
                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
            if actual_bound > self.maximum_host_payload_bytes {
                return Err(
                    ObjectWatershedPagedSessionError::HostPayloadBudgetExceeded {
                        limit_bytes: self.maximum_host_payload_bytes,
                        required_bytes: actual_bound,
                    },
                );
            }
            let descriptor = FrameDesc {
                image: TextureDesc::rgba8_2d(
                    self.page_width + 2,
                    (self.page_height + 2) * 2,
                    TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ),
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(self.next_frame_index as f64),
                index: self.next_frame_index,
            };
            self.next_frame_index = self
                .next_frame_index
                .checked_add(1)
                .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
            self.graph_session.submit_buffer(descriptor, packed.bytes)?;
            self.pending_page = Some((page_x, page_y, packed.previous_labels));
            return Ok(None);
        }

        if !self.generation_summary.changed {
            let status = if self.has_foreground && !self.has_marker {
                4
            } else if self.zero_count > 0 {
                3
            } else {
                0
            };
            if status != 0 {
                return self
                    .terminal_error(ObjectWatershedPagedSessionError::RuntimeStatus { status });
            }
            self.converged = true;
            return Ok(None);
        }
        if self.completed_generations + 1 >= self.generation_limit {
            return self.terminal_error(ObjectWatershedPagedSessionError::GenerationExhausted {
                limit: self.generation_limit,
            });
        }
        self.generations.swap_frontiers()?;
        self.completed_generations += 1;
        std::mem::swap(&mut self.schedule, &mut self.next_schedule);
        self.next_schedule.clear();
        self.next_page_scan_index = if self.reverse_page_order {
            self.schedule.page_count()
        } else {
            0
        };
        self.generation_summary = GenerationSummary::default();
        Ok(None)
    }

    fn merge_page_readback(
        &mut self,
        page_x: usize,
        page_y: usize,
        previous_labels: &[u32],
        readback: &BufferReadback,
    ) -> Result<(), ObjectWatershedPagedSessionError> {
        let output = readback.as_bytes();
        let page_width = self.page_width as usize;
        let page_height = self.page_height as usize;
        let expected_bytes = page_width
            .checked_mul(page_height)
            .and_then(|pixels| pixels.checked_mul(8))
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        if output.len() != expected_bytes {
            return Err(ObjectWatershedPagedSessionError::InvalidPageReadback);
        }
        let valid_width = self.width.saturating_sub(page_x).min(page_width);
        let valid_height = self.height.saturating_sub(page_y).min(page_height);
        let expected_previous = valid_width
            .checked_mul(valid_height)
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        if previous_labels.len() != expected_previous {
            return Err(ObjectWatershedPagedSessionError::InvalidPageReadback);
        }
        let mut next_state = Vec::new();
        let mut next_frontier = Vec::new();
        next_state
            .try_reserve_exact(valid_width)
            .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
        next_frontier
            .try_reserve_exact(valid_width)
            .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
        let mut previous_index = 0;
        for local_y in 0..valid_height {
            next_state.clear();
            next_frontier.clear();
            for local_x in 0..valid_width {
                let output_index = (local_y * page_width + local_x) * 8;
                let state = u32::from_le_bytes(
                    output[output_index..output_index + 4]
                        .try_into()
                        .expect("frontier state output is word aligned"),
                );
                let frontier = u32::from_le_bytes(
                    output[output_index + 4..output_index + 8]
                        .try_into()
                        .expect("frontier output is word aligned"),
                );
                let previous = previous_labels[previous_index];
                previous_index += 1;
                self.generation_summary.changed |= previous != state;
                if previous == 0 && state != 0 {
                    self.zero_count = self
                        .zero_count
                        .checked_sub(1)
                        .ok_or(ObjectWatershedPagedSessionError::InvalidPageReadback)?;
                } else if previous != 0 && state == 0 {
                    self.zero_count = self
                        .zero_count
                        .checked_add(1)
                        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
                }
                next_state.push(state);
                next_frontier.push(frontier);
            }
            let global_y = page_y + local_y;
            let offset = global_y
                .checked_mul(self.width)
                .and_then(|offset| offset.checked_add(page_x))
                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
            self.generations.write_state(offset, &next_state)?;
            self.generations
                .write_next_frontier(offset, &next_frontier)?;
            self.next_schedule.include_frontier_row(
                u32::try_from(page_x)
                    .map_err(|_| ObjectWatershedPagedSessionError::HostPayloadOverflow)?,
                u32::try_from(global_y)
                    .map_err(|_| ObjectWatershedPagedSessionError::HostPayloadOverflow)?,
                &next_frontier,
            )?;
        }
        Ok(())
    }

    fn terminal_error<T>(
        &mut self,
        operation: ObjectWatershedPagedSessionError,
    ) -> Result<T, ObjectWatershedPagedSessionError> {
        self.pending_page = None;
        match self.generations.try_cleanup() {
            Ok(()) => Err(operation),
            Err(ObjectWatershedPagedSessionError::ScratchIo { source, .. }) => {
                Err(ObjectWatershedPagedSessionError::ScratchCleanup {
                    operation: Box::new(operation),
                    source,
                })
            }
            Err(_) => Err(operation),
        }
    }

    pub(crate) const fn is_converged(&self) -> bool {
        self.converged
    }

    pub(crate) fn page_progress_counts(
        &self,
    ) -> Result<(u64, u64), ObjectWatershedPagedSessionError> {
        let columns = u64::try_from(self.width.div_ceil(self.page_width as usize))
            .map_err(|_| ObjectWatershedPagedSessionError::InvalidInput)?;
        let rows = u64::try_from(self.height.div_ceil(self.page_height as usize))
            .map_err(|_| ObjectWatershedPagedSessionError::InvalidInput)?;
        let total = columns
            .checked_mul(rows)
            .and_then(|pages| pages.checked_mul(u64::from(self.generation_limit)))
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        Ok((self.completed_page_count, total))
    }

    pub(crate) fn read_converged_boundary_page(
        &mut self,
        origin: [u32; 2],
        extent: [u32; 2],
    ) -> Result<Vec<u32>, ObjectWatershedPagedSessionError> {
        if !self.converged
            || extent[0] == 0
            || extent[1] == 0
            || extent[0] > self.page_width
            || extent[1] > self.page_height
            || origin[0]
                .checked_add(extent[0])
                .is_none_or(|end| end as usize > self.width)
            || origin[1]
                .checked_add(extent[1])
                .is_none_or(|end| end as usize > self.height)
        {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        self.generations
            .read_boundary_page(self.width, self.height, origin, extent)
    }

    pub(crate) fn retire_converged_generations(
        &mut self,
    ) -> Result<(), ObjectWatershedPagedSessionError> {
        if !self.converged {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        self.generations.try_cleanup()
    }

    pub(crate) fn inject_next_page_readback_failure_for_test(&mut self) {
        self.fail_next_page_readback_for_test = true;
    }

    #[cfg(test)]
    pub(crate) fn set_reverse_page_order_for_test(&mut self, reverse: bool) {
        self.reverse_page_order = reverse;
        self.next_page_scan_index = if reverse {
            self.schedule.page_count()
        } else {
            0
        };
    }
}

#[cfg(feature = "internal-candidate-tests")]
impl Drop for ObjectWatershedFrontierPagedSession {
    fn drop(&mut self) {
        let _ = self.generations.try_cleanup();
    }
}

#[cfg(feature = "internal-candidate-tests")]
fn cleanup_frontier_store_after(
    store: &mut WatershedFrontierScratchStore,
    operation: ObjectWatershedPagedSessionError,
) -> ObjectWatershedPagedSessionError {
    match store.try_cleanup() {
        Ok(()) => operation,
        Err(ObjectWatershedPagedSessionError::ScratchIo { source, .. }) => {
            ObjectWatershedPagedSessionError::ScratchCleanup {
                operation: Box::new(operation),
                source,
            }
        }
        Err(_) => operation,
    }
}

#[cfg(feature = "internal-candidate-tests")]
struct PackedFrontierPage {
    bytes: Vec<u8>,
    previous_labels: Vec<u32>,
}

#[cfg(feature = "internal-candidate-tests")]
fn pack_frontier_state_page(
    generations: &mut WatershedFrontierScratchStore,
    width: usize,
    height: usize,
    page_width: usize,
    page_height: usize,
    page_x: usize,
    page_y: usize,
) -> Result<PackedFrontierPage, ObjectWatershedPagedSessionError> {
    let input_width = page_width
        .checked_add(2)
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let state_page_height = page_height
        .checked_add(2)
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let input_pixels = input_width
        .checked_mul(state_page_height)
        .and_then(|pixels| pixels.checked_mul(2))
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let byte_length = input_pixels
        .checked_mul(4)
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let mut bytes = zeroed_payload(byte_length)?;
    let valid_width = width.saturating_sub(page_x).min(page_width);
    let valid_height = height.saturating_sub(page_y).min(page_height);
    let prior_count = valid_width
        .checked_mul(valid_height)
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let mut previous_labels = Vec::new();
    previous_labels
        .try_reserve_exact(prior_count)
        .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
    let halo_origin_x = page_x.saturating_sub(1);
    let page_input_origin_x = page_x as isize - 1;
    let local_origin_x = usize::try_from(halo_origin_x as isize - page_input_origin_x)
        .map_err(|_| ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let copy_width = width
        .saturating_sub(halo_origin_x)
        .min(input_width.saturating_sub(local_origin_x));
    let state_plane_words = input_width
        .checked_mul(state_page_height)
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let mut state_row = vec![1_u32; input_width];
    let mut frontier_row = vec![0_u32; input_width];
    for input_y in 0..state_page_height {
        let global_y = page_y as isize + input_y as isize - 1;
        state_row.fill(1);
        frontier_row.fill(0);
        if (0..height as isize).contains(&global_y) && copy_width > 0 {
            let offset = usize::try_from(global_y)
                .ok()
                .and_then(|row| row.checked_mul(width))
                .and_then(|offset| offset.checked_add(halo_origin_x))
                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
            let state = generations.read_state(offset, copy_width)?;
            let frontier = generations.read_current_frontier(offset, copy_width)?;
            state_row[local_origin_x..local_origin_x + copy_width].copy_from_slice(&state);
            frontier_row[local_origin_x..local_origin_x + copy_width].copy_from_slice(&frontier);
            if input_y > 0 && input_y <= valid_height {
                previous_labels.extend_from_slice(&state_row[1..1 + valid_width]);
            }
        }
        let state_offset = input_y * input_width;
        let frontier_offset = (state_plane_words + input_y * input_width) * 4;
        for (column, label) in state_row.iter().copied().enumerate() {
            let byte_offset = (state_offset + column) * 4;
            bytes[byte_offset..byte_offset + 4].copy_from_slice(&label.to_le_bytes());
        }
        for (column, label) in frontier_row.iter().copied().enumerate() {
            let byte_offset = frontier_offset + column * 4;
            bytes[byte_offset..byte_offset + 4].copy_from_slice(&label.to_le_bytes());
        }
    }
    if previous_labels.len() != prior_count {
        return Err(ObjectWatershedPagedSessionError::InvalidPageReadback);
    }
    Ok(PackedFrontierPage {
        bytes,
        previous_labels,
    })
}

impl ObjectWatershedPagedSession {
    /// Creates a watershed pager from page-backed initial labels without assembling a full image
    /// vector. The caller remains responsible for gating this constructor on successful upstream
    /// component and marker stages.
    #[expect(
        dead_code,
        reason = "the private Object Marker worker will own this page-source constructor"
    )]
    pub(crate) fn new_from_initial_pages_with_scratch<F>(
        width: u32,
        height: u32,
        options: PagedWatershedOptions<'_>,
        mut read_page: F,
    ) -> Result<Self, ObjectWatershedPagedSessionError>
    where
        F: FnMut([u32; 2], [u32; 2]) -> Result<Vec<u32>, ObjectWatershedPagedSessionError>,
    {
        let (page_width, page_height) = page_shape_for(width, height);
        let initial_page_bytes = u64::from(width.min(page_width))
            .checked_mul(u64::from(height.min(page_height)))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        Self::new_with_initializer(
            PagedWatershedInitialization {
                width,
                height,
                component_status: 0,
                marker_status: 0,
                initial_bytes: initial_page_bytes,
                stream_converged_pages: true,
                page_shape: None,
            },
            options,
            move |generations, page_width, page_height| {
                generations.initialize_current_from_pages(
                    width,
                    height,
                    page_width,
                    page_height,
                    &mut read_page,
                )
            },
        )
    }

    pub(crate) fn new_from_initial_pages_with_backend<F>(
        width: u32,
        height: u32,
        options: PagedWatershedOptions<'_>,
        page_shape: (u32, u32),
        backend: WgpuBackend,
        mut read_page: F,
    ) -> Result<Self, ObjectWatershedPagedSessionError>
    where
        F: FnMut([u32; 2], [u32; 2]) -> Result<Vec<u32>, ObjectWatershedPagedSessionError>,
    {
        if page_shape.0 == 0
            || page_shape.1 == 0
            || page_shape.0 > MAX_PAGE_EXTENT
            || page_shape.1 > MAX_PAGE_EXTENT
        {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        let initial_page_bytes = u64::from(width.min(page_shape.0))
            .checked_mul(u64::from(height.min(page_shape.1)))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        Self::new_with_initializer_and_backend(
            PagedWatershedInitialization {
                width,
                height,
                component_status: 0,
                marker_status: 0,
                initial_bytes: initial_page_bytes,
                stream_converged_pages: true,
                page_shape: Some(page_shape),
            },
            options,
            Some(backend),
            move |generations, page_width, page_height| {
                generations.initialize_current_from_pages(
                    width,
                    height,
                    page_width,
                    page_height,
                    &mut read_page,
                )
            },
        )
    }

    /// Creates a page session from actual RGBA8 foreground and CCL readbacks emitted by Object
    /// Marker. Both CCL slices must include their trailing runtime-status word.
    #[cfg(feature = "internal-candidate-tests")]
    pub fn new_from_upstream_readbacks(
        width: u32,
        height: u32,
        foreground_rgba8: &[u8],
        component_labels_and_status: &[u32],
        marker_labels_and_status: &[u32],
        generation_limit: u32,
        maximum_host_payload_bytes: u64,
    ) -> Result<Self, ObjectWatershedPagedSessionError> {
        let scratch_payload_bytes = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|pixels| pixels.checked_mul(8))
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        Self::new_from_upstream_readbacks_with_scratch(
            width,
            height,
            foreground_rgba8,
            component_labels_and_status,
            marker_labels_and_status,
            PagedWatershedOptions {
                generation_limit,
                maximum_host_payload_bytes,
                scratch_directory: &std::env::temp_dir(),
                maximum_scratch_payload_bytes: scratch_payload_bytes,
                scratch_io_counts: None,
            },
        )
    }

    pub(crate) fn new_from_upstream_readbacks_with_scratch(
        width: u32,
        height: u32,
        foreground_rgba8: &[u8],
        component_labels_and_status: &[u32],
        marker_labels_and_status: &[u32],
        options: PagedWatershedOptions<'_>,
    ) -> Result<Self, ObjectWatershedPagedSessionError> {
        let initial_labels = initial_watershed_labels_from_upstream_readbacks(
            width,
            height,
            foreground_rgba8,
            component_labels_and_status,
            marker_labels_and_status,
        )?;
        let pixel_count = usize::try_from(u64::from(width) * u64::from(height))
            .map_err(|_| ObjectWatershedPagedSessionError::InvalidInput)?;
        Self::new_with_scratch(
            width,
            height,
            initial_labels,
            component_labels_and_status[pixel_count],
            marker_labels_and_status[pixel_count],
            options,
        )
    }

    /// Creates a page session from the initial labels produced by watershed initialization.
    ///
    /// Labels use the existing encoding: background `1`, unreached foreground `0`, and marker
    /// basins greater than `1`. `generation_limit` must be between one and the pixel count.
    #[cfg(feature = "internal-candidate-tests")]
    pub fn new(
        width: u32,
        height: u32,
        initial_labels: Vec<u32>,
        component_status: u32,
        marker_status: u32,
        generation_limit: u32,
        maximum_host_payload_bytes: u64,
    ) -> Result<Self, ObjectWatershedPagedSessionError> {
        let scratch_payload_bytes = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|pixels| pixels.checked_mul(8))
            .ok_or(ObjectWatershedPagedSessionError::ScratchPayloadOverflow)?;
        Self::new_with_scratch(
            width,
            height,
            initial_labels,
            component_status,
            marker_status,
            PagedWatershedOptions {
                generation_limit,
                maximum_host_payload_bytes,
                scratch_directory: &std::env::temp_dir(),
                maximum_scratch_payload_bytes: scratch_payload_bytes,
                scratch_io_counts: None,
            },
        )
    }

    fn new_with_scratch(
        width: u32,
        height: u32,
        initial_labels: Vec<u32>,
        component_status: u32,
        marker_status: u32,
        options: PagedWatershedOptions<'_>,
    ) -> Result<Self, ObjectWatershedPagedSessionError> {
        let pixel_count = u64::from(width)
            .checked_mul(u64::from(height))
            .filter(|count| *count > 0 && *count <= u64::from(u32::MAX))
            .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
        if initial_labels.len() != pixel_count as usize {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        let initial_bytes = u64::try_from(initial_labels.capacity())
            .ok()
            .and_then(|capacity| capacity.checked_mul(4))
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        Self::new_with_initializer(
            PagedWatershedInitialization {
                width,
                height,
                component_status,
                marker_status,
                initial_bytes,
                stream_converged_pages: false,
                page_shape: None,
            },
            options,
            move |generations, _, _| {
                generations.initialize_current(&initial_labels)?;
                Ok((
                    initial_labels.iter().any(|label| *label != 1),
                    initial_labels
                        .iter()
                        .any(|label| *label > 1 && *label != u32::MAX),
                ))
            },
        )
    }

    fn new_with_initializer<F>(
        initialization: PagedWatershedInitialization,
        options: PagedWatershedOptions<'_>,
        initialize: F,
    ) -> Result<Self, ObjectWatershedPagedSessionError>
    where
        F: FnMut(
            &mut ScratchGenerationStore,
            u32,
            u32,
        ) -> Result<(bool, bool), ObjectWatershedPagedSessionError>,
    {
        Self::new_with_initializer_and_backend(initialization, options, None, initialize)
    }

    fn new_with_initializer_and_backend<F>(
        initialization: PagedWatershedInitialization,
        options: PagedWatershedOptions<'_>,
        backend: Option<WgpuBackend>,
        mut initialize: F,
    ) -> Result<Self, ObjectWatershedPagedSessionError>
    where
        F: FnMut(
            &mut ScratchGenerationStore,
            u32,
            u32,
        ) -> Result<(bool, bool), ObjectWatershedPagedSessionError>,
    {
        let PagedWatershedInitialization {
            width,
            height,
            component_status,
            marker_status,
            initial_bytes,
            stream_converged_pages,
            page_shape: requested_page_shape,
        } = initialization;
        let PagedWatershedOptions {
            generation_limit,
            maximum_host_payload_bytes,
            scratch_directory,
            maximum_scratch_payload_bytes,
            scratch_io_counts,
        } = options;
        let pixel_count = u64::from(width)
            .checked_mul(u64::from(height))
            .filter(|count| *count > 0 && *count <= u64::from(u32::MAX))
            .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
        if generation_limit == 0 || u64::from(generation_limit) > pixel_count {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        let upstream_status = if component_status != 0 || marker_status != 0 {
            2
        } else {
            0
        };
        if upstream_status != 0 {
            return Err(ObjectWatershedPagedSessionError::UpstreamStatus {
                status: upstream_status,
            });
        }

        let (page_width, page_height) =
            requested_page_shape.unwrap_or_else(|| page_shape_for(width, height));
        let page_input_bytes = page_input_bytes(page_width, page_height);
        let page_output_bytes = page_output_bytes(page_width, page_height);
        let state_bytes = pixel_count
            .checked_mul(4)
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        let final_labels_and_boundary_bytes = state_bytes
            .checked_mul(2)
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        let final_working_bytes = if stream_converged_pages {
            let halo_width = u64::from(page_width)
                .checked_add(2)
                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
            let halo_height = u64::from(page_height)
                .checked_add(2)
                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
            let halo_bytes = halo_width
                .checked_mul(halo_height)
                .and_then(|pixels| pixels.checked_mul(4))
                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
            halo_bytes
                .checked_add(page_output_bytes)
                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?
        } else {
            final_labels_and_boundary_bytes
        };
        let full_frame_final_host_bytes = initial_bytes.max(final_working_bytes);
        let has_single_page = page_width >= width && page_height >= height;
        let resident_generation_host_bytes = if has_single_page {
            state_bytes
                .checked_mul(2)
                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?
        } else {
            0
        };
        let full_frame_working_bytes = full_frame_final_host_bytes
            .checked_add(resident_generation_host_bytes)
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        let known_host_payload_bound_bytes = full_frame_working_bytes
            .checked_add(
                page_input_bytes
                    .checked_mul(2)
                    .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?,
            )
            .and_then(|bytes| bytes.checked_add(page_output_bytes.checked_mul(2)?))
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        if known_host_payload_bound_bytes > maximum_host_payload_bytes {
            return Err(
                ObjectWatershedPagedSessionError::HostPayloadBudgetExceeded {
                    limit_bytes: maximum_host_payload_bytes,
                    required_bytes: known_host_payload_bound_bytes,
                },
            );
        }

        let page_input = TextureDesc::rgba8_2d(
            page_width + 2,
            page_height + 2,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let mut graph = RenderGraph::new();
        let input: TextureId = graph.import_texture(page_input)?;
        let initial_upload = zeroed_payload(page_input_bytes as usize)?;
        let graph_input_pool_capacity_bytes = u64::try_from(initial_upload.capacity())
            .map_err(|_| ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        let page_capacity_bytes = page_input_bytes;
        let known_host_payload_bound_bytes = full_frame_working_bytes
            .checked_add(graph_input_pool_capacity_bytes)
            .and_then(|bytes| bytes.checked_add(page_capacity_bytes))
            .and_then(|bytes| bytes.checked_add(page_output_bytes))
            .and_then(|bytes| bytes.checked_add(page_output_bytes))
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        if known_host_payload_bound_bytes > maximum_host_payload_bytes {
            return Err(
                ObjectWatershedPagedSessionError::HostPayloadBudgetExceeded {
                    limit_bytes: maximum_host_payload_bytes,
                    required_bytes: known_host_payload_bound_bytes,
                },
            );
        }
        let mut generations = if has_single_page {
            ScratchGenerationStore::create_in_memory(
                pixel_count as usize,
                maximum_host_payload_bytes,
            )?
        } else {
            ScratchGenerationStore::create_with_counts(
                scratch_directory,
                pixel_count as usize,
                maximum_scratch_payload_bytes,
                scratch_io_counts.clone(),
            )?
        };
        let (has_foreground, has_marker) = initialize(&mut generations, page_width, page_height)?;
        graph.add_upload(input, initial_upload)?;
        let output =
            add_object_watershed_jacobi_page_to_graph(&mut graph, input, page_width, page_height)?;
        let mut graph_session = if let Some(backend) = backend {
            GraphSession::new_buffer_output_with_backend(
                graph,
                input,
                output,
                BufferRange::new(0, page_output_bytes),
                1,
                backend,
            )?
        } else {
            GraphSession::new_buffer_output(
                graph,
                input,
                output,
                BufferRange::new(0, page_output_bytes),
                1,
            )?
        };
        graph_session.set_idle_pool_budget_bytes(Some(0))?;

        let width = width as usize;
        let height = height as usize;
        Ok(Self {
            width,
            height,
            page_width,
            page_height,
            generations,
            graph_session,
            generation_limit,
            completed_generations: 0,
            completed_page_count: 0,
            next_page_index: 0,
            pending_page: None,
            generation_summary: GenerationSummary::default(),
            maximum_host_payload_bytes,
            #[cfg(feature = "internal-candidate-tests")]
            known_host_payload_bound_bytes,
            #[cfg(feature = "internal-candidate-tests")]
            fail_next_page_readback_for_test: false,
            full_frame_final_host_bytes,
            graph_input_pool_capacity_bytes,
            has_foreground,
            has_marker,
            stream_converged_pages,
            converged: false,
            next_frame_index: 0,
        })
    }

    /// Returns the checked known host payload bound admitted by this session.
    ///
    /// The estimate includes the final labels and boundary output, the graph's current upload,
    /// one retained GraphSession upload page, one bounded page being packed for submission, and
    /// one page readback. Iterative generation bytes are backed by the separately budgeted
    /// scratch files. Upstream and final GraphSession handoff state remain O(P). The estimate
    /// excludes allocator metadata, backend staging, OS cache, physical disk reservation, GPU
    /// resources, and opaque driver residency.
    #[cfg(feature = "internal-candidate-tests")]
    pub const fn known_host_payload_bound_bytes(&self) -> u64 {
        self.known_host_payload_bound_bytes
    }

    #[cfg(feature = "internal-candidate-tests")]
    pub(crate) fn inject_next_page_readback_failure_for_test(&mut self) {
        self.fail_next_page_readback_for_test = true;
    }

    pub(crate) fn known_idle_pool_payload_bytes(&self) -> u64 {
        self.graph_session.known_idle_pool_payload_bytes()
    }

    pub(crate) const fn has_pending_page(&self) -> bool {
        self.pending_page.is_some()
    }

    pub(crate) const fn is_converged(&self) -> bool {
        self.converged
    }

    pub(crate) fn page_progress_counts(
        &self,
    ) -> Result<(u64, u64), ObjectWatershedPagedSessionError> {
        let columns = u64::try_from(self.width.div_ceil(self.page_width as usize))
            .map_err(|_| ObjectWatershedPagedSessionError::InvalidInput)?;
        let rows = u64::try_from(self.height.div_ceil(self.page_height as usize))
            .map_err(|_| ObjectWatershedPagedSessionError::InvalidInput)?;
        let total = columns
            .checked_mul(rows)
            .and_then(|pages| pages.checked_mul(u64::from(self.generation_limit)))
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        Ok((self.completed_page_count, total))
    }

    pub(crate) fn read_converged_boundary_page(
        &mut self,
        origin: [u32; 2],
        extent: [u32; 2],
    ) -> Result<Vec<u32>, ObjectWatershedPagedSessionError> {
        if !self.stream_converged_pages
            || !self.converged
            || extent[0] == 0
            || extent[1] == 0
            || extent[0] > self.page_width
            || extent[1] > self.page_height
            || origin[0]
                .checked_add(extent[0])
                .is_none_or(|end| end as usize > self.width)
            || origin[1]
                .checked_add(extent[1])
                .is_none_or(|end| end as usize > self.height)
        {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        self.generations
            .read_boundary_page(self.width, self.height, origin, extent)
    }

    pub(crate) fn retire_converged_generations(
        &mut self,
    ) -> Result<(), ObjectWatershedPagedSessionError> {
        if !self.stream_converged_pages || !self.converged {
            return Err(ObjectWatershedPagedSessionError::InvalidInput);
        }
        self.generations.cleanup()?;
        self.converged = false;
        Ok(())
    }

    /// Runs immutable-source GPU pages until the exact recurrence reaches an unchanged generation.
    ///
    /// Cancellation is checked before each generation and between page submissions. A submitted
    /// page is synchronously drained before cancellation is returned, and no incomplete generation
    /// or partial label image is published.
    #[cfg(all(test, feature = "internal-candidate-tests"))]
    pub fn run(
        mut self,
        cancellation: &CancellationToken,
    ) -> Result<Vec<u32>, ObjectWatershedPagedSessionError> {
        loop {
            if let Some(labels) = self.poll(cancellation)? {
                return Ok(labels);
            }
            std::thread::yield_now();
        }
    }

    /// Advances at most one page submission or completion without blocking for GPU work.
    ///
    /// `None` means the generation is incomplete or its result is not yet converged. A cancelled
    /// in-flight page is drained and retired before `Cancelled` is returned.
    pub fn poll(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<Vec<u32>>, ObjectWatershedPagedSessionError> {
        match self.poll_inner(cancellation) {
            Ok(result) => Ok(result),
            Err(error) => self.terminal_error(error),
        }
    }

    fn poll_inner(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<Vec<u32>>, ObjectWatershedPagedSessionError> {
        if self.converged {
            return Ok(None);
        }
        let page_width = self.page_width as usize;
        let page_height = self.page_height as usize;
        let output_page_bytes = page_output_bytes(self.page_width, self.page_height);
        let columns = self.width.div_ceil(page_width);
        let rows = self.height.div_ceil(page_height);
        if self.pending_page.is_some() {
            if cancellation.is_cancelled() {
                if self.graph_session.poll_buffer_completed()?.is_none() {
                    return Ok(None);
                }
                self.pending_page = None;
                return self.terminal_error(ObjectWatershedPagedSessionError::Cancelled);
            }
            #[cfg(feature = "internal-candidate-tests")]
            if self.fail_next_page_readback_for_test {
                self.graph_session
                    .inject_next_output_readback_failure_for_test();
                self.fail_next_page_readback_for_test = false;
            }
            let Some((_, readback)) = self.graph_session.poll_buffer_completed()? else {
                return Ok(None);
            };
            let (page_x, page_y, previous_labels) = self
                .pending_page
                .take()
                .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
            self.merge_page_readback(page_x, page_y, &previous_labels, &readback)?;
            self.next_page_index += 1;
            self.completed_page_count = self
                .completed_page_count
                .checked_add(1)
                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
            return Ok(None);
        }
        if cancellation.is_cancelled() {
            return self.terminal_error(ObjectWatershedPagedSessionError::Cancelled);
        }

        if self.next_page_index < columns * rows {
            let page_x = self.next_page_index % columns * page_width;
            let page_y = self.next_page_index / columns * page_height;
            let packed_page = pack_state_page_from_store(
                self.width,
                self.height,
                self.page_width,
                self.page_height,
                &mut self.generations,
                page_x,
                page_y,
            )?;
            let actual_page_capacity = u64::try_from(packed_page.bytes.capacity())
                .map_err(|_| ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
            let previous_labels_capacity_bytes =
                u64::try_from(packed_page.previous_labels.capacity())
                    .ok()
                    .and_then(|capacity| capacity.checked_mul(4))
                    .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
            let actual_host_bound = self
                .full_frame_final_host_bytes
                .checked_add(self.graph_input_pool_capacity_bytes)
                .and_then(|bytes| bytes.checked_add(actual_page_capacity))
                .and_then(|bytes| bytes.checked_add(output_page_bytes))
                .and_then(|bytes| bytes.checked_add(previous_labels_capacity_bytes))
                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
            if actual_host_bound > self.maximum_host_payload_bytes {
                return Err(
                    ObjectWatershedPagedSessionError::HostPayloadBudgetExceeded {
                        limit_bytes: self.maximum_host_payload_bytes,
                        required_bytes: actual_host_bound,
                    },
                );
            }
            let descriptor = FrameDesc {
                image: TextureDesc::rgba8_2d(
                    self.page_width + 2,
                    self.page_height + 2,
                    TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ),
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(self.next_frame_index as f64),
                index: self.next_frame_index,
            };
            self.next_frame_index = self
                .next_frame_index
                .checked_add(1)
                .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
            self.graph_session
                .submit_buffer(descriptor, packed_page.bytes)?;
            self.pending_page = Some((page_x, page_y, packed_page.previous_labels));
            return Ok(None);
        }

        let changed = self.generation_summary.changed;
        let unreached = self.generation_summary.contains_zero;
        if !changed {
            let status = if self.has_foreground && !self.has_marker {
                4
            } else if unreached {
                3
            } else {
                0
            };
            if status != 0 {
                return self
                    .terminal_error(ObjectWatershedPagedSessionError::RuntimeStatus { status });
            }
            if self.stream_converged_pages {
                self.converged = true;
                return Ok(None);
            }
            let labels = self
                .generations
                .read_current_all(self.width * self.height)?;
            let output = mark_watershed_boundaries(self.width, self.height, &labels)?;
            self.generations.cleanup()?;
            return Ok(Some(output));
        }
        if self.completed_generations + 1 >= self.generation_limit {
            return self.terminal_error(ObjectWatershedPagedSessionError::GenerationExhausted {
                limit: self.generation_limit,
            });
        }
        self.generations.swap()?;
        self.completed_generations += 1;
        self.next_page_index = 0;
        self.generation_summary = GenerationSummary::default();
        Ok(None)
    }

    fn merge_page_readback(
        &mut self,
        page_x: usize,
        page_y: usize,
        previous_labels: &[u32],
        readback: &BufferReadback,
    ) -> Result<(), ObjectWatershedPagedSessionError> {
        let page_bytes = readback.as_bytes();
        let page_width = self.page_width as usize;
        let page_height = self.page_height as usize;
        if page_bytes.len() != page_output_bytes(self.page_width, self.page_height) as usize {
            return Err(ObjectWatershedPagedSessionError::InvalidPageReadback);
        }
        let valid_width = self.width.saturating_sub(page_x).min(page_width);
        let valid_height = self.height.saturating_sub(page_y).min(page_height);
        let expected_previous_labels = valid_width
            .checked_mul(valid_height)
            .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
        if previous_labels.len() != expected_previous_labels {
            return Err(ObjectWatershedPagedSessionError::InvalidPageReadback);
        }
        let mut previous_index = 0;
        for row in 0..valid_height {
            let source = row * page_width;
            let destination = (page_y + row) * self.width + page_x;
            let row_byte_start = source
                .checked_mul(4)
                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
            let row_byte_length = valid_width
                .checked_mul(4)
                .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
            let row_bytes = &page_bytes[row_byte_start..row_byte_start + row_byte_length];
            for (column, previous) in previous_labels[previous_index..previous_index + valid_width]
                .iter()
                .enumerate()
            {
                let byte_index = column * 4;
                let state = u32::from_le_bytes(
                    row_bytes[byte_index..byte_index + 4]
                        .try_into()
                        .expect("page output is four-byte aligned"),
                );
                self.generation_summary.changed |= *previous != state;
                self.generation_summary.contains_zero |= state == 0;
            }
            previous_index += valid_width;
            self.generations.write_next_bytes(destination, row_bytes)?;
        }
        Ok(())
    }

    fn terminal_error<T>(
        &mut self,
        error: ObjectWatershedPagedSessionError,
    ) -> Result<T, ObjectWatershedPagedSessionError> {
        match self.generations.cleanup() {
            Ok(()) => Err(error),
            Err(cleanup) => match cleanup {
                ObjectWatershedPagedSessionError::ScratchIo { source, .. } => {
                    Err(ObjectWatershedPagedSessionError::ScratchCleanup {
                        operation: Box::new(error),
                        source,
                    })
                }
                cleanup => Err(cleanup),
            },
        }
    }
}

fn initial_watershed_labels_from_upstream_readbacks(
    width: u32,
    height: u32,
    foreground_rgba8: &[u8],
    component_labels_and_status: &[u32],
    marker_labels_and_status: &[u32],
) -> Result<Vec<u32>, ObjectWatershedPagedSessionError> {
    let pixel_count = u64::from(width)
        .checked_mul(u64::from(height))
        .filter(|count| *count > 0 && *count <= u64::from(u32::MAX))
        .and_then(|count| usize::try_from(count).ok())
        .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
    let rgba_len = pixel_count
        .checked_mul(4)
        .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
    let labels_len = pixel_count
        .checked_add(1)
        .ok_or(ObjectWatershedPagedSessionError::InvalidInput)?;
    if foreground_rgba8.len() != rgba_len
        || component_labels_and_status.len() != labels_len
        || marker_labels_and_status.len() != labels_len
    {
        return Err(ObjectWatershedPagedSessionError::InvalidInput);
    }
    if component_labels_and_status[pixel_count] != 0 || marker_labels_and_status[pixel_count] != 0 {
        return Err(ObjectWatershedPagedSessionError::UpstreamStatus { status: 2 });
    }
    let mut labels = Vec::new();
    labels
        .try_reserve_exact(pixel_count)
        .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
    for index in 0..pixel_count {
        labels.push(initial_watershed_label(
            foreground_rgba8[index * 4],
            marker_labels_and_status[index],
        )?);
    }
    Ok(labels)
}

pub(crate) fn initial_watershed_label(
    foreground_red: u8,
    marker_label: u32,
) -> Result<u32, ObjectWatershedPagedSessionError> {
    if foreground_red < 128 {
        Ok(1)
    } else if marker_label == 0 {
        Ok(0)
    } else {
        marker_label
            .checked_add(1)
            .ok_or(ObjectWatershedPagedSessionError::InvalidInput)
    }
}

fn pack_state_page_from_store(
    width: usize,
    height: usize,
    page_width: u32,
    page_height: u32,
    generations: &mut ScratchGenerationStore,
    page_x: usize,
    page_y: usize,
) -> Result<PackedStatePage, ObjectWatershedPagedSessionError> {
    let page_width = page_width as usize;
    let page_height = page_height as usize;
    let input_width = page_width + 2;
    let input_height = page_height + 2;
    let mut packed = Vec::new();
    packed
        .try_reserve_exact(input_width * input_height * 4)
        .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
    let valid_width = width.saturating_sub(page_x).min(page_width);
    let valid_height = height.saturating_sub(page_y).min(page_height);
    let core_pixels = valid_width
        .checked_mul(valid_height)
        .ok_or(ObjectWatershedPagedSessionError::HostPayloadOverflow)?;
    let mut previous_labels = Vec::new();
    previous_labels
        .try_reserve_exact(core_pixels)
        .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
    let mut row = [1_u32; MAX_PAGE_EXTENT as usize + 2];
    for local_y in 0..input_height {
        row.fill(1);
        let y = page_y as isize + local_y as isize - 1;
        if (0..height as isize).contains(&y) {
            let source_x = page_x.saturating_sub(1);
            let local_start = usize::from(page_x == 0);
            let copy_width = width
                .saturating_sub(source_x)
                .min(input_width - local_start);
            if copy_width > 0 {
                let start = y as usize * width + source_x;
                generations
                    .read_current_words(start, &mut row[local_start..local_start + copy_width])?;
            }
        }
        for value in &row[..input_width] {
            packed.extend_from_slice(&value.to_le_bytes());
        }
        if (1..=valid_height).contains(&local_y) {
            previous_labels.extend_from_slice(&row[1..1 + valid_width]);
        }
    }
    Ok(PackedStatePage {
        bytes: packed,
        previous_labels,
    })
}

fn zeroed_payload(length: usize) -> Result<Vec<u8>, ObjectWatershedPagedSessionError> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
    bytes.resize(length, 0);
    Ok(bytes)
}

fn mark_watershed_boundaries(
    width: usize,
    height: usize,
    labels: &[u32],
) -> Result<Vec<u32>, ObjectWatershedPagedSessionError> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(labels.len())
        .map_err(|_| ObjectWatershedPagedSessionError::HostAllocationFailed)?;
    output.extend_from_slice(labels);
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let value = labels[index];
            if value <= 1 || value == u32::MAX {
                continue;
            }
            let has_lower_neighbor = x.checked_sub(1).is_some_and(|neighbor_x| {
                is_lower_watershed_neighbor(labels[y * width + neighbor_x], value)
            }) || (x + 1 < width
                && is_lower_watershed_neighbor(labels[y * width + x + 1], value))
                || y.checked_sub(1).is_some_and(|neighbor_y| {
                    is_lower_watershed_neighbor(labels[neighbor_y * width + x], value)
                })
                || (y + 1 < height
                    && is_lower_watershed_neighbor(labels[(y + 1) * width + x], value));
            if has_lower_neighbor {
                output[index] = u32::MAX;
            }
        }
    }
    Ok(output)
}

fn is_lower_watershed_neighbor(neighbor: u32, value: u32) -> bool {
    neighbor > 1 && neighbor != u32::MAX && neighbor < value
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, atomic::AtomicBool};

    struct MeasuredScratchIo {
        cursor: io::Cursor<Vec<u8>>,
        bytes_read: Arc<std::sync::atomic::AtomicUsize>,
        seek_count: Arc<std::sync::atomic::AtomicUsize>,
        fail_after_bytes: Option<Arc<std::sync::atomic::AtomicU64>>,
    }

    impl Read for MeasuredScratchIo {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            let position = self.cursor.position();
            let limit = self
                .fail_after_bytes
                .as_ref()
                .map(|limit| limit.load(Ordering::Relaxed))
                .unwrap_or(u64::MAX);
            if position >= limit {
                return Err(io::Error::other("injected late scratch read failure"));
            }
            let available = usize::try_from(limit.saturating_sub(position)).unwrap_or(usize::MAX);
            let length = buffer.len().min(available);
            let read = self.cursor.read(&mut buffer[..length])?;
            self.bytes_read.fetch_add(read, Ordering::Relaxed);
            Ok(read)
        }
    }

    impl Write for MeasuredScratchIo {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            self.cursor.write(buffer)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.cursor.flush()
        }
    }

    impl Seek for MeasuredScratchIo {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            self.seek_count.fetch_add(1, Ordering::Relaxed);
            self.cursor.seek(position)
        }
    }

    #[test]
    fn page_initialization_and_boundary_output_match_full_image_reference() {
        static NEXT_TEST_DIR: AtomicU64 = AtomicU64::new(0);
        let scratch_directory = std::env::temp_dir().join(format!(
            "motionforge-watershed-page-source-{}-{}",
            std::process::id(),
            NEXT_TEST_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&scratch_directory).unwrap();
        let width = 5_u32;
        let height = 4_u32;
        let page_width = 3_u32;
        let page_height = 2_u32;
        let initial = vec![
            1,
            2,
            2,
            3,
            1,
            1,
            2,
            3,
            3,
            1,
            1,
            1,
            3,
            4,
            4,
            1,
            1,
            4,
            4,
            u32::MAX,
        ];
        let mut generations = ScratchGenerationStore::create(
            &scratch_directory,
            (width * height) as usize,
            u64::from(width * height) * 8,
        )
        .unwrap();
        let (has_foreground, has_marker) = generations
            .initialize_current_from_pages(
                width,
                height,
                page_width,
                page_height,
                |origin, extent| {
                    let mut page = Vec::with_capacity((extent[0] * extent[1]) as usize);
                    for row in 0..extent[1] {
                        for column in 0..extent[0] {
                            let index = ((origin[1] + row) * width + origin[0] + column) as usize;
                            page.push(initial[index]);
                        }
                    }
                    Ok(page)
                },
            )
            .unwrap();
        assert!(has_foreground && has_marker);
        assert_eq!(
            generations.read_current_all(initial.len()).unwrap(),
            initial
        );

        let expected =
            mark_watershed_boundaries(width as usize, height as usize, &initial).unwrap();
        let mut actual = vec![0_u32; initial.len()];
        for origin_y in [0_u32, 2] {
            for origin_x in [0_u32, 3] {
                let extent = [
                    (width - origin_x).min(page_width),
                    (height - origin_y).min(page_height),
                ];
                let page = generations
                    .read_boundary_page(
                        width as usize,
                        height as usize,
                        [origin_x, origin_y],
                        extent,
                    )
                    .unwrap();
                for local_y in 0..extent[1] {
                    for local_x in 0..extent[0] {
                        let local = (local_y * extent[0] + local_x) as usize;
                        let global = ((origin_y + local_y) * width + origin_x + local_x) as usize;
                        actual[global] = page[local];
                    }
                }
            }
        }
        assert_eq!(actual, expected);
        generations.cleanup().unwrap();
        fs::remove_dir(scratch_directory).unwrap();
    }

    struct FailingScratchIo {
        cursor: io::Cursor<Vec<u8>>,
        fail_read: Arc<AtomicBool>,
        fail_write: Arc<AtomicBool>,
        seek_count: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Read for FailingScratchIo {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            if self.fail_read.load(Ordering::Relaxed) {
                return Err(io::Error::other("injected scratch read failure"));
            }
            self.cursor.read(buffer)
        }
    }

    impl Write for FailingScratchIo {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            if self.fail_write.load(Ordering::Relaxed) {
                return Err(io::Error::other("injected scratch write failure"));
            }
            self.cursor.write(buffer)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.cursor.flush()
        }
    }

    impl Seek for FailingScratchIo {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            self.seek_count.fetch_add(1, Ordering::Relaxed);
            self.cursor.seek(position)
        }
    }

    #[test]
    fn page_shape_tracks_the_frame_until_the_fixed_device_safe_limit() {
        assert_eq!(page_shape_for(1, 1), (16, 16));
        assert_eq!(page_shape_for(33, 17), (33, 17));
        assert_eq!(page_shape_for(129, 97), (129, 97));
        assert_eq!(page_shape_for(640, 360), (640, 360));
        assert_eq!(page_shape_for(1920, 1080), (1920, 1080));
        assert_eq!(page_shape_for(u32::MAX, 1), (2048, 16));
        assert_eq!(configured_page_shape(1920, 1080, None), Some((1920, 1080)));
        assert_eq!(
            configured_page_shape(1920, 1080, Some((1024, 512))),
            Some((1024, 512))
        );
        assert_eq!(
            configured_page_shape(4096, 4096, Some((16, 16))),
            Some((16, 16))
        );
        assert_eq!(
            configured_page_shape(4096, 4096, Some((2048, 2048))),
            Some((2048, 2048))
        );
        assert_eq!(
            configured_page_shape(640, 360, Some((1024, 1024))),
            Some((640, 360))
        );
        assert_eq!(configured_page_shape(1, 1, Some((16, 16))), Some((16, 16)));
        assert_eq!(configured_page_shape(1920, 1080, Some((8, 8))), None);
        assert_eq!(configured_page_shape(1920, 1080, Some((2049, 16))), None);
        assert_eq!(configured_page_shape(1920, 1080, Some((16, 0))), None);
    }

    #[test]
    fn generation_inspection_matches_array_oracle_with_one_full_scratch_pass() {
        const LABEL_COUNT: usize = 2051;
        let mut current: Vec<u32> = (0..LABEL_COUNT)
            .map(|index| {
                if index % 7 == 0 {
                    u32::MAX
                } else {
                    (index % 19 + 1) as u32
                }
            })
            .collect();
        let mut scenarios = Vec::new();

        let unchanged_without_zero = current.clone();
        scenarios.push((current.clone(), unchanged_without_zero));

        current[1023] = 0;
        scenarios.push((current.clone(), current.clone()));
        current[1023] = u32::MAX;

        let mut changed_without_zero = current.clone();
        changed_without_zero[1024] = changed_without_zero[1024].wrapping_add(1);
        scenarios.push((current.clone(), changed_without_zero));

        let mut changed_with_zero = current.clone();
        changed_with_zero[0] = 0;
        changed_with_zero[LABEL_COUNT - 1] = changed_with_zero[LABEL_COUNT - 1].wrapping_add(1);
        scenarios.push((current.clone(), changed_with_zero));

        for (current_labels, next_labels) in scenarios {
            let bytes_read = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let seek_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let mut store = ScratchGenerationStore::create_with(
                &std::env::temp_dir(),
                LABEL_COUNT,
                (LABEL_COUNT * 8) as u64,
                {
                    let bytes_read = Arc::clone(&bytes_read);
                    let seek_count = Arc::clone(&seek_count);
                    move |_, length| {
                        Ok(Box::new(MeasuredScratchIo {
                            cursor: io::Cursor::new(vec![0_u8; length as usize]),
                            bytes_read: Arc::clone(&bytes_read),
                            seek_count: Arc::clone(&seek_count),
                            fail_after_bytes: None,
                        }) as Box<dyn ScratchIo>)
                    }
                },
            )
            .unwrap();
            store.initialize_current(&current_labels).unwrap();
            store.write_next_words(0, &next_labels).unwrap();
            bytes_read.store(0, Ordering::Relaxed);
            seek_count.store(0, Ordering::Relaxed);

            let expected = (
                current_labels
                    .iter()
                    .zip(&next_labels)
                    .any(|(left, right)| left != right),
                next_labels.contains(&0),
            );
            assert_eq!(store.inspect_generations().unwrap(), expected);
            assert_eq!(bytes_read.load(Ordering::Relaxed), LABEL_COUNT * 8);
            assert_eq!(seek_count.load(Ordering::Relaxed), 2);
            store.cleanup().unwrap();
        }
    }

    #[test]
    fn page_readback_summary_matches_all_generation_flag_combinations_in_any_order() {
        let scenarios = [
            (vec![4, 7], vec![4, 7], false, false),
            (vec![4, 0], vec![4, 0], false, true),
            (vec![4, 7], vec![4, 8], true, false),
            (vec![4, 7], vec![4, 0], true, true),
        ];

        for (prior, next, expected_changed, expected_zero) in scenarios {
            for reverse_pages in [false, true] {
                let pages: [(&[u32], &[u32]); 2] = if reverse_pages {
                    [(&prior[1..], &next[1..]), (&prior[..1], &next[..1])]
                } else {
                    [(&prior[..1], &next[..1]), (&prior[1..], &next[1..])]
                };
                let mut summary = GenerationSummary::default();
                for (old_page, new_page) in pages {
                    summary.observe_page(old_page, new_page).unwrap();
                }
                assert_eq!(summary.changed, expected_changed);
                assert_eq!(summary.contains_zero, expected_zero);
            }
        }
    }

    #[test]
    fn generation_inspection_reads_to_eof_after_flags_are_decided_and_preserves_late_errors() {
        const LABEL_COUNT: usize = 2051;
        const FAIL_AFTER_BYTES: u64 = 4096;
        let current: Vec<u32> = (1..=LABEL_COUNT as u32).collect();
        let mut next = current.clone();
        next[0] = 0;
        next[LABEL_COUNT - 1] += 1;

        for failed_generation in ["generation-a.bin", "generation-b.bin"] {
            let bytes_read = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let seek_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let fail_after_bytes = Arc::new(std::sync::atomic::AtomicU64::new(FAIL_AFTER_BYTES));
            let mut store = ScratchGenerationStore::create_with(
                &std::env::temp_dir(),
                LABEL_COUNT,
                (LABEL_COUNT * 8) as u64,
                {
                    let bytes_read = Arc::clone(&bytes_read);
                    let seek_count = Arc::clone(&seek_count);
                    let fail_after_bytes = Arc::clone(&fail_after_bytes);
                    move |path, length| {
                        Ok(Box::new(MeasuredScratchIo {
                            cursor: io::Cursor::new(vec![0_u8; length as usize]),
                            bytes_read: Arc::clone(&bytes_read),
                            seek_count: Arc::clone(&seek_count),
                            fail_after_bytes: path
                                .ends_with(failed_generation)
                                .then(|| Arc::clone(&fail_after_bytes)),
                        }) as Box<dyn ScratchIo>)
                    }
                },
            )
            .unwrap();
            store.initialize_current(&current).unwrap();
            store.write_next_words(0, &next).unwrap();
            bytes_read.store(0, Ordering::Relaxed);
            seek_count.store(0, Ordering::Relaxed);

            assert!(matches!(
                store.inspect_generations(),
                Err(ObjectWatershedPagedSessionError::ScratchIo { .. })
            ));
            assert!(bytes_read.load(Ordering::Relaxed) >= FAIL_AFTER_BYTES as usize);

            fail_after_bytes.store(u64::MAX, Ordering::Relaxed);
            assert_eq!(store.read_current_all(LABEL_COUNT).unwrap(), current);
            assert_eq!(store.inspect_generations().unwrap(), (true, true));
            store.cleanup().unwrap();
        }
    }

    #[test]
    fn scratch_generations_round_trip_swap_and_cleanup() {
        let mut store = ScratchGenerationStore::create(&std::env::temp_dir(), 19, 19 * 8)
            .expect("scratch generations should be created");
        let root = store.directory.clone().unwrap();
        let initial: Vec<u32> = (1..=19).collect();
        store
            .initialize_current(&initial)
            .expect("initial generation should be written");
        let mut row = [0_u32; 5];
        store
            .read_current_words(7, &mut row)
            .expect("generation row should be readable");
        assert_eq!(row, [8, 9, 10, 11, 12]);

        store
            .write_next_words(7, &[8, 9, 10, 11, 13])
            .expect("next generation page should be written");
        assert_eq!(store.inspect_generations().unwrap(), (true, true));
        store.swap().expect("complete generation should swap");
        store
            .read_current_words(7, &mut row)
            .expect("swapped generation should be readable");
        assert_eq!(row, [8, 9, 10, 11, 13]);

        store.cleanup().expect("scratch files should be removed");
        assert!(!root.exists());
    }

    #[test]
    fn scratch_generation_writes_little_endian_readback_bytes_without_word_conversion() {
        let labels = [1_u32, 0x1234_5678, u32::MAX, 0];
        let mut bytes = Vec::with_capacity(labels.len() * 4);
        for label in labels {
            bytes.extend_from_slice(&label.to_le_bytes());
        }
        let mut store = ScratchGenerationStore::create_in_memory(labels.len(), 32).unwrap();
        store.write_next_bytes(0, &bytes).unwrap();
        store.swap().unwrap();
        assert_eq!(store.read_current_all(labels.len()).unwrap(), labels);
        assert!(matches!(
            store.write_next_bytes(0, &[1, 2, 3]),
            Err(ObjectWatershedPagedSessionError::InvalidInput)
        ));
    }

    #[test]
    fn in_memory_generations_are_host_budgeted_and_preserve_jacobi_swaps() {
        let mut store = ScratchGenerationStore::create_in_memory(4, 32)
            .expect("two four-label generations should fit the host budget");
        assert!(store.directory.is_none());
        store.initialize_current(&[1, 2, 3, 4]).unwrap();
        store.write_next_words(0, &[1, 20, 30, 4]).unwrap();
        store.swap().unwrap();
        assert_eq!(store.read_current_all(4).unwrap(), [1, 20, 30, 4]);

        assert!(matches!(
            ScratchGenerationStore::create_in_memory(4, 31),
            Err(
                ObjectWatershedPagedSessionError::HostPayloadBudgetExceeded {
                    limit_bytes: 31,
                    required_bytes: 32
                }
            )
        ));
    }

    #[test]
    fn next_generation_writes_skip_seeks_only_for_contiguous_offsets() {
        let seek_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut store = ScratchGenerationStore::create_with(&std::env::temp_dir(), 6, 6 * 8, {
            let seek_count = Arc::clone(&seek_count);
            move |_, length| {
                Ok(Box::new(FailingScratchIo {
                    cursor: io::Cursor::new(vec![0_u8; length as usize]),
                    fail_read: Arc::new(AtomicBool::new(false)),
                    fail_write: Arc::new(AtomicBool::new(false)),
                    seek_count: Arc::clone(&seek_count),
                }) as Box<dyn ScratchIo>)
            }
        })
        .expect("scratch generations should be created");
        seek_count.store(0, Ordering::Relaxed);

        store.write_next_words(0, &[10, 11]).unwrap();
        store.write_next_words(2, &[12, 13]).unwrap();
        store.write_next_words(5, &[15]).unwrap();

        assert_eq!(seek_count.load(Ordering::Relaxed), 2);
        store.swap().unwrap();
        let mut words = [0; 6];
        store.read_current_words(0, &mut words).unwrap();
        assert_eq!(words, [10, 11, 12, 13, 0, 15]);
        store.cleanup().unwrap();
    }

    #[test]
    fn scratch_quota_rejects_before_creating_artifacts() {
        let parent = std::env::temp_dir();
        let error = match ScratchGenerationStore::create(&parent, 19, 19 * 8 - 1) {
            Ok(_) => panic!("one byte below the generation pair must fail"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            ObjectWatershedPagedSessionError::ScratchBudgetExceeded {
                limit_bytes: 151,
                required_bytes: 152
            }
        ));
    }

    #[test]
    fn partial_scratch_creation_failure_removes_owned_directory() {
        let parent = std::env::temp_dir();
        let mut created_directory = None;
        let result = ScratchGenerationStore::create_with(&parent, 2, 16, |path, length| {
            created_directory = path.parent().map(Path::to_path_buf);
            if path.ends_with("generation-b.bin") {
                return Err(io::Error::other("injected second-file failure"));
            }
            let length = usize::try_from(length).unwrap();
            Ok(Box::new(io::Cursor::new(vec![0_u8; length])) as Box<dyn ScratchIo>)
        });
        let error = match result {
            Ok(_) => panic!("failure creating the second file must fail session creation"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            ObjectWatershedPagedSessionError::ScratchIo { .. }
        ));
        assert!(!created_directory.unwrap().exists());
    }

    #[test]
    fn scratch_read_and_write_failures_are_typed_and_keep_current_generation() {
        let fail_read = Arc::new(AtomicBool::new(false));
        let fail_write = Arc::new(AtomicBool::new(false));
        let seek_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut store = ScratchGenerationStore::create_with(&std::env::temp_dir(), 4, 32, {
            let fail_read = Arc::clone(&fail_read);
            let fail_write = Arc::clone(&fail_write);
            let seek_count = Arc::clone(&seek_count);
            move |_, length| {
                Ok(Box::new(FailingScratchIo {
                    cursor: io::Cursor::new(vec![0_u8; length as usize]),
                    fail_read: Arc::clone(&fail_read),
                    fail_write: Arc::clone(&fail_write),
                    seek_count: Arc::clone(&seek_count),
                }) as Box<dyn ScratchIo>)
            }
        })
        .unwrap();
        store.initialize_current(&[1, 2, 3, 4]).unwrap();

        fail_write.store(true, Ordering::Relaxed);
        assert!(matches!(
            store.write_next_words(0, &[9]),
            Err(ObjectWatershedPagedSessionError::ScratchIo { .. })
        ));
        fail_write.store(false, Ordering::Relaxed);

        let mut current = [0; 4];
        fail_read.store(true, Ordering::Relaxed);
        assert!(matches!(
            store.read_current_words(0, &mut current),
            Err(ObjectWatershedPagedSessionError::ScratchIo { .. })
        ));
        fail_read.store(false, Ordering::Relaxed);
        store.read_current_words(0, &mut current).unwrap();
        assert_eq!(current, [1, 2, 3, 4]);
    }

    #[test]
    fn page_packing_reads_only_the_page_and_uses_background_halo() {
        let (width, height) = (90, 75);
        let pixel_count = width * height;
        let seek_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut store = ScratchGenerationStore::create_with(
            &std::env::temp_dir(),
            pixel_count,
            pixel_count as u64 * 8,
            {
                let seek_count = Arc::clone(&seek_count);
                move |_, length| {
                    Ok(Box::new(FailingScratchIo {
                        cursor: io::Cursor::new(vec![0_u8; length as usize]),
                        fail_read: Arc::new(AtomicBool::new(false)),
                        fail_write: Arc::new(AtomicBool::new(false)),
                        seek_count: Arc::clone(&seek_count),
                    }) as Box<dyn ScratchIo>)
                }
            },
        )
        .expect("scratch generations should be created");
        let initial: Vec<u32> = (0..pixel_count)
            .map(|word| u32::try_from(word + 2).unwrap())
            .collect();
        store.initialize_current(&initial).unwrap();
        let (page_width, page_height) = (64, 64);
        let packed =
            pack_state_page_from_store(width, height, page_width, page_height, &mut store, 0, 0)
                .unwrap();
        assert_eq!(
            packed.bytes.len(),
            page_input_bytes(page_width, page_height) as usize
        );
        let pixel = |x: usize, y: usize| {
            let offset = (y * (page_width as usize + 2) + x) * 4;
            u32::from_le_bytes(packed.bytes[offset..offset + 4].try_into().unwrap())
        };
        assert_eq!(pixel(0, 0), 1);
        assert_eq!(pixel(1, 1), initial[0]);
        assert_eq!(
            packed.previous_labels.len(),
            page_width as usize * page_height as usize
        );
        assert_eq!(packed.previous_labels[0], initial[0]);
        assert_eq!(
            packed.previous_labels[page_width as usize - 1],
            initial[page_width as usize - 1]
        );
        assert_eq!(
            packed.previous_labels[(page_height as usize - 1) * page_width as usize],
            initial[(page_height as usize - 1) * width]
        );
        assert_eq!(
            pixel(page_width as usize + 1, page_height as usize),
            initial[(page_height as usize - 1) * width + page_width as usize]
        );
        assert_eq!(
            pixel(page_width as usize + 1, page_height as usize + 1),
            initial[page_height as usize * width + page_width as usize]
        );
        let bottom = pack_state_page_from_store(
            width,
            height,
            page_width,
            page_height,
            &mut store,
            0,
            page_height as usize,
        )
        .unwrap();
        let bottom_halo = ((page_height as usize + 1) * (page_width as usize + 2) + 1) * 4;
        assert_eq!(
            u32::from_le_bytes(
                bottom.bytes[bottom_halo..bottom_halo + 4]
                    .try_into()
                    .unwrap()
            ),
            1
        );
        assert_eq!(
            bottom.previous_labels.len(),
            (height - page_height as usize) * page_width as usize
        );

        seek_count.store(0, Ordering::Relaxed);
        pack_state_page_from_store(width, height, 128, 128, &mut store, 0, 0).unwrap();
        assert_eq!(
            seek_count.load(Ordering::Relaxed),
            1,
            "contiguous full-width row reads should seek only once per page"
        );
    }
}

#[cfg(all(test, feature = "internal-candidate-tests"))]
mod upstream_initialization_tests {
    use super::{
        ObjectWatershedPagedSessionError, initial_watershed_label,
        initial_watershed_labels_from_upstream_readbacks,
    };

    #[test]
    fn upstream_readbacks_match_watershed_init_shader_encoding() {
        let foreground = [0, 127, 128, 255, 255, 0, 255, 0];
        let components = [0, 0, 0];
        let markers = [0, 7, 0];
        let labels = initial_watershed_labels_from_upstream_readbacks(
            2,
            1,
            &foreground,
            &components,
            &markers,
        )
        .unwrap();

        assert_eq!(labels, [1, 8]);
    }

    #[test]
    fn page_initializer_preserves_background_marker_and_status_words() {
        assert_eq!(initial_watershed_label(0, 0).unwrap(), 1);
        assert_eq!(initial_watershed_label(127, 0).unwrap(), 1);
        assert_eq!(initial_watershed_label(128, 0).unwrap(), 0);
        assert_eq!(initial_watershed_label(255, 7).unwrap(), 8);
        assert!(matches!(
            initial_watershed_label(255, u32::MAX),
            Err(ObjectWatershedPagedSessionError::InvalidInput)
        ));
    }

    #[test]
    fn upstream_readbacks_reject_wrong_lengths_and_nonzero_status() {
        let error =
            initial_watershed_labels_from_upstream_readbacks(1, 1, &[255], &[0, 0], &[0, 0]);
        assert!(matches!(
            error,
            Err(ObjectWatershedPagedSessionError::InvalidInput)
        ));

        let error = initial_watershed_labels_from_upstream_readbacks(
            1,
            1,
            &[255, 0, 0, 255],
            &[9, 1],
            &[0, 0],
        );
        assert!(matches!(
            error,
            Err(ObjectWatershedPagedSessionError::UpstreamStatus { status: 2 })
        ));
    }
}

#[cfg(all(test, feature = "internal-candidate-tests"))]
mod frontier_page_schedule_tests {
    use super::{WatershedFrontierPageSchedule, WatershedFrontierScratchStore};

    #[test]
    fn frontier_page_schedule_can_be_built_from_one_row_at_a_time() {
        let (width, height, page_width, page_height) = (35_u32, 19_u32, 16_u32, 8_u32);
        let mut visited_rows = Vec::new();
        let schedule = WatershedFrontierPageSchedule::from_frontier_rows(
            width,
            height,
            page_width,
            page_height,
            |y| {
                visited_rows.push(y);
                let mut row = vec![0_u32; width as usize];
                if y == 7 {
                    row[15] = 8;
                }
                if y == 8 {
                    row[16] = 9;
                }
                if y == 18 {
                    row[31] = 10;
                }
                Ok(row)
            },
        )
        .expect("row-backed schedule should be constructed without a full-frame frontier");

        assert_eq!(visited_rows, (0..height).collect::<Vec<_>>());
        assert_eq!(schedule.page_count(), 9);
        assert_eq!(schedule.metadata_bytes(), 8);
        let active = (0..schedule.page_count())
            .filter(|page| schedule.contains(*page))
            .collect::<Vec<_>>();
        assert_eq!(active, [0, 1, 3, 4, 7, 8]);
    }

    #[test]
    fn frontier_page_schedule_matches_pixel_neighborhood_oracle_exhaustively() {
        for height in 1..=3_usize {
            for width in 1..=4_usize {
                let pixel_count = width * height;
                for page_height in 1..=3_usize {
                    for page_width in 1..=3_usize {
                        let page_columns = width.div_ceil(page_width);
                        let page_rows = height.div_ceil(page_height);
                        for frontier_mask in 0..(1_u32 << pixel_count) {
                            let mut frontier = vec![0_u32; pixel_count];
                            for (index, label) in frontier.iter_mut().enumerate() {
                                if frontier_mask & (1 << index) != 0 {
                                    *label = 2 + index as u32;
                                }
                            }

                            let schedule = WatershedFrontierPageSchedule::from_frontier(
                                width as u32,
                                height as u32,
                                page_width as u32,
                                page_height as u32,
                                &frontier,
                            )
                            .expect("valid page schedule should be constructed");
                            let mut expected = vec![false; page_columns * page_rows];
                            for (index, label) in frontier.iter().copied().enumerate() {
                                if label == 0 {
                                    continue;
                                }
                                let x = index % width;
                                let y = index / width;
                                for (target_x, target_y) in [
                                    (Some(x), Some(y)),
                                    (x.checked_sub(1), Some(y)),
                                    (x.checked_add(1).filter(|x| *x < width), Some(y)),
                                    (Some(x), y.checked_sub(1)),
                                    (Some(x), y.checked_add(1).filter(|y| *y < height)),
                                ] {
                                    if let (Some(target_x), Some(target_y)) = (target_x, target_y) {
                                        expected[target_y / page_height * page_columns
                                            + target_x / page_width] = true;
                                    }
                                }
                            }

                            assert_eq!(schedule.page_count(), page_columns * page_rows);
                            assert_eq!(
                                schedule.metadata_bytes(),
                                page_columns
                                    .checked_mul(page_rows)
                                    .expect("bounded test page count")
                                    .div_ceil(u64::BITS as usize)
                                    * std::mem::size_of::<u64>()
                            );
                            for (page_index, expected_active) in expected.into_iter().enumerate() {
                                assert_eq!(
                                    schedule.contains(page_index),
                                    expected_active,
                                    "extent={width}x{height}, page={page_width}x{page_height}, frontier={frontier_mask:#x}, page_index={page_index}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn frontier_page_schedule_uses_checked_page_metadata_and_rejects_invalid_input() {
        let schedule = WatershedFrontierPageSchedule::from_frontier(4097, 2049, 64, 32, &[])
            .expect_err("frontier extent mismatch should reject before allocating metadata");
        assert!(matches!(
            schedule,
            super::ObjectWatershedPagedSessionError::InvalidInput
        ));

        let schedule = WatershedFrontierPageSchedule::from_frontier(4097, 2049, 0, 32, &[])
            .expect_err("zero page extent should reject");
        assert!(matches!(
            schedule,
            super::ObjectWatershedPagedSessionError::InvalidInput
        ));
    }

    #[test]
    fn frontier_page_schedule_is_incremental_order_independent_across_partial_pages() {
        let (width, height, page_width, page_height) = (35_u32, 19_u32, 16_u32, 8_u32);
        let mut frontier = vec![0_u32; (width * height) as usize];
        for (index, label) in frontier.iter_mut().enumerate() {
            let x = index as u32 % width;
            let y = index as u32 / width;
            if (x, y) == (15, 7) || (x, y) == (16, 8) || (x, y) == (31, 18) {
                *label = 2 + index as u32;
            }
        }
        let expected = WatershedFrontierPageSchedule::from_frontier(
            width,
            height,
            page_width,
            page_height,
            &frontier,
        )
        .unwrap();

        let columns = width.div_ceil(page_width);
        let rows = height.div_ceil(page_height);
        let page_count = (columns * rows) as usize;
        for reverse in [false, true] {
            let mut schedule =
                WatershedFrontierPageSchedule::empty(width, height, page_width, page_height)
                    .unwrap();
            for ordinal in 0..page_count {
                let page_index = if reverse {
                    page_count - 1 - ordinal
                } else {
                    ordinal
                };
                let page_x = page_index as u32 % columns * page_width;
                let page_y = page_index as u32 / columns * page_height;
                let valid_width = width.saturating_sub(page_x).min(page_width);
                let valid_height = height.saturating_sub(page_y).min(page_height);
                for row in 0..valid_height {
                    let start = ((page_y + row) * width + page_x) as usize;
                    let end = start + valid_width as usize;
                    schedule
                        .include_frontier_row(page_x, page_y + row, &frontier[start..end])
                        .unwrap();
                }
            }
            for page_index in 0..page_count {
                assert_eq!(
                    schedule.contains(page_index),
                    expected.contains(page_index),
                    "reverse={reverse}, page_index={page_index}"
                );
            }
            assert_eq!(schedule.metadata_bytes(), expected.metadata_bytes());
        }
    }

    #[test]
    fn frontier_scratch_store_enforces_twelve_bytes_per_pixel_and_generation_barrier() {
        let parent = std::env::temp_dir().join(format!(
            "motionforge-frontier-store-test-{}-{}",
            std::process::id(),
            super::NEXT_SCRATCH_DIRECTORY_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir(&parent).unwrap();

        let store = WatershedFrontierScratchStore::create(&parent, 3, 2, 71);
        assert!(matches!(
            store,
            Err(
                super::ObjectWatershedPagedSessionError::ScratchBudgetExceeded {
                    limit_bytes: 71,
                    required_bytes: 72
                }
            )
        ));
        assert_eq!(
            std::fs::read_dir(&parent).unwrap().count(),
            0,
            "quota rejection must happen before scratch directory creation"
        );

        let mut store = WatershedFrontierScratchStore::create(&parent, 3, 2, 72)
            .expect("exact 12P quota should admit three scratch planes");
        store
            .initialize(&[1, 2, 0, 1, 0, 0], &[0, 2, 0, 0, 0, 0])
            .unwrap();
        assert_eq!(store.read_state(0, 6).unwrap(), [1, 2, 0, 1, 0, 0]);
        assert_eq!(
            store.read_current_frontier(0, 6).unwrap(),
            [0, 2, 0, 0, 0, 0]
        );
        assert_eq!(store.read_next_frontier(0, 6).unwrap(), [0; 6]);

        store.write_state(2, &[2, 2]).unwrap();
        store.write_next_frontier(2, &[2, 0, 0, 0]).unwrap();
        assert_eq!(
            store.read_current_frontier(0, 6).unwrap(),
            [0, 2, 0, 0, 0, 0],
            "writes to next frontier must not leak into the current generation"
        );
        store.swap_frontiers().unwrap();
        assert_eq!(
            store.read_current_frontier(0, 6).unwrap(),
            [0, 0, 2, 0, 0, 0]
        );
        assert_eq!(store.read_next_frontier(0, 6).unwrap(), [0, 2, 0, 0, 0, 0]);
        store.write_next_frontier(0, &[0; 6]).unwrap();
        store.swap_frontiers().unwrap();
        assert_eq!(store.read_current_frontier(0, 6).unwrap(), [0; 6]);
        assert_eq!(store.read_state(0, 6).unwrap(), [1, 2, 2, 2, 0, 0]);

        drop(store);
        assert_eq!(
            std::fs::read_dir(&parent).unwrap().count(),
            0,
            "dropping frontier scratch storage must remove its private files"
        );
        std::fs::remove_dir(parent).unwrap();
    }
}
