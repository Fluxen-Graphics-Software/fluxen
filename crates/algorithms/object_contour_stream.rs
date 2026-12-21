//! Backend-neutral stitching for directed contour edges collected from bounded pages.

use std::{collections::HashMap, fmt};

/// Identity of one directed pixel-cell boundary edge.
///
/// Direction uses the Object Marker cell-edge convention: top, right, bottom, left as `0..=3`.
/// The identity remains coordinate-based so stitched contours do not depend on flattened integer
/// addressing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ContourEdgeIdentity {
    /// Source pixel column.
    pub x: u32,
    /// Source pixel row.
    pub y: u32,
    /// Directed cell edge: top `0`, right `1`, bottom `2`, left `3`.
    pub direction: u8,
}

impl ContourEdgeIdentity {
    fn row_major_key(self) -> (u32, u32, u8) {
        (self.y, self.x, self.direction)
    }
}

/// One active directed edge returned by a contour page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContourEdgeRecord {
    /// Global pixel-cell edge identity.
    pub edge: ContourEdgeIdentity,
    /// Watershed label, or `None` for a binary foreground contour.
    pub label: Option<u32>,
}

/// A grid-corner point in a stitched contour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StitchedContourPoint {
    /// Horizontal grid coordinate.
    pub x: u32,
    /// Vertical grid coordinate.
    pub y: u32,
}

/// One completely stitched, canonically ordered contour ring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StitchedContourRing {
    /// Smallest row-major edge identity in this ring.
    pub cycle_id: ContourEdgeIdentity,
    /// Turn corners in forward edge order; the first corner is not repeated.
    pub vertices: Vec<StitchedContourPoint>,
    /// Exact signed twice-area in grid units.
    pub signed_area2: i128,
    /// Watershed label, or `None` for binary contours.
    pub label: Option<u32>,
}

/// Logical host-memory limits for contour stitching.
///
/// Scratch covers retained edge records, the selected dense or sparse edge index, visited state,
/// and page coverage. Result covers ring headers and returned vertices. The accounting is
/// payload-based and excludes allocator metadata and capacity slack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContourStitchBudget {
    /// Maximum logical bytes retained for edge records, edge lookup, coverage, and traversal.
    pub scratch_bytes: u64,
    /// Maximum logical bytes retained for completed ring headers and vertices.
    pub result_bytes: u64,
}

/// Separates contour validation failures from a consumer failure while rings are streamed.
#[derive(Debug, PartialEq, Eq)]
pub enum ContourStitchStreamError<E> {
    /// Stitching could not produce a valid complete ring.
    Stitch(ContourStitchError),
    /// The downstream ring consumer rejected a completed ring.
    Consumer(E),
}

/// Errors returned while collecting or stitching contour-page records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContourStitchError {
    /// Image width or height is zero.
    InvalidExtent,
    /// Edge identity lies outside the image extent or has a direction outside `0..=3`.
    InvalidEdge {
        /// Identity of the affected directed edge.
        edge: ContourEdgeIdentity,
    },
    /// Watershed contour labels must be greater than one and cannot use the reserved sentinel.
    InvalidLabel {
        /// Label rejected because it is reserved or outside the valid domain.
        label: u32,
    },
    /// The same global edge was supplied more than once in the collected page records.
    DuplicateEdge {
        /// Identity of the affected directed edge.
        edge: ContourEdgeIdentity,
    },
    /// A page origin or valid extent does not match the configured aligned grid.
    InvalidPage {
        /// Page origin in image coordinates.
        origin: [u32; 2],
        /// Width and height of the valid page region.
        valid_extent: [u32; 2],
    },
    /// A page for this grid origin has already been submitted.
    DuplicatePage {
        /// Page origin in image coordinates.
        origin: [u32; 2],
    },
    /// One or more pages were not submitted before stitching was finalized.
    MissingPages {
        /// Number of pages required by the configured grid.
        expected_pages: usize,
        /// Number of distinct pages received before finalization.
        received_pages: usize,
    },
    /// A directed chain ended without a matching successor.
    OpenCycle {
        /// Identity of the affected directed edge.
        edge: ContourEdgeIdentity,
    },
    /// Successor links entered another already visited cycle instead of closing their own cycle.
    InvalidCycle {
        /// Identity of the affected directed edge.
        edge: ContourEdgeIdentity,
    },
    /// A closed edge cycle did not produce a non-degenerate polygon.
    DegenerateRing {
        /// Identity of the cycle whose ring failed validation.
        cycle_id: ContourEdgeIdentity,
    },
    /// Retained edge records and traversal state exceed the configured scratch budget.
    ScratchBudgetExceeded {
        /// Bytes required for the planned allocation or payload.
        required_bytes: u64,
        /// Maximum bytes allowed by the caller's budget.
        maximum_bytes: u64,
    },
    /// Stitched ring headers and vertices exceed the configured result budget.
    ResultBudgetExceeded {
        /// Bytes required for the planned allocation or payload.
        required_bytes: u64,
        /// Maximum bytes allowed by the caller's budget.
        maximum_bytes: u64,
    },
    /// Budget or record-size arithmetic exceeded `u64`.
    BudgetArithmeticOverflow,
    /// Checked arithmetic overflowed while computing a ring's exact area.
    AreaOverflow {
        /// Identity of the cycle whose ring failed validation.
        cycle_id: ContourEdgeIdentity,
    },
    /// A bounded vector reservation could not be satisfied.
    AllocationFailure,
}

impl fmt::Display for ContourStitchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidExtent => write!(formatter, "contour extent must be nonzero"),
            Self::InvalidEdge { edge } => write!(
                formatter,
                "contour edge ({}, {}, {}) is outside the image extent",
                edge.x, edge.y, edge.direction
            ),
            Self::InvalidLabel { label } => {
                write!(formatter, "contour label {label} is reserved or invalid")
            }
            Self::DuplicateEdge { edge } => write!(
                formatter,
                "contour edge ({}, {}, {}) was supplied more than once",
                edge.x, edge.y, edge.direction
            ),
            Self::InvalidPage {
                origin,
                valid_extent,
            } => write!(
                formatter,
                "contour page at ({}, {}) with extent {}x{} does not match the configured page grid",
                origin[0], origin[1], valid_extent[0], valid_extent[1]
            ),
            Self::DuplicatePage { origin } => write!(
                formatter,
                "contour page at ({}, {}) was supplied more than once",
                origin[0], origin[1]
            ),
            Self::MissingPages {
                expected_pages,
                received_pages,
            } => write!(
                formatter,
                "contour stream received {received_pages} of {expected_pages} required pages"
            ),
            Self::OpenCycle { edge } => write!(
                formatter,
                "contour edge ({}, {}, {}) has no matching successor",
                edge.x, edge.y, edge.direction
            ),
            Self::InvalidCycle { edge } => write!(
                formatter,
                "contour edge ({}, {}, {}) enters an already visited cycle",
                edge.x, edge.y, edge.direction
            ),
            Self::DegenerateRing { cycle_id } => write!(
                formatter,
                "contour cycle ({}, {}, {}) has no polygon area",
                cycle_id.x, cycle_id.y, cycle_id.direction
            ),
            Self::ScratchBudgetExceeded {
                required_bytes,
                maximum_bytes,
            } => write!(
                formatter,
                "contour stitching requires {required_bytes} scratch bytes; budget is {maximum_bytes}"
            ),
            Self::ResultBudgetExceeded {
                required_bytes,
                maximum_bytes,
            } => write!(
                formatter,
                "contour result requires {required_bytes} bytes; budget is {maximum_bytes}"
            ),
            Self::BudgetArithmeticOverflow => {
                write!(formatter, "contour memory-budget arithmetic overflowed")
            }
            Self::AreaOverflow { cycle_id } => write!(
                formatter,
                "contour cycle ({}, {}, {}) area exceeds the supported exact range",
                cycle_id.x, cycle_id.y, cycle_id.direction
            ),
            Self::AllocationFailure => write!(formatter, "contour stitching allocation failed"),
        }
    }
}

impl std::error::Error for ContourStitchError {}

/// Collects page-local directed edges and deterministically stitches them into complete rings.
///
/// Pages contribute only edges owned by non-overlapping core pixels. One-pixel halos are an input
/// preparation rule for the page emitter: edges at core pixels must be classified against their
/// true image neighbors. Every aligned page in the configured grid must be submitted, including
/// pages with no edges. This collector validates edge ownership and labels, enforces separate
/// scratch/result payload budgets, and publishes no rings unless the entire collection is valid.
pub struct ContourEdgeStitcher {
    width: u32,
    height: u32,
    page_width: u32,
    page_height: u32,
    pages_x: u32,
    expected_pages: usize,
    received_pages: usize,
    budget: ContourStitchBudget,
    received: Vec<bool>,
    edges: Vec<ContourEdgeRecord>,
}

enum EdgeIndex {
    Sparse(HashMap<ContourEdgeIdentity, usize>),
    Dense {
        bits: Vec<u64>,
        rank: Vec<usize>,
        width: u32,
    },
}

impl EdgeIndex {
    fn dense_from_sorted_valid_edges(
        width: u32,
        height: u32,
        edges: &[ContourEdgeRecord],
    ) -> Result<Self, ContourStitchError> {
        let slots = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(ContourStitchError::BudgetArithmeticOverflow)?;
        let words = usize::try_from(slots.div_ceil(u64::BITS as u64))
            .map_err(|_| ContourStitchError::BudgetArithmeticOverflow)?;
        let mut bits = Vec::new();
        bits.try_reserve_exact(words)
            .map_err(|_| ContourStitchError::AllocationFailure)?;
        bits.resize(words, 0_u64);
        for record in edges {
            let slot = (u64::from(record.edge.y) * u64::from(width) + u64::from(record.edge.x)) * 4
                + u64::from(record.edge.direction);
            let word = usize::try_from(slot / u64::BITS as u64)
                .map_err(|_| ContourStitchError::BudgetArithmeticOverflow)?;
            bits[word] |= 1_u64 << (slot % u64::BITS as u64);
        }
        let mut rank = Vec::new();
        rank.try_reserve_exact(words)
            .map_err(|_| ContourStitchError::AllocationFailure)?;
        let mut prefix = 0_usize;
        for word in &bits {
            rank.push(prefix);
            prefix = prefix
                .checked_add(word.count_ones() as usize)
                .ok_or(ContourStitchError::BudgetArithmeticOverflow)?;
        }
        Ok(Self::Dense { bits, rank, width })
    }

    fn from_sorted_valid_edges(
        width: u32,
        height: u32,
        edges: &[ContourEdgeRecord],
    ) -> Result<Self, ContourStitchError> {
        let sparse_bytes = lookup_sparse_bytes(edges.len())?;
        let dense_bytes = lookup_dense_bytes(width, height);
        if dense_bytes.is_some_and(|bytes| bytes < sparse_bytes) {
            return Self::dense_from_sorted_valid_edges(width, height, edges);
        }
        let mut indices = HashMap::new();
        indices
            .try_reserve(edges.len())
            .map_err(|_| ContourStitchError::AllocationFailure)?;
        for (index, record) in edges.iter().enumerate() {
            indices.insert(record.edge, index);
        }
        Ok(Self::Sparse(indices))
    }

    fn get(&self, edge: ContourEdgeIdentity) -> Option<usize> {
        match self {
            Self::Sparse(indices) => indices.get(&edge).copied(),
            Self::Dense { bits, rank, width } => {
                let slot = (u64::from(edge.y) * u64::from(*width) + u64::from(edge.x)) * 4
                    + u64::from(edge.direction);
                let word_index = usize::try_from(slot / u64::BITS as u64).ok()?;
                let bit_index = slot % u64::BITS as u64;
                let word = *bits.get(word_index)?;
                let mask = 1_u64 << bit_index;
                (word & mask != 0)
                    .then(|| rank[word_index] + (word & (mask - 1)).count_ones() as usize)
            }
        }
    }
}

impl ContourEdgeStitcher {
    /// Creates a stitcher for one image extent and explicit host payload budgets.
    pub fn new(
        width: u32,
        height: u32,
        page_width: u32,
        page_height: u32,
        budget: ContourStitchBudget,
    ) -> Result<Self, ContourStitchError> {
        if width == 0 || height == 0 || page_width == 0 || page_height == 0 {
            return Err(ContourStitchError::InvalidExtent);
        }
        let pages_x = width.div_ceil(page_width);
        let pages_y = height.div_ceil(page_height);
        let expected_pages = u64::from(pages_x)
            .checked_mul(u64::from(pages_y))
            .and_then(|pages| usize::try_from(pages).ok())
            .ok_or(ContourStitchError::BudgetArithmeticOverflow)?;
        let required_scratch = scratch_bytes(width, height, 0, expected_pages)?;
        if required_scratch > budget.scratch_bytes {
            return Err(ContourStitchError::ScratchBudgetExceeded {
                required_bytes: required_scratch,
                maximum_bytes: budget.scratch_bytes,
            });
        }
        let mut received = Vec::<bool>::new();
        received
            .try_reserve_exact(expected_pages)
            .map_err(|_| ContourStitchError::AllocationFailure)?;
        received.resize(expected_pages, false);
        Ok(Self {
            width,
            height,
            page_width,
            page_height,
            pages_x,
            expected_pages,
            received_pages: 0,
            budget,
            received,
            edges: Vec::new(),
        })
    }

    /// Adds one aligned page atomically, rejecting invalid records before retaining any of it.
    ///
    /// `origin` identifies the page's upper-left global pixel. `valid_extent` is the unpadded
    /// core size at that origin and must exactly match the page grid, including final partial
    /// pages. Records must be owned by pixels inside this core.
    pub fn push_page(
        &mut self,
        origin: [u32; 2],
        valid_extent: [u32; 2],
        page: &[ContourEdgeRecord],
    ) -> Result<(), ContourStitchError> {
        let page_index = self.page_index(origin, valid_extent)?;
        if self.received[page_index] {
            return Err(ContourStitchError::DuplicatePage { origin });
        }
        let new_len = self
            .edges
            .len()
            .checked_add(page.len())
            .ok_or(ContourStitchError::BudgetArithmeticOverflow)?;
        let required = scratch_bytes(self.width, self.height, new_len, self.expected_pages)?;
        if required > self.budget.scratch_bytes {
            return Err(ContourStitchError::ScratchBudgetExceeded {
                required_bytes: required,
                maximum_bytes: self.budget.scratch_bytes,
            });
        }
        for record in page {
            if record.edge.x >= self.width
                || record.edge.y >= self.height
                || record.edge.direction > 3
                || record.edge.x < origin[0]
                || record.edge.y < origin[1]
                || record.edge.x - origin[0] >= valid_extent[0]
                || record.edge.y - origin[1] >= valid_extent[1]
            {
                return Err(ContourStitchError::InvalidEdge { edge: record.edge });
            }
            if let Some(label) = record.label
                && (label <= 1 || label == u32::MAX)
            {
                return Err(ContourStitchError::InvalidLabel { label });
            }
        }
        self.edges
            .try_reserve_exact(page.len())
            .map_err(|_| ContourStitchError::AllocationFailure)?;
        self.edges.extend_from_slice(page);
        self.received[page_index] = true;
        self.received_pages += 1;
        Ok(())
    }

    /// Closes cycles and transfers each canonical ring to `consume` in deterministic order.
    ///
    /// The stitcher retains only the current ring while the callback runs. Returning an error
    /// stops traversal immediately and drops all remaining internal state.
    pub fn finish_with<F, E>(mut self, mut consume: F) -> Result<usize, ContourStitchStreamError<E>>
    where
        F: FnMut(StitchedContourRing) -> Result<(), E>,
    {
        let stitch_error = ContourStitchStreamError::Stitch;
        if self.received_pages != self.expected_pages {
            return Err(stitch_error(ContourStitchError::MissingPages {
                expected_pages: self.expected_pages,
                received_pages: self.received_pages,
            }));
        }
        self.edges
            .sort_unstable_by_key(|record| record.edge.row_major_key());
        if let Some(pair) = self
            .edges
            .windows(2)
            .find(|pair| pair[0].edge == pair[1].edge)
        {
            return Err(stitch_error(ContourStitchError::DuplicateEdge {
                edge: pair[0].edge,
            }));
        }
        let required_scratch = scratch_bytes(
            self.width,
            self.height,
            self.edges.len(),
            self.expected_pages,
        )
        .map_err(stitch_error)?;
        if required_scratch > self.budget.scratch_bytes {
            return Err(stitch_error(ContourStitchError::ScratchBudgetExceeded {
                required_bytes: required_scratch,
                maximum_bytes: self.budget.scratch_bytes,
            }));
        }
        let edge_indices = EdgeIndex::from_sorted_valid_edges(self.width, self.height, &self.edges)
            .map_err(stitch_error)?;
        let mut visited = Vec::<bool>::new();
        visited
            .try_reserve_exact(self.edges.len())
            .map_err(|_| stitch_error(ContourStitchError::AllocationFailure))?;
        visited.resize(self.edges.len(), false);

        let mut result_bytes = 0_u64;
        let mut ring_count = 0;
        for start in 0..self.edges.len() {
            if visited[start] {
                continue;
            }
            let cycle_id = self.edges[start].edge;
            let label = self.edges[start].label;
            let ring_header = std::mem::size_of::<StitchedContourRing>() as u64;
            result_bytes = checked_result_size(result_bytes, ring_header, self.budget.result_bytes)
                .map_err(stitch_error)?;
            let mut vertices = Vec::new();
            let mut current = start;
            loop {
                let edge = self.edges[current].edge;
                if visited[current] {
                    return Err(stitch_error(ContourStitchError::InvalidCycle { edge }));
                }
                if self.edges[current].label != label {
                    return Err(stitch_error(ContourStitchError::InvalidCycle { edge }));
                }
                visited[current] = true;
                let next = self
                    .successor(current, &edge_indices)
                    .ok_or_else(|| stitch_error(ContourStitchError::OpenCycle { edge }))?;
                let next_edge = self.edges[next];
                if next_edge.label != label {
                    return Err(stitch_error(ContourStitchError::InvalidCycle {
                        edge: next_edge.edge,
                    }));
                }
                if edge.direction != next_edge.edge.direction {
                    result_bytes = checked_result_size(
                        result_bytes,
                        std::mem::size_of::<StitchedContourPoint>() as u64,
                        self.budget.result_bytes,
                    )
                    .map_err(stitch_error)?;
                    vertices
                        .try_reserve(1)
                        .map_err(|_| stitch_error(ContourStitchError::AllocationFailure))?;
                    vertices.push(edge_start(next_edge.edge));
                }
                if next == start {
                    if edge.direction != next_edge.edge.direction {
                        vertices.rotate_right(1);
                    }
                    break;
                }
                if visited[next] {
                    return Err(stitch_error(ContourStitchError::InvalidCycle {
                        edge: next_edge.edge,
                    }));
                }
                current = next;
            }
            if vertices.len() < 3 {
                return Err(stitch_error(ContourStitchError::DegenerateRing {
                    cycle_id,
                }));
            }
            let signed_area2 = signed_area2(&vertices)
                .ok_or_else(|| stitch_error(ContourStitchError::AreaOverflow { cycle_id }))?;
            if signed_area2 == 0 {
                return Err(stitch_error(ContourStitchError::DegenerateRing {
                    cycle_id,
                }));
            }
            let ring = StitchedContourRing {
                cycle_id,
                vertices,
                signed_area2,
                label,
            };
            consume(ring).map_err(ContourStitchStreamError::Consumer)?;
            ring_count += 1;
        }
        Ok(ring_count)
    }

    /// Closes all cycles and returns canonical rings only when every edge belongs to one valid ring.
    pub fn finish(self) -> Result<Vec<StitchedContourRing>, ContourStitchError> {
        let mut rings = Vec::new();
        self.finish_with(|ring| {
            rings
                .try_reserve(1)
                .map_err(|_| ContourStitchError::AllocationFailure)?;
            rings.push(ring);
            Ok(())
        })
        .map_err(|error| match error {
            ContourStitchStreamError::Stitch(error) | ContourStitchStreamError::Consumer(error) => {
                error
            }
        })?;
        Ok(rings)
    }

    fn page_index(
        &self,
        origin: [u32; 2],
        valid_extent: [u32; 2],
    ) -> Result<usize, ContourStitchError> {
        let invalid = || ContourStitchError::InvalidPage {
            origin,
            valid_extent,
        };
        if origin[0] >= self.width
            || origin[1] >= self.height
            || !origin[0].is_multiple_of(self.page_width)
            || !origin[1].is_multiple_of(self.page_height)
        {
            return Err(invalid());
        }
        let expected_width = self.page_width.min(self.width - origin[0]);
        let expected_height = self.page_height.min(self.height - origin[1]);
        if valid_extent != [expected_width, expected_height] {
            return Err(invalid());
        }
        let page_x = origin[0] / self.page_width;
        let page_y = origin[1] / self.page_height;
        let index = u64::from(page_y)
            .checked_mul(u64::from(self.pages_x))
            .and_then(|row| row.checked_add(u64::from(page_x)))
            .ok_or(ContourStitchError::BudgetArithmeticOverflow)?;
        let index =
            usize::try_from(index).map_err(|_| ContourStitchError::BudgetArithmeticOverflow)?;
        if index >= self.expected_pages {
            return Err(invalid());
        }
        Ok(index)
    }

    fn successor(&self, edge_index: usize, edge_indices: &EdgeIndex) -> Option<usize> {
        let current = self.edges[edge_index];
        let endpoint = edge_end(current.edge);
        let x = endpoint.x;
        let y = endpoint.y;
        let candidates = [
            (x.checked_sub(1), y.checked_sub(1), 2_u8),
            (Some(x), y.checked_sub(1), 3_u8),
            (Some(x), Some(y), 0_u8),
            (x.checked_sub(1), Some(y), 1_u8),
        ];
        let mut best = None;
        let mut best_priority = u8::MAX;
        for (candidate_x, candidate_y, direction) in candidates {
            let (Some(x), Some(y)) = (candidate_x, candidate_y) else {
                continue;
            };
            if x >= self.width || y >= self.height {
                continue;
            }
            let candidate = ContourEdgeIdentity { x, y, direction };
            let Some(index) = edge_indices.get(candidate) else {
                continue;
            };
            if self.edges[index].label != current.label {
                continue;
            }
            let turn = (direction + 4 - current.edge.direction) % 4;
            let priority = match turn {
                1 => 0,
                0 => 1,
                3 => 2,
                _ => 3,
            };
            if priority < best_priority {
                best_priority = priority;
                best = Some(index);
            }
        }
        best
    }
}

fn lookup_sparse_bytes(edge_count: usize) -> Result<u64, ContourStitchError> {
    u64::try_from(edge_count)
        .ok()
        .and_then(|count| {
            count.checked_mul(
                (std::mem::size_of::<ContourEdgeIdentity>() + std::mem::size_of::<usize>()) as u64,
            )
        })
        .ok_or(ContourStitchError::BudgetArithmeticOverflow)
}

fn lookup_dense_bytes(width: u32, height: u32) -> Option<u64> {
    let slots = u64::from(width)
        .checked_mul(u64::from(height))?
        .checked_mul(4)?;
    let words = slots.div_ceil(u64::BITS as u64);
    words.checked_mul((std::mem::size_of::<u64>() + std::mem::size_of::<usize>()) as u64)
}

fn scratch_bytes(
    width: u32,
    height: u32,
    edge_count: usize,
    page_count: usize,
) -> Result<u64, ContourStitchError> {
    let records = u64::try_from(edge_count)
        .ok()
        .and_then(|count| count.checked_mul(std::mem::size_of::<ContourEdgeRecord>() as u64))
        .ok_or(ContourStitchError::BudgetArithmeticOverflow)?;
    let visited_bytes = u64::try_from(edge_count)
        .ok()
        .and_then(|count| count.checked_mul(std::mem::size_of::<bool>() as u64))
        .ok_or(ContourStitchError::BudgetArithmeticOverflow)?;
    let sparse_lookup_bytes = lookup_sparse_bytes(edge_count)?;
    let lookup_bytes = lookup_dense_bytes(width, height)
        .map(|dense| dense.min(sparse_lookup_bytes))
        .unwrap_or(sparse_lookup_bytes);
    let page_coverage_bytes = u64::try_from(page_count)
        .ok()
        .and_then(|count| count.checked_mul(std::mem::size_of::<bool>() as u64))
        .ok_or(ContourStitchError::BudgetArithmeticOverflow)?;
    records
        .checked_add(visited_bytes)
        .and_then(|bytes| bytes.checked_add(lookup_bytes))
        .and_then(|bytes| bytes.checked_add(page_coverage_bytes))
        .ok_or(ContourStitchError::BudgetArithmeticOverflow)
}

fn checked_result_size(
    current: u64,
    additional: u64,
    maximum: u64,
) -> Result<u64, ContourStitchError> {
    let required = current
        .checked_add(additional)
        .ok_or(ContourStitchError::BudgetArithmeticOverflow)?;
    if required > maximum {
        return Err(ContourStitchError::ResultBudgetExceeded {
            required_bytes: required,
            maximum_bytes: maximum,
        });
    }
    Ok(required)
}

fn edge_start(edge: ContourEdgeIdentity) -> StitchedContourPoint {
    match edge.direction {
        0 => StitchedContourPoint {
            x: edge.x,
            y: edge.y,
        },
        1 => StitchedContourPoint {
            x: edge.x + 1,
            y: edge.y,
        },
        2 => StitchedContourPoint {
            x: edge.x + 1,
            y: edge.y + 1,
        },
        _ => StitchedContourPoint {
            x: edge.x,
            y: edge.y + 1,
        },
    }
}

fn edge_end(edge: ContourEdgeIdentity) -> StitchedContourPoint {
    match edge.direction {
        0 => StitchedContourPoint {
            x: edge.x + 1,
            y: edge.y,
        },
        1 => StitchedContourPoint {
            x: edge.x + 1,
            y: edge.y + 1,
        },
        2 => StitchedContourPoint {
            x: edge.x,
            y: edge.y + 1,
        },
        _ => StitchedContourPoint {
            x: edge.x,
            y: edge.y,
        },
    }
}

fn signed_area2(vertices: &[StitchedContourPoint]) -> Option<i128> {
    let mut area = 0_i128;
    for (left, right) in vertices
        .iter()
        .zip(vertices.iter().cycle().skip(1))
        .take(vertices.len())
    {
        let left_cross = i128::from(left.x).checked_mul(i128::from(right.y))?;
        let right_cross = i128::from(right.x).checked_mul(i128::from(left.y))?;
        area = area.checked_add(left_cross.checked_sub(right_cross)?)?;
    }
    Some(area)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_edge_index_returns_row_major_positions_and_absence() {
        let records = [edge(0, 0, 0), edge(0, 0, 2), edge(1, 0, 1), edge(1, 1, 3)];
        let index = EdgeIndex::dense_from_sorted_valid_edges(2, 2, &records).unwrap();
        assert_eq!(
            index.get(ContourEdgeIdentity {
                x: 0,
                y: 0,
                direction: 0
            }),
            Some(0)
        );
        assert_eq!(
            index.get(ContourEdgeIdentity {
                x: 0,
                y: 0,
                direction: 1
            }),
            None
        );
        assert_eq!(
            index.get(ContourEdgeIdentity {
                x: 0,
                y: 0,
                direction: 2
            }),
            Some(1)
        );
        assert_eq!(
            index.get(ContourEdgeIdentity {
                x: 1,
                y: 0,
                direction: 1
            }),
            Some(2)
        );
        assert_eq!(
            index.get(ContourEdgeIdentity {
                x: 1,
                y: 1,
                direction: 3
            }),
            Some(3)
        );
    }

    #[test]
    fn dense_edge_index_accumulates_rank_across_word_boundaries() {
        let records = [
            edge(15, 0, 3),
            edge(16, 0, 0),
            edge(31, 0, 3),
            edge(0, 1, 0),
        ];
        let index = EdgeIndex::dense_from_sorted_valid_edges(32, 2, &records).unwrap();
        for (expected, record) in records.iter().enumerate() {
            assert_eq!(index.get(record.edge), Some(expected));
        }
        assert_eq!(
            index.get(ContourEdgeIdentity {
                x: 1,
                y: 1,
                direction: 0
            }),
            None
        );
    }

    #[test]
    fn dense_stitching_preserves_seam_cycles_across_rank_words() {
        let width = 32;
        let height = 2;
        let foreground = (0..width * height)
            .map(|index| index == 15 || index == width + 16)
            .collect::<Vec<_>>();
        let records = exposed_edges(width, height, &foreground);
        let mut stitcher = ContourEdgeStitcher::new(
            width,
            height,
            16,
            height,
            ContourStitchBudget {
                scratch_bytes: 1 << 20,
                result_bytes: 1 << 20,
            },
        )
        .unwrap();
        stitcher
            .push_page([16, 0], [16, height], &records[4..])
            .unwrap();
        stitcher
            .push_page([0, 0], [16, height], &records[..4])
            .unwrap();
        let rings = stitcher.finish().unwrap();

        assert_eq!(rings.len(), 2);
        assert_eq!(
            rings[0].cycle_id,
            ContourEdgeIdentity {
                x: 15,
                y: 0,
                direction: 0
            }
        );
        assert_eq!(
            rings[1].cycle_id,
            ContourEdgeIdentity {
                x: 16,
                y: 1,
                direction: 0
            }
        );
        assert!(
            rings
                .iter()
                .all(|ring| ring.signed_area2 == 2 && ring.vertices.len() == 4)
        );
    }

    #[test]
    fn edge_index_selects_the_smaller_representation() {
        let sparse = [edge(0, 0, 0)];
        assert!(matches!(
            EdgeIndex::from_sorted_valid_edges(4096, 2160, &sparse),
            Ok(EdgeIndex::Sparse(_))
        ));

        let dense = (0..2)
            .flat_map(|y| {
                (0..2).flat_map(move |x| (0..4).map(move |direction| edge(x, y, direction)))
            })
            .collect::<Vec<_>>();
        assert!(matches!(
            EdgeIndex::from_sorted_valid_edges(2, 2, &dense),
            Ok(EdgeIndex::Dense { .. })
        ));
    }

    fn stitcher(width: u32, height: u32) -> ContourEdgeStitcher {
        ContourEdgeStitcher::new(
            width,
            height,
            width,
            height,
            ContourStitchBudget {
                scratch_bytes: 1 << 20,
                result_bytes: 1 << 20,
            },
        )
        .unwrap()
    }

    fn push_whole_page(
        stitcher: &mut ContourEdgeStitcher,
        width: u32,
        height: u32,
        records: &[ContourEdgeRecord],
    ) -> Result<(), ContourStitchError> {
        stitcher.push_page([0, 0], [width, height], records)
    }

    fn edge(x: u32, y: u32, direction: u8) -> ContourEdgeRecord {
        ContourEdgeRecord {
            edge: ContourEdgeIdentity { x, y, direction },
            label: None,
        }
    }

    fn exposed_edges(width: u32, height: u32, foreground: &[bool]) -> Vec<ContourEdgeRecord> {
        let mut edges = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let pixel = (y * width + x) as usize;
                if !foreground[pixel] {
                    continue;
                }
                for (direction, neighbor) in [
                    (0, y.checked_sub(1).map(|neighbor_y| (x, neighbor_y))),
                    (1, (x + 1 < width).then_some((x + 1, y))),
                    (2, (y + 1 < height).then_some((x, y + 1))),
                    (3, x.checked_sub(1).map(|neighbor_x| (neighbor_x, y))),
                ] {
                    let is_exposed = neighbor.is_none_or(|(neighbor_x, neighbor_y)| {
                        !foreground[(neighbor_y * width + neighbor_x) as usize]
                    });
                    if is_exposed {
                        edges.push(edge(x, y, direction));
                    }
                }
            }
        }
        edges
    }

    #[test]
    fn stitches_a_ring_across_page_seam_with_canonical_anchor_and_exact_area() {
        let mut stitcher = ContourEdgeStitcher::new(
            2,
            1,
            1,
            1,
            ContourStitchBudget {
                scratch_bytes: 1 << 20,
                result_bytes: 1 << 20,
            },
        )
        .unwrap();
        stitcher
            .push_page(
                [0, 0],
                [1, 1],
                &[edge(0, 0, 2), edge(0, 0, 0), edge(0, 0, 3)],
            )
            .unwrap();
        stitcher
            .push_page(
                [1, 0],
                [1, 1],
                &[edge(1, 0, 0), edge(1, 0, 1), edge(1, 0, 2)],
            )
            .unwrap();
        let rings = stitcher.finish().unwrap();
        assert_eq!(rings.len(), 1);
        assert_eq!(
            rings[0].cycle_id,
            ContourEdgeIdentity {
                x: 0,
                y: 0,
                direction: 0
            }
        );
        assert_eq!(
            rings[0].vertices.as_slice(),
            &[
                StitchedContourPoint { x: 0, y: 0 },
                StitchedContourPoint { x: 2, y: 0 },
                StitchedContourPoint { x: 2, y: 1 },
                StitchedContourPoint { x: 0, y: 1 },
            ]
        );
        assert_eq!(rings[0].signed_area2, 4);
    }

    #[test]
    fn diagonal_cells_remain_two_distinct_cycles() {
        let mut stitcher = stitcher(2, 2);
        push_whole_page(
            &mut stitcher,
            2,
            2,
            &[
                edge(0, 0, 0),
                edge(0, 0, 1),
                edge(0, 0, 2),
                edge(0, 0, 3),
                edge(1, 1, 0),
                edge(1, 1, 1),
                edge(1, 1, 2),
                edge(1, 1, 3),
            ],
        )
        .unwrap();
        let rings = stitcher.finish().unwrap();
        assert_eq!(rings.len(), 2);
        assert_eq!(
            rings[0].cycle_id,
            ContourEdgeIdentity {
                x: 0,
                y: 0,
                direction: 0
            }
        );
        assert_eq!(
            rings[1].cycle_id,
            ContourEdgeIdentity {
                x: 1,
                y: 1,
                direction: 0
            }
        );
        assert!(rings.iter().all(|ring| ring.vertices.len() == 4));
    }

    #[test]
    fn ring_with_a_hole_preserves_opposite_winding_and_area() {
        let foreground = [true, true, true, true, false, true, true, true, true];
        let mut stitcher = stitcher(3, 3);
        push_whole_page(&mut stitcher, 3, 3, &exposed_edges(3, 3, &foreground)).unwrap();
        let rings = stitcher.finish().unwrap();
        assert_eq!(rings.len(), 2);
        assert_eq!(rings[0].signed_area2, 18);
        assert_eq!(rings[1].signed_area2, -2);
    }

    #[test]
    fn labels_prevent_stitching_across_adjacent_regions() {
        let mut stitcher = stitcher(2, 1);
        let mut records = Vec::new();
        for x in 0..2 {
            for direction in 0..4 {
                records.push(ContourEdgeRecord {
                    edge: ContourEdgeIdentity { x, y: 0, direction },
                    label: Some(x + 2),
                });
            }
        }
        push_whole_page(&mut stitcher, 2, 1, &records).unwrap();
        let rings = stitcher.finish().unwrap();
        assert_eq!(rings.len(), 2);
        assert_eq!(rings[0].label, Some(2));
        assert_eq!(rings[1].label, Some(3));
    }

    #[test]
    fn scratch_estimate_accounts_for_byte_per_entry_bool_vectors() {
        let expected = 4 * std::mem::size_of::<ContourEdgeRecord>() as u64
            + 4 * std::mem::size_of::<bool>() as u64
            + 9 * std::mem::size_of::<bool>() as u64
            + lookup_dense_bytes(1, 1)
                .unwrap()
                .min(lookup_sparse_bytes(4).unwrap());

        // This estimates live logical element payloads; allocator capacity/slack and HashMap
        // buckets are separate overhead and are not represented as physical-memory guarantees.
        assert_eq!(scratch_bytes(1, 1, 4, 9).unwrap(), expected);
    }

    #[test]
    fn dense_scratch_budget_admits_exact_estimate_and_rejects_one_byte_less() {
        let records = (0..2)
            .flat_map(|y| {
                (0..2).flat_map(move |x| (0..4).map(move |direction| edge(x, y, direction)))
            })
            .collect::<Vec<_>>();
        let required = scratch_bytes(2, 2, records.len(), 1).unwrap();
        let mut exact = ContourEdgeStitcher::new(
            2,
            2,
            2,
            2,
            ContourStitchBudget {
                scratch_bytes: required,
                result_bytes: 1 << 20,
            },
        )
        .unwrap();
        exact.push_page([0, 0], [2, 2], &records).unwrap();

        let mut short = ContourEdgeStitcher::new(
            2,
            2,
            2,
            2,
            ContourStitchBudget {
                scratch_bytes: required - 1,
                result_bytes: 1 << 20,
            },
        )
        .unwrap();
        assert!(matches!(
            short.push_page([0, 0], [2, 2], &records),
            Err(ContourStitchError::ScratchBudgetExceeded { required_bytes, .. })
                if required_bytes == required
        ));
    }

    #[test]
    fn page_admission_is_transactional_on_invalid_edge_and_budget() {
        let mut invalid_page_stitcher = stitcher(1, 1);
        assert!(matches!(
            invalid_page_stitcher.push_page([0, 0], [1, 1], &[edge(1, 0, 0)]),
            Err(ContourStitchError::InvalidEdge { .. })
        ));
        invalid_page_stitcher
            .push_page([0, 0], [1, 1], &[])
            .unwrap();
        assert!(invalid_page_stitcher.finish().unwrap().is_empty());

        let mut budgeted_stitcher = ContourEdgeStitcher::new(
            1,
            1,
            1,
            1,
            ContourStitchBudget {
                scratch_bytes: 25,
                result_bytes: 0,
            },
        )
        .unwrap();
        assert!(matches!(
            budgeted_stitcher.push_page([0, 0], [1, 1], &[edge(0, 0, 0), edge(0, 0, 1)]),
            Err(ContourStitchError::ScratchBudgetExceeded { .. })
        ));
        assert!(matches!(
            budgeted_stitcher.finish(),
            Err(ContourStitchError::MissingPages {
                expected_pages: 1,
                received_pages: 0
            })
        ));
    }

    #[test]
    fn duplicate_edges_and_open_chains_return_typed_errors() {
        let mut duplicate = stitcher(1, 1);
        push_whole_page(&mut duplicate, 1, 1, &[edge(0, 0, 0), edge(0, 0, 0)]).unwrap();
        assert!(matches!(
            duplicate.finish(),
            Err(ContourStitchError::DuplicateEdge { .. })
        ));

        let mut open = stitcher(1, 1);
        push_whole_page(&mut open, 1, 1, &[edge(0, 0, 0)]).unwrap();
        assert!(matches!(
            open.finish(),
            Err(ContourStitchError::OpenCycle { .. })
        ));
    }

    #[test]
    fn coordinate_identity_stitches_at_large_dimensions_without_flattening() {
        let extent = u32::MAX;
        let mut stitcher = stitcher(extent, extent);
        let x = extent - 1;
        let y = extent - 1;
        push_whole_page(
            &mut stitcher,
            extent,
            extent,
            &[edge(x, y, 0), edge(x, y, 1), edge(x, y, 2), edge(x, y, 3)],
        )
        .unwrap();
        let rings = stitcher.finish().unwrap();
        assert_eq!(rings.len(), 1);
        assert_eq!(rings[0].signed_area2, 2);
        assert_eq!(
            rings[0].cycle_id,
            ContourEdgeIdentity { x, y, direction: 0 }
        );
    }

    #[test]
    fn finish_with_streams_canonical_rings_and_stops_on_consumer_failure() {
        let mut first_stitcher = stitcher(3, 1);
        let edges = [
            edge(0, 0, 0),
            edge(0, 0, 1),
            edge(0, 0, 2),
            edge(0, 0, 3),
            edge(2, 0, 0),
            edge(2, 0, 1),
            edge(2, 0, 2),
            edge(2, 0, 3),
        ];
        push_whole_page(&mut first_stitcher, 3, 1, &edges).unwrap();
        let mut emitted = Vec::new();
        let count = first_stitcher
            .finish_with(|ring| {
                emitted.push(ring.cycle_id);
                Ok::<(), ()>(())
            })
            .unwrap();
        assert_eq!(count, 2);
        assert_eq!(emitted, [edges[0].edge, edges[4].edge]);

        let mut second_stitcher = stitcher(3, 1);
        push_whole_page(&mut second_stitcher, 3, 1, &edges).unwrap();
        let mut calls = 0;
        let error = second_stitcher
            .finish_with(|_| {
                calls += 1;
                Err("sink failed")
            })
            .unwrap_err();
        assert_eq!(error, ContourStitchStreamError::Consumer("sink failed"));
        assert_eq!(calls, 1);
    }

    #[test]
    fn result_budget_rejects_without_returning_partial_rings() {
        let mut stitcher = ContourEdgeStitcher::new(
            1,
            1,
            1,
            1,
            ContourStitchBudget {
                scratch_bytes: 1 << 20,
                result_bytes: 0,
            },
        )
        .unwrap();
        push_whole_page(
            &mut stitcher,
            1,
            1,
            &[edge(0, 0, 0), edge(0, 0, 1), edge(0, 0, 2), edge(0, 0, 3)],
        )
        .unwrap();
        assert!(matches!(
            stitcher.finish(),
            Err(ContourStitchError::ResultBudgetExceeded { .. })
        ));
    }

    #[test]
    fn empty_mask_requires_every_page_before_success() {
        let budget = ContourStitchBudget {
            scratch_bytes: 1 << 20,
            result_bytes: 1 << 20,
        };
        let mut incomplete = ContourEdgeStitcher::new(3, 2, 2, 1, budget).unwrap();
        incomplete.push_page([0, 0], [2, 1], &[]).unwrap();
        incomplete.push_page([2, 0], [1, 1], &[]).unwrap();
        incomplete.push_page([0, 1], [2, 1], &[]).unwrap();
        assert!(matches!(
            incomplete.finish(),
            Err(ContourStitchError::MissingPages {
                expected_pages: 4,
                received_pages: 3
            })
        ));

        let mut complete = ContourEdgeStitcher::new(3, 2, 2, 1, budget).unwrap();
        complete.push_page([0, 0], [2, 1], &[]).unwrap();
        complete.push_page([2, 0], [1, 1], &[]).unwrap();
        complete.push_page([0, 1], [2, 1], &[]).unwrap();
        complete.push_page([2, 1], [1, 1], &[]).unwrap();
        assert!(complete.finish().unwrap().is_empty());
    }

    #[test]
    fn page_grid_rejects_misaligned_extent_and_duplicate_page() {
        let mut stitcher = ContourEdgeStitcher::new(
            3,
            2,
            2,
            1,
            ContourStitchBudget {
                scratch_bytes: 1 << 20,
                result_bytes: 1 << 20,
            },
        )
        .unwrap();
        assert!(matches!(
            stitcher.push_page([1, 0], [2, 1], &[]),
            Err(ContourStitchError::InvalidPage { .. })
        ));
        assert!(matches!(
            stitcher.push_page([2, 0], [2, 1], &[]),
            Err(ContourStitchError::InvalidPage { .. })
        ));
        assert!(matches!(
            stitcher.push_page([0, 0], [2, 1], &[edge(2, 0, 0)]),
            Err(ContourStitchError::InvalidEdge { .. })
        ));
        stitcher.push_page([0, 0], [2, 1], &[]).unwrap();
        assert!(matches!(
            stitcher.push_page([0, 0], [2, 1], &[]),
            Err(ContourStitchError::DuplicatePage { .. })
        ));
        stitcher.push_page([2, 0], [1, 1], &[]).unwrap();
        stitcher.push_page([0, 1], [2, 1], &[]).unwrap();
        stitcher.push_page([2, 1], [1, 1], &[]).unwrap();
        assert!(stitcher.finish().unwrap().is_empty());
    }
}
