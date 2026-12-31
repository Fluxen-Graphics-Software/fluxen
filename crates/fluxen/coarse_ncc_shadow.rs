//! Bounded experimental coarse NCC graph. It does not publish track observations.

use std::{collections::HashSet, fmt, ops::Range};

use fluxen_gpu::{
    Access, BufferBinding, BufferComputePass, BufferDesc, BufferId, BufferUsage, GraphError,
    RenderGraph, RenderPlan, ShaderId,
};

const SIDE: u32 = 11;
const MAX_REFERENCES: usize = 12;
const MAX_PER_REFERENCE: usize = 33 * 33;
const MAX_CANDIDATES: usize = MAX_REFERENCES * MAX_PER_REFERENCE;
const WORKGROUP: u32 = 32;
const OUTPUT_WORDS: usize = 4;
pub(super) const JOB_WORDS: usize = 6;
const SHADER: &str = include_str!("coarse_ncc_shadow.wgsl");

/// A row-major, 11 × 11 template already sampled by the caller.
#[derive(Clone, Copy, Debug)]
pub struct CoarseReference<'a> {
    /// Nonzero batch-unique reference ID returned with every score.
    pub id: u32,
    /// Scalar luminance in [0, 1].
    pub samples: &'a [f32; 121],
}

/// An integral coarse candidate in input order.
#[derive(Clone, Copy, Debug)]
pub struct CoarseCandidate {
    /// Zero-based index into the batch reference list.
    pub reference: usize,
    /// Caller identity, unique per reference.
    pub ordinal: u32,
    /// Top-left [x, y] sample index in the current plane.
    pub origin: [u32; 2],
}

/// Approximate coefficient or a patch rejected by the shader energy floor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CoarseNcc {
    /// Valid approximate binary32 NCC in [-1, 1].
    Scored(f32),
    /// One or both patches had centered energy at or below the shader floor.
    Textureless,
}

/// One diagnostic result, preserving the submission order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoarseNccRow {
    /// Reference ID from the input.
    pub reference_id: u32,
    /// Candidate ordinal from the input.
    pub ordinal: u32,
    /// Diagnostic score state.
    pub score: CoarseNcc,
}

/// Reasons the experimental scorer rejects a batch or a readback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoarseNccError {
    /// The plane must be at least 11 × 11 and at most 640 × 480.
    Extent,
    /// The plane does not contain exactly width × height samples.
    PlaneLength,
    /// The reference count lies outside 1 through 12.
    ReferenceCount,
    /// The candidate count lies outside 1 through 13,068.
    CandidateCount,
    /// A reference ID is zero or repeated.
    ReferenceId {
        /// Zero-based reference index.
        index: usize,
    },
    /// The reference has more than 1,089 candidates.
    ReferenceWork {
        /// Zero-based reference index.
        index: usize,
    },
    /// A reference index, support rectangle, or candidate ordinal is invalid.
    Candidate {
        /// Zero-based candidate index.
        index: usize,
    },
    /// A current sample is nonfinite or outside [0, 1].
    CurrentSample {
        /// Row-major sample index.
        index: usize,
    },
    /// A reference sample is nonfinite or outside [0, 1].
    ReferenceSample {
        /// Zero-based reference index.
        reference: usize,
        /// Row-major sample index.
        sample: usize,
    },
    /// The graph rejected the declared buffers or passes.
    Graph(GraphError),
    /// The readback did not contain exactly four words per admitted candidate.
    ReadbackLength,
    /// The readback contains unexpected identity, status, or score data.
    ReadbackRow {
        /// Zero-based output row index.
        index: usize,
    },
}

impl fmt::Display for CoarseNccError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Extent => write!(
                formatter,
                "current plane extent is outside 11 × 11 through 640 × 480"
            ),
            Self::PlaneLength => {
                write!(formatter, "current plane length does not match its extent")
            }
            Self::ReferenceCount => write!(formatter, "expected 1 through 12 reference patches"),
            Self::CandidateCount => write!(formatter, "expected 1 through 13,068 candidates"),
            Self::ReferenceId { index } => {
                write!(formatter, "reference {index} has a zero or repeated ID")
            }
            Self::ReferenceWork { index } => write!(
                formatter,
                "reference {index} has more than 1,089 candidates"
            ),
            Self::Candidate { index } => write!(
                formatter,
                "candidate {index} has an invalid reference, origin, or repeated ordinal"
            ),
            Self::CurrentSample { index } => {
                write!(formatter, "current sample {index} is outside finite [0, 1]")
            }
            Self::ReferenceSample { reference, sample } => write!(
                formatter,
                "reference {reference} sample {sample} is outside finite [0, 1]"
            ),
            Self::Graph(error) => fmt::Display::fmt(error, formatter),
            Self::ReadbackLength => write!(formatter, "coarse score readback has the wrong length"),
            Self::ReadbackRow { index } => write!(
                formatter,
                "coarse score row {index} has invalid identity or data"
            ),
        }
    }
}

impl std::error::Error for CoarseNccError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GraphError> for CoarseNccError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

/// A self-contained storage-buffer score plan for one current scalar plane.
///
/// Enable `internal-candidate-tests` to use this experimental API. It requires
/// an executor with WGSL storage-buffer compute and buffer readback. The score
/// has no guarantee of binary64 tracker equivalence. Match selection, subpixel
/// refinement, reciprocal checking, and shot lifecycle belong to the tracker.
pub struct CoarseNccBatch {
    plan: RenderPlan,
    output: BufferId,
    identities: Vec<[u32; 2]>,
}

impl CoarseNccBatch {
    /// Creates a validated score plan. The caller submits it through a backend.
    ///
    /// Bounds are 11–640 by 11–480, 1–12 templates, and at most 1,089 jobs per
    /// template and 13,068 jobs total. All samples must be within finite [0, 1].
    /// Each job must fit the raster. Repeated ordinals for one template are
    /// rejected. The output has one row per job in the exact submitted order.
    ///
    /// # Errors
    ///
    /// Returns a typed admission failure before building a graph, or a graph
    /// error if the declared passes cannot be compiled.
    pub fn prepare(
        extent: [u32; 2],
        current: &[f32],
        references: &[CoarseReference<'_>],
        candidates: &[CoarseCandidate],
    ) -> Result<Self, CoarseNccError> {
        let ids = validate_layout(
            extent,
            current.len(),
            references.iter().map(|r| r.id),
            candidates,
        )?;
        if let Some(index) = current
            .iter()
            .position(|value| !(0.0..=1.0).contains(value))
        {
            return Err(CoarseNccError::CurrentSample { index });
        }
        for (index, reference) in references.iter().enumerate() {
            if let Some(sample) = reference
                .samples
                .iter()
                .position(|value| !(0.0..=1.0).contains(value))
            {
                return Err(CoarseNccError::ReferenceSample {
                    reference: index,
                    sample,
                });
            }
        }

        let current_bytes = current
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let reference_bytes = references
            .iter()
            .flat_map(|item| item.samples.iter())
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let CoarsePlan {
            plan,
            output,
            identities,
        } = build_plan(
            extent[0],
            current_bytes,
            reference_bytes,
            &ids,
            candidates,
            CoarseKernel {
                id: "motionforge.tracking.coarse-ncc-shadow",
                label: "Coarse NCC shadow",
                wgsl: SHADER,
                output_words: OUTPUT_WORDS,
            },
        )?;
        Ok(Self {
            plan,
            output,
            identities,
        })
    }

    /// The compiled graph including uploads and one storage compute pass.
    pub fn plan(&self) -> &RenderPlan {
        &self.plan
    }

    /// The logical output resource in the compiled graph.
    pub fn output(&self) -> BufferId {
        self.output
    }

    /// The complete required readback byte range.
    pub fn output_range(&self) -> Range<u64> {
        0..(self.identities.len() * OUTPUT_WORDS * 4) as u64
    }

    /// Validates and decodes the backend's uint32 readback in original job order.
    ///
    /// # Errors
    ///
    /// Rejects an incorrect length, changed or reordered identities, unknown
    /// status, or an out-of-range or nonfinite score.
    pub fn decode_words(&self, words: &[u32]) -> Result<Vec<CoarseNccRow>, CoarseNccError> {
        if words.len() != self.identities.len() * OUTPUT_WORDS {
            return Err(CoarseNccError::ReadbackLength);
        }
        words
            .as_chunks::<OUTPUT_WORDS>()
            .0
            .iter()
            .zip(&self.identities)
            .enumerate()
            .map(|(index, (row, &[reference_id, ordinal]))| {
                if row[..2] != [reference_id, ordinal] {
                    return Err(CoarseNccError::ReadbackRow { index });
                }
                let value = f32::from_bits(row[3]);
                let score = match row[2] {
                    0 if row[3] == 0 => CoarseNcc::Textureless,
                    1 if (-1.0..=1.0).contains(&value) => CoarseNcc::Scored(value),
                    _ => return Err(CoarseNccError::ReadbackRow { index }),
                };
                Ok(CoarseNccRow {
                    reference_id,
                    ordinal,
                    score,
                })
            })
            .collect()
    }
}

pub(super) enum CoarseLayoutError {
    Extent,
    PlaneLength,
    ReferenceCount,
    CandidateCount,
    ReferenceId { index: usize },
    ReferenceWork { index: usize },
    Candidate { index: usize },
}

pub(super) fn validate_layout(
    [width, height]: [u32; 2],
    plane_len: usize,
    reference_ids: impl ExactSizeIterator<Item = u32>,
    candidates: &[CoarseCandidate],
) -> Result<Vec<u32>, CoarseLayoutError> {
    if !(SIDE..=640).contains(&width) || !(SIDE..=480).contains(&height) {
        return Err(CoarseLayoutError::Extent);
    }
    if plane_len != (width * height) as usize {
        return Err(CoarseLayoutError::PlaneLength);
    }
    if !(1..=MAX_REFERENCES).contains(&reference_ids.len()) {
        return Err(CoarseLayoutError::ReferenceCount);
    }
    if !(1..=MAX_CANDIDATES).contains(&candidates.len()) {
        return Err(CoarseLayoutError::CandidateCount);
    }

    let reference_ids: Vec<_> = reference_ids.collect();
    let mut ids = HashSet::with_capacity(reference_ids.len());
    for (index, &id) in reference_ids.iter().enumerate() {
        if id == 0 || !ids.insert(id) {
            return Err(CoarseLayoutError::ReferenceId { index });
        }
    }
    let mut seen = HashSet::with_capacity(candidates.len());
    let mut counts = [0; MAX_REFERENCES];
    for (index, candidate) in candidates.iter().enumerate() {
        let [x, y] = candidate.origin;
        if candidate.reference >= reference_ids.len()
            || x > width - SIDE
            || y > height - SIDE
            || !seen.insert((candidate.reference, candidate.ordinal))
        {
            return Err(CoarseLayoutError::Candidate { index });
        }
        counts[candidate.reference] += 1;
        if counts[candidate.reference] > MAX_PER_REFERENCE {
            return Err(CoarseLayoutError::ReferenceWork {
                index: candidate.reference,
            });
        }
    }
    Ok(reference_ids)
}

impl From<CoarseLayoutError> for CoarseNccError {
    fn from(error: CoarseLayoutError) -> Self {
        match error {
            CoarseLayoutError::Extent => Self::Extent,
            CoarseLayoutError::PlaneLength => Self::PlaneLength,
            CoarseLayoutError::ReferenceCount => Self::ReferenceCount,
            CoarseLayoutError::CandidateCount => Self::CandidateCount,
            CoarseLayoutError::ReferenceId { index } => Self::ReferenceId { index },
            CoarseLayoutError::ReferenceWork { index } => Self::ReferenceWork { index },
            CoarseLayoutError::Candidate { index } => Self::Candidate { index },
        }
    }
}

pub(super) struct CoarseKernel {
    pub(super) id: &'static str,
    pub(super) label: &'static str,
    pub(super) wgsl: &'static str,
    pub(super) output_words: usize,
}

pub(super) struct CoarsePlan {
    pub(super) plan: RenderPlan,
    pub(super) output: BufferId,
    pub(super) identities: Vec<[u32; 2]>,
}

pub(super) fn build_plan(
    width: u32,
    current_bytes: Vec<u8>,
    reference_bytes: Vec<u8>,
    reference_ids: &[u32],
    candidates: &[CoarseCandidate],
    kernel: CoarseKernel,
) -> Result<CoarsePlan, GraphError> {
    let mut graph = RenderGraph::new();
    let mut job_bytes = Vec::with_capacity(candidates.len() * JOB_WORDS * 4);
    let mut identities = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let [x, y] = candidate.origin;
        let id = reference_ids[candidate.reference];
        for word in [
            width,
            x,
            y,
            candidate.reference as u32,
            id,
            candidate.ordinal,
        ] {
            job_bytes.extend_from_slice(&word.to_le_bytes());
        }
        identities.push([id, candidate.ordinal]);
    }
    let current = upload(&mut graph, current_bytes)?;
    let references = upload(&mut graph, reference_bytes)?;
    let jobs = upload(&mut graph, job_bytes)?;
    let output = graph.create_buffer(BufferDesc::new(
        (candidates.len() * kernel.output_words * 4) as u64,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    ))?;
    let shader = ShaderId::new(kernel.id);
    graph.register_wgsl(shader.clone(), kernel.wgsl)?;
    graph.add_buffer_compute_pass(BufferComputePass {
        label: kernel.label.into(),
        shader,
        reads: vec![current, references, jobs],
        writes: vec![output],
        bindings: vec![
            BufferBinding::storage(0, current, Access::Read),
            BufferBinding::storage(1, references, Access::Read),
            BufferBinding::storage(2, jobs, Access::Read),
            BufferBinding::storage(3, output, Access::Write),
        ],
        workgroups: [(candidates.len() as u32).div_ceil(WORKGROUP), 1, 1],
        parameters: Vec::new(),
    })?;
    Ok(CoarsePlan {
        plan: graph.finish()?,
        output,
        identities,
    })
}

fn upload(graph: &mut RenderGraph, bytes: Vec<u8>) -> Result<BufferId, GraphError> {
    let buffer = graph.create_buffer(BufferDesc::new(
        bytes.len() as u64,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    ))?;
    graph.add_buffer_upload(buffer, bytes)?;
    Ok(buffer)
}
