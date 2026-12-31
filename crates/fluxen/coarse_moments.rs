//! Integer moment diagnostics for bounded integral tracking candidates.

use std::{fmt, ops::Range};

use fluxen_gpu::{BufferId, GraphError, RenderPlan};

use crate::{
    AllocationError, MemoryBudget,
    coarse_ncc_shadow::{
        CoarseCandidate, CoarseKernel, CoarseLayoutError, CoarsePlan, JOB_WORDS, build_plan,
        validate_layout,
    },
};

const OUTPUT_WORDS: usize = 5;
const MAX_SAMPLE: u32 = 4095;
const MAX_SUM: u32 = 121 * MAX_SAMPLE;
const MAX_PRODUCT: u32 = MAX_SUM * MAX_SAMPLE;
const SHADER: &str = include_str!("coarse_moments.wgsl");

/// A caller-supplied row-major 11 × 11 reference template.
#[derive(Clone, Copy, Debug)]
pub struct CoarseMomentsReference<'a> {
    /// Nonzero batch-unique reference identity.
    pub id: u32,
    /// Unpacked unsigned 12-bit samples stored in u32 words.
    pub samples: &'a [u32; 121],
}

/// Exact raw moments for one candidate in submission order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoarseMomentsRow {
    /// Reference identity of the candidate.
    pub reference_id: u32,
    /// Caller ordinal unique within this reference.
    pub ordinal: u32,
    /// Sum of current candidate samples.
    pub sum: u32,
    /// Sum of squared current candidate samples.
    pub sum_squared: u32,
    /// Sum of pairwise reference and current sample products.
    pub product_sum: u32,
}

/// Reasons the experimental moment batch rejects a batch or a readback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoarseMomentsError {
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
    /// A current sample is outside [0, 4095].
    CurrentSample {
        /// Row-major sample index.
        index: usize,
    },
    /// A reference sample is outside [0, 4095].
    ReferenceSample {
        /// Zero-based reference index.
        reference: usize,
        /// Row-major sample index.
        sample: usize,
    },
    /// The graph rejected the declared buffers or passes.
    Graph(GraphError),
    /// The declared payload exceeds the caller's budget.
    Budget(AllocationError),
    /// Checked payload size arithmetic overflowed.
    SizeOverflow,
    /// The readback did not contain exactly five words per admitted candidate.
    ReadbackLength,
    /// The readback contains unexpected identity or out-of-range moments.
    ReadbackRow {
        /// Zero-based output row index.
        index: usize,
    },
}

impl fmt::Display for CoarseMomentsError {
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
                write!(formatter, "current sample {index} is outside [0, 4095]")
            }
            Self::ReferenceSample { reference, sample } => write!(
                formatter,
                "reference {reference} sample {sample} is outside [0, 4095]"
            ),
            Self::Graph(error) => fmt::Display::fmt(error, formatter),
            Self::Budget(error) => fmt::Display::fmt(error, formatter),
            Self::SizeOverflow => write!(formatter, "coarse moment payload size overflow"),
            Self::ReadbackLength => {
                write!(formatter, "coarse moments readback has the wrong length")
            }
            Self::ReadbackRow { index } => write!(
                formatter,
                "coarse moments row {index} has invalid identity or data"
            ),
        }
    }
}

impl std::error::Error for CoarseMomentsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(error) => Some(error),
            Self::Budget(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GraphError> for CoarseMomentsError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

impl From<CoarseLayoutError> for CoarseMomentsError {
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

/// Experimental integral moment graph under `internal-candidate-tests`.
///
/// Requires storage-buffer WGSL and readback. The caller owns execution,
/// quantization, and any subsequent numerical interpretation. The graph
/// does not estimate a match or certify that an omitted candidate is safe.
pub struct CoarseMomentsBatch {
    plan: RenderPlan,
    output: BufferId,
    identities: Vec<[u32; 2]>,
}

impl CoarseMomentsBatch {
    /// Admit a plane of 11–640 by 11–480 pixels, 1–12 templates, and
    /// 1–13,068 integral candidates, with at most 1,089 per reference.
    /// Both the current raster and templates use unpacked u32 samples in
    /// [0, 4095]. Origins are top-left sample indices in the current raster.
    ///
    /// The logical payload includes the uploaded plane, templates and job
    /// words, five output words and two retained identity words per job.
    /// Caller data, validation sets, graph descriptors, allocator slack,
    /// staging and backend buffers are outside this logical budget.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions, counts, keys, support or sample values,
    /// insufficient budget or graph construction failures.
    pub fn prepare(
        extent: [u32; 2],
        current: &[u32],
        references: &[CoarseMomentsReference<'_>],
        candidates: &[CoarseCandidate],
        budget: MemoryBudget,
    ) -> Result<Self, CoarseMomentsError> {
        let ids = validate_layout(
            extent,
            current.len(),
            references.iter().map(|r| r.id),
            candidates,
        )?;
        if let Some(index) = current.iter().position(|&v| v > MAX_SAMPLE) {
            return Err(CoarseMomentsError::CurrentSample { index });
        }
        for (reference, template) in references.iter().enumerate() {
            if let Some(sample) = template.samples.iter().position(|&v| v > MAX_SAMPLE) {
                return Err(CoarseMomentsError::ReferenceSample { reference, sample });
            }
        }
        let words = references
            .len()
            .checked_mul(121)
            .and_then(|n| n.checked_add(current.len()))
            .and_then(|n| {
                candidates
                    .len()
                    .checked_mul(JOB_WORDS + OUTPUT_WORDS + 2)
                    .and_then(|jobs| n.checked_add(jobs))
            })
            .and_then(|n| n.checked_mul(size_of::<u32>()))
            .ok_or(CoarseMomentsError::SizeOverflow)?;
        budget.check(words).map_err(CoarseMomentsError::Budget)?;

        let current_bytes = current.iter().flat_map(|v| v.to_le_bytes()).collect();
        let reference_bytes = references
            .iter()
            .flat_map(|r| r.samples.iter())
            .flat_map(|v| v.to_le_bytes())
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
                id: "motionforge.tracking.coarse-moments-shadow",
                label: "Coarse integer moments",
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

    /// Decode five u32 words per candidate in submission order.
    ///
    /// # Errors
    ///
    /// Rejects wrong length, changed identities or moments above their
    /// mathematical maxima. This check does not prove moment feasibility
    /// or establish the provenance of caller-supplied readback words.
    pub fn decode_words(&self, words: &[u32]) -> Result<Vec<CoarseMomentsRow>, CoarseMomentsError> {
        if words.len() != self.identities.len() * OUTPUT_WORDS {
            return Err(CoarseMomentsError::ReadbackLength);
        }
        words
            .as_chunks::<OUTPUT_WORDS>()
            .0
            .iter()
            .zip(&self.identities)
            .enumerate()
            .map(
                |(index, (&[id, ordinal, sum, sum_squared, product_sum], identity))| {
                    if [id, ordinal] != *identity
                        || sum > MAX_SUM
                        || sum_squared > MAX_PRODUCT
                        || product_sum > MAX_PRODUCT
                    {
                        return Err(CoarseMomentsError::ReadbackRow { index });
                    }
                    Ok(CoarseMomentsRow {
                        reference_id: id,
                        ordinal,
                        sum,
                        sum_squared,
                        product_sum,
                    })
                },
            )
            .collect()
    }
}
