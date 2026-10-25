use std::{collections::VecDeque, error::Error, fmt};

use motionforge_core::FrameDesc;
use motionforge_fx::EffectChain;
use motionforge_gpu::{Executor, GraphError, RenderGraph, SubmissionStatus};
use motionforge_wgpu::{ReadbackTicket, WgpuBackend, WgpuBackendError, WgpuSubmission};

/// A completed frame returned by [`WgpuProcessingSession`].
#[derive(Debug, PartialEq)]
pub struct ProcessedFrame {
    /// Semantic frame metadata supplied at submission time.
    pub descriptor: FrameDesc,
    /// Tightly packed bytes in the final graph texture format.
    pub pixels: Vec<u8>,
}

struct PendingFrame {
    descriptor: FrameDesc,
    submission: WgpuSubmission,
    readback: ReadbackTicket,
    pixels: Option<Vec<u8>>,
    submission_ready: bool,
}

/// Errors returned by the bounded wgpu processing session.
#[derive(Debug)]
pub enum ProcessingSessionError {
    /// The selected backend could not execute or read back the frame.
    Backend(WgpuBackendError),
    /// The graph contract was invalid.
    Graph(GraphError),
    /// An effect could not build its graph pass.
    Effect(motionforge_fx::EffectError),
    /// The input byte length did not match the frame descriptor.
    InputLength { expected: usize, actual: usize },
    /// The bounded queue is full and must be polled before another submission.
    QueueFull { capacity: usize },
    /// The session currently accepts only two-dimensional image frames.
    UnsupportedDimension,
}

impl fmt::Display for ProcessingSessionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Backend(error) => write!(formatter, "processing backend failed: {error}"),
            Self::Graph(error) => write!(formatter, "processing graph failed: {error}"),
            Self::Effect(error) => write!(formatter, "processing effect failed: {error}"),
            Self::InputLength { expected, actual } => {
                write!(formatter, "input has {actual} bytes, expected {expected}")
            }
            Self::QueueFull { capacity } => {
                write!(formatter, "processing queue is full ({capacity} frames)")
            }
            Self::UnsupportedDimension => {
                formatter.write_str("processing session currently requires a 2D image frame")
            }
        }
    }
}

impl Error for ProcessingSessionError {}

impl From<WgpuBackendError> for ProcessingSessionError {
    fn from(error: WgpuBackendError) -> Self {
        Self::Backend(error)
    }
}

impl From<GraphError> for ProcessingSessionError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

impl From<motionforge_fx::EffectError> for ProcessingSessionError {
    fn from(error: motionforge_fx::EffectError) -> Self {
        Self::Effect(error)
    }
}

/// A bounded, ordered GPU processing session with non-blocking readback polling.
pub struct WgpuProcessingSession {
    executor: Executor<WgpuBackend>,
    effects: EffectChain,
    pending: VecDeque<PendingFrame>,
    capacity: usize,
}

impl WgpuProcessingSession {
    /// Creates a session with at most `capacity` submissions in flight.
    pub fn new(effects: EffectChain, capacity: usize) -> Result<Self, ProcessingSessionError> {
        if capacity == 0 {
            return Err(ProcessingSessionError::QueueFull { capacity });
        }
        let backend = WgpuBackend::new()?.with_max_in_flight(capacity)?;
        Ok(Self {
            executor: Executor::new(backend),
            effects,
            pending: VecDeque::new(),
            capacity,
        })
    }

    /// Returns the configured submission capacity.
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the number of submissions currently waiting for readback.
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Submits one packed frame without waiting for GPU completion.
    pub fn submit(
        &mut self,
        descriptor: FrameDesc,
        pixels: Vec<u8>,
    ) -> Result<(), ProcessingSessionError> {
        if self.pending.len() >= self.capacity {
            return Err(ProcessingSessionError::QueueFull {
                capacity: self.capacity,
            });
        }
        let expected = (descriptor.image.extent.width as usize)
            .checked_mul(descriptor.image.extent.height as usize)
            .and_then(|count| count.checked_mul(descriptor.image.extent.depth as usize))
            .and_then(|count| count.checked_mul(descriptor.image.format.bytes_per_texel()))
            .ok_or(ProcessingSessionError::InputLength {
                expected: usize::MAX,
                actual: pixels.len(),
            })?;
        if pixels.len() != expected {
            return Err(ProcessingSessionError::InputLength {
                expected,
                actual: pixels.len(),
            });
        }
        if descriptor.image.dimension != motionforge_core::ResourceDimension::D2 {
            return Err(ProcessingSessionError::UnsupportedDimension);
        }
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor.image)?;
        graph.add_upload(input, pixels)?;
        let output = self.effects.build(&mut graph, input)?;
        let plan = graph.finish()?;
        let output_desc = plan
            .textures()
            .iter()
            .find(|resource| resource.id == output)
            .map(|resource| resource.desc)
            .ok_or(GraphError::UnknownTexture { texture: output })?;
        let submission = self.executor.execute(&descriptor, &plan)?;
        let readback = self.executor.backend_mut().begin_readback_for_submission(
            &submission,
            output,
            output_desc.extent.width,
            output_desc.extent.height,
        )?;
        self.pending.push_back(PendingFrame {
            descriptor,
            submission,
            readback,
            pixels: None,
            submission_ready: false,
        });
        Ok(())
    }

    /// Polls the oldest submission and returns it only after ordered readback completion.
    pub fn poll_completed(&mut self) -> Result<Option<ProcessedFrame>, ProcessingSessionError> {
        let Some(front) = self.pending.front_mut() else {
            return Ok(None);
        };
        if !front.submission_ready {
            front.submission_ready =
                self.executor.poll_submission(&mut front.submission)? == SubmissionStatus::Ready;
        }
        if front.pixels.is_none() {
            front.pixels = self
                .executor
                .backend_mut()
                .poll_readback(&mut front.readback)?;
        }
        if front.pixels.is_none() {
            return Ok(None);
        }
        if !front.submission_ready {
            return Ok(None);
        }
        let completed = self.pending.pop_front().expect("front exists");
        Ok(Some(ProcessedFrame {
            descriptor: completed.descriptor,
            pixels: completed.pixels.expect("completed readback exists"),
        }))
    }

    /// Drains all submitted frames in order, blocking only by cooperative polling.
    pub fn finish(&mut self) -> Result<Vec<ProcessedFrame>, ProcessingSessionError> {
        let mut completed = Vec::with_capacity(self.pending.len());
        while !self.pending.is_empty() {
            if let Some(frame) = self.poll_completed()? {
                completed.push(frame);
            } else {
                std::thread::yield_now();
            }
        }
        Ok(completed)
    }
}
