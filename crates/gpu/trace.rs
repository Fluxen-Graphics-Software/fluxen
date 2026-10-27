use std::{error::Error, fmt};

use motionforge_core::{PixelFormat, ResourceDimension};

use crate::{
    Backend, BackendCapabilities, ExternalInferencePass, ExternalPassExecutor,
    ExternalResourceLease, FrameDesc, Pass, RenderPlan, SubmissionStatus,
};

const TRACE_DIMENSIONS: &[ResourceDimension] = &[
    ResourceDimension::D1,
    ResourceDimension::D2,
    ResourceDimension::D3,
];
const TRACE_FORMATS: &[PixelFormat] = &[
    PixelFormat::Rgba8,
    PixelFormat::Rgba16,
    PixelFormat::Rgba16Float,
    PixelFormat::Rgba32Float,
];

/// A backend event emitted by [`TraceBackend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TraceEvent {
    /// A frame encoder was created.
    BeginFrame { index: u64 },
    /// A plan pass was encoded.
    EncodePass { kind: &'static str, label: String },
    /// A frame encoder was submitted.
    Submit { index: u64 },
}

/// A deterministic backend used to validate generic executor contracts without a GPU.
#[derive(Default)]
pub struct TraceBackend {
    events: Vec<TraceEvent>,
    next_frame: u64,
}

/// Commands recorded by [`TraceBackend`].
pub struct TraceEncoder {
    index: u64,
}

/// Completion token returned by [`TraceBackend`].
pub struct TraceSubmission {
    ready: bool,
}

/// Errors returned by [`TraceBackend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceError;

impl fmt::Display for TraceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("trace backend error")
    }
}

impl Error for TraceError {}

/// A deterministic external executor used by segmented graph tests.
#[derive(Default)]
pub struct TraceExternalExecutor {
    fail_next: bool,
}

impl TraceExternalExecutor {
    /// Creates a fake external executor that completes every invocation.
    pub const fn new() -> Self {
        Self { fail_next: false }
    }

    /// Makes the next external invocation fail with [`TraceError`].
    pub fn fail_next(&mut self) {
        self.fail_next = true;
    }
}

impl ExternalPassExecutor for TraceExternalExecutor {
    type Error = TraceError;

    fn execute(
        &mut self,
        _pass: &ExternalInferencePass,
        _lease: &ExternalResourceLease,
    ) -> Result<(), Self::Error> {
        if self.fail_next {
            self.fail_next = false;
            Err(TraceError)
        } else {
            Ok(())
        }
    }
}

impl TraceBackend {
    /// Creates an empty deterministic trace backend.
    pub const fn new() -> Self {
        Self {
            events: Vec::new(),
            next_frame: 0,
        }
    }

    /// Returns all events emitted since construction or the last clear.
    pub fn events(&self) -> &[TraceEvent] {
        &self.events
    }

    /// Removes all recorded events while preserving frame numbering.
    pub fn clear_events(&mut self) {
        self.events.clear();
    }

    /// Returns the fixed capability set advertised by this deterministic backend.
    pub const fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            dimensions: TRACE_DIMENSIONS,
            formats: TRACE_FORMATS,
            max_additional_sampled_resources: usize::MAX,
            supports_native_shaders: true,
        }
    }
}

impl Backend for TraceBackend {
    type Error = TraceError;
    type Encoder = TraceEncoder;
    type Submission = TraceSubmission;

    fn capabilities(&self) -> BackendCapabilities {
        TraceBackend::capabilities(self)
    }

    fn begin_frame(&mut self, _frame: &FrameDesc) -> Result<Self::Encoder, Self::Error> {
        let index = self.next_frame;
        self.next_frame += 1;
        self.events.push(TraceEvent::BeginFrame { index });
        Ok(TraceEncoder { index })
    }

    fn execute_plan(
        &mut self,
        plan: &RenderPlan,
        _encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error> {
        for pass in plan.passes() {
            let (kind, label) = match pass {
                Pass::Upload { texture, .. } => ("upload", format!("texture-{}", texture.index())),
                Pass::BufferUpload { buffer, .. } => {
                    ("buffer-upload", format!("buffer-{}", buffer.index()))
                }
                Pass::Compute(compute) => ("compute", compute.label.clone()),
                Pass::MixedCompute(compute) => ("mixed-compute", compute.label.clone()),
                Pass::BufferCompute(compute) => ("buffer-compute", compute.label.clone()),
                Pass::ExternalInference(inference) => {
                    ("external-inference", inference.label.clone())
                }
            };
            self.events.push(TraceEvent::EncodePass { kind, label });
        }
        Ok(())
    }

    fn submit(&mut self, encoder: Self::Encoder) -> Result<Self::Submission, Self::Error> {
        self.events.push(TraceEvent::Submit {
            index: encoder.index,
        });
        Ok(TraceSubmission { ready: false })
    }

    fn poll_submission(
        &mut self,
        submission: &mut Self::Submission,
    ) -> Result<SubmissionStatus, Self::Error> {
        if submission.ready {
            Ok(SubmissionStatus::Ready)
        } else {
            submission.ready = true;
            Ok(SubmissionStatus::Ready)
        }
    }
}
