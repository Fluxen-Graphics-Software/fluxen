use std::{error::Error, fmt};

use fluxen_core::{BorderPolicy, PixelFormat, ResourceDimension, TileWindow};

use crate::{
    Backend, BackendCapabilities, ExternalInferencePass, ExternalPassExecutor,
    ExternalResourceLease, FrameDesc, Pass, PlanStep, PointwiseOperation, RenderPlan,
    SubmissionStatus, TensorConversionExecution, TileExecutionPlan, TilePassCompatibility,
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
    PixelFormat::R16Float,
    PixelFormat::R32Float,
];

/// A backend event emitted by [`TraceBackend`].
#[derive(Clone, Debug, PartialEq)]
pub enum TraceEvent {
    /// A frame encoder was created.
    BeginFrame {
        /// Frame index.
        index: u64,
    },
    /// A plan pass was encoded.
    EncodePass {
        /// Kind of encoded pass.
        kind: &'static str,
        /// Label associated with the affected operation or pass.
        label: String,
    },
    /// A compute dispatch reads its workgroup counts from a validated logical buffer range.
    EncodeIndirectDispatch {
        /// Pass label associated with the indirect dispatch.
        label: String,
        /// Logical buffer containing the dispatch argument record.
        buffer: crate::BufferId,
        /// Byte offset of the three workgroup counts.
        offset: u64,
    },
    /// A generated semantic pointwise shader replaced multiple ordinary passes.
    EncodeFusedPointwise {
        /// Index of the fused pass in the optimized plan.
        pass_index: usize,
        /// Generated shader identity.
        shader: crate::ShaderId,
        /// Semantic operations represented by the generated shader.
        operations: Vec<PointwiseOperation>,
    },
    /// A validated image/tensor conversion was encoded.
    EncodeTensorConversion {
        /// Conversion direction.
        kind: crate::TensorConversionKind,
        /// Conversion label.
        label: String,
        /// Logical image resource.
        texture: crate::TextureId,
        /// Logical tensor resource.
        tensor: crate::TensorId,
    },
    /// An explicit tile window was encoded by the trace backend.
    EncodeTileDispatch {
        /// Zero-based pass index in the render plan.
        pass_index: usize,
        /// Row-major tile index within the selected windows.
        tile_index: usize,
        /// Shader identity attached to the tile pass.
        shader: crate::ShaderId,
        /// Explicit source/core/halo window.
        window: TileWindow,
        /// Border sampling policy carried by the tile ABI.
        border_policy: BorderPolicy,
        /// Validated tile compatibility class.
        compatibility: TilePassCompatibility,
        /// Workgroups derived from the tile core.
        workgroups: [u32; 3],
    },
    /// A frame encoder was submitted.
    Submit {
        /// Frame index.
        index: u64,
    },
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
        let mut pass_index = 0;
        for step in plan.steps() {
            match step {
                PlanStep::Pass { pass_id, pass, .. } => {
                    if let Some(operations) = plan.fused_operations(&pass_id)
                        && let Pass::Compute(compute) = pass
                    {
                        self.events.push(TraceEvent::EncodeFusedPointwise {
                            pass_index,
                            shader: compute.shader.clone(),
                            operations: operations.to_vec(),
                        });
                        pass_index += 1;
                        continue;
                    }
                    let (kind, label) = match pass {
                        Pass::Upload { texture, .. } => {
                            ("upload", format!("texture-{}", texture.index()))
                        }
                        Pass::BufferUpload { buffer, .. } => {
                            ("buffer-upload", format!("buffer-{}", buffer.index()))
                        }
                        Pass::CopyTexture {
                            source,
                            destination,
                        } => (
                            "texture-copy",
                            format!("texture-{}-to-{}", source.index(), destination.index()),
                        ),
                        Pass::Compute(compute) => ("compute", compute.label.clone()),
                        Pass::MixedCompute(compute) => ("mixed-compute", compute.label.clone()),
                        Pass::BufferCompute(compute) => ("buffer-compute", compute.label.clone()),
                        Pass::IndirectBufferCompute(compute) => {
                            self.events.push(TraceEvent::EncodeIndirectDispatch {
                                label: compute.label.clone(),
                                buffer: compute.dispatch.buffer,
                                offset: compute.dispatch.offset,
                            });
                            ("indirect-buffer-compute", compute.label.clone())
                        }
                        Pass::ExternalInference(inference) => {
                            ("external-inference", inference.label.clone())
                        }
                    };
                    self.events.push(TraceEvent::EncodePass { kind, label });
                    pass_index += 1;
                }
                PlanStep::TensorConversion { conversion, .. } => {
                    let operation = plan
                        .tensor_conversion_execution(conversion)
                        .map_err(|_| TraceError)?;
                    self.execute_tensor_conversion(&operation, _encoder)?;
                }
            }
        }
        Ok(())
    }

    fn execute_tensor_conversion(
        &mut self,
        conversion: &TensorConversionExecution,
        _encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error> {
        self.events.push(TraceEvent::EncodeTensorConversion {
            kind: conversion.kind,
            label: conversion.label.clone(),
            texture: conversion.texture,
            tensor: conversion.tensor,
        });
        Ok(())
    }

    fn execute_tile_plan(
        &mut self,
        plan: &RenderPlan,
        tile_plan: &TileExecutionPlan,
        _encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error> {
        tile_plan.validate(plan).map_err(|_| TraceError)?;
        for (pass_index, pass) in plan.passes().iter().enumerate() {
            match pass {
                Pass::Upload { texture, .. } => {
                    self.events.push(TraceEvent::EncodePass {
                        kind: "upload",
                        label: format!("texture-{}", texture.index()),
                    });
                }
                Pass::BufferUpload { buffer, .. } => {
                    self.events.push(TraceEvent::EncodePass {
                        kind: "buffer-upload",
                        label: format!("buffer-{}", buffer.index()),
                    });
                }
                Pass::CopyTexture { .. } => {
                    return Err(TraceError);
                }
                Pass::Compute(compute) => {
                    for dispatch in tile_plan
                        .dispatches()
                        .iter()
                        .filter(|dispatch| dispatch.pass_index() == pass_index)
                    {
                        self.events.push(TraceEvent::EncodeTileDispatch {
                            pass_index,
                            tile_index: dispatch.tile_index(),
                            shader: compute.shader.clone(),
                            window: dispatch.window(),
                            border_policy: dispatch.border_policy(),
                            compatibility: dispatch.compatibility(),
                            workgroups: dispatch.workgroups(),
                        });
                    }
                }
                Pass::MixedCompute(_)
                | Pass::BufferCompute(_)
                | Pass::IndirectBufferCompute(_)
                | Pass::ExternalInference(_) => {
                    return Err(TraceError);
                }
            }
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
