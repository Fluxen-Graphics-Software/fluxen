//! Pointwise semantics, fusion eligibility and executable WGSL generation.

use std::{error::Error, fmt};

use crate::{
    ComputePass, Pass, PassId, PixelFormat, RenderPlan, ShaderId, TextureDesc, TextureId,
    TextureResource, pass_reads,
};

/// Semantic operation supported by the portable pointwise fusion contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointwiseOperation {
    /// Adds an exposure value in stops to RGB channels.
    Exposure,
    /// Applies a power-law gamma transfer to RGB channels.
    Gamma,
    /// Remaps RGB values between input and output levels.
    Levels,
    /// Applies a 4x4 color matrix to the pixel channels.
    ColorMatrix,
    /// Clamps RGB values to a declared minimum and maximum.
    Clamp,
    /// Applies a declared transfer function to RGB channels.
    TransferFunction,
}

/// Alpha-channel semantics declared by a pointwise operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointwiseAlphaBehavior {
    /// The operation leaves alpha bit-for-bit unchanged.
    Preserve,
    /// The operation deliberately transforms alpha as part of its contract.
    Transform,
}

/// Numeric domain in which a pointwise operation is evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointwiseNumericDomain {
    /// Encoded transfer-function values.
    Encoded,
    /// Linear-light values.
    Linear,
    /// Scene-linear high-dynamic-range values.
    SceneLinear,
}

/// Arithmetic precision promised by a pointwise operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointwisePrecision {
    /// Use the backend-native arithmetic precision.
    Native,
    /// Require half precision arithmetic.
    F16,
    /// Require single precision arithmetic.
    F32,
}

/// Backend-neutral semantic metadata for one pointwise shader.
///
/// Fusion uses this contract rather than parsing or concatenating WGSL. A shader without this
/// metadata is a barrier, even when its identifier happens to resemble a built-in operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PointwiseSemantics {
    /// Semantic operation implemented by the shader.
    pub operation: PointwiseOperation,
    /// Bit mask of source channels read by the operation (`0b1111` is RGBA).
    pub source_channels: u8,
    /// Bit mask of destination channels written by the operation.
    pub destination_channels: u8,
    /// Alpha behavior that must remain stable across a fused chain.
    pub alpha_behavior: PointwiseAlphaBehavior,
    /// Numeric domain required by the operation.
    pub numeric_domain: PointwiseNumericDomain,
    /// Arithmetic precision required by the operation.
    pub precision: PointwisePrecision,
    /// Number of bytes consumed from this operation's parameter block.
    pub parameter_size: usize,
    /// Number of auxiliary resources sampled or written by the operation.
    pub auxiliary_resources: usize,
    /// Whether the operation has externally observable side effects.
    pub side_effects: bool,
    /// Explicit semantic barrier, even if the operation is otherwise pointwise.
    pub barrier: bool,
}

impl PointwiseSemantics {
    /// Creates the standard RGB-preserving semantics for a built-in operation.
    pub const fn for_operation(operation: PointwiseOperation) -> Self {
        let parameter_size = match operation {
            PointwiseOperation::Levels => 32,
            PointwiseOperation::ColorMatrix => 64,
            PointwiseOperation::Exposure
            | PointwiseOperation::Gamma
            | PointwiseOperation::Clamp
            | PointwiseOperation::TransferFunction => 16,
        };
        Self {
            operation,
            source_channels: 0b0111,
            destination_channels: 0b0111,
            alpha_behavior: PointwiseAlphaBehavior::Preserve,
            numeric_domain: PointwiseNumericDomain::SceneLinear,
            precision: PointwisePrecision::F32,
            parameter_size,
            auxiliary_resources: 0,
            side_effects: false,
            barrier: false,
        }
    }

    /// Changes the alpha behavior declared by the operation.
    pub const fn with_alpha_behavior(mut self, alpha_behavior: PointwiseAlphaBehavior) -> Self {
        self.alpha_behavior = alpha_behavior;
        self
    }

    /// Changes the parameter block size used by the standard semantic ABI.
    pub const fn with_parameter_size(mut self, parameter_size: usize) -> Self {
        self.parameter_size = parameter_size;
        self
    }

    /// Marks the operation as an explicit fusion barrier.
    pub const fn with_barrier(mut self, barrier: bool) -> Self {
        self.barrier = barrier;
        self
    }

    /// Changes the declared arithmetic precision.
    pub const fn with_precision(mut self, precision: PointwisePrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Changes the declared numeric domain.
    pub const fn with_numeric_domain(mut self, numeric_domain: PointwiseNumericDomain) -> Self {
        self.numeric_domain = numeric_domain;
        self
    }

    /// Evaluates this semantic operation against one normalized RGBA pixel.
    ///
    /// The evaluator is a deterministic CPU reference for semantic fusion tests. It does not
    /// parse or execute the registered WGSL source.
    pub fn evaluate(
        self,
        pixel: [f32; 4],
        parameters: &[u8],
    ) -> Result<[f32; 4], PointwiseEvaluationError> {
        let mut result = self.operation.evaluate(pixel, parameters)?;
        if self.alpha_behavior == PointwiseAlphaBehavior::Preserve {
            result[3] = pixel[3];
        }
        Ok(result)
    }
}

/// Typed failures from the semantic pointwise CPU reference evaluator.
#[derive(Clone, Debug, PartialEq)]
pub enum PointwiseEvaluationError {
    /// The operation parameter block is shorter than its semantic ABI requires.
    ParameterLength {
        /// Required parameter payload byte length.
        expected: usize,
        /// Provided parameter payload byte length.
        actual: usize,
    },
    /// A parameter contains a non-finite value or an invalid divisor.
    InvalidParameter {
        /// Pointwise operation whose parameters were evaluated.
        operation: PointwiseOperation,
    },
}

impl fmt::Display for PointwiseEvaluationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ParameterLength { expected, actual } => write!(
                formatter,
                "pointwise parameter block has {actual} bytes, expected at least {expected}"
            ),
            Self::InvalidParameter { operation } => {
                write!(
                    formatter,
                    "invalid parameters for pointwise operation {operation:?}"
                )
            }
        }
    }
}

impl Error for PointwiseEvaluationError {}

impl PointwiseOperation {
    /// Evaluates the operation on a normalized RGBA pixel without applying alpha policy.
    pub fn evaluate(
        self,
        pixel: [f32; 4],
        parameters: &[u8],
    ) -> Result<[f32; 4], PointwiseEvaluationError> {
        let required = self.parameter_size();
        if parameters.len() < required {
            return Err(PointwiseEvaluationError::ParameterLength {
                expected: required,
                actual: parameters.len(),
            });
        }
        let read = |index: usize| {
            let offset = index * std::mem::size_of::<f32>();
            let bytes = parameters.get(offset..offset + 4).ok_or(
                PointwiseEvaluationError::ParameterLength {
                    expected: required,
                    actual: parameters.len(),
                },
            )?;
            Ok(f32::from_le_bytes(
                bytes.try_into().expect("four-byte float"),
            ))
        };
        let mut result = pixel;
        match self {
            Self::Exposure => {
                let exposure = read(0)?;
                if !exposure.is_finite() {
                    return Err(PointwiseEvaluationError::InvalidParameter { operation: self });
                }
                let scale = 2.0_f32.powf(exposure);
                for channel in &mut result[..3] {
                    *channel = (*channel * scale).max(0.0);
                }
            }
            Self::Gamma => {
                let gamma = read(0)?;
                if !gamma.is_finite() || gamma == 0.0 {
                    return Err(PointwiseEvaluationError::InvalidParameter { operation: self });
                }
                for channel in &mut result[..3] {
                    *channel = channel.max(0.0).powf(1.0 / gamma);
                }
            }
            Self::Levels => {
                let black = read(0)?;
                let white = read(1)?;
                let gamma = read(2)?;
                let output_black = read(4)?;
                let output_white = read(5)?;
                if ![black, white, gamma, output_black, output_white]
                    .iter()
                    .all(|value| value.is_finite())
                    || white <= black
                    || gamma <= 0.0
                {
                    return Err(PointwiseEvaluationError::InvalidParameter { operation: self });
                }
                for channel in &mut result[..3] {
                    let normalized = ((*channel - black) / (white - black)).clamp(0.0, 1.0);
                    *channel =
                        output_black + normalized.powf(1.0 / gamma) * (output_white - output_black);
                }
            }
            Self::ColorMatrix => {
                let mut transformed = [0.0; 4];
                for (row, output) in transformed.iter_mut().enumerate() {
                    for (column, input) in pixel.iter().enumerate() {
                        *output += read(row * 4 + column)? * input;
                    }
                }
                result = transformed;
            }
            Self::Clamp => {
                let minimum = read(0)?;
                let maximum = read(1)?;
                if !minimum.is_finite() || !maximum.is_finite() || minimum > maximum {
                    return Err(PointwiseEvaluationError::InvalidParameter { operation: self });
                }
                for channel in &mut result[..3] {
                    *channel = channel.clamp(minimum, maximum);
                }
            }
            Self::TransferFunction => {
                let exponent = read(0)?;
                if !exponent.is_finite() || exponent == 0.0 {
                    return Err(PointwiseEvaluationError::InvalidParameter { operation: self });
                }
                for channel in &mut result[..3] {
                    *channel = channel.max(0.0).powf(1.0 / exponent);
                }
            }
        }
        Ok(result)
    }

    fn parameter_size(self) -> usize {
        match self {
            Self::Levels => 32,
            Self::ColorMatrix => 64,
            Self::Exposure | Self::Gamma | Self::Clamp | Self::TransferFunction => 16,
        }
    }

    fn wgsl_expression(self, parameter_offset: usize) -> String {
        let parameter = |index: usize| {
            wgsl_parameter_reference(parameter_offset + index * std::mem::size_of::<f32>())
        };
        match self {
            Self::Exposure => format!(
                "value = vec4<f32>(max(value.rgb * pow(vec3<f32>(2.0), vec3<f32>({})), vec3<f32>(0.0)), value.a);",
                parameter(0)
            ),
            Self::Gamma | Self::TransferFunction => format!(
                "value = vec4<f32>(pow(max(value.rgb, vec3<f32>(0.0)), vec3<f32>(1.0 / {})), value.a);",
                parameter(0)
            ),
            Self::Levels => format!(
                "value = vec4<f32>(vec3<f32>({output_black}) + pow(clamp((value.rgb - vec3<f32>({black})) / vec3<f32>({white} - {black}), vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / {gamma})) * vec3<f32>({output_white} - {output_black}), value.a);",
                black = parameter(0),
                white = parameter(1),
                gamma = parameter(2),
                output_black = parameter(4),
                output_white = parameter(5),
            ),
            Self::Clamp => format!(
                "value = vec4<f32>(clamp(value.rgb, vec3<f32>({minimum}), vec3<f32>({maximum})), value.a);",
                minimum = parameter(0),
                maximum = parameter(1),
            ),
            Self::ColorMatrix => {
                let values = (0..3)
                    .map(|row| {
                        let terms = (0..4)
                            .map(|column| {
                                format!("{} * value[{}]", parameter(row * 4 + column), column)
                            })
                            .collect::<Vec<_>>()
                            .join(" + ");
                        format!("({terms})")
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("value = vec4<f32>({values}, value.a);")
            }
        }
    }
}

/// Evaluates a semantic chain in floating point, in dispatch order.
///
/// This reference does not simulate intermediate storage conversions such as RGBA8 rounding.
pub fn evaluate_fused_pointwise(
    operations: &[PointwiseOperation],
    parameter_blocks: &[&[u8]],
    pixel: [f32; 4],
) -> Result<[f32; 4], PointwiseEvaluationError> {
    if operations.len() != parameter_blocks.len() {
        return Err(PointwiseEvaluationError::ParameterLength {
            expected: operations.len(),
            actual: parameter_blocks.len(),
        });
    }
    operations
        .iter()
        .zip(parameter_blocks)
        .try_fold(pixel, |value, (operation, parameters)| {
            operation.evaluate(value, parameters)
        })
}

/// A pair of adjacent built-in pointwise passes that may be fused by a backend optimizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusionCandidate {
    /// Earlier pass in the immutable plan.
    pub first: PassId,
    /// Later pass consuming the earlier pass output.
    pub second: PassId,
}

/// A rejected adjacent pair and the typed reason it remains a fusion barrier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusionBarrier {
    /// Earlier pass in the immutable plan.
    pub first: PassId,
    /// Later pass consuming the earlier pass output.
    pub second: PassId,
    /// Exact semantic or topology reason fusion was rejected.
    pub reason: PointwiseFusionError,
}

/// Explainable result of inspecting a render plan for bounded semantic fusion.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FusionExplanation {
    adjacent_pairs: usize,
    candidates: Vec<FusionCandidate>,
    barriers: Vec<FusionBarrier>,
}

impl FusionExplanation {
    /// Returns the number of adjacent pass pairs inspected.
    pub const fn adjacent_pairs(&self) -> usize {
        self.adjacent_pairs
    }

    /// Returns pairs that satisfy the executable semantic fusion contract.
    pub fn candidates(&self) -> &[FusionCandidate] {
        &self.candidates
    }

    /// Returns every pair rejected by the contract with its typed reason.
    pub fn barriers(&self) -> &[FusionBarrier] {
        &self.barriers
    }
}

/// Typed reason why two render-plan passes cannot be fused as one semantic pointwise dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PointwiseFusionError {
    /// A requested pass identity is not present in this plan.
    UnknownPass {
        /// Identifier of the affected pass.
        pass: PassId,
    },
    /// The pass identities are not adjacent in execution order.
    NonAdjacent {
        /// First pass identifier in the comparison.
        first: PassId,
        /// Second pass identifier in the comparison.
        second: PassId,
    },
    /// The pass is not a single-input/single-output compute pass.
    NotPointwise {
        /// Identifier of the affected pass.
        pass: PassId,
    },
    /// The shader has no registered semantic contract.
    MissingSemantics {
        /// Identifier of the affected pass.
        pass: PassId,
        /// Logical shader identifier.
        shader: ShaderId,
    },
    /// The registered semantic contract contains a barrier or side effect.
    Barrier {
        /// Identifier of the affected pass.
        pass: PassId,
        /// Logical shader identifier.
        shader: ShaderId,
    },
    /// The operation reads auxiliary resources that the fused ABI cannot preserve.
    AuxiliaryResources {
        /// Identifier of the affected pass.
        pass: PassId,
        /// Logical shader identifier.
        shader: ShaderId,
    },
    /// The operation declares an invalid channel mask.
    InvalidChannels {
        /// Identifier of the affected pass.
        pass: PassId,
        /// Logical shader identifier.
        shader: ShaderId,
    },
    /// Adjacent operations disagree about the alpha contract.
    AlphaBehaviorMismatch {
        /// First pass identifier in the comparison.
        first: PassId,
        /// Second pass identifier in the comparison.
        second: PassId,
        /// Alpha behavior declared by the first pass.
        first_behavior: PointwiseAlphaBehavior,
        /// Alpha behavior declared by the second pass.
        second_behavior: PointwiseAlphaBehavior,
    },
    /// The operation chain changes numeric domain.
    NumericDomainMismatch {
        /// First pass identifier in the comparison.
        first: PassId,
        /// Second pass identifier in the comparison.
        second: PassId,
        /// Numeric domain declared by the first pass.
        first_domain: PointwiseNumericDomain,
        /// Numeric domain declared by the second pass.
        second_domain: PointwiseNumericDomain,
    },
    /// The operation chain changes arithmetic precision.
    PrecisionMismatch {
        /// First pass identifier in the comparison.
        first: PassId,
        /// Second pass identifier in the comparison.
        second: PassId,
        /// Arithmetic precision declared by the first pass.
        first_precision: PointwisePrecision,
        /// Arithmetic precision declared by the second pass.
        second_precision: PointwisePrecision,
    },
    /// The connected resources use different pixel formats.
    FormatMismatch {
        /// First pass identifier in the comparison.
        first: PassId,
        /// Second pass identifier in the comparison.
        second: PassId,
        /// Pixel format associated with the first pass.
        first_format: PixelFormat,
        /// Pixel format associated with the second pass.
        second_format: PixelFormat,
    },
    /// The pair lacks a private intermediate or requires an unsupported texture layout.
    ResourceMismatch {
        /// First pass identifier in the comparison.
        first: PassId,
        /// Second pass identifier in the comparison.
        second: PassId,
    },
    /// The workgroup shapes differ or cannot cover the target with the generated kernel.
    WorkgroupMismatch {
        /// First pass identifier in the comparison.
        first: PassId,
        /// Second pass identifier in the comparison.
        second: PassId,
    },
    /// The declared parameter ABI does not match the supplied payload.
    ParameterLength {
        /// Identifier of the affected pass.
        pass: PassId,
        /// Required parameter payload byte length.
        expected: usize,
        /// Provided parameter payload byte length.
        actual: usize,
    },
}

impl fmt::Display for PointwiseFusionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownPass { pass } => write!(formatter, "unknown fusion pass {pass:?}"),
            Self::NonAdjacent { first, second } => {
                write!(
                    formatter,
                    "fusion passes {first:?} and {second:?} are not adjacent"
                )
            }
            Self::NotPointwise { pass } => write!(formatter, "pass {pass:?} is not pointwise"),
            Self::MissingSemantics { pass, shader } => write!(
                formatter,
                "pointwise semantics are not registered for {shader:?} on {pass:?}"
            ),
            Self::Barrier { pass, shader } => {
                write!(
                    formatter,
                    "shader {shader:?} on {pass:?} is a fusion barrier"
                )
            }
            Self::AuxiliaryResources { pass, shader } => write!(
                formatter,
                "shader {shader:?} on {pass:?} uses auxiliary resources"
            ),
            Self::InvalidChannels { pass, shader } => write!(
                formatter,
                "shader {shader:?} on {pass:?} declares invalid channel masks"
            ),
            Self::AlphaBehaviorMismatch { first, second, .. } => write!(
                formatter,
                "fusion passes {first:?} and {second:?} disagree about alpha behavior"
            ),
            Self::NumericDomainMismatch { first, second, .. } => write!(
                formatter,
                "fusion passes {first:?} and {second:?} use different numeric domains"
            ),
            Self::PrecisionMismatch { first, second, .. } => write!(
                formatter,
                "fusion passes {first:?} and {second:?} use different arithmetic precision"
            ),
            Self::FormatMismatch { first, second, .. } => write!(
                formatter,
                "fusion passes {first:?} and {second:?} use incompatible texture formats"
            ),
            Self::ResourceMismatch { first, second } => write!(
                formatter,
                "fusion passes {first:?} and {second:?} require a private intermediate and compatible RGBA8 textures"
            ),
            Self::WorkgroupMismatch { first, second } => write!(
                formatter,
                "fusion passes {first:?} and {second:?} require matching workgroups covering the target"
            ),
            Self::ParameterLength {
                pass,
                expected,
                actual,
            } => write!(
                formatter,
                "fusion pass {pass:?} has {actual} parameter bytes, expected {expected}"
            ),
        }
    }
}

impl Error for PointwiseFusionError {}

/// Summary of executable pointwise fusion performed on a render plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusionReport {
    /// Number of adjacent pass pairs inspected before mutation.
    pub adjacent_pairs: usize,
    /// Number of pairs that satisfied the bounded fusion contract.
    pub candidate_pairs: usize,
    /// Number of pairs retained as barriers.
    pub barrier_pairs: usize,
    /// Number of adjacent pass groups replaced by fused dispatches.
    pub fused_passes: usize,
    /// Number of semantic operations represented by the fused dispatches.
    pub fused_operations: usize,
    /// Number of passes before fusion.
    pub passes_before: usize,
    /// Number of passes after fusion.
    pub passes_after: usize,
}

impl RenderPlan {
    /// Returns the semantic operation sequence attached to a generated fused pass.
    pub fn fused_operations(&self, pass: &PassId) -> Option<&[PointwiseOperation]> {
        self.fused_operations
            .iter()
            .find(|(shader, _)| {
                self.passes
                    .iter()
                    .zip(&self.pass_ids)
                    .any(|(candidate, id)| id == pass && pass_shader(candidate) == Some(shader))
            })
            .map(|(_, operations)| operations.as_slice())
    }

    fn pointwise_semantics_for(&self, shader: &ShaderId) -> Option<PointwiseSemantics> {
        self.pointwise_semantics
            .iter()
            .find(|(registered, _)| registered == shader)
            .map(|(_, semantics)| *semantics)
            .or_else(|| default_pointwise_semantics(shader))
    }

    /// Explains every adjacent pair considered by the bounded pointwise fusion optimizer.
    ///
    /// A barrier is retained for each rejected pair so hosts can distinguish an intentional
    /// synchronization or semantic boundary from an optimizer that simply failed to inspect it.
    pub fn explain_pointwise_fusion(&self) -> FusionExplanation {
        let mut explanation = FusionExplanation {
            adjacent_pairs: self.pass_ids.len().saturating_sub(1),
            candidates: Vec::new(),
            barriers: Vec::new(),
        };
        for pair in self.pass_ids.windows(2) {
            match self.validate_pointwise_fusion(pair[0], pair[1]) {
                Ok(()) => explanation.candidates.push(FusionCandidate {
                    first: pair[0],
                    second: pair[1],
                }),
                Err(reason) => explanation.barriers.push(FusionBarrier {
                    first: pair[0],
                    second: pair[1],
                    reason,
                }),
            }
        }
        explanation
    }

    /// Validates whether two adjacent passes can be represented by one semantic dispatch.
    pub fn validate_pointwise_fusion(
        &self,
        first: PassId,
        second: PassId,
    ) -> Result<(), PointwiseFusionError> {
        let first_index = self
            .pass_ids
            .iter()
            .position(|pass| *pass == first)
            .ok_or(PointwiseFusionError::UnknownPass { pass: first })?;
        let second_index = self
            .pass_ids
            .iter()
            .position(|pass| *pass == second)
            .ok_or(PointwiseFusionError::UnknownPass { pass: second })?;
        if second_index != first_index + 1 {
            return Err(PointwiseFusionError::NonAdjacent { first, second });
        }

        let first_pass = match &self.passes[first_index] {
            Pass::Compute(pass) => pass,
            _ => return Err(PointwiseFusionError::NotPointwise { pass: first }),
        };
        let second_pass = match &self.passes[second_index] {
            Pass::Compute(pass) => pass,
            _ => return Err(PointwiseFusionError::NotPointwise { pass: second }),
        };
        if first_pass.reads.len() != 1
            || first_pass.writes.len() != 1
            || second_pass.reads.len() != 1
            || second_pass.writes.len() != 1
        {
            return Err(PointwiseFusionError::NotPointwise { pass: first });
        }
        if first_pass.writes[0] != second_pass.reads[0] {
            return Err(PointwiseFusionError::ResourceMismatch { first, second });
        }
        if first_pass.workgroups != second_pass.workgroups {
            return Err(PointwiseFusionError::WorkgroupMismatch { first, second });
        }

        let first_semantics = self
            .pointwise_semantics_for(&first_pass.shader)
            .ok_or_else(|| PointwiseFusionError::MissingSemantics {
                pass: first,
                shader: first_pass.shader.clone(),
            })?;
        let second_semantics = self
            .pointwise_semantics_for(&second_pass.shader)
            .ok_or_else(|| PointwiseFusionError::MissingSemantics {
                pass: second,
                shader: second_pass.shader.clone(),
            })?;
        for (pass, shader, semantics) in [
            (first, &first_pass.shader, first_semantics),
            (second, &second_pass.shader, second_semantics),
        ] {
            if semantics.barrier || semantics.side_effects {
                return Err(PointwiseFusionError::Barrier {
                    pass,
                    shader: shader.clone(),
                });
            }
            if semantics.auxiliary_resources != 0 {
                return Err(PointwiseFusionError::AuxiliaryResources {
                    pass,
                    shader: shader.clone(),
                });
            }
            if semantics.source_channels == 0
                || semantics.destination_channels == 0
                || semantics.source_channels & !0b1111 != 0
                || semantics.destination_channels & !0b1111 != 0
            {
                return Err(PointwiseFusionError::InvalidChannels {
                    pass,
                    shader: shader.clone(),
                });
            }
            if semantics.parameter_size != semantics.operation.parameter_size() {
                return Err(PointwiseFusionError::ParameterLength {
                    pass,
                    expected: semantics.operation.parameter_size(),
                    actual: semantics.parameter_size,
                });
            }
        }
        if first_semantics.alpha_behavior != second_semantics.alpha_behavior {
            return Err(PointwiseFusionError::AlphaBehaviorMismatch {
                first,
                second,
                first_behavior: first_semantics.alpha_behavior,
                second_behavior: second_semantics.alpha_behavior,
            });
        }
        if first_semantics.numeric_domain != second_semantics.numeric_domain {
            return Err(PointwiseFusionError::NumericDomainMismatch {
                first,
                second,
                first_domain: first_semantics.numeric_domain,
                second_domain: second_semantics.numeric_domain,
            });
        }
        if first_semantics.precision != second_semantics.precision {
            return Err(PointwiseFusionError::PrecisionMismatch {
                first,
                second,
                first_precision: first_semantics.precision,
                second_precision: second_semantics.precision,
            });
        }
        if first_semantics.destination_channels != second_semantics.source_channels {
            return Err(PointwiseFusionError::InvalidChannels {
                pass: second,
                shader: second_pass.shader.clone(),
            });
        }
        for (pass, shader, semantics) in [
            (first, &first_pass.shader, first_semantics),
            (second, &second_pass.shader, second_semantics),
        ] {
            let standard = PointwiseSemantics::for_operation(semantics.operation);
            if semantics.source_channels != standard.source_channels
                || semantics.destination_channels != standard.destination_channels
            {
                return Err(PointwiseFusionError::InvalidChannels {
                    pass,
                    shader: shader.clone(),
                });
            }
            if semantics.precision != standard.precision
                || semantics.alpha_behavior != standard.alpha_behavior
            {
                return Err(PointwiseFusionError::Barrier {
                    pass,
                    shader: shader.clone(),
                });
            }
        }
        let texture = |id: TextureId| {
            self.textures
                .get(id.index() as usize)
                .filter(|resource| resource.id == id)
                .or_else(|| self.textures.iter().find(|resource| resource.id == id))
                .expect("validated compute output has a texture descriptor")
        };
        let input = texture(first_pass.reads[0]);
        let intermediate = texture(first_pass.writes[0]);
        let output = texture(second_pass.writes[0]);
        let first_format = intermediate.desc.format;
        let second_format = output.desc.format;
        if first_format != second_format {
            return Err(PointwiseFusionError::FormatMismatch {
                first,
                second,
                first_format,
                second_format,
            });
        }
        if first_pass.parameters.len() != first_semantics.parameter_size {
            return Err(PointwiseFusionError::ParameterLength {
                pass: first,
                expected: first_semantics.parameter_size,
                actual: first_pass.parameters.len(),
            });
        }
        if second_pass.parameters.len() != second_semantics.parameter_size {
            return Err(PointwiseFusionError::ParameterLength {
                pass: second,
                expected: second_semantics.parameter_size,
                actual: second_pass.parameters.len(),
            });
        }
        if input.id == output.id
            || intermediate.external
            || [input, intermediate, output]
                .iter()
                .any(|resource| self.is_history_texture(resource.id))
            || self.selected_textures.contains(&intermediate.id)
            || !self.is_private_fusion_link(first, second, second_index, intermediate.id)
            || !supports_pointwise_kernel([input, intermediate, output])
        {
            return Err(PointwiseFusionError::ResourceMismatch { first, second });
        }
        let [x, y, z] = first_pass.workgroups;
        if z != 1
            || x < input.desc.extent.width.div_ceil(16)
            || y < input.desc.extent.height.div_ceil(16)
        {
            return Err(PointwiseFusionError::WorkgroupMismatch { first, second });
        }
        Ok(())
    }

    fn is_private_fusion_link(
        &self,
        first: PassId,
        second: PassId,
        second_index: usize,
        intermediate: TextureId,
    ) -> bool {
        if self
            .passes
            .iter()
            .enumerate()
            .any(|(index, pass)| index != second_index && pass_reads(pass, intermediate))
            || self.runtime_repeat_regions.iter().any(|region| {
                region
                    .initial_passes
                    .iter()
                    .chain(&region.passes)
                    .any(|&id| id == first || id == second)
            })
        {
            return false;
        }
        self.tensor_conversions.is_empty()
            || (!self
                .tensor_conversions
                .iter()
                .any(|conversion| conversion.texture == intermediate)
                && self.steps.windows(2).any(|pair| {
                    pair[0].resolve(self).pass_id() == Some(first)
                        && pair[1].resolve(self).pass_id() == Some(second)
                }))
    }

    /// Returns adjacent, conservative candidates for pointwise pass fusion.
    ///
    /// Candidates require compatible built-in or explicitly registered semantics, a private
    /// intermediate texture and a dispatch supported by the generated RGBA8 kernel.
    pub fn pointwise_fusion_candidates(&self) -> Vec<FusionCandidate> {
        self.pass_ids
            .windows(2)
            .filter_map(|passes| {
                self.validate_pointwise_fusion(passes[0], passes[1])
                    .is_ok()
                    .then_some(FusionCandidate {
                        first: passes[0],
                        second: passes[1],
                    })
            })
            .collect()
    }

    fn register_fused_shader(&mut self, operations: &[PointwiseOperation]) -> ShaderId {
        if let Some((shader, _)) = self
            .fused_operations
            .iter()
            .find(|(_, ops)| ops == operations)
        {
            return shader.clone();
        }
        let name = fused_shader_name(operations);
        let mut shader = ShaderId::new(name.clone());
        let mut suffix = 0;
        while self.shader_source(&shader).is_some()
            || self.passes.iter().any(|pass| match pass {
                Pass::MixedCompute(compute) => compute.shader == shader,
                Pass::BufferCompute(compute) => compute.shader == shader,
                Pass::IndirectBufferCompute(compute) => compute.shader == shader,
                _ => pass_shader(pass) == Some(&shader),
            })
        {
            suffix += 1;
            shader = ShaderId::new(format!("{name}.{suffix}"));
        }
        self.shader_sources
            .push((shader.clone(), generate_fused_wgsl(operations)));
        self.fused_operations
            .push((shader.clone(), operations.to_vec()));
        shader
    }

    /// Fuses compatible adjacent semantic pointwise operations when it is safe to do so.
    ///
    /// This is an executable optimization: the returned plan contains a generated WGSL module,
    /// one dispatch instead of two, and no dependency on the intermediate texture contents.
    /// Each operation retains the rounding and clipping of its original RGBA8 output.
    /// Register custom shaders with explicit pointwise semantics to opt in.
    pub fn fuse_pointwise(&mut self) -> FusionReport {
        let explanation = self.explain_pointwise_fusion();
        let passes_before = self.passes.len();
        let mut fused_passes = 0;
        let mut fused_operations = 0;
        let mut index = 0;
        while index + 1 < self.passes.len() {
            let mut end = index + 1;
            while end < self.passes.len()
                && self
                    .validate_pointwise_fusion(self.pass_ids[end - 1], self.pass_ids[end])
                    .is_ok()
            {
                if let (Pass::Compute(first), Pass::Compute(last)) =
                    (&self.passes[index], &self.passes[end])
                    && first.reads[0] == last.writes[0]
                {
                    break;
                }
                end += 1;
            }
            if end == index + 1 {
                index += 1;
                continue;
            }

            let pass_ids = self.pass_ids[index..end].to_vec();
            let passes = self.passes[index..end].to_vec();
            let operations = passes
                .iter()
                .map(|pass| {
                    let shader = pass_shader(pass).expect("validated pointwise compute pass");
                    self.pointwise_semantics_for(shader)
                        .expect("validated pointwise semantics")
                        .operation
                })
                .collect::<Vec<_>>();
            let shader = self.register_fused_shader(&operations);
            let mut parameters = Vec::new();
            let mut labels = Vec::new();
            for pass in &passes {
                let Pass::Compute(compute) = pass else {
                    unreachable!("validated pointwise chain contains only compute passes")
                };
                labels.push(compute.label.as_str());
                parameters.extend_from_slice(&compute.parameters);
            }
            let first = match &passes[0] {
                Pass::Compute(pass) => pass,
                _ => unreachable!("validated pointwise chain starts with compute pass"),
            };
            let last = match &passes[passes.len() - 1] {
                Pass::Compute(pass) => pass,
                _ => unreachable!("validated pointwise chain ends with compute pass"),
            };
            self.passes[index] = Pass::Compute(ComputePass {
                label: labels.join(" + "),
                shader,
                reads: first.reads.clone(),
                writes: last.writes.clone(),
                workgroups: first.workgroups,
                parameters,
            });
            let mut parameter_offset = 0;
            for (source_pass_id, source_pass) in pass_ids.iter().zip(&passes) {
                for slot in self
                    .parameter_slots
                    .iter_mut()
                    .filter(|slot| slot.pass == *source_pass_id)
                {
                    slot.pass = pass_ids[0];
                    slot.byte_offset += parameter_offset;
                }
                parameter_offset += pass_parameter_len(source_pass);
            }
            self.remove_fused_passes(index, end);
            fused_passes += 1;
            fused_operations += operations.len();
            index += 1;
        }
        self.retain_parameter_slots_for_passes();
        FusionReport {
            adjacent_pairs: explanation.adjacent_pairs,
            candidate_pairs: explanation.candidates.len(),
            barrier_pairs: explanation.barriers.len(),
            fused_passes,
            fused_operations,
            passes_before,
            passes_after: self.passes.len(),
        }
    }
}

fn pass_shader(pass: &Pass) -> Option<&ShaderId> {
    match pass {
        Pass::Compute(compute) => Some(&compute.shader),
        Pass::Upload { .. }
        | Pass::CopyTexture { .. }
        | Pass::BufferUpload { .. }
        | Pass::MixedCompute(_)
        | Pass::BufferCompute(_)
        | Pass::IndirectBufferCompute(_)
        | Pass::ExternalInference(_) => None,
    }
}

fn pass_parameter_len(pass: &Pass) -> usize {
    match pass {
        Pass::Compute(compute) => compute.parameters.len(),
        Pass::Upload { .. }
        | Pass::CopyTexture { .. }
        | Pass::BufferUpload { .. }
        | Pass::MixedCompute(_)
        | Pass::BufferCompute(_)
        | Pass::IndirectBufferCompute(_)
        | Pass::ExternalInference(_) => 0,
    }
}

fn supports_pointwise_kernel(resources: [&TextureResource; 3]) -> bool {
    let desc = resources[0].desc;
    let layout = TextureDesc::rgba8_2d(desc.extent.width, desc.extent.height, desc.usage);
    if resources
        .iter()
        .any(|texture| !layout.has_same_layout(texture.desc))
    {
        return false;
    }
    let mut images = resources
        .iter()
        .filter_map(|texture| texture.image.as_ref());
    let Some(first) = images.next() else {
        return true;
    };
    images.all(|image| {
        image.kind == first.kind && image.color == first.color && image.channels == first.channels
    })
}

fn default_pointwise_semantics(shader: &ShaderId) -> Option<PointwiseSemantics> {
    let operation = match shader.as_str() {
        "motionforge.levels" => PointwiseOperation::Levels,
        "motionforge.exposure" => PointwiseOperation::Exposure,
        "motionforge.gamma" => PointwiseOperation::Gamma,
        _ => return None,
    };
    Some(PointwiseSemantics::for_operation(operation))
}

fn fused_shader_name(operations: &[PointwiseOperation]) -> String {
    let names = operations
        .iter()
        .map(|operation| match operation {
            PointwiseOperation::Exposure => "exposure",
            PointwiseOperation::Gamma => "gamma",
            PointwiseOperation::Levels => "levels",
            PointwiseOperation::ColorMatrix => "color-matrix",
            PointwiseOperation::Clamp => "clamp",
            PointwiseOperation::TransferFunction => "transfer-function",
        })
        .collect::<Vec<_>>();
    format!("motionforge.fused.{}", names.join("-"))
}

fn wgsl_parameter_reference(byte_offset: usize) -> String {
    let vector = byte_offset / 16;
    let component = match (byte_offset % 16) / 4 {
        0 => "x",
        1 => "y",
        2 => "z",
        3 => "w",
        _ => unreachable!("parameter offsets are aligned to f32"),
    };
    format!("params.values[{vector}].{component}")
}

pub(super) fn generate_fused_wgsl(operations: &[PointwiseOperation]) -> String {
    if operations == [PointwiseOperation::Exposure, PointwiseOperation::Gamma] {
        return FUSED_EXPOSURE_GAMMA_WGSL.to_owned();
    }

    let parameter_slots = operations
        .iter()
        .map(|operation| operation.parameter_size())
        .sum::<usize>()
        .div_ceil(16)
        .max(1);
    let mut expressions = Vec::new();
    let mut parameter_offset = 0;
    for operation in operations {
        if parameter_offset != 0 {
            expressions.push("value = unpack4x8unorm(pack4x8unorm(value));".to_owned());
        }
        expressions.push(operation.wgsl_expression(parameter_offset));
        parameter_offset += operation.parameter_size();
    }
    format!(
        "struct Params {{ values: array<vec4<f32>, {parameter_slots}>, }};\n\
         @group(0) @binding(0) var input_texture: texture_2d<f32>;\n\
         @group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;\n\
         @group(0) @binding(2) var<uniform> params: Params;\n\
         @compute @workgroup_size(16, 16, 1)\n\
         fn main(@builtin(global_invocation_id) id: vec3<u32>) {{\n\
             let size = textureDimensions(input_texture);\n\
             if (id.x >= size.x || id.y >= size.y) {{ return; }}\n\
             var value = textureLoad(input_texture, vec2<i32>(id.xy), 0);\n\
            {expressions}\n\
             textureStore(output_texture, vec2<i32>(id.xy), value);\n\
         }}",
        expressions = expressions.join("\n             ")
    )
}

pub(super) const FUSED_EXPOSURE_GAMMA_WGSL: &str = r#"
struct Params { exposure: vec4<f32>, gamma: vec4<f32>, };
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(input_texture);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let pixel = textureLoad(input_texture, vec2<i32>(id.xy), 0);
    let exposed = max(pixel.rgb * pow(2.0, params.exposure.x), vec3<f32>(0.0));
    let stored = unpack4x8unorm(pack4x8unorm(vec4<f32>(exposed, pixel.a)));
    let corrected = pow(stored.rgb, vec3<f32>(1.0 / params.gamma.x));
    textureStore(output_texture, vec2<i32>(id.xy), vec4<f32>(corrected, pixel.a));
}
"#;
