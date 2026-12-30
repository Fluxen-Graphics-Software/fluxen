//! Lower a render plan into ordered tile windows and validate the dispatches before execution.

use std::{collections::HashMap, error::Error, fmt};

#[cfg(doc)]
use crate::Backend;
use crate::{
    BorderPolicy, ComputePass, Extent, Pass, RenderPlan, Roi, ShaderId, TextureId, TileGrid,
    TileGridError, TileShape, TileWindow,
};

impl RenderPlan {
    /// Lowers a full-frame plan into the deterministic tile windows selected for one output.
    ///
    /// This method only produces the backend-neutral schedule. A backend may execute it when its
    /// shader declares the tile-coordinate ABI; it must not blindly replay a full-frame shader for
    /// every window because that would overlap writes and change results.
    pub fn lower_tiles(
        &self,
        output: TextureId,
        grid: TileGrid,
        roi: Roi,
    ) -> Result<TileExecutionPlan, TileLoweringError> {
        self.lower_tiles_with_border(output, grid, roi, fluxen_core::BorderPolicy::Clamp)
    }

    /// Lowers a plan into executable tile dispatches with an explicit border policy.
    ///
    /// The compatibility [`Self::lower_tiles`] helper uses clamp borders. Backends must consume
    /// the returned dispatch ABI through [`Backend::execute_tile_plan`]; the windows are not a
    /// request to replay a full-frame dispatch.
    pub fn lower_tiles_with_border(
        &self,
        output: TextureId,
        grid: TileGrid,
        roi: Roi,
        border_policy: fluxen_core::BorderPolicy,
    ) -> Result<TileExecutionPlan, TileLoweringError> {
        let resource = self
            .textures
            .iter()
            .find(|resource| resource.id == output)
            .ok_or(TileLoweringError::UnknownTexture { texture: output })?;
        if resource.desc.extent != grid.extent {
            return Err(TileLoweringError::ExtentMismatch {
                expected: resource.desc.extent,
                actual: grid.extent,
            });
        }
        let mut tile_passes = Vec::new();
        for (index, pass) in self.passes.iter().enumerate() {
            let rejection = match pass {
                Pass::Upload { .. } | Pass::BufferUpload { .. } => None,
                Pass::Compute(compute) => {
                    if compute.reads.len() != 1 || compute.writes.len() != 1 {
                        Some(TilePassRejection::Unsupported)
                    } else {
                        tile_rejection_for_shader(compute.shader.as_str())
                    }
                }
                Pass::MixedCompute(_) | Pass::BufferCompute(_) | Pass::IndirectBufferCompute(_) => {
                    Some(TilePassRejection::Global)
                }
                Pass::CopyTexture { .. } => Some(TilePassRejection::Unsupported),
                Pass::ExternalInference(_) => Some(TilePassRejection::Barrier),
            };
            if let Some(reason) = rejection {
                return Err(TileLoweringError::NonTileablePass { index, reason });
            }
            if let Pass::Compute(compute) = pass {
                tile_passes.push(TilePass {
                    pass_index: index,
                    shader: compute.shader.clone(),
                    compatibility: tile_compatibility_for_pass(compute, grid.shape.halo),
                });
            }
        }
        let windows = grid.windows_for_roi(roi).map_err(TileLoweringError::Grid)?;
        let dispatches = tile_passes
            .iter()
            .flat_map(|pass| {
                windows
                    .iter()
                    .enumerate()
                    .map(move |(tile_index, window)| TileDispatch {
                        pass_index: pass.pass_index,
                        tile_index,
                        window: *window,
                        border_policy,
                        compatibility: pass.compatibility,
                        workgroups: [
                            window
                                .core
                                .width
                                .div_ceil(pass.compatibility.workgroup_size()[0]),
                            window
                                .core
                                .height
                                .div_ceil(pass.compatibility.workgroup_size()[1]),
                            1,
                        ],
                    })
            })
            .collect();
        Ok(TileExecutionPlan {
            output,
            grid,
            windows,
            pass_count: self.passes.len(),
            border_policy,
            tile_passes,
            dispatches,
        })
    }

    /// Selects a full-frame or tiled execution schedule from an output-size threshold.
    ///
    /// The full-frame path is selected when the packed output fits `max_output_bytes`.
    /// The threshold excludes other graph allocations and staging buffers. For larger outputs,
    /// call [`TileExecutionPlan::validate`] to check the resulting schedule, including the halo
    /// required by each pass. Backend support is checked separately during execution.
    pub fn select_execution(
        &self,
        output: TextureId,
        policy: AutoTilePolicy,
    ) -> Result<ExecutionSelection, ExecutionSelectionError> {
        let resource = self
            .textures
            .iter()
            .find(|resource| resource.id == output)
            .ok_or(ExecutionSelectionError::UnknownTexture { texture: output })?;
        let bytes = resource
            .desc
            .byte_size()
            .ok_or(ExecutionSelectionError::UnknownTextureSize { texture: output })?;
        if bytes <= policy.max_output_bytes {
            return Ok(ExecutionSelection::FullFrame);
        }
        let grid = TileGrid::new(resource.desc.extent, policy.tile_shape).map_err(|error| {
            ExecutionSelectionError::TileLowering(TileLoweringError::Grid(error))
        })?;
        self.lower_tiles_with_border(output, grid, policy.roi, policy.border_policy)
            .map(ExecutionSelection::Tiled)
            .map_err(ExecutionSelectionError::TileLowering)
    }
}

/// Output-size threshold used by [`RenderPlan::select_execution`] to choose a schedule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoTilePolicy {
    /// Maximum packed output allocation that may use the full-frame path.
    ///
    /// This does not bound graph-wide allocations, staging memory, or physical GPU memory.
    pub max_output_bytes: usize,
    /// Core tile dimensions and halo used when the output exceeds the threshold.
    pub tile_shape: TileShape,
    /// Region that must be produced by a tiled execution.
    pub roi: Roi,
    /// Border behavior carried into every tile dispatch.
    pub border_policy: BorderPolicy,
}

impl AutoTilePolicy {
    /// Creates a policy with a positive full-frame output-size threshold.
    pub fn new(
        max_output_bytes: usize,
        tile_shape: TileShape,
        roi: Roi,
        border_policy: BorderPolicy,
    ) -> Result<Self, AutoTilePolicyError> {
        if max_output_bytes == 0 {
            return Err(AutoTilePolicyError::ZeroOutputLimit);
        }
        Ok(Self {
            max_output_bytes,
            tile_shape,
            roi,
            border_policy,
        })
    }
}

/// Invalid automatic tile policy configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoTilePolicyError {
    /// A zero output-size threshold is rejected explicitly.
    ZeroOutputLimit,
}

impl fmt::Display for AutoTilePolicyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroOutputLimit => {
                formatter.write_str("automatic tile output-size limit is zero")
            }
        }
    }
}

impl Error for AutoTilePolicyError {}

/// Schedule selected by the automatic full-frame/tiled policy.
#[derive(Clone, Debug, PartialEq)]
pub enum ExecutionSelection {
    /// The output fits the configured budget and can use ordinary plan execution.
    FullFrame,
    /// The output exceeds the threshold. Call [`TileExecutionPlan::validate`] to check the schedule.
    Tiled(TileExecutionPlan),
}

/// Typed failure while selecting an automatic execution schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutionSelectionError {
    /// The selected output is not part of the render plan.
    UnknownTexture {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// The descriptor cannot provide a checked packed-size estimate.
    UnknownTextureSize {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// The plan cannot be lowered into the requested tile ABI.
    TileLowering(TileLoweringError),
}

impl fmt::Display for ExecutionSelectionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownTexture { texture } => {
                write!(formatter, "unknown execution output {texture:?}")
            }
            Self::UnknownTextureSize { texture } => {
                write!(
                    formatter,
                    "execution output {texture:?} has no checked byte size"
                )
            }
            Self::TileLowering(error) => {
                write!(formatter, "automatic tile lowering failed: {error}")
            }
        }
    }
}

impl Error for ExecutionSelectionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::TileLowering(error) => Some(error),
            Self::UnknownTexture { .. } | Self::UnknownTextureSize { .. } => None,
        }
    }
}

/// A backend-neutral lowered tile schedule for one render-plan output.
#[derive(Clone, Debug, PartialEq)]
pub struct TileExecutionPlan {
    output: TextureId,
    grid: TileGrid,
    windows: Vec<TileWindow>,
    pass_count: usize,
    border_policy: fluxen_core::BorderPolicy,
    tile_passes: Vec<TilePass>,
    dispatches: Vec<TileDispatch>,
}

/// Compatibility class and ABI width for one executable tile pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TilePassCompatibility {
    /// A pass reads and writes one pixel independently of neighboring pixels.
    Pointwise {
        /// Number of threads per workgroup along each axis.
        workgroup_size: [u32; 3],
    },
    /// A pass reads a bounded neighborhood around each output pixel.
    HaloAware {
        /// Threads per tile workgroup.
        workgroup_size: [u32; 3],
        /// Radius of the neighborhood required by the shader.
        halo: u32,
    },
}

impl TilePassCompatibility {
    /// Returns the threads per tile workgroup declared by the ABI.
    pub const fn workgroup_size(self) -> [u32; 3] {
        match self {
            Self::Pointwise { workgroup_size } | Self::HaloAware { workgroup_size, .. } => {
                workgroup_size
            }
        }
    }

    /// Returns the neighborhood radius required by the tile shader.
    pub const fn halo_radius(self) -> u32 {
        match self {
            Self::Pointwise { .. } => 0,
            Self::HaloAware { halo, .. } => halo,
        }
    }
}

/// One pass selected for executable tiled dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TilePass {
    /// Zero-based index into [`RenderPlan::passes`].
    pub pass_index: usize,
    /// Logical shader identity declared by the pass.
    pub shader: ShaderId,
    /// Validated tile ABI compatibility.
    pub compatibility: TilePassCompatibility,
}

/// Complete backend-neutral ABI for one tile dispatch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileDispatch {
    pass_index: usize,
    tile_index: usize,
    window: TileWindow,
    border_policy: fluxen_core::BorderPolicy,
    compatibility: TilePassCompatibility,
    workgroups: [u32; 3],
}

impl TileDispatch {
    /// Returns the pass index in the immutable render plan.
    pub const fn pass_index(self) -> usize {
        self.pass_index
    }

    /// Returns the deterministic row-major tile index.
    pub const fn tile_index(self) -> usize {
        self.tile_index
    }

    /// Returns the explicit core/source/halo window.
    pub const fn window(self) -> TileWindow {
        self.window
    }

    /// Returns the border policy that the shader ABI must apply.
    pub const fn border_policy(self) -> fluxen_core::BorderPolicy {
        self.border_policy
    }

    /// Returns the validated compatibility class.
    pub const fn compatibility(self) -> TilePassCompatibility {
        self.compatibility
    }

    /// Returns the dispatch dimensions for the tile core.
    pub const fn workgroups(self) -> [u32; 3] {
        self.workgroups
    }
}

/// Reason a pass cannot be lowered as an independent tile operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TilePassRejection {
    /// The pass requires whole-image or cross-tile state.
    Global,
    /// The pass crosses an ordering or ownership boundary.
    Barrier,
    /// The pass has no declared tile-coordinate ABI.
    Unsupported,
}

/// Validation failures for an executable tile schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TilePlanError {
    /// The schedule refers to an output that is not part of the render plan.
    UnknownOutput {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// The schedule was built for a different number of plan passes.
    PassCountMismatch {
        /// Required number of plan passes.
        expected: usize,
        /// Provided number of plan passes.
        actual: usize,
    },
    /// A tile pass refers to a pass outside the render plan.
    UnknownPass {
        /// Zero-based index of the pass in the render plan.
        pass_index: usize,
    },
    /// A tile pass points at a pass that cannot be dispatched independently.
    NonTileablePass {
        /// Zero-based index of the pass in the render plan.
        pass_index: usize,
    },
    /// The schedule contains an unexpected number of explicit dispatches.
    DispatchCountMismatch {
        /// Required number of dispatches.
        expected: usize,
        /// Provided number of dispatches.
        actual: usize,
    },
    /// A dispatch refers to a window outside the selected window list.
    TileIndexOutOfRange {
        /// Zero-based index of the dispatch in the tile schedule.
        dispatch: usize,
        /// Index of the tile window in the selected window list.
        tile_index: usize,
    },
    /// A window does not match the grid's canonical core, source, or padding.
    WindowMismatch {
        /// Zero-based index of the dispatch in the tile schedule.
        dispatch: usize,
        /// Index of the tile window in the selected window list.
        tile_index: usize,
    },
    /// A dispatch does not use the pass compatibility class declared by lowering.
    CompatibilityMismatch {
        /// Zero-based index of the dispatch in the tile schedule.
        dispatch: usize,
        /// Zero-based index of the pass in the render plan.
        pass_index: usize,
    },
    /// A dispatch does not use the schedule's explicit border policy.
    BorderPolicyMismatch {
        /// Zero-based index of the dispatch in the tile schedule.
        dispatch: usize,
    },
    /// A dispatch does not use the ABI workgroup dimensions derived from its core.
    WorkgroupsMismatch {
        /// Zero-based index of the dispatch in the tile schedule.
        dispatch: usize,
    },
    /// A halo-aware pass was lowered with insufficient source overlap.
    InsufficientHalo {
        /// Zero-based pass index in the render plan.
        pass_index: usize,
        /// Neighborhood radius required by the shader ABI.
        required: u32,
        /// Halo supplied by the tile grid.
        actual: u32,
    },
    /// Dispatches are not ordered pass-major and row-major.
    NonDeterministicOrder {
        /// Zero-based index of the dispatch in the tile schedule.
        dispatch: usize,
    },
}

impl fmt::Display for TilePlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownOutput { texture } => write!(formatter, "unknown tile output {texture:?}"),
            Self::PassCountMismatch { expected, actual } => write!(
                formatter,
                "tile plan contains {actual} passes, expected {expected}"
            ),
            Self::UnknownPass { pass_index } => {
                write!(formatter, "tile plan references unknown pass {pass_index}")
            }
            Self::NonTileablePass { pass_index } => {
                write!(formatter, "pass {pass_index} is not tileable")
            }
            Self::DispatchCountMismatch { expected, actual } => write!(
                formatter,
                "tile plan contains {actual} dispatches, expected {expected}"
            ),
            Self::TileIndexOutOfRange {
                dispatch,
                tile_index,
            } => write!(
                formatter,
                "dispatch {dispatch} references unknown tile {tile_index}"
            ),
            Self::WindowMismatch {
                dispatch,
                tile_index,
            } => write!(
                formatter,
                "dispatch {dispatch} does not match tile window {tile_index}"
            ),
            Self::CompatibilityMismatch {
                dispatch,
                pass_index,
            } => write!(
                formatter,
                "dispatch {dispatch} does not match tile pass {pass_index} compatibility"
            ),
            Self::BorderPolicyMismatch { dispatch } => {
                write!(
                    formatter,
                    "dispatch {dispatch} changes the tile border policy"
                )
            }
            Self::WorkgroupsMismatch { dispatch } => {
                write!(formatter, "dispatch {dispatch} has invalid tile workgroups")
            }
            Self::InsufficientHalo {
                pass_index,
                required,
                actual,
            } => write!(
                formatter,
                "tile pass {pass_index} requires halo {required}, grid provides {actual}"
            ),
            Self::NonDeterministicOrder { dispatch } => {
                write!(
                    formatter,
                    "dispatch {dispatch} is out of deterministic tile order"
                )
            }
        }
    }
}

impl Error for TilePlanError {}

impl TileExecutionPlan {
    /// Returns the logical output resource lowered by this schedule.
    pub const fn output(&self) -> TextureId {
        self.output
    }

    /// Returns the source tile grid used by the lowering.
    pub const fn grid(&self) -> TileGrid {
        self.grid
    }

    /// Returns selected windows in deterministic row-major order.
    pub fn windows(&self) -> &[TileWindow] {
        &self.windows
    }

    /// Returns the explicit border policy carried by every dispatch.
    pub const fn border_policy(&self) -> fluxen_core::BorderPolicy {
        self.border_policy
    }

    /// Returns compatible compute passes in plan order.
    pub fn tile_passes(&self) -> &[TilePass] {
        &self.tile_passes
    }

    /// Returns executable dispatches in pass-major, row-major order.
    pub fn dispatches(&self) -> &[TileDispatch] {
        &self.dispatches
    }

    /// Returns the number of passes a tile-aware backend must lower per window.
    pub const fn pass_count(&self) -> usize {
        self.pass_count
    }

    /// Validates every explicit tile window and dispatch ABI against a render plan.
    pub fn validate(&self, plan: &RenderPlan) -> Result<(), TilePlanError> {
        if !plan
            .textures
            .iter()
            .any(|resource| resource.id == self.output)
        {
            return Err(TilePlanError::UnknownOutput {
                texture: self.output,
            });
        }
        if self.pass_count != plan.passes.len() {
            return Err(TilePlanError::PassCountMismatch {
                expected: plan.passes.len(),
                actual: self.pass_count,
            });
        }

        let mut previous_tile_index = None;
        for (tile_index, window) in self.windows.iter().enumerate() {
            let expected =
                self.grid
                    .window(window.coord)
                    .map_err(|_| TilePlanError::WindowMismatch {
                        dispatch: tile_index,
                        tile_index,
                    })?;
            if *window != expected {
                return Err(TilePlanError::WindowMismatch {
                    dispatch: tile_index,
                    tile_index,
                });
            }
            let linear_index = u64::from(window.coord.y)
                .saturating_mul(u64::from(self.grid.columns()))
                .saturating_add(u64::from(window.coord.x));
            if previous_tile_index.is_some_and(|previous| linear_index <= previous) {
                return Err(TilePlanError::NonDeterministicOrder {
                    dispatch: tile_index,
                });
            }
            previous_tile_index = Some(linear_index);
        }

        let mut tile_pass_positions = HashMap::new();
        for (position, tile_pass) in self.tile_passes.iter().enumerate() {
            if tile_pass_positions
                .insert(tile_pass.pass_index, position)
                .is_some()
            {
                return Err(TilePlanError::NonDeterministicOrder { dispatch: position });
            }
            let Some(pass) = plan.passes.get(tile_pass.pass_index) else {
                return Err(TilePlanError::UnknownPass {
                    pass_index: tile_pass.pass_index,
                });
            };
            let Pass::Compute(compute) = pass else {
                return Err(TilePlanError::NonTileablePass {
                    pass_index: tile_pass.pass_index,
                });
            };
            if compute.shader != tile_pass.shader {
                return Err(TilePlanError::CompatibilityMismatch {
                    dispatch: position,
                    pass_index: tile_pass.pass_index,
                });
            }
            if let TilePassCompatibility::HaloAware { halo, .. } = tile_pass.compatibility
                && self.grid.shape.halo < halo
            {
                return Err(TilePlanError::InsufficientHalo {
                    pass_index: tile_pass.pass_index,
                    required: halo,
                    actual: self.grid.shape.halo,
                });
            }
        }

        for (pass_index, pass) in plan.passes.iter().enumerate() {
            match pass {
                Pass::Upload { .. } | Pass::BufferUpload { .. } => {}
                Pass::CopyTexture { .. } => {
                    return Err(TilePlanError::NonTileablePass { pass_index });
                }
                Pass::Compute(_) if tile_pass_positions.contains_key(&pass_index) => {}
                Pass::Compute(_)
                | Pass::MixedCompute(_)
                | Pass::BufferCompute(_)
                | Pass::IndirectBufferCompute(_)
                | Pass::ExternalInference(_) => {
                    return Err(TilePlanError::NonTileablePass { pass_index });
                }
            }
        }

        let expected_dispatches = self.tile_passes.len().saturating_mul(self.windows.len());
        if self.dispatches.len() != expected_dispatches {
            return Err(TilePlanError::DispatchCountMismatch {
                expected: expected_dispatches,
                actual: self.dispatches.len(),
            });
        }
        for (dispatch_index, dispatch) in self.dispatches.iter().enumerate() {
            let Some(tile_pass_position) = tile_pass_positions.get(&dispatch.pass_index) else {
                return Err(TilePlanError::UnknownPass {
                    pass_index: dispatch.pass_index,
                });
            };
            let expected_pass = self.tile_passes[*tile_pass_position].pass_index;
            let expected_tile_index = if self.windows.is_empty() {
                0
            } else {
                dispatch_index % self.windows.len()
            };
            let expected_pass_position = if self.windows.is_empty() {
                0
            } else {
                dispatch_index / self.windows.len()
            };
            if expected_pass_position >= self.tile_passes.len()
                || expected_pass != self.tile_passes[expected_pass_position].pass_index
                || dispatch.tile_index != expected_tile_index
            {
                return Err(TilePlanError::NonDeterministicOrder {
                    dispatch: dispatch_index,
                });
            }
            if dispatch.tile_index >= self.windows.len() {
                return Err(TilePlanError::TileIndexOutOfRange {
                    dispatch: dispatch_index,
                    tile_index: dispatch.tile_index,
                });
            }
            let expected_window = self.windows[dispatch.tile_index];
            if dispatch.window != expected_window {
                return Err(TilePlanError::WindowMismatch {
                    dispatch: dispatch_index,
                    tile_index: dispatch.tile_index,
                });
            }
            let tile_pass = &self.tile_passes[*tile_pass_position];
            if dispatch.compatibility != tile_pass.compatibility {
                return Err(TilePlanError::CompatibilityMismatch {
                    dispatch: dispatch_index,
                    pass_index: dispatch.pass_index,
                });
            }
            if dispatch.border_policy != self.border_policy {
                return Err(TilePlanError::BorderPolicyMismatch {
                    dispatch: dispatch_index,
                });
            }
            let workgroup_size = tile_pass.compatibility.workgroup_size();
            let expected_workgroups = [
                expected_window.core.width.div_ceil(workgroup_size[0]),
                expected_window.core.height.div_ceil(workgroup_size[1]),
                1,
            ];
            if dispatch.workgroups != expected_workgroups {
                return Err(TilePlanError::WorkgroupsMismatch {
                    dispatch: dispatch_index,
                });
            }
        }
        Ok(())
    }
}

/// Errors returned while lowering a render plan into tile windows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TileLoweringError {
    /// The requested output does not belong to the plan.
    UnknownTexture {
        /// Identifier of the affected texture.
        texture: TextureId,
    },
    /// The tile grid and logical resource describe different extents.
    ExtentMismatch {
        /// Required extent.
        expected: Extent,
        /// Provided extent.
        actual: Extent,
    },
    /// The tile grid rejected the requested ROI.
    Grid(TileGridError),
    /// A pass in the plan has no safe tile lowering.
    NonTileablePass {
        /// Zero-based pass index in execution order.
        index: usize,
        /// Why the pass must remain full-frame.
        reason: TilePassRejection,
    },
}

impl fmt::Display for TileLoweringError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownTexture { texture } => {
                write!(formatter, "unknown tile output {texture:?}")
            }
            Self::ExtentMismatch { expected, actual } => write!(
                formatter,
                "tile extent {actual:?} does not match resource extent {expected:?}"
            ),
            Self::Grid(error) => write!(formatter, "invalid tile grid: {error}"),
            Self::NonTileablePass { index, reason } => {
                write!(formatter, "pass {index} is not tileable: {reason:?}")
            }
        }
    }
}

fn tile_rejection_for_shader(shader: &str) -> Option<TilePassRejection> {
    if shader.starts_with("motionforge.tileable.")
        || matches!(
            shader,
            "motionforge.gaussian.horizontal" | "motionforge.gaussian.vertical"
        )
    {
        None
    } else if shader.starts_with("motionforge.global.") {
        Some(TilePassRejection::Global)
    } else if shader.starts_with("motionforge.barrier.") {
        Some(TilePassRejection::Barrier)
    } else {
        Some(TilePassRejection::Unsupported)
    }
}

fn tile_compatibility_for_pass(pass: &ComputePass, grid_halo: u32) -> TilePassCompatibility {
    if matches!(
        pass.shader.as_str(),
        "motionforge.gaussian.horizontal" | "motionforge.gaussian.vertical"
    ) {
        let radius = pass
            .parameters
            .get(8..12)
            .and_then(|bytes| bytes.try_into().ok())
            .map(u32::from_ne_bytes)
            .unwrap_or(grid_halo);
        return TilePassCompatibility::HaloAware {
            workgroup_size: [16, 16, 1],
            halo: radius,
        };
    }
    tile_compatibility_for_shader(pass.shader.as_str(), grid_halo)
}

fn tile_compatibility_for_shader(shader: &str, grid_halo: u32) -> TilePassCompatibility {
    if let Some(suffix) = shader.strip_prefix("motionforge.tileable.halo") {
        let required_halo = if let Some(suffix) = suffix.strip_prefix('.') {
            suffix
                .split('.')
                .next()
                .and_then(|value| (!value.is_empty()).then_some(value))
                .and_then(|value| value.parse::<u32>().ok())
                .unwrap_or(grid_halo)
        } else {
            let digit_count = suffix.bytes().take_while(u8::is_ascii_digit).count();
            suffix
                .get(..digit_count)
                .and_then(|value| value.parse::<u32>().ok())
                .unwrap_or(grid_halo)
        };
        TilePassCompatibility::HaloAware {
            workgroup_size: [16, 16, 1],
            halo: required_halo,
        }
    } else {
        TilePassCompatibility::Pointwise {
            workgroup_size: [16, 16, 1],
        }
    }
}

impl Error for TileLoweringError {}
