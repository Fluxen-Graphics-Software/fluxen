//! Portable bounded GPU watershed propagation contracts.

use motionforge_core::Extent;

/// Configuration for the first GPU watershed implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuWatershedConfig {
    /// Width of the row-major label and foreground buffers.
    pub width: u32,
    /// Height of the row-major label and foreground buffers.
    pub height: u32,
    /// Maximum number of propagation rounds submitted to the GPU.
    pub max_iterations: u32,
    /// Marker tie policy used when multiple neighboring labels can claim a pixel.
    pub tie_policy: GpuWatershedTiePolicy,
}

/// Deterministic marker ownership policy for GPU watershed propagation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuWatershedTiePolicy {
    /// The numerically lowest marker wins.
    LowestMarker,
    /// The numerically highest marker wins.
    HighestMarker,
}

/// Observable result of a bounded GPU watershed run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuWatershedReport {
    /// Final row-major marker labels.
    pub labels: Vec<u32>,
    /// Number of configured propagation rounds.
    pub iterations: u32,
    /// Whether one additional probe round left the labels unchanged.
    pub converged: bool,
    /// Number of foreground pixels that remain unlabeled.
    pub unlabeled: usize,
}

impl GpuWatershedConfig {
    /// Creates a validated bounded configuration.
    pub fn new(width: u32, height: u32, max_iterations: u32) -> Result<Self, GpuWatershedError> {
        if width == 0 || height == 0 {
            return Err(GpuWatershedError::InvalidExtent);
        }
        if max_iterations == 0 {
            return Err(GpuWatershedError::ZeroIterationLimit);
        }
        usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .ok_or(GpuWatershedError::ExtentTooLarge)?;
        Ok(Self {
            width,
            height,
            max_iterations,
            tie_policy: GpuWatershedTiePolicy::LowestMarker,
        })
    }

    /// Returns a copy of the configuration using an explicit tie policy.
    pub const fn with_tie_policy(mut self, tie_policy: GpuWatershedTiePolicy) -> Self {
        self.tie_policy = tie_policy;
        self
    }

    /// Encodes the tie policy as the third dimensions-buffer word used by the shader.
    pub const fn tie_policy_word(self) -> u32 {
        match self.tie_policy {
            GpuWatershedTiePolicy::LowestMarker => 0,
            GpuWatershedTiePolicy::HighestMarker => 1,
        }
    }
    /// Returns the neutral image extent.
    pub const fn extent(self) -> Extent {
        Extent::new_2d(self.width, self.height)
    }
    /// Returns the number of 16x16 workgroups required by the dispatch.
    pub const fn workgroups(self) -> [u32; 3] {
        [self.width.div_ceil(16), self.height.div_ceil(16), 1]
    }
    /// Returns the WGSL wavefront shader used by the standalone storage backend.
    pub const fn shader_source(self) -> &'static str {
        GPU_WATERSHED_WGSL
    }
}

/// Errors returned while creating a GPU watershed contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuWatershedError {
    InvalidExtent,
    ExtentTooLarge,
    ZeroIterationLimit,
}
impl std::fmt::Display for GpuWatershedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidExtent => "GPU watershed extent must be non-zero",
            Self::ExtentTooLarge => "GPU watershed extent is too large for host indexing",
            Self::ZeroIterationLimit => "GPU watershed iteration limit must be positive",
        })
    }
}
impl std::error::Error for GpuWatershedError {}

/// WGSL in-place wavefront propagation for a row-major `atomic<u32>` label buffer.
pub const GPU_WATERSHED_WGSL: &str = include_str!("shaders/gpu_watershed.wgsl");
