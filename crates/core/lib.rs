//! Backend-neutral semantic data types for MotionForge.
//!
//! This crate deliberately knows nothing about GPU APIs, media decoders, or host platform
//! details. It describes the spatial data that an execution backend may process.

use std::{
    collections::VecDeque,
    ops::{BitOr, BitOrAssign},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

/// Backend-neutral CPU-owned image buffers accepted by MotionForge pipelines.
pub mod frame {
    use super::{
        ColorMetadata, Extent, FrameDesc, PixelFormat, TextureDesc, TextureUsage, Timestamp,
    };

    /// Errors returned when constructing or validating a CPU image buffer.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum BufferError {
        /// Width or height is zero.
        InvalidDimensions { width: u32, height: u32 },
        /// The byte length does not match the declared dimensions and format.
        InvalidLength { expected: usize, actual: usize },
        /// The dimensions overflowed the host addressable byte count.
        SizeOverflow,
    }

    impl std::fmt::Display for BufferError {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::InvalidDimensions { width, height } => {
                    write!(
                        formatter,
                        "image dimensions must be non-zero, received {width}x{height}"
                    )
                }
                Self::InvalidLength { expected, actual } => {
                    write!(
                        formatter,
                        "image contains {actual} bytes, expected {expected}"
                    )
                }
                Self::SizeOverflow => formatter.write_str("image byte size overflowed usize"),
            }
        }
    }

    impl std::error::Error for BufferError {}

    /// A tightly packed, CPU-owned image buffer independent of FFmpeg, EXR, or a GPU backend.
    #[derive(Clone, Debug, PartialEq)]
    pub struct ImageBuffer {
        /// Image width in pixels.
        pub width: u32,
        /// Image height in pixels.
        pub height: u32,
        /// Packed pixel format.
        pub pixel_format: PixelFormat,
        /// Color interpretation of the packed channels.
        pub color: ColorMetadata,
        /// Tightly packed pixel bytes owned by the caller or buffer.
        pub pixels: Vec<u8>,
    }

    impl ImageBuffer {
        /// Creates a validated RGBA8 buffer from caller-owned bytes.
        pub fn rgba8(
            width: u32,
            height: u32,
            pixels: Vec<u8>,
            color: ColorMetadata,
        ) -> Result<Self, BufferError> {
            let image = Self {
                width,
                height,
                pixel_format: PixelFormat::Rgba8,
                color,
                pixels,
            };
            image.validate()?;
            Ok(image)
        }

        /// Validates dimensions and the packed byte length.
        pub fn validate(&self) -> Result<(), BufferError> {
            if self.width == 0 || self.height == 0 {
                return Err(BufferError::InvalidDimensions {
                    width: self.width,
                    height: self.height,
                });
            }
            let expected = (self.width as usize)
                .checked_mul(self.height as usize)
                .and_then(|pixels| pixels.checked_mul(self.pixel_format.bytes_per_texel()))
                .ok_or(BufferError::SizeOverflow)?;
            if self.pixels.len() != expected {
                return Err(BufferError::InvalidLength {
                    expected,
                    actual: self.pixels.len(),
                });
            }
            Ok(())
        }

        /// Returns the neutral frame descriptor used to build a graph upload.
        pub fn as_frame_desc(&self) -> FrameDesc {
            FrameDesc {
                image: TextureDesc {
                    dimension: super::ResourceDimension::D2,
                    extent: Extent::new_2d(self.width, self.height),
                    format: self.pixel_format,
                    usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
                    mip_levels: 1,
                    array_layers: 1,
                },
                color: self.color,
                timestamp: Timestamp(0.0),
                index: 0,
            }
        }
    }
}

pub use frame::{BufferError, ImageBuffer};

/// Errors returned when constructing temporal history storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistoryError {
    /// A history must retain at least one item.
    ZeroCapacity,
}

impl std::fmt::Display for HistoryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroCapacity => formatter.write_str("frame history capacity must be positive"),
        }
    }
}

impl std::error::Error for HistoryError {}

/// A bounded newest-first temporal history with explicit stream reset semantics.
pub struct FrameHistory<T> {
    capacity: usize,
    generation: u64,
    entries: VecDeque<T>,
}

impl<T> FrameHistory<T> {
    /// Creates an empty history with a fixed maximum number of entries.
    pub fn new(capacity: usize) -> Result<Self, HistoryError> {
        if capacity == 0 {
            return Err(HistoryError::ZeroCapacity);
        }
        Ok(Self {
            capacity,
            generation: 0,
            entries: VecDeque::with_capacity(capacity),
        })
    }

    /// Returns the maximum number of entries retained by this history.
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the number of entries currently retained.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether the history has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the stream generation, incremented whenever the history is reset.
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Appends an item and evicts the oldest item when capacity is exceeded.
    pub fn push(&mut self, value: T) -> Option<T> {
        self.entries.push_back(value);
        if self.entries.len() > self.capacity {
            self.entries.pop_front()
        } else {
            None
        }
    }

    /// Returns the oldest-to-newest history entries.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &T> {
        self.entries.iter()
    }

    /// Returns the newest retained item.
    pub fn newest(&self) -> Option<&T> {
        self.entries.back()
    }

    /// Clears all entries and marks the beginning of a new independent stream.
    pub fn reset(&mut self) {
        self.entries.clear();
        self.generation = self.generation.wrapping_add(1);
    }
}

/// Cooperative cancellation shared by decoders, effect runners, and application hosts.
#[derive(Clone, Debug, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    /// Creates a token in the not-cancelled state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Requests cancellation for every clone of this token.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Returns whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// A monotonic progress snapshot for a long-running frame operation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    /// Number of frames completed so far.
    pub processed_frames: u64,
    /// Total frames when the source can provide one.
    pub total_frames: Option<u64>,
}

impl Progress {
    /// Creates an indeterminate progress snapshot.
    pub const fn indeterminate(processed_frames: u64) -> Self {
        Self {
            processed_frames,
            total_frames: None,
        }
    }

    /// Returns a normalized fraction when the total is known and non-zero.
    pub fn fraction(self) -> Option<f32> {
        self.total_frames
            .filter(|total| *total > 0)
            .map(|total| (self.processed_frames as f32 / total as f32).clamp(0.0, 1.0))
    }
}

/// Receives progress without imposing a logging, UI, or async runtime dependency.
pub trait ProgressReporter {
    /// Receives the latest progress snapshot.
    fn report(&mut self, progress: Progress);
}

impl<F> ProgressReporter for F
where
    F: FnMut(Progress),
{
    fn report(&mut self, progress: Progress) {
        self(progress);
    }
}

/// Defines how an effect reacts when a frame stream is discontinuous.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DiscontinuityPolicy {
    /// Drop temporal state before processing the next frame.
    #[default]
    ResetHistory,
    /// Keep the latest temporal state and continue processing.
    HoldLast,
    /// Reject the discontinuity so the host can restart or reconfigure the effect.
    Reject,
}

/// Temporal scheduling requirements declared by an effect or effect chain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TemporalRequirements {
    /// Number of previous frames an effect may read.
    pub history: usize,
    /// Number of future frames an effect may require.
    pub lookahead: usize,
    /// Number of frames by which output is delayed relative to input.
    pub latency: usize,
    /// Policy applied when timestamps or frame indices are discontinuous.
    pub discontinuity: DiscontinuityPolicy,
}

/// Result of comparing a frame with the preceding frame in a timeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FrameContinuity {
    /// The first frame after construction or reset.
    Start,
    /// Index and timestamp satisfy the configured timeline contract.
    Continuous,
    /// The frame does not satisfy the configured index or timestamp contract.
    Discontinuity {
        /// Previously observed frame index.
        previous_index: u64,
        /// Newly observed frame index.
        current_index: u64,
        /// Previously observed timestamp in seconds.
        previous_timestamp: f64,
        /// Newly observed timestamp in seconds.
        current_timestamp: f64,
    },
}

/// Tracks frame index and timestamp continuity without retaining pixel data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameTimeline {
    frame_duration: Option<f64>,
    timestamp_tolerance: f64,
    last: Option<(u64, Timestamp)>,
    generation: u64,
}

impl FrameTimeline {
    /// Creates a timeline tracker.
    ///
    /// `frame_duration` is `None` for variable-rate input. The tolerance is applied to the
    /// expected timestamp delta and must be finite and non-negative.
    pub fn new(
        frame_duration: Option<f64>,
        timestamp_tolerance: f64,
    ) -> Result<Self, TimelineError> {
        if frame_duration.is_some_and(|value| !value.is_finite() || value <= 0.0)
            || !timestamp_tolerance.is_finite()
            || timestamp_tolerance < 0.0
        {
            return Err(TimelineError::InvalidConfiguration);
        }
        Ok(Self {
            frame_duration,
            timestamp_tolerance,
            last: None,
            generation: 0,
        })
    }

    /// Returns the stream generation, incremented by [`Self::reset`].
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Clears the observed position and starts a new independent timeline.
    pub fn reset(&mut self) {
        self.last = None;
        self.generation = self.generation.wrapping_add(1);
    }

    /// Observes a frame descriptor and classifies its continuity.
    pub fn observe(&mut self, frame: FrameDesc) -> FrameContinuity {
        let result = match self.last {
            None => FrameContinuity::Start,
            Some((previous_index, previous_timestamp)) => {
                let index_continuous = frame.index == previous_index.saturating_add(1);
                let delta = frame.timestamp.0 - previous_timestamp.0;
                let timestamp_continuous = delta.is_finite()
                    && delta > 0.0
                    && self.frame_duration.is_none_or(|duration| {
                        (delta - duration).abs() <= self.timestamp_tolerance
                    });
                if index_continuous && timestamp_continuous {
                    FrameContinuity::Continuous
                } else {
                    FrameContinuity::Discontinuity {
                        previous_index,
                        current_index: frame.index,
                        previous_timestamp: previous_timestamp.0,
                        current_timestamp: frame.timestamp.0,
                    }
                }
            }
        };
        self.last = Some((frame.index, frame.timestamp));
        result
    }
}

/// Errors returned when constructing a frame timeline tracker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimelineError {
    /// Duration or timestamp tolerance is non-finite or outside the supported range.
    InvalidConfiguration,
}

impl std::fmt::Display for TimelineError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfiguration => {
                formatter.write_str("frame timeline configuration is invalid")
            }
        }
    }
}

impl std::error::Error for TimelineError {}

impl TemporalRequirements {
    /// Creates an explicit temporal contract.
    pub const fn new(
        history: usize,
        lookahead: usize,
        latency: usize,
        discontinuity: DiscontinuityPolicy,
    ) -> Self {
        Self {
            history,
            lookahead,
            latency,
            discontinuity,
        }
    }

    /// Combines sequential effect requirements into one host scheduling contract.
    pub fn combine(self, other: Self) -> Self {
        Self {
            history: self.history.max(other.history),
            lookahead: self.lookahead.max(other.lookahead),
            latency: self.latency.saturating_add(other.latency),
            discontinuity: stronger_discontinuity(self.discontinuity, other.discontinuity),
        }
    }
}

/// Action selected by a temporal host before processing the next frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemporalFrameAction {
    /// The first frame of a stream has no previous history.
    Start,
    /// The frame is continuous with the previously observed frame.
    Continue,
    /// Temporal state must be cleared before processing this frame.
    ResetHistory,
    /// The discontinuity is accepted while retaining the latest history.
    HoldHistory,
}

/// Error returned when a temporal contract rejects a discontinuity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalScheduleError {
    /// The continuity classification that caused rejection.
    pub discontinuity: FrameContinuity,
}

impl std::fmt::Display for TemporalScheduleError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("temporal schedule rejected a discontinuous frame")
    }
}

impl std::error::Error for TemporalScheduleError {}

/// Backend-neutral temporal session policy for frame hosts.
pub struct TemporalScheduler {
    timeline: FrameTimeline,
    requirements: TemporalRequirements,
}

impl TemporalScheduler {
    /// Creates a scheduler from a timeline configuration and effect requirements.
    pub fn new(
        frame_duration: Option<f64>,
        timestamp_tolerance: f64,
        requirements: TemporalRequirements,
    ) -> Result<Self, TimelineError> {
        Ok(Self {
            timeline: FrameTimeline::new(frame_duration, timestamp_tolerance)?,
            requirements,
        })
    }

    /// Returns the requirements used to choose discontinuity actions.
    pub const fn requirements(&self) -> TemporalRequirements {
        self.requirements
    }

    /// Returns the current stream generation.
    pub const fn generation(&self) -> u64 {
        self.timeline.generation()
    }

    /// Classifies a frame and selects the host action required by the temporal contract.
    pub fn observe(
        &mut self,
        frame: FrameDesc,
    ) -> Result<TemporalFrameAction, TemporalScheduleError> {
        let continuity = self.timeline.observe(frame);
        match continuity {
            FrameContinuity::Start => Ok(TemporalFrameAction::Start),
            FrameContinuity::Continuous => Ok(TemporalFrameAction::Continue),
            FrameContinuity::Discontinuity { .. } => match self.requirements.discontinuity {
                DiscontinuityPolicy::ResetHistory => {
                    self.timeline.reset();
                    self.timeline.observe(frame);
                    Ok(TemporalFrameAction::ResetHistory)
                }
                DiscontinuityPolicy::HoldLast => Ok(TemporalFrameAction::HoldHistory),
                DiscontinuityPolicy::Reject => Err(TemporalScheduleError {
                    discontinuity: continuity,
                }),
            },
        }
    }

    /// Resets the timeline and starts a new independent stream generation.
    pub fn reset(&mut self) {
        self.timeline.reset();
    }
}

fn stronger_discontinuity(
    left: DiscontinuityPolicy,
    right: DiscontinuityPolicy,
) -> DiscontinuityPolicy {
    use DiscontinuityPolicy::{HoldLast, Reject, ResetHistory};
    match (left, right) {
        (Reject, _) | (_, Reject) => Reject,
        (ResetHistory, _) | (_, ResetHistory) => ResetHistory,
        (HoldLast, HoldLast) => HoldLast,
    }
}

/// A three-dimensional extent. Two-dimensional images use `depth = 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Extent {
    /// Number of texels or elements along the horizontal axis.
    pub width: u32,
    /// Number of texels or elements along the vertical axis.
    pub height: u32,
    /// Number of slices along the depth axis.
    pub depth: u32,
}

impl Extent {
    /// Creates a two-dimensional extent.
    pub const fn new_2d(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            depth: 1,
        }
    }

    /// Creates a three-dimensional extent.
    pub const fn new_3d(width: u32, height: u32, depth: u32) -> Self {
        Self {
            width,
            height,
            depth,
        }
    }

    /// Returns the number of elements in the extent when it fits in `usize`.
    pub fn element_count(self) -> Option<usize> {
        (self.width as usize)
            .checked_mul(self.height as usize)?
            .checked_mul(self.depth as usize)
    }
}

/// The dimensionality of a texture resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceDimension {
    /// One-dimensional texture or buffer-like image.
    D1,
    /// Two-dimensional image or video frame.
    D2,
    /// Three-dimensional volume texture.
    D3,
}

/// Canonical pixel and storage formats understood by the semantic layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum PixelFormat {
    /// Four normalized 8-bit channels.
    Rgba8 = 1,
    /// Four unsigned 16-bit channels.
    Rgba16 = 2,
    /// Four half-precision floating-point channels.
    Rgba16Float = 3,
    /// Four single-precision floating-point channels.
    Rgba32Float = 4,
}

impl PixelFormat {
    /// Returns the packed byte size of one texel.
    pub const fn bytes_per_texel(self) -> usize {
        match self {
            Self::Rgba8 => 4,
            Self::Rgba16 | Self::Rgba16Float => 8,
            Self::Rgba32Float => 16,
        }
    }

    /// Returns the packed byte size of one pixel.
    pub const fn bytes_per_pixel(self) -> usize {
        self.bytes_per_texel()
    }

    /// Returns the stable code used by MotionForge raw-frame caches.
    pub const fn cache_code(self) -> u32 {
        self as u32
    }

    /// Decodes a stable raw-frame cache format code.
    pub const fn from_cache_code(value: u32) -> Option<Self> {
        match value {
            1 => Some(Self::Rgba8),
            2 => Some(Self::Rgba16),
            3 => Some(Self::Rgba16Float),
            4 => Some(Self::Rgba32Float),
            _ => None,
        }
    }
}

/// Texture usages requested by a graph resource.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureUsage(u32);

impl TextureUsage {
    /// The texture can be sampled by a shader.
    pub const SAMPLED: Self = Self(1 << 0);
    /// The texture can be written by a compute or raster operation.
    pub const STORAGE: Self = Self(1 << 1);
    /// The texture can be used as a render target.
    pub const COLOR_ATTACHMENT: Self = Self(1 << 2);
    /// The texture can receive uploaded host data.
    pub const COPY_DST: Self = Self(1 << 3);
    /// The texture can be copied to a host-visible staging resource.
    pub const COPY_SRC: Self = Self(1 << 4);

    /// Returns whether this set contains every flag in `required`.
    pub const fn contains(self, required: Self) -> bool {
        self.0 & required.0 == required.0
    }
}

impl BitOr for TextureUsage {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for TextureUsage {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Metadata describing how pixel values should be interpreted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColorMetadata {
    /// The transfer and primaries model of the pixels.
    pub color_space: ColorSpace,
    /// The alpha channel interpretation.
    pub alpha_mode: AlphaMode,
}

/// Common color spaces supported by the semantic layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColorSpace {
    /// Standard dynamic-range sRGB data.
    Srgb,
    /// Linear-light values.
    Linear,
    /// Rec. 709 video values.
    Rec709,
    /// Rec. 2020 video values.
    Rec2020,
}

/// Alpha channel interpretation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AlphaMode {
    /// Alpha is not meaningful for the resource.
    Opaque,
    /// RGB values are stored independently of alpha.
    Straight,
    /// RGB values are multiplied by alpha.
    Premultiplied,
}

/// A monotonic presentation timestamp represented in seconds.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Timestamp(pub f64);

/// Description of a logical texture resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureDesc {
    /// Texture dimensionality.
    pub dimension: ResourceDimension,
    /// Texture extent.
    pub extent: Extent,
    /// Texel storage format.
    pub format: PixelFormat,
    /// Requested backend usages.
    pub usage: TextureUsage,
    /// Number of mip levels.
    pub mip_levels: u32,
    /// Number of array layers.
    pub array_layers: u32,
}

impl TextureDesc {
    /// Creates a conventional 2D texture descriptor with one mip and one layer.
    pub const fn rgba8_2d(width: u32, height: u32, usage: TextureUsage) -> Self {
        Self {
            dimension: ResourceDimension::D2,
            extent: Extent::new_2d(width, height),
            format: PixelFormat::Rgba8,
            usage,
            mip_levels: 1,
            array_layers: 1,
        }
    }

    /// Creates a conventional 3D RGBA8 texture descriptor with one mip and one layer.
    pub const fn rgba8_3d(width: u32, height: u32, depth: u32, usage: TextureUsage) -> Self {
        Self {
            dimension: ResourceDimension::D3,
            extent: Extent::new_3d(width, height, depth),
            format: PixelFormat::Rgba8,
            usage,
            mip_levels: 1,
            array_layers: 1,
        }
    }

    /// Creates a conventional 2D RGBA32Float texture with one mip and one layer.
    pub const fn rgba32_float_2d(width: u32, height: u32, usage: TextureUsage) -> Self {
        Self {
            dimension: ResourceDimension::D2,
            extent: Extent::new_2d(width, height),
            format: PixelFormat::Rgba32Float,
            usage,
            mip_levels: 1,
            array_layers: 1,
        }
    }

    /// Returns the tightly packed byte size of one full resource allocation.
    pub fn byte_size(self) -> Option<usize> {
        let mut width = self.extent.width;
        let mut height = self.extent.height;
        let mut depth = self.extent.depth;
        let mut texels = 0usize;
        for _ in 0..self.mip_levels {
            texels = texels.checked_add(
                (width as usize)
                    .checked_mul(height as usize)?
                    .checked_mul(depth as usize)?,
            )?;
            width = width.saturating_div(2).max(1);
            height = height.saturating_div(2).max(1);
            depth = depth.saturating_div(2).max(1);
        }
        texels
            .checked_mul(self.array_layers as usize)?
            .checked_mul(self.format.bytes_per_texel())
    }

    /// Validates this descriptor and checks its packed size against a memory budget.
    pub fn validate_with_budget(self, budget: MemoryBudget) -> Result<(), DescriptorError> {
        self.validate()?;
        let bytes = self.byte_size().ok_or(DescriptorError::SizeOverflow)?;
        budget.check(bytes).map_err(DescriptorError::Budget)
    }

    /// Validates dimensions and subresource counts.
    pub fn validate(self) -> Result<(), DescriptorError> {
        if self.extent.width == 0 || self.extent.height == 0 || self.extent.depth == 0 {
            return Err(DescriptorError::ZeroExtent);
        }
        if self.mip_levels == 0 {
            return Err(DescriptorError::ZeroMipLevels);
        }
        if self.array_layers == 0 {
            return Err(DescriptorError::ZeroArrayLayers);
        }
        if matches!(self.dimension, ResourceDimension::D1)
            && (self.extent.height != 1 || self.extent.depth != 1)
        {
            return Err(DescriptorError::InvalidDimensionExtent {
                dimension: self.dimension,
                extent: self.extent,
            });
        }
        if matches!(self.dimension, ResourceDimension::D2) && self.extent.depth != 1 {
            return Err(DescriptorError::InvalidDimensionExtent {
                dimension: self.dimension,
                extent: self.extent,
            });
        }
        Ok(())
    }
}

/// Description of a semantic video frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameDesc {
    /// The frame's image resource description.
    pub image: TextureDesc,
    /// Color interpretation for the frame.
    pub color: ColorMetadata,
    /// Presentation timestamp.
    pub timestamp: Timestamp,
    /// Decode-order index.
    pub index: u64,
}

impl FrameDesc {
    /// Validates the frame image and ensures it is two-dimensional.
    pub fn validate(self) -> Result<(), DescriptorError> {
        self.image.validate()?;
        if self.image.dimension != ResourceDimension::D2 {
            return Err(DescriptorError::FrameMustBeTwoDimensional);
        }
        if !self.timestamp.0.is_finite() {
            return Err(DescriptorError::InvalidTimestamp);
        }
        Ok(())
    }
}

/// Semantic role of a channel in a multi-channel image resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChannelRole {
    /// Red color component.
    Red,
    /// Green color component.
    Green,
    /// Blue color component.
    Blue,
    /// Alpha or coverage component.
    Alpha,
    /// Luminance or scalar intensity component.
    Luminance,
    /// Depth in the image or scene coordinate space.
    Depth,
    /// Binary or soft mask coverage.
    Mask,
    /// Horizontal motion component in pixels per frame.
    MotionX,
    /// Vertical motion component in pixels per frame.
    MotionY,
    /// Motion confidence or validity component.
    Confidence,
    /// Integer or categorical label component.
    Label,
    /// Application-defined channel role.
    Custom(u16),
}

/// Direction in which a motion vector maps a pixel between two frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MotionVectorConvention {
    /// The vector maps a pixel in the reference frame to its location in the current frame.
    ReferenceToCurrent,
    /// The vector maps a pixel in the current frame to its sampling location in the reference
    /// frame.
    CurrentToReference,
}

/// Units used by a motion-vector field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MotionVectorUnits {
    /// Displacement measured in source pixels per frame.
    PixelsPerFrame,
    /// Displacement normalized to the image width and height.
    Normalized,
}

/// Semantic contract for a two-channel motion-vector image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MotionFieldDesc {
    /// Image extent covered by the field.
    pub extent: Extent,
    /// Direction used to interpret each vector.
    pub convention: MotionVectorConvention,
    /// Units stored in the field channels.
    pub units: MotionVectorUnits,
}

impl MotionFieldDesc {
    /// Creates a motion-field contract for a non-empty image extent.
    pub const fn new(
        extent: Extent,
        convention: MotionVectorConvention,
        units: MotionVectorUnits,
    ) -> Result<Self, DescriptorError> {
        if extent.width == 0 || extent.height == 0 {
            Err(DescriptorError::ZeroExtent)
        } else {
            Ok(Self {
                extent,
                convention,
                units,
            })
        }
    }
}

/// Semantic contract for a scalar confidence or validity field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConfidenceFieldDesc {
    /// Image extent covered by the confidence values.
    pub extent: Extent,
    /// Whether values represent a normalized confidence score or a binary validity mask.
    pub normalized: bool,
}

impl ConfidenceFieldDesc {
    /// Creates a normalized confidence-field contract for a non-empty image extent.
    pub const fn normalized(extent: Extent) -> Result<Self, DescriptorError> {
        if extent.width == 0 || extent.height == 0 {
            Err(DescriptorError::ZeroExtent)
        } else {
            Ok(Self {
                extent,
                normalized: true,
            })
        }
    }

    /// Creates a binary validity-field contract for a non-empty image extent.
    pub const fn validity(extent: Extent) -> Result<Self, DescriptorError> {
        if extent.width == 0 || extent.height == 0 {
            Err(DescriptorError::ZeroExtent)
        } else {
            Ok(Self {
                extent,
                normalized: false,
            })
        }
    }
}

/// High-level interpretation of an image resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageKind {
    /// RGB or RGBA color data.
    Color,
    /// Binary or soft mask data.
    Mask,
    /// Geometric depth data.
    Depth,
    /// Two-dimensional motion field data.
    Flow,
    /// Scalar confidence or weight data.
    Confidence,
    /// Integer or categorical labels.
    Labels,
    /// Data with no predefined semantic interpretation.
    Generic,
}

/// Semantic image descriptor layered over a backend-neutral texture descriptor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageDesc {
    /// Physical resource descriptor.
    pub texture: TextureDesc,
    /// Interpretation of the image values.
    pub kind: ImageKind,
    /// Color and alpha metadata, when meaningful for this image.
    pub color: ColorMetadata,
    /// Roles for the packed channels, in storage order.
    pub channels: Vec<ChannelRole>,
}

impl ImageDesc {
    /// Creates a semantic image descriptor after validating its channels and texture.
    pub fn new(
        texture: TextureDesc,
        kind: ImageKind,
        color: ColorMetadata,
        channels: Vec<ChannelRole>,
    ) -> Result<Self, DescriptorError> {
        texture.validate()?;
        if channels.is_empty() || channels.len() > 4 {
            return Err(DescriptorError::InvalidChannelCount {
                actual: channels.len(),
            });
        }
        Ok(Self {
            texture,
            kind,
            color,
            channels,
        })
    }

    /// Creates a conventional RGBA8 color image descriptor.
    pub fn rgba8_color(width: u32, height: u32) -> Result<Self, DescriptorError> {
        Self::new(
            TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED),
            ImageKind::Color,
            ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Straight,
            },
            vec![
                ChannelRole::Red,
                ChannelRole::Green,
                ChannelRole::Blue,
                ChannelRole::Alpha,
            ],
        )
    }

    /// Creates a two-channel flow-field descriptor using half-float storage.
    pub fn flow_rgba16_float(width: u32, height: u32) -> Result<Self, DescriptorError> {
        Self::new(
            TextureDesc {
                dimension: ResourceDimension::D2,
                extent: Extent::new_2d(width, height),
                format: PixelFormat::Rgba16Float,
                usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
                mip_levels: 1,
                array_layers: 1,
            },
            ImageKind::Flow,
            ColorMetadata {
                color_space: ColorSpace::Linear,
                alpha_mode: AlphaMode::Opaque,
            },
            vec![ChannelRole::MotionX, ChannelRole::MotionY],
        )
    }

    /// Creates a scalar confidence image descriptor using normalized half-float storage.
    pub fn confidence_rgba16_float(width: u32, height: u32) -> Result<Self, DescriptorError> {
        Self::new(
            TextureDesc {
                dimension: ResourceDimension::D2,
                extent: Extent::new_2d(width, height),
                format: PixelFormat::Rgba16Float,
                usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
                mip_levels: 1,
                array_layers: 1,
            },
            ImageKind::Confidence,
            ColorMetadata {
                color_space: ColorSpace::Linear,
                alpha_mode: AlphaMode::Opaque,
            },
            vec![ChannelRole::Confidence],
        )
    }

    /// Returns the image extent.
    pub const fn extent(&self) -> Extent {
        self.texture.extent
    }
}

/// An integer region of interest in image pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Roi {
    /// Inclusive top-left coordinate.
    pub x: u32,
    /// Inclusive top-left coordinate.
    pub y: u32,
    /// Region width in pixels.
    pub width: u32,
    /// Region height in pixels.
    pub height: u32,
}

impl Roi {
    /// Creates a region of interest, rejecting empty or overflowing regions.
    pub fn new(x: u32, y: u32, width: u32, height: u32) -> Result<Self, RoiError> {
        if width == 0 || height == 0 {
            return Err(RoiError::Empty);
        }
        x.checked_add(width).ok_or(RoiError::Overflow)?;
        y.checked_add(height).ok_or(RoiError::Overflow)?;
        Ok(Self {
            x,
            y,
            width,
            height,
        })
    }

    /// Returns the exclusive right and bottom coordinates.
    pub fn end(self) -> Result<(u32, u32), RoiError> {
        Ok((
            self.x.checked_add(self.width).ok_or(RoiError::Overflow)?,
            self.y.checked_add(self.height).ok_or(RoiError::Overflow)?,
        ))
    }

    /// Clips this region to an image extent, or returns `None` if there is no overlap.
    pub fn clipped_to(self, extent: Extent) -> Option<Self> {
        let (end_x, end_y) = self.end().ok()?;
        let x = self.x.min(extent.width);
        let y = self.y.min(extent.height);
        let right = end_x.min(extent.width);
        let bottom = end_y.min(extent.height);
        if right <= x || bottom <= y {
            None
        } else {
            Some(Self {
                x,
                y,
                width: right - x,
                height: bottom - y,
            })
        }
    }

    /// Returns whether two non-empty regions overlap.
    pub fn intersects(self, other: Self) -> bool {
        let Ok((self_end_x, self_end_y)) = self.end() else {
            return false;
        };
        let Ok((other_end_x, other_end_y)) = other.end() else {
            return false;
        };
        self.x < other_end_x && other.x < self_end_x && self.y < other_end_y && other.y < self_end_y
    }
}

/// A regular tile layout with a required neighborhood halo.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileShape {
    /// Tile width excluding halo pixels.
    pub width: u32,
    /// Tile height excluding halo pixels.
    pub height: u32,
    /// Pixels needed around each tile for neighborhood operations.
    pub halo: u32,
}

impl TileShape {
    /// Creates a tile layout after validating non-zero dimensions.
    pub const fn new(width: u32, height: u32, halo: u32) -> Result<Self, TileError> {
        if width == 0 || height == 0 {
            return Err(TileError::Empty);
        }
        let largest_dimension = if width > height { width } else { height };
        if halo > largest_dimension {
            return Err(TileError::HaloTooLarge {
                halo,
                width,
                height,
            });
        }
        Ok(Self {
            width,
            height,
            halo,
        })
    }

    /// Returns the tile's full processing extent including its halo on both sides.
    pub fn expanded_extent(self) -> Result<Extent, TileError> {
        let diameter = self.halo.checked_mul(2).ok_or(TileError::Overflow)?;
        Ok(Extent::new_2d(
            self.width
                .checked_add(diameter)
                .ok_or(TileError::Overflow)?,
            self.height
                .checked_add(diameter)
                .ok_or(TileError::Overflow)?,
        ))
    }
}

/// Border behavior used when a tile halo extends outside an image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BorderPolicy {
    /// Repeat the nearest valid pixel.
    Clamp,
    /// Reflect coordinates at the image boundary.
    Mirror,
    /// Wrap coordinates around the opposite edge.
    Wrap,
    /// Fill out-of-bounds samples with a constant RGBA value.
    Constant([f32; 4]),
    /// Fill out-of-bounds samples with transparent black.
    Transparent,
}

/// Integer tile coordinate in a [`TileGrid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileCoord {
    /// Horizontal tile index.
    pub x: u32,
    /// Vertical tile index.
    pub y: u32,
}

/// A tile's core region and clipped source region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileWindow {
    /// Tile coordinate in the grid.
    pub coord: TileCoord,
    /// Output region written by the tile operation.
    pub core: Roi,
    /// In-bounds source region including the available halo.
    pub source: Roi,
    /// Missing halo pixels on the left, top, right, and bottom edges.
    pub padding: [u32; 4],
}

/// Deterministic 2D tile scheduler contract independent of backend allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileGrid {
    /// Full image extent being tiled.
    pub extent: Extent,
    /// Core tile dimensions and halo.
    pub shape: TileShape,
}

impl TileGrid {
    /// Creates a tile grid for a non-empty 2D image.
    pub fn new(extent: Extent, shape: TileShape) -> Result<Self, TileGridError> {
        if extent.width == 0 || extent.height == 0 || extent.depth != 1 {
            return Err(TileGridError::InvalidExtent);
        }
        Ok(Self { extent, shape })
    }

    /// Returns the number of tiles along the horizontal axis.
    pub const fn columns(self) -> u32 {
        self.extent.width.div_ceil(self.shape.width)
    }

    /// Returns the number of tiles along the vertical axis.
    pub const fn rows(self) -> u32 {
        self.extent.height.div_ceil(self.shape.height)
    }

    /// Returns the total tile count when it fits in `usize`.
    pub fn len(self) -> Option<usize> {
        (self.columns() as usize).checked_mul(self.rows() as usize)
    }

    /// Returns whether the grid contains no tiles.
    pub const fn is_empty(self) -> bool {
        self.columns() == 0 || self.rows() == 0
    }

    /// Iterates tiles in row-major order.
    pub const fn tiles(self) -> TileIter {
        TileIter {
            grid: self,
            next: 0,
        }
    }

    /// Returns tile windows whose output cores intersect the requested region of interest.
    ///
    /// Source windows retain their full halo, allowing a tiled backend to skip unrelated output
    /// tiles without changing the border contract of the effect.
    pub fn windows_for_roi(self, roi: Roi) -> Result<Vec<TileWindow>, TileGridError> {
        let roi = roi
            .clipped_to(self.extent)
            .ok_or(TileGridError::InvalidExtent)?;
        self.tiles()
            .map(|coord| self.window(coord))
            .filter_map(|window| match window {
                Ok(window) if window.core.intersects(roi) => Some(Ok(window)),
                Ok(_) => None,
                Err(error) => Some(Err(error)),
            })
            .collect()
    }

    /// Returns the core and in-bounds halo window for a tile coordinate.
    pub fn window(self, coord: TileCoord) -> Result<TileWindow, TileGridError> {
        if coord.x >= self.columns() || coord.y >= self.rows() {
            return Err(TileGridError::OutOfBounds { coord });
        }
        let core_x = coord
            .x
            .checked_mul(self.shape.width)
            .ok_or(TileGridError::Overflow)?;
        let core_y = coord
            .y
            .checked_mul(self.shape.height)
            .ok_or(TileGridError::Overflow)?;
        let core = Roi {
            x: core_x,
            y: core_y,
            width: self.shape.width.min(self.extent.width - core_x),
            height: self.shape.height.min(self.extent.height - core_y),
        };
        let halo = self.shape.halo;
        let source_x = core.x.saturating_sub(halo);
        let source_y = core.y.saturating_sub(halo);
        let source_right = core
            .x
            .saturating_add(core.width)
            .saturating_add(halo)
            .min(self.extent.width);
        let source_bottom = core
            .y
            .saturating_add(core.height)
            .saturating_add(halo)
            .min(self.extent.height);
        let source = Roi {
            x: source_x,
            y: source_y,
            width: source_right - source_x,
            height: source_bottom - source_y,
        };
        Ok(TileWindow {
            coord,
            core,
            source,
            padding: [
                halo - (core.x - source.x),
                halo - (core.y - source.y),
                halo - (source_right - (core.x + core.width)),
                halo - (source_bottom - (core.y + core.height)),
            ],
        })
    }
}

/// Row-major iterator over a tile grid.
#[derive(Clone, Copy, Debug)]
pub struct TileIter {
    grid: TileGrid,
    next: u64,
}

impl Iterator for TileIter {
    type Item = TileCoord;

    fn next(&mut self) -> Option<Self::Item> {
        let total = u64::from(self.grid.columns()) * u64::from(self.grid.rows());
        if self.next >= total {
            return None;
        }
        let index = self.next;
        self.next += 1;
        Some(TileCoord {
            x: (index % u64::from(self.grid.columns())) as u32,
            y: (index / u64::from(self.grid.columns())) as u32,
        })
    }
}

/// Errors from tile-grid construction and lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileGridError {
    /// The grid extent is not a non-empty 2D extent.
    InvalidExtent,
    /// The tile coordinate is outside the grid.
    OutOfBounds { coord: TileCoord },
    /// A tile coordinate calculation overflowed.
    Overflow,
}

impl std::fmt::Display for TileGridError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidExtent => formatter.write_str("tile grid requires a non-empty 2D extent"),
            Self::OutOfBounds { coord } => {
                write!(formatter, "tile coordinate {coord:?} is out of bounds")
            }
            Self::Overflow => formatter.write_str("tile grid coordinate calculation overflowed"),
        }
    }
}

impl std::error::Error for TileGridError {}

/// A memory budget used by hosts before requesting large logical resources.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MemoryBudget {
    /// Maximum number of bytes available to the operation.
    pub bytes: usize,
}

impl MemoryBudget {
    /// Creates a finite memory budget.
    pub const fn new(bytes: usize) -> Self {
        Self { bytes }
    }

    /// Checks whether a requested allocation fits this budget.
    pub const fn check(self, requested: usize) -> Result<(), AllocationError> {
        if requested > self.bytes {
            Err(AllocationError::BudgetExceeded {
                requested,
                budget: self.bytes,
            })
        } else {
            Ok(())
        }
    }
}

/// Errors from semantic ROI and tile construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoiError {
    /// A region has zero width or height.
    Empty,
    /// A region endpoint overflowed `u32` coordinates.
    Overflow,
}

impl std::fmt::Display for RoiError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => formatter.write_str("region of interest must be non-empty"),
            Self::Overflow => formatter.write_str("region of interest coordinates overflow"),
        }
    }
}

impl std::error::Error for RoiError {}

/// Errors from semantic tile construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileError {
    /// A tile has zero width or height.
    Empty,
    /// A tile dimension or halo calculation overflowed.
    Overflow,
    /// A halo is larger than the tile's largest dimension.
    HaloTooLarge { halo: u32, width: u32, height: u32 },
}

impl std::fmt::Display for TileError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => formatter.write_str("tile dimensions must be non-zero"),
            Self::Overflow => formatter.write_str("tile dimensions overflow"),
            Self::HaloTooLarge {
                halo,
                width,
                height,
            } => write!(
                formatter,
                "tile halo {halo} exceeds the largest tile dimension {width}x{height}"
            ),
        }
    }
}

impl std::error::Error for TileError {}

/// Errors from semantic memory-budget checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationError {
    /// A request exceeds the host-provided budget.
    BudgetExceeded { requested: usize, budget: usize },
}

impl std::fmt::Display for AllocationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BudgetExceeded { requested, budget } => {
                write!(
                    formatter,
                    "requested {requested} bytes exceeds budget {budget}"
                )
            }
        }
    }
}

impl std::error::Error for AllocationError {}

/// Errors returned when a semantic resource descriptor is invalid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorError {
    /// An extent contains a zero axis.
    ZeroExtent,
    /// A descriptor requested no mip levels.
    ZeroMipLevels,
    /// A descriptor requested no array layers.
    ZeroArrayLayers,
    /// The extent does not match the requested dimensionality.
    InvalidDimensionExtent {
        /// Requested dimensionality.
        dimension: ResourceDimension,
        /// Invalid extent.
        extent: Extent,
    },
    /// A semantic video frame must use a 2D texture.
    FrameMustBeTwoDimensional,
    /// A frame timestamp must be finite.
    InvalidTimestamp,
    /// A semantic image must declare between one and four packed channels.
    InvalidChannelCount { actual: usize },
    /// The descriptor size overflowed the host representation.
    SizeOverflow,
    /// The descriptor exceeds the caller-provided memory budget.
    Budget(AllocationError),
}

impl std::fmt::Display for DescriptorError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroExtent => formatter.write_str("resource extent must be non-zero"),
            Self::ZeroMipLevels => formatter.write_str("resource must have at least one mip level"),
            Self::ZeroArrayLayers => {
                formatter.write_str("resource must have at least one array layer")
            }
            Self::InvalidDimensionExtent { dimension, extent } => {
                write!(formatter, "extent {extent:?} is invalid for {dimension:?}")
            }
            Self::FrameMustBeTwoDimensional => {
                formatter.write_str("video frames must be two-dimensional")
            }
            Self::InvalidTimestamp => formatter.write_str("frame timestamp must be finite"),
            Self::InvalidChannelCount { actual } => {
                write!(
                    formatter,
                    "semantic image has invalid channel count {actual}"
                )
            }
            Self::SizeOverflow => formatter.write_str("resource byte size overflows host limits"),
            Self::Budget(error) => write!(formatter, "resource allocation rejected: {error}"),
        }
    }
}

impl std::error::Error for DescriptorError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_2d_frame_descriptor() {
        let descriptor = FrameDesc {
            image: TextureDesc::rgba8_2d(1920, 1080, TextureUsage::SAMPLED),
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };

        assert_eq!(descriptor.validate(), Ok(()));
    }

    #[test]
    fn accepts_3d_extent_but_rejects_it_as_a_video_frame() {
        let texture = TextureDesc {
            dimension: ResourceDimension::D3,
            extent: Extent::new_3d(16, 16, 8),
            format: PixelFormat::Rgba16Float,
            usage: TextureUsage::STORAGE,
            mip_levels: 1,
            array_layers: 1,
        };

        assert_eq!(texture.validate(), Ok(()));
        assert_eq!(
            (FrameDesc {
                image: texture,
                color: ColorMetadata {
                    color_space: ColorSpace::Linear,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            })
            .validate(),
            Err(DescriptorError::FrameMustBeTwoDimensional)
        );
    }

    #[test]
    fn cancellation_is_shared_and_progress_is_bounded() {
        let token = CancellationToken::new();
        let clone = token.clone();
        assert!(!clone.is_cancelled());
        token.cancel();
        assert!(clone.is_cancelled());

        let progress = Progress {
            processed_frames: 3,
            total_frames: Some(2),
        };
        assert_eq!(progress.fraction(), Some(1.0));
    }

    #[test]
    fn frame_history_is_bounded_and_reset_changes_generation() {
        assert!(matches!(
            FrameHistory::<u8>::new(0),
            Err(HistoryError::ZeroCapacity)
        ));

        let mut history = FrameHistory::new(2).unwrap();
        assert_eq!(history.push(1), None);
        assert_eq!(history.push(2), None);
        assert_eq!(history.push(3), Some(1));
        assert_eq!(history.iter().copied().collect::<Vec<_>>(), vec![2, 3]);
        assert_eq!(history.newest(), Some(&3));

        let generation = history.generation();
        history.reset();
        assert!(history.is_empty());
        assert_ne!(history.generation(), generation);
    }

    #[test]
    fn semantic_image_descriptors_preserve_channel_roles() {
        let color = ImageDesc::rgba8_color(1920, 1080).unwrap();
        assert_eq!(color.kind, ImageKind::Color);
        assert_eq!(color.channels.len(), 4);
        assert_eq!(color.extent(), Extent::new_2d(1920, 1080));

        let flow = ImageDesc::flow_rgba16_float(640, 480).unwrap();
        assert_eq!(flow.kind, ImageKind::Flow);
        assert_eq!(
            flow.channels,
            vec![ChannelRole::MotionX, ChannelRole::MotionY]
        );
    }

    #[test]
    fn motion_and_confidence_contracts_are_explicit_and_validate_extent() {
        let field = MotionFieldDesc::new(
            Extent::new_2d(1920, 1080),
            MotionVectorConvention::CurrentToReference,
            MotionVectorUnits::PixelsPerFrame,
        )
        .unwrap();
        assert_eq!(field.extent, Extent::new_2d(1920, 1080));
        assert_eq!(field.convention, MotionVectorConvention::CurrentToReference);
        assert_eq!(field.units, MotionVectorUnits::PixelsPerFrame);

        assert!(
            ConfidenceFieldDesc::normalized(Extent::new_2d(1920, 1080))
                .unwrap()
                .normalized
        );
        assert_eq!(
            ImageDesc::confidence_rgba16_float(1920, 1080).unwrap().kind,
            ImageKind::Confidence
        );
        assert_eq!(
            MotionFieldDesc::new(
                Extent::new_2d(0, 1080),
                MotionVectorConvention::ReferenceToCurrent,
                MotionVectorUnits::Normalized,
            ),
            Err(DescriptorError::ZeroExtent)
        );
        assert_eq!(
            ConfidenceFieldDesc::validity(Extent::new_2d(1920, 0)),
            Err(DescriptorError::ZeroExtent)
        );
    }

    #[test]
    fn roi_clipping_and_tile_halo_are_deterministic() {
        let roi = Roi::new(8, 6, 20, 12).unwrap();
        assert_eq!(
            roi.clipped_to(Extent::new_2d(16, 10)),
            Some(Roi {
                x: 8,
                y: 6,
                width: 8,
                height: 4,
            })
        );
        assert_eq!(
            Roi::new(20, 20, 2, 2)
                .unwrap()
                .clipped_to(Extent::new_2d(16, 16)),
            None
        );

        let tiles = TileShape::new(128, 64, 8).unwrap();
        assert_eq!(tiles.expanded_extent().unwrap(), Extent::new_2d(144, 80));
        assert!(matches!(
            TileShape::new(8, 8, 9),
            Err(TileError::HaloTooLarge { .. })
        ));
    }

    #[test]
    fn tile_grid_iterates_row_major_and_reports_edge_padding() {
        let shape = TileShape::new(4, 3, 1).unwrap();
        let grid = TileGrid::new(Extent::new_2d(9, 7), shape).unwrap();
        assert_eq!(grid.columns(), 3);
        assert_eq!(grid.rows(), 3);
        assert_eq!(grid.len(), Some(9));
        assert_eq!(
            grid.tiles().collect::<Vec<_>>(),
            vec![
                TileCoord { x: 0, y: 0 },
                TileCoord { x: 1, y: 0 },
                TileCoord { x: 2, y: 0 },
                TileCoord { x: 0, y: 1 },
                TileCoord { x: 1, y: 1 },
                TileCoord { x: 2, y: 1 },
                TileCoord { x: 0, y: 2 },
                TileCoord { x: 1, y: 2 },
                TileCoord { x: 2, y: 2 },
            ]
        );

        let window = grid.window(TileCoord { x: 2, y: 2 }).unwrap();
        assert_eq!(
            window.core,
            Roi {
                x: 8,
                y: 6,
                width: 1,
                height: 1
            }
        );
        assert_eq!(
            window.source,
            Roi {
                x: 7,
                y: 5,
                width: 2,
                height: 2
            }
        );
        assert_eq!(window.padding, [0, 0, 1, 1]);
        assert!(matches!(
            grid.window(TileCoord { x: 3, y: 0 }),
            Err(TileGridError::OutOfBounds { .. })
        ));
    }

    #[test]
    fn tile_grid_selects_only_roi_intersecting_cores() {
        let grid = TileGrid::new(Extent::new_2d(9, 7), TileShape::new(4, 3, 1).unwrap()).unwrap();
        let windows = grid.windows_for_roi(Roi::new(5, 4, 1, 1).unwrap()).unwrap();
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].coord, TileCoord { x: 1, y: 1 });
        assert_eq!(
            windows[0].source,
            Roi {
                x: 3,
                y: 2,
                width: 6,
                height: 5
            }
        );
    }

    #[test]
    fn memory_budget_rejects_overcommit() {
        let budget = MemoryBudget::new(1024);
        assert_eq!(budget.check(1024), Ok(()));
        assert_eq!(
            budget.check(1025),
            Err(AllocationError::BudgetExceeded {
                requested: 1025,
                budget: 1024,
            })
        );

        let texture = TextureDesc::rgba8_2d(16, 16, TextureUsage::SAMPLED);
        assert_eq!(texture.byte_size(), Some(1024));
        assert_eq!(texture.validate_with_budget(budget), Ok(()));
        assert!(matches!(
            TextureDesc::rgba8_2d(17, 16, TextureUsage::SAMPLED).validate_with_budget(budget),
            Err(DescriptorError::Budget(
                AllocationError::BudgetExceeded { .. }
            ))
        ));
    }

    #[test]
    fn byte_size_includes_mips_and_array_layers() {
        let texture = TextureDesc {
            dimension: ResourceDimension::D2,
            extent: Extent::new_2d(4, 4),
            format: PixelFormat::Rgba8,
            usage: TextureUsage::SAMPLED,
            mip_levels: 3,
            array_layers: 2,
        };
        assert_eq!(texture.byte_size(), Some((16 + 4 + 1) * 4 * 2));
    }

    #[test]
    fn frame_descriptor_rejects_non_finite_timestamps() {
        let image = TextureDesc::rgba8_2d(2, 2, TextureUsage::SAMPLED);
        for timestamp in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let frame = FrameDesc {
                image,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(timestamp),
                index: 0,
            };
            assert_eq!(frame.validate(), Err(DescriptorError::InvalidTimestamp));
        }
    }

    #[test]
    fn temporal_requirements_combine_sequential_effects() {
        let first = TemporalRequirements::new(3, 1, 2, DiscontinuityPolicy::HoldLast);
        let second = TemporalRequirements::new(1, 4, 5, DiscontinuityPolicy::ResetHistory);
        assert_eq!(
            first.combine(second),
            TemporalRequirements::new(3, 4, 7, DiscontinuityPolicy::ResetHistory)
        );
    }

    #[test]
    fn frame_timeline_detects_index_and_timestamp_discontinuities() {
        let image = TextureDesc::rgba8_2d(2, 2, TextureUsage::SAMPLED);
        let descriptor = |index, timestamp| FrameDesc {
            image,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(timestamp),
            index,
        };
        let mut timeline = FrameTimeline::new(Some(1.0 / 24.0), 0.0001).unwrap();
        assert_eq!(timeline.observe(descriptor(0, 0.0)), FrameContinuity::Start);
        assert_eq!(
            timeline.observe(descriptor(1, 1.0 / 24.0)),
            FrameContinuity::Continuous
        );
        assert!(matches!(
            timeline.observe(descriptor(3, 0.2)),
            FrameContinuity::Discontinuity {
                previous_index: 1,
                current_index: 3,
                ..
            }
        ));
        timeline.reset();
        assert_eq!(timeline.generation(), 1);
        assert_eq!(
            timeline.observe(descriptor(10, 2.0)),
            FrameContinuity::Start
        );
    }

    #[test]
    fn frame_timeline_rejects_invalid_configuration() {
        assert_eq!(
            FrameTimeline::new(Some(0.0), 0.0),
            Err(TimelineError::InvalidConfiguration)
        );
        assert_eq!(
            FrameTimeline::new(None, -1.0),
            Err(TimelineError::InvalidConfiguration)
        );
    }

    #[test]
    fn temporal_scheduler_applies_discontinuity_policy_and_generation() {
        let image = TextureDesc::rgba8_2d(2, 2, TextureUsage::SAMPLED);
        let descriptor = |index, timestamp| FrameDesc {
            image,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(timestamp),
            index,
        };
        let requirements = TemporalRequirements::new(1, 0, 0, DiscontinuityPolicy::ResetHistory);
        let mut scheduler = TemporalScheduler::new(Some(1.0), 0.001, requirements).unwrap();

        assert_eq!(
            scheduler.observe(descriptor(0, 0.0)),
            Ok(TemporalFrameAction::Start)
        );
        assert_eq!(
            scheduler.observe(descriptor(1, 1.0)),
            Ok(TemporalFrameAction::Continue)
        );
        assert_eq!(
            scheduler.observe(descriptor(3, 3.0)),
            Ok(TemporalFrameAction::ResetHistory)
        );
        assert_eq!(scheduler.generation(), 1);

        let reject = TemporalRequirements::new(1, 0, 0, DiscontinuityPolicy::Reject);
        let mut rejecting = TemporalScheduler::new(Some(1.0), 0.001, reject).unwrap();
        rejecting.observe(descriptor(0, 0.0)).unwrap();
        assert!(matches!(
            rejecting.observe(descriptor(2, 2.0)),
            Err(TemporalScheduleError {
                discontinuity: FrameContinuity::Discontinuity { .. }
            })
        ));
    }
}
