//! Backend-neutral semantic data types for Fluxen.
//!
//! This crate deliberately knows nothing about GPU APIs, media decoders, or host platform
//! details. It describes the spatial data that an execution backend may process.

use std::{
    collections::VecDeque,
    num::NonZeroU32,
    ops::{BitOr, BitOrAssign},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

/// Backend-neutral CPU-owned image buffers accepted by Fluxen pipelines.
pub mod frame {
    use super::{
        ColorMetadata, Extent, FrameDesc, PixelFormat, TextureDesc, TextureUsage, Timestamp,
    };

    /// Errors returned when constructing or validating a CPU image buffer.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum BufferError {
        /// Width or height is zero.
        InvalidDimensions {
            /// Rejected image width in pixels.
            width: u32,
            /// Rejected image height in pixels.
            height: u32,
        },
        /// The byte length does not match the declared dimensions and format.
        InvalidLength {
            /// Byte length required by the dimensions and pixel format.
            expected: usize,
            /// Byte length supplied by the caller.
            actual: usize,
        },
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
        /// Creates a validated packed image from any supported pixel format.
        pub fn from_raw(
            width: u32,
            height: u32,
            pixel_format: PixelFormat,
            pixels: Vec<u8>,
            color: ColorMetadata,
        ) -> Result<Self, BufferError> {
            let image = Self {
                width,
                height,
                pixel_format,
                color,
                pixels,
            };
            image.validate()?;
            Ok(image)
        }

        /// Creates a validated RGBA8 buffer from caller-owned bytes.
        pub fn rgba8(
            width: u32,
            height: u32,
            pixels: Vec<u8>,
            color: ColorMetadata,
        ) -> Result<Self, BufferError> {
            Self::from_raw(width, height, PixelFormat::Rgba8, pixels, color)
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

    /// A media-independent frame carrying pixels and temporal metadata.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Frame {
        /// Owned image payload.
        pub image: ImageBuffer,
        /// Decode-order index supplied by the host.
        pub index: u64,
        /// Presentation timestamp in seconds.
        pub timestamp: Timestamp,
    }

    /// Errors returned when constructing a [`Frame`].
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum FrameError {
        /// The image payload is malformed.
        Image(BufferError),
        /// The timestamp is not finite.
        InvalidTimestamp,
    }

    impl std::fmt::Display for FrameError {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::Image(error) => write!(formatter, "invalid frame image: {error}"),
                Self::InvalidTimestamp => formatter.write_str("frame timestamp must be finite"),
            }
        }
    }

    impl std::error::Error for FrameError {}

    impl Frame {
        /// Creates a validated frame with explicit temporal metadata.
        pub fn new(
            image: ImageBuffer,
            index: u64,
            timestamp: Timestamp,
        ) -> Result<Self, FrameError> {
            image.validate().map_err(FrameError::Image)?;
            if !timestamp.0.is_finite() {
                return Err(FrameError::InvalidTimestamp);
            }
            Ok(Self {
                image,
                index,
                timestamp,
            })
        }

        /// Returns the semantic frame descriptor used by graph execution.
        pub fn descriptor(&self) -> FrameDesc {
            let mut descriptor = self.image.as_frame_desc();
            descriptor.index = self.index;
            descriptor.timestamp = self.timestamp;
            descriptor
        }
    }
}

pub use frame::{BufferError, Frame, FrameError, ImageBuffer};

/// Backend-neutral scientific tensor and physical-coordinate descriptors.
pub mod scientific;
pub use scientific::{
    AffineTransform, Axis, AxisSet, AxisType, CoordinateTransform, PhysicalCalibration, ScalarType,
    ScientificDescriptorError, ScientificImageDesc, TensorDesc, TensorLayout, Unit,
};

/// Usage flags for a backend-neutral byte-addressable buffer resource.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BufferUsage(u32);

impl BufferUsage {
    /// The buffer can be bound as a read/write storage resource.
    pub const STORAGE: Self = Self(1 << 0);
    /// The buffer can be copied from by the backend.
    pub const COPY_SRC: Self = Self(1 << 1);
    /// The buffer can receive host or device copy operations.
    pub const COPY_DST: Self = Self(1 << 2);
    /// The buffer can be mapped for host reads after a completed submission.
    pub const MAP_READ: Self = Self(1 << 3);
    /// The buffer can be bound as uniform data.
    pub const UNIFORM: Self = Self(1 << 4);
    /// The buffer can provide GPU-generated compute dispatch arguments.
    pub const INDIRECT: Self = Self(1 << 5);

    /// Returns whether this set contains every flag in `required`.
    pub const fn contains(self, required: Self) -> bool {
        self.0 & required.0 == required.0
    }
}

impl BitOr for BufferUsage {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for BufferUsage {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// A validated logical byte-addressable buffer declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferDesc {
    /// Allocation size in bytes.
    pub size: u64,
    /// Backend usages required by graph operations.
    pub usage: BufferUsage,
    /// Optional element stride for structured storage buffers.
    pub stride: Option<NonZeroU32>,
}

impl BufferDesc {
    /// Creates an unstrided buffer declaration.
    pub const fn new(size: u64, usage: BufferUsage) -> Self {
        Self {
            size,
            usage,
            stride: None,
        }
    }

    /// Creates an unstrided storage buffer declaration.
    pub const fn storage(size: u64) -> Self {
        Self::new(size, BufferUsage::STORAGE)
    }

    /// Adds a structured element stride and validates the resulting declaration.
    pub fn with_stride(mut self, stride: u32) -> Result<Self, DescriptorError> {
        let stride = NonZeroU32::new(stride).ok_or(DescriptorError::ZeroBufferStride)?;
        self.stride = Some(stride);
        self.validate()?;
        Ok(self)
    }

    /// Validates the allocation size and optional structured stride.
    pub fn validate(self) -> Result<(), DescriptorError> {
        if self.size == 0 {
            return Err(DescriptorError::ZeroBufferSize);
        }
        if let Some(stride) = self.stride
            && u64::from(stride.get()) > self.size
        {
            return Err(DescriptorError::BufferStrideTooLarge {
                stride: stride.get(),
                size: self.size,
            });
        }
        Ok(())
    }
}

/// A byte range within a logical buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferRange {
    /// Byte offset from the beginning of the buffer.
    pub offset: u64,
    /// Number of bytes covered by the range.
    pub size: u64,
}

impl BufferRange {
    /// Creates a byte range without accessing the backing resource.
    pub const fn new(offset: u64, size: u64) -> Self {
        Self { offset, size }
    }

    /// Returns whether this range is fully contained in `buffer`.
    pub fn validate(self, buffer: BufferDesc) -> Result<(), BufferRangeError> {
        buffer
            .validate()
            .map_err(BufferRangeError::InvalidBufferDescriptor)?;
        let end = self
            .offset
            .checked_add(self.size)
            .ok_or(BufferRangeError::Overflow {
                offset: self.offset,
                size: self.size,
            })?;
        if end > buffer.size {
            return Err(BufferRangeError::OutOfBounds {
                offset: self.offset,
                size: self.size,
                buffer_size: buffer.size,
            });
        }
        Ok(())
    }
}

/// Errors returned when validating a buffer range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferRangeError {
    /// The range end overflowed the integer representation.
    Overflow {
        /// Range start in bytes.
        offset: u64,
        /// Range length in bytes.
        size: u64,
    },
    /// The range extends beyond the declared buffer.
    OutOfBounds {
        /// Range offset.
        offset: u64,
        /// Range size.
        size: u64,
        /// Declared buffer size.
        buffer_size: u64,
    },
    /// The associated buffer descriptor is invalid.
    InvalidBufferDescriptor(DescriptorError),
}

impl std::fmt::Display for BufferRangeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Overflow { offset, size } => {
                write!(formatter, "buffer range {offset}+{size} overflows")
            }
            Self::OutOfBounds {
                offset,
                size,
                buffer_size,
            } => write!(
                formatter,
                "buffer range {offset}..{} exceeds buffer size {buffer_size}",
                offset.saturating_add(*size)
            ),
            Self::InvalidBufferDescriptor(error) => {
                write!(formatter, "invalid buffer descriptor: {error}")
            }
        }
    }
}

impl std::error::Error for BufferRangeError {}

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
                let index_continuous = previous_index.checked_add(1) == Some(frame.index);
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
    ///
    /// Rejected frames leave the timeline and generation unchanged so the caller can retry.
    pub fn observe(
        &mut self,
        frame: FrameDesc,
    ) -> Result<TemporalFrameAction, TemporalScheduleError> {
        let mut next = self.timeline;
        let continuity = next.observe(frame);
        let action = match continuity {
            FrameContinuity::Start => TemporalFrameAction::Start,
            FrameContinuity::Continuous => TemporalFrameAction::Continue,
            FrameContinuity::Discontinuity { .. } => match self.requirements.discontinuity {
                DiscontinuityPolicy::ResetHistory => {
                    next.reset();
                    next.observe(frame);
                    TemporalFrameAction::ResetHistory
                }
                DiscontinuityPolicy::HoldLast => TemporalFrameAction::HoldHistory,
                DiscontinuityPolicy::Reject => {
                    return Err(TemporalScheduleError {
                        discontinuity: continuity,
                    });
                }
            },
        };
        self.timeline = next;
        Ok(action)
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
    /// One half-precision floating-point channel.
    R16Float = 5,
    /// One single-precision floating-point channel.
    R32Float = 6,
}

impl PixelFormat {
    /// Returns the packed byte size of one texel.
    pub const fn bytes_per_texel(self) -> usize {
        match self {
            Self::Rgba8 => 4,
            Self::Rgba16 | Self::Rgba16Float => 8,
            Self::Rgba32Float => 16,
            Self::R16Float => 2,
            Self::R32Float => 4,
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
            5 => Some(Self::R16Float),
            6 => Some(Self::R32Float),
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
    /// Checks that two textures have the same dimensions, format, mip count and layers.
    ///
    /// Callers must validate the usage flags for each resource's role separately.
    pub fn has_same_layout(self, other: Self) -> bool {
        Self {
            usage: other.usage,
            ..self
        } == other
    }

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
///
/// If a public field is changed to give a tile zero width or height, the affected
/// axis has zero tiles, iteration is empty and window requests return
/// [`TileGridError::InvalidExtent`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileGrid {
    /// Full image extent being tiled.
    pub extent: Extent,
    /// Core tile dimensions and halo.
    pub shape: TileShape,
}

impl TileGrid {
    /// Creates a grid for a non-empty 2D image and non-zero tile dimensions.
    pub fn new(extent: Extent, shape: TileShape) -> Result<Self, TileGridError> {
        if extent.width == 0 || extent.height == 0 || extent.depth != 1 {
            return Err(TileGridError::InvalidExtent);
        }
        let grid = Self { extent, shape };
        grid.validate_tile_extent()?;
        Ok(grid)
    }

    fn validate_tile_extent(self) -> Result<(), TileGridError> {
        if self.shape.width == 0 || self.shape.height == 0 {
            return Err(TileGridError::InvalidExtent);
        }
        Ok(())
    }

    const fn tiles_along_axis(length: u32, tile_length: u32) -> u32 {
        if tile_length == 0 {
            return 0;
        }
        length.div_ceil(tile_length)
    }

    /// Returns the number of tiles along the horizontal axis.
    pub const fn columns(self) -> u32 {
        Self::tiles_along_axis(self.extent.width, self.shape.width)
    }

    /// Returns the number of tiles along the vertical axis.
    pub const fn rows(self) -> u32 {
        Self::tiles_along_axis(self.extent.height, self.shape.height)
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
        self.validate_tile_extent()?;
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
        self.validate_tile_extent()?;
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
    /// The image is empty or non-2D, or a tile has zero width or height.
    InvalidExtent,
    /// The tile coordinate is outside the grid.
    OutOfBounds {
        /// Tile coordinate outside the grid.
        coord: TileCoord,
    },
    /// A tile coordinate calculation overflowed.
    Overflow,
}

impl std::fmt::Display for TileGridError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidExtent => formatter
                .write_str("tile grid requires a non-empty 2D image and non-zero tile dimensions"),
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
    HaloTooLarge {
        /// Rejected halo size in pixels.
        halo: u32,
        /// Requested tile width in pixels.
        width: u32,
        /// Requested tile height in pixels.
        height: u32,
    },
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
    BudgetExceeded {
        /// Requested allocation size in bytes.
        requested: usize,
        /// Maximum allocation size in bytes.
        budget: usize,
    },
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
    InvalidChannelCount {
        /// Number of packed channels supplied by the caller.
        actual: usize,
    },
    /// The descriptor size overflowed the host representation.
    SizeOverflow,
    /// The descriptor exceeds the caller-provided memory budget.
    Budget(AllocationError),
    /// A byte buffer requested no storage.
    ZeroBufferSize,
    /// A structured buffer requested a zero element stride.
    ZeroBufferStride,
    /// A structured stride cannot fit inside the declared buffer.
    BufferStrideTooLarge {
        /// Requested structured element stride in bytes.
        stride: u32,
        /// Declared buffer size in bytes.
        size: u64,
    },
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
            Self::ZeroBufferSize => formatter.write_str("buffer size must be non-zero"),
            Self::ZeroBufferStride => formatter.write_str("buffer stride must be non-zero"),
            Self::BufferStrideTooLarge { stride, size } => write!(
                formatter,
                "buffer stride {stride} exceeds buffer size {size}"
            ),
        }
    }
}

impl std::error::Error for DescriptorError {}

#[cfg(test)]
#[path = "core_tests.rs"]
mod tests;
