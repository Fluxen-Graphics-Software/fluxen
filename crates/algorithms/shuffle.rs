use super::*;

/// One stored component of an RGBA8 image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RgbaChannel {
    /// Red component.
    Red,
    /// Green component.
    Green,
    /// Blue component.
    Blue,
    /// Alpha component.
    Alpha,
}

impl RgbaChannel {
    pub(super) const fn index(self) -> u32 {
        match self {
            Self::Red => 0,
            Self::Green => 1,
            Self::Blue => 2,
            Self::Alpha => 3,
        }
    }
}

/// Source used to populate one output component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShuffleSource {
    /// Select a component from the primary image.
    Primary(RgbaChannel),
    /// Select a component from the secondary image.
    Secondary(RgbaChannel),
    /// Write zero to this output component.
    Black,
    /// Write 255 to this output component.
    White,
}

/// Typed configuration failures for RGBA channel routing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShuffleError {
    /// A referenced graph resource does not exist or cannot be used by this operation.
    Graph(GraphError),
    /// The selected component needs a secondary image which was not provided.
    MissingSecondaryInput,
    /// The source and destination image extents differ.
    ExtentMismatch {
        /// Extent of the primary input.
        primary: Extent,
        /// Extent of the secondary input.
        secondary: Extent,
    },
    /// Only two-dimensional RGBA8 textures are supported.
    UnsupportedFormat {
        /// Graph-local texture involved in the error.
        texture: TextureId,
        /// Pixel format of the input texture.
        format: PixelFormat,
    },
    /// The selected texture is not two-dimensional.
    UnsupportedDimension {
        /// Graph-local texture involved in the error.
        texture: TextureId,
    },
}

impl std::fmt::Display for ShuffleError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Graph(error) => write!(formatter, "Shuffle graph error: {error}"),
            Self::MissingSecondaryInput => formatter
                .write_str("Shuffle uses a secondary channel but no secondary image was provided"),
            Self::ExtentMismatch { primary, secondary } => write!(
                formatter,
                "Shuffle image extents differ: {primary:?} and {secondary:?}"
            ),
            Self::UnsupportedFormat { texture, format } => write!(
                formatter,
                "Shuffle texture {texture:?} uses unsupported format {format:?}; expected RGBA8"
            ),
            Self::UnsupportedDimension { texture } => {
                write!(formatter, "Shuffle texture {texture:?} is not a 2D image")
            }
        }
    }
}

impl std::error::Error for ShuffleError {}

impl From<GraphError> for ShuffleError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

/// Four-output RGBA channel routing configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelShuffle {
    outputs: [ShuffleSource; 4],
}

impl ChannelShuffle {
    /// Creates the identity mapping `R,G,B,A` from the primary image.
    pub const fn identity() -> Self {
        Self {
            outputs: [
                ShuffleSource::Primary(RgbaChannel::Red),
                ShuffleSource::Primary(RgbaChannel::Green),
                ShuffleSource::Primary(RgbaChannel::Blue),
                ShuffleSource::Primary(RgbaChannel::Alpha),
            ],
        }
    }

    /// Sets the source for output red.
    pub const fn with_red(mut self, source: ShuffleSource) -> Self {
        self.outputs[0] = source;
        self
    }
    /// Sets the source for output green.
    pub const fn with_green(mut self, source: ShuffleSource) -> Self {
        self.outputs[1] = source;
        self
    }
    /// Sets the source for output blue.
    pub const fn with_blue(mut self, source: ShuffleSource) -> Self {
        self.outputs[2] = source;
        self
    }
    /// Sets the source for output alpha.
    pub const fn with_alpha(mut self, source: ShuffleSource) -> Self {
        self.outputs[3] = source;
        self
    }

    /// Returns whether any output selects a component from the secondary image.
    pub const fn uses_secondary(self) -> bool {
        matches!(self.outputs[0], ShuffleSource::Secondary(_))
            || matches!(self.outputs[1], ShuffleSource::Secondary(_))
            || matches!(self.outputs[2], ShuffleSource::Secondary(_))
            || matches!(self.outputs[3], ShuffleSource::Secondary(_))
    }

    /// Returns the selector used to populate the requested output channel.
    pub const fn source_for(self, output: RgbaChannel) -> ShuffleSource {
        self.outputs[output.index() as usize]
    }
}
