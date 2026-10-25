//! Backend-neutral semantic data types for MotionForge.
//!
//! This crate deliberately knows nothing about GPU APIs, media decoders, or host platform
//! details. It describes the spatial data that an execution backend may process.

use std::ops::{BitOr, BitOrAssign};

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
        Ok(())
    }
}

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
}
