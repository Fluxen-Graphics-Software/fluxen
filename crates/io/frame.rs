/// A canonical packed pixel format supported by MotionForge frame streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum PixelFormat {
    /// Four normalized 8-bit channels. Suitable for most SDR sources.
    Rgba8 = 1,
    /// Four normalized 16-bit channels.
    Rgba16 = 2,
    /// Four IEEE 754 half-precision floating-point channels.
    Rgba16Float = 3,
    /// Four IEEE 754 single-precision floating-point channels.
    Rgba32Float = 4,
}

impl PixelFormat {
    /// Number of packed bytes in one pixel.
    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Rgba8 => 4,
            Self::Rgba16 | Self::Rgba16Float => 8,
            Self::Rgba32Float => 16,
        }
    }

    pub(crate) const fn cache_code(self) -> u32 {
        self as u32
    }

    pub(crate) const fn from_cache_code(value: u32) -> Option<Self> {
        match value {
            1 => Some(Self::Rgba8),
            2 => Some(Self::Rgba16),
            3 => Some(Self::Rgba16Float),
            4 => Some(Self::Rgba32Float),
            _ => None,
        }
    }
}

/// A tightly packed frame ready for upload to a matching GPU texture format.
#[derive(Debug, Clone)]
pub struct Frame {
    /// Zero-based decode order.
    pub index: u64,
    /// Presentation timestamp in seconds.
    pub pts_seconds: f64,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Packed layout of `pixels`.
    pub pixel_format: PixelFormat,
    /// Tightly packed pixels with `width * height * pixel_format.bytes_per_pixel()` bytes.
    pub pixels: Vec<u8>,
}
