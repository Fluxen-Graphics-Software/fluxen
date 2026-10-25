use motionforge_core::{
    AlphaMode, ColorMetadata, ColorSpace, FrameDesc, PixelFormat, TextureDesc, TextureUsage,
    Timestamp,
};

pub use motionforge_core::PixelFormat as CorePixelFormat;

/// A tightly packed decoded frame ready for upload to a matching backend texture.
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
    /// Tightly packed pixel bytes.
    pub pixels: Vec<u8>,
}

impl Frame {
    /// Converts decoded frame metadata into the backend-neutral semantic descriptor.
    pub fn descriptor(&self) -> FrameDesc {
        FrameDesc {
            image: TextureDesc {
                dimension: motionforge_core::ResourceDimension::D2,
                extent: motionforge_core::Extent::new_2d(self.width, self.height),
                format: self.pixel_format,
                usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
                mip_levels: 1,
                array_layers: 1,
            },
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Straight,
            },
            timestamp: Timestamp(self.pts_seconds),
            index: self.index,
        }
    }
}
