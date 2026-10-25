use motionforge_core::{FrameDesc, TextureDesc, TextureUsage, Timestamp};

use crate::{Error, ImageDocument, Result};
pub use motionforge_core::PixelFormat as CorePixelFormat;
pub use motionforge_core::frame::ImageBuffer as PackedImage;

/// A frame payload that preserves either packed video data or professional image documents.
#[derive(Debug, Clone, PartialEq)]
pub enum FramePayload {
    /// The allocation-efficient packed video path.
    Packed(PackedImage),
    /// A named-channel document such as a flat OpenEXR image.
    Document(ImageDocument),
}

impl FramePayload {
    /// Validates the payload without flattening or changing precision.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Packed(image) => image.validate().map_err(Into::into),
            Self::Document(document) => document.validate(),
        }
    }

    /// Borrows the packed payload or reports that this is a document frame.
    pub fn packed(&self) -> Result<&PackedImage> {
        match self {
            Self::Packed(image) => Ok(image),
            Self::Document(_) => Err(Error::PackedFrameRequired),
        }
    }

    /// Moves the packed image out of this payload without cloning its pixel allocation.
    pub fn into_packed(self) -> Result<PackedImage> {
        match self {
            Self::Packed(image) => Ok(image),
            Self::Document(_) => Err(Error::PackedFrameRequired),
        }
    }

    /// Borrows the document payload or reports that this is a packed frame.
    pub fn document(&self) -> Result<&ImageDocument> {
        match self {
            Self::Packed(_) => Err(Error::InvalidArgument(
                "this operation requires a document payload".into(),
            )),
            Self::Document(document) => Ok(document),
        }
    }
}

/// A temporal envelope shared by packed video and professional image documents.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameEnvelope {
    /// Zero-based decode or sequence index.
    pub index: u64,
    /// Presentation timestamp in seconds.
    pub pts_seconds: f64,
    /// The image payload carried by this temporal sample.
    pub payload: FramePayload,
}

impl FrameEnvelope {
    /// Creates a validated temporal payload envelope.
    pub fn new(index: u64, pts_seconds: f64, payload: FramePayload) -> Result<Self> {
        if !pts_seconds.is_finite() {
            return Err(Error::InvalidFrameTimestamp);
        }
        payload.validate()?;
        Ok(Self {
            index,
            pts_seconds,
            payload,
        })
    }

    /// Returns the packed image when this envelope carries the video payload.
    pub fn packed(&self) -> Result<&PackedImage> {
        self.payload.packed()
    }

    /// Moves the packed image out of this envelope without cloning its pixel allocation.
    pub fn into_packed(self) -> Result<PackedImage> {
        self.payload.into_packed()
    }

    /// Returns the document when this envelope carries a professional payload.
    pub fn document(&self) -> Result<&ImageDocument> {
        self.payload.document()
    }
    /// Converts a packed envelope into the backend-neutral descriptor used by processing.
    pub fn descriptor(&self) -> Result<FrameDesc> {
        let packed = self.packed()?;
        Ok(FrameDesc {
            image: TextureDesc {
                dimension: motionforge_core::ResourceDimension::D2,
                extent: motionforge_core::Extent::new_2d(packed.width, packed.height),
                format: packed.pixel_format,
                usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
                mip_levels: 1,
                array_layers: 1,
            },
            color: packed.color,
            timestamp: Timestamp(self.pts_seconds),
            index: self.index,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use motionforge_core::{AlphaMode, ColorMetadata, ColorSpace, PixelFormat};

    fn frame() -> FrameEnvelope {
        FrameEnvelope::new(
            0,
            0.0,
            FramePayload::Packed(
                PackedImage::rgba8(
                    2,
                    2,
                    vec![0; 16],
                    ColorMetadata {
                        color_space: ColorSpace::Srgb,
                        alpha_mode: AlphaMode::Straight,
                    },
                )
                .unwrap(),
            ),
        )
        .unwrap()
    }

    #[test]
    fn validates_packed_frame_shape_and_timestamp() {
        assert!(frame().payload.validate().is_ok());

        let malformed = FrameEnvelope::new(
            0,
            0.0,
            FramePayload::Packed(PackedImage {
                width: 2,
                height: 2,
                pixel_format: PixelFormat::Rgba8,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Straight,
                },
                pixels: vec![0; 15],
            }),
        );
        assert!(matches!(
            malformed,
            Err(Error::FramePixelDataLength {
                expected: 16,
                actual: 15
            })
        ));

        let invalid_timestamp = FrameEnvelope::new(
            0,
            f64::NAN,
            FramePayload::Packed(PackedImage {
                width: 2,
                height: 2,
                pixel_format: PixelFormat::Rgba8,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Straight,
                },
                pixels: vec![0; 16],
            }),
        );
        assert!(matches!(
            invalid_timestamp,
            Err(Error::InvalidFrameTimestamp)
        ));
    }

    #[test]
    fn can_move_packed_pixels_out_of_an_envelope_without_cloning() {
        let envelope = frame();
        let packed = envelope.into_packed().unwrap();
        assert_eq!(packed.pixels, vec![0; 16]);
    }
}
