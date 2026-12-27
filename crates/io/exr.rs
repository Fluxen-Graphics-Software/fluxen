//! Fluxen-owned document model and OpenEXR transport.

use std::ffi::CString;
use std::path::Path;

use exr::prelude::{
    self, AnyChannel, AnyChannels, Blocks, Encoding, FlatSamples, Layer, LayerAttributes,
    WritableImage,
};
use fluxen_core::{PixelFormat, TextureDesc, TextureUsage};

use crate::{Error, Result};

/// The floating-point storage precision requested for one EXR channel.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ExrSampleType {
    /// IEEE-like 16-bit floating-point storage.
    Half,
    /// 32-bit floating-point storage.
    Float,
}

/// Storage block layout for an OpenEXR part.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ExrBlock {
    /// Scanline chunks.
    #[default]
    Scanlines,
    /// One-level rectangular tiles.
    Tiles {
        /// Tile width in pixels.
        width: u32,
        /// Tile height in pixels.
        height: u32,
    },
}

/// Part-level storage policy used by native multipart EXR transport.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
pub struct ExrPartSpec {
    /// Scanline or one-level tiled storage.
    pub block: ExrBlock,
}

/// Supported document layout reported by the current EXR model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExrLayout {
    /// One or more flat layers with one sample per channel and pixel.
    Flat,
    /// One or more independently named OpenEXR parts.
    Multipart,
    /// A deep part with a variable number of samples per pixel.
    Deep,
}

/// Explicit capability report for the current EXR adapter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExrCapabilities {
    /// Flat single-part and multi-layer documents are supported.
    pub flat_layers: bool,
    /// Flat tiled image parts are supported by the adapter.
    pub tiled: bool,
    /// Multipart image parts are supported by the adapter.
    pub multipart: bool,
    /// Deep sample data is supported by the adapter.
    pub deep: bool,
}

impl ExrCapabilities {
    /// Returns the capability set implemented by this adapter version.
    pub const fn current() -> Self {
        Self {
            flat_layers: true,
            tiled: true,
            multipart: true,
            deep: true,
        }
    }
}

/// Explicit policy for reading EXR layouts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExrFeaturePolicy {
    /// Accept only the flat document model and return a typed unsupported-feature error for
    /// deep or otherwise unsupported EXR data.
    FlatOnly,
    /// Use the native OpenEXR transport and preserve multipart/deep sample topology.
    Native,
}

/// A variable-length sample channel in a deep image layer.
#[derive(Clone, Debug, PartialEq)]
pub struct DeepImageChannel {
    /// Channel name such as `Z` or `A`.
    pub name: String,
    /// Storage precision used by the native OpenEXR part.
    pub sample_type: ExrSampleType,
    /// Samples grouped by row-major pixel. Empty vectors are valid samples.
    pub samples: Vec<Vec<f32>>,
}

/// A deep OpenEXR part with per-pixel sample lists.
#[derive(Clone, Debug, PartialEq)]
pub struct DeepImageLayer {
    /// OpenEXR part name.
    pub name: String,
    /// Part width in pixels.
    pub width: u32,
    /// Part height in pixels.
    pub height: u32,
    /// Deep channels in file order.
    pub channels: Vec<DeepImageChannel>,
    /// Storage layout of this part.
    pub storage: ExrPartSpec,
}

/// An ordered flat or deep OpenEXR part.
#[derive(Clone, Debug, PartialEq)]
pub enum ImagePart {
    /// A conventional one-sample-per-pixel part.
    Flat(ImageLayer),
    /// A variable-sample-count part.
    Deep(DeepImageLayer),
}

/// A multipart OpenEXR document preserving part order and deep topology.
#[derive(Clone, Debug, PartialEq)]
pub struct MultipartImageDocument {
    /// Parts in their serialized OpenEXR order.
    pub parts: Vec<ImagePart>,
    /// Portable metadata shared by the parts.
    pub metadata: ImageMetadata,
}

/// Identifies the layer and channels to expose as one explicit GPU plane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaneSelection {
    /// Layer name to select.
    pub layer: String,
    /// Channels are preserved in this order and occupy RGBA positions.
    pub channels: Vec<String>,
}

impl PlaneSelection {
    /// Creates a selection for one to four named channels.
    pub fn new<I, S>(layer: impl Into<String>, channels: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            layer: layer.into(),
            channels: channels.into_iter().map(Into::into).collect(),
        }
    }
}

/// A validated channel selection ready for an explicit RGBA32Float graph upload.
#[derive(Clone, Debug, PartialEq)]
pub struct ImagePlane {
    width: u32,
    height: u32,
    channel_names: Vec<String>,
    samples: Vec<Vec<f32>>,
}

impl ImagePlane {
    /// Returns the selected channel names in upload order.
    #[must_use]
    pub fn channel_names(&self) -> Vec<&str> {
        self.channel_names.iter().map(String::as_str).collect()
    }

    /// Reconstructs a plane from tightly packed native-endian RGBA32Float readback.
    pub fn from_rgba32_float_bytes<I, S>(
        width: u32,
        height: u32,
        channel_names: I,
        bytes: &[u8],
    ) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let channel_names = channel_names
            .into_iter()
            .map(Into::into)
            .collect::<Vec<_>>();
        if channel_names.is_empty() || channel_names.len() > 4 {
            return Err(Error::InvalidArgument(
                "a plane must contain one to four channels".into(),
            ));
        }
        let pixel_count = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| {
                Error::InvalidArgument("plane dimensions overflow sample count".into())
            })?;
        let expected = pixel_count
            .checked_mul(16)
            .ok_or_else(|| Error::InvalidArgument("plane byte length overflow".into()))?;
        if bytes.len() != expected {
            return Err(Error::InvalidArgument(format!(
                "plane byte length is {}, expected {expected}",
                bytes.len()
            )));
        }
        if channel_names.iter().enumerate().any(|(index, name)| {
            name.is_empty()
                || channel_names[..index]
                    .iter()
                    .any(|previous| previous == name)
        }) {
            return Err(Error::InvalidArgument(
                "plane channel names must be unique and non-empty".into(),
            ));
        }
        let mut samples = vec![Vec::with_capacity(pixel_count); channel_names.len()];
        for pixel in 0..pixel_count {
            for (channel, channel_samples) in samples.iter_mut().enumerate() {
                let offset = (pixel * 4 + channel) * 4;
                let value = f32::from_ne_bytes(
                    bytes[offset..offset + 4]
                        .try_into()
                        .expect("validated float sample width"),
                );
                if !value.is_finite() {
                    return Err(Error::InvalidArgument(
                        "plane contains a non-finite sample".into(),
                    ));
                }
                channel_samples.push(value);
            }
        }
        Ok(Self {
            width,
            height,
            channel_names,
            samples,
        })
    }

    /// Returns the graph descriptor for the explicit upload representation.
    #[must_use]
    pub fn texture_desc(&self) -> TextureDesc {
        TextureDesc::rgba32_float_2d(
            self.width,
            self.height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        )
    }

    /// Interleaves selected channels into RGBA32Float storage.
    ///
    /// Missing channels are padded with zero, except alpha which is padded with one.
    #[must_use]
    pub fn rgba32_float_bytes(&self) -> Vec<u8> {
        let pixel_count = self.width as usize * self.height as usize;
        let mut bytes = Vec::with_capacity(pixel_count * 16);
        for pixel in 0..pixel_count {
            for channel in 0..4 {
                let value = self
                    .samples
                    .get(channel)
                    .and_then(|samples| samples.get(pixel))
                    .copied()
                    .unwrap_or(if channel == 3 { 1.0 } else { 0.0 });
                bytes.extend_from_slice(&value.to_ne_bytes());
            }
        }
        bytes
    }
}

/// A named, planar channel in an image layer.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageChannel {
    /// Channel name such as `R`, `G`, `B`, `A`, or `depth.Z`.
    pub name: String,
    /// Storage precision used when writing this channel.
    pub sample_type: ExrSampleType,
    /// Row-major samples with one value per pixel.
    pub samples: Vec<f32>,
}

/// One named flat EXR channel encoded as a scalar GPU texture payload.
#[derive(Clone, Debug, PartialEq)]
pub struct ExrScalarPlane {
    /// Exact EXR channel name.
    pub channel_name: String,
    /// Plane width in pixels.
    pub width: u32,
    /// Plane height in pixels.
    pub height: u32,
    /// Scalar storage format matching the EXR channel's sample type.
    pub format: PixelFormat,
    /// Tightly packed row-major little-endian samples.
    pub pixels: Vec<u8>,
}

impl ExrScalarPlane {
    fn expected_byte_len(&self) -> Option<usize> {
        let bytes_per_sample = self.format.bytes_per_pixel();
        (self.width as usize)
            .checked_mul(self.height as usize)?
            .checked_mul(bytes_per_sample)
    }
}

impl ImageChannel {
    /// Creates a channel. Validation is performed when it is placed in a document.
    #[must_use]
    pub fn new(name: impl Into<String>, sample_type: ExrSampleType, samples: Vec<f32>) -> Self {
        Self {
            name: name.into(),
            sample_type,
            samples,
        }
    }

    fn validate_samples(&self, samples: &[f32], expected: usize) -> Result<()> {
        if samples.len() != expected {
            return Err(Error::InvalidArgument(format!(
                "EXR channel {} contains {} samples, expected {expected}",
                self.name,
                samples.len()
            )));
        }
        if samples.iter().any(|&value| match self.sample_type {
            ExrSampleType::Half => !exr::prelude::f16::from_f32(value).is_finite(),
            ExrSampleType::Float => !value.is_finite(),
        }) {
            return Err(Error::InvalidArgument(format!(
                "EXR channel {} contains a non-finite sample at {:?} precision",
                self.name, self.sample_type
            )));
        }
        Ok(())
    }
}

/// A named, flat image layer with planar channels.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageLayer {
    /// Layer name. The empty name is valid for a single-part EXR layer.
    pub name: String,
    /// Layer width in pixels.
    pub width: u32,
    /// Layer height in pixels.
    pub height: u32,
    /// Planar channels belonging to this layer.
    pub channels: Vec<ImageChannel>,
    /// Storage layout of this part.
    pub storage: ExrPartSpec,
}

/// Portable document-level metadata preserved by flat EXR transport.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageMetadata {
    /// File owner or author, when present.
    pub owner: Option<String>,
    /// Human-readable comments, when present.
    pub comments: Option<String>,
    /// Pixel aspect ratio from the EXR shared header.
    pub pixel_aspect: f32,
}

impl Default for ImageMetadata {
    fn default() -> Self {
        Self {
            owner: None,
            comments: None,
            pixel_aspect: 1.0,
        }
    }
}

impl ImageLayer {
    /// Creates a layer. Validation is performed when it is placed in a document.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        width: u32,
        height: u32,
        channels: Vec<ImageChannel>,
    ) -> Self {
        Self {
            name: name.into(),
            width,
            height,
            channels,
            storage: ExrPartSpec::default(),
        }
    }
}

/// A flat OpenEXR document containing one or more named layers.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageDocument {
    /// Document width in pixels.
    pub width: u32,
    /// Document height in pixels.
    pub height: u32,
    /// Flat layers in file order.
    pub layers: Vec<ImageLayer>,
    /// Portable metadata shared by the document.
    pub metadata: ImageMetadata,
}

impl ImageDocument {
    /// Returns the explicit capabilities of the current EXR adapter.
    pub const fn capabilities() -> ExrCapabilities {
        ExrCapabilities::current()
    }

    /// Creates and validates a document model.
    ///
    /// Samples must be finite at their declared storage precision. A finite `f32`
    /// that overflows a Half channel returns [`Error::InvalidArgument`].
    pub fn new(width: u32, height: u32, mut layers: Vec<ImageLayer>) -> Result<Self> {
        for layer in &mut layers {
            layer
                .channels
                .sort_unstable_by(|left, right| left.name.cmp(&right.name));
        }
        let document = Self {
            width,
            height,
            layers,
            metadata: ImageMetadata::default(),
        };
        document.validate()?;
        Ok(document)
    }

    /// Returns this document with portable metadata attached.
    #[must_use]
    pub fn with_metadata(mut self, metadata: ImageMetadata) -> Self {
        self.metadata = metadata;
        self
    }

    /// Returns the layout represented by this document.
    #[must_use]
    pub const fn layout(&self) -> ExrLayout {
        ExrLayout::Flat
    }

    /// Reads all flat, non-deep layers from an OpenEXR file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        Self::read_with_policy(path, ExrFeaturePolicy::FlatOnly)
    }

    /// Reads an EXR document under an explicit layout policy.
    pub fn read_with_policy(path: impl AsRef<Path>, policy: ExrFeaturePolicy) -> Result<Self> {
        match policy {
            ExrFeaturePolicy::FlatOnly => Self::read_flat(path),
            ExrFeaturePolicy::Native => Err(Error::UnsupportedExrFeature(
                "use MultipartImageDocument::read for native multipart/deep EXR data".into(),
            )),
        }
    }

    fn read_flat(path: impl AsRef<Path>) -> Result<Self> {
        let image = prelude::read_all_flat_layers_from_file(path).map_err(|error| {
            let message = error.to_string();
            if message.to_ascii_lowercase().contains("deep") {
                Error::UnsupportedExrFeature(
                    "deep EXR data is not supported by ImageDocument".into(),
                )
            } else {
                Error::Exr(message)
            }
        })?;
        let display_window = image.attributes.display_window;
        if display_window.position != exr::prelude::Vec2(0, 0) {
            return Err(Error::UnsupportedExrFeature(
                "nonzero EXR display-window origins are not supported by ImageDocument".into(),
            ));
        }
        for layer in &image.layer_data {
            if layer.attributes.layer_position != display_window.position
                || layer.size != display_window.size
            {
                return Err(Error::UnsupportedExrFeature(
                    "EXR layer data windows must match the zero-origin display window".into(),
                ));
            }
        }
        let metadata = image
            .layer_data
            .first()
            .map(|layer| ImageMetadata {
                owner: layer.attributes.owner.as_ref().map(ToString::to_string),
                comments: layer.attributes.comments.as_ref().map(ToString::to_string),
                pixel_aspect: image.attributes.pixel_aspect,
            })
            .unwrap_or_default();
        let layers = image
            .layer_data
            .into_iter()
            .map(|layer| {
                let channels = layer
                    .channel_data
                    .list
                    .into_iter()
                    .map(|channel| {
                        let (sample_type, samples) = match channel.sample_data {
                            FlatSamples::F16(values) => (
                                ExrSampleType::Half,
                                values.into_iter().map(f16_to_f32).collect(),
                            ),
                            FlatSamples::F32(values) => (ExrSampleType::Float, values),
                            FlatSamples::U32(_) => {
                                return Err(Error::UnsupportedExrFeature(
                                    "integer channels are not supported".into(),
                                ));
                            }
                        };
                        Ok(ImageChannel::new(
                            String::from(channel.name),
                            sample_type,
                            samples,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(ImageLayer::new(
                    layer
                        .attributes
                        .layer_name
                        .map(String::from)
                        .unwrap_or_default(),
                    layer.size.0 as u32,
                    layer.size.1 as u32,
                    channels,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Self::new(
            image.attributes.display_window.size.0 as u32,
            image.attributes.display_window.size.1 as u32,
            layers,
        )
        .map(|document| document.with_metadata(metadata))
    }

    /// Writes the document as a flat, non-deep OpenEXR file.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        self.write_with_encoding(path, Encoding::default())
    }

    /// Writes the document using scanline blocks.
    pub fn write_scanlines(&self, path: impl AsRef<Path>) -> Result<()> {
        self.write_with_encoding(
            path,
            Encoding {
                blocks: Blocks::ScanLines,
                ..Encoding::default()
            },
        )
    }

    /// Writes the document using flat tiled blocks of the requested size.
    pub fn write_tiled(
        &self,
        path: impl AsRef<Path>,
        tile_width: u32,
        tile_height: u32,
    ) -> Result<()> {
        if tile_width == 0 || tile_height == 0 {
            return Err(Error::InvalidArgument(
                "EXR tile dimensions must be non-zero".into(),
            ));
        }
        self.write_with_encoding(
            path,
            Encoding {
                blocks: Blocks::Tiles((tile_width as usize, tile_height as usize).into()),
                ..Encoding::default()
            },
        )
    }

    fn write_with_encoding(&self, path: impl AsRef<Path>, encoding: Encoding) -> Result<()> {
        self.validate()?;
        let layers = self
            .layers
            .iter()
            .map(|layer| {
                let channels = layer
                    .channels
                    .iter()
                    .map(|channel| {
                        let samples = match channel.sample_type {
                            ExrSampleType::Half => FlatSamples::F16(
                                channel
                                    .samples
                                    .iter()
                                    .copied()
                                    .map(exr::prelude::f16::from_f32)
                                    .collect(),
                            ),
                            ExrSampleType::Float => FlatSamples::F32(channel.samples.clone()),
                        };
                        AnyChannel::new(channel.name.as_str(), samples)
                    })
                    .collect();
                Layer::new(
                    (layer.width as usize, layer.height as usize),
                    if layer.name.is_empty() {
                        metadata_layer_attributes(&self.metadata, None)
                    } else {
                        metadata_layer_attributes(&self.metadata, Some(layer.name.as_str()))
                    },
                    encoding,
                    AnyChannels::sort(channels),
                )
            })
            .collect::<Vec<_>>();
        prelude::Image::from_layers(
            {
                let mut attributes = prelude::ImageAttributes::with_size((
                    self.width as usize,
                    self.height as usize,
                ));
                attributes.pixel_aspect = self.metadata.pixel_aspect;
                attributes
            },
            layers,
        )
        .write()
        .to_file(path)
        .map_err(|error| Error::Exr(error.to_string()))
    }

    /// Selects named channels without flattening the rest of the document.
    pub fn select_plane(&self, selection: PlaneSelection) -> Result<ImagePlane> {
        if selection.channels.is_empty() || selection.channels.len() > 4 {
            return Err(Error::InvalidArgument(
                "a plane selection must contain one to four channels".into(),
            ));
        }
        let layer = self
            .layers
            .iter()
            .find(|layer| layer.name == selection.layer)
            .ok_or_else(|| {
                Error::InvalidArgument(format!("EXR layer not found: {}", selection.layer))
            })?;
        let mut samples = Vec::with_capacity(selection.channels.len());
        for (index, name) in selection.channels.iter().enumerate() {
            if selection.channels[..index]
                .iter()
                .any(|previous| previous == name)
            {
                return Err(Error::InvalidArgument(format!(
                    "EXR channel selected more than once: {name}"
                )));
            }
            let channel = layer
                .channels
                .iter()
                .find(|channel| channel.name == *name)
                .ok_or_else(|| Error::InvalidArgument(format!("EXR channel not found: {name}")))?;
            samples.push(channel.samples.clone());
        }
        Ok(ImagePlane {
            width: self.width,
            height: self.height,
            channel_names: selection.channels,
            samples,
        })
    }

    /// Selects flat EXR channels as ordered scalar texture payloads.
    ///
    /// Channel names follow the order in `selection`; each returned payload preserves the
    /// channel's scalar storage precision and is tightly packed in little-endian byte order.
    pub fn select_scalar_planes(&self, selection: PlaneSelection) -> Result<Vec<ExrScalarPlane>> {
        self.validate()?;
        if selection.channels.is_empty() {
            return Err(Error::InvalidArgument(
                "a scalar plane selection must contain at least one channel".into(),
            ));
        }
        let layer = self
            .layers
            .iter()
            .find(|layer| layer.name == selection.layer)
            .ok_or_else(|| {
                Error::InvalidArgument(format!("EXR layer not found: {}", selection.layer))
            })?;
        let pixel_count = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or_else(|| Error::InvalidArgument("EXR dimensions overflow usize".into()))?;
        let mut planes = Vec::with_capacity(selection.channels.len());
        for (index, name) in selection.channels.iter().enumerate() {
            if selection.channels[..index]
                .iter()
                .any(|previous| previous == name)
            {
                return Err(Error::InvalidArgument(format!(
                    "EXR channel selected more than once: {name}"
                )));
            }
            let channel = layer
                .channels
                .iter()
                .find(|channel| channel.name == *name)
                .ok_or_else(|| Error::InvalidArgument(format!("EXR channel not found: {name}")))?;
            let (format, pixels) = match channel.sample_type {
                ExrSampleType::Half => {
                    let capacity = pixel_count.checked_mul(2).ok_or_else(|| {
                        Error::InvalidArgument("EXR scalar plane size overflowed usize".into())
                    })?;
                    let mut bytes = Vec::with_capacity(capacity);
                    for &sample in &channel.samples {
                        bytes.extend_from_slice(
                            &exr::prelude::f16::from_f32(sample).to_bits().to_le_bytes(),
                        );
                    }
                    (PixelFormat::R16Float, bytes)
                }
                ExrSampleType::Float => {
                    let capacity = pixel_count.checked_mul(4).ok_or_else(|| {
                        Error::InvalidArgument("EXR scalar plane size overflowed usize".into())
                    })?;
                    let mut bytes = Vec::with_capacity(capacity);
                    for &sample in &channel.samples {
                        bytes.extend_from_slice(&sample.to_le_bytes());
                    }
                    (PixelFormat::R32Float, bytes)
                }
            };
            planes.push(ExrScalarPlane {
                channel_name: channel.name.clone(),
                width: self.width,
                height: self.height,
                format,
                pixels,
            });
        }
        Ok(planes)
    }

    /// Replaces one named scalar channel while preserving its EXR sample type and other channels.
    pub fn replace_scalar_plane(&mut self, layer_name: &str, plane: &ExrScalarPlane) -> Result<()> {
        self.validate()?;
        if plane.channel_name.is_empty() {
            return Err(Error::InvalidArgument(
                "scalar plane channel name must not be empty".into(),
            ));
        }
        if plane.width != self.width || plane.height != self.height {
            return Err(Error::InvalidArgument(
                "replacement scalar plane dimensions do not match the document".into(),
            ));
        }
        let expected_len = plane.expected_byte_len().ok_or_else(|| {
            Error::InvalidArgument("replacement scalar plane byte size overflowed usize".into())
        })?;
        if plane.pixels.len() != expected_len {
            return Err(Error::InvalidArgument(format!(
                "replacement scalar plane contains {} bytes, expected {expected_len}",
                plane.pixels.len()
            )));
        }
        let layer_index = self
            .layers
            .iter()
            .position(|layer| layer.name == layer_name)
            .ok_or_else(|| Error::InvalidArgument(format!("EXR layer not found: {layer_name}")))?;
        let channel_index = self.layers[layer_index]
            .channels
            .iter()
            .position(|channel| channel.name == plane.channel_name)
            .ok_or_else(|| {
                Error::InvalidArgument(format!("EXR channel not found: {}", plane.channel_name))
            })?;
        let channel = &self.layers[layer_index].channels[channel_index];
        let matching_format = matches!(
            (channel.sample_type, plane.format),
            (ExrSampleType::Half, PixelFormat::R16Float)
                | (ExrSampleType::Float, PixelFormat::R32Float)
        );
        if !matching_format {
            return Err(Error::InvalidArgument(format!(
                "replacement scalar format {:?} does not match EXR channel sample type {:?}",
                plane.format, channel.sample_type
            )));
        }

        let samples = match plane.format {
            PixelFormat::R16Float => plane
                .pixels
                .as_chunks::<2>()
                .0
                .iter()
                .map(|bytes| exr::prelude::f16::from_bits(u16::from_le_bytes(*bytes)).to_f32())
                .collect::<Vec<_>>(),
            PixelFormat::R32Float => plane
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes))
                .collect::<Vec<_>>(),
            _ => {
                return Err(Error::InvalidArgument(
                    "scalar EXR planes require R16Float or R32Float".into(),
                ));
            }
        };
        if samples.iter().any(|sample| !sample.is_finite()) {
            return Err(Error::InvalidArgument(
                "replacement scalar plane contains a non-finite sample".into(),
            ));
        }
        self.layers[layer_index].channels[channel_index].samples = samples;
        Ok(())
    }

    /// Replaces only the selected channels with samples from a processed plane.
    ///
    /// If any destination is missing or any sample is invalid at its destination
    /// precision, the entire document stays unchanged.
    pub fn replace_plane(&mut self, selection: &PlaneSelection, plane: &ImagePlane) -> Result<()> {
        if plane.width != self.width || plane.height != self.height {
            return Err(Error::InvalidArgument(
                "replacement plane dimensions do not match the document".into(),
            ));
        }
        if plane.channel_names != selection.channels {
            return Err(Error::InvalidArgument(
                "replacement plane channels do not match the selection".into(),
            ));
        }
        self.validate()?;
        let layer = self
            .layers
            .iter_mut()
            .find(|layer| layer.name == selection.layer)
            .ok_or_else(|| {
                Error::InvalidArgument(format!("EXR layer not found: {}", selection.layer))
            })?;
        let mut destinations = Vec::with_capacity(plane.channel_names.len());
        for (name, samples) in plane.channel_names.iter().zip(&plane.samples) {
            let index = layer
                .channels
                .iter()
                .position(|channel| channel.name == *name)
                .ok_or_else(|| Error::InvalidArgument(format!("EXR channel not found: {name}")))?;
            let channel = &layer.channels[index];
            channel.validate_samples(samples, channel.samples.len())?;
            destinations.push(index);
        }
        for (index, samples) in destinations.into_iter().zip(&plane.samples) {
            layer.channels[index].samples.clone_from(samples);
        }
        Ok(())
    }

    /// Validates dimensions, names, and sample storage without touching the filesystem.
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            return Err(Error::InvalidArgument(
                "EXR dimensions must be non-zero".into(),
            ));
        }
        if self.layers.is_empty() {
            return Err(Error::InvalidArgument(
                "EXR document must contain a layer".into(),
            ));
        }
        if self.layers.len() > 1 && self.layers.iter().any(|layer| layer.name.is_empty()) {
            return Err(Error::InvalidArgument(
                "multi-layer EXR documents require non-empty layer names".into(),
            ));
        }
        for (index, layer) in self.layers.iter().enumerate() {
            if self.layers[..index]
                .iter()
                .any(|previous| previous.name == layer.name)
            {
                return Err(Error::InvalidArgument(format!(
                    "EXR layer name {} is duplicated",
                    layer.name
                )));
            }
        }
        let expected_samples = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or_else(|| Error::InvalidArgument("EXR dimensions overflow sample count".into()))?;
        for (layer_index, layer) in self.layers.iter().enumerate() {
            if layer.width != self.width || layer.height != self.height {
                return Err(Error::InvalidArgument(format!(
                    "EXR layer {layer_index} dimensions do not match the document"
                )));
            }
            if layer.channels.is_empty() {
                return Err(Error::InvalidArgument(format!(
                    "EXR layer {layer_index} must contain a channel"
                )));
            }
            for (index, channel) in layer.channels.iter().enumerate() {
                if layer.channels[..index]
                    .iter()
                    .any(|previous| previous.name == channel.name)
                {
                    return Err(Error::InvalidArgument(format!(
                        "EXR channel {} is duplicated in layer {}",
                        channel.name, layer.name
                    )));
                }
            }
            for channel in &layer.channels {
                if channel.name.is_empty() {
                    return Err(Error::InvalidArgument(
                        "EXR channel names must not be empty".into(),
                    ));
                }
                channel.validate_samples(&channel.samples, expected_samples)?;
            }
        }
        Ok(())
    }
}

impl MultipartImageDocument {
    /// Creates and validates an ordered multipart document.
    pub fn new(parts: Vec<ImagePart>) -> Result<Self> {
        let document = Self {
            parts,
            metadata: ImageMetadata::default(),
        };
        document.validate()?;
        Ok(document)
    }

    /// Returns this document with portable metadata attached.
    #[must_use]
    pub fn with_metadata(mut self, metadata: ImageMetadata) -> Self {
        self.metadata = metadata;
        self
    }

    /// Returns the layout represented by this document.
    #[must_use]
    pub fn layout(&self) -> ExrLayout {
        if self
            .parts
            .iter()
            .any(|part| matches!(part, ImagePart::Deep(_)))
        {
            ExrLayout::Deep
        } else {
            ExrLayout::Multipart
        }
    }

    /// Writes an OpenEXR multipart file through the native OpenEXR 3 transport.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate()?;
        let mut names = Vec::new();
        let mut channel_names = Vec::new();
        let mut flat_samples = Vec::new();
        let mut deep_offsets = Vec::new();
        let mut deep_samples = Vec::new();
        let mut channel_inputs = Vec::new();
        let mut part_inputs = Vec::new();
        let owner = self
            .metadata
            .owner
            .as_deref()
            .map(CString::new)
            .transpose()
            .map_err(|_| Error::InvalidArgument("EXR owner must not contain NUL".into()))?;
        let comments = self
            .metadata
            .comments
            .as_deref()
            .map(CString::new)
            .transpose()
            .map_err(|_| Error::InvalidArgument("EXR comments must not contain NUL".into()))?;

        for part in &self.parts {
            match part {
                ImagePart::Flat(layer) => {
                    names.push(CString::new(layer.name.as_str()).map_err(|_| {
                        Error::InvalidArgument("EXR part names must not contain NUL".into())
                    })?);
                    let mut inputs = Vec::new();
                    for channel in &layer.channels {
                        channel_names.push(CString::new(channel.name.as_str()).map_err(|_| {
                            Error::InvalidArgument("EXR channel names must not contain NUL".into())
                        })?);
                        flat_samples.push(channel.samples.clone());
                        let sample_index = flat_samples.len() - 1;
                        inputs.push(fluxen_exr_sys::ChannelInput {
                            name: channel_names.last().expect("channel name stored").as_ptr(),
                            sample_type: match channel.sample_type {
                                ExrSampleType::Half => 1,
                                ExrSampleType::Float => 2,
                            },
                            samples: flat_samples[sample_index].as_ptr(),
                            sample_count: flat_samples[sample_index].len(),
                            offsets: std::ptr::null(),
                            offsets_count: 0,
                        });
                    }
                    channel_inputs.push(inputs);
                    let (block_kind, tile_width, tile_height) = match layer.storage.block {
                        ExrBlock::Scanlines => (0, 0, 0),
                        ExrBlock::Tiles { width, height } => (1, width, height),
                    };
                    part_inputs.push(fluxen_exr_sys::PartInput {
                        name: names.last().expect("part name stored").as_ptr(),
                        width: layer.width,
                        height: layer.height,
                        deep: 0,
                        channels: channel_inputs.last().expect("channels stored").as_ptr(),
                        channel_count: channel_inputs.last().expect("channels stored").len(),
                        block_kind,
                        tile_width,
                        tile_height,
                        owner: owner
                            .as_ref()
                            .map_or(std::ptr::null(), |value| value.as_ptr()),
                        comments: comments
                            .as_ref()
                            .map_or(std::ptr::null(), |value| value.as_ptr()),
                        pixel_aspect: self.metadata.pixel_aspect,
                    });
                }
                ImagePart::Deep(layer) => {
                    names.push(CString::new(layer.name.as_str()).map_err(|_| {
                        Error::InvalidArgument("EXR part names must not contain NUL".into())
                    })?);
                    let mut inputs = Vec::new();
                    for channel in &layer.channels {
                        channel_names.push(CString::new(channel.name.as_str()).map_err(|_| {
                            Error::InvalidArgument("EXR channel names must not contain NUL".into())
                        })?);
                        let mut offsets = Vec::with_capacity(channel.samples.len() + 1);
                        offsets.push(0);
                        for samples in &channel.samples {
                            offsets.push(
                                offsets.last().copied().expect("offset sentinel")
                                    + u32::try_from(samples.len()).map_err(|_| {
                                        Error::InvalidArgument(
                                            "deep sample count exceeds u32".into(),
                                        )
                                    })?,
                            );
                        }
                        deep_offsets.push(offsets);
                        deep_samples.push(
                            channel
                                .samples
                                .iter()
                                .flatten()
                                .copied()
                                .collect::<Vec<_>>(),
                        );
                        let sample_index = deep_samples.len() - 1;
                        let offset_index = deep_offsets.len() - 1;
                        inputs.push(fluxen_exr_sys::ChannelInput {
                            name: channel_names.last().expect("channel name stored").as_ptr(),
                            sample_type: match channel.sample_type {
                                ExrSampleType::Half => 1,
                                ExrSampleType::Float => 2,
                            },
                            samples: deep_samples[sample_index].as_ptr(),
                            sample_count: deep_samples[sample_index].len(),
                            offsets: deep_offsets[offset_index].as_ptr(),
                            offsets_count: deep_offsets[offset_index].len(),
                        });
                    }
                    channel_inputs.push(inputs);
                    let (block_kind, tile_width, tile_height) = match layer.storage.block {
                        ExrBlock::Scanlines => (0, 0, 0),
                        ExrBlock::Tiles { width, height } => (1, width, height),
                    };
                    part_inputs.push(fluxen_exr_sys::PartInput {
                        name: names.last().expect("part name stored").as_ptr(),
                        width: layer.width,
                        height: layer.height,
                        deep: 1,
                        channels: channel_inputs.last().expect("channels stored").as_ptr(),
                        channel_count: channel_inputs.last().expect("channels stored").len(),
                        block_kind,
                        tile_width,
                        tile_height,
                        owner: owner
                            .as_ref()
                            .map_or(std::ptr::null(), |value| value.as_ptr()),
                        comments: comments
                            .as_ref()
                            .map_or(std::ptr::null(), |value| value.as_ptr()),
                        pixel_aspect: self.metadata.pixel_aspect,
                    });
                }
            }
        }
        fluxen_exr_sys::write(path.as_ref(), &part_inputs).map_err(Error::Exr)
    }

    /// Reads a multipart/deep OpenEXR file without flattening its sample topology.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = fluxen_exr_sys::read(path.as_ref()).map_err(Error::Exr)?;
        let mut reader = ByteReader::new(&bytes);
        if reader.take(6)? != b"MFEXR\x01" {
            return Err(Error::Exr(
                "native OpenEXR bridge returned an invalid payload".into(),
            ));
        }
        let part_count = reader.u32()? as usize;
        let mut parts = Vec::with_capacity(part_count);
        let mut metadata = ImageMetadata::default();
        for part_index in 0..part_count {
            let width = reader.u32()?;
            let height = reader.u32()?;
            let name = reader.string()?;
            let deep = reader.u32()? != 0;
            let tiled = reader.u32()? != 0;
            let storage = if tiled {
                ExrPartSpec {
                    block: ExrBlock::Tiles {
                        width: reader.u32()?,
                        height: reader.u32()?,
                    },
                }
            } else {
                ExrPartSpec::default()
            };
            let owner = reader.optional_string()?;
            let comments = reader.optional_string()?;
            let pixel_aspect = reader.f32()?;
            if part_index == 0 {
                metadata = ImageMetadata {
                    owner,
                    comments,
                    pixel_aspect,
                };
            }
            let channel_count = reader.u32()? as usize;
            if deep {
                let mut channels = Vec::with_capacity(channel_count);
                for _ in 0..channel_count {
                    let channel_name = reader.string()?;
                    let sample_type = reader.sample_type()?;
                    let offset_count = reader.u64()? as usize;
                    let offsets = (0..offset_count)
                        .map(|_| reader.u32())
                        .collect::<Result<Vec<_>>>()?;
                    let sample_count = reader.u64()? as usize;
                    let samples = reader.f32s(sample_count)?;
                    if offsets.is_empty() || offsets.last().copied() != Some(samples.len() as u32) {
                        return Err(Error::Exr("native deep EXR offsets are invalid".into()));
                    }
                    let per_pixel = offsets
                        .windows(2)
                        .map(|window| samples[window[0] as usize..window[1] as usize].to_vec())
                        .collect();
                    channels.push(DeepImageChannel {
                        name: channel_name,
                        sample_type,
                        samples: per_pixel,
                    });
                }
                parts.push(ImagePart::Deep(DeepImageLayer {
                    name,
                    width,
                    height,
                    channels,
                    storage,
                }));
            } else {
                let mut channels = Vec::with_capacity(channel_count);
                for _ in 0..channel_count {
                    let channel_name = reader.string()?;
                    let sample_type = reader.sample_type()?;
                    let sample_count = reader.u64()? as usize;
                    channels.push(ImageChannel {
                        name: channel_name,
                        sample_type,
                        samples: reader.f32s(sample_count)?,
                    });
                }
                parts.push(ImagePart::Flat(ImageLayer {
                    name,
                    width,
                    height,
                    channels,
                    storage,
                }));
            }
        }
        Self::new(parts).map(|document| document.with_metadata(metadata))
    }

    /// Validates part dimensions, channel names, and deep sample topology.
    pub fn validate(&self) -> Result<()> {
        if self.parts.is_empty() {
            return Err(Error::InvalidArgument(
                "multipart EXR needs one part".into(),
            ));
        }
        for (part_index, part) in self.parts.iter().enumerate() {
            let (name, width, height, channel_names) = match part {
                ImagePart::Flat(layer) => (
                    &layer.name,
                    layer.width,
                    layer.height,
                    layer
                        .channels
                        .iter()
                        .map(|channel| &channel.name)
                        .collect::<Vec<_>>(),
                ),
                ImagePart::Deep(layer) => (
                    &layer.name,
                    layer.width,
                    layer.height,
                    layer
                        .channels
                        .iter()
                        .map(|channel| &channel.name)
                        .collect::<Vec<_>>(),
                ),
            };
            if name.is_empty() && self.parts.len() > 1 {
                return Err(Error::InvalidArgument(format!(
                    "multipart EXR part {part_index} needs a name"
                )));
            }
            if width == 0 || height == 0 || channel_names.is_empty() {
                return Err(Error::InvalidArgument(format!(
                    "EXR part {part_index} has invalid dimensions or channels"
                )));
            }
            if channel_names
                .iter()
                .enumerate()
                .any(|(index, value)| value.is_empty() || channel_names[..index].contains(value))
            {
                return Err(Error::InvalidArgument(format!(
                    "EXR part {part_index} has duplicate or empty channel names"
                )));
            }
            match part {
                ImagePart::Flat(layer) => {
                    let expected = width as usize * height as usize;
                    if layer
                        .channels
                        .iter()
                        .any(|channel| channel.samples.len() != expected)
                    {
                        return Err(Error::InvalidArgument(format!(
                            "EXR part {part_index} flat sample count mismatch"
                        )));
                    }
                }
                ImagePart::Deep(layer) => {
                    let expected = width as usize * height as usize;
                    if layer
                        .channels
                        .iter()
                        .any(|channel| channel.samples.len() != expected)
                    {
                        return Err(Error::InvalidArgument(format!(
                            "EXR part {part_index} deep pixel count mismatch"
                        )));
                    }
                    let reference = &layer.channels[0].samples;
                    if layer.channels.iter().any(|channel| {
                        channel
                            .samples
                            .iter()
                            .zip(reference)
                            .any(|(a, b)| a.len() != b.len())
                    }) {
                        return Err(Error::InvalidArgument(format!(
                            "EXR part {part_index} deep channels have different sample counts"
                        )));
                    }
                    if layer
                        .channels
                        .iter()
                        .flat_map(|channel| channel.samples.iter().flatten())
                        .any(|value| !value.is_finite())
                    {
                        return Err(Error::InvalidArgument(
                            "deep EXR contains a non-finite sample".into(),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

struct ByteReader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }
    fn take(&mut self, length: usize) -> Result<&'a [u8]> {
        let end = self
            .offset
            .checked_add(length)
            .ok_or_else(|| Error::Exr("native EXR payload overflow".into()))?;
        let value = self
            .bytes
            .get(self.offset..end)
            .ok_or_else(|| Error::Exr("native EXR payload is truncated".into()))?;
        self.offset = end;
        Ok(value)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("validated integer width"),
        ))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("validated integer width"),
        ))
    }
    fn string(&mut self) -> Result<String> {
        let length = self.u32()? as usize;
        String::from_utf8(self.take(length)?.to_vec())
            .map_err(|_| Error::Exr("native EXR name is not UTF-8".into()))
    }
    fn f32s(&mut self, count: usize) -> Result<Vec<f32>> {
        (0..count)
            .map(|_| {
                Ok(f32::from_le_bytes(
                    self.take(4)?.try_into().expect("validated float width"),
                ))
            })
            .collect()
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(
            self.take(4)?.try_into().expect("validated float width"),
        ))
    }
    fn optional_string(&mut self) -> Result<Option<String>> {
        let value = self.string()?;
        Ok((!value.is_empty()).then_some(value))
    }
    fn sample_type(&mut self) -> Result<ExrSampleType> {
        match self.u32()? {
            1 => Ok(ExrSampleType::Half),
            2 => Ok(ExrSampleType::Float),
            _ => Err(Error::Exr("native EXR sample type is unknown".into())),
        }
    }
}

fn metadata_layer_attributes(metadata: &ImageMetadata, name: Option<&str>) -> LayerAttributes {
    let mut attributes = name.map(LayerAttributes::named).unwrap_or_default();
    attributes.owner = metadata.owner.as_deref().map(exr::prelude::Text::from);
    attributes.comments = metadata.comments.as_deref().map(exr::prelude::Text::from);
    attributes
}

fn f16_to_f32(value: exr::prelude::f16) -> f32 {
    value.to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_window_fixture(
        path: &Path,
        display_position: exr::prelude::Vec2<i32>,
        layer_position: exr::prelude::Vec2<i32>,
        display_size: (usize, usize),
        layer_size: (usize, usize),
    ) {
        let sample_count = layer_size.0 * layer_size.1;
        let channel = AnyChannel::new("Z", FlatSamples::F32(vec![1.0; sample_count]));
        let layer_attributes = LayerAttributes {
            layer_position,
            ..LayerAttributes::default()
        };
        let layer = Layer::new(
            layer_size,
            layer_attributes,
            Encoding::default(),
            AnyChannels::sort(vec![channel].into()),
        );
        let mut image_attributes = prelude::ImageAttributes::with_size(display_size);
        image_attributes.display_window =
            exr::prelude::IntegerBounds::new(display_position, display_size);
        prelude::Image::from_layers(image_attributes, vec![layer])
            .write()
            .to_file(path)
            .unwrap();
    }

    fn document() -> ImageDocument {
        ImageDocument::new(
            2,
            1,
            vec![
                ImageLayer::new(
                    "beauty",
                    2,
                    1,
                    vec![
                        ImageChannel::new("R", ExrSampleType::Float, vec![1.0, 2.0]),
                        ImageChannel::new("G", ExrSampleType::Float, vec![3.0, 4.0]),
                    ],
                ),
                ImageLayer::new(
                    "depth",
                    2,
                    1,
                    vec![ImageChannel::new("Z", ExrSampleType::Float, vec![5.0, 6.0])],
                ),
            ],
        )
        .unwrap()
    }

    #[test]
    fn capabilities_make_unsupported_exr_layouts_explicit() {
        let capabilities = ImageDocument::capabilities();
        assert!(capabilities.flat_layers);
        assert!(capabilities.tiled);
        assert!(capabilities.multipart);
        assert!(capabilities.deep);
    }

    #[test]
    fn preserves_document_metadata_across_flat_exr_round_trip() {
        let source = document().with_metadata(ImageMetadata {
            owner: Some("MotionForge".into()),
            comments: Some("HDR fixture".into()),
            pixel_aspect: 1.25,
        });
        let path = std::env::temp_dir().join(format!(
            "motionforge-metadata-{}-{}.exr",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        source.write(&path).unwrap();
        let loaded = ImageDocument::read(&path).unwrap();
        assert_eq!(loaded.metadata, source.metadata);
        assert_eq!(loaded.layout(), ExrLayout::Flat);
        assert_eq!(
            ImageDocument::read_with_policy(&path, ExrFeaturePolicy::FlatOnly)
                .unwrap()
                .layout(),
            ExrLayout::Flat
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn writes_and_reads_flat_tiled_exr_layers() {
        let source = document();
        let path = std::env::temp_dir().join(format!(
            "motionforge-tiled-{}-{}.exr",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        source.write_tiled(&path, 1, 1).unwrap();
        let loaded = ImageDocument::read(&path).unwrap();
        assert_eq!(loaded.layers, source.layers);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn native_bridge_round_trips_multipart_and_deep_samples() {
        let mut tiled_half = ImageLayer::new(
            "tiled_half",
            2,
            2,
            vec![ImageChannel::new(
                "Y",
                ExrSampleType::Half,
                vec![0.0, 1.5, 2.25, 65_504.0],
            )],
        );
        tiled_half.storage = ExrPartSpec {
            block: ExrBlock::Tiles {
                width: 1,
                height: 1,
            },
        };
        let deep_tiled = DeepImageLayer {
            name: "deep_tiled".into(),
            width: 2,
            height: 1,
            channels: vec![DeepImageChannel {
                name: "Z".into(),
                sample_type: ExrSampleType::Half,
                samples: vec![vec![1.0, 2.0], vec![3.0]],
            }],
            storage: ExrPartSpec {
                block: ExrBlock::Tiles {
                    width: 1,
                    height: 1,
                },
            },
        };
        let source = MultipartImageDocument::new(vec![
            ImagePart::Flat(ImageLayer::new(
                "beauty",
                2,
                1,
                vec![ImageChannel::new(
                    "R",
                    ExrSampleType::Float,
                    vec![0.25, 0.5],
                )],
            )),
            ImagePart::Flat(tiled_half),
            ImagePart::Deep(DeepImageLayer {
                name: "deep_scanline".into(),
                width: 2,
                height: 1,
                channels: vec![DeepImageChannel {
                    name: "Z".into(),
                    sample_type: ExrSampleType::Float,
                    samples: vec![vec![1.0, 2.0], vec![3.0]],
                }],
                storage: ExrPartSpec::default(),
            }),
            ImagePart::Deep(deep_tiled),
        ])
        .unwrap()
        .with_metadata(ImageMetadata {
            owner: Some("MotionForge".into()),
            comments: Some("complete EXR matrix".into()),
            pixel_aspect: 1.25,
        });
        let path = std::env::temp_dir().join(format!(
            "motionforge-multipart-deep-{}-{}.exr",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        source.write(&path).unwrap();
        let loaded = MultipartImageDocument::read(&path).unwrap();
        assert_eq!(loaded, source);
        assert_eq!(loaded.layout(), ExrLayout::Deep);
        assert!(matches!(
            ImageDocument::read_with_policy(&path, ExrFeaturePolicy::FlatOnly),
            Err(Error::UnsupportedExrFeature(_))
        ));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn half_channel_validation_checks_binary16_before_export() {
        let depth = |kind, samples: Vec<f32>| {
            let width = samples.len() as u32;
            let channel = ImageChannel::new("Z", kind, samples);
            ImageDocument::new(
                width,
                1,
                vec![ImageLayer::new("depth", width, 1, vec![channel])],
            )
        };
        let select = || PlaneSelection::new("depth", ["Z"]);
        let mut valid = depth(ExrSampleType::Half, vec![65_504.0, -65_504.0, 0.1]).unwrap();
        let planes = valid.select_scalar_planes(select()).unwrap();
        assert_eq!(planes[0].pixels, [0xff, 0x7b, 0xff, 0xfb, 0x66, 0x2e]);
        valid.replace_scalar_plane("depth", &planes[0]).unwrap();
        assert_eq!(
            valid.layers[0].channels[0].samples,
            [65_504.0, -65_504.0, 0.099_975_586]
        );

        for value in [100_000.0_f32, -100_000.0] {
            assert!(matches!(
                depth(ExrSampleType::Half, vec![value]),
                Err(Error::InvalidArgument(_))
            ));
            let mut float = depth(ExrSampleType::Float, vec![value]).unwrap();
            let planes = float.select_scalar_planes(select()).unwrap();
            assert_eq!(planes[0].pixels, value.to_le_bytes());
            float.layers[0].channels[0].sample_type = ExrSampleType::Half;
            assert!(matches!(
                float.select_scalar_planes(select()),
                Err(Error::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn failed_plane_replacement_leaves_every_channel_intact() {
        let mut image = document();
        for channel in &mut image.layers[0].channels {
            channel.sample_type = ExrSampleType::Half;
        }
        let original = image.clone();
        for (second, value) in [("missing", 8.0_f32), ("G", 100_000.0)] {
            let names = ["R", second];
            let bytes = [7.0_f32, value, 0.0, 1.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect::<Vec<_>>()
                .repeat(2);
            let plane = ImagePlane::from_rgba32_float_bytes(2, 1, names, &bytes).unwrap();
            assert!(matches!(
                image.replace_plane(&PlaneSelection::new("beauty", names), &plane),
                Err(Error::InvalidArgument(_))
            ));
            assert_eq!(image, original, "partial edit after rejecting {second}");
        }
    }

    #[test]
    fn rejects_non_finite_samples() {
        let error = ImageDocument::new(
            1,
            1,
            vec![ImageLayer::new(
                "beauty",
                1,
                1,
                vec![ImageChannel::new("R", ExrSampleType::Float, vec![f32::NAN])],
            )],
        )
        .unwrap_err();

        assert!(error.to_string().contains("non-finite"));
    }

    #[test]
    fn rejects_mismatched_channel_length() {
        let error = ImageDocument::new(
            2,
            2,
            vec![ImageLayer::new(
                "beauty",
                2,
                2,
                vec![ImageChannel::new("R", ExrSampleType::Float, vec![0.0; 3])],
            )],
        )
        .unwrap_err();

        assert!(error.to_string().contains("expected 4"));
    }

    #[test]
    fn rejects_duplicate_channel_names() {
        let error = ImageDocument::new(
            1,
            1,
            vec![ImageLayer::new(
                "beauty",
                1,
                1,
                vec![
                    ImageChannel::new("R", ExrSampleType::Float, vec![0.0]),
                    ImageChannel::new("R", ExrSampleType::Float, vec![1.0]),
                ],
            )],
        )
        .unwrap_err();

        assert!(error.to_string().contains("duplicated"));
    }

    #[test]
    fn reconstructs_and_replaces_only_the_selected_plane() {
        let mut document = document();
        let selection = PlaneSelection::new("beauty", ["R", "G"]);
        let plane = document.select_plane(selection.clone()).unwrap();
        let bytes = plane.rgba32_float_bytes();
        let replacement = ImagePlane::from_rgba32_float_bytes(2, 1, ["R", "G"], &bytes).unwrap();
        document.replace_plane(&selection, &replacement).unwrap();

        let beauty = &document.layers[0].channels;
        assert_eq!(
            beauty
                .iter()
                .find(|channel| channel.name == "R")
                .unwrap()
                .samples,
            vec![1.0, 2.0]
        );
        assert_eq!(
            beauty
                .iter()
                .find(|channel| channel.name == "G")
                .unwrap()
                .samples,
            vec![3.0, 4.0]
        );
        assert_eq!(document.layers[1].channels[0].samples, vec![5.0, 6.0]);
    }

    #[test]
    fn rejects_plane_reconstruction_with_invalid_byte_length() {
        let error = ImagePlane::from_rgba32_float_bytes(2, 1, ["R"], &[0; 15]).unwrap_err();
        assert!(error.to_string().contains("byte length"));
    }

    #[test]
    fn round_trips_multiple_flat_layers() {
        let path = std::env::temp_dir().join(format!(
            "motionforge-multilayer-{}-{}.exr",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let source = document();
        source.write(&path).unwrap();
        let loaded = ImageDocument::read(&path).unwrap();
        assert_eq!(loaded.layers.len(), 2);
        assert_eq!(loaded.layers[0].name, "beauty");
        assert_eq!(loaded.layers[1].name, "depth");
        assert_eq!(
            loaded
                .select_plane(PlaneSelection::new("depth", ["Z"]))
                .unwrap()
                .rgba32_float_bytes()
                .len(),
            32
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_equal_nonzero_data_and_display_window_origins() {
        let path = std::env::temp_dir().join(format!(
            "motionforge-exr-nonzero-origin-{}.exr",
            std::process::id()
        ));
        write_window_fixture(
            &path,
            exr::prelude::Vec2(3, -2),
            exr::prelude::Vec2(3, -2),
            (2, 2),
            (2, 2),
        );

        let result = ImageDocument::read(&path);
        let _ = std::fs::remove_file(path);
        assert!(
            matches!(result, Err(Error::UnsupportedExrFeature(_))),
            "a nonzero EXR origin must not be silently discarded: {result:?}"
        );
    }

    #[test]
    fn rejects_data_window_origin_different_from_display_window_origin() {
        let path = std::env::temp_dir().join(format!(
            "motionforge-exr-mismatched-origin-{}.exr",
            std::process::id()
        ));
        write_window_fixture(
            &path,
            exr::prelude::Vec2(0, 0),
            exr::prelude::Vec2(1, 0),
            (2, 2),
            (2, 2),
        );

        let result = ImageDocument::read(&path);
        let _ = std::fs::remove_file(path);
        assert!(
            matches!(result, Err(Error::UnsupportedExrFeature(_))),
            "a data/display window offset must not be silently discarded: {result:?}"
        );
    }

    #[test]
    fn rejects_layer_data_window_size_different_from_display_window() {
        let path = std::env::temp_dir().join(format!(
            "motionforge-exr-mismatched-window-size-{}.exr",
            std::process::id()
        ));
        write_window_fixture(
            &path,
            exr::prelude::Vec2(0, 0),
            exr::prelude::Vec2(0, 0),
            (2, 2),
            (1, 2),
        );

        let result = ImageDocument::read(&path);
        let _ = std::fs::remove_file(path);
        assert!(
            matches!(result, Err(Error::UnsupportedExrFeature(_))),
            "a layer/display window size mismatch must not be flattened: {result:?}"
        );
    }
}
