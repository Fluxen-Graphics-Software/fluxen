//! Narrow OME-TIFF and OME-Zarr scalar dataset adapters.

use std::path::Path;

#[cfg(feature = "ome-zarr")]
use std::{fs, path::PathBuf};

use fluxen_core::scientific::{Axis, AxisSet, AxisType, PhysicalCalibration, ScalarType, Unit};
use fluxen_science::{ChunkShape, DatasetDesc};

/// A complete scalar scientific dataset accepted by the narrow file adapters.
#[derive(Clone, Debug, PartialEq)]
pub struct ScientificDatasetFile {
    /// Logical axes, scalar type, and physical calibration.
    pub descriptor: DatasetDesc,
    /// Logical chunk shape used by chunked storage formats.
    pub chunk_shape: ChunkShape,
    /// Tightly packed little-endian `U16` samples in `T,C,Z,Y,X` axis order.
    pub bytes: Vec<u8>,
}

impl ScientificDatasetFile {
    /// Creates and validates an adapter-owned scalar dataset payload.
    pub fn new(
        descriptor: DatasetDesc,
        chunk_shape: ChunkShape,
        bytes: Vec<u8>,
    ) -> Result<Self, ScientificFormatError> {
        let dataset = Self {
            descriptor,
            chunk_shape,
            bytes,
        };
        dataset.validate()?;
        Ok(dataset)
    }

    /// Validates the narrow scalar and packed-payload contract shared by both adapters.
    pub fn validate(&self) -> Result<(), ScientificFormatError> {
        if self.descriptor.scalar() != ScalarType::U16 {
            return Err(ScientificFormatError::UnsupportedScalar {
                actual: self.descriptor.scalar(),
            });
        }
        if self
            .chunk_shape
            .as_array()
            .into_iter()
            .zip(self.descriptor.shape())
            .any(|(chunk, dimension)| chunk > dimension)
        {
            return Err(ScientificFormatError::Unsupported {
                format: "scientific dataset",
                detail: "chunk dimensions larger than the dataset extent",
            });
        }
        let expected = usize::try_from(self.descriptor.element_count()?)
            .map_err(|_| {
                ScientificFormatError::InvalidMetadata("payload length exceeds usize".into())
            })?
            .checked_mul(2)
            .ok_or_else(|| {
                ScientificFormatError::InvalidMetadata("payload byte length overflow".into())
            })?;
        if self.bytes.len() != expected {
            return Err(ScientificFormatError::PayloadLength {
                expected,
                actual: self.bytes.len(),
            });
        }
        Ok(())
    }
}

/// The intentionally narrow subset supported by a scientific adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScientificFormatSupport {
    /// The adapter accepts unsigned 16-bit scalar samples.
    pub u16_scalar: bool,
    /// The adapter serializes all canonical `T,C,Z,Y,X` axes.
    pub tczyx_axes: bool,
    /// The adapter writes uncompressed scalar storage.
    pub uncompressed_scalar: bool,
}

/// Configuration for deterministic, bounded OME-Zarr chunk processing.
#[cfg(feature = "ome-zarr")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZarrExecutionConfig {
    /// Maximum number of decoded payloads allowed to remain resident.
    pub max_resident_chunks: usize,
}

#[cfg(feature = "ome-zarr")]
impl ZarrExecutionConfig {
    /// Creates a bounded execution configuration.
    pub const fn new(max_resident_chunks: usize) -> Self {
        Self {
            max_resident_chunks,
        }
    }
}

/// Observable counters from a row-major OME-Zarr chunk execution.
#[cfg(feature = "ome-zarr")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZarrExecutionReport {
    /// Number of chunks read and written.
    pub chunks_processed: u64,
    /// Total encoded bytes read from chunk files.
    pub bytes_read: u64,
    /// Total encoded bytes written to chunk files.
    pub bytes_written: u64,
    /// Maximum number of decoded payloads resident at once.
    pub peak_resident_chunks: usize,
}

/// Metadata handle for a local, one-scale, uncompressed OME-Zarr v2 U16 dataset.
#[cfg(feature = "ome-zarr")]
#[derive(Clone, Debug)]
pub struct OmeZarrDataset {
    root: PathBuf,
    descriptor: DatasetDesc,
    chunk_shape: ChunkShape,
}

#[cfg(feature = "ome-zarr")]
impl OmeZarrDataset {
    /// Opens only `.zgroup`, `.zarray`, and `.zattrs`; pixel chunks are not read.
    pub fn open(root: impl AsRef<Path>) -> Result<Self, ScientificFormatError> {
        let root = root.as_ref().to_owned();
        let (descriptor, chunk_shape) = read_zarr_metadata(&root)?;
        Ok(Self {
            root,
            descriptor,
            chunk_shape,
        })
    }

    /// Creates an empty metadata-only dataset directory for chunk-at-a-time writes.
    pub fn create(
        root: impl AsRef<Path>,
        descriptor: DatasetDesc,
        chunk_shape: ChunkShape,
    ) -> Result<Self, ScientificFormatError> {
        validate_zarr_descriptor(&descriptor, chunk_shape)?;
        let root = root.as_ref().to_owned();
        if root.exists() {
            let mut entries = fs::read_dir(&root)?;
            if entries.next().transpose()?.is_some() {
                return Err(ScientificFormatError::Unsupported {
                    format: "OME-Zarr",
                    detail: "overwriting a non-empty dataset directory",
                });
            }
        } else {
            fs::create_dir_all(&root)?;
        }
        fs::create_dir_all(root.join("0"))?;
        write_zarr_metadata(&root, &descriptor, chunk_shape)?;
        Ok(Self {
            root,
            descriptor,
            chunk_shape,
        })
    }

    /// Returns the logical descriptor without loading pixel data.
    pub const fn descriptor(&self) -> &DatasetDesc {
        &self.descriptor
    }

    /// Returns the stored canonical `T,C,Z,Y,X` chunk shape.
    pub const fn chunk_shape(&self) -> ChunkShape {
        self.chunk_shape
    }

    /// Reads one full encoded Zarr chunk and validates its fixed padded size.
    pub fn read_chunk(
        &self,
        coord: fluxen_science::ChunkCoord,
    ) -> Result<fluxen_science::Chunk, ScientificFormatError> {
        let request = self.descriptor.chunk_request(self.chunk_shape, coord)?;
        let bytes = fs::read(self.root.join("0").join(chunk_file_name(coord.as_array())))?;
        validate_chunk_bytes(self.chunk_shape, coord, bytes.len())?;
        Ok(fluxen_science::Chunk::from_bytes(request, bytes))
    }

    /// Writes one full encoded Zarr chunk after validating its coordinate and size.
    pub fn write_chunk(
        &mut self,
        coord: fluxen_science::ChunkCoord,
        bytes: &[u8],
    ) -> Result<(), ScientificFormatError> {
        self.descriptor.chunk_request(self.chunk_shape, coord)?;
        validate_chunk_bytes(self.chunk_shape, coord, bytes.len())?;
        fs::write(
            self.root.join("0").join(chunk_file_name(coord.as_array())),
            bytes,
        )?;
        Ok(())
    }

    /// Processes chunks in deterministic row-major order with one payload lifetime at a time.
    pub fn process_chunks<F>(
        &self,
        output: &mut Self,
        config: ZarrExecutionConfig,
        mut process: F,
    ) -> Result<ZarrExecutionReport, ScientificFormatError>
    where
        F: FnMut(
            fluxen_science::ChunkRequest,
            &[u8],
            &mut Vec<u8>,
        ) -> Result<(), ScientificFormatError>,
    {
        if config.max_resident_chunks == 0 {
            return Err(ScientificFormatError::InvalidExecutionConfig);
        }
        if self.descriptor != output.descriptor || self.chunk_shape != output.chunk_shape {
            return Err(ScientificFormatError::DatasetMismatch);
        }
        let mut report = ZarrExecutionReport {
            peak_resident_chunks: 1,
            ..ZarrExecutionReport::default()
        };
        for request in self.descriptor.chunks(self.chunk_shape)? {
            let request = request?;
            let chunk = self.read_chunk(request.coord())?;
            let input_bytes = chunk.bytes();
            report.bytes_read += input_bytes.len() as u64;
            let mut processed = Vec::with_capacity(input_bytes.len());
            process(request, input_bytes, &mut processed)?;
            output.write_chunk(request.coord(), &processed)?;
            report.bytes_written += processed.len() as u64;
            report.chunks_processed += 1;
        }
        Ok(report)
    }
}

/// Typed failures for scientific file adapter validation and transport.
#[derive(Debug, thiserror::Error)]
pub enum ScientificFormatError {
    /// A filesystem operation failed.
    #[error("filesystem error: {0}")]
    Io(#[from] std::io::Error),
    /// The dataset violates its storage or scheduling contract.
    #[error("dataset contract error: {0}")]
    Dataset(#[from] fluxen_science::DatasetError),
    /// The scientific dataset descriptor is invalid.
    #[error("scientific descriptor error: {0}")]
    Descriptor(#[from] fluxen_core::scientific::ScientificDescriptorError),
    /// The adapter cannot encode or decode the requested scalar type.
    #[error("unsupported scientific scalar type {actual:?}; only U16 is supported")]
    UnsupportedScalar {
        /// Scalar type supplied to the adapter.
        actual: fluxen_core::ScalarType,
    },
    /// The dataset payload length does not match its descriptor.
    #[error("scientific payload contains {actual} bytes, expected {expected}")]
    PayloadLength {
        /// Required payload length in bytes.
        expected: usize,
        /// Supplied payload length in bytes.
        actual: usize,
    },
    /// Required scientific metadata is absent or invalid.
    #[error("scientific metadata is missing or invalid: {0}")]
    InvalidMetadata(String),
    /// The requested format was not enabled at build time.
    #[error("scientific format feature {format} is not enabled")]
    FeatureDisabled {
        /// Feature name for the requested format.
        format: &'static str,
    },
    /// The format adapter does not support the requested operation or data.
    #[error("scientific format feature {format} does not support {detail}")]
    Unsupported {
        /// Format whose adapter reported the limitation.
        format: &'static str,
        /// Description of the unsupported capability.
        detail: &'static str,
    },
    /// The TIFF codec reported an error.
    #[error("TIFF transport error: {0}")]
    Tiff(String),
    /// A Zarr chunk has a byte length inconsistent with its descriptor.
    #[error("OME-Zarr chunk {coord:?} contains {actual} bytes, expected {expected}")]
    ChunkPayload {
        /// Coordinate of the malformed chunk.
        coord: fluxen_science::ChunkCoord,
        /// Required chunk length in bytes.
        expected: usize,
        /// Supplied chunk length in bytes.
        actual: usize,
    },
    /// The execution configuration specifies a zero chunk residency limit.
    #[error("OME-Zarr execution requires a non-zero residency limit")]
    InvalidExecutionConfig,
    /// Input and output datasets have different descriptors or chunk shapes.
    #[error("OME-Zarr input and output descriptors must match")]
    DatasetMismatch,
}

impl ScientificFormatSupport {
    /// Returns the scalar subset implemented by the OME-TIFF adapter.
    #[cfg(feature = "ome-tiff")]
    pub const fn ome_tiff() -> Self {
        Self {
            u16_scalar: true,
            tczyx_axes: true,
            uncompressed_scalar: true,
        }
    }

    /// Returns the scalar subset implemented by the OME-Zarr adapter.
    #[cfg(feature = "ome-zarr")]
    pub const fn ome_zarr() -> Self {
        Self {
            u16_scalar: true,
            tczyx_axes: true,
            uncompressed_scalar: true,
        }
    }
}

#[cfg(feature = "ome-tiff")]
/// Writes a valid multi-IFD OME-TIFF with `uint16` grayscale planes and OME-XML metadata.
///
/// The supported subset is uncompressed `U16` scalar data in canonical `T,C,Z,Y,X` order.
/// RGB samples, pyramids, tiled storage, BigTIFF, and non-`U16` scalars are
/// rejected rather than silently converted. TIFF strip layout does not preserve a logical
/// `ChunkShape`; reading returns one full `Y,X` plane per logical chunk.
pub fn write_ome_tiff(
    path: impl AsRef<Path>,
    dataset: &ScientificDatasetFile,
) -> Result<(), ScientificFormatError> {
    use std::fs::File;

    use tiff::{
        encoder::{TiffEncoder, colortype::Gray16},
        tags::Tag,
    };

    dataset.validate()?;
    let [time, channels, depth, height, width] = dataset.descriptor.shape();
    let width = u32::try_from(width)
        .map_err(|_| ScientificFormatError::InvalidMetadata("X extent exceeds TIFF u32".into()))?;
    let height = u32::try_from(height)
        .map_err(|_| ScientificFormatError::InvalidMetadata("Y extent exceeds TIFF u32".into()))?;
    let plane_elements = usize::try_from(
        u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or_else(|| {
                ScientificFormatError::InvalidMetadata("TIFF plane dimensions overflow".into())
            })?,
    )
    .map_err(|_| ScientificFormatError::InvalidMetadata("TIFF plane exceeds usize".into()))?;
    let plane_bytes = plane_elements.checked_mul(2).ok_or_else(|| {
        ScientificFormatError::InvalidMetadata("TIFF plane byte length overflow".into())
    })?;
    let plane_count = time
        .checked_mul(channels)
        .and_then(|value| value.checked_mul(depth))
        .ok_or_else(|| {
            ScientificFormatError::InvalidMetadata("TIFF plane count overflow".into())
        })?;
    let ome_xml = ome_tiff_metadata(
        [time, channels, depth, u64::from(height), u64::from(width)],
        dataset.descriptor.calibration(),
        plane_count,
    );

    let file = File::create(path)?;
    let mut encoder = TiffEncoder::new(file).map_err(tiff_error)?;
    for plane_index in 0..usize::try_from(plane_count).map_err(|_| {
        ScientificFormatError::InvalidMetadata("TIFF plane count exceeds usize".into())
    })? {
        let start = plane_index
            .checked_mul(plane_elements)
            .and_then(|value| value.checked_mul(2))
            .ok_or_else(|| {
                ScientificFormatError::InvalidMetadata("TIFF plane offset overflow".into())
            })?;
        let end = start.checked_add(plane_bytes).ok_or_else(|| {
            ScientificFormatError::InvalidMetadata("TIFF plane end overflow".into())
        })?;
        let (sample_bytes, remainder) = dataset.bytes[start..end].as_chunks::<2>();
        debug_assert!(remainder.is_empty());
        let samples = sample_bytes
            .iter()
            .map(|sample| u16::from_le_bytes([sample[0], sample[1]]))
            .collect::<Vec<_>>();
        let mut image = encoder
            .new_image::<Gray16>(width, height)
            .map_err(tiff_error)?;
        if plane_index == 0 {
            image
                .encoder()
                .write_tag(Tag::ImageDescription, ome_xml.as_str())
                .map_err(tiff_error)?;
        }
        image.write_data(&samples).map_err(tiff_error)?;
    }
    Ok(())
}

#[cfg(feature = "ome-tiff")]
/// Reads the supported OME-TIFF subset into a validated MotionForge scalar dataset.
///
/// The returned chunk shape is `[1, 1, 1, Y, X]` because TIFF strips do not encode the logical
/// chunk shape used by a source dataset.
/// The calibration has one shared unit. Explicit spacing and position units must agree
/// with PhysicalSizeXUnit. Older files without position units inherit that same unit.
pub fn read_ome_tiff(
    path: impl AsRef<Path>,
) -> Result<ScientificDatasetFile, ScientificFormatError> {
    use std::{fs::File, io::BufReader};

    use tiff::{
        ColorType,
        decoder::{Decoder, DecodingResult},
        tags::Tag,
    };

    let file = File::open(path)?;
    let mut decoder = Decoder::new(BufReader::new(file)).map_err(tiff_error)?;
    let metadata = decoder
        .get_tag_ascii_string(Tag::ImageDescription)
        .map_err(tiff_error)?;
    let (shape, calibration) = parse_ome_tiff_metadata(&metadata)?;
    let expected_plane_count = shape[0]
        .checked_mul(shape[1])
        .and_then(|value| value.checked_mul(shape[2]))
        .ok_or_else(|| {
            ScientificFormatError::InvalidMetadata("OME-TIFF plane count overflow".into())
        })?;
    let expected_dimensions = (
        u32::try_from(shape[4]).map_err(|_| {
            ScientificFormatError::InvalidMetadata("X extent exceeds TIFF u32".into())
        })?,
        u32::try_from(shape[3]).map_err(|_| {
            ScientificFormatError::InvalidMetadata("Y extent exceeds TIFF u32".into())
        })?,
    );
    let mut bytes = Vec::new();
    for plane_index in 0..expected_plane_count {
        if plane_index > 0 {
            if !decoder.more_images() {
                return Err(ScientificFormatError::InvalidMetadata(
                    "OME-TIFF declares more planes than the TIFF contains".into(),
                ));
            }
            decoder.next_image().map_err(tiff_error)?;
        }
        if decoder.dimensions().map_err(tiff_error)? != expected_dimensions {
            return Err(ScientificFormatError::InvalidMetadata(
                "OME-TIFF plane dimensions differ from OME metadata".into(),
            ));
        }
        if !matches!(
            decoder.colortype().map_err(tiff_error)?,
            ColorType::Gray(16)
        ) {
            return Err(ScientificFormatError::Unsupported {
                format: "OME-TIFF",
                detail: "samples other than grayscale unsigned 16-bit planes",
            });
        }
        let samples = match decoder.read_image().map_err(tiff_error)? {
            DecodingResult::U16(samples) => samples,
            _ => {
                return Err(ScientificFormatError::Unsupported {
                    format: "OME-TIFF",
                    detail: "samples other than grayscale unsigned 16-bit planes",
                });
            }
        };
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
    }
    if decoder.more_images() {
        return Err(ScientificFormatError::Unsupported {
            format: "OME-TIFF",
            detail: "additional TIFF planes outside the declared OME dataset",
        });
    }
    let descriptor = dataset_desc(shape, calibration)?;
    ScientificDatasetFile::new(
        descriptor,
        ChunkShape::new([1, 1, 1, shape[3], shape[4]])?,
        bytes,
    )
}

#[cfg(feature = "ome-zarr")]
/// Writes a standards-compliant, uncompressed OME-Zarr v0.4/Zarr v2 scalar dataset directory.
///
/// The adapter writes `.zgroup`, `.zattrs`, `0/.zarray`, and regular dot-separated chunk files.
/// It supports one scale level, C-order chunks, no filters/compressor, and little-endian `U16`.
pub fn write_ome_zarr(
    root: impl AsRef<Path>,
    dataset: &ScientificDatasetFile,
) -> Result<(), ScientificFormatError> {
    dataset.validate()?;
    let root = root.as_ref();
    if root.exists() {
        let mut entries = fs::read_dir(root)?;
        if entries.next().transpose()?.is_some() {
            return Err(ScientificFormatError::Unsupported {
                format: "OME-Zarr",
                detail: "overwriting a non-empty dataset directory",
            });
        }
    } else {
        fs::create_dir_all(root)?;
    }
    let level = root.join("0");
    fs::create_dir_all(&level)?;
    fs::write(root.join(".zgroup"), "{\"zarr_format\":2}\n")?;
    fs::write(
        root.join(".zattrs"),
        ome_zarr_attributes(dataset.descriptor.calibration()),
    )?;
    fs::write(
        level.join(".zarray"),
        zarr_array_metadata(dataset.descriptor.shape(), dataset.chunk_shape),
    )?;
    for request in dataset.descriptor.chunks(dataset.chunk_shape)? {
        let request = request?;
        let chunk_shape = dataset.chunk_shape.as_array();
        let mut chunk = vec![0_u8; elements(chunk_shape)? * 2];
        copy_dataset_to_chunk(
            &dataset.bytes,
            dataset.descriptor.shape(),
            request.bounds().origin(),
            request.bounds().extent(),
            chunk_shape,
            &mut chunk,
        )?;
        fs::write(
            level.join(chunk_file_name(request.coord().as_array())),
            chunk,
        )?;
    }
    Ok(())
}

#[cfg(feature = "ome-zarr")]
fn validate_zarr_descriptor(
    descriptor: &DatasetDesc,
    chunk_shape: ChunkShape,
) -> Result<(), ScientificFormatError> {
    if descriptor.scalar() != ScalarType::U16 {
        return Err(ScientificFormatError::UnsupportedScalar {
            actual: descriptor.scalar(),
        });
    }
    if chunk_shape
        .as_array()
        .into_iter()
        .zip(descriptor.shape())
        .any(|(chunk, dimension)| chunk > dimension)
    {
        return Err(ScientificFormatError::Unsupported {
            format: "OME-Zarr",
            detail: "chunk dimensions larger than the dataset extent",
        });
    }
    Ok(())
}

#[cfg(feature = "ome-zarr")]
fn validate_chunk_bytes(
    chunk_shape: ChunkShape,
    coord: fluxen_science::ChunkCoord,
    actual: usize,
) -> Result<(), ScientificFormatError> {
    let expected = elements(chunk_shape.as_array())?
        .checked_mul(2)
        .ok_or_else(|| {
            ScientificFormatError::InvalidMetadata("chunk byte length overflow".into())
        })?;
    if actual != expected {
        return Err(ScientificFormatError::ChunkPayload {
            coord,
            expected,
            actual,
        });
    }
    Ok(())
}

#[cfg(feature = "ome-zarr")]
fn write_zarr_metadata(
    root: &Path,
    descriptor: &DatasetDesc,
    chunk_shape: ChunkShape,
) -> Result<(), ScientificFormatError> {
    fs::write(root.join(".zgroup"), "{\"zarr_format\":2}\n")?;
    fs::write(
        root.join(".zattrs"),
        ome_zarr_attributes(descriptor.calibration()),
    )?;
    fs::write(
        root.join("0/.zarray"),
        zarr_array_metadata(descriptor.shape(), chunk_shape),
    )?;
    Ok(())
}

#[cfg(feature = "ome-zarr")]
fn read_zarr_metadata(root: &Path) -> Result<(DatasetDesc, ChunkShape), ScientificFormatError> {
    let group = fs::read_to_string(root.join(".zgroup"))?;
    if json_u64(&group, "zarr_format")? != 2 {
        return Err(ScientificFormatError::Unsupported {
            format: "OME-Zarr",
            detail: "Zarr format versions other than v2",
        });
    }
    let array = fs::read_to_string(root.join("0/.zarray"))?;
    if json_string(&array, "dtype")? != "<u2" {
        return Err(ScientificFormatError::Unsupported {
            format: "OME-Zarr",
            detail: "scalar dtypes other than little-endian U16",
        });
    }
    if json_string(&array, "order")? != "C"
        || !json_is_null(&array, "compressor")?
        || !json_is_null(&array, "filters")?
    {
        return Err(ScientificFormatError::Unsupported {
            format: "OME-Zarr",
            detail: "non-C-order, compressed, or filtered arrays",
        });
    }
    let shape = json_u64_array(&array, "shape", 5)?;
    let chunk_shape = ChunkShape::new(json_u64_array(&array, "chunks", 5)?)?;
    let calibration = parse_ome_zarr_attributes(&fs::read_to_string(root.join(".zattrs"))?)?;
    let descriptor = dataset_desc(shape, calibration)?;
    validate_zarr_descriptor(&descriptor, chunk_shape)?;
    Ok((descriptor, chunk_shape))
}

#[cfg(feature = "ome-zarr")]
/// Reads the supported OME-Zarr v0.4/Zarr v2 scalar subset into a MotionForge dataset.
pub fn read_ome_zarr(
    root: impl AsRef<Path>,
) -> Result<ScientificDatasetFile, ScientificFormatError> {
    let root = root.as_ref();
    let group = fs::read_to_string(root.join(".zgroup"))?;
    if json_u64(&group, "zarr_format")? != 2 {
        return Err(ScientificFormatError::Unsupported {
            format: "OME-Zarr",
            detail: "Zarr format versions other than v2",
        });
    }
    let array = fs::read_to_string(root.join("0/.zarray"))?;
    if json_string(&array, "dtype")? != "<u2" {
        return Err(ScientificFormatError::Unsupported {
            format: "OME-Zarr",
            detail: "scalar dtypes other than little-endian U16",
        });
    }
    if json_string(&array, "order")? != "C"
        || !json_is_null(&array, "compressor")?
        || !json_is_null(&array, "filters")?
    {
        return Err(ScientificFormatError::Unsupported {
            format: "OME-Zarr",
            detail: "non-C-order, compressed, or filtered arrays",
        });
    }
    let shape = json_u64_array(&array, "shape", 5)?;
    let chunk_shape = ChunkShape::new(json_u64_array(&array, "chunks", 5)?)?;
    let calibration = parse_ome_zarr_attributes(&fs::read_to_string(root.join(".zattrs"))?)?;
    let descriptor = dataset_desc(shape, calibration)?;
    let mut bytes = vec![0_u8; elements(shape)? * 2];
    for request in descriptor.chunks(chunk_shape)? {
        let request = request?;
        let chunk = fs::read(
            root.join("0")
                .join(chunk_file_name(request.coord().as_array())),
        )?;
        let expected_chunk_bytes = elements(chunk_shape.as_array())? * 2;
        if chunk.len() != expected_chunk_bytes {
            return Err(ScientificFormatError::PayloadLength {
                expected: expected_chunk_bytes,
                actual: chunk.len(),
            });
        }
        copy_chunk_to_dataset(
            &chunk,
            chunk_shape.as_array(),
            request.bounds().origin(),
            request.bounds().extent(),
            shape,
            &mut bytes,
        )?;
    }
    ScientificDatasetFile::new(descriptor, chunk_shape, bytes)
}

fn dataset_desc(
    shape: [u64; 5],
    calibration: PhysicalCalibration,
) -> Result<DatasetDesc, ScientificFormatError> {
    let axes = AxisSet::new(
        [
            AxisType::T,
            AxisType::C,
            AxisType::Z,
            AxisType::Y,
            AxisType::X,
        ]
        .into_iter()
        .zip(shape)
        .map(|(kind, length)| Axis::new(kind, length))
        .collect::<Result<Vec<_>, _>>()?,
    )?;
    Ok(DatasetDesc::new(ScalarType::U16, axes, calibration)?)
}

#[cfg(feature = "ome-zarr")]
fn elements(shape: [u64; 5]) -> Result<usize, ScientificFormatError> {
    shape
        .into_iter()
        .try_fold(1_u64, |total, dimension| total.checked_mul(dimension))
        .and_then(|total| total.try_into().ok())
        .ok_or_else(|| {
            ScientificFormatError::InvalidMetadata("array dimensions overflow usize".into())
        })
}

#[cfg(feature = "ome-zarr")]
fn flatten(index: [u64; 5], shape: [u64; 5]) -> Result<usize, ScientificFormatError> {
    index
        .into_iter()
        .zip(shape)
        .try_fold(0_u64, |offset, (coordinate, extent)| {
            if coordinate >= extent {
                return None;
            }
            offset.checked_mul(extent)?.checked_add(coordinate)
        })
        .and_then(|value| value.try_into().ok())
        .ok_or_else(|| {
            ScientificFormatError::InvalidMetadata("array index is outside bounds".into())
        })
}

#[cfg(feature = "ome-zarr")]
fn copy_dataset_to_chunk(
    dataset: &[u8],
    dataset_shape: [u64; 5],
    origin: [u64; 5],
    extent: [u64; 5],
    chunk_shape: [u64; 5],
    chunk: &mut [u8],
) -> Result<(), ScientificFormatError> {
    for t in 0..extent[0] {
        for c in 0..extent[1] {
            for z in 0..extent[2] {
                for y in 0..extent[3] {
                    for x in 0..extent[4] {
                        let local = [t, c, z, y, x];
                        let source = flatten(
                            [
                                origin[0] + t,
                                origin[1] + c,
                                origin[2] + z,
                                origin[3] + y,
                                origin[4] + x,
                            ],
                            dataset_shape,
                        )?;
                        let destination = flatten(local, chunk_shape)?;
                        chunk[destination * 2..destination * 2 + 2]
                            .copy_from_slice(&dataset[source * 2..source * 2 + 2]);
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "ome-zarr")]
fn copy_chunk_to_dataset(
    chunk: &[u8],
    chunk_shape: [u64; 5],
    origin: [u64; 5],
    extent: [u64; 5],
    dataset_shape: [u64; 5],
    dataset: &mut [u8],
) -> Result<(), ScientificFormatError> {
    for t in 0..extent[0] {
        for c in 0..extent[1] {
            for z in 0..extent[2] {
                for y in 0..extent[3] {
                    for x in 0..extent[4] {
                        let local = [t, c, z, y, x];
                        let source = flatten(local, chunk_shape)?;
                        let destination = flatten(
                            [
                                origin[0] + t,
                                origin[1] + c,
                                origin[2] + z,
                                origin[3] + y,
                                origin[4] + x,
                            ],
                            dataset_shape,
                        )?;
                        dataset[destination * 2..destination * 2 + 2]
                            .copy_from_slice(&chunk[source * 2..source * 2 + 2]);
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "ome-tiff")]
fn ome_tiff_metadata(
    [time, channels, depth, height, width]: [u64; 5],
    calibration: PhysicalCalibration,
    plane_count: u64,
) -> String {
    let unit = ome_unit(calibration.unit);
    let channel_xml = (0..channels)
        .map(|channel| format!("<Channel ID=\"Channel:0:{channel}\" SamplesPerPixel=\"1\"/>"))
        .collect::<String>();
    let [x, y, z] = calibration.origin;
    let plane_xml = (0..time)
        .flat_map(|t| (0..channels).flat_map(move |c| (0..depth).map(move |z| (t, c, z))))
        .map(|(t, c, plane)| {
            format!(
                "<Plane TheT=\"{t}\" TheC=\"{c}\" TheZ=\"{plane}\" \
                 PositionX=\"{x}\" PositionXUnit=\"{unit}\" \
                 PositionY=\"{y}\" PositionYUnit=\"{unit}\" \
                 PositionZ=\"{z}\" PositionZUnit=\"{unit}\"/>"
            )
        })
        .collect::<String>();
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?><OME xmlns=\"http://www.openmicroscopy.org/Schemas/OME/2016-06\"><Image ID=\"Image:0\"><Pixels ID=\"Pixels:0\" DimensionOrder=\"XYZCT\" Type=\"uint16\" SizeX=\"{width}\" SizeY=\"{height}\" SizeZ=\"{depth}\" SizeC=\"{channels}\" SizeT=\"{time}\" PhysicalSizeX=\"{}\" PhysicalSizeXUnit=\"{unit}\" PhysicalSizeY=\"{}\" PhysicalSizeYUnit=\"{unit}\" PhysicalSizeZ=\"{}\" PhysicalSizeZUnit=\"{unit}\">{channel_xml}<TiffData IFD=\"0\" PlaneCount=\"{plane_count}\"/>{plane_xml}</Pixels></Image></OME>",
        calibration.spacing[0], calibration.spacing[1], calibration.spacing[2],
    )
}

#[cfg(feature = "ome-tiff")]
fn parse_ome_tiff_metadata(
    metadata: &str,
) -> Result<([u64; 5], PhysicalCalibration), ScientificFormatError> {
    if !metadata.contains("<OME") || !metadata.contains("Schemas/OME/") {
        return Err(ScientificFormatError::InvalidMetadata(
            "ImageDescription does not contain an OME XML document".into(),
        ));
    }
    let pixels = xml_element(metadata, "Pixels")?;
    if xml_attribute(pixels, "DimensionOrder")? != "XYZCT"
        || xml_attribute(pixels, "Type")? != "uint16"
    {
        return Err(ScientificFormatError::Unsupported {
            format: "OME-TIFF",
            detail: "dimension orders or scalar types other than XYZCT uint16",
        });
    }
    let shape = [
        xml_u64(pixels, "SizeT")?,
        xml_u64(pixels, "SizeC")?,
        xml_u64(pixels, "SizeZ")?,
        xml_u64(pixels, "SizeY")?,
        xml_u64(pixels, "SizeX")?,
    ];
    let unit = parse_ome_unit(&xml_attribute(pixels, "PhysicalSizeXUnit")?)?;
    let check_unit = |element: &str, attribute: &str| {
        if element.contains(attribute)
            && parse_ome_unit(&xml_attribute(element, attribute)?)? != unit
        {
            return Err(ScientificFormatError::Unsupported {
                format: "OME-TIFF",
                detail: "mixed physical spacing or position units",
            });
        }
        Ok(())
    };
    for attribute in ["PhysicalSizeYUnit", "PhysicalSizeZUnit"] {
        check_unit(pixels, attribute)?;
    }
    for (start, _) in metadata.match_indices("<Plane") {
        let plane = xml_element(&metadata[start..], "Plane")?;
        for attribute in ["PositionXUnit", "PositionYUnit", "PositionZUnit"] {
            check_unit(plane, attribute)?;
        }
    }
    let spacing = [
        xml_f64(pixels, "PhysicalSizeX")?,
        xml_f64(pixels, "PhysicalSizeY")?,
        xml_f64(pixels, "PhysicalSizeZ")?,
    ];
    let plane = xml_element(metadata, "Plane")?;
    let origin = [
        xml_f64(plane, "PositionX")?,
        xml_f64(plane, "PositionY")?,
        xml_f64(plane, "PositionZ")?,
    ];
    Ok((shape, PhysicalCalibration::new(spacing, origin, unit)?))
}

#[cfg(feature = "ome-zarr")]
fn ome_zarr_attributes(calibration: PhysicalCalibration) -> String {
    let unit = zarr_unit(calibration.unit);
    format!(
        "{{\"multiscales\":[{{\"version\":\"0.4\",\"name\":\"MotionForge\",\"axes\":[{{\"name\":\"t\",\"type\":\"time\"}},{{\"name\":\"c\",\"type\":\"channel\"}},{{\"name\":\"z\",\"type\":\"space\",\"unit\":\"{unit}\"}},{{\"name\":\"y\",\"type\":\"space\",\"unit\":\"{unit}\"}},{{\"name\":\"x\",\"type\":\"space\",\"unit\":\"{unit}\"}}],\"datasets\":[{{\"path\":\"0\",\"coordinateTransformations\":[{{\"type\":\"scale\",\"scale\":[1.0,1.0,{},{},{}]}},{{\"type\":\"translation\",\"translation\":[0.0,0.0,{},{},{}]}}]}}]}}],\"motionforge\":{{\"format_version\":1,\"calibration\":{{\"spacing\":[{},{},{}],\"origin\":[{},{},{}],\"unit\":\"{unit}\"}}}}}}\n",
        calibration.spacing[2],
        calibration.spacing[1],
        calibration.spacing[0],
        calibration.origin[2],
        calibration.origin[1],
        calibration.origin[0],
        calibration.spacing[0],
        calibration.spacing[1],
        calibration.spacing[2],
        calibration.origin[0],
        calibration.origin[1],
        calibration.origin[2],
    )
}

#[cfg(feature = "ome-zarr")]
fn zarr_array_metadata(shape: [u64; 5], chunk_shape: ChunkShape) -> String {
    let shape = format_u64_array(shape);
    let chunks = format_u64_array(chunk_shape.as_array());
    format!(
        "{{\"zarr_format\":2,\"shape\":{shape},\"chunks\":{chunks},\"dtype\":\"<u2\",\"compressor\":null,\"fill_value\":0,\"order\":\"C\",\"filters\":null,\"dimension_separator\":\".\"}}\n"
    )
}

#[cfg(feature = "ome-zarr")]
fn parse_ome_zarr_attributes(
    attributes: &str,
) -> Result<PhysicalCalibration, ScientificFormatError> {
    if !attributes.contains("\"multiscales\"") || !attributes.contains("\"motionforge\"") {
        return Err(ScientificFormatError::InvalidMetadata(
            "OME-Zarr attributes lack multiscales or MotionForge calibration metadata".into(),
        ));
    }
    let calibration = json_object(attributes, "calibration")?;
    let spacing = json_f64_array(calibration, "spacing", 3)?;
    let origin = json_f64_array(calibration, "origin", 3)?;
    let unit = parse_zarr_unit(&json_string(calibration, "unit")?)?;
    PhysicalCalibration::new(spacing, origin, unit).map_err(Into::into)
}

#[cfg(feature = "ome-zarr")]
fn chunk_file_name(coord: [u64; 5]) -> String {
    coord.map(|value| value.to_string()).join(".")
}

#[cfg(feature = "ome-tiff")]
fn ome_unit(unit: Unit) -> &'static str {
    match unit {
        Unit::Unitless => "reference frame",
        Unit::Nanometer => "nm",
        // TIFF's ImageDescription is an ASCII tag. XML resolves this entity to the OME `µm`
        // enumeration value without placing non-ASCII bytes in the TIFF tag.
        Unit::Micrometer => "&#xB5;m",
        Unit::Millimeter => "mm",
        Unit::Centimeter => "cm",
        Unit::Meter => "m",
    }
}

#[cfg(feature = "ome-zarr")]
fn zarr_unit(unit: Unit) -> &'static str {
    match unit {
        Unit::Unitless => "unitless",
        Unit::Nanometer => "nanometer",
        Unit::Micrometer => "micrometer",
        Unit::Millimeter => "millimeter",
        Unit::Centimeter => "centimeter",
        Unit::Meter => "meter",
    }
}

#[cfg(feature = "ome-tiff")]
fn parse_ome_unit(value: &str) -> Result<Unit, ScientificFormatError> {
    match value {
        "reference frame" => Ok(Unit::Unitless),
        "nm" => Ok(Unit::Nanometer),
        "&#xB5;m" | "µm" => Ok(Unit::Micrometer),
        "mm" => Ok(Unit::Millimeter),
        "cm" => Ok(Unit::Centimeter),
        "m" => Ok(Unit::Meter),
        _ => Err(ScientificFormatError::Unsupported {
            format: "OME-TIFF",
            detail: "physical units outside MotionForge's supported subset",
        }),
    }
}

#[cfg(feature = "ome-zarr")]
fn parse_zarr_unit(value: &str) -> Result<Unit, ScientificFormatError> {
    match value {
        "unitless" => Ok(Unit::Unitless),
        "nanometer" => Ok(Unit::Nanometer),
        "micrometer" => Ok(Unit::Micrometer),
        "millimeter" => Ok(Unit::Millimeter),
        "centimeter" => Ok(Unit::Centimeter),
        "meter" => Ok(Unit::Meter),
        _ => Err(ScientificFormatError::Unsupported {
            format: "OME-Zarr",
            detail: "physical units outside MotionForge's supported subset",
        }),
    }
}

#[cfg(feature = "ome-tiff")]
fn tiff_error(error: impl std::fmt::Display) -> ScientificFormatError {
    ScientificFormatError::Tiff(error.to_string())
}

#[cfg(feature = "ome-tiff")]
fn xml_element<'a>(xml: &'a str, name: &str) -> Result<&'a str, ScientificFormatError> {
    let start = xml
        .find(&format!("<{name}"))
        .ok_or_else(|| ScientificFormatError::InvalidMetadata(format!("OME XML lacks {name}")))?;
    let end = xml[start..]
        .find('>')
        .map(|offset| start + offset + 1)
        .ok_or_else(|| {
            ScientificFormatError::InvalidMetadata(format!("OME XML has an unterminated {name}"))
        })?;
    Ok(&xml[start..end])
}

#[cfg(feature = "ome-tiff")]
fn xml_attribute(element: &str, name: &str) -> Result<String, ScientificFormatError> {
    let marker = format!("{name}=\"");
    let start = element
        .find(&marker)
        .map(|offset| offset + marker.len())
        .ok_or_else(|| ScientificFormatError::InvalidMetadata(format!("OME XML lacks {name}")))?;
    let end = element[start..]
        .find('"')
        .map(|offset| start + offset)
        .ok_or_else(|| {
            ScientificFormatError::InvalidMetadata(format!("OME XML has an unterminated {name}"))
        })?;
    Ok(element[start..end].to_owned())
}

#[cfg(feature = "ome-tiff")]
fn xml_u64(element: &str, name: &str) -> Result<u64, ScientificFormatError> {
    xml_attribute(element, name)?.parse().map_err(|_| {
        ScientificFormatError::InvalidMetadata(format!("OME XML {name} is not an unsigned integer"))
    })
}

#[cfg(feature = "ome-tiff")]
fn xml_f64(element: &str, name: &str) -> Result<f64, ScientificFormatError> {
    let value: f64 = xml_attribute(element, name)?.parse().map_err(|_| {
        ScientificFormatError::InvalidMetadata(format!("OME XML {name} is not a number"))
    })?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ScientificFormatError::InvalidMetadata(format!(
            "OME XML {name} is not finite"
        )))
    }
}

#[cfg(feature = "ome-zarr")]
fn json_value_start<'a>(json: &'a str, key: &str) -> Result<&'a str, ScientificFormatError> {
    let marker = format!("\"{key}\"");
    let key_start = json.find(&marker).ok_or_else(|| {
        ScientificFormatError::InvalidMetadata(format!("Zarr metadata lacks {key}"))
    })?;
    let colon = json[key_start + marker.len()..]
        .find(':')
        .map(|offset| key_start + marker.len() + offset + 1)
        .ok_or_else(|| {
            ScientificFormatError::InvalidMetadata(format!("Zarr metadata lacks a value for {key}"))
        })?;
    Ok(json[colon..].trim_start())
}

#[cfg(feature = "ome-zarr")]
fn json_u64(json: &str, key: &str) -> Result<u64, ScientificFormatError> {
    let value = json_value_start(json, key)?;
    let digits = value
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>();
    digits.parse().map_err(|_| {
        ScientificFormatError::InvalidMetadata(format!("Zarr {key} is not an unsigned integer"))
    })
}

#[cfg(feature = "ome-zarr")]
fn json_string(json: &str, key: &str) -> Result<String, ScientificFormatError> {
    let value = json_value_start(json, key)?;
    let Some(value) = value.strip_prefix('"') else {
        return Err(ScientificFormatError::InvalidMetadata(format!(
            "Zarr {key} is not a string"
        )));
    };
    let end = value.find('"').ok_or_else(|| {
        ScientificFormatError::InvalidMetadata(format!("Zarr {key} string is unterminated"))
    })?;
    Ok(value[..end].to_owned())
}

#[cfg(feature = "ome-zarr")]
fn json_is_null(json: &str, key: &str) -> Result<bool, ScientificFormatError> {
    Ok(json_value_start(json, key)?.starts_with("null"))
}

#[cfg(feature = "ome-zarr")]
fn json_u64_array<const N: usize>(
    json: &str,
    key: &str,
    length: usize,
) -> Result<[u64; N], ScientificFormatError> {
    if length != N {
        return Err(ScientificFormatError::InvalidMetadata(
            "internal Zarr metadata array length mismatch".into(),
        ));
    }
    let values = json_array(json, key)?
        .split(',')
        .map(str::trim)
        .map(|value| {
            value.parse::<u64>().map_err(|_| {
                ScientificFormatError::InvalidMetadata(format!(
                    "Zarr {key} contains a non-integer dimension"
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    values.try_into().map_err(|_| {
        ScientificFormatError::InvalidMetadata(format!("Zarr {key} has an unexpected axis count"))
    })
}

#[cfg(feature = "ome-zarr")]
fn json_f64_array<const N: usize>(
    json: &str,
    key: &str,
    length: usize,
) -> Result<[f64; N], ScientificFormatError> {
    if length != N {
        return Err(ScientificFormatError::InvalidMetadata(
            "internal Zarr metadata array length mismatch".into(),
        ));
    }
    let values = json_array(json, key)?
        .split(',')
        .map(str::trim)
        .map(|value| {
            value.parse::<f64>().map_err(|_| {
                ScientificFormatError::InvalidMetadata(format!(
                    "Zarr {key} contains a non-numeric value"
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(ScientificFormatError::InvalidMetadata(format!(
            "Zarr {key} contains a non-finite value"
        )));
    }
    values.try_into().map_err(|_| {
        ScientificFormatError::InvalidMetadata(format!("Zarr {key} has an unexpected axis count"))
    })
}

#[cfg(feature = "ome-zarr")]
fn json_array<'a>(json: &'a str, key: &str) -> Result<&'a str, ScientificFormatError> {
    let value = json_value_start(json, key)?;
    let Some(value) = value.strip_prefix('[') else {
        return Err(ScientificFormatError::InvalidMetadata(format!(
            "Zarr {key} is not an array"
        )));
    };
    let end = value.find(']').ok_or_else(|| {
        ScientificFormatError::InvalidMetadata(format!("Zarr {key} array is unterminated"))
    })?;
    Ok(&value[..end])
}

#[cfg(feature = "ome-zarr")]
fn json_object<'a>(json: &'a str, key: &str) -> Result<&'a str, ScientificFormatError> {
    let value = json_value_start(json, key)?;
    let Some(value) = value.strip_prefix('{') else {
        return Err(ScientificFormatError::InvalidMetadata(format!(
            "Zarr {key} is not an object"
        )));
    };
    let mut depth = 1_u32;
    for (index, character) in value.char_indices() {
        match character {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(&value[..index]);
                }
            }
            _ => {}
        }
    }
    Err(ScientificFormatError::InvalidMetadata(format!(
        "Zarr {key} object is unterminated"
    )))
}

#[cfg(feature = "ome-zarr")]
fn format_u64_array(values: [u64; 5]) -> String {
    format!(
        "[{},{} ,{}, {},{}]",
        values[0], values[1], values[2], values[3], values[4]
    )
    .replace(" ", "")
}
