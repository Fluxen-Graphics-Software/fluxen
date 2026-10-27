//! Public-facade example for bounded, chunk-native OME-Zarr processing.

use std::{fs, path::PathBuf};

use motionforge::{
    dataset::{
        Axis, AxisSet, AxisType, ChunkShape, DatasetDesc, PhysicalCalibration, ScalarType, Unit,
    },
    io::{
        OmeZarrDataset, ScientificDatasetFile, ScientificFormatError, ZarrExecutionConfig,
        write_ome_zarr,
    },
};

#[derive(Debug)]
enum ExampleError {
    Io(std::io::Error),
    Dataset(motionforge::dataset::DatasetError),
    Descriptor(motionforge::dataset::ScientificDescriptorError),
    Format(ScientificFormatError),
}

impl From<std::io::Error> for ExampleError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<motionforge::dataset::DatasetError> for ExampleError {
    fn from(error: motionforge::dataset::DatasetError) -> Self {
        Self::Dataset(error)
    }
}

impl From<motionforge::dataset::ScientificDescriptorError> for ExampleError {
    fn from(error: motionforge::dataset::ScientificDescriptorError) -> Self {
        Self::Descriptor(error)
    }
}

impl From<ScientificFormatError> for ExampleError {
    fn from(error: ScientificFormatError) -> Self {
        Self::Format(error)
    }
}

impl std::fmt::Display for ExampleError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "I/O error: {error}"),
            Self::Dataset(error) => write!(formatter, "dataset error: {error}"),
            Self::Descriptor(error) => write!(formatter, "descriptor error: {error}"),
            Self::Format(error) => write!(formatter, "OME-Zarr error: {error}"),
        }
    }
}

impl std::error::Error for ExampleError {}

fn main() -> Result<(), ExampleError> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scientific_chunked");
    let values = (0_u16..70).collect::<Vec<_>>();
    let descriptor = DatasetDesc::new(
        ScalarType::U16,
        AxisSet::new(vec![
            Axis::new(AxisType::T, 1)?,
            Axis::new(AxisType::C, 1)?,
            Axis::new(AxisType::Z, 2)?,
            Axis::new(AxisType::Y, 5)?,
            Axis::new(AxisType::X, 7)?,
        ])?,
        PhysicalCalibration::new([0.25, 0.5, 1.0], [3.0, 4.0, 5.0], Unit::Micrometer)?,
    )?;
    let chunk_shape = ChunkShape::new([1, 1, 1, 3, 4])?;
    let fixture = ScientificDatasetFile::new(
        descriptor.clone(),
        chunk_shape,
        values.iter().copied().flat_map(u16::to_le_bytes).collect(),
    )?;
    let output = root.join("output");
    let input_path = output.join("input.ome.zarr");
    let processed_path = output.join("processed.ome.zarr");
    fs::create_dir_all(&output)?;
    if input_path.exists() {
        fs::remove_dir_all(&input_path)?;
    }
    if processed_path.exists() {
        fs::remove_dir_all(&processed_path)?;
    }
    write_ome_zarr(&input_path, &fixture)?;

    let input = OmeZarrDataset::open(&input_path)?;
    let mut processed = OmeZarrDataset::create(&processed_path, descriptor.clone(), chunk_shape)?;
    let report = input.process_chunks(
        &mut processed,
        ZarrExecutionConfig::new(1),
        |_, bytes, output| {
            output.extend(bytes.as_chunks::<2>().0.iter().flat_map(|sample| {
                let value = u16::from_le_bytes([sample[0], sample[1]]);
                if value > 35 { 1_u16 } else { 0_u16 }.to_le_bytes()
            }));
            Ok(())
        },
    )?;
    fs::write(
        output.join("metrics.txt"),
        format!(
            "operation=threshold_u16\naxis_order=T,C,Z,Y,X\nshape={:?}\nchunk_shape={:?}\nchunks_processed={}\nbytes_read={}\nbytes_written={}\npeak_resident_chunks={}\nspacing={:?}\norigin={:?}\nunit={:?}\n",
            descriptor.shape(),
            chunk_shape.as_array(),
            report.chunks_processed,
            report.bytes_read,
            report.bytes_written,
            report.peak_resident_chunks,
            descriptor.calibration().spacing,
            descriptor.calibration().origin,
            descriptor.calibration().unit,
        ),
    )?;
    println!(
        "scientific chunked: processed {} chunks with peak residency {}",
        report.chunks_processed, report.peak_resident_chunks
    );
    Ok(())
}
