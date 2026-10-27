//! Public-facade OME-TIFF and OME-Zarr U16 scalar dataset round-trip example.

use std::{fs, path::PathBuf};

use motionforge::{
    dataset::{
        Axis, AxisSet, AxisType, ChunkShape, DatasetDesc, PhysicalCalibration, ScalarType, Unit,
    },
    io::{
        ScientificDatasetFile, ScientificFormatError, read_ome_tiff, read_ome_zarr, write_ome_tiff,
        write_ome_zarr,
    },
};

#[derive(Debug)]
enum ExampleError {
    Io(std::io::Error),
    Dataset(motionforge::dataset::DatasetError),
    Descriptor(motionforge::dataset::ScientificDescriptorError),
    Format(ScientificFormatError),
    InvalidInput { value: String },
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
            Self::Format(error) => write!(formatter, "scientific format error: {error}"),
            Self::InvalidInput { value } => {
                write!(formatter, "input contains an invalid U16 value {value:?}")
            }
        }
    }
}

impl std::error::Error for ExampleError {}

fn main() -> Result<(), ExampleError> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scientific_formats");
    let input = root.join("input/u16-values.txt");
    let output = root.join("output");
    fs::create_dir_all(&output)?;

    let values = fs::read_to_string(&input)?
        .lines()
        .map(|value| {
            value
                .parse::<u16>()
                .map_err(|_| ExampleError::InvalidInput {
                    value: value.into(),
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let descriptor = DatasetDesc::new(
        ScalarType::U16,
        AxisSet::new(vec![
            Axis::new(AxisType::T, 1)?,
            Axis::new(AxisType::C, 1)?,
            Axis::new(AxisType::Z, 2)?,
            Axis::new(AxisType::Y, 3)?,
            Axis::new(AxisType::X, 4)?,
        ])?,
        PhysicalCalibration::new([0.25, 0.5, 1.5], [10.0, 20.0, 30.0], Unit::Micrometer)?,
    )?;
    let dataset = ScientificDatasetFile::new(
        descriptor,
        ChunkShape::new([1, 1, 1, 2, 3])?,
        values.iter().copied().flat_map(u16::to_le_bytes).collect(),
    )?;
    let tiff = output.join("fixture.ome.tiff");
    let zarr = output.join("fixture.ome.zarr");
    if zarr.exists() {
        fs::remove_dir_all(&zarr)?;
    }
    write_ome_tiff(&tiff, &dataset)?;
    write_ome_zarr(&zarr, &dataset)?;
    let tiff_round_trip = read_ome_tiff(&tiff)?;
    let zarr_round_trip = read_ome_zarr(&zarr)?;
    if tiff_round_trip.descriptor != dataset.descriptor
        || tiff_round_trip.bytes != dataset.bytes
        || zarr_round_trip != dataset
    {
        return Err(ExampleError::InvalidInput {
            value: "adapter round-trip changed dataset data or metadata".into(),
        });
    }
    fs::write(
        output.join("metrics.txt"),
        "scalar=U16\nshape=[1, 1, 2, 3, 4]\nome_tiff=valid_multi_ifd\nome_zarr=valid_v2_uncompressed\n",
    )?;
    println!("scientific formats: wrote OME-TIFF and OME-Zarr U16 scalar datasets");
    Ok(())
}
