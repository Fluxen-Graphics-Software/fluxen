//! CPU reference scientific segmentation pipeline using only the public MotionForge facade.

use std::{fs, path::PathBuf};

use motionforge::scientific::{
    BinaryMask, Connectivity, PhysicalCalibration, RegionTable, Unit, connected_components,
    distance_transform,
};

#[derive(Debug)]
enum ExampleError {
    Io(std::io::Error),
    Science(motionforge::scientific::ScienceError),
    Descriptor(motionforge::scientific::ScientificDescriptorError),
}

impl From<std::io::Error> for ExampleError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<motionforge::scientific::ScienceError> for ExampleError {
    fn from(error: motionforge::scientific::ScienceError) -> Self {
        Self::Science(error)
    }
}

impl From<motionforge::scientific::ScientificDescriptorError> for ExampleError {
    fn from(error: motionforge::scientific::ScientificDescriptorError) -> Self {
        Self::Descriptor(error)
    }
}

impl std::fmt::Display for ExampleError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "I/O error: {error}"),
            Self::Science(error) => write!(formatter, "scientific error: {error}"),
            Self::Descriptor(error) => write!(formatter, "descriptor error: {error}"),
        }
    }
}

impl std::error::Error for ExampleError {}

fn main() -> Result<(), ExampleError> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scientific_segmentation");
    let output = root.join("output");
    fs::create_dir_all(&output)?;
    let width = 17;
    let height = 13;
    let mut values = vec![0u8; width * height];
    for y in 2..6 {
        for x in 2..7 {
            values[y * width + x] = 1;
        }
    }
    for y in 7..11 {
        for x in 10..15 {
            values[y * width + x] = 1;
        }
    }
    let mask = BinaryMask::new(width as u32, height as u32, values.clone())?;
    let labels = connected_components(&mask, Connectivity::Four)?;
    let distances = distance_transform(&mask, [0.5, 0.75])?;
    let calibration = PhysicalCalibration::new([0.5, 0.75, 1.0], [0.0; 3], Unit::Micrometer)?;
    let table = RegionTable::from_labels(&labels, Some(calibration));
    let boundaries = labels.boundaries();

    fs::write(
        root.join("input/mask.txt"),
        values
            .iter()
            .map(u8::to_string)
            .collect::<Vec<_>>()
            .join("\n"),
    )?;
    fs::write(
        output.join("labels.txt"),
        labels
            .labels()
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join("\n"),
    )?;
    fs::write(
        output.join("distance.txt"),
        distances
            .values()
            .iter()
            .map(|value| format!("{value:.6}"))
            .collect::<Vec<_>>()
            .join("\n"),
    )?;
    fs::write(
        output.join("boundaries.txt"),
        boundaries
            .values()
            .iter()
            .map(u8::to_string)
            .collect::<Vec<_>>()
            .join("\n"),
    )?;
    fs::write(output.join("regions.csv"), table.to_csv())?;
    fs::write(
        output.join("metrics.txt"),
        format!(
            "width={width}\nheight={height}\ncomponents={}\nphysical_unit=Micrometer\n",
            table.records().len()
        ),
    )?;
    println!("scientific segmentation: {} regions", table.records().len());
    Ok(())
}
