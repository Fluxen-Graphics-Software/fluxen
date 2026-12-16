//! Typed CPU scientific workflows exposed by the optional CLI build.

use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

use clap::Subcommand;
use motionforge::{
    io::{Error, Result},
    scientific::{
        BinaryMask, Connectivity, PhysicalCalibration, RegionTable, Unit, connected_components,
    },
};

const MAX_REGION_PIXELS: u64 = 1_048_576;

#[derive(Debug, Subcommand)]
pub(crate) enum ScientificCommand {
    /// Measure connected foreground regions in a row-major binary text mask.
    Regions {
        /// Path to a whitespace-delimited text file of 0 and 1 samples.
        #[arg(short, long)]
        input: PathBuf,
        /// Mask width in pixels. The image may contain at most 1,048,576 pixels.
        #[arg(long)]
        width: u32,
        /// Mask height in pixels.
        #[arg(long)]
        height: u32,
        /// Pixel connectivity.
        #[arg(long, default_value = "4", value_parser = ["4", "8"])]
        connectivity: String,
        /// Horizontal pixel spacing in micrometers.
        #[arg(long, requires = "spacing_y_um")]
        spacing_x_um: Option<f64>,
        /// Vertical pixel spacing in micrometers.
        #[arg(long, requires = "spacing_x_um")]
        spacing_y_um: Option<f64>,
        /// Destination CSV path, which must be new.
        #[arg(short, long)]
        output: PathBuf,
    },
}

pub(crate) fn run(command: ScientificCommand) -> Result<()> {
    match command {
        ScientificCommand::Regions {
            input,
            width,
            height,
            connectivity,
            spacing_x_um,
            spacing_y_um,
            output,
        } => {
            let calibration = spacing_x_um
                .zip(spacing_y_um)
                .map(|(x, y)| {
                    let area = x * y;
                    if !area.is_finite() || area <= 0.0 {
                        return Err(Error::InvalidArgument(
                            "pixel spacing must specify a finite, positive area".into(),
                        ));
                    }
                    PhysicalCalibration::new([x, y, 1.0], [0.0; 3], Unit::Micrometer)
                        .map_err(science_argument)
                })
                .transpose()?;
            let mask = read_mask(&input, width, height)?;
            let connectivity = if connectivity == "8" {
                Connectivity::Eight
            } else {
                Connectivity::Four
            };
            let labels = connected_components(&mask, connectivity).map_err(science_argument)?;
            let table = RegionTable::from_labels(&labels, calibration);
            if table.records().iter().any(|record| {
                record
                    .physical_area
                    .is_some_and(|area| !area.is_finite() || area <= 0.0)
            }) {
                return Err(Error::InvalidArgument(
                    "calibration gives a nonfinite or zero region area".into(),
                ));
            }
            crate::run_report::write_atomic_bytes(&output, table.to_csv().as_bytes())?;
            Ok(())
        }
    }
}

fn read_mask(path: &Path, width: u32, height: u32) -> Result<BinaryMask> {
    let count = u64::from(width) * u64::from(height);
    if count == 0 || count > MAX_REGION_PIXELS {
        return Err(Error::InvalidArgument(format!(
            "mask dimensions must be positive with at most {MAX_REGION_PIXELS} pixels"
        )));
    }
    let count = count as usize;
    let mut samples = Vec::with_capacity(count);
    let mut input = BufReader::new(File::open(path)?);
    let mut inside_token = false;
    loop {
        let bytes = input.fill_buf()?;
        if bytes.is_empty() {
            break;
        }
        for &byte in bytes {
            if byte.is_ascii_whitespace() {
                inside_token = false;
            } else if !inside_token && matches!(byte, b'0' | b'1') {
                if samples.len() == count {
                    return Err(Error::InvalidArgument(format!(
                        "mask contains more than {count} samples"
                    )));
                }
                samples.push(byte - b'0');
                inside_token = true;
            } else {
                return Err(Error::InvalidArgument(
                    "mask samples must be whitespace-delimited 0 or 1 values".into(),
                ));
            }
        }
        let consumed = bytes.len();
        input.consume(consumed);
    }
    if samples.len() != count {
        return Err(Error::InvalidArgument(format!(
            "mask requires {count} samples, received {}",
            samples.len()
        )));
    }
    BinaryMask::new(width, height, samples).map_err(science_argument)
}

fn science_argument(error: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("scientific input: {error}"))
}
