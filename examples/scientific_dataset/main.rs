//! Public-facade example for bounded scientific dataset scheduling and label stitching.

use std::{fs, path::PathBuf};

use motionforge::dataset::{
    Axis, AxisSet, AxisType, ChunkShape, DatasetDesc, InMemoryDataset, LabelTile,
    PhysicalCalibration, ScalarType, SchedulerConfig, SpatialBounds, Unit,
    canonicalize_label_tiles_with_metrics,
};

#[derive(Debug)]
enum ExampleError {
    Io(std::io::Error),
    Dataset(motionforge::dataset::DatasetError),
    Descriptor(motionforge::dataset::ScientificDescriptorError),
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

impl std::fmt::Display for ExampleError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "I/O error: {error}"),
            Self::Dataset(error) => write!(formatter, "dataset error: {error}"),
            Self::Descriptor(error) => write!(formatter, "descriptor error: {error}"),
        }
    }
}

impl std::error::Error for ExampleError {}

fn main() -> Result<(), ExampleError> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scientific_dataset");
    fs::create_dir_all(root.join("input"))?;
    fs::create_dir_all(root.join("output"))?;

    let axes = AxisSet::new(vec![
        Axis::new(AxisType::T, 2)?,
        Axis::new(AxisType::C, 1)?,
        Axis::new(AxisType::Z, 2)?,
        Axis::new(AxisType::Y, 5)?,
        Axis::new(AxisType::X, 7)?,
    ])?;
    let calibration =
        PhysicalCalibration::new([0.25, 0.5, 1.0], [3.0, 4.0, 5.0], Unit::Micrometer)?;
    let dataset = DatasetDesc::new(ScalarType::U16, axes, calibration)?;
    let shape = ChunkShape::new([1, 1, 1, 3, 4])?;
    let mut storage = InMemoryDataset::new(dataset.clone(), shape)?;

    let first = dataset
        .chunks(shape)?
        .next()
        .expect("dataset has a first chunk")?;
    let sample_bytes: Vec<u8> = (0..first.bounds().element_count()? as u16)
        .flat_map(u16::to_le_bytes)
        .collect();
    storage.write(first.coord(), sample_bytes.clone())?;
    let round_trip = storage.read_chunk(first.coord())?;

    let mut scheduler = dataset.scheduler(shape, SchedulerConfig::new(2, 1))?;
    while scheduler.next().transpose()?.is_some() {}
    let scheduler_metrics = scheduler.metrics();

    let left = LabelTile::new(SpatialBounds::new(0, 0, 3, 2)?, vec![0, 7, 7, 0, 7, 7])?;
    let right = LabelTile::new(SpatialBounds::new(2, 0, 3, 2)?, vec![9, 9, 0, 9, 9, 0])?;
    let (stitched, stitch_metrics) = canonicalize_label_tiles_with_metrics(&[left, right])?;

    fs::write(
        root.join("input/metadata.txt"),
        format!(
            "scalar={:?}\nshape={:?}\nspacing={:?}\norigin={:?}\nunit={:?}\nchunk_shape={:?}\n",
            dataset.scalar(),
            dataset.shape(),
            dataset.calibration().spacing,
            dataset.calibration().origin,
            dataset.calibration().unit,
            shape.as_array(),
        ),
    )?;
    fs::write(
        root.join("output/labels.txt"),
        stitched
            .iter()
            .flat_map(|tile| tile.labels())
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join("\n"),
    )?;
    fs::write(
        root.join("output/metrics.txt"),
        format!(
            "axis_order=T,C,Z,Y,X\nscalar={:?}\nshape={:?}\nchunk_shape={:?}\nchunk_count={}\nround_trip_bytes={}\nrequested={}\nprefetched={}\npeak_resident={}\nevicted={}\nstitched_components={}\nmerged_label_pairs={}\noverlap_pixels={}\n",
            dataset.scalar(),
            dataset.shape(),
            shape.as_array(),
            dataset.chunks(shape)?.count(),
            round_trip.bytes().len(),
            scheduler_metrics.requested,
            scheduler_metrics.prefetched,
            scheduler_metrics.peak_resident,
            scheduler_metrics.evicted,
            stitch_metrics.output_components,
            stitch_metrics.merged_label_pairs,
            stitch_metrics.overlap_pixels,
        ),
    )?;
    println!(
        "scientific dataset: {} chunks, {} stitched components",
        dataset.chunks(shape)?.count(),
        stitch_metrics.output_components
    );
    Ok(())
}
