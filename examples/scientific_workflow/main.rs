//! Reproducible host-reference scientific workflow through the public MotionForge facade.

use std::{
    fs,
    num::{ParseFloatError, ParseIntError},
    path::PathBuf,
};

use motionforge::scientific::{
    BinaryMask, Connectivity, PhysicalCalibration, ProbabilityMap, RegionTable, Unit,
    connected_components,
    metrics::{MetricConfig, MetricError, evaluate},
    registration::{
        RegistrationConfig, RegistrationError, RegistrationSpace, ScalarImage2d,
        register_translation,
    },
    tracking::{AssociationPolicy, TrackingConfig, TrackingError, track_frames},
    volume::{
        VolumeConnectivity, VolumeError, VolumeMask, VolumeRegionTable, connected_components_3d,
    },
};

#[derive(Debug)]
enum ExampleError {
    Io(std::io::Error),
    Integer(ParseIntError),
    Float(ParseFloatError),
    Science(motionforge::scientific::ScienceError),
    Descriptor(motionforge::scientific::ScientificDescriptorError),
    Metric(MetricError),
    Registration(RegistrationError),
    Tracking(TrackingError),
    Volume(VolumeError),
}

impl From<std::io::Error> for ExampleError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}
impl From<ParseIntError> for ExampleError {
    fn from(error: ParseIntError) -> Self {
        Self::Integer(error)
    }
}
impl From<ParseFloatError> for ExampleError {
    fn from(error: ParseFloatError) -> Self {
        Self::Float(error)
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
impl From<MetricError> for ExampleError {
    fn from(error: MetricError) -> Self {
        Self::Metric(error)
    }
}
impl From<RegistrationError> for ExampleError {
    fn from(error: RegistrationError) -> Self {
        Self::Registration(error)
    }
}
impl From<TrackingError> for ExampleError {
    fn from(error: TrackingError) -> Self {
        Self::Tracking(error)
    }
}
impl From<VolumeError> for ExampleError {
    fn from(error: VolumeError) -> Self {
        Self::Volume(error)
    }
}

impl std::fmt::Display for ExampleError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "I/O error: {error}"),
            Self::Integer(error) => write!(formatter, "invalid integer fixture value: {error}"),
            Self::Float(error) => write!(formatter, "invalid floating fixture value: {error}"),
            Self::Science(error) => write!(formatter, "scientific error: {error}"),
            Self::Descriptor(error) => write!(formatter, "descriptor error: {error}"),
            Self::Metric(error) => write!(formatter, "metric error: {error}"),
            Self::Registration(error) => write!(formatter, "registration error: {error}"),
            Self::Tracking(error) => write!(formatter, "tracking error: {error}"),
            Self::Volume(error) => write!(formatter, "volume error: {error}"),
        }
    }
}

impl std::error::Error for ExampleError {}

fn main() -> Result<(), ExampleError> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scientific_workflow");
    let output = root.join("output");
    fs::create_dir_all(&output)?;

    let reference = read_mask(root.join("input/reference-mask.txt"), 6, 2)?;
    let probabilities = read_probabilities(root.join("input/prediction-probability.txt"))?;
    let prediction = ProbabilityMap::new(6, 2, probabilities)?.threshold(0.5)?;
    let reference_labels = connected_components(&reference, Connectivity::Four)?;
    let prediction_labels = connected_components(&prediction, Connectivity::Four)?;
    let calibration =
        PhysicalCalibration::new([0.5, 2.0, 3.0], [10.0, 20.0, 30.0], Unit::Micrometer)?;
    let reference_regions = RegionTable::from_labels(&reference_labels, Some(calibration));
    let prediction_regions = RegionTable::from_labels(&prediction_labels, Some(calibration));
    let metrics = evaluate(&reference, &prediction, MetricConfig::new([0.5, 2.0], 1.0)?)?;
    let tracks = track_frames(
        &[
            (&reference_labels, &reference_regions),
            (&prediction_labels, &prediction_regions),
        ],
        TrackingConfig::new(AssociationPolicy::MaximumOverlap, [0.5, 2.0])?
            .with_minimum_iou(0.3)?,
    )?;

    let registration_reference = registration_reference()?;
    let registration_moving = registration_moving()?;
    let registration = register_translation(
        &registration_reference,
        &registration_moving,
        RegistrationSpace::new([0.5, 2.0], [10.0, 20.0], Unit::Micrometer)?,
        RegistrationSpace::new([0.5, 2.0], [12.0, 20.0], Unit::Micrometer)?,
        RegistrationConfig::new([2, 1], 9)?,
    )?;
    let volume = VolumeMask::new(3, 2, 2, vec![1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0])?;
    let volume_labels = connected_components_3d(&volume, VolumeConnectivity::Six)?;
    let volume_regions = VolumeRegionTable::from_labels(&volume_labels, Some(calibration));

    fs::write(
        output.join("regions-reference.csv"),
        reference_regions.to_csv(),
    )?;
    fs::write(output.join("tracks.csv"), track_csv(&tracks))?;
    fs::write(output.join("volume.csv"), volume_csv(&volume_regions))?;
    fs::write(
        output.join("metrics.json"),
        format!(
            concat!(
                "{{\n",
                "  \"workflow\": \"probability_threshold_to_components_to_measurement\",\n",
                "  \"inference_boundary\": \"external_staging_not_render_graph\",\n",
                "  \"dice\": {:.6},\n",
                "  \"iou\": {:.6},\n",
                "  \"boundary_f1\": {:.6},\n",
                "  \"hausdorff\": {:.6},\n",
                "  \"tracking_links\": {},\n",
                "  \"tracking_births\": {},\n",
                "  \"tracking_deaths\": {},\n",
                "  \"registration_pixel_shift\": [{}, {}],\n",
                "  \"registration_physical_translation\": [{:.6}, {:.6}],\n",
                "  \"volume_components_six\": {},\n",
                "  \"physical_volume_first\": {:.6}\n",
                "}}\n"
            ),
            metrics.dice,
            metrics.iou,
            metrics.boundary_f1,
            metrics.hausdorff.symmetric,
            tracks.links().len(),
            tracks.births().len(),
            tracks.deaths().len(),
            registration.pixel_shift[0],
            registration.pixel_shift[1],
            registration.physical_translation[0],
            registration.physical_translation[1],
            volume_regions.records().len(),
            volume_regions.records()[0]
                .physical_volume
                .unwrap_or_default(),
        ),
    )?;
    println!(
        "scientific workflow: {} tracks, {} volume components",
        tracks.births().len(),
        volume_regions.records().len()
    );
    Ok(())
}

fn read_mask(path: PathBuf, width: u32, height: u32) -> Result<BinaryMask, ExampleError> {
    let values = fs::read_to_string(path)?
        .lines()
        .map(str::parse)
        .collect::<Result<Vec<u8>, _>>()?;
    Ok(BinaryMask::new(width, height, values)?)
}

fn read_probabilities(path: PathBuf) -> Result<Vec<f32>, ExampleError> {
    Ok(fs::read_to_string(path)?
        .lines()
        .map(str::parse)
        .collect::<Result<Vec<f32>, _>>()?)
}

fn registration_reference() -> Result<ScalarImage2d, ExampleError> {
    Ok(ScalarImage2d::new(
        7,
        5,
        vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0,
            7.0, 5.0, 0.0, 0.0, 0.0, 0.0, 2.0, 6.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ],
    )?)
}

fn registration_moving() -> Result<ScalarImage2d, ExampleError> {
    Ok(ScalarImage2d::new(
        7,
        5,
        vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0,
            4.0, 7.0, 5.0, 0.0, 0.0, 0.0, 0.0, 2.0, 6.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ],
    )?)
}

fn track_csv(tracks: &motionforge::scientific::tracking::TrackTable) -> String {
    let mut output = String::from("track_id,frame_index,region_id,pixel_area\n");
    for observation in tracks.observations() {
        output.push_str(&format!(
            "{},{},{},{}\n",
            observation.track_id.get(),
            observation.frame_index,
            observation.region_id,
            observation.pixel_area
        ));
    }
    output
}

fn volume_csv(table: &VolumeRegionTable) -> String {
    let mut output = String::from("region_id,voxel_count,physical_volume\n");
    for record in table.records() {
        output.push_str(&format!(
            "{},{},{:.6}\n",
            record.id,
            record.voxel_count,
            record.physical_volume.unwrap_or_default()
        ));
    }
    output
}
