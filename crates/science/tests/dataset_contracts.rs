use motionforge_core::scientific::{
    Axis, AxisSet, AxisType, PhysicalCalibration, ScalarType, Unit,
};
use motionforge_science::{
    ChunkShape, DatasetDesc, DatasetError, InMemoryDataset, LabelTile, SchedulerConfig,
    SpatialBounds, TileOverlap, canonicalize_label_tiles,
};

fn descriptor() -> DatasetDesc {
    let axes = AxisSet::new(vec![
        Axis::new(AxisType::T, 2).unwrap(),
        Axis::new(AxisType::C, 1).unwrap(),
        Axis::new(AxisType::Z, 2).unwrap(),
        Axis::new(AxisType::Y, 5).unwrap(),
        Axis::new(AxisType::X, 7).unwrap(),
    ])
    .unwrap();
    DatasetDesc::new(
        ScalarType::U16,
        axes,
        PhysicalCalibration::new([0.25, 0.5, 1.0], [3.0, 4.0, 5.0], Unit::Micrometer).unwrap(),
    )
    .unwrap()
}

#[test]
fn dataset_chunks_are_bounded_and_row_major() {
    let dataset = descriptor();
    let shape = ChunkShape::new([1, 1, 1, 3, 4]).unwrap();
    let chunks: Vec<_> = dataset
        .chunks(shape)
        .unwrap()
        .map(|chunk| chunk.unwrap())
        .collect();

    assert_eq!(chunks.len(), 16);
    assert_eq!(chunks[0].coord().as_array(), [0, 0, 0, 0, 0]);
    assert_eq!(chunks[0].bounds().extent(), [1, 1, 1, 3, 4]);
    assert_eq!(chunks[1].coord().as_array(), [0, 0, 0, 0, 1]);
    assert_eq!(chunks[1].bounds().extent(), [1, 1, 1, 3, 3]);
    assert_eq!(chunks[3].coord().as_array(), [0, 0, 0, 1, 1]);
    assert_eq!(chunks[15].bounds().origin(), [1, 0, 1, 3, 4]);
    assert_eq!(chunks[15].bounds().extent(), [1, 1, 1, 2, 3]);
}

#[test]
fn dataset_descriptor_rejects_invalid_public_calibration_values() {
    let axes = AxisSet::new(vec![
        Axis::new(AxisType::Y, 5).unwrap(),
        Axis::new(AxisType::X, 7).unwrap(),
    ])
    .unwrap();
    for calibration in [
        PhysicalCalibration {
            spacing: [0.0, 0.5, 1.0],
            origin: [0.0; 3],
            unit: Unit::Micrometer,
        },
        PhysicalCalibration {
            spacing: [0.25, 0.5, 1.0],
            origin: [f64::NAN, 0.0, 0.0],
            unit: Unit::Micrometer,
        },
    ] {
        assert_eq!(
            DatasetDesc::new(ScalarType::U16, axes.clone(), calibration),
            Err(DatasetError::InvalidCalibration)
        );
    }
}

#[test]
fn scheduler_reports_bounded_residency_and_prefetch() {
    let dataset = descriptor();
    let mut scheduler = dataset
        .scheduler(
            ChunkShape::new([1, 1, 1, 3, 4]).unwrap(),
            SchedulerConfig::new(2, 1),
        )
        .unwrap();
    let first = scheduler.next().unwrap().unwrap();
    let second = scheduler.next().unwrap().unwrap();
    assert_eq!(first.coord().as_array(), [0, 0, 0, 0, 0]);
    assert_eq!(second.coord().as_array(), [0, 0, 0, 0, 1]);
    assert!(scheduler.resident().len() <= 2);
    assert_eq!(scheduler.metrics().requested, 2);
    assert!(scheduler.metrics().prefetched >= 1);
    assert!(scheduler.metrics().peak_resident <= 2);
}

#[test]
fn in_memory_dataset_round_trips_metadata_and_u16_chunk_bytes() {
    let dataset = descriptor();
    let shape = ChunkShape::new([1, 1, 1, 3, 4]).unwrap();
    let mut storage = InMemoryDataset::new(dataset.clone(), shape).unwrap();
    let request = dataset.chunks(shape).unwrap().next().unwrap().unwrap();
    let bytes: Vec<u8> = (0..request.bounds().element_count().unwrap() as u16)
        .flat_map(u16::to_le_bytes)
        .collect();
    storage.write(request.coord(), bytes.clone()).unwrap();
    let read = storage.read_chunk(request.coord()).unwrap();
    assert_eq!(read.bytes(), bytes.as_slice());
    assert_eq!(storage.desc(), &dataset);
    assert_eq!(storage.chunk_shape(), shape);
}

#[test]
fn invalid_chunk_payload_is_typed_and_no_dynamic_error_is_needed() {
    let dataset = descriptor();
    let shape = ChunkShape::new([1, 1, 1, 3, 4]).unwrap();
    let mut storage = InMemoryDataset::new(dataset.clone(), shape).unwrap();
    let coord = dataset
        .chunks(shape)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .coord();
    assert_eq!(
        storage.write(coord, vec![0]),
        Err(DatasetError::ChunkByteLength {
            expected: 24,
            actual: 1,
        })
    );
}

#[test]
fn label_stitching_is_order_independent_and_merges_overlap() {
    let left = LabelTile::new(
        SpatialBounds::new(0, 0, 3, 2).unwrap(),
        vec![0, 7, 7, 0, 7, 7],
    )
    .unwrap();
    let right = LabelTile::new(
        SpatialBounds::new(2, 0, 3, 2).unwrap(),
        vec![9, 9, 0, 9, 9, 0],
    )
    .unwrap();
    let forward = canonicalize_label_tiles(&[left.clone(), right.clone()]).unwrap();
    let reverse = canonicalize_label_tiles(&[right, left]).unwrap();
    assert_eq!(forward[0].labels(), &[0, 1, 1, 0, 1, 1]);
    assert_eq!(forward[1].labels(), &[1, 1, 0, 1, 1, 0]);
    assert_eq!(reverse[1].labels(), forward[0].labels());
    assert_eq!(reverse[0].labels(), forward[1].labels());
}

#[test]
fn overlap_contract_exposes_expanded_source_bounds() {
    let overlap = TileOverlap::new([1, 2], [3, 4]).unwrap();
    let source = overlap.expand(SpatialBounds::new(5, 6, 7, 8).unwrap(), 10, 10);
    assert_eq!(source, SpatialBounds::new(4, 4, 6, 6).unwrap());
}

#[test]
fn overlap_contract_adds_each_halo_once_for_interior_tiles() {
    let overlap = TileOverlap::new([1, 2], [3, 4]).unwrap();
    let source = overlap.expand(SpatialBounds::new(10, 10, 5, 5).unwrap(), 30, 30);
    assert_eq!(source, SpatialBounds::new(9, 8, 9, 11).unwrap());
}
