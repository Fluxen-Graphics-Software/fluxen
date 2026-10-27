#![cfg(all(feature = "ome-tiff", feature = "ome-zarr"))]

use motionforge::{
    dataset::{
        Axis, AxisSet, AxisType, ChunkShape, DatasetDesc, PhysicalCalibration, ScalarType, Unit,
    },
    io::{ScientificDatasetFile, read_ome_tiff, read_ome_zarr, write_ome_tiff, write_ome_zarr},
};

fn fixture() -> ScientificDatasetFile {
    let descriptor = DatasetDesc::new(
        ScalarType::U16,
        AxisSet::new(vec![
            Axis::new(AxisType::T, 1).unwrap(),
            Axis::new(AxisType::C, 1).unwrap(),
            Axis::new(AxisType::Z, 2).unwrap(),
            Axis::new(AxisType::Y, 2).unwrap(),
            Axis::new(AxisType::X, 3).unwrap(),
        ])
        .unwrap(),
        PhysicalCalibration::new([0.25, 0.5, 1.0], [5.0, 6.0, 7.0], Unit::Micrometer).unwrap(),
    )
    .unwrap();
    ScientificDatasetFile::new(
        descriptor,
        ChunkShape::new([1, 1, 1, 1, 2]).unwrap(),
        (10_u16..22).flat_map(u16::to_le_bytes).collect(),
    )
    .unwrap()
}

#[test]
fn public_facade_round_trips_scientific_u16_data_through_ome_tiff_and_zarr() {
    let root = std::env::temp_dir().join(format!(
        "motionforge-public-scientific-io-{}",
        std::process::id()
    ));
    let tiff = root.with_extension("ome.tiff");
    let zarr = root.with_extension("ome.zarr");
    let expected = fixture();

    write_ome_tiff(&tiff, &expected).unwrap();
    write_ome_zarr(&zarr, &expected).unwrap();

    let tiff_round_trip = read_ome_tiff(&tiff).unwrap();
    assert_eq!(tiff_round_trip.descriptor, expected.descriptor);
    assert_eq!(tiff_round_trip.bytes, expected.bytes);
    assert_eq!(
        tiff_round_trip.chunk_shape,
        ChunkShape::new([1, 1, 1, 2, 3]).unwrap()
    );
    assert_eq!(read_ome_zarr(&zarr).unwrap(), expected);

    std::fs::remove_file(tiff).unwrap();
    std::fs::remove_dir_all(zarr).unwrap();
}
