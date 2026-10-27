#![cfg(any(feature = "ome-tiff", feature = "ome-zarr"))]

use motionforge_core::scientific::{
    Axis, AxisSet, AxisType, PhysicalCalibration, ScalarType, Unit,
};
use motionforge_io::{ScientificDatasetFile, ScientificFormatError};
use motionforge_science::{ChunkShape, DatasetDesc};

fn u16_fixture() -> ScientificDatasetFile {
    let descriptor = DatasetDesc::new(
        ScalarType::U16,
        AxisSet::new(vec![
            Axis::new(AxisType::T, 2).unwrap(),
            Axis::new(AxisType::C, 1).unwrap(),
            Axis::new(AxisType::Z, 2).unwrap(),
            Axis::new(AxisType::Y, 2).unwrap(),
            Axis::new(AxisType::X, 3).unwrap(),
        ])
        .unwrap(),
        PhysicalCalibration::new([0.2, 0.3, 1.5], [2.0, 3.0, 4.0], Unit::Micrometer).unwrap(),
    )
    .unwrap();
    ScientificDatasetFile {
        descriptor,
        chunk_shape: ChunkShape::new([1, 1, 1, 1, 2]).unwrap(),
        bytes: (1_u16..=24)
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect(),
    }
}

#[test]
fn public_scientific_dataset_file_rejects_malformed_u16_payload() {
    let mut fixture = u16_fixture();
    fixture.bytes.pop();
    assert!(matches!(
        fixture.validate(),
        Err(ScientificFormatError::PayloadLength {
            expected: 48,
            actual: 47
        })
    ));
}

#[cfg(feature = "ome-tiff")]
#[test]
fn ome_tiff_round_trip_contract_preserves_metadata_and_u16_payload() {
    let path = std::env::temp_dir().join(format!(
        "motionforge-ome-tiff-contract-{}.ome.tiff",
        std::process::id()
    ));
    let fixture = u16_fixture();
    motionforge_io::write_ome_tiff(&path, &fixture).unwrap();
    let mut decoder =
        tiff::decoder::Decoder::new(std::io::BufReader::new(std::fs::File::open(&path).unwrap()))
            .unwrap();
    let metadata = decoder
        .get_tag_ascii_string(tiff::tags::Tag::ImageDescription)
        .unwrap();
    assert!(metadata.contains("Schemas/OME/2016-06"));
    assert!(metadata.contains("DimensionOrder=\"XYZCT\""));
    assert!(decoder.more_images());
    let decoded = motionforge_io::read_ome_tiff(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!(decoded.descriptor, fixture.descriptor);
    assert_eq!(decoded.bytes, fixture.bytes);
    assert_eq!(
        decoded.chunk_shape,
        ChunkShape::new([1, 1, 1, 2, 3]).unwrap()
    );
}

#[cfg(feature = "ome-zarr")]
#[test]
fn ome_zarr_round_trip_contract_preserves_metadata_and_u16_payload() {
    let path = std::env::temp_dir().join(format!(
        "motionforge-ome-zarr-contract-{}.ome.zarr",
        std::process::id()
    ));
    let fixture = u16_fixture();
    motionforge_io::write_ome_zarr(&path, &fixture).unwrap();
    let zgroup = std::fs::read_to_string(path.join(".zgroup")).unwrap();
    let zattrs = std::fs::read_to_string(path.join(".zattrs")).unwrap();
    let zarray = std::fs::read_to_string(path.join("0/.zarray")).unwrap();
    assert!(zgroup.contains("\"zarr_format\":2"));
    assert!(zattrs.contains("\"multiscales\""));
    assert!(zarray.contains("\"dtype\":\"<u2\""));
    assert!(path.join("0/0.0.0.0.0").is_file());
    let decoded = motionforge_io::read_ome_zarr(&path).unwrap();
    std::fs::remove_dir_all(path).unwrap();
    assert_eq!(decoded, fixture);
}
