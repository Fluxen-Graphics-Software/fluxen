#![cfg(any(feature = "ome-tiff", feature = "ome-zarr"))]

use motionforge_core::scientific::{
    Axis, AxisSet, AxisType, PhysicalCalibration, ScalarType, Unit,
};
use motionforge_io::{
    OmeZarrDataset, ScientificDatasetFile, ScientificFormatError, ZarrExecutionConfig,
};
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

#[cfg(feature = "ome-zarr")]
#[test]
fn ome_zarr_open_reads_metadata_without_loading_chunk_payloads() {
    let path = std::env::temp_dir().join(format!(
        "motionforge-ome-zarr-metadata-only-{}.ome.zarr",
        std::process::id()
    ));
    let fixture = u16_fixture();
    motionforge_io::write_ome_zarr(&path, &fixture).unwrap();
    std::fs::remove_file(path.join("0/0.0.1.0.0")).unwrap();

    let dataset = OmeZarrDataset::open(&path).unwrap();
    assert_eq!(dataset.descriptor(), &fixture.descriptor);
    assert_eq!(dataset.chunk_shape(), fixture.chunk_shape);
    let first = dataset.read_chunk(motionforge_science::ChunkCoord::new([0, 0, 0, 0, 0]));
    assert!(first.is_ok());
    let missing = dataset.read_chunk(motionforge_science::ChunkCoord::new([0, 0, 1, 0, 0]));
    assert!(matches!(missing, Err(ScientificFormatError::Io(_))));

    std::fs::remove_dir_all(path).unwrap();
}

#[cfg(feature = "ome-zarr")]
#[test]
fn ome_zarr_chunk_execution_is_row_major_bounded_and_preserves_calibration() {
    let root = std::env::temp_dir().join(format!(
        "motionforge-ome-zarr-chunk-execution-{}",
        std::process::id()
    ));
    let input = root.join("input.ome.zarr");
    let output = root.join("output.ome.zarr");
    let fixture = u16_fixture();
    motionforge_io::write_ome_zarr(&input, &fixture).unwrap();

    let source = OmeZarrDataset::open(&input).unwrap();
    let mut destination =
        OmeZarrDataset::create(&output, fixture.descriptor.clone(), fixture.chunk_shape).unwrap();
    let mut coordinates = Vec::new();
    let report = source
        .process_chunks(
            &mut destination,
            ZarrExecutionConfig::new(1),
            |request, input, output| {
                coordinates.push(request.coord().as_array());
                output.extend(input.as_chunks::<2>().0.iter().flat_map(|sample| {
                    u16::from_le_bytes([sample[0], sample[1]])
                        .saturating_add(1)
                        .to_le_bytes()
                }));
                Ok(())
            },
        )
        .unwrap();

    assert_eq!(
        coordinates,
        vec![
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 1, 1],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 0, 1],
            [0, 0, 1, 1, 0],
            [0, 0, 1, 1, 1],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 1, 0],
            [1, 0, 0, 1, 1],
            [1, 0, 1, 0, 0],
            [1, 0, 1, 0, 1],
            [1, 0, 1, 1, 0],
            [1, 0, 1, 1, 1],
        ]
    );
    assert_eq!(report.chunks_processed, 16);
    assert_eq!(report.peak_resident_chunks, 1);
    assert_eq!(report.bytes_read, 64);
    assert_eq!(report.bytes_written, 64);
    assert_eq!(destination.descriptor(), &fixture.descriptor);
    assert_eq!(
        destination
            .read_chunk(motionforge_science::ChunkCoord::new([0, 0, 0, 0, 0]))
            .unwrap()
            .bytes()
            .len(),
        4
    );

    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(feature = "ome-zarr")]
#[test]
fn ome_zarr_chunk_boundary_reports_typed_payload_and_residency_errors() {
    let path = std::env::temp_dir().join(format!(
        "motionforge-ome-zarr-boundary-{}.ome.zarr",
        std::process::id()
    ));
    let fixture = u16_fixture();
    motionforge_io::write_ome_zarr(&path, &fixture).unwrap();
    let mut dataset = OmeZarrDataset::open(&path).unwrap();
    let coordinate = motionforge_science::ChunkCoord::new([0, 0, 0, 0, 0]);
    assert!(matches!(
        dataset.write_chunk(coordinate, &[0, 1]),
        Err(ScientificFormatError::ChunkPayload { .. })
    ));
    let output_path = path.with_extension("output.ome.zarr");
    let mut output = OmeZarrDataset::create(
        &output_path,
        fixture.descriptor.clone(),
        fixture.chunk_shape,
    )
    .unwrap();
    assert!(matches!(
        dataset.process_chunks(
            &mut output,
            ZarrExecutionConfig::new(0),
            |_, input, transformed| {
                transformed.extend_from_slice(input);
                Ok(())
            },
        ),
        Err(ScientificFormatError::InvalidExecutionConfig)
    ));
    std::fs::remove_dir_all(path).unwrap();
    std::fs::remove_dir_all(output_path).unwrap();
}
