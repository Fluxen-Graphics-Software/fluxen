#![cfg(any(feature = "ome-tiff", feature = "ome-zarr"))]

use fluxen_core::scientific::{Axis, AxisSet, AxisType, PhysicalCalibration, ScalarType, Unit};
#[cfg(feature = "ome-zarr")]
use fluxen_io::{OmeZarrDataset, ZarrExecutionConfig};
use fluxen_io::{ScientificDatasetFile, ScientificFormatError};
use fluxen_science::{ChunkShape, DatasetDesc};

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
        bytes: (1_u16..=24).flat_map(u16::to_le_bytes).collect(),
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
    fluxen_io::write_ome_tiff(&path, &fixture).unwrap();
    let mut decoder =
        tiff::decoder::Decoder::new(std::io::BufReader::new(std::fs::File::open(&path).unwrap()))
            .unwrap();
    let metadata = decoder
        .get_tag_ascii_string(tiff::tags::Tag::ImageDescription)
        .unwrap();
    assert!(metadata.contains("Schemas/OME/2016-06"));
    assert!(metadata.contains("DimensionOrder=\"XYZCT\""));
    for axis in ['X', 'Y', 'Z'] {
        assert!(metadata.contains(&format!("Position{axis}Unit=\"&#xB5;m\"")));
    }
    assert!(decoder.more_images());
    let decoded = fluxen_io::read_ome_tiff(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!(decoded.descriptor, fixture.descriptor);
    assert_eq!(decoded.bytes, fixture.bytes);
    assert_eq!(
        decoded.chunk_shape,
        ChunkShape::new([1, 1, 1, 2, 3]).unwrap()
    );
}

#[cfg(feature = "ome-tiff")]
#[test]
fn ome_tiff_rejects_mixed_spacing_and_origin_units() {
    use tiff::encoder::{TiffEncoder, colortype::Gray16};
    use tiff::tags::Tag;

    let path = std::env::temp_dir().join(format!(
        "motionforge-ome-tiff-units-{}.ome.tiff",
        std::process::id()
    ));
    let read = |xml: &str| {
        {
            let file = std::fs::File::create(&path).unwrap();
            let mut writer = TiffEncoder::new(file).unwrap();
            let mut image = writer.new_image::<Gray16>(2, 2).unwrap();
            image
                .encoder()
                .write_tag(Tag::ImageDescription, xml)
                .unwrap();
            image.write_data(&[10, 20, 30, 40]).unwrap();
        }
        let result = fluxen_io::read_ome_tiff(&path);
        std::fs::remove_file(&path).unwrap();
        result
    };
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0">
<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16"
 SizeX="2" SizeY="2" SizeZ="1" SizeC="1" SizeT="1"
 PhysicalSizeX="0.001" PhysicalSizeXUnit="mm" PhysicalSizeY="0.0005" PhysicalSizeYUnit="mm"
 PhysicalSizeZ="0.002" PhysicalSizeZUnit="mm">
<Channel ID="Channel:0:0" SamplesPerPixel="1"/><TiffData IFD="0" PlaneCount="1"/>
<Plane TheT="0" TheC="0" TheZ="0" PositionX="1" PositionY="2" PositionZ="3"
 PositionXUnit="mm" PositionYUnit="mm" PositionZUnit="mm"/>
</Pixels></Image></OME>"#;
    let control = read(xml).unwrap();
    let legacy = xml.replace(
        r#" PositionXUnit="mm" PositionYUnit="mm" PositionZUnit="mm""#,
        "",
    );
    assert_eq!(read(&legacy).unwrap(), control);
    assert_eq!(control.bytes, [10, 0, 20, 0, 30, 0, 40, 0]);
    assert_eq!(
        control.descriptor.calibration(),
        PhysicalCalibration::new([0.001, 0.0005, 0.002], [1.0, 2.0, 3.0], Unit::Millimeter)
            .unwrap()
    );
    for field in [
        "PhysicalSizeYUnit",
        "PhysicalSizeZUnit",
        "PositionXUnit",
        "PositionYUnit",
        "PositionZUnit",
    ] {
        let mut mixed = xml.replace(&format!(r#"{field}="mm""#), &format!(r#"{field}="nm""#));
        if field == "PhysicalSizeYUnit" {
            mixed = mixed.replace("0.0005", "500");
        }
        let result = read(&mixed);
        assert!(
            matches!(
                result,
                Err(ScientificFormatError::Unsupported {
                    format: "OME-TIFF",
                    ..
                })
            ),
            "mixed {field} returned {result:?}"
        );
    }
}

#[cfg(feature = "ome-zarr")]
#[test]
fn ome_zarr_round_trip_contract_preserves_metadata_and_u16_payload() {
    let path = std::env::temp_dir().join(format!(
        "motionforge-ome-zarr-contract-{}.ome.zarr",
        std::process::id()
    ));
    let fixture = u16_fixture();
    fluxen_io::write_ome_zarr(&path, &fixture).unwrap();
    let zgroup = std::fs::read_to_string(path.join(".zgroup")).unwrap();
    let zattrs = std::fs::read_to_string(path.join(".zattrs")).unwrap();
    let zarray = std::fs::read_to_string(path.join("0/.zarray")).unwrap();
    assert!(zgroup.contains("\"zarr_format\":2"));
    assert!(zattrs.contains("\"multiscales\""));
    assert!(zarray.contains("\"dtype\":\"<u2\""));
    assert!(path.join("0/0.0.0.0.0").is_file());
    let decoded = fluxen_io::read_ome_zarr(&path).unwrap();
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
    fluxen_io::write_ome_zarr(&path, &fixture).unwrap();
    std::fs::remove_file(path.join("0/0.0.1.0.0")).unwrap();

    let dataset = OmeZarrDataset::open(&path).unwrap();
    assert_eq!(dataset.descriptor(), &fixture.descriptor);
    assert_eq!(dataset.chunk_shape(), fixture.chunk_shape);
    let first = dataset.read_chunk(fluxen_science::ChunkCoord::new([0, 0, 0, 0, 0]));
    assert!(first.is_ok());
    let missing = dataset.read_chunk(fluxen_science::ChunkCoord::new([0, 0, 1, 0, 0]));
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
    fluxen_io::write_ome_zarr(&input, &fixture).unwrap();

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
            .read_chunk(fluxen_science::ChunkCoord::new([0, 0, 0, 0, 0]))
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
    fluxen_io::write_ome_zarr(&path, &fixture).unwrap();
    let mut dataset = OmeZarrDataset::open(&path).unwrap();
    let coordinate = fluxen_science::ChunkCoord::new([0, 0, 0, 0, 0]);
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
