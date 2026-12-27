use fluxen_core::{AlphaMode, ColorMetadata, ColorSpace};
use fluxen_io::{
    CachePaths, CacheReader, CachingFrameStream, ExrSampleType, FrameEnvelope, FramePayload,
    FrameRate, FrameStream, ImageChannel, ImageDocument, ImageLayer, PackedImage, PixelFormat,
};

struct SyntheticStream {
    next: u64,
    count: u64,
}

struct DocumentStream;

impl FrameStream for DocumentStream {
    fn next_envelope(&mut self) -> fluxen_io::Result<Option<FrameEnvelope>> {
        Ok(Some(FrameEnvelope::new(
            0,
            0.0,
            FramePayload::Document(ImageDocument::new(
                1,
                1,
                vec![ImageLayer::new(
                    "beauty",
                    1,
                    1,
                    vec![ImageChannel::new("R", ExrSampleType::Float, vec![2.0])],
                )],
            )?),
        )?))
    }
}

impl FrameStream for SyntheticStream {
    fn next_envelope(&mut self) -> fluxen_io::Result<Option<FrameEnvelope>> {
        if self.next == self.count {
            return Ok(None);
        }
        let index = self.next;
        self.next += 1;
        Ok(Some(FrameEnvelope::new(
            index,
            index as f64 / 24.0,
            FramePayload::Packed(PackedImage {
                width: 4,
                height: 3,
                pixel_format: PixelFormat::Rgba8,
                color: match index {
                    1 => ColorMetadata {
                        color_space: ColorSpace::Rec2020,
                        alpha_mode: AlphaMode::Straight,
                    },
                    _ => ColorMetadata {
                        color_space: ColorSpace::Rec709,
                        alpha_mode: AlphaMode::Opaque,
                    },
                },
                pixels: vec![index as u8; 4 * 3 * 4],
            }),
        )?))
    }
}

#[test]
fn cache_roundtrip_preserves_stream_order_and_pixels() -> fluxen_io::Result<()> {
    let stem = std::env::temp_dir().join(format!(
        "motionforge-cache-integration-{}",
        std::process::id()
    ));
    let paths = CachePaths::from_stem(&stem);

    let mut stream = CachingFrameStream::new(SyntheticStream { next: 0, count: 3 }, &paths)?;
    let mut live = Vec::new();
    while let Some(frame) = stream.next_envelope()? {
        live.push(frame);
    }
    assert_eq!(live.len(), 3);

    let mut reader = CacheReader::open(&paths)?;
    for (expected_index, original) in live.iter().enumerate() {
        let frame = reader.next_envelope()?.expect("cached frame");
        assert_eq!(frame.index, expected_index as u64);
        assert_eq!(frame.pts_seconds, expected_index as f64 / 24.0);
        assert_eq!(frame.packed()?.color, original.packed()?.color);
        assert!(
            frame
                .packed()?
                .pixels
                .iter()
                .all(|value| *value == expected_index as u8),
            "cached frame {} starts with {:?}",
            expected_index,
            &frame.packed()?.pixels[..frame.packed()?.pixels.len().min(8)]
        );
    }
    assert!(reader.next_envelope()?.is_none());

    std::fs::remove_file(stem.with_extension("mfdata"))?;
    std::fs::remove_file(stem.with_extension("mfindex"))?;
    Ok(())
}

#[test]
fn cache_reader_accepts_v4_with_header_color_and_reserved_index_bytes() -> fluxen_io::Result<()> {
    let stem = std::env::temp_dir().join(format!("motionforge-cache-v4-{}", std::process::id()));
    let mut data = b"MFCACHE\0".to_vec();
    // Frozen v4 header, one RGBA8 pixel, Rec.2020 premultiplied, 24 fps.
    for field in [4_u32, 1, 1, 1, 4, 4, 4, 2, 24, 1] {
        data.extend(field.to_le_bytes());
    }
    data.extend(1_u64.to_le_bytes());
    data.extend([23, 34, 56, 128]);
    let index = [7_u64, 0.125_f64.to_bits(), 56, 4, 0]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect::<Vec<_>>();
    std::fs::write(stem.with_extension("mfdata"), data)?;
    std::fs::write(stem.with_extension("mfindex"), index)?;

    let mut reader = CacheReader::open(&CachePaths::from_stem(&stem))?;
    assert_eq!(reader.frame_rate(), Some(FrameRate::new(24, 1)?));
    let frame = reader.next_envelope()?.expect("legacy frame");
    assert_eq!((frame.index, frame.pts_seconds), (7, 0.125));
    let image = frame.packed()?;
    assert_eq!(image.color.color_space, ColorSpace::Rec2020);
    assert_eq!(image.color.alpha_mode, AlphaMode::Premultiplied);
    assert_eq!(image.pixels, [23, 34, 56, 128]);
    assert!(reader.next_envelope()?.is_none());
    drop(reader);
    std::fs::remove_file(stem.with_extension("mfdata"))?;
    std::fs::remove_file(stem.with_extension("mfindex"))?;
    Ok(())
}

#[test]
fn empty_stream_leaves_no_cache_or_staging_files() -> fluxen_io::Result<()> {
    let root = std::env::temp_dir().join(format!("motionforge-empty-cache-{}", std::process::id()));
    std::fs::create_dir(&root)?;
    let paths = CachePaths::from_stem(root.join("empty"));
    let mut stream = CachingFrameStream::new(SyntheticStream { next: 0, count: 0 }, &paths)?;
    assert!(stream.next_envelope()?.is_none());
    assert!(!paths.exists());
    assert!(std::fs::read_dir(&root)?.next().is_none());
    std::fs::remove_dir(root)?;
    Ok(())
}

#[test]
fn packed_cache_rejects_document_envelopes_without_flattening() -> fluxen_io::Result<()> {
    let stem =
        std::env::temp_dir().join(format!("motionforge-document-cache-{}", std::process::id()));
    let paths = CachePaths::from_stem(&stem);
    let mut stream = CachingFrameStream::new(DocumentStream, &paths)?;
    assert!(matches!(
        stream.next_envelope(),
        Err(fluxen_io::Error::PackedFrameRequired)
    ));
    Ok(())
}
