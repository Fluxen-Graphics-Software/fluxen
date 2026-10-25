use motionforge_core::{AlphaMode, ColorMetadata, ColorSpace};
use motionforge_io::{
    CachePaths, CacheReader, CachingFrameStream, ExrSampleType, FrameEnvelope, FramePayload,
    FrameStream, ImageChannel, ImageDocument, ImageLayer, PackedImage, PixelFormat,
};

struct SyntheticStream {
    next: u64,
    count: u64,
}

struct DocumentStream;

impl FrameStream for DocumentStream {
    fn next_envelope(&mut self) -> motionforge_io::Result<Option<FrameEnvelope>> {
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
    fn next_envelope(&mut self) -> motionforge_io::Result<Option<FrameEnvelope>> {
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
                color: ColorMetadata {
                    color_space: ColorSpace::Rec709,
                    alpha_mode: AlphaMode::Opaque,
                },
                pixels: vec![index as u8; 4 * 3 * 4],
            }),
        )?))
    }
}

#[test]
fn cache_roundtrip_preserves_stream_order_and_pixels() -> motionforge_io::Result<()> {
    let stem = std::env::temp_dir().join(format!(
        "motionforge-cache-integration-{}",
        std::process::id()
    ));
    let paths = CachePaths::from_stem(&stem);

    {
        let mut stream = CachingFrameStream::new(SyntheticStream { next: 0, count: 3 }, &paths)?;
        while stream.next_envelope()?.is_some() {}
    }

    let mut reader = CacheReader::open(&paths)?;
    for expected_index in 0..3 {
        let frame = reader.next_envelope()?.expect("cached frame");
        assert_eq!(frame.index, expected_index);
        assert_eq!(frame.packed()?.color.color_space, ColorSpace::Rec709);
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
fn packed_cache_rejects_document_envelopes_without_flattening() -> motionforge_io::Result<()> {
    let stem =
        std::env::temp_dir().join(format!("motionforge-document-cache-{}", std::process::id()));
    let paths = CachePaths::from_stem(&stem);
    let mut stream = CachingFrameStream::new(DocumentStream, &paths)?;
    assert!(matches!(
        stream.next_envelope(),
        Err(motionforge_io::Error::PackedFrameRequired)
    ));
    Ok(())
}
