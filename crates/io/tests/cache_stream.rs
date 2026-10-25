use motionforge_io::{
    CachePaths, CacheReader, CachingFrameStream, Frame, FrameStream, PixelFormat,
};

struct SyntheticStream {
    next: u64,
    count: u64,
}

impl FrameStream for SyntheticStream {
    fn next_frame(&mut self) -> motionforge_io::Result<Option<Frame>> {
        if self.next == self.count {
            return Ok(None);
        }
        let index = self.next;
        self.next += 1;
        Ok(Some(Frame {
            index,
            pts_seconds: index as f64 / 24.0,
            width: 4,
            height: 3,
            pixel_format: PixelFormat::Rgba8,
            pixels: vec![index as u8; 4 * 3 * 4],
        }))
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
        while stream.next_frame()?.is_some() {}
    }

    let mut reader = CacheReader::open(&paths)?;
    for expected_index in 0..3 {
        let frame = reader.next_frame()?.expect("cached frame");
        assert_eq!(frame.index, expected_index);
        assert!(
            frame
                .pixels
                .iter()
                .all(|value| *value == expected_index as u8),
            "cached frame {} starts with {:?}",
            expected_index,
            &frame.pixels[..frame.pixels.len().min(8)]
        );
    }
    assert!(reader.next_frame()?.is_none());

    std::fs::remove_file(stem.with_extension("mfdata"))?;
    std::fs::remove_file(stem.with_extension("mfindex"))?;
    Ok(())
}
