use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use crate::{
    Error, FrameDecoder, FrameEnvelope, FramePayload, FrameStream, Input, PackedImage, PixelFormat,
    Result,
};
use fluxen_core::{AlphaMode, ColorMetadata, ColorSpace};

const CACHE_MAGIC: [u8; 8] = *b"MFCACHE\0";
const CACHE_VERSION_SHARED_COLOR: u32 = 4;
const CACHE_VERSION: u32 = 5;
const CACHE_HEADER_LEN: u64 = 56;
static CACHE_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Paths to the pixel and index files that make up a raw-frame cache.
#[derive(Debug, Clone)]
pub struct CachePaths {
    data: PathBuf,
    index: PathBuf,
}

impl CachePaths {
    /// Creates paths named `<stem>.mfdata` and `<stem>.mfindex`.
    pub fn from_stem(stem: impl AsRef<Path>) -> Self {
        Self {
            data: stem.as_ref().with_extension("mfdata"),
            index: stem.as_ref().with_extension("mfindex"),
        }
    }

    /// Returns whether both files for a completed cache are present.
    pub fn exists(&self) -> bool {
        self.data.is_file() && self.index.is_file()
    }
}

/// A sequential stream that reads frames from a raw-frame cache.
pub struct CacheReader {
    data: File,
    entries: Vec<CacheIndexEntry>,
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    frame_rate: Option<crate::FrameRate>,
    cursor: usize,
}

impl CacheReader {
    /// Opens a raw-frame cache with per-frame color (v5) or one shared color (v4).
    pub fn open(paths: &CachePaths) -> Result<Self> {
        let mut data = File::open(&paths.data)?;
        let CacheHeader {
            width,
            height,
            pixel_format,
            legacy_color,
            frame_rate,
            frame_count,
        } = read_cache_header(&mut data, &paths.data)?;
        let mut index = File::open(&paths.index)?;
        let expected_frame_len = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|pixels| pixels.checked_mul(pixel_format.bytes_per_pixel() as u64))
            .ok_or_else(|| Error::InvalidCacheHeader {
                path: paths.data.clone(),
            })?;
        let index_len = index.metadata()?.len();
        let expected_index_len =
            frame_count
                .checked_mul(40)
                .ok_or_else(|| Error::InvalidCacheHeader {
                    path: paths.index.clone(),
                })?;
        if index_len != expected_index_len {
            return Err(Error::InvalidCacheHeader {
                path: paths.index.clone(),
            });
        }
        let data_len = data.metadata()?.len();
        let mut entries = Vec::with_capacity(usize::try_from(frame_count).map_err(|_| {
            Error::InvalidCacheHeader {
                path: paths.index.clone(),
            }
        })?);

        for _ in 0..frame_count {
            let entry = CacheIndexEntry {
                index: read_u64(&mut index)?,
                pts_seconds: read_f64(&mut index)?,
                offset: read_u64(&mut index)?,
                len: read_u64(&mut index)?,
                color: match legacy_color {
                    Some(color) => {
                        let _reserved = read_u64(&mut index)?;
                        color
                    }
                    None => read_cache_color(&mut index, &paths.index)?,
                },
            };
            if entry.len != expected_frame_len
                || entry.offset < CACHE_HEADER_LEN
                || entry
                    .offset
                    .checked_add(entry.len)
                    .is_none_or(|end| end > data_len)
            {
                return Err(Error::InvalidCacheHeader {
                    path: paths.data.clone(),
                });
            }
            entries.push(entry);
        }

        Ok(Self {
            data,
            entries,
            width,
            height,
            pixel_format,
            frame_rate,
            cursor: 0,
        })
    }

    /// Returns the packed pixel format stored by this cache.
    pub fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }
}

impl FrameStream for CacheReader {
    fn next_envelope(&mut self) -> Result<Option<FrameEnvelope>> {
        let Some(entry) = self.entries.get(self.cursor) else {
            return Ok(None);
        };
        self.data.seek(SeekFrom::Start(entry.offset))?;
        let mut rgba = vec![0; entry.len as usize];
        self.data.read_exact(&mut rgba)?;
        self.cursor += 1;

        Ok(Some(FrameEnvelope::new(
            entry.index,
            entry.pts_seconds,
            FramePayload::Packed(PackedImage {
                width: self.width,
                height: self.height,
                pixel_format: self.pixel_format,
                color: entry.color,
                pixels: rgba,
            }),
        )?))
    }

    fn frame_rate(&self) -> Option<crate::FrameRate> {
        self.frame_rate
    }

    fn source_end_pts_seconds(&self) -> Option<f64> {
        None
    }
}

/// A stream decorator that writes every frame it yields to a raw-frame cache.
///
/// The cache preserves each frame's color space and alpha mode. An empty stream
/// leaves the destination unchanged.
pub struct CachingFrameStream<S> {
    source: S,
    writer: Option<CacheWriter>,
}

impl<S: FrameStream> CachingFrameStream<S> {
    /// Starts a new cache while preserving streaming behaviour from `source`.
    pub fn new(source: S, paths: &CachePaths) -> Result<Self> {
        let frame_rate = source.frame_rate();
        Ok(Self {
            source,
            writer: Some(CacheWriter::create(paths, frame_rate)?),
        })
    }
}

impl<S: FrameStream> FrameStream for CachingFrameStream<S> {
    fn next_envelope(&mut self) -> Result<Option<FrameEnvelope>> {
        match self.source.next_envelope()? {
            Some(envelope) => {
                self.writer
                    .as_mut()
                    .expect("cache writer must exist before end of stream")
                    .push(&envelope)?;
                Ok(Some(envelope))
            }
            None => {
                if let Some(writer) = self.writer.take() {
                    writer.finish()?;
                }
                Ok(None)
            }
        }
    }

    fn frame_rate(&self) -> Option<crate::FrameRate> {
        self.source.frame_rate()
    }

    fn source_end_pts_seconds(&self) -> Option<f64> {
        self.source.source_end_pts_seconds()
    }
}

/// A streaming source selected from a decoder, a cache reader, or both composed together.
pub enum FrameSequence {
    /// Decodes directly from the original media input.
    Decoder(FrameDecoder),
    /// Reads an already materialized cache.
    Cache(CacheReader),
    /// Decodes and writes each emitted frame to a cache in the same pass.
    DecodeAndCache(CachingFrameStream<FrameDecoder>),
}

impl FrameSequence {
    /// Opens an input as a stream, using an existing cache or creating one on demand.
    pub fn open(input: Input, cache: Option<CachePaths>) -> Result<Self> {
        Self::open_with_format(input, PixelFormat::Rgba8, cache)
    }

    /// Opens an input with a pixel format selected from the source, plus an optional cache.
    pub fn open_auto(input: Input, cache: Option<CachePaths>) -> Result<Self> {
        match cache {
            Some(paths) if paths.exists() => Ok(Self::Cache(CacheReader::open(&paths)?)),
            Some(paths) => Ok(Self::DecodeAndCache(CachingFrameStream::new(
                FrameDecoder::open_auto(input)?,
                &paths,
            )?)),
            None => Ok(Self::Decoder(FrameDecoder::open_auto(input)?)),
        }
    }

    /// Opens an input with a requested packed pixel format and optional raw-frame cache.
    pub fn open_with_format(
        input: Input,
        pixel_format: PixelFormat,
        cache: Option<CachePaths>,
    ) -> Result<Self> {
        match cache {
            Some(paths) if paths.exists() => {
                let reader = CacheReader::open(&paths)?;
                if reader.pixel_format() != pixel_format {
                    return Err(Error::CachePixelFormatMismatch {
                        expected: pixel_format,
                        actual: reader.pixel_format(),
                    });
                }
                Ok(Self::Cache(reader))
            }
            Some(paths) => Ok(Self::DecodeAndCache(CachingFrameStream::new(
                FrameDecoder::open_with_format(input, pixel_format)?,
                &paths,
            )?)),
            None => Ok(Self::Decoder(FrameDecoder::open_with_format(
                input,
                pixel_format,
            )?)),
        }
    }

    /// Enables sparse ordinal checkpoints before the first read of a seekable local FFV1 movie.
    ///
    /// This opt-in mode requires a single-stream Matroska source with stable file contents
    /// and trustworthy native packet positions. Other sources and cached streams remain sequential.
    pub fn enable_video_ordinal_index(&mut self) -> bool {
        match self {
            Self::Decoder(decoder) => decoder.enable_video_ordinal_index(),
            Self::Cache(_) | Self::DecodeAndCache(_) => false,
        }
    }

    /// Attempts to recover an already observed frame by its zero-based presentation ordinal.
    ///
    /// On success this returns the exact frame and the number of decoded frames inspected during
    /// the bounded seek. The stream is positioned at the following ordinal. If the seek returns
    /// no frame or an error, reopen the source before continuing sequential access.
    pub fn try_seek_observed_frame(
        &mut self,
        ordinal: u64,
    ) -> Result<Option<(FrameEnvelope, u64)>> {
        match self {
            Self::Decoder(decoder) => decoder.try_seek_observed_frame(ordinal),
            Self::Cache(_) | Self::DecodeAndCache(_) => Ok(None),
        }
    }
}

impl FrameStream for FrameSequence {
    fn next_envelope(&mut self) -> Result<Option<FrameEnvelope>> {
        match self {
            Self::Decoder(stream) => stream.next_envelope(),
            Self::Cache(stream) => stream.next_envelope(),
            Self::DecodeAndCache(stream) => stream.next_envelope(),
        }
    }

    fn frame_rate(&self) -> Option<crate::FrameRate> {
        match self {
            Self::Decoder(stream) => stream.frame_rate(),
            Self::Cache(stream) => stream.frame_rate(),
            Self::DecodeAndCache(stream) => stream.frame_rate(),
        }
    }

    fn source_end_pts_seconds(&self) -> Option<f64> {
        match self {
            Self::Decoder(stream) => stream.source_end_pts_seconds(),
            Self::Cache(stream) => stream.source_end_pts_seconds(),
            Self::DecodeAndCache(stream) => stream.source_end_pts_seconds(),
        }
    }
}

struct CacheWriter {
    data: File,
    index: File,
    data_path: PathBuf,
    index_path: PathBuf,
    data_temporary_path: PathBuf,
    index_temporary_path: PathBuf,
    width: Option<u32>,
    height: Option<u32>,
    pixel_format: Option<PixelFormat>,
    color: Option<ColorMetadata>,
    frame_count: u64,
    frame_rate: Option<crate::FrameRate>,
    offset: u64,
    committed: bool,
}

impl CacheWriter {
    fn create(paths: &CachePaths, frame_rate: Option<crate::FrameRate>) -> Result<Self> {
        if let Some(parent) = paths.data.parent() {
            fs::create_dir_all(parent)?;
        }
        let suffix = CACHE_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let process_id = std::process::id();
        let data_temporary_path = paths
            .data
            .with_extension(format!("mfdata.part.{process_id}.{suffix}"));
        let index_temporary_path = paths
            .index
            .with_extension(format!("mfindex.part.{process_id}.{suffix}"));

        Ok(Self {
            data: File::create(&data_temporary_path)?,
            index: File::create(&index_temporary_path)?,
            data_path: paths.data.clone(),
            index_path: paths.index.clone(),
            data_temporary_path,
            index_temporary_path,
            width: None,
            height: None,
            pixel_format: None,
            color: None,
            frame_count: 0,
            frame_rate,
            offset: CACHE_HEADER_LEN,
            committed: false,
        })
    }

    fn push(&mut self, envelope: &FrameEnvelope) -> Result<()> {
        let frame = envelope.packed()?;
        frame.validate()?;
        match (self.width, self.height) {
            (Some(width), Some(height)) if (width, height) != (frame.width, frame.height) => {
                return Err(Error::FrameDimensionsChanged {
                    expected_width: width,
                    expected_height: height,
                    actual_width: frame.width,
                    actual_height: frame.height,
                });
            }
            (Some(_), Some(_)) => {}
            (None, None) => {
                self.width = Some(frame.width);
                self.height = Some(frame.height);
                write_cache_header(
                    &mut self.data,
                    frame.width,
                    frame.height,
                    frame.pixel_format,
                    frame.color,
                    self.frame_rate,
                    0,
                )?;
            }
            _ => unreachable!("cache dimensions are set together"),
        }

        match self.pixel_format {
            Some(expected) if expected != frame.pixel_format => {
                return Err(Error::FramePixelFormatChanged {
                    expected,
                    actual: frame.pixel_format,
                });
            }
            None => self.pixel_format = Some(frame.pixel_format),
            Some(_) => {}
        }
        if self.color.is_none() {
            self.color = Some(frame.color);
        }

        self.data.write_all(&frame.pixels)?;
        write_u64(&mut self.index, envelope.index)?;
        write_f64(&mut self.index, envelope.pts_seconds)?;
        write_u64(&mut self.index, self.offset)?;
        write_u64(&mut self.index, frame.pixels.len() as u64)?;
        write_cache_color(&mut self.index, frame.color)?;
        self.offset += frame.pixels.len() as u64;
        self.frame_count += 1;
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        if self.frame_count == 0 {
            return Ok(());
        }
        if let (Some(width), Some(height), Some(pixel_format), Some(color)) =
            (self.width, self.height, self.pixel_format, self.color)
        {
            self.data.seek(SeekFrom::Start(0))?;
            write_cache_header(
                &mut self.data,
                width,
                height,
                pixel_format,
                color,
                self.frame_rate,
                self.frame_count,
            )?;
        }
        self.data.sync_all()?;
        self.index.sync_all()?;
        fs::rename(&self.data_temporary_path, &self.data_path)?;
        fs::rename(&self.index_temporary_path, &self.index_path)?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for CacheWriter {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.data_temporary_path);
            let _ = fs::remove_file(&self.index_temporary_path);
        }
    }
}

struct CacheIndexEntry {
    index: u64,
    pts_seconds: f64,
    offset: u64,
    len: u64,
    color: ColorMetadata,
}

fn write_cache_header(
    file: &mut File,
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    color: ColorMetadata,
    frame_rate: Option<crate::FrameRate>,
    frame_count: u64,
) -> Result<()> {
    let bytes_per_pixel = cache_bytes_per_pixel(pixel_format);
    let row_bytes = width
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| Error::InvalidArgument("cache row size exceeds u32 limits".into()))?;
    file.write_all(&CACHE_MAGIC)?;
    write_u32(file, CACHE_VERSION)?;
    write_u32(file, pixel_format.cache_code())?;
    write_u32(file, width)?;
    write_u32(file, height)?;
    write_u32(file, bytes_per_pixel)?;
    write_u32(file, row_bytes)?;
    write_cache_color(file, color)?;
    write_u32(file, frame_rate.map_or(0, crate::FrameRate::numerator))?;
    write_u32(file, frame_rate.map_or(0, crate::FrameRate::denominator))?;
    write_u64(file, frame_count)?;
    Ok(())
}

struct CacheHeader {
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    legacy_color: Option<ColorMetadata>,
    frame_rate: Option<crate::FrameRate>,
    frame_count: u64,
}

fn read_cache_header(file: &mut File, path: &Path) -> Result<CacheHeader> {
    let mut magic = [0; 8];
    file.read_exact(&mut magic)?;
    let version = read_u32(file)?;
    if magic != CACHE_MAGIC || !matches!(version, CACHE_VERSION_SHARED_COLOR | CACHE_VERSION) {
        return Err(Error::InvalidCacheHeader {
            path: path.to_owned(),
        });
    }
    let pixel_format = PixelFormat::from_cache_code(read_u32(file)?).ok_or_else(|| {
        Error::UnsupportedCacheFormat {
            path: path.to_owned(),
        }
    })?;
    let width = read_u32(file)?;
    let height = read_u32(file)?;
    let bytes_per_pixel = u32::try_from(pixel_format.bytes_per_pixel()).map_err(|_| {
        Error::UnsupportedCacheFormat {
            path: path.to_owned(),
        }
    })?;
    let row_bytes =
        width
            .checked_mul(bytes_per_pixel)
            .ok_or_else(|| Error::UnsupportedCacheFormat {
                path: path.to_owned(),
            })?;
    if read_u32(file)? != bytes_per_pixel || read_u32(file)? != row_bytes {
        return Err(Error::UnsupportedCacheFormat {
            path: path.to_owned(),
        });
    }
    let color = read_cache_color(file, path)?;
    let numerator = read_u32(file)?;
    let denominator = read_u32(file)?;
    let frame_rate = match (numerator, denominator) {
        (0, 0) => None,
        (numerator, denominator) => Some(crate::FrameRate::new(numerator, denominator)?),
    };
    Ok(CacheHeader {
        width,
        height,
        pixel_format,
        legacy_color: (version == CACHE_VERSION_SHARED_COLOR).then_some(color),
        frame_rate,
        frame_count: read_u64(file)?,
    })
}

fn write_cache_color(file: &mut File, color: ColorMetadata) -> Result<()> {
    write_u32(file, color_space_code(color.color_space))?;
    write_u32(file, alpha_mode_code(color.alpha_mode))
}

fn read_cache_color(file: &mut File, path: &Path) -> Result<ColorMetadata> {
    let unsupported = || Error::UnsupportedCacheFormat {
        path: path.to_owned(),
    };
    Ok(ColorMetadata {
        color_space: color_space_from_code(read_u32(file)?).ok_or_else(unsupported)?,
        alpha_mode: alpha_mode_from_code(read_u32(file)?).ok_or_else(unsupported)?,
    })
}

fn color_space_code(color_space: ColorSpace) -> u32 {
    match color_space {
        ColorSpace::Srgb => 1,
        ColorSpace::Linear => 2,
        ColorSpace::Rec709 => 3,
        ColorSpace::Rec2020 => 4,
    }
}

fn color_space_from_code(code: u32) -> Option<ColorSpace> {
    match code {
        1 => Some(ColorSpace::Srgb),
        2 => Some(ColorSpace::Linear),
        3 => Some(ColorSpace::Rec709),
        4 => Some(ColorSpace::Rec2020),
        _ => None,
    }
}

fn alpha_mode_code(alpha_mode: AlphaMode) -> u32 {
    match alpha_mode {
        AlphaMode::Straight => 1,
        AlphaMode::Premultiplied => 2,
        AlphaMode::Opaque => 3,
    }
}

fn alpha_mode_from_code(code: u32) -> Option<AlphaMode> {
    match code {
        1 => Some(AlphaMode::Straight),
        2 => Some(AlphaMode::Premultiplied),
        3 => Some(AlphaMode::Opaque),
        _ => None,
    }
}

fn cache_bytes_per_pixel(pixel_format: PixelFormat) -> u32 {
    u32::try_from(pixel_format.bytes_per_pixel())
        .expect("MotionForge pixel formats must fit in a cache header u32")
}

fn write_u32(file: &mut File, value: u32) -> Result<()> {
    file.write_all(&value.to_le_bytes())?;
    Ok(())
}

fn write_u64(file: &mut File, value: u64) -> Result<()> {
    file.write_all(&value.to_le_bytes())?;
    Ok(())
}

fn write_f64(file: &mut File, value: f64) -> Result<()> {
    file.write_all(&value.to_le_bytes())?;
    Ok(())
}

fn read_u32(file: &mut File) -> Result<u32> {
    let mut bytes = [0; 4];
    file.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(file: &mut File) -> Result<u64> {
    let mut bytes = [0; 8];
    file.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_f64(file: &mut File) -> Result<f64> {
    let mut bytes = [0; 8];
    file.read_exact(&mut bytes)?;
    Ok(f64::from_le_bytes(bytes))
}
