use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use crate::{Error, Frame, FrameDecoder, FrameStream, Input, PixelFormat, Result};

const CACHE_MAGIC: [u8; 8] = *b"MFCACHE\0";
const CACHE_VERSION: u32 = 2;
const CACHE_HEADER_LEN: u64 = 40;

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
    cursor: usize,
}

impl CacheReader {
    /// Opens an existing raw-frame cache.
    pub fn open(paths: &CachePaths) -> Result<Self> {
        let mut data = File::open(&paths.data)?;
        let (width, height, pixel_format, frame_count) = read_cache_header(&mut data, &paths.data)?;
        let mut index = File::open(&paths.index)?;
        let mut entries = Vec::with_capacity(frame_count as usize);

        for _ in 0..frame_count {
            entries.push(CacheIndexEntry {
                index: read_u64(&mut index)?,
                pts_seconds: read_f64(&mut index)?,
                offset: read_u64(&mut index)?,
                len: read_u64(&mut index)?,
            });
            let _reserved = read_u64(&mut index)?;
        }

        Ok(Self {
            data,
            entries,
            width,
            height,
            pixel_format,
            cursor: 0,
        })
    }

    /// Returns the packed pixel format stored by this cache.
    pub fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }
}

impl FrameStream for CacheReader {
    fn next_frame(&mut self) -> Result<Option<Frame>> {
        let Some(entry) = self.entries.get(self.cursor) else {
            return Ok(None);
        };
        self.data.seek(SeekFrom::Start(entry.offset))?;
        let mut rgba = vec![0; entry.len as usize];
        self.data.read_exact(&mut rgba)?;
        self.cursor += 1;

        Ok(Some(Frame {
            index: entry.index,
            pts_seconds: entry.pts_seconds,
            width: self.width,
            height: self.height,
            pixel_format: self.pixel_format,
            pixels: rgba,
        }))
    }
}

/// A stream decorator that writes every frame it yields to a raw-frame cache.
pub struct CachingFrameStream<S> {
    source: S,
    writer: Option<CacheWriter>,
}

impl<S: FrameStream> CachingFrameStream<S> {
    /// Starts a new cache while preserving streaming behaviour from `source`.
    pub fn new(source: S, paths: &CachePaths) -> Result<Self> {
        Ok(Self {
            source,
            writer: Some(CacheWriter::create(paths)?),
        })
    }
}

impl<S: FrameStream> FrameStream for CachingFrameStream<S> {
    fn next_frame(&mut self) -> Result<Option<Frame>> {
        match self.source.next_frame()? {
            Some(frame) => {
                self.writer
                    .as_mut()
                    .expect("cache writer must exist before end of stream")
                    .push(&frame)?;
                Ok(Some(frame))
            }
            None => {
                if let Some(writer) = self.writer.take() {
                    writer.finish()?;
                }
                Ok(None)
            }
        }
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
}

impl FrameStream for FrameSequence {
    fn next_frame(&mut self) -> Result<Option<Frame>> {
        match self {
            Self::Decoder(stream) => stream.next_frame(),
            Self::Cache(stream) => stream.next_frame(),
            Self::DecodeAndCache(stream) => stream.next_frame(),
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
    frame_count: u64,
    offset: u64,
}

impl CacheWriter {
    fn create(paths: &CachePaths) -> Result<Self> {
        if let Some(parent) = paths.data.parent() {
            fs::create_dir_all(parent)?;
        }
        let data_temporary_path = paths.data.with_extension("mfdata.part");
        let index_temporary_path = paths.index.with_extension("mfindex.part");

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
            frame_count: 0,
            offset: CACHE_HEADER_LEN,
        })
    }

    fn push(&mut self, frame: &Frame) -> Result<()> {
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

        self.data.write_all(&frame.pixels)?;
        write_u64(&mut self.index, frame.index)?;
        write_f64(&mut self.index, frame.pts_seconds)?;
        write_u64(&mut self.index, self.offset)?;
        write_u64(&mut self.index, frame.pixels.len() as u64)?;
        write_u64(&mut self.index, 0)?;
        self.offset += frame.pixels.len() as u64;
        self.frame_count += 1;
        Ok(())
    }

    fn finish(self) -> Result<()> {
        let Self {
            mut data,
            index,
            data_path,
            index_path,
            data_temporary_path,
            index_temporary_path,
            width,
            height,
            pixel_format,
            frame_count,
            ..
        } = self;

        if let (Some(width), Some(height), Some(pixel_format)) = (width, height, pixel_format) {
            data.seek(SeekFrom::Start(0))?;
            write_cache_header(&mut data, width, height, pixel_format, frame_count)?;
        }
        data.sync_all()?;
        index.sync_all()?;
        drop(data);
        drop(index);
        fs::rename(data_temporary_path, data_path)?;
        fs::rename(index_temporary_path, index_path)?;
        Ok(())
    }
}

struct CacheIndexEntry {
    index: u64,
    pts_seconds: f64,
    offset: u64,
    len: u64,
}

fn write_cache_header(
    file: &mut File,
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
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
    write_u64(file, frame_count)?;
    Ok(())
}

fn read_cache_header(file: &mut File, path: &Path) -> Result<(u32, u32, PixelFormat, u64)> {
    let mut magic = [0; 8];
    file.read_exact(&mut magic)?;
    if magic != CACHE_MAGIC || read_u32(file)? != CACHE_VERSION {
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
    Ok((width, height, pixel_format, read_u64(file)?))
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
