use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use ffmpeg_next::{
    Dictionary, Packet, Rational, codec, format, format::stream::disposition::Disposition, media,
};
use motionforge_core::CancellationToken;

use crate::{
    AudioCopyWindow, Error, Result,
    audio_copy::{
        check_cancelled, open_input, positive_clock, project, remux_video_audio, same_file,
        validate_destination,
    },
};

const BLOCK_SAMPLES: usize = 4096;
const MAX_MIX_SOURCES: usize = 16;
const MAX_PCM_PACKET_BYTES: usize = 1024 * 1024;
const SAMPLE_BYTES: usize = 2;

/// Validates local sources for equal-rate mono S16LE mixing to Matroska.
///
/// Selects a source's default audio stream, or its first audio stream when none is marked
/// default. Checks the source formats and the destination suffix without opening the output.
pub fn validate_audio_mix_inputs(sources: &[PathBuf], destination: &Path) -> Result<()> {
    validate_mkv(destination)?;
    open_sources(sources, None).map(|_| ())
}

/// Mixes named source tracks into a separate Matroska file containing the encoded video.
///
/// The source tracks must carry mono S16LE PCM at one native rate. Samples are aligned on
/// the primary clock, and gaps are silent. Every requested source has the same fixed gain.
/// Mixed samples round to the nearest integer with ties away from zero. The caller owns the
/// destination stage, and the mixer cleans up its intermediate WAV on every return path.
pub fn mix_video_audio(
    encoded_video: &Path,
    audio_sources: &[PathBuf],
    destination: &Path,
    window: AudioCopyWindow,
    cancellation: Option<&CancellationToken>,
) -> Result<()> {
    check_cancelled(cancellation)?;
    validate_mkv(destination)?;
    let (mut sources, sample_rate) = open_sources(audio_sources, cancellation)?;
    let encoded_video = fs::canonicalize(encoded_video)?;
    let destination = validate_destination(
        destination,
        std::iter::once(encoded_video.as_path())
            .chain(sources.iter().map(|source| source.path.as_path())),
    )?;
    let (sample_start, sample_count, remux_window) = window.mix_sample_window(sample_rate)?;
    let data_bytes = wav_data_size(sample_count)?;
    let packet_bytes = wav_packet_size(sample_rate)?;

    let (scratch, file) = ScratchWav::create(&destination)?;
    let mut writer = BufWriter::new(file);
    write_wav_header(&mut writer, sample_rate, data_bytes)?;
    write_mix(
        &mut writer,
        &mut sources,
        sample_start,
        sample_count,
        cancellation,
    )?;
    writer.flush()?;
    drop(writer);
    drop(sources);
    check_cancelled(cancellation)?;

    let mut options = Dictionary::new();
    options.set("max_size", &packet_bytes.to_string());
    remux_video_audio(
        &encoded_video,
        &scratch.path,
        &destination,
        remux_window,
        cancellation,
        Some(options),
    )
}

fn validate_mkv(path: &Path) -> Result<()> {
    if path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|extension| extension.eq_ignore_ascii_case("mkv"))
    {
        Ok(())
    } else {
        Err(Error::InvalidArgument(
            "PCM audio mixing requires a Matroska (.mkv) destination".into(),
        ))
    }
}

fn open_sources(
    paths: &[PathBuf],
    cancellation: Option<&CancellationToken>,
) -> Result<(Vec<PcmSource>, u32)> {
    if !(2..=MAX_MIX_SOURCES).contains(&paths.len()) {
        return Err(Error::InvalidArgument(format!(
            "PCM audio mixing requires 2 to {MAX_MIX_SOURCES} distinct sources"
        )));
    }
    let mut identities = Vec::with_capacity(paths.len());
    let mut sources = Vec::with_capacity(paths.len());
    let mut rate = None;
    for path in paths {
        check_cancelled(cancellation)?;
        let path = fs::canonicalize(path)?;
        let metadata = fs::metadata(&path)?;
        if !metadata.is_file() {
            return Err(Error::InvalidArgument(format!(
                "PCM mix source must be a regular file: {}",
                path.display()
            )));
        }
        if identities.iter().any(|(previous_path, previous_metadata)| {
            *previous_path == path || same_file(previous_metadata, &metadata)
        }) {
            return Err(Error::InvalidArgument(format!(
                "PCM mix audio source was selected more than once: {}",
                path.display()
            )));
        }
        identities.push((path.clone(), metadata));
        let source = PcmSource::open(path, cancellation)?;
        if rate.is_some_and(|rate| rate != source.sample_rate) {
            return Err(Error::InvalidArgument(format!(
                "PCM mix sources must use the same sample rate: {}",
                source.path.display()
            )));
        }
        rate = Some(source.sample_rate);
        sources.push(source);
    }
    let rate = rate.expect("mix source count was validated");
    wav_packet_size(rate)?;
    Ok((sources, rate))
}

struct PcmSource {
    path: PathBuf,
    input: format::context::Input,
    stream_index: usize,
    input_clock: Rational,
    sample_clock: Rational,
    sample_rate: u32,
    last_end: Option<i64>,
    pending: Option<PcmSpan>,
    eof: bool,
}

struct PcmSpan {
    packet: Packet,
    start: i64,
    end: i64,
}

impl PcmSource {
    fn open(path: PathBuf, cancellation: Option<&CancellationToken>) -> Result<Self> {
        let input = open_input(&path, cancellation)?;
        let audio = || {
            input
                .streams()
                .filter(|stream| stream.parameters().medium() == media::Type::Audio)
        };
        let stream = audio()
            .find(|stream| stream.disposition().contains(Disposition::DEFAULT))
            .or_else(|| audio().next())
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "PCM mix source has no audio stream: {}",
                    path.display()
                ))
            })?;
        let parameters = stream.parameters();
        // The parameters are borrowed from the live selected stream for these scalar reads.
        let (sample_rate, channels) = unsafe {
            let native = &*parameters.as_ptr();
            (native.sample_rate, native.ch_layout.nb_channels)
        };
        if parameters.id() != codec::Id::PCM_S16LE || channels != 1 || sample_rate <= 0 {
            return Err(Error::InvalidArgument(format!(
                "PCM mix requires a native mono S16LE track: {}",
                path.display()
            )));
        }
        let input_clock = positive_clock(stream.time_base())?;
        let stream_index = stream.index();
        Ok(Self {
            path,
            input,
            stream_index,
            input_clock,
            sample_clock: Rational::new(1, sample_rate),
            sample_rate: sample_rate as u32,
            last_end: None,
            pending: None,
            eof: false,
        })
    }

    fn add_block(
        &mut self,
        block_start: i64,
        totals: &mut [i32],
        cancellation: Option<&CancellationToken>,
    ) -> Result<()> {
        let block_end = block_start + totals.len() as i64;
        loop {
            if self.pending.is_none() && !self.eof {
                self.pending = self.next_span(cancellation)?;
                self.eof = self.pending.is_none();
            }
            let Some(span) = &self.pending else {
                return Ok(());
            };
            if span.start >= block_end {
                return Ok(());
            }
            let start = span.start.max(block_start);
            let end = span.end.min(block_end);
            if start < end {
                let first = (start - span.start) as usize * SAMPLE_BYTES;
                let last = (end - span.start) as usize * SAMPLE_BYTES;
                let pcm = span.packet.data().expect("validated PCM packet");
                let (samples, _) = pcm[first..last].as_chunks::<2>();
                for (sum, &sample) in totals[(start - block_start) as usize..]
                    .iter_mut()
                    .zip(samples)
                {
                    *sum += i32::from(i16::from_le_bytes(sample));
                }
            }
            if span.end > block_end {
                return Ok(());
            }
            self.pending = None;
        }
    }

    fn next_span(&mut self, cancellation: Option<&CancellationToken>) -> Result<Option<PcmSpan>> {
        loop {
            check_cancelled(cancellation)?;
            let mut packet = Packet::empty();
            match packet.read(&mut self.input) {
                Ok(()) => {}
                Err(ffmpeg_next::Error::Eof) => return Ok(None),
                Err(error) => {
                    check_cancelled(cancellation)?;
                    return Err(Error::Decode(format!(
                        "read PCM mix source {}: {error}",
                        self.path.display()
                    )));
                }
            }
            if packet.stream() != self.stream_index {
                continue;
            }
            let size = packet.data().map_or(0, <[u8]>::len);
            if size == 0 || size > MAX_PCM_PACKET_BYTES || !size.is_multiple_of(SAMPLE_BYTES) {
                return Err(Error::InvalidArgument(format!(
                    "PCM mix source packet must contain complete mono samples within the packet limit: {}",
                    self.path.display()
                )));
            }
            let pts = packet.pts().ok_or(Error::MissingFrameTimestamp)?;
            let mut start = project(pts, self.input_clock, 0, self.sample_clock)?;
            if let Some(previous_end) = self.last_end {
                if project(previous_end, self.sample_clock, 0, self.input_clock)? == pts {
                    start = previous_end;
                } else if start < previous_end {
                    return Err(Error::InvalidArgument(format!(
                        "overlapping PCM packets in mix source: {}",
                        self.path.display()
                    )));
                }
            }
            let end = start
                .checked_add((size / SAMPLE_BYTES) as i64)
                .ok_or_else(|| {
                    Error::InvalidArgument("PCM packet sample interval overflowed".into())
                })?;
            self.last_end = Some(end);
            return Ok(Some(PcmSpan { packet, start, end }));
        }
    }
}

fn write_mix(
    writer: &mut impl Write,
    sources: &mut [PcmSource],
    sample_start: i64,
    sample_count: i64,
    cancellation: Option<&CancellationToken>,
) -> Result<()> {
    let mut totals = [0_i32; BLOCK_SAMPLES];
    let mut bytes = [0_u8; BLOCK_SAMPLES * SAMPLE_BYTES];
    let end = sample_start
        .checked_add(sample_count)
        .ok_or_else(|| Error::InvalidArgument("PCM mix sample interval overflowed".into()))?;
    let tracks = sources.len() as u32;
    let mut start = sample_start;
    while start < end {
        check_cancelled(cancellation)?;
        let length = (end - start).min(BLOCK_SAMPLES as i64) as usize;
        let totals = &mut totals[..length];
        totals.fill(0);
        for source in &mut *sources {
            source.add_block(start, totals, cancellation)?;
        }
        let output = &mut bytes[..length * SAMPLE_BYTES];
        for (word, &sum) in output
            .as_chunks_mut::<SAMPLE_BYTES>()
            .0
            .iter_mut()
            .zip(totals.iter())
        {
            let magnitude = (sum.unsigned_abs() + tracks / 2) / tracks;
            let sample = (sum.signum() * magnitude as i32) as i16;
            word.copy_from_slice(&sample.to_le_bytes());
        }
        writer.write_all(output)?;
        start += length as i64;
    }
    Ok(())
}

fn wav_data_size(samples: i64) -> Result<u32> {
    u32::try_from(i128::from(samples) * SAMPLE_BYTES as i128)
        .ok()
        .filter(|size| *size > 0 && *size <= u32::MAX - 36)
        .ok_or_else(|| Error::InvalidArgument("PCM mix exceeds the RIFF WAV size limit".into()))
}

fn wav_packet_size(sample_rate: u32) -> Result<usize> {
    let mut divisor = 1000;
    let mut remainder = sample_rate % divisor;
    while remainder != 0 {
        (divisor, remainder) = (remainder, divisor % remainder);
    }
    let samples_per_period = (sample_rate / divisor) as usize;
    let samples = (BLOCK_SAMPLES / samples_per_period).max(1) * samples_per_period;
    let bytes = samples * SAMPLE_BYTES;
    if bytes > MAX_PCM_PACKET_BYTES {
        return Err(Error::InvalidArgument(
            "PCM mix sample rate cannot form bounded whole-millisecond packets".into(),
        ));
    }
    Ok(bytes)
}

fn write_wav_header(writer: &mut impl Write, sample_rate: u32, size: u32) -> io::Result<()> {
    writer.write_all(b"RIFF")?;
    writer.write_all(&(size + 36).to_le_bytes())?;
    writer.write_all(b"WAVEfmt ")?;
    writer.write_all(&16_u32.to_le_bytes())?;
    writer.write_all(&1_u16.to_le_bytes())?;
    writer.write_all(&1_u16.to_le_bytes())?;
    writer.write_all(&sample_rate.to_le_bytes())?;
    writer.write_all(&(sample_rate * SAMPLE_BYTES as u32).to_le_bytes())?;
    writer.write_all(&(SAMPLE_BYTES as u16).to_le_bytes())?;
    writer.write_all(&16_u16.to_le_bytes())?;
    writer.write_all(b"data")?;
    writer.write_all(&size.to_le_bytes())
}

struct ScratchWav {
    path: PathBuf,
}

impl ScratchWav {
    fn create(destination: &Path) -> Result<(Self, File)> {
        static NEXT_WAV: AtomicU64 = AtomicU64::new(0);
        let parent = destination
            .parent()
            .expect("validated destination has a parent");
        for _ in 0..64 {
            let index = NEXT_WAV.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(
                ".mforge-pcm-mix-{}-{index}.wav",
                std::process::id()
            ));
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(file) => return Ok((Self { path }, file)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error.into()),
            }
        }
        Err(Error::InvalidArgument(
            "could not reserve a PCM mix scratch file".into(),
        ))
    }
}

impl Drop for ScratchWav {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}
