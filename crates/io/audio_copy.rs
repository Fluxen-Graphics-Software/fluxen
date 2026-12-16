use std::{
    cmp::Ordering,
    fs,
    path::{Path, PathBuf},
};

use ffmpeg_next::{
    Dictionary, Packet, Rational, codec, codec::packet::side_data::Type as PacketSideData, encoder,
    format, media,
};
use motionforge_core::CancellationToken;

use crate::{Error, FrameRate, Result};

const NANOS_PER_SECOND: i128 = 1_000_000_000;
const MAX_CLOCK_SECONDS: f64 = 4_000_000_000.0;

/// Selects an audio interval on the source clock and its origin on the encoded video clock.
///
/// The two origins are rounded to the nearest nanosecond. Only whole audio packets within the
/// source interval are copied. The encoded video timestamps are preserved, and audio timestamps
/// are shifted by the difference between the two origins.
#[derive(Clone, Copy, Debug)]
pub struct AudioCopyWindow {
    input_origin: i64,
    output_origin: i64,
    duration: WindowDuration,
}

#[derive(Clone, Copy, Debug)]
struct WindowDuration {
    whole_nanos: i64,
    fraction_numerator: u32,
    fraction_denominator: u32,
}

impl AudioCopyWindow {
    /// Creates a window from seconds on the respective source and destination timelines.
    /// The duration is rounded to the nearest nanosecond.
    pub fn new(
        input_origin_seconds: f64,
        output_origin_seconds: f64,
        duration_seconds: f64,
    ) -> Result<Self> {
        let duration = WindowDuration {
            whole_nanos: nanos(duration_seconds)?,
            fraction_numerator: 0,
            fraction_denominator: 1,
        };
        Self::with_duration(input_origin_seconds, output_origin_seconds, duration)
    }

    /// Creates a window with an exact duration computed from a constant video frame rate and
    /// emitted frame count. The source and destination origins are rounded to nanoseconds.
    pub fn with_cfr_duration(
        input_origin_seconds: f64,
        output_origin_seconds: f64,
        frame_rate: FrameRate,
        frame_count: u64,
    ) -> Result<Self> {
        let scaled_nanos =
            i128::from(frame_count) * i128::from(frame_rate.denominator()) * NANOS_PER_SECOND;
        let denominator = i128::from(frame_rate.numerator());
        if scaled_nanos > MAX_CLOCK_SECONDS as i128 * NANOS_PER_SECOND * denominator {
            return Err(Error::InvalidArgument(
                "constant frame-rate audio copy duration exceeds the supported clock range".into(),
            ));
        }
        let duration = WindowDuration {
            whole_nanos: (scaled_nanos / denominator) as i64,
            fraction_numerator: (scaled_nanos % denominator) as u32,
            fraction_denominator: frame_rate.numerator(),
        };
        Self::with_duration(input_origin_seconds, output_origin_seconds, duration)
    }

    fn with_duration(
        input_origin_seconds: f64,
        output_origin_seconds: f64,
        duration: WindowDuration,
    ) -> Result<Self> {
        let input_origin = nanos(input_origin_seconds)?;
        let output_origin = nanos(output_origin_seconds)?;
        let positive_duration = duration.whole_nanos > 0
            || (duration.whole_nanos == 0 && duration.fraction_numerator > 0);
        if output_origin_seconds < 0.0 || !positive_duration {
            return Err(Error::InvalidArgument(
                "audio copy requires a nonnegative video origin and positive duration".into(),
            ));
        }
        Ok(Self {
            input_origin,
            output_origin,
            duration,
        })
    }

    fn contains(self, pts: i64, end: i64, clock: Rational) -> bool {
        let numerator = i128::from(clock.numerator()) * NANOS_PER_SECOND;
        let denominator = i128::from(clock.denominator());
        let start_inside =
            i128::from(pts) * numerator >= i128::from(self.input_origin) * denominator;
        let whole_end = i128::from(self.input_origin) + i128::from(self.duration.whole_nanos);
        let past_whole_end = i128::from(end) * numerator - whole_end * denominator;
        // Scale only a subnanosecond difference so the exact comparison is bounded.
        let end_inside = past_whole_end <= 0
            || (past_whole_end < denominator
                && past_whole_end * i128::from(self.duration.fraction_denominator)
                    <= i128::from(self.duration.fraction_numerator) * denominator);
        start_inside && end_inside
    }

    fn shift(self) -> i128 {
        i128::from(self.output_origin) - i128::from(self.input_origin)
    }

    pub(super) fn mix_sample_window(self, sample_rate: u32) -> Result<(i64, i64, Self)> {
        if self.output_origin % 1_000_000 != 0
            || self.duration.whole_nanos % 1_000_000 != 0
            || self.duration.fraction_numerator != 0
        {
            return Err(Error::InvalidArgument(
                "Matroska PCM mixing requires a whole-millisecond video origin and duration".into(),
            ));
        }
        let unaligned_samples = || {
            Error::InvalidArgument(
                "PCM mixing requires the primary window to align to whole audio samples".into(),
            )
        };
        let exact_samples = |ticks: i64| {
            let scaled = i128::from(ticks) * i128::from(sample_rate);
            if scaled % NANOS_PER_SECOND == 0 {
                i64::try_from(scaled / NANOS_PER_SECOND).map_err(|_| projection_overflow())
            } else {
                Err(unaligned_samples())
            }
        };
        let nanos_clock = Rational::new(1, 1_000_000_000);
        let sample_clock = Rational::new(
            1,
            i32::try_from(sample_rate).map_err(|_| projection_overflow())?,
        );
        let start = project(self.input_origin, nanos_clock, 0, sample_clock)?;
        if project(start, sample_clock, 0, nanos_clock)? != self.input_origin {
            return Err(unaligned_samples());
        }
        let length = exact_samples(self.duration.whole_nanos)?;
        exact_samples(self.output_origin)?;
        Ok((
            start,
            length,
            Self {
                input_origin: 0,
                ..self
            },
        ))
    }
}

fn nanos(seconds: f64) -> Result<i64> {
    if !seconds.is_finite() || seconds.abs() > MAX_CLOCK_SECONDS {
        return Err(Error::InvalidArgument(
            "audio copy timestamps must be finite and within the supported clock range".into(),
        ));
    }
    Ok((seconds * NANOS_PER_SECOND as f64).round() as i64)
}

/// Reports whether a local media file declares an audio stream.
pub fn has_audio_stream(path: &Path) -> Result<bool> {
    let input = open_input(&fs::canonicalize(path)?, None)?;
    Ok(input
        .streams()
        .any(|stream| stream.parameters().medium() == media::Type::Audio))
}

/// Copies encoded video and the selected source's complete audio packets into a separate file.
///
/// The caller owns the destination and any cleanup or publication after failure. The video media
/// must contain exactly one video stream and no other streams. All declared audio tracks from
/// the selected source are mapped. Container compatibility and available packet timestamps
/// determine whether remuxing is possible; the operation never transcodes the inputs.
pub fn copy_video_audio(
    encoded_video: &Path,
    audio_source: &Path,
    destination: &Path,
    window: AudioCopyWindow,
) -> Result<()> {
    copy_video_audio_with_cancellation(encoded_video, audio_source, destination, window, None)
}

/// Performs encoded audio copy with cooperative cancellation before publication.
///
/// An observed cancellation returns `Error::Cancelled`. The caller must dispose of
/// any incomplete destination.
pub fn copy_video_audio_with_cancellation(
    encoded_video: &Path,
    audio_source: &Path,
    destination: &Path,
    window: AudioCopyWindow,
    cancellation: Option<&CancellationToken>,
) -> Result<()> {
    remux_video_audio(
        encoded_video,
        audio_source,
        destination,
        window,
        cancellation,
        None,
    )
}

pub(super) fn remux_video_audio(
    encoded_video: &Path,
    audio_source: &Path,
    destination: &Path,
    window: AudioCopyWindow,
    cancellation: Option<&CancellationToken>,
    audio_demux_options: Option<Dictionary<'_>>,
) -> Result<()> {
    check_cancelled(cancellation)?;
    let encoded_video = fs::canonicalize(encoded_video)?;
    let audio_source = fs::canonicalize(audio_source)?;
    let destination = validate_destination(
        destination,
        [encoded_video.as_path(), audio_source.as_path()],
    )?;
    let video = open_input(&encoded_video, cancellation)?;
    let audio = open_input_with_options(&audio_source, cancellation, audio_demux_options)?;
    if video.streams().len() != 1
        || video
            .streams()
            .any(|stream| stream.parameters().medium() != media::Type::Video)
    {
        return Err(Error::InvalidArgument(
            "the encoded stage must contain exactly one video stream and no other streams".into(),
        ));
    }
    if !audio
        .streams()
        .any(|stream| stream.parameters().medium() == media::Type::Audio)
    {
        return Err(Error::InvalidArgument(
            "the selected audio source contains no audio streams".into(),
        ));
    }
    let mut output = format::output(&destination).map_err(mux_error)?;
    let aac_preroll = window.output_origin == 0 && output.format().name() == "mp4";
    let mut video = PacketSource::map(video, &mut output, media::Type::Video, None, false)?;
    let mut audio = PacketSource::map(
        audio,
        &mut output,
        media::Type::Audio,
        Some(window),
        aac_preroll,
    )?;
    output.set_metadata(video.input.metadata().to_owned());
    let mut options = Dictionary::new();
    options.set("avoid_negative_ts", "disabled");
    options.set("fflags", "-autobsf");
    if audio
        .streams
        .iter()
        .flatten()
        .any(|stream| stream.aac_preroll_sample_rate.is_some())
    {
        options.set("use_editlist", "1");
    }
    output.write_header_with(options).map_err(mux_error)?;
    video.read_mux_time_bases(&output)?;
    audio.read_mux_time_bases(&output)?;

    // Both cursors emit in decode order. Writing in that order avoids a native interleave queue.
    let mut next_video = video.next(cancellation)?;
    let mut next_audio = audio.next(cancellation)?;
    let mut previous = None;
    let mut wrote_video = false;
    while next_video.is_some() || next_audio.is_some() {
        check_cancelled(cancellation)?;
        let select_video = match (&next_video, &next_audio) {
            (Some(video), Some(audio)) => video.clock.cmp(audio.clock) != Ordering::Greater,
            (Some(_), None) => true,
            _ => false,
        };
        let current = if select_video {
            next_video.take().expect("selected video lookahead")
        } else {
            next_audio.take().expect("selected audio lookahead")
        };
        if previous.is_some_and(|last: PacketClock| last.cmp(current.clock) == Ordering::Greater) {
            return Err(Error::InvalidArgument(
                "encoded audio copy requires packets in nondecreasing decode order".into(),
            ));
        }
        current.packet.write(&mut output).map_err(mux_error)?;
        previous = Some(current.clock);
        if select_video {
            wrote_video = true;
            next_video = video.next(cancellation)?;
        } else {
            next_audio = audio.next(cancellation)?;
        }
    }
    if !wrote_video {
        return Err(Error::InvalidArgument(
            "encoded stage contains no video packets".into(),
        ));
    }
    check_cancelled(cancellation)?;
    output.write_trailer().map_err(mux_error)?;
    check_cancelled(cancellation)
}

pub(super) fn open_input(
    path: &Path,
    cancellation: Option<&CancellationToken>,
) -> Result<format::context::Input> {
    open_input_with_options(path, cancellation, None)
}

fn open_input_with_options(
    path: &Path,
    cancellation: Option<&CancellationToken>,
    options: Option<Dictionary<'_>>,
) -> Result<format::context::Input> {
    crate::init_ffmpeg().map_err(mux_error)?;
    let input = match (cancellation.cloned(), options) {
        (Some(token), Some(options)) => {
            format::input_with_interrupt_and_dictionary(path, move || token.is_cancelled(), options)
        }
        (None, Some(options)) => format::input_with_dictionary(path, options),
        (Some(token), None) => format::input_with_interrupt(path, move || token.is_cancelled()),
        (None, None) => format::input(path),
    };
    check_cancelled(cancellation)?;
    input.map_err(|error| Error::Decode(format!("open media {}: {error}", path.display())))
}

pub(super) fn validate_destination<'a>(
    destination: &Path,
    inputs: impl IntoIterator<Item = &'a Path>,
) -> Result<PathBuf> {
    let name = destination.file_name().ok_or_else(|| {
        Error::InvalidArgument("audio copy destination must have a file name".into())
    })?;
    let parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let destination = fs::canonicalize(parent)?.join(name);
    let metadata = match fs::symlink_metadata(&destination) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(destination),
        Err(error) => return Err(error.into()),
    };
    if !metadata.is_file() {
        return Err(Error::InvalidArgument(
            "audio copy destination must be a regular file, not a symlink".into(),
        ));
    }
    for input in inputs {
        if destination == input || same_file(&metadata, &fs::metadata(input)?) {
            return Err(Error::InvalidArgument(
                "audio copy destination must not alias an input".into(),
            ));
        }
    }
    if metadata.len() != 0 {
        return Err(Error::InvalidArgument(
            "an existing audio copy staging file must be empty".into(),
        ));
    }
    Ok(destination)
}

#[cfg(unix)]
pub(super) fn same_file(first: &fs::Metadata, second: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    first.dev() == second.dev() && first.ino() == second.ino()
}

#[cfg(not(unix))]
pub(super) fn same_file(_first: &fs::Metadata, _second: &fs::Metadata) -> bool {
    false
}

struct StreamMap {
    input_clock: Rational,
    output_clock: Rational,
    output_index: usize,
    last_dts: Option<i64>,
    has_priming: bool,
    aac_preroll_sample_rate: Option<i32>,
    seen_source_packet: bool,
}

struct PacketSource {
    input: format::context::Input,
    streams: Vec<Option<StreamMap>>,
    window: Option<AudioCopyWindow>,
}

impl PacketSource {
    fn map(
        input: format::context::Input,
        output: &mut format::context::Output,
        medium: media::Type,
        window: Option<AudioCopyWindow>,
        aac_preroll: bool,
    ) -> Result<Self> {
        let mut streams = Vec::with_capacity(input.streams().len());
        for stream in input.streams() {
            let parameters = stream.parameters();
            if parameters.medium() != medium {
                streams.push(None);
                continue;
            }
            let input_clock = positive_clock(stream.time_base())?;
            let mut mapped = output
                .add_stream(encoder::find(codec::Id::None))
                .map_err(mux_error)?;
            // Both parameter pointers belong to their live stream contexts. Reset only the
            // container-specific codec tag after copying the parameters into the new stream.
            let (has_priming, sample_rate) = unsafe {
                let native = &*parameters.as_ptr();
                (native.initial_padding > 0, native.sample_rate)
            };
            let aac_preroll_sample_rate =
                (aac_preroll && parameters.id() == codec::Id::AAC && sample_rate > 0)
                    .then_some(sample_rate);
            mapped.set_parameters(parameters);
            unsafe {
                (*mapped.parameters().as_mut_ptr()).codec_tag = 0;
                (*mapped.as_mut_ptr()).disposition = stream.disposition().bits();
            }
            mapped.set_metadata(stream.metadata().to_owned());
            mapped.set_time_base(input_clock);
            if medium == media::Type::Video {
                mapped.set_avg_frame_rate(stream.avg_frame_rate());
            }
            streams.push(Some(StreamMap {
                input_clock,
                output_clock: input_clock,
                output_index: mapped.index(),
                last_dts: None,
                has_priming,
                aac_preroll_sample_rate,
                seen_source_packet: false,
            }));
        }
        Ok(Self {
            input,
            streams,
            window,
        })
    }

    fn read_mux_time_bases(&mut self, output: &format::context::Output) -> Result<()> {
        for stream in self.streams.iter_mut().flatten() {
            let clock = output
                .stream(stream.output_index)
                .expect("mapped output stream initialized")
                .time_base();
            stream.output_clock = positive_clock(clock)?;
        }
        Ok(())
    }

    fn next(&mut self, cancellation: Option<&CancellationToken>) -> Result<Option<MappedPacket>> {
        loop {
            check_cancelled(cancellation)?;
            let mut packet = Packet::empty();
            match packet.read(&mut self.input) {
                Ok(()) => {}
                Err(ffmpeg_next::Error::Eof) => return Ok(None),
                Err(error) => {
                    check_cancelled(cancellation)?;
                    return Err(Error::Decode(format!("read encoded media packet: {error}")));
                }
            }
            let Some(stream) = self
                .streams
                .get_mut(packet.stream())
                .and_then(Option::as_mut)
            else {
                continue;
            };
            let pts = packet.pts().ok_or(Error::MissingFrameTimestamp)?;
            let dts = packet.dts().ok_or_else(|| {
                Error::InvalidArgument("encoded media packet has no decode timestamp".into())
            })?;
            let duration = packet.duration();
            let end = pts
                .checked_add(duration)
                .filter(|_| duration > 0)
                .ok_or_else(|| {
                    Error::InvalidArgument(
                        "encoded media packet requires a positive known duration".into(),
                    )
                })?;
            if let Some(window) = self.window {
                let first_packet = !stream.seen_source_packet;
                stream.seen_source_packet = true;
                if !window.contains(pts, end, stream.input_clock)
                    && !stream.keep_aac_preroll(&packet, window, pts, dts, end, first_packet)?
                {
                    continue;
                }
            }
            let shift = self.window.map_or(0, AudioCopyWindow::shift);
            let pts = project(pts, stream.input_clock, shift, stream.output_clock)?;
            let dts = project(dts, stream.input_clock, shift, stream.output_clock)?;
            let end = project(end, stream.input_clock, shift, stream.output_clock)?;
            let duration = end
                .checked_sub(pts)
                .filter(|duration| *duration > 0)
                .ok_or_else(|| {
                    Error::InvalidArgument(
                        "packet duration does not survive output time-base projection".into(),
                    )
                })?;
            if dts == i64::MIN || pts == i64::MIN || stream.last_dts.is_some_and(|last| dts <= last)
            {
                return Err(Error::InvalidArgument(
                    "encoded stream decode timestamps must remain strictly increasing".into(),
                ));
            }
            stream.last_dts = Some(dts);
            packet.set_pts(Some(pts));
            packet.set_dts(Some(dts));
            packet.set_duration(duration);
            packet.set_position(-1);
            packet.set_stream(stream.output_index);
            return Ok(Some(MappedPacket {
                packet,
                clock: PacketClock {
                    dts,
                    base: stream.output_clock,
                },
            }));
        }
    }
}

impl StreamMap {
    fn keep_aac_preroll(
        &self,
        packet: &Packet,
        window: AudioCopyWindow,
        pts: i64,
        dts: i64,
        end: i64,
        first_packet: bool,
    ) -> Result<bool> {
        let numerator = i128::from(self.input_clock.numerator());
        let denominator = i128::from(self.input_clock.denominator());
        let input_origin = i128::from(window.input_origin) * denominator;
        if i128::from(pts) * numerator * NANOS_PER_SECOND >= input_origin {
            return Ok(false);
        }
        if self.aac_preroll_sample_rate.is_some() && self.last_dts.is_some_and(|last| last < 0) {
            return Err(Error::InvalidArgument(
                "encoded audio copy found a pre-origin packet after retained audio".into(),
            ));
        }
        let sample_adjustment = packet
            .side_data()
            .find(|data| data.kind() == PacketSideData::SkipSamples);
        if self.last_dts.is_some() || (!self.has_priming && sample_adjustment.is_none()) {
            return Ok(false);
        }
        if let (Some(sample_rate), Some(adjustment)) =
            (self.aac_preroll_sample_rate, sample_adjustment)
            && first_packet
            && pts == dts
            && i128::from(end) * numerator * NANOS_PER_SECOND == input_origin
            && self.output_clock == Rational::new(1, sample_rate)
            && let [s0, s1, s2, s3, 0, 0, 0, 0, 0, 0] = adjustment.data()
        {
            let skipped = u32::from_le_bytes([*s0, *s1, *s2, *s3]);
            let packet_samples =
                i128::from(packet.duration()) * numerator * i128::from(sample_rate);
            if skipped > 0 && packet_samples == i128::from(skipped) * denominator {
                return Ok(true);
            }
        }
        Err(Error::InvalidArgument(
            "audio copy cannot preserve this leading packet carrying codec priming".into(),
        ))
    }
}

struct MappedPacket {
    packet: Packet,
    clock: PacketClock,
}

#[derive(Clone, Copy)]
struct PacketClock {
    dts: i64,
    base: Rational,
}

impl PacketClock {
    fn cmp(self, other: Self) -> Ordering {
        let left = i128::from(self.dts)
            * i128::from(self.base.numerator())
            * i128::from(other.base.denominator());
        let right = i128::from(other.dts)
            * i128::from(other.base.numerator())
            * i128::from(self.base.denominator());
        left.cmp(&right)
    }
}

pub(super) fn positive_clock(clock: Rational) -> Result<Rational> {
    if clock.numerator() <= 0 || clock.denominator() <= 0 {
        return Err(Error::InvalidArgument(
            "encoded stream has an invalid time base".into(),
        ));
    }
    Ok(clock)
}

pub(super) fn project(
    tick: i64,
    source: Rational,
    shift: i128,
    destination: Rational,
) -> Result<i64> {
    let numerator = (i128::from(tick) * i128::from(source.numerator()) * NANOS_PER_SECOND
        + shift * i128::from(source.denominator()))
    .checked_mul(i128::from(destination.denominator()))
    .ok_or_else(projection_overflow)?;
    let denominator =
        i128::from(source.denominator()) * NANOS_PER_SECOND * i128::from(destination.numerator());
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    let rounded = if remainder.abs() * 2 >= denominator {
        quotient + numerator.signum()
    } else {
        quotient
    };
    i64::try_from(rounded).map_err(|_| projection_overflow())
}

fn projection_overflow() -> Error {
    Error::InvalidArgument("encoded packet timestamp overflows the destination time base".into())
}

pub(super) fn check_cancelled(cancellation: Option<&CancellationToken>) -> Result<()> {
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(Error::Cancelled);
    }
    Ok(())
}

fn mux_error(error: ffmpeg_next::Error) -> Error {
    Error::WriterFailed(format!("audio copy mux: {error}"))
}
