use std::{
    collections::VecDeque,
    ffi::{CStr, CString},
    hash::{DefaultHasher, Hasher},
    io::{Read, Seek},
    path::Path,
    ptr,
};

use ffmpeg_next::{
    Dictionary, Packet, Rational, codec, ffi, format, frame, media,
    software::scaling::{context::Context as ScalingContext, flag::Flags},
    util::{color, error::EAGAIN},
};
use fluxen_core::{AlphaMode, CancellationToken, ColorMetadata, ColorSpace};

use crate::{
    Error, FrameEnvelope, FramePayload, FrameRate, FrameRateSpec, FrameStream, Input, PackedImage,
    PixelFormat, Result, error::decode_error,
};

/// A sequential decoder that normalizes media inputs into a requested packed pixel format.
pub struct FrameDecoder {
    input: format::context::Input,
    decoder: codec::decoder::Video,
    stream_index: usize,
    time_base: Rational,
    scaler: Option<ScalingContext>,
    target_format: ffmpeg_next::format::Pixel,
    decoded: frame::Video,
    rgba: frame::Video,
    pixel_format: PixelFormat,
    probed_color: Option<ColorMetadata>,
    frame_rate: Option<FrameRate>,
    source_end_pts_seconds: Option<f64>,
    next_index: u64,
    sent_eof: bool,
    local_bounds: Option<LocalFrameSize>,
    seek_candidate: bool,
    seek_invalid: bool,
    ordinal_index: Option<OrdinalIndex>,
    awaiting_packet_frame: bool,
    packet_identity: Option<PacketIdentity>,
}

const MAX_ORDINAL_CHECKPOINTS: usize = 1024;
const MIN_CHECKPOINT_DISTANCE: u64 = 16;
const MAX_REPLAY_PACKETS: u64 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PacketIdentity {
    pts: i64,
    position: isize,
    key: bool,
}

impl PacketIdentity {
    fn follows(self, previous: Self) -> bool {
        self.pts > previous.pts && self.position > previous.position
    }
}

#[derive(Clone, Copy)]
struct OrdinalCheckpoint {
    index: u64,
    packet: PacketIdentity,
    fingerprint: u64,
}

#[derive(Default)]
struct OrdinalIndex {
    checkpoints: VecDeque<OrdinalCheckpoint>,
    observed_through: Option<u64>,
    last_packet: Option<PacketIdentity>,
}

impl OrdinalIndex {
    fn observe(&mut self, frame: &FrameEnvelope, packet: Option<PacketIdentity>) -> bool {
        let Some(packet) = packet else {
            return false;
        };
        if self
            .last_packet
            .is_some_and(|previous| !packet.follows(previous))
        {
            return false;
        }
        self.last_packet = Some(packet);
        if self
            .observed_through
            .is_some_and(|previous| frame.index <= previous)
        {
            return self
                .checkpoints
                .iter()
                .find(|checkpoint| checkpoint.index == frame.index)
                .is_none_or(|checkpoint| checkpoint.matches(frame, packet));
        }
        self.observed_through = Some(frame.index);
        if packet.key
            && self
                .checkpoints
                .back()
                .is_none_or(|last| frame.index - last.index >= MIN_CHECKPOINT_DISTANCE)
        {
            let Some(fingerprint) = frame_fingerprint(frame) else {
                return false;
            };
            if self.checkpoints.len() == MAX_ORDINAL_CHECKPOINTS {
                self.checkpoints.pop_front();
            }
            self.checkpoints.push_back(OrdinalCheckpoint {
                index: frame.index,
                packet,
                fingerprint,
            });
        }
        true
    }

    fn anchor(&self, ordinal: u64) -> Option<OrdinalCheckpoint> {
        if ordinal > self.observed_through? {
            return None;
        }
        self.checkpoints
            .iter()
            .rev()
            .find(|checkpoint| {
                checkpoint.index <= ordinal && ordinal - checkpoint.index < MAX_REPLAY_PACKETS
            })
            .copied()
    }
}

impl OrdinalCheckpoint {
    fn matches(self, frame: &FrameEnvelope, packet: PacketIdentity) -> bool {
        packet == self.packet && frame_fingerprint(frame) == Some(self.fingerprint)
    }
}

fn frame_fingerprint(frame: &FrameEnvelope) -> Option<u64> {
    let packed = frame.packed().ok()?;
    let mut hash = DefaultHasher::new();
    hash.write_u32(packed.width);
    hash.write_u32(packed.height);
    hash.write(&packed.pixels);
    Some(hash.finish())
}

/// Decodes exactly one packed RGBA8 frame from a still image path.
///
/// The returned envelope owns its pixels and preserves the ordinary media decoder's presentation
/// timestamp and color metadata. The reader verifies that the stream ends after one frame.
/// Cancellation is checked between native calls. Eligible local PNGs can skip stream discovery,
/// with the ordinary decoder used when the shortcut is unavailable or cannot verify a still.
pub fn read_still_rgba8(
    path: impl AsRef<Path>,
    cancellation: Option<&CancellationToken>,
) -> Result<FrameEnvelope> {
    check_still_cancellation(cancellation)?;
    let path = path.as_ref();
    let native_path = path
        .to_str()
        .and_then(|path| CString::new(path).ok())
        .ok_or_else(|| Error::InvalidArgument(format!("invalid still image path: {path:?}")))?;

    if path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("png"))
        && path.is_file()
        && let Some(decoder) = open_png_without_stream_info(&native_path)
    {
        match read_single_frame(decoder, path, cancellation) {
            Ok(frame) => return Ok(frame),
            Err(Error::Cancelled) => return Err(Error::Cancelled),
            Err(_) => {}
        }
    }

    check_still_cancellation(cancellation)?;
    let decoder = FrameDecoder::open(Input::video(path))?;
    read_single_frame(decoder, path, cancellation)
}

fn check_still_cancellation(cancellation: Option<&CancellationToken>) -> Result<()> {
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(Error::Cancelled);
    }
    Ok(())
}

fn read_single_frame(
    mut decoder: FrameDecoder,
    path: &Path,
    cancellation: Option<&CancellationToken>,
) -> Result<FrameEnvelope> {
    let mut next = || {
        check_still_cancellation(cancellation)?;
        decoder.next_envelope()
    };
    let frame = next()?.ok_or_else(|| {
        Error::InvalidArgument(format!("still image contains no frame: {path:?}"))
    })?;
    if next()?.is_some() {
        return Err(Error::InvalidArgument(format!(
            "still source contains multiple frames: {path:?}"
        )));
    }
    check_still_cancellation(cancellation)?;
    Ok(frame)
}

fn open_png_without_stream_info(path: &CStr) -> Option<FrameDecoder> {
    crate::init_ffmpeg().ok()?;
    let mut input = ptr::null_mut();
    // SAFETY: The C string is live for the call. FFmpeg opens a new input because the
    // context, explicit demuxer and dictionary are all null.
    let result = unsafe {
        ffmpeg_next::ffi::avformat_open_input(
            &mut input,
            path.as_ptr(),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    if result < 0 || input.is_null() {
        return None;
    }
    // SAFETY: The successful call transferred ownership of a live input context.
    let input = unsafe { format::context::Input::wrap(input) };
    if input.format().name() != "png_pipe" || input.streams().count() != 1 {
        return None;
    }
    let parameters = input.stream(0)?.parameters();
    if parameters.medium() != media::Type::Video || parameters.id() != codec::Id::PNG {
        return None;
    }
    FrameDecoder::from_input(input, Some(PixelFormat::Rgba8), None, false, false, None).ok()
}

fn color_metadata(
    space: color::Space,
    primaries: color::Primaries,
    transfer: color::TransferCharacteristic,
) -> ColorMetadata {
    let tagged_rec2020 = primaries == color::Primaries::BT2020
        && transfer == color::TransferCharacteristic::BT2020_10;
    ColorMetadata {
        color_space: match space {
            color::Space::BT2020NCL | color::Space::BT2020CL => ColorSpace::Rec2020,
            color::Space::RGB if tagged_rec2020 => ColorSpace::Rec2020,
            color::Space::BT709 => ColorSpace::Rec709,
            _ => ColorSpace::Srgb,
        },
        alpha_mode: AlphaMode::Straight,
    }
}

#[derive(Clone, Copy)]
struct LocalFrameSize {
    width: u32,
    height: u32,
}

impl LocalFrameSize {
    fn check(self, width: u32, height: u32) -> Result<()> {
        if (width, height) != (self.width, self.height) {
            return Err(Error::InvalidArgument(format!(
                "FFV1 frame size changed from {}x{} to {width}x{height}",
                self.width, self.height
            )));
        }
        Ok(())
    }
}

unsafe extern "C" fn deny_secondary_open(
    _format: *mut ffi::AVFormatContext,
    _io: *mut *mut ffi::AVIOContext,
    _url: *const std::ffi::c_char,
    _flags: std::ffi::c_int,
    _options: *mut *mut ffi::AVDictionary,
) -> std::ffi::c_int {
    ffi::AVERROR(ffmpeg_next::util::error::EACCES)
}

fn local_matroska_input(
    path: &Path,
    max_file_bytes: Option<u64>,
) -> Result<format::context::Input> {
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mkv"))
    {
        return Err(Error::InvalidArgument("expected a local .mkv file".into()));
    }
    if !path.metadata()?.is_file() {
        return Err(Error::InvalidArgument("expected a regular file".into()));
    }
    let mut file = std::fs::File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(Error::InvalidArgument("expected a regular file".into()));
    }
    if let Some(limit) = max_file_bytes {
        if metadata.len() > limit {
            let bound = if limit.is_multiple_of(1 << 30) {
                format!("{} GiB", limit >> 30)
            } else {
                format!("{limit} bytes")
            };
            return Err(Error::InvalidArgument(format!(
                "expected a Matroska file up to {bound}"
            )));
        }
        let mut header = [0; 4];
        file.read_exact(&mut header)?;
        if header != [0x1a, 0x45, 0xdf, 0xa3] {
            return Err(Error::InvalidArgument(
                "expected a Matroska EBML header".into(),
            ));
        }
        file.rewind()?;
    }
    let mut stream = format::context::StreamIo::from_read_seek(file).map_err(decode_error)?;
    let mut options = Dictionary::new();
    options.set("protocol_whitelist", "file");

    // SAFETY: The static demuxer name is NUL-terminated. Both native pointers are
    // checked before use. CUSTOM_IO leaves the borrowed AVIOContext with stream.
    // Failed open frees the format context. On success the wrapper closes the
    // input before dropping stream. Reclaim any unused dictionary on both paths.
    unsafe {
        let demuxer = ffi::av_find_input_format(c"matroska".as_ptr());
        if demuxer.is_null() {
            return Err(decode_error("Matroska demuxer unavailable"));
        }
        let mut input = ffi::avformat_alloc_context();
        if input.is_null() {
            return Err(decode_error("cannot allocate Matroska input"));
        }
        (*input).pb = stream.as_mut_ptr();
        (*input).flags |= ffi::AVFMT_FLAG_CUSTOM_IO;
        (*input).io_open = Some(deny_secondary_open);
        let mut options = options.disown();
        let status = ffi::avformat_open_input(&mut input, ptr::null(), demuxer, &mut options);
        drop(Dictionary::own(options));
        if status < 0 {
            return Err(decode_error(ffmpeg_next::Error::from(status)));
        }
        if input.is_null() {
            return Err(decode_error("missing Matroska input context"));
        }
        Ok(format::context::Input::wrap_with_custom_io(input, stream))
    }
}

impl FrameDecoder {
    /// Opens a trusted local `.mkv` containing a single FFV1 video track for sequential RGBA8 reads.
    ///
    /// The caller selects a stable regular file. Only that file is provided to the Matroska
    /// demuxer and secondary opens are denied. Width and height limits are inclusive and
    /// must be positive. The decoder rejects a change in frame size before RGBA conversion.
    /// The native pixel budget allows padded storage rounded up to 64 by 32 boundaries.
    /// These limits do not bound file size, duration, decoder overhead or processing time.
    pub fn open_local_ffv1(
        path: impl AsRef<Path>,
        max_width: u32,
        max_height: u32,
    ) -> Result<Self> {
        Self::open_local_ffv1_with_limit(path.as_ref(), max_width, max_height, None)
    }

    pub(super) fn open_local_ffv1_with_limit(
        path: &Path,
        max_width: u32,
        max_height: u32,
        max_file_bytes: Option<u64>,
    ) -> Result<Self> {
        if max_width == 0
            || max_height == 0
            || max_height > i32::MAX as u32
            || max_width > i32::MAX as u32 / 4
            || u64::from(max_width) * u64::from(max_height) > isize::MAX as u64 / 4
        {
            return Err(Error::InvalidArgument(
                "invalid FFV1 dimension limits".into(),
            ));
        }
        crate::init_ffmpeg().map_err(decode_error)?;
        let input = local_matroska_input(path, max_file_bytes)?;
        if input.streams().count() != 1
            || !input.stream(0).is_some_and(|stream| {
                let parameters = stream.parameters();
                parameters.medium() == media::Type::Video && parameters.id() == codec::Id::FFV1
            })
        {
            return Err(Error::InvalidArgument(
                "expected one FFV1 video track".into(),
            ));
        }
        Self::from_input(
            input,
            Some(PixelFormat::Rgba8),
            None,
            false,
            false,
            Some((max_width, max_height)),
        )
    }

    /// Opens a MotionForge input for sequential decoding.
    pub fn open(source: Input) -> Result<Self> {
        Self::open_with_format(source, PixelFormat::Rgba8)
    }

    /// Opens a MotionForge input and selects a packed format from the decoded source format.
    pub fn open_auto(source: Input) -> Result<Self> {
        Self::open_with_requested_format(source, None)
    }

    /// Opens a MotionForge input and converts frames to `pixel_format`.
    pub fn open_with_format(source: Input, pixel_format: PixelFormat) -> Result<Self> {
        Self::open_with_requested_format(source, Some(pixel_format))
    }

    fn open_with_requested_format(
        source: Input,
        requested_pixel_format: Option<PixelFormat>,
    ) -> Result<Self> {
        crate::init_ffmpeg().map_err(decode_error)?;

        let sequence_frame_rate = match &source {
            Input::Sequence { frame_rate, .. } => match frame_rate {
                FrameRateSpec::Constant(frame_rate) => Some(*frame_rate),
                FrameRateSpec::Auto => None,
            },
            Input::Video { .. } => None,
        };
        let local_regular_file = matches!(
            &source,
            Input::Video { path } if std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file())
        );
        let input = match source {
            Input::Video { path } => format::input(&path).map_err(decode_error)?,
            Input::Sequence {
                pattern,
                frame_rate,
                start_number,
            } => open_sequence(pattern, frame_rate, start_number)?,
        };
        Self::from_input(
            input,
            requested_pixel_format,
            sequence_frame_rate,
            local_regular_file,
            true,
            None,
        )
    }

    fn from_input(
        input: format::context::Input,
        requested_pixel_format: Option<PixelFormat>,
        sequence_frame_rate: Option<FrameRate>,
        local_regular_file: bool,
        has_stream_info: bool,
        local_limits: Option<(u32, u32)>,
    ) -> Result<Self> {
        let stream = input
            .streams()
            .best(media::Type::Video)
            .ok_or_else(|| decode_error(ffmpeg_next::Error::StreamNotFound))?;
        let stream_index = stream.index();
        let time_base = stream.time_base();
        let frame_rate = sequence_frame_rate.or_else(|| stream_frame_rate(&stream));
        let stream_start_time = stream.start_time();
        let source_end_pts_seconds = source_end_pts_seconds(
            (stream_start_time != i64::MIN).then_some(stream_start_time),
            stream.duration(),
            time_base,
            input.duration(),
            input.streams().count() == 1,
        );
        let mut context =
            codec::context::Context::from_parameters(stream.parameters()).map_err(decode_error)?;
        let local_bounds = if let Some((max_width, max_height)) = local_limits {
            // SAFETY: The unopened codec context is exclusively owned here. Its dimensions
            // come from the selected track. Set max_pixels before handing it to the decoder.
            let (width, height) = unsafe {
                let native = &mut *context.as_mut_ptr();
                // FFV1 checks padded storage too. Visible dimensions are checked separately.
                native.max_pixels = i64::from(max_width.next_multiple_of(64))
                    * i64::from(max_height.next_multiple_of(32));
                (native.width, native.height)
            };
            if width <= 0 || height <= 0 || width as u32 > max_width || height as u32 > max_height {
                return Err(Error::InvalidArgument(format!(
                    "FFV1 size {width}x{height} is outside 1..={max_width} by 1..={max_height}"
                )));
            }
            Some(LocalFrameSize {
                width: width as u32,
                height: height as u32,
            })
        } else {
            None
        };
        let decoder = context.decoder().video().map_err(decode_error)?;
        let pixel_format =
            requested_pixel_format.unwrap_or_else(|| choose_auto_format(decoder.format()));
        let seek_candidate = local_regular_file
            && input.streams().count() == 1
            && decoder.id() == codec::Id::FFV1
            && input
                .format()
                .name()
                .split(',')
                .any(|name| name == "matroska");
        let probed_color = has_stream_info.then(|| {
            color_metadata(
                decoder.color_space(),
                decoder.color_primaries(),
                decoder.color_transfer_characteristic(),
            )
        });
        let target_format = ffmpeg_pixel_format(pixel_format)?;

        Ok(Self {
            input,
            decoder,
            stream_index,
            time_base,
            scaler: None,
            target_format,
            decoded: frame::Video::empty(),
            rgba: frame::Video::empty(),
            pixel_format,
            probed_color,
            frame_rate,
            source_end_pts_seconds,
            next_index: 0,
            sent_eof: false,
            local_bounds,
            seek_candidate,
            seek_invalid: false,
            ordinal_index: None,
            awaiting_packet_frame: false,
            packet_identity: None,
        })
    }

    pub(super) fn enable_video_ordinal_index(&mut self) -> bool {
        if self.seek_invalid {
            return false;
        }
        if self.ordinal_index.is_some() {
            return true;
        }
        if !self.seek_candidate || self.next_index != 0 || self.sent_eof {
            return false;
        }
        // Inspect the live native input's seek capability without retaining its I/O pointer.
        let native_seekable = unsafe {
            let io = (*self.input.as_ptr()).pb;
            !io.is_null() && ((*io).seekable & ffmpeg_next::ffi::AVIO_SEEKABLE_NORMAL) != 0
        };
        if !native_seekable {
            return false;
        }
        let Some(stream) = self.input.stream(self.stream_index) else {
            return false;
        };
        let Ok(mut context) = codec::context::Context::from_parameters(stream.parameters()) else {
            return false;
        };
        // FFV1 consumes one packet for each decoded frame. Disable frame threading for
        // the index so a receive can be paired with the packet actually sent to it.
        context.set_threading(codec::threading::Config::count(1));
        let Ok(decoder) = context.decoder().video() else {
            return false;
        };
        if decoder.format() != self.decoder.format()
            || decoder.width() != self.decoder.width()
            || decoder.height() != self.decoder.height()
        {
            return false;
        }
        self.decoder = decoder;
        self.ordinal_index = Some(OrdinalIndex::default());
        true
    }

    pub(super) fn try_seek_observed_frame(
        &mut self,
        ordinal: u64,
    ) -> Result<Option<(FrameEnvelope, u64)>> {
        if self.seek_invalid {
            return Err(seek_requires_reopen());
        }
        let Some(anchor) = self
            .ordinal_index
            .as_ref()
            .and_then(|index| index.anchor(ordinal))
        else {
            return Ok(None);
        };
        let Some(microseconds) = absolute_microseconds(anchor.packet.pts, self.time_base) else {
            return Ok(None);
        };
        self.seek_invalid = true;
        self.input
            .seek(microseconds, ..microseconds)
            .map_err(decode_error)?;
        self.decoder.flush();
        self.sent_eof = false;
        self.awaiting_packet_frame = false;
        self.packet_identity = None;
        self.next_index = 0;

        let mut packet_budget = MAX_REPLAY_PACKETS;
        let mut replayed = 0;
        let mut previous_packet: Option<PacketIdentity> = None;
        let mut ordinal_is_known = false;
        while replayed < MAX_REPLAY_PACKETS {
            let Some((mut frame, Some(packet))) =
                self.decode_next(true, Some(&mut packet_budget))?
            else {
                return Ok(None);
            };
            replayed += 1;
            if previous_packet.is_some_and(|previous| !packet.follows(previous)) {
                return Ok(None);
            }
            previous_packet = Some(packet);
            if !ordinal_is_known {
                if packet.pts < anchor.packet.pts && packet.position < anchor.packet.position {
                    continue;
                }
                if !anchor.matches(&frame, packet) {
                    return Ok(None);
                }
                frame.index = anchor.index;
                self.next_index = anchor
                    .index
                    .checked_add(1)
                    .ok_or_else(|| decode_error("indexed frame ordinal overflow"))?;
                ordinal_is_known = true;
            }

            if let Some(checkpoint) = self.ordinal_index.as_ref().and_then(|index| {
                index
                    .checkpoints
                    .iter()
                    .find(|checkpoint| checkpoint.index == frame.index)
            }) && !checkpoint.matches(&frame, packet)
            {
                return Ok(None);
            }
            if frame.index == ordinal {
                if let Some(index) = &mut self.ordinal_index {
                    index.last_packet = Some(packet);
                }
                self.seek_invalid = false;
                return Ok(Some((frame, replayed)));
            }
        }
        Ok(None)
    }

    fn decode_next(
        &mut self,
        tracked: bool,
        mut packet_budget: Option<&mut u64>,
    ) -> Result<Option<(FrameEnvelope, Option<PacketIdentity>)>> {
        loop {
            match self.decoder.receive_frame(&mut self.decoded) {
                Ok(()) => {
                    self.awaiting_packet_frame = false;
                    if let Some(size) = self.local_bounds {
                        size.check(self.decoded.width(), self.decoded.height())?;
                        if self.decoded.is_corrupt() {
                            return Err(decode_error("FFV1 frame is marked corrupt"));
                        }
                    } else if self.probed_color.is_none() && self.decoded.is_corrupt() {
                        return Err(decode_error("PNG frame is marked corrupt"));
                    }
                    let packet = self.packet_identity.take().filter(|packet| {
                        self.decoded.timestamp() == Some(packet.pts)
                            && !self.decoded.is_corrupt()
                            && packet.key == self.decoded.is_key()
                    });
                    if self.scaler.is_none() {
                        let source = self.decoded.format();
                        let width = self.decoded.width();
                        let height = self.decoded.height();
                        if source == ffmpeg_next::format::Pixel::None {
                            return Err(decode_error("decoded frame has no pixel format"));
                        }
                        if width == 0 || height == 0 {
                            return Err(crate::Error::InvalidFrameDimensions { width, height });
                        }
                        self.scaler = Some(
                            ScalingContext::get(
                                source,
                                width,
                                height,
                                self.target_format,
                                width,
                                height,
                                Flags::BILINEAR,
                            )
                            .map_err(decode_error)?,
                        );
                    }
                    let frame = make_frame(
                        self.scaler
                            .as_mut()
                            .expect("decoded frame has configured scaling"),
                        &self.decoded,
                        &mut self.rgba,
                        self.time_base,
                        self.pixel_format,
                        self.probed_color.unwrap_or_else(|| {
                            color_metadata(
                                self.decoded.color_space(),
                                self.decoded.color_primaries(),
                                self.decoded.color_transfer_characteristic(),
                            )
                        }),
                        &mut self.next_index,
                    )?;
                    return Ok(Some((frame, packet)));
                }
                Err(ffmpeg_next::Error::Eof) => return Ok(None),
                Err(ffmpeg_next::Error::Other { errno }) if errno == EAGAIN => {
                    if self.sent_eof {
                        return Err(decode_error(
                            "decoder requested input after its EOF was sent",
                        ));
                    }
                    let packet = if tracked || self.probed_color.is_none() {
                        self.read_native_packet(packet_budget.as_deref_mut())?
                    } else {
                        self.input.packets().find_map(|(stream, packet)| {
                            (stream.index() == self.stream_index).then_some(packet)
                        })
                    };
                    if let Some(packet) = packet {
                        if tracked {
                            self.packet_identity = if !self.awaiting_packet_frame
                                && packet.position() >= 0
                                && !packet.is_corrupt()
                            {
                                packet.pts().map(|pts| PacketIdentity {
                                    pts,
                                    position: packet.position(),
                                    key: packet.is_key(),
                                })
                            } else {
                                None
                            };
                            self.awaiting_packet_frame = true;
                        }
                        self.decoder.send_packet(&packet).map_err(decode_error)?;
                    } else {
                        self.decoder.send_eof().map_err(decode_error)?;
                        self.sent_eof = true;
                    }
                }
                Err(error) => return Err(decode_error(error)),
            }
        }
    }

    fn read_native_packet(&mut self, mut budget: Option<&mut u64>) -> Result<Option<Packet>> {
        loop {
            if let Some(remaining) = budget.as_deref_mut() {
                if *remaining == 0 {
                    return Err(decode_error(
                        "indexed frame replay exceeded its native packet budget",
                    ));
                }
                *remaining -= 1;
            }
            let mut packet = Packet::empty();
            match packet.read(&mut self.input) {
                Ok(()) if packet.stream() == self.stream_index => return Ok(Some(packet)),
                Ok(()) => {}
                Err(ffmpeg_next::Error::Eof) => return Ok(None),
                Err(error) => return Err(decode_error(error)),
            }
        }
    }
}

fn seek_requires_reopen() -> crate::Error {
    decode_error("indexed seek did not verify the decoder position; reopen the source to continue")
}

fn absolute_microseconds(pts: i64, time_base: Rational) -> Option<i64> {
    let denominator = i128::from(time_base.denominator());
    let numerator = i128::from(pts) * i128::from(time_base.numerator()) * 1_000_000;
    if time_base.numerator() <= 0 || denominator <= 0 || numerator % denominator != 0 {
        return None;
    }
    i64::try_from(numerator / denominator).ok()
}

fn stream_frame_rate(stream: &format::stream::Stream<'_>) -> Option<FrameRate> {
    [stream.avg_frame_rate(), stream.rate()]
        .into_iter()
        .find_map(|rate| FrameRate::new(rate.numerator() as u32, rate.denominator() as u32).ok())
}

fn source_end_pts_seconds(
    stream_start_time: Option<i64>,
    stream_duration: i64,
    time_base: Rational,
    format_duration_microseconds: i64,
    container_has_only_video_stream: bool,
) -> Option<f64> {
    let end_pts_seconds = if stream_duration > 0 {
        stream_start_time.unwrap_or(0) as f64 * f64::from(time_base)
            + stream_duration as f64 * f64::from(time_base)
    } else if container_has_only_video_stream && format_duration_microseconds > 0 {
        format_duration_microseconds as f64 / 1_000_000.0
    } else {
        return None;
    };
    end_pts_seconds.is_finite().then_some(end_pts_seconds)
}

fn decoded_pts_seconds(timestamp: Option<i64>, time_base: Rational) -> Result<f64> {
    let timestamp = timestamp.ok_or(crate::Error::MissingFrameTimestamp)?;
    let pts_seconds = timestamp as f64 * f64::from(time_base);
    if !pts_seconds.is_finite() {
        return Err(crate::Error::InvalidFrameTimestamp);
    }
    Ok(pts_seconds)
}

fn choose_auto_format(source_format: ffmpeg_next::format::Pixel) -> PixelFormat {
    let name = source_format
        .descriptor()
        .map(|descriptor| descriptor.name())
        .unwrap_or_default();
    let high_precision = [
        "9", "10", "12", "14", "16", "f16", "f32", "float", "48", "64",
    ]
    .iter()
    .any(|marker| name.contains(marker));

    if high_precision {
        PixelFormat::Rgba16Float
    } else {
        PixelFormat::Rgba8
    }
}

impl FrameStream for FrameDecoder {
    fn next_envelope(&mut self) -> Result<Option<FrameEnvelope>> {
        if self.seek_invalid {
            return Err(seek_requires_reopen());
        }
        let tracked = self.ordinal_index.is_some();
        let Some((frame, packet)) = self.decode_next(tracked, None)? else {
            return Ok(None);
        };
        if let Some(index) = &mut self.ordinal_index
            && !index.observe(&frame, packet)
        {
            self.ordinal_index = None;
        }
        Ok(Some(frame))
    }

    fn frame_rate(&self) -> Option<FrameRate> {
        self.frame_rate
    }

    fn source_end_pts_seconds(&self) -> Option<f64> {
        self.source_end_pts_seconds
    }
}

fn open_sequence(
    pattern: std::path::PathBuf,
    frame_rate: FrameRateSpec,
    start_number: u32,
) -> Result<format::context::Input> {
    let mut options = Dictionary::new();
    if let FrameRateSpec::Constant(frame_rate) = frame_rate {
        let frame_rate = Rational::new(
            frame_rate.numerator() as i32,
            frame_rate.denominator() as i32,
        );
        options.set("framerate", &frame_rate.to_string());
    }
    options.set("start_number", &start_number.to_string());
    format::input_with_dictionary(&pattern, options).map_err(decode_error)
}

fn make_frame(
    scaler: &mut ScalingContext,
    decoded: &frame::Video,
    rgba: &mut frame::Video,
    time_base: Rational,
    pixel_format: PixelFormat,
    color: ColorMetadata,
    next_index: &mut u64,
) -> Result<FrameEnvelope> {
    scaler.run(decoded, rgba).map_err(decode_error)?;

    let width = rgba.width();
    let height = rgba.height();
    let scaler_bytes_per_pixel = scaler_bytes_per_pixel(pixel_format);
    let row_bytes = width as usize * scaler_bytes_per_pixel;
    let stride = rgba.stride(0);
    let source = rgba.data(0);
    let mut scaler_pixels = Vec::with_capacity(row_bytes * height as usize);

    for row in source.chunks(stride).take(height as usize) {
        scaler_pixels.extend_from_slice(&row[..row_bytes]);
    }

    let index = *next_index;
    let pts_seconds = decoded_pts_seconds(decoded.timestamp(), time_base)?;
    let packed = PackedImage {
        width,
        height,
        pixel_format,
        color,
        pixels: convert_pixels(scaler_pixels, pixel_format),
    };
    *next_index += 1;
    FrameEnvelope::new(index, pts_seconds, FramePayload::Packed(packed))
}

fn ffmpeg_pixel_format(pixel_format: PixelFormat) -> Result<ffmpeg_next::format::Pixel> {
    Ok(match pixel_format {
        PixelFormat::Rgba8 => ffmpeg_next::format::Pixel::RGBA,
        PixelFormat::Rgba16 => ffmpeg_next::format::Pixel::RGBA64LE,
        PixelFormat::Rgba16Float => ffmpeg_next::format::Pixel::RGBAF16LE,
        PixelFormat::Rgba32Float => ffmpeg_next::format::Pixel::RGBAF32LE,
        PixelFormat::R16Float | PixelFormat::R32Float => {
            return Err(crate::Error::UnsupportedDecoderPixelFormat {
                actual: pixel_format,
            });
        }
    })
}

fn scaler_bytes_per_pixel(pixel_format: PixelFormat) -> usize {
    match pixel_format {
        PixelFormat::Rgba8 => 4,
        PixelFormat::Rgba16 | PixelFormat::Rgba16Float => 8,
        PixelFormat::Rgba32Float => 16,
        PixelFormat::R16Float | PixelFormat::R32Float => {
            unreachable!("scalar formats are rejected before frame decoding")
        }
    }
}

fn convert_pixels(pixels: Vec<u8>, pixel_format: PixelFormat) -> Vec<u8> {
    match pixel_format {
        PixelFormat::Rgba8 | PixelFormat::Rgba16 | PixelFormat::Rgba16Float => pixels,
        PixelFormat::Rgba32Float => pixels,
        PixelFormat::R16Float | PixelFormat::R32Float => {
            unreachable!("scalar formats are rejected before frame decoding")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_ffv1_caps_native_pixels_and_rejects_secondary_io() {
        let path = std::env::temp_dir().join(format!("fluxen-limits-{}.mkv", std::process::id()));
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=size=16x16:rate=25",
                "-frames:v",
                "1",
                "-c:v",
                "ffv1",
            ])
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success());
        let mut decoder = FrameDecoder::open_local_ffv1(&path, 64, 32).unwrap();
        assert!(!decoder.enable_video_ordinal_index());
        // SAFETY: Both contexts remain owned by the live decoder. The installed
        // callback is the local denial handler and does not dereference arguments.
        unsafe {
            assert_eq!((*decoder.decoder.as_ptr()).max_pixels, 64 * 32);
            let input = decoder.input.as_mut_ptr();
            let deny = (*input).io_open.expect("secondary IO is forbidden");
            assert!(std::ptr::fn_addr_eq(
                deny,
                deny_secondary_open as unsafe extern "C" fn(_, _, _, _, _) -> _
            ));
            let mut context = ptr::null_mut();
            assert!(deny(input, &mut context, c"unused".as_ptr(), 0, ptr::null_mut()) < 0);
            assert!(context.is_null());
        }
        let bounds = decoder.local_bounds.unwrap();
        assert!(bounds.check(65, 1).is_err());
        assert!(bounds.check(1, 33).is_err());
        assert!(bounds.check(0, 1).is_err());
        assert!(decoder.next_envelope().unwrap().is_some());
        assert!(decoder.next_envelope().unwrap().is_none());
        drop(decoder);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn preserves_native_float_sample_bytes() {
        let half_pixels = [0x00, 0x3c, 0x00, 0x3c];
        assert_eq!(
            convert_pixels(half_pixels.to_vec(), PixelFormat::Rgba16Float),
            half_pixels
        );

        let float_pixels = 1.5f32.to_le_bytes().repeat(4);
        assert_eq!(
            convert_pixels(float_pixels.clone(), PixelFormat::Rgba32Float),
            float_pixels
        );
    }

    #[test]
    fn selects_matching_ffmpeg_storage_formats() {
        assert_eq!(
            ffmpeg_pixel_format(PixelFormat::Rgba16Float).unwrap(),
            ffmpeg_next::format::Pixel::RGBAF16LE
        );
        assert_eq!(
            ffmpeg_pixel_format(PixelFormat::Rgba32Float).unwrap(),
            ffmpeg_next::format::Pixel::RGBAF32LE
        );
        assert_eq!(scaler_bytes_per_pixel(PixelFormat::Rgba32Float), 16);
    }

    #[test]
    fn scalar_graph_formats_are_rejected_by_media_decode() {
        assert!(matches!(
            ffmpeg_pixel_format(PixelFormat::R16Float),
            Err(crate::Error::UnsupportedDecoderPixelFormat {
                actual: PixelFormat::R16Float
            })
        ));
        assert!(matches!(
            ffmpeg_pixel_format(PixelFormat::R32Float),
            Err(crate::Error::UnsupportedDecoderPixelFormat {
                actual: PixelFormat::R32Float
            })
        ));
    }

    #[test]
    fn decoded_pts_requires_a_present_finite_timestamp() {
        assert!(matches!(
            decoded_pts_seconds(None, Rational::new(1, 25)),
            Err(crate::Error::MissingFrameTimestamp)
        ));
        assert_eq!(
            decoded_pts_seconds(Some(75), Rational::new(1, 25)).unwrap(),
            3.0
        );
    }

    #[test]
    fn source_end_prefers_stream_duration_and_falls_back_to_container_duration() {
        let time_base = Rational::new(1, 1000);
        assert_eq!(
            source_end_pts_seconds(Some(250), 1000, time_base, 9_000_000, true),
            Some(1.25)
        );
        assert_eq!(
            source_end_pts_seconds(Some(250), 0, time_base, 1_250_000, true),
            Some(1.25)
        );
        assert_eq!(
            source_end_pts_seconds(Some(250), 0, time_base, 1_250_000, false),
            None
        );
        assert_eq!(source_end_pts_seconds(None, 0, time_base, 0, true), None);
    }
}
