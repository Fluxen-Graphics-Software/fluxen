use std::{
    fs::{self, OpenOptions},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use fluxen::CancellationToken;
use fluxen::io::{
    Error, FrameEnvelope, FrameRate, FrameSink, FrameWriter, Output, VideoCodec, VideoPacketWriter,
};

use crate::artifact_file::{
    create_temporary_directory, create_temporary_directory_with, rename_directory_exclusive,
};

static STAGING_COUNTER: AtomicU64 = AtomicU64::new(0);

enum StagedTarget {
    File {
        temporary: PathBuf,
        final_path: PathBuf,
    },
    Directory {
        temporary: PathBuf,
        final_path: PathBuf,
    },
    SharedSequence {
        temporary: PathBuf,
        final_directory: PathBuf,
    },
}

impl StagedTarget {
    fn paths(&self) -> (&Path, &Path) {
        match self {
            Self::File {
                temporary,
                final_path,
            }
            | Self::Directory {
                temporary,
                final_path,
            } => (temporary, final_path),
            Self::SharedSequence {
                temporary,
                final_directory,
            } => (temporary, final_directory),
        }
    }
}

struct TimedOutput {
    writer: VideoPacketWriter,
    pending: Option<FrameEnvelope>,
    end_seconds: Option<f64>,
}

/// Writes graph output to an optional staging location and publishes it only after finalization.
pub(crate) struct RunOutput {
    writer_output: Output,
    writer: Option<FrameWriter>,
    timed: Option<TimedOutput>,
    staged_target: Option<StagedTarget>,
    wrote_frame: bool,
    encode_for_audio_copy: bool,
    sequence_ordinal: Option<u64>,
}

impl RunOutput {
    pub(crate) fn preflight(output: &Output) -> Result<(), Error> {
        match output {
            Output::Video { path, .. }
            | Output::VideoVfr { path, .. }
            | Output::Image { path, .. } => {
                if path.is_dir() {
                    return Err(Error::InvalidArgument(
                        "file output path is an existing directory".into(),
                    ));
                }
                if path.extension().is_none() {
                    return Err(Error::InvalidArgument(
                        "file output path must include an extension".into(),
                    ));
                }
                if let Output::Image { path, format } = output
                    && !path
                        .extension()
                        .and_then(std::ffi::OsStr::to_str)
                        .is_some_and(|extension| extension.eq_ignore_ascii_case(format.extension()))
                {
                    return Err(Error::InvalidArgument(format!(
                        "still-image format {format:?} requires a .{} extension",
                        format.extension()
                    )));
                }
                if matches!(output, Output::Image { .. }) && path.exists() {
                    return Err(Error::InvalidArgument(format!(
                        "still-image output destination {} already exists",
                        path.display()
                    )));
                }
            }
            Output::Sequence { pattern, .. } => {
                let final_directory = pattern.parent().unwrap_or_else(|| Path::new("."));
                if final_directory.exists() {
                    return Err(Error::InvalidArgument(
                        "sequence output directory already exists".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn direct(output: Output) -> Self {
        Self::new(output, None)
    }

    fn new(output: Output, staged_target: Option<StagedTarget>) -> Self {
        Self {
            writer_output: output,
            writer: None,
            timed: None,
            staged_target,
            wrote_frame: false,
            encode_for_audio_copy: false,
            sequence_ordinal: None,
        }
    }

    /// Checks the destination shape for publication into a shared sequence directory.
    pub(crate) fn preflight_shared_sequence(
        pattern: &Path,
    ) -> Result<(&Path, &std::ffi::OsStr), Error> {
        if !cfg!(unix) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "shared sequence publication requires filesystem entry identity support",
            )
            .into());
        }
        let final_directory = pattern
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if final_directory.to_string_lossy().contains('%') {
            return Err(Error::InvalidArgument(
                "shared sequence output requires the frame placeholder in the file name".into(),
            ));
        }
        let file_name = pattern.file_name().ok_or_else(|| {
            Error::InvalidArgument("sequence output pattern has no file name".into())
        })?;
        match fs::metadata(final_directory) {
            Ok(metadata) if !metadata.is_dir() => {
                return Err(Error::InvalidArgument(format!(
                    "sequence output parent {} is not a directory",
                    final_directory.display()
                )));
            }
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(error.into()),
            _ => {}
        }
        Ok((final_directory, file_name))
    }

    /// Stages numbered leaves for a directory that may also contain unrelated files.
    pub(crate) fn shared_sequence(mut output: Output) -> Result<Self, Error> {
        let Output::Sequence { pattern, .. } = &mut output else {
            return Err(Error::InvalidArgument(
                "shared sequence staging requires a numbered output".into(),
            ));
        };
        let (final_directory, file_name) = Self::preflight_shared_sequence(pattern)?;
        let final_directory = final_directory.to_path_buf();
        fs::create_dir_all(&final_directory)?;
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = fs::DirBuilder::new();
            builder.mode(0o700);
            builder
        };
        #[cfg(not(unix))]
        let builder = fs::DirBuilder::new();
        let temporary = create_temporary_directory_with(
            &final_directory,
            std::ffi::OsStr::new("frames"),
            &builder,
        )?;
        *pattern = temporary.join(file_name);
        Ok(Self::new(
            output,
            Some(StagedTarget::SharedSequence {
                temporary,
                final_directory,
            }),
        ))
    }

    pub(crate) fn staged(output: Output) -> Result<Self, Error> {
        Self::preflight(&output)?;
        let (writer_output, staged_target) = match output {
            Output::Video {
                path,
                frame_rate,
                codec,
            } => {
                let temporary = create_temporary_file(&path)?;
                (
                    Output::Video {
                        path: temporary.clone(),
                        frame_rate,
                        codec,
                    },
                    StagedTarget::File {
                        temporary,
                        final_path: path,
                    },
                )
            }
            Output::VideoVfr { path, codec } => {
                let temporary = create_temporary_file(&path)?;
                (
                    Output::VideoVfr {
                        path: temporary.clone(),
                        codec,
                    },
                    StagedTarget::File {
                        temporary,
                        final_path: path,
                    },
                )
            }
            Output::Image { path, format } => {
                let temporary = create_temporary_file(&path)?;
                (
                    Output::Image {
                        path: temporary.clone(),
                        format,
                    },
                    StagedTarget::File {
                        temporary,
                        final_path: path,
                    },
                )
            }
            Output::Sequence {
                pattern,
                format,
                frame_rate,
                start_number,
            } => {
                let final_directory = pattern.parent().unwrap_or_else(|| Path::new("."));
                if final_directory.exists() {
                    return Err(Error::InvalidArgument(format!(
                        "sequence output directory {} already exists",
                        final_directory.display()
                    )));
                }
                let parent = final_directory.parent().unwrap_or_else(|| Path::new("."));
                fs::create_dir_all(parent)?;
                let name = final_directory.file_name().ok_or_else(|| {
                    Error::InvalidArgument("sequence output path has no directory name".into())
                })?;
                let temporary = create_temporary_directory(parent, name).map_err(|error| {
                    if error.kind() == std::io::ErrorKind::AlreadyExists {
                        Error::InvalidArgument(error.to_string())
                    } else {
                        error.into()
                    }
                })?;
                let file_name = pattern.file_name().ok_or_else(|| {
                    Error::InvalidArgument("sequence output pattern has no file name".into())
                })?;
                (
                    Output::Sequence {
                        pattern: temporary.join(file_name),
                        format,
                        frame_rate,
                        start_number,
                    },
                    StagedTarget::Directory {
                        temporary,
                        final_path: final_directory.to_path_buf(),
                    },
                )
            }
        };

        Ok(Self::new(writer_output, Some(staged_target)))
    }

    /// Stages a timed FFV1 video whose final frame closes at the absolute end timestamp.
    pub(crate) fn staged_timed(output: Output, end_seconds: f64) -> Result<Self, Error> {
        let mut output = Self::staged_timed_with_deferred_end(output)?;
        output.set_timed_end(end_seconds)?;
        Ok(output)
    }

    /// Stages timed video whose last packet endpoint will come from a source lookahead.
    pub(crate) fn staged_timed_with_deferred_end(output: Output) -> Result<Self, Error> {
        if !matches!(
            output,
            Output::VideoVfr {
                codec: VideoCodec::Auto | VideoCodec::Ffv1,
                ..
            }
        ) {
            return Err(Error::InvalidArgument(
                "timed graph output requires an FFV1 Matroska video destination".into(),
            ));
        }
        let mut output = Self::staged(output)?;
        let Output::VideoVfr { path, .. } = &output.writer_output else {
            unreachable!("timed output was preflighted as video")
        };
        output.timed = Some(TimedOutput {
            writer: VideoPacketWriter::open_timed_ffv1(path, FrameRate::new(25, 1)?)?,
            pending: None,
            end_seconds: None,
        });
        Ok(output)
    }

    pub(crate) fn set_timed_end(&mut self, end_seconds: f64) -> Result<(), Error> {
        if let Some(timed) = &mut self.timed {
            if !end_seconds.is_finite() || end_seconds <= 0.0 {
                return Err(Error::InvalidArgument(
                    "timed graph output requires a finite positive video end timestamp".into(),
                ));
            }
            timed.end_seconds = Some(end_seconds);
        }
        Ok(())
    }

    pub(crate) fn use_sequence_ordinal_clock(&mut self) {
        if matches!(self.writer_output, Output::Sequence { .. }) {
            self.sequence_ordinal = Some(0);
        }
    }

    /// Stages CFR video for a later packet-level audio copy.
    pub(crate) fn staged_for_audio_copy(output: Output) -> Result<Self, Error> {
        let mut output = Self::staged(output)?;
        output.encode_for_audio_copy = true;
        Ok(output)
    }

    /// Validates a staged output and refuses any existing destination entry.
    pub(crate) fn preflight_new_destination(output: &Output) -> Result<(), Error> {
        Self::preflight(output)?;
        let path = output_destination(output);
        match fs::symlink_metadata(path) {
            Ok(_) => Err(Error::InvalidArgument(format!(
                "output destination {} already exists",
                path.display()
            ))),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    pub(crate) fn write(&mut self, envelope: &FrameEnvelope) -> Result<(), Error> {
        if self.timed.is_some() {
            return Err(Error::InvalidArgument(
                "timed video output requires an owned frame".into(),
            ));
        }
        if self.writer.is_none() {
            let output = self.writer_output.clone();
            self.writer = Some(if self.encode_for_audio_copy {
                FrameWriter::open_for_audio_copy(output)?
            } else {
                FrameWriter::open(output)?
            });
        }
        self.writer
            .as_mut()
            .expect("writer was initialized")
            .write_envelope(envelope)?;
        self.wrote_frame = true;
        Ok(())
    }

    /// Writes a regular frame or retains it until the next timed frame supplies its end.
    pub(crate) fn write_owned(&mut self, mut frame: FrameEnvelope) -> Result<(), Error> {
        let Some(timed) = &mut self.timed else {
            if let (Some(ordinal), Output::Sequence { frame_rate, .. }) =
                (self.sequence_ordinal, &self.writer_output)
            {
                // Numbered PNGs carry only order, but the image writer requires a uniform clock.
                let period =
                    f64::from(frame_rate.denominator()) / f64::from(frame_rate.numerator());
                frame.pts_seconds = ordinal as f64 * period;
                self.write(&frame)?;
                self.sequence_ordinal = Some(ordinal.checked_add(1).ok_or_else(|| {
                    Error::InvalidArgument("output sequence ordinal overflowed".into())
                })?);
                return Ok(());
            }
            return self.write(&frame);
        };
        if !frame.pts_seconds.is_finite()
            || frame.pts_seconds < 0.0
            || timed
                .end_seconds
                .is_some_and(|end| frame.pts_seconds >= end)
        {
            return Err(Error::InvalidArgument(format!(
                "timed frame PTS {} is outside the video interval ending at {:?}",
                frame.pts_seconds, timed.end_seconds
            )));
        }
        if let Some(previous) = &timed.pending {
            timed
                .writer
                .write_envelope_with_end(previous, frame.pts_seconds)?;
        }
        timed.pending = Some(frame);
        Ok(())
    }

    pub(crate) fn finish_and_publish(&mut self) -> Result<(), Error> {
        self.finish_and_publish_with(FrameWriter::finish)
    }

    /// Finishes the video stage and adds encoded audio before publishing the destination.
    pub(crate) fn finish_and_publish_audio(
        &mut self,
        source: &Path,
        window: fluxen::io::AudioCopyWindow,
        cancellation: Option<&CancellationToken>,
    ) -> Result<(), Error> {
        self.finish_writer_with(FrameWriter::finish)?;
        self.stage_audio(source, window, cancellation)?;
        self.publish()?;
        Ok(())
    }

    /// Adds the encoded audio stream to an already finalized private video stage.
    pub(crate) fn stage_audio(
        &mut self,
        source: &Path,
        window: fluxen::io::AudioCopyWindow,
        cancellation: Option<&CancellationToken>,
    ) -> Result<(), Error> {
        self.stage_muxed_audio(cancellation, |video, muxed| {
            fluxen::io::copy_video_audio_with_cancellation(
                video,
                source,
                muxed,
                window,
                cancellation,
            )
        })
    }

    /// Finishes the video stage and adds a bounded equal-gain audio mix before publication.
    pub(crate) fn finish_and_publish_mixed_audio(
        &mut self,
        sources: &[PathBuf],
        window: fluxen::io::AudioCopyWindow,
        cancellation: Option<&CancellationToken>,
    ) -> Result<(), Error> {
        self.finish_writer_with(FrameWriter::finish)?;
        self.stage_mixed_audio(sources, window, cancellation)?;
        self.publish()?;
        Ok(())
    }

    /// Mixes the selected sources into an already finalized private video stage.
    pub(crate) fn stage_mixed_audio(
        &mut self,
        sources: &[PathBuf],
        window: fluxen::io::AudioCopyWindow,
        cancellation: Option<&CancellationToken>,
    ) -> Result<(), Error> {
        self.stage_muxed_audio(cancellation, |video, muxed| {
            fluxen::io::mix_video_audio(video, sources, muxed, window, cancellation)
        })
    }

    fn stage_muxed_audio(
        &mut self,
        cancellation: Option<&CancellationToken>,
        mux: impl FnOnce(&Path, &Path) -> Result<(), Error>,
    ) -> Result<(), Error> {
        check_cancellation(cancellation)?;
        let Some(StagedTarget::File { temporary, .. }) = &self.staged_target else {
            return Err(Error::InvalidArgument(
                "audio copy requires a staged video file".into(),
            ));
        };
        let muxed = create_temporary_file(temporary)?;
        let result: Result<(), Error> = (|| {
            mux(temporary, &muxed)?;
            check_cancellation(cancellation)?;
            fs::rename(&muxed, temporary)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&muxed);
        }
        result?;
        check_cancellation(cancellation)
    }

    fn finish_and_publish_with(
        &mut self,
        finish: impl FnOnce(FrameWriter) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.finish_writer_with(finish)?;
        if self.staged_target.is_some() {
            self.publish()?;
        }
        Ok(())
    }

    fn finish_writer_with(
        &mut self,
        finish: impl FnOnce(FrameWriter) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if let Some(mut timed) = self.timed.take() {
            let frame = timed.pending.take().ok_or_else(|| {
                Error::InvalidArgument("graph execution produced no output frames".into())
            })?;
            let end_seconds = timed.end_seconds.ok_or_else(|| {
                Error::InvalidArgument("timed output has no final endpoint".into())
            })?;
            timed.writer.write_envelope_with_end(&frame, end_seconds)?;
            return timed.writer.finish();
        }
        if let Some(writer) = self.writer.take() {
            finish(writer)?;
        }
        if !self.wrote_frame {
            return Err(Error::InvalidArgument(
                "graph execution produced no output frames".into(),
            ));
        }
        Ok(())
    }

    fn publish(&mut self) -> Result<(), Error> {
        if let Some(StagedTarget::SharedSequence {
            temporary,
            final_directory,
        }) = &self.staged_target
        {
            publish_shared_sequence(temporary, final_directory)?;
            let stage = temporary.clone();
            if let Err(error) = self.remove_stage() {
                eprintln!(
                    "could not clean sequence stage {} ({error})",
                    stage.display()
                );
            }
            return Ok(());
        }
        let published = self.publish_exclusive()?;
        if let Err(error) = self.remove_stage() {
            if let Err(rollback) = published.rollback() {
                return Err(Error::WriterFailed(format!(
                    "stage cleanup failed ({error}); rollback failed for {} ({rollback})",
                    published.path.display()
                )));
            }
            return Err(error.into());
        }
        Ok(())
    }

    fn publish_exclusive(&mut self) -> Result<PublishedTarget, Error> {
        let target = self
            .staged_target
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("output is not staged for publication".into()))?;
        let (temporary, final_path) = target.paths();
        let original = fs::File::open(temporary)?;
        let path = final_path.to_path_buf();
        match target {
            StagedTarget::File { .. } => fs::hard_link(temporary, final_path)?,
            StagedTarget::Directory { .. } => {
                rename_directory_exclusive(temporary, final_path)?;
                self.staged_target = None;
            }
            StagedTarget::SharedSequence { .. } => {
                return Err(Error::InvalidArgument(
                    "shared sequence staging requires leaf publication".into(),
                ));
            }
        }
        Ok(PublishedTarget { path, original })
    }

    fn is_video(&self) -> bool {
        matches!(
            self.writer_output,
            Output::Video { .. } | Output::VideoVfr { .. }
        )
    }

    fn remove_stage(&mut self) -> std::io::Result<()> {
        let Some(target) = &self.staged_target else {
            return Ok(());
        };
        let (temporary, _) = target.paths();
        let removed = match target {
            StagedTarget::File { .. } => fs::remove_file(temporary),
            StagedTarget::Directory { .. } | StagedTarget::SharedSequence { .. } => {
                fs::remove_dir_all(temporary)
            }
        };
        match removed {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        self.staged_target = None;
        Ok(())
    }
}

fn publish_shared_sequence(temporary: &Path, final_directory: &Path) -> Result<(), Error> {
    let mut names = fs::read_dir(temporary)?
        .map(|entry| entry.map(|entry| entry.file_name()))
        .collect::<std::io::Result<Vec<_>>>()?;
    if names.is_empty() {
        return Err(Error::WriterFailed(
            "sequence stage contains no frames".into(),
        ));
    }
    names.sort_unstable();
    let mut published = Vec::with_capacity(names.len());
    let result = names.into_iter().try_for_each(|name| {
        let staged = temporary.join(&name);
        let final_path = final_directory.join(name);
        let original = staged.symlink_metadata()?;
        if !original.is_file() {
            return Err(Error::InvalidArgument(
                "sequence stage contains a non-file entry".into(),
            ));
        }
        match fs::hard_link(staged, &final_path) {
            Ok(()) => published.push((final_path, original)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                return Err(Error::InvalidArgument(format!(
                    "sequence frame destination {} already exists",
                    final_path.display()
                )));
            }
            Err(error) => return Err(error.into()),
        }
        Ok(())
    });
    if let Err(error) = result {
        let mut failures = Vec::new();
        for (path, original) in published.into_iter().rev() {
            if let Err(rollback) = remove_published_file(&path, &original) {
                failures.push(format!("{} ({rollback})", path.display()));
            }
        }
        if failures.is_empty() {
            return Err(error);
        }
        return Err(Error::WriterFailed(format!(
            "sequence publication failed ({error}); rollback failed for {}",
            failures.join(", ")
        )));
    }
    Ok(())
}

fn remove_published_file(path: &Path, original: &fs::Metadata) -> std::io::Result<()> {
    match path.symlink_metadata() {
        Ok(current) if is_same_entry(&current, original) => fs::remove_file(path),
        Ok(_) => Err(std::io::Error::other("published frame changed ownership")),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

/// Stages a set of outputs and rolls back already-published members on a later rename failure.
pub(crate) struct RunOutputGroup {
    outputs: Vec<RunOutput>,
}

impl RunOutputGroup {
    pub(crate) fn preflight(outputs: &[Output]) -> Result<(), Error> {
        Self::destinations(outputs).map(|_| ())
    }

    fn destinations(outputs: &[Output]) -> Result<Vec<PathBuf>, Error> {
        if outputs.len() < 2 {
            return Err(Error::InvalidArgument(
                "a staged output group requires at least two destinations".into(),
            ));
        }
        if !cfg!(unix) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "grouped publication requires filesystem entry identity support",
            )
            .into());
        }
        let mut destinations = Vec::<PathBuf>::with_capacity(outputs.len());
        for output in outputs {
            RunOutput::preflight_new_destination(output)?;
            if !cfg!(any(target_os = "linux", target_vendor = "apple"))
                && matches!(output, Output::Sequence { .. })
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Unsupported,
                    "this platform does not support exclusive publication of a sequence directory",
                )
                .into());
            }
            let destination = output_destination(output);
            let normalized = normalize_path(destination)?;
            if destinations.iter().any(|existing| {
                existing.starts_with(&normalized) || normalized.starts_with(existing)
            }) {
                return Err(Error::InvalidArgument(format!(
                    "multi-output destination {} overlaps another output path",
                    destination.display()
                )));
            }
            destinations.push(normalized);
        }
        Ok(destinations)
    }

    #[cfg(test)]
    fn staged(outputs: Vec<Output>) -> Result<Self, Error> {
        Self::staged_for_graph(outputs, None, false)
    }

    pub(crate) fn staged_for_graph(
        outputs: Vec<Output>,
        timed_end: Option<f64>,
        with_audio: bool,
    ) -> Result<Self, Error> {
        let destinations = Self::destinations(&outputs)?;
        let timed = outputs
            .iter()
            .any(|output| matches!(output, Output::VideoVfr { .. }));
        let outputs = outputs
            .into_iter()
            .zip(destinations)
            .map(|(mut output, destination)| {
                match &mut output {
                    Output::Video { path, .. }
                    | Output::VideoVfr { path, .. }
                    | Output::Image { path, .. } => *path = destination,
                    Output::Sequence { pattern, .. } => {
                        let file_name = pattern.file_name().ok_or_else(|| {
                            Error::InvalidArgument(
                                "sequence output pattern has no file name".into(),
                            )
                        })?;
                        *pattern = destination.join(file_name);
                    }
                }
                match output {
                    Output::VideoVfr { .. } => match timed_end {
                        Some(end) => RunOutput::staged_timed(output, end),
                        None => RunOutput::staged_timed_with_deferred_end(output),
                    },
                    Output::Video { .. } if with_audio => RunOutput::staged_for_audio_copy(output),
                    _ => RunOutput::staged(output),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut group = Self { outputs };
        if timed {
            group.use_sequence_ordinal_clock();
        }
        Ok(group)
    }

    pub(crate) fn set_timed_end(&mut self, end_seconds: f64) -> Result<(), Error> {
        for output in &mut self.outputs {
            output.set_timed_end(end_seconds)?;
        }
        Ok(())
    }

    pub(crate) fn use_sequence_ordinal_clock(&mut self) {
        for output in &mut self.outputs {
            output.use_sequence_ordinal_clock();
        }
    }

    pub(crate) fn write(&mut self, index: usize, envelope: &FrameEnvelope) -> Result<(), Error> {
        self.outputs
            .get_mut(index)
            .ok_or_else(|| Error::InvalidArgument("mapped output index is invalid".into()))?
            .write(envelope)
    }

    pub(crate) fn write_owned(
        &mut self,
        index: usize,
        envelope: FrameEnvelope,
    ) -> Result<(), Error> {
        self.outputs
            .get_mut(index)
            .ok_or_else(|| Error::InvalidArgument("mapped output index is invalid".into()))?
            .write_owned(envelope)
    }

    pub(crate) fn finish_and_publish(
        &mut self,
        cancellation: Option<&CancellationToken>,
        stage_audio: impl FnMut(&mut RunOutput) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.finish_and_publish_with(cancellation, stage_audio, RunOutput::publish_exclusive)
    }

    fn finish_and_publish_with(
        &mut self,
        cancellation: Option<&CancellationToken>,
        mut stage_audio: impl FnMut(&mut RunOutput) -> Result<(), Error>,
        mut publish: impl FnMut(&mut RunOutput) -> Result<PublishedTarget, Error>,
    ) -> Result<(), Error> {
        for output in &mut self.outputs {
            check_cancellation(cancellation)?;
            output.finish_writer_with(FrameWriter::finish)?;
        }
        for output in self.outputs.iter_mut().filter(|output| output.is_video()) {
            check_cancellation(cancellation)?;
            stage_audio(output)?;
        }
        let mut published = Vec::with_capacity(self.outputs.len());
        let result: Result<(), Error> = (|| {
            for output in &mut self.outputs {
                check_cancellation(cancellation)?;
                published.push(publish(output)?);
            }
            check_cancellation(cancellation)?;
            for output in &mut self.outputs {
                output.remove_stage()?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            let mut failures = Vec::new();
            for target in published.into_iter().rev() {
                if let Err(rollback) = target.rollback() {
                    failures.push(format!("{} ({rollback})", target.path.display()));
                }
            }
            if failures.is_empty() {
                return Err(error);
            }
            return Err(Error::WriterFailed(format!(
                "publication failed ({error}); rollback failed for {}",
                failures.join(", ")
            )));
        }
        Ok(())
    }
}

pub(crate) struct PublishedTarget {
    path: PathBuf,
    original: fs::File,
}

impl PublishedTarget {
    pub(crate) fn new(path: PathBuf, original: fs::File) -> Self {
        Self { path, original }
    }

    pub(crate) fn rollback(&self) -> std::io::Result<()> {
        let current = match fs::symlink_metadata(&self.path) {
            Ok(current) => current,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error),
        };
        if !is_same_entry(&current, &self.original.metadata()?) {
            return Err(std::io::Error::other("published path changed ownership"));
        }
        if current.is_dir() {
            fs::remove_dir_all(&self.path)
        } else {
            fs::remove_file(&self.path)
        }
    }
}

#[cfg(unix)]
fn is_same_entry(current: &fs::Metadata, original: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    current.dev() == original.dev() && current.ino() == original.ino()
}

#[cfg(not(unix))]
fn is_same_entry(_current: &fs::Metadata, _original: &fs::Metadata) -> bool {
    false
}

fn output_destination(output: &Output) -> &Path {
    match output {
        Output::Video { path, .. } | Output::VideoVfr { path, .. } | Output::Image { path, .. } => {
            path
        }
        Output::Sequence { pattern, .. } => pattern.parent().unwrap_or_else(|| Path::new(".")),
    }
}

pub(crate) fn normalize_path(path: &Path) -> Result<PathBuf, Error> {
    let path = std::env::current_dir()?.join(path);
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            std::path::Component::Normal(name) => {
                normalized.push(name);
                match normalized.canonicalize() {
                    Ok(resolved) => normalized = resolved,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error.into()),
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    Ok(normalized)
}

fn check_cancellation(cancellation: Option<&CancellationToken>) -> Result<(), Error> {
    if cancellation.is_some_and(CancellationToken::is_cancelled) {
        return Err(Error::Cancelled);
    }
    Ok(())
}

impl Drop for RunOutput {
    fn drop(&mut self) {
        drop(self.timed.take());
        if let Some(writer) = self.writer.take() {
            let _ = writer.finish();
        }
        let _ = self.remove_stage();
    }
}

fn create_temporary_file(destination: &Path) -> Result<PathBuf, Error> {
    let parent = destination.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let stem = destination
        .file_stem()
        .ok_or_else(|| Error::InvalidArgument("video output path has no file name".into()))?;
    let extension = destination.extension().ok_or_else(|| {
        Error::InvalidArgument("video output path must include a container extension".into())
    })?;
    for _ in 0..100 {
        let id = STAGING_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut name = std::ffi::OsString::from(".");
        name.push(stem);
        name.push(format!(".mforge-{}-{id}.", std::process::id()));
        name.push(extension);
        let candidate = parent.join(name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                drop(file);
                return Ok(candidate);
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    }
    Err(Error::InvalidArgument(
        "could not allocate a unique video staging file".into(),
    ))
}

#[cfg(test)]
mod tests {
    use std::{
        path::Path,
        sync::atomic::{AtomicU64, Ordering},
    };

    use fluxen::io::{
        Error, FrameEnvelope, FrameRate, Output, PackedImage, SequenceFormat, VideoCodec,
    };
    use fluxen::prelude::{AlphaMode, ColorMetadata, ColorSpace};

    use super::{RunOutput, RunOutputGroup};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn test_path(name: &str) -> std::path::PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "motionforge-run-output-{name}-{}-{id}",
            std::process::id()
        ))
    }

    fn sequence_output(target: &Path) -> Output {
        Output::Sequence {
            pattern: target.join("frame-%06d.png"),
            format: SequenceFormat::Png,
            frame_rate: FrameRate::new(25, 1).unwrap(),
            start_number: 1,
        }
    }

    fn test_envelope() -> FrameEnvelope {
        FrameEnvelope::new(
            0,
            0.0,
            crate::FramePayload::Packed(
                PackedImage::rgba8(
                    2,
                    2,
                    [255, 0, 0, 255].repeat(4),
                    ColorMetadata {
                        color_space: ColorSpace::Srgb,
                        alpha_mode: AlphaMode::Straight,
                    },
                )
                .unwrap(),
            ),
        )
        .unwrap()
    }

    #[test]
    fn timed_video_finish_error_discards_written_stage_and_preserves_destination() {
        let directory = test_path("timed-video-failed-finish");
        std::fs::create_dir_all(&directory).unwrap();
        let target = directory.join("existing.mkv");
        std::fs::write(&target, b"previous destination").unwrap();

        let output = Output::VideoVfr {
            path: target.clone(),
            codec: VideoCodec::Ffv1,
        };
        {
            let mut run = RunOutput::staged_timed(output, 0.1205).unwrap();
            run.write_owned(test_envelope()).unwrap();
            let mut second = test_envelope();
            second.index = 1;
            second.pts_seconds = 0.04;
            run.write_owned(second).unwrap();
            assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 2);
            assert!(
                run.finish_and_publish().is_err(),
                "off-grid final end must be rejected"
            );
        }
        assert_eq!(std::fs::read(&target).unwrap(), b"previous destination");
        assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 1);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn staged_sequence_rejects_an_existing_destination_without_mutating_it() {
        let target = test_path("existing-sequence");
        std::fs::create_dir_all(&target).unwrap();
        let sentinel = target.join("keep.txt");
        std::fs::write(&sentinel, b"preserve").unwrap();
        let output = Output::Sequence {
            pattern: target.join("frame-%06d.png"),
            format: SequenceFormat::Png,
            frame_rate: FrameRate::new(25, 1).unwrap(),
            start_number: 1,
        };

        let result = RunOutput::staged(output);

        assert!(result.is_err());
        assert_eq!(std::fs::read(&sentinel).unwrap(), b"preserve");
        std::fs::remove_dir_all(target).unwrap();
    }

    #[test]
    fn dropping_unpublished_sequence_output_removes_its_staging_directory() {
        let parent = test_path("new-sequence");
        std::fs::create_dir(&parent).unwrap();
        let target = parent.join("frames");
        let output = Output::Sequence {
            pattern: target.join("frame-%06d.png"),
            format: SequenceFormat::Png,
            frame_rate: FrameRate::new(25, 1).unwrap(),
            start_number: 1,
        };

        let staged = RunOutput::staged(output).unwrap();
        let temporary = match staged.staged_target.as_ref().unwrap() {
            super::StagedTarget::Directory { temporary, .. } => temporary.clone(),
            _ => panic!("sequence output must use a directory staging target"),
        };
        assert!(temporary.is_dir());
        drop(staged);

        assert!(!temporary.exists());
        assert!(!target.exists());
        std::fs::remove_dir(parent).expect("only the test's empty parent should remain");
    }

    #[test]
    fn staged_video_keeps_container_extension_and_cleans_the_temporary_file() {
        let target = test_path("render.mp4");
        let output = Output::Video {
            path: target.clone(),
            frame_rate: FrameRate::new(25, 1).unwrap(),
            codec: VideoCodec::Auto,
        };
        let staged = RunOutput::staged(output).unwrap();
        let temporary = match staged.staged_target.as_ref().unwrap() {
            super::StagedTarget::File { temporary, .. } => temporary.clone(),
            _ => panic!("video output must use a file staging target"),
        };
        assert_eq!(temporary.extension(), target.extension());
        assert_eq!(temporary.parent(), target.parent());
        assert!(temporary.exists());
        drop(staged);
        assert!(!temporary.exists());
    }

    #[test]
    fn staged_cfr_video_preserves_destination_created_before_publication() {
        let directory = test_path("cfr-video-publication-race");
        std::fs::create_dir(&directory).unwrap();
        let target = directory.join("render.mkv");
        let output = Output::Video {
            path: target.clone(),
            frame_rate: FrameRate::new(25, 1).unwrap(),
            codec: VideoCodec::Ffv1,
        };

        assert!(!target.exists());
        let mut staged = RunOutput::staged(output).unwrap();
        let temporary = match staged.staged_target.as_ref().unwrap() {
            super::StagedTarget::File { temporary, .. } => temporary.clone(),
            _ => panic!("CFR video output must use a file stage"),
        };
        staged.write(&test_envelope()).unwrap();
        assert!(temporary.is_file());
        assert!(!target.exists(), "the writer must use its private stage");

        let previous = b"competing publisher's exact bytes\0\xff";
        std::fs::write(&target, previous).unwrap();
        let result = staged.finish_and_publish();
        drop(staged);
        let published = std::fs::read(&target).unwrap();
        let stage_exists = temporary.exists();
        std::fs::remove_dir_all(&directory).unwrap();

        assert!(
            published == previous,
            "competing destination bytes changed: expected {} bytes, read {} bytes",
            previous.len(),
            published.len()
        );
        assert!(
            matches!(&result, Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::AlreadyExists),
            "final publication must report the competing entry: {result:?}"
        );
        assert!(!stage_exists, "failed publication must clean its stage");
    }

    #[test]
    fn dropping_unpublished_video_preserves_an_existing_destination() {
        let target = test_path("preserved.mp4");
        std::fs::write(&target, b"previous output").unwrap();
        let output = Output::Video {
            path: target.clone(),
            frame_rate: FrameRate::new(25, 1).unwrap(),
            codec: VideoCodec::Auto,
        };

        let staged = RunOutput::staged(output).unwrap();
        let temporary = match staged.staged_target.as_ref().unwrap() {
            super::StagedTarget::File { temporary, .. } => temporary.clone(),
            _ => panic!("video output must use a file staging target"),
        };
        drop(staged);

        assert_eq!(std::fs::read(&target).unwrap(), b"previous output");
        assert!(!temporary.exists());
        std::fs::remove_file(target).unwrap();
    }

    #[test]
    fn finalization_error_preserves_existing_video_and_removes_staging_file() {
        let target = std::env::temp_dir().join(format!(
            "motionforge-finalization-failure-{}.mkv",
            std::process::id()
        ));
        std::fs::write(&target, b"previous output").unwrap();
        let output = Output::Video {
            path: target.clone(),
            frame_rate: FrameRate::new(25, 1).unwrap(),
            codec: VideoCodec::Ffv1,
        };
        let mut staged = RunOutput::staged(output).unwrap();
        let temporary = match staged.staged_target.as_ref().unwrap() {
            super::StagedTarget::File { temporary, .. } => temporary.clone(),
            _ => panic!("video output must use a file staging target"),
        };
        let pixels = [255, 0, 0, 255].repeat(4);
        let envelope = FrameEnvelope::new(
            0,
            0.0,
            crate::FramePayload::Packed(
                PackedImage::rgba8(
                    2,
                    2,
                    pixels,
                    ColorMetadata {
                        color_space: ColorSpace::Srgb,
                        alpha_mode: AlphaMode::Straight,
                    },
                )
                .unwrap(),
            ),
        )
        .unwrap();
        staged.write(&envelope).unwrap();

        let result = staged.finish_and_publish_with(|writer| {
            writer.finish()?;
            Err(Error::WriterFailed("injected finalization failure".into()))
        });

        assert!(result.is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"previous output");
        drop(staged);
        assert!(!temporary.exists());
        std::fs::remove_file(target).unwrap();
    }

    #[test]
    fn output_group_preflights_all_destinations_before_creating_staging_paths() {
        let first = test_path("group-preflight-first");
        let second = test_path("group-preflight-existing");
        std::fs::create_dir_all(&second).unwrap();
        let sentinel = second.join("keep.txt");
        std::fs::write(&sentinel, b"preserve").unwrap();

        let result =
            RunOutputGroup::staged(vec![sequence_output(&first), sequence_output(&second)]);

        assert!(result.is_err());
        assert!(!first.exists(), "preflight must not stage earlier outputs");
        assert_eq!(std::fs::read(&sentinel).unwrap(), b"preserve");
        std::fs::remove_dir_all(second).unwrap();
    }

    #[test]
    fn output_group_rejects_file_and_descendant_path_collisions_before_staging() {
        let video = test_path("group-overlap").with_extension("mp4");
        let sequence_directory = video.join("frames");
        let sequence = Output::Sequence {
            pattern: sequence_directory.join("frame-%06d.png"),
            format: SequenceFormat::Png,
            frame_rate: FrameRate::new(25, 1).unwrap(),
            start_number: 1,
        };

        let result = RunOutputGroup::staged(vec![
            Output::Video {
                path: video.clone(),
                frame_rate: FrameRate::new(25, 1).unwrap(),
                codec: VideoCodec::Auto,
            },
            sequence,
        ]);

        assert!(result.is_err(), "overlapping output paths must be rejected");
        assert!(
            !video.exists(),
            "preflight must not create a directory at the video destination"
        );
    }

    #[cfg(unix)]
    #[test]
    fn output_group_rejects_destinations_that_alias_through_directory_symlinks() {
        let real_parent = test_path("symlink-real-parent");
        let alias_parent = test_path("symlink-alias-parent");
        std::fs::create_dir_all(&real_parent).unwrap();
        std::os::unix::fs::symlink(&real_parent, &alias_parent).unwrap();
        let first = real_parent.join("frames");
        let second = alias_parent.join("frames");

        let result =
            RunOutputGroup::staged(vec![sequence_output(&first), sequence_output(&second)]);

        assert!(result.is_err(), "symlink aliases must collide");
        assert!(
            !first.exists(),
            "rejected outputs must not create destinations"
        );
        let entries = std::fs::read_dir(&real_parent).unwrap().count();
        assert_eq!(entries, 0, "rejected outputs must not create staging paths");
        assert!(std::fs::symlink_metadata(&alias_parent).is_ok());
        std::fs::remove_file(alias_parent).unwrap();
        std::fs::remove_dir(real_parent).unwrap();
    }

    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    #[test]
    fn output_group_rolls_back_prior_renames_when_a_later_publish_fails() {
        let first = test_path("group-rollback-first");
        let second = test_path("group-rollback-second");
        let mut group =
            RunOutputGroup::staged(vec![sequence_output(&first), sequence_output(&second)])
                .unwrap();
        let envelope = test_envelope();
        group.write(0, &envelope).unwrap();
        group.write(1, &envelope).unwrap();

        let mut publish_count = 0;
        let result = group.finish_and_publish_with(
            None,
            |_| Ok(()),
            |output| {
                publish_count += 1;
                if publish_count == 2 {
                    std::fs::create_dir(&second).unwrap();
                }
                output.publish_exclusive()
            },
        );

        assert!(result.is_err());
        assert!(
            !first.exists(),
            "first published output must be rolled back"
        );
        assert_eq!(
            std::fs::read_dir(&second).unwrap().count(),
            0,
            "the competing empty destination directory must survive"
        );
        drop(group);
        let parent = first.parent().unwrap();
        let prefix = format!(".{}.", first.file_name().unwrap().to_string_lossy());
        let leftovers = std::fs::read_dir(parent)
            .unwrap()
            .filter_map(Result::ok)
            .any(|entry| entry.file_name().to_string_lossy().starts_with(&prefix));
        assert!(!leftovers, "all staged output directories must be cleaned");
        std::fs::remove_dir(&second).unwrap();
    }

    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    #[test]
    fn output_group_attempts_all_rollbacks_after_a_published_path_changes_ownership() {
        let first = test_path("group-rollback-owned");
        let second = test_path("group-rollback-exchanged");
        let displaced = test_path("group-rollback-displaced");
        let third = test_path("group-rollback-trigger");
        let mut group = RunOutputGroup::staged(vec![
            sequence_output(&first),
            sequence_output(&second),
            sequence_output(&third),
        ])
        .unwrap();
        for index in 0..3 {
            group.write(index, &test_envelope()).unwrap();
        }
        let mut publish_count = 0;
        let result = group.finish_and_publish_with(
            None,
            |_| Ok(()),
            |output| {
                publish_count += 1;
                if publish_count == 3 {
                    std::fs::rename(&second, &displaced).unwrap();
                    std::fs::create_dir(&second).unwrap();
                    std::fs::write(second.join("sentinel"), b"new owner").unwrap();
                    return Err(Error::WriterFailed(
                        "injected third publication failure".into(),
                    ));
                }
                output.publish_exclusive()
            },
        );
        let error = result.unwrap_err().to_string();
        assert!(error.contains("changed ownership"), "{error}");
        assert!(
            !first.exists(),
            "rollback must continue after an earlier error"
        );
        assert!(!third.exists());
        assert_eq!(
            std::fs::read(second.join("sentinel")).unwrap(),
            b"new owner"
        );
        drop(group);
        std::fs::remove_dir_all(second).unwrap();
        std::fs::remove_dir_all(displaced).unwrap();
    }

    #[test]
    fn dropping_unpublished_output_group_cleans_every_staging_directory() {
        let first = test_path("group-drop-first");
        let second = test_path("group-drop-second");
        let group = RunOutputGroup::staged(vec![sequence_output(&first), sequence_output(&second)])
            .unwrap();
        let temporary = group
            .outputs
            .iter()
            .map(|output| match output.staged_target.as_ref().unwrap() {
                super::StagedTarget::Directory { temporary, .. } => temporary.clone(),
                _ => panic!("sequence group members must stage directories"),
            })
            .collect::<Vec<_>>();
        drop(group);

        assert!(temporary.iter().all(|path| !path.exists()));
        assert!(!first.exists());
        assert!(!second.exists());
    }
}
