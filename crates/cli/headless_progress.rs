//! Render status for terminal users and headless progress consumers.

use std::{
    io::{self, IsTerminal, Write},
    time::{Duration, Instant},
};

use clap::Args;
use serde::Serialize;

#[derive(Debug, Default, Args)]
pub(crate) struct ProgressOptions {
    /// Suppress render progress and keep diagnostics.
    #[arg(long, conflicts_with = "progress")]
    quiet: bool,
    /// Write progress events as JSON Lines to stderr, including when redirected.
    #[arg(long, value_parser = ["json"], value_name = "FORMAT")]
    progress: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RenderPhase {
    #[default]
    Preparing,
    Rendering,
    Draining,
    Publishing,
    Complete,
}

impl RenderPhase {
    fn label(self) -> &'static str {
        match self {
            Self::Preparing => "Preparing",
            Self::Rendering => "Rendering",
            Self::Draining => "Draining",
            Self::Publishing => "Publishing",
            Self::Complete => "Complete",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub(crate) struct RenderProgress {
    pub phase: RenderPhase,
    pub completed_frames: u64,
    pub total_frames: Option<u64>,
}

enum ProgressMode {
    Disabled,
    Human,
    Json,
}

/// Writes progress events without changing the render result on a closed stderr.
pub(crate) struct HeadlessProgress {
    mode: ProgressMode,
    last: Option<RenderProgress>,
    last_write: Option<Instant>,
}

#[derive(Serialize)]
struct ProgressEvent {
    event: &'static str,
    schema_version: u32,
    #[serde(flatten)]
    progress: RenderProgress,
}

impl HeadlessProgress {
    /// Resolves the explicit progress mode or uses human progress for an interactive stderr.
    pub(crate) fn new(options: &ProgressOptions) -> Self {
        let mode = if options.quiet {
            ProgressMode::Disabled
        } else if options.progress.is_some() {
            ProgressMode::Json
        } else if io::stderr().is_terminal() {
            ProgressMode::Human
        } else {
            ProgressMode::Disabled
        };
        Self {
            mode,
            last: None,
            last_write: None,
        }
    }

    /// Reports whether this invocation emits progress.
    pub(crate) fn is_enabled(&self) -> bool {
        !matches!(self.mode, ProgressMode::Disabled)
    }

    /// Reports a new phase or frame count in the selected format.
    pub(crate) fn emit(&mut self, mut progress: RenderProgress) {
        if !self.is_enabled() {
            return;
        }
        if progress
            .total_frames
            .is_some_and(|total| progress.completed_frames > total)
        {
            progress.total_frames = None;
        }
        if self.last == Some(progress) {
            return;
        }
        match self.mode {
            ProgressMode::Disabled => {}
            ProgressMode::Human => {
                let now = Instant::now();
                let same_phase = self.last.is_some_and(|last| last.phase == progress.phase);
                if same_phase
                    && self
                        .last_write
                        .is_some_and(|last| now.duration_since(last) < Duration::from_millis(250))
                {
                    return;
                }
                let mut stderr = io::stderr().lock();
                let phase = progress.phase.label();
                let frames = progress.completed_frames;
                if let Some(total) = progress.total_frames {
                    let _ = writeln!(stderr, "{phase} {frames}/{total} frames");
                } else {
                    let _ = writeln!(stderr, "{phase} {frames} frames");
                }
                self.last_write = Some(now);
            }
            ProgressMode::Json => {
                let event = ProgressEvent {
                    event: "render_progress",
                    schema_version: 1,
                    progress,
                };
                if let Ok(mut line) = serde_json::to_vec(&event) {
                    line.push(b'\n');
                    let _ = io::stderr().lock().write_all(&line);
                }
            }
        }
        self.last = Some(progress);
    }
}
