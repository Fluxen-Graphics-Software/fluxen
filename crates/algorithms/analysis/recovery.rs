//! Explicit, read-only review of one failed point on one frame.
use super::{Batch, Frame, Loss, Observation, Request, Sample, luminance};
use crate::tracking::{Outcome, Plane, track_after_gap};

/// A transient match for user review. A candidate never replaces a stored sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    /// Measured position in source pixels, with first center at (0.5, 0.5).
    pub center_px: [f32; 2],
    /// Normalized correlation from 0.85 through 1, independent of uniqueness.
    pub confidence: f32,
}

impl Candidate {
    /// Check a recovery proposal against the current extent and tracker settings.
    /// Require full template support and finite confidence from the greater of
    /// 0.85 and the configured minimum through 1, inclusive. Reject invalid
    /// settings. The host still checks freshness, target eligibility and consent.
    pub fn reviewable(self, extent: [u32; 2], settings: super::Settings) -> bool {
        super::valid_settings(settings)
            && super::template_fits(self.center_px, extent, settings.template_px)
            && (crate::tracking::review_threshold(settings.minimum_confidence)..=1.)
                .contains(&self.confidence)
    }
}

/// Why a review request produced no candidate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecoveryError {
    /// The request or stored measurements are invalid or inconsistent.
    InvalidTrack,
    /// The requested frame is absent or already has an accepted observation.
    InvalidTarget,
    /// The loader failed at this absolute frame with the supplied diagnostic.
    Load(i32, String),
    /// The frame layout or source fingerprint changed at this absolute frame.
    Stale(i32),
    /// Similar, spatially distinct peaks prevent a unique match.
    Ambiguous,
    /// No complete, sufficiently textured and correlated match was found.
    Lost(Loss),
    /// The caller cancelled loading or analysis.
    Cancelled,
}

impl std::fmt::Display for RecoveryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidTrack => f.write_str("Track data changed. Analyze the track again."),
            Self::InvalidTarget => f.write_str("Choose a lost or uncertain frame."),
            Self::Load(frame, message) => write!(f, "Could not load frame {frame}. {message}"),
            Self::Stale(frame) => write!(f, "Source changed at frame {frame}. Analyze again."),
            Self::Ambiguous => f.write_str("Ambiguous match. Place the point manually."),
            Self::Lost(Loss::Outside) => {
                f.write_str("Patch crosses the image edge. Choose another frame.")
            }
            Self::Lost(Loss::Textureless) => f.write_str("No patch detail. Try a clearer frame."),
            Self::Lost(Loss::LowConfidence) => {
                f.write_str("No strong match nearby. Place the point manually.")
            }
            Self::Cancelled => f.write_str("Point search cancelled."),
        }
    }
}

impl std::error::Error for RecoveryError {}

fn accepted(row: &Sample<u64>) -> Option<[f32; 2]> {
    match row.observation {
        Observation::Anchor { center_px } | Observation::Found { center_px, .. } => Some(center_px),
        Observation::Uncertain { .. } | Observation::Lost(_) => None,
    }
}

pub(super) fn validate(request: Request, batch: &Batch<u64>) -> Result<(), RecoveryError> {
    request
        .validate()
        .map_err(|_| RecoveryError::InvalidTrack)?;
    let extent = [batch.width, batch.height];
    if !extent.into_iter().all(|n| (1..=4096).contains(&n))
        || !request.fits(batch.width, batch.height)
        || batch.samples.len() != (request.end - request.start + 1) as usize
    {
        return Err(RecoveryError::InvalidTrack);
    }
    for (frame, row) in (request.start..=request.end).zip(&batch.samples) {
        let valid = match row.observation {
            Observation::Anchor { center_px } => super::template_fits(center_px, extent, [1; 2]),
            Observation::Found {
                center_px,
                confidence,
            }
            | Observation::Uncertain {
                candidate_px: center_px,
                confidence,
            } => {
                confidence > 0.
                    && (request.settings.minimum_confidence..=1.).contains(&confidence)
                    && Request {
                        center_px,
                        ..request
                    }
                    .fits(batch.width, batch.height)
            }
            Observation::Lost(_) => true,
        };
        if row.frame != frame
            || !valid
            || (frame == request.anchor
                && row.observation
                    != (Observation::Anchor {
                        center_px: request.center_px,
                    }))
        {
            return Err(RecoveryError::InvalidTrack);
        }
    }
    Ok(())
}

fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), RecoveryError> {
    if cancelled() {
        Err(RecoveryError::Cancelled)
    } else {
        Ok(())
    }
}

/// Suggest one reviewable point on a lost or uncertain absolute frame.
///
/// Supply the entire measured interval and its current anchor. Represent
/// manual corrections as [Observation::Anchor]. The nearest accepted point
/// toward the anchor centers the search. Only the reference supplies texture.
/// The radius grows with elapsed frames up to 64 px per axis. The confidence
/// threshold is the larger of 0.85 and the configured minimum.
///
/// Load the anchor, last accepted frame if distinct, then the requested frame.
/// Each must match the measured extent, packed RGBA8 layout and fingerprint.
/// Color and alpha follow [super::analyze]. The caller owns cancellation inside
/// media reads and must recheck live source, frame and edit identity on review
/// and acceptance. No measurement is changed by this operation.
///
/// # Errors
///
/// Returns [RecoveryError] on an invalid or stale track, an unavailable frame,
/// cancellation, ambiguous texture or insufficient evidence for a match.
pub fn reacquire(
    request: Request,
    batch: &Batch<u64>,
    frame: i32,
    mut load: impl FnMut(i32) -> Result<Frame<u64>, String>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<Candidate, RecoveryError> {
    poll(&mut cancelled)?;
    validate(request, batch)?;
    if !(request.start..=request.end).contains(&frame) {
        return Err(RecoveryError::InvalidTarget);
    }
    let row = |n: i32| &batch.samples[(n - request.start) as usize];
    if accepted(row(frame)).is_some() {
        return Err(RecoveryError::InvalidTarget);
    }
    let step = (request.anchor - frame).signum();
    let (last, last_px) = (1..=frame.abs_diff(request.anchor))
        .find_map(|distance| {
            let sample = row(frame + step * distance as i32);
            accepted(sample).map(|point| (sample.frame, point))
        })
        .ok_or(RecoveryError::InvalidTrack)?;

    let mut read = |n, cancel: &mut _| {
        poll(cancel)?;
        let decoded = load(n);
        poll(cancel)?;
        let image = decoded.map_err(|message| RecoveryError::Load(n, message))?;
        if image.width != batch.width
            || image.height != batch.height
            || image.rgba.len() != (batch.width * batch.height * 4) as usize
            || image.fingerprint != row(n).fingerprint
        {
            return Err(RecoveryError::Stale(n));
        }
        Ok(image.rgba)
    };
    let reference = luminance(&read(request.anchor, &mut cancelled)?, &mut cancelled)
        .map_err(|_| RecoveryError::Cancelled)?;
    if last != request.anchor {
        read(last, &mut cancelled)?;
    }
    let target = luminance(&read(frame, &mut cancelled)?, &mut cancelled)
        .map_err(|_| RecoveryError::Cancelled)?;
    let plane = |samples| Plane {
        width: batch.width,
        height: batch.height,
        samples,
    };
    let outcome = track_after_gap(
        plane(&reference),
        plane(&target),
        request.center_px,
        last_px,
        frame.abs_diff(last),
        request.settings,
        &mut cancelled,
    )
    .map_err(|error| match error {
        crate::tracking::Error::Cancelled => RecoveryError::Cancelled,
        _ => RecoveryError::InvalidTrack,
    })?;
    poll(&mut cancelled)?;
    match outcome {
        Outcome::Found {
            center_px,
            confidence,
            ..
        } => Ok(Candidate {
            center_px,
            confidence,
        }),
        Outcome::Uncertain { .. } => Err(RecoveryError::Ambiguous),
        Outcome::Lost(reason) => Err(RecoveryError::Lost(reason)),
    }
}
