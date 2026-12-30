//! Explicit review search after a gap in accepted observations.
use super::{Error, Outcome, Plane, Settings, track};

pub(crate) fn review_threshold(minimum_confidence: f32) -> f32 {
    minimum_confidence.max(0.85)
}

/// Search around the last accepted center in either time direction.
///
/// Match the original reference patch against the target as in [track].
/// Use the elapsed absolute frame distance times the per-frame radius on
/// each axis, capped at 64 px. Require at least 0.85 correlation in this
/// wider search. Only a unique match is suitable for human review.
///
/// # Errors
///
/// Reject elapsed distances outside 1 through 4095 or invalid original
/// settings. Plane, coordinate and cancellation errors follow [track].
pub fn track_after_gap(
    reference: Plane<'_>,
    target: Plane<'_>,
    center_px: [f32; 2],
    last_px: [f32; 2],
    elapsed_frames: u32,
    settings: Settings,
    cancelled: impl FnMut() -> bool,
) -> Result<Outcome, Error> {
    if !(1..=4095).contains(&elapsed_frames)
        || !(1..=64).contains(&settings.radius_px)
        || !(0.0..=1.0).contains(&settings.minimum_confidence)
    {
        return Err(Error::InvalidSettings);
    }
    let review = Settings {
        radius_px: (elapsed_frames * settings.radius_px).min(64),
        minimum_confidence: review_threshold(settings.minimum_confidence),
        ..settings
    };
    track(reference, target, center_px, last_px, review, cancelled)
}
