//! Analyze a bounded interval of straight sRGB RGBA8 frames for one point or a set.
//! The caller owns media, source evidence, edit generations and atomic publication.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod auto;
/// Versioned observation filter codec and optional bounded interpreter.
pub mod filter;
mod recovery;
mod region;
mod repair;
/// Review saved point timelines, coverage and issue navigation.
pub mod review;
mod set;

pub use crate::tracking::{Loss, Settings};
pub use auto::{
    AutoTrackBatch, AutoTrackBudget, AutoTrackError, AutoTrackRequest, AutoTrackSpacing,
    ExpandedAutoTrackError, MAX_DENSE_AUTO_TRACK_POINTS, MAX_EXPANDED_AUTO_TRACK_POINTS,
    ReciprocalRejection, analyze_auto_tracks, analyze_auto_tracks_with_budget,
    analyze_dense_auto_tracks_with_budget, analyze_dense_auto_tracks_with_spacing,
};
pub use recovery::{Candidate, RecoveryError, reacquire};
pub use region::{
    RegionError, propose_region, propose_region_with_limits, region_contains,
    valid_auto_track_spacing, valid_dense_auto_centers, valid_dense_auto_centers_with_spacing,
    valid_expanded_auto_centers, valid_region, valid_region_proposal, valid_tracker_centers,
};
pub use repair::{RepairAnchor, RepairError, repair};
pub use set::{PointEdit, PointRequest, ReplayPoint, SetBatch, SetSample, analyze_set};

/// Inclusive absolute output frames. A corrected restart begins at its new anchor.
#[derive(Clone, Copy, Debug)]
pub struct Request {
    /// First frame, from 0 through 999999. At most 4096 frames per request.
    pub start: i32,
    /// Last frame, from start through 999999.
    pub end: i32,
    /// Frame of the selected template, inside the interval.
    pub anchor: i32,
    /// Template center in top-left raster pixels, first sample at (0.5, 0.5).
    pub center_px: [f32; 2],
    /// Template size, search radius and minimum confidence for both directions.
    pub settings: Settings,
}

/// One decoded image and the host's opaque evidence for those source bytes.
pub struct Frame<F> {
    /// Row width in pixels, from 1 through 4096.
    pub width: u32,
    /// Row count, from 1 through 4096.
    pub height: u32,
    /// Tightly packed, top-down straight sRGB RGBA8 before Viewer transforms.
    pub rgba: Vec<u8>,
    /// Moved unchanged into the matching absolute frame sample.
    pub fingerprint: F,
}

/// Absolute coordinates preserve the original displacement origin across restarts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Observation {
    /// Explicit reference or manual correction.
    Anchor {
        /// Accepted center in pixels.
        center_px: [f32; 2],
    },
    /// A unique positive match above or at the configured threshold.
    Found {
        /// Accepted center in pixels.
        center_px: [f32; 2],
        /// Normalized correlation in (0, 1].
        confidence: f32,
    },
    /// Competing matches. Never use as a displacement or a prediction.
    Uncertain {
        /// Best candidate in pixels for display only.
        candidate_px: [f32; 2],
        /// Candidate correlation in (0, 1].
        confidence: f32,
    },
    /// No usable match. Preserve the reason for the editor.
    Lost(Loss),
}

/// An observation paired with input provenance for a single absolute frame.
#[derive(Debug)]
pub struct Sample<F> {
    /// Absolute frame before any upstream Time remapping.
    pub frame: i32,
    /// Evidence supplied by the loader for this frame.
    pub fingerprint: F,
    /// Anchor, measured point or explicit failure to locate it.
    pub observation: Observation,
}

/// A complete result. Validate the original job identity before applying it.
#[derive(Debug)]
pub struct Batch<F> {
    /// Common width in pixels.
    pub width: u32,
    /// Common height in pixels.
    pub height: u32,
    /// Exactly one entry per requested frame, in ascending order.
    pub samples: Vec<Sample<F>>,
}

/// Analysis failures discard the entire batch.
#[derive(Debug, PartialEq)]
pub enum Error {
    /// Invalid bounds, settings, coordinates, point identities or replay edits.
    InvalidRequest,
    /// The reference patch does not fit the loaded anchor image.
    InvalidAnchor,
    /// Host decode or graph evaluation failed.
    Load {
        /// Absolute frame being requested.
        frame: i32,
        /// Diagnostic from the loader.
        message: String,
    },
    /// Invalid size, changed extent or incorrect byte count at this frame.
    InvalidFrame(i32),
    /// The point solver rejected a frame or setting.
    Solver {
        /// Absolute frame being compared to the anchor.
        frame: i32,
        /// Underlying tracking error.
        reason: crate::tracking::Error,
    },
    /// Cancellation observed between steps, during conversion or in the solver.
    Cancelled,
}

fn check_cancel(cancelled: &mut dyn FnMut() -> bool) -> Result<(), Error> {
    if cancelled() {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

fn luminance(rgba: &[u8], cancelled: &mut impl FnMut() -> bool) -> Result<Vec<f32>, Error> {
    let mut samples = Vec::with_capacity(rgba.len() / 4);
    for block in rgba.chunks(4096 * 4) {
        check_cancel(cancelled)?;
        for pixel in block.as_chunks::<4>().0 {
            let luma = 0.2126 * f32::from(pixel[0])
                + 0.7152 * f32::from(pixel[1])
                + 0.0722 * f32::from(pixel[2]);
            samples.push(luma * f32::from(pixel[3]) / (255.0 * 255.0));
        }
    }
    Ok(samples)
}

/// Test complete support in a 1–4096 pixel raster on each axis.
///
/// A center may be fractional. Both limits are inclusive, half the template
/// size from the corresponding edges. Use `[1, 1]` for a manual point.
/// This geometry check accepts any positive footprint and rejects nonfinite
/// centers, invalid extents and footprints larger than the raster.
pub fn template_fits(center_px: [f32; 2], extent: [u32; 2], template_px: [u32; 2]) -> bool {
    (0..2).all(|axis| {
        let size = extent[axis];
        let width = template_px[axis];
        let half = width as f32 * 0.5;
        (1..=4096).contains(&size)
            && (1..=size).contains(&width)
            && (half..=size as f32 - half).contains(&center_px[axis])
    })
}

fn valid_settings(settings: Settings) -> bool {
    settings
        .template_px
        .iter()
        .all(|n| (3..=31).contains(n) && n % 2 == 1)
        && (1..=64).contains(&settings.radius_px)
        && (0.0..=1.0).contains(&settings.minimum_confidence)
}

impl Request {
    fn validate(self) -> Result<(), Error> {
        if self.start < 0
            || self.end > 999_999
            || !(self.start..=self.end).contains(&self.anchor)
            || self.end - self.start >= 4096
            || !valid_settings(self.settings)
            || !self.center_px.into_iter().all(f32::is_finite)
        {
            return Err(Error::InvalidRequest);
        }
        Ok(())
    }

    fn fits(self, width: u32, height: u32) -> bool {
        template_fits(self.center_px, [width, height], self.settings.template_px)
    }
}

/// Analyze one explicit range against a fixed, user-selected template.
///
/// Calls `load` once per absolute frame, starting at the anchor, then advancing
/// to the end and finally stepping backward from the anchor to the start.
/// Each direction predicts from its last accepted center. Lost or uncertain
/// matches remain diagnostic entries. The reference stays fixed. To restart
/// from a correction, set `start` and `anchor` to that frame and supply its
/// corrected center. Apply the returned suffix against the original reference.
///
/// The loader handles time mapping, frame admission, progress and cancellation
/// during media access. Conversion uses Rec. 709 coefficients on encoded
/// channels times normalized alpha. Only two scalar planes and one supplied
/// RGBA image are needed at once, plus tracking scratch and results.
///
/// # Errors
///
/// Invalid ranges or settings fail before loading. A malformed or resized
/// frame, incomplete anchor template, loader failure, solver error or observed
/// cancellation discards all pending samples. No document edits occur here.
pub fn analyze<F>(
    request: Request,
    load: impl FnMut(i32) -> Result<Frame<F>, String>,
    cancelled: impl FnMut() -> bool,
) -> Result<Batch<F>, Error> {
    let point = PointRequest { id: 1, request };
    let set = analyze_set(&[point], load, cancelled)?;
    Ok(Batch {
        width: set.width,
        height: set.height,
        samples: set
            .into_samples()
            .into_iter()
            .map(|row| Sample {
                frame: row.frame,
                fingerprint: row.fingerprint,
                observation: row.points[0].1,
            })
            .collect(),
    })
}

#[cfg(test)]
mod tests;
