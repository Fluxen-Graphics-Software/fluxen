//! Bounded reanalysis against immutable source evidence.

use super::{
    Batch, Error, Frame, Observation, Request, Sample, analyze, check_cancel, recovery,
    template_fits,
};
use std::fmt;

/// A protected template within an inclusive repair interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepairAnchor {
    /// Absolute output frame within the interval.
    pub frame: i32,
    /// Template center in top-left raster pixels.
    pub center_px: [f32; 2],
}

/// Why an interval repair produced no candidate.
#[derive(Debug, PartialEq)]
pub enum RepairError {
    /// The original request and complete stored measurements disagree or are invalid.
    InvalidBase,
    /// The interval is reversed or extends beyond the original request.
    InvalidRange,
    /// Missing, changed, unordered, repeated or unsupported anchors.
    InvalidAnchors,
    /// The loaded frame's layout or fingerprint changed at this absolute frame.
    Stale(i32),
    /// The existing analysis path rejected a load or measurement.
    Analysis(Error),
    /// The caller cancelled the operation.
    Cancelled,
}

impl fmt::Display for RepairError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBase => f.write_str("Invalid original track or analysis settings"),
            Self::InvalidRange => {
                f.write_str("Choose an ordered interval inside the original track")
            }
            Self::InvalidAnchors => {
                f.write_str("Supply every protected anchor with full template support")
            }
            Self::Stale(frame) => write!(f, "Source changed at frame {frame}. Analyze again."),
            Self::Analysis(Error::Load { frame, message }) => {
                write!(f, "Could not load frame {frame}. {message}")
            }
            Self::Analysis(error) => write!(f, "Point analysis failed: {error:?}"),
            Self::Cancelled => f.write_str("Interval repair cancelled"),
        }
    }
}

impl std::error::Error for RepairError {}

fn validate_anchors(
    request: Request,
    base: &Batch<u64>,
    start: i32,
    end: i32,
    anchors: &[RepairAnchor],
) -> Result<(), RepairError> {
    if anchors.is_empty()
        || anchors.len() > (end - start + 1) as usize
        || anchors
            .windows(2)
            .any(|pair| pair[0].frame >= pair[1].frame)
        || anchors.iter().any(|anchor| {
            !(start..=end).contains(&anchor.frame)
                || !template_fits(
                    anchor.center_px,
                    [base.width, base.height],
                    request.settings.template_px,
                )
        })
    {
        return Err(RepairError::InvalidAnchors);
    }
    let first = (start - request.start) as usize;
    let past = (end - request.start + 1) as usize;
    for row in &base.samples[first..past] {
        if let Observation::Anchor { center_px } = row.observation {
            let index = anchors
                .binary_search_by_key(&row.frame, |anchor| anchor.frame)
                .map_err(|_| RepairError::InvalidAnchors)?;
            if anchors[index].center_px != center_px {
                return Err(RepairError::InvalidAnchors);
            }
        }
    }
    Ok(())
}

/// Produce a complete candidate track by reanalyzing one bounded interval.
///
/// The request describes the original full range, reference and settings.
/// Supply the complete original batch and at least one protected anchor in
/// the inclusive repair interval. Anchors must be strictly ordered, have
/// full template support and include every existing anchor in the interval
/// unchanged. A new manual anchor may replace a non-anchor observation.
///
/// Each frame belongs to its nearest anchor, with ties assigned to the
/// earlier one. Analyze the resulting disjoint ranges in anchor order using
/// [analyze]. Each range reads its anchor, then forward and then backward.
/// Each requested frame is loaded once. No frames outside the interval are
/// loaded. Every loaded layout and fingerprint must match the original row.
///
/// All original fingerprints and observations outside the interval survive.
/// The input batch is never modified. The caller owns the source evidence,
/// checks the live track and settings again before accepting a candidate,
/// and preserves any distinction between reference and manual anchors.
///
/// # Errors
///
/// Invalid base data, ranges and anchors fail before media access. Changed
/// source evidence, loader failure, analysis failure or cancellation
/// discards the entire candidate. No partial results are returned.
pub fn repair(
    request: Request,
    base: &Batch<u64>,
    start: i32,
    end: i32,
    anchors: &[RepairAnchor],
    mut load: impl FnMut(i32) -> Result<Frame<u64>, String>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<Batch<u64>, RepairError> {
    check_cancel(&mut cancelled).map_err(|_| RepairError::Cancelled)?;
    recovery::validate(request, base).map_err(|_| RepairError::InvalidBase)?;
    if start < request.start || end > request.end || start > end {
        return Err(RepairError::InvalidRange);
    }
    validate_anchors(request, base, start, end, anchors)?;

    let mut samples: Vec<_> = base
        .samples
        .iter()
        .map(|row| Sample {
            frame: row.frame,
            fingerprint: row.fingerprint,
            observation: row.observation,
        })
        .collect();
    let mut first = start;
    for (index, anchor) in anchors.iter().enumerate() {
        let last = anchors
            .get(index + 1)
            .map_or(end, |next| anchor.frame + (next.frame - anchor.frame) / 2);
        let job = Request {
            start: first,
            end: last,
            anchor: anchor.frame,
            center_px: anchor.center_px,
            settings: request.settings,
        };
        // Keep the stale frame separate from the loader's diagnostic text.
        let mut stale = None;
        let result = analyze(
            job,
            |frame| {
                let image = load(frame)?;
                let original = &base.samples[(frame - request.start) as usize];
                if image.width != base.width
                    || image.height != base.height
                    || image.rgba.len() != (base.width * base.height * 4) as usize
                    || image.fingerprint != original.fingerprint
                {
                    stale = Some(frame);
                    return Err("Source evidence changed".into());
                }
                Ok(image)
            },
            &mut cancelled,
        );
        let segment = match result {
            Ok(segment) => segment,
            Err(Error::Cancelled) => return Err(RepairError::Cancelled),
            Err(error) => {
                return Err(stale.map_or(RepairError::Analysis(error), RepairError::Stale));
            }
        };
        for row in segment.samples {
            samples[(row.frame - request.start) as usize].observation = row.observation;
        }
        first = last + 1;
    }
    check_cancel(&mut cancelled).map_err(|_| RepairError::Cancelled)?;
    Ok(Batch {
        width: base.width,
        height: base.height,
        samples,
    })
}
