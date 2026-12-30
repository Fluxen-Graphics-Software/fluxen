//! Read-only review of saved point observations on an absolute timeline.
//!
//! The caller supplies tracks from one source and clock. No media, matching,
//! confidence threshold or geometric classification is involved.

use super::{Error, Observation, template_fits};
use crate::animation::frame_count;

/// Saved observations for one named point.
#[derive(Clone, Copy, Debug)]
pub struct ReviewTrack<'a> {
    /// Stable nonzero point ID, independent of the caller's slot order.
    pub id: u64,
    /// Source width and height in pixels, each from 1 through 4096.
    pub extent: [u32; 2],
    /// Nonempty, strictly increasing samples within the requested interval.
    /// Omitted frames are missing. An unanalyzed track belongs to the caller.
    pub samples: &'a [ReviewSample],
}

/// Saved evidence for a single frame. A manual-only row has no raw observation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReviewSample {
    /// Absolute frame before upstream time remapping.
    pub frame: i32,
    /// Original observation, including any recorded confidence or loss reason.
    pub observation: Option<Observation>,
    /// Manual center in top-left raster pixels, overriding the original if present.
    pub correction_px: Option<[f32; 2]>,
}

/// The effective status of a reviewed point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReviewState {
    /// Explicit reference center.
    Anchor,
    /// Accepted measured center, with its recorded confidence.
    Found,
    /// Manual center, with no implied confidence.
    Corrected,
    /// Competing matches. The candidate is diagnostic only.
    Uncertain,
    /// Explicit failure with a recorded reason.
    Lost,
    /// No saved row for this frame.
    Missing,
}

/// A point on the review timeline, preserving any original observation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReviewRow {
    /// Stable point ID.
    pub id: u64,
    /// Evidence at this frame. A missing row has neither observation nor correction.
    pub sample: ReviewSample,
}

impl ReviewRow {
    /// Classify the effective observation, giving an explicit correction priority.
    pub fn state(&self) -> ReviewState {
        if self.sample.correction_px.is_some() {
            return ReviewState::Corrected;
        }
        match self.sample.observation {
            Some(Observation::Anchor { .. }) => ReviewState::Anchor,
            Some(Observation::Found { .. }) => ReviewState::Found,
            Some(Observation::Uncertain { .. }) => ReviewState::Uncertain,
            Some(Observation::Lost(_)) => ReviewState::Lost,
            None => ReviewState::Missing,
        }
    }

    /// Return the accepted pixel center. An uncertain candidate is never accepted.
    pub fn accepted_px(&self) -> Option<[f32; 2]> {
        self.sample.correction_px.or(match self.sample.observation {
            Some(Observation::Anchor { center_px } | Observation::Found { center_px, .. }) => {
                Some(center_px)
            }
            _ => None,
        })
    }
}

/// One uninterrupted interval without an accepted center.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReviewGap {
    /// Stable point ID.
    pub id: u64,
    /// First unusable frame, inclusive.
    pub start: i32,
    /// Last unusable frame, inclusive.
    pub end: i32,
}

/// Coverage for one point over the requested bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReviewCoverage {
    /// Stable point ID.
    pub id: u64,
    /// Number of accepted frames, including references and manual corrections.
    pub usable: usize,
    /// Number of requested frames, including missing samples.
    pub total: usize,
}

/// Bounded independent review of saved tracks.
#[derive(Debug, PartialEq)]
pub struct TrackReview {
    rows: Vec<ReviewRow>,
    gaps: Vec<ReviewGap>,
    issues: Vec<(i32, u64)>,
    coverage: Vec<ReviewCoverage>,
}

impl TrackReview {
    /// All point rows in ascending (absolute frame, ID) order.
    pub fn rows(&self) -> &[ReviewRow] {
        &self.rows
    }

    /// One frame in ascending point ID order. Outside the reviewed interval, return None.
    pub fn at(&self, frame: i32) -> Option<&[ReviewRow]> {
        let offset = frame.checked_sub(self.rows.first()?.sample.frame)?;
        let index = usize::try_from(offset)
            .ok()?
            .checked_mul(self.coverage.len())?;
        self.rows.get(index..)?.get(..self.coverage.len())
    }

    /// Per-point coverage in ascending ID order.
    pub fn coverage(&self) -> &[ReviewCoverage] {
        &self.coverage
    }

    /// Count of usable point rows across all frames and points.
    pub fn usable(&self) -> usize {
        self.rows.len() - self.issues.len()
    }

    /// Inclusive gaps in ascending (ID, first frame) order.
    pub fn gaps(&self) -> &[ReviewGap] {
        &self.gaps
    }

    /// Uncertain, lost and missing rows in ascending (absolute frame, ID) order.
    pub fn issues(&self) -> &[(i32, u64)] {
        &self.issues
    }

    /// Last issue strictly before the supplied (frame, ID), without wrapping.
    pub fn previous_issue(&self, frame: i32, id: u64) -> Option<(i32, u64)> {
        let index = self.issues.partition_point(|&target| target < (frame, id));
        self.issues.get(index.checked_sub(1)?).copied()
    }

    /// First issue strictly after the supplied (frame, ID), without wrapping.
    pub fn next_issue(&self, frame: i32, id: u64) -> Option<(i32, u64)> {
        let index = self.issues.partition_point(|&target| target <= (frame, id));
        self.issues.get(index).copied()
    }
}

fn valid_sample(sample: &ReviewSample, extent: [u32; 2]) -> bool {
    let inside = |center| template_fits(center, extent, [1; 2]);
    if sample.correction_px.is_some_and(|center| !inside(center)) {
        return false;
    }
    match sample.observation {
        None => sample.correction_px.is_some(),
        Some(Observation::Anchor { center_px }) => inside(center_px),
        Some(Observation::Found {
            center_px,
            confidence,
        })
        | Some(Observation::Uncertain {
            candidate_px: center_px,
            confidence,
        }) => inside(center_px) && confidence > 0. && confidence <= 1.,
        Some(Observation::Lost(_)) => true,
    }
}

/// Review one through twelve named tracks over an inclusive absolute interval.
///
/// The interval contains one through 4096 frames from 0 through 999999. Supply
/// the saved samples inside those bounds. All tracks must share the same raster
/// extent. The host checks source, clock and revision identity before review.
/// Sparse observations remain missing, with no invented loss or confidence.
///
/// # Errors
/// Returns [Error::InvalidRequest] for invalid bounds or counts, a zero or
/// duplicate ID, an invalid or mismatched extent, an empty track, a repeated,
/// unordered or out-of-range frame, or invalid evidence. Centers must lie
/// within the first and last pixel centers. Recorded confidence must be in (0, 1].
pub fn review_tracks(
    start: i32,
    end: i32,
    tracks: &[ReviewTrack<'_>],
) -> Result<TrackReview, Error> {
    let total = frame_count(start, end)
        .filter(|&count| count <= 4096)
        .ok_or(Error::InvalidRequest)? as usize;
    if !(1..=12).contains(&tracks.len()) {
        return Err(Error::InvalidRequest);
    }
    let mut tracks = tracks.to_vec();
    tracks.sort_unstable_by_key(|track| track.id);
    let extent = tracks[0].extent;
    if !extent.iter().all(|axis| (1..=4096).contains(axis)) {
        return Err(Error::InvalidRequest);
    }
    let mut previous_id = 0;
    for track in &tracks {
        let samples = track.samples;
        if track.id == previous_id
            || track.extent != extent
            || samples.is_empty()
            || samples.len() > total
            || samples
                .windows(2)
                .any(|pair| pair[0].frame >= pair[1].frame)
            || samples.iter().any(|sample| {
                !(start..=end).contains(&sample.frame) || !valid_sample(sample, extent)
            })
        {
            return Err(Error::InvalidRequest);
        }
        previous_id = track.id;
    }

    let mut review = TrackReview {
        rows: Vec::with_capacity(total * tracks.len()),
        gaps: Vec::new(),
        issues: Vec::new(),
        coverage: tracks
            .iter()
            .map(|track| ReviewCoverage {
                id: track.id,
                usable: 0,
                total,
            })
            .collect(),
    };
    let mut open_gaps = vec![None; tracks.len()];
    for frame in start..=end {
        for (index, track) in tracks.iter_mut().enumerate() {
            let sample = match track.samples.split_first() {
                Some((&sample, remaining)) if sample.frame == frame => {
                    track.samples = remaining;
                    sample
                }
                _ => ReviewSample {
                    frame,
                    observation: None,
                    correction_px: None,
                },
            };
            let row = ReviewRow {
                id: track.id,
                sample,
            };
            if row.accepted_px().is_some() {
                review.coverage[index].usable += 1;
                if let Some(start) = open_gaps[index].take() {
                    review.gaps.push(ReviewGap {
                        id: track.id,
                        start,
                        end: frame - 1,
                    });
                }
            } else {
                review.issues.push((frame, track.id));
                open_gaps[index].get_or_insert(frame);
            }
            review.rows.push(row);
        }
    }
    for (track, gap) in tracks.iter().zip(open_gaps) {
        if let Some(start) = gap {
            review.gaps.push(ReviewGap {
                id: track.id,
                start,
                end,
            });
        }
    }
    review.gaps.sort_unstable_by_key(|gap| (gap.id, gap.start));
    Ok(review)
}
