//! Shared frame traversal and non-destructive replay of named points.
use super::{
    Batch, Error, Frame, Observation, Request, Sample, auto::ReciprocalCheck, check_cancel,
    luminance,
};
use crate::tracking::{Outcome, Plane, track};

/// One point in a shared source and time domain.
#[derive(Clone, Copy, Debug)]
pub struct PointRequest {
    /// Stable nonzero identity supplied by the host, independent of slot order.
    pub id: u64,
    /// Settings and anchor center. All points share start, end and anchor frames.
    pub request: Request,
}

/// One decoded frame with raw observations, before edits or fitting.
#[derive(Debug)]
pub struct SetSample<F> {
    /// Absolute frame before source remapping.
    pub frame: i32,
    /// Evidence moved from the loader exactly once.
    pub fingerprint: F,
    /// All point IDs in ascending order, including losses and ambiguities.
    pub points: Vec<(u64, Observation)>,
}

/// Complete measurements for one explicit analysis. No media or solver handles.
#[derive(Debug)]
pub struct SetBatch<F> {
    /// Common source width in pixels.
    pub width: u32,
    /// Common source height in pixels.
    pub height: u32,
    samples: Vec<SetSample<F>>,
}

/// A frame-local overlay. Combine prior and additional exclusions by ID before replay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointEdit {
    /// Absolute frame being replayed.
    pub frame: i32,
    /// An existing point ID in this set.
    pub id: u64,
    /// Optional authored center, with first pixel at (0.5, 0.5).
    pub correction_px: Option<[f32; 2]>,
    /// Exclude before fitting even if a correction exists.
    pub excluded: bool,
}

/// One inspectable input to geometric classification. Inlier status belongs to the fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReplayPoint {
    /// Stable ID retained from the request.
    pub id: u64,
    /// Original measurement or failure, never replaced by a correction.
    pub observation: Observation,
    /// User-supplied pixel center if present.
    pub correction_px: Option<[f32; 2]>,
    /// Explicit pre-fit exclusion, independent of measured confidence.
    pub excluded: bool,
}

impl ReplayPoint {
    /// Return the usable center for one endpoint. Pair only two usable endpoints.
    pub fn accepted_px(&self) -> Option<[f32; 2]> {
        if self.excluded {
            return None;
        }
        self.correction_px.or(match self.observation {
            Observation::Anchor { center_px } | Observation::Found { center_px, .. } => {
                Some(center_px)
            }
            Observation::Lost(_) | Observation::Uncertain { .. } => None,
        })
    }
}

impl<F> SetBatch<F> {
    /// Look up an absolute frame in constant time. Out-of-range frames return None.
    pub fn at(&self, frame: i32) -> Option<&SetSample<F>> {
        let offset = frame.checked_sub(self.samples.first()?.frame)?;
        self.samples.get(usize::try_from(offset).ok()?)
    }

    /// Transfer all frames in chronological order to the host for publication.
    pub fn into_samples(self) -> Vec<SetSample<F>> {
        self.samples
    }

    /// Split raw evidence into chronological batches in ascending point ID order.
    ///
    /// Each point receives a copy of every frame fingerprint, even for lost and
    /// uncertain samples. Corrections and exclusions stay separate. The caller
    /// must validate the job and publish all tracks in one transaction.
    pub fn into_tracks(self) -> Vec<(u64, Batch<F>)>
    where
        F: Clone,
    {
        let mut tracks: Vec<_> = self.samples[0]
            .points
            .iter()
            .map(|&(id, _)| {
                let batch = Batch {
                    width: self.width,
                    height: self.height,
                    samples: Vec::with_capacity(self.samples.len()),
                };
                (id, batch)
            })
            .collect();
        for row in self.samples {
            for ((id, batch), (point, observation)) in tracks.iter_mut().zip(row.points) {
                debug_assert_eq!(*id, point);
                batch.samples.push(Sample {
                    frame: row.frame,
                    fingerprint: row.fingerprint.clone(),
                    observation,
                });
            }
        }
        tracks
    }

    /// Apply only the requested frame's overlays without reloading or changing evidence.
    ///
    /// Returns [Error::InvalidRequest] for missing frames, stale frame numbers,
    /// duplicate or unknown IDs, or nonfinite or out-of-raster corrections.
    /// An empty slice replays the original measurements.
    pub fn replay(&self, frame: i32, edits: &[PointEdit]) -> Result<Vec<ReplayPoint>, Error> {
        let sample = self.at(frame).ok_or(Error::InvalidRequest)?;
        if edits.len() > sample.points.len() {
            return Err(Error::InvalidRequest);
        }
        for (i, edit) in edits.iter().enumerate() {
            if edit.frame != frame
                || edits[..i].iter().any(|e| e.id == edit.id)
                || !sample.points.iter().any(|p| p.0 == edit.id)
                || edit.correction_px.is_some_and(|point| {
                    !super::template_fits(point, [self.width, self.height], [1; 2])
                })
            {
                return Err(Error::InvalidRequest);
            }
        }
        Ok(sample
            .points
            .iter()
            .map(|&(id, observation)| {
                let edit = edits.iter().find(|e| e.id == id);
                ReplayPoint {
                    id,
                    observation,
                    correction_px: edit.and_then(|e| e.correction_px),
                    excluded: edit.is_some_and(|e| e.excluded),
                }
            })
            .collect())
    }
}

fn measure(
    reference: Plane<'_>,
    current: Plane<'_>,
    frame: i32,
    request: Request,
    predicted: [f32; 2],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Observation, Error> {
    let outcome = track(
        reference,
        current,
        request.center_px,
        predicted,
        request.settings,
        cancelled,
    )
    .map_err(|reason| solver_error(frame, reason))?;
    Ok(match outcome {
        Outcome::Found {
            center_px,
            confidence,
            ..
        } => Observation::Found {
            center_px,
            confidence,
        },
        Outcome::Uncertain {
            candidate_px,
            confidence,
        } => Observation::Uncertain {
            candidate_px,
            confidence,
        },
        Outcome::Lost(reason) => Observation::Lost(reason),
    })
}

pub(super) fn solver_error(frame: i32, reason: crate::tracking::Error) -> Error {
    match reason {
        crate::tracking::Error::Cancelled => Error::Cancelled,
        _ => Error::Solver { frame, reason },
    }
}

pub(super) fn read_frame<F>(
    frame: i32,
    load: &mut impl FnMut(i32) -> Result<Frame<F>, String>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Frame<F>, Error> {
    check_cancel(cancelled)?;
    let result = load(frame);
    check_cancel(cancelled)?;
    let image = result.map_err(|message| Error::Load { frame, message })?;
    if !(1..=4096).contains(&image.width)
        || !(1..=4096).contains(&image.height)
        || image.rgba.len() != (image.width * image.height * 4) as usize
    {
        return Err(Error::InvalidFrame(frame));
    }
    Ok(image)
}

/// Analyze 1 to 12 named templates from one source, loading each frame once.
///
/// The host pins the source, clock, revision and analysis settings. The anchor
/// is followed by the forward and then the backward interval. Each point predicts
/// independently from its last success in that direction. All searches borrow
/// the same two scalar planes. Color and cancellation follow [super::analyze].
///
/// # Errors
///
/// Reject zero or repeated IDs, mismatched intervals or anchors and invalid
/// requests before loading. Any incomplete anchor, invalid image, load failure,
/// solver error or cancellation discards the entire set.
pub fn analyze_set<F>(
    points: &[PointRequest],
    mut load: impl FnMut(i32) -> Result<Frame<F>, String>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<SetBatch<F>, Error> {
    if !(1..=12).contains(&points.len()) {
        return Err(Error::InvalidRequest);
    }
    let mut points = points.to_vec();
    points.sort_unstable_by_key(|p| p.id);
    let Request {
        start, end, anchor, ..
    } = points[0].request;
    let mut previous = 0;
    for point in &points {
        let job = point.request;
        job.validate()?;
        if point.id == previous || (job.start, job.end, job.anchor) != (start, end, anchor) {
            return Err(Error::InvalidRequest);
        }
        previous = point.id;
    }
    let Frame {
        width,
        height,
        rgba,
        fingerprint,
    } = read_frame(anchor, &mut load, &mut cancelled)?;
    if points.iter().any(|p| !p.request.fits(width, height)) {
        return Err(Error::InvalidAnchor);
    }
    let template = luminance(&rgba, &mut cancelled)?;
    drop(rgba);
    let reference = Plane {
        width,
        height,
        samples: &template,
    };
    analyze_from_reference(&points, reference, fingerprint, load, cancelled, None)
}

pub(super) fn analyze_from_reference<F>(
    points: &[PointRequest],
    reference: Plane<'_>,
    fingerprint: F,
    mut load: impl FnMut(i32) -> Result<Frame<F>, String>,
    mut cancelled: impl FnMut() -> bool,
    mut reciprocal: Option<&mut ReciprocalCheck>,
) -> Result<SetBatch<F>, Error> {
    let Request {
        start, end, anchor, ..
    } = points[0].request;
    let Plane { width, height, .. } = reference;
    let mut samples = Vec::with_capacity((end - start + 1) as usize);
    samples.push(SetSample {
        frame: anchor,
        fingerprint,
        points: points
            .iter()
            .map(|p| {
                let center_px = p.request.center_px;
                (p.id, Observation::Anchor { center_px })
            })
            .collect(),
    });
    let centers: Vec<_> = points.iter().map(|p| p.request.center_px).collect();
    let mut predicted = centers.clone();
    for frame in (anchor + 1..=end).chain((start..anchor).rev()) {
        if frame == anchor - 1 {
            predicted.copy_from_slice(&centers);
        }
        let image = read_frame(frame, &mut load, &mut cancelled)?;
        if (image.width, image.height) != (width, height) {
            return Err(Error::InvalidFrame(frame));
        }
        let values = luminance(&image.rgba, &mut cancelled)?;
        let current = Plane {
            width,
            height,
            samples: &values,
        };
        let mut observations = Vec::with_capacity(points.len());
        for (point, prediction) in points.iter().zip(&mut predicted) {
            let mut value = measure(
                reference,
                current,
                frame,
                point.request,
                *prediction,
                &mut cancelled,
            )?;
            if let Some(check) = reciprocal.as_deref_mut() {
                value = check.verify(reference, current, frame, *point, value, &mut cancelled)?;
            }
            if let Observation::Found { center_px, .. } = value {
                *prediction = center_px;
            }
            observations.push((point.id, value));
        }
        samples.push(SetSample {
            frame,
            fingerprint: image.fingerprint,
            points: observations,
        });
    }
    samples.sort_unstable_by_key(|sample| sample.frame);
    check_cancel(&mut cancelled)?;
    Ok(SetBatch {
        width,
        height,
        samples,
    })
}
