//! Deterministic, single-point CPU analysis between two scalar frames.
//!
//! Use top-left raster coordinates in pixels, with +X right, +Y down and
//! the first sample at (0.5, 0.5). The caller selects the reference and
//! current frames, supplies matching color and alpha interpretation and
//! owns cancellation, stale-result rejection and key publication.
//! Analysis borrows both frames and performs no I/O or graph edits.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod recovery;

pub(crate) use recovery::review_threshold;
pub use recovery::track_after_gap;

/// A tightly packed, row-major scalar image. Both frames must have equal size.
#[derive(Clone, Copy, Debug)]
pub struct Plane<'a> {
    /// Number of samples per row, from 1 through 4096.
    pub width: u32,
    /// Number of rows, from 1 through 4096.
    pub height: u32,
    /// Exactly width times height samples. Use finite values, nominally
    /// 0 to 1. Only samples touched by the search are checked for finiteness.
    pub samples: &'a [f32],
}

/// Bounds for a single explicit analysis request.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Template width and height in pixels, each odd from 3 through 31.
    pub template_px: [u32; 2],
    /// Inclusive search distance along each axis in pixels, from 1 through 64.
    pub radius_px: u32,
    /// Inclusive confidence threshold in 0 to 1. A typical value is 0.85.
    pub minimum_confidence: f32,
}

/// A completed analysis. Only a found point supplies a usable displacement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outcome {
    /// A unique match meeting the requested confidence.
    Found {
        /// Measured center in the current raster, in pixels.
        center_px: [f32; 2],
        /// Current minus reference center in pixels, independent of prediction.
        delta_px: [f32; 2],
        /// Positive normalized correlation capped at one.
        confidence: f32,
    },
    /// A competing peak is too similar. Never apply this as an accepted key.
    Uncertain {
        /// Best candidate in pixels, for display and manual correction only.
        candidate_px: [f32; 2],
        /// Similarity in 0 to 1, independent of peak uniqueness.
        confidence: f32,
    },
    /// No reliable observation. No replacement coordinate is supplied.
    Lost(Loss),
}

/// Why no observation is available for this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    /// No complete template fits at the reference or in the search rectangle.
    Outside,
    /// Reference or all candidates lack sufficient scalar variation.
    Textureless,
    /// No positive correlation meets the confidence threshold.
    LowConfidence,
}

/// Request failures. None produces a partial observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Invalid extent, mismatched frames or incorrect packed length.
    InvalidPlane,
    /// An unsupported template, radius or confidence threshold.
    InvalidSettings,
    /// Either center contains a nonfinite component.
    InvalidCenter,
    /// A sampled value is not finite.
    NonFiniteSample,
    /// Cancellation was observed before returning a result.
    Cancelled,
}

/// Resolve a signed displacement from two accepted centers in pixel units.
///
/// Return current minus reference for a forward move. Set inverse for
/// stabilization. Both centers must use the same coordinate system.
///
/// # Errors
///
/// Returns [Error::InvalidCenter] for nonfinite coordinates or an overflowing
/// displacement.
pub fn point_shift(
    reference: [f32; 2],
    current: [f32; 2],
    inverse: bool,
) -> Result<[f32; 2], Error> {
    let sign = if inverse { -1. } else { 1. };
    let delta = [
        (current[0] - reference[0]) * sign,
        (current[1] - reference[1]) * sign,
    ];
    if !delta.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidCenter);
    }
    Ok(delta)
}

/// Locate a reference patch in the current frame near a predicted center.
///
/// Fractional centers use bilinear sampling. The prediction bounds the search
/// only. Clip candidate centers to full template support without padding.
/// A lost or ambiguous observation is a successful analysis with no displacement.
///
/// Search pixel centers and fractional limits. Refine the best candidate,
/// then the strongest grid candidate at least 1.5 pixels away on either
/// axis. Each refinement halves the step from 1/2 to 1/64 pixel. If these
/// peaks remain separated by at least 1.5 pixels and differ by at most
/// 0.03 correlation, report uncertainty. Confidence is the positive part
/// of zero-mean normalized cross-correlation, not a probability.
/// Patches with RMS contrast at or below 0.00001 are textureless.
///
/// # Errors
///
/// Returns an [Error] for invalid input, nonfinite sampled data or cancellation.
/// The callback should be cheap and return true to abandon this request.
pub fn track(
    reference: Plane<'_>,
    current: Plane<'_>,
    center_px: [f32; 2],
    predicted_px: [f32; 2],
    settings: Settings,
    mut cancelled: impl FnMut() -> bool,
) -> Result<Outcome, Error> {
    validate(reference, current, center_px, predicted_px, settings)?;
    poll(&mut cancelled)?;
    let template = settings.template_px.map(|side| side as usize);
    let extent = [reference.width, reference.height];
    let mut bounds = [[0.; 2]; 2];
    let radius = f64::from(settings.radius_px);
    for axis in 0..2 {
        let start = template[axis] as f64 * 0.5;
        let end = f64::from(extent[axis]) - start;
        let prediction = f64::from(predicted_px[axis]);
        let low = start.max(prediction - radius);
        let high = end.min(prediction + radius);
        if !(start..=end).contains(&f64::from(center_px[axis])) || low > high {
            return Ok(Outcome::Lost(Loss::Outside));
        }
        bounds[axis] = [low, high];
    }

    let mut anchor = vec![0.; template[0] * template[1]];
    let norm = patch(reference, center_px.map(f64::from), template, &mut anchor)?;
    if norm == 0. {
        return Ok(Outcome::Lost(Loss::Textureless));
    }
    let mut scratch = vec![0.; anchor.len()];
    let outcome = search(bounds, center_px, settings.minimum_confidence, |point| {
        poll(&mut cancelled)?;
        let other = patch(current, point, template, &mut scratch)?;
        if other == 0. {
            return Ok(None);
        }
        let dot = anchor.iter().zip(&scratch).map(|(a, b)| a * b).sum::<f64>();
        Ok(Some((dot / (norm * other)).clamp(-1., 1.)))
    })?;
    poll(&mut cancelled)?;
    Ok(outcome)
}

fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), Error> {
    if cancelled() {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

fn validate(
    reference: Plane<'_>,
    current: Plane<'_>,
    center: [f32; 2],
    predicted: [f32; 2],
    settings: Settings,
) -> Result<(), Error> {
    let Plane { width, height, .. } = reference;
    if !(1..=4096).contains(&width)
        || !(1..=4096).contains(&height)
        || (current.width, current.height) != (width, height)
        || reference.samples.len() != (width * height) as usize
        || current.samples.len() != reference.samples.len()
    {
        return Err(Error::InvalidPlane);
    }
    if !settings
        .template_px
        .iter()
        .all(|side| (3..=31).contains(side) && side % 2 == 1)
        || !(1..=64).contains(&settings.radius_px)
        || !(0.0..=1.0).contains(&settings.minimum_confidence)
    {
        return Err(Error::InvalidSettings);
    }
    if !center.into_iter().chain(predicted).all(f32::is_finite) {
        return Err(Error::InvalidCenter);
    }
    Ok(())
}

// The top-left tap is the center minus the template half-width in raster
// coordinates. Zero-weight neighbors must not read beyond the last pixel.
fn patch(
    plane: Plane<'_>,
    center: [f64; 2],
    [width, height]: [usize; 2],
    values: &mut [f64],
) -> Result<f64, Error> {
    let x = center[0] - width as f64 * 0.5;
    let y = center[1] - height as f64 * 0.5;
    let (fx, fy) = (x.fract(), y.fract());
    let stride = plane.width as usize;
    let mut sum = 0.;
    if fx == 0. && fy == 0. {
        for (row, line) in values.chunks_exact_mut(width).enumerate() {
            let first = (y as usize + row) * stride + x as usize;
            for (value, &sample) in line.iter_mut().zip(&plane.samples[first..first + width]) {
                *value = f64::from(sample);
                sum += *value;
            }
        }
    } else {
        let right = usize::from(fx != 0.);
        let down = if fy != 0. { stride } else { 0 };
        let row_value = |index: usize| {
            f64::from(plane.samples[index]) * (1. - fx)
                + f64::from(plane.samples[index + right]) * fx
        };
        for (row, line) in values.chunks_exact_mut(width).enumerate() {
            let first = (y as usize + row) * stride + x as usize;
            for (col, value) in line.iter_mut().enumerate() {
                let index = first + col;
                *value = row_value(index) * (1. - fy) + row_value(index + down) * fy;
                sum += *value;
            }
        }
    }
    if !sum.is_finite() {
        return Err(Error::NonFiniteSample);
    }
    let count = values.len() as f64;
    let mean = sum / count;
    let mut energy = 0.;
    for value in values {
        *value -= mean;
        energy += *value * *value;
    }
    Ok(if energy <= count * 1e-10 {
        0.
    } else {
        energy.sqrt()
    })
}

#[derive(Clone, Copy)]
struct Peak {
    point: [f64; 2],
    score: f64,
}

impl Peak {
    fn distance(self, other: Self) -> f64 {
        let [x, y] = self.point;
        (x - other.point[0]).abs().max((y - other.point[1]).abs())
    }

    fn stronger(self, other: Self) -> Self {
        if other.score > self.score {
            other
        } else {
            self
        }
    }
}

fn grid([low, high]: [f64; 2]) -> Vec<f64> {
    let mut points = vec![low];
    let mut position = (low - 0.5).floor() + 1.5;
    while position < high {
        points.push(position);
        position += 1.;
    }
    if high > low {
        points.push(high);
    }
    points
}

fn search(
    bounds: [[f64; 2]; 2],
    center: [f32; 2],
    minimum: f32,
    mut score: impl FnMut([f64; 2]) -> Result<Option<f64>, Error>,
) -> Result<Outcome, Error> {
    let [xs, ys] = bounds.map(grid);
    let mut candidates = Vec::with_capacity(xs.len() * ys.len());
    for y in ys {
        for &x in &xs {
            let point = [x, y];
            if let Some(score) = score(point)? {
                candidates.push(Peak { point, score });
            }
        }
    }
    let Some(seed) = candidates.iter().copied().reduce(Peak::stronger) else {
        return Ok(Outcome::Lost(Loss::Textureless));
    };
    const SEPARATION: f64 = 1.5;
    let mut best = refine(seed, bounds, &mut score)?;
    let rival = candidates
        .into_iter()
        .filter(|peak| peak.distance(best) >= SEPARATION)
        .reduce(Peak::stronger);
    let mut ambiguous = false;
    if let Some(peak) = rival {
        let other = refine(peak, bounds, &mut score)?;
        let separate = other.distance(best) >= SEPARATION;
        ambiguous = separate && (other.score - best.score).abs() <= 0.03;
        best = best.stronger(other);
    }
    let confidence = best.score.max(0.) as f32;
    if confidence == 0. || confidence < minimum {
        return Ok(Outcome::Lost(Loss::LowConfidence));
    }
    let center_px = best.point.map(|value| value as f32);
    if ambiguous {
        return Ok(Outcome::Uncertain {
            candidate_px: center_px,
            confidence,
        });
    }
    Ok(Outcome::Found {
        center_px,
        delta_px: point_shift(center, center_px, false)?,
        confidence,
    })
}

fn refine(
    mut best: Peak,
    [[left, right], [top, bottom]]: [[f64; 2]; 2],
    score: &mut impl FnMut([f64; 2]) -> Result<Option<f64>, Error>,
) -> Result<Peak, Error> {
    let mut step = 0.5;
    for _ in 0..6 {
        let [x, y] = best.point;
        for dy in [-step, 0., step] {
            for dx in [-step, 0., step] {
                let point = [(x + dx).clamp(left, right), (y + dy).clamp(top, bottom)];
                if point != [x, y]
                    && let Some(score) = score(point)?
                {
                    best = best.stronger(Peak { point, score });
                }
            }
        }
        step *= 0.5;
    }
    Ok(best)
}

#[cfg(test)]
mod tests;
