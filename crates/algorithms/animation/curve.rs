//! Stateless scalar curves with per-segment interpolation.

use super::{MAX_FRAME, MAX_KEYS};

/// Interpolation from a key to its next neighbor.
///
/// Normalized time runs from zero at the left key to one at the right key.
/// All modes preserve authored values at the keys themselves.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum Interpolation {
    /// Blend linearly using the same arithmetic as [`super::sample`].
    #[default]
    Linear,
    /// Keep the left value up to, but excluding, the next key.
    Hold,
    /// Use the square of normalized time.
    EaseIn,
    /// Use one minus the square of the remaining time.
    EaseOut,
    /// Use cubic smoothstep with zero slopes at both ends.
    EaseInOut,
    /// Use monotone cubic Hermite interpolation with slopes estimated from adjacent keys.
    ///
    /// Slopes depend on the key positions and values, regardless of neighboring
    /// interpolation modes. Consecutive smooth segments share their key tangent.
    Smooth,
    /// Evaluate a cubic Bézier by solving its time coordinate first.
    ///
    /// Both handles are normalized from the left key to the right key.
    /// Each component is finite in the inclusive range 0 through 1.
    /// The outgoing time coordinate must not exceed the incoming time coordinate. The value coordinate
    /// follows the signed change, including on descending segments.
    Bezier {
        /// First control point as `[time, value]`.
        out_handle: [f32; 2],
        /// Second control point as `[time, value]`.
        in_handle: [f32; 2],
    },
}

impl Interpolation {
    fn valid(self) -> bool {
        let Self::Bezier {
            out_handle,
            in_handle,
        } = self
        else {
            return true;
        };
        out_handle[0] <= in_handle[0]
            && out_handle
                .into_iter()
                .chain(in_handle)
                .all(|v| (0.0..=1.0).contains(&v))
    }
}

/// An authored scalar key and its outgoing interpolation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurveKey {
    /// Absolute frame in 0 through [MAX_FRAME], inclusive.
    pub frame: i32,
    /// Finite value in the caller's parameter units.
    pub value: f32,
    /// Mode for the segment starting here, retained even on the last key.
    pub interpolation: Interpolation,
}

/// A validated view of a scalar curve, available without optional features.
///
/// Construct once for a series of samples. The view borrows the keys without
/// allocating. Validation is linear in the key count. Each sample uses a
/// binary search and bounded local work, independent of earlier samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Curve<'a> {
    keys: &'a [CurveKey],
}

impl<'a> Curve<'a> {
    /// Validate 1 through [MAX_KEYS] keys on strictly increasing absolute frames.
    ///
    /// Returns `None` for an invalid count, frame, value, order or handle.
    /// The final key's mode is also validated. Parameter-specific bounds
    /// remain the caller's responsibility.
    pub fn new(keys: &'a [CurveKey]) -> Option<Self> {
        let valid = (1..=MAX_KEYS).contains(&keys.len())
            && keys.iter().all(|key| {
                (0..=MAX_FRAME).contains(&key.frame)
                    && key.value.is_finite()
                    && key.interpolation.valid()
            })
            && keys.windows(2).all(|pair| pair[0].frame < pair[1].frame);
        valid.then_some(Self { keys })
    }

    /// Return the validated keys in their original order.
    pub fn keys(&self) -> &[CurveKey] {
        self.keys
    }

    /// Sample at an absolute frame, including fractional positions.
    ///
    /// Returns `None` outside 0 through [MAX_FRAME] or for a nonfinite position.
    /// Within that domain the curve holds the outer values beyond its keys.
    /// Exact keys preserve all bits, including signed zero. Interpolation uses
    /// binary64 intermediates and returns a finite binary32 value.
    pub fn sample(&self, frame: f64) -> Option<f32> {
        if !(0.0..=f64::from(MAX_FRAME)).contains(&frame) {
            return None;
        }
        let right = self
            .keys
            .partition_point(|key| f64::from(key.frame) < frame);
        if right == self.keys.len() {
            return Some(self.keys[right - 1].value);
        }
        let b = self.keys[right];
        if right == 0 || frame == f64::from(b.frame) {
            return Some(b.value);
        }
        let a = self.keys[right - 1];
        let span = f64::from(b.frame - a.frame);
        let elapsed = (frame - f64::from(a.frame)) / span;
        // Evaluate from the nearer endpoint to retain small fractional
        // offsets when the far endpoint's weight would round to one.
        let reverse = elapsed > 0.5;
        let (start, end, t) = if reverse {
            (b.value, a.value, (f64::from(b.frame) - frame) / span)
        } else {
            (a.value, b.value, elapsed)
        };
        let value = match a.interpolation {
            Interpolation::Hold => return Some(a.value),
            Interpolation::Linear => return Some(blend(a.value, b.value, elapsed) as f32),
            Interpolation::EaseIn | Interpolation::EaseOut => {
                let accelerating = (a.interpolation == Interpolation::EaseIn) != reverse;
                blend(start, end, if accelerating { t * t } else { t * (2. - t) })
            }
            Interpolation::EaseInOut => blend(start, end, smoothstep(t)),
            Interpolation::Smooth => {
                let left = tangent(self.keys, right - 1);
                let right = tangent(self.keys, right);
                let (m0, m1) = if reverse {
                    (-right, -left)
                } else {
                    (left, right)
                };
                // Form the local polynomial before scaling by time. At a
                // fully limited tangent the quadratic term can vanish exactly.
                let delta = f64::from(end) - f64::from(start);
                let scaled = |slope: f64| {
                    if slope == 3. * (delta / span) {
                        3. * delta
                    } else {
                        span * slope
                    }
                };
                let (m0, m1) = (scaled(m0), scaled(m1));
                let quadratic = 3. * delta - 2. * m0 - m1;
                let cubic = m0 + m1 - 2. * delta;
                f64::from(start) + t * (m0 + t * (quadratic + t * cubic))
            }
            Interpolation::Bezier {
                out_handle,
                in_handle,
            } => {
                let out = out_handle.map(f64::from);
                let incoming = in_handle.map(f64::from);
                let (first, second) = if reverse {
                    (incoming.map(|v| 1. - v), out.map(|v| 1. - v))
                } else {
                    (out, incoming)
                };
                blend(start, end, bezier(t, first, second))
            }
        };
        // Bound rounding error at a segment extremum.
        Some((value as f32).clamp(a.value.min(b.value), a.value.max(b.value)))
    }
}

fn blend(a: f32, b: f32, weight: f64) -> f64 {
    f64::from(a) * (1. - weight) + f64::from(b) * weight
}

fn smoothstep(t: f64) -> f64 {
    t * t * (3. - 2. * t)
}

fn secant(a: CurveKey, b: CurveKey) -> (f64, f64) {
    let span = f64::from(b.frame - a.frame);
    (span, (f64::from(b.value) - f64::from(a.value)) / span)
}

fn tangent(keys: &[CurveKey], index: usize) -> f64 {
    if keys.len() == 2 {
        return secant(keys[0], keys[1]).1;
    }
    if index == 0 {
        return endpoint_tangent(secant(keys[0], keys[1]), secant(keys[1], keys[2]));
    }
    if index + 1 == keys.len() {
        return endpoint_tangent(
            secant(keys[index - 1], keys[index]),
            secant(keys[index - 2], keys[index - 1]),
        );
    }
    let (h0, d0) = secant(keys[index - 1], keys[index]);
    let (h1, d1) = secant(keys[index], keys[index + 1]);
    if d0 * d1 <= 0. {
        return 0.;
    }
    // Weighted harmonic mean for unequal frame spacing.
    let w0 = 2. * h1 + h0;
    let w1 = h1 + 2. * h0;
    (w0 + w1) / (w0 / d0 + w1 / d1)
}

fn endpoint_tangent((h0, d0): (f64, f64), (h1, d1): (f64, f64)) -> f64 {
    let estimate = ((2. * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
    // Preserve direction and limit the one-sided slope to three times its secant.
    estimate.clamp((3. * d0).min(0.), (3. * d0).max(0.))
}

fn cubic(u: f64, first: f64, second: f64) -> f64 {
    let v = 1. - u;
    u * (3. * v * (v * first + u * second) + u * u)
}

fn bezier(time: f64, first: [f64; 2], second: [f64; 2]) -> f64 {
    if time == 0. || (first[0] == first[1] && second[0] == second[1]) {
        return time;
    }
    let mut low = 0.;
    // Ordered controls imply x(u) >= u³, x(u) >= x2*u² and x(u) >= x1*u.
    // These bounds keep the bracket small even for a nearly vertical tangent.
    let mut high = time.cbrt();
    if second[0] > 0. {
        high = high.min((time / second[0]).sqrt());
    }
    if first[0] > 0. {
        high = high.min(time / first[0]);
    }
    for _ in 0..64 {
        let mid = (low + high) * 0.5;
        if mid == low || mid == high {
            break;
        }
        let x = cubic(mid, first[0], second[0]);
        if x == time {
            return cubic(mid, first[1], second[1]);
        }
        if x < time {
            low = mid;
        } else {
            high = mid;
        }
    }
    cubic((low + high) * 0.5, first[1], second[1])
}
