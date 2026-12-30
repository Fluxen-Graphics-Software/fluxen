//! Absolute frame sampling for scalar parameters and signed retiming.
//! These stateless operations can be evaluated in any order before graph submission.

mod curve;
mod edit;

pub use curve::{Curve, CurveKey, Interpolation};
pub use edit::{
    BezierHandle, EditError, KeySelection, ValueSelection, bezier_handle_at, delete_keys,
    insert_key, insert_sampled_key, move_keys, movement_bounds, set_interpolation, shift_values,
    update_key,
};

/// Largest supported absolute frame number. The first frame is zero.
pub const MAX_FRAME: i32 = 999_999;

/// Maximum number of keys in a scalar curve.
pub const MAX_KEYS: usize = 4096;

/// A finite scalar value in the caller's parameter units at an absolute frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Keyframe {
    /// Absolute frame in the inclusive range 0 through [MAX_FRAME].
    pub frame: i32,
    /// Authored value in the same units as the destination parameter.
    pub value: f32,
}

/// Check a scalar curve independently of the requested frame.
///
/// Accept 1 through [MAX_KEYS] finite values on strictly increasing absolute
/// frames in 0 through [MAX_FRAME]. Parameter-specific limits belong to the caller.
pub fn validate_keys(keys: &[Keyframe]) -> bool {
    (1..=MAX_KEYS).contains(&keys.len())
        && keys
            .iter()
            .all(|key| (0..=MAX_FRAME).contains(&key.frame) && key.value.is_finite())
        && keys.windows(2).all(|pair| pair[0].frame < pair[1].frame)
}

/// Linearly interpolate a scalar curve, holding the first and last values outside its keys.
///
/// Exact keys retain their original bits. Interpolation uses binary64 intermediates and
/// rounds once to binary32. Returns `None` for an invalid frame or a curve with an invalid
/// key, a repeated or descending frame, or a key count outside 1 through 4096.
pub fn sample(keys: &[Keyframe], frame: i32) -> Option<f32> {
    if !(0..=MAX_FRAME).contains(&frame) || !validate_keys(keys) {
        return None;
    }
    let right = keys.partition_point(|k| k.frame < frame);
    if right == keys.len() {
        return Some(keys[right - 1].value);
    }
    let b = keys[right];
    if right == 0 || frame == b.frame {
        return Some(b.value);
    }
    let a = keys[right - 1];
    let t = f64::from(frame - a.frame) / f64::from(b.frame - a.frame);
    Some((f64::from(a.value) * (1. - t) + f64::from(b.value) * t) as f32)
}

/// Map an output frame to a source frame using a signed rational rate.
///
/// Floor the scaled frame before adding the integer offset. Zero rate holds a frame.
/// Returns `None` for a zero denominator or a frame outside 0 through [MAX_FRAME]
/// on either side of the mapping.
pub fn remap(frame: i32, numerator: i32, denominator: u32, offset: i32) -> Option<i32> {
    if denominator == 0 || !(0..=MAX_FRAME).contains(&frame) {
        return None;
    }
    let scaled = i64::from(frame) * i64::from(numerator);
    let source = scaled.div_euclid(i64::from(denominator)) + i64::from(offset);
    i32::try_from(source)
        .ok()
        .filter(|v| (0..=MAX_FRAME).contains(v))
}

/// Return the unreduced presentation timestamp in seconds as (ticks, scale).
///
/// The frame is absolute, independent of the start of a render range. The rate
/// is frames per second as numerator/denominator. Both rate components must
/// be positive for a meaningful timestamp. This exact conversion preserves the
/// supplied numerator as the scale, including for a raw, unvalidated clock.
pub fn absolute_pts(frame: i32, fps_num: u32, fps_den: u32) -> (i64, u32) {
    (i64::from(frame) * i64::from(fps_den), fps_num)
}

/// Convert a rational presentation timestamp to binary64 seconds.
///
/// Uses one division of the converted ticks by the scale. Returns None for a
/// zero scale. Studio clock ticks fit exactly in binary64 before division.
pub fn seconds((ticks, scale): (i64, u32)) -> Option<f64> {
    (scale != 0).then(|| ticks as f64 / f64::from(scale))
}

/// Return the zero-based position of a frame in a validated output range.
///
/// The caller validates that the frame lies within the range. For arbitrary
/// input this returns the unsigned distance from its first frame.
pub fn relative_index(frame: i32, start: i32) -> u64 {
    u64::from(frame.abs_diff(start))
}

/// Return the decoded ordinal at a mapped source frame, relative to the clip origin.
///
/// Returns None when either frame is outside 0 through [MAX_FRAME] or the
/// mapped frame precedes the origin. The caller checks the actual clip length.
pub fn source_index(frame: i32, first_frame: i32) -> Option<u32> {
    if !(0..=MAX_FRAME).contains(&first_frame) || !(first_frame..=MAX_FRAME).contains(&frame) {
        return None;
    }
    Some(frame.abs_diff(first_frame))
}

/// Count frames in an inclusive absolute range.
///
/// Returns None for reversed or out-of-domain bounds.
pub fn frame_count(start: i32, end: i32) -> Option<u32> {
    if !(0..=MAX_FRAME).contains(&start) || !(start..=MAX_FRAME).contains(&end) {
        return None;
    }
    Some(end.abs_diff(start) + 1)
}

/// Select the nearest absolute frame at a fractional position in an inclusive range.
///
/// Clamp finite fractions to 0 through 1. Multiply the frame span by the fraction
/// in binary32 and round the offset to the nearest integer, with ties toward the
/// later frame. A single-frame range always selects that frame. Returns None for
/// nonfinite fractions or bounds outside 0 through [MAX_FRAME] or in reverse order.
pub fn frame_at_fraction(start: i32, end: i32, fraction: f32) -> Option<i32> {
    let span = frame_count(start, end)? - 1;
    if !fraction.is_finite() {
        return None;
    }
    Some(start + (span as f32 * fraction.clamp(0., 1.)).round() as i32)
}

/// Compare a positive rational rate against inclusive whole-frame limits in fps.
///
/// Cross products are exact for all u32 components. Empty ranges and zero
/// components never match. The caller chooses the limits for its output.
pub fn rate_in_range(fps_num: u32, fps_den: u32, limits: std::ops::RangeInclusive<u32>) -> bool {
    let num = u64::from(fps_num);
    let den = u64::from(fps_den);
    num != 0
        && den != 0
        && (u64::from(*limits.start()) * den..=u64::from(*limits.end()) * den).contains(&num)
}

/// Return the period of one frame at a positive rational rate in frames per second.
///
/// Convert the reciprocal to binary64 seconds, then use the standard Duration
/// conversion to nanosecond precision. A zero numerator or denominator returns None.
/// A rate above the representable resolution may round to a zero duration.
pub fn frame_period(fps_num: u32, fps_den: u32) -> Option<std::time::Duration> {
    if fps_den == 0 {
        return None;
    }
    seconds((i64::from(fps_den), fps_num)).map(std::time::Duration::from_secs_f64)
}

/// Format a frame as ASCII decimal with at least four digits.
///
/// Frames 0 through 9999 are padded. Larger values retain their five or six
/// digits. Returns None outside 0 through [MAX_FRAME].
pub fn format_frame_number(frame: i32) -> Option<String> {
    (0..=MAX_FRAME)
        .contains(&frame)
        .then(|| format!("{frame:04}"))
}

/// Decode a canonical frame token produced by [format_frame_number].
///
/// Reject signs, Unicode digits, whitespace, fewer than four or more than six
/// digits and leading zeroes on tokens longer than four digits.
pub fn parse_frame_number(token: &str) -> Option<i32> {
    if !(4..=6).contains(&token.len())
        || (token.len() > 4 && token.starts_with('0'))
        || !token.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    token.parse().ok()
}

/// Find the first missing frame in an inclusive range of sorted frame numbers.
///
/// Supply frame numbers in nondecreasing order. Ignore duplicates and numbers
/// before the range. Stop at the first gap or the end of the requested range.
/// Returns None for a complete or empty interval.
pub fn first_missing_frame(
    start: i32,
    end: i32,
    available: impl IntoIterator<Item = i32>,
) -> Option<i32> {
    let mut frames = available.into_iter().peekable();
    for expected in start..=end {
        while frames.peek().is_some_and(|&frame| frame < expected) {
            frames.next();
        }
        if frames.next() != Some(expected) {
            return Some(expected);
        }
    }
    None
}

/// Choose an inclusive default absolute range for a decoded clip.
///
/// Prefer frame one as the first frame. A maximum-length clip starts at zero
/// to retain the final frame. Return None for an empty or oversized clip.
pub fn default_clip_range(count: u32) -> Option<std::ops::RangeInclusive<i32>> {
    if !(1..=MAX_FRAME as u32 + 1).contains(&count) {
        return None;
    }
    let start = i32::from(count <= MAX_FRAME as u32);
    Some(start..=start + count as i32 - 1)
}
