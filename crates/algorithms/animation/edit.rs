//! Transactional edits of scalar curves in absolute frame space.
//!
//! Inputs are borrowed snapshots. Results are owned keys in the original channel
//! order. The caller supplies the selection and decides when to commit it.

use super::{Curve, CurveKey, Interpolation, MAX_FRAME, MAX_KEYS};
use std::ops::RangeInclusive;

/// Selected keys on one validated curve, addressed by their original indices.
#[derive(Debug, Clone, Copy)]
pub struct KeySelection<'a> {
    /// Complete curve in ascending absolute frame order.
    pub keys: &'a [CurveKey],
    /// Nonempty, strictly increasing indices into [Self::keys].
    pub indices: &'a [usize],
}

/// One channel in a shared value drag.
#[derive(Debug, Clone)]
pub struct ValueSelection<'a> {
    /// Original curve and keys to shift.
    pub selection: KeySelection<'a>,
    /// Inclusive finite parameter limits in the same units as the key values.
    pub limits: RangeInclusive<f32>,
}

/// Reason an edit could not produce a complete result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditError {
    /// The original curve fails [Curve::new] validation.
    InvalidCurve,
    /// The new key or interpolation is invalid, or insertion exceeds [MAX_KEYS].
    InvalidKey,
    /// The batch or selection is empty, or indices are unordered, repeated or out of range.
    InvalidSelection,
    /// Insertion would replace an existing key.
    OccupiedFrame,
    /// The frame to update has no key.
    MissingFrame,
    /// Deletion would leave an empty curve.
    LastKey,
    /// A time shift would cross a fixed key, collide or leave the frame domain.
    OutsideBounds,
    /// Value limits are nonfinite, reversed or exclude an authored value.
    InvalidValueRange,
    /// The requested value offset is nonfinite.
    InvalidDelta,
}

impl std::fmt::Display for EditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidCurve => "Invalid animation curve",
            Self::InvalidKey => "Invalid animation key, interpolation or key count",
            Self::InvalidSelection => "Expected unique selected indices in ascending order",
            Self::OccupiedFrame => "A key already occupies this frame",
            Self::MissingFrame => "No key at this frame",
            Self::LastKey => "Keep at least one key on the curve",
            Self::OutsideBounds => "Key movement exceeds the available frame range",
            Self::InvalidValueRange => "Expected finite ordered limits containing all key values",
            Self::InvalidDelta => "Expected a finite value offset",
        })
    }
}

impl std::error::Error for EditError {}

fn validate(keys: &[CurveKey]) -> Result<(), EditError> {
    Curve::new(keys).ok_or(EditError::InvalidCurve)?;
    Ok(())
}

fn checked_result(keys: Vec<CurveKey>) -> Result<Vec<CurveKey>, EditError> {
    Curve::new(&keys).ok_or(EditError::InvalidKey)?;
    Ok(keys)
}

impl KeySelection<'_> {
    fn validate(self) -> Result<(), EditError> {
        validate(self.keys)?;
        if self.indices.is_empty()
            || self
                .indices
                .last()
                .is_some_and(|&last| last >= self.keys.len())
            || self.indices.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(EditError::InvalidSelection);
        }
        Ok(())
    }
}

/// Insert a new key at its absolute frame, preserving all existing keys.
///
/// # Errors
/// Rejects an invalid curve or key, an occupied frame or a full curve.
pub fn insert_key(keys: &[CurveKey], key: CurveKey) -> Result<Vec<CurveKey>, EditError> {
    validate(keys)?;
    if keys.len() == MAX_KEYS || Curve::new(&[key]).is_none() {
        return Err(EditError::InvalidKey);
    }
    let index = match keys.binary_search_by_key(&key.frame, |k| k.frame) {
        Ok(_) => return Err(EditError::OccupiedFrame),
        Err(index) => index,
    };
    let mut edited = Vec::with_capacity(keys.len() + 1);
    edited.extend_from_slice(&keys[..index]);
    edited.push(key);
    edited.extend_from_slice(&keys[index..]);
    checked_result(edited)
}

/// Sample the original curve and insert the result at an unoccupied frame.
///
/// The new key inherits the preceding key's outgoing mode, or Linear before the
/// first key. Subdividing a nonlinear segment can change its shape elsewhere.
///
/// # Errors
/// Rejects invalid input, an occupied frame or a full curve.
pub fn insert_sampled_key(keys: &[CurveKey], frame: i32) -> Result<Vec<CurveKey>, EditError> {
    let curve = Curve::new(keys).ok_or(EditError::InvalidCurve)?;
    let value = curve
        .sample(f64::from(frame))
        .ok_or(EditError::InvalidKey)?;
    let start = keys.partition_point(|key| key.frame < frame);
    let interpolation = keys[..start]
        .last()
        .map_or(Interpolation::Linear, |k| k.interpolation);
    insert_key(
        keys,
        CurveKey {
            frame,
            value,
            interpolation,
        },
    )
}

/// One control point on a cubic segment, identified by its neighboring key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BezierHandle {
    /// The first control point, attached to the left key.
    Out,
    /// The second control point, attached to the right key.
    In,
}

/// Position a control point using an absolute fractional frame and parameter value.
///
/// Constrain the control point to the segment's time and value bounds and keep
/// the two time coordinates in order. On a flat segment, retain the stored
/// normalized value coordinate so a later value change restores the handle.
///
/// # Errors
/// Returns [EditError::InvalidKey] for a nonfinite destination, an invalid key
/// pair or a segment without Bézier interpolation.
pub fn bezier_handle_at(
    left: CurveKey,
    right: CurveKey,
    handle: BezierHandle,
    [frame, value]: [f64; 2],
) -> Result<Interpolation, EditError> {
    let Interpolation::Bezier {
        mut out_handle,
        mut in_handle,
    } = left.interpolation
    else {
        return Err(EditError::InvalidKey);
    };
    if !frame.is_finite() || !value.is_finite() || Curve::new(&[left, right]).is_none() {
        return Err(EditError::InvalidKey);
    }
    let x = ((frame - f64::from(left.frame)) / f64::from(right.frame - left.frame)) as f32;
    let target = match handle {
        BezierHandle::Out => {
            out_handle[0] = x.clamp(0., in_handle[0]);
            &mut out_handle
        }
        BezierHandle::In => {
            in_handle[0] = x.clamp(out_handle[0], 1.);
            &mut in_handle
        }
    };
    if left.value != right.value {
        let y = (value - f64::from(left.value)) / (f64::from(right.value) - f64::from(left.value));
        target[1] = y.clamp(0., 1.) as f32;
    }
    Ok(Interpolation::Bezier {
        out_handle,
        in_handle,
    })
}

/// Replace the value and outgoing interpolation at an existing absolute frame.
///
/// # Errors
/// Rejects an invalid curve or key, or a frame with no existing key.
pub fn update_key(keys: &[CurveKey], key: CurveKey) -> Result<Vec<CurveKey>, EditError> {
    validate(keys)?;
    if Curve::new(&[key]).is_none() {
        return Err(EditError::InvalidKey);
    }
    let index = keys
        .binary_search_by_key(&key.frame, |k| k.frame)
        .map_err(|_| EditError::MissingFrame)?;
    let mut edited = keys.to_vec();
    edited[index] = key;
    checked_result(edited)
}

/// Remove the selected keys, keeping the surviving keys and their outgoing modes.
///
/// # Errors
/// Rejects an invalid curve or selection, or deletion of the entire curve.
pub fn delete_keys(selection: KeySelection<'_>) -> Result<Vec<CurveKey>, EditError> {
    selection.validate()?;
    let KeySelection { keys, indices } = selection;
    if indices.len() == keys.len() {
        return Err(EditError::LastKey);
    }
    let mut edited = Vec::with_capacity(keys.len() - indices.len());
    let mut start = 0;
    for &index in indices {
        edited.extend_from_slice(&keys[start..index]);
        start = index + 1;
    }
    edited.extend_from_slice(&keys[start..]);
    checked_result(edited)
}

/// Change the outgoing interpolation of each selected key. The last key retains
/// the setting for a future segment.
///
/// # Errors
/// Rejects an invalid curve, selection or interpolation.
pub fn set_interpolation(
    selection: KeySelection<'_>,
    interpolation: Interpolation,
) -> Result<Vec<CurveKey>, EditError> {
    selection.validate()?;
    let mut edited = selection.keys.to_vec();
    for &index in selection.indices {
        edited[index].interpolation = interpolation;
    }
    checked_result(edited)
}

/// Return the inclusive range of common frame offsets for the selected channels.
///
/// The result includes zero. A selected run stops one frame short of its nearest
/// unselected neighbors, or at the absolute timeline limits.
/// Use this range to clamp a drag before calling [move_keys].
///
/// # Errors
/// Rejects an empty batch, invalid curve or invalid selection.
pub fn movement_bounds(channels: &[KeySelection<'_>]) -> Result<RangeInclusive<i32>, EditError> {
    if channels.is_empty() {
        return Err(EditError::InvalidSelection);
    }
    let mut lower = -MAX_FRAME;
    let mut upper = MAX_FRAME;
    for &channel in channels {
        channel.validate()?;
        let KeySelection { keys, indices } = channel;
        for (position, &index) in indices.iter().enumerate() {
            let frame = keys[index].frame;
            if position == 0 || indices[position - 1] + 1 != index {
                let first = if index == 0 {
                    0
                } else {
                    keys[index - 1].frame + 1
                };
                lower = lower.max(first - frame);
            }
            if indices.get(position + 1) != Some(&(index + 1)) {
                let last = keys.get(index + 1).map_or(MAX_FRAME, |next| next.frame - 1);
                upper = upper.min(last - frame);
            }
        }
    }
    Ok(lower..=upper)
}

/// Translate selected keys by one shared integer frame offset, preserving values,
/// outgoing interpolation, order and spacing. Channels may use different units.
///
/// # Errors
/// Propagates [movement_bounds] errors and rejects a delta outside those bounds.
pub fn move_keys(
    channels: &[KeySelection<'_>],
    delta: i32,
) -> Result<Vec<Vec<CurveKey>>, EditError> {
    if !movement_bounds(channels)?.contains(&delta) {
        return Err(EditError::OutsideBounds);
    }
    let mut result = Vec::with_capacity(channels.len());
    for channel in channels {
        let mut edited = channel.keys.to_vec();
        for &index in channel.indices {
            edited[index].frame += delta;
        }
        result.push(checked_result(edited)?);
    }
    Ok(result)
}

/// Apply a shared value offset to selected keys on channels with the same units.
///
/// The caller groups compatible channels. The offset is clamped once to the
/// intersection of their available shifts in binary64. Results round to binary32
/// within each channel's limits. A zero effective offset preserves signed zero.
///
/// # Errors
/// Rejects a nonfinite delta, empty batch, invalid curve or selection, or limits
/// that are reversed, nonfinite or exclude any original key value.
pub fn shift_values(
    channels: &[ValueSelection<'_>],
    delta: f64,
) -> Result<Vec<Vec<CurveKey>>, EditError> {
    if !delta.is_finite() {
        return Err(EditError::InvalidDelta);
    }
    if channels.is_empty() {
        return Err(EditError::InvalidSelection);
    }
    let mut lower = f64::NEG_INFINITY;
    let mut upper = f64::INFINITY;
    for channel in channels {
        let selection = channel.selection;
        selection.validate()?;
        let limits = &channel.limits;
        if !limits.start().is_finite()
            || !limits.end().is_finite()
            || selection
                .keys
                .iter()
                .any(|key| !limits.contains(&key.value))
        {
            return Err(EditError::InvalidValueRange);
        }
        for &index in selection.indices {
            let value = f64::from(selection.keys[index].value);
            lower = lower.max(f64::from(*limits.start()) - value);
            upper = upper.min(f64::from(*limits.end()) - value);
        }
    }
    let shift = delta.clamp(lower, upper);
    let mut result = Vec::with_capacity(channels.len());
    for channel in channels {
        let mut edited = channel.selection.keys.to_vec();
        if shift != 0. {
            for &index in channel.selection.indices {
                let key = &mut edited[index];
                let value = (f64::from(key.value) + shift) as f32;
                key.value = value.clamp(*channel.limits.start(), *channel.limits.end());
            }
        }
        result.push(checked_result(edited)?);
    }
    Ok(result)
}
