//! Host-independent v1 observation filtering on a single measured frame.
//! Use [Batch::encode](crate::analysis::filter::Batch::encode) and
//! [Batch::decode_exclusions](crate::analysis::filter::Batch::decode_exclusions)
//! for the wire format.
//! Enable the `observation-filter` feature for the bounded CPU interpreter.
//! The caller supplies already approved bytes and owns all publication policy.

use super::{Loss, Observation, ReplayPoint};

mod abi;
#[cfg(feature = "observation-filter")]
mod runtime;
#[cfg(feature = "observation-filter")]
pub use runtime::Filter;

/// Unmodified measurement in top-left pixel centers, positive Y down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sample {
    /// Reference position.
    Anchor([f32; 2]),
    /// Measured position and confidence in (0, 1].
    Found([f32; 2], f32),
    /// Ambiguous candidate and confidence in (0, 1].
    Uncertain([f32; 2], f32),
    /// No usable measurement.
    Lost(Loss),
    /// No recorded raw sample, with or without a separate correction.
    Missing,
}

/// One input row. Corrections and exclusions never replace measurements.
#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    /// Nonzero, stable point ID.
    pub id: u64,
    /// Original analyzer output.
    pub sample: Sample,
    /// Optional authored center in the same pixel space.
    pub correction_px: Option<[f32; 2]>,
    /// Prior exclusion from fitting.
    pub excluded: bool,
}

/// Immutable single-frame input for either host.
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    /// Absolute output frame in 0..=999999.
    pub frame: u32,
    /// Positive numerator and denominator, each at most one million.
    pub fps: [u32; 2],
    /// Width and height, each in 1..=4096 pixels.
    pub extent_px: [u32; 2],
    /// One to twelve rows ordered by strictly increasing ID.
    pub observations: Vec<Point>,
}

/// A borrowed input for hosts that already own the point rows.
/// Construction is inert. Execution validates all fields before guest work.
#[derive(Clone, Copy, Debug)]
pub struct BatchView<'a> {
    /// Absolute output frame in 0..=999999.
    pub frame: u32,
    /// Positive numerator and denominator, each at most one million.
    pub fps: [u32; 2],
    /// Source width and height, each in 1..=4096 pixels.
    pub extent_px: [u32; 2],
    /// One to twelve rows ordered by strictly increasing ID.
    pub observations: &'a [Point],
}

impl<'a> From<&'a Batch> for BatchView<'a> {
    fn from(batch: &'a Batch) -> Self {
        Self {
            frame: batch.frame,
            fps: batch.fps,
            extent_px: batch.extent_px,
            observations: &batch.observations,
        }
    }
}

/// Version 1 node controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parameters {
    /// Requested nonzero point ID.
    pub target_id: u64,
    /// Requested absolute frame in 0..=999999.
    pub target_frame: u32,
}

/// Failure of a single reachable filter. No partial result is returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Invalid batch or controls.
    Input,
    /// Invalid binary, start function or incompatible exports.
    Module,
    /// Imports are forbidden.
    Imports,
    /// Invalid linear memory contract.
    Memory,
    /// Guest trapped.
    Trap,
    /// Guest exceeded the deterministic work budget.
    Fuel,
    /// Host deadline expired.
    Timeout,
    /// Caller cancelled before publication.
    Cancelled,
    /// Malformed or invalid exclusion list.
    Output,
}

impl Parameters {
    fn validate(self) -> Result<Self, Error> {
        if self.target_id == 0 || self.target_frame > 999999 {
            return Err(Error::Input);
        }
        Ok(self)
    }

    /// Decode the exact 12-byte v1 payload. Reject trailing bytes and invalid controls.
    pub fn decode(payload: &[u8]) -> Result<Self, Error> {
        let (id, frame) = payload.split_at_checked(8).ok_or(Error::Input)?;
        Self {
            target_id: u64::from_le_bytes(id.try_into().map_err(|_| Error::Input)?),
            target_frame: u32::from_le_bytes(frame.try_into().map_err(|_| Error::Input)?),
        }
        .validate()
    }

    /// Encode the point ID followed by the absolute frame, rejecting invalid controls.
    pub fn encode(self) -> Result<[u8; 12], Error> {
        self.validate()?;
        let mut bytes = [0; 12];
        bytes[..8].copy_from_slice(&self.target_id.to_le_bytes());
        bytes[8..].copy_from_slice(&self.target_frame.to_le_bytes());
        Ok(bytes)
    }
}

impl Batch {
    /// Copy an analysis replay preserving the original measurement and overlays.
    /// Reject negative frames and row counts outside 1..=12 before copying.
    /// Remaining input bounds are checked by [Batch::encode] before execution.
    pub fn from_replay(
        frame: i32,
        fps: [u32; 2],
        extent_px: [u32; 2],
        points: &[ReplayPoint],
    ) -> Result<Self, Error> {
        if !(1..=12).contains(&points.len()) {
            return Err(Error::Input);
        }
        Ok(Self {
            frame: frame.try_into().map_err(|_| Error::Input)?,
            fps,
            extent_px,
            observations: points.iter().map(Point::from).collect(),
        })
    }
}

impl From<&ReplayPoint> for Point {
    fn from(point: &ReplayPoint) -> Self {
        let sample = match point.observation {
            Observation::Anchor { center_px } => Sample::Anchor(center_px),
            Observation::Found {
                center_px,
                confidence,
            } => Sample::Found(center_px, confidence),
            Observation::Uncertain {
                candidate_px,
                confidence,
            } => Sample::Uncertain(candidate_px, confidence),
            Observation::Lost(loss) => Sample::Lost(loss),
        };
        Self {
            id: point.id,
            sample,
            correction_px: point.correction_px,
            excluded: point.excluded,
        }
    }
}

impl Batch {
    /// Validate the batch and controls, then return the little-endian input prefix.
    /// The 64-byte header precedes 1–12 rows of 40 bytes. The caller owns the
    /// bytes. No module or graph is consulted. Invalid inputs return [Error::Input].
    pub fn encode(&self, controls: Parameters) -> Result<Vec<u8>, Error> {
        abi::encode(self.into(), controls)
    }

    /// Decode exactly `count` little-endian u64 IDs from the output bytes.
    /// Supply the original batch and only the written output, without padding.
    /// Invalid inputs return [Error::Input]. Return [Error::Output] for a bad
    /// count, length, order, unknown ID or previously excluded ID.
    pub fn decode_exclusions(&self, count: i32, bytes: &[u8]) -> Result<Vec<u64>, Error> {
        let view = BatchView::from(self);
        abi::validate(view)?;
        abi::decode(view, count, bytes)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Input => "Invalid observation batch or target parameters",
            Self::Module => "Unsupported module or missing filter_v1 signature",
            Self::Imports => "Observation filters cannot import host functions or resources",
            Self::Memory => "Expected one fixed 64 KiB memory export",
            Self::Trap => "Observation filter trapped",
            Self::Fuel => "Observation filter exhausted its work budget",
            Self::Timeout => "Observation filter deadline expired",
            Self::Cancelled => "Observation filter cancelled",
            Self::Output => "Expected sorted unique additional exclusions from the input IDs",
        })
    }
}

impl std::error::Error for Error {}
