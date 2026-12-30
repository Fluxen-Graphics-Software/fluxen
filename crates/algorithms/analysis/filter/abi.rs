//! Fixed-width little-endian ABI. Only returned IDs cross back into the host.

use super::{BatchView, Error, Loss, Parameters, Sample};

const MAX_ROWS: usize = 12;
const HEADER: usize = 64;
const STRIDE: usize = 40;

fn position(px: [f32; 2], extent: [u32; 2]) -> Result<(), Error> {
    super::super::template_fits(px, extent, [1; 2])
        .then_some(())
        .ok_or(Error::Input)
}

pub(super) fn validate(batch: BatchView<'_>) -> Result<(), Error> {
    let rows = batch.observations;
    if !(1..=MAX_ROWS).contains(&rows.len())
        || batch.frame > 999999
        || !batch.fps.iter().all(|v| (1..=1000000).contains(v))
        || !batch.extent_px.iter().all(|v| (1..=4096).contains(v))
    {
        return Err(Error::Input);
    }
    let mut previous = 0;
    for row in rows {
        if row.id <= previous {
            return Err(Error::Input);
        }
        previous = row.id;
        match row.sample {
            Sample::Anchor(px) => position(px, batch.extent_px)?,
            Sample::Found(px, confidence) | Sample::Uncertain(px, confidence) => {
                position(px, batch.extent_px)?;
                if !(confidence > 0. && confidence <= 1.) {
                    return Err(Error::Input);
                }
            }
            Sample::Lost(_) | Sample::Missing => {}
        }
        if let Some(correction) = row.correction_px {
            position(correction, batch.extent_px)?;
        }
    }
    Ok(())
}

pub(super) fn encode(batch: BatchView<'_>, controls: Parameters) -> Result<Vec<u8>, Error> {
    controls.validate()?;
    validate(batch)?;
    let rows = batch.observations;
    let mut bytes = Vec::with_capacity(HEADER + STRIDE * rows.len());
    for field in [
        1,
        rows.len() as u32,
        batch.frame,
        batch.fps[0],
        batch.fps[1],
        batch.extent_px[0],
        batch.extent_px[1],
        controls.target_frame,
    ] {
        bytes.extend(field.to_le_bytes());
    }
    bytes.extend(controls.target_id.to_le_bytes());
    bytes.resize(HEADER, 0);
    for row in rows {
        let (state, px, confidence): (u32, _, _) = match row.sample {
            Sample::Missing => (6, [0.0; 2], 0.0),
            Sample::Anchor(px) => (0, px, 0.0),
            Sample::Found(px, c) => (1, px, c),
            Sample::Uncertain(px, c) => (2, px, c),
            Sample::Lost(reason) => {
                let code = match reason {
                    Loss::Outside => 3,
                    Loss::Textureless => 4,
                    Loss::LowConfidence => 5,
                };
                (code, [0.0; 2], 0.0)
            }
        };
        let flags = u32::from(row.excluded) | (u32::from(row.correction_px.is_some()) << 1);
        let correction = row.correction_px.unwrap_or_default();
        bytes.extend(row.id.to_le_bytes());
        bytes.extend(state.to_le_bytes());
        bytes.extend(px[0].to_le_bytes());
        bytes.extend(px[1].to_le_bytes());
        bytes.extend(confidence.to_le_bytes());
        bytes.extend(flags.to_le_bytes());
        bytes.extend(correction[0].to_le_bytes());
        bytes.extend(correction[1].to_le_bytes());
        bytes.extend([0; 4]);
    }
    Ok(bytes)
}

pub(super) fn decode(batch: BatchView<'_>, count: i32, memory: &[u8]) -> Result<Vec<u64>, Error> {
    let count = usize::try_from(count).map_err(|_| Error::Output)?;
    if count > batch.observations.len() || memory.len() != count * 8 {
        return Err(Error::Output);
    }
    let mut ids = Vec::with_capacity(count);
    for &entry in memory.as_chunks::<8>().0 {
        let id = u64::from_le_bytes(entry);
        if ids.last().is_some_and(|&prev| prev >= id)
            || !batch.observations.iter().any(|p| p.id == id && !p.excluded)
        {
            return Err(Error::Output);
        }
        ids.push(id);
    }
    Ok(ids)
}
