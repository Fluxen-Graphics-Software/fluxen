//! Experimental exact watershed for independently certified 16x16 foreground tiles.

use std::fmt;

use crate::ObjectThresholdError;
use fluxen_core::{BufferDesc, BufferUsage, PixelFormat, ResourceDimension};
use fluxen_gpu::{
    Access, BufferBinding, BufferId, MixedComputePass, RenderGraph, ShaderId, TextureId,
};

const TILE_SIZE: u32 = 16;

/// A foreground-mask certificate proving that seeded components do not cross 16x16 tile seams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectWatershedTileIndependenceCertificate {
    width: u32,
    height: u32,
}

/// Failure while certifying independent, seeded watershed tiles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObjectWatershedTileCertificateError {
    /// The extent is zero or its pixel count cannot be represented.
    InvalidExtent,
    /// The foreground mask or marker buffer has an unexpected length.
    InvalidInputLength,
    /// Marker construction failed before the watershed stage.
    UpstreamFailure,
    /// A foreground component has no seed marker.
    UnseededForegroundComponent,
    /// A 4-neighbor foreground edge crosses a 16x16 tile seam.
    TileBoundaryCrossing {
        /// Pixel coordinate of the detected seam crossing.
        position: [u32; 2],
    },
}

impl fmt::Display for ObjectWatershedTileCertificateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidExtent => write!(formatter, "tile watershed extent must be nonzero"),
            Self::InvalidInputLength => write!(formatter, "tile watershed input length is invalid"),
            Self::UpstreamFailure => {
                write!(formatter, "tile watershed markers report upstream failure")
            }
            Self::UnseededForegroundComponent => {
                write!(formatter, "tile watershed foreground component has no seed")
            }
            Self::TileBoundaryCrossing { position } => write!(
                formatter,
                "tile watershed foreground crosses a tile boundary at ({}, {})",
                position[0], position[1]
            ),
        }
    }
}

impl std::error::Error for ObjectWatershedTileCertificateError {}

/// Certifies an exact binary foreground mask and marker array for independent 16x16 solving.
///
/// `foreground` must be the exact mask used by watershed, after threshold and morphology. The
/// candidate is valid only when no 4-connected foreground edge crosses a tile seam and each
/// foreground component has at least one marker. The marker array has one extra status word.
#[doc(hidden)]
pub fn certify_independent_watershed_tiles(
    width: u32,
    height: u32,
    foreground: &[bool],
    markers: &[u32],
) -> Result<ObjectWatershedTileIndependenceCertificate, ObjectWatershedTileCertificateError> {
    if width == 0 || height == 0 {
        return Err(ObjectWatershedTileCertificateError::InvalidExtent);
    }
    let pixel_count = u64::from(width)
        .checked_mul(u64::from(height))
        .filter(|count| *count < u64::from(u32::MAX))
        .and_then(|count| usize::try_from(count).ok())
        .ok_or(ObjectWatershedTileCertificateError::InvalidExtent)?;
    if foreground.len() != pixel_count || markers.len() != pixel_count + 1 {
        return Err(ObjectWatershedTileCertificateError::InvalidInputLength);
    }
    if markers[pixel_count] != 0 {
        return Err(ObjectWatershedTileCertificateError::UpstreamFailure);
    }

    for y in 0..height {
        for x in 0..width {
            let index = (y * width + x) as usize;
            if !foreground[index] {
                continue;
            }
            if x + 1 < width && (x + 1).is_multiple_of(TILE_SIZE) && foreground[index + 1] {
                return Err(ObjectWatershedTileCertificateError::TileBoundaryCrossing {
                    position: [x, y],
                });
            }
            if y + 1 < height
                && (y + 1).is_multiple_of(TILE_SIZE)
                && foreground[index + width as usize]
            {
                return Err(ObjectWatershedTileCertificateError::TileBoundaryCrossing {
                    position: [x, y],
                });
            }
        }
    }

    let mut visited = vec![false; pixel_count];
    let mut queue = Vec::new();
    for start in 0..pixel_count {
        if !foreground[start] || visited[start] {
            continue;
        }
        queue.clear();
        queue.push(start);
        visited[start] = true;
        let mut has_seed = false;
        let mut head = 0;
        while head < queue.len() {
            let index = queue[head];
            head += 1;
            has_seed |= markers[index] != 0;
            let x = index as u32 % width;
            let y = index as u32 / width;
            let neighbors = [
                x.checked_sub(1).map(|_| index - 1),
                (x + 1 < width).then_some(index + 1),
                y.checked_sub(1).map(|_| index - width as usize),
                (y + 1 < height).then_some(index + width as usize),
            ];
            for neighbor in neighbors.into_iter().flatten() {
                if foreground[neighbor] && !visited[neighbor] {
                    visited[neighbor] = true;
                    queue.push(neighbor);
                }
            }
        }
        if !has_seed {
            return Err(ObjectWatershedTileCertificateError::UnseededForegroundComponent);
        }
    }

    Ok(ObjectWatershedTileIndependenceCertificate { width, height })
}

/// Adds the benchmark-only exact Jacobi solver for certified independent 16x16 tiles.
///
/// Each workgroup runs the existing four-neighbor synchronous recurrence locally to convergence.
/// The private certificate is required because this shader does not exchange labels across tiles.
#[doc(hidden)]
pub fn add_object_watershed_to_graph_until_converged_for_independent_tiles(
    graph: &mut RenderGraph,
    foreground: TextureId,
    markers: BufferId,
    certificate: ObjectWatershedTileIndependenceCertificate,
) -> Result<BufferId, ObjectThresholdError> {
    let image = graph
        .texture_desc(foreground)
        .ok_or(fluxen_gpu::GraphError::UnknownTexture {
            texture: foreground,
        })?;
    if image.dimension != ResourceDimension::D2 || image.format != PixelFormat::Rgba8 {
        return Err(ObjectThresholdError::UnsupportedInput);
    }
    if image.extent.width != certificate.width || image.extent.height != certificate.height {
        return Err(ObjectThresholdError::InvalidRange);
    }
    let width = image.extent.width;
    let height = image.extent.height;
    let pixel_count = width
        .checked_mul(height)
        .filter(|count| *count < u32::MAX)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let label_bytes = u64::from(pixel_count + 1)
        .checked_mul(4)
        .ok_or(ObjectThresholdError::InvalidRange)?;
    let marker_desc = graph
        .buffer_desc(markers)
        .ok_or(fluxen_gpu::GraphError::UnknownBuffer { buffer: markers })?;
    if marker_desc.size != label_bytes || !marker_desc.usage.contains(BufferUsage::STORAGE) {
        return Err(ObjectThresholdError::InvalidRange);
    }
    let output = graph.create_buffer(BufferDesc::new(
        label_bytes,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    ))?;
    let shader = ShaderId::new("motionforge.object_watershed.tile_local_independent");
    graph.register_wgsl(
        shader.clone(),
        include_str!("shaders/object_watershed_tile_local.wgsl"),
    )?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "solve certified independent watershed tiles".into(),
        shader,
        reads: vec![foreground],
        writes: vec![],
        buffer_bindings: vec![
            BufferBinding::storage(1, markers, Access::Read),
            BufferBinding::storage(2, output, Access::Write),
        ],
        buffer_reads: vec![markers],
        buffer_writes: vec![output],
        workgroups: [width.div_ceil(TILE_SIZE), height.div_ceil(TILE_SIZE), 1],
        parameters: vec![],
    })?;
    Ok(output)
}
