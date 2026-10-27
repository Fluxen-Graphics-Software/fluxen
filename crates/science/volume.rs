//! Bounded host-side three-dimensional connected-component foundations.

use motionforge_core::PhysicalCalibration;

/// Errors returned by three-dimensional mask and measurement operations.
#[derive(Clone, Debug, PartialEq)]
pub enum VolumeError {
    /// At least one volume extent is zero or the checked product cannot fit host memory.
    InvalidExtent,
    /// Storage length differs from the declared dimensions.
    LengthMismatch { expected: usize, actual: usize },
    /// The reserved sentinel label was supplied or generated.
    InvalidLabel,
}

impl std::fmt::Display for VolumeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidExtent => {
                formatter.write_str("volume extent must be non-zero and fit host memory")
            }
            Self::LengthMismatch { expected, actual } => {
                write!(formatter, "expected {expected} voxels, received {actual}")
            }
            Self::InvalidLabel => formatter.write_str("volume label is reserved or exhausted"),
        }
    }
}

impl std::error::Error for VolumeError {}

/// Foreground connectivity in a three-dimensional voxel grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VolumeConnectivity {
    /// Face-neighbour connectivity.
    Six,
    /// Face- and edge-neighbour connectivity.
    Eighteen,
    /// Face-, edge-, and corner-neighbour connectivity.
    TwentySix,
}

/// Owned row-major binary volume in `z, y, x` storage order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VolumeMask {
    width: u32,
    height: u32,
    depth: u32,
    values: Vec<u8>,
}

impl VolumeMask {
    /// Creates a normalized binary volume from zero/background and non-zero/foreground values.
    pub fn new(width: u32, height: u32, depth: u32, values: Vec<u8>) -> Result<Self, VolumeError> {
        let expected = checked_len(width, height, depth)?;
        if values.len() != expected {
            return Err(VolumeError::LengthMismatch {
                expected,
                actual: values.len(),
            });
        }
        Ok(Self {
            width,
            height,
            depth,
            values: values
                .into_iter()
                .map(|value| u8::from(value != 0))
                .collect(),
        })
    }

    /// Volume dimensions in `[x, y, z]` order.
    pub const fn extent(&self) -> [u32; 3] {
        [self.width, self.height, self.depth]
    }

    /// Normalized voxel values in `z, y, x` storage order.
    pub fn values(&self) -> &[u8] {
        &self.values
    }

    /// Returns whether a voxel is foreground.
    pub fn is_foreground(&self, x: u32, y: u32, z: u32) -> bool {
        self.values[index(x, y, z, self.width, self.height)] != 0
    }
}

/// Owned row-major three-dimensional canonical label volume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VolumeLabelImage {
    width: u32,
    height: u32,
    depth: u32,
    labels: Vec<u32>,
}

impl VolumeLabelImage {
    /// Creates a label volume and reserves zero for background.
    pub fn new(width: u32, height: u32, depth: u32, labels: Vec<u32>) -> Result<Self, VolumeError> {
        let expected = checked_len(width, height, depth)?;
        if labels.len() != expected {
            return Err(VolumeError::LengthMismatch {
                expected,
                actual: labels.len(),
            });
        }
        if labels.contains(&u32::MAX) {
            return Err(VolumeError::InvalidLabel);
        }
        Ok(Self {
            width,
            height,
            depth,
            labels,
        })
    }

    /// Volume dimensions in `[x, y, z]` order.
    pub const fn extent(&self) -> [u32; 3] {
        [self.width, self.height, self.depth]
    }

    /// Canonical labels in `z, y, x` storage order.
    pub fn labels(&self) -> &[u32] {
        &self.labels
    }

    /// Returns one label value.
    pub fn get(&self, x: u32, y: u32, z: u32) -> u32 {
        self.labels[index(x, y, z, self.width, self.height)]
    }
}

/// Computes deterministic compact 3D connected components.
pub fn connected_components_3d(
    mask: &VolumeMask,
    connectivity: VolumeConnectivity,
) -> Result<VolumeLabelImage, VolumeError> {
    let mut labels = vec![0; mask.values.len()];
    let mut next_label = 1u32;
    for start in 0..labels.len() {
        if mask.values[start] == 0 || labels[start] != 0 {
            continue;
        }
        let mut queue = std::collections::VecDeque::from([start]);
        labels[start] = next_label;
        while let Some(current) = queue.pop_front() {
            let (x, y, z) = coordinates(current, mask.width, mask.height);
            for (nx, ny, nz) in
                neighbors(x, y, z, mask.width, mask.height, mask.depth, connectivity)
            {
                let neighbor = index(nx, ny, nz, mask.width, mask.height);
                if mask.values[neighbor] != 0 && labels[neighbor] == 0 {
                    labels[neighbor] = next_label;
                    queue.push_back(neighbor);
                }
            }
        }
        next_label = next_label.checked_add(1).ok_or(VolumeError::InvalidLabel)?;
    }
    VolumeLabelImage::new(mask.width, mask.height, mask.depth, labels)
}

/// Calibration-aware measurement row for one 3D connected component.
#[derive(Clone, Debug, PartialEq)]
pub struct VolumeRegionRecord {
    /// Canonical non-zero label.
    pub id: u32,
    /// Number of foreground voxels.
    pub voxel_count: u64,
    /// Calibrated voxel volume when calibration was provided.
    pub physical_volume: Option<f64>,
    /// Voxel-space centroid in `[x, y, z]` order.
    pub centroid: [f64; 3],
    /// Physical centroid when calibration was provided.
    pub physical_centroid: Option<[f64; 3]>,
    /// Half-open voxel bounds `[min_x, min_y, min_z, max_x, max_y, max_z]`.
    pub bounds: [u32; 6],
}

/// Deterministic 3D region measurements ordered by canonical label.
#[derive(Clone, Debug, PartialEq)]
pub struct VolumeRegionTable {
    records: Vec<VolumeRegionRecord>,
    calibration: Option<PhysicalCalibration>,
}

impl VolumeRegionTable {
    /// Measures 3D labels using optional physical calibration.
    pub fn from_labels(
        labels: &VolumeLabelImage,
        calibration: Option<PhysicalCalibration>,
    ) -> Self {
        let max_label = labels.labels.iter().copied().max().unwrap_or(0);
        let mut records = Vec::new();
        for id in 1..=max_label {
            let mut count = 0u64;
            let mut sums = [0.0; 3];
            let mut minimum = [labels.width, labels.height, labels.depth];
            let mut maximum = [0; 3];
            for (flat_index, &label) in labels.labels.iter().enumerate() {
                if label != id {
                    continue;
                }
                let (x, y, z) = coordinates(flat_index, labels.width, labels.height);
                count += 1;
                sums[0] += x as f64;
                sums[1] += y as f64;
                sums[2] += z as f64;
                minimum[0] = minimum[0].min(x);
                minimum[1] = minimum[1].min(y);
                minimum[2] = minimum[2].min(z);
                maximum[0] = maximum[0].max(x);
                maximum[1] = maximum[1].max(y);
                maximum[2] = maximum[2].max(z);
            }
            if count == 0 {
                continue;
            }
            let centroid = [
                sums[0] / count as f64,
                sums[1] / count as f64,
                sums[2] / count as f64,
            ];
            let physical_volume = calibration.map(|calibration| {
                count as f64
                    * calibration.spacing[0]
                    * calibration.spacing[1]
                    * calibration.spacing[2]
            });
            let physical_centroid = calibration.map(|calibration| {
                [
                    calibration.origin[0] + centroid[0] * calibration.spacing[0],
                    calibration.origin[1] + centroid[1] * calibration.spacing[1],
                    calibration.origin[2] + centroid[2] * calibration.spacing[2],
                ]
            });
            records.push(VolumeRegionRecord {
                id,
                voxel_count: count,
                physical_volume,
                centroid,
                physical_centroid,
                bounds: [
                    minimum[0],
                    minimum[1],
                    minimum[2],
                    maximum[0] + 1,
                    maximum[1] + 1,
                    maximum[2] + 1,
                ],
            });
        }
        Self {
            records,
            calibration,
        }
    }

    /// Returns records ordered by canonical label.
    pub fn records(&self) -> &[VolumeRegionRecord] {
        &self.records
    }

    /// Returns optional calibration attached during measurement.
    pub fn calibration(&self) -> Option<PhysicalCalibration> {
        self.calibration
    }
}

fn checked_len(width: u32, height: u32, depth: u32) -> Result<usize, VolumeError> {
    if width == 0 || height == 0 || depth == 0 {
        return Err(VolumeError::InvalidExtent);
    }
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|area| area.checked_mul(depth as usize))
        .ok_or(VolumeError::InvalidExtent)
}

fn index(x: u32, y: u32, z: u32, width: u32, height: u32) -> usize {
    ((z as usize * height as usize + y as usize) * width as usize) + x as usize
}

fn coordinates(index: usize, width: u32, height: u32) -> (u32, u32, u32) {
    let plane = width as usize * height as usize;
    let z = index / plane;
    let remainder = index % plane;
    let y = remainder / width as usize;
    let x = remainder % width as usize;
    (x as u32, y as u32, z as u32)
}

fn neighbors(
    x: u32,
    y: u32,
    z: u32,
    width: u32,
    height: u32,
    depth: u32,
    connectivity: VolumeConnectivity,
) -> Vec<(u32, u32, u32)> {
    let mut output = Vec::with_capacity(26);
    for dz in -1i32..=1 {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let changed_axes = u8::from(dx != 0) + u8::from(dy != 0) + u8::from(dz != 0);
                if changed_axes == 0
                    || matches!(connectivity, VolumeConnectivity::Six) && changed_axes != 1
                    || matches!(connectivity, VolumeConnectivity::Eighteen) && changed_axes == 3
                {
                    continue;
                }
                let nx = x as i32 + dx;
                let ny = y as i32 + dy;
                let nz = z as i32 + dz;
                if nx >= 0
                    && ny >= 0
                    && nz >= 0
                    && nx < width as i32
                    && ny < height as i32
                    && nz < depth as i32
                {
                    output.push((nx as u32, ny as u32, nz as u32));
                }
            }
        }
    }
    output
}
