use std::collections::{BTreeMap, HashMap, VecDeque};

use fluxen_core::scientific::{AxisSet, AxisType, PhysicalCalibration, ScalarType};

/// Errors returned by the logical scientific dataset contracts.
#[derive(Clone, Debug, PartialEq)]
pub enum DatasetError {
    /// The dataset is missing an X or Y axis.
    MissingSpatialAxis,
    /// Axes do not follow canonical `T,C,Z,Y,X` order.
    InvalidAxisOrder,
    /// Calibration contains an invalid origin or spacing.
    InvalidCalibration,
    /// At least one chunk dimension is zero.
    EmptyChunkShape,
    /// A chunk coordinate lies outside the dataset.
    InvalidChunkCoordinate {
        /// Chunk coordinate rejected by the dataset.
        coord: ChunkCoord,
    },
    /// Dataset geometry or storage arithmetic overflowed.
    ArithmeticOverflow,
    /// Chunk bytes do not match the declared chunk geometry.
    ChunkByteLength {
        /// Required chunk size in bytes.
        expected: usize,
        /// Number of bytes supplied.
        actual: usize,
    },
    /// A chunk request does not match its coordinate.
    ChunkCoordinateMismatch,
    /// Spatial bounds are empty.
    EmptySpatialBounds,
    /// Label count does not match the tile geometry.
    LabelLengthMismatch {
        /// Required number of labels.
        expected: usize,
        /// Number of labels supplied.
        actual: usize,
    },
    /// A label uses the reserved maximum value.
    InvalidLabel,
    /// The scheduler resident-chunk capacity is zero.
    InvalidSchedulerConfig,
}

impl std::fmt::Display for DatasetError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingSpatialAxis => formatter.write_str("dataset must declare X and Y axes"),
            Self::InvalidAxisOrder => {
                formatter.write_str("dataset axes must follow the canonical T,C,Z,Y,X order")
            }
            Self::InvalidCalibration => formatter.write_str(
                "dataset calibration must have finite origins and positive finite spacing",
            ),
            Self::EmptyChunkShape => formatter.write_str("chunk shape values must be non-zero"),
            Self::InvalidChunkCoordinate { coord } => {
                write!(
                    formatter,
                    "chunk coordinate {:?} is outside the dataset",
                    coord.0
                )
            }
            Self::ArithmeticOverflow => formatter.write_str("dataset geometry overflowed"),
            Self::ChunkByteLength { expected, actual } => {
                write!(
                    formatter,
                    "chunk requires {expected} bytes, received {actual}"
                )
            }
            Self::ChunkCoordinateMismatch => {
                formatter.write_str("chunk bounds do not match its coordinate")
            }
            Self::EmptySpatialBounds => formatter.write_str("spatial bounds must be non-empty"),
            Self::LabelLengthMismatch { expected, actual } => {
                write!(
                    formatter,
                    "label tile requires {expected} values, received {actual}"
                )
            }
            Self::InvalidLabel => formatter.write_str("label values may not use u32::MAX"),
            Self::InvalidSchedulerConfig => {
                formatter.write_str("scheduler residency capacity must be non-zero")
            }
        }
    }
}

impl std::error::Error for DatasetError {}

/// Logical metadata for a multidimensional scientific dataset.
///
/// This is intentionally independent of OME-TIFF, OME-Zarr, host allocations, and GPU handles.
/// Format adapters can translate their metadata into this contract without making a format
/// parser part of the neutral scientific crate.
#[derive(Clone, Debug, PartialEq)]
pub struct DatasetDesc {
    scalar: ScalarType,
    axes: AxisSet,
    calibration: PhysicalCalibration,
}

impl DatasetDesc {
    /// Creates a dataset descriptor with canonical `T,C,Z,Y,X` axis ordering.
    pub fn new(
        scalar: ScalarType,
        axes: AxisSet,
        calibration: PhysicalCalibration,
    ) -> Result<Self, DatasetError> {
        PhysicalCalibration::new(calibration.spacing, calibration.origin, calibration.unit)
            .map_err(|_| DatasetError::InvalidCalibration)?;
        if axes.get(AxisType::X).is_none() || axes.get(AxisType::Y).is_none() {
            return Err(DatasetError::MissingSpatialAxis);
        }
        let order = [
            AxisType::T,
            AxisType::C,
            AxisType::Z,
            AxisType::Y,
            AxisType::X,
        ];
        let mut previous = 0;
        for axis in axes.as_slice() {
            let position = order
                .iter()
                .position(|candidate| *candidate == axis.kind)
                .ok_or(DatasetError::InvalidAxisOrder)?;
            if position < previous {
                return Err(DatasetError::InvalidAxisOrder);
            }
            previous = position;
        }
        Ok(Self {
            scalar,
            axes,
            calibration,
        })
    }

    /// Returns the scalar storage type.
    pub const fn scalar(&self) -> ScalarType {
        self.scalar
    }

    /// Returns axes and their lengths in the declared storage order.
    pub fn axes(&self) -> &AxisSet {
        &self.axes
    }

    /// Returns physical spacing and origin metadata.
    pub const fn calibration(&self) -> PhysicalCalibration {
        self.calibration
    }

    /// Returns canonical lengths for `T,C,Z,Y,X`; omitted leading dimensions are one.
    pub fn shape(&self) -> [u64; 5] {
        [
            AxisType::T,
            AxisType::C,
            AxisType::Z,
            AxisType::Y,
            AxisType::X,
        ]
        .map(|axis| self.axes.get(axis).map_or(1, |value| value.length))
    }

    /// Returns the number of scalar elements without allocating a full image.
    pub fn element_count(&self) -> Result<u64, DatasetError> {
        self.shape().into_iter().try_fold(1u64, |total, value| {
            total
                .checked_mul(value)
                .ok_or(DatasetError::ArithmeticOverflow)
        })
    }

    /// Enumerates bounded chunks in deterministic `T,C,Z,Y,X` row-major order.
    pub fn chunks(&self, shape: ChunkShape) -> Result<ChunkIter, DatasetError> {
        ChunkIter::new(self.clone(), shape)
    }

    /// Creates a bounded logical scheduler without allocating pixel storage.
    pub fn scheduler(
        &self,
        shape: ChunkShape,
        config: SchedulerConfig,
    ) -> Result<ChunkScheduler, DatasetError> {
        ChunkScheduler::new(self.clone(), shape, config)
    }

    /// Resolves one chunk coordinate into its clipped dataset bounds.
    pub fn chunk_request(
        &self,
        shape: ChunkShape,
        coord: ChunkCoord,
    ) -> Result<ChunkRequest, DatasetError> {
        make_request(self, shape, coord)
    }
}

/// Number of scalar elements in one logical chunk along `T,C,Z,Y,X`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChunkShape([u64; 5]);

impl ChunkShape {
    /// Creates a non-empty chunk shape.
    pub fn new(values: [u64; 5]) -> Result<Self, DatasetError> {
        if values.contains(&0) {
            Err(DatasetError::EmptyChunkShape)
        } else {
            Ok(Self(values))
        }
    }

    /// Returns the shape in canonical `T,C,Z,Y,X` order.
    pub const fn as_array(self) -> [u64; 5] {
        self.0
    }
}

/// Coordinate of a logical chunk in canonical `T,C,Z,Y,X` order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChunkCoord([u64; 5]);

impl ChunkCoord {
    /// Creates a chunk coordinate.
    pub const fn new(values: [u64; 5]) -> Self {
        Self(values)
    }

    /// Returns the coordinate in canonical order.
    pub const fn as_array(self) -> [u64; 5] {
        self.0
    }
}

/// Half-open multidimensional chunk bounds in canonical `T,C,Z,Y,X` order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChunkBounds {
    origin: [u64; 5],
    extent: [u64; 5],
}

impl ChunkBounds {
    /// Creates bounds after validating non-empty extents.
    pub fn new(origin: [u64; 5], extent: [u64; 5]) -> Result<Self, DatasetError> {
        if extent.contains(&0) {
            return Err(DatasetError::EmptyChunkShape);
        }
        Ok(Self { origin, extent })
    }

    /// Returns the first element coordinate.
    pub const fn origin(self) -> [u64; 5] {
        self.origin
    }

    /// Returns the bounded extent.
    pub const fn extent(self) -> [u64; 5] {
        self.extent
    }

    /// Returns the scalar count in the bounds.
    pub fn element_count(self) -> Result<u64, DatasetError> {
        self.extent.into_iter().try_fold(1u64, |total, value| {
            total
                .checked_mul(value)
                .ok_or(DatasetError::ArithmeticOverflow)
        })
    }
}

/// A chunk coordinate together with its clipped bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkRequest {
    coord: ChunkCoord,
    bounds: ChunkBounds,
}

impl ChunkRequest {
    /// Returns the chunk coordinate.
    pub const fn coord(self) -> ChunkCoord {
        self.coord
    }

    /// Returns the clipped dataset bounds.
    pub const fn bounds(self) -> ChunkBounds {
        self.bounds
    }
}

/// Iterates chunk requests without reading or allocating pixel payloads.
pub struct ChunkIter {
    requests: Vec<ChunkRequest>,
    next: usize,
}

impl ChunkIter {
    fn new(dataset: DatasetDesc, shape: ChunkShape) -> Result<Self, DatasetError> {
        let counts = chunk_counts(dataset.shape(), shape.0)?;
        let total = counts.into_iter().try_fold(1usize, |total, value| {
            total
                .checked_mul(value as usize)
                .ok_or(DatasetError::ArithmeticOverflow)
        })?;
        let mut requests = Vec::with_capacity(total);
        for index in 0..total {
            let mut remainder = index as u64;
            let mut coord = [0; 5];
            for dimension in (0..5).rev() {
                coord[dimension] = remainder % counts[dimension];
                remainder /= counts[dimension];
            }
            requests.push(make_request(&dataset, shape, ChunkCoord(coord))?);
        }
        Ok(Self { requests, next: 0 })
    }
}

impl Iterator for ChunkIter {
    type Item = Result<ChunkRequest, DatasetError>;

    fn next(&mut self) -> Option<Self::Item> {
        let request = self.requests.get(self.next).copied();
        self.next = self.next.saturating_add(1);
        request.map(Ok)
    }
}

/// Scheduler configuration for bounded chunk residency and look-ahead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// Maximum number of chunk coordinates retained as resident.
    pub max_resident_chunks: usize,
    /// Number of future requests considered for prefetch.
    pub prefetch_distance: usize,
}

impl SchedulerConfig {
    /// Creates a scheduler configuration.
    pub const fn new(max_resident_chunks: usize, prefetch_distance: usize) -> Self {
        Self {
            max_resident_chunks,
            prefetch_distance,
        }
    }
}

/// Observable scheduler counters for host or backend telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedulerMetrics {
    /// Number of direct chunk requests admitted, excluding prefetch admissions.
    pub requested: u64,
    /// Number of prefetch admissions.
    pub prefetched: u64,
    /// Number of admissions already present in the resident set.
    pub cache_hits: u64,
    /// Number of admissions absent from the resident set.
    pub cache_misses: u64,
    /// Number of resident coordinates evicted.
    pub evicted: u64,
    /// Largest number of simultaneously resident chunk coordinates.
    pub peak_resident: usize,
}

/// Bounded, deterministic chunk scheduler. It tracks coordinates only; residency is a host policy
/// signal and never implies allocation of a full dataset or a GPU resource.
pub struct ChunkScheduler {
    requests: Vec<ChunkRequest>,
    next: usize,
    config: SchedulerConfig,
    resident: VecDeque<ChunkCoord>,
    metrics: SchedulerMetrics,
}

impl ChunkScheduler {
    fn new(
        dataset: DatasetDesc,
        shape: ChunkShape,
        config: SchedulerConfig,
    ) -> Result<Self, DatasetError> {
        if config.max_resident_chunks == 0 {
            return Err(DatasetError::InvalidSchedulerConfig);
        }
        let requests = dataset.chunks(shape)?.collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            requests,
            next: 0,
            config,
            resident: VecDeque::new(),
            metrics: SchedulerMetrics::default(),
        })
    }

    fn next_request(&mut self) -> Option<Result<ChunkRequest, DatasetError>> {
        let request = self.requests.get(self.next).copied()?;
        self.next += 1;
        self.admit(request.coord, false);
        for offset in 1..=self.config.prefetch_distance {
            if let Some(prefetched) = self.requests.get(self.next + offset - 1) {
                self.admit(prefetched.coord, true);
            }
        }
        Some(Ok(request))
    }

    /// Returns currently admitted coordinates in least-recently-admitted order.
    pub fn resident(&self) -> Vec<ChunkCoord> {
        self.resident.iter().copied().collect()
    }

    /// Returns scheduler telemetry.
    pub const fn metrics(&self) -> SchedulerMetrics {
        self.metrics
    }

    fn admit(&mut self, coord: ChunkCoord, prefetched: bool) {
        if self.resident.contains(&coord) {
            self.metrics.cache_hits += 1;
        } else {
            self.metrics.cache_misses += 1;
            self.resident.push_back(coord);
            if self.resident.len() > self.config.max_resident_chunks {
                self.resident.pop_front();
                self.metrics.evicted += 1;
            }
            self.metrics.peak_resident = self.metrics.peak_resident.max(self.resident.len());
        }
        if prefetched {
            self.metrics.prefetched += 1;
        } else {
            self.metrics.requested += 1;
        }
    }
}

impl Iterator for ChunkScheduler {
    type Item = Result<ChunkRequest, DatasetError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_request()
    }
}

/// Owned chunk payload returned by a reader.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    request: ChunkRequest,
    bytes: Vec<u8>,
}

impl Chunk {
    /// Creates an owned chunk payload for an already validated request.
    pub fn from_bytes(request: ChunkRequest, bytes: Vec<u8>) -> Self {
        Self { request, bytes }
    }

    /// Returns the logical request associated with this payload.
    pub const fn request(&self) -> ChunkRequest {
        self.request
    }

    /// Returns the owned packed payload.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Adapter-independent read contract for a chunked dataset.
pub trait ChunkReader {
    /// Reads one bounded chunk payload.
    fn read_chunk(&self, coord: ChunkCoord) -> Result<Chunk, DatasetError>;
}

/// Adapter-independent write contract for a chunked dataset.
pub trait ChunkWriter {
    /// Writes one bounded chunk payload.
    fn write_chunk(&mut self, chunk: Chunk) -> Result<(), DatasetError>;
}

/// Deterministic in-memory reader/writer used by contract tests and examples.
#[derive(Clone, Debug)]
pub struct InMemoryDataset {
    desc: DatasetDesc,
    shape: ChunkShape,
    chunks: BTreeMap<ChunkCoord, Vec<u8>>,
}

impl InMemoryDataset {
    /// Creates an empty chunk store; no dataset-sized pixel buffer is allocated.
    pub fn new(desc: DatasetDesc, shape: ChunkShape) -> Result<Self, DatasetError> {
        let _ = desc.chunks(shape)?;
        Ok(Self {
            desc,
            shape,
            chunks: BTreeMap::new(),
        })
    }

    /// Returns the metadata contract.
    pub fn desc(&self) -> &DatasetDesc {
        &self.desc
    }

    /// Returns the storage chunk shape.
    pub const fn chunk_shape(&self) -> ChunkShape {
        self.shape
    }

    /// Writes packed bytes for one coordinate after validating its exact bounded size.
    pub fn write(&mut self, coord: ChunkCoord, bytes: Vec<u8>) -> Result<(), DatasetError> {
        let request = make_request(&self.desc, self.shape, coord)?;
        let expected = request
            .bounds
            .element_count()?
            .checked_mul(self.desc.scalar.byte_size() as u64)
            .ok_or(DatasetError::ArithmeticOverflow)? as usize;
        if bytes.len() != expected {
            return Err(DatasetError::ChunkByteLength {
                expected,
                actual: bytes.len(),
            });
        }
        self.chunks.insert(coord, bytes);
        Ok(())
    }

    /// Reads one stored chunk, preserving its logical bounds.
    pub fn read_chunk(&self, coord: ChunkCoord) -> Result<Chunk, DatasetError> {
        let request = make_request(&self.desc, self.shape, coord)?;
        let bytes = self
            .chunks
            .get(&coord)
            .cloned()
            .ok_or(DatasetError::InvalidChunkCoordinate { coord })?;
        Ok(Chunk { request, bytes })
    }
}

impl ChunkReader for InMemoryDataset {
    fn read_chunk(&self, coord: ChunkCoord) -> Result<Chunk, DatasetError> {
        self.read_chunk(coord)
    }
}

impl ChunkWriter for InMemoryDataset {
    fn write_chunk(&mut self, chunk: Chunk) -> Result<(), DatasetError> {
        if chunk.request != make_request(&self.desc, self.shape, chunk.request.coord)? {
            return Err(DatasetError::ChunkCoordinateMismatch);
        }
        self.write(chunk.request.coord, chunk.bytes)
    }
}

/// Half-open 2D bounds used by spatial tiles and label stitching.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SpatialBounds {
    /// Left edge of the bounds in global pixel coordinates.
    pub x: u32,
    /// Top edge of the bounds in global pixel coordinates.
    pub y: u32,
    /// Width of the bounds in pixels.
    pub width: u32,
    /// Height of the bounds in pixels.
    pub height: u32,
}

impl SpatialBounds {
    /// Creates non-empty spatial bounds.
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Result<Self, DatasetError> {
        if width == 0 || height == 0 {
            Err(DatasetError::EmptySpatialBounds)
        } else if x.checked_add(width).is_none() || y.checked_add(height).is_none() {
            Err(DatasetError::ArithmeticOverflow)
        } else {
            Ok(Self {
                x,
                y,
                width,
                height,
            })
        }
    }
}

/// Per-side overlap/halo in left, top, right, bottom order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileOverlap {
    before: [u32; 2],
    after: [u32; 2],
}

impl TileOverlap {
    /// Creates an overlap contract from `[x, y]` before/after values.
    pub const fn new(before: [u32; 2], after: [u32; 2]) -> Result<Self, DatasetError> {
        Ok(Self { before, after })
    }

    /// Expands and clips a core tile to the dataset's spatial extent.
    pub fn expand(self, core: SpatialBounds, width: u32, height: u32) -> SpatialBounds {
        let left = core.x.saturating_sub(self.before[0]);
        let top = core.y.saturating_sub(self.before[1]);
        let right = core
            .x
            .saturating_add(core.width)
            .saturating_add(self.after[0])
            .min(width);
        let bottom = core
            .y
            .saturating_add(core.height)
            .saturating_add(self.after[1])
            .min(height);
        SpatialBounds {
            x: left,
            y: top,
            width: right.saturating_sub(left),
            height: bottom.saturating_sub(top),
        }
    }
}

/// A tile-local label image with global spatial placement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabelTile {
    bounds: SpatialBounds,
    labels: Vec<u32>,
}

impl LabelTile {
    /// Creates a tile and rejects malformed payloads and reserved labels.
    pub fn new(bounds: SpatialBounds, labels: Vec<u32>) -> Result<Self, DatasetError> {
        SpatialBounds::new(bounds.x, bounds.y, bounds.width, bounds.height)?;
        let expected = (bounds.width as usize)
            .checked_mul(bounds.height as usize)
            .ok_or(DatasetError::ArithmeticOverflow)?;
        if labels.len() != expected {
            return Err(DatasetError::LabelLengthMismatch {
                expected,
                actual: labels.len(),
            });
        }
        if labels.contains(&u32::MAX) {
            return Err(DatasetError::InvalidLabel);
        }
        Ok(Self { bounds, labels })
    }

    /// Returns global tile bounds.
    pub const fn bounds(&self) -> SpatialBounds {
        self.bounds
    }

    /// Returns labels in local row-major order.
    pub fn labels(&self) -> &[u32] {
        &self.labels
    }
}

/// Metrics from deterministic cross-tile label reconciliation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LabelStitchMetrics {
    /// Number of input tiles.
    pub input_tiles: usize,
    /// Number of canonical output components.
    pub output_components: usize,
    /// Number of successful label-pair union operations.
    pub merged_label_pairs: usize,
    /// Number of foreground pixel contributions to already occupied global positions.
    pub overlap_pixels: usize,
}

/// Reconciles overlapping and edge-adjacent labels with four-neighbor semantics.
pub fn canonicalize_label_tiles(tiles: &[LabelTile]) -> Result<Vec<LabelTile>, DatasetError> {
    let (tiles, _) = canonicalize_label_tiles_with_metrics(tiles)?;
    Ok(tiles)
}

/// Reconciles labels and exposes structured evidence about the merge operation.
pub fn canonicalize_label_tiles_with_metrics(
    tiles: &[LabelTile],
) -> Result<(Vec<LabelTile>, LabelStitchMetrics), DatasetError> {
    if tiles.is_empty() {
        return Ok((Vec::new(), LabelStitchMetrics::default()));
    }
    let mut key_ids = HashMap::<(usize, u32), usize>::new();
    let mut keys = Vec::<(usize, u32)>::new();
    let mut pixels = BTreeMap::<(u32, u32), Vec<usize>>::new();
    let mut overlap_pixels = 0;
    for (tile_index, tile) in tiles.iter().enumerate() {
        for (index, &label) in tile.labels.iter().enumerate() {
            if label == 0 {
                continue;
            }
            let key = (tile_index, label);
            let node = if let Some(&node) = key_ids.get(&key) {
                node
            } else {
                let node = keys.len();
                keys.push(key);
                key_ids.insert(key, node);
                node
            };
            let x = tile.bounds.x + index as u32 % tile.bounds.width;
            let y = tile.bounds.y + index as u32 / tile.bounds.width;
            let entry = pixels.entry((x, y)).or_default();
            if !entry.is_empty() {
                overlap_pixels += 1;
            }
            entry.push(node);
        }
    }
    let mut union = DisjointSet::new(keys.len());
    let mut merged_label_pairs = 0;
    for nodes in pixels.values() {
        for pair in nodes.windows(2) {
            if union.union(pair[0], pair[1]) {
                merged_label_pairs += 1;
            }
        }
    }
    let coordinates: Vec<_> = pixels.keys().copied().collect();
    for (x, y) in coordinates {
        for (nx, ny) in [
            Some((x.saturating_sub(1), y)),
            x.checked_add(1).map(|nx| (nx, y)),
            Some((x, y.saturating_sub(1))),
            y.checked_add(1).map(|ny| (x, ny)),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(neighbors) = pixels.get(&(nx, ny)) {
                if (nx, ny) == (x, y) {
                    continue;
                }
                if let Some(current) = pixels.get(&(x, y)) {
                    for &left in current {
                        for &right in neighbors {
                            if union.union(left, right) {
                                merged_label_pairs += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut first_coordinate = BTreeMap::<usize, (u32, u32)>::new();
    for (&coordinate, nodes) in &pixels {
        for &node in nodes {
            let root = union.find(node);
            first_coordinate
                .entry(root)
                .and_modify(|first| *first = (*first).min(coordinate))
                .or_insert(coordinate);
        }
    }
    let mut ordered: Vec<_> = first_coordinate.into_iter().collect();
    ordered.sort_by_key(|(_, coordinate)| (coordinate.1, coordinate.0));
    let canonical = ordered
        .into_iter()
        .enumerate()
        .map(|(index, (root, _))| (root, (index + 1) as u32))
        .collect::<HashMap<_, _>>();
    let output = tiles
        .iter()
        .enumerate()
        .map(|(tile_index, tile)| {
            let labels = tile
                .labels
                .iter()
                .map(|&label| {
                    if label == 0 {
                        0
                    } else {
                        let node = key_ids[&(tile_index, label)];
                        canonical[&union.find(node)]
                    }
                })
                .collect();
            LabelTile {
                bounds: tile.bounds,
                labels,
            }
        })
        .collect();
    Ok((
        output,
        LabelStitchMetrics {
            input_tiles: tiles.len(),
            output_components: canonical.len(),
            merged_label_pairs,
            overlap_pixels,
        },
    ))
}

fn chunk_counts(dataset: [u64; 5], chunk: [u64; 5]) -> Result<[u64; 5], DatasetError> {
    Ok(std::array::from_fn(|dimension| {
        dataset[dimension].div_ceil(chunk[dimension])
    }))
}

fn make_request(
    dataset: &DatasetDesc,
    shape: ChunkShape,
    coord: ChunkCoord,
) -> Result<ChunkRequest, DatasetError> {
    let dataset_shape = dataset.shape();
    let counts = chunk_counts(dataset_shape, shape.0)?;
    if coord
        .0
        .iter()
        .zip(counts)
        .any(|(coordinate, count)| *coordinate >= count)
    {
        return Err(DatasetError::InvalidChunkCoordinate { coord });
    }
    let origin =
        std::array::from_fn(|dimension| coord.0[dimension].saturating_mul(shape.0[dimension]));
    let extent = std::array::from_fn(|dimension| {
        shape.0[dimension].min(dataset_shape[dimension] - origin[dimension])
    });
    Ok(ChunkRequest {
        coord,
        bounds: ChunkBounds { origin, extent },
    })
}

struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl DisjointSet {
    fn new(size: usize) -> Self {
        Self {
            parent: (0..size).collect(),
            rank: vec![0; size],
        }
    }
    fn find(&mut self, value: usize) -> usize {
        if self.parent[value] != value {
            self.parent[value] = self.find(self.parent[value]);
        }
        self.parent[value]
    }
    fn union(&mut self, left: usize, right: usize) -> bool {
        let mut left = self.find(left);
        let mut right = self.find(right);
        if left == right {
            return false;
        }
        if self.rank[left] < self.rank[right] {
            std::mem::swap(&mut left, &mut right);
        }
        self.parent[right] = left;
        if self.rank[left] == self.rank[right] {
            self.rank[left] += 1;
        }
        true
    }
}
