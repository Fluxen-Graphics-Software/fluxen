//! Scientific data descriptors shared by processing and transport layers.

use std::fmt;

/// Scalar storage type for scientific tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarType {
    /// Unsigned 8-bit integer.
    U8,
    /// Unsigned 16-bit integer.
    U16,
    /// Signed 32-bit integer.
    I32,
    /// Unsigned 32-bit integer.
    U32,
    /// 16-bit floating-point value.
    F16,
    /// 32-bit floating-point value.
    F32,
}

impl ScalarType {
    /// Returns the packed byte width when the scalar is host-representable.
    pub const fn byte_size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 | Self::F16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
        }
    }
}

/// Named scientific tensor axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AxisType {
    /// Time or frame index.
    T,
    /// Channel index.
    C,
    /// Depth or plane index.
    Z,
    /// Vertical spatial index.
    Y,
    /// Horizontal spatial index.
    X,
}

/// One named axis and its extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Axis {
    /// Semantic role of the axis.
    pub kind: AxisType,
    /// Number of positions along the axis; constructors reject zero.
    pub length: u64,
}

impl Axis {
    /// Creates a non-empty named axis.
    pub const fn new(kind: AxisType, length: u64) -> Result<Self, ScientificDescriptorError> {
        if length == 0 {
            Err(ScientificDescriptorError::ZeroAxis { axis: kind })
        } else {
            Ok(Self { kind, length })
        }
    }
}

/// Explicit axis order for a tensor.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AxisSet(Vec<Axis>);

impl AxisSet {
    /// Creates an axis set and rejects duplicate or empty axes.
    pub fn new(axes: Vec<Axis>) -> Result<Self, ScientificDescriptorError> {
        if axes.is_empty() {
            return Err(ScientificDescriptorError::EmptyAxes);
        }
        for (index, axis) in axes.iter().enumerate() {
            if axes[..index]
                .iter()
                .any(|previous| previous.kind == axis.kind)
            {
                return Err(ScientificDescriptorError::DuplicateAxis { axis: axis.kind });
            }
            if axis.length == 0 {
                return Err(ScientificDescriptorError::ZeroAxis { axis: axis.kind });
            }
        }
        Ok(Self(axes))
    }
    /// Returns axes in storage order.
    pub fn as_slice(&self) -> &[Axis] {
        &self.0
    }
    /// Returns the number of axes.
    pub const fn len(&self) -> usize {
        self.0.len()
    }
    /// Returns whether no axes are present.
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// Finds an axis by semantic kind.
    pub fn get(&self, kind: AxisType) -> Option<Axis> {
        self.0.iter().copied().find(|axis| axis.kind == kind)
    }
}

/// Tensor memory layout. Explicit strides are measured in bytes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum TensorLayout {
    /// Channel-only layout.
    C,
    /// Channel, height, width ordering.
    CHW,
    /// Height, width, channel ordering.
    HWC,
    /// Batch, channel, height, width ordering.
    NCHW,
    /// Batch, height, width, channel ordering.
    NHWC,
    /// Explicit byte stride for each axis in descriptor order.
    Strided(Vec<u64>),
}

/// Validated logical tensor descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorDesc {
    /// Scalar representation of one element.
    pub scalar: ScalarType,
    /// Named dimensions in storage order.
    pub axes: AxisSet,
    /// Declared layout or explicit byte strides.
    pub layout: TensorLayout,
    /// Byte strides corresponding to the axes.
    pub strides: Vec<u64>,
}

impl TensorDesc {
    /// Creates a descriptor with explicit or contiguous byte strides.
    ///
    /// Explicit strides must be nonzero and match the axis count. Named layouts derive
    /// contiguous strides in axis order; this constructor does not validate axis names against
    /// the chosen layout.
    pub fn new(
        scalar: ScalarType,
        axes: AxisSet,
        layout: TensorLayout,
    ) -> Result<Self, ScientificDescriptorError> {
        let rank = axes.len();
        if let TensorLayout::Strided(strides) = &layout
            && (strides.len() != rank || strides.contains(&0))
        {
            return Err(ScientificDescriptorError::InvalidStrides);
        }
        let strides = match &layout {
            TensorLayout::Strided(strides) => strides.clone(),
            _ => contiguous_strides(&axes, scalar.byte_size()),
        };
        Ok(Self {
            scalar,
            axes,
            layout,
            strides,
        })
    }
    /// Returns the checked packed element size in bytes, regardless of explicit strides.
    ///
    /// A strided allocation may require more storage than this packed size.
    pub fn byte_len(&self) -> Result<u64, ScientificDescriptorError> {
        let elements = self
            .axes
            .as_slice()
            .iter()
            .try_fold(1u64, |size, axis| size.checked_mul(axis.length))
            .ok_or(ScientificDescriptorError::SizeOverflow)?;
        elements
            .checked_mul(self.scalar.byte_size() as u64)
            .ok_or(ScientificDescriptorError::SizeOverflow)
    }
}

fn contiguous_strides(axes: &AxisSet, element_size: usize) -> Vec<u64> {
    let mut strides = vec![0; axes.len()];
    let mut stride = element_size as u64;
    for (index, axis) in axes.as_slice().iter().enumerate().rev() {
        strides[index] = stride;
        stride = stride.saturating_mul(axis.length);
    }
    strides
}

/// Units used by physical pixel and voxel spacing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Unit {
    /// No physical unit is specified.
    Unitless,
    /// Nanometers.
    Nanometer,
    /// Micrometers.
    Micrometer,
    /// Millimeters.
    Millimeter,
    /// Centimeters.
    Centimeter,
    /// Meters.
    Meter,
}

/// Physical calibration for image coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalCalibration {
    /// Positive spacing along the three coordinate dimensions, in `unit`.
    pub spacing: [f64; 3],
    /// Coordinate origin in `unit`.
    pub origin: [f64; 3],
    /// Unit shared by spacing and origin.
    pub unit: Unit,
}

impl PhysicalCalibration {
    /// Explicitly marks an image as uncalibrated.
    pub const fn unitless() -> Self {
        Self {
            spacing: [1.0; 3],
            origin: [0.0; 3],
            unit: Unit::Unitless,
        }
    }
    /// Creates calibrated spacing and origin in the selected unit.
    pub fn new(
        spacing: [f64; 3],
        origin: [f64; 3],
        unit: Unit,
    ) -> Result<Self, ScientificDescriptorError> {
        if spacing
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
            || origin.iter().any(|value| !value.is_finite())
        {
            return Err(ScientificDescriptorError::InvalidCalibration);
        }
        Ok(Self {
            spacing,
            origin,
            unit,
        })
    }
}

/// Coordinate transform attached to a scientific image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CoordinateTransform {
    /// Coordinates are unchanged.
    Identity,
    /// Coordinates use an explicitly supplied affine matrix.
    Affine(AffineTransform),
}

/// A row-major 3x3 affine transform in homogeneous coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffineTransform {
    /// Row-major matrix coefficients in homogeneous coordinates.
    pub matrix: [f64; 9],
}

impl AffineTransform {
    /// Creates an affine transform after validating finite coefficients.
    pub fn new(matrix: [f64; 9]) -> Result<Self, ScientificDescriptorError> {
        if matrix.iter().all(|value| value.is_finite()) {
            Ok(Self { matrix })
        } else {
            Err(ScientificDescriptorError::InvalidTransform)
        }
    }
}

/// Semantic scientific image metadata without owning pixels or backend resources.
#[derive(Clone, Debug, PartialEq)]
pub struct ScientificImageDesc {
    /// Logical tensor dimensions, scalar type, and memory layout.
    pub tensor: TensorDesc,
    /// Physical coordinate spacing and origin.
    pub calibration: PhysicalCalibration,
    /// Coordinate transform associated with the image.
    pub transform: CoordinateTransform,
}

impl ScientificImageDesc {
    /// Creates a descriptor with explicit calibration and coordinate transform.
    pub fn new(
        tensor: TensorDesc,
        calibration: PhysicalCalibration,
        transform: CoordinateTransform,
    ) -> Self {
        Self {
            tensor,
            calibration,
            transform,
        }
    }
}

/// Errors returned by scientific descriptors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScientificDescriptorError {
    /// An axis set must contain at least one axis.
    EmptyAxes,
    /// A dimension has zero length.
    ZeroAxis {
        /// Semantic kind of the empty dimension.
        axis: AxisType,
    },
    /// An axis kind occurs more than once.
    DuplicateAxis {
        /// Semantic kind that was repeated.
        axis: AxisType,
    },
    /// Explicit strides have the wrong rank or contain zero.
    InvalidStrides,
    /// The packed element count or byte length exceeds `u64`.
    SizeOverflow,
    /// Spacing is nonpositive or calibration contains non-finite values.
    InvalidCalibration,
    /// A transform coefficient is non-finite.
    InvalidTransform,
}

impl fmt::Display for ScientificDescriptorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyAxes => f.write_str("tensor must declare at least one axis"),
            Self::ZeroAxis { axis } => write!(f, "axis {axis:?} must be non-zero"),
            Self::DuplicateAxis { axis } => write!(f, "axis {axis:?} is declared more than once"),
            Self::InvalidStrides => f.write_str("strides must match rank and be non-zero"),
            Self::SizeOverflow => f.write_str("tensor byte size overflowed u64"),
            Self::InvalidCalibration => {
                f.write_str("calibration values must be finite and spacing must be positive")
            }
            Self::InvalidTransform => {
                f.write_str("coordinate transform coefficients must be finite")
            }
        }
    }
}
impl std::error::Error for ScientificDescriptorError {}
