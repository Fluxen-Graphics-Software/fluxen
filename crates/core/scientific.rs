//! Scientific data descriptors shared by processing and transport layers.

use std::fmt;

/// Scalar storage type for scientific tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarType {
    U8,
    U16,
    I32,
    U32,
    F16,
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
    T,
    C,
    Z,
    Y,
    X,
}

/// One named axis and its extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Axis {
    pub kind: AxisType,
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
    C,
    CHW,
    HWC,
    NCHW,
    NHWC,
    Strided(Vec<u64>),
}

/// Validated logical tensor descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorDesc {
    pub scalar: ScalarType,
    pub axes: AxisSet,
    pub layout: TensorLayout,
    pub strides: Vec<u64>,
}

impl TensorDesc {
    /// Creates a descriptor with checked shape/layout and contiguous byte strides.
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
    /// Returns the checked number of packed bytes.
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
    Unitless,
    Nanometer,
    Micrometer,
    Millimeter,
    Centimeter,
    Meter,
}

/// Physical calibration for image coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalCalibration {
    pub spacing: [f64; 3],
    pub origin: [f64; 3],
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
    Identity,
    Affine(AffineTransform),
}

/// A row-major 3x3 affine transform in homogeneous coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffineTransform {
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
    pub tensor: TensorDesc,
    pub calibration: PhysicalCalibration,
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
    EmptyAxes,
    ZeroAxis { axis: AxisType },
    DuplicateAxis { axis: AxisType },
    InvalidStrides,
    SizeOverflow,
    InvalidCalibration,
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
