use fluxen_core::ScalarType;
use thiserror::Error;

pub use fluxen_core::TensorLayout;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Axis {
    N,
    C,
    H,
    W,
}

/// Errors from constructing or converting a Fluxen tensor.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum TensorError {
    /// The shape rank does not match the declared layout.
    #[error("tensor layout {layout:?} requires rank {expected}, received {actual}")]
    RankMismatch {
        /// Declared tensor layout.
        layout: TensorLayout,
        /// Rank required by the layout.
        expected: usize,
        /// Rank supplied in the tensor shape.
        actual: usize,
    },
    /// The packed element count does not match the shape.
    #[error("tensor contains {actual} elements, expected {expected}")]
    ElementCountMismatch {
        /// Element count implied by the tensor shape.
        expected: usize,
        /// Number of supplied scalar values.
        actual: usize,
    },
    /// A conversion is not supported for the tensor scalar type.
    #[error("tensor scalar type {scalar:?} cannot be converted by this path")]
    UnsupportedScalarType {
        /// Scalar representation rejected by the conversion.
        scalar: ScalarType,
    },
    /// A layout without named channel and spatial axes cannot be transposed by this path.
    #[error("tensor layout {layout:?} cannot be transposed by this path")]
    UnsupportedLayout {
        /// Layout rejected by the transpose operation.
        layout: TensorLayout,
    },
    /// The byte payload cannot be interpreted as the declared scalar type.
    #[error("tensor byte payload has length {actual}, expected {expected}")]
    ByteLengthMismatch {
        /// Packed byte length required by the shape and scalar type.
        expected: usize,
        /// Number of bytes supplied by the caller.
        actual: usize,
    },
}

/// An owned Fluxen tensor independent of ONNX Runtime storage.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    scalar_type: ScalarType,
    shape: Vec<usize>,
    layout: TensorLayout,
    bytes: Vec<u8>,
}

impl Tensor {
    /// Creates an owned `f32` tensor with an explicit shape and layout.
    pub fn f32(
        shape: Vec<usize>,
        layout: TensorLayout,
        values: Vec<f32>,
    ) -> Result<Self, TensorError> {
        let expected = checked_element_count(&shape)?;
        if expected != values.len() {
            return Err(TensorError::ElementCountMismatch {
                expected,
                actual: values.len(),
            });
        }
        let mut bytes = Vec::with_capacity(values.len() * ScalarType::F32.byte_size());
        for value in values {
            bytes.extend_from_slice(&value.to_ne_bytes());
        }
        Self::from_bytes(ScalarType::F32, shape, layout, bytes)
    }

    /// Creates an owned tensor from native-endian packed scalar bytes.
    pub fn from_bytes(
        scalar_type: ScalarType,
        shape: Vec<usize>,
        layout: TensorLayout,
        bytes: Vec<u8>,
    ) -> Result<Self, TensorError> {
        Self::validate_byte_view(scalar_type, &shape, &layout, &bytes)?;
        Ok(Self {
            scalar_type,
            shape,
            layout,
            bytes,
        })
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    pub(crate) fn validate_byte_view(
        scalar_type: ScalarType,
        shape: &[usize],
        layout: &TensorLayout,
        bytes: &[u8],
    ) -> Result<(), TensorError> {
        if shape.len() != layout_rank(layout) {
            return Err(TensorError::RankMismatch {
                layout: layout.clone(),
                expected: layout_rank(layout),
                actual: shape.len(),
            });
        }
        let expected = checked_element_count(shape)?
            .checked_mul(scalar_type.byte_size())
            .ok_or(TensorError::ByteLengthMismatch {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;
        if expected != bytes.len() {
            return Err(TensorError::ByteLengthMismatch {
                expected,
                actual: bytes.len(),
            });
        }
        Ok(())
    }

    /// Returns the scalar type.
    pub const fn scalar_type(&self) -> ScalarType {
        self.scalar_type
    }

    /// Returns the tensor shape in its declared layout order.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the declared layout.
    pub fn layout(&self) -> &TensorLayout {
        &self.layout
    }

    /// Returns the packed byte length.
    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns the packed native-endian payload without exposing runtime storage.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the `f32` payload in layout order.
    pub fn f32_values(&self) -> Result<Vec<f32>, TensorError> {
        if self.scalar_type != ScalarType::F32 {
            return Err(TensorError::UnsupportedScalarType {
                scalar: self.scalar_type,
            });
        }
        Ok(self
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_ne_bytes(*chunk))
            .collect())
    }

    /// Converts between explicit channel-first and channel-last layouts.
    pub fn to_layout(&self, target: TensorLayout) -> Result<Self, TensorError> {
        if self.layout == target {
            return Ok(self.clone());
        }
        if self.scalar_type != ScalarType::F32 {
            return Err(TensorError::UnsupportedScalarType {
                scalar: self.scalar_type,
            });
        }
        let source_axes =
            axes_for_layout(&self.layout).ok_or_else(|| TensorError::UnsupportedLayout {
                layout: self.layout.clone(),
            })?;
        let target_axes =
            axes_for_layout(&target).ok_or_else(|| TensorError::UnsupportedLayout {
                layout: target.clone(),
            })?;
        let rank = layout_rank(&self.layout);
        if rank != layout_rank(&target) {
            return Err(TensorError::RankMismatch {
                layout: target.clone(),
                expected: layout_rank(&target),
                actual: rank,
            });
        }
        let source_values = self.f32_values()?;
        let target_shape = target_axes[..rank]
            .iter()
            .map(|axis| {
                source_axes[..rank]
                    .iter()
                    .position(|source| source == axis)
                    .map(|index| self.shape[index])
                    .expect("layouts share the same axis set")
            })
            .collect::<Vec<_>>();
        let source_strides = row_major_strides(&self.shape);
        let target_strides = row_major_strides(&target_shape);
        let permutation = target_axes[..rank]
            .iter()
            .map(|axis| {
                source_axes[..rank]
                    .iter()
                    .position(|source| source == axis)
                    .expect("layouts share the same axis set")
            })
            .collect::<Vec<_>>();
        let mut target_values = vec![0.0; source_values.len()];
        for (target_index, value) in target_values.iter_mut().enumerate() {
            let mut remainder = target_index;
            let mut source_index = 0;
            for (target_axis, source_axis) in permutation.iter().enumerate() {
                let coordinate = remainder / target_strides[target_axis];
                remainder %= target_strides[target_axis];
                source_index += coordinate * source_strides[*source_axis];
            }
            *value = source_values[source_index];
        }
        Self::f32(target_shape, target, target_values)
    }
}

fn checked_element_count(shape: &[usize]) -> Result<usize, TensorError> {
    shape.iter().try_fold(1usize, |count, extent| {
        count
            .checked_mul(*extent)
            .ok_or(TensorError::ElementCountMismatch {
                expected: usize::MAX,
                actual: 0,
            })
    })
}

fn layout_rank(layout: &TensorLayout) -> usize {
    match layout {
        TensorLayout::C => 1,
        TensorLayout::CHW | TensorLayout::HWC => 3,
        TensorLayout::NCHW | TensorLayout::NHWC => 4,
        TensorLayout::Strided(strides) => strides.len(),
    }
}

fn axes_for_layout(layout: &TensorLayout) -> Option<[Axis; 4]> {
    match layout {
        TensorLayout::NCHW => Some([Axis::N, Axis::C, Axis::H, Axis::W]),
        TensorLayout::NHWC => Some([Axis::N, Axis::H, Axis::W, Axis::C]),
        TensorLayout::CHW => Some([Axis::C, Axis::H, Axis::W, Axis::N]),
        TensorLayout::HWC => Some([Axis::H, Axis::W, Axis::C, Axis::N]),
        TensorLayout::C | TensorLayout::Strided(_) => None,
    }
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for index in (0..shape.len().saturating_sub(1)).rev() {
        strides[index] = strides[index + 1] * shape[index + 1];
    }
    strides
}
