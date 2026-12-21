//! Bounded deterministic translation registration for calibrated scalar images.

use fluxen_core::Unit;

/// Errors returned by scalar-image translation registration.
#[derive(Clone, Debug, PartialEq)]
pub enum RegistrationError {
    /// A scalar image has an empty extent.
    EmptyExtent,
    /// Image storage length does not match its declared extent.
    LengthMismatch {
        /// Required number of scalar samples.
        expected: usize,
        /// Number of scalar samples supplied.
        actual: usize,
    },
    /// A scalar sample is non-finite.
    NonFiniteSample,
    /// Images have different extents.
    ExtentMismatch {
        /// Width and height of the reference image.
        reference: [u32; 2],
        /// Width and height of the moving image.
        moving: [u32; 2],
    },
    /// A physical space contains invalid spacing or origin values.
    InvalidSpace,
    /// Registration needs matching physical units.
    UnitMismatch {
        /// Physical unit of the reference image.
        reference: Unit,
        /// Physical unit of the moving image.
        moving: Unit,
    },
    /// This integer-grid reference requires equal pixel spacing.
    SpacingMismatch {
        /// Reference image spacing in `[x, y]` order.
        reference: [f64; 2],
        /// Moving image spacing in `[x, y]` order.
        moving: [f64; 2],
    },
    /// Normalized correlation needs at least two overlapping samples.
    InvalidMinimumOverlap(u64),
    /// No candidate had enough non-flat overlapping signal.
    NoUsableOverlap,
}

impl std::fmt::Display for RegistrationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyExtent => formatter.write_str("scalar image extent must be non-zero"),
            Self::LengthMismatch { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} scalar samples, received {actual}"
                )
            }
            Self::NonFiniteSample => formatter.write_str("scalar image samples must be finite"),
            Self::ExtentMismatch { reference, moving } => write!(
                formatter,
                "registration extents differ: reference {reference:?}, moving {moving:?}"
            ),
            Self::InvalidSpace => formatter
                .write_str("registration spacing must be positive and all coordinates finite"),
            Self::UnitMismatch { reference, moving } => {
                write!(
                    formatter,
                    "registration units differ: {reference:?} versus {moving:?}"
                )
            }
            Self::SpacingMismatch { reference, moving } => write!(
                formatter,
                "integer-grid registration spacing differs: {reference:?} versus {moving:?}"
            ),
            Self::InvalidMinimumOverlap(value) => write!(
                formatter,
                "minimum overlap must be at least two samples, received {value}"
            ),
            Self::NoUsableOverlap => {
                formatter.write_str("no bounded translation had enough non-flat overlap")
            }
        }
    }
}

impl std::error::Error for RegistrationError {}

/// A finite row-major scalar image used by the neutral reference registration algorithm.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalarImage2d {
    width: u32,
    height: u32,
    values: Vec<f32>,
}

impl ScalarImage2d {
    /// Creates a scalar image from finite row-major samples.
    pub fn new(width: u32, height: u32, values: Vec<f32>) -> Result<Self, RegistrationError> {
        if width == 0 || height == 0 {
            return Err(RegistrationError::EmptyExtent);
        }
        let expected = (width as usize).checked_mul(height as usize).ok_or(
            RegistrationError::LengthMismatch {
                expected: usize::MAX,
                actual: values.len(),
            },
        )?;
        if values.len() != expected {
            return Err(RegistrationError::LengthMismatch {
                expected,
                actual: values.len(),
            });
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(RegistrationError::NonFiniteSample);
        }
        Ok(Self {
            width,
            height,
            values,
        })
    }

    /// Width in samples.
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Height in samples.
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Row-major finite samples.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    fn get(&self, x: u32, y: u32) -> f64 {
        self.values[(y * self.width + x) as usize] as f64
    }
}

/// Physical coordinates for a two-dimensional registration grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegistrationSpace {
    /// Pixel spacing in `[x, y]` order.
    spacing: [f64; 2],
    /// Physical coordinate of pixel `[0, 0]` in `[x, y]` order.
    origin: [f64; 2],
    /// Unit shared by spacing and origin.
    unit: Unit,
}

impl RegistrationSpace {
    /// Creates a valid physical grid description.
    pub fn new(spacing: [f64; 2], origin: [f64; 2], unit: Unit) -> Result<Self, RegistrationError> {
        if spacing
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
            || origin.iter().any(|value| !value.is_finite())
        {
            return Err(RegistrationError::InvalidSpace);
        }
        Ok(Self {
            spacing,
            origin,
            unit,
        })
    }

    /// Returns validated pixel spacing in `[x, y]` order.
    pub const fn spacing(self) -> [f64; 2] {
        self.spacing
    }

    /// Returns the physical coordinate of pixel `[0, 0]`.
    pub const fn origin(self) -> [f64; 2] {
        self.origin
    }

    /// Returns the physical unit of spacing and origin.
    pub const fn unit(self) -> Unit {
        self.unit
    }
}

/// Search limits for deterministic integer translation registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegistrationConfig {
    /// Maximum absolute tested translation in `[x, y]` pixels.
    max_shift: [u32; 2],
    /// Minimum overlap accepted for normalized correlation.
    minimum_overlap: u64,
}

impl RegistrationConfig {
    /// Creates a bounded search configuration.
    pub fn new(max_shift: [u32; 2], minimum_overlap: u64) -> Result<Self, RegistrationError> {
        if minimum_overlap < 2 {
            return Err(RegistrationError::InvalidMinimumOverlap(minimum_overlap));
        }
        Ok(Self {
            max_shift,
            minimum_overlap,
        })
    }

    /// Returns the validated maximum absolute translation in `[x, y]` pixels.
    pub const fn max_shift(self) -> [u32; 2] {
        self.max_shift
    }

    /// Returns the validated minimum correlation overlap.
    pub const fn minimum_overlap(self) -> u64 {
        self.minimum_overlap
    }
}

/// A moving-to-reference translation estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TranslationRegistration {
    /// Integer shift added to a moving pixel coordinate to obtain a reference coordinate.
    pub pixel_shift: [i32; 2],
    /// Translation added to a moving physical coordinate to obtain a reference coordinate.
    pub physical_translation: [f64; 2],
    /// Unit of `physical_translation`.
    pub unit: Unit,
    /// Normalized cross-correlation in `[-1, 1]` over the selected overlap.
    pub score: f64,
    /// Number of samples used for the selected correlation.
    pub overlap_samples: u64,
}

/// Registers a moving scalar image to a reference image by bounded integer translation search.
///
/// The result maps moving coordinates into reference coordinates. The reference implementation
/// requires identical extents, units, and spacing because it does not resample. Equal correlation
/// scores prefer the shortest shift and then row-major `(dy, dx)` ordering.
pub fn register_translation(
    reference: &ScalarImage2d,
    moving: &ScalarImage2d,
    reference_space: RegistrationSpace,
    moving_space: RegistrationSpace,
    config: RegistrationConfig,
) -> Result<TranslationRegistration, RegistrationError> {
    if [reference.width(), reference.height()] != [moving.width(), moving.height()] {
        return Err(RegistrationError::ExtentMismatch {
            reference: [reference.width(), reference.height()],
            moving: [moving.width(), moving.height()],
        });
    }
    if reference_space.unit != moving_space.unit {
        return Err(RegistrationError::UnitMismatch {
            reference: reference_space.unit,
            moving: moving_space.unit,
        });
    }
    if reference_space.spacing != moving_space.spacing {
        return Err(RegistrationError::SpacingMismatch {
            reference: reference_space.spacing,
            moving: moving_space.spacing,
        });
    }

    let max_x = config.max_shift[0]
        .min(reference.width().saturating_sub(1))
        .min(i32::MAX as u32) as i32;
    let max_y = config.max_shift[1]
        .min(reference.height().saturating_sub(1))
        .min(i32::MAX as u32) as i32;
    let mut best: Option<Candidate> = None;
    for dy in -max_y..=max_y {
        for dx in -max_x..=max_x {
            let Some(candidate) = correlation(reference, moving, dx, dy, config.minimum_overlap)
            else {
                continue;
            };
            if best.is_none_or(|current| candidate.is_better_than(current)) {
                best = Some(candidate);
            }
        }
    }
    let best = best.ok_or(RegistrationError::NoUsableOverlap)?;
    Ok(TranslationRegistration {
        pixel_shift: [best.dx, best.dy],
        physical_translation: [
            reference_space.origin[0] - moving_space.origin[0]
                + best.dx as f64 * reference_space.spacing[0],
            reference_space.origin[1] - moving_space.origin[1]
                + best.dy as f64 * reference_space.spacing[1],
        ],
        unit: reference_space.unit,
        score: best.score,
        overlap_samples: best.overlap,
    })
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    dx: i32,
    dy: i32,
    score: f64,
    overlap: u64,
}

impl Candidate {
    fn is_better_than(self, other: Self) -> bool {
        const EPSILON: f64 = 1e-12;
        if self.score > other.score + EPSILON {
            return true;
        }
        if (self.score - other.score).abs() > EPSILON {
            return false;
        }
        let self_norm = i64::from(self.dx).pow(2) + i64::from(self.dy).pow(2);
        let other_norm = i64::from(other.dx).pow(2) + i64::from(other.dy).pow(2);
        (self_norm, self.dy, self.dx) < (other_norm, other.dy, other.dx)
    }
}

fn correlation(
    reference: &ScalarImage2d,
    moving: &ScalarImage2d,
    dx: i32,
    dy: i32,
    minimum_overlap: u64,
) -> Option<Candidate> {
    let mut count = 0u64;
    let mut sum_reference = 0.0;
    let mut sum_moving = 0.0;
    let mut sum_reference_squared = 0.0;
    let mut sum_moving_squared = 0.0;
    let mut sum_product = 0.0;
    for y in 0..reference.height() {
        for x in 0..reference.width() {
            let moving_x = x as i64 - i64::from(dx);
            let moving_y = y as i64 - i64::from(dy);
            if moving_x < 0
                || moving_y < 0
                || moving_x >= i64::from(moving.width())
                || moving_y >= i64::from(moving.height())
            {
                continue;
            }
            let reference_value = reference.get(x, y);
            let moving_value = moving.get(moving_x as u32, moving_y as u32);
            count += 1;
            sum_reference += reference_value;
            sum_moving += moving_value;
            sum_reference_squared += reference_value * reference_value;
            sum_moving_squared += moving_value * moving_value;
            sum_product += reference_value * moving_value;
        }
    }
    if count < minimum_overlap {
        return None;
    }
    let count_f64 = count as f64;
    let covariance = sum_product - sum_reference * sum_moving / count_f64;
    let reference_variance = sum_reference_squared - sum_reference * sum_reference / count_f64;
    let moving_variance = sum_moving_squared - sum_moving * sum_moving / count_f64;
    let denominator = reference_variance * moving_variance;
    if denominator <= f64::EPSILON {
        return None;
    }
    Some(Candidate {
        dx,
        dy,
        score: covariance / denominator.sqrt(),
        overlap: count,
    })
}
