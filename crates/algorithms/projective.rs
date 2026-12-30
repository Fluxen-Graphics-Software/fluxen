use super::{MotionError, ProjectiveWarp};

type Point = [f64; 2];
pub(super) type Matrix = [[f64; 3]; 3];

pub(super) const MAX_INDEX: u32 = 1 << f32::MANTISSA_DIGITS;
const MIN_TURN: f64 = 32.0 * f32::EPSILON as f64;
const MAX_PIN_ERROR: f64 = 1.0 / 32.0;

impl ProjectiveWarp {
    /// Map an output center to the input center sampled by a checked homography.
    ///
    /// Use [width, height] of the output raster and top-left coordinates with
    /// the first center at (0.5, 0.5). The stored matrix uses integer centers,
    /// as in [Self::from_quads] and planar fitting. Its denominator must be
    /// normalized to one at the origin. The returned point can lie outside
    /// the source raster, where image sampling extends with transparent black.
    ///
    /// Returns None for an unsafe projection, an empty or unrepresentable
    /// raster, a nonfinite point or a point outside the output center bounds.
    pub fn sample_center(self, output_extent: [u32; 2], center: [f32; 2]) -> Option<[f32; 2]> {
        // Above this size f32 cannot represent the last half-integer center.
        if output_extent.iter().any(|&n| n > MAX_INDEX / 2)
            || !(0..2).all(|i| (0.5..=output_extent[i] as f32 - 0.5).contains(&center[i]))
        {
            return None;
        }
        self.check_raster(output_extent).ok()?;
        self.checked_sample(center[0] - 0.5, center[1] - 0.5)
            .ok()
            .map(|sample| sample.map(|v| v + 0.5))
    }

    /// Fit a checked output-to-input warp in pixel-edge-origin coordinates.
    ///
    /// The first center is (0.5, 0.5). Supply the four output centers and
    /// their matching input centers in the same clockwise order, with Y down.
    /// Pins may lie outside the raster. Subtract half a pixel in f64 before
    /// calling [Self::from_quads]. The resulting matrix uses integer indices.
    ///
    /// For a corner pin, pass current centers as output and reference centers
    /// as input. Use the returned warp only with the checked output extent.
    ///
    /// # Errors
    ///
    /// Returns [MotionError::InvalidTransform] for the same invalid geometry,
    /// bounds, unsafe sampling or precision failures as [Self::from_quads].
    pub fn from_center_quads(
        output: [[f64; 2]; 4],
        input: [[f64; 2]; 4],
        output_extent: [u32; 2],
    ) -> Result<Self, MotionError> {
        let indices = |point: [f64; 2]| point.map(|v| v - 0.5);
        Self::from_quads(output.map(indices), input.map(indices), output_extent)
    }

    /// Fits an output-to-input homography from four corresponding pixel centers.
    ///
    /// Supply both quads clockwise in a Y-down coordinate system, starting at the
    /// same corner (typically top left, top right, bottom right, bottom left).
    /// The top-left pixel center is (0, 0). Pairing is by index. Points may lie
    /// outside the image. The warp samples the entire raster without a quad mask.
    ///
    /// Use the result only with the checked `[width, height]` output extent.
    /// The fit uses f64, normalizes the denominator to one at the origin and
    /// checks the stored f32 coefficients over the full pixel-center rectangle.
    ///
    /// # Errors
    ///
    /// Returns [`MotionError::InvalidTransform`] for an empty or unrepresentable
    /// raster, nonfinite or poorly conditioned points, nonconvex or reversed
    /// winding, a near pole, unsafe sample coordinates, or a fit that misses
    /// any pin by more than 1/32 pixel per axis after conversion.
    pub fn from_quads(
        output: [[f64; 2]; 4],
        input: [[f64; 2]; 4],
        output_extent: [u32; 2],
    ) -> Result<Self, MotionError> {
        let destination = frame(output, FrameOrder::Clockwise)?;
        let source = frame(input, FrameOrder::Clockwise)?;
        let transform = compose_with_inverse(source, destination);
        Self::checked_projection(transform, output, input, output_extent)
    }

    pub(super) fn checked_projection(
        transform: Matrix,
        output: [Point; 4],
        input: [Point; 4],
        output_extent: [u32; 2],
    ) -> Result<Self, MotionError> {
        let scale = transform[2][2];
        if !scale.is_finite() || scale == 0.0 {
            return Err(MotionError::InvalidTransform);
        }
        let matrix = std::array::from_fn(|i| (transform[i / 3][i % 3] / scale) as f32);
        let warp = Self { matrix };
        warp.check_raster(output_extent)?;
        for ([x, y], target) in output.into_iter().zip(input) {
            let sample = warp.checked_sample(x as f32, y as f32)?;
            for (value, expected) in sample.into_iter().zip(target) {
                if (f64::from(value) - expected).abs() > MAX_PIN_ERROR {
                    return Err(MotionError::InvalidTransform);
                }
            }
        }
        Ok(warp)
    }

    pub(super) fn check_raster(self, output_extent: [u32; 2]) -> Result<(), MotionError> {
        if self.matrix.iter().any(|v| !v.is_finite()) || self.matrix[8] != 1. {
            return Err(MotionError::InvalidTransform);
        }
        if output_extent.iter().any(|&n| n == 0 || n - 1 > MAX_INDEX) {
            return Err(MotionError::InvalidTransform);
        }
        let determinant = self.determinant();
        if !determinant.is_finite() || determinant <= f32::EPSILON {
            return Err(MotionError::InvalidTransform);
        }

        let [right, bottom] = output_extent.map(|n| (n - 1) as f32);
        for x in [0., right] {
            for y in [0., bottom] {
                self.checked_sample(x, y)?;
            }
        }
        Ok(())
    }

    fn checked_sample(self, x: f32, y: f32) -> Result<[f32; 2], MotionError> {
        let [a, b, c, d, e, f, g, h, _] = self.matrix;
        let z = g * x + h * y + 1.;
        // Reserve rounding headroom for two products and two sums even near cancellation.
        let margin = 8. * f32::EPSILON * ((g * x).abs() + (h * y).abs() + 1.);
        if !z.is_finite() || z <= margin {
            return Err(MotionError::InvalidTransform);
        }
        let sample = [(a * x + b * y + c) / z, (d * x + e * y + f) / z];
        if sample
            .iter()
            .any(|v| !v.is_finite() || v.abs() >= (1_u32 << 30) as f32)
        {
            return Err(MotionError::InvalidTransform);
        }
        Ok(sample)
    }
}

pub(super) enum FrameOrder {
    Clockwise,
    Unordered,
}

// Signed triangle areas are the homogeneous weights of the opposite corners.
// Their alternating weighted sum vanishes, so the fourth corner follows from three.
pub(super) fn frame(points: [Point; 4], order: FrameOrder) -> Result<Matrix, MotionError> {
    if points
        .iter()
        .flatten()
        .any(|v| !v.is_finite() || v.abs() > f64::from(MAX_INDEX))
    {
        return Err(MotionError::InvalidTransform);
    }
    let edge = |i: usize| {
        let [x, y] = points[i];
        let [u, v] = points[(i + 1) % 4];
        [u - x, v - y]
    };
    let mut longest_squared = (0..4)
        .map(edge)
        .map(|[x, y]| x * x + y * y)
        .fold(0., f64::max);
    if matches!(order, FrameOrder::Unordered) {
        for i in 0..2 {
            let [x, y] = points[i];
            let [u, v] = points[i + 2];
            longest_squared = longest_squared.max((u - x) * (u - x) + (v - y) * (v - y));
        }
    }
    let mut weights = [0.; 4];
    for (i, weight) in weights.iter_mut().enumerate() {
        let [a, b] = edge((i + 1) % 4);
        let [c, d] = edge((i + 2) % 4);
        *weight = a * d - b * c;
        let area = match order {
            FrameOrder::Clockwise => *weight,
            FrameOrder::Unordered => weight.abs(),
        };
        if area <= MIN_TURN * longest_squared {
            return Err(MotionError::InvalidTransform);
        }
    }
    let corner = |i: usize| {
        let [x, y] = points[i];
        [x * weights[i], y * weights[i], weights[i]]
    };
    let [origin, right, down] = [corner(0), corner(1), corner(3)];
    Ok(std::array::from_fn(|i| {
        [right[i] - origin[i], down[i] - origin[i], origin[i]]
    }))
}

pub(super) fn compose_with_inverse(source: Matrix, destination: Matrix) -> Matrix {
    let cross =
        |[a, b, c]: [f64; 3], [x, y, z]: [f64; 3]| [b * z - c * y, c * x - a * z, a * y - b * x];
    let [u, v, w] = destination;
    // The determinant cancels when the resulting homography is normalized.
    let columns = [cross(v, w), cross(w, u), cross(u, v)];
    source.map(|[a, b, c]| columns.map(|[x, y, z]| a * x + b * y + c * z))
}
