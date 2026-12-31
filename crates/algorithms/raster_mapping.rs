//! Map displayed image coordinates to original raster pixels.

/// An axis-aligned, top-left raster in a display coordinate system with Y down.
///
/// Use the entire image rectangle, including portions outside the visible clip.
/// Sampling, drag selection and overlay projection use binary32 arithmetic.
#[derive(Clone, Copy, Debug)]
pub struct RasterMapping {
    extent: [u32; 2],
    min: [f32; 2],
    max: [f32; 2],
    size: [f32; 2],
}

impl RasterMapping {
    /// Map `[width, height]` pixels to `[left, top, right, bottom]` display units.
    ///
    /// Returns None for empty or non-finite rectangles, non-finite side lengths
    /// or dimensions outside 1 through 2²⁴ pixels, the exact binary32 integer range.
    pub fn new(extent: [u32; 2], image: [f32; 4]) -> Option<Self> {
        let [left, top, right, bottom] = image;
        let size = [right - left, bottom - top];
        if !extent.iter().all(|n| (1..=(1 << 24)).contains(n))
            || !size.iter().all(|v| v.is_finite() && *v > 0.)
        {
            return None;
        }
        Some(Self {
            extent,
            min: [left, top],
            max: [right, bottom],
            size,
        })
    }

    /// Return the zero-based pixel under a display point.
    ///
    /// The left and top edges are inclusive. The right and bottom edges
    /// are exclusive. Returns None outside the raster or for non-finite input.
    pub fn pixel_at(self, point: [f32; 2]) -> Option<[u32; 2]> {
        let mut pixel = [0; 2];
        for axis in 0..2 {
            let relative = (point[axis] - self.min[axis]) / self.size[axis];
            if !(0.0..1.0).contains(&relative) {
                return None;
            }
            pixel[axis] = (relative * self.extent[axis] as f32) as u32;
            if pixel[axis] >= self.extent[axis] {
                return None;
            }
        }
        Some(pixel)
    }

    /// Read the stored sample in meters from a full, tightly packed depth plane.
    ///
    /// Zero represents a miss. The clip and image both use half-open display
    /// bounds. Invalid coordinates, clip bounds, plane length or sample values
    /// return None. Positive finite meters are returned without conversion.
    pub fn depth_at(
        self,
        meters: &[f32],
        clip: [f32; 4],
        point: [f32; 2],
    ) -> Option<([u32; 2], f32)> {
        let [left, top, right, bottom] = clip;
        if !clip.into_iter().all(f32::is_finite)
            || !(left..right).contains(&point[0])
            || !(top..bottom).contains(&point[1])
            || !(self.min[0]..self.max[0]).contains(&point[0])
            || !(self.min[1]..self.max[1]).contains(&point[1])
        {
            return None;
        }
        let [x, y] = self.pixel_at(point)?;
        let [width, height] = self.extent.map(|value| value as usize);
        if meters.len() != width.checked_mul(height)? {
            return None;
        }
        let sample = meters[y as usize * width + x as usize];
        (sample.is_finite() && sample >= 0.).then_some(([x, y], sample))
    }

    /// Convert a drag into half-open source bounds `[left, top, right, bottom]`.
    ///
    /// The start must be inside the visible image, including its edges.
    /// Intersect the image with the display clip, clamp the end to that
    /// intersection, then round the lower limits down and upper limits up.
    /// Returns None for invalid geometry, non-finite input or an empty selection.
    pub fn source_bounds(self, clip: [f32; 4], start: [f32; 2], end: [f32; 2]) -> Option<[u32; 4]> {
        if !clip.into_iter().chain(start).chain(end).all(f32::is_finite) {
            return None;
        }
        let mut bounds = [0; 4];
        for axis in 0..2 {
            let min = self.min[axis].max(clip[axis]);
            let max = self.max[axis].min(clip[axis + 2]);
            let from = start[axis];
            if min >= max || !(min..=max).contains(&from) {
                return None;
            }
            let to = end[axis].clamp(min, max);
            if from == to {
                return None;
            }
            let scale = self.extent[axis] as f32 / self.size[axis];
            if !scale.is_finite() {
                return None;
            }
            let lo = (from.min(to) - self.min[axis]) * scale;
            let hi = (from.max(to) - self.min[axis]) * scale;
            let first = lo.floor() as u32;
            let last = (hi.ceil() as u32).min(self.extent[axis]);
            if first >= last {
                return None;
            }
            bounds[axis] = first;
            bounds[axis + 2] = last;
        }
        Some(bounds)
    }

    /// Project a raster edge or center to display coordinates.
    ///
    /// The first pixel center is `[0.5, 0.5]`. Both outer edges are valid.
    /// Returns None for coordinates outside the closed raster or non-finite results.
    pub fn project(self, point: [f32; 2]) -> Option<[f32; 2]> {
        let mut result = [0.; 2];
        for axis in 0..2 {
            let extent = self.extent[axis] as f32;
            if !(0.0..=extent).contains(&point[axis]) {
                return None;
            }
            result[axis] = self.min[axis] + point[axis] * self.size[axis] / extent;
            if !result[axis].is_finite() {
                return None;
            }
        }
        Some(result)
    }
}
