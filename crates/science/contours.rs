//! Host-side outer contour extraction for object measurements.
use crate::{BinaryMask, Connectivity, connected_components};

/// Pixel-center coordinate of an open object contour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContourPoint {
    /// Horizontal pixel coordinate.
    pub x: f64,
    /// Vertical pixel coordinate.
    pub y: f64,
}
/// An external polygon and its unsigned area in squared pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct ObjectContour {
    /// Polygon vertices without a repeated closing vertex.
    pub vertices: Vec<ContourPoint>,
    /// Area of the returned simplified polygon.
    pub area: f64,
}

/// Extracts eight-connected external contours on the host, dropping contours with area below 3.
///
/// Coordinates refer to pixel centers; holes are ignored. Simplification uses a tolerance of
/// `max(0.5, 0.15 * sqrt(perimeter))`. Output order follows the first pixel of each component.
pub fn object_contours(mask: &BinaryMask) -> Result<Vec<ObjectContour>, crate::ScienceError> {
    let labels = connected_components(mask, Connectivity::Eight)?;
    let width = mask.width();
    let height = mask.height();
    let filled = crate::fill_holes(mask);
    let mut external = std::collections::HashSet::new();
    for y in 0..height {
        for x in 0..width {
            let label = labels.get(x, y);
            if label == 0 {
                continue;
            }
            if x == 0
                || y == 0
                || x + 1 == width
                || y + 1 == height
                || crate::neighbors(x, y, width, height, Connectivity::Four)
                    .iter()
                    .any(|&(nx, ny)| !filled.is_foreground(nx, ny))
            {
                external.insert(label);
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    let mut result = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let label = labels.get(x, y);
            if label == 0 || !external.contains(&label) || !seen.insert(label) {
                continue;
            }
            let vertices = trace(&labels, x as i32, y as i32, label)?;
            if vertices.len() < 3 {
                continue;
            }
            let perimeter: f64 = vertices
                .iter()
                .zip(vertices.iter().cycle().skip(1))
                .take(vertices.len())
                .map(|(a, b)| (a.x - b.x).hypot(a.y - b.y))
                .sum();
            let simplified = simplify_closed(&vertices, 0.5_f64.max(0.15 * perimeter.sqrt()));
            let vertices = if simplified.len() >= 3 {
                simplified
            } else {
                vertices
            };
            let area = polygon_area(&vertices);
            if area >= 3.0 {
                result.push(ObjectContour { vertices, area });
            }
        }
    }
    Ok(result)
}

fn trace(
    labels: &crate::LabelImage,
    x: i32,
    y: i32,
    label: u32,
) -> Result<Vec<ContourPoint>, crate::ScienceError> {
    const DIRS: [(i32, i32); 8] = [
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
    ];
    let start = (x, y);
    let mut current = start;
    let mut back = (x - 1, y);
    let mut first = None;
    let mut points = Vec::new();
    let limit = labels.labels().len().saturating_mul(16).max(1);
    for _ in 0..limit {
        let initial = DIRS
            .iter()
            .position(|&(dx, dy)| (current.0 + dx, current.1 + dy) == back)
            .unwrap_or(0);
        let mut next = None;
        for step in 1..=8 {
            let i = (initial + step) % 8;
            let (dx, dy) = DIRS[i];
            let candidate = (current.0 + dx, current.1 + dy);
            if candidate.0 >= 0
                && candidate.1 >= 0
                && candidate.0 < labels.width() as i32
                && candidate.1 < labels.height() as i32
                && labels.get(candidate.0 as u32, candidate.1 as u32) == label
            {
                let preceding = DIRS[(i + 7) % 8];
                next = Some((
                    candidate,
                    (current.0 + preceding.0, current.1 + preceding.1),
                ));
                break;
            }
        }
        let Some((candidate, new_back)) = next else {
            return Ok(points);
        };
        if current == start && first == Some(candidate) {
            return Ok(points);
        }
        if first.is_none() {
            first = Some(candidate);
        }
        points.push(ContourPoint {
            x: current.0 as f64,
            y: current.1 as f64,
        });
        current = candidate;
        back = new_back;
    }
    Err(crate::ScienceError::ContourTraceLimit)
}
fn polygon_area(points: &[ContourPoint]) -> f64 {
    points
        .iter()
        .zip(points.iter().cycle().skip(1))
        .take(points.len())
        .map(|(a, b)| a.x * b.y - b.x * a.y)
        .sum::<f64>()
        .abs()
        * 0.5
}
fn simplify_closed(points: &[ContourPoint], epsilon: f64) -> Vec<ContourPoint> {
    if points.len() < 3 {
        return points.to_vec();
    }
    let first = points[0];
    let split = (1..points.len())
        .max_by(|&a, &b| distance2(first, points[a]).total_cmp(&distance2(first, points[b])))
        .unwrap();
    let mut out = vec![first];
    simplify_segment(&points[..=split], epsilon, &mut out);
    let mut second = points[split..].to_vec();
    second.push(first);
    simplify_segment(&second, epsilon, &mut out);
    if out.last() == Some(&first) {
        out.pop();
    }
    out
}
fn distance2(a: ContourPoint, b: ContourPoint) -> f64 {
    (a.x - b.x).powi(2) + (a.y - b.y).powi(2)
}
fn simplify_segment(points: &[ContourPoint], epsilon: f64, output: &mut Vec<ContourPoint>) {
    if points.len() < 2 {
        return;
    }
    let mut pending = vec![(0, points.len() - 1)];
    let mut retained = vec![false; points.len()];
    retained[points.len() - 1] = true;
    while let Some((start, end)) = pending.pop() {
        let a = points[start];
        let b = points[end];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len2 = dx * dx + dy * dy;
        let mut maximum = 0.0;
        let mut split = start;
        for (i, p) in points.iter().enumerate().take(end).skip(start + 1) {
            let t = if len2 == 0.0 {
                0.0
            } else {
                (((p.x - a.x) * dx + (p.y - a.y) * dy) / len2).clamp(0.0, 1.0)
            };
            let distance = (p.x - (a.x + t * dx)).hypot(p.y - (a.y + t * dy));
            if distance > maximum {
                maximum = distance;
                split = i;
            }
        }
        if maximum > epsilon {
            retained[split] = true;
            pending.push((start, split));
            pending.push((split, end));
        }
    }
    output.extend(
        points
            .iter()
            .zip(retained)
            .filter_map(|(&point, keep)| keep.then_some(point)),
    );
}
