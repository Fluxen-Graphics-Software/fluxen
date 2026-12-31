//! Bounded proposal of textured patches on a single source frame.
use super::Settings;
use crate::tracking::{Outcome, Plane};
use std::ops::RangeInclusive;

/// An error before a bounded proposal meets its acceptance criteria.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionError {
    /// Unsupported dimensions or inconsistent RGBA8 byte count.
    InvalidFrame,
    /// Empty, inverted or out-of-frame half-open bounds.
    InvalidRegion,
    /// Unsupported count, template, search radius or confidence.
    InvalidSettings,
    /// Too few distinct, well-supported textured patches in the available work.
    InsufficientFeatures,
    /// The host cancelled before publication.
    Cancelled,
}

impl std::fmt::Display for RegionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidFrame => "Expected packed source RGBA8 with dimensions from 1 to 4096",
            Self::InvalidRegion => "Select a nonempty rectangle inside the source",
            Self::InvalidSettings => "Choose 5 to 12 points and valid Tracker settings",
            Self::InsufficientFeatures => {
                "Too few distinct features. Enlarge the region or request fewer points."
            }
            Self::Cancelled => "Region analysis cancelled",
        })
    }
}

impl std::error::Error for RegionError {}

/// Check a nonempty half-open rectangle inside a 1–4096 pixel raster.
/// Bounds are `[left, top, right, bottom]` in source pixels.
pub fn valid_region(extent: [u32; 2], bounds: [u32; 4]) -> bool {
    let [left, top, right, bottom] = bounds;
    extent.into_iter().all(|n| (1..=4096).contains(&n))
        && left < right
        && top < bottom
        && right <= extent[0]
        && bottom <= extent[1]
}

/// Test whether all supplied centers lie in a valid half-open region.
/// This checks membership only. The caller checks the expected count.
pub fn region_contains(extent: [u32; 2], bounds: [u32; 4], centers: &[[f32; 2]]) -> bool {
    let [left, top, right, bottom] = bounds;
    valid_region(extent, bounds)
        && centers.iter().all(|[x, y]| {
            (left as f32..right as f32).contains(x) && (top as f32..bottom as f32).contains(y)
        })
}

/// Check 5–12 distinct pixel centers with full template support in the source.
/// Each coordinate must have a fractional part of exactly 0.5. Use
/// [region_contains] separately for membership in a specific selection.
pub fn valid_tracker_centers(
    extent: [u32; 2],
    template_px: [u32; 2],
    centers: &[[f32; 2]],
) -> bool {
    (5..=12).contains(&centers.len())
        && centers.iter().enumerate().all(|(i, &point)| {
            super::template_fits(point, extent, template_px)
                && point.iter().all(|v| v.fract() == 0.5)
                && !centers[..i].contains(&point)
        })
}

// Work in half-open pixel indices. Only the source must hold the full search.
fn proposal_bounds(extent: [u32; 2], bounds: [u32; 4], settings: Settings) -> Option<[u32; 4]> {
    let [width, height] = extent;
    let [left, top, right, bottom] = bounds;
    let [tw, th] = settings.template_px;
    let r = settings.radius_px;
    let x0 = left.max(r) + tw / 2;
    let y0 = top.max(r) + th / 2;
    let x1 = right.min(width.saturating_sub(r)).saturating_sub(tw / 2);
    let y1 = bottom.min(height.saturating_sub(r)).saturating_sub(th / 2);
    (x0 < x1 && y0 < y1).then_some([x0, y0, x1, y1])
}

/// Check geometric support for 5–12 proposed centers before review.
/// Require distinct raster centers, a complete template inside the selection
/// and room for the search in the source. The caller verifies the expected
/// count and source identity. Texture and uniqueness of the match require
/// the original image and are evaluated by [propose_region].
pub fn valid_region_proposal(
    extent: [u32; 2],
    bounds: [u32; 4],
    settings: Settings,
    centers: &[[f32; 2]],
) -> bool {
    valid_region(extent, bounds)
        && super::valid_settings(settings)
        && valid_tracker_centers(extent, settings.template_px, centers)
        && proposal_bounds(extent, bounds, settings)
            .is_some_and(|support| region_contains(extent, support, centers))
}

/// Propose exactly count source pixel centers, ordered by row then column.
///
/// Supply a top-down straight sRGB RGBA8 image, extent `[width, height]` and
/// `[left, top, right, bottom]` with exclusive right and bottom. The caller
/// retains the job identity and owns stale rejection and explicit publication.
///
/// Request 5 to 12 centers. The entire template must have visible support
/// inside the selection and the search window must fit the source. A bounded
/// 4 by 3 grid shortlist can miss valid features. A unique match on this
/// frame does not establish correspondence on a different frame.
///
/// # Errors
///
/// Returns [RegionError] on invalid input, cancellation or insufficient
/// unambiguous support. No point or partial result is published on error.
pub fn propose_region(
    rgba: &[u8],
    extent: [u32; 2],
    bounds: [u32; 4],
    count: usize,
    settings: Settings,
    cancelled: impl FnMut() -> bool,
) -> Result<Vec<[f32; 2]>, RegionError> {
    propose_region_with_limits(rgba, extent, bounds, count..=count, settings, cancelled)
}

/// Propose a bounded number of source pixel centers, ordered by row then column.
///
/// The count range is inclusive and must lie inside 5 through 12. The
/// selector uses the same spatial shortlist, unique self-match, spacing
/// and search budget as [propose_region]. If the shortlist or budget runs
/// out, a noncollinear group that meets the minimum is still returned.
/// The selector is greedy and is not an exhaustive search for a group.
///
/// Use the same top-down straight sRGB RGBA8 input and source bounds as
/// [propose_region]. The caller owns frame identity and publication.
///
/// # Errors
/// Returns [RegionError] for invalid inputs, cancellation or insufficient
/// support for the minimum count.
pub fn propose_region_with_limits(
    rgba: &[u8],
    extent: [u32; 2],
    bounds: [u32; 4],
    count: RangeInclusive<usize>,
    settings: Settings,
    mut cancelled: impl FnMut() -> bool,
) -> Result<Vec<[f32; 2]>, RegionError> {
    let [width, height] = extent;
    if !extent.into_iter().all(|n| (1..=4096).contains(&n))
        || rgba.len() != (width * height * 4) as usize
    {
        return Err(RegionError::InvalidFrame);
    }
    let support = selection_support(extent, bounds, &count, settings, &mut cancelled)?;
    let samples = super::luminance(rgba, &mut cancelled).map_err(|_| RegionError::Cancelled)?;
    let plane = Plane {
        width,
        height,
        samples: &samples,
    };
    propose_on_plane(rgba, plane, support, count, settings, &mut cancelled)
}

pub(super) fn valid_proposal_count(count: &RangeInclusive<usize>) -> bool {
    !count.is_empty() && *count.start() >= 5 && *count.end() <= 12
}

pub(super) fn selection_support(
    extent: [u32; 2],
    bounds: [u32; 4],
    count: &RangeInclusive<usize>,
    settings: Settings,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<[u32; 4], RegionError> {
    if !valid_region(extent, bounds) {
        return Err(RegionError::InvalidRegion);
    }
    if !valid_proposal_count(count) || !super::valid_settings(settings) {
        return Err(RegionError::InvalidSettings);
    }
    poll(cancelled)?;
    proposal_bounds(extent, bounds, settings).ok_or(RegionError::InsufficientFeatures)
}

pub(super) fn propose_on_plane(
    rgba: &[u8],
    plane: Plane<'_>,
    support: [u32; 4],
    count: RangeInclusive<usize>,
    settings: Settings,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<[f32; 2]>, RegionError> {
    let cells = shortlist(plane, rgba, support, settings.template_px, cancelled)?;
    let [width, height] = settings.template_px;
    let diameter = 2 * settings.radius_px + 1;
    // Integer search grid, reference patch and two six-step 3x3 refinements.
    let budget = 200_000_000 / ((diameter * diameter + 1 + 108) * width * height);
    select(plane, cells, count, settings, budget, cancelled)
}

fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), RegionError> {
    if cancelled() {
        Err(RegionError::Cancelled)
    } else {
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Feature {
    pixel: [u32; 2],
    score: f64,
}

impl Feature {
    fn center(self) -> [f32; 2] {
        self.pixel.map(|n| n as f32 + 0.5)
    }
}

// The determinant divided by the trace rewards variation along both axes.
// One code step of noise and single straight edges should never win a cell.
fn strength(plane: Plane<'_>, rgba: &[u8], [x, y]: [u32; 2], [w, h]: [u32; 2]) -> Option<f64> {
    let stride = plane.width as usize;
    let origin = ((y - h / 2) * plane.width + x - w / 2) as usize;
    let (mut xx, mut xy, mut yy) = (0., 0., 0.);
    for row in 0..h as usize {
        let start = origin + row * stride;
        for i in start..start + w as usize {
            if rgba[4 * i + 3] == 0 {
                return None;
            }
            if row > 0 && i > start {
                let dx = f64::from(plane.samples[i] - plane.samples[i - 1]);
                let dy = f64::from(plane.samples[i] - plane.samples[i - stride]);
                xx += dx * dx;
                xy += dx * dy;
                yy += dy * dy;
            }
        }
    }
    let trace = xx + yy;
    let determinant = xx * yy - xy * xy;
    if determinant <= trace * 0.0005 * f64::from((w - 1) * (h - 1)) {
        return None;
    }
    Some(determinant / trace)
}

type Cells = [Vec<Feature>; 12];

fn shortlist(
    plane: Plane<'_>,
    rgba: &[u8],
    [left, top, right, bottom]: [u32; 4],
    template: [u32; 2],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Cells, RegionError> {
    let (width, height) = (right - left, bottom - top);
    let limit = 65_536.min(32_000_000 / (template[0] * template[1]));
    let mut step = 1;
    while width.div_ceil(step) * height.div_ceil(step) > limit {
        step += 1;
    }
    let mut cells: Cells = std::array::from_fn(|_| Vec::with_capacity(9));
    for y in (top..bottom).step_by(step as usize) {
        for (index, x) in (left..right).step_by(step as usize).enumerate() {
            if index.is_multiple_of(64) {
                poll(cancelled)?;
            }
            let Some(score) = strength(plane, rgba, [x, y], template) else {
                continue;
            };
            let cell = (y - top) * 3 / height * 4 + (x - left) * 4 / width;
            let bucket = &mut cells[cell as usize];
            let rank = bucket.partition_point(|f| f.score >= score);
            if rank < 8 {
                bucket.insert(
                    rank,
                    Feature {
                        pixel: [x, y],
                        score,
                    },
                );
                bucket.truncate(8);
            }
        }
    }
    Ok(cells)
}

fn select(
    plane: Plane<'_>,
    cells: Cells,
    count: RangeInclusive<usize>,
    settings: Settings,
    mut remaining: u32,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<[f32; 2]>, RegionError> {
    let (minimum, maximum) = count.into_inner();
    let [w, h] = settings.template_px;
    let diameter = 2 * settings.radius_px + 1;
    let spacing = diameter.max(w).max(h);
    let mut accepted: Vec<Feature> = Vec::with_capacity(maximum);
    'candidates: for rank in 0..8 {
        // Cover opposite corners before visiting interior cells.
        for cell in [0, 11, 3, 8, 5, 6, 1, 10, 4, 7, 2, 9] {
            let Some(&feature) = cells[cell].get(rank) else {
                continue;
            };
            let [x, y] = feature.pixel;
            if accepted
                .iter()
                .any(|f| f.pixel[0].abs_diff(x).max(f.pixel[1].abs_diff(y)) < spacing)
            {
                continue;
            }
            let Some(next) = remaining.checked_sub(1) else {
                break 'candidates;
            };
            remaining = next;
            let center = feature.center();
            match crate::tracking::track(plane, plane, center, center, settings, &mut *cancelled) {
                Ok(Outcome::Found { center_px, .. }) if center_px == center => {
                    accepted.push(feature)
                }
                Err(crate::tracking::Error::Cancelled) => return Err(RegionError::Cancelled),
                _ => continue,
            }
            if accepted.len() == maximum {
                break 'candidates;
            }
        }
    }
    poll(cancelled)?;
    if accepted.len() < minimum {
        return Err(RegionError::InsufficientFeatures);
    }
    let [ax, ay] = accepted[0].center();
    let [bx, by] = accepted[1].center();
    if accepted.iter().all(|f| {
        let [x, y] = f.center();
        (x - ax) * (by - ay) == (y - ay) * (bx - ax)
    }) {
        return Err(RegionError::InsufficientFeatures);
    }
    accepted.sort_unstable_by_key(|f| [f.pixel[1], f.pixel[0]]);
    Ok(accepted.into_iter().map(Feature::center).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhausted_search_budget_keeps_an_admissible_group() {
        let mut samples = [0.; 28 * 28];
        let mut cells: Cells = Default::default();
        let candidates = [
            (0, [6, 6]),
            (11, [20, 20]),
            (3, [20, 6]),
            (8, [6, 20]),
            (5, [12, 12]),
            (6, [16, 16]),
        ];
        let patch = [0.1, 0.7, 0.2, 0.5, 0.3, 0.8, 0.9, 0.4, 0.6];
        for (cell, [x, y]) in candidates {
            for (row, values) in patch.chunks_exact(3).enumerate() {
                let first = ((y as usize - 1 + row) * 28) + x as usize - 1;
                samples[first..first + 3].copy_from_slice(values);
            }
            cells[cell].push(Feature {
                pixel: [x, y],
                score: 1.,
            });
        }
        let plane = Plane {
            width: 28,
            height: 28,
            samples: &samples,
        };
        let settings = Settings {
            template_px: [3, 3],
            radius_px: 1,
            minimum_confidence: 0.9,
        };
        let points = select(plane, cells, 5..=12, settings, 5, &mut || false).unwrap();
        assert_eq!(
            points,
            [
                [6.5, 6.5],
                [20.5, 6.5],
                [12.5, 12.5],
                [6.5, 20.5],
                [20.5, 20.5]
            ]
        );
    }
}
