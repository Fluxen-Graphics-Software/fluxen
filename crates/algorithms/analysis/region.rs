//! Bounded proposal of textured patches on a single source frame.
use super::{AutoTrackSpacing, Settings};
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
    (5..=12).contains(&centers.len()) && valid_centers(extent, template_px, centers)
}

fn valid_centers(extent: [u32; 2], template_px: [u32; 2], centers: &[[f32; 2]]) -> bool {
    centers.iter().enumerate().all(|(i, &point)| {
        super::template_fits(point, extent, template_px)
            && point.iter().all(|v| v.fract() == 0.5)
            && !centers[..i].contains(&point)
    })
}

/// Check a returned expanded automatic cohort against its source geometry.
///
/// The cohort has 5 to [super::MAX_EXPANDED_AUTO_TRACK_POINTS] distinct
/// pixel centers, full template/search support, matching half-open bounds,
/// minimum separation and noncollinearity. This checks geometry only.
/// The caller verifies the requested count and source identity.
pub fn valid_expanded_auto_centers(
    extent: [u32; 2],
    bounds: [u32; 4],
    settings: Settings,
    centers: &[[f32; 2]],
) -> bool {
    valid_budgeted_centers(
        extent,
        bounds,
        settings,
        AutoTrackSpacing::SearchWindow,
        centers,
        super::MAX_EXPANDED_AUTO_TRACK_POINTS,
    )
}

/// Check geometry and coverage support for the dense automatic tracking profile.
///
/// Validates the dense count limit, pixel centers, raster and optional region
/// support, minimum spacing and noncollinearity. This does not verify source
/// identity, texture quality or the requested minimum.
pub fn valid_dense_auto_centers(
    extent: [u32; 2],
    bounds: [u32; 4],
    settings: Settings,
    centers: &[[f32; 2]],
) -> bool {
    valid_dense_auto_centers_with_spacing(
        extent,
        bounds,
        settings,
        AutoTrackSpacing::SearchWindow,
        centers,
    )
}

/// Check dense reference geometry with the spacing used at detection.
///
/// The same count, half-pixel centers, full search margins, region and
/// noncollinearity constraints as [valid_dense_auto_centers] apply. This
/// checks geometry only. It cannot establish texture quality or source identity.
pub fn valid_dense_auto_centers_with_spacing(
    extent: [u32; 2],
    bounds: [u32; 4],
    settings: Settings,
    spacing: AutoTrackSpacing,
    centers: &[[f32; 2]],
) -> bool {
    valid_budgeted_centers(
        extent,
        bounds,
        settings,
        spacing,
        centers,
        super::MAX_DENSE_AUTO_TRACK_POINTS,
    )
}

fn valid_budgeted_centers(
    extent: [u32; 2],
    bounds: [u32; 4],
    settings: Settings,
    policy: AutoTrackSpacing,
    centers: &[[f32; 2]],
    maximum: usize,
) -> bool {
    (5..=maximum).contains(&centers.len())
        && super::valid_settings(settings)
        && valid_region(extent, bounds)
        && valid_centers(extent, settings.template_px, centers)
        && proposal_bounds(extent, bounds, settings)
            .is_some_and(|support| region_contains(extent, support, centers))
        && separated(settings, policy, centers)
        && noncollinear(centers)
}

/// Check the measured anchor spacing of a nonempty automatic track subset.
///
/// Up to 384 original pixel centers are allowed, including a single survivor
/// or a collinear subset after deletion. Pass raw anchors before corrections.
/// This checks settings, positive half-integer centers and separation only.
/// Use [valid_dense_auto_centers_with_spacing] for initial publication.
pub fn valid_auto_track_spacing(
    settings: Settings,
    policy: AutoTrackSpacing,
    centers: &[[f32; 2]],
) -> bool {
    (1..=super::MAX_DENSE_AUTO_TRACK_POINTS).contains(&centers.len())
        && super::valid_settings(settings)
        && centers.iter().flatten().all(|v| v.fract() == 0.5)
        && separated(settings, policy, centers)
}

fn separated(settings: Settings, policy: AutoTrackSpacing, centers: &[[f32; 2]]) -> bool {
    let spacing = minimum_spacing(settings, policy) as f32;
    centers.iter().enumerate().all(|(i, &[x, y])| {
        centers[..i]
            .iter()
            .all(|&[a, b]| (x - a).abs().max((y - b).abs()) >= spacing)
    })
}

fn noncollinear(centers: &[[f32; 2]]) -> bool {
    let [a, b, points @ ..] = centers else {
        return false;
    };
    let [ax, ay] = *a;
    let [bx, by] = *b;
    points
        .iter()
        .any(|&[x, y]| (x - ax) * (by - ay) != (y - ay) * (bx - ax))
}

fn minimum_spacing(settings: Settings, policy: AutoTrackSpacing) -> u32 {
    let [w, h] = settings.template_px;
    match policy {
        AutoTrackSpacing::SearchWindow => (2 * settings.radius_px + 1).max(w).max(h),
        AutoTrackSpacing::Template => w.max(h),
    }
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

const LEGACY_CELL_ORDER: [usize; 12] = [0, 11, 3, 8, 5, 6, 1, 10, 4, 7, 2, 9];
const EXPANDED_CELL_ORDER: [usize; 36] = [
    0, 35, 5, 30, 14, 21, 15, 20, 2, 33, 3, 32, 12, 23, 17, 18, 7, 28, 10, 25, 1, 34, 4, 31, 6, 29,
    11, 24, 13, 22, 16, 19, 8, 27, 9, 26,
];
const DENSE_GRID: [u32; 2] = [24, 16];
const DENSE_CELLS: usize = DENSE_GRID[0] as usize * DENSE_GRID[1] as usize;
const CELL_CANDIDATES: usize = 8;
const EXPANDED_SHORTLIST_CANDIDATES: usize = EXPANDED_CELL_ORDER.len() * CELL_CANDIDATES;
pub(super) const SCATTER_SCORE_WORK: u32 = 32_000_000;
const SCATTER_UNIQUENESS_WORK: u32 = 200_000_000;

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
    bounded_support(extent, bounds, settings, cancelled)
}

pub(super) fn bounded_support(
    extent: [u32; 2],
    bounds: [u32; 4],
    settings: Settings,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<[u32; 4], RegionError> {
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
    let cells = shortlist(
        plane,
        rgba,
        support,
        settings.template_px,
        [4, 3],
        cancelled,
    )?;
    let [width, height] = settings.template_px;
    let diameter = 2 * settings.radius_px + 1;
    // Preserve the legacy selector's candidate budget.
    let budget = SCATTER_UNIQUENESS_WORK / ((diameter * diameter + 1 + 108) * width * height);
    select(
        plane,
        cells,
        &LEGACY_CELL_ORDER,
        count,
        Selection {
            settings,
            policy: AutoTrackSpacing::SearchWindow,
            budget,
        },
        cancelled,
    )
}

pub(super) fn expanded_match_work(settings: Settings) -> u32 {
    let [width, height] = settings.template_px;
    // A fractional window includes its endpoints plus up to 2r interior
    // grid centers on each axis. Then charge reference and both refinements.
    let diameter = 2 * settings.radius_px + 2;
    (diameter * diameter + 1 + 108) * width * height
}

pub(super) fn expanded_max_unique_checks(settings: Settings) -> usize {
    EXPANDED_SHORTLIST_CANDIDATES
        .min((SCATTER_UNIQUENESS_WORK / expanded_match_work(settings)) as usize)
}

/// Upper bound from one permitted center per spacing-sized raster bin.
pub(super) fn support_capacity(
    [left, top, right, bottom]: [u32; 4],
    settings: Settings,
    policy: AutoTrackSpacing,
) -> usize {
    let spacing = minimum_spacing(settings, policy);
    ((right - left).div_ceil(spacing) * (bottom - top).div_ceil(spacing)) as usize
}

pub(super) fn dense_max_unique_checks(settings: Settings) -> usize {
    (DENSE_CELLS * CELL_CANDIDATES)
        .min((SCATTER_UNIQUENESS_WORK / expanded_match_work(settings)) as usize)
}

pub(super) fn propose_dense_on_plane(
    rgba: &[u8],
    plane: Plane<'_>,
    support: [u32; 4],
    count: RangeInclusive<usize>,
    settings: Settings,
    policy: AutoTrackSpacing,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<[f32; 2]>, RegionError> {
    let cells = shortlist(
        plane,
        rgba,
        support,
        settings.template_px,
        DENSE_GRID,
        cancelled,
    )?;
    // A stride coprime with 384 visits each cell once without filling a row first.
    let order: [usize; DENSE_CELLS] = std::array::from_fn(|index| index * 89 % DENSE_CELLS);
    select(
        plane,
        cells,
        &order,
        count,
        Selection {
            settings,
            policy,
            budget: dense_max_unique_checks(settings) as u32,
        },
        cancelled,
    )
}

pub(super) fn propose_expanded_on_plane(
    rgba: &[u8],
    plane: Plane<'_>,
    support: [u32; 4],
    count: RangeInclusive<usize>,
    settings: Settings,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<[f32; 2]>, RegionError> {
    let cells = shortlist(
        plane,
        rgba,
        support,
        settings.template_px,
        [6, 6],
        cancelled,
    )?;
    let budget = expanded_max_unique_checks(settings) as u32;
    select(
        plane,
        cells,
        &EXPANDED_CELL_ORDER,
        count,
        Selection {
            settings,
            policy: AutoTrackSpacing::SearchWindow,
            budget,
        },
        cancelled,
    )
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

type Cells<const N: usize> = [Vec<Feature>; N];

fn shortlist<const N: usize>(
    plane: Plane<'_>,
    rgba: &[u8],
    [left, top, right, bottom]: [u32; 4],
    template: [u32; 2],
    [columns, rows]: [u32; 2],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Cells<N>, RegionError> {
    let (width, height) = (right - left, bottom - top);
    let limit = 65_536.min(SCATTER_SCORE_WORK / (template[0] * template[1]));
    let mut step = 1;
    while width.div_ceil(step) * height.div_ceil(step) > limit {
        step += 1;
    }
    let mut cells: Cells<N> = std::array::from_fn(|_| Vec::with_capacity(CELL_CANDIDATES + 1));
    for y in (top..bottom).step_by(step as usize) {
        for (index, x) in (left..right).step_by(step as usize).enumerate() {
            if index.is_multiple_of(64) {
                poll(cancelled)?;
            }
            let Some(score) = strength(plane, rgba, [x, y], template) else {
                continue;
            };
            let cell = (y - top) * rows / height * columns + (x - left) * columns / width;
            let bucket = &mut cells[cell as usize];
            let rank = bucket.partition_point(|f| f.score >= score);
            if rank < CELL_CANDIDATES {
                bucket.insert(
                    rank,
                    Feature {
                        pixel: [x, y],
                        score,
                    },
                );
                bucket.truncate(CELL_CANDIDATES);
            }
        }
    }
    Ok(cells)
}

struct Selection {
    settings: Settings,
    policy: AutoTrackSpacing,
    budget: u32,
}

fn select<const N: usize>(
    plane: Plane<'_>,
    cells: Cells<N>,
    cell_order: &[usize; N],
    count: RangeInclusive<usize>,
    selection: Selection,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<[f32; 2]>, RegionError> {
    let (minimum, maximum) = count.into_inner();
    let Selection {
        settings,
        policy,
        budget: mut remaining,
    } = selection;
    let spacing = minimum_spacing(settings, policy);
    let mut accepted: Vec<Feature> = Vec::with_capacity(maximum);
    'candidates: for rank in 0..CELL_CANDIDATES {
        for &cell in cell_order {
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
    accepted.sort_unstable_by_key(|f| [f.pixel[1], f.pixel[0]]);
    let centers: Vec<_> = accepted.into_iter().map(Feature::center).collect();
    if !noncollinear(&centers) {
        return Err(RegionError::InsufficientFeatures);
    }
    Ok(centers)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhausted_search_budget_keeps_an_admissible_group() {
        let mut samples = [0.; 28 * 28];
        let mut cells: Cells<12> = Default::default();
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
        let points = select(
            plane,
            cells,
            &LEGACY_CELL_ORDER,
            5..=12,
            Selection {
                settings,
                policy: AutoTrackSpacing::SearchWindow,
                budget: 5,
            },
            &mut || false,
        )
        .unwrap();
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
