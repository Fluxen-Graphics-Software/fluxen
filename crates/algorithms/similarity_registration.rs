use std::sync::Arc;

use super::{AffineWarp, phase_correlate_rgba8};

// The second full-resolution search can return nearby variants of one broad proxy peak.
const REFINED_BASIN_RMS_PROXY_PIXELS: f32 = 2.0;
const MAX_REFINED_RUNNER_CANDIDATES: usize = 16;
const SEEDED_TRANSLATION_MARGIN: f32 = 0.03;
const SEEDED_MINIMUM_SCORE: f32 = 0.65;
const SEEDED_MINIMUM_PHASE_CONFIDENCE: f32 = 0.70;
const SEEDED_TRANSLATION_RADIUS: i32 = 2;

/// Bounds for a bounded, host-side similarity registration search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarityRegistrationConfig {
    maximum_rotation_radians: f32,
    minimum_scale: f32,
    maximum_scale: f32,
    minimum_overlap_ratio: f32,
    maximum_iterations: usize,
}

impl SimilarityRegistrationConfig {
    /// Creates validated bounds for rotation, scale, and valid image overlap.
    pub fn new(
        maximum_rotation_radians: f32,
        minimum_scale: f32,
        maximum_scale: f32,
        minimum_overlap_ratio: f32,
    ) -> Result<Self, SimilarityRegistrationError> {
        if !maximum_rotation_radians.is_finite()
            || maximum_rotation_radians <= 0.0
            || maximum_rotation_radians > std::f32::consts::PI
            || !minimum_scale.is_finite()
            || !maximum_scale.is_finite()
            || minimum_scale <= 0.0
            || maximum_scale <= minimum_scale
            || !minimum_overlap_ratio.is_finite()
            || !(0.0..=1.0).contains(&minimum_overlap_ratio)
            || minimum_overlap_ratio == 0.0
        {
            return Err(SimilarityRegistrationError::InvalidConfig);
        }
        Ok(Self {
            maximum_rotation_radians,
            minimum_scale,
            maximum_scale,
            minimum_overlap_ratio,
            // A search refines at most 17 seeds, with 22 rounds per seed (12 proxy, 10 full).
            // Keep the default above that bound so existing estimates remain unchanged.
            maximum_iterations: 1000,
        })
    }

    /// Sets the maximum number of refinement rounds used to estimate a transform.
    pub fn with_maximum_iterations(
        mut self,
        maximum_iterations: usize,
    ) -> Result<Self, SimilarityRegistrationError> {
        if maximum_iterations == 0 {
            return Err(SimilarityRegistrationError::InvalidConfig);
        }
        self.maximum_iterations = maximum_iterations;
        Ok(self)
    }
}

/// Estimates a bounded similarity transform using a deterministic CPU control search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarityRegistration {
    config: SimilarityRegistrationConfig,
}

impl SimilarityRegistration {
    /// Creates a similarity estimator from validated search bounds.
    pub const fn new(config: SimilarityRegistrationConfig) -> Self {
        Self { config }
    }

    /// Estimates the output-to-input affine sampling map from reference pixels into `moving`.
    ///
    /// The search uses normalized luminance correlation on a deterministic image grid. This is
    /// intended as compact registration control work; image resampling remains available through
    /// the existing GPU `AffineWarp` graph operation.
    pub fn estimate_rgba8(
        self,
        reference: &[u8],
        moving: &[u8],
        width: u32,
        height: u32,
    ) -> Result<SimilarityTransform, SimilarityRegistrationError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(SimilarityRegistrationError::ImageTooLarge)?;
        if width < 8 || height < 8 {
            return Err(SimilarityRegistrationError::InvalidExtent { width, height });
        }
        for pixels in [reference, moving] {
            if pixels.len() != expected {
                return Err(SimilarityRegistrationError::InputLength {
                    expected,
                    actual: pixels.len(),
                });
            }
        }

        let maximum_proxy_scale = (width.min(height) / 32).max(1);
        let common_divisor = greatest_common_divisor(width, height);
        let proxy_scale = (1..=maximum_proxy_scale.min(common_divisor))
            .rev()
            .find(|factor| width.is_multiple_of(*factor) && height.is_multiple_of(*factor))
            .unwrap_or(1);
        let (full_reference_luma, reference_luma) =
            registration_luminance(reference, width, height, proxy_scale);
        let (full_moving_luma, moving_luma) =
            registration_luminance(moving, width, height, proxy_scale);
        if variance(&reference_luma) < 4.0 || variance(&moving_luma) < 4.0 {
            return Err(SimilarityRegistrationError::InsufficientTexture);
        }

        let proxy_width = width.div_ceil(proxy_scale);
        let proxy_height = height.div_ceil(proxy_scale);
        let proxy_center = [
            (proxy_width as f32 - 1.0) * 0.5,
            (proxy_height as f32 - 1.0) * 0.5,
        ];
        let center = [(width as f32 - 1.0) * 0.5, (height as f32 - 1.0) * 0.5];
        let maximum_shift = proxy_width.min(proxy_height) as f32 * 0.25;
        let search = SimilaritySearch {
            reference: &reference_luma,
            moving: &moving_luma,
            full_reference: &full_reference_luma,
            full_moving: &full_moving_luma,
            proxy_width,
            proxy_height,
            width,
            height,
            proxy_scale,
            proxy_center,
            center,
            maximum_shift,
            config: self.config,
        };

        if let Some(estimate) = try_phase_seeded_estimate(&search) {
            return Ok(estimate);
        }

        let mut coarse_scores = score_coarse_candidates(
            &reference_luma,
            &moving_luma,
            proxy_width,
            proxy_height,
            proxy_center,
            maximum_shift,
            self.config,
        );
        let mut best = Candidate::default();
        let mut best_score = f32::NEG_INFINITY;
        for (candidate, score) in &coarse_scores {
            if *score > best_score {
                best = *candidate;
                best_score = *score;
            }
        }
        let coarse_best = best;
        let mut iterations_used = 0;
        let (mut best, mut best_score) =
            refine_similarity_candidate(&search, coarse_best, &mut iterations_used);
        if !best_score.is_finite() || best_score < 0.2 {
            return Err(SimilarityRegistrationError::NoReliableMatch { score: best_score });
        }
        coarse_scores.sort_by(|left, right| right.1.total_cmp(&left.1));
        let mut runner_up = None;
        let mut refined_runner_count = 0;
        let mut coarse_basin_radius = 0.0_f32;
        for (seed, _) in &coarse_scores {
            let seed_distance =
                mapped_point_rms(*seed, coarse_best, proxy_center, proxy_width, proxy_height);
            if seed_distance <= coarse_basin_radius
                || !is_coarse_local_peak(
                    *seed,
                    &reference_luma,
                    &moving_luma,
                    proxy_width,
                    proxy_height,
                    proxy_center,
                    self.config,
                )
            {
                continue;
            }

            let (refined, refined_score) =
                refine_similarity_candidate(&search, *seed, &mut iterations_used);
            refined_runner_count += 1;
            let refined_distance =
                mapped_point_rms(refined, best, center, width, height) / proxy_scale as f32;
            if refined_distance <= REFINED_BASIN_RMS_PROXY_PIXELS {
                coarse_basin_radius = coarse_basin_radius.max(refined_distance);
                if refined_score > best_score {
                    best = refined;
                    best_score = refined_score;
                }
            } else if overlap_ratio(width, height, refined, center)
                >= self.config.minimum_overlap_ratio
            {
                runner_up = Some((refined, refined_score));
                break;
            }
            if refined_runner_count >= MAX_REFINED_RUNNER_CANDIDATES {
                break;
            }
        }
        let runner_up_score = runner_up.map_or(f32::NEG_INFINITY, |(_, score)| score);
        let best_overlap_ratio = overlap_ratio(width, height, best, center);
        if best_overlap_ratio < self.config.minimum_overlap_ratio {
            return Err(SimilarityRegistrationError::InsufficientOverlap {
                actual: best_overlap_ratio,
                minimum: self.config.minimum_overlap_ratio,
            });
        }
        if best_score - runner_up_score < 0.03 {
            return Err(SimilarityRegistrationError::AmbiguousMatch {
                best_score,
                runner_up_score,
            });
        }

        Ok(SimilarityTransform {
            reference_to_moving: best.sampling_warp(center),
            confidence: ((best_score + 1.0) * 0.5).clamp(0.0, 1.0),
            overlap_ratio: best_overlap_ratio,
            iterations_used,
        })
    }
}

#[derive(Clone, Copy)]
struct SimilaritySearch<'a> {
    reference: &'a [f32],
    moving: &'a [f32],
    full_reference: &'a [f32],
    full_moving: &'a [f32],
    proxy_width: u32,
    proxy_height: u32,
    width: u32,
    height: u32,
    proxy_scale: u32,
    proxy_center: [f32; 2],
    center: [f32; 2],
    maximum_shift: f32,
    config: SimilarityRegistrationConfig,
}

const MIN_PARALLEL_CANDIDATE_CHUNK: usize = 8_192;
const COARSE_SCORE_STRIDE: u32 = 4;
const MAX_COARSE_AXIS_SCRATCH_BYTES: usize = 256 * 1024;

#[cfg(test)]
std::thread_local! {
    static COARSE_AXIS_DECOMPOSITIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static COARSE_CACHED_SAMPLE_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SCALAR_CORRELATION_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct CoarseReferenceSample {
    x: f32,
    y: f32,
    value: f32,
}

struct CoarseAffineSampleBasis {
    base_offset_x: f32,
    base_offset_y: f32,
    linear_x: Vec<f32>,
    linear_y: Vec<f32>,
    reference_samples: Arc<[CoarseReferenceSample]>,
}

#[derive(Clone, Copy)]
struct CoarseAxisTap {
    offset: u32,
    weight: f32,
}

const OUTSIDE_COARSE_AXIS: u32 = u32::MAX;

struct CoarseRowSpan {
    start: u32,
    end: u32,
}

struct CoarseRowSpans {
    spans: Vec<CoarseRowSpan>,
    columns: usize,
    rows: usize,
    axis_entries: usize,
}

impl CoarseRowSpans {
    fn new(width: u32, height: u32, shift_count: usize, budget: usize) -> Option<Self> {
        let columns = width.div_ceil(COARSE_SCORE_STRIDE) as usize;
        let rows = height.div_ceil(COARSE_SCORE_STRIDE) as usize;
        let axis_entries = rows.checked_mul(shift_count)?;
        let entries = axis_entries.checked_mul(2)?;
        if entries.checked_mul(std::mem::size_of::<CoarseRowSpan>())? > budget {
            return None;
        }
        Some(Self {
            spans: Vec::with_capacity(entries),
            columns,
            rows,
            axis_entries,
        })
    }

    fn fill(&mut self, taps: &[CoarseAxisTap]) {
        self.spans.clear();
        for row in taps.chunks_exact(self.columns) {
            let mut span = CoarseRowSpan { start: 0, end: 0 };
            for (column, tap) in row.iter().enumerate() {
                if tap.offset == OUTSIDE_COARSE_AXIS {
                    continue;
                }
                let column = column as u32;
                if span.end == 0 {
                    span.start = column;
                } else if span.end != column {
                    // A non-contiguous row cannot be represented by this cache.
                    self.spans.clear();
                    return;
                }
                span.end = column + 1;
            }
            self.spans.push(span);
        }
    }

    fn shifted_rows(
        &self,
        horizontal_shift: usize,
        vertical_shift: usize,
    ) -> Option<(&[CoarseRowSpan], &[CoarseRowSpan])> {
        if self.spans.is_empty() {
            return None;
        }
        let x_start = horizontal_shift * self.rows;
        let y_start = self.axis_entries + vertical_shift * self.rows;
        Some((
            &self.spans[x_start..x_start + self.rows],
            &self.spans[y_start..y_start + self.rows],
        ))
    }
}

struct CoarseAxisScratch {
    taps: Vec<CoarseAxisTap>,
    row_spans: Option<CoarseRowSpans>,
    sample_count: usize,
    axis_entries: usize,
}

impl CoarseAxisScratch {
    fn new(sample_count: usize, shift_count: usize, width: u32, height: u32) -> Option<Self> {
        // Cached row offsets are stored as u32, like the scalar pixel indices.
        width.checked_mul(height)?;
        let axis_entries = sample_count.checked_mul(shift_count)?;
        let entries = axis_entries.checked_mul(2)?;
        let bytes = entries.checked_mul(std::mem::size_of::<CoarseAxisTap>())?;
        if bytes > MAX_COARSE_AXIS_SCRATCH_BYTES {
            return None;
        }
        Some(Self {
            taps: Vec::with_capacity(entries),
            row_spans: CoarseRowSpans::new(
                width,
                height,
                shift_count,
                MAX_COARSE_AXIS_SCRATCH_BYTES - bytes,
            ),
            sample_count,
            axis_entries,
        })
    }

    fn fill(&mut self, basis: &CoarseAffineSampleBasis, width: u32, height: u32, shift_steps: i32) {
        self.taps.clear();
        for (linear, base_offset, extent, stride) in [
            (basis.linear_x.as_slice(), basis.base_offset_x, width, 1),
            (
                basis.linear_y.as_slice(),
                basis.base_offset_y,
                height,
                width,
            ),
        ] {
            let end = extent as f32 - 2.0;
            for shift in -shift_steps..=shift_steps {
                let offset = base_offset + shift as f32;
                self.taps.extend(linear.iter().map(|linear| {
                    let source = *linear + offset;
                    if source < 1.0 || source >= end {
                        return CoarseAxisTap {
                            offset: OUTSIDE_COARSE_AXIS,
                            weight: 0.0,
                        };
                    }
                    #[cfg(test)]
                    COARSE_AXIS_DECOMPOSITIONS.with(|count| count.set(count.get() + 1));
                    let floor = source.floor() as u32;
                    CoarseAxisTap {
                        offset: floor * stride,
                        weight: source - floor as f32,
                    }
                }));
            }
        }
        if let Some(row_spans) = &mut self.row_spans {
            row_spans.fill(&self.taps);
        }
    }

    fn correlate(
        &self,
        moving: &[f32],
        width: u32,
        reference: &[CoarseReferenceSample],
        horizontal_shift: usize,
        vertical_shift: usize,
    ) -> f32 {
        let x_start = horizontal_shift * self.sample_count;
        let y_start = self.axis_entries + vertical_shift * self.sample_count;
        let x_taps = &self.taps[x_start..x_start + self.sample_count];
        let y_taps = &self.taps[y_start..y_start + self.sample_count];
        let mut moments = CoarseCorrelationMoments::default();
        if let Some(row_spans) = &self.row_spans
            && let Some((x_rows, y_rows)) = row_spans.shifted_rows(horizontal_shift, vertical_shift)
        {
            for (row, (x_span, y_span)) in x_rows.iter().zip(y_rows).enumerate() {
                let start = x_span.start.max(y_span.start) as usize;
                let end = x_span.end.min(y_span.end) as usize;
                if start >= end {
                    continue;
                }
                let offset = row * row_spans.columns;
                let interval = offset + start..offset + end;
                for ((sample, x), y) in reference[interval.clone()]
                    .iter()
                    .zip(&x_taps[interval.clone()])
                    .zip(&y_taps[interval])
                {
                    #[cfg(test)]
                    COARSE_CACHED_SAMPLE_VISITS.with(|count| count.set(count.get() + 1));
                    moments.add_cached_sample(moving, width, sample.value, *x, *y);
                }
            }
        } else {
            for ((sample, x), y) in reference.iter().zip(x_taps).zip(y_taps) {
                #[cfg(test)]
                COARSE_CACHED_SAMPLE_VISITS.with(|count| count.set(count.get() + 1));
                if x.offset != OUTSIDE_COARSE_AXIS && y.offset != OUTSIDE_COARSE_AXIS {
                    moments.add_cached_sample(moving, width, sample.value, *x, *y);
                }
            }
        }
        moments.score()
    }
}

#[derive(Default)]
struct CoarseCorrelationMoments {
    count: f64,
    reference_sum: f64,
    moving_sum: f64,
    reference_square_sum: f64,
    moving_square_sum: f64,
    product_sum: f64,
}

impl CoarseCorrelationMoments {
    #[inline]
    fn add_cached_sample(
        &mut self,
        moving: &[f32],
        width: u32,
        reference_value: f32,
        x: CoarseAxisTap,
        y: CoarseAxisTap,
    ) {
        let top_left = (x.offset + y.offset) as usize;
        let bottom_left = top_left + width as usize;
        let moving_value = bilinear_from_taps(
            moving[top_left],
            moving[top_left + 1],
            moving[bottom_left],
            moving[bottom_left + 1],
            x.weight,
            y.weight,
        );
        self.add(reference_value, moving_value);
    }

    #[inline]
    fn add(&mut self, reference_value: f32, moving_value: f32) {
        let reference_value = f64::from(reference_value);
        let moving_value = f64::from(moving_value);
        self.count += 1.0;
        self.reference_sum += reference_value;
        self.moving_sum += moving_value;
        self.reference_square_sum += reference_value * reference_value;
        self.moving_square_sum += moving_value * moving_value;
        self.product_sum += reference_value * moving_value;
    }

    fn score(self) -> f32 {
        if self.count < 16.0 {
            return f32::NEG_INFINITY;
        }
        let covariance = self.product_sum - self.reference_sum * self.moving_sum / self.count;
        let reference_variance =
            self.reference_square_sum - self.reference_sum * self.reference_sum / self.count;
        let moving_variance =
            self.moving_square_sum - self.moving_sum * self.moving_sum / self.count;
        let denominator = (reference_variance.max(0.0) * moving_variance.max(0.0)).sqrt();
        if denominator <= f64::EPSILON {
            f32::NEG_INFINITY
        } else {
            (covariance / denominator) as f32
        }
    }
}

fn coarse_affine_sample_bases(
    reference: &[f32],
    width: u32,
    height: u32,
    center: [f32; 2],
    config: SimilarityRegistrationConfig,
) -> Vec<CoarseAffineSampleBasis> {
    let sample_count = width.div_ceil(COARSE_SCORE_STRIDE) as usize
        * height.div_ceil(COARSE_SCORE_STRIDE) as usize;
    let mut reference_samples = Vec::with_capacity(sample_count);
    for y in (0..height).step_by(COARSE_SCORE_STRIDE as usize) {
        for x in (0..width).step_by(COARSE_SCORE_STRIDE as usize) {
            reference_samples.push(CoarseReferenceSample {
                x: x as f32,
                y: y as f32,
                value: reference[(y * width + x) as usize],
            });
        }
    }

    let reference_samples: Arc<[CoarseReferenceSample]> = reference_samples.into();
    let mut bases = Vec::with_capacity(9 * 9);
    for rotation_index in 0..=8 {
        let angle = -config.maximum_rotation_radians
            + 2.0 * config.maximum_rotation_radians * rotation_index as f32 / 8.0;
        let (sine, cosine) = angle.sin_cos();
        for scale_index in 0..=8 {
            let scale = config.minimum_scale
                + (config.maximum_scale - config.minimum_scale) * scale_index as f32 / 8.0;
            let a = scale * cosine;
            let b = scale * sine;
            let negative_b = -b;
            let base_offset_x = center[0] - a * center[0] + b * center[1];
            let base_offset_y = center[1] - b * center[0] - a * center[1];
            let mut linear_x = Vec::with_capacity(reference_samples.len());
            let mut linear_y = Vec::with_capacity(reference_samples.len());
            for sample in reference_samples.iter() {
                linear_x.push(a * sample.x + negative_b * sample.y);
                linear_y.push(b * sample.x + a * sample.y);
            }
            bases.push(CoarseAffineSampleBasis {
                base_offset_x,
                base_offset_y,
                linear_x,
                linear_y,
                reference_samples: Arc::clone(&reference_samples),
            });
        }
    }
    bases
}

fn correlation_score_with_basis(
    moving: &[f32],
    width: u32,
    height: u32,
    candidate: Candidate,
    basis: &CoarseAffineSampleBasis,
) -> f32 {
    let offset_x = basis.base_offset_x + candidate.shift_x;
    let offset_y = basis.base_offset_y + candidate.shift_y;
    let mut moments = CoarseCorrelationMoments::default();
    for (index, sample) in basis.reference_samples.iter().enumerate() {
        let source_x = basis.linear_x[index] + offset_x;
        let source_y = basis.linear_y[index] + offset_y;
        if source_x < 1.0
            || source_y < 1.0
            || source_x >= width as f32 - 2.0
            || source_y >= height as f32 - 2.0
        {
            continue;
        }
        #[cfg(test)]
        COARSE_AXIS_DECOMPOSITIONS.with(|count| count.set(count.get() + 2));
        let moving_value = sample_bilinear(moving, width, source_x, source_y);
        moments.add(sample.value, moving_value);
    }
    moments.score()
}

fn score_coarse_candidates(
    reference: &[f32],
    moving: &[f32],
    width: u32,
    height: u32,
    center: [f32; 2],
    maximum_shift: f32,
    config: SimilarityRegistrationConfig,
) -> Vec<(Candidate, f32)> {
    let translation_steps = maximum_shift.ceil() as i32;
    let translation_side = (translation_steps * 2 + 1) as usize;
    let translation_count = translation_side * translation_side;
    let candidate_count = 9 * 9 * translation_count;
    let sample_bases = coarse_affine_sample_bases(reference, width, height, center, config);
    let mut scores = vec![(Candidate::default(), f32::NEG_INFINITY); candidate_count];
    score_coarse_candidate_range(
        moving,
        width,
        height,
        config,
        translation_steps,
        translation_side,
        translation_count,
        &sample_bases,
        0,
        &mut scores,
    );
    scores
}

#[allow(clippy::too_many_arguments)]
fn score_coarse_candidate_range(
    moving: &[f32],
    width: u32,
    height: u32,
    config: SimilarityRegistrationConfig,
    translation_steps: i32,
    translation_side: usize,
    translation_count: usize,
    sample_bases: &[CoarseAffineSampleBasis],
    start_index: usize,
    output: &mut [(Candidate, f32)],
) {
    if output.len() > MIN_PARALLEL_CANDIDATE_CHUNK && rayon_core::current_num_threads() > 1 {
        let midpoint = output.len() / 2;
        let (left, right) = output.split_at_mut(midpoint);
        rayon_core::join(
            || {
                score_coarse_candidate_range(
                    moving,
                    width,
                    height,
                    config,
                    translation_steps,
                    translation_side,
                    translation_count,
                    sample_bases,
                    start_index,
                    left,
                );
            },
            || {
                score_coarse_candidate_range(
                    moving,
                    width,
                    height,
                    config,
                    translation_steps,
                    translation_side,
                    translation_count,
                    sample_bases,
                    start_index + midpoint,
                    right,
                );
            },
        );
        return;
    }

    let mut scratch = CoarseAxisScratch::new(
        sample_bases[0].reference_samples.len(),
        translation_side,
        width,
        height,
    );
    let mut active_basis = None;
    for (offset, slot) in output.iter_mut().enumerate() {
        let candidate_index = start_index + offset;
        let rotation_index = candidate_index / (9 * translation_count);
        let scale_index = (candidate_index / translation_count) % 9;
        let translation_index = candidate_index % translation_count;
        let shift_y_index = (translation_index / translation_side) as i32 - translation_steps;
        let shift_x_index = (translation_index % translation_side) as i32 - translation_steps;
        let angle = -config.maximum_rotation_radians
            + 2.0 * config.maximum_rotation_radians * rotation_index as f32 / 8.0;
        let scale = config.minimum_scale
            + (config.maximum_scale - config.minimum_scale) * scale_index as f32 / 8.0;
        let candidate = Candidate {
            angle,
            scale,
            shift_x: shift_x_index as f32,
            shift_y: shift_y_index as f32,
        };
        let basis_index = rotation_index * 9 + scale_index;
        let basis = &sample_bases[basis_index];
        let score = if let Some(scratch) = &mut scratch {
            if active_basis != Some(basis_index) {
                scratch.fill(basis, width, height, translation_steps);
                active_basis = Some(basis_index);
            }
            scratch.correlate(
                moving,
                width,
                &basis.reference_samples,
                translation_index % translation_side,
                translation_index / translation_side,
            )
        } else {
            correlation_score_with_basis(moving, width, height, candidate, basis)
        };
        *slot = (candidate, score);
    }
}

fn try_phase_seeded_estimate(search: &SimilaritySearch<'_>) -> Option<SimilarityTransform> {
    let SimilaritySearch {
        reference,
        moving,
        proxy_width,
        proxy_height,
        width,
        height,
        proxy_center,
        center,
        maximum_shift,
        config,
        ..
    } = *search;
    let fft_width = proxy_width
        .checked_add((maximum_shift.ceil() as u32).checked_mul(2)?)?
        .checked_add(2)?
        .checked_next_power_of_two()?;
    let fft_height = proxy_height
        .checked_add((maximum_shift.ceil() as u32).checked_mul(2)?)?
        .checked_add(2)?
        .checked_next_power_of_two()?;
    let reference_fft =
        padded_luminance_rgba8(reference, proxy_width, proxy_height, fft_width, fft_height);
    let moving_fft =
        padded_luminance_rgba8(moving, proxy_width, proxy_height, fft_width, fft_height);
    let translation =
        phase_correlate_rgba8(&reference_fft, &moving_fft, fft_width, fft_height).ok()?;
    if translation.confidence() < SEEDED_MINIMUM_PHASE_CONFIDENCE
        || translation.dx.unsigned_abs() as f32 > maximum_shift + 2.0
        || translation.dy.unsigned_abs() as f32 > maximum_shift + 2.0
    {
        return None;
    }

    let translation_steps = maximum_shift.ceil() as i32;
    let mut translations = Vec::with_capacity(((translation_steps * 2 + 1).pow(2)) as usize);
    for shift_y in -translation_steps..=translation_steps {
        for shift_x in -translation_steps..=translation_steps {
            let candidate = Candidate {
                scale: 1.0,
                shift_x: shift_x as f32,
                shift_y: shift_y as f32,
                ..Candidate::default()
            };
            translations.push((
                candidate,
                correlation_score(
                    reference,
                    moving,
                    proxy_width,
                    proxy_height,
                    candidate,
                    proxy_center,
                    4,
                ),
            ));
        }
    }
    translations.sort_by(|left, right| right.1.total_cmp(&left.1));
    let translation_best = translations.first().copied()?;
    let translation_runner_up = translations.iter().find(|(candidate, _)| {
        mapped_point_rms(
            *candidate,
            translation_best.0,
            proxy_center,
            proxy_width,
            proxy_height,
        ) > REFINED_BASIN_RMS_PROXY_PIXELS
    });
    if translation_best.1 < SEEDED_MINIMUM_SCORE
        || mapped_point_rms(
            Candidate {
                scale: 1.0,
                shift_x: translation.dx as f32,
                shift_y: translation.dy as f32,
                ..Candidate::default()
            },
            translation_best.0,
            proxy_center,
            proxy_width,
            proxy_height,
        ) > REFINED_BASIN_RMS_PROXY_PIXELS
        || translation_runner_up
            .is_some_and(|(_, score)| translation_best.1 - score < SEEDED_TRANSLATION_MARGIN)
    {
        return None;
    }

    let translation_radius = SEEDED_TRANSLATION_RADIUS;
    let mut local_candidates = Vec::with_capacity(9 * 9 * 25);
    for rotation_index in 0..=8 {
        let angle = -config.maximum_rotation_radians
            + 2.0 * config.maximum_rotation_radians * rotation_index as f32 / 8.0;
        for scale_index in 0..=8 {
            let scale = config.minimum_scale
                + (config.maximum_scale - config.minimum_scale) * scale_index as f32 / 8.0;
            for shift_y in -translation_radius..=translation_radius {
                for shift_x in -translation_radius..=translation_radius {
                    let candidate = Candidate {
                        angle,
                        scale,
                        shift_x: (translation_best.0.shift_x + shift_x as f32)
                            .clamp(-maximum_shift, maximum_shift),
                        shift_y: (translation_best.0.shift_y + shift_y as f32)
                            .clamp(-maximum_shift, maximum_shift),
                    };
                    let score = correlation_score(
                        reference,
                        moving,
                        proxy_width,
                        proxy_height,
                        candidate,
                        proxy_center,
                        4,
                    );
                    local_candidates.push((candidate, score));
                }
            }
        }
    }
    local_candidates.sort_by(|left, right| right.1.total_cmp(&left.1));
    let (coarse_best, coarse_score) = local_candidates.first().copied()?;
    let local_runner_up = local_candidates.iter().find(|(candidate, _)| {
        mapped_point_rms(
            *candidate,
            coarse_best,
            proxy_center,
            proxy_width,
            proxy_height,
        ) > REFINED_BASIN_RMS_PROXY_PIXELS
    });
    if coarse_score < SEEDED_MINIMUM_SCORE {
        return None;
    }

    let mut iterations_used = 0;
    let (mut best, mut best_score) =
        refine_similarity_candidate(search, coarse_best, &mut iterations_used);
    if let Some((runner_candidate, runner_score)) = local_runner_up
        .copied()
        .filter(|(_, score)| coarse_score - score < SEEDED_TRANSLATION_MARGIN)
    {
        if runner_score < SEEDED_MINIMUM_SCORE {
            return None;
        }
        let (runner, refined_runner_score) =
            refine_similarity_candidate(search, runner_candidate, &mut iterations_used);
        if refined_runner_score > best_score {
            (best, best_score) = (runner, refined_runner_score);
        } else if best_score - refined_runner_score < SEEDED_TRANSLATION_MARGIN {
            return None;
        }
    }
    let overlap_ratio = overlap_ratio(width, height, best, center);
    if !best_score.is_finite()
        || best_score < SEEDED_MINIMUM_SCORE
        || overlap_ratio < config.minimum_overlap_ratio
    {
        return None;
    }
    Some(SimilarityTransform {
        reference_to_moving: best.sampling_warp(center),
        confidence: ((best_score + 1.0) * 0.5).clamp(0.0, 1.0),
        overlap_ratio,
        iterations_used,
    })
}

fn refine_similarity_candidate(
    search: &SimilaritySearch<'_>,
    seed: Candidate,
    iterations_used: &mut usize,
) -> (Candidate, f32) {
    let proxy_refined = refine_proxy_candidate(search, seed, iterations_used);
    refine_full_candidate(search, proxy_refined, iterations_used)
}

fn padded_luminance_rgba8(
    input: &[f32],
    width: u32,
    height: u32,
    padded_width: u32,
    padded_height: u32,
) -> Vec<u8> {
    let fill = (input.iter().sum::<f32>() / input.len() as f32).round() as u8;
    let mut output = vec![0_u8; (padded_width * padded_height * 4) as usize];
    for pixel in output.as_chunks_mut::<4>().0 {
        pixel.copy_from_slice(&[fill, fill, fill, 255]);
    }
    let offset_x = (padded_width - width) / 2;
    let offset_y = (padded_height - height) / 2;
    for y in 0..height {
        for x in 0..width {
            let value = input[(y * width + x) as usize].round().clamp(0.0, 255.0) as u8;
            let offset = (((y + offset_y) * padded_width + x + offset_x) * 4) as usize;
            output[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    output
}

const REFINEMENT_AXIS_CHOICES: usize = 3;
const REFINEMENT_CANDIDATE_COUNT: usize = REFINEMENT_AXIS_CHOICES.pow(4);

struct RefinementStencil {
    // Axis order matches the original angle, scale, y, x traversal.
    axes: [[f32; REFINEMENT_AXIS_CHOICES]; 4],
}

impl RefinementStencil {
    fn around(
        anchor: Candidate,
        config: SimilarityRegistrationConfig,
        maximum_shift: f32,
        [angle_step, scale_step, shift_step]: [f32; 3],
    ) -> Self {
        let offsets = [-1.0_f32, 0.0, 1.0];
        Self {
            axes: [
                offsets.map(|offset| {
                    (anchor.angle + offset * angle_step).clamp(
                        -config.maximum_rotation_radians,
                        config.maximum_rotation_radians,
                    )
                }),
                offsets.map(|offset| {
                    (anchor.scale + offset * scale_step)
                        .clamp(config.minimum_scale, config.maximum_scale)
                }),
                offsets.map(|offset| {
                    (anchor.shift_y + offset * shift_step).clamp(-maximum_shift, maximum_shift)
                }),
                offsets.map(|offset| {
                    (anchor.shift_x + offset * shift_step).clamp(-maximum_shift, maximum_shift)
                }),
            ],
        }
    }

    fn select(
        &self,
        anchor: Candidate,
        mut score: impl FnMut([usize; 4], Candidate) -> f32,
    ) -> (Candidate, f32) {
        let [angles, scales, shifts_y, shifts_x] = self.axes;
        let mut best = anchor;
        let mut best_score = f32::NEG_INFINITY;
        for (angle_index, angle) in angles.into_iter().enumerate() {
            for (scale_index, scale) in scales.into_iter().enumerate() {
                for (y_index, shift_y) in shifts_y.into_iter().enumerate() {
                    for (x_index, shift_x) in shifts_x.into_iter().enumerate() {
                        let candidate = Candidate {
                            angle,
                            scale,
                            shift_x,
                            shift_y,
                        };
                        let score = score([angle_index, scale_index, y_index, x_index], candidate);
                        if score > best_score {
                            best = candidate;
                            best_score = score;
                        }
                    }
                }
            }
        }
        (best, best_score)
    }

    fn overlap(&self, previous: &Self) -> [[Option<usize>; REFINEMENT_AXIS_CHOICES]; 4] {
        std::array::from_fn(|axis| {
            self.axes[axis].map(|value| {
                previous.axes[axis]
                    .iter()
                    .position(|previous| previous.to_bits() == value.to_bits())
            })
        })
    }
}

fn refinement_score_index([angle, scale, y, x]: [usize; 4]) -> usize {
    (((angle * REFINEMENT_AXIS_CHOICES + scale) * REFINEMENT_AXIS_CHOICES + y)
        * REFINEMENT_AXIS_CHOICES)
        + x
}

fn refine_at_scale(
    anchor: Candidate,
    config: SimilarityRegistrationConfig,
    maximum_shift: f32,
    steps: [f32; 3],
    iterations_used: &mut usize,
    mut score: impl FnMut(Candidate) -> f32,
) -> Option<(Candidate, f32)> {
    if *iterations_used >= config.maximum_iterations {
        return None;
    }
    let first = RefinementStencil::around(anchor, config, maximum_shift, steps);
    *iterations_used += 1;
    if *iterations_used == config.maximum_iterations {
        return Some(first.select(anchor, |_, candidate| score(candidate)));
    }

    let mut scores = [0.0; REFINEMENT_CANDIDATE_COUNT];
    let (best, best_score) = first.select(anchor, |indices, candidate| {
        let value = score(candidate);
        scores[refinement_score_index(indices)] = value;
        value
    });
    *iterations_used += 1;
    if best.parameter_bits() == anchor.parameter_bits() {
        // The unchanged anchor yields the same ordered stencil again.
        return Some((best, best_score));
    }

    let second = RefinementStencil::around(best, config, maximum_shift, steps);
    let overlap = second.overlap(&first);
    Some(second.select(best, |[angle, scale, y, x], candidate| {
        if let [Some(angle), Some(scale), Some(y), Some(x)] = [
            overlap[0][angle],
            overlap[1][scale],
            overlap[2][y],
            overlap[3][x],
        ] {
            scores[refinement_score_index([angle, scale, y, x])]
        } else {
            score(candidate)
        }
    }))
}

fn refine_proxy_candidate(
    search: &SimilaritySearch<'_>,
    seed: Candidate,
    iterations_used: &mut usize,
) -> Candidate {
    let SimilaritySearch {
        reference,
        moving,
        proxy_width: width,
        proxy_height: height,
        proxy_center: center,
        maximum_shift,
        config,
        ..
    } = *search;
    let mut candidate = seed;
    let mut steps = [
        config.maximum_rotation_radians / 8.0,
        (config.maximum_scale - config.minimum_scale) / 8.0,
        1.0,
    ];
    for _ in 0..6 {
        let Some((next, _)) = refine_at_scale(
            candidate,
            config,
            maximum_shift,
            steps,
            iterations_used,
            |candidate| correlation_score(reference, moving, width, height, candidate, center, 1),
        ) else {
            break;
        };
        candidate = next;
        steps = steps.map(|step| step * 0.25);
    }
    candidate
}

fn refine_full_candidate(
    search: &SimilaritySearch<'_>,
    seed: Candidate,
    iterations_used: &mut usize,
) -> (Candidate, f32) {
    let SimilaritySearch {
        full_reference: reference,
        full_moving: moving,
        width,
        height,
        proxy_scale,
        center,
        config,
        ..
    } = *search;
    let mut candidate = Candidate {
        shift_x: seed.shift_x * proxy_scale as f32,
        shift_y: seed.shift_y * proxy_scale as f32,
        ..seed
    };
    let maximum_shift = width.min(height) as f32 * 0.25;
    let mut steps = [
        config.maximum_rotation_radians / 16.0,
        (config.maximum_scale - config.minimum_scale) / 16.0,
        1.0,
    ];
    let mut final_score = correlation_score(reference, moving, width, height, candidate, center, 1);
    for stride in [8, 4, 2, 1, 1] {
        let Some((next, next_score)) = refine_at_scale(
            candidate,
            config,
            maximum_shift,
            steps,
            iterations_used,
            |candidate| {
                correlation_score(reference, moving, width, height, candidate, center, stride)
            },
        ) else {
            break;
        };
        candidate = next;
        final_score = next_score;
        steps = steps.map(|step| step * 0.25);
    }
    (candidate, final_score)
}

/// Similarity estimate and diagnostics for mapping a reference output into a moving source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarityTransform {
    /// Output-to-input map suitable for the existing `AffineWarp` graph operation.
    pub reference_to_moving: AffineWarp,
    /// Normalized luminance correlation confidence in `[0, 1]`.
    pub confidence: f32,
    /// Fraction of reference pixels whose mapped coordinate lies inside the moving image.
    pub overlap_ratio: f32,
    /// Number of refinement rounds performed, bounded by the configured maximum.
    pub iterations_used: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Candidate {
    angle: f32,
    scale: f32,
    shift_x: f32,
    shift_y: f32,
}

impl Candidate {
    fn parameter_bits(self) -> [u32; 4] {
        [self.angle, self.scale, self.shift_x, self.shift_y].map(f32::to_bits)
    }

    fn sampling_warp(self, center: [f32; 2]) -> AffineWarp {
        let (sine, cosine) = self.angle.sin_cos();
        let a = self.scale * cosine;
        let b = self.scale * sine;
        AffineWarp::new(
            [
                a,
                -b,
                center[0] - a * center[0] + b * center[1] + self.shift_x,
            ],
            [
                b,
                a,
                center[1] - b * center[0] - a * center[1] + self.shift_y,
            ],
        )
    }
}

/// Errors returned by bounded similarity registration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SimilarityRegistrationError {
    /// Search bounds are non-finite, unordered, or outside their supported ranges.
    InvalidConfig,
    /// Image extent is too small for a stable registration search.
    InvalidExtent {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
    },
    /// Image byte count overflowed addressable memory.
    ImageTooLarge,
    /// An input does not contain exactly four bytes per declared pixel.
    InputLength {
        /// Required input length in bytes.
        expected: usize,
        /// Actual input length in bytes.
        actual: usize,
    },
    /// One or both images lack enough luminance variation for a stable estimate.
    InsufficientTexture,
    /// The selected transform leaves too little of the reference image inside the moving image.
    InsufficientOverlap {
        /// Fraction of the reference image covered by the selected transform.
        actual: f32,
        /// Minimum required overlap fraction.
        minimum: f32,
    },
    /// The best normalized correlation was too weak to support a transform.
    NoReliableMatch {
        /// Best normalized correlation score observed.
        score: f32,
    },
    /// Another transform produced nearly the same correlation as the selected transform.
    AmbiguousMatch {
        /// Correlation of the selected transform.
        best_score: f32,
        /// Correlation of the best meaningfully different transform.
        runner_up_score: f32,
    },
}

impl std::fmt::Display for SimilarityRegistrationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig => formatter.write_str("invalid similarity-registration bounds"),
            Self::InvalidExtent { width, height } => {
                write!(
                    formatter,
                    "registration extent {width}x{height} is too small"
                )
            }
            Self::ImageTooLarge => formatter.write_str("registration image is too large"),
            Self::InputLength { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} image bytes, received {actual}"
                )
            }
            Self::InsufficientTexture => {
                formatter.write_str("similarity registration requires textured inputs")
            }
            Self::InsufficientOverlap { actual, minimum } => write!(
                formatter,
                "registration overlap {actual:.3} is below required {minimum:.3}"
            ),
            Self::NoReliableMatch { score } => {
                write!(
                    formatter,
                    "no reliable similarity match (correlation {score:.3})"
                )
            }
            Self::AmbiguousMatch {
                best_score,
                runner_up_score,
            } => write!(
                formatter,
                "similarity match is ambiguous (best {best_score:.3}, runner-up {runner_up_score:.3})"
            ),
        }
    }
}

impl std::error::Error for SimilarityRegistrationError {}

fn luminance(pixels: &[u8]) -> Vec<f32> {
    pixels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| {
            0.299 * f32::from(pixel[0]) + 0.587 * f32::from(pixel[1]) + 0.114 * f32::from(pixel[2])
        })
        .collect()
}

fn registration_luminance(
    pixels: &[u8],
    width: u32,
    height: u32,
    proxy_scale: u32,
) -> (Vec<f32>, Vec<f32>) {
    let full_resolution = luminance(pixels);
    let proxy = downsample_luminance(&full_resolution, width, height, proxy_scale);
    (full_resolution, proxy)
}

fn greatest_common_divisor(mut left: u32, mut right: u32) -> u32 {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left.max(1)
}

fn downsample_luminance(input: &[f32], width: u32, height: u32, factor: u32) -> Vec<f32> {
    let output_width = width.div_ceil(factor);
    let output_height = height.div_ceil(factor);
    let mut output = vec![0.0; (output_width * output_height) as usize];
    for output_y in 0..output_height {
        for output_x in 0..output_width {
            let x_start = output_x * factor;
            let y_start = output_y * factor;
            let x_end = (x_start + factor).min(width);
            let y_end = (y_start + factor).min(height);
            let mut sum = 0.0;
            let mut count = 0_u32;
            for y in y_start..y_end {
                for x in x_start..x_end {
                    sum += input[(y * width + x) as usize];
                    count += 1;
                }
            }
            output[(output_y * output_width + output_x) as usize] = sum / count as f32;
        }
    }
    output
}

fn variance(values: &[f32]) -> f32 {
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f32>()
        / values.len() as f32
}

fn correlation_score(
    reference: &[f32],
    moving: &[f32],
    width: u32,
    height: u32,
    candidate: Candidate,
    center: [f32; 2],
    stride: u32,
) -> f32 {
    #[cfg(test)]
    SCALAR_CORRELATION_CALLS.with(|count| count.set(count.get() + 1));
    let warp = candidate.sampling_warp(center);
    let mut count = 0.0_f64;
    let mut reference_sum = 0.0_f64;
    let mut moving_sum = 0.0_f64;
    let mut reference_square_sum = 0.0_f64;
    let mut moving_square_sum = 0.0_f64;
    let mut product_sum = 0.0_f64;
    for y in (0..height).step_by(stride as usize) {
        for x in (0..width).step_by(stride as usize) {
            let source_x = warp.x[0] * x as f32 + warp.x[1] * y as f32 + warp.x[2];
            let source_y = warp.y[0] * x as f32 + warp.y[1] * y as f32 + warp.y[2];
            if source_x < 1.0
                || source_y < 1.0
                || source_x >= width as f32 - 2.0
                || source_y >= height as f32 - 2.0
            {
                continue;
            }
            let reference_value = reference[(y * width + x) as usize];
            let moving_value = sample_bilinear(moving, width, source_x, source_y);
            let reference_value = f64::from(reference_value);
            let moving_value = f64::from(moving_value);
            count += 1.0;
            reference_sum += reference_value;
            moving_sum += moving_value;
            reference_square_sum += reference_value * reference_value;
            moving_square_sum += moving_value * moving_value;
            product_sum += reference_value * moving_value;
        }
    }
    if count < 16.0 {
        return f32::NEG_INFINITY;
    }
    let covariance = product_sum - reference_sum * moving_sum / count;
    let reference_variance = reference_square_sum - reference_sum * reference_sum / count;
    let moving_variance = moving_square_sum - moving_sum * moving_sum / count;
    let denominator = (reference_variance.max(0.0) * moving_variance.max(0.0)).sqrt();
    if denominator <= f64::EPSILON {
        f32::NEG_INFINITY
    } else {
        (covariance / denominator) as f32
    }
}

fn sample_bilinear(image: &[f32], width: u32, x: f32, y: f32) -> f32 {
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = x0 + 1;
    let y1 = y0 + 1;
    let weight_x = x - x0 as f32;
    let weight_y = y - y0 as f32;
    bilinear_from_taps(
        image[(y0 * width + x0) as usize],
        image[(y0 * width + x1) as usize],
        image[(y1 * width + x0) as usize],
        image[(y1 * width + x1) as usize],
        weight_x,
        weight_y,
    )
}

#[inline]
fn bilinear_from_taps(
    top_left: f32,
    top_right: f32,
    bottom_left: f32,
    bottom_right: f32,
    weight_x: f32,
    weight_y: f32,
) -> f32 {
    let top = top_left * (1.0 - weight_x) + top_right * weight_x;
    let bottom = bottom_left * (1.0 - weight_x) + bottom_right * weight_x;
    top * (1.0 - weight_y) + bottom * weight_y
}

fn overlap_ratio(width: u32, height: u32, candidate: Candidate, center: [f32; 2]) -> f32 {
    let warp = candidate.sampling_warp(center);
    let mut valid = 0_u64;
    for y in 0..height {
        for x in 0..width {
            let source_x = warp.x[0] * x as f32 + warp.x[1] * y as f32 + warp.x[2];
            let source_y = warp.y[0] * x as f32 + warp.y[1] * y as f32 + warp.y[2];
            if (0.0..(width - 1) as f32).contains(&source_x)
                && (0.0..(height - 1) as f32).contains(&source_y)
            {
                valid += 1;
            }
        }
    }
    valid as f32 / (width * height) as f32
}

fn mapped_point_rms(
    left: Candidate,
    right: Candidate,
    center: [f32; 2],
    width: u32,
    height: u32,
) -> f32 {
    let left_warp = left.sampling_warp(center);
    let right_warp = right.sampling_warp(center);
    let points = [
        [0.0, 0.0],
        [width.saturating_sub(1) as f32, 0.0],
        [0.0, height.saturating_sub(1) as f32],
        [
            width.saturating_sub(1) as f32,
            height.saturating_sub(1) as f32,
        ],
        [center[0], center[1]],
    ];
    let squared_distance = points.iter().map(|point| {
        let left_x = left_warp.x[0] * point[0] + left_warp.x[1] * point[1] + left_warp.x[2];
        let left_y = left_warp.y[0] * point[0] + left_warp.y[1] * point[1] + left_warp.y[2];
        let right_x = right_warp.x[0] * point[0] + right_warp.x[1] * point[1] + right_warp.x[2];
        let right_y = right_warp.y[0] * point[0] + right_warp.y[1] * point[1] + right_warp.y[2];
        (left_x - right_x).powi(2) + (left_y - right_y).powi(2)
    });
    (squared_distance.sum::<f32>() / points.len() as f32).sqrt()
}

fn is_coarse_local_peak(
    candidate: Candidate,
    reference: &[f32],
    moving: &[f32],
    width: u32,
    height: u32,
    center: [f32; 2],
    config: SimilarityRegistrationConfig,
) -> bool {
    let angle_step = config.maximum_rotation_radians / 4.0;
    let scale_step = (config.maximum_scale - config.minimum_scale) / 8.0;
    let maximum_shift = width.min(height) as f32 * 0.25;
    let current_score = correlation_score(reference, moving, width, height, candidate, center, 4);
    for (angle_offset, scale_offset, shift_x_offset, shift_y_offset) in [
        (-1.0, 0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0),
        (0.0, -1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, -1.0),
        (0.0, 0.0, 0.0, 1.0),
    ] {
        let neighbor = Candidate {
            angle: (candidate.angle + angle_offset * angle_step).clamp(
                -config.maximum_rotation_radians,
                config.maximum_rotation_radians,
            ),
            scale: (candidate.scale + scale_offset * scale_step)
                .clamp(config.minimum_scale, config.maximum_scale),
            shift_x: (candidate.shift_x + shift_x_offset).clamp(-maximum_shift, maximum_shift),
            shift_y: (candidate.shift_y + shift_y_offset).clamp(-maximum_shift, maximum_shift),
        };
        if neighbor == candidate {
            continue;
        }
        let neighbor_score =
            correlation_score(reference, moving, width, height, neighbor, center, 4);
        if neighbor_score > current_score + 1e-6
            || ((neighbor_score - current_score).abs() <= 1e-6
                && candidate_precedes(neighbor, candidate))
        {
            return false;
        }
    }
    true
}

fn candidate_precedes(left: Candidate, right: Candidate) -> bool {
    left.angle
        .total_cmp(&right.angle)
        .then_with(|| left.scale.total_cmp(&right.scale))
        .then_with(|| left.shift_y.total_cmp(&right.shift_y))
        .then_with(|| left.shift_x.total_cmp(&right.shift_x))
        .is_lt()
}

#[cfg(test)]
mod tests {
    use super::{
        COARSE_AXIS_DECOMPOSITIONS, COARSE_CACHED_SAMPLE_VISITS, COARSE_SCORE_STRIDE, Candidate,
        SCALAR_CORRELATION_CALLS, SimilarityRegistrationConfig, SimilaritySearch,
        coarse_affine_sample_bases, correlation_score, correlation_score_with_basis,
        refine_at_scale, refine_full_candidate, refine_proxy_candidate, registration_luminance,
        score_coarse_candidate_range, score_coarse_candidates,
    };

    #[test]
    fn registration_luminance_reuses_exact_full_resolution_values_for_proxy() {
        let pixels = (0..7 * 5)
            .flat_map(|index| {
                let value = (index * 37 % 251) as u8;
                [value, value.wrapping_add(13), value.wrapping_add(29), 255]
            })
            .collect::<Vec<_>>();
        let expected_full = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| {
                0.299 * f32::from(pixel[0])
                    + 0.587 * f32::from(pixel[1])
                    + 0.114 * f32::from(pixel[2])
            })
            .collect::<Vec<_>>();
        let mut expected_proxy = Vec::new();
        for output_y in 0..3 {
            for output_x in 0..4 {
                let mut sum = 0.0;
                let mut count = 0;
                for y in output_y * 2..((output_y + 1) * 2).min(5) {
                    for x in output_x * 2..((output_x + 1) * 2).min(7) {
                        sum += expected_full[(y * 7 + x) as usize];
                        count += 1;
                    }
                }
                expected_proxy.push(sum / count as f32);
            }
        }

        let (full, proxy) = registration_luminance(&pixels, 7, 5, 2);

        assert_eq!(full, expected_full);
        assert_eq!(proxy, expected_proxy);
    }

    #[test]
    fn coarse_candidate_parallel_scoring_matches_serial_order_and_bits() {
        let (width, height) = (40_u32, 32_u32);
        let reference = (0..width * height)
            .map(|index| ((index * 73 + index / width * 19 + index % width * 31) % 251) as f32)
            .collect::<Vec<_>>();
        let moving = (0..width * height)
            .map(|index| ((index * 37 + index / width * 29 + index % width * 13) % 239) as f32)
            .collect::<Vec<_>>();
        let center = [(width as f32 - 1.0) * 0.5, (height as f32 - 1.0) * 0.5];
        let maximum_shift = 6.0_f32;
        let config = SimilarityRegistrationConfig::new(0.08, 0.94, 1.08, 0.65)
            .expect("test search bounds should be valid");
        let steps = maximum_shift.ceil() as i32;
        let mut expected = Vec::with_capacity(9 * 9 * (steps * 2 + 1).pow(2) as usize);
        for rotation_index in 0..=8 {
            let angle = -config.maximum_rotation_radians
                + 2.0 * config.maximum_rotation_radians * rotation_index as f32 / 8.0;
            for scale_index in 0..=8 {
                let scale = config.minimum_scale
                    + (config.maximum_scale - config.minimum_scale) * scale_index as f32 / 8.0;
                for shift_y in -steps..=steps {
                    for shift_x in -steps..=steps {
                        let candidate = Candidate {
                            angle,
                            scale,
                            shift_x: shift_x as f32,
                            shift_y: shift_y as f32,
                        };
                        let score = correlation_score(
                            &reference, &moving, width, height, candidate, center, 4,
                        );
                        expected.push((candidate, score));
                    }
                }
            }
        }

        let affine_bases = coarse_affine_sample_bases(&reference, width, height, center, config);
        for (candidate, expected_score) in &expected {
            let rotation_index = ((candidate.angle + config.maximum_rotation_radians)
                / (2.0 * config.maximum_rotation_radians)
                * 8.0)
                .round() as usize;
            let scale_index = ((candidate.scale - config.minimum_scale)
                / (config.maximum_scale - config.minimum_scale)
                * 8.0)
                .round() as usize;
            let actual_score = correlation_score_with_basis(
                &moving,
                width,
                height,
                *candidate,
                &affine_bases[rotation_index * 9 + scale_index],
            );
            assert_eq!(
                actual_score.to_bits(),
                expected_score.to_bits(),
                "affine sample basis changed score bits for {candidate:?}"
            );
        }

        let actual = score_coarse_candidates(
            &reference,
            &moving,
            width,
            height,
            center,
            maximum_shift,
            config,
        );

        assert_eq!(actual.len(), expected.len());
        for (index, ((actual_candidate, actual_score), (expected_candidate, expected_score))) in
            actual.iter().zip(&expected).enumerate()
        {
            assert_eq!(
                actual_candidate, expected_candidate,
                "candidate ordering differs at index {index}"
            );
            assert_eq!(
                actual_score.to_bits(),
                expected_score.to_bits(),
                "candidate score bits differ at index {index}"
            );
        }
    }

    struct CoarseLeafEvidence {
        decompositions: usize,
        scalar_decompositions: usize,
        cached_visits: usize,
        invalid: usize,
    }

    fn coarse_leaf_matches_scalar(
        width: u32,
        height: u32,
        translation_steps: i32,
        start_index: usize,
        count: usize,
        maximum_rotation: f32,
    ) -> CoarseLeafEvidence {
        let reference = (0..width * height)
            .map(|index| ((index * 83 + index / width * 31 + index % width * 19) % 251) as f32)
            .collect::<Vec<_>>();
        let moving = (0..width * height)
            .map(|index| ((index * 41 + index / width * 17 + index % width * 11) % 239) as f32)
            .collect::<Vec<_>>();
        let config = SimilarityRegistrationConfig::new(maximum_rotation, 0.86, 1.17, 0.50)
            .expect("test search bounds should be valid");
        let center = [(width as f32 - 1.0) * 0.5, (height as f32 - 1.0) * 0.5];
        let bases = coarse_affine_sample_bases(&reference, width, height, center, config);
        let side = (2 * translation_steps + 1) as usize;
        let translations = side * side;
        let mut actual = vec![(Candidate::default(), f32::NAN); count];
        COARSE_AXIS_DECOMPOSITIONS.with(|counter| counter.set(0));
        COARSE_CACHED_SAMPLE_VISITS.with(|counter| counter.set(0));
        score_coarse_candidate_range(
            &moving,
            width,
            height,
            config,
            translation_steps,
            side,
            translations,
            &bases,
            start_index,
            &mut actual,
        );
        let actual_decompositions = COARSE_AXIS_DECOMPOSITIONS.with(|counter| counter.replace(0));
        let cached_visits = COARSE_CACHED_SAMPLE_VISITS.with(|counter| counter.replace(0));

        let mut invalid = 0;
        for (offset, (candidate, score)) in actual.into_iter().enumerate() {
            let ordinal = start_index + offset;
            let basis_index = ordinal / translations;
            let shift = ordinal % translations;
            let expected_candidate = Candidate {
                angle: -config.maximum_rotation_radians
                    + 2.0 * config.maximum_rotation_radians * (basis_index / 9) as f32 / 8.0,
                scale: config.minimum_scale
                    + (config.maximum_scale - config.minimum_scale) * (basis_index % 9) as f32
                        / 8.0,
                shift_x: ((shift % side) as i32 - translation_steps) as f32,
                shift_y: ((shift / side) as i32 - translation_steps) as f32,
            };
            assert_eq!(candidate, expected_candidate, "coarse candidate {ordinal}");
            let scalar = correlation_score_with_basis(
                &moving,
                width,
                height,
                candidate,
                &bases[basis_index],
            );
            assert_eq!(
                score.to_bits(),
                scalar.to_bits(),
                "coarse score bits at candidate {ordinal}, {candidate:?}"
            );
            invalid += usize::from(scalar == f32::NEG_INFINITY);
        }
        let scalar_decompositions = COARSE_AXIS_DECOMPOSITIONS.with(|counter| counter.replace(0));
        CoarseLeafEvidence {
            decompositions: actual_decompositions,
            scalar_decompositions,
            cached_visits,
            invalid,
        }
    }

    #[test]
    fn coarse_leaf_reuses_axis_decompositions_and_preserves_scalar_scores() {
        let (width, height) = (41_u32, 37_u32);
        let steps = 37_i32;
        let translation_side = (2 * steps + 1) as usize;
        let translations = translation_side * translation_side;
        let CoarseLeafEvidence {
            decompositions,
            scalar_decompositions,
            invalid,
            ..
        } = coarse_leaf_matches_scalar(
            width,
            height,
            steps,
            translations - 19,
            translations + 38,
            0.13,
        );
        assert!(
            invalid > 0,
            "fixture must exercise invalid candidate overlap"
        );
        let samples = width.div_ceil(COARSE_SCORE_STRIDE) * height.div_ceil(COARSE_SCORE_STRIDE);
        let one_table_per_basis = 3 * 2 * translation_side * samples as usize;
        assert!(decompositions > 0 && decompositions < scalar_decompositions);
        eprintln!(
            "coarse axis decompositions: scalar {scalar_decompositions}, cached {decompositions}"
        );
        assert!(
            decompositions <= one_table_per_basis,
            "each active affine basis should decompose each axis and shift only once: \
             observed {decompositions}, maximum {one_table_per_basis}"
        );
    }

    #[test]
    fn coarse_leaf_visits_only_supported_row_span_samples() {
        let (width, height) = (41_u32, 37_u32);
        let steps = 37_i32;
        let translations = (2 * steps + 1).pow(2) as usize;
        for affine_basis in [1, 40, 73] {
            let evidence = coarse_leaf_matches_scalar(
                width,
                height,
                steps,
                affine_basis * translations - 19,
                translations + 38,
                2.4,
            );
            assert!(evidence.invalid > 0 && evidence.scalar_decompositions > 0);
            let supported = evidence.scalar_decompositions / 2;
            eprintln!(
                "coarse visits in basis {affine_basis}: supported {supported}, visited {}",
                evidence.cached_visits
            );
            assert_eq!(
                evidence.cached_visits, supported,
                "cached scorer should visit only the supported samples in each basis and shift"
            );
        }
    }

    #[test]
    fn coarse_leaf_exceeding_axis_scratch_budget_preserves_scalar_scores() {
        let (width, height) = (257_u32, 255_u32);
        let steps = 64_i32;
        let side = (2 * steps + 1) as usize;
        let CoarseLeafEvidence {
            decompositions,
            scalar_decompositions,
            cached_visits,
            invalid,
        } = coarse_leaf_matches_scalar(width, height, steps, steps as usize * side + 60, 13, 0.13);
        assert_eq!(invalid, 0);
        assert!(
            decompositions > 0,
            "large fixture should score supported samples through the scalar fallback"
        );
        assert_eq!(
            decompositions, scalar_decompositions,
            "oversized sampling must retain the scalar decomposition count"
        );
        assert_eq!(cached_visits, 0, "oversized sampling uses the scalar path");
    }

    #[test]
    fn coarse_leaf_keeps_axis_cache_when_row_spans_exceed_scratch_budget() {
        let (width, height) = (61_u32, 41_u32);
        let steps = 45_i32;
        let side = (2 * steps + 1) as usize;
        let candidates = 13;
        let evidence = coarse_leaf_matches_scalar(
            width,
            height,
            steps,
            steps as usize * side + 40,
            candidates,
            0.13,
        );
        let samples = width.div_ceil(COARSE_SCORE_STRIDE) * height.div_ceil(COARSE_SCORE_STRIDE);
        assert_eq!(evidence.invalid, 0);
        assert_eq!(
            evidence.cached_visits,
            candidates * samples as usize,
            "the axis-only cache still fits while the combined tables do not"
        );
    }

    fn refinement_luma(width: usize, height: usize, shift_x: usize) -> (Vec<f32>, Vec<f32>) {
        let reference = (0..width * height)
            .map(|index| {
                let x = index % width;
                let y = index / width;
                ((x * 73 + y * 31 + x * y * 17 + x * x * 3) % 251) as f32
            })
            .collect::<Vec<_>>();
        let mut moving = vec![0.0; width * height];
        for (source, destination) in reference
            .chunks_exact(width)
            .zip(moving.chunks_exact_mut(width))
        {
            destination[shift_x..].copy_from_slice(&source[..width - shift_x]);
        }
        (reference, moving)
    }

    fn refinement_call_counts<T>(refine: impl FnOnce() -> T) -> (T, usize) {
        SCALAR_CORRELATION_CALLS.with(|count| count.set(0));
        let result = refine();
        let calls = SCALAR_CORRELATION_CALLS.with(|count| count.replace(0));
        (result, calls)
    }

    fn refinement_candidate_bits(candidate: Candidate) -> [u32; 4] {
        [
            candidate.angle,
            candidate.scale,
            candidate.shift_x,
            candidate.shift_y,
        ]
        .map(f32::to_bits)
    }

    #[test]
    fn stationary_refinement_avoids_duplicate_proxy_and_full_scores() {
        let (reference, moving) = refinement_luma(24, 20, 0);
        let (full_reference, full_moving) = refinement_luma(48, 40, 0);
        let mut search = SimilaritySearch {
            reference: &reference,
            moving: &moving,
            full_reference: &full_reference,
            full_moving: &full_moving,
            proxy_width: 24,
            proxy_height: 20,
            width: 48,
            height: 40,
            proxy_scale: 2,
            proxy_center: [11.5, 9.5],
            center: [23.5, 19.5],
            maximum_shift: 5.0,
            config: SimilarityRegistrationConfig::new(0.15, 0.75, 1.25, 0.50)
                .unwrap()
                .with_maximum_iterations(2)
                .unwrap(),
        };
        let seed = Candidate {
            angle: 0.0,
            scale: 1.0,
            shift_x: 0.0,
            shift_y: 0.0,
        };
        let mut rounds = 0;
        let (proxy, proxy_calls) =
            refinement_call_counts(|| refine_proxy_candidate(&search, seed, &mut rounds));
        assert_eq!(
            refinement_candidate_bits(proxy),
            refinement_candidate_bits(seed)
        );
        assert_eq!(
            rounds, 2,
            "redundant proxy rounds count against the same budget"
        );
        search.config = search.config.with_maximum_iterations(4).unwrap();
        let ((candidate, score), full_calls) =
            refinement_call_counts(|| refine_full_candidate(&search, proxy, &mut rounds));
        assert_eq!(
            refinement_candidate_bits(candidate),
            refinement_candidate_bits(seed)
        );
        assert_eq!(score.to_bits(), 1.0_f32.to_bits());
        assert_eq!(
            rounds, 4,
            "redundant full rounds keep the same logical budget"
        );
        eprintln!("stationary scalar scores: proxy {proxy_calls}, full {full_calls}");
        assert_eq!(proxy_calls, 81);
        assert_eq!(full_calls, 1 + 81);
    }

    #[test]
    fn neighbor_refinement_reuses_only_exact_overlap_after_the_anchor_moves() {
        let (reference, moving) = refinement_luma(24, 20, 3);
        let (full_reference, full_moving) = refinement_luma(48, 40, 6);
        let mut search = SimilaritySearch {
            reference: &reference,
            moving: &moving,
            full_reference: &full_reference,
            full_moving: &full_moving,
            proxy_width: 24,
            proxy_height: 20,
            width: 48,
            height: 40,
            proxy_scale: 2,
            proxy_center: [11.5, 9.5],
            center: [23.5, 19.5],
            maximum_shift: 5.0,
            config: SimilarityRegistrationConfig::new(0.15, 0.75, 1.25, 0.50)
                .unwrap()
                .with_maximum_iterations(2)
                .unwrap(),
        };
        let proxy_expected = Candidate {
            angle: 0.0,
            scale: 1.0,
            shift_x: 3.0,
            shift_y: 0.0,
        };
        let mut rounds = 0;
        let (proxy, proxy_calls) = refinement_call_counts(|| {
            refine_proxy_candidate(
                &search,
                Candidate {
                    shift_x: 2.0,
                    ..proxy_expected
                },
                &mut rounds,
            )
        });
        assert_eq!(
            refinement_candidate_bits(proxy),
            refinement_candidate_bits(proxy_expected)
        );
        assert_eq!(rounds, 2);

        search.config = search.config.with_maximum_iterations(4).unwrap();
        let ((full, score), full_calls) = refinement_call_counts(|| {
            refine_full_candidate(
                &search,
                Candidate {
                    shift_x: 2.5,
                    ..proxy_expected
                },
                &mut rounds,
            )
        });
        assert_eq!(
            refinement_candidate_bits(full),
            refinement_candidate_bits(Candidate {
                shift_x: 6.0,
                ..proxy_expected
            })
        );
        assert_eq!(score.to_bits(), 1.0_f32.to_bits());
        assert_eq!(rounds, 4);
        eprintln!("moving refinement score calls: proxy {proxy_calls}, full {full_calls}");
        assert_eq!(proxy_calls, 81 + 27, "only one new x plane needs scoring");
        assert_eq!(full_calls, 1 + 81 + 27, "full path also scores the seed");
    }

    #[test]
    fn stationary_refinement_preserves_budget_and_keeps_moving_rounds() {
        let (reference, moving) = refinement_luma(24, 20, 5);
        let (full_reference, full_moving) = refinement_luma(48, 40, 10);
        let mut search = SimilaritySearch {
            reference: &reference,
            moving: &moving,
            full_reference: &full_reference,
            full_moving: &full_moving,
            proxy_width: 24,
            proxy_height: 20,
            width: 48,
            height: 40,
            proxy_scale: 2,
            proxy_center: [11.5, 9.5],
            center: [23.5, 19.5],
            maximum_shift: 5.0,
            config: SimilarityRegistrationConfig::new(0.15, 0.75, 1.25, 0.50)
                .unwrap()
                .with_maximum_iterations(2)
                .unwrap(),
        };
        let edge = Candidate {
            angle: 0.0,
            scale: 1.0,
            shift_x: 5.0,
            shift_y: 0.0,
        };
        let interior = Candidate {
            shift_x: 4.0,
            ..edge
        };
        let mut rounds = 0;
        let (proxy, calls) =
            refinement_call_counts(|| refine_proxy_candidate(&search, interior, &mut rounds));
        assert_eq!(
            refinement_candidate_bits(proxy),
            refinement_candidate_bits(edge)
        );
        assert_eq!(rounds, 2);
        assert_eq!(
            calls, 81,
            "clamped edge choices all have exact prior scores"
        );

        search.config = search.config.with_maximum_iterations(3).unwrap();
        let ((full, score), calls) =
            refinement_call_counts(|| refine_full_candidate(&search, proxy, &mut rounds));
        let full_edge = Candidate {
            shift_x: 10.0,
            ..edge
        };
        assert_eq!(
            refinement_candidate_bits(full),
            refinement_candidate_bits(full_edge)
        );
        assert_eq!(score.to_bits(), 1.0_f32.to_bits());
        assert_eq!(
            rounds, 3,
            "a single remaining round cannot consume two slots"
        );
        assert_eq!(calls, 1 + 81);

        let ((full, score), calls) =
            refinement_call_counts(|| refine_full_candidate(&search, proxy, &mut rounds));
        assert_eq!(
            refinement_candidate_bits(full),
            refinement_candidate_bits(full_edge)
        );
        assert_eq!(score.to_bits(), 1.0_f32.to_bits());
        assert_eq!(rounds, 3);
        assert_eq!(
            calls, 1,
            "a fully consumed budget only scores the initial full candidate"
        );

        search.config = search.config.with_maximum_iterations(2).unwrap();
        let signed_zero = Candidate {
            angle: -0.0,
            shift_y: -0.0,
            ..edge
        };
        let mut rounds = 0;
        let (proxy, calls) =
            refinement_call_counts(|| refine_proxy_candidate(&search, signed_zero, &mut rounds));
        assert_eq!(
            refinement_candidate_bits(proxy),
            refinement_candidate_bits(edge),
            "the selected center uses the positive zero candidate bits"
        );
        assert_eq!(rounds, 2);
        assert_eq!(calls, 81, "computed stencil values can still match bitwise");
    }

    #[test]
    fn neighbor_refinement_keeps_first_candidate_with_equal_scores() {
        let config = SimilarityRegistrationConfig::new(0.5, 0.5, 1.5, 0.5).unwrap();
        let anchor = Candidate {
            angle: 0.0,
            scale: 1.0,
            shift_x: 0.0,
            shift_y: 0.0,
        };
        let mut rounds = 0;
        let mut scores = 0;
        let (candidate, score) = refine_at_scale(
            anchor,
            config,
            5.0,
            [0.125, 0.125, 1.0],
            &mut rounds,
            |_| {
                scores += 1;
                0.75
            },
        )
        .expect("both rounds have budget");
        assert_eq!(
            refinement_candidate_bits(candidate),
            refinement_candidate_bits(Candidate {
                angle: -0.25,
                scale: 0.75,
                shift_x: -2.0,
                shift_y: -2.0,
            })
        );
        assert_eq!(score.to_bits(), 0.75_f32.to_bits());
        assert_eq!(rounds, 2);
        assert_eq!(scores, 2 * 81 - 2_usize.pow(4));
    }
}
