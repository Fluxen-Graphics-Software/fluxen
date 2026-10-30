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

        let coarse_step = 1.0_f32;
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
        let refine_proxy_candidate = |seed: Candidate, iterations_used: &mut usize| {
            let mut candidate = seed;
            let mut angle_step = self.config.maximum_rotation_radians / 8.0;
            let mut scale_step = (self.config.maximum_scale - self.config.minimum_scale) / 8.0;
            let mut shift_step = coarse_step;
            for stride in [1, 1, 1, 1, 1, 1] {
                for _ in 0..2 {
                    if *iterations_used >= self.config.maximum_iterations {
                        break;
                    }
                    let anchor = candidate;
                    let mut next = anchor;
                    let mut next_score = f32::NEG_INFINITY;
                    for angle_offset in [-1.0_f32, 0.0, 1.0] {
                        for scale_offset in [-1.0_f32, 0.0, 1.0] {
                            for y_offset in [-1.0_f32, 0.0, 1.0] {
                                for x_offset in [-1.0_f32, 0.0, 1.0] {
                                    let candidate = Candidate {
                                        angle: (anchor.angle + angle_offset * angle_step).clamp(
                                            -self.config.maximum_rotation_radians,
                                            self.config.maximum_rotation_radians,
                                        ),
                                        scale: (anchor.scale + scale_offset * scale_step).clamp(
                                            self.config.minimum_scale,
                                            self.config.maximum_scale,
                                        ),
                                        shift_x: (anchor.shift_x + x_offset * shift_step)
                                            .clamp(-maximum_shift, maximum_shift),
                                        shift_y: (anchor.shift_y + y_offset * shift_step)
                                            .clamp(-maximum_shift, maximum_shift),
                                    };
                                    let score = correlation_score(
                                        &reference_luma,
                                        &moving_luma,
                                        proxy_width,
                                        proxy_height,
                                        candidate,
                                        proxy_center,
                                        stride,
                                    );
                                    if score > next_score {
                                        next = candidate;
                                        next_score = score;
                                    }
                                }
                            }
                        }
                    }
                    candidate = next;
                    *iterations_used += 1;
                }
                angle_step *= 0.25;
                scale_step *= 0.25;
                shift_step *= 0.25;
            }

            candidate
        };
        let refine_full_candidate = |candidate: Candidate, iterations_used: &mut usize| {
            let mut candidate = Candidate {
                shift_x: candidate.shift_x * proxy_scale as f32,
                shift_y: candidate.shift_y * proxy_scale as f32,
                ..candidate
            };
            let maximum_full_shift = width.min(height) as f32 * 0.25;
            let mut angle_step = self.config.maximum_rotation_radians / 16.0;
            let mut scale_step = (self.config.maximum_scale - self.config.minimum_scale) / 16.0;
            let mut shift_step = 1.0;
            let mut final_score = correlation_score(
                &full_reference_luma,
                &full_moving_luma,
                width,
                height,
                candidate,
                center,
                1,
            );
            for stride in [8, 4, 2, 1, 1] {
                for _ in 0..2 {
                    if *iterations_used >= self.config.maximum_iterations {
                        break;
                    }
                    let anchor = candidate;
                    let mut next = anchor;
                    let mut next_score = f32::NEG_INFINITY;
                    for angle_offset in [-1.0_f32, 0.0, 1.0] {
                        for scale_offset in [-1.0_f32, 0.0, 1.0] {
                            for y_offset in [-1.0_f32, 0.0, 1.0] {
                                for x_offset in [-1.0_f32, 0.0, 1.0] {
                                    let candidate = Candidate {
                                        angle: (anchor.angle + angle_offset * angle_step).clamp(
                                            -self.config.maximum_rotation_radians,
                                            self.config.maximum_rotation_radians,
                                        ),
                                        scale: (anchor.scale + scale_offset * scale_step).clamp(
                                            self.config.minimum_scale,
                                            self.config.maximum_scale,
                                        ),
                                        shift_x: (anchor.shift_x + x_offset * shift_step)
                                            .clamp(-maximum_full_shift, maximum_full_shift),
                                        shift_y: (anchor.shift_y + y_offset * shift_step)
                                            .clamp(-maximum_full_shift, maximum_full_shift),
                                    };
                                    let score = correlation_score(
                                        &full_reference_luma,
                                        &full_moving_luma,
                                        width,
                                        height,
                                        candidate,
                                        center,
                                        stride,
                                    );
                                    if score > next_score {
                                        next = candidate;
                                        next_score = score;
                                    }
                                }
                            }
                        }
                    }
                    candidate = next;
                    final_score = next_score;
                    *iterations_used += 1;
                }
                angle_step *= 0.25;
                scale_step *= 0.25;
                shift_step *= 0.25;
            }
            (candidate, final_score)
        };
        let refine_candidate = |seed: Candidate, iterations_used: &mut usize| {
            let proxy_refined = refine_proxy_candidate(seed, iterations_used);
            refine_full_candidate(proxy_refined, iterations_used)
        };

        let (mut best, mut best_score) = refine_candidate(coarse_best, &mut iterations_used);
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

            let (refined, refined_score) = refine_candidate(*seed, &mut iterations_used);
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
    let mut count = 0.0_f64;
    let mut reference_sum = 0.0_f64;
    let mut moving_sum = 0.0_f64;
    let mut reference_square_sum = 0.0_f64;
    let mut moving_square_sum = 0.0_f64;
    let mut product_sum = 0.0_f64;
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
        let moving_value = sample_bilinear(moving, width, source_x, source_y);
        let reference_value = f64::from(sample.value);
        let moving_value = f64::from(moving_value);
        count += 1.0;
        reference_sum += reference_value;
        moving_sum += moving_value;
        reference_square_sum += reference_value * reference_value;
        moving_square_sum += moving_value * moving_value;
        product_sum += reference_value * moving_value;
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
        let basis = &sample_bases[rotation_index * 9 + scale_index];
        *slot = (
            candidate,
            correlation_score_with_basis(moving, width, height, candidate, basis),
        );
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
        refine_seeded_candidate(search, coarse_best, &mut iterations_used);
    if let Some((runner_candidate, runner_score)) = local_runner_up
        .copied()
        .filter(|(_, score)| coarse_score - score < SEEDED_TRANSLATION_MARGIN)
    {
        if runner_score < SEEDED_MINIMUM_SCORE {
            return None;
        }
        let (runner, refined_runner_score) =
            refine_seeded_candidate(search, runner_candidate, &mut iterations_used);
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

fn refine_seeded_candidate(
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
    let mut angle_step = config.maximum_rotation_radians / 8.0;
    let mut scale_step = (config.maximum_scale - config.minimum_scale) / 8.0;
    let mut shift_step = 1.0;
    for stride in [1, 1, 1, 1, 1, 1] {
        for _ in 0..2 {
            if *iterations_used >= config.maximum_iterations {
                break;
            }
            let anchor = candidate;
            let mut next = anchor;
            let mut next_score = f32::NEG_INFINITY;
            for angle_offset in [-1.0_f32, 0.0, 1.0] {
                for scale_offset in [-1.0_f32, 0.0, 1.0] {
                    for y_offset in [-1.0_f32, 0.0, 1.0] {
                        for x_offset in [-1.0_f32, 0.0, 1.0] {
                            let candidate = Candidate {
                                angle: (anchor.angle + angle_offset * angle_step).clamp(
                                    -config.maximum_rotation_radians,
                                    config.maximum_rotation_radians,
                                ),
                                scale: (anchor.scale + scale_offset * scale_step)
                                    .clamp(config.minimum_scale, config.maximum_scale),
                                shift_x: (anchor.shift_x + x_offset * shift_step)
                                    .clamp(-maximum_shift, maximum_shift),
                                shift_y: (anchor.shift_y + y_offset * shift_step)
                                    .clamp(-maximum_shift, maximum_shift),
                            };
                            let score = correlation_score(
                                reference, moving, width, height, candidate, center, stride,
                            );
                            if score > next_score {
                                next = candidate;
                                next_score = score;
                            }
                        }
                    }
                }
            }
            candidate = next;
            *iterations_used += 1;
        }
        angle_step *= 0.25;
        scale_step *= 0.25;
        shift_step *= 0.25;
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
    let mut angle_step = config.maximum_rotation_radians / 16.0;
    let mut scale_step = (config.maximum_scale - config.minimum_scale) / 16.0;
    let mut shift_step = 1.0;
    let mut final_score = correlation_score(reference, moving, width, height, candidate, center, 1);
    for stride in [8, 4, 2, 1, 1] {
        for _ in 0..2 {
            if *iterations_used >= config.maximum_iterations {
                break;
            }
            let anchor = candidate;
            let mut next = anchor;
            let mut next_score = f32::NEG_INFINITY;
            for angle_offset in [-1.0_f32, 0.0, 1.0] {
                for scale_offset in [-1.0_f32, 0.0, 1.0] {
                    for y_offset in [-1.0_f32, 0.0, 1.0] {
                        for x_offset in [-1.0_f32, 0.0, 1.0] {
                            let candidate = Candidate {
                                angle: (anchor.angle + angle_offset * angle_step).clamp(
                                    -config.maximum_rotation_radians,
                                    config.maximum_rotation_radians,
                                ),
                                scale: (anchor.scale + scale_offset * scale_step)
                                    .clamp(config.minimum_scale, config.maximum_scale),
                                shift_x: (anchor.shift_x + x_offset * shift_step)
                                    .clamp(-maximum_shift, maximum_shift),
                                shift_y: (anchor.shift_y + y_offset * shift_step)
                                    .clamp(-maximum_shift, maximum_shift),
                            };
                            let score = correlation_score(
                                reference, moving, width, height, candidate, center, stride,
                            );
                            if score > next_score {
                                next = candidate;
                                next_score = score;
                            }
                        }
                    }
                }
            }
            candidate = next;
            final_score = next_score;
            *iterations_used += 1;
        }
        angle_step *= 0.25;
        scale_step *= 0.25;
        shift_step *= 0.25;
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
    InvalidExtent { width: u32, height: u32 },
    /// Image byte count overflowed addressable memory.
    ImageTooLarge,
    /// An input does not contain exactly four bytes per declared pixel.
    InputLength { expected: usize, actual: usize },
    /// One or both images lack enough luminance variation for a stable estimate.
    InsufficientTexture,
    /// The selected transform leaves too little of the reference image inside the moving image.
    InsufficientOverlap { actual: f32, minimum: f32 },
    /// The best normalized correlation was too weak to support a transform.
    NoReliableMatch { score: f32 },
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
    let top = image[(y0 * width + x0) as usize] * (1.0 - weight_x)
        + image[(y0 * width + x1) as usize] * weight_x;
    let bottom = image[(y1 * width + x0) as usize] * (1.0 - weight_x)
        + image[(y1 * width + x1) as usize] * weight_x;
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
        Candidate, SimilarityRegistrationConfig, coarse_affine_sample_bases, correlation_score,
        correlation_score_with_basis, registration_luminance, score_coarse_candidates,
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
}
