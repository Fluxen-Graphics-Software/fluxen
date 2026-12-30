//! Public analysis geometry and transient review admission.
use fluxen::algorithms::analysis::{
    Candidate, Settings, region_contains, template_fits, valid_region, valid_region_proposal,
    valid_tracker_centers,
};

const EXTENT: [u32; 2] = [320, 180];
const SETTINGS: Settings = Settings {
    template_px: [13, 13],
    radius_px: 4,
    minimum_confidence: 0.9,
};

#[test]
fn support_uses_inclusive_centers_for_corrections_and_templates() {
    for center in [[0.5, 0.5], [319.5, 179.5]] {
        assert!(template_fits(center, EXTENT, [1; 2]));
        assert!(!template_fits(center, EXTENT, SETTINGS.template_px));
    }
    for center in [[6.5, 6.5], [313.5, 173.5], [88.25, 66.75]] {
        assert!(template_fits(center, EXTENT, SETTINGS.template_px));
    }
    for center in [[6.49, 6.5], [313.5, 173.51], [f32::NAN, 20.]] {
        assert!(!template_fits(center, EXTENT, SETTINGS.template_px));
    }
    assert!(template_fits([4.5, 3.5], [9, 7], [9, 7]));
    assert!(!template_fits([4.5, 3.5], [8, 7], [9, 7]));
    assert!(!template_fits([1.; 2], EXTENT, [0, 1]));
    assert!(!template_fits([1.; 2], [4097, 1], [1; 2]));
}

#[test]
fn recovery_requires_complete_support_and_the_stricter_threshold() {
    let candidate = |center_px, confidence| Candidate {
        center_px,
        confidence,
    };
    let center = [134.5, 88.5];
    for confidence in [0.9, 1.] {
        assert!(candidate(center, confidence).reviewable(EXTENT, SETTINGS));
    }
    for confidence in [0.89, 1.01, f32::NAN, f32::INFINITY] {
        assert!(!candidate(center, confidence).reviewable(EXTENT, SETTINGS));
    }
    let weak = Settings {
        minimum_confidence: 0.1,
        ..SETTINGS
    };
    assert!(candidate(center, 0.85).reviewable(EXTENT, weak));
    assert!(!candidate(center, 0.849).reviewable(EXTENT, weak));
    assert!(!candidate([0.5, 1.5], 1.).reviewable(EXTENT, weak));
    let invalid = Settings {
        minimum_confidence: f32::NAN,
        ..SETTINGS
    };
    assert!(!candidate(center, 1.).reviewable(EXTENT, invalid));
}

#[test]
fn proposal_support_requires_the_selection_and_the_source_search_margin() {
    let settings = Settings {
        template_px: [9, 7],
        radius_px: 6,
        minimum_confidence: 0.85,
    };
    let bounds = [40, 20, 200, 100];
    let mut centers = [
        [44.5, 23.5],
        [195.5, 96.5],
        [184.5, 32.5],
        [60.5, 88.5],
        [106.5, 56.5],
    ];
    assert!(valid_region_proposal(EXTENT, bounds, settings, &centers));
    for center in [[43.5, 23.5], [196.5, 96.5], [44.5, 22.5], [195.5, 97.5]] {
        centers[0] = center;
        assert!(!valid_region_proposal(EXTENT, bounds, settings, &centers));
    }
    let full = [0, 0, 320, 180];
    centers[0] = [10.5, 9.5];
    assert!(valid_region_proposal(EXTENT, full, settings, &centers));
    for center in [[9.5, 9.5], [10.5, 8.5], [310.5, 170.5], [309.5, 171.5]] {
        centers[0] = center;
        assert!(!valid_region_proposal(EXTENT, full, settings, &centers));
    }
    assert!(!valid_region_proposal(
        EXTENT,
        [0, 0, 9, 7],
        settings,
        &centers
    ));
}

#[test]
fn region_review_separates_membership_from_distinct_raster_centers() {
    let bounds = [40, 20, 200, 100];
    let centers = [
        [152.5, 76.5],
        [52.5, 32.5],
        [184.5, 32.5],
        [60.5, 88.5],
        [106.5, 56.5],
    ];
    assert!(valid_region(EXTENT, bounds));
    assert!(region_contains(EXTENT, bounds, &centers));
    assert!(valid_tracker_centers(EXTENT, [9, 7], &centers));
    assert!(region_contains(EXTENT, bounds, &[[40., 20.]]));
    for center in [[200., 20.], [40., 100.], [39.99, 25.], [f32::NAN, 30.]] {
        assert!(!region_contains(EXTENT, bounds, &[center]));
    }
    for invalid in [[40, 20, 40, 100], [40, 20, 200, 181], [40, 80, 200, 20]] {
        assert!(!valid_region(EXTENT, invalid));
    }
    let mut bad = centers;
    for point in [centers[0], [50.25, 35.5], [0.5, 9.5]] {
        bad[4] = point;
        assert!(!valid_tracker_centers(EXTENT, [9, 7], &bad));
    }
}
