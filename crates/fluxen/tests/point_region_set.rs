//! Public point and interval analysis with generated, independent raster fixtures.

use fluxen::algorithms::analysis::{
    AutoTrackError, AutoTrackRequest, Error, Frame, Observation, PointEdit, PointRequest,
    RecoveryError, RegionError, Request, analyze_auto_tracks, analyze_set, propose_region,
    propose_region_with_limits, reacquire,
};
use fluxen::algorithms::tracking::{Loss, Outcome, Plane, Settings, track};

const POINT_SETTINGS: Settings = Settings {
    template_px: [15, 13],
    radius_px: 6,
    minimum_confidence: 0.85,
};

struct Image {
    width: u32,
    height: u32,
    samples: Vec<f32>,
}

impl Image {
    fn new(width: u32, height: u32, sample: impl Fn(f32, f32) -> f32) -> Self {
        let mut samples = Vec::new();
        for y in 0..height {
            for x in 0..width {
                samples.push(sample(x as f32 + 0.5, y as f32 + 0.5));
            }
        }
        Self {
            width,
            height,
            samples,
        }
    }

    fn plane(&self) -> Plane<'_> {
        Plane {
            width: self.width,
            height: self.height,
            samples: &self.samples,
        }
    }
}

// Evaluate a continuous asymmetric signal independently on both pixel grids.
fn signal(x: f32, y: f32) -> f32 {
    0.5 + 0.17 * (0.63 * x + 0.14 * y).sin()
        + 0.13 * (0.31 * x - 0.78 * y).cos()
        + 0.11 * (0.92 * x + 0.59 * y).sin()
        + 0.07 * (0.11 * x + 0.04 * x * y).cos()
}

#[test]
fn point_motion_uses_the_reference_origin_not_the_prediction() {
    let center = [22.5, 18.5];
    let reference = Image::new(47, 39, signal);
    let current = Image::new(47, 39, |x, y| signal(x + 2.375, y - 1.25));
    let predicted = [23.25, 17.75];
    let result = track(
        reference.plane(),
        current.plane(),
        center,
        predicted,
        POINT_SETTINGS,
        || false,
    )
    .unwrap();
    let Outcome::Found {
        center_px,
        delta_px,
        confidence,
    } = result
    else {
        panic!("expected a unique match, got {result:?}");
    };
    assert!((0.98..=1.0).contains(&confidence));
    for (axis, expected) in [-2.375, 1.25].into_iter().enumerate() {
        assert_eq!(delta_px[axis], center_px[axis] - center[axis]);
        assert!(
            (delta_px[axis] - expected).abs() <= 0.08,
            "axis {axis}: {delta_px:?}"
        );
    }
}

// Independent seven-frame fixture from Studio's screen replacement region.
const EXTENT: [u32; 2] = [320, 180];
const BOUNDS: [u32; 4] = [40, 20, 200, 100];
const START: i32 = 1001;
const END: i32 = 1007;

fn noise(mut code: u32) -> u8 {
    code ^= code >> 16;
    code = code.wrapping_mul(0x7feb_352d);
    code ^= code >> 15;
    code = code.wrapping_mul(0x846c_a68b);
    ((code ^ (code >> 16)) >> 24) as u8
}

fn pixels(mut sample: impl FnMut(u32, u32) -> [u8; 4]) -> Vec<u8> {
    let [w, h] = EXTENT;
    let mut rgba = Vec::with_capacity((4 * w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            rgba.extend_from_slice(&sample(x, y));
        }
    }
    rgba
}

fn opaque(x: u32, y: u32) -> [u8; 4] {
    let v = noise(0x41a3_85e1 ^ (x + 320 * y));
    [v, v, v, 255]
}

fn plate(frame: i32) -> Vec<u8> {
    assert!((START..=END).contains(&frame));
    let mut rgba = pixels(|x, y| {
        if x >= 216 {
            let v = if (x / 2 + y / 2).is_multiple_of(2) {
                240
            } else {
                16
            };
            [v, v, v, 255]
        } else if y >= 108 {
            [111, 111, 111, 255]
        } else {
            let [r, g, b, _] = opaque(x, y);
            [r, g, b, 0]
        }
    });
    let n = frame - START;
    let dx = if n == 6 { 1 } else { n };
    let dy = match n {
        0 | 1 => 0,
        2 | 6 => -1,
        _ => -2,
    };
    for index in 0..12_i32 {
        if index == 1 && (2..=4).contains(&n) {
            continue;
        }
        let (tx, ty) = if index == 8 && n == 4 {
            (1, 2)
        } else {
            (dx, dy)
        };
        let x0 = 54 + 40 * (index % 4) + tx;
        let y0 = [29, 57, 84][(index / 4) as usize] + ty;
        for y in 0..7 {
            for x in 0..9 {
                let offset = (4 * ((y0 + y) * 320 + x0 + x)) as usize;
                let v = noise(0xb32e_419a ^ (index * 63 + y * 9 + x) as u32);
                rgba[offset..offset + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
    }
    rgba
}

const REGION_SETTINGS: Settings = Settings {
    template_px: [9, 7],
    radius_px: 6,
    minimum_confidence: 0.85,
};

const EXPECTED_CENTERS: [[f32; 2]; 12] = [
    [58.5, 32.5],
    [98.5, 32.5],
    [138.5, 32.5],
    [178.5, 32.5],
    [58.5, 60.5],
    [98.5, 60.5],
    [138.5, 60.5],
    [178.5, 60.5],
    [58.5, 87.5],
    [98.5, 87.5],
    [138.5, 87.5],
    [178.5, 87.5],
];

fn load_region(frame: i32) -> Frame<u64> {
    Frame {
        width: EXTENT[0],
        height: EXTENT[1],
        rgba: plate(frame),
        fingerprint: 700 + frame as u64,
    }
}

#[test]
fn bounded_region_keeps_nine_points_when_twelve_are_requested() {
    // Exclude the fourth column from each independent row. Within these bounds
    // the only fully supported 9×7 opaque patches are the nine known markers.
    let bounds = [40, 20, 160, 100];
    let anchor = plate(START);
    let expected: Vec<_> = EXPECTED_CENTERS
        .into_iter()
        .filter(|point| point[0] < 160.)
        .collect();
    assert_eq!(expected.len(), 9);

    let actual =
        propose_region_with_limits(&anchor, EXTENT, bounds, 5..=12, REGION_SETTINGS, || false)
            .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(
        propose_region(&anchor, EXTENT, bounds, 12, REGION_SETTINGS, || false),
        Err(RegionError::InsufficientFeatures)
    );
    assert_eq!(
        propose_region(&anchor, EXTENT, bounds, 9, REGION_SETTINGS, || false),
        Ok(expected)
    );

    let capped =
        propose_region_with_limits(&anchor, EXTENT, bounds, 5..=7, REGION_SETTINGS, || false)
            .unwrap();
    assert_eq!(capped.len(), 7);
    assert_eq!(
        propose_region(&anchor, EXTENT, bounds, 7, REGION_SETTINGS, || false),
        Ok(capped)
    );

    assert_eq!(
        propose_region_with_limits(&anchor, EXTENT, bounds, 10..=12, REGION_SETTINGS, || false),
        Err(RegionError::InsufficientFeatures)
    );
}

#[test]
fn bounded_region_rejects_invalid_counts_flat_input_and_cancellation() {
    let anchor = plate(START);
    let mut exhausted = 5..=5;
    assert_eq!(exhausted.next(), Some(5));
    for count in [
        exhausted,
        4..=12,
        5..=13,
        5..=usize::MAX,
        std::ops::RangeInclusive::new(7, 6),
    ] {
        assert_eq!(
            propose_region_with_limits(&anchor, EXTENT, BOUNDS, count, REGION_SETTINGS, || {
                panic!("invalid limits must be rejected before doing proposal work")
            }),
            Err(RegionError::InvalidSettings)
        );
    }

    let flat = pixels(|_, _| [111, 111, 111, 255]);
    assert_eq!(
        propose_region_with_limits(&flat, EXTENT, BOUNDS, 5..=12, REGION_SETTINGS, || false),
        Err(RegionError::InsufficientFeatures)
    );

    let mut polls = 0;
    assert_eq!(
        propose_region_with_limits(&anchor, EXTENT, BOUNDS, 5..=12, REGION_SETTINGS, || {
            polls += 1;
            polls >= 4
        }),
        Err(RegionError::Cancelled)
    );
    assert!(polls >= 4);
}

const AUTO_START: i32 = 1001;
const AUTO_ANCHOR: i32 = 1003;
const AUTO_BAD: i32 = 1004;
const AUTO_END: i32 = 1005;
const AUTO_BOUNDS: [u32; 4] = [53, 20, 200, 100];
const AUTO_SETTINGS: Settings = Settings {
    radius_px: 11,
    ..REGION_SETTINGS
};

fn reciprocal_request() -> AutoTrackRequest {
    AutoTrackRequest {
        start: AUTO_START,
        end: AUTO_END,
        anchor: AUTO_ANCHOR,
        bounds: Some(AUTO_BOUNDS),
        count: 8..=12,
        settings: AUTO_SETTINGS,
        reciprocal_max_error_px: 0.75,
    }
}

fn reciprocal_patterns() -> ([u8; 63], [u8; 63]) {
    let mut positions: [usize; 63] = std::array::from_fn(|index| index);
    positions.sort_unstable_by_key(|&index| (noise(0x8c1d_173f ^ index as u32), index));
    let mut anchor = [128; 63];
    let mut decoy = [128; 63];
    // Fifteen copies of two orthogonal, balanced sign columns in shuffled
    // raster order. The three remaining neutral taps preserve both means.
    for (index, position) in positions.into_iter().take(60).enumerate() {
        let a = [1, 1, -1, -1][index % 4];
        let b = [1, -1, 1, -1][index % 4];
        anchor[position] = (128 + 72 * a) as u8;
        decoy[position] = (128 + 50 * a + 20 * b) as u8;
    }
    (anchor, decoy)
}

fn paint_reciprocal_patch(rgba: &mut [u8], center: [f32; 2], pattern: &[u8; 63]) {
    let x = (center[0] - 4.5) as u32;
    let y = (center[1] - 3.5) as u32;
    for (index, &v) in pattern.iter().enumerate() {
        let index = index as u32;
        let offset = (4 * ((y + index / 9) * EXTENT[0] + x + index % 9)) as usize;
        rgba[offset..offset + 4].copy_from_slice(&[v, v, v, 255]);
    }
}

fn reciprocal_frame(frame: i32) -> Frame<u64> {
    let offset = match frame {
        AUTO_START => [-3., 2.],
        1002 => [-2., 1.],
        AUTO_ANCHOR => [0., 0.],
        AUTO_BAD => [2., -1.],
        AUTO_END => [3., -2.],
        _ => panic!("unexpected fixture frame {frame}"),
    };
    let (pattern, decoy) = reciprocal_patterns();
    let mut rgba = pixels(|_, _| [0; 4]);
    for (index, [x, y]) in EXPECTED_CENTERS.into_iter().enumerate() {
        let [dx, dy] = offset;
        if index == 0 {
            if frame == AUTO_BAD {
                paint_reciprocal_patch(&mut rgba, [x + 5., y - 1.], &decoy);
            } else {
                let dx = if frame == AUTO_END { -9. } else { dx };
                paint_reciprocal_patch(&mut rgba, [x + dx, y + dy], &pattern);
            }
            if frame == AUTO_ANCHOR {
                // Outside the scatter ROI but inside the reverse search.
                paint_reciprocal_patch(&mut rgba, [x - 10., y], &decoy);
            }
            continue;
        }

        let patch = std::array::from_fn(|tap| noise(0xb32e_419a ^ (index * 63 + tap) as u32));
        match (frame, index) {
            (AUTO_BAD, 1) => {} // No target patch in the search rectangle.
            (AUTO_BAD, 2) => {
                // A flat, opaque cover fills every supported search patch.
                for py in 18..=46 {
                    for px in 123..=153 {
                        let byte = (4 * (py * EXTENT[0] + px)) as usize;
                        rgba[byte..byte + 4].copy_from_slice(&[128, 128, 128, 255]);
                    }
                }
            }
            (AUTO_BAD, 3) => {
                // Separate identical peaks. This is native NCC ambiguity,
                // independently of any reciprocal check.
                for dx in [-6., 6.] {
                    paint_reciprocal_patch(&mut rgba, [x + dx, y - 1.], &patch);
                }
            }
            _ => paint_reciprocal_patch(&mut rgba, [x + dx, y + dy], &patch),
        }
    }
    Frame {
        width: EXTENT[0],
        height: EXTENT[1],
        rgba,
        fingerprint: 900 + frame as u64,
    }
}

fn near_reciprocal_center(actual: [f32; 2], expected: [f32; 2]) -> bool {
    (actual[0] - expected[0]).hypot(actual[1] - expected[1]) <= 0.5
}

#[test]
fn auto_track_verifies_a_high_ncc_decoy_and_keeps_true_motion() {
    let raw = analyze_set(
        &[PointRequest {
            id: 1,
            request: Request {
                start: AUTO_START,
                end: AUTO_END,
                anchor: AUTO_ANCHOR,
                center_px: EXPECTED_CENTERS[0],
                settings: AUTO_SETTINGS,
            },
        }],
        |frame| Ok(reciprocal_frame(frame)),
        || false,
    )
    .unwrap();
    let Observation::Found {
        center_px: false_center,
        confidence: false_confidence,
    } = raw.at(AUTO_BAD).unwrap().points[0].1
    else {
        panic!("the adversarial patch must be a raw unique forward match");
    };
    assert!(near_reciprocal_center(false_center, [63.5, 31.5]));
    assert!(false_confidence > 0.90);

    let mut reads = Vec::new();
    let batch = analyze_auto_tracks(
        reciprocal_request(),
        |frame| {
            reads.push(frame);
            Ok(reciprocal_frame(frame))
        },
        || false,
    )
    .unwrap();
    assert_eq!(reads, [AUTO_ANCHOR, AUTO_BAD, AUTO_END, 1002, AUTO_START]);
    assert_eq!(batch.centers, EXPECTED_CENTERS);
    for frame in AUTO_START..=AUTO_END {
        let sample = batch.tracks.at(frame).unwrap();
        assert_eq!(
            (sample.frame, sample.fingerprint),
            (frame, 900 + frame as u64)
        );
        assert_eq!(
            sample
                .points
                .iter()
                .map(|point| point.0)
                .collect::<Vec<_>>(),
            (1..=12).collect::<Vec<_>>()
        );
    }

    for (frame, target) in [
        (AUTO_START, [55.5, 34.5]),
        (1002, [56.5, 33.5]),
        (AUTO_END, [49.5, 30.5]),
    ] {
        let replay = batch.tracks.replay(frame, &[]).unwrap();
        assert_eq!(replay[0].accepted_px(), Some(target), "frame {frame}");
    }
    let bad = batch.tracks.replay(AUTO_BAD, &[]).unwrap();
    assert_eq!(
        bad[0].observation,
        Observation::Uncertain {
            candidate_px: false_center,
            confidence: false_confidence,
        }
    );
    assert_eq!(bad[0].accepted_px(), None);
    for point in &bad[1..=2] {
        assert!(matches!(point.observation, Observation::Lost(_)));
        assert_eq!(point.accepted_px(), None);
    }
    assert!(matches!(bad[3].observation, Observation::Uncertain { .. }));
    assert_eq!(bad[3].accepted_px(), None);
    assert_eq!(bad[4].accepted_px(), Some([60.5, 59.5]));

    assert_eq!(batch.reciprocal_rejections.len(), 1);
    let rejection = &batch.reciprocal_rejections[0];
    assert_eq!((rejection.frame, rejection.id), (AUTO_BAD, 1));
    assert!(near_reciprocal_center(
        rejection
            .reverse_center_px
            .expect("the stronger reverse decoy was found"),
        [48.5, 32.5]
    ));
}

#[test]
fn auto_track_cancels_after_scatter_without_a_partial_batch() {
    let reads = std::cell::RefCell::new(Vec::new());
    let result = analyze_auto_tracks(
        reciprocal_request(),
        |frame| {
            reads.borrow_mut().push(frame);
            Ok(reciprocal_frame(frame))
        },
        || reads.borrow().len() >= 2,
    );
    assert!(matches!(
        result,
        Err(AutoTrackError::Analysis(Error::Cancelled))
    ));
    assert_eq!(*reads.borrow(), [AUTO_ANCHOR, AUTO_BAD]);
}

#[test]
fn region_to_set_preserves_sparse_ids_loss_and_reversible_edits() {
    let anchor = plate(START);
    let centers = propose_region(&anchor, EXTENT, BOUNDS, 12, REGION_SETTINGS, || false).unwrap();
    assert_eq!(centers, EXPECTED_CENTERS);
    assert_eq!(
        propose_region(
            &anchor,
            EXTENT,
            [228, 20, 308, 154],
            8,
            REGION_SETTINGS,
            || false
        ),
        Err(RegionError::InsufficientFeatures)
    );
    assert_eq!(
        propose_region(&anchor, EXTENT, BOUNDS, 12, REGION_SETTINGS, || true),
        Err(RegionError::Cancelled)
    );
    let requests: Vec<_> = centers
        .into_iter()
        .enumerate()
        .map(|(slot, center_px)| PointRequest {
            id: 170 - 3 * slot as u64,
            request: Request {
                start: START,
                end: END,
                anchor: START,
                center_px,
                settings: REGION_SETTINGS,
            },
        })
        .collect();
    let mut reads = Vec::new();
    let batch = analyze_set(
        &requests,
        |frame| {
            reads.push(frame);
            Ok(load_region(frame))
        },
        || false,
    )
    .unwrap();
    assert_eq!(reads, [1001, 1002, 1003, 1004, 1005, 1006, 1007]);
    assert_eq!([batch.width, batch.height], EXTENT);
    let expected_ids = [137, 140, 143, 146, 149, 152, 155, 158, 161, 164, 167, 170];
    for frame in [1007, 1003, 1005, 1001, 1006, 1004, 1002, 1005] {
        let row = batch.at(frame).unwrap();
        assert_eq!((row.frame, row.fingerprint), (frame, 700 + frame as u64));
        assert_eq!(
            row.points.iter().map(|p| p.0).collect::<Vec<_>>(),
            expected_ids
        );
        let points = batch.replay(frame, &[]).unwrap();
        let hidden = points.iter().find(|p| p.id == 167).unwrap();
        if (1003..=1005).contains(&frame) {
            assert!(matches!(hidden.observation, Observation::Lost(_)));
            assert_eq!(hidden.accepted_px(), None);
        }
        if frame == 1006 {
            assert_eq!(hidden.accepted_px(), Some([103.5, 30.5]));
        }
        if frame == 1007 {
            assert_eq!(hidden.accepted_px(), Some([99.5, 31.5]));
        }
    }
    let raw = batch.replay(1005, &[]).unwrap();
    let false_match = raw.iter().find(|point| point.id == 146).unwrap();
    assert_eq!(
        false_match.observation,
        Observation::Found {
            center_px: [59.5, 89.5],
            confidence: 1.0,
        }
    );
    let edit = PointEdit {
        frame: 1005,
        id: 146,
        correction_px: Some([62.5, 85.5]),
        excluded: false,
    };
    for (excluded, expected) in [(false, edit.correction_px), (true, None)] {
        let review = batch
            .replay(1005, &[PointEdit { excluded, ..edit }])
            .unwrap();
        let point = review.iter().find(|p| p.id == 146).unwrap();
        assert_eq!(point.accepted_px(), expected);
        assert_eq!(point.observation, false_match.observation);
        assert_eq!(point.correction_px, edit.correction_px);
    }
    assert_eq!(batch.replay(1006, &[edit]), Err(Error::InvalidRequest));
    assert_eq!(batch.replay(1005, &[]).unwrap(), raw);
    let tracks = batch.into_tracks();
    assert_eq!(tracks.len(), 12);
    for (id, track) in tracks {
        assert_eq!(track.samples.len(), 7, "track {id}");
        if id == 167 {
            let job = requests[1].request;
            assert_eq!(
                reacquire(job, &track, 1005, |frame| Ok(load_region(frame)), || false),
                Err(RecoveryError::Lost(Loss::Textureless))
            );
            assert_eq!(
                reacquire(job, &track, 1006, |_| panic!("already accepted"), || false),
                Err(RecoveryError::InvalidTarget)
            );
            let stale = reacquire(
                job,
                &track,
                1005,
                |frame| {
                    let mut image = load_region(frame);
                    if frame == 1002 {
                        image.fingerprint += 1;
                    }
                    Ok(image)
                },
                || false,
            );
            assert_eq!(stale, Err(RecoveryError::Stale(1002)));
            assert!(matches!(track.samples[4].observation, Observation::Lost(_)));
        }
        for (frame, row) in (START..=END).zip(track.samples) {
            assert_eq!((row.frame, row.fingerprint), (frame, 700 + frame as u64));
        }
    }
}

#[test]
fn set_failure_never_returns_partial_measurements() {
    let request = Request {
        start: START,
        end: END,
        anchor: START,
        center_px: EXPECTED_CENTERS[0],
        settings: REGION_SETTINGS,
    };
    let point = PointRequest { id: 170, request };
    let duplicate = analyze_set(
        &[point, point],
        |_| -> Result<Frame<u64>, String> { panic!("duplicate IDs must fail before loading") },
        || false,
    );
    assert!(matches!(duplicate, Err(Error::InvalidRequest)));
    let cancelled = std::cell::Cell::new(false);
    let result = analyze_set(
        &[point],
        |frame| {
            cancelled.set(frame == 1003);
            Ok(load_region(frame))
        },
        || cancelled.get(),
    );
    assert!(matches!(result, Err(Error::Cancelled)));
}
