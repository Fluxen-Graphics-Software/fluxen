//! Public v1 observation codec and optional interpreter.
use fluxen::algorithms::analysis::filter::{Batch, Error, Parameters, Point, Sample};
use fluxen::algorithms::analysis::{Loss, Observation, ReplayPoint};

const TARGET: Parameters = Parameters {
    target_id: 6,
    target_frame: 1,
};

fn batch() -> Batch {
    Batch {
        frame: 1,
        fps: [24, 1],
        extent_px: [97, 81],
        observations: vec![
            Point {
                id: 2,
                sample: Sample::Lost(Loss::Textureless),
                correction_px: Some([0.5, 80.5]),
                excluded: false,
            },
            Point {
                id: 6,
                sample: Sample::Found([28.5, 71.5], 1.),
                correction_px: None,
                excluded: false,
            },
            Point {
                id: u64::MAX,
                sample: Sample::Missing,
                correction_px: Some([96.5, 0.5]),
                excluded: true,
            },
        ],
    }
}

#[test]
fn controls_and_wire_fields_are_exact() {
    let payload = [6, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0];
    assert_eq!(Parameters::decode(&payload), Ok(TARGET));
    assert_eq!(TARGET.encode(), Ok(payload));
    for invalid in [&payload[..11], &[0; 12], &[0; 13], &[255; 12]] {
        assert_eq!(Parameters::decode(invalid), Err(Error::Input));
    }
    let data = batch().encode(TARGET).unwrap();
    assert_eq!(data.len(), 184);
    assert_eq!(
        &data[..40],
        &[
            1, 0, 0, 0, 3, 0, 0, 0, 1, 0, 0, 0, 24, 0, 0, 0, 1, 0, 0, 0, 97, 0, 0, 0, 81, 0, 0, 0,
            1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
        ]
    );
    assert_eq!(&data[40..64], &[0; 24]);
    assert_eq!(
        &data[72..88],
        &[4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(&data[88..96], &[2, 0, 0, 0, 0, 0, 0, 63]);
    assert_eq!(&data[116..120], &[0, 0, 228, 65]);
    assert_eq!(&data[124..128], &[0, 0, 128, 63]);
    assert_eq!(&data[144..152], &[255; 8]);
    assert_eq!(&data[152..156], &[6, 0, 0, 0]);
    assert_eq!(&data[168..172], &[3, 0, 0, 0]);
    assert_eq!(&data[180..184], &[0; 4]);
}

#[test]
fn replay_keeps_loss_correction_and_prior_exclusion_separate() {
    let input = [ReplayPoint {
        id: 2,
        observation: Observation::Lost(Loss::Textureless),
        correction_px: Some([0.5, 80.5]),
        excluded: false,
    }];
    let replay = Batch::from_replay(1, [24, 1], [97, 81], &input).unwrap();
    assert_eq!(replay.observations[0], batch().observations[0]);
    let mut invalid = batch();
    invalid.observations[0].correction_px = Some([0., 0.5]);
    assert_eq!(invalid.encode(TARGET), Err(Error::Input));
    invalid = batch();
    invalid.observations[1].sample = Sample::Found([28.5, 71.5], f32::NAN);
    assert_eq!(invalid.encode(TARGET), Err(Error::Input));
    invalid = batch();
    invalid.observations[1].id = 2;
    assert_eq!(invalid.encode(TARGET), Err(Error::Input));
}

#[test]
fn output_is_checked_against_original_rows_and_exact_length() {
    let batch = batch();
    let bytes = |a: u64, b: u64| [a.to_le_bytes(), b.to_le_bytes()].concat();
    assert_eq!(batch.decode_exclusions(2, &bytes(2, 6)), Ok(vec![2, 6]));
    for ids in [bytes(6, 2), bytes(6, 6), bytes(6, 7), bytes(6, u64::MAX)] {
        assert_eq!(batch.decode_exclusions(2, &ids), Err(Error::Output));
    }
    for count in [-1, 1, 3, i32::MAX] {
        assert_eq!(
            batch.decode_exclusions(count, &bytes(2, 6)),
            Err(Error::Output)
        );
    }
    assert_eq!(batch.decode_exclusions(0, &[]), Ok(vec![]));
}

#[cfg(feature = "observation-filter")]
#[test]
fn fresh_instances_apply_only_the_requested_frame() {
    use fluxen::algorithms::analysis::filter::{BatchView, Filter};
    use std::time::Instant;

    // The existing exclude.wat selector assembled in the Studio fixture.
    const SELECTOR: &[u8] = &[
        0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 127, 3, 2, 1, 0, 5, 4, 1, 1, 1, 1, 7, 22,
        2, 6, 109, 101, 109, 111, 114, 121, 2, 0, 9, 102, 105, 108, 116, 101, 114, 95, 118, 49, 0,
        0, 10, 95, 1, 93, 1, 1, 127, 65, 8, 40, 2, 0, 65, 28, 40, 2, 0, 71, 4, 64, 65, 0, 15, 11,
        65, 192, 0, 33, 0, 3, 64, 32, 0, 41, 3, 0, 65, 32, 41, 3, 0, 81, 32, 0, 40, 2, 24, 65, 1,
        113, 69, 113, 4, 64, 65, 128, 8, 32, 0, 41, 3, 0, 55, 3, 0, 65, 1, 15, 11, 32, 0, 65, 40,
        106, 33, 0, 32, 0, 65, 192, 0, 65, 40, 65, 4, 40, 2, 0, 108, 106, 73, 13, 0, 11, 65, 0, 11,
        0, 23, 4, 110, 97, 109, 101, 2, 6, 1, 0, 1, 0, 1, 112, 3, 8, 1, 0, 1, 1, 3, 114, 111, 119,
    ];
    let filter = Filter::compile(SELECTOR).unwrap();
    let mut input = batch();
    for frame in [0, 1, 2, 1] {
        input.frame = frame;
        let before = input.clone();
        let expected = if frame == 1 { vec![6] } else { vec![] };
        assert_eq!(filter.filter(&input, TARGET, None, || false), Ok(expected));
        assert_eq!(before, input);
    }
    input.observations[1].excluded = true;
    assert_eq!(filter.filter(&input, TARGET, None, || false), Ok(vec![]));
    assert_eq!(
        filter.filter(&input, TARGET, None, || true),
        Err(Error::Cancelled)
    );
    assert_eq!(
        filter.filter(&input, TARGET, Some(Instant::now()), || false),
        Err(Error::Timeout)
    );
    let invalid = vec![input.observations[0].clone(); 13];
    let view = BatchView {
        frame: input.frame,
        fps: input.fps,
        extent_px: input.extent_px,
        observations: &invalid,
    };
    assert_eq!(
        filter.filter(view, TARGET, None, || true),
        Err(Error::Cancelled)
    );
    assert_eq!(
        filter.filter(view, TARGET, None, || false),
        Err(Error::Input)
    );
    assert!(Filter::compile(&[]).is_err());
    assert!(Filter::compile(&vec![0; 65537]).is_err());
}
