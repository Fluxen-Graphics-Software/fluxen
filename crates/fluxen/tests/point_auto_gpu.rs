#![cfg(feature = "internal-candidate-tests")]

use fluxen::graph::{CoarseCandidate, CoarseNcc, CoarseNccBatch, CoarseNccError, CoarseReference};

fn patches() -> (Vec<f32>, [f32; 121]) {
    let mut image = vec![0.0; 44 * 11];
    let mut reference = [0.0; 121];
    for y in 0..11 {
        let pattern = [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        reference[y * 11..(y + 1) * 11].copy_from_slice(&pattern);
        for (x, sample) in pattern.into_iter().enumerate() {
            image[y * 44 + x] = sample;
            image[y * 44 + 11 + x] = 1.0 - sample;
        }
        // Two ones, exactly one overlapping. This gives NCC 7/18.
        image[y * 44 + 22] = 1.0;
        image[y * 44 + 23] = 1.0;
    }
    (image, reference)
}

#[test]
fn coarse_graph_admits_only_bounded_and_well_formed_jobs() {
    let (image, reference) = patches();
    let references = [CoarseReference {
        id: 91,
        samples: &reference,
    }];
    let candidate = CoarseCandidate {
        reference: 0,
        ordinal: 4,
        origin: [33, 0],
    };
    assert_eq!(
        CoarseNccBatch::prepare([641, 11], &image, &references, &[candidate]).err(),
        Some(CoarseNccError::Extent)
    );
    assert_eq!(
        CoarseNccBatch::prepare([44, 11], &image[..483], &references, &[candidate]).err(),
        Some(CoarseNccError::PlaneLength)
    );
    assert_eq!(
        CoarseNccBatch::prepare([44, 11], &image, &[], &[candidate]).err(),
        Some(CoarseNccError::ReferenceCount)
    );
    let repeated = [CoarseReference {
        id: 91,
        samples: &reference,
    }; 2];
    assert_eq!(
        CoarseNccBatch::prepare([44, 11], &image, &repeated, &[candidate]).err(),
        Some(CoarseNccError::ReferenceId { index: 1 })
    );
    assert_eq!(
        CoarseNccBatch::prepare([44, 11], &image, &references, &[]).err(),
        Some(CoarseNccError::CandidateCount)
    );
    let too_many = vec![candidate; 13_069];
    assert_eq!(
        CoarseNccBatch::prepare([44, 11], &image, &references, &too_many).err(),
        Some(CoarseNccError::CandidateCount)
    );
    let too_many_for_one: Vec<_> = (0..1090)
        .map(|ordinal| CoarseCandidate {
            ordinal,
            ..candidate
        })
        .collect();
    assert_eq!(
        CoarseNccBatch::prepare([44, 11], &image, &references, &too_many_for_one).err(),
        Some(CoarseNccError::ReferenceWork { index: 0 })
    );
    for invalid in [
        CoarseCandidate {
            reference: 1,
            ..candidate
        },
        CoarseCandidate {
            origin: [34, 0],
            ..candidate
        },
        CoarseCandidate {
            origin: [0, u32::MAX],
            ..candidate
        },
    ] {
        assert_eq!(
            CoarseNccBatch::prepare([44, 11], &image, &references, &[invalid]).err(),
            Some(CoarseNccError::Candidate { index: 0 })
        );
    }
    assert_eq!(
        CoarseNccBatch::prepare([44, 11], &image, &references, &[candidate; 2]).err(),
        Some(CoarseNccError::Candidate { index: 1 })
    );
    let mut invalid_plane = image.clone();
    invalid_plane[9] = f32::NAN;
    assert_eq!(
        CoarseNccBatch::prepare([44, 11], &invalid_plane, &references, &[candidate]).err(),
        Some(CoarseNccError::CurrentSample { index: 9 })
    );
    let mut invalid_patch = reference;
    invalid_patch[7] = 1.1;
    let invalid_reference = [CoarseReference {
        id: 91,
        samples: &invalid_patch,
    }];
    assert_eq!(
        CoarseNccBatch::prepare([44, 11], &image, &invalid_reference, &[candidate]).err(),
        Some(CoarseNccError::ReferenceSample {
            reference: 0,
            sample: 7
        })
    );

    let batch = CoarseNccBatch::prepare([44, 11], &image, &references, &[candidate]).unwrap();
    assert_eq!(batch.decode_words(&[]), Err(CoarseNccError::ReadbackLength));
    for words in [
        [90, 4, 0, 0],
        [91, 3, 0, 0],
        [91, 4, 2, 0],
        [91, 4, 0, 1],
        [91, 4, 1, f32::INFINITY.to_bits()],
        [91, 4, 1, 2.0f32.to_bits()],
    ] {
        assert_eq!(
            batch.decode_words(&words),
            Err(CoarseNccError::ReadbackRow { index: 0 })
        );
    }
    assert_eq!(
        batch.decode_words(&[91, 4, 0, 0]).unwrap()[0].score,
        CoarseNcc::Textureless
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn coarse_gpu_submits_three_uploads_and_reads_ordered_partial_group_scores() {
    use fluxen::graph::{BufferUsage, Pass, ShaderId};
    use fluxen::wgpu::{WgpuBackend, WgpuBackendError};
    use fluxen::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
    };
    use std::time::{Duration, Instant};

    let (image, reference) = patches();
    let flat = [0.0; 121];
    let references = [
        CoarseReference {
            id: 91,
            samples: &reference,
        },
        CoarseReference {
            id: 17,
            samples: &flat,
        },
    ];
    let mut candidates: Vec<_> = (0..32)
        .map(|index| CoarseCandidate {
            reference: 0,
            ordinal: 100 - index,
            origin: [11 * (index % 4), 0],
        })
        .collect();
    candidates.push(CoarseCandidate {
        reference: 1,
        ordinal: 100,
        origin: [0, 0],
    });
    let batch = CoarseNccBatch::prepare([44, 11], &image, &references, &candidates).unwrap();
    let plan = batch.plan();
    assert_eq!(batch.output_range(), 0..528);
    assert_eq!(plan.buffers().len(), 4);
    assert_eq!(plan.passes().len(), 4);
    let Pass::BufferCompute(pass) = &plan.passes()[3] else {
        panic!("expected a storage buffer compute pass");
    };
    assert_eq!(
        pass.shader,
        ShaderId::new("motionforge.tracking.coarse-ncc-shadow")
    );
    assert!(
        plan.shader_source(&pass.shader)
            .unwrap()
            .contains("@workgroup_size(32)")
    );
    assert_eq!(pass.reads.len(), 3);
    assert_eq!(pass.writes, [batch.output()]);
    assert_eq!(pass.bindings.len(), 4);
    assert!(pass.parameters.is_empty());
    assert_eq!(pass.workgroups, [2, 1, 1]);
    for (pass, bytes) in plan.passes()[..3].iter().zip([1936, 968, 792]) {
        match pass {
            Pass::BufferUpload { data, .. } => assert_eq!(data.len(), bytes),
            _ => panic!("expected a buffer upload"),
        }
    }
    let output = plan
        .buffers()
        .iter()
        .find(|resolved| resolved.id == batch.output())
        .unwrap();
    assert_eq!(output.desc.size, 528);
    assert!(
        output
            .desc
            .usage
            .contains(BufferUsage::COPY_SRC | BufferUsage::STORAGE)
    );

    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error @ WgpuBackendError::Context(_))
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            eprintln!("skipping coarse scorer without a GPU adapter: {error}");
            return;
        }
        Err(error) => panic!("GPU adapter setup failed: {error}"),
    };
    let adapter = backend.adapter().get_info();
    eprintln!("coarse scorer wgpu adapter: {adapter:?}");
    assert_ne!(format!("{:?}", adapter.device_type), "Cpu");
    if cfg!(target_os = "macos") {
        assert_eq!(format!("{:?}", adapter.backend), "Metal");
    }
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let (_submission, mut ticket) = backend
        .execute_with_buffer_readback(&frame, plan, batch.output(), batch.output_range())
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    let words = loop {
        if let Some(readback) = backend.poll_buffer_readback(&mut ticket).unwrap() {
            break readback.into_u32s().unwrap();
        }
        assert!(
            Instant::now() < deadline,
            "coarse scorer GPU readback timed out"
        );
        std::thread::yield_now();
    };
    let scores = batch.decode_words(&words).unwrap();
    let known = [Some(1.0), Some(-1.0), Some(7.0 / 18.0), None];
    for (index, row) in scores[..32].iter().enumerate() {
        assert_eq!(row.reference_id, 91);
        assert_eq!(row.ordinal, 100 - index as u32);
        match (row.score, known[index % 4]) {
            (CoarseNcc::Textureless, None) => {}
            (CoarseNcc::Scored(actual), Some(expected)) => {
                assert!(
                    (actual - expected).abs() <= 0.00005,
                    "row {index}: {actual} vs {expected}"
                );
            }
            other => panic!("row {index}: unexpected score disposition {other:?}"),
        }
    }
    assert_eq!(scores[32].reference_id, 17);
    assert_eq!(scores[32].ordinal, 100);
    assert_eq!(scores[32].score, CoarseNcc::Textureless);
}
