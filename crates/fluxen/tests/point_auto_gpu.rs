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
fn read_coarse_words(
    plan: &fluxen::graph::RenderPlan,
    output: fluxen::graph::BufferId,
    range: std::ops::Range<u64>,
) -> Option<Vec<u32>> {
    use fluxen::wgpu::{WgpuBackend, WgpuBackendError};
    use fluxen::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
    };
    use std::time::{Duration, Instant};

    let mut backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(error @ WgpuBackendError::Context(_))
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            eprintln!("skipping coarse scorer without a GPU adapter: {error}");
            return None;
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
        .execute_with_buffer_readback(&frame, plan, output, range)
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
    Some(words)
}

#[cfg(feature = "wgpu")]
#[test]
fn coarse_gpu_submits_three_uploads_and_reads_ordered_partial_group_scores() {
    use fluxen::graph::{BufferUsage, Pass, ShaderId};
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

    let Some(words) = read_coarse_words(plan, batch.output(), batch.output_range()) else {
        return;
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

use fluxen::graph::{CoarseMomentsBatch, CoarseMomentsError, CoarseMomentsReference};
use fluxen::{AllocationError, MemoryBudget};

const MAX: u32 = 4095;
const MAX_SUM: u32 = 495_495;
const MAX_PRODUCT: u32 = 2_029_052_025;
const SATURATED: [u32; 121] = [MAX; 121];
#[cfg(feature = "wgpu")]
const EXTENT: [u32; 2] = [34, 13];
#[cfg(feature = "wgpu")]
const BUDGET: usize = 4452;

#[test]
fn exact_moments_reject_bad_subjects_budgets_and_readbacks() {
    let reference = [CoarseMomentsReference {
        id: 71,
        samples: &SATURATED,
    }];
    let job = CoarseCandidate {
        reference: 0,
        ordinal: u32::MAX,
        origin: [0, 0],
    };
    let prepare =
        |extent, image: &[u32], refs: &[CoarseMomentsReference<'_>], jobs: &[CoarseCandidate]| {
            CoarseMomentsBatch::prepare(extent, image, refs, jobs, MemoryBudget::new(usize::MAX))
        };
    for extent in [
        [10, 11],
        [11, 10],
        [641, 11],
        [11, 481],
        [u32::MAX, u32::MAX],
    ] {
        assert!(matches!(
            prepare(extent, &SATURATED, &reference, &[job]),
            Err(CoarseMomentsError::Extent)
        ));
    }
    for length in [120, 122] {
        assert!(matches!(
            prepare([11, 11], &vec![MAX; length], &reference, &[job]),
            Err(CoarseMomentsError::PlaneLength)
        ));
    }
    assert!(matches!(
        prepare([11, 11], &SATURATED, &[], &[job]),
        Err(CoarseMomentsError::ReferenceCount)
    ));
    assert!(matches!(
        prepare([11, 11], &SATURATED, &reference, &[]),
        Err(CoarseMomentsError::CandidateCount)
    ));
    let repeated = [CoarseMomentsReference {
        id: 71,
        samples: &SATURATED,
    }; 2];
    assert!(matches!(
        prepare([11, 11], &SATURATED, &repeated, &[job]),
        Err(CoarseMomentsError::ReferenceId { index: 1 })
    ));
    for invalid in [
        CoarseCandidate {
            reference: 1,
            ..job
        },
        CoarseCandidate {
            origin: [1, 0],
            ..job
        },
        CoarseCandidate {
            origin: [0, 1],
            ..job
        },
        CoarseCandidate {
            origin: [u32::MAX, 0],
            ..job
        },
    ] {
        assert!(matches!(
            prepare([11, 11], &SATURATED, &reference, &[invalid]),
            Err(CoarseMomentsError::Candidate { index: 0 })
        ));
    }
    assert!(matches!(
        prepare([11, 11], &SATURATED, &reference, &[job, job]),
        Err(CoarseMomentsError::Candidate { index: 1 })
    ));
    let excess: Vec<_> = (0..1090)
        .map(|ordinal| CoarseCandidate { ordinal, ..job })
        .collect();
    assert!(matches!(
        prepare([11, 11], &SATURATED, &reference, &excess),
        Err(CoarseMomentsError::ReferenceWork { index: 0 })
    ));
    for invalid in [4096, u32::MAX] {
        let mut samples = SATURATED;
        samples[120] = invalid;
        assert!(matches!(
            prepare([11, 11], &samples, &reference, &[job]),
            Err(CoarseMomentsError::CurrentSample { index: 120 })
        ));
        let refs = [CoarseMomentsReference {
            id: 71,
            samples: &samples,
        }];
        assert!(matches!(
            prepare([11, 11], &SATURATED, &refs, &[job]),
            Err(CoarseMomentsError::ReferenceSample {
                reference: 0,
                sample: 120
            })
        ));
    }

    // 484 current + 484 reference + 24 job + 20 readback + 8 identity.
    let bounded = |bytes| {
        CoarseMomentsBatch::prepare(
            [11, 11],
            &SATURATED,
            &reference,
            &[job],
            MemoryBudget::new(bytes),
        )
    };
    assert!(matches!(
        bounded(1019),
        Err(CoarseMomentsError::Budget(
            AllocationError::BudgetExceeded {
                requested: 1020,
                budget: 1019,
            }
        ))
    ));
    let batch = bounded(1020).unwrap();
    assert_eq!(batch.output_range(), 0..20);
    let valid = [71, u32::MAX, MAX_SUM, MAX_PRODUCT, MAX_PRODUCT];
    assert_eq!(batch.decode_words(&valid).unwrap().len(), 1);
    for words in [
        &valid[..4],
        &[71, u32::MAX, MAX_SUM, MAX_PRODUCT, MAX_PRODUCT, 0][..],
    ] {
        assert!(matches!(
            batch.decode_words(words),
            Err(CoarseMomentsError::ReadbackLength)
        ));
    }
    for (column, corrupt) in [
        (0, 70),
        (1, 0),
        (2, MAX_SUM + 1),
        (3, MAX_PRODUCT + 1),
        (4, MAX_PRODUCT + 1),
        (3, u32::MAX),
        (4, u32::MAX),
    ] {
        let mut words = valid;
        words[column] = corrupt;
        assert!(matches!(
            batch.decode_words(&words),
            Err(CoarseMomentsError::ReadbackRow { index: 0 })
        ));
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn exact_moments_gpu_returns_33_ordered_rows_with_full_scale_and_checkerboards() {
    use fluxen::graph::{Access, BufferBinding, BufferUsage, Pass, ShaderId};

    let checker = std::array::from_fn(|i| if i % 2 == 0 { MAX } else { 0 });
    let refs = [
        CoarseMomentsReference {
            id: 91,
            samples: &checker,
        },
        CoarseMomentsReference {
            id: 17,
            samples: &SATURATED,
        },
    ];
    // A poisoned gutter and nonzero origin exercise physical row stride.
    let mut image = vec![13; 34 * 13];
    for y in 0..11 {
        for x in 0..11 {
            let start = (y + 2) * 34 + 1 + x;
            image[start] = MAX;
            image[start + 11] = checker[y * 11 + x];
            image[start + 22] = MAX - checker[y * 11 + x];
        }
    }
    let mut jobs: Vec<_> = (0..32)
        .map(|i| CoarseCandidate {
            reference: 0,
            ordinal: u32::MAX - i,
            origin: [1 + 11 * (i % 3), 2],
        })
        .collect();
    jobs.push(CoarseCandidate {
        reference: 1,
        ordinal: u32::MAX,
        origin: [1, 2],
    });
    // Current 1768 + templates 968 + jobs 792 + readback 660 + identities 264.
    let prepare =
        |bytes| CoarseMomentsBatch::prepare(EXTENT, &image, &refs, &jobs, MemoryBudget::new(bytes));
    assert!(matches!(
        prepare(BUDGET - 1),
        Err(CoarseMomentsError::Budget(
            AllocationError::BudgetExceeded {
                requested: BUDGET,
                budget: 4451,
            }
        ))
    ));
    let batch = prepare(BUDGET).unwrap();
    let plan = batch.plan();
    assert_eq!(batch.output_range(), 0..660);
    assert_eq!(plan.buffers().len(), 4);
    assert_eq!(plan.passes().len(), 4);
    let Pass::BufferCompute(pass) = &plan.passes()[3] else {
        panic!("expected a moments storage compute pass");
    };
    assert_eq!(
        pass.shader,
        ShaderId::new("motionforge.tracking.coarse-moments-shadow")
    );
    assert!(
        plan.shader_source(&pass.shader)
            .unwrap()
            .contains("@workgroup_size(32)")
    );
    assert_eq!(pass.workgroups, [2, 1, 1]);
    assert!(pass.parameters.is_empty());
    let mut inputs = Vec::new();
    for (index, (upload, size)) in plan.passes()[..3].iter().zip([1768, 968, 792]).enumerate() {
        let Pass::BufferUpload { buffer, data } = upload else {
            panic!("expected upload {index}");
        };
        assert_eq!(data.len(), size);
        let resolved = plan.buffers().iter().find(|b| b.id == *buffer).unwrap();
        assert_eq!(resolved.desc.size, size as u64);
        assert!(
            resolved
                .desc
                .usage
                .contains(BufferUsage::STORAGE | BufferUsage::COPY_DST)
        );
        inputs.push(*buffer);
        if index == 2 {
            let words =
                |offset: usize| u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
            assert_eq!(
                std::array::from_fn::<_, 6, _>(|i| words(i * 4)),
                [34, 1, 2, 0, 91, u32::MAX]
            );
            assert_eq!(
                std::array::from_fn::<_, 6, _>(|i| words(768 + i * 4)),
                [34, 1, 2, 1, 17, u32::MAX]
            );
        }
    }
    assert_eq!(pass.reads, inputs);
    assert_eq!(pass.writes, [batch.output()]);
    assert_eq!(
        pass.bindings,
        [
            BufferBinding::storage(0, inputs[0], Access::Read),
            BufferBinding::storage(1, inputs[1], Access::Read),
            BufferBinding::storage(2, inputs[2], Access::Read),
            BufferBinding::storage(3, batch.output(), Access::Write),
        ]
    );
    let output = plan
        .buffers()
        .iter()
        .find(|b| b.id == batch.output())
        .unwrap();
    assert_eq!(output.desc.size, 660);
    assert!(
        output
            .desc
            .usage
            .contains(BufferUsage::STORAGE | BufferUsage::COPY_SRC)
    );

    let Some(mut words) = read_coarse_words(plan, batch.output(), batch.output_range()) else {
        return;
    };
    let rows = batch.decode_words(&words).unwrap();
    assert_eq!(rows.len(), 33);
    // An odd checkerboard has 61 bright cells, its inverse has 60. The
    // checker and inverse never overlap. No score calculation is needed.
    let known = [
        [MAX_SUM, MAX_PRODUCT, 1_022_910_525],
        [249_795, 1_022_910_525, 1_022_910_525],
        [245_700, 1_006_141_500, 0],
    ];
    for (i, row) in rows.iter().enumerate() {
        let (id, ordinal, moments) = if i == 32 {
            (17, u32::MAX, [MAX_SUM, MAX_PRODUCT, MAX_PRODUCT])
        } else {
            (91, u32::MAX - i as u32, known[i % 3])
        };
        assert_eq!((row.reference_id, row.ordinal), (id, ordinal), "row {i}");
        assert_eq!(
            [row.sum, row.sum_squared, row.product_sum],
            moments,
            "row {i}"
        );
        assert_eq!(
            &words[i * 5..i * 5 + 5],
            &[id, ordinal, moments[0], moments[1], moments[2]]
        );
    }
    // Equal-valued rows still carry distinct caller identities.
    for i in 0..5 {
        words.swap(i, 15 + i);
    }
    assert!(matches!(
        batch.decode_words(&words),
        Err(CoarseMomentsError::ReadbackRow { index: 0 })
    ));
    assert!(matches!(
        batch.decode_words(&words[..164]),
        Err(CoarseMomentsError::ReadbackLength)
    ));
}
