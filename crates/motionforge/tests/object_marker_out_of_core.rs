use motionforge::algorithms::{
    ObjectMarkerConnectivity, ObjectMarkerOutOfCoreBudgetKind,
    ObjectMarkerOutOfCoreCclFallbackOptions, ObjectMarkerOutOfCoreCclFallbackPageSink,
    ObjectMarkerOutOfCoreCclFallbackPageSource, ObjectMarkerOutOfCoreCclFallbackPlan,
    ObjectMarkerOutOfCorePageOrder, ObjectMarkerOutOfCorePhase,
};
use std::io;

const WIDTH: usize = 33;
const HEIGHT: usize = 17;
const PAGE_WIDTH: usize = 16;
const PAGE_HEIGHT: usize = 16;

struct Fixture {
    mask: Vec<u8>,
    distances: Vec<f32>,
    peaks: Vec<u8>,
}

fn fixture() -> Fixture {
    let mut value = Fixture {
        mask: vec![0; WIDTH * HEIGHT],
        distances: vec![0.0; WIDTH * HEIGHT],
        peaks: vec![0; WIDTH * HEIGHT],
    };
    for x in 14..=17 {
        value.mask[2 * WIDTH + x] = 1;
    }
    value.peaks[2 * WIDTH + 14] = 1;
    value.peaks[2 * WIDTH + 17] = 1;
    value.distances[2 * WIDTH + 14] = 2.0;
    value.distances[2 * WIDTH + 17] = 4.0;

    value.mask[15 * WIDTH + 15] = 1;
    value.mask[16 * WIDTH + 16] = 1;
    value.distances[15 * WIDTH + 15] = 9.0;
    value.distances[16 * WIDTH + 16] = 9.0;

    value.mask[30] = 1;
    value.mask[WIDTH + 30] = 1;
    value.distances[30] = -2.0;
    value.distances[WIDTH + 30] = -1.0;

    value.peaks[0] = 1;
    value.distances[0] = 1000.0;
    value
}

fn cpu_reference(
    fixture: &Fixture,
    connectivity: ObjectMarkerConnectivity,
) -> (Vec<u32>, Vec<u8>, usize, usize, usize) {
    use std::collections::VecDeque;

    let mut labels = vec![0_u32; WIDTH * HEIGHT];
    let mut component_count = 0;
    for seed in 0..labels.len() {
        if fixture.mask[seed] == 0 || labels[seed] != 0 {
            continue;
        }
        let label = u32::try_from(seed + 1).unwrap();
        component_count += 1;
        labels[seed] = label;
        let mut queue = VecDeque::from([seed]);
        while let Some(index) = queue.pop_front() {
            let x = index % WIDTH;
            let y = index / WIDTH;
            for dy in -1_i32..=1 {
                for dx in -1_i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    if connectivity == ObjectMarkerConnectivity::Four && dx != 0 && dy != 0 {
                        continue;
                    }
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx < 0 || ny < 0 || nx >= WIDTH as i32 || ny >= HEIGHT as i32 {
                        continue;
                    }
                    let neighbor = ny as usize * WIDTH + nx as usize;
                    if fixture.mask[neighbor] != 0 && labels[neighbor] == 0 {
                        labels[neighbor] = label;
                        queue.push_back(neighbor);
                    }
                }
            }
        }
    }

    let mut markers = vec![0_u8; labels.len()];
    let mut seeded_components = 0;
    let mut fallback_components = 0;
    let component_labels = labels
        .iter()
        .copied()
        .filter(|label| *label != 0)
        .collect::<std::collections::BTreeSet<_>>();
    for label in component_labels {
        if markers
            .iter()
            .enumerate()
            .any(|(index, _)| labels[index] == label && fixture.peaks[index] == 1)
        {
            seeded_components += 1;
            for (index, pixel_label) in labels.iter().enumerate() {
                if *pixel_label == label && fixture.peaks[index] == 1 {
                    markers[index] = 1;
                }
            }
            continue;
        }
        fallback_components += 1;
        let mut best: Option<(usize, f32)> = None;
        for (index, pixel_label) in labels.iter().enumerate() {
            if *pixel_label != label {
                continue;
            }
            let distance = fixture.distances[index].max(0.0);
            if best.is_none_or(|(_, maximum)| distance > maximum) {
                best = Some((index, distance));
            }
        }
        markers[best.expect("component contains a pixel").0] = 1;
    }
    (
        labels,
        markers,
        component_count,
        seeded_components,
        fallback_components,
    )
}

struct Source {
    fixture: Fixture,
    reads: Vec<u64>,
    fail_at: Option<u64>,
}

impl ObjectMarkerOutOfCoreCclFallbackPageSource for Source {
    fn read_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        mask: &mut [u8],
        distances: &mut [f32],
        explicit_peaks: &mut [u8],
    ) -> io::Result<()> {
        self.reads.push(page_index);
        if self.fail_at == Some(page_index) {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "source failure"));
        }
        for y in 0..extent[1] {
            for x in 0..extent[0] {
                let global = (origin[1] + y) as usize * WIDTH + (origin[0] + x) as usize;
                let local = y as usize * extent[0] as usize + x as usize;
                mask[local] = self.fixture.mask[global];
                distances[local] = self.fixture.distances[global];
                explicit_peaks[local] = self.fixture.peaks[global];
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Sink {
    begins: usize,
    commits: usize,
    aborts: usize,
    label_pages: Vec<u64>,
    marker_pages: Vec<u64>,
    staged: Option<(Vec<u32>, Vec<u8>)>,
    published: Option<(Vec<u32>, Vec<u8>)>,
    fail_marker_at: Option<u64>,
    fail_commit: bool,
    fail_abort: bool,
}

impl ObjectMarkerOutOfCoreCclFallbackPageSink for Sink {
    fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
        self.begins += 1;
        self.staged = Some((
            vec![u32::MAX; (extent[0] * extent[1]) as usize],
            vec![u8::MAX; (extent[0] * extent[1]) as usize],
        ));
        Ok(())
    }

    fn write_labels_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        labels: &[u32],
    ) -> io::Result<()> {
        self.label_pages.push(page_index);
        let (staged, _) = self.staged.as_mut().unwrap();
        for y in 0..extent[1] {
            for x in 0..extent[0] {
                let global = (origin[1] + y) as usize * WIDTH + (origin[0] + x) as usize;
                let local = y as usize * extent[0] as usize + x as usize;
                staged[global] = labels[local];
            }
        }
        Ok(())
    }

    fn write_markers_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        markers: &[u8],
    ) -> io::Result<()> {
        self.marker_pages.push(page_index);
        if self.fail_marker_at == Some(page_index) {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "marker page sink failure",
            ));
        }
        let (_, staged) = self.staged.as_mut().unwrap();
        for y in 0..extent[1] {
            for x in 0..extent[0] {
                let global = (origin[1] + y) as usize * WIDTH + (origin[0] + x) as usize;
                let local = y as usize * extent[0] as usize + x as usize;
                staged[global] = markers[local];
            }
        }
        Ok(())
    }

    fn commit(&mut self) -> io::Result<()> {
        self.commits += 1;
        if self.fail_commit {
            return Err(io::Error::other("commit failure"));
        }
        self.published = self.staged.take();
        Ok(())
    }

    fn abort(&mut self) -> io::Result<()> {
        self.aborts += 1;
        if self.fail_abort {
            return Err(io::Error::other("abort failure"));
        }
        self.staged = None;
        Ok(())
    }
}

fn scratch_directory(tag: &str) -> std::path::PathBuf {
    use std::time::{SystemTime, UNIX_EPOCH};
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "motionforge-outcore-combined-{}-{tag}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir(&path).unwrap();
    path
}

#[test]
fn out_of_core_ccl_fallback_is_atomic_and_matches_independent_cpu_reference() {
    let plan = ObjectMarkerOutOfCoreCclFallbackPlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
    )
    .unwrap();
    assert_eq!(plan.scratch_bytes(), 11_781);
    assert_eq!(plan.maximum_page_working_bytes(), 10_496);
    let input = fixture();
    let expected = cpu_reference(&input, ObjectMarkerConnectivity::Eight);

    for page_order in [
        ObjectMarkerOutOfCorePageOrder::RowMajor,
        ObjectMarkerOutOfCorePageOrder::Reverse,
    ] {
        let scratch = scratch_directory("success");
        let options = ObjectMarkerOutOfCoreCclFallbackOptions {
            scratch_directory: scratch.clone(),
            maximum_scratch_bytes: plan.scratch_bytes(),
            maximum_page_working_bytes: plan.maximum_page_working_bytes(),
            connectivity: ObjectMarkerConnectivity::Eight,
            page_order,
        };
        let mut source = Source {
            fixture: fixture(),
            reads: Vec::new(),
            fail_at: None,
        };
        let mut sink = Sink::default();
        let report = plan
            .execute(&mut source, &mut sink, &options, |_| false)
            .unwrap();

        assert_eq!(report.page_count, 6);
        assert_eq!(report.component_count, expected.2 as u64);
        assert_eq!(report.seeded_component_count, expected.3 as u64);
        assert_eq!(report.fallback_component_count, expected.4 as u64);
        assert_eq!(report.peak_scratch_bytes, plan.scratch_bytes());
        assert_eq!(
            report.peak_page_working_bytes,
            plan.maximum_page_working_bytes()
        );
        assert_eq!(sink.begins, 1);
        assert_eq!(sink.commits, 1);
        assert_eq!(sink.aborts, 0);
        assert_eq!(sink.label_pages, [0, 1, 2, 3, 4, 5]);
        assert_eq!(sink.marker_pages, [0, 1, 2, 3, 4, 5]);
        assert_eq!(source.reads.len(), 6, "each source page is read once");
        assert_eq!(
            source.reads,
            match page_order {
                ObjectMarkerOutOfCorePageOrder::RowMajor => vec![0, 1, 2, 3, 4, 5],
                ObjectMarkerOutOfCorePageOrder::Reverse => vec![5, 4, 3, 2, 1, 0],
            }
        );
        let published = sink
            .published
            .as_ref()
            .expect("only commit publishes output");
        assert_eq!(published.0, expected.0, "canonical labels");
        assert_eq!(published.1, expected.1, "fallback markers");
        assert!(sink.staged.is_none());
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
        std::fs::remove_dir(scratch).unwrap();
    }
}

#[test]
fn out_of_core_ccl_fallback_preserves_four_connectivity_across_page_corners() {
    let mut input = Fixture {
        mask: vec![0; WIDTH * HEIGHT],
        distances: vec![0.0; WIDTH * HEIGHT],
        peaks: vec![0; WIDTH * HEIGHT],
    };
    let upper_left = 15 * WIDTH + 15;
    let lower_right = 16 * WIDTH + 16;
    input.mask[upper_left] = 1;
    input.mask[lower_right] = 1;
    input.distances[upper_left] = 3.0;
    input.distances[lower_right] = 7.0;
    let expected = cpu_reference(&input, ObjectMarkerConnectivity::Four);
    let plan = ObjectMarkerOutOfCoreCclFallbackPlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
    )
    .unwrap();
    let scratch = scratch_directory("four-connectivity");
    let options = ObjectMarkerOutOfCoreCclFallbackOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        connectivity: ObjectMarkerConnectivity::Four,
        page_order: ObjectMarkerOutOfCorePageOrder::Reverse,
    };
    let mut source = Source {
        fixture: input,
        reads: Vec::new(),
        fail_at: None,
    };
    let mut sink = Sink::default();

    let report = plan
        .execute(&mut source, &mut sink, &options, |_| false)
        .unwrap();

    assert_eq!(report.component_count, 2);
    assert_eq!(report.fallback_component_count, 2);
    let published = sink
        .published
        .expect("successful transaction publishes output");
    assert_eq!(published.0, expected.0);
    assert_eq!(published.1, expected.1);
    assert_eq!(published.1[upper_left], 1);
    assert_eq!(published.1[lower_right], 1);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn out_of_core_ccl_fallback_budget_rejects_before_source_or_sink_activity() {
    let plan = ObjectMarkerOutOfCoreCclFallbackPlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
    )
    .unwrap();
    let scratch = scratch_directory("budget");
    let mut options = ObjectMarkerOutOfCoreCclFallbackOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes() - 1,
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        connectivity: ObjectMarkerConnectivity::Eight,
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
    };
    let mut source = Source {
        fixture: fixture(),
        reads: Vec::new(),
        fail_at: None,
    };
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(motionforge::algorithms::ObjectMarkerOutOfCoreCclFallbackError::BudgetExceeded {
            kind: ObjectMarkerOutOfCoreBudgetKind::ScratchPayload,
            required_bytes,
            maximum_bytes,
        }) if required_bytes == plan.scratch_bytes() && maximum_bytes + 1 == required_bytes
    ));
    assert!(source.reads.is_empty());
    assert_eq!(sink.begins, 0);
    assert!(sink.published.is_none());
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);

    options.maximum_scratch_bytes = plan.scratch_bytes();
    options.maximum_page_working_bytes = plan.maximum_page_working_bytes() - 1;
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(motionforge::algorithms::ObjectMarkerOutOfCoreCclFallbackError::BudgetExceeded {
            kind: ObjectMarkerOutOfCoreBudgetKind::PageWorkingSet,
            required_bytes,
            maximum_bytes,
        }) if required_bytes == plan.maximum_page_working_bytes() && maximum_bytes + 1 == required_bytes
    ));
    assert!(source.reads.is_empty());
    assert_eq!(sink.begins, 0);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn out_of_core_ccl_fallback_cancellation_aborts_the_single_unpublished_transaction() {
    use motionforge::algorithms::ObjectMarkerOutOfCoreCclFallbackError as RunError;
    use motionforge::algorithms::ObjectMarkerOutOfCoreCclFallbackFailure as Failure;

    let plan = ObjectMarkerOutOfCoreCclFallbackPlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
    )
    .unwrap();
    let scratch = scratch_directory("cancel");
    let options = ObjectMarkerOutOfCoreCclFallbackOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        connectivity: ObjectMarkerConnectivity::Eight,
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
    };
    let mut source = Source {
        fixture: fixture(),
        reads: Vec::new(),
        fail_at: None,
    };
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |phase| {
            phase == ObjectMarkerOutOfCorePhase::EmitFallback
        }),
        Err(RunError::Failed(Failure::Cancelled {
            phase: ObjectMarkerOutOfCorePhase::EmitFallback
        }))
    ));
    assert_eq!(sink.begins, 1);
    assert_eq!(sink.commits, 0);
    assert_eq!(sink.aborts, 1);
    assert!(sink.published.is_none());
    assert!(sink.staged.is_none());
    assert_eq!(source.reads.len(), 6);
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn out_of_core_ccl_fallback_cancellation_during_ccl_aborts_before_fallback() {
    use motionforge::algorithms::ObjectMarkerOutOfCoreCclFallbackError as RunError;
    use motionforge::algorithms::ObjectMarkerOutOfCoreCclFallbackFailure as Failure;

    let plan = ObjectMarkerOutOfCoreCclFallbackPlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
    )
    .unwrap();
    let scratch = scratch_directory("cancel-ccl");
    let options = ObjectMarkerOutOfCoreCclFallbackOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        connectivity: ObjectMarkerConnectivity::Eight,
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
    };
    let mut source = Source {
        fixture: fixture(),
        reads: Vec::new(),
        fail_at: None,
    };
    let mut sink = Sink::default();

    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |phase| {
            phase == ObjectMarkerOutOfCorePhase::ReadPages
        }),
        Err(RunError::Failed(Failure::Cancelled {
            phase: ObjectMarkerOutOfCorePhase::ReadPages
        }))
    ));
    assert_eq!(sink.begins, 0);
    assert_eq!(sink.commits, 0);
    assert_eq!(sink.aborts, 0);
    assert!(sink.published.is_none());
    assert!(sink.staged.is_none());
    assert!(source.reads.is_empty());
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn out_of_core_ccl_fallback_sink_and_abort_errors_remain_typed_and_atomic() {
    use motionforge::algorithms::ObjectMarkerOutOfCoreCclFallbackError as RunError;
    use motionforge::algorithms::ObjectMarkerOutOfCoreCclFallbackFailure as Failure;

    let plan = ObjectMarkerOutOfCoreCclFallbackPlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
    )
    .unwrap();
    for fail_abort in [false, true] {
        let scratch = scratch_directory("sink-failure");
        let options = ObjectMarkerOutOfCoreCclFallbackOptions {
            scratch_directory: scratch.clone(),
            maximum_scratch_bytes: plan.scratch_bytes(),
            maximum_page_working_bytes: plan.maximum_page_working_bytes(),
            connectivity: ObjectMarkerConnectivity::Eight,
            page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
        };
        let mut source = Source {
            fixture: fixture(),
            reads: Vec::new(),
            fail_at: None,
        };
        let mut sink = Sink {
            fail_marker_at: Some(2),
            fail_abort,
            ..Sink::default()
        };
        let result = plan.execute(&mut source, &mut sink, &options, |_| false);
        if fail_abort {
            assert!(matches!(
                result,
                Err(RunError::AbortFailed {
                    failure: Failure::SinkIo {
                        phase: ObjectMarkerOutOfCorePhase::EmitFallback,
                        page_index: Some(2),
                        ..
                    },
                    ..
                })
            ));
        } else {
            assert!(matches!(
                result,
                Err(RunError::Failed(Failure::SinkIo {
                    phase: ObjectMarkerOutOfCorePhase::EmitFallback,
                    page_index: Some(2),
                    ..
                }))
            ));
        }
        assert_eq!(sink.begins, 1);
        assert_eq!(sink.commits, 0);
        assert_eq!(sink.aborts, 1);
        assert!(sink.published.is_none());
        assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
        std::fs::remove_dir(scratch).unwrap();
    }
}

#[test]
fn out_of_core_ccl_fallback_commit_failure_aborts_without_publishing() {
    use motionforge::algorithms::ObjectMarkerOutOfCoreCclFallbackError as RunError;
    use motionforge::algorithms::ObjectMarkerOutOfCoreCclFallbackFailure as Failure;

    let plan = ObjectMarkerOutOfCoreCclFallbackPlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
    )
    .unwrap();
    let scratch = scratch_directory("commit-failure");
    let options = ObjectMarkerOutOfCoreCclFallbackOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        connectivity: ObjectMarkerConnectivity::Eight,
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
    };
    let mut source = Source {
        fixture: fixture(),
        reads: Vec::new(),
        fail_at: None,
    };
    let mut sink = Sink {
        fail_commit: true,
        ..Sink::default()
    };
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(RunError::Failed(Failure::SinkIo {
            phase: ObjectMarkerOutOfCorePhase::Commit,
            page_index: None,
            ..
        }))
    ));
    assert_eq!(sink.begins, 1);
    assert_eq!(sink.commits, 1);
    assert_eq!(sink.aborts, 1);
    assert!(sink.published.is_none());
    assert!(sink.staged.is_none());
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn out_of_core_ccl_fallback_source_failure_aborts_once() {
    use motionforge::algorithms::ObjectMarkerOutOfCoreCclFallbackError as RunError;
    use motionforge::algorithms::ObjectMarkerOutOfCoreCclFallbackFailure as Failure;

    let plan = ObjectMarkerOutOfCoreCclFallbackPlan::new(
        WIDTH as u32,
        HEIGHT as u32,
        PAGE_WIDTH as u32,
        PAGE_HEIGHT as u32,
    )
    .unwrap();
    let scratch = scratch_directory("source-failure");
    let options = ObjectMarkerOutOfCoreCclFallbackOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        connectivity: ObjectMarkerConnectivity::Eight,
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
    };
    let mut source = Source {
        fixture: fixture(),
        reads: Vec::new(),
        fail_at: Some(2),
    };
    let mut sink = Sink::default();
    assert!(matches!(
        plan.execute(&mut source, &mut sink, &options, |_| false),
        Err(RunError::Failed(Failure::Ccl(_)))
    ));
    assert_eq!(source.reads, [0, 1, 2]);
    assert_eq!(sink.begins, 1);
    assert_eq!(sink.commits, 0);
    assert_eq!(sink.aborts, 1);
    assert!(sink.published.is_none());
    assert!(sink.staged.is_none());
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}
