use std::io;

use fluxen::{
    algorithms::GaussianBlur,
    effects::GaussianBlurEffect,
    graph::{
        AllocationCapabilities, AllocationCapability, AllocationCapabilityUnavailable,
        AllocationReport, Backend, Executor, RenderGraph, RenderPlan, ReportUnavailable,
        ReportValue, Roi, SubmissionStatus, TensorConversionExecution, TileExecutionError,
        TileExecutionPlan, TileGrid, TilePlanError, TileShape, UnaryNode,
    },
    prelude::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, TextureDesc, TextureUsage, Timestamp,
    },
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Call {
    Begin(u64),
    Encode(u64),
    Tiles(u64),
    Abort(u64),
    Submit(u64),
    Poll(u64),
}

#[derive(Default)]
struct Recorder {
    calls: Vec<Call>,
    fail_once: Option<Call>,
}

impl Recorder {
    fn record(&mut self, call: Call) -> io::Result<()> {
        self.calls.push(call);
        if self.fail_once == Some(call) {
            self.fail_once = None;
            return Err(io::ErrorKind::Interrupted.into());
        }
        Ok(())
    }
}

#[derive(Debug)]
struct Ticket {
    id: u64,
    polled: bool,
}

impl Backend for Recorder {
    type Error = io::Error;
    type Encoder = u64;
    type Submission = Ticket;

    fn allocation_capabilities(&self) -> AllocationCapabilities {
        AllocationCapabilities::resource_handles_only()
    }

    fn allocation_report(&self) -> AllocationReport {
        AllocationReport::observed(
            3,
            2,
            ReportValue::Unavailable(ReportUnavailable::Unsupported),
            self.allocation_capabilities(),
        )
    }

    fn begin_frame(&mut self, frame: &FrameDesc) -> io::Result<u64> {
        self.record(Call::Begin(frame.index))?;
        Ok(frame.index + 1)
    }

    fn execute_plan(&mut self, plan: &RenderPlan, encoder: &mut u64) -> io::Result<()> {
        assert_eq!(plan.passes().len(), 2);
        self.record(Call::Encode(*encoder))
    }

    fn execute_tensor_conversion(
        &mut self,
        _: &TensorConversionExecution,
        _: &mut u64,
    ) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }

    fn execute_tile_plan(
        &mut self,
        plan: &RenderPlan,
        tiles: &TileExecutionPlan,
        encoder: &mut u64,
    ) -> io::Result<()> {
        assert_eq!(plan.passes().len(), 2);
        assert_eq!(tiles.dispatches().len(), 8);
        self.record(Call::Tiles(*encoder))
    }

    fn abort(&mut self, encoder: u64) {
        self.calls.push(Call::Abort(encoder));
    }

    fn submit(&mut self, encoder: u64) -> io::Result<Ticket> {
        self.record(Call::Submit(encoder))?;
        Ok(Ticket {
            id: encoder + 1,
            polled: false,
        })
    }

    fn poll_submission(&mut self, ticket: &mut Ticket) -> io::Result<SubmissionStatus> {
        self.record(Call::Poll(ticket.id))?;
        if ticket.polled {
            Ok(SubmissionStatus::Ready)
        } else {
            ticket.polled = true;
            Ok(SubmissionStatus::Pending)
        }
    }
}

fn blur(halo: u32) -> (FrameDesc, RenderPlan, TileExecutionPlan) {
    let image = TextureDesc::rgba8_2d(7, 5, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let frame = FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 40,
    };
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    let effect = GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap());
    let output = graph.attach(UnaryNode::new(input, effect)).unwrap();
    let plan = graph.finish().unwrap();
    let grid = TileGrid::new(image.extent, TileShape::new(4, 4, halo).unwrap()).unwrap();
    let tiles = plan
        .lower_tiles(output, grid, Roi::new(0, 0, 7, 5).unwrap())
        .unwrap();
    (frame, plan, tiles)
}

#[test]
fn only_an_encoding_failure_aborts_the_open_encoder() {
    use Call::*;
    let (frame, plan, tiles) = blur(1);
    for encoding in [Encode(41), Tiles(41)] {
        for (failure, expected) in [
            (Begin(40), vec![Begin(40)]),
            (encoding, vec![Begin(40), encoding, Abort(41)]),
            (Submit(41), vec![Begin(40), encoding, Submit(41)]),
        ] {
            let mut backend = Recorder {
                fail_once: Some(failure),
                ..Recorder::default()
            };
            let mut executor = Executor::new(&mut backend);
            let error = if encoding == Encode(41) {
                executor
                    .execute(&frame, &plan)
                    .expect_err("injected full-frame failure")
            } else {
                let Err(TileExecutionError::Backend(error)) =
                    executor.execute_tiles(&frame, &plan, &tiles)
                else {
                    panic!("expected a backend error at {failure:?}");
                };
                error
            };
            assert_eq!(error.kind(), io::ErrorKind::Interrupted);
            assert_eq!(backend.calls, expected);
        }
    }
}

#[test]
fn invalid_halo_never_opens_a_frame() {
    let (frame, plan, tiles) = blur(0);
    let mut backend = Recorder::default();
    let mut executor = Executor::new(&mut backend);
    assert!(matches!(
        executor.execute_tiles(&frame, &plan, &tiles),
        Err(TileExecutionError::InvalidPlan(
            TilePlanError::InsufficientHalo {
                pass_index: 0,
                required: 1,
                actual: 0
            }
        ))
    ));
    assert!(backend.calls.is_empty());
}

#[test]
fn borrowed_backend_preserves_reports_and_the_ticket_across_poll_failures() {
    use Call::*;
    let (frame, plan, tiles) = blur(1);
    let mut backend = Recorder {
        fail_once: Some(Encode(41)),
        ..Recorder::default()
    };
    let mut executor = Executor::new(&mut backend);
    assert!(executor.execute(&frame, &plan).is_err());
    let retry = FrameDesc { index: 50, ..frame };
    let (mut ticket, report) = executor.execute_tiles(&retry, &plan, &tiles).unwrap();
    assert_eq!(report.submissions, ReportValue::Available(1));
    assert_eq!(report.tiling.dispatched_tiles, ReportValue::Available(8));
    assert_eq!(
        report.allocations.physical_resource_reuse,
        ReportValue::Available(2)
    );
    assert_eq!(executor.allocation_report(), report.allocations);
    assert_eq!(
        executor.allocation_capabilities(),
        AllocationCapabilities::resource_handles_only()
    );
    executor.backend_mut().fail_once = Some(Poll(52));
    assert_eq!(
        executor.poll_submission(&mut ticket).unwrap_err().kind(),
        io::ErrorKind::Interrupted
    );
    assert_eq!(
        executor.poll_submission(&mut ticket).unwrap(),
        SubmissionStatus::Pending
    );
    assert_eq!(
        executor.poll_submission(&mut ticket).unwrap(),
        SubmissionStatus::Ready
    );
    assert_eq!(
        backend.calls,
        [
            Begin(40),
            Encode(41),
            Abort(41),
            Begin(50),
            Tiles(51),
            Submit(51),
            Poll(52),
            Poll(52),
            Poll(52)
        ]
    );
}

#[test]
fn allocation_reports_distinguish_missing_measurements_from_zero_reuse() {
    let caps = AllocationCapabilities::resource_handles_only();
    let before = AllocationReport::unavailable_with(caps);
    assert_eq!(
        before.capabilities.resource_handle_reuse,
        AllocationCapability::Available
    );
    assert_eq!(
        before.physical_resource_reuse,
        ReportValue::Unavailable(ReportUnavailable::NotExecuted)
    );

    let unsupported = ReportValue::Unavailable(ReportUnavailable::Unsupported);
    let first = AllocationReport::observed(1, 0, unsupported.clone(), caps);
    assert_eq!(first.logical_slot_reuse, ReportValue::Available(1));
    assert_eq!(first.physical_resource_reuse, ReportValue::Available(0));
    assert_eq!(first.physical_memory_reuse, unsupported);
    assert_eq!(
        first.capabilities.physical_memory_aliasing,
        AllocationCapability::Unavailable(AllocationCapabilityUnavailable::Unsupported)
    );
}

#[test]
fn graph_allocation_types_retain_their_gpu_identity() {
    let caps: fluxen::gpu::AllocationCapabilities = AllocationCapabilities::resource_handles_only();
    let aliasing: fluxen::gpu::AllocationCapability = caps.physical_memory_aliasing;
    let AllocationCapability::Unavailable(reason) = aliasing else {
        panic!("handle reuse alone cannot prove memory aliasing");
    };
    let legacy: fluxen::gpu::AllocationCapabilityUnavailable = reason;
    assert_eq!(legacy, AllocationCapabilityUnavailable::Unsupported);
}
