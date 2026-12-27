use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use fluxen_core::{BufferDesc, BufferUsage, TextureDesc, TextureUsage};
use fluxen_gpu::{GraphError, GraphNode, Pass, PlanStep, RenderGraph, ShaderId};

struct AllocationTracker;

static TRACK_ALLOCATIONS: AtomicBool = AtomicBool::new(false);
static ALLOCATED_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: AllocationTracker = AllocationTracker;

// SAFETY: Each operation delegates to the system allocator; the counters are atomic and do not
// allocate. Tracking is enabled only around the operation under test.
unsafe impl GlobalAlloc for AllocationTracker {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_ALLOCATIONS.load(Ordering::Relaxed) {
            ALLOCATED_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: The layout is passed unchanged to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK_ALLOCATIONS.load(Ordering::Relaxed) {
            ALLOCATED_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: The layout is passed unchanged to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: The pointer and layout were produced by the system allocator.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK_ALLOCATIONS.load(Ordering::Relaxed) {
            ALLOCATED_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        // SAFETY: The pointer and layout were produced by the system allocator.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

struct NoopNode;

impl GraphNode for NoopNode {
    type Output = ();
    type Error = GraphError;

    fn attach(self, _graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        Ok(())
    }
}

struct FailingNode;

impl GraphNode for FailingNode {
    type Output = ();
    type Error = GraphError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        let texture = graph.create_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::COPY_DST | TextureUsage::SAMPLED,
        ))?;
        graph.add_upload(texture, vec![0; 4])?;
        graph.create_buffer(BufferDesc::new(16, BufferUsage::STORAGE))?;
        graph.import_history_texture(TextureDesc::rgba8_2d(
            1,
            1,
            TextureUsage::COPY_DST | TextureUsage::SAMPLED,
        ))?;
        graph.register_wgsl(ShaderId::new("motionforge.test.failed-attach"), "shader")?;
        Err(GraphError::ZeroDispatch {
            label: "forced transactional rollback".into(),
        })
    }
}

#[test]
fn attaching_a_node_does_not_copy_existing_upload_payloads() {
    const UPLOAD_BYTES: usize = 16 * 1024 * 1024;

    let mut graph = RenderGraph::new();
    let texture = graph
        .import_texture(TextureDesc::rgba8_2d(
            2048,
            2048,
            TextureUsage::COPY_DST | TextureUsage::SAMPLED,
        ))
        .unwrap();
    graph.add_upload(texture, vec![0x5a; UPLOAD_BYTES]).unwrap();

    assert!(graph.attach(FailingNode).is_err());

    ALLOCATED_BYTES.store(0, Ordering::Relaxed);
    TRACK_ALLOCATIONS.store(true, Ordering::Relaxed);
    graph.attach(NoopNode).unwrap();
    TRACK_ALLOCATIONS.store(false, Ordering::Relaxed);

    let attached_bytes = ALLOCATED_BYTES.load(Ordering::Relaxed);
    eprintln!("no-op graph attachment allocated {attached_bytes} bytes");
    assert!(
        attached_bytes < 1024 * 1024,
        "attaching an empty node allocated {attached_bytes} bytes after a {UPLOAD_BYTES}-byte upload"
    );

    let plan = graph.finish().unwrap();
    assert_eq!(plan.textures().len(), 1);
    assert!(plan.buffers().is_empty());
    assert!(plan.history_textures().is_empty());
    assert_eq!(plan.shader_sources().count(), 0);
    assert_eq!(plan.passes().len(), 1);
    assert_eq!(plan.steps().len(), 1);
    drop(plan);

    // Keep every measurement in the same test because the allocator is process-wide.
    check_upload_ownership(0);
    check_upload_ownership(4096);
}

fn check_upload_ownership(spare: usize) {
    const BYTES: usize = 4 * 1024 * 1024;
    let mut graph = RenderGraph::new();
    let texture = graph
        .import_texture(TextureDesc::rgba8_2d(1024, 1024, TextureUsage::COPY_DST))
        .unwrap();
    let buffer = graph
        .create_buffer(BufferDesc::new(BYTES as u64, BufferUsage::COPY_DST))
        .unwrap();
    let payload = |byte| {
        let mut bytes = Vec::with_capacity(BYTES + spare);
        bytes.resize(BYTES, byte);
        bytes
    };
    let pixels = payload(0x5a);
    let values = payload(0xa5);
    let original = [pixels.as_ptr(), values.as_ptr()];

    ALLOCATED_BYTES.store(0, Ordering::Relaxed);
    TRACK_ALLOCATIONS.store(true, Ordering::Relaxed);
    let image_id = graph.add_upload(texture, pixels).unwrap();
    let buffer_id = graph.add_buffer_upload(buffer, values).unwrap();
    TRACK_ALLOCATIONS.store(false, Ordering::Relaxed);
    let staged = ALLOCATED_BYTES.load(Ordering::Relaxed);
    eprintln!("staging two {BYTES}-byte uploads allocated {staged} bytes, spare={spare}");
    assert!(
        staged < BYTES,
        "staging both uploads allocated {staged} bytes, spare={spare}"
    );

    let plan = graph.finish().unwrap();
    assert_eq!(plan.pass_ids(), &[image_id, buffer_id]);
    assert_eq!(plan.steps().len(), 2);
    for (index, pass) in plan.passes().iter().enumerate() {
        let step = plan.steps().get(index).unwrap();
        assert_eq!(step.pass_id(), Some(plan.pass_ids()[index]));
        let PlanStep::Pass { pass: borrowed, .. } = step else {
            panic!("expected upload step {index}");
        };
        assert!(
            std::ptr::eq(pass, borrowed),
            "step {index} must borrow the plan's pass"
        );
        let bytes = match pass {
            Pass::Upload { texture: id, data } if index == 0 && *id == texture => data,
            Pass::BufferUpload { buffer: id, data } if index == 1 && *id == buffer => data,
            _ => panic!("unexpected upload at {index}"),
        };
        assert_eq!(bytes.len(), BYTES);
        assert_eq!(
            bytes.capacity(),
            BYTES,
            "retained spare capacity at {index}"
        );
        assert!(bytes.iter().all(|&b| b == [0x5a, 0xa5][index]));
        if spare == 0 {
            assert_eq!(
                bytes.as_ptr(),
                original[index],
                "finish discarded tight upload {index}"
            );
        }
    }
}
