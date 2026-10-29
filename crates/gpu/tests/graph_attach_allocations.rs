use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use motionforge_core::{BufferDesc, BufferUsage, TextureDesc, TextureUsage};
use motionforge_gpu::{GraphError, GraphNode, RenderGraph, ShaderId};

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
}
