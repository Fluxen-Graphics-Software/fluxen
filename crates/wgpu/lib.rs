//! GPU rendering backend for MotionForge, built on wgpu.

use motionforge_core::{Composition, Timecode};

/// Everything needed to draw compositions on a single GPU device.
#[derive(Debug, Default)]
pub struct Renderer {
    _private: (),
}

impl Renderer {
    /// Acquires a GPU device and builds the render pipelines.
    pub fn new() -> Self {
        Self::default()
    }

    /// Renders a single frame of `composition` at `at`.
    pub fn render_frame(&mut self, composition: &Composition, at: Timecode) {
        let _ = (composition, at);
    }
}
