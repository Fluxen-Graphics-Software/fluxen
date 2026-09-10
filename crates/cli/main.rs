//! Command line front end for MotionForge.

use motionforge::{Composition, Timecode};
use motionforge_wgpu::Renderer;

fn main() {
    motionforge_io::init().expect("FFmpeg failed to initialise");

    let composition = Composition::new();
    let mut renderer = Renderer::new();

    let at = Timecode(0.0);
    motionforge_fx::add_blur();
    renderer.render_frame(&composition, at);

    println!("motionforge {}", env!("CARGO_PKG_VERSION"));
}
