//! Command line front end for MotionForge.

use motionforge_core::{Composition, Timecode};
use motionforge_fx::EffectChain;
use motionforge_wgpu::Renderer;

fn main() {
    let composition = Composition::new();
    let mut chain = EffectChain::new();
    let mut renderer = Renderer::new();

    let at = Timecode(0.0);
    chain.evaluate(at);
    renderer.render_frame(&composition, at);

    println!("motionforge {}", env!("CARGO_PKG_VERSION"));
}
