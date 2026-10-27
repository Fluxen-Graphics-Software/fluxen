//! Apply the complete 2D warp family and render an integer variant through a graph node.

#[path = "../support.rs"]
mod support;

use motionforge::graph::WarpNode;
use motionforge::io::Result;
use motionforge::{
    AffineWarp, BilinearTranslationWarp, ProjectiveWarp, TranslationWarp, warp_rgba8_affine,
    warp_rgba8_bilinear_translation, warp_rgba8_projective, warp_rgba8_translation,
};

fn main() -> Result<()> {
    let (width, height) = (8, 8);
    let input = gradient(width, height);
    let integer = warp_rgba8_translation(&input, width, height, TranslationWarp { dx: 1, dy: 0 })
        .expect("valid integer warp");
    let subpixel = warp_rgba8_bilinear_translation(
        &input,
        width,
        height,
        BilinearTranslationWarp { dx: 0.5, dy: 0.25 },
    )
    .expect("valid bilinear warp");
    let affine = warp_rgba8_affine(
        &input,
        width,
        height,
        AffineWarp {
            x: [1.0, 0.0, 0.5],
            y: [0.0, 1.0, 0.5],
        },
    )
    .expect("valid affine warp");
    let projective = warp_rgba8_projective(
        &input,
        width,
        height,
        ProjectiveWarp {
            matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.001, 0.0, 1.0],
        },
    )
    .expect("valid projective warp");
    println!(
        "warp outputs: integer={}, bilinear={}, affine={}, projective={} bytes",
        integer.len(),
        subpixel.len(),
        affine.len(),
        projective.len()
    );
    support::run_sequence("warp", |graph, input| {
        support::attach(
            graph,
            WarpNode::new(input, TranslationWarp { dx: 1, dy: 0 }),
        )
    })
}

fn gradient(width: u32, height: u32) -> Vec<u8> {
    (0..height)
        .flat_map(|y| (0..width).flat_map(move |x| [x as u8 * 16, y as u8 * 16, 128, 255]))
        .collect()
}
