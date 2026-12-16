#[path = "../support.rs"]
mod support;

use std::fs;

use fluxen::graph::Lut3dNode;
use fluxen::io::Result;
use fluxen::{Error, Lut3d, TransferFunction};

fn main() -> Result<()> {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let source = fs::read_to_string(root.join("lut/input/warm.cube"))
        .map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let lut =
        Lut3d::from_cube_str(&source).map_err(|error| Error::InvalidArgument(error.to_string()))?;
    let effect = fluxen::Lut3dEffect::new(lut)
        .with_transfer_functions(TransferFunction::Srgb, TransferFunction::Srgb);
    support::run_sequence("lut", move |graph, input| {
        support::attach(graph, Lut3dNode::from_effect(input, effect))
    })
}
