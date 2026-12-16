#[path = "../support.rs"]
mod support;

use std::path::PathBuf;

use fluxen::graph::BlurNode;
use fluxen::io::Result;
use fluxen::{Error, GaussianBlur};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let blur =
        GaussianBlur::new(2, 1.0).map_err(|error| Error::InvalidArgument(error.to_string()))?;
    support::run_video(
        "video_pipeline",
        root.join("video_pipeline/input/source.nut"),
        root.join("video_pipeline/output/processed.nut"),
        move |graph, input| support::attach(graph, BlurNode::new(input, blur)),
    )
}
