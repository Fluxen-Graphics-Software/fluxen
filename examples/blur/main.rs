#[path = "../support.rs"]
mod support;

use fluxen::graph::BlurNode;
use fluxen::io::Result;
use fluxen::{Error, GaussianBlur};

fn main() -> Result<()> {
    let blur =
        GaussianBlur::new(3, 1.2).map_err(|error| Error::InvalidArgument(error.to_string()))?;
    support::run_sequence("blur", move |graph, input| {
        support::attach(graph, BlurNode::new(input, blur))
    })
}
