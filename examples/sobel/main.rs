#[path = "../support.rs"]
mod support;

use fluxen::graph::SobelNode;
use fluxen::io::Result;

fn main() -> Result<()> {
    support::run_sequence("sobel", |graph, input| {
        support::attach(graph, SobelNode::new(input))
    })
}
