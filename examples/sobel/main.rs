#[path = "../support.rs"]
mod support;

use motionforge::graph::SobelNode;
use motionforge::io::Result;

fn main() -> Result<()> {
    support::run_sequence("sobel", |graph, input| {
        support::attach(graph, SobelNode::new(input))
    })
}
