# Fluxen

Fluxen is a Rust library for graph-based image and video processing. It provides a
backend-neutral render graph, GPU execution through wgpu, and optional media, scientific
imaging and ONNX integrations. The API is experimental and may change between 0.x releases.

## Installation

```toml
[dependencies]
fluxen = "0.1"
```

The default features enable the wgpu backend and FFmpeg media transport. FFmpeg and OpenEXR
integration requires native development libraries. To use the graph API without the default
backends and media dependencies:

```toml
[dependencies]
fluxen = { version = "0.1", default-features = false }
```

Enable `wgpu`, `ffmpeg`, `metal`, `scientific`, `onnx`, `ome-tiff`, or `ome-zarr` explicitly
as needed. Provider-specific ONNX features have additional platform and runtime requirements.
See the [public API guide](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/public-api.md)
and [repository](https://codeberg.org/sacrilegewastaken/fluxen) for supported configurations.

## Build a graph

```rust
use fluxen::graph::{RenderGraph, SobelNode};
use fluxen::prelude::{TextureDesc, TextureUsage};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(TextureDesc::rgba8_2d(
        640,
        480,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    ))?;
    let output = graph.attach(SobelNode::new(input))?;
    let plan = graph.finish()?;
    let _ = (output, plan);
    Ok(())
}
```

A graph declares resources and processing operations; compiling it produces an immutable
`RenderPlan`. Use `GraphSession` to manage frame execution and readback, or the graph executor
interfaces for advanced integrations. The example constructs a plan but does not submit GPU work.

## Documentation and examples

- [API documentation](https://docs.rs/fluxen)
- [Public API and execution guide](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/public-api.md)
- [Runnable examples](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/examples)
- [Architecture and supported boundaries](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/architecture.md)

Applications should depend on `fluxen`; the `fluxen-*` packages are implementation crates.
Fluxen is licensed under GPL-3.0-or-later; see the [license](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/LICENSE).
