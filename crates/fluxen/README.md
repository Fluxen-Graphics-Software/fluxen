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
See the [public API guide](https://github.com/Fluxen-Graphics-Software/fluxen/blob/main/docs/public-api.md)
and [repository](https://github.com/Fluxen-Graphics-Software/fluxen) for supported configurations.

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

Calling `finish` consumes the graph and produces an immutable `RenderPlan` for the low-level
executor. To let a session compile and run a graph, give it the graph before calling `finish`.

## Process a frame

Enable `wgpu` for this development version example. The session prepares the upload.
The Sobel graph turns the first two pixels of a step edge white and the last one black,
preserving each alpha value.

```rust
use fluxen::graph::{GraphSession, ProcessingSessionError, RenderGraph, SobelNode};
use fluxen::prelude::{AlphaMode, ColorMetadata, ColorSpace, Frame, ImageBuffer, Timestamp};

fn sobel_session(frame: &Frame) -> Result<GraphSession, ProcessingSessionError> {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(frame.descriptor().image)?;
    let output = graph.attach(SobelNode::new(input))?;
    GraphSession::for_frames(graph, input, output, 1)
}

fn process_first_frame() -> Result<Frame, Box<dyn std::error::Error>> {
    let color = ColorMetadata {
        color_space: ColorSpace::Srgb,
        alpha_mode: AlphaMode::Straight,
    };
    let pixels = vec![0, 0, 0, 64, 255, 255, 255, 128, 255, 255, 255, 255];
    let frame = Frame::new(ImageBuffer::rgba8(3, 1, pixels, color)?, 7, Timestamp(0.28))?;
    let mut session = sobel_session(&frame)?;
    Ok(session.process_frame(frame)?)
}
```

Keep the session and call `process_frame` again for frames with matching descriptors.
Capacity one is enough for synchronous calls. For explicit control over upload placement,
use `graph.add_upload` and `GraphSession::new`. Drain asynchronous submissions
before switching to synchronous processing. For multiple named inputs, call `submit_inputs`
with every configured binding. Use `poll_outputs_completed` for named outputs and regions.

## Documentation and examples

- [API documentation](https://docs.rs/fluxen)
- [Public API and execution guide](https://github.com/Fluxen-Graphics-Software/fluxen/blob/main/docs/public-api.md)
- [Runnable examples](https://github.com/Fluxen-Graphics-Software/fluxen/tree/main/examples)
- [Architecture and supported boundaries](https://github.com/Fluxen-Graphics-Software/fluxen/blob/main/docs/architecture.md)

Applications should depend on `fluxen`; the `fluxen-*` packages are implementation crates.
Fluxen is licensed under GPL-3.0-or-later; see the [license](https://github.com/Fluxen-Graphics-Software/fluxen/blob/main/LICENSE).
