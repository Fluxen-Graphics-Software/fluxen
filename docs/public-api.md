# Public API guide

Applications depend on the `motionforge` crate only. Workspace crate names such as
`motionforge-algorithms` and `motionforge-wgpu` are implementation details and must not appear in
application, CLI, or example manifests.

The canonical imports are grouped by responsibility:

```rust
use motionforge::algorithms::GaussianBlur;
use motionforge::effects::{EffectChain, GaussianBlurEffect};
use motionforge::gpu::{Executor, RenderGraph};
use motionforge::prelude::{FrameDesc, TextureDesc, TextureUsage};
use motionforge::frame::ImageBuffer;
```

Use the focused namespaces below when a pipeline grows beyond a small example:

- `prelude` — common graph, semantic descriptor, executor, and optional stream types;
- `pipeline` — high-level effect composition, frame processing, and custom processor contracts;
- `algorithms` — reusable algorithm contracts, reference implementations, and graph builders;
- `algorithms::shaders` — checked-in WGSL sources for custom or backend-specific effects;
- `effects` — typed effect nodes, `EffectChain`, and `ShaderEffect`;
- `gpu` — neutral graph, plan, executor, IDs, capabilities, and optimization contracts;
- `color` — profiles, transfer functions, professional color controls, and color effects;
- `io` — optional FFmpeg/video transport and EXR document models;
- `wgpu` / `metal` — concrete backend construction;
- `testing` — deterministic trace backend for graph and effect contract tests.
- `frame` — media-independent CPU-owned buffers for callers that supply their own pixels.

Use `pipeline::Pipeline` for the convenient path from owned `ImageBuffer` values to processed
frames. `Pipeline::process` is the latency-oriented single-frame operation and waits for its
readback. `Pipeline::process_frames` is the throughput-oriented facade operation: the call still
blocks until its returned vector is complete, but stateless frames are submitted with bounded
GPU overlap and returned in order. Temporal chains use ordered processing automatically.
`Pipeline::wgpu()` constructs the stock `WgpuPipeline`; `WgpuProcessingSession` remains the
mid-level API when the host needs explicit polling or descriptor ownership, and `gpu` remains the
low-level graph/executor API.

The old flat `motionforge::{Type, ...}` paths remain available while the project is pre-1.0.
New code should use the namespaces so future additions do not make wildcard imports ambiguous.
