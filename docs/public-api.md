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

Use `pipeline::Pipeline` for the convenient path from an owned `ImageBuffer` to a processed
frame. `Pipeline::wgpu()` constructs the stock `WgpuPipeline`; `WgpuProcessingSession` is the
mid-level bounded streaming API, and `gpu` remains the low-level graph/executor API.

The old flat `motionforge::{Type, ...}` paths remain available while the project is pre-1.0.
New code should use the namespaces so future additions do not make wildcard imports ambiguous.
