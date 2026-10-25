# MotionForge Status

## Current state

The target architecture is fixed in `docs/architecture.md` and ADR 0001. Existing crate
boundaries and APIs are considered provisional and may be reorganized to match that baseline.
The first neutral foundation is implemented: spatial descriptors, 1D/2D/3D validation,
graph-local texture IDs, external resource imports, compute pass declarations, plan validation,
and a generic executor with one-submit batching tests. `motionforge-algorithms` now contains a
validated CPU Gaussian-blur reference, workgroup sizing, initial WGSL shader assets, and a graph
builder that emits the two blur passes. `motionforge-wgpu` now has a real headless Gaussian blur
runner with GPU readback validation against the CPU reference, plus a plan-driven
`WgpuBackend`. `motionforge-fx` now provides an object-safe heterogeneous effect chain, and the
CLI accepts `--blur` and `--sobel` GPU processing options. The wgpu backend now retires and
reuses transient textures by complete descriptor after readback and exposes a non-blocking
submission completion ticket. `motionforge-algorithms` also contains a Sobel graph primitive,
WGSL shader, and host reference implementation.
The CLI now uses typed `clap` arguments and writes processed video or image-sequence output.
Nix provides the FFmpeg development environment, and the repository has integration tests for
algorithm references, raw-frame cache streams, CLI parsing, and the public facade. Direct library
examples now live under `examples/blur/` and `examples/sobel/`; they contain source code and
input/output fixture locations only, while executable media validation belongs outside the
examples tree.

## Active slice

Move CLI readback behind the new non-blocking ticket API and define frame-slot ownership for
overlap. Then continue building temporal primitives on the same graph contract. The working
roadmap is in `docs/roadmap.md`.

## Deferred decisions

- GPU integration tests need a CI or developer machine policy for adapters and headless mode.
- The exact physical split between `motionforge-graph` and `motionforge-backend` may wait until
  the first vertical slice proves the boundary.
- Full workspace tests require the repository Nix devShell because `ffmpeg-sys-next` needs FFmpeg
  headers, libraries, and pkg-config metadata.

## Next actions

1. Move CLI readback behind `ReadbackTicket` and define frame-slot ownership for overlap.
2. Add phase-correlation and image-warp graph primitives.
3. Measure copies, submissions, allocations, and readback stalls.
4. Expand temporal effects and add benchmark/regression datasets.
