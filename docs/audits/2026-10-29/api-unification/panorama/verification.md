# Universal Panorama graph node verification

## Test-first contract

`crates/motionforge/tests/panorama_node.rs` was added before production implementation. The first
no-run compilation failed against the old API because `PanoramaNode::new`, `PanoramaError::EmptyInputs`,
`PanoramaReadback::decode_buffer`, and the storage-buffer output were missing. A later bare Cargo
build also encountered the local Command Line Tools SDK's unsupported `arm64e.x1-macos` architecture;
using the repository Nix shell resolved the FFmpeg toolchain environment.

## Implementation

`motionforge::graph::PanoramaNode::new(Vec<TextureId>)` accepts an ordered connected capture path.
Each adjacent pair uses the existing GPU phase-correlation graph. GPU mixed passes accumulate signed
canvas-relative placements, weighted RGBA sums (including alpha), and geometric feather weights.
One final pass normalizes once into the caller-fixed canvas. There is no CPU pixel processing,
intermediate translation readback, fixed source-count cap, or N-source shader binding. Every source
image is read by one accumulation pass. One graph submission covers all registration and stitching.

The explicit layout output is a `STORAGE | COPY_SRC` buffer with a 16-byte little-endian status
header followed by N signed `(x, y)` pairs. Status and edge/source indices are u32. Registration
failure retains placements computed before the failing edge; out-of-canvas status has no valid
placements. Invalid runtime registration resolves the output to transparent pixels. Static source,
canvas, usage, and checked buffer-size validation happens before graph mutation. Canvas scratch
bindings are checked against WebGPU's 128 MiB guaranteed minimum; backend/device memory and lower
adapter-specific limits remain runtime constraints. Final clear/accumulate/resolve kernels flatten
work across 2D dispatches bounded to the WebGPU 65,535 workgroup-per-axis limit.

## Verification

- Red contract compile: `cargo test -p motionforge --no-default-features --features wgpu --test panorama_node --no-run` — expected failure before implementation due missing semantic node, error variant, and decoder API.
- `MOTIONFORGE_REQUIRE_GPU=1 nix develop --command cargo test -p motionforge --no-default-features --features wgpu --test panorama_node -- --nocapture` — passed, **15 passed, 0 failed, 0 ignored**. Executed GPU coverage includes N=1 pixel identity/placement, N=7 full-pixel CPU weighted-RGBA comparison, ambiguous registration and transparent output, source outside canvas and transparent output, plus buffer status decoding. Graph tests cover N=1/2/4/7 topology, one texture per accumulation pass, transactional empty/mismatched/unsampled/invalid-origin/registration-size rejection, 128 MiB typed storage rejection, and 3840×2160 2D dispatch metadata.
- `nix develop --command cargo check -p motionforge-examples --bin panorama` — passed, exit 0.
- Backend aliasing red test: `MOTIONFORGE_REQUIRE_GPU=1 cargo test -p motionforge-wgpu output_readback_executes_alias_plan_without_replacing_requested_texture -- --nocapture` — failed as intended before the backend change. The logical plan reported two reused slots while physical resource-handle reuse remained zero.
- `cargo test -p motionforge-wgpu output_readback_ -- --nocapture` — passed, 2 passed, 0 failed. The tests prove same-plan handle reuse, correct output pixels, and separate pinning/readback for two requested textures that share one logical allocation slot.
- Late-readback contract was added test-first. RED: `MOTIONFORGE_REQUIRE_GPU=1 cargo test -p motionforge-wgpu aliased_unrequested_texture_rejects_late_readback_but_pinned_output_remains_readable -- --nocapture` failed because the typed error did not exist. GREEN: `MOTIONFORGE_REQUIRE_GPU=1 nix develop --command cargo test -p motionforge-wgpu aliased_unrequested_texture_rejects_late_readback_but_pinned_output_remains_readable -- --nocapture` — 1 passed. Late readback of an aliased unrequested ID returns `WgpuBackendError::TransientTextureAliased`; requested/pinned output remains readable.
- Fresh `nix develop --command cargo run -p motionforge-examples --bin panorama` — passed, exit 0: nine ordered 512×512 inputs, 896×896 output, 692 graph passes, 9,437,184 source upload bytes, one submission, 88-byte layout readback, 361.908 ms in this debug run. This is not a throughput benchmark.
- The earlier `Map("readback callback was lost")` reports came from polling a completed readback ticket a second time; its consumed receiver then reported `Disconnected`. The example now skips tickets after their result becomes `Some`, and the fresh run confirms this error is gone. This was not evidence of GPU device loss or proof of memory pressure. Transient handle reuse is separately implemented for compatible planner slots; driver-level physical-memory aliasing remains unproven.
- Root's integrated all-targets run passed, including 67 `motionforge-wgpu` unit tests and the strict PanoramaNode suite. The exact integrated command/result transcript remains with the coordinator.
- The final nine-source visual review inspected `examples/panorama/output/frame-001.png` (896×896): complete 3×3 coverage, all four corner markers present, no uncovered lower-right region or undocumented center square, continuous texture and seam bars across six overlaps, and no visible gaps, doubled contours, or clipping.
- `cargo fmt --all` passed during implementation. Final `nix develop --command make examples-quality` — passed, exit 0. The verifier passed the nine ordered panorama captures against the weighted-RGBA oracle, all four exclusive corner markers, and all six seams, followed by all registered examples.

## Visual oracle

The first visual review found the seven-frame lower-right coverage gap and undocumented white square. Both fixture defects were corrected. The coordinator's final review of `examples/panorama/output/frame-001.png` confirmed full 3×3 coverage, all four corner markers, continuous texture/seam bars at all six overlaps, and no visible gaps, doubled contours, clipping, or center square.

## Resource and behavior limits

The example uses nine RGBA8 512×512 inputs and one fixed 896×896 output. The semantic plan has O(N) registration/placement/accumulation work and O(canvas pixels) scratch storage. During `execute_with_output_readbacks`, backend transient textures assigned to one compatible non-overlapping `AllocationPlan` slot share one handle unless pinned as a requested output; requested textures stay in unique handles through their copies. A late readback of an unrequested aliased ID returns `TransientTextureAliased`; late reads of pinned requested IDs remain valid. Ordinary `Executor::execute` and delayed readback do not alias within-plan resources. This is resource-handle reuse, not proven driver-memory aliasing. The node does not impose a source-count maximum, but each storage binding, output texture, total adapter memory, and phase-correlation resource limits remain finite. The registration contract is same-size power-of-two RGBA8, dimensions at least 8×8, integer translation, distinct adjacent peaks, and at least 30% pair overlap. Traversal order must connect adjacent captures; this is not unordered feature matching or global cycle optimization.
