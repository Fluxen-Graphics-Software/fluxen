# Universal Panorama Test Plan

## Added contracts

- Facade-only graph construction for 1, 2, 4, and 7 inputs. The seven-input plan checks linear
  sequence placement, one-source-per-accumulation mixed passes, storage-buffer topology, output
  metadata, and O(N) stage counts.
- Empty input rejection with graph resource/pass rollback.
- Little-endian storage-buffer diagnostics decoding with source indices above 255 and a typed
  canvas bounds failure.
- Independent CPU references for weighted RGBA accumulation and normalization across all sources.
- Required-capable seven-input GPU execution on a non-workgroup-aligned 181x179 canvas, compared
  pixel by pixel with the CPU reference. `MOTIONFORGE_REQUIRE_GPU=1` makes adapter initialization
  failure fatal.
- Required-capable ambiguous two-input GPU execution with layout-buffer and texture readbacks in
  one submission. It asserts the typed failing edge index and a fully transparent output canvas.
- Required-capable one-input GPU execution with a nonzero canvas-relative placement, explicit
  layout readback, and independent CPU pixel comparison.
- Required-capable known-translation GPU bounds failure with an actual layout-buffer source index
  and transparent texture readback.
- Transactional rejection of an `i32::MIN` canvas origin and a canvas whose scratch storage exceeds
  the 128 MiB graph storage-buffer contract.

## Red run

Command:

```text
cargo test -p motionforge --no-default-features --features wgpu --test panorama_node --no-run
```

Result: expected compile failure against the current implementation. `PanoramaNode::new`,
`PanoramaError::EmptyInputs`, and `PanoramaReadback::decode_buffer` do not exist; the current
canvas diagnostic is tile-indexed. The new runtime GPU diagnostic case also cannot compile until
the node produces its layout buffer and status decoder. These failures establish the requested
runtime-N API and storage-buffer diagnostic contract before production implementation.

The default-feature command also failed before Rust compilation in `ffmpeg-sys-next` because the
installed macOS SDK linker rejected `arm64e.x1-macos`; disabling unrelated default FFmpeg support
allowed the intended contract failures to be observed.

## Scope notes

The GPU execution case verifies output pixels and one source upload per input. Layout/status and
texture outputs are read back together through the facade-exported
`motionforge::wgpu::WgpuBackend::execute_with_output_readbacks` API. The strict run below includes
both multi-output readback and the seven-source image comparison.

## Green run after implementation became available

Command:

```text
MOTIONFORGE_REQUIRE_GPU=1 cargo test -p motionforge --no-default-features --features wgpu --test panorama_node
```

Result: 15 passed, 0 failed, 0 ignored. The required GPU run exercised the N=1 and N=7 pixel
references, ambiguous registration status, and out-of-canvas source status with transparent output.
Buffer and texture results were returned from the same facade backend submission.

## Unordered overlap-discovery extension (test-first)

- `shuffled_gpu_panorama_discovers_overlaps_without_traversal_order` passes the left, right, and
  middle crops in that order. The left/right pair overlaps by only 25%, below the required 30%,
  while each has a valid overlap with the middle crop. This is a minimal falsifying case for the
  old adjacent-only implementation: it must discover the two valid image-pair edges, recover
  placements in caller input order, and match every output channel against the independent weighted
  RGBA CPU reference. The assertion allows at most two channel levels of GPU float-rounding error.
- `disconnected_gpu_panorama_source_is_reported_and_never_fabricated_into_output` adds a blank,
  unrelated fourth source to the connected three-image scene. A disconnected input must not be
  assigned a plausible location or silently dropped: the GPU diagnostic must identify caller-order
  source index 3 with `PanoramaDiagnostics::DisconnectedSource`, and the requested canvas must
  resolve transparent. Partial placements may remain available for diagnostics, as documented by
  `PanoramaReadback`; the typed non-ready status prevents callers mistaking them for a full layout.
- Both cases are strict-capable GPU tests; `MOTIONFORGE_REQUIRE_GPU=1` makes adapter failure fatal.
  They request the layout buffer and output texture in the same execution and verify typed status
  and output pixels, not merely graph construction.
- `gpu_panorama_rejects_high_confidence_pair_with_inconsistent_sampled_overlap` starts with two
  identical textured frames, then inverts RGB only at the exact 16×16 stratified sample positions
  used by the GPU content check. A separate GPU registration readback proves phase confidence stays
  above 0.05, while the panorama must reject the only edge as disconnected and produce transparent
  output. This demonstrates that NCC rejection is exercised rather than merely inheriting an
  ambiguous phase peak.
- Pair scheduling must not materialize all pairwise FFT intermediates simultaneously. For a
  complete candidate set, each unordered pair is considered at most once (`N*(N-1)/2` candidates),
  asserted by the graph's phase-correlation cross-power pass count, and pair controls/scratch have
  bounded live residency. Keep peak scratch observable through allocation-plan tests once the
  implementation chooses its batching contract. The
  accepted design must use checked arithmetic and return a typed construction error for counts or
  scratch requirements that exceed representable graph/backend limits; it must not add a small
  undocumented fixed source-count cap. Do not assert a fixed pair budget until the implementation
  documents a deliberate cap or candidate-pruning rule.
- A deterministic unrelated-but-phase-correlated fixture would strengthen NCC rejection coverage.
  Do not gate this slice on a synthetic GPU confidence threshold until the CPU reference confirms
  stable cross-platform peak separation; retain it as a follow-up if not stable.

### Expected red result

Run with the current ordered implementation:

```text
MOTIONFORGE_REQUIRE_GPU=1 nix develop --command cargo test -p motionforge --no-default-features --features wgpu --test panorama_node shuffled_gpu_panorama_discovers_overlaps_without_traversal_order -- --nocapture
```

The expected behavioral failure is a non-ready registration status on the first left-to-right
input edge: the current node treats the first and second inputs as adjacent captures even though
they are separated by a sub-threshold overlap. The graph-count assertion also fails on the current
ordered implementation for N greater than two because it registers only N-1 pairs. The typed
disconnected-source assertion is expected not to compile until that public diagnostic is added.
