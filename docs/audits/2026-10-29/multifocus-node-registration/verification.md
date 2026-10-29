# Multifocus node and registration verification

## Implemented contract

- `motionforge::graph::MultifocusNode` attaches through the existing `RenderGraph::attach` API.
- The node accepts owned RGBA8 `ImageBuffer`s and typed fluent settings for maximum registration
  iterations, automatic crop and inset, focus levels, sharpening, and optional contrast enhancement.
- Defaults are 200 iterations, automatic crop with 1.5% inward inset, six focus levels, sharpness
  1.0, and contrast enhancement off.
- Attachment validates inputs, performs deterministic CPU registration/crop control synchronously,
  moves original pixel vectors into graph uploads, then declares GPU affine warps, focus fusion, and
  configured post-processing. It never submits GPU work.
- `MultifocusOutput` returns the graph texture, extent, color metadata, crop values, and per-source
  output-to-input transforms with confidence, overlap, and actual iteration counts.
- `FocusStack` remains the pre-aligned low-level fusion primitive. The example still owns decode,
  graph finish/execute, readback, and image output.

## Test-first evidence

Before implementation, the facade test failed to compile because `motionforge::graph` did not yet
export `MultifocusNode` or `MultifocusOutput`. The independent 160x120 synthetic similarity test
passed against the original estimator before optimization and remains a regression guard.

Focused contracts:

```text
cargo test -p motionforge --test similarity_registration --test multifocus_facade --features wgpu
similarity_registration: 6 passed
multifocus_facade: 3 passed
```

The facade test imports MotionForge only. It checks typed configuration, returned output descriptor
and color metadata, source registration against a separately constructed known transform, affine
shader identity/parameters/workgroups, focus level, sharpen uniform, contrast shader, and graph
rollback on invalid frame count/extents.

## CPU registration performance

The release baseline benchmark used the checked-in 15 native 1280x960 JPEGs, 160x120 control
proxies, the same settings as the example, and eight workers. With five samples after the optimized
search:

| Measurement | Baseline | Optimized |
| --- | ---: | ---: |
| First adjacent pair median / p95 | 0.555 / 0.556 s (3 samples) | 0.564 / 0.567 s (5 samples) |
| Concurrent 14-pair batch median / p95 | 1.213 / 1.239 s (3 samples) | 0.634 / 0.635 s (5 samples) |

The batch improved about 1.9x in release. The first pair rejects the phase seed and falls back to
the exhaustive estimator, with effectively unchanged latency. `make examples-quality` runs the
debug example; node attachment including CPU registration and graph lowering measured 4.079s in
this run. The earlier 40.268s result was a sequential debug run and should not be compared directly
with the release benchmark.

Fast accepts use 22 refinement rounds. The configured maximum remains 200, and uncertain seed,
translation, local score, ambiguity, or overlap cases use the original exhaustive path. The
existing periodic-pattern ambiguity and low-texture tests still reject unreliable matches.

Benchmark command:

```sh
MOTIONFORGE_REGISTRATION_BENCH_SAMPLES=5 \
  cargo run --release -p motionforge-benchmarks --bin similarity_registration
```

## Verification gates

| Gate | Result |
| --- | --- |
| `cargo fmt --all -- --check` | Passed |
| `cargo clippy --workspace --all-targets --all-features -- -D warnings` | Passed |
| Focused facade and similarity tests | Passed, 9 total |
| `MOTIONFORGE_REQUIRE_GPU=1 make test-gpu-required` | Passed, 63/63, mandatory adapter, no skipped GPU tests |
| `make examples-quality` | Passed; verifier reported all registered examples |
| Native 15-frame GPU/CPU pixel oracle | Maximum channel error 5 (limit 6) |
| Detail-energy change | 5,993,493 to 10,794,056 (+80.1%) |
| Adjacent edge support | 0.920 (minimum 0.90) |
| Direct-vs-cumulative closure | 1.747px (maximum 2.0px) |
| Crop | 1208x906; within 2% of 1213x912 target |

## Visual-oracle evidence

Inspected decoded native-resolution files:

- `examples/multifocus/input/frame-001.jpg`
- `examples/multifocus/input/frame-015.jpg`
- `examples/multifocus/output/frame-001.png`
- `examples/multifocus/reference/pano_etalon.png`

The output preserves the microscope field and combines detail visible in both endpoint focus
planes. The crop contains no black/transparent borders; no new seams, obvious doubled edges,
halos, or ringing were observed. It remains softer and lower contrast than the supplied legacy
reference, consistent with the existing Laplacian focus-stack difference and the requested disabled
contrast enhancement. This behavior predates the node refactor and remains a known limitation.

## GPU registration feasibility

GPU similarity candidate scoring is plausible, and the graph can represent a transform buffer feeding
dynamic warp passes in one plan. Tight automatic crop dimensions, however, depend on those runtime
transforms before output extents are compiled. The current graph does not provide staged
readback/replanning. A future GPU path must either use a fixed output canvas (changing crop/resampling
semantics) or add an explicit staged control/execution contract. Existing GPU phase correlation
handles translation, not the full similarity search. No GPU similarity-registration speed claim is
made in this slice.

## Next API slices

Continue the same `GraphNode`/`RenderGraph::attach` user model for Object Marker and Panorama. The
Object Marker analyst recommends a bounded `ObjectMarkerNode::autosplit` semantic operation with
typed buffer/texture outputs and caller-managed `GraphSession` readback. The Panorama analyst found
that registration controls currently require a readback before exact canvas construction; a
high-level node must resolve fixed-canvas versus staged-control semantics before implementation.
