# Multifocus graph-node architecture decision

## Decision

Use `motionforge::graph::MultifocusNode` with the existing `GraphNode` and
`RenderGraph::attach` protocol. Do not add `graph.add` or another composition API.

The high-level node accepts owned `ImageBuffer` values. Its typed settings cover similarity
registration bounds and maximum refinement rounds, automatic crop policy/inset, focus-pyramid
levels, optional contrast enhancement, and sharpen amount. `attach` validates all frames, performs
the current CPU registration and crop control synchronously, then moves source bytes into graph
uploads and declares native GPU warps, focus fusion, and configured post-processing. Attachment
returns a typed output with the result texture, extent/crop, and per-frame registration diagnostics.
The synchronous CPU cost is part of the documented node contract; no GPU work is submitted during
attachment. The example still owns decoding, `finish`/execution, readback, and writing output.

Keep `FocusStack` as the lower-level operation for callers that already have aligned graph-local
textures. This node is a semantic composite operation, not a replacement for that primitive.

## GPU registration boundary

GPU similarity scoring is a promising performance direction. Existing `PhaseCorrelation` handles
translation only. A GPU similarity pass could write transform buffers which dynamic warp passes
consume in the same plan, avoiding transform readback. However, the current automatic crop computes
the output extent from those transforms before graph compilation. A tight, variable-size crop
therefore needs staged control/readback/replanning, which the current `RenderGraph`/`GraphSession`
contract does not provide. Keeping the current crop while pretending one `GraphNode::attach` can
execute GPU registration would violate the graph declaration/execution boundary.

For this slice, retain explicit CPU registration inside the semantic node and optimize/benchmark it.
Evaluate GPU scoring separately with a concrete prototype and identical accuracy gates. The API
should not claim GPU registration until that prototype resolves crop shape and passes backend tests.

## Performance direction

Release registration on the supplied 15-frame fixture measured 1.213s median / 1.239s p95 for the
baseline 14-pair batch (three samples, eight workers). The accepted phase-seeded search measured
0.634s median / 0.635s p95 (five samples, eight workers), about 1.9x faster. The first pair takes
0.564s median / 0.567s p95 because it rejects the seed and uses the exhaustive fallback. The
15-frame debug example's graph attachment, which includes CPU registration plus pass construction,
took 4.079s. The old 40.268s figure was a sequential debug run; it is not a fair release comparison.

The estimator uses phase correlation as a translation seed, checks the translation peak against a
translation-only correlation sweep, searches rotation/scale in a bounded local neighborhood, and
falls back to the original exhaustive search when seed/score/ambiguity/overlap checks are weak. The
iteration cap is unchanged: fast accepts report 22 rounds, and fallback estimates can use the
configured 200. Synthetic transform tests, ambiguity/low-texture rejection, and the complete
15-frame verifier pass. The current fast-path ambiguity screen refines the local runner-up but does
not refine every lower-scoring coarse basin; retain the exhaustive fallback on weak evidence and
continue validating difficult real scenes. Do not promise a 100x improvement without measurements.

## Ownership and errors

- `ImageBuffer` inputs are owned by the configured node until attachment.
- Validate RGBA8 format, common source extent/color interpretation, and the minimum frame count
  before adding graph resources.
- After CPU control work, move each pixel vector into the graph upload payload to avoid an extra
  full-frame copy.
- Use a typed `MultifocusError` that preserves input, registration, graph, crop, and post-processing
  failure context.
- Rely on `RenderGraph::attach` transactional rollback if lowering fails.
- Return output extent/crop and registration diagnostics alongside the graph-local output texture.

## Planned files and verification

- `crates/motionforge/algorithm_nodes.rs`, `crates/motionforge/lib.rs`: facade node, settings,
  output, errors, and graph namespace export.
- `crates/algorithms/similarity_registration.rs`: test-first CPU search optimization only after a
  reproducible release benchmark is in place.
- `crates/motionforge/tests/multifocus_facade.rs` and
  `crates/motionforge/tests/similarity_registration.rs`: contract and accuracy coverage.
- `examples/multifocus/main.rs`, `examples/verify.rs`, and example documentation: exercise the
  public node while retaining independent CPU image and alignment checks.
- `benchmarks/src/bin/similarity_registration.rs` and `benchmarks/README.md`: repeatable release
  registration benchmark on synthetic controls and the supplied proxy sequence.
- `docs/public-api.md`, `docs/status.md`, `docs/roadmap.md`, and this audit: contract and evidence.
- `docs/audits/2026-10-29/multifocus-node-registration/verification.md`: final test, benchmark,
  strict-GPU, example, and visual-oracle evidence.

Run focused tests first, then formatting/clippy, strict GPU tests, release benchmark, full
`make examples-quality`, and visual-oracle review. Record environmental skips separately from
passes.
