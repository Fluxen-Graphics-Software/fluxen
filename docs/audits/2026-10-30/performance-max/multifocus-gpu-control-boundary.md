# Multifocus GPU registration control boundary

## Finding

The dominant Multifocus cost is the CPU similarity-registration fallback for four difficult
adjacent pairs. `attach_multifocus` currently decodes no frames itself, but it prepares 160x120
proxies, runs all adjacent registrations, composes transforms, validates confidence, and computes
the safe crop before it adds affine-warp and focus-stack passes to `RenderGraph`. The output crop
extent and the static affine parameters therefore exist before the graph is compiled.

`RenderGraph` and `RenderPlan` are static declarations. `GraphSession` executes a compiled plan and
can read outputs, but it does not currently resume graph construction from a GPU-produced control
buffer. A kernel added inside the existing registration helper would either not be used by
`MultifocusNode`, or would require a host readback before the existing fusion graph can be built.
That would be a staged control operation, not a single static graph pass.

## Architecture decision

Do not add an isolated GPU registration kernel to the current CPU helper and do not claim that
`MultifocusNode` is GPU registered. Keep the current CPU path as the correctness fallback. The
next GPU prototype must follow the graph-first model and measure the whole staged operation:

1. Build and execute a graph stage that creates/uses registration proxies and scores adjacent
   pairs on the selected GPU.
2. Read back only compact transform, confidence, overlap, and status records.
3. Apply existing CPU transform composition, confidence policy, and crop calculation to those
   records.
4. Build and execute the existing affine-warp and focus-fusion graph using the validated static
   crop and transforms.

The orchestration must be owned by the existing graph/session execution boundary or an explicit
architecture decision must explain why the executor needs a control-stage capability. Do not let a
node submit work, hide a second composition API behind `MultifocusNode`, or introduce runtime backend
dispatch in the neutral algorithm crate.

## Alternatives rejected

- **GPU scoring with full-resolution fixed-size output and no crop:** this changes the default
  automatic-crop contract and cannot replace the current default path.
- **CPU crop and transform metadata with a GPU kernel that is not connected to the graph:** this
  does not accelerate the public operation.
- **GPU score output read back inside `GraphNode::add_to_graph`:** graph construction must remain
  declarative and must not submit GPU work.
- **GPU registration plus CPU fusion as a claimed end-to-end win:** it still requires measuring
  proxy upload, dispatch, result readback, graph rebuild, fusion, and final output together.

## Prototype acceptance

- Add a failing facade/graph contract before implementation that checks all 14 adjacent-pair
  transforms, confidence/status, deterministic order, and crop bounds against an independent CPU
  registration reference on the actual 15-frame fixture.
- Implement the smallest graph/session control-stage extension without a backend dependency in
  neutral crates. The GPU stage must use the selected executor and declare all resources.
- Execute on required Metal and compare GPU control records to the CPU reference with documented
  tolerances; exercise non-aligned proxy extents and a difficult pair.
- Compare complete 15-frame `MultifocusNode` preparation, crop planning, GPU fusion, and output
  readback against the CPU registration path. Report median/p95, submissions, transfer bytes, and
  checksums or pixel error. Keep it only if complete-operation time improves materially without
  confidence/crop/output regressions.
- Run the strict workspace GPU suite, `make examples-quality`, and the visual oracle on the
  15-frame example output.

## Current result

No GPU registration implementation was added in this inspection. Existing CPU scheduling
fingerprints are stable across one/four/eight Rayon threads, and the affine coefficient reuse
candidate was rejected after paired whole-operation runs. The next meaningful speed experiment is
the staged graph control path above; it requires architecture and executor work before it can be
fairly benchmarked. Until then, report Multifocus registration as CPU-bound and avoid claiming that
its public node is GPU-accelerated.
