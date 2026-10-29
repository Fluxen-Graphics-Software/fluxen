# Universal Panorama Graph API Decision

## User requirement

`PanoramaNode` must accept a runtime-sized collection of images. A four-source-only node is not a
complete application API. Registration, placement, weighted accumulation, normalization, and
stitching must be declared as GPU work in the existing `RenderGraph`; node attachment must not
submit work, read pixels back, or create a second scheduler.

## Chosen input contract

Use an ordered traversal of adjacent, overlapping captures:

```rust
let panorama = graph.attach(
    PanoramaNode::new(images)
        .canvas(canvas)
        .feather_width(48),
)?;
```

The vector order is the capture path; every image is registered against its predecessor. Pairwise
translation vectors may move horizontally, vertically, or diagonally, so a 2D sweep can be supplied
as a snake order. An unordered collection cannot communicate spatial adjacency; arbitrary
all-to-all feature matching would add O(N²) registration work and is not implied by this API.
Current registration constraints remain explicit: all images have the same RGBA8 dimensions,
dimensions are powers of two and at least 8x8, and every adjacent pair must have an unambiguous
translation with at least 30% overlap.

The caller supplies a fixed output canvas before compilation. Dynamic exact-union bounds depend on
GPU registration results. A fixed canvas makes the output descriptor available to the graph and
allows all stages to execute in one submission. Placements outside the requested canvas produce a
typed GPU diagnostic and transparent output; they are never silently clipped.

## GPU execution and resource contract

- Declare N-1 existing GPU phase-correlation/reduction graphs. Their 1x1 controls remain GPU
  resources; the host does not decode translations.
- A sequence of mixed texture/storage-buffer graph passes validates controls and writes cumulative
  source positions and global status to a GPU buffer. All image-dependent placement arithmetic
  stays on the GPU.
- Clear two GPU storage buffers for weighted RGBA sums and geometric weight sums. For each source,
  one mixed pass reads that RGBA8 image and accumulates its feather-weighted channels into the
  buffers. The implementation must normalize once after all sources; it must not progressively
  blend already normalized images, which changes weights and causes drift at three-way overlaps.
- One final mixed pass resolves the accumulators into the fixed RGBA8 output. Alpha is accumulated
  and normalized with the other channels. A failed global registration/canvas status yields a
  transparent output.
- N source images are uploaded once by the caller and remain graph resources. The node adds O(N)
  registration/placement/accumulation work, O(N) compact placement/control storage, and
  O(canvas pixels) scratch storage. There is no hard-coded four-image or sampled-texture-count
  limit in the node. Runtime memory and device buffer/texture limits remain typed backend limits.
- Status and source positions are available through an explicit buffer output/readback. No
  diagnostic readback is mandatory for the pixel result.

`MixedComputePass` is the selected bounded primitive because it accepts one sampled image plus
storage-buffer bindings with explicit access modes. This avoids binding all N images in one shader
and keeps backend format compatibility explicit. No backend/runtime change is authorized unless an
executable test demonstrates an existing contract gap.

## Compatibility

Remove the newly introduced `PanoramaNode::grid_2x2` name before release. This pre-1.0 crate has no
published compatibility constraint. Keep `PanoramaRegistration`, `PanoramaGridAlignment`,
`PanoramaStitch`, and exact-minimal-union CPU helpers as advanced staged operations. Add a migration
note from `grid_2x2([a,b,c,d])` to `PanoramaNode::new(vec![a,b,c,d])` in traversal order. The 2x2
grid fixture traverses top-left → top-right → bottom-right → bottom-left.

## Acceptance tests

- Facade-only graph construction for N=1, 2, 4, and 7. The seven-image plan proves the node is not
  limited by the existing one-pass four-sampled-source shader.
- Test-first transactional validation for empty input, invalid source, inconsistent dimensions,
  invalid registration extent, invalid canvas, and invalid feather width.
- Strict GPU N=7 execution on a deterministic overlapping 2D snake fixture and partial output
  workgroups. Compare every output pixel with an independent CPU reference that accumulates all
  weighted RGBA channels and weights, then normalizes once. Assert placement, markers, seams, and
  explicit status readback.
- Required-GPU status checks for ambiguous/low-overlap edge indices and canvas bounds. The edge
  index type and diagnostics decoder must support values greater than 255 without running 257
  expensive phase-correlation graphs.
- Record source upload bytes, submission count, graph passes as a function of N, and scratch buffer
  sizes. Expect one source upload set, one submission, no readback in the plan, and O(N) pass growth.
- Migrate the public example and verifier to the N-image node with more than four checked-in input
  frames, then run `make examples-quality` and visually inspect the output seams and borders.

## Known boundaries

The initial universal node models an ordered connected sweep, not unordered image discovery,
SIFT/RANSAC feature matching, or global loop-closure optimization. Adjacent registration errors
can accumulate as drift on long paths. Inputs are bounded by graph, adapter memory, and backend
storage limits; "arbitrary N" means no API-level four-image cap, not infinite memory. Exact union
canvas remains an explicit staged operation until the runtime has a designed replan/residency
contract.
