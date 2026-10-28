# Scalable GPU object contours

## Goal

Replace both single-invocation 4096-pixel binary and watershed-label contour tracers with one
deterministic GPU cell-edge path. It must keep topology and contour order on GPU for binary masks
and produce separate rings for each converged watershed label. CPU processing may serialize the
final records; it must not repair geometry or infer ring order.

## Evidence

The removed `object_contours.wgsl` used `@workgroup_size(1)`, sequential Moore tracing and
Douglas-Peucker simplification. In watershed-label mode, it scanned prior pixels for each label.
Increasing its extent check alone was rejected.

## Candidate selected for implementation

Use directed cell-edge half-edges with four fixed slots per pixel. A parallel pass emits exposed
edges from the binary foreground. The label variant emits exposed edges for each object label and
filters successor candidates by label. Each edge stores its deterministic successor, found from
the local 2x2 neighborhood. At a diagonal saddle, pair edges around each foreground cell,
producing separate simple cycles even when foreground cells are diagonally adjacent. This makes
the geometry unambiguous and avoids self-touching rings.

Use fixed-count ping-pong passes in `RenderGraph` to pointer-jump around each cycle and compute
its canonical edge ID, rank, and length. Compute signed integer shoelace area on the GPU. Remove
collinear points losslessly on the GPU. The final readback contains GPU-computed cycle IDs, ranks,
signed areas, and corner selection; the host adapter only groups records by cycle/rank and maps
fixed edge slots to grid-corner coordinates. For labelled contours, one ordered graph output batch
contains the edge records and the watershed label buffer; the decoder tags each GPU-computed cycle
with its source label and validates the watershed status. Both variants reject non-success edge
states and malformed/incomplete records, and return all rings, including holes. The maximum is
capped at 2,097,152 pixels by the current 128 MiB storage binding budget.

The public geometry changes from pixel-center Moore chains to pixel-cell edge coordinates. This
is a pre-1.0 migration and is documented. Binary and labelled paths return all rings, including
hole boundaries, instead of only external polygons. This implementation does not claim OpenCV
vertex parity.

## Alternatives rejected

- Raising 4096 in the current shader: retains a serial dispatch, quadratic label search, and
  oversized full-image buffers.
- Marching squares: introduces interpolation and saddle policies that do not match binary cell
  boundaries.
- Atomic append for edge compaction: output order depends on scheduling and is unsuitable for
  deterministic polygons.
- Host contour repair or sorting by geometry: violates the requirement that geometry and order
  be computed on the GPU.

## Acceptance evidence

- Independent CPU cell-edge oracle, not a port of the WGSL successor routine; all 65,536 4x4
  binary masks pass closed-cycle and foreground-area invariants.
- Strict GPU reference comparison passes for diagonal saddles, a ring with a hole, a missing
  center pixel, a solid image-border case, a checkerboard of isolated foreground cells, and a thin
  line. The oracle compares canonical cycle IDs, ranks, area, corner selection, and inactive slots.
- Strict GPU 640x360 solid-rectangle run passes in 80.756 ms on the current adapter, with
  14,745,600 bytes read back and four corners. The old 4096-pixel single-invocation tracer with
  its extent cap experimentally raised did not complete the same 640x360 probe within 30 seconds;
  it was interrupted. Thus the cap-raise alternative is rejected.
- `GpuObjectContourEdges::decode` has facade contract coverage for wrong word count, unexpected
  or missing labels, bad watershed status, a GPU failure-state marker, and duplicate ranks.
- The per-label GPU fixtures return separate rings around neighboring labels and a label with a
  one-cell hole. The 640x360 autosplit example executes mask cleanup, marker generation, watershed,
  label contours, and ordered readback of labels plus edges in one GPU session. Its two touching
  disks produce separate, label-tagged rings. The overlay generator only rasterizes the returned
  vertices for display. The old contour builder tests
  were migrated to cell-edge area/winding semantics; the old scientific pixel-center comparison
  was removed because it tested a different geometry contract and is replaced by the independent
  cell-edge CPU oracle and GPU fixture comparisons.
- Strict 1920x1080 rectangle execution completed in 501.636 ms on the same adapter. The output
  buffer/readback was 132,710,400 bytes. This proves full-HD execution and correct geometry, but
  the measured latency is not real-time throughput. At the configured maximum, the two edge
  ping-pong buffers plus count and area arrays require approximately 332 MiB of storage, before
  input and backend overhead.
- `MOTIONFORGE_REQUIRE_GPU=1 make examples-quality` passed for every registered example. The
  separate `object-marker` executable and `verify-examples` command passed with strict GPU enabled.
  Visual
  oracle inspection of `/tmp/motionforge-contour-oracle.png`, an overlay generated from the
  GPU-verified 640x360 returned rectangle corners, showed a single closed rectangular boundary
  aligned to the cell grid, consistent winding, no gaps, stray vertices, or visible seams. The
  contour API returns geometry and does not rasterize or alter source pixels, so this overlay
  reviews geometry placement rather than a raster effect. Inspection of
  `examples/object_marker/input/autosplit-001.png` and
  `examples/object_marker/output/autosplit-contours-001.png` showed two touching circular foreground
  regions colored separately and closed green/red boundaries following the returned cell edges;
  no open ends, visible gaps, unrelated strokes, or inter-label boundary leakage were observed.

The full workspace strict GPU suite and clippy pass. The remaining limitation is performance and
coverage at adversarial full-HD edge density: the 1080p evidence is a solid rectangle, and the
checkerboard GPU oracle is only 8x8. No universal artifact-free or real-time throughput claim is
made.

No throughput claim is valid until these measurements pass on the target adapter. “Artifact-free”
means all tested rings close, have deterministic order and correct cell coverage/topology, and
resource/budget failures return an explicit status; it is not a universal proof over all masks.
