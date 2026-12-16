# GPU object segmentation

Run `cargo run -p motionforge-examples --bin object-marker`. The example processes a checked-in
640x360 Object Marker showcase input with GPU HSL selection and writes a full-size binary mask.
The showcase image is a deterministic synthetic fixture; regenerate it with
`python3 examples/object_marker/generate_showcase.py`. It was created for MotionForge and has no
third-party source or licensing restrictions.

Small fixtures are retained for exact edge cases: Gaussian adaptive selection, elliptical dilation,
GPU hole filling, Euclidean distance, and GPU autosplit of touching disks. Both binary-mask and
watershed-label contour extraction use fixed-size halo pages, reusable `GraphSession` buffers, and
deterministic host seam stitching. The autosplit graph returns watershed labels and status; after
status validation, the example streams those labels through the bounded contour-page graph,
decodes GPU edges, colorizes the label map, and writes a two-color contour overlay.
`make examples-quality` verifies decoded mask pixels, contour area, winding, label separation,
overlay extent, and vertex count. The former pixel-center polygon API was removed in this pre-1.0
migration; see the public API guide and contour audit.

The autosplit showcase runs through RGBA8 and RGBA32Float inputs and compares every streamed
watershed label byte-for-byte before writing both visual outputs. The RGBA8 reference labels are
held in a temporary output-directory file, then retained as a generated CLI parity fixture.

The same example invokes `mforge` through `MFORGE_BIN` on the 640×360 still capture, requests the
label and contour outputs together, and writes versioned `labels.mflabel` and `contours.json`
artifacts under `output/cli-autosplit/`. The verifier checks the little-endian header, status,
dimensions, exact label data, two object IDs/center labels, and both contour ring records. This
exercises CLI artifact routing; the separate required-Metal CLI contract uses an analytical empty
mask CPU oracle for exact labels and no contours. See [CLI usage](../../docs/cli.md#object-marker).
The float path treats channel values as normalized encoded values in `[0, 1]` and uses the same
byte-scale threshold.

The example defaults to pointer-jumping component propagation; set
`MOTIONFORGE_OBJECT_MARKER_COMPONENT_SOLVER=synchronous` to select the synchronous recurrence.
Both modes use `ObjectMarkerNode::for_contour_stream` and `GraphSession` to stream labels in bounded
row bands, validate the trailing status word, and send each band through one reused GPU contour-page
session. The example keeps the RGBA display and budgeted contour stitcher state on the host; it does
not rebuild a full `u32` label array before extracting contours. Stream page ownership transfers
directly into the band assembler, avoiding a second page-sized host copy. The final contour artifact
is written only after exact byte coverage, zero status, stream completion, full band coverage, and
stitcher completion. This bounds label readback and contour-page working memory. The Object Marker
input, CCL, distance, marker, and watershed resources remain full-frame and subject to device limits;
the stitcher also retains edge records and rings under its configured budgets.

Set `MOTIONFORGE_OBJECT_MARKER_COMPONENT_SOLVER=pointer-jump` to select the default solver
explicitly. Its initial budget defaults to 64 rounds and can be changed with
`MOTIONFORGE_OBJECT_MARKER_COMPONENT_ITERATIONS`. The high-level session continues foreground and
marker CCL stages to their checked pixel-count bound before watershed consumes them. Pointer
jumping has no logarithmic worst-case work guarantee, and the configured initial chunk is not its
total round limit.

The high-level `ObjectMarkerNode` keeps its watershed propagation in bounded graph chunks and
continues those chunks through `GraphSession` until the GPU status is stable. Its
`watershed_iteration_budget` configures the initial work; it no longer acts as a total watershed
cap. Continuation adds a small status readback per chunk and can make `poll_outputs_completed`
wait for the remaining chunks on difficult masks. The low-level `add_object_watershed_to_graph`
builder still provides finite-budget execution.

The same executable also runs `GraphSession::new_object_marker_out_of_core` on a deterministic
33x17 colored fixture. `ObjectMarkerMaskSource::RedChannel` selects a red rectangle and excludes a
separate green distractor; the verifier checks every input and output pixel and the exact contour.
The source serves pages in reverse order, while the transactional sink writes row-major labels and
receives stitched rings one at a time. The example obtains all six logical quotas from
`preflight_object_marker_out_of_core`, applies those limits, coordinates admission through a shared
resource budget, and opts into logical scratch-I/O counters. It also sets an independent 16x16
watershed page shape on the 33x17 image. The output includes a colorized label PNG and contour
summary under `output/`. These are logical estimates/counters, not physical RSS, VRAM, or disk
reservation guarantees. Each run owns a unique temporary directory and removes only that directory.
