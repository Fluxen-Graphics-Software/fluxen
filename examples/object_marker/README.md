# GPU object segmentation

Run `cargo run -p motionforge-examples --bin object-marker`. The example processes a checked-in
640x360 Object Marker showcase input with GPU HSL selection and writes a full-size binary mask.
The showcase image is a deterministic synthetic fixture; regenerate it with
`python3 examples/object_marker/generate_showcase.py`. It was created for MotionForge and has no
third-party source or licensing restrictions.

Small fixtures are retained for exact edge cases: Gaussian adaptive selection, elliptical dilation,
GPU hole filling, Euclidean distance, and GPU autosplit of touching disks. Binary masks and
watershed labels both use the scalable GPU cell-edge contour path. It returns ordered pixel-cell
corner rings, keeps each watershed label separate, and includes hole rings. The example checks
watershed status, reads the labels and edge records in one ordered graph output batch, decodes only
GPU-computed geometry, colorizes the label map, and writes a two-color contour overlay. `make
examples-quality` verifies decoded mask pixels and the contour area, winding, label separation,
overlay extent, and vertex count. The former pixel-center
polygon API was removed in this pre-1.0 migration; see the public API guide and contour audit.

The example defaults to synchronous component propagation. To exercise the opt-in pointer-jump
solver, set `MOTIONFORGE_OBJECT_MARKER_COMPONENT_SOLVER=pointer-jump`; its example budget defaults
to 64 rounds and can be set with `MOTIONFORGE_OBJECT_MARKER_COMPONENT_ITERATIONS`. Check the
returned status before using labels; an exhausted round budget is reported and does not represent
complete components.

The high-level `ObjectMarkerNode` keeps its watershed propagation in bounded graph chunks and
continues those chunks through `GraphSession` until the GPU status is stable. Its
`watershed_iteration_budget` configures the initial work; it no longer acts as a total watershed
cap. Continuation adds a small status readback per chunk and can make `poll_outputs_completed`
wait for the remaining chunks on difficult masks. The low-level `add_object_watershed_to_graph`
builder still provides finite-budget execution.
