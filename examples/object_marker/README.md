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
