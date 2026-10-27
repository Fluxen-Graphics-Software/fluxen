# Generated scientific workflow artifacts

Run `cargo run -p motionforge-examples --bin scientific-workflow` to create:

- `metrics.json`: machine-readable segmentation, registration, tracking, and 3D contract values;
- `regions-reference.csv`: calibrated 2D region measurements;
- `tracks.csv`: stable track observations;
- `volume.csv`: calibrated 3D connected-component measurements.

This host-reference example intentionally produces tables rather than raster output. The visual
oracle does not apply; `verify-examples` checks each semantic artifact directly.
