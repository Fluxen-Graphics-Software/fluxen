# Object Marker input fixtures

`showcase-001.png` is a deterministic 640x360 synthetic segmentation scene generated for
MotionForge. It has no third-party source or licensing restrictions. Regenerate it with
`python3 examples/object_marker/generate_showcase.py`.

The other small PNGs are exact fixtures for threshold, morphology, distance, hole-fill, and
autosplit edge cases. Keep them small because they support pixel-level assertions and the bounded
GPU polygon tracer has a 4096-pixel limit.
