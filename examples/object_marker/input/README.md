# Object Marker input fixtures

`showcase-001.png` is a deterministic 640x360 synthetic segmentation scene generated for
MotionForge. It has no third-party source or licensing restrictions. Regenerate it with
`python3 examples/object_marker/generate_showcase.py`.

The other small PNGs are exact fixtures for threshold, morphology, distance, hole-fill, and
autosplit edge cases. Keep them small because they support pixel-level assertions and the bounded
GPU polygon tracer has a 4096-pixel limit. The executable generates `out-of-core-001.png` as a
33x17 RGB-channel fixture with a red foreground rectangle and a separate green distractor; the OOC
example selects only the red channel and crosses 8x8 source-page seams.
