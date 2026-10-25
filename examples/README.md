# MotionForge Library Examples

This directory contains source-only examples for the public `motionforge` crate. Each example
owns its source code and its input/output directories:

- `blur/main.rs` — decode frames, build a GPU blur graph, read back, and encode PNG frames;
- `sobel/main.rs` — decode frames, build a GPU Sobel graph, read back, and encode PNG frames;
- `blur/input/` and `sobel/input/` — tracked 640x360 example input frames;
- `blur/output/` and `sobel/output/` — generated output locations, ignored by Git.

The Sobel effect intentionally produces a grayscale edge map, so it is validated separately
by the algorithm and GPU tests rather than used as the visual color-preservation fixture.
