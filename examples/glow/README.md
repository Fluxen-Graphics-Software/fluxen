# Glow

Run from the workspace root with the existing FFmpeg and GPU prerequisites.

```sh
python3 scripts/run_with_timeout.py --timeout-seconds 300 -- cargo run -p motionforge-examples --bin glow
```

The executable creates and renders both deterministic fixtures through the public MotionForge
facade. Glow uses a 12-pixel Gaussian radius, linear intensity 1.1 and a linear luminance
minimum of 0.4.

| Fixture | Mode | What to inspect |
| --- | --- | --- |
| `ordinary` | Add | Warm light spreading beyond the opaque bright seed, while a dim swatch stays unchanged. |
| `edge` | Screen | A blue highlight at the upper-left image border, two identical warm seeds with different coverage, and transparent pixels with nonzero RGB. The odd extent exercises partial GPU workgroups. |

Generated inputs and processed PNGs appear side by side under `output/`. Their pixel checks run
with `make examples-quality`. Input alpha is preserved, so glow remains invisible in fully
transparent pixels even where neighboring pixels receive light.
