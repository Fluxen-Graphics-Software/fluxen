# Bloom

Run from the workspace root with the existing FFmpeg and GPU prerequisites.

```sh
python3 scripts/run_with_timeout.py --timeout-seconds 300 -- cargo run -p motionforge-examples --bin bloom
```

This executable generates two deterministic RGBA8 fixtures and renders each variant through the
public MotionForge facade. It uses a linear luminance threshold of 0.5 and a linear intensity
of 1.5.

| Output | Radius | Knee | What to inspect |
| --- | ---: | ---: | --- |
| `ordinary-narrow.png` | 2 | 0 | The warmer bright patch casts a short halo. The dim gray patch stays unchanged. |
| `ordinary-hard.png` | 8 | 0 | The bright patch casts a wider multiscale halo. The dim patch still emits no light. |
| `ordinary-soft.png` | 8 | 0.23 | The dim patch now shows a faint halo as it enters the soft knee. |
| `edge-soft.png` | 4 | 0.23 | The top-left cyan highlight bleeds across nearby pixels without wrapping across the image. Partial-alpha and opaque highlights emit with different strengths. |

The ordinary and odd-size edge inputs are stored alongside the results under `output/`.
Fully transparent pixels preserve their stored RGB and do not emit light. The decoded-pixel
checks run with `make examples-quality`.
