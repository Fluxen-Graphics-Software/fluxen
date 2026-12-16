# Order-independent GPU panorama

This example deliberately shuffles nine overlapping captures before passing them to
`motionforge::graph::PanoramaNode`. The node discovers pairwise overlaps, solves source placement,
checks redundant matches, and declares weighted RGBA accumulation plus final normalization in the
same `RenderGraph`. Each source is uploaded once; the complete plan executes in one GPU submission.
Registration status and signed canvas-relative positions are read explicitly from a little-endian
storage buffer. No translation or pixel data is read between GPU stages.

The original scene positions form a complete 3×3 grid, while the caller passes this shuffled order:

```text
001, 009, 002, 007, 004, 006, 003, 008, 005
```

The checked-in 512×512 RGBA8 frames are deterministic crops from one 896×896 scene. Neighboring
captures overlap by 320 pixels (192-pixel translation), avoiding the half-frame phase-correlation
alias. Distinct corner markers and high-contrast features make exclusive regions and six seams
observable. Regenerate fixtures with `python3 examples/panorama/generate_fixture.py`.

Run with:

```sh
cargo build -p motionforge-cli
MFORGE_BIN=target/debug/mforge cargo run -p motionforge-examples --bin panorama
```

The output is `examples/panorama/output/frame-001.png`. `make examples-quality` compares decoded
output pixels with an independent weighted RGBA CPU oracle, checks four exclusive markers, and
checks all six overlap seams. The example also invokes `mforge` with the nine shuffled captures as
still inputs, composes the same graph-native Panorama operation with Sobel, and writes one frame to
`examples/panorama/cli-output/`. The verifier checks that decoded CLI result against the CPU Sobel
reference; both generated output directories are ignored.

`PanoramaNode::new(Vec<TextureId>)` accepts any runtime number of same-size RGBA8 captures, subject
to the quadratic all-pairs registration cost and graph/backend memory limits. Registration is
translation-only, with power-of-two dimensions of at least 8×8. The overlap graph must be connected;
unrelated or inconsistent inputs produce a typed status and transparent output. The caller chooses
a fixed output canvas, and every registered source must fit fully. Input alpha participates in the
weighted average. GPU storage-buffer bindings have a WebGPU guaranteed minimum limit of 128 MiB;
actual adapters may expose lower limits, and canvas and pair-matrix buffers also consume device
memory.

The lower-level `PanoramaRegistration`, `PanoramaGridAlignment`, and `PanoramaStitch` APIs remain
available for custom compositions and staged exact-union bounds. Rotation, scale, projective
alignment, exposure compensation, Graph Cut, multiband blending, parallax correction, and general
real-photo robustness are outside this translation-only slice.
