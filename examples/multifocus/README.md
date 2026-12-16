# Multifocus focus stack

This example decodes all 15 original 1280×960 microscope JPEGs and attaches one configured
`motionforge::graph::MultifocusNode` to the render graph. The node estimates adjacent transforms,
finds a shared crop, uploads the original pixels, adds crop-aware GPU warps and six-level focus
fusion, then applies sharpening at 1.0. Automatic cropping is enabled with a 1.5% inward margin;
contrast enhancement is disabled.

The node performs proxy generation, registration, and crop calculation synchronously on the CPU
while attaching the graph. `MultifocusOutput::preparation_duration` reports that CPU stage;
the example separately reports total graph attachment and executor GPU time. The node does not
submit GPU work. Source resampling, focus fusion, and sharpening execute through the graph's GPU
executor.

Run with:

```sh
cargo run -p motionforge-examples --bin multifocus
```

The command writes the library output, `output/registration.csv`, and a second output from the CLI
filtergraph path. The CLI binds the 15 original stills to the existing graph node's imported
textures, so each source is submitted once through GraphSession; it does not add a separate
multifocus command or API. Both decoded outputs are checked against the independent CPU reference
by `make examples-quality`. Set `MFORGE_BIN=target/debug/mforge` when running the example directly.

The CSV includes one row per source, the final output-to-input matrix, confidence, overlap,
iterations used, and output extent. Row 1 is the reference frame with its crop map. The exact crop
dimensions depend on the estimated transforms; a representative run produces an extent near
1213×912.
