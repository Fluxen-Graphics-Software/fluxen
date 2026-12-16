# Flat EXR scalar AOV round trip

Run `cargo run -p motionforge-examples --bin aov-exr` to generate a deterministic mixed Half/Float EXR input, submit its named scalar channels as separate graph textures, copy them through `GraphSession`, and write a reconstructed EXR. The generated input/output artifacts are placed in this example's `output/` directory and are checked by `make examples-quality` after decoding them again.

Each borrowed plane is copied once into session-owned upload storage so queued GPU work can outlive the submit call. The example performs no RGBA packing, resampling, or format conversion. The Half channel is transported as `R16Float`; the Float channel is transported as `R32Float`. This scalar-only data example has no rendered image for visual review; its verifier checks decoded channel names, sample types, and values directly.
