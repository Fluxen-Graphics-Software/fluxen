# MotionForge Library Examples

This directory contains source-only examples for the public `motionforge` crate. Each example
owns its source code and its input/output directories. The canonical application surfaces are
`Pipeline` for ordinary processing and `graph::RenderGraph` for multi-input or custom graph work.
Transport examples may exercise `advanced` APIs because they need explicit packet and submission
ownership; those are integration contracts, not a third recommended processing model.

- `blur/main.rs` — decode frames, process a bounded stream through the advanced session adapter,
  and encode PNG frames while the engine reuses the compiled graph automatically;
- `sobel/main.rs` — decode frames, run the unary Sobel effect through `Pipeline`, and encode PNG frames;
- `color/main.rs` — build one fused professional color grade from Levels, Exposure,
  BrightnessContrast, Gamma, WhiteBalance, LiftGammaGain, Saturation, Vibrance, and HueRotate;
- `color_management/main.rs` — convert an explicit Rec. 2020/PQ profile to an sRGB display profile;
- `post_correction/main.rs` — compose a large high-level color-correction pipeline with Levels,
  Exposure, BrightnessContrast, Gamma, WhiteBalance, LiftGammaGain, Saturation, Vibrance, Curves,
  Blur, and Sharpen;
- `custom_shader/main.rs` — define and run a custom WGSL unary effect through `Pipeline`;
- `volume/main.rs` — create a procedural 3D volume and run a custom `texture_3d` shader;
- `lut/main.rs` — load a `.cube` file and apply a 3D LUT through `Pipeline`;
- `temporal_blend/main.rs` — bind persistent history and build a temporal blend graph;
- `blend/main.rs` — decode two owned image sequences and compose them with a Photoshop-style blend mode and a generated alpha mask;
- `exr/main.rs` — write and round-trip flat, tiled, multipart, deep-scanline, and deep-tiled EXR;
- `temporal_effects/main.rs` — write temporal blend, denoise, interpolation, and rolling-shutter outputs;
- `descriptors/main.rs` — validate semantic image metadata, memory budgets, ROI selection, and tile lowering;
- `vfr/main.rs` — write exact irregular packet timestamps through the public VFR writer;
- `runtime/main.rs` — open an image sequence with `FrameRateSpec::Auto`, report progress, and
  stop cooperatively through `CancellationToken`;
- `video_pipeline/main.rs` — decode a real video file, process its frames through the advanced
  bounded session adapter, and encode a new video file through the public media API;
- `low_level_graph/main.rs` — explicitly build upload, effect, execution, and readback stages
  through the public low-level graph facade;
- `custom_processor/main.rs` — implement the public `FrameProcessor` extension point with a
  user-owned processor and pipeline;
- `blur/input/` and `sobel/input/` — tracked 640x360 example input frames;
- `color/input/` and `custom_shader/input/` — tracked 640x360 example input frames;
- `color_management/input/` — tracked HDR/profile conversion fixture;
- `post_correction/input/` — tracked post-correction source fixture;
- `volume/input/` — documents the procedural volume source;
- `lut/input/` — contains the tracked `.cube` LUT source;
- `temporal_blend/input/` — documents the current-frame and history inputs;
- `blend/input/` — documents the background and foreground layer inputs;
- `temporal_effects/input/` — documents the deterministic generated frame pair;
- `descriptors/input/` — documents the generated semantic descriptor fixture;
- `vfr/input/` — documents the generated timestamped frame fixture;
- `runtime/input/` — points at the tracked sequence used for Auto-rate streaming;
- all `output/` directories — generated output locations, ignored by Git.

The Sobel effect intentionally produces a grayscale edge map, so it is validated separately
by the algorithm and GPU tests rather than used as the visual color-preservation fixture.

Additional library-only examples cover motion estimation and stabilization, the complete warp
family, portable FFT graph construction, halo-aware tiled processing, temporal scheduling and
bounded history, and semantic image descriptors with ROIs and memory budgets. The processing
examples read their input sequences and write PNG output; metadata-only examples use generated
fixtures where no pixel transform is needed.

The temporal_blend example also demonstrates the frame scheduler and bounded history policy. The
temporal_effects example covers standalone reference operations for hosts that want to validate or
replace a GPU implementation. The VFR example is checked at packet level by the verifier rather
than by image hashes.
The optical_flare example is a real GPU sequence example: it builds a typed procedural
`LensFlare` with the current procedural element family and writes processed PNG frames.
The three boundary examples cover the complete application-facing execution levels: media
pipeline, explicit low-level graph, and custom high-level processor.

Run `make examples-quality` to execute every example and verify decoded pixel behavior. The gate
checks semantic properties such as Sobel grayscale output, custom shader inversion, temporal
first-frame identity, and optical-flare luminance gain; it does not rely on file hashes alone.
