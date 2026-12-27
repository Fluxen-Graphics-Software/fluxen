# Fluxen Library Examples

This directory contains source-only examples for the public `motionforge` crate. Each example
owns its source code and its input/output directories. The canonical application surfaces are
`graph::RenderGraph` for composition and `GraphSession` for execution. Low-level backend examples
may use `fluxen::graph::Executor` explicitly.
Transport examples may exercise `advanced` APIs because they need explicit packet and submission
ownership; those are integration contracts, not a third recommended processing model.

- `blur/main.rs` — decode frames, process a bounded stream through `GraphSession`,
  and encode PNG frames while the engine reuses the compiled graph automatically;
- `sobel/main.rs` — decode frames, attach a unary Sobel node to a graph, and encode PNG frames;
- `color/main.rs` — build one fused professional color grade from Levels, Exposure,
  BrightnessContrast, Gamma, WhiteBalance, LiftGammaGain, Saturation, Vibrance, and HueRotate;
- `color_management/main.rs` — convert an explicit Rec. 2020/PQ profile to an sRGB display profile;
- `post_correction/main.rs` — compose a large high-level color-correction pipeline with Levels,
  Exposure, BrightnessContrast, Gamma, WhiteBalance, LiftGammaGain, Saturation, Vibrance, Curves,
  Blur, and Sharpen;
- `custom_shader/main.rs` — define and run a custom WGSL graph node;
- `animated_exposure/main.rs` — submit a frame-scoped Exposure snapshot per image and verify
  each PNG against the CPU oracle;
- `volume/main.rs` — create a procedural 3D volume and run a custom `texture_3d` shader;
- `lut/main.rs` — load a `.cube` file and attach a 3D LUT node;
- `temporal_blend/main.rs` — bind persistent history and build a temporal blend graph;
- `temporal_graph/main.rs` — move a bar across a 17×13 image with `TemporalBlendNode` and
  verify the seed, mixed pixels and reset after an index gap through `GraphSession`
- `blend/main.rs` — decode two owned image sequences and compose them with a Photoshop-style blend mode and a generated alpha mask;
- `shuffle/main.rs` — route RGBA channels from two synchronized image inputs through one GPU graph node and verify the decoded output pixels;
- `exr/main.rs` — write and round-trip flat, tiled, multipart, deep-scanline, and deep-tiled EXR;
- `scientific_chunked/main.rs` — open local, one-scale, uncompressed U16 OME-Zarr data without loading a full image, threshold chunks, and preserve calibration under a bounded row-major executor;
- `temporal_effects/main.rs` — write temporal blend, denoise, interpolation, and rolling-shutter outputs;
- `descriptors/main.rs` — validate semantic image metadata, memory budgets, ROI selection, and tile lowering;
- `named_planes/main.rs` — name and merge scalar graph planes, select one plane, map ordered graph outputs, and declare a copy pass; its text manifest reports graph metadata only;
- `aov_exr/main.rs` — read mixed Half/Float channels from flat EXR, submit them as independent scalar graph inputs, copy them through `GraphSession`, and reconstruct a real EXR output;
- `vfr/main.rs` — write irregular frame timestamps with the packet-level VFR writer and inspect
  encoded packet PTS;
- `runtime/main.rs` — open an image sequence with `FrameRateSpec::Auto`, report progress, and
  stop cooperatively through `CancellationToken`;
- `video_pipeline/main.rs` — decode a real video file, process its frames through `GraphSession`,
  and encode a new video file through the public media API;
- `low_level_graph/main.rs` — explicitly build a graph and execute it through the public
  `GraphSession`, including bounded submission ownership and readback;
- `morphology/main.rs` — attach one direct `MorphologyNode` for binary dilate, erode, opening,
  closing, gradient, top-hat, and black-hat transforms and write GPU outputs;
- `object_marker/main.rs` — run GPU HSL segmentation on a tracked 640x360 showcase image,
  stream RGBA8 and RGBA32Float autosplit labels with exact equality, demonstrate a red-channel
  out-of-core mask against a green distractor, exercise independent watershed page sizing and
  shared quota/scratch-I/O controls, and write transactional labels and contours;
- `multifocus/main.rs` — register and fuse the checked-in 15-frame focus stack with one
  `MultifocusNode`, then write the image and registration report;
- `panorama/main.rs` — shuffle nine overlapping captures, estimate all image-pair translations,
  solve placements, and blend them in one `PanoramaNode` graph submission;
- `gpu_storage/main.rs` — execute a texture-input/storage-buffer-output graph through
  `GraphSession`, submit two frames without recompilation, and verify ordered typed readback;
- `allocation_plan/main.rs` — inspect the neutral `RenderPlan::allocation_plan` contract,
  including transient slot reuse and external/history exclusions;
- `custom_processor/main.rs` — implement a typed custom `GraphNode` with a user-owned shader;
- `blur/input/` and `sobel/input/` — tracked 640x360 example input frames;
- `color/input/` and `custom_shader/input/` — tracked 640x360 example input frames;
- `animated_exposure/input/` — four tracked frames for per-submission Exposure values;
- `color_management/input/` — tracked HDR/profile conversion fixture;
- `post_correction/input/` — tracked post-correction source fixture;
- `object_marker/input/showcase-001.png` — tracked 640x360 deterministic segmentation scene;
- `panorama/input/` — nine tracked synthetic 512x512 RGBA8 crops from a 3×3 scene, supplied in a
  shuffled order to exercise arbitrary-order registration;
- `object_marker/input/` — tiny edge fixtures remain dedicated to GPU boundary and polygon tests;
- `volume/input/` — documents the procedural volume source;
- `lut/input/` — contains the tracked `.cube` LUT source;
- `temporal_blend/input/` — documents the current-frame and history inputs;
- `blend/input/` — documents the background and foreground layer inputs;
- `shuffle/input/` — tracked 320x180 primary and secondary RGBA images with distinct channel patterns; `generate_fixture.py` recreates them;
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
`LensFlare` with the current procedural element family and writes processed PNG frames. The
`examples-quality` gate also runs the `mforge` CLI using the checked-in static Glow scene and a
LensFlare→Sobel graph, saves both the intermediate Lens Flare and final Sobel output, and compares
their decoded pixels with the facade CPU references.
The three boundary examples cover the complete application-facing execution levels: media
transport, explicit low-level graph, and custom graph node.

Run `make examples-quality` to execute every example and verify decoded pixel behavior. The gate
checks semantic properties such as Sobel grayscale output, custom shader inversion, temporal
first-frame identity, and optical-flare luminance gain; it does not rely on file hashes alone.
