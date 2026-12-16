# MotionForge CLI

`mforge` is the host application for composing and rendering MotionForge graphs. It parses media
and graph options, lowers operations to `motionforge::graph::RenderGraph`, and reuses one
`GraphSession` for the render. The CLI does not introduce a second processing API.

Set `WGPU_BACKEND=metal` on macOS or `WGPU_BACKEND=vulkan` on a machine with Vulkan to
restrict GPU execution to that backend. A list with no recognized backend names fails when a
GPU is required.
Help, the filter catalogue, and logical `--explain` remain available without a GPU.

## Native-assisted release bundle

Run `make release-cli` and invoke `target/cli-bundle/mforge`. Keep the bundled `mforge` and
`mforge-media` together. The standard Cargo build and `make release` still build the regular
executable in `target/release`.

The bundle can render one inline Normal categorical Blend, static Lens Flare, or Panorama node
to PNG without loading FFmpeg. Inputs must be explicitly tagged `still:` RGBA8 PNGs with supported
BT.709 metadata. Blend uses two stills and a `labels:` matte. Lens Flare uses one still and accepts
an inline scene or a bounded regular scene file whose path needs no quoting. Native Panorama
accepts two to sixteen stills up to 8 MiB each both on disk and decoded, validates the GPU
layout, and can publish one PNG or a one-frame numbered PNG directory. Graph files, moving
sequences, animated PNG, other color metadata, report requests, `--overwrite`, TUI, and video use
the media runner with the original arguments. Native output uses staged no-overwrite publication. An adapter or write error on an
admitted native render is returned directly. The native PNG encoder uses fast lossless fdeflate
compression. The media runner uses lossless filtering and a low deflate level for PNG still and
sequence output. These settings reduce encode time and can increase file size.

## Quick commands

With `-i PATH`, a single unnamed source is called `in`. With multiple inputs, unnamed
sources are called `in1`, `in2`, and so on, skipping labels that were explicitly bound using
`-i LABEL=PATH`. Declaration order still determines the primary source. Prefix a relative
filename containing `=` with `./` to use it as a path.

Use the same graph runner with a shorter command for common jobs.

```sh
mforge process -i plate.png -vf 'exposure=stops=0.5,sobel' -o edges.png
mforge blend --base plate.png --foreground title.png --mask matte.png --mask-fit contain -o composite.png
mforge multifocus -i near.png -i middle.png -i far.png -o focused.png
mforge panorama -i left.png -i right.png --width 1920 --height 1080 -o panorama.png
```

`process` accepts an FFmpeg-style chain with implicit input and output. `blend` uses the base
for timing and extent, with Normal mode and full opacity by default. A new Blend uses centered
`contain` fit for its optional matte. Use `--mask-channel gray` to take coverage from the red
component of a grayscale image, or use the default `alpha` channel. In a filtergraph the same
setting is `mask-channel=gray`. Older `.mfg` files that omit `mask-fit` retain `native` fit when
loaded. Saving a masked Blend records its fit explicitly. `multifocus` accepts at least two still
captures in stack order or a single numbered pattern such as `focus-%03d.png`. A numbered stack
starts at 1 and reports gaps before decoding the captures.
`panorama` accepts still captures and requires a fixed output canvas. Run each command with
`--help` for its options. `process` and `blend` accept a numbered input pattern with `--fps`;
the default sequence rate is 25/1. Recognized still-image paths can be supplied directly.
The graph runner stages results before it publishes the destination.

To use a categorical matte, bind an existing `.mflabel` artifact as `labels:PATH` in an all-still
graph. Specify the exact unsigned 32-bit class in the Blend settings.

```sh
mforge -i plate=still:plate.png -i title=still:title.png -i matte=labels:regions.mflabel \
    --filter-complex '[plate][title][matte]blend=mode=normal:mask-channel=labels:mask-label=4294967295[out]' \
    -map '[out]' -o composite.png
```

The matte selects the nearest source label after fit and translation. Exact halfway positions
select the pixel to the right or below. Pixels outside the fitted matte contribute zero coverage,
including when class `0` is selected. MotionForge accepts successful version 1 label artifacts,
with a combined label payload size up to 64 MiB. With the `blend` command, add
`--mask regions.mflabel --mask-channel labels --mask-label 4294967295` to the two still inputs.

## Filter catalogue

Run `mforge filters` to list operations currently executable through the filtergraph. The command
does not initialize a GPU. The list includes single-image filters and still-image graph operations;
each operation's section below documents its input restrictions.

Use `mforge filters FILTER` for the filter's inputs, outputs, parameter defaults and constraints,
media limits, temporal behavior, backend path, and an executable command. Add `--format json` to
emit all records as a JSON array with the same metadata; combine it with a filter name to emit a
one-entry array. Filter names match the filtergraph spelling, such as `blur`, `object-marker`, and
`lens-flare`. Add `--all` to include known unavailable operations and see their reason codes.
A named unavailable entry gives its prerequisite in text or JSON. Graph validation reports the
same reason with the filter's position in the source.
For ONNX and scientific operations, the JSON entry also describes the separate `standalone`
command, required build `feature`, whether it was `compiled`, and its optional `runtime`
prerequisite. This information comes from the build and does not probe the installed runtime.

For encoded RGBA8 color adjustment, use `gamma=gamma=1.35`,
`saturation=amount=0.55`, or `levels=black=0.08:white=0.93:gamma=1.2`.
Gamma greater than 1 lifts midtones. Saturation 0 gives grayscale, and 1 preserves saturation.
Levels maps the input black and white points to 0 and 1 and preserves the input alpha.
Press uppercase `N` on the TUI canvas to enter a unary filter using the same syntax. Press `i`
on one of these nodes to edit its settings, then Enter to apply. The same inspector supports
White Balance (`temperature` in Kelvin and `tint`), Vibrance, Sharpen (both `amount`), and
integer Warp (`dx` and `dy`). Warp samples at the output coordinate plus the signed offset and
uses transparent black outside the input. Sharpen samples the nearest edge when its 3×3 window
extends outside the input.

## Scientific region measurements

Build the CLI with `cargo build -p motionforge-cli --features scientific` to enable CPU
region measurements.

```sh
mforge scientific regions -i mask.txt --width 17 --height 13 --connectivity 4 \
    --spacing-x-um 0.5 --spacing-y-um 0.75 -o regions.csv
```

Supply one whitespace-delimited `0` or `1` per pixel in row-major order. The dimensions must be
positive and contain at most 1,048,576 pixels. Four-connected regions are the default. Set
`--connectivity 8` to join diagonal foreground neighbors. The two spacing values optionally
calibrate the area in square micrometers. The command writes the existing region-table CSV schema
with pixel areas, centroids, exclusive upper bounds, perimeters, and circularity. It uses the CPU
and refuses to overwrite an existing destination.

## Model-bound ONNX tensors

Build with `cargo build -p motionforge-cli --features onnx` and make a compatible ONNX Runtime
available. Set `MOTIONFORGE_ONNX_RUNTIME` to its dynamic library if it needs an explicit path.

```sh
mforge onnx run --model add-relu.onnx --input input:1,1,1,4=values.f32le \
    --select sum:1,1,1,4 --select output:1,1,1,4 -o result.json
```

Supply one named input as packed little-endian finite F32 values, and declare its static
NHWC shape. Select one or more named outputs with their shapes in the requested order.
The CLI caps the combined declared input and output tensor payload at 16 MiB. ONNX Runtime
manages its own model and execution allocations. The command requires the CPU provider and
writes each output name, shape and values to a new JSON file.

## Native EXR scalar planes

```sh
mforge exr input.exr --layer beauty --channels Z,confidence --scalar-copy -o output.exr
```

This mode copies selected flat EXR channels through separate native Half or Float textures
in one graph session. It preserves the rest of the document, including supported metadata
and unselected channels. Channel selection follows the requested order inside the graph;
the written document keeps its original channel and layer order. Use a new output path.
Legacy blur and Sobel options are incompatible with scalar copy.

## Glow

```sh
mforge -i base=still:plate.png -vf 'glow=radius=9:intensity=1.5:gate=0.25:mode=screen' -o halo.png
```

Glow expands bright regions with a Gaussian halo in linear light. Its contributing inputs must be
sRGB RGBA8 with straight or opaque alpha. Radius is measured in source pixels. The optional gate
specifies the minimum linear luminance that emits a halo. Add and Screen retain the original
coverage. Press `H` to add Glow in the TUI, then `i` on the selected Glow node to edit its settings.

## Inspect a graph

Use `--dry-run` or `--explain` for a text summary. Add `--explain-format json` for first-frame input
descriptors, named outputs and the selected logical plan. The inspector reads the named sources to
obtain their actual extents, formats and nominal rates. It reports synchronization and the resolved
policy of each input. In timestamp-synchronized graphs, moving secondary inputs default to
`clear` unless overridden with `--input-policy`. It reports compute shaders, dispatch sizes,
dependencies, resource types and parameter slots before starting a GPU. For a selected masked
Blend, it reports the source and destination extents, resolved scale and origin, channel, and
sampling policy. When you supply `-o`, the inspector checks the destination bindings and reports
each path and kind in map order, including VFR Matroska. Leave out `-o` to inspect the logical plan
alone. For Object Marker, the inspector reports mixed PNG, labels, and contours mappings in
map order with their actual texture or buffer bindings. A contour mapping includes the range
of its required labels-and-status readback, even when no label artifact is requested.
Inspection leaves render destinations untouched. Use `--print-graph` for syntax-only inspection.

Use `--filter-complex-file PATH` or pass `-` to read a graph from standard input. An unversioned
file can select compact syntax with `# mforge-syntax: compact` on its first line or with
`--filter-syntax compact`. Versioned `.mfg` documents retain their canonical FFmpeg-style body.

## Render progress

Headless filtergraph renders and the `process`, `blend`, `multifocus`, `panorama`,
`object-marker`, `video` and `sequence` commands show progress when stderr is a terminal.
Use `--quiet` to suppress progress while keeping diagnostics, or `--progress json` for JSON
Lines on stderr even when it is redirected. JSON progress records carry `event`,
`schema_version`, `phase`, `completed_frames` and a nullable `total_frames`. The event name is
`render_progress` and the version is `1`. Warnings and errors can also appear on stderr.
The `complete` event follows successful publication of the media outputs.

## Render reports

Add `--report PATH` to save a headless render report in JSON. In the editor, press `R` after F5
and enter a new path. The report includes status, elapsed time, frame counts, and a SHA-256 of the
selected graph, static settings, and ordered bindings and outputs. The digest excludes media
paths, source contents, and animation tracks. The report includes the primary dimensions and
nominal source rate, selected adapter, and measured host stages when available. Logical
submission, copy, and byte counts come from completed graph batches. Unavailable measurements
are `null`. Saving preserves any file already at the chosen path.

For still graphs, `execution_readback_ms` measures host elapsed time from graph submission to
completed CPU readback. It covers upload, execution and waiting, and excludes artifact encoding.
Moving graphs leave this stage unset because their execution can overlap other host work.
Mixed Object Marker outputs include the same stage and resource observations in headless and F5
reports and in F7 JSON samples.

## Video audio

Graph video outputs copy the primary local video's audio when present. Use `--audio-input OVERLAY`
to use a named video source or `--audio none` for a silent output. The CLI preserves audio packet
bytes, aligns them to the primary video clock, and retains complete packets inside the output
interval. The destination codec/container must support the copied tracks. Partial packets at an
interval boundary are omitted. MP4 output preserves a fully skipped AAC priming packet that ends
exactly at the selected origin. The video destination is published after the muxer finishes.
Use `--audio-mix base,overlay` with an MKV destination to mix named video inputs. The first
supported format is mono signed 16-bit PCM with the same native sample rate on all selected
tracks. The mixer aligns the tracks to the primary video clock, fills gaps with silence and uses
fixed equal gain even while a track is silent. Video packets are transferred without a second
encode. The output timing must align to whole samples and milliseconds.


## Bloom

```sh
mforge -i base=still:plate.png -vf 'bloom=radius=8:threshold=0.6:knee=0.15' -o bloom.png
```

Bloom extracts bright regions with a hard or soft luminance threshold and spreads them through a
multiscale pyramid. The radius sets the scale budget. A knee of zero uses a hard threshold.
The operation adds the halo in linear light and preserves the original alpha. Like Glow, it uses
sRGB RGBA8 source images with straight or opaque alpha. Press `U` to add Bloom in the TUI and
`i` on the selected Bloom node to edit its settings.

## Exposure

Exposure is a composable unary filter with stops defaulting to zero:

```sh
mforge -i base='frames/frame-%03d.png' \
  -vf 'exposure=stops=0.5,sobel' -o 'output/frame-%03d.png'
```

Static stops are in the inclusive range `[-32, 32]`. RGB is multiplied by `2^stops`, clamped and
quantized by the RGBA8 graph output; alpha is preserved. The TUI adds Exposure with `g` and adjusts
its value with `[` and `]`.

## Still-image output

Write a one-frame graph result directly to a PNG path:

```sh
mforge -i base='still:input.png' -vf 'exposure=stops=0.5' -o result.png
```

Single-image graph output currently supports PNG only and accepts exactly one rendered frame. The
CLI publishes after encoding succeeds and refuses an existing destination by default. A video or
image sequence that produces multiple frames cannot target one `.png` file. Use a numbered pattern
such as `result-%04d.png` to write a PNG sequence.

On Linux and Apple platforms, `--overwrite` explicitly replaces regular image or video
outputs after successful rendering and encoding. It works with filtergraphs, the `process`,
`blend`, `multifocus` and `panorama` shortcuts, and the `video` and `sequence` commands.
The CLI restores earlier destinations if a later publication fails. Use local input paths
that are separate from the destinations and sidecars.

## Exposure keyframes

`--animation path.mfg.anim.json` loads a versioned sidecar. The first supported sidecar schema is
version 1 and targets a stable graph node ID plus semantic parameter ID:

```json
{
  "schema_version": 1,
  "tracks": [
    {
      "node_id": "node-000001",
      "param_id": "motionforge.exposure.stops",
      "time_domain": "presentation_time_ns",
      "interpolation": "linear",
      "keys": [
        { "time": 0, "value": 0.0 },
        { "time": 1000000000, "value": 1.0 }
      ]
    }
  ]
}
```

The other time domain is `frame_index`, with exact zero-based integer indices. Sidecar times in the
presentation domain are integer nanoseconds. `linear`, right-continuous `hold`, and `smooth`
(smoothstep) interpolation are available. Values clamp to the first and last key; exact knots return
the authored value. A one-key track is constant. Presentation-time keys may instead be authored
inline as decimal seconds or milliseconds:

```sh
mforge -i base='frames/frame-%03d.png' \
  -vf 'exposure=stops=0' \
  --keyframe 'node-000001:motionforge.exposure.stops@0s=0.0:linear' \
  --keyframe 'node-000001:motionforge.exposure.stops@2.5s=1.25:linear' \
  -o 'output/frame-%03d.png'
```

Inline declarations replace a complete matching sidecar track. They do not merge key arrays.
Duplicate or unsorted times, mixed domains, unknown nodes or parameters, unsupported schema fields,
non-finite values, and values outside the target parameter range fail validation. Exposure stops
use `[-32, 32]`; Lens Flare source X/Y use normalized `[0, 1]` coordinates. Decimal inline time is
converted directly to integer nanoseconds; scientific notation and precision finer than one
nanosecond are rejected. Keyframes use the primary input's submitted timestamp or frame index. The
graph and compiled session are reused; only an immutable scalar parameter snapshot varies per frame.

Default video and sequence output uses constant frame spacing. Repeat `-map` and `-o`
in matching order for several image or video destinations. For a moving graph, all
destinations share the primary timeline. Audio routing applies to each video; numbered
image sequences do not carry audio. The CLI stages every member of a group before publishing,
refuses an occupied destination, and rolls back members it has published if a later member
fails. Single staged outputs also refuse a destination created before publication. Atomic
publication of each staged sequence directory is supported on Linux and Apple platforms.
Other processes can observe the individual destinations as they appear.
Single video outputs use a private stage for graph renders and passthrough. Existing video
destinations are refused before decoding starts.
Ordinary numbered renders can publish into a shared directory on Unix. Put the frame placeholder
in the file name, such as `frames/frame-%04d.png`. If a frame name is occupied, the CLI leaves it
untouched and rolls back any files from the same render that it already published.
With `--overwrite`, only frames emitted by the current render can replace regular files recorded
before the render began. Unrelated files and older frames outside the rendered range are
preserved. Each mapped numbered output needs a separate final destination directory.

Use `--vfr` for exact millisecond-timed FFV1 Matroska output from a video-primary graph.
Each video destination must be an `.mkv` file. The videos preserve the primary's nonzero origin,
decoded timestamps and final video endpoint. A secondary `trim` policy can end all outputs
sooner. Numbered PNG companions retain the same frame order. Each timed video writer keeps
one pending frame and rejects missing endpoints or timestamps outside the millisecond grid.

```sh
mforge -i base=variable.mkv -filter-complex '[base]sobel[edges];[base]exposure=stops=0.5[lit]' \
    -map '[edges]' -o edges.mkv -map '[lit]' -o 'plates/frame-%03d.png' --vfr
```

The TUI can load an explicit sidecar with `mforge tui scene.mfg --animation tracks.json`; otherwise,
when a graph path is supplied, it looks for `<graph-path>.anim.json`. Press lowercase `k` on a selected
Exposure or Lens Flare node to open its key list. Lens Flare starts on source X; Left/Right switches
between X and Y. Use `a` to add, `e` to edit, and `d` to delete a key; Enter
commits an edit and Escape cancels it. Entries use `TIME=VALUE[:MODE]`, for example `0.5s=1.25:linear`,
`20ms=0.5:hold`, or `12frame=1.0:smooth`. Arrow keys select a key. Key edits share the graph's undo/redo
history. F5 renders the current in-memory tracks with the graph's stable node IDs. The Viewer
evaluates tracks in the selected output's dependencies at the decoded frame index and PTS, including
when the selected node is an unmapped intermediate output. Changing a track clears the old preview;
animated requests can reuse decoded sources. Saving writes the
graph, canvas layout, and animation sidecar as separate atomic files; a partial failure is reported
with the files that were saved.

Lens Flare animation uses the semantic parameter IDs `motionforge.lens_flare.source.x` and
`motionforge.lens_flare.source.y`. It moves the primary configured source; additional scene sources
remain static. Inline syntax follows the same stable-ID contract:

```sh
mforge -i base='frames/frame-%03d.png' \
  -filter-complex '[base]lens-flare=scene=flare.json[flare]' \
  --keyframe 'node-000001:motionforge.lens_flare.source.x@0frame=0.1:linear' \
  --keyframe 'node-000001:motionforge.lens_flare.source.x@48frame=0.9:linear' \
  --keyframe 'node-000001:motionforge.lens_flare.source.y@0frame=0.15:smooth' \
  --keyframe 'node-000001:motionforge.lens_flare.source.y@48frame=0.85:smooth' \
  -map '[flare]' -o 'output/frame-%03d.png'
```

The TUI uses the same keyframe list, entry editor, stable IDs, sidecar, and undo/redo history.
Animation is evaluated from each submitted frame descriptor through `GraphSession` snapshots; one
graph/session is reused for the sequence. Only a Lens Flare node with an X or Y track opts into
dynamic source slots. A static Lens Flare retains its static graph path.

## TUI Preview

On the graph canvas, click a cable to select its target input; selected wires are highlighted in
yellow. Press `Delete` or `Backspace` to disconnect that input, `Ctrl+Z` to undo, and `Ctrl+Y` to
redo. To reconnect it, drag a compatible output socket to the input socket. The existing `x`
shortcut also disconnects the selected cable or selected node input.
Use `Alt` plus an arrow key to pan the canvas without moving a node. Start with `mforge tui
--no-mouse` for keyboard-only use. The preview uses terminal half blocks by default. Set
`--image-protocol` to `auto`, `kitty`, `sixel`, or `iterm2` to choose a terminal image protocol.
`auto` picks from terminal environment hints and uses half blocks when the terminal is unknown.
Press uppercase `A` with a masked Blend selected to switch between alpha and grayscale coverage.

During F5 rendering, the header shows a determinate meter and percentage for a known positive frame
total. Video or otherwise unknown-length work, and zero totals, show an activity indicator without
percentage or ETA. The displayed completed count remains the observed count even if it exceeds the
initial sequence total; only the meter fill is capped. In a wide header, average `frames/s` and ETA
are approximate whole-job host estimates shown after at least one frame completes. They are hidden
in compact layouts, and ETA is omitted for unknown totals and completed runs. These values are not
GPU or per-node timings. The header uses the same render phase, cancellation, and frame snapshots as
the existing F5 worker.

Press `p` on a selected node to preview its output for the first synchronized frame. While viewing a
numbered image sequence or video, press `]` for the next frame and `[` for the previous frame.
Press uppercase `G`, enter a zero-based decoded-frame ordinal, and press Enter to go directly to
that frame. Escape cancels the prompt and keeps the current frame. A first visit decodes forward as needed.
Space plays or pauses the selected output. Playback presents frames in decoded order, paced by their
presentation timestamps and terminal rendering. When a frame takes longer to render, playback waits
for it. At the end of the input, the last frame stays visible. Manual frame navigation, ROI changes,
and graph or animation edits stop playback. Numbered image sequences currently follow the
preview's 25 fps interpretation; video previews preserve the decoder's actual frame index and PTS.
On Unix, the Viewer keeps a sequential decoder open for one self-contained local primary video
with optional explicit still-image inputs. It decodes only the missing frames when advancing and reuses recently decoded
frames when stepping back. The source cache retains up to 64 MiB of decoded pixel payload, excluding
decoder buffers and allocation overhead. For an already decoded frame outside that cache, a
single-stream local FFV1 Matroska video can seek to a verified observed keyframe and replay a bounded
suffix. The result retains its exact decoded ordinal and presentation timestamp, including for
variable-rate video. If the decoder cannot verify the seek, or the source does not support this
index, the Viewer decodes from the beginning. Detected file replacement or modification resets the
cursor; reuse requires a
canonical regular-file path and filesystem identity metadata. Numbered sequences, recognized
playlist or manifest files, and graphs with multiple moving inputs reopen their sources for each
request. Systems without the required file identity support also reopen the source per request. For timestamp-synchronized graphs,
the selected primary video's actual PTS drives secondary video sampling; lockstep moving inputs use
the same ordinal, and still inputs broadcast. Missing/out-of-range frames are reported
without replacing the last successful viewer image. Still-image primaries remain on frame 0. Preview
runs asynchronously through the same graph/session path as rendering; a completed result is
discarded if the graph, animation, selected node, ROI, quality, or requested frame changed while it was running. The
viewer reports host wall times for
input open/decode, graph construction/output binding, session setup, submit-to-completed-readback,
and output finalization when available; finalization may include auxiliary graph metadata validation
as well as texture/frame materialization. Still-image previews also show their combined render
duration. The timing display distinguishes request-to-readback (from the preview key request,
before graph-document export) from the render-worker path (inside the render worker). The terminal
viewer separately reports resize/encode worker duration when available; it excludes queue wait and
display latency. These are host observations, not GPU kernel or per-node GPU timings. Stages are not
an exact partition and must not be summed to infer request latency. Named intervals omit validation,
some input binding/orchestration, and the viewer-ready boundary. Stage samples are workload- and
host-specific; the CLI preview audit records a 1920×1080 still Sobel and 640×360 moving-sequence
Sobel observation on Apple M1 Pro with required Metal, both checked against the CPU Sobel oracle.
Those pre-cache stage observations do not establish a speedup or competitor parity. Transfer-byte and
allocation counters are unavailable at this CLI boundary. At small terminal heights, the TUI
compacts the timing summary to preserve the image area.

Press `f` in the Viewer to switch between Full and Half quality. Half uses a graph pass to reduce
one straight-alpha or opaque RGBA8 source before running Exposure and Sobel at half width and
height, rounding odd extents up. The Viewer shows the delivered quality and dimensions. The
approximation uses an alpha-weighted box filter over the encoded source bytes with clamped edges,
and preserves the source frame ordinal and presentation timestamp. The quality switch pauses
playback. Switch to Full for ROI, selected animation tracks, and other operations. Final rendering
uses the original input extent. Regional readback remains available in Full quality.

In the preview viewer, press `r` and drag over the displayed image to request an exact ROI. The
selection maps terminal cells to source pixels, accounting for the terminal half-block's two-row
aspect, and clamps to the displayed image. The Viewer header reports the source-image origin and
returned extent. Press `Esc` with an active ROI to clear it and render the full selected output
again; `Esc` without an ROI closes the preview. With one RGBA8 input, a selected Exposure chain
with at most one Sobel can run on a smaller graph texture. Sobel adds a clipped one-pixel border
to the processing rectangle. The Viewer still reports and displays the original ROI. Other
graphs use exact regional readback after full-extent execution. The source upload retains the
original extent on both paths. An eligible static PNG can reuse the exact ROI result. F5 and
headless outputs remain full-frame.

A release benchmark on Apple M1 Pro/Metal compared full readback with a 319×181 ROI on the same
640×360 Sobel graph and `GraphSession`, using five warmup pairs and 31 counterbalanced measured
pairs. The returned host payload fell from 921,600 to 230,956 bytes (74.94%). Full readback measured
0.756 ms median / 0.999 ms p95; ROI measured 0.727 ms / 0.917 ms. The paired ROI/full median ratio
was 0.9866, while its p95 was 1.1637, so this run does not establish a material latency gain. Both
paths used one submission and one GPU copy; dispatch count is not exposed. Evidence and raw samples
are recorded in the task audit. Reproduce on macOS with Metal using:

```sh
WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 python3 scripts/run_with_timeout.py \
  --timeout-seconds 1800 -- cargo run --release -p motionforge-benchmarks --bin session_roi_readback
```

For repeated TUI previews with exactly one `still:` PNG input, the TUI keeps a one-entry decoded
source cache capped at 64 MiB for encoded bytes plus the decoded frame. Each request reads the PNG
bytes and compares the full content, so replacing a file at the same path cannot reuse stale pixels.
A miss stages that exact byte snapshot and decodes it through the existing FFmpeg route; a hit reuses
the decoded input but still builds and executes a fresh graph/session and reads back the selected
output. Other formats, multi-input graphs, and sources exceeding the byte limit use the normal
decoder path. On the Apple M1 Pro/Metal release workload above, the 640×360 Sobel TUI
request-to-readback path measured 15.080 ms median without source reuse and 6.030 ms with cache hits
(31 counterbalanced pairs, 60.0% lower median). This boundary begins before graph-document export
and conversion, includes worker startup and readback, and excludes viewer resize/encode and display.
Cached and uncached output pixels and frame metadata matched exactly; the CPU Sobel oracle's maximum
byte error was 1 under the declared tolerance of 2. A separate render-worker-only matrix measured
14.367 ms versus 5.698 ms median. These are results for one fixed workload, not a library-wide speed
claim; GPU transfer-byte counters remain unavailable.

The TUI also keeps a separate result cache capped at 64 MiB of logical owned CPU pixel plus
request-key bytes and 64 entries. The byte count excludes allocator, container, and frame metadata
overhead; the entry cap bounds the number of retained frames and keys. It is eligible for one
explicit `still:` PNG input and a selected standard 2D
image output, including outputs selected from a branched graph; animated graphs are not eligible.
The cache keys each result by the selected output and its ordered upstream operations, parameters
and connections, exact quality and ROI, canonical source path, and SHA-256 of the PNG bytes read
for that request. Unrelated edits keep a selected result reusable. Changing an upstream operation
selects a new entry, and undo can reuse an earlier entry until least-recently-used eviction.
Changing the source path or bytes clears previous entries. A result hit still reads and hashes the source to prove freshness, but skips
graph/session setup, GPU submission, and readback. Misses use the normal `RenderGraph`/`GraphSession`
preview path. The source and result caches are independently bounded at 64 MiB each, for at most
128 MiB of retained CPU data. Unsupported formats, multiple inputs, animated graphs, Panorama, Multifocus and oversized
results bypass result reuse. F5 and headless renders never consult the result cache.

On the same Apple M1 Pro/Metal 640×360 Sobel request workload, the result-cache release matrix
compared exact-source-cache-only previews with result-cache hits across five warmups and 31
counterbalanced optimized release pairs. Request-to-preview-ready median was 7.559 ms versus
1.898 ms (74.9% lower); the worst paired hit was 73.3% faster. Render-worker medians were 5.691 ms
and 1.851 ms. Pixels and metadata matched exactly, the independent CPU
Sobel oracle had maximum byte error 1 (tolerance 2), and each retained result used 921,939 bytes.
Source bytes were still reread and hashed; the measured request boundary includes document export,
graph conversion, worker startup, source validation, cache lookup, and render or cache copy, while
excluding viewer resize/encode and display. This single TUI workload is not a general CLI or GPU
speedup claim; GPU transfer-byte counters remain unavailable. A separate branched A→B→A release
matrix compared a one-entry result cache with the 64-entry LRU on a 640×360 still graph containing
Exposure and Sobel branches. Across five warmup triplets and 31 counterbalanced release triplet
pairs, median request-to-preview latency was 17.484 ms for the one-entry baseline and 5.584 ms for
the LRU (68.1% lower). Every candidate triplet hit all three requests; the baseline hit its first A,
then rerendered B and A. Both outputs were checked against independent CPU references (maximum byte
error ≤2). This measures returning to cached outputs and does not characterize first-render cost
for larger graphs. The reproducible matrix log is kept in the local task audit.

## TUI Benchmark and History

Press `F7` to benchmark the current graph. Enter `warmups,samples` (default `2,10`; warmups range
from 0 to 20 and measured samples from 1 to 100), then choose the output path or paths as a format
and codec profile. Benchmark outputs are written to an isolated owner-only temporary directory
(mode `0700` on Unix) and discarded;
the chosen path is not published or overwritten. Every iteration reruns the full existing F5 worker
from the beginning, including input open/decode, graph and session preparation, execution and
readback, encoding, and staged output finalization. It creates a fresh decoder and `GraphSession`.
To benchmark a range, enter `warmups,samples,start..end`. The range is half-open and uses
zero-based primary decode ordinals. For example, `2,10,1..3` processes frames 1 and 2 on every
run. The graph sees the original ordinals and presentation timestamps. Numbered PNG output uses
a separate contiguous output clock. For video, use an `.mkv` destination profile for timed FFV1.
The last encoded interval ends at the next source timestamp or the known source end. A range
that exceeds the source or its synchronization boundary fails the sample.

The record stores the first invocation separately, then each warmup and measured sample. “First
run” does not mean a cold process, GPU, shader cache, driver, or filesystem: those caches are not
reset. The summary includes all successful measured durations, median, nearest-rank p95, and
max-minus-min spread. p95 is marked descriptive below 20 measured samples. These are host wall
times for the full worker boundary. Graph runs also include per-sample decode, graph preparation,
and encode times, along with logical submissions, texture transfers, and image byte measurements
when the runner provides them. The record includes the actual API and device name when all
successful measured samples agree. GPU timing and physical VRAM counters are unavailable.
Earlier JSON records without a measurements field remain readable.

Completed, failed, and cancelled series are saved under the user's application state directory at
`motionforge/benchmark-history/` with a retention limit of 50 records. The macOS location is
`~/Library/Application Support/motionforge/benchmark-history/`; other platforms use their standard
application state environment. Records contain opaque graph/output fingerprints and redacted input
metadata, not source paths, graph labels, or media bytes. Input identity is metadata-only (such as
file size and modification time), so changed content with identical metadata cannot be detected.
History comparison reports field-level mismatches and labels unknown identity or runtime metadata as
unknown; it does not claim verified compatibility when the backend/device is unavailable.

Press `F8` to browse history. Use `Up`/`Down` to select a record, `a` and `b` to mark two records,
and `Enter` to compare them. Press `e` to export the selected record as JSON or `c` for CSV, then
enter a new destination path. Exports include raw first-run, warmup, and measured samples plus
summary/protocol metadata; they refuse to overwrite an existing file. If a series is cancelled or a
sample fails, completed samples remain in history, the record is marked partial, and incomplete
series are not treated as successful direct comparisons. `F6` cancels the active sample and stops
the series after the runner drains submitted work.

## Object Marker

For a single still image, use the typed convenience command:

```sh
mforge object-marker -i input.png --labels labels.mflabel \
  --contours contours.json --threshold 128
```

The labels path is required. Contours are optional and disabled unless `--contours` is supplied.
The threshold is an integer from 0 through 255 and defaults to 128. The input must be one PNG,
JPEG, TIFF, BMP, or WebP image; video and numbered sequences are rejected. Labels and contours
destinations must be distinct and their parent directories must already exist. Existing files are
preserved by default. Use `--overwrite` to replace regular label and contour files through the
typed command or filtergraph. Both artifacts are validated and published transactionally after
the graph finishes.

`object-marker` is also available as a filtergraph operation for graph composition and explicit
typed-output mapping. It attaches the same GPU `ObjectMarkerNode` and uses the same runner. Image
operations may precede the node; numeric label data is an auxiliary buffer and cannot be connected
to an image-only filter or displayed in the TUI image preview. Watershed remains an internal stage
of Object Marker and is not a separate CLI filter.

The TUI can add an Object Marker node with `D`. Select the node, adjust the threshold with `[` and
`]`, and toggle contour generation with `V`. Map the labels artifact with `m` and the optional
contours artifact with `C`. The canvas shows each as a typed terminal data output; neither output
has an image cable socket. Contours cannot be disabled while their output is mapped; unmap them
first. Output labels must be unique across image ports and Object Marker data ports, including the
derived `.labels` and enabled `.contours` names. Object Marker graphs can be loaded, edited, and
saved in the TUI. The `p` preview displays only selected image outputs and reports an error for a
selected labels/contours output.

F5 asks for one destination per mapped output in graph-map order. An all-still graph with
Object Marker data can publish PNG images, `.mflabel` labels, and JSON contours from one
`RenderGraph`/`GraphSession` batch. Each prompt uses the mapped port's type. Destination paths
are supplied per run. F5 refuses occupied destinations, including existing video files.
F6 cancels publication and drains submitted GPU work. Multi-output F5
preflights destination conflicts, stages the complete output set, and rolls back its own
published members if a later publication fails. Typed Object Marker renders require still
inputs and have no Exposure keyframe support. The headless CLI accepts explicit map/output pairs:

```sh
mforge \
  -i base='still:input.png' \
  --filter-complex '[base]object-marker=threshold=128:contours=true[split]' \
  -map '[split.labels]' -o output/labels.mflabel \
  -map '[split.contours]' -o output/contours.json
```

For labels only, omit `contours=true` and the contour map/output. Contours are disabled by default
because their fixed-capacity GPU record buffer can use about 63.3 MiB at 1920×1080 before graph
intermediates. Still-graph `-map` and `-o` values are repeatable and paired in declaration order;
all selected resources are read in one `GraphSession` output batch. Object Marker data outputs
require still inputs. Mapping contours without enabling contour generation is an error.

The `.mflabel` artifact is little-endian: eight-byte `MFLABEL\0` magic, then four little-endian
`u32` fields (`schema_version=1`, width, height, validated status), followed by row-major `u32`
labels with Object Marker IDs preserved (`1` is background, IDs greater than `1` are object labels, and `u32::MAX` is a watershed boundary). The status field must be zero. The artifact contains no hidden status trailer. The optional
contour JSON has `schema_version=1`, width, height, and ordered rings retaining `cycle_id`, optional
label, `signed_area2`, and integer cell-corner vertices. Outputs are staged and validated before
publication. On Unix, if a later publication fails, the CLI rolls back files still identified as
belonging to that run. A filesystem error or an externally replaced file can prevent rollback.

This host path supports still-image autosplit output only. It does not track labels between frames,
accept moving media, or colorize labels into an image.

## Panorama

`panorama` is an N-input graph node over an unordered still-image set. State a fixed canvas and pass
every source as an explicit `still:` input. The image result can feed another operation in the same
filtergraph:

```sh
mforge \
  -i north='still:capture-01.png' \
  -i center='still:capture-02.png' \
  -i south='still:capture-03.png' \
  -filter-complex '[north][center][south]panorama=width=1600:height=900:origin-x=0:origin-y=0:feather=48[pano];[pano]sobel[edges]' \
  -map '[edges]' \
  -o 'output/frame-%03d.png'
```

This invocation runs once through the existing `RenderGraph` and `GraphSession`; its deterministic
frame envelope uses index zero and timestamp zero and does not infer a video rate. The output is a
one-frame numbered PNG sequence. The CLI reads the Panorama layout/status buffer in the same output
batch and publishes the staged sequence only when registration status is `Ready`; successful runs
report each source label and its canvas-relative placement in input order.

Sources must be same-size RGBA8 images with power-of-two dimensions of at least 8×8, and their
overlap graph must be connected. Provide a canvas large enough for the registered placements.
Registration is translation-only; rotation, scale, perspective, exposure correction, Graph Cut, and
multiband blending are not part of this node. Mixed still/moving sources, numbered-sequence Panorama
inputs, and video Panorama inputs are rejected in this slice.

In the TUI, press `P` to add Panorama, `+` to append input sockets, and `t` (or `1`–`9`) to select a
target input socket before connecting it. Input indices and their order are retained by graph-document
save/load and undo/redo.

## Multifocus

`multifocus` combines two or more registered still images into one focused result. It is a regular
N-input graph operation and can be composed with other filters:

```sh
mforge \
  -i near='still:near.png' \
  -i far='still:far.png' \
  -filter-complex '[near][far]multifocus=iterations=200:auto-crop=true:crop-inset=0.015:levels=6:sharpness=1:enhance-contrast=false[focus];[focus]sobel[edges]' \
  -map '[edges]' \
  -o 'output/frame-%03d.png'
```

Options default to `iterations=200`, `auto-crop=true`, `crop-inset=0.015`, `levels=6`,
`sharpness=1`, and `enhance-contrast=false`; canonical graph text writes every option explicitly.
Iterations and levels must be positive, crop inset must be finite and in `[0, 0.5)`, and sharpness
must be finite and in `[0, 4]`. Unknown options are errors. The current CLI adapter accepts external
still-image sources only because registration consumes owned source pixels; feeding the output of a
preceding graph node into Multifocus is not supported. The TUI adds a node with `M`, appends image
sockets with `+`, and preserves their indexed order across save/load and undo/redo.
The runnable [`examples/multifocus`](../examples/multifocus/README.md) invokes this CLI operation
with all 15 checked-in captures and verifies decoded output pixels against the CPU reference.

## Lens Flare

`lens-flare` loads a version 1 static scene and attaches the existing GPU `OpticalFlareNode` to
the graph. A scene file has ordered normalized `sources` (`x`, `y`) and ordered `elements`, each
with a stable integer `id`, a `kind`, type-specific parameters, and linear RGB `color`. Supported
kinds are `glow`, `halo`, `ring`, `streak`, `ghost`, `iris`, and `starburst`. The CLI currently
uses the effect's RGBA8 output. It accepts at most eight sources and eight elements, matching the
current GPU contract. Animation and standalone Glow/Bloom are separate capabilities.

```sh
mforge -i base='still:examples/optical_flare/input/frame-001.png' \
  --filter-complex \
  '[base]lens-flare=scene=examples/optical_flare/scene.json[flare];[flare]sobel[edges]' \
  -map '[edges]' -o 'output/lens-flare-%03d.png'
```

The scene file is validated before GPU setup. Canonical graph documents embed a normalized scene
snapshot, so editing or moving the original sidecar does not silently change an already saved graph.
The node remains composable with other graph operations. In the TUI, press `Shift+O` to add a
default Lens Flare node (`l` remains the rename shortcut) and `i` on the selected Lens Flare node
to open its scene inspector. `Tab` switches
between source and element lists; `Up`/`Down` selects rows, `Enter` enters or exits field editing,
and `Left`/`Right` adjusts the selected value. While editing, `Up`/`Down` selects a field. Press
`a` to add a source or element, `d` to delete one (the final item is retained), `t` to cycle the
selected element kind, and `Shift+Up`/`Shift+Down` to reorder it. `Esc` commits the scene edit as an
undoable graph change. RGB and integer blade/ray-count fields are editable alongside scalar
parameters; scene changes retain the graph node's stable ID through save/load.

The [`examples/optical_flare`](../examples/optical_flare/README.md) fixture exercises both raw
Lens Flare and Lens Flare→Sobel through the CLI. The example verifier decodes both outputs and
compares their pixels with the facade CPU references.

## Examples

`make examples-quality` runs the Animated Exposure example through both the library API and the
actual CLI sidecar path. It decodes both output sequences and checks each pixel against the CPU
Exposure implementation, including alpha and frame order. See
[`examples/animated_exposure`](../examples/animated_exposure/README.md).
The Panorama example also invokes the CLI with nine shuffled still captures, composes the result with
Sobel, and checks the decoded output against the CPU Sobel reference after the library panorama has
been checked against its independent weighted-stitch oracle. See
[`examples/panorama`](../examples/panorama/README.md).
