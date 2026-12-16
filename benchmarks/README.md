# MotionForge benchmark harness

Run `make bench` or `cargo run -p motionforge-benchmarks --release` inside the Nix development
shell. Set `MOTIONFORGE_BENCH_ITERATIONS` to control the measured frame count, for example:

```sh
MOTIONFORGE_BENCH_ITERATIONS=128 \
  nix develop --command cargo run -p motionforge-benchmarks --release
```

The harness emits five measurements for the same `1920x1080` RGBA8 frame and nine-effect chain:

- `graph_build` measures CPU graph construction and validation without GPU work. Its iteration
  count can be controlled with `MOTIONFORGE_BENCH_GRAPH_ITERATIONS`.
- `gpu_no_readback` reuses one validated plan and measures upload, compute, command submission,
  and completion without staging the output back to the host.
- `session_with_readback` measures the bounded streaming session, including asynchronous output
  readback and packed host pixels.
- `high_level_sync` measures one public `GraphSession::process` call at a time, including
  synchronous readback.
- `high_level` measures the public `GraphSession::process_frames` path. It automatically keeps
  several submissions in flight, like the lower-level session, while preserving the graph/session
  API.
  It uses a shorter sample count to keep the host fixture allocation bounded.

The engine automatically fuses compatible color stages and reuses the validated graph plan,
upload/readback allocations, and texture views across frames. These are regression measurements,
not portable performance claims: record the GPU, OS, build profile, and both iteration variables
with any comparison.

## Frame-scoped graph parameters

Run a paired static-versus-dynamic parameter transport pilot on the required WGPU Metal adapter:

```sh
MOTIONFORGE_PARAMETER_BENCH_WARMUPS=5 MOTIONFORGE_PARAMETER_BENCH_SAMPLES=31 \
  nix develop --command make bench-graph-parameters
```

The harness uses one compiled Exposure graph at 1x1 and 640x360. It alternates the order of
submissions with an empty snapshot and a per-frame snapshot that supplies the same declared stop
value. Every output is checked byte-for-byte against `exposure_rgba8`; frame index and timestamp
must also match. Graph/session setup is reported separately. Each sample reports CPU submit/encode
latency and end-to-end completion/readback latency, with raw samples, median, and p95. The workload
reports input/output/update byte counts. The current public session report does not expose pipeline
or allocation counters; the WGPU backend test independently confirms that changing values reuses
one cached pipeline. This is a transport-overhead pilot, not a comparison against OpenCV or Halide
and not a general effect-performance claim. Keep the GPU, OS, backend, sample count, and warmup
count with captured results.

Three release runs on Apple M1 Pro / WGPU Metal, macOS 27.0.1, wgpu 30.0.1, each with five
warmups and 31 alternating pairs, produced exact CPU-oracle output at both sizes. At 640x360,
static/dynamic end-to-end medians were 0.657/0.650 ms, 0.650/0.647 ms, and 0.653/0.653 ms;
paired dynamic-minus-static median deltas were +0.001, -0.008, and -0.001 ms. Static/dynamic
submit medians were 0.222/0.213 ms, 0.249/0.247 ms, and 0.215/0.215 ms; paired median deltas
were +0.001, +0.001, and 0.000 ms. All paired medians remain inside the
predeclared overhead limits of 0.033 ms end-to-end and 0.055–0.062 ms for CPU submit. At 1x1,
paired median deltas ranged from -0.008 to +0.005 ms end-to-end and 0 to +0.001 ms for submit;
this is a fixed-host-cost stress case. Pairwise p95 deltas were noisy (up to 0.090 ms at 640x360),
so these measurements support the predeclared median-overhead gate only; they do not establish a
tail-latency bound, speedup, or general performance parity. Each output was checked byte-for-byte,
with matching frame index and timestamp. Per-run raw samples are kept in the local ignored task
audit while it remains active.

## RGBA channel Shuffle versus OpenCV

Run the optional direct comparison from the Nix development shell:

```sh
MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal nix develop --command make bench-shuffle
```

This selects OpenCV `core::mix_channels` as the one external comparator because it directly routes
channels from multiple image arrays into an output array ([OpenCV Rust API](https://docs.rs/opencv/0.101.1/opencv/core/index.html)). The deterministic RGBA8 mapping is
`[secondary.B, primary.A, black, white]`; each sample checks every output byte exactly before its
latency is accepted. Workloads are 640x360 and 1920x1080. OpenCV uses preallocated source,
constant, and destination Mats with its optimized path enabled. MotionForge measures a warmed
`GraphSession` submission including copying both borrowed inputs into the session pool, GPU upload,
one Shuffle dispatch, asynchronous readback, and returned host pixels. Graph/session setup is timed
and reported separately. The OpenCV timing covers only the `mix_channels` call over already
resident Mats; the returned-byte copy and fixture setup are excluded. These timing boundaries are
reported separately and must not be presented as equivalent host-to-host latency.

Both paths use five warmups and 31 counterbalanced pairs. Output includes raw samples, median, p95,
adapter/backend, OpenCV version, and setup time. The comparison command builds in release mode;
Cargo compilation is outside measured execution and is not reported as steady-state time. Results
are machine-specific. A faster CPU kernel does not establish that a GPU-resident graph pipeline is
slower, and a GPU kernel-only result does not establish end-to-end parity. Compare each reported
boundary only with a matched workload and include transfer/readback costs whenever the consumer
needs host pixels.

The harness also measures a graph-resident chain, `ShuffleNode` followed by a custom RGBA8
bitwise-not `ShaderNode`, against OpenCV `mix_channels` followed by `bitwise_not`. Both operations
preserve the same channel-level semantics, and each completed sample is compared byte-for-byte
against the deterministic CPU result. OpenCV reports each preallocated host stage and a separately
measured two-stage total. MotionForge performs one submission and one final readback for the whole
two-dispatch graph; its public session result does not expose per-node GPU timings, so only the
complete path is reported. Graph construction is excluded from steady-state GPU timing and included
in the separate graph/session setup measurement.

On the 2026-11-04 Apple M1 Pro / Metal release run, the chained outputs were exact (0 differing
bytes) at both sizes. At 640x360, OpenCV shuffle / bitwise-not / two-stage total medians were
0.190 / 0.023 / 0.213 ms; MotionForge's two-dispatch upload-to-final-readback median was 1.229 ms.
At 1920x1080, those OpenCV medians were 1.696 / 0.254 / 1.952 ms; MotionForge measured 6.024 ms.
MotionForge has one final readback, while OpenCV keeps both intermediates resident in host Mats;
these are not equivalent hardware boundaries, and the data does not pass host-to-host performance
parity. It does establish exact pixel semantics for this simple composed workload and provides the
graph-resident GPU cost including the user-facing upload/readback boundary. Per-node GPU timing is
not available from the current `GraphSession` result contract.

## Blend alpha matte fit: GPU fusion and OpenCV

Run the release comparison on the required WGPU Metal adapter:

```sh
MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal nix develop --command make bench-blend-mask-fit
```

OpenCV 4.13.0 is the selected external comparator because its optimized CPU image operations can
implement the same RGBA8 Normal source-over contract with alpha-only matte sampling. The benchmark
uses `imgproc::remap` with bilinear interpolation and constant-zero borders, then vectorized
per-channel source-over operations. MotionForge measures `GraphSession` upload, GPU execution, and
readback on the Apple M1 Pro Metal backend. Both paths are checked against the independent f64
fit/bilinear oracle plus MotionForge's CPU `blend_rgba8`; every accepted output differs by at most
one byte/channel. The matched matte sizes are half the output size (320x180 for 640x360 and
960x540 for 1920x1080), with `contain` and offset `(40,-12)`. Matte alpha is the only sampled
channel. Setup is reported separately. Each run has five warmups and 31 alternating samples; raw
samples, median, and p95 are printed. Release compilation is excluded from steady-state latency.

The same harness also runs the former two-pass GPU route in a counterbalanced sequence against the
fused route. Two-pass materializes an RGBA8 masked foreground; fusion samples matte alpha inside
the Blend shader. At Full HD this removes one dispatch and 16,588,800 bytes of intermediate
write/read traffic; input uploads total 18,662,400 bytes in either path. On two Apple M1 Pro / Metal
runs, the 640x360 median across run medians was 1.577 ms for two passes and 1.233 ms fused; Full HD
was 6.916 ms and 6.690 ms. The Full HD median gain (3.3%) is below the declared 5% materiality threshold and is not
claimed as a material speedup; its p95 improved in both runs. The 640x360 gain was 22.8% across
run medians, with no p95 regression. Fused and two-pass output parity both passed. The selected
OpenCV path measured 1.529 ms at 640x360 and 12.881 ms at Full HD; this is a matched semantic
comparison, not a claim that every Blend mode has OpenCV parity. Full per-sample evidence and
commands are in the ignored local audit at
`session/audits/2026-11-05/cli-blend-mask-fit/performance.md`.

## Categorical matte versus OpenCV

Build `mforge` in release mode before running this benchmark. With OpenCV 4.13.0
available through `pkg-config`, build the CPU comparator and run on Apple Silicon:

```sh
clang++ -std=c++20 -O3 -DNDEBUG -mcpu=apple-m1 \
    benchmarks/categorical_matte_opencv.cpp -o /tmp/mforge-categorical-matte-opencv \
    $(pkg-config --cflags --libs-only-L opencv4) \
    -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -lz
python3 scripts/run_with_timeout.py --timeout-seconds 240 -- \
    python3 benchmarks/categorical_matte_pair.py \
    --opencv /tmp/mforge-categorical-matte-opencv --mforge target/release/mforge \
    --backend metal --opencv-threads 4 --warmups 5 --samples 31 --require-parity
```

To measure the native-assisted CLI bundle, run `make release-cli` and replace the `--mforge`
argument with `target/cli-bundle/mforge`, adding `--mforge-png-encoder rust-png`. The bundle
uses Rust PNG encoding with fdeflate's ultrafast lossless compression. The comparator defaults
to in-process OpenCV PNG using lossless deflate at level 1 with the UP filter. The OpenCV arm
syncs the private file before publication when the bundled Rust encoder is selected. Add
`--opencv-png-encoder ffmpeg` for the historical
raw-pipe-to-FFmpeg comparison. The harness independently decodes every output and checks its
color and pixel-dimension metadata. Encoded sizes are reported separately.

The matched case uses opaque RGBA8 Normal compositing at 1921 × 1081, a 960 × 416 typed
label matte, centered Contain with offset (17, −11), and selection of class 4294967295.
OpenCV performs exact 32-bit equality before nearest remap with integer-authored coordinates
and a zero border, then performs masked copy. The four-thread setting is a request to OpenCV.
On the macOS GCD build the system schedules parallel work dynamically. [OpenCV remap geometry](https://docs.opencv.org/4.13.0/da/d54/group__imgproc__transform.html) [OpenCV 4.13.0 parallel implementation](https://github.com/opencv/opencv/blob/4.13.0/modules/core/src/parallel.cpp)

Each measured run is a fresh file-to-file process from PNG and label decode through mask
processing, PNG encoding, and publication. The GPU path includes CLI,
device and session setup, upload, execution, and readback. The CPU path keeps optimized
OpenCV operations enabled. The benchmark separately verifies all warmup and measured PNGs
against a rational destination-space oracle with exact decoded RGBA8 equality. Fixture
generation, output verification, and compilation are outside the sample boundary.

The benchmark emits all timings in alternating order, distribution summaries, and encoded
sizes. A median paired MotionForge/OpenCV ratio above 1.05 fails the materiality gate and
returns exit 2 with `--require-parity`. Use `--cpu-only --warmups 0 --samples 1` without
the parity flag for a comparator-only correctness check.

On Apple M1 Pro with Metal and OpenCV 4.13.0, all 31 pairs matched decoded pixels exactly.
Both paths produced 78,098-byte PNGs. MotionForge measured 278.39 ms median and 286.22 ms
p95, while OpenCV measured 102.36 ms median and 108.31 ms p95. The median paired ratio was
2.723, above the 1.05 gate. Five equivalent instrumented MotionForge renders reported median
decode, graph preparation, and encode times of 86, 22, and 85 ms respectively. Full process time
also includes startup, report writing, teardown, and work outside those scopes.

The release build with explicit FFmpeg dependency features and in-process single-image PNG
encoding reduced MotionForge's median to 218.60 ms and p95 to 248.13 ms. OpenCV measured
104.22 ms median and 108.80 ms p95 in the same run. All decoded pixels and encoded file sizes
still matched. The median paired ratio was 2.105, so this configuration still missed parity.
In a separate five-run profile, native PNG encoding reduced the median encode scope to 28 ms.

Decoding the two still plates in parallel reduced MotionForge's median to 172.69 ms and p95
to 177.17 ms. OpenCV measured 103.46 ms median and 106.61 ms p95. The median paired ratio was
1.665. Every decoded frame was still exact, and the file-to-file parity gate remains open.

Skipping redundant stream discovery for eligible standalone PNG inputs reduced MotionForge's
median to 146.43 ms and p95 to 149.16 ms, with exact decoded output in all 31 pairs. OpenCV
measured 101.33 ms median and 103.70 ms p95. The paired ratio of 1.441 missed the 1.05
threshold. The equivalent instrumented runs have a median 91 ms worker time and 152.75 ms
process wall time. Those boundaries include different work, so worker time is not a cold
file-to-file comparison.

After the CLI began enforcing `WGPU_BACKEND=metal`, all 31 fresh pairs again produced exact
decoded RGBA8 and 78,098-byte PNGs. MotionForge measured 148.89 ms median and 158.42 ms p95.
OpenCV measured 102.03 ms median and 107.39 ms p95. The paired ratio of 1.459 still exceeded
the 1.05 threshold. The final release retest measured 147.77 ms median and 152.36 ms p95 for
MotionForge, with 102.19 ms median and 103.38 ms p95 for OpenCV. All outputs remained exact and
the paired ratio of 1.452 still failed the gate.

On the same host, seven instrumented samples put the host submit-to-readback scope at 15 ms
median, including upload, GPU execution, and waiting. An independent launch experiment used
matched minimal executables without rendering. The executable linked to the CLI's FFmpeg libraries
took 45.41 ms median, the complete dependency set took 51.98 ms, and `mforge --version` took
53.06 ms. These wall times are process launch measurements. The experiment does not measure
the loader or GPU kernel time directly.

In the native-assisted release bundle on the same Apple M1 Pro, all 31 measured pairs matched
decoded RGBA8 exactly. The outputs also matched in `cICP`, `cHRM`, `gAMA`, and pixel-dimension
metadata. The bundled CLI measured 81.10 ms median and 85.52 ms p95. OpenCV measured 102.81 ms
median and 104.57 ms p95. The paired ratio of 0.788 passed the 1.05 gate. The bundle wrote
75,442-byte PNGs, while OpenCV with FFmpeg wrote 78,098-byte PNGs.

With the faster in-process encoders, all 31 measured pairs again matched decoded RGBA8 and PNG
metadata exactly on the same host. The bundle measured 70.57 ms median and 75.64 ms p95, and
OpenCV measured 77.15 ms median and 80.38 ms p95. The paired ratio was 0.915, passing the 1.05
gate. The new output sizes were 162,392 bytes and 121,698 bytes respectively.

With matched file synchronization and the current fdeflate encoder, the 31 measured pairs again
matched decoded pixels and metadata exactly. MotionForge measured 158.39 ms median and 223.72 ms
p95, while OpenCV measured 174.88 ms median and 249.60 ms p95. The paired ratio was 0.881. Output
sizes were 908,805 bytes and 121,698 bytes respectively.
The integrated release repeat measured a paired ratio of 0.772 across 31 pairs with the same
exact pixel and metadata checks.
With file synchronization matched across the two in-process encoders, the latest 31-pair
categorical run measured 115.13 ms for MotionForge and 152.94 ms for OpenCV. The paired ratio
of 0.779 passed with exact pixels and metadata. Report absolute times with the selected
publication policy since sync latency varied across samples.

## Static Lens Flare versus OpenCV

Build the native-assisted release with `make release-cli`. Build the OpenCV comparator with
Clang, OpenCV 4.13.0 and zlib, then run the paired check:

```sh
clang++ -std=c++20 -O3 -DNDEBUG -mcpu=apple-m1 \
    benchmarks/lens_flare_opencv.cpp -o /tmp/mforge-lens-flare-opencv \
    $(pkg-config --cflags --libs-only-L opencv4) \
    -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -lz
python3 scripts/run_with_timeout.py --timeout-seconds 180 -- python3 benchmarks/lens_flare_pair.py \
    --opencv /tmp/mforge-lens-flare-opencv --mforge target/cli-bundle/mforge \
    --mforge-png-encoder rust-png --backend metal --warmups 5 --samples 31 --require-parity
```

The workload is a 640×360 tagged RGBA8 PNG and the checked-in static scene with one Glow element.
OpenCV evaluates separable Gaussian axes and applies saturated additive RGB while preserving alpha.
Each fresh process includes both file decodes, computation, encoding, and publication. The verifier
checks every alpha byte and PNG metadata exactly, and allows two RGB levels against an independent
scalar oracle. With the historical FFmpeg comparator encoder, the older native bundle measured
39.09 ms median against 75.50 ms across 31 pairs. With in-process OpenCV PNG and the current bundle,
the three-pair rejection pilot measured 33.50 ms against 22.31 ms, with at most one RGB level of
error for either method. The ratio of 1.443 exceeded the 1.05 gate. The workload covers one static
scene and does not measure animation or multi-element scenes.
The equivalent pilot with both processes synchronizing the private PNG before publication
measured 76.14 ms versus 59.24 ms and had a paired ratio of 1.240. It also exceeded the gate.
Across 31 follow-up pairs with the same synchronization contract, MotionForge measured
34.45 ms median and OpenCV measured 26.94 ms. Both stayed within one RGB level of the scalar
reference with exact alpha and metadata. The paired ratio of 1.288 remained above 1.05.
The specialized single-Glow kernel reduced the median paired time by 3.5% over six alternating
MotionForge build pairs, using the same native PNG encoder. The following 31 pairs against OpenCV
measured 64.91 ms median and 83.97 ms p95 for MotionForge, and 51.53 ms median and 67.31 ms p95
for OpenCV. The median paired ratio of 1.257 remained above 1.05. Both paths retained exact alpha
and metadata and stayed within one RGB level of the scalar reference.

Preparing the private PNG while retiring the completed GPU session reduced the median paired time
by 5.4% over six alternating MotionForge build pairs with exact decoded RGBA. The next 31-pair
OpenCV run used the same sync and publication checks. It measured 69.53 ms median for MotionForge
and 53.78 ms for OpenCV, with paired ratio 1.171. Both stayed within one RGB level of the scalar
oracle with exact alpha and color metadata. The integrated release repeat measured 1.167 across
31 pairs with the same pixel oracle. A separate exact direct-Metal experiment measured a 1.132
paired ratio against the existing wgpu path. The release uses wgpu.

## Nine-capture Panorama versus OpenCV

```sh
clang++ -std=c++20 -O3 -DNDEBUG -mcpu=apple-m1 -ffp-contract=off \
    benchmarks/panorama_opencv.cpp -o /tmp/mforge-panorama-opencv \
    $(pkg-config --cflags --libs-only-L opencv4) \
    -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -lz
python3 scripts/run_with_timeout.py --timeout-seconds 180 -- python3 benchmarks/panorama_pair.py \
    --opencv /tmp/mforge-panorama-opencv --mforge target/cli-bundle/mforge \
    --backend metal --warmups 5 --samples 31 --require-parity
```

Both programs independently register the nine shuffled 512×512 captures and feather them into
an 896×896 PNG. The verifier checks the recovered positions, output extent, four markers, six
seams, and canonical PNG metadata. A separate padded-canvas control modifies one capture's alpha
to verify overlap weights and transparent uncovered pixels. Both programs must reject flat and
periodic pairs and an undersized canvas before publishing an output.

The optimized OpenCV PNG path uses level 1 with the UP filter. The initial three-pair pilot
measured 906.45 ms for the CLI and 71.77 ms for OpenCV on Apple M1 Pro. Both produced the expected
opaque pixels and placements. The 12.606 ratio exceeded the 1.05 gate.

Parallelizing the existing independent full-resolution pair candidates reduced the CLI pilot
median from 907.29 ms to 416.65 ms with identical output. Applying the fast lossless PNG profile
to media outputs reduced a separate paired CLI pilot from about 412 ms to 284 ms. The latest
OpenCV check measured 288.14 ms versus 72.32 ms, with exact positions and opaque pixels in all
pairs. The ratio of 3.984 still exceeded 1.05.

The native-assisted path reduced an alternating three-pair median from 291.19 ms to 140.00 ms.
The following independent OpenCV pilot measured 204.82 ms for MotionForge and 172.20 ms for
OpenCV under different host load. Both passed the full layout, pixel, alpha, and artifact
checks. The paired ratio of 1.344 exceeded the threshold.

After pair transport fusion and batched coarse registration, the next alternating MotionForge
build comparison reduced 128.52 ms to 116.03 ms with exact pixels and layout. The following
OpenCV pilot measured 113.08 ms for MotionForge and 72.17 ms for OpenCV. The paired ratio
of 1.576 remained above 1.05. The batched GPU control records matched their unbatched counterparts
bit-for-bit on the colored synthetic test, while the larger-plan fixture retained per-pair control.

Batching full-resolution pair refinement and using the faster native PNG encoder reduced the
alternating MotionForge build comparison from 279.50 ms to 150.46 ms with exact positions and
pixels. The following 31-pair OpenCV check measured 118.46 ms median and 262.71 ms p95 for
MotionForge, and 135.45 ms median and 195.01 ms p95 for OpenCV. The median paired ratio was 0.947,
within the 1.05 gate on Apple M1 Pro with Metal and four OpenCV threads. Both outputs matched the
opaque pixel oracle exactly and were within one byte level on the padded alpha control. The PNG
sizes were 1,606,920 bytes for MotionForge and 1,016,585 bytes for OpenCV.
The integrated release repeat measured a paired ratio of 0.851 across 31 pairs and retained the
same layout, alpha, pixel, metadata and rejection controls.

## Fifteen-capture Multifocus versus OpenCV

Generate the verified reference PNG and registration report with the Multifocus example and
`make examples-quality`. The comparator never consumes either oracle. Build it with OpenCV,
FFmpeg development libraries and zlib:

```sh
clang++ -std=c++20 -O3 -DNDEBUG -mcpu=apple-m1 -ffp-contract=off \
    benchmarks/multifocus_opencv.cpp -o /tmp/mforge-multifocus-opencv \
    $(pkg-config --cflags --libs libavformat libavcodec libswscale libavutil) \
    $(pkg-config --cflags --libs-only-L opencv4) \
    -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -lz
python3 scripts/run_with_timeout.py --timeout-seconds 600 -- python3 benchmarks/multifocus_pair.py \
    --mforge target/cli-bundle/mforge --opencv /tmp/mforge-multifocus-opencv \
    --backend metal --warmups 5 --samples 31 --require-parity
```

Both commands decode the same original JPEG stack through the linked FFmpeg transport. OpenCV
independently registers neighboring captures, composes and crops the transforms, warps each
capture, and applies six-level focus fusion and sharpen. The harness checks every map against
the verified example and compares decoded RGBA and PNG metadata. The initial OpenCV result
matched the 1208×906 crop, stayed within 0.017 native pixels on the transform controls, and
differed by at most four RGB levels, with exact alpha and PNG metadata. Three measured pairs
gave 3265.23 ms median for MotionForge and 2906.96 ms for OpenCV. The paired ratio of 1.123
exceeded 1.05.
The subsequent 31-pair measurement kept that output accuracy and measured 2142.55 ms versus
2069.56 ms, with paired ratio 1.064. A bounded parallel decoder reduced the measured input stage
but did not materially reduce total time, so the default scheduling remains unchanged.

Reusing exact axis coordinates reduced the median paired time by 4.5% against the prior
MotionForge build. Visiting only supported row spans then reduced paired time by 6.6% over eight
alternating build pairs. The following independent 31-pair OpenCV run measured 3,051.71 ms median
and 4,044.17 ms p95 for MotionForge, and 2,801.89 ms median and 3,648.35 ms p95 for OpenCV.
The paired ratio of 1.084 exceeded 1.05. MotionForge matched all decoded fixture pixels exactly.
OpenCV stayed within four RGB levels and matched all alpha and metadata.

Skipping stationary duplicate refinement reduced the median paired build-to-build time by 6.5%.
The 31-pair OpenCV comparison then gave 2,768.15 ms versus 2,629.29 ms and a paired ratio of 1.0592.
Reusing exact score overlap between moving stencils reduced the paired build-to-build time by
8.9% in eight further pairs, with every decoded MotionForge result matching the verified example.
The following 31 cold OpenCV pairs met the 1.05 threshold with a median paired ratio of 0.954.
MotionForge measured 3,804.83 ms median and 4,969.16 ms p95. OpenCV measured 3,955.14 ms median
and 4,953.70 ms p95. Both pair orders met the threshold. MotionForge matched the verified example
exactly, and OpenCV stayed within four RGB levels with exact alpha and color metadata.

## Object contour baseline

Run the deterministic cell-edge contour workloads with a GPU from the Nix development shell:

```sh
MOTIONFORGE_REQUIRE_GPU=1 nix develop --command cargo run -p motionforge-benchmarks --release --bin object_contours
```

The harness reports full-frame graph construction/validation time, cold and warmed GPU submission
plus readback, decoder-only median and p95 over 31 samples of the same GPU readback, declared
dispatch count, output ring and vertex counts, fixed readback bytes, and estimated storage bytes
for a 640x360 rectangle, ring, checkerboard, island field, thin snake, and disk. It also runs the
same masks through 256x256 core pages and reports full per-image page submission/readback/stitching
median and p95, page count, readback bytes, estimated per-page GPU residency, and host edge budget. Set
`MOTIONFORGE_CONTOUR_BENCH_FULL_HD=1` to repeat those workloads at 1920x1080; this can require
substantial adapter memory and should be treated as an explicit stress run. Timings include
readback and vary by adapter; compare runs on the same machine and retain each fixture's semantic
validation alongside any performance change. On the 2026-10-31 Apple Metal release run, flat
record sorting reduced checkerboard decoder median from 24.6 ms to 5.6 ms (115,200 rings,
460,800 vertices); other fixture decoder medians remained near 0.3 ms. This local result is not a
portable GPU or end-to-end speed claim. The full-frame and paged modes have different output
contracts and should be compared as complete paths rather than shader timings alone. The compact
page wire format stores one edge mask and label per pixel, reducing the 640x360 six-page readback
from 12.58 MB to 3.15 MB and estimated per-page GPU residency from 4.79 MB to 1.65 MB. A release
Metal run measured paged median/p95 at 4.1/6.2 ms for a rectangle with a hole, 7.1/11.8 ms for
islands, 32.8/36.1 ms for a thin snake, and 145.8/148.4 ms for a checkerboard. The latter two remain
slower than the full-frame path because host stitching dominates dense and high-perimeter masks;
the page route is a bounded-memory option, not an unconditional speedup.

The current two-word wire format measured 13.2–15.9 ms warm GPU submit plus readback at 640x360
across six cases (five-sample medians). Each case reads back 7,372,800 bytes, estimates
33,177,600 bytes of contour storage, and declares 48 passes. The previous three-word format read
back 11,059,200 bytes; the current format reduces fixed contour transfer by one third without
changing ordered rings. Before/after latency ranges overlap, so the demonstrated gain is lower
transfer volume and removal of the redundant per-edge area buffer, not a portable latency claim.
These numbers are machine-specific and are not a real-time guarantee.

### Incremental full-width row-band contour path

The opt-in row-band path runs the same deterministic masks through a GPU label-producing graph,
`GraphSession`'s bounded label-buffer stream, `ObjectContourLabelBandAssembler`, the reusable GPU
contour-page graph, and `ContourEdgeStitcher`. It is separate from the existing full-label
`ObjectContourLabelPages` baseline. The label-producing graph writes the fixture's binary labels
(2 for foreground, 0 for background); this measures streamed label output and contour extraction,
not Object Marker's full CCL/watershed label-generation algorithm. The assembler uses full-width
bands of 120 core rows so both 640x360 and 1920x1080 fixtures have complete, reusable page graph
descriptors.

Run a short strict-Metal smoke case:

```sh
MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal \
MOTIONFORGE_CONTOUR_BENCH_ROW_STREAM=1 \
MOTIONFORGE_CONTOUR_BENCH_CASE=single_disk \
MOTIONFORGE_CONTOUR_BENCH_WARMUPS=0 \
MOTIONFORGE_CONTOUR_BENCH_SAMPLES=1 \
  nix develop --command cargo run -p motionforge-benchmarks --bin object_contours
```

For the full row-stream set, omit `MOTIONFORGE_CONTOUR_BENCH_CASE`; add
`MOTIONFORGE_CONTOUR_BENCH_FULL_HD=1` to include 1920x1080. `MOTIONFORGE_CONTOUR_BENCH_SAMPLES`
and `MOTIONFORGE_CONTOUR_BENCH_WARMUPS` default to seven and two. The row-stream environment
gate runs this mode instead of the all-fixture baselines. For every selected mask and dimension it
first runs the existing 256x256 `contour_paged_sequential_baseline_non_interleaved` benchmark, then
runs the row-stream case; the two paths are sequential and not interleaved to reduce cross-run
interference. The paged baseline keeps its existing fixed nine iterations (two warmups plus seven
measurements), while the row-stream sample controls apply only to the new path. On the FHD stress
case this baseline may take noticeably longer.

Output includes full-wall, label submit and label poll/readback, assembly, edge submit/readback,
and stitch median/p95 timings; label/edge page, readback, and graph submission counts; transfer
bytes; and declared page GPU, assembler host-payload, and stitcher budgets. The host-payload budget
covers the owned input page, the row band plus its seam row, and the halo-padded output page. It
excludes allocator overhead, output pages retained by consumers, and stitcher/GPU allocations. The
stitcher budget is reported separately. These measurements make no speedup or end-to-end memory
cap claim and remain device-specific.

## ONNX host-staged benchmark

Run the deterministic Add-plus-ReLU model through both the CPU provider alone and the complete
GPU-prefix/readback/provider/upload/GPU-suffix route:

```sh
MOTIONFORGE_REQUIRE_ONNX=1 MOTIONFORGE_REQUIRE_GPU=1 \
  nix develop --command cargo run -p motionforge-benchmarks --release --bin onnx_host_staged
```

The benchmark reports model load and backend initialization separately from warm processing, plus
GPU submissions, provider calls, transfer bytes, and host copy count. On the current development
GPU at 640x360, three release runs measured provider-only warm latency at 0.85–0.87 ms (ORT
inference 0.68 ms, tensor conversion 0.17 ms). Full host-staged processing measured 7.4–10.4 ms
warm median. Each frame used two GPU submissions, one CPU provider invocation, 7,372,800 bytes of
readback, 3,686,400 bytes of upload, and three host copies. Model load was 48–124 ms and backend
initialization 23–34 ms. These are device-specific results for the synthetic Add-plus-ReLU model,
not general ONNX performance claims. Strict environment variables make unavailable ORT/GPU
prerequisites fail rather than silently skip.

The model-bound `InferenceOpBuilder` path was profiled separately to isolate host tensor
preparation. On the same deterministic 640x360 Add-plus-ReLU workload, a matched old-code/new-code
run reduced provider-call median from 0.423 ms to 0.331 ms and conversion median from 127 us to
below 1 us at the benchmark's displayed precision. Temporary input materialization fell from
3,686,400 bytes per call to zero for aligned host payloads. Full staged medians in that single
comparison were 7.708 ms before and 6.889 ms after; run-to-run variance is too large to claim a
repeatable end-to-end speedup. Unaligned payloads retain a safe native-endian copy path. This is a
host-copy optimization, not provider-native GPU interop or zero-copy.

## Similarity registration baseline

Measure CPU registration on the checked-in 15-frame multifocus fixture in an optimized build:

```sh
MOTIONFORGE_REGISTRATION_BENCH_SAMPLES=5 \
  nix develop --command cargo run --release -p motionforge-benchmarks --bin similarity_registration
```

The benchmark separates fixture decode and proxy creation from repeated estimates of all 14 pairs
and the concurrent batch. It reports median and p95, worker count, confidence, overlap, and
iteration counts. The exact image set and estimator settings match `examples/multifocus`; compare
repeated runs on the same machine and build profile. This is a benchmark, not a timing-threshold
test, and the CPU/GPU output and registration-quality checks in `make examples-quality` remain
required for algorithm changes.

On an Apple M1 Pro, Darwin arm64, release build, eight workers, four of the 14 adjacent pairs took
0.505–0.632 s median and used 110–200 refinement rounds; the other ten took about 0.059–0.062 s
and 22 rounds. The concurrent 14-pair batch measured 0.966 s median / 1.409 s p95 in that run.
Deterministic synthetic checks measured the phase-seeded case at 75.4 ms / 22 rounds and the
rotation-plus-scale fallback at 265.7 ms / 66 rounds, both within 1.25 px mapped-transform RMS.
Low texture and periodic ambiguity return typed errors. The fallback evaluates about 301,401
coarse transform candidates at the 160x120 proxy size; this is derived from the search loops, not a
stage-timer measurement. Registration and crop happen synchronously before graph execution, so
moving registration to GPU would need a staged result/replan boundary. These measurements identify
the CPU fallback as the largest known Multifocus preparation hotspot; no GPU rewrite is accepted
without measuring time-to-final-output and preserving transform quality.

## Dense Lucas–Kanade optical flow baseline

Measure the current CPU implementation against a separate direct-window reference:

```sh
nix develop --command cargo run --release -p motionforge-benchmarks --bin dense_optical_flow
```

The deterministic translated-texture cases cover 320x240 at radii 1, 2, 3, 4, 5, and 9, plus
640x360 at radii 1–5. Each complete field is checked against the independent direct reference
before timing, including zero-confidence borders, component tolerances, and singular
classification. The reference estimates its `O(P·r²)` work first and skips a case above 50 million
sample operations. Each implementation gets one warmup and five timed samples; output includes
median, p95, raw samples, maximum component errors, singularity flips, and estimated luminance,
output, and row-ring scratch bytes. These CPU measurements make no GPU speed claim.

On the current Apple M1 Pro development host, the direct route remained selected through radius 4.
The separable CPU row-ring path at radius 5 measured 17.03 ms → 0.608 ms at 320x240 and 53.02 ms
→ 1.850 ms at 640x360 (direct reference → MotionForge), with maximum dx/dy/confidence errors of
`1.30e-4 / 1.51e-4 / 1.55e-5` and `2.28e-4 / 3.30e-4 / 2.09e-5`, respectively. No singular
classification flips occurred. Scratch was 90 KiB and 180 KiB. At 320x240 radius 9, latency was
46.40 ms → 0.593 ms with 150 KiB scratch. A radius-4 candidate was rejected: its 640x360 `dy`
error reached `5.179e-4`, above the established `5e-4 + 5e-4·|expected|` contract. This local
crossover and the tested translated texture do not establish performance on all image content or
devices; near-threshold windows conservatively fall back to direct accumulation.

## Scientific Euclidean distance transform

Measure the exact anisotropic CPU distance transform at increasing resolutions and foreground
densities:

```sh
MOTIONFORGE_EDT_BENCH_SAMPLES=5 \
  nix develop --command cargo run --release -p motionforge-benchmarks --bin scientific_distance_transform
```

The deterministic cases are a single background seed, a sparse background grid, and a checkerboard
at 256x256, 512x512, 1024x768, and 1920x1080. Mask construction is outside the timed section. The
reported median covers the complete transform, including output allocation; the checksum samples
the result to expose accidental empty or unchanged output. This is a CPU algorithm benchmark, not
a GPU comparison. Record the CPU, OS, build profile, and sample count when comparing results.

The optimized baseline on an Apple M1 Pro (Darwin arm64, release build, five samples) measured the
1920x1080 transform at 11.7 ms for one background seed, 11.7 ms for a sparse grid, and 23.2 ms for
a checkerboard. The 1024x768 cases measured 6.8–10.0 ms. Before optimization, the 1024x768
single-seed contract exceeded a five-second timeout; after optimization the focused test suite
completes in under half a second, including normal and extreme-anisotropy large fixtures. The
separable algorithm reuses the output image as intermediate storage, avoiding a second full-size
f64 buffer. The timings are local baselines, not portable guarantees.

## Scientific segmentation metrics

Measure pairwise reference and MotionForge Hausdorff, Boundary F1, and combined evaluation across
empty, sparse, blob, moderate-density, and checkerboard masks:

```sh
nix develop --command cargo run --release -p motionforge-benchmarks --bin scientific_metrics
```

The matched direct oracle is capped at 20 million estimated comparisons. Above that bound, the
benchmark skips the oracle but still records production Hausdorff timings with an explicit status.
Boundary F1 uses a row-indexed exact range lookup in production; the general benchmark still caps
its pairwise reference and combined evaluation at 20 million boundary-pair comparisons and reports
those skips explicitly. Matched cases run five warmups
and 25 alternating samples. Candidate-only cases use three samples without warmup. Results include
median, p95, and raw samples. This isolates CPU metric algorithms; it does not measure GPU placement
or transfer costs. The 256x256 density sweep brackets the current Hausdorff pairwise/EDT crossover:
in the latest local run, 1/64 measured 1.515/1.516 ms (direct/hybrid), while 1/32 measured
5.477/2.436 ms. Preserve correctness fixtures and compare repeated runs on the same host before
changing the 24-comparisons-per-pixel dispatch threshold.

### Boundary F1 range-lookup crossover

Compare the exact pairwise oracle with the production row-indexed lookup and dispatch fallback:

```sh
nix develop --command cargo run --release -p motionforge-benchmarks --bin scientific_boundary_f1
```

Each case checks exact score equality before timing and includes boundary extraction and index
construction in the operation. With one warmup and three samples on the current host, dense random
256×256 Boundary F1 fell from 1,302 ms to 8.37 ms; 128×128 checkerboard fell from 91.4 ms to
0.82 ms. The measured direct/index floor is 4,096 pair comparisons per direction. Near the image
diagonal, pairwise early-exit becomes cheaper; full-image tolerance returns the exact score directly.
The thresholds are host-specific; reproduce the measurement with the command shown above.

## Scientific region-table scaling

Run the 2D and 3D measurements against the previous per-label scan reference:

```sh
MOTIONFORGE_REGION_TABLE_WARMUPS=1 MOTIONFORGE_REGION_TABLE_SAMPLES=7 \
  nix develop --command cargo run --release -p motionforge-benchmarks --bin region_tables
```

The benchmark compares complete records before timing and reports baseline and one-pass median/p95
for one region, block regions, and one label per pixel/voxel. The independent reference preserves
the previous per-label scan formulation and is intentionally limited to modest inputs. Sparse-ID
correctness, including IDs near `u32::MAX`, is covered by facade integration tests and is not run
through the dense-ID reference benchmark.

On Apple M1 Pro / Darwin arm64, release, one warmup and seven measured samples, 2D 96x96 with 9,216
unique labels fell from 27.702 ms to 0.119 ms (233x), while 3D 32x32x8 with 8,192 labels fell from
21.885 ms to 0.123 ms (178x). Sixteen-block 256x256 2D fell from 0.531 ms to 0.272 ms, and 12-region
64x64x16 3D from 0.585 ms to 0.293 ms. One-region cases measured 0.205 to 0.177 ms in 2D and 0.134
to 0.090 ms in 3D. Every benchmark record matched exactly, including IDs, counts, centroids, bounds,
perimeters, and circularity. These local medians are a scaling result, not a portable timing promise.

## Scientific connected-components scaling

Measure 2D connected-component labeling for dense, checkerboard, and deterministic-noise masks,
plus 3D 26-connectivity on a deterministic-noise volume:

```sh
nix develop --command cargo run --release -p motionforge-benchmarks --bin science_components
```

The old allocating-neighbor traversal is retained only as a benchmark reference; each case asserts
exact canonical-label equality before timing. Apple M1 Pro / Darwin arm64, 512x512 2D fixtures,
64x64x16 3D fixture, one warmup and five samples: 2D medians improved from 7.541 to 3.093 ms
(dense), 3.823 to 1.556 ms (checkerboard), and 9.563 to 5.727 ms (noise). The 3D noise case
improved from 6.355 to 5.447 ms. The production traversal visits neighbors directly without
allocating a `Vec` for every visited pixel or voxel. Results are device-specific and the operation
remains a CPU API.

## Object Marker complete GPU pipeline

### Matched whole-label and range-stream routes

Compare the synchronous `ObjectMarkerNode` range-stream constructor with the same node's
whole-label `GraphSession` output on a deterministic 640x360 two-disk mask:

```sh
WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 \
MOTIONFORGE_OBJECT_MARKER_STREAM_WARMUPS=0 \
MOTIONFORGE_OBJECT_MARKER_STREAM_SAMPLES=1 \
  nix develop --command cargo run -p motionforge-benchmarks --bin object_marker_stream_compare
```

Both routes use the same node config, input, and reusable GPU contour-page session. They process
labels into full-width 64-row bands and stitch the resulting contours. Paired timed runs alternate
route order, and the streaming route drops each label page after bounded band processing rather
than retaining a full-frame label vector. Exact bitwise labels and stitched-ring parity run in a
separate untimed verification pair. Output reports complete label-readback plus contour-processing
wall time, label range/readback counts and bytes, graph and continuation submission counts where
the session exposes them, and contour page/readback counts and bytes. The whole-label session does
not expose continuation count through its completion report, so that field is reported as
unavailable. Defaults are five warmups and 31 measured pairs. The debug one-sample result recorded
on 2026-11-01 predates this timing correction and is retained only as historical smoke evidence; it
must not be used to compare route performance. This remains a focused 640x360 workload rather than
the scale sweep in `bench-object-marker`.

After the correction, one strict-Metal debug smoke on 2026-11-01 measured 271.614 ms whole-label
and 305.846 ms range-stream; the separate untimed pair confirmed bitwise-identical labels and
identical rings (two rings, 440 vertices). This validates execution and the parity path only; one
debug sample is not performance evidence.

A corrected release run on Apple M1 Pro / Darwin arm64 used five warmups and 31 alternating pairs.
For the 640x360 sparse-disk fixture, whole-label median/p95 was 59.660/64.888 ms and range-stream
was 61.066/64.553 ms. Every route pair had bitwise-identical labels and identical stitched rings
(two rings, 440 vertices). Range streaming used six label reads rather than one, transferring the
same 921,604 bytes, and it did not improve total latency on this fixture. It drops each page after
band processing, but does not bound the upstream full-frame graph resources or caller-retained
contour output. Run the full graph and readback benchmark on an adapter:

```sh
make bench-object-marker
```

To compare the high-level scratch-backed paged lifecycle with the existing whole-frame graph,
including exact contour rings and actual contour readback bytes, run the production adaptive route:

```sh
MOTIONFORGE_REQUIRE_GPU=1 nix develop --command cargo run --release -p motionforge-benchmarks --bin object_marker_paged
```

For Full HD-or-larger paged frames with contours, production automatically tries compact active
edge slots when a sampled perimeter probe is sparse, the exact edge count is at most `P/1000`, and
the compact descriptor is smaller than the fixed output. Otherwise it uses the fixed-capacity
solver. The exact bounded count is authoritative; the sample only avoids collection work on
obviously high-perimeter masks. To force the fixed baseline in a benchmark build, enable
`--features compact-contour-candidate-bench` and set
`MOTIONFORGE_OBJECT_MARKER_PAGED_FORCE_FIXED_CONTOURS=1`. Omit that variable to measure the
production adaptive route. The benchmark alternates whole-frame and paged routes within each
process, validates exact label and ring parity outside timed intervals, and reports median/p95
submit-to-readback latency plus copied contour bytes. Defaults are 640×360, five warmups, and 31
measured pairs. Set `MOTIONFORGE_OBJECT_MARKER_PAGED_WIDTH` / `_HEIGHT`, `_WARMUPS`, and `_SAMPLES`
to select a workload; `MOTIONFORGE_OBJECT_MARKER_PAGED_SCRATCH_DIR` selects an existing scratch
directory. `MOTIONFORGE_OBJECT_MARKER_PAGED_PATTERN` accepts `sparse_disks` (default), `dense_block`,
`fragmented_grid`, or `checkerboard` to exercise adaptive selection and its fixed-path guardrails.
The paged route requires exactly `8P` logical scratch bytes for its two generations.
Results are device/filesystem-specific and are not a universal performance claim.

A 31-pair strict-Metal run at 640×360 on Apple M1 Pro matched all labels. The adaptive rectangular
page is the full 640×360 image, so this isolates the scratch-generation lifecycle without page
splitting: paged median/p95 was 188.816/218.942 ms versus 60.228/71.587 ms whole-frame (3.14×
slower by median). A 1920×1080 one-pair smoke also matched labels and measured 4,329.721 ms paged
versus 280.844 ms whole-frame; this is a smoke, not a stable performance estimate. Historical
129×97 runs with 16×16 and 64×64 square pages are not included in these measurements. The current
results show storage/barrier overhead, not a prediction for other images or filesystems.

### Full out-of-core session comparison

Compare the ordinary whole-frame node with the session-owned raw-RGBA out-of-core route:

```sh
MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal \
  nix develop --command cargo run --release -p motionforge-benchmarks --no-default-features --bin object_marker_out_of_core_compare
```

The release harness alternates route order and checks exact canonical label arrays and contour
rings outside each timed interval. It covers deterministic sparse disks, dense foreground,
fragmented blocks, and 8x8 checkerboard islands. Defaults are 640x360, five warmups, and 31 measured
pairs per case; `MOTIONFORGE_OBJECT_MARKER_OOC_WIDTH`, `_HEIGHT`, `_WARMUPS`, and `_SAMPLES` override
those values. `MOTIONFORGE_OBJECT_MARKER_OOC_CASES` accepts a comma-separated subset of
`sparse,dense,fragmented,checkerboard`. A bounded smoke can use one
case, a smaller extent, zero warmups, and one sample. The input
source reads page rows from a temporary raw RGBA file and the sink stages final labels/rings in
memory. Each route includes session construction, submission/execution, output readback or sink
publication, and contour decoding/stitching; graph construction and OOC preflight are outside the
timed interval. The harness reports raw times, paired OOC/whole ratios, logical payload estimates,
and known input/output byte counts. The harness also reports the process `ru_maxrss` high-water
mark and `getrusage` read/write block deltas over measured OOC runs. RSS is a process high-water
mark (not a per-run peak); block counters are process-wide OS block operations and cannot be
attributed to scratch paths or converted into scratch bytes. When
`ObjectMarkerOutOfCoreOptions::scratch_io_counts` is set, `scratch_io_read_bytes` and
`scratch_io_written_bytes` count all successful byte transfers through the session's scratch-file
handles, including algorithm temporary files, intermediate file-backed planes, and watershed
generations. These are logical bytes requested from/to scratch handles; they exclude file sizing,
metadata, flush amplification, filesystem caching, and physical device traffic. Counter collection
is opt-in because it adds atomic operations to scratch transfers. Set
`MOTIONFORGE_OBJECT_MARKER_OOC_SCRATCH_IO_COUNTS=1` to collect them; leave it unset for
un-instrumented timing.
Set `MOTIONFORGE_OBJECT_MARKER_OOC_CONTOURS=0` to measure labels-only output, and
`MOTIONFORGE_OBJECT_MARKER_OOC_TRACE_STAGES=1` to print coarse wall-time deltas between observed
progress phases. Stage traces include executor polling and are diagnostic only; they are not isolated
GPU or scratch-I/O timings. Results include OS file-cache effects, in-memory result-sink behavior,
GPU/device details from the runtime, and must not be generalized to other devices or filesystems.
No speedup is implied by the benchmark itself.

For one isolated OOC resource observation, set
`MOTIONFORGE_OBJECT_MARKER_OOC_RESOURCE_SAMPLE=1`,
`MOTIONFORGE_OBJECT_MARKER_OOC_WARMUPS=0`,
`MOTIONFORGE_OBJECT_MARKER_OOC_SAMPLES=1`, and
`MOTIONFORGE_OBJECT_MARKER_OOC_SCRATCH_IO_COUNTS=1`. This mode runs one whole-frame route and one
OOC session for exactly one selected fixture, checks exact labels and rings, and reports the OOC
duration, baseline resident bytes, sampled resident-set peak, growth, sampling interval, cumulative
`ru_maxrss`, OS block deltas, and logical scratch-handle byte totals. On macOS it samples
`proc_pidinfo` resident bytes;
on Linux it samples resident pages from `/proc/self/statm`. The 2 ms sampler is opt-in and is not
used by timing A/B modes; it can miss shorter peaks and its duration is diagnostic, not comparable
to uninstrumented speed runs. Unsupported operating systems return an explicit error. The sampled
peak is process-wide residency during that one run, not a hard resource limit or per-allocation
attribution.
For this isolated mode only, `MOTIONFORGE_OBJECT_MARKER_OOC_RESOURCE_SOURCE_PAGE_WIDTH` and
`_HEIGHT` can set a non-default source-page shape; set both to positive values. For example, use
240 and 128 for the measured Full HD candidate, then unset both to observe the 128x128 baseline.
The override is rejected outside resource-sample mode and in resident-solver A/B mode. These runs
are separate from the uninstrumented latency matrix, so RSS sampling and scratch counters do not
contaminate its timings.

For independent resource observations of the production full-frame auto route, build with
`--features full-frame-hybrid-candidate-bench` and set both
`MOTIONFORGE_OBJECT_MARKER_OOC_FULL_FRAME_HYBRID_AB=1` and
`MOTIONFORGE_OBJECT_MARKER_OOC_FULL_FRAME_AUTO_ROUTE_AB=1`. Set
`MOTIONFORGE_OBJECT_MARKER_OOC_FULL_FRAME_RESOURCE_VARIANT` to either `production_auto_baseline`
or `production_auto`, enable resource sampling and scratch counters, and set
`MOTIONFORGE_OBJECT_MARKER_OOC_RESOURCE_OUTPUT_PATH` to a distinct output path. Run each variant
in a separate process, then compare the binary label-and-canonical-ring artifacts with `cmp`.
This mode samples process RSS and counts successful scratch-handle transfers for only the selected
route; its timing is instrumented and is not part of the release latency matrix. It also reports the
existing OOC preflight estimate, which is shared by both variants and is not a route-specific peak
measurement.

`MOTIONFORGE_OBJECT_MARKER_WATERSHED_PAGE_WIDTH` and
`MOTIONFORGE_OBJECT_MARKER_WATERSHED_PAGE_HEIGHT` select an explicit GPU page shape, each in
`16..=2048`. To run a directly paired 1024-versus-2048 comparison, set
`MOTIONFORGE_OBJECT_MARKER_OOC_PAGE_SIZE_AB=1`; this mode alternates execution order per pair,
checks exact labels and rings outside timing, and reports per-variant median/p95 plus paired ratios.
It runs the selected fixture set, so choose extent and sample count deliberately. Both variants are
clipped to the input extent; the mode rejects inputs where that makes their actual shapes equal.
Use a production extent such as 1920x1080 to compare the effective 1024x1024 and 1920x1080 pages.

`MOTIONFORGE_OBJECT_MARKER_OOC_SOURCE_PAGE_SIZE_AB=1` compares the current 128x128 preprocessing/
CCL/output page shape with a configurable candidate while keeping the watershed page policy fixed.
`MOTIONFORGE_OBJECT_MARKER_OOC_SOURCE_PAGE_CANDIDATE_WIDTH` and `_HEIGHT` select the candidate
(default 2048x2048, clipped to the frame). It alternates AB/BA order, checks exact labels and
canonicalized rings on every pair, and reports both preflight estimates with per-route median/p95
and paired ratios. Run at least five warmups and 31 pairs per selected case for release evidence.
Scratch-byte counting and stage tracing are rejected in this mode so they do not perturb the
timings. Larger source pages can raise host and contour scratch estimates; the mode is an experiment
and does not change application defaults.

At 1920x1080 on Apple M1 Pro / Metal, a balanced 128x128 vs 480x64 source-page comparison used
five warmups and 31 pairs on sparse, dense, fragmented, checkerboard, and long_path inputs. Exact
labels/rings matched in all 155 pairs. Paired median/p95 ratios were 0.489/0.515, 0.795/0.819,
0.868/0.926, 0.908/0.949, and 0.452/0.472, respectively. Host/contour-scratch estimates rose by
1.26/1.15 MB. This supports 480x64 as an explicit setting for these measured Full HD workloads on
this device/backend only. It also passed a balanced 3840x2160 sparse matrix: 5,287.918/5,507.781 ms
baseline versus 2,527.603/2,741.268 ms candidate median/p95, paired ratios 0.479/0.517 and exact
labels/rings in all 31 pairs. A short dense 4K pilot also matched all three pairs and measured
8,832.178 ms candidate versus 11,182.543 ms baseline median (paired ratio 0.788), but is exploratory,
not release evidence. Fragmented/checkerboard/long-path 4K and sampled 4K RSS remain unverified. A
separate resource-mode attempt cannot currently measure 4K because the whole-frame oracle exceeds
the backend workgroup limit. Earlier 240x128 evidence remains useful for 640x360; it is superseded
by 480x64 for the measured Full HD matrix. These are extent/device-specific explicit settings;
they do not change the required caller-supplied page dimensions or prove a universal optimum. A required-Metal run with five warmups and 31 alternating pairs on sparse 1920x1080 input matched
all labels and canonicalized rings. The 1024 page measured 4,318.239/4,437.354 ms median/p95;
the frame-clipped 2048 page measured 2,754.031/2,871.327 ms. Paired 2048/1024 median/p95 ratios
were 0.640/0.667. Declared GPU/transfer payload doubled from 8.4/8.4 MB to 16.6/16.6 MB. This
supports the larger page for this workload on Apple M1 Pro / Metal, not a universal optimum or an
OOC-versus-resident speedup. A second required-Metal run used a dense 1920x1080 mask, five warmups, and 31 alternating pairs.
Every run produced exact labels. Contours and scratch-byte instrumentation were disabled so the
timings isolate the page-shape comparison without atomic counter overhead. The 1024 page measured
28,565.593/31,028.131 ms median/p95; the frame-clipped 2048 page measured 11,119.506/11,626.654
ms. Paired 2048/1024 median/p95 ratios were 0.391/0.409. Declared scratch/host/GPU/transfer payload
changed from 85.018/25.215/8.405/8.405 MB to 68.429/66.427/16.613/16.613 MB. This dense workload
strongly favors the full-frame page on the tested M1 Pro / Metal configuration, at a higher declared
host and GPU payload. It does not prove an OOC-versus-resident speedup or a physical memory cap.
The feature-gated layered-frontier candidate can be compared with the default Jacobi watershed
through the same full OOC worker:

```sh
MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal \
MOTIONFORGE_OBJECT_MARKER_OOC_FRONTIER_AB=1 \
MOTIONFORGE_OBJECT_MARKER_OOC_WIDTH=640 MOTIONFORGE_OBJECT_MARKER_OOC_HEIGHT=360 \
MOTIONFORGE_OBJECT_MARKER_OOC_CASES=sparse,dense,fragmented,checkerboard,long_path \
  nix develop --command cargo run --release -p motionforge-benchmarks --no-default-features \
  --features frontier-candidate-bench --bin object_marker_out_of_core_compare
```

The mode uses the same 256x256 watershed page for both routes, separate scratch directories,
alternating AB/BA order, exact labels and canonicalized rings checked after every run, and reports
per-route p50/p95 plus paired ratios. It measures end-to-end OOC session latency, including worker
startup, page IO and sink publication. The `long_path` fixture is a deterministic connected
serpentine foreground mask. Use at least five warmups and 31 pairs for performance evidence. This
comparison establishes candidate-to-Jacobi parity, not independent correctness; generation-level
independent-oracle coverage remains a separate gate. Do not promote the candidate based on parity
alone, and keep results scoped to the recorded device and input families.

The required-Metal release run at 640x360 used five warmups and 31 alternating pairs per case,
with contours enabled and 256x256 watershed pages. All five cases matched exact labels and
canonicalized rings on every pair. Paired frontier/Jacobi median and p95 ratios were:

| Input | Median ratio | p95 ratio | Result |
|---|---:|---:|---|
| Sparse | 0.766 | 0.789 | Frontier faster |
| Dense | 1.162 | 1.308 | Frontier slower |
| Fragmented | 1.415 | 1.477 | Frontier slower |
| Checkerboard | 1.100 | 1.160 | Frontier slower |
| Serpentine long path | 1.085 | 1.198 | Frontier slower |

The frontier estimate is 10,368,000 scratch bytes versus 9,446,400 for Jacobi and 1,056,816 GPU /
1,056,800 transfer bytes versus 528,416 / 528,400. This workload matrix does not support promoting
frontier as the default; the candidate remains opt-in for further profiling. The GPU-resident Jacobi route can also be compared with an explicitly forced paged baseline through
the full OOC worker:

```sh
MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal \
MOTIONFORGE_OBJECT_MARKER_OOC_RESIDENT_JACOBI_AB=1 \
MOTIONFORGE_OBJECT_MARKER_OOC_WIDTH=640 MOTIONFORGE_OBJECT_MARKER_OOC_HEIGHT=360 \
MOTIONFORGE_OBJECT_MARKER_OOC_WARMUPS=5 MOTIONFORGE_OBJECT_MARKER_OOC_SAMPLES=31 \
  nix develop --command cargo run --release -p motionforge-benchmarks --no-default-features \
  --features resident-candidate-bench --bin object_marker_out_of_core_compare
```

The paged baseline uses a watershed page capped at 2048x2048; the resident candidate plans its full
frame independently. The mode checks exact labels and canonicalized rings outside timing on every
pair and measures end-to-end OOC latency. On the M1 Pro / Metal 640x360 contour
matrix, paired resident/paged median ratios were 0.812 sparse, 0.440 dense, 0.779 fragmented, and
1.015 checkerboard. A new 31-pair 1920x1080 dense run measured 10,070/10,393 ms paged and
2,710/2,832 ms resident (median/p95; paired median ratio 0.273). Separate 31-pair Full HD runs
measured ratios 0.665 sparse and 0.487 fragmented; a seven-pair checkerboard run measured 1.012,
so checkerboard remains on the paged route. Exact labels and rings matched in every pair. The
resident estimate uses about 3x the paged GPU payload and 2x the transfer staging. The production
constructor now selects resident Jacobi only for measured profile classes after input preparation,
and falls back to paging when quotas or device capabilities reject the candidate before dispatch.
At 3840x2160, a five-warmup/31-pair sparse comparison measured 21,766/22,821 ms paged and
5,458/5,678 ms resident (median/p95; paired ratio 0.250/0.256). A separate five-warmup/31-pair
serpentine long-path comparison measured 7,506/7,678 ms paged and 6,562/6,921 ms resident
(median/p95; paired ratio 0.877/0.935; maximum pair ratio 0.994). Exact labels and canonical rings
matched on every pair in both runs. Dense 4K had an exploratory exact one-pair ratio of 0.071, but
was then verified in a five-warmup/31-pair balanced comparison: paged median/p95 was
160,138.500/167,442.572 ms and resident was 11,543.399/12,073.869 ms (paired ratio 0.072/0.075).
Exact labels and canonical rings matched in all pairs. Production selection now admits measured
dense (at least 80%) and medium-density 20–80% single-component masks through 4K, plus sparse
1–20% masks with at most two components from Full HD through 4K; other size/topology classes remain
paged. The resident plan uses about 5.9x the paged GPU payload and 4.0x the transfer staging at 4K;
these are logical estimates, not physical memory guarantees.

For internal repeat-group tuning, set
`MOTIONFORGE_OBJECT_MARKER_OOC_RESIDENT_REPEAT_GROUP_CHUNKS` to `1`, `2`, or `4` (default `4`).
This changes only how many 64-round Jacobi chunks run before the convergence status is checked.
The balanced release sweep showed a strong group-1 dense/fragmented win at 640x360 but not a
universal win at 256x256. Keep this control for candidate research; it does not select the candidate
in the production constructor. The 640x360 `long_path` fixture was near break-even for group 1 and
slower for groups 2/4. These measurements do not identify one group as a universal default.

To reduce between-process drift, set `MOTIONFORGE_OBJECT_MARKER_OOC_RESIDENT_GROUP_SWEEP=1`.
This runs paged plus resident groups 1/2/4 in one process, rotating four counterbalanced orderings
over 31 measured pairs per fixture, and checks exact labels/rings outside timing. On the M1 Pro /
Metal 256x256 sweep, resident/paged median ratios (groups 1/2/4) were 1.028/1.030/1.027 sparse,
0.350/0.404/0.477 dense, 0.811/0.798/0.812 fragmented, and 1.118/1.085/1.094 checkerboard.
At 640x360 they were 0.818/0.813/0.807 sparse, 0.381/0.401/0.440 dense,
0.668/0.720/0.808 fragmented, and 1.010/1.008/1.009 checkerboard. No single group wins every
fixture. At 128x64 the ratios were 1.525/1.518/1.541 sparse, 0.612/0.624/0.610 dense,
1.159/1.172/1.174 fragmented, and 1.334/1.339/1.340 checkerboard, confirming that the resident
route is not a generally good small-frame choice. 
On Apple M1 Pro / Metal, the initial 31-pair 640x360 comparison found OOC 8.601x–15.259x slower.
Two test-first scratch-I/O changes then batched u32 page reads/writes and marker-statistics
initialization. The latest 31-pair run still matches labels and canonicalized rings on every pair,
and reports OOC/whole paired median ratios of 2.521x (sparse), 4.336x (dense), 3.727x
(fragmented), and 1.802x (checkerboard). Compared with the initial OOC medians, elapsed time fell
by 84%, 53%, 73%, and 84%, respectively. The OOC route remains slower for all four measured
patterns, so this is a substantial reduction in the capacity-path penalty, not an acceleration
claim. A follow-up skipped redundant seeks on contiguous watershed scratch writes and retained exact
output. Its fresh 31-pair run measured 2.463x, 4.129x, 3.651x, and 1.777x; these values are within
run-to-run variation of the preceding run and do not establish a measurable speedup.
A one-pair labels-only trace after batching showed the dense watershed phase at about
1.05 s; these progress deltas include executor polling and are diagnostic, not isolated stage
benchmarks. 
A one-pair full-contour 1920x1080 smoke also matched labels and canonicalized rings for all four
patterns. Paired OOC/whole ratios were 10.782x sparse, 24.603x dense, 11.801x fragmented, and
3.415x checkerboard. This verifies correctness at that extent for these fixtures, not stable
performance or a memory bound; the benchmark still cannot observe actual scratch-I/O bytes or
process RSS. The benchmark uses the public node's default 32-round component and 256-round watershed budgets. Set
`MOTIONFORGE_OBJECT_MARKER_COMPONENT_ITERATIONS` and
`MOTIONFORGE_OBJECT_MARKER_WATERSHED_ITERATIONS` independently to tune those stages. The legacy
`MOTIONFORGE_OBJECT_MARKER_ITERATIONS` value remains a fallback for both; explicit per-stage values
take precedence. Set `MOTIONFORGE_OBJECT_MARKER_COMPONENT_SOLVER=pointer-jump` to benchmark the
default exact-on-convergence component solver; `synchronous` selects the explicit Jacobi baseline.
`PointerJumping` is the library default, while this paired benchmark defaults its baseline side to
`Synchronous`. Always validate status and labels when changing solver or budget. The earlier
baseline numbers below came from the pre-optimization implementation.

### Direct-label Jacobi vs. active-pixel worklist

This isolated experimental comparison runs the direct-label GPU Jacobi solver and the feature-gated
active-pixel worklist through persistent `GraphSession` buffer-output streams. It excludes Object
Marker preprocessing, connected components, out-of-core I/O, and contour extraction. Both routes
receive identical RGBA foreground and marker/component buffers. The harness alternates AB/BA order,
checks every full output word and zero status after each timed pair, and reports p50/p95, runtime
continuation submissions and body chunks, a CPU BFS generation bound and idle-chunk estimate after
convergence, plus an explicitly partial logical payload estimate. The estimate
covers Jacobi's two pixel label generations (8P) or worklist's current labels plus two queues and
proposal owners (16P); it excludes shared inputs, markers/components, output, control buffers,
allocator overhead, and driver residency. It is not a physical GPU memory estimate or a production
speed claim.

```sh
MOTIONFORGE_REQUIRE_GPU=1 \
MOTIONFORGE_WORKLIST_BENCH_FIXTURE=sparse \
  nix develop --command cargo run -p motionforge-benchmarks --release \
    --no-default-features --features worklist-candidate-bench \
    --bin object_marker_worklist_compare

MOTIONFORGE_REQUIRE_GPU=1 \
MOTIONFORGE_WORKLIST_BENCH_FIXTURE=long-path \
  nix develop --command cargo run -p motionforge-benchmarks --release \
    --no-default-features --features worklist-candidate-bench \
    --bin object_marker_worklist_compare

MOTIONFORGE_REQUIRE_GPU=1 MOTIONFORGE_WORKLIST_BENCH_WIDTH=3840 \
MOTIONFORGE_WORKLIST_BENCH_HEIGHT=2160 MOTIONFORGE_WORKLIST_BENCH_FIXTURE=block-checkerboard \
MOTIONFORGE_WORKLIST_BENCH_GROUP=4 MOTIONFORGE_WORKLIST_BENCH_WARMUPS=0 \
MOTIONFORGE_WORKLIST_BENCH_SAMPLES=3 \
  nix develop --command cargo run -p motionforge-benchmarks --release \
    --no-default-features --features worklist-candidate-bench \
    --bin object_marker_worklist_compare
```

The default fixture is 128x64, one warmup, and three measured pairs. Override those values with
`MOTIONFORGE_WORKLIST_BENCH_WIDTH`, `MOTIONFORGE_WORKLIST_BENCH_HEIGHT`,
`MOTIONFORGE_WORKLIST_BENCH_WARMUPS`, and `MOTIONFORGE_WORKLIST_BENCH_SAMPLES`. Set
`MOTIONFORGE_WORKLIST_BENCH_GROUP` to tune the candidate's repeat group from 1 through 64; the
default is 4, and Jacobi settings remain unchanged. Fixture names are `sparse`, `long-path`, and `block-checkerboard`; sparse needs at least 24x16
pixels and long-path at least 2x2. The block-checkerboard alternates 8x8 foreground/background
blocks and creates one seed per foreground island. Run a balanced release-scale profile
only after these small exact-parity measurements show a useful result. No production routing
changes are made by this benchmark. The 4K block-checkerboard pilot is rejection-only: it compares
watershed labels/status through `GraphSession`, not the complete Object Marker preprocessing and
contour path.

The benchmark checks sparse disks and a grid of islands at 640x360 and 1920x1080. It reports graph
build, session compilation, complete GPU plus readback, CPU contour decode, pass count, readback
bytes, rings, labels, watershed status, per-sample GPU submission, poll-call and GPU-copy counts,
and median CPU time spent inside `poll_outputs_completed`. Polling sleeps 500 microseconds between
attempts by default to avoid measuring a busy-spin loop; set
`MOTIONFORGE_OBJECT_MARKER_BENCH_POLL_INTERVAL_US` to adjust the interval. Each workload has three
warmups and eleven measured samples by default; set `MOTIONFORGE_OBJECT_MARKER_BENCH_SAMPLES` for
longer runs. The watershed propagation budget defaults to 256; the component budget defaults to 32.
A small initial watershed setting can exercise runtime continuation, but those
measurements must be compared with matched samples because the initial and repeated chunks perform
different amounts of speculative work.

The initial Apple M1 Pro release baseline used 512 rounds: medians at 640x360 were 403 ms for two
disks and 910 ms for the island grid. At 1920x1080 they were 2.36 s and 3.38 s, with 1,614 graph
passes and 107,827,204 bytes read back. The grid run emitted 1,947 rings and 1,948 labels. Before
the connected-component optimization, the Full HD sparse-disk fixture returned nonzero convergence
status at the public default budget of 256.

With tiled connected-component and parallel convergence checks at the default budget of 256,
release medians were 62/86 ms for 640x360 sparse/grid and approximately 377/570 ms for 1920x1080
sparse/grid before contour serialization compaction. The compact two-word edge format reduced
full-graph readback to 8,294,404/74,649,604 bytes, with labels bitwise identical and ring counts
2/209 and 2/1,947. Current plans contain 842/848 passes. Repeated Full HD runs ranged from
363–447 ms sparse and 555–670 ms grid, overlapping the prior timing; do not claim a repeatable
latency win from this change. Compared with the earlier 512-round
baseline, full-HD execution is about 6x faster while the new default-budget graph uses roughly half
the propagation passes and now converges on these fixtures. These are local measurements, not
real-time guarantees. Keep strict GPU contract tests and independently checked contour output with
any optimization.

For an interleaved full-node solver comparison, set
`MOTIONFORGE_OBJECT_MARKER_COMPARE_SOLVERS=1` and run the same release benchmark command. It uses
both solvers with identical component/watershed settings, contours, masks, and persistent sessions;
alternates AB/BA order per warmup and sample; checks label and contour equality outside the timed
interval; and prints raw per-route and paired-ratio samples with median/p95. Defaults are five
warmups and 31 measured pairs for sparse/grid masks at 640x360 and 1920x1080. A one-fixture debug
smoke can use `MOTIONFORGE_OBJECT_MARKER_COMPARE_SMOKE=1`, zero warmups, and one sample. No solver
speed claim should be made from the smoke mode.

To isolate path propagation, add `MOTIONFORGE_OBJECT_MARKER_COMPARE_ADVERSARIAL=1`; this selects a
129x97 single four-connected serpentine path. With candidate comparison enabled, it additionally
measures fragmented 5x5 islands, dense foreground, and checkerboard 5x5 islands at the same extent. The full-node release comparison keeps the
same paired ordering and exact labels/rings checks. One 31-pair M1 Pro run measured synchronous at
50.089/53.520 ms median/p95 and pointer-jump at 48.158/53.624 ms, with a paired ratio of
0.982/1.111. The overlapping tails do not establish a general path-adversarial speedup. The validation-only resident tiled CCL candidate can be compared against Synchronous with
`MOTIONFORGE_OBJECT_MARKER_COMPARE_CANDIDATE=1`. The benchmark dependency enables the hidden
`internal-candidate-tests` feature only for this binary; the normal library feature set and default
Object Marker solver remain unchanged. The paired run covers the same complete-node masks and
checks labels and rings outside timed sections. The recorded Apple M1 Pro / Darwin arm64 release
run used five warmups and 31 AB/BA pairs per workload. All labels and decoded rings matched:

| Fixture | Synchronous median / p95 (ms) | Tiled candidate median / p95 (ms) | Paired candidate/synchronous ratio median / p95 |
|---|---:|---:|---:|
| 640x360 sparse | 68.297 / 71.922 | 44.379 / 47.836 | 0.651 / 0.728 |
| 640x360 grid | 93.849 / 96.754 | 38.952 / 42.595 | 0.417 / 0.441 |
| 1920x1080 sparse | 292.907 / 300.171 | 210.717 / 214.429 | 0.720 / 0.734 |
| 1920x1080 grid | 518.443 / 523.240 | 202.964 / 211.093 | 0.394 / 0.409 |

With `MOTIONFORGE_OBJECT_MARKER_COMPARE_CANDIDATE=1` and
`MOTIONFORGE_OBJECT_MARKER_COMPARE_ADVERSARIAL=1`, the 129x97 serpentine medians were 51.554 ms
synchronous and 26.063 ms candidate (paired ratio median/p95 0.519/0.574). Fragmented-island
medians were 52.686/26.979 ms (ratio 0.511/0.562); both produced exact labels/rings, with 140 rings
and 1,680 vertices for fragmented islands. These are end-to-end GPU execution/readback timings on
one device, not universal claims. On 2026-11-02 the same 129x97 matched release command was run with five warmups and 31 AB/BA pairs
for all four adversarial patterns. Candidate/synchronous paired median ratios were 0.495 for the
serpentine, 0.505 for fragmented islands, 0.670 for dense foreground, and 0.502 for checkerboard
islands; labels and decoded rings matched exactly in every pair. The `MOTIONFORGE_OBJECT_MARKER_COMPARE_DENSE_CHECKERBOARD=1` mode runs dense and checkerboard
fixtures at 640x360 and 1920x1080. The 2026-11-02 Apple M1 Pro release A/B used five warmups and 31
pairs per case. Candidate/synchronous medians and paired ratios were 95.691/172.864 ms (0.553) and
36.027/111.838 ms (0.321) at 640x360; 653.257/1923.517 ms (0.340) and 173.428/620.577 ms (0.280)
at 1920x1080. Labels and decoded rings matched every pair.

The same strict Vulkan run on the identified Apple M1 Pro / MoltenVK 1.4.2 device measured paired
ratios 0.550/0.320 at 640x360 and 0.340/0.276 at 1920x1080, again with exact labels/rings. Full
For isolated Metal allocation sampling, set
`MOTIONFORGE_OBJECT_MARKER_MEASURE_SOLVER=synchronous|pointer-jump|resident-tiled` together with
`MOTIONFORGE_OBJECT_MARKER_COMPARE_ADVERSARIAL=1`. This runs one solver per process on each of the
four 129x97 fixtures. Metal System Trace's sampled `MTLDevice.currentAllocatedSize` maxima were
5,619,712 bytes for Synchronous and 5,849,088 bytes for TiledCandidate. These application allocation
samples are not total system GPU memory and may miss instantaneous peaks. On this host, the
resident-tiled end-to-end speed win came with about 0.22 MiB more sampled Metal allocation. This is
now a supported explicit opt-in solver. The component default was subsequently changed to
`PointerJumping` based on the newer matched release evidence in
These measurements do not support universal performance or physical-memory claims.

The resident-tiled solver's exact declared buffer payload per CCL stage is `16P + 4T + 8M + 20` bytes: `P`
pixels, `T` 16x16 tiles, and checked seam adjacency capacity `M`. A plan test verifies all buffer
descriptors at 33x17, 640x360, and 1920x1080. Full Object Marker known-payload estimates compare
synchronous/resident-tiled plans with contours disabled/enabled; e.g. 1920x1080 is 257,224,364 /
285,895,764 bytes without contours and 522,645,164 / 551,316,564 bytes with contours. These are
logical known descriptor payloads, not physical VRAM or RSS. The candidate remains internal pending
broader backend evidence and independent promotion review. Apple M1 Pro / Darwin arm64, release mode, default 256 initial component and watershed rounds,
five warmups and 31 AB/BA pairs per fixture produced this matched result. Every pair had bitwise
equal labels and exactly equal decoded rings; timings include GraphSession GPU execution and
readback, not graph construction or CPU contour decoding.

| Fixture | Synchronous median / p95 (ms) | Pointer-jump median / p95 (ms) | Paired pointer/synchronous ratio median / p95 |
|---|---:|---:|---:|
| 640x360 sparse | 65.953 / 70.193 | 51.193 / 57.824 | 0.780 / 0.876 |
| 640x360 grid | 93.770 / 97.275 | 63.535 / 66.234 | 0.678 / 0.710 |
| 1920x1080 sparse | 300.003 / 301.983 | 177.257 / 181.907 | 0.591 / 0.608 |
| 1920x1080 grid | 506.799 / 514.696 | 274.967 / 289.430 | 0.543 / 0.562 |

Pointer-jump was faster on these workloads and device; this does not establish a universal gain or
a logarithmic worst-case bound. The adversarial/path-family extension also ran on Apple M1 Pro / Darwin arm64, release mode, at
129x97 with five warmups and 31 AB/BA pairs per fixture. Labels were bitwise identical and decoded
rings matched for every pair. This supplies the fragmented/path-family evidence requested above;
these small-frame results do not establish a universal speedup or convergence bound.

| Fixture | Synchronous median / p95 (ms) | Pointer-jump median / p95 (ms) | Paired pointer/synchronous ratio median / p95 |
|---|---:|---:|---:|
| Serpentine path | 48.722 / 55.372 | 46.248 / 53.490 | 0.934 / 1.068 |
| Fragmented islands | 54.951 / 69.811 | 51.082 / 75.715 | 0.962 / 1.189 |
| Dense foreground | 49.125 / 54.922 | 43.221 / 46.976 | 0.886 / 0.983 |
| Checkerboard islands | 48.731 / 56.063 | 47.505 / 57.540 | 0.961 / 1.127 |

Pointer-jump improved median latency in these four cases, while paired p95 ratios exceeded 1.0
for three fixtures, so tail latency remains workload-sensitive. ### PointerJumping default promotion measurements

Fresh current-tree Apple M1 Pro / Metal release results (2026-11-03) used five warmups and 31
counterbalanced pairs, the public defaults (`component_iterations=32`, `watershed_iterations=256`),
contours enabled, and exact label/ring parity checks outside timed sections. The timer covers
complete `GraphSession` GPU execution plus readback; CPU contour decode is reported separately and
excluded. PointerJumping improved median latency for every measured workload. Its paired p95 ratio
for 640x360 sparse is above 1, showing a noisy paired tail despite the lower standalone median/p95.

| Fixture | Synchronous median / p95 (ms) | PointerJumping median / p95 (ms) | Paired ratio median / p95 |
|---|---:|---:|---:|
| 640x360 sparse | 34.041 / 38.031 | 31.865 / 36.303 | 0.916 / 1.190 |
| 640x360 grid | 37.551 / 40.623 | 32.386 / 35.336 | 0.870 / 0.967 |
| 1920x1080 sparse | 121.968 / 134.469 | 103.287 / 114.484 | 0.839 / 0.895 |
| 1920x1080 grid | 154.800 / 171.479 | 117.105 / 126.986 | 0.756 / 0.778 |

Labels were bitwise identical and decoded rings equal in all cases. These are single-device
observations, not portable performance guarantees. ```sh
MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal \
MOTIONFORGE_OBJECT_MARKER_COMPARE_SOLVERS=1 \
MOTIONFORGE_OBJECT_MARKER_BENCH_SAMPLES=31 \
  nix develop --command cargo run --release -p motionforge-benchmarks --bin object_marker_pipeline
```

A same-device Vulkan/MoltenVK smoke on dense/checkerboard in an earlier run returned paired ratios
0.465/0.483 and 0.612/0.646. This exercises another backend path on the same physical GPU, not
independent-vendor portability. The small 129x97 path-family p95 caveat above still applies. Earlier
raw samples:
`pointer-jump-current-release-ab-2026-11-02.txt`,
`pointer-jump-dense-checkerboard-release-ab-2026-11-02.txt`, and
`pointer-jump-vulkan-smoke-ab-2026-11-02.txt`.

```sh
WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 \
MOTIONFORGE_OBJECT_MARKER_COMPARE_SOLVERS=1 \
  nix develop --command cargo run --release -p motionforge-benchmarks --bin object_marker_pipeline
```

Use `MOTIONFORGE_OBJECT_MARKER_COMPARE_CANDIDATE=1` in place of
`MOTIONFORGE_OBJECT_MARKER_COMPARE_SOLVERS=1` for the internal tiled candidate comparison. The
same smoke controls apply; use the full 31-pair run for performance evidence.

### 4K production auto-route A/B refresh

Fresh Apple M1 Pro / Metal release measurements (2026-11-03) compare the production auto-route
against `ProductionAutoBaseline` at 3840x2160, with 480x64 source pages, contours enabled, five
warmups, and 31 measured pairs per fixture. The end-to-end `GraphSession` timing includes graph
execution/readback and contour processing; both outputs were checked for exact labels and decoded
rings on every pair. The production route selected `full_frame_hybrid` throughout both fixtures:

| Fixture | Baseline median / p95 (ms) | Production auto median / p95 (ms) | Paired route ratio median / p95 |
|---|---:|---:|---:|
| 3840x2160 sparse | 2527.707 / 2590.322 | 410.356 / 467.773 | 0.164 / 0.185 |
| 3840x2160 checkerboard | 8159.942 / 9279.637 | 688.420 / 852.987 | 0.082 / 0.098 |

These correspond to about 6.1x and 12.2x lower paired median latency on the measured fixtures.
This is a benchmark-specific comparison against the baseline route, not a cross-device claim or a
physical RSS/scratch-I/O measurement. ```sh
MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal \
MOTIONFORGE_OBJECT_MARKER_OOC_FULL_FRAME_HYBRID_AB=1 \
MOTIONFORGE_OBJECT_MARKER_OOC_FULL_FRAME_AUTO_ROUTE_AB=1 \
MOTIONFORGE_OBJECT_MARKER_OOC_WIDTH=3840 MOTIONFORGE_OBJECT_MARKER_OOC_HEIGHT=2160 \
MOTIONFORGE_OBJECT_MARKER_OOC_CASES=sparse,checkerboard \
MOTIONFORGE_OBJECT_MARKER_OOC_WARMUPS=5 MOTIONFORGE_OBJECT_MARKER_OOC_SAMPLES=31 \
MOTIONFORGE_OBJECT_MARKER_OOC_CONTOURS=1 \
MOTIONFORGE_OBJECT_MARKER_OOC_SOURCE_PAGE_WIDTH=480 \
MOTIONFORGE_OBJECT_MARKER_OOC_SOURCE_PAGE_HEIGHT=64 \
  nix develop --command cargo run --release -p motionforge-benchmarks --no-default-features \
    --features full-frame-hybrid-candidate-bench --bin object_marker_out_of_core_compare
```

## Object Marker stage diagnostics

### Multi-label contour release baseline

Run the label-buffer-only contour graph on adjacent labels, many small objects, a label with a
hole, and an extent with partial 16x16 workgroups:

```sh
nix develop --command env MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal \
  MOTIONFORGE_LABEL_CONTOUR_WIDTH=640 MOTIONFORGE_LABEL_CONTOUR_HEIGHT=360 \
  MOTIONFORGE_LABEL_CONTOUR_WARMUPS=5 MOTIONFORGE_LABEL_CONTOUR_SAMPLES=31 \
  cargo run --release -p motionforge-benchmarks --no-default-features \
    --bin object_label_contours
```

`MOTIONFORGE_LABEL_CONTOUR_CASE` selects `adjacent_labels`, `many_small_components`,
`label_with_hole`, or `partial_workgroup_extent`; width, height, warmups, and samples can be
overridden with the corresponding `MOTIONFORGE_LABEL_CONTOUR_*` variables. The timer includes graph
submission and label-buffer upload, GPU execution, contour and 1x1 anchor readbacks, and contour
decode. The independent CPU reference enumerates per-label cell-boundary edges and runs the
backend-neutral stitcher outside the timed interval. Every warmup and sample must match canonical
cycle IDs, labels, vertices, winding, and area. Output includes selected-adapter probe identity, active-edge and
fixed-capacity counts, p50/p95, and raw samples. Adapter data comes from a separate probe backend
created under the same `WGPU_BACKEND` setting as the measured `GraphSession`; it is diagnostic and
is not queried from the session's private executor. Only release runs with at least five warmups and
31 samples set `performance_gate=true`; shorter runs are smoke checks. This full-frame graph benchmark covers
partial workgroups, not page seams; cross-page contour stitching remains covered by the streaming
integration tests. It establishes a device-specific current-path baseline and does not imply a
speedup over a removed/alternate implementation or another GPU.

The Apple M1 Pro / Metal 640x360 run measured p50/p95 of 7.429/12.037 ms for adjacent labels,
7.462/10.575 ms for 576 small objects, 8.175/13.023 ms for a hole, and 8.402/15.622 ms for the
partial-workgroup fixture. Every sample matched the independent CPU ring oracle.
Run isolated public GPU algorithms on the required Metal backend:

```sh
make bench-object-marker-stages
```

The harness profiles the exact GPU distance stage and 8-connected components on the sparse-disk
input, plus watershed on that foreground with deterministic precomputed marker/component buffers.
All run at 640x360 and 1920x1080; components and watershed use the exact 256-round finite-budget
contract. Distance additionally runs at 2049x1025, 3840x2160, and 4096x4097; the last extent
forces multiple column batches beyond the former 128 MiB scratch threshold. The first extents
compare every output channel against the CPU scientific EDT. The largest extent exceeds the
adapter's maximum single readback buffer, so a deterministic GPU validator compares every output
pixel and channel with the independent analytic reference for a mask whose background is the first
row and column, then reads back only the mismatch count. It reports distance dispatches separately
from its two validation passes. The report includes declared upload payload, readback size, median,
p95, and raw samples; the large-extent timing includes validation overhead.

This is a kernel-stage diagnostic, not a decomposition of the complete node's latency. In
particular, watershed inputs are precomputed and do not come from ObjectMarker's preceding blur,
distance, peak, and component graph. Uploads and buffer lifetimes also differ from the integrated
graph. Do not add stage times to estimate full-pipeline time or use this synthetic watershed case
to claim pipeline-level speedups. The complete `bench-object-marker` benchmark remains the source
for end-to-end comparisons. Scratch is a logical byte count derived from the stage's declared
intermediate/output buffers; backend physical aliasing and peak VRAM are not claimed.

## Panorama source-count scaling

Run the unordered panorama benchmark on an adapter:

```sh
make bench-panorama-scaling
```

The harness uses connected subsets of the checked-in 512x512 scene at N=2, 3, 4, 6, and 9, shuffles
caller order, and reports attach/lowering, plan pass count, input bytes, and execution plus layout
readback. It validates a Ready status and a placement for every input; `make examples-quality`
continues to check the final stitched pixels and seams.

The Apple M1 Pro release medians for three warmed executions were N=2: 446 ms/19 passes, N=3:
1.319 s/34, N=4: 1.775 s/54, N=6: 4.844 s/109, and N=9: 12.616 s/229. Pair comparisons grow from
1 to 36. A strict-GPU resolution-scaling run used the same shuffled N=9 scene at 512x512 and
1024x1024: medians were 839.119 ms and 1,773.108 ms (five samples), with 238 passes, 18 MiB and
72 MiB of source-feature buffers, and exactly doubled placements. The benchmark does not read back
the stitched image, so these values isolate registration,
pose solving, blending dispatches, and layout readback from image readback and file encoding. They
show that arbitrary-count/order works, but current larger stacks are slow and need further profiling.

Pair validation now computes `[luminance, high_pass]` once per source into a graph-local storage
buffer and reuses it across that source's pair comparisons. This adds 8 bytes per input pixel
(2 MiB per 512x512 source; 18 MiB total for N=9) and one GPU pass per source, with no host readback.
The two-float layout avoids the 16 bytes per pixel required by an RGBA32Float texture. Each feature
buffer is checked against the backend-neutral 128 MiB per-binding cap; each pair-validation pass
binds two source feature buffers, each separately subject to that cap.

After this change, five warmed release samples on the same Apple M1 Pro measured N=2: 27.826 ms/21
passes, N=3: 78.945 ms/37, N=4: 121.659 ms/58, N=6: 314.299 ms/115, and N=9: 799.689 ms/238. At
N=9, the median execution plus layout readback fell from 12.616 s to 0.800 s (about 15.8x), while
the graph gained nine per-source passes and retained the same upload and layout byte counts. All
cases returned Ready status and one placement per source. Strict GPU panorama tests also retained
the existing translation, layout, and independent stitched-pixel results. The benchmark still does
not measure final-image readback or encoding; the example pixel oracle remains a separate gate.

## GPU dense optical-flow path comparison

Run the strict matched direct-versus-production GPU benchmark on an available adapter:

```sh
MOTIONFORGE_REQUIRE_GPU=1 \
  nix develop --command cargo run --release -p motionforge-benchmarks --bin gpu_dense_optical_flow
```

The default sweep checks 640x360 radii 1, 3, 5, 9, and 16 on translated textured and low-contrast
frames. Set `MOTIONFORGE_GPU_FLOW_BENCH_FULL_HD=1` for 1920x1080 radii 5 and 9 on the textured
fixture. Add `MOTIONFORGE_GPU_FLOW_BENCH_FULL_HD_R16=1` to include the more expensive Full HD radius
16 case. `MOTIONFORGE_GPU_FLOW_BENCH_SAMPLES` overrides the default eleven paired measurements; each
path also gets one warmup.

The direct baseline is built manually from the exported shader and public `RenderGraph` API. The
production path uses `DenseOpticalFlow::add_to_graph`: it is one direct pass at radii 1 and 3, and
three separable passes at radius 5 and above. Before timing, the harness verifies upload order and
input/output/scratch descriptors; exact shader IDs, pass order, resource read/write relationships,
parameters, workgroups, and the complete output against an independent scalar CPU oracle. The
oracle check includes singular classification, border values, and alpha.

It reports graph construction and lowering separately, then alternating direct/production medians,
p95, and raw samples for completion without readback and for submission plus full texture readback.
Each timed run uploads two RGBA8 frames (`2 * width * height * 4` bytes); readback adds
`width * height * 16` bytes of RGBA32Float output. The three-pass path reports two full-size logical
RGBA32Float scratch maps (`2 * width * height * 16` bytes). These are end-to-end host-input graph
measurements, not isolated resident-kernel timings.

On an Apple M1 Pro using the strict Metal adapter, the eleven-sample release run confirmed the
production dispatch choice. At 640x360, direct/separable submit-to-ready medians were 2.203/1.306 ms
at r5, 5.204/1.776 ms at r9, and 11.089/1.932 ms at r16 for the textured fixture; low-contrast
results were 3.768/1.600, 4.449/1.546, and 12.003/1.865 ms. Including output readback, textured
medians were 2.168/1.414, 4.623/1.625, and 11.812/2.193 ms, respectively. At Full HD, textured
submit-to-ready medians were 15.266/7.677 ms at r5, 40.822/11.021 ms at r9, and 113.524/13.105 ms at
r16; with readback they were 17.962/10.016, 42.373/11.604, and 117.162/15.181 ms. The largest
observed component error against the independent scalar oracle was 2.63e-5, with no singular or
border mismatches. The separable graph's logical scratch is 7,372,800 bytes at 640x360 and
66,355,200 bytes at Full HD. These results support direct dispatch at r1/r3 and separable dispatch
at r>=5 on this adapter; other hardware must be measured independently.

### Historical workgroup-shared experiment — rejected

An earlier one-pass shader cached reference luma in 10,000 bytes of workgroup memory. It passed the
CPU field oracle but lost to the direct shader on every tested radius from 5 through 16 on the
Apple M1 Pro Metal adapter. In an eleven-sample release run, textured submit-to-ready medians were
2.252/12.027 ms at r=5, 5.604/12.416 ms at r=9, and 12.267/17.225 ms at r=16 (direct/workgroup).
Including output readback, those pairs were 2.651/11.727, 5.314/13.301, and 13.565/17.925 ms. The
workgroup implementation was therefore rejected for this adapter; these results do not predict
other GPU designs or devices.

## Object Marker out-of-core fallback reduction

Run the isolated CPU/file-backed marker-fallback reduction with exact output checks against an
independent CPU oracle:

```sh
nix develop --command cargo run --release -p motionforge-benchmarks --no-default-features --bin object_marker_ooc_fallback
```

It covers sparse, dense, fragmented, and checkerboard canonical-label maps at 640x360 and
1920x1080 with 128x128 pages. Set `MOTIONFORGE_OOC_FALLBACK_EXTENTS` and
`MOTIONFORGE_OOC_FALLBACK_PATTERNS` to comma-separated subsets for focused measurements; warmups
and sample counts are configurable with `MOTIONFORGE_OOC_FALLBACK_WARMUPS` and
`MOTIONFORGE_OOC_FALLBACK_SAMPLES`.

## Performance maximum follow-up: Panorama, ONNX, Object Marker, and Multifocus

This section records matched or explicitly limited performance evidence for the current
optimization pass. All GPU timings are local Apple M1 Pro / Metal measurements and are not
cross-device guarantees.

### Panorama

Earlier exact NCC workgroup-layout and cooperative score-reduction candidates were rejected: one
did not improve complete-path timing and the other changed periodic-texture ambiguity. A newer
exact 256-lane reducer parallelizes only the peak and runner-up scans, preserving score generation,
tie order, and one dispatch per pair. A matched sequential release run (11 samples) reduced
512² N=2/3/4/6/9 median latency by 16.7/20.6/29.5/28.2/26.9%; 1024² N=9 fell 62.6% from 1,625.767
to 608.433 ms. All direct reducer controls matched the CPU oracle bitwise; strict Metal panorama
tests passed. Timings read back placements, not final pixels; `make examples-quality` checks the
rendered image and seams.

### ONNX

Aligned host F32 input borrowing avoids a 3,686,400-byte temporary per 640x360 call. Replacing
per-element output byte expansion with a single native-endian slice copy improved isolated
3,686,400-byte output conversion from 107,119 ns to 97,083 ns median (15 samples, eight conversions
per sample, about 9.4%). A separate complete staged Add-plus-ReLU call measured 6.097 ms median,
two GPU submissions, 7,372,800 readback bytes, 3,686,400 upload bytes, and three host copies; it is
not paired with the old serializer and is not an end-to-end speedup claim. The graph adapter remains
HostStaging; provider-native I/O binding needs actual allocation, device, lifetime, and synchronization
proof. The direct `InferenceNode::run` path now also avoids MotionForge materialization for aligned
matching-layout F32 input. Strict ONNX Runtime tests pass; a new release run reported zero temporary
input bytes, 0.765 ms provider-only median, and 7.464 ms full staged median. That full-path number
was not measured against a paired old-code run, so it is not a time-speedup claim. See ONNX Runtime's [I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)
documentation.

The legacy graph adapter also borrows aligned F32 input bytes and moves the owned output byte
buffer into its host payload, removing two MotionForge-side full-tensor clones per invocation. Its
isolated 640x360 Add+ReLU benchmark (5 warmups, 31 samples, CPU provider) measured 0.824/0.933 ms
baseline medians and 0.712/0.692/0.712 ms after the change; the median of run medians fell from
0.879 ms to 0.712 ms (about 18.9%). Each run returned the same checksum. This small synthetic CPU
fixture is local evidence, not a general ONNX or GPU speedup; provider internals and GPU
HostStaging transfers remain unchanged. A subsequent strict release run measured 0.691 ms for this
adapter and 5.218 ms for the complete staged path; the latter is unpaired and is not attributed to
this change.

### Object Marker

The exact separable Euclidean distance transform lowered full-graph execution plus readback median
by 3.9–5.9% at 640x360 and 14.3–27.2% at 1920x1080 across sparse/grid masks and contours/labels-only
outputs, with three warmups and eleven samples. Sparse Full HD contour mode fell from 368.085 to
288.930 ms; Full HD grid labels-only fell from 462.818 to 386.820 ms. Labels and contour fixtures
matched. Sharing one existing Gaussian blur removes two dispatches and one full-resolution RGBA32F
intermediate. Removing the distance-transform intermediate texture was rejected because its
estimated 33.2 MiB saving did not give a repeatable complete-path win. The exact method is
Felzenszwalb–Huttenlocher's linear-work transform
([paper](https://doi.org/10.4086/toc.2012.v008a019)), not GPU PBA.

An exact synchronous two-round workgroup candidate is under test; no speedup is claimed until its
full-path A/B passes.

### Multifocus

Parallel exact scoring over disjoint coarse-candidate ranges preserves candidate order and every
score bit. A recent sequential release comparison reduced the direct 14-pair batch from 0.751 s
with one Rayon thread to 0.644 s with four, while full `MultifocusNode` preparation measured
0.760 s versus 0.775 s. So the registration batch can improve, but a public-node median speedup is
not established. A combined outer-pair and inner-candidate shared scheduler regressed node
preparation to 1.202 s and was reverted.

### Isolated out-of-core CCL remap

Measure the CPU/file-backed CCL route without GPU preprocessing, watershed, or contours:

```sh
nix develop --command cargo run --release -p motionforge-benchmarks --no-default-features --bin object_marker_ooc_ccl_remap
```

The harness runs 640x360 and 1920x1080 sparse, fragmented, checkerboard, and serpentine masks
through 128x128 pages, with three warmups and seven measured samples by default. It includes source
page reads, seam resolution, canonical remapping, and sink writes, and validates every result
against an independent whole-image 8-connected BFS. Override warmups and samples with
`MOTIONFORGE_OOC_CCL_WARMUPS` and `MOTIONFORGE_OOC_CCL_SAMPLES`. The output reports the checked
page-working-set quota alongside median, p95, and raw samples. This isolates CPU CCL from the GPU
pipeline but remains end-to-end across CCL phases and filesystem scratch handles.

### Certified tile-local watershed rejection pilot

Compare resident Jacobi propagation with an experimental 16×16 workgroup-local recurrence on the
deterministic 3840×2160 8×8 block-checkerboard fixture:

```sh
MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal \
MOTIONFORGE_TILE_LOCAL_BENCH_WARMUPS=1 \
MOTIONFORGE_TILE_LOCAL_BENCH_SAMPLES=3 \
  nix develop --command cargo run -p motionforge-benchmarks --release \
    --no-default-features --features tile-local-candidate-bench \
    --bin object_marker_tile_local_compare
```

The harness counterbalances route order, compares every returned label and status word, and reports
complete GraphSession submit/readback latency. This is an isolated-stage, rejection-only pilot: its
fixture certificate is computed on the host and excluded from timing, so the result does not
establish a production selector or a full Object Marker speedup. Exact CPU parity and partial-tile,
tie, long-path, and seam-crossing contracts are covered separately by the strict GPU test. Run a
larger sample count and a complete-session comparison only if the short pilot clears its
predeclared end-to-end promotion threshold.

## Exposure and scalar-snapshot pilot

Run the bounded Release comparison on Metal with:

```sh
MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal make bench-exposure
```

`exposure_compare` checks the optimized OpenCV 4.13.0 RGB `convert_to` plus RGBA reassembly against
the independent `exposure_rgba8` reference for 0.5 and 1.0 stops before timing. It requires exact
OpenCV byte parity; the MotionForge GPU output must preserve alpha exactly and stay within one RGB
byte of the CPU result. The run uses an Apple M1 Pro with Metal, release mode, OpenCV optimized
execution enabled with eight threads, five warmups, and 31 alternating pairs. It reports medians,
p95, raw samples, setup time, dispatch count, logical transfer/payload estimates, and device/runtime
identity. Raw output is retained in
the local ignored session audit and is not a stable benchmark archive.

This run is **exploratory only**. OpenCV measures resident host conversion, RGBA reassembly, and
output copy; MotionForge measures one `GraphSession` upload, GPU dispatch, and readback. The paths
are not equivalent production frame pipelines, and payload values are descriptor-derived estimates,
not runtime allocation counters. Do not treat these numbers as external performance parity:

| Workload | Stops | OpenCV median | MotionForge median | Paired median delta |
|---|---:|---:|---:|---:|
| 640×360 | 1.0 | 0.282 ms | 0.622 ms | +0.341 ms |
| 640×360 | 0.5 | 0.282 ms | 0.620 ms | +0.337 ms |
| 1920×1080 | 1.0 | 2.592 ms | 3.042 ms | +0.454 ms |
| 1920×1080 | 0.5 | 2.592 ms | 3.057 ms | +0.462 ms |

The separate parameter pilot compares static graph-declared Exposure with changing immutable scalar
snapshots on one reused graph/session: paired median delta was −0.004 ms at 640×360 and −0.029 ms
at 1920×1080. Snapshot construction medians were 0.208 μs and 1.041 μs respectively. These are
snapshot-transport figures only; they do not include animation file parsing,
stable-ID binding, or keyframe evaluation and do not establish keyframe overhead. The 5% slowdown
threshold remains unverified for the CLI keyframe path. Production parity requires a balanced
equivalent full-path benchmark, and keyframe overhead requires direct CLI track parse/bind/evaluate
measurements; both gates remain open.

## Glow versus OpenCV

Run the matched comparison in the development shell with a required GPU:

```sh
MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal nix develop --command \
  python3 scripts/run_with_timeout.py --timeout-seconds 1500 -- \
  cargo run --release -p motionforge-benchmarks --features opencv-glow-bench --bin glow_compare
```

Set `MOTIONFORGE_GLOW_COMPARE_PILOT=1` for one warmup and three alternating pairs.
The pilot can reject a workload. The default five warmups and 31 alternating measured pairs
provide the release parity evidence. Each workload must have a paired median
MotionForge/OpenCV latency ratio of 1.05 or less. The harness also reports p95 without
treating it as a pass threshold.

Both sides process the same host RGBA8 pixels into complete host RGBA8 output. Workloads are
640×360 with a 7-pixel radius and 1920×1080 with a 21-pixel radius, each using both Add and
Screen, intensity 1.25, and a linear luminance gate of 0.3. OpenCV applies optimized
`sep_filter_2d` to alpha-weighted linear RGB using normalized Gaussian weights, sigma
radius/3 and replicated borders. The comparator includes seed extraction, convolution,
linear compositing and sRGB encoding. It reuses its float Mats, output buffer and transfer
lookup tables. The inverse transfer table uses 65,536 equally spaced linear samples.
MotionForge timing includes submitting borrowed host pixels to the warmed GraphSession and
waiting for packed output readback. Session and OpenCV buffer setup are reported separately.
Raw sample timings, median and p95, OpenCV CPU stages, GPU adapter and execution report,
and declared resource byte estimates appear in the output.

A direct f64 two-dimensional convolution independently checks both implementations first
on a 17×13 workload for each mode. Every timed output is also compared across implementations.
The RGB error limit is two bytes per channel. Alpha and fully transparent pixels must match
the source exactly. The harness assumes straight-alpha sRGB input and does not establish
results for a different color contract, backend or effect.

On Apple M1 Pro (Metal, macOS arm64, OpenCV 4.13.0 optimized with eight CPU threads), the
comparison included the MotionForge upload and readback and passed the paired median threshold in all four workloads. RGB
differed by at most one byte per channel and alpha and hidden RGB were exact.

| Workload | OpenCV median (ms) | MotionForge median (ms) | Paired median ratio | MotionForge p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 640×360 Add | 2.164 | 1.690 | 0.798 | 10.838 |
| 640×360 Screen | 2.636 | 2.056 | 0.747 | 11.317 |
| 1920×1080 Add | 43.537 | 12.203 | 0.270 | 23.315 |
| 1920×1080 Screen | 47.657 | 12.487 | 0.265 | 18.974 |

At 640×360, OpenCV p95 was 2.319 ms for Add and 3.064 ms for Screen. The measured Glow
median advantage did not extend to those p95 values.

## Bloom versus OpenCV

```sh
MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal nix develop --command \
  python3 scripts/run_with_timeout.py --timeout-seconds 1500 -- \
  cargo run --release -p motionforge-benchmarks --features opencv-bloom-bench --bin bloom_compare
```

Set `MOTIONFORGE_BLOOM_COMPARE_PILOT=1` for one warmup and three alternating pairs. This is a
rejection pilot. The default run uses five warmups and 31 counterbalanced measured pairs.
The required paired median MotionForge/OpenCV latency ratio is at most 1.05 in each workload.
Raw samples and p95 are reported separately.

Both sides process matching host RGBA8 to completed host RGBA8 at 640×360 with radius 8 and at
1920×1080 with radius 32. Parameters are intensity 1.25, linear luminance threshold 0.22 and
soft knee 0.12. The OpenCV implementation fuses its pointwise emission and first exact 2×2
replicated-edge average, derives subsequent levels from unblurred data with the same averaging,
and uses optimized `sep_filter_2d` with radius 2, sigma 1 and replicated borders on each level.
For restoration it uses `resize` with linear interpolation to exactly double each axis, then
crops the result to the parent extent while adding the next finer band. The final composite
uses equal weights across all actual levels and a 65,536-entry inverse sRGB transfer table.
Scratch is preallocated. OpenCV timing includes all CPU processing and host result assembly.
The MotionForge timing includes the warmed GraphSession submission, execution and readback.
Setup, CPU processing stages, actual available runtime counters and logical payload estimates
are separate fields in the output.

A direct f64 two-dimensional Gaussian and bilinear-coordinate reference checks 17×13, 1×17 and
1×1 before timing. Each pair requires all RGB channels within two bytes and exact alpha and
hidden RGB. The results describe this straight-alpha sRGB workload and the selected native backend.


On the same Apple M1 Pro/Metal configuration, the release run met the paired median threshold
at both extents. RGB differed by at most one byte per channel and alpha and hidden RGB were exact.

| Workload | OpenCV median (ms) | MotionForge median (ms) | Paired median ratio | OpenCV / MotionForge p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 640×360, radius 8 | 1.815 | 1.690 | 0.924 | 1.889 / 1.944 |
| 1920×1080, radius 32 | 15.339 | 5.826 | 0.376 | 16.629 / 6.289 |
