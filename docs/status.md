# MotionForge Status

This file is a chronological implementation log. The latest dated entries at the top describe the
current implementation; older `Current state`, `Active slice`, and `Next actions` sections are
historical snapshots and may be superseded by later entries. The current release-readiness work is
tracked in `docs/plans/release-readiness-0.1.md`.

## 2026-10-30 Object Marker watershed convergence bound

The high-level `ObjectMarkerNode` uses executor-driven runtime continuation through `GraphSession`
while preserving the existing node/config/session call shapes. Its configured watershed budget sets
the initial chunk; later GPU chunks repeat while the status word is 1. The low-level fixed-budget
graph helper remains unchanged. A strict Metal 320x320 disk converges with an initial budget of 1,
and a 4097-pixel single-marker corridor matches the independent CPU recurrence beyond the former
4096-round ceiling. A retained frame-resource lease keeps ping-pong buffers alive across submissions.
`poll_outputs_completed` now advances at most one asynchronous GPU submission per call and never
waits synchronously for convergence. Up to four repeated chunks share one four-byte status readback;
the 4097-pixel adversarial case uses at most six submissions instead of 18 and passes for two
in-flight frames. A three-sample release benchmark on four 640x360 and 1920x1080 sparse/grid scenes
showed mixed latency versus the 256-round default, so no speedup is claimed and the default remains
256. The initial outputs are still copied before continuation status is known, then copied again at
completion; this redundant work remains a performance opportunity. Details and the matched
performance study are in
`docs/audits/2026-10-30/object-marker-theoretical-performance/runtime-convergence-design.md`.

The synchronous four-neighbor watershed has a universal `F`-round bound for a mask with `F`
foreground pixels and at least one marker: each changing round permanently labels at least one
previously-zero pixel, and one final unchanged round observes convergence. The bound is sharp for a
single-marker serpentine. A strict Metal test confirms the 17x17, 161-pixel snake exhausts at 160
rounds and converges at 161, matching the independent CPU recurrence exactly. The extent-only safe
bound is `W * H`; the tighter foreground count is not host-available before execution. The earlier
4096-round cap and eagerly expanded static render plan prevented a practical universal guarantee on
larger images. Raising the cap would create an impractically large plan; the executor/session
continuation now supplies the needed control flow without expanding the static plan. Research and
exact proof are in
`docs/audits/2026-10-30/object-marker-theoretical-performance/watershed-universal-bound.md`.

## 2026-10-30 ONNX legacy graph host-copy reduction

The legacy `OnnxExternalExecutor` now borrows aligned F32 input bytes and moves the runtime output
buffer into its graph payload, removing two MotionForge-side full-tensor clones per call. The graph
contract verifies exact Add+ReLU values, zero temporary input materialization, and unchanged
HostStaging copy counts. Required ONNX Runtime tests pass (28 tests). A local 640x360 synthetic
CPU-provider A/B measured median-of-run-medians of 0.879 ms before and 0.712 ms after, with matching
checksums; this is fixture-specific timing, not an end-to-end GPU or general model speedup. GPU
staging remains unchanged. A subsequent strict release run measured 0.664 ms provider-only,
0.691 ms through the legacy graph adapter, and 5.218 ms end-to-end with two GPU submissions and
11.06 MB of readback/upload traffic; the full-path timing is unpaired and not attributed to this
change. See
`docs/audits/2026-10-30/performance-max/onnx-legacy-host-copy.md`.

## 2026-10-30 Multifocus GPU control-stage boundary

The largest remaining known non-marker workload is Multifocus registration: its public node runs
the 14 CPU adjacent-pair registrations before graph compilation because output-to-input transforms,
confidence checks, and the automatic crop determine the static warp graph. `RenderPlan` cannot
currently resume construction from a GPU-produced control buffer. The next GPU attempt therefore
needs a measured graph/session control stage: GPU registration, compact control readback, validated
crop planning, then the existing fusion graph. No disconnected kernel or fake GPU acceleration was
added. Exact required evidence and scope are recorded in
`docs/audits/2026-10-30/performance-max/multifocus-gpu-control-boundary.md`.

## 2026-10-30 Panorama direct-control and Multifocus scheduling follow-up

Object Marker was explicitly skipped for this continuation. Multifocus thread-count sweeps at one,
four, and eight Rayon threads kept identical registration fingerprints; complete node preparation
medians were 651/639/620 ms and pair-batch medians were 649/654/610 ms. The small, fixture-specific
spread did not justify changing nested pair/scorer scheduling. Panorama was tested for removing
one RGBA8 control-pack pass and intermediate texture per unordered pair. Although the candidate
passed the strict 25-test Metal node suite, `make examples-quality`, and visual review, alternating
11-sample full-path benchmarks did not show a repeatable speedup: the stable second baseline was
faster than both candidate runs for N=2/4/6/9 and at 1024² N=9. The production change and its
proposal-only graph assertion were removed. Measurements, test-first failure, pixel and visual
evidence, and the rejection reason are in
`docs/audits/2026-10-30/performance-max/panorama-direct-control-decision.md`.

## 2026-10-30 Panorama, ONNX, Object Marker, and Multifocus performance pass

An opt-in `ObjectMarkerComponentSolver::PointerJumping` now performs direct 8-neighbor minimum
propagation plus parent-pointer jumps, with the configured budget and the existing checked status
contract. It preserves canonical row-major labels when converged; the synchronous finite-round
solver remains default and unchanged. The CPU recurrence oracle exhaustively checks all 65,536 4x4
masks. Strict Metal fixtures cover empty/full/diagonal/checkerboard and fragmented masks, one-tile
and cross-tile serpents, partial workgroups, and an exhausted 24-round cross-tile case. A 48-round
run converged the 33x33 snake.
The 640x360 touching-disk example exhausted at 32 rounds and succeeded at 64; the example's
pointer-jump default is therefore 64, with an environment override for other masks.
The complete 11-sample Object Marker benchmark at 24 component rounds produced bitwise-identical
labels to the synchronous 256-round reference on all four sparse/grid fixtures at 640x360 and
1920x1080. It reduced labels-only medians from 56.4/87.4/248.7/668.7 ms to 20.2/20.1/56.4/71.5
ms respectively, with candidate p95 values 25.1/21.4/59.1/75.1 ms. The plan shrank from 793 to
329 passes without contours and from 840–846 to 376–382 with contours. Separate contour runs also
showed lower candidate medians, but GPU timing varied substantially between runs; this is a
device-specific candidate, not an interleaved A/B or universal speed guarantee. Full evidence and
the adversarial round-count limitation are in
`docs/audits/2026-10-30/object-marker-theoretical-performance/pointer-jump-design.md` and
`verification.md`.

The Object Marker theoretical-performance/configurability audit confirms exact O(P) distance
transform work and records the current Metal full-pipeline baseline. `ObjectMarkerConfig` now has
independent component and watershed iteration budgets (default 256 each), plus explicit luminance
versus red-channel threshold source and ellipse versus rectangle cleanup shape. Defaults preserve
the previous output. A Metal smoke
benchmark with 256/128 rounds showed 128 watershed rounds exhaust on the Full HD sparse fixture;
the 256/256 run completed all four workloads. No lower default is claimed. At 1920x1080, the
11-sample labels-only medians are 223.4–233.0 ms and contour medians 291.2–301.7 ms across
sparse/grid fixtures. Strict Metal Object Marker suites (45 tests total), full `make ci`, and
`make examples-quality` pass, including the external facade consumer. The API remains bounded to
RGBA8 2D, fixed connectivity/smoothing, radius <=250, budget <=4096, and contour capacity 2,796,202
pixels. A Q=2 watershed batching attempt was slower end-to-end and was rejected. Replacing the
dominant fixed-budget component/watershed passes requires a separately specified convergence contract; evidence and limits are in
`docs/audits/2026-10-30/object-marker-theoretical-performance/`.

The tile-activity CCL candidate was removed after a matched Metal A/B. It preserved exact
finite-budget labels/status on multi-tile fixtures and accelerated fragmented-grid masks, but
regressed the isolated CCL stage by 6–8% and complete sparse-object workloads by 17–20%. The
complete grid workload improved, so the behavior depends strongly on topology; it is not a safe
unconditional route. A multi-tile budget oracle remains for the next CCL candidate. Full matched
results are in `docs/audits/2026-10-30/performance-max/object-marker-tile-activity.md`.

A local boundary guard also passed exact label/status tests and improved the isolated stage by
9–11%, but repeated complete-pipeline samples did not confirm a whole-node win and several outputs
regressed. The shader change was reverted; see
`docs/audits/2026-10-30/performance-max/object-marker-boundary-guard.md`.

The exact Object Marker distance transform reduced full graph plus readback medians by 3.9–5.9%
at 640x360 and 14.3–27.2% at 1920x1080; the node also shares one Gaussian blur. A Q=2 exact tiled
watershed prototype preserved labels/status but slowed every tested full workload by 11.7–26.7%;
production code was reverted. A proposed 8-connected local-round cap was rejected after a
counterexample showed a 16×16 foreground serpentine whose path exceeds 30 steps. The new exact GPU
oracle covers that case and finite-budget status. A larger tile-component equivalence algorithm is
the remaining candidate and needs separate design/test work.
An isolated GPU stage profile now measures components at 35.2 ms (640x360) and 121.9 ms
(1920x1080), while watershed with precomputed inputs measures 27.3 ms and 44.9 ms. These are
diagnostic runs with noisy tails, not additive full-pipeline attribution. The watershed fixture
does not use upstream Object Marker outputs.
The profile now includes the exact FH distance stage: 5.5 ms at 640x360 and 13.8 ms at 1920x1080,
including 3.69/33.18 MB RGBA32Float readback. A second run measured components at 21.1/109.6 ms
and watershed at 13.2/32.2 ms. This points first at CCL, not a PBA+ distance-transform port; the
CCL's finite-budget semantics and long-serpentine counterexample remain hard constraints.

Object Marker contour ping-pong buffers now use three `u32` words per edge slot by packing edge
state into the successor index. The two intermediate storage bindings shrink from 128 MiB to 96 MiB
at the previous 2,097,152-pixel cap, raising the typed contour capacity to 2,796,202 pixels while
keeping the final wire format unchanged. Required Metal GPU oracles pass for compact masks and the
previously rejected 2,100,225-pixel fixture, with exact per-slot agreement against the CPU cycle
oracle. This remains a bounded GPU capacity, not an unbounded image promise.

Object Marker distance now always uses the exact separable O(P) transform. Its row and column axes
are batched into graph passes around one reusable scratch buffer of at most 128 MiB, eliminating the
quadratic scan fallback. Required Metal tests compared all 16,781,312 pixels and channels at
4096x4097 against an independent analytic reference with zero mismatches. An 11-sample GPU run
measured 85.984 ms median and 106.412 ms p95 including two validation dispatches and a four-byte
readback; it is not a paired speedup claim. Full RGBA32Float readback above 256 MiB still exceeds
the available adapter's buffer limit. Components/watershed and contour storage remain separate open
limits; see `docs/audits/2026-10-30/object-marker-tiled-distance/verification.md`.

The Panorama reducer now finds peak and runner-up with a deterministic 256-lane GPU workgroup.
The matched Metal benchmark improved median latency by 16.7–29.5% at 512² with 2–6 sources, 26.9%
at 512²/9 sources, and 62.6% at 1024²/9 sources. Raw reducer values match a CPU oracle bit-for-bit;
all 25 strict Panorama tests and `make examples-quality` passed. The benchmark reads placement
metadata but not final panorama pixels; decoded-pixel/seam checks and visual inspection passed.

ONNX aligned F32 input now avoids a temporary 3.69 MB MotionForge materialization per 640x360
call; the isolated output serializer improved 9.4%. Strict ONNX Runtime and wgpu HostStaging tests
pass. A new full staged wall-time measurement was not paired with old code, so no end-to-end time
gain is claimed; representative model/provider and true provider interop remain open.

Exact parallel Multifocus candidate scoring accelerates the 14-pair registration batch in one
comparison, but a later sequential run found no full-node median win (0.760 s with one Rayon thread
versus 0.775 s with four). An affine-coefficient cache also failed to show a repeatable full-node
gain in paired runs and was reverted; its exact-order contract test remains. The exhaustive
fallback evaluates about 301,401 transform candidates and 1,200 proxy samples each on hard pairs.
Log-polar phase proposals remain a larger quality-gated follow-up.

An exact affine sample-basis cache now removes repeated per-sample rotation/scale multiply-adds
from that exhaustive fallback. Every score bit and candidate ordering matches the original scorer
in a deterministic contract test. Two release runs measured 0.716/0.721 s for the 14-pair batch
and 0.713/0.723 s for `MultifocusNode`, versus a pre-change 1.918/1.706 s; fingerprints are
identical. The baseline p95 was noisy and the comparison is pre/post rather than interleaved, so
the measured gain is fixture-specific. See
`docs/audits/2026-10-30/performance-max/multifocus-affine-sample-basis.md`.

Strict Metal Object Marker/Panorama suites, strict ONNX host-adapter execution, workspace
warnings-denied Clippy, formatting, and `make examples-quality` passed. The visual review found no
new segmentation/contour defects or panorama seams. Full measurements, rejected candidates,
literature, and visual evidence are in `docs/audits/2026-10-30/performance-max/` and linked audits.
This remains an active optimization effort, not proof of a global maximum; the follow-up candidates
are being tested against exact output contracts and complete-pipeline timings.

## 2026-10-30 algorithm-efficiency and GPU-residency implementation

The algorithm-efficiency and GPU-residency plans are consolidated in
`docs/plans/algorithm-efficiency-and-gpu-residency.md`. The first bounded optimization is the
scientific Hausdorff path: sparse sets use pairwise scans, while denser sets use the existing exact
anisotropic CPU EDT above a conservative measured threshold. Boundary F1 uses an exact row-indexed
candidate search with pairwise fallback for small sets and near-maximum radii. Extreme spacing uses
a robust `hypot` path; ordinary spacing retains the prior fast `mul_add`/`sqrt` calculation.

The latest 256×256 density sweep measured Hausdorff at 5.477 ms direct versus 2.436 ms hybrid at
1/32 density (2.25× faster), while 1/64 remained effectively even (1.515/1.516 ms). The latest
512×512 sparse 1/4096 run measured direct/hybrid at 0.342/0.344 ms; dense 50% masks measured 2.736
ms at 256×256 and 12.728 ms at 512×512 with reference comparison explicitly skipped above its
runtime cap. A 64×64 checkerboard was about 70× faster with EDT. Results are host-specific and the
threshold is intentionally conservative. Science tests (38), the public facade scientific workflow
test, warnings-denied science Clippy, formatting, and both release benchmark binaries passed.
Detailed contracts and raw samples are in
`docs/audits/2026-10-29/algorithm-efficiency/verification.md`. The repository-wide capability audit
and further implementation slices remain open; no public API changed. Dense CPU Lucas–Kanade uses a
separable row-ring accumulation at radius 5 and above, improving release medians 28× at 320×240 and
29× at 640×360. GPU dense flow now uses a three-pass separable moment sum for radii >=5 while
retaining the direct one-pass shader at r1/r3. Strict Metal tests cover radii 1/3/5/9/16, flat and
low-contrast fields, exact borders, and a near-cutoff singularity case. Eleven-sample paired GPU
benchmarks show the separable path faster at all tested r>=5 cases: 640×360 r5/r9/r16 submit-to-ready
2.203/1.306, 5.204/1.776, and 11.089/1.932 ms; Full HD r5/r9/r16 15.266/7.677, 40.822/11.021, and
113.524/13.105 ms (direct/separable). The two full-size RGBA32Float maps use 63.3 MiB at 1920×1080;
measured results include both input uploads and apply to the tested M1 Pro Metal adapter. The
one-pass workgroup cache was benchmarked and removed after losing to direct at all tested radii.
Detailed numeric tolerances, GPU/CPU timings, scratch cost, and required-GPU evidence are in
`docs/audits/2026-10-30/algorithm-efficiency/dense-optical-flow-verification.md` and
`benchmarks/README.md`.
Boundary F1 now uses an exact row-indexed candidate search for dense/local-radius workloads, with a
measured pairwise fallback for small sets and near-maximum radii. A dense random 256×256 case fell
from about 1.30 s to 8.31 ms; 128×128 checkerboard fell from about 91 ms to 0.82 ms. Tests cover
quotient rounding, overflow, image edges, and thresholds around the image diagonal. Full details are
in `docs/audits/2026-10-29/algorithm-efficiency/boundary-f1-range-lookup-verification.md`.

## 2026-10-29 release-readiness performance continuation

The readiness plan is a living audit, not a release declaration. This pass removed the
per-label O(KP) scan from 2D/3D region tables (up to 233x/178x on dense-label fixtures), removed a
3.69 MB temporary F32 input materialization from aligned model-bound ONNX graph calls, and removed
per-cell neighbor-vector allocations from CPU connected components (1.7–2.5x in three 2D fixtures,
1.17x in one 3D fixture). Exact facade oracles cover sparse labels, aligned/unaligned ONNX tensor
bits, and 2D/3D connectivity modes.

`CARGO_NET_OFFLINE=true nix develop --command make ci` passed formatting, warnings-denied Clippy,
all workspace/all-target tests, 67 wgpu backend tests, every registered example and decoded-pixel
oracle, and a fresh external facade consumer. A separate `MOTIONFORGE_REQUIRE_GPU=1` workspace run
passed before the final CPU connected-component change; the integrated `make ci` after that change
also executed and passed the GPU backend tests. ONNX and region-table benchmark methodology and
remaining Multifocus/provider/package/hosted-CI work are tracked in
`docs/plans/release-readiness-0.1.md`.

## 2026-10-29 performance profile and compact contours

Object Marker contour output now uses two `u32` words per edge slot. The decoder reconstructs the
same signed doubled area from its ordered grid corners, so cycle IDs, rank order, labels, winding,
and returned rings remain unchanged. This removes the redundant GPU area buffer/pass and cuts fixed
contour readback by one third: 7,372,800 bytes at 640x360 and 66,355,200 bytes at 1920x1080. The
complete Object Marker readback is 8,294,404 / 74,649,604 bytes. Strict GPU tests passed: 26 Object
Marker, 8 node, and 3 contour integration tests. Repeated full-HD timings overlapped the prior run;
the verified improvement is transfer volume, not a claimed stable latency increase. Visual review
of the refreshed autosplit images found intact disk boundaries and contours.

The nine-source Panorama layout was exercised at 1024x1024 with a shuffled input order; placements
exactly doubled from 512x512, status was Ready, and execution used 72 MiB of per-source feature
buffers. A coarse-luminance cache candidate was tested and reverted after failing to produce a
reliable end-to-end win at both resolutions. Multifocus profiling found four slow registration
pairs at 0.505–0.632 s each; GPU registration remains an architectural follow-up because graph crop
and warp extents are fixed before execution. The remaining release blockers are representative
ONNX/provider evidence, hosted CI, and dependency distribution. See the readiness plan for full
measurements and verification commands.

## 2026-10-29 release readiness and GPU performance follow-up

The exact scientific Euclidean distance transform is now separable O(P) CPU work and retains its
anisotropic units and edge semantics. Panorama computes luminance/high-pass features once per source
on GPU and reuses them across pair checks; the warmed nine-source release case fell from 12.616 s
to 0.800 s (about 15.8x) with the same one-submission layout and pixel oracle. Object Marker now
uses tile-local GPU component propagation and parallel component/watershed status reductions; its
default-budget 1920x1080 sparse/grid cases complete in 0.377/0.570 s, about 6x faster than the
earlier 512-round baseline, with status, labels, rings, and readback size preserved.

Integrated `make ci` passed formatting, workspace Clippy, all workspace/all-target tests,
`make examples-quality`, and a fresh external facade consumer. The full workspace test suite also
passed with `MOTIONFORGE_REQUIRE_GPU=1` on the available Metal GPU. Visual review found no new
Panorama seams or Object Marker segmentation/contour defects.

MotionForge remains experimental and unpublished. Release packaging is not ready: a facade-only
`cargo package --no-verify` dry run fails because its sibling dependency `motionforge-algorithms`
is not published. Internal crates need an ordered registry release or the project must adopt a
Git/workspace distribution route; no hosted CI workflow is configured. Multifocus and ONNX have
only synthetic/current fixture benchmarks, so broader representative workload evidence remains
open. See `docs/plans/release-readiness-0.1.md` for the gates and exact evidence.

## 2026-10-29 order-independent GPU panorama

The panorama follow-up removes dependence on input order while preserving `PanoramaNode` and the
single `RenderGraph` API. The selected design evaluates undirected image pairs on the GPU, validates
actual overlap content, solves source poses on the GPU, and checks redundant edges before blending.
Registration uses GPU downsampled coarse candidate scoring and local full-resolution refinement;
pair content is checked with luminance and local high-pass correlation. GPU pose selection weights
accepted edges by full-resolution content score, and weaker contradictory redundant edges are
rejected while stronger contradictions remain typed failures. The required-GPU panorama suite
passes 21/21, including a strong inconsistent-cycle case, the 512×512 off-grid case, and a
nine-source shuffled fixture with exact caller-order placements. The nine-source example completes
in one submission with 229 graph passes, 20 allocation slots, 18 peak live resources, and a
12.0-second measured execution on the
current device. `verify-examples` passes and the visual oracle found all four markers and six joins
continuous, without visible gaps or doubled edges. Full audit evidence is in
`docs/audits/2026-10-29/panorama-unordered/verification.md`.

## 2026-10-29 library API unification audit

The library API audit spans 21 capability areas and is complete. `RenderGraph` remains the single
composition surface. The universal unordered `PanoramaNode::new(Vec<TextureId>)` implementation
declares all-pairs registration, GPU pose solving, weighted RGBA and weight accumulation, and one
final resolve in one graph submission. The current nine-capture example, integration tests, and
quality gates pass. The capability matrix and per-area evidence are in
`docs/audits/2026-10-29/api-unification/implementation-plan.md`.

## 2026-10-29 Multifocus graph node and registration optimization

`motionforge::graph::MultifocusNode` now packages owned RGBA8 frames, adjacent registration,
automatic crop, native GPU warps, focus fusion, optional contrast, and sharpening behind the
existing `GraphNode`/`RenderGraph::attach` API. The example only decodes frames, configures and
attaches one node, executes the graph, and writes the image and registration manifest. Attachment
performs bounded CPU registration/crop control synchronously; it does not submit GPU work. The
pre-aligned `FocusStack` algorithm remains available as the lower-level graph operation.

The example estimator uses a phase-correlation translation seed with ambiguity/quality gates and
retains the original exhaustive similarity search as fallback. Release benchmark results for the
15-image fixture and eight workers: the concurrent 14-pair batch improved from 1.213s median /
1.239s p95 to 0.634s / 0.635s (about 1.9x). The first pair takes 0.564s / 0.567s because it uses
the exhaustive fallback. The 200-round cap is unchanged; fast accepts use 22 refinement rounds.
The earlier 40.268s measurement was a sequential debug run. `make examples-quality` runs the debug
example; attachment plus graph lowering took 4.079s in this verification.

The current crop is 1208x906 (target 1213x912), graph plan 291 passes, 122 logical allocation slots,
92 peak live resources, and GPU execution 0.499s. The logical resource count is not physical VRAM
measurement. CPU-oracle max pixel error was 5; detail energy rose from 5,993,493 to 10,794,056
(+80.1%), adjacent edge support was 0.920, and direct-vs-cumulative closure was 1.747px. Strict GPU
execution passed with a mandatory adapter, 63/63 tests; `make examples-quality`, workspace clippy,
and formatting passed.

Visual review of `examples/multifocus/input/frame-001.jpg`, `frame-015.jpg`, the generated
`examples/multifocus/output/frame-001.png`, and `examples/multifocus/reference/pano_etalon.png`
found preserved microscope composition and combined focus-plane detail, with no black/transparent
crop edges or new obvious seams, doubled edges, halos, or ringing. The output remains softer and
lower in contrast than the supplied reference; contrast enhancement is disabled. The estimator is
not ITK parity, the phase-seeded ambiguity screen does not refine every lower-scoring basin, and
similarity transforms cannot remove parallax or subject-motion artifacts. GPU similarity scoring
is plausible, but tight crop extents require a staged control/replan capability not provided by the
current graph plan. See
`docs/audits/2026-10-29/multifocus-node-registration/verification.md` for complete evidence.

The Object Marker and Multifocus semantic graph nodes are implemented. Panorama now has a
universal unordered all-pairs node with a fixed-canvas GPU path; exact-union remains an advanced
staged path.

The earlier 640x480 pre-aligned focus-stack slice is superseded by this 15-frame example. Its
underlying `FocusStack` contract remains available for callers that already have aligned textures.

## 2026-10-29 earlier universal ordered GPU PanoramaNode (superseded)

The predecessor implementation accepted ordered adjacent captures and is superseded by the
order-independent all-pairs node documented above. Its historical tests and resource constraints
remain relevant to the shared weighted-RGBA stitch and layout/status output.

Required-GPU facade tests pass for N=1,2,4,7 plans; the seven-image 64×64 fixture matches an
independent CPU weighted-RGBA oracle at every pixel. Ambiguous registration emits a typed edge
status and transparent output. A metadata-only 3840×2160 plan verifies 2D dispatch bounds. The
layout is explicitly readable (`STORAGE | COPY_SRC`); no control or pixel readback occurs during
attachment or graph execution. Each individual storage binding must fit the backend limit; the
implementation checks WebGPU's guaranteed 128 MiB minimum before graph mutation. The final
unordered implementation and current visual/example evidence are recorded in
`docs/audits/2026-10-29/panorama-unordered/verification.md`.

## 2026-10-28 GPU panorama foundation

`motionforge::algorithms::PanoramaRegistration` declares integer translation registration between
two same-size RGBA8 frames with GPU phase correlation and hierarchical peak reduction. Its graph
ends in a 1x1 RGBA32Float texture; the application reads and decodes its 16-byte control texel.
`PanoramaStitch` consumes that decoded translation and builds a feathered union canvas on the GPU.
Registration requires power-of-two dimensions of at least 8x8, and accepts only estimates with a
30% or greater overlap.
The reported shift describes content movement; stitching places the current frame at the inverse
shift. Graph-local texture IDs require re-uploading both source frames into the stitch graph.

The public example uses two checked-in 512x256 crops with a known 128-pixel shift from one synthetic
640x256 textured scene. Its verifier checks decoded output pixels against the CPU stitch oracle,
origin and extent, exclusive regions, seam continuity, and a single high-contrast edge. A measured
run reported 82 registration passes and one submission, followed by three stitch-graph passes and
one submission. Each graph uploaded 1,048,576 source bytes; registration read back only 16 control
bytes. Observed stage times were 1,246.964 ms for registration and 141.219 ms for stitching in one
run, not a steady-state benchmark. This is a bounded translation-and-feather foundation, not legacy
SIFT/RANSAC registration, graph optimization, parallax correction, Graph Cut, or multiband blending.
See `docs/audits/2026-10-28/panorama/verification.md`.

## 2026-10-28 GPU 2×2 panorama grid (superseded)

The early `PanoramaGridAlignment` and `PanoramaStitch::add_grid_to_graph` APIs solved and blended a
four-input grid with one sampled-texture pass. That historical pass was bounded by the backend
sampled-resource limit; this was never an input-count limit for the current semantic API. The
advanced grid helpers remain available, while `PanoramaNode::new(Vec<TextureId>)` now handles
arbitrary ordered source counts with sequential GPU accumulation. Historical evidence remains in
`docs/audits/2026-10-28/panorama-grid/verification.md`.

## 2026-10-28 Object Marker GPU segmentation slice

The scalable binary contour edge path now runs entirely in the existing render graph: parallel
cell-edge emission, local successor linking with an explicit diagonal-saddle rule, pointer-jump
cycle identity and ordering, signed integer area, and lossless corner compaction. The only host
work after buffer readback is validating and serializing GPU-produced records into ordered rings.
An independent CPU edge-topology oracle covers all 4x4 masks; strict GPU fixtures compare diagonal
saddles, holes, nested islands, and thin lines. Strict GPU rectangle runs completed at 640x360 in
80.756 ms with 14,745,600 bytes read back and at 1920x1080 in 501.636 ms with 132,710,400 bytes;
both returned four corners and the expected cell area. Full HD is therefore a tested supported
extent, though the measured latency is not real-time throughput. Binary and watershed-label
contours now use the same scalable cell-edge pipeline; label cycles stay separate on GPU, and
readback returns ordered rings tagged with the corresponding label. The former serial
pixel-center polygon builders and shader were removed. The new maximum is 2,097,152 pixels based
on a 128 MiB per-binding limit; larger memory requirements and adversarial full-resolution
patterns still need measurement. See
`docs/audits/2026-10-28/object-marker-scalable-contours/decision.md`.

The first release contour benchmark covers six deterministic 640x360 masks. Packing each output
edge from four u32 words to three reduced readback from 14,745,600 to 11,059,200 bytes (25%) while
keeping estimated scratch storage at 36,864,000 bytes and graph passes at 48. Checkerboard warmed
measurement fell from 23.17 ms to 18.25 ms in the initial comparison, but subsequent five-sample
packed medians were 17.1 ms and show meaningful run-to-run variation. The timing evidence does not
establish a general GPU-time improvement; the demonstrated win is reduced readback at unchanged
storage and topology.
The benchmark command and fixture definitions are in `benchmarks/README.md`.

Object segmentation now has graph-native HSL and Gaussian adaptive masks, elliptical binary
morphology, four-connected hole fill, distance and peak detection, marker fallback, component
labeling, and a bounded GPU marker watershed. The touching-disk example checks distinct labels,
boundaries, and convergence. Binary morphology's previously reversed threshold/binary uniform
fields were corrected and covered by a GPU regression test. All intermediate autosplit resources
remain on the GPU; final output readback is explicit. Component and watershed iteration budgets
require checking status, including nonconvergence and missing marker states.

This is not full AS parity or a production-ready Object Marker: Euclidean distance differs from
OpenCV mask-5, Gaussian and HSL quantization/shift semantics differ, and the synchronous watershed
is not OpenCV's queue algorithm. The direct kernels and serial convergence checks are not yet
benchmarked on production images. Cell-edge contours use pixel-cell coordinates and preserve
holes, unlike the removed external-only pixel-center API; real AS fixture comparisons are still
required. See
`docs/audits/2026-10-28/object-marker/hsl-selection.md` for evidence and visual review.

## 2026-10-28 bounded GraphSession host-staged external execution

`GraphSession::new_host_staged` and `GraphSession::process_host_staged` now execute the existing
host-staged external graph contract through the ordinary high-level session. The session keeps
the same wgpu backend for the GPU prefix, `ImageToTensor` readback, external invocation,
`TensorToImage` upload, and GPU suffix. A final `ImageToTensor` conversion is required so the
completed output payload has an explicit validated host boundary before the frame slot is retired.
The public facade returns a typed `HostStagedProcessingError<E>` and a
`SegmentedExecutionReport`; provider and ONNX Runtime handles remain private to their adapters.

The bounded mode currently accepts one 2D `Rgba32Float` input/output, static contiguous F32 NHWC
host tensors, no buffers or temporal history, and synchronous one-frame processing. It is an
explicit host-staged path and reports its copies; it does not claim provider-native execution,
physical memory aliasing, or zero-copy. The ordinary asynchronous texture-only constructors keep
their existing capability errors for external/tensor plans.

## 2026-10-28 S3.1 chunk-native OME-Zarr execution

The optional `ome-zarr` facade now exposes `motionforge::io::OmeZarrDataset`. `open` reads only
`.zgroup`, `.zarray`, and `.zattrs`; it does not materialize pixel payloads. The handle validates
the supported local one-scale, uncompressed, little-endian U16 Zarr v2 contract and provides typed
single-chunk read/write operations with exact padded chunk-size checks.

`ZarrExecutionConfig` and `OmeZarrDataset::process_chunks` process chunks in deterministic
`T,C,Z,Y,X` row-major order. The current bounded operator keeps one decoded payload alive at a
time, reports processed chunks and encoded bytes, and preserves the descriptor, axis order, and
physical calibration in the output dataset. Short payloads, zero residency, metadata mismatch,
missing chunk files, and filesystem failures remain typed `ScientificFormatError` values.

`examples/scientific_chunked` and its verifier exercise metadata-only open, threshold processing,
output readback, calibration preservation, chunk counts, byte counters, and peak residency. The
older `read_ome_zarr` convenience function intentionally remains a full-frame materializing API;
it is not used as evidence for the bounded executor.

## 2026-10-28 facade and runtime-boundary audit

The facade now exposes the typed pointwise fusion contract through `motionforge::graph`, including
operation, alpha, numeric-domain, precision, evaluation, and fusion error types. `EffectChain`,
`EffectContext`, `EffectError`, and `EffectNode` are no longer flat root exports; they remain
available under `motionforge::advanced` as the explicit unary-effect compatibility adapter.
`RenderGraph` remains the sole composition API.

The remaining large runtime items are deliberately not marked complete: GraphSession's new
host-staged mode is bounded to the contract above; native tiled lowering is bounded to its documented
backend contracts, physical driver-memory aliasing is not proven by wgpu, and provider-native
ONNX zero-copy is not implemented. Scientific formats remain limited to the documented local
one-scale U16 chunk executor; compression, pyramids, remote stores, and GPU operators are not
implemented. These boundaries are implementation debt or hardware/provider
feasibility work, not claims hidden behind capability metadata.

## 2026-10-28 bounded GPU runtime hardening

`RenderPlan::select_execution` now chooses an ordinary full-frame schedule when the checked output
byte estimate fits an explicit `AutoTilePolicy::max_output_bytes` threshold, and otherwise returns
a validated `TileExecutionPlan`. This threshold does not bound graph-wide allocations or physical
GPU memory. The selection is backend-neutral; a backend still decides whether its tile ABI is
executable and returns a typed error when it is not.

`RenderPlan::explain_pointwise_fusion` exposes every inspected adjacent pair, including typed
barrier reasons for unknown shaders, resource mismatches, and semantic incompatibilities.
`FusionReport` now records inspected pairs, candidates, barriers, and pass counts around the
executable bounded fusion rewrite. This remains semantic fusion for registered pointwise
operations, not arbitrary WGSL fusion.

Allocation reporting remains deliberately honest: logical slot reuse and pooled resource-handle
reuse are observable, while driver-level physical-memory aliasing remains an explicit unsupported
capability on wgpu. No new API changes that boundary.

## 2026-10-27 graph-first composition migration

The pre-0.1 composition cleanup is complete. `RenderGraph` is the sole public composition API and
`GraphSession` is the high-level wgpu runtime for upload replacement, bounded submissions, ordered
readback, streaming, multi-output results, and temporal state. The obsolete `Pipeline`,
`WgpuPipeline`, `PipelineError`, `FrameProcessor`, and `WgpuProcessingSession` surfaces are removed.
`EffectChain` remains only under `motionforge::advanced` as a unary-effect adapter. Migration
evidence is recorded in `docs/audits/2026-10-27/remove-pipeline/decision.md`.

## 2026-10-27 native tiled execution

The wgpu and macOS Metal backends now execute the neutral tile-coordinate ABI for supported 2D
texture compute passes. `TilePassCompatibility` distinguishes independent `Pointwise` work from
bounded-neighborhood `HaloAware { halo }` work. The neutral `TileExecutionPlan` validates the
pass-major/row-major schedule, core ROI, clipped source ROI, required halo, workgroup dimensions,
image extent, and selected `BorderPolicy` before backend submission. A dispatch writes only its
core ROI; the source ROI and halo describe which input pixels the shader may read.

The native wgpu slice is deliberately bounded. It accepts D2 `Rgba8` textures, one matching input
texture and output texture, `Clamp` borders, and one command encoder/submission for the complete
tile schedule. Registered pointwise WGSL sources use group 0 binding 2 for a 48-byte tile block
containing core/source origins and extents, image extent, and border policy. Built-in horizontal
and vertical Gaussian shaders use a 304-byte block with the same ROI fields plus radius and
weights. A tile plan never falls back to the ordinary full-frame shader. Unsupported formats,
non-clamp borders, history/conversion steps, mixed or buffer passes, invalid resource shapes, and
missing tile-coordinate shader sources return typed `WgpuBackendError::UnsupportedTileExecution`
with pass context.

`MetalBackend::register_tile_msl` registers a dedicated MSL kernel and separate tile pipeline
cache namespace. Metal binds ordinary pass parameters at buffer 2 and a stable 96-byte tile block
at buffer 3 containing core/source windows, edge padding, image extent, encoded border policy,
halo, and constant-border color. The registered kernel dispatches only the core ROI with its
declared workgroup size, and all setup uploads and tile dispatches share one command buffer.
Missing dedicated MSL sources return typed `MetalError::MissingTileShader`; Metal never substitutes
the ordinary full-frame shader. The ABI can carry Clamp, Mirror, Wrap, Constant, and Transparent
border policies; the executable native tests currently prove Clamp behavior.

Executable GPU tests cover non-aligned partial-tile pointwise inversion and two-pass Gaussian blur
on a 19x13 image for wgpu, each against an independent CPU reference. The wgpu tests require one
submission and verify 9 and 18 deterministic dispatches respectively. Native macOS Metal tests
cover a 5x3 partial-tile pointwise copy, a 3x3 Clamp-border halo blur, the six-dispatch schedule,
the stable 96-byte ABI, and the missing-shader boundary. The `examples/tiles` example remains the
portable CPU-reference demonstration; `make examples-quality` verifies its decoded pixels and
the visual oracle confirms preserved edges without tile seams.

## 2026-10-27 ONNX/Nix host-staged acceptance

The Nix development shell now includes `pkgs.onnxruntime` and discovers the packaged shared
library by the portable `libonnxruntime*` prefix rather than assuming a Darwin or Linux filename.
Unless the caller already provides `MOTIONFORGE_ONNX_RUNTIME`, the shell exports the discovered
regular file and mirrors it to `ORT_DYLIB_PATH` for direct `ort` loading. The package remains a
development-shell dependency only; Cargo does not bundle or redistribute the runtime.

The real `motionforge-onnx` `host_staged_wgpu` acceptance test executes successfully in the Nix
shell with `MOTIONFORGE_REQUIRE_ONNX=1 MOTIONFORGE_REQUIRE_GPU=1`. It verifies the Add-plus-ReLU
provider bytes, two GPU submissions, one provider invocation, 32 readback bytes, 16 upload bytes,
and three host copies. Outside Nix, normal mode reports an explicit runtime skip, while strict
ONNX mode fails with the typed runtime-unavailable error as required. This acceptance slice does
not change tiled execution.

## 2026-10-27 graph runtime Slice 7 CUDA zero-copy contract boundary

Slice 7 now has a typed CUDA zero-copy proof boundary exposed by the optional ONNX adapter. The
facade exports `CudaZeroCopyRuntime`, `CudaZeroCopyCertificate`, and `CudaZeroCopyError` from the
root, `motionforge::inference`, and `motionforge::graph` namespaces when the `onnx` feature is
enabled. `CudaZeroCopyError` preserves the underlying neutral `ZeroCopyError` through
`Error::source()` and contains no dynamic error type.

`CudaZeroCopyRuntime::from_environment()` performs only provider-runtime discovery. A normal run
returns an explicit `Ok(None)` skip when the CUDA feature/provider runtime is unavailable; with
`MOTIONFORGE_REQUIRE_ZERO_COPY=1` (or `true`/`TRUE`) the same absence is returned as a typed
error. The certificate validates CUDA backend identity, provider identity, external allocation
capabilities, shared ownership, matching device/event synchronization, completed leases, and
zero host-copy metrics. Synthetic certificate fixtures are contract tests, not runtime evidence.

This slice does not claim that native wgpu allocations are CUDA allocations, does not load or
fake a CUDA provider/device, and does not execute a CUDA ONNX model. The real provider-specific
proof remains blocked until a compatible CUDA ONNX Runtime, CUDA device, allocator import path,
I/O binding implementation, and executable backend/provider synchronization test are available.
The existing wgpu-to-ONNX path remains host-staged and must not be described as zero-copy.

## 2026-10-27 graph runtime Slice 6 semantic shader fusion

Slice 6 closes the backend-neutral semantic fusion contract and its current executable evidence.
Fusion is driven by typed `PointwiseSemantics`, not by parsing, concatenating, or rewriting
arbitrary WGSL. The semantic record declares the operation identity, source and destination
channels, alpha behavior, numeric domain, arithmetic precision, parameter-block size, auxiliary
resource count, side effects, and an explicit barrier flag. The initial operation vocabulary is
`Exposure`, `Gamma`, `Levels`, `ColorMatrix`, `Clamp`, and `TransferFunction`.

`RenderGraph::register_pointwise_wgsl` retains the original WGSL for ordinary execution and
associates it with the semantic contract needed by the optimizer. Known built-in shader names
also receive conservative built-in semantics. `RenderPlan::validate_pointwise_fusion` accepts
only adjacent single-input/single-output compute passes with one shared intermediate texture,
matching workgroups and formats, compatible channel flow, matching alpha/domain/precision
semantics, valid parameter sizes, no auxiliary resources, no side effects, and no barrier.
`RenderPlan::fuse_pointwise` then emits one generated WGSL pass, concatenates the typed parameter
blocks in operation order, refreshes the ordered plan steps, and records the fused operation
metadata.

Unknown or unregistered shaders, upload/buffer/mixed/external passes, non-adjacent or
multi-resource passes, resource or workgroup mismatches, format/channel mismatches, incompatible
alpha/domain/precision contracts, invalid parameter lengths, auxiliary-resource use, side
effects, and explicit barriers remain fusion barriers. This is a conservative correctness
boundary, not a promise to fuse arbitrary custom shaders.

The semantic registration types are re-exported through `motionforge::graph`, and the facade test
registers a custom semantic contract without naming an implementation crate. Built-in default
semantics and compiled-plan optimization remain the currently verified execution paths; this does
not claim arbitrary WGSL fusion.

The neutral contract is covered by three focused tests: a known-candidate test, a three-operation
semantic chain test, and rejection tests for barriers, alpha mismatches, and format mismatches.
`TraceBackend` provides executable evidence through `TraceEvent::EncodeFusedPointwise`, including
the generated shader identity and operation order. The wgpu backend has executable integration
evidence for exposure-plus-gamma equivalence against the unfused plan and for the identity-LUT
color-grade path. These tests prove only the covered combinations; they do not establish that
every semantic operation, pixel format, or custom WGSL contract is fused on every adapter.

The focused candidate test originally used a 16-byte parameter block for `Levels`, whose declared
semantic ABI requires 32 bytes. The fixture now supplies the valid 32-byte block; no production
behavior was changed by that correction. Generic wgpu fusion beyond the covered paths, broader
precision/format coverage, and fusion runtime metrics remain follow-up work.

## 2026-10-27 graph runtime Slice 5 executable tile ABI gate

Slice 5 now has a formal executable-ABI boundary. `RenderPlan::lower_tiles_with_border` produces
an explicit `TileExecutionPlan` containing deterministic pass-major/row-major dispatches. Each
`TileDispatch` carries the pass index, tile window, core ROI, source ROI including halo, border
policy, compatibility class, and workgroup dimensions. `TileExecutionPlan::validate` checks the
full schedule before a backend receives it, so a backend cannot silently replay a full-frame
shader for every tile.

`TraceBackend` is the executable neutral proof: `Executor::execute_tiles` validates the plan,
records one `EncodeTileDispatch` event per ABI dispatch, submits once, and reports tile coverage.
The wgpu regression test runs a valid one-tile plan through the real `Executor::execute_tiles`
path and requires `WgpuBackendError::UnsupportedTileExecution` with both the render-plan pass
index and human-readable label. This proves that the current wgpu boundary rejects the missing
tile-coordinate shader ABI instead of returning success or silently dropping the schedule.

At the time of this Slice 5 entry, the native Metal bridge exposed the same explicit typed
`MetalError::UnsupportedTileExecution` capability boundary. The subsequent native Metal tiled
execution slice supersedes that boundary for registered MSL tile shaders; wgpu remains the
unsupported backend described above. Full-frame GPU, Trace ABI execution, and backend-specific
tile lowering remain distinct claims.

## 2026-10-27 graph runtime Slice 4 allocation reuse

Slice 4 closes the allocation-reporting boundary for the current wgpu runtime. Allocation
evidence is intentionally split into three levels:

1. **Logical slot reuse** is a neutral `RenderPlan` property. The allocation planner assigns
   compatible, non-overlapping transient resources to the same logical slot.
2. **Resource-handle reuse** is a backend property. `WgpuBackend` reuses compatible pooled
   texture and storage-buffer handles after the previous frame has completed and reports the
   observed reuse count through `AllocationReport::physical_resource_reuse`.
3. **Physical-memory aliasing** means that two backend resources share driver-managed memory.
   `WgpuBackend` does not expose or prove this capability: its
   `AllocationCapabilities::physical_memory_aliasing` is
   `AllocationCapability::Unavailable(AllocationCapabilityUnavailable::Unsupported)`, and
   `AllocationReport::physical_memory_reuse` remains unavailable rather than reporting a
   misleading zero.

The neutral API exposes `AllocationReuseLevel`, typed alias decisions, capability metadata, and
`ReportValue`-based allocation reports through `motionforge::graph`. The backend integration test
builds a graph with compatible non-overlapping transient textures, executes it twice, verifies the
logical reuse count, observes zero handle reuse on the first execution and pooled handle reuse on
the second, and asserts that no physical-memory aliasing claim is made. The test is GPU-aware:
normal runs report an explicit adapter skip, while `MOTIONFORGE_REQUIRE_GPU=1` turns adapter
absence into a failure.

This slice does not claim driver-memory aliasing, native heap/suballocation control, or cross-API
allocation import. Those require a backend-specific proof of descriptor compatibility, ownership,
synchronization, and lifetime and remain outside the current wgpu capability boundary.

## 2026-10-27 graph runtime Slice 3 host-staged ONNX execution

Slice 3 wires the existing feature-gated `OnnxExternalExecutor` into the executable wgpu host
staging path without adding a second runtime API. A concrete invocation is
`SegmentedExecutor<WgpuBackend, OnnxExternalExecutor>::execute_host_staged_with_bridge` with
`WgpuHostTensorBridge`: the GPU prefix submits first, the bridge reads an actual RGBA32Float
texture into a validated host `HostTensorPayload`, ONNX Runtime executes the CPU model, the bridge
uploads the provider bytes into the suffix texture, and the suffix submits afterward. The final
readback in the acceptance test verifies both the provider payload and the uploaded suffix result;
the test does not use a fake provider.

The supported Slice 3 ABI is static contiguous F32/NHWC host staging for 2D RGBA32Float textures.
The CPU provider remains feature-gated at the public facade and `ort` stays private to
`motionforge-onnx`. Typed adapter, bridge, and segmented-execution errors are preserved. The
adapter's typed `InferenceReport` retains provider, fallback, inference-time, and transfer-byte
metrics; `SegmentedExecutionReport` retains GPU submission, provider invocation, host-copy, and
readback/upload metrics. Provider-specific device interop, physical-memory aliasing, and
provider-specific zero-copy remain later slices.

The real acceptance test is `motionforge-onnx`'s `host_staged_wgpu` integration test. It uses a
deterministic Add-plus-ReLU ONNX fixture and an independent expected vector. Missing ORT or GPU
is an explicit environmental skip in normal runs; `MOTIONFORGE_REQUIRE_ONNX=1` and
`MOTIONFORGE_REQUIRE_GPU=1` turn those prerequisites into failures.

## 2026-10-27 graph runtime Slice 0 contract freeze

The neutral graph now exposes `RenderPlan::steps()` as the canonical ordered execution view.
`PlanStep` keeps ordinary passes and image/tensor conversions together with stable typed step
identities, while `passes()` and `segments()` remain compatibility projections. Conversion
steps are included in logical texture lifetime inspection and plan cache identity; no backend
execution is claimed by this contract slice.

`GraphInputs` and `GraphOutputs` provide deterministic ordered typed bindings, and
`ExecutionReport` distinguishes observed metrics from `ReportUnavailable` values. The public
`GraphError::ZeroCopy` path now contains `ZeroCopyError` directly and preserves it as an error
source, with no boxed dynamic zero-copy error. `RenderPlan::segments()` and GPU subplans use the
canonical ordered `PlanStep` range, so tensor conversions are preserved rather than silently
dropped; output pruning removes dead conversion steps and declarations. `ExecutionReport` and
its report value types are available through the canonical `motionforge::graph` namespace.
Slice 0 intentionally does not add `OutputValue`: typed `OutputResource`/`OutputBinding` are the
selection boundary until a later session owns real result payloads and readback metadata.
Focused neutral and facade contract tests cover ordering, output-name determinism,
unavailable-report semantics, typed errors, segmentation, and dead-conversion pruning.

## 2026-10-27 graph runtime Slice 2 conversion execution boundary

Slice 2 closes the ordered tensor-conversion execution contract. `TensorConversionExecution`
contains the validated image descriptor, tensor descriptor, layout, shape, scalar type, placement,
copy direction, and graph-local resource IDs that a backend must consume. `Backend` exposes
`execute_tensor_conversion` so an executor cannot silently skip a conversion while iterating over
ordinary passes. `TraceBackend` executes the ordered `RenderPlan::steps()` view and records each
conversion as a typed trace event.

The wgpu backend validates the conversion ABI and then returns the typed
`WgpuBackendError::UnsupportedTensorConversion` boundary because this slice does not own the
host-visible readback/upload protocol. The regression test runs a real plan through `Executor`,
asserts that the conversion is present in the ordered plan, and verifies that wgpu rejects it
instead of submitting or silently dropping it. This is an explicit capability boundary, not a
zero-copy or executable transfer claim.

The real `wgpu -> host tensor -> provider -> host tensor -> wgpu` readback/upload path, including
actual transfer metrics and provider synchronization, is Slice 3. The remaining runtime work is
executable tiles, generalized semantic fusion, physical driver-memory aliasing, and a
provider-specific zero-copy proof.

## 2026-10-27 direct graph-node completion slice

The graph-first completion audit now records the current three-phase boundary in
`docs/plans/graph-first-api.md`. `GraphSession` accepts packed 2D RGBA8, RGBA16Float, and
RGBA32Float textures, so HDR graph processing uses the same session contract instead of a separate
runtime path. `RenderPlan::allocation_inspection` reports conservative non-overlapping transient
alias candidates. Slice 4 adds backend evidence separately: wgpu proves pooled resource-handle
reuse after completion, while physical driver-memory alias decisions remain unavailable. This
distinction is enforced by tests and is not presented as physical aliasing.

`GraphSession::new_temporal` now executes the first bounded temporal runtime slice. It owns one
GPU history texture, requires `capacity = 1`, `history = 1`, no lookahead or latency, and exact
input/history/output descriptor equality. `SeedFromInput` records a GPU input-to-history copy in
the same encoder before the first temporal dispatch; continuous frames bind the published slot.
Output readback and output-to-history commit are recorded before submit, while the history slot is
published only after the submission is reported complete. `TemporalFrameReport` exposes the
selected `Start`, `Continue`, or `ResetHistory` action and generation. Unsupported temporal
requirements remain typed errors, and tensor conversion, buffers, ONNX, multi-output, and
zero-copy execution remain deferred.

GPU statistics now expose `EqualizationNode`, `AutoLevelsNode`, and `HistogramNode` through the facade. Their typed
outputs retain the equalized image, histogram, partial histogram, and LUT storage resources, and
the adapter validates input extent/format before mutating the graph. The lowering reuses the
existing WGSL stages and keeps the clear, histogram, reduction, LUT, and apply passes in one graph.
`AutoLevelsNode` carries its validated percentile range into the GPU LUT pass and is covered by
executable wgpu parity plus the `classic_processing` visual example.

Bounded GPU watershed now exposes `WatershedNode` with explicit in-place `BufferId` labels,
foreground input, iteration budget, and tie policy. It records one mixed storage dispatch per
configured propagation round. The current shader has no convergence reduction, so the node does
not claim a convergence report. Facade contract tests cover resource topology, parameters, shader
identity, transactional descriptor rejection, and typed buffer outputs. Existing backend tests
cover the standalone equalization and storage watershed paths; direct-node runtime parity remains
dependent on the broader GraphSession storage-buffer execution slice.

The direct graph facade now covers the existing algorithm-backed motion, FFT, phase-correlation,
temporal, rolling-shutter, stabilization, and flare-tracking builders through typed
`GraphNode` adapters. The generic `UnaryAlgorithmNode` delegates to existing neutral builders;
it does not duplicate shader implementation. CPU-only classic/scientific operations remain
explicitly outside the graph until they have a real resource and execution contract.

The single public `MorphologyNode` now supports binary and grayscale dilation/erosion plus
opening, closing, gradient, top-hat, and black-hat graph transforms. RGBA8/2D WGSL execution is
validated against independent CPU fixtures, including partial workgroups. HDR, 3D, production
tiling, and physical aliasing remain out of scope for this slice.

Statistics now has direct `EqualizationNode`, `AutoLevelsNode`, and `HistogramNode` adapters with explicit mixed
texture/storage outputs, and bounded GPU watershed has a direct `WatershedNode` with explicit
label/foreground buffers and convergence configuration. Region properties, connected components,
and scientific measurements remain CPU/scientific contracts until a graph-owned buffer/readback
execution path is implemented.

`GraphSession::preflight` now reports the actual selected output texture and descriptor and
rejects buffer, tensor/conversion, external/ONNX, temporal-history, and unsupported format or
dimension requirements before backend creation. It is a capability boundary, not a claim that
every graph resource kind is executable by the texture session.

The direct morphology graph slice now has a backend-neutral RGBA8 grayscale dilation/erosion
lowering backed by checked-in WGSL and validated against the CPU reference on non-aligned and
color-sensitive inputs. Binary configurations are rejected with a typed error rather than being
silently interpreted as grayscale. The visual example/quality-gate integration remains outside
this focused implementer slice.

The facade now also exposes direct graph adapters for the algorithm-backed motion, transform,
temporal, and flare-tracking operations that already had neutral graph builders: dense optical
flow, FFT, phase correlation, rolling-shutter correction, stabilization, temporal denoise/blend,
and luminance/confidence source tracking. The adapters preserve existing builder metadata and do
not duplicate WGSL or submit backend work. GPU statistics and bounded watershed remain explicitly
non-GraphNode contracts until they expose composable graph-local buffer and multi-output builders.
The facade contract is covered by `crates/motionforge/tests/algorithm_nodes.rs`.

## 2026-10-27 graph-first three-phase implementation slice

Phase 1 now enforces graph provenance for texture, buffer, tensor, and pass handles, rejects
foreign resources, and keeps `GraphNode` attachment transactional. The neutral optimizer now
retains mixed texture/storage-buffer dependencies when pruning for a texture output. Phase 3 has
an explicit `RenderPlan::texture_lifetimes` report for backend pooling/alias analysis.

The first public `GraphSession` runtime is available through `motionforge`: it compiles a graph,
applies safe plan pruning/fusion, replaces an upload payload, submits bounded wgpu work, and
returns ordered asynchronous readback. `examples/low_level_graph` exercises this facade-only
runtime. Tile lowering now rejects global, external, and unknown shader passes instead of silently
replaying them per tile; `RenderPlan::allocation_inspection` exposes conservative lifetimes and
peak live texture count for backend allocation policy. Full parity with temporal and
external-provider segmented execution, physical driver-memory aliasing, executable tile dispatch,
and proven provider zero-copy remains open and is not claimed by this slice.

## 2026-10-27 graph-first API migration

The graph-first migration is complete. `RenderGraph::attach` accepts any `GraphNode`, and
`EffectChainNode` composes a sequence of unary effects as a graph segment that can be placed
before or after multi-input operations such as `BlendNode`. `GraphSession` owns the high-level
runtime work for the compiled graph; backend integrations may use `Executor` directly. New
composition APIs must remain graph-native. The implementation plan is recorded in
`docs/plans/graph-first-api.md`; the original decision and constraints are recorded in
`docs/audits/2026-10-27/graph-first-api/decision.md`.

## 2026-10-26 temporal pipeline and graph adapter slice

The core facade now has a media-independent `Frame` containing an `ImageBuffer`, decode index,
and presentation timestamp. `GraphSession::process_frame` preserves that metadata, while
`GraphSession::process_stream` forwards completed frames incrementally to a caller-owned sink.
`ImageBuffer::from_raw` accepts every declared packed pixel format for transport and descriptor
construction; the stock wgpu processor still reports unsupported formats instead of silently
converting them.

`motionforge::graph::UnaryNode` adapts standard unary effects to the shared `GraphNode` protocol.
Graph hosts can compose a normal effect without calling `EffectChain::build` directly. Sequential
applications use a linear graph segment and the same `GraphSession` runtime as branching graphs.

## 2026-10-26 second API consolidation audit

The graph/session API now uses the canonical `motionforge::effects` namespace and keeps execution
behind typed session and executor contracts. A feature-off facade test proves that graph
construction remains available without compiling the wgpu backend.

The audit found no concrete workspace-crate paths in the facade's public signatures. Remaining
`add_to_graph`, `apply_rgba8`, and specialized `build_*` methods are deliberate lower-level
algorithm contracts re-exported under `motionforge::algorithms`; they are not additional normal
composition models. Unary graph composition is covered by `motionforge::graph::UnaryNode`, layer
composition by `BlendNode`, and multi-resource operations remain direct graph nodes. A future
pre-1.0 cleanup may reduce individual algorithm builder aliases, but removing them now would
discard useful backend-neutral construction hooks without reducing the two normal entry points.

## 2026-10-26 global API routing audit

The application-facing examples now follow the graph/session rule. Unary effects, color grading,
LUTs, custom WGSL, optical flare, warp, Sobel, stabilization, blending, ONNX, descriptors, FFT,
volumes, and temporal history all use `motionforge::graph::RenderGraph`; runtime examples use
`GraphSession` or the explicit advanced executor. The sequence helper converts decoded packed
frames into `ImageBuffer` values and routes them through the same graph/session path.

`EffectChain` remains only as an advanced unary-effect adapter and graph-construction helper for
specialized multi-pass and temporal examples. It is not a composition or execution model.

## 2026-10-26 canonical public API consolidation

The public usage model is now one composition surface and one runtime surface:
`motionforge::graph::RenderGraph` for unary, multi-input, multi-output, external, and custom GPU
operations, and `GraphSession` for ordinary wgpu execution. `EffectChain` remains under
`motionforge::advanced` only as a unary adapter. `motionforge::gpu` is transitional; new examples
and documentation use `motionforge::graph`.

`BlendNode` is the canonical graph-level compositing helper. Color-grade effects are ordinary
unary graph nodes. ONNX remains a graph node and no `InferenceEffect` abstraction is planned.

## 2026-10-26 ONNX first-class graph and provider planning slice

`InferenceNode::add_to_graph` now creates ordinary public-facade tensor resources and an
`ExternalInferencePass`, so ONNX graph construction no longer requires manually assembling the
neutral pass. The optional ONNX adapter exposes a shape-specialized `CompiledInferencePlan` and
reusable `InferencePlanCache`; executor reports now state whether the plan was reused. The
`motionforge-onnx` crate supports opt-in `cuda`, `tensorrt`, and `webgpu` feature-gated provider
registration in addition to the existing CPU/CoreML paths. Provider registration failures remain
typed and no provider feature is enabled by default. `examples/onnx_segmentation` now builds and
validates an ONNX graph using only `motionforge` imports, and the full examples quality gate
verifies it. S5/S6 and provider-registration S7 are complete. Physical S8 zero-copy is not claimed:
the current implementation still has no proven shared allocator/device/synchronization bridge
between native `wgpu` and ONNX Runtime. S8 remains gated on a real provider integration test that
records zero host payload copies.

The graph builder now rejects an ONNX binding/layout mismatch before recording the external pass;
the public example uses a matching NCHW descriptor. Strict workspace tests, workspace clippy,
feature-off compilation, and `make examples-quality` pass after this validation tightening. S9 is
complete as a validation and feature-boundary slice, while provider-specific production readiness
and physical S8 interop remain explicitly open.

## 2026-10-26 ONNX facade cleanup

The normal facade no longer exposes `InferenceNode`, `InferenceGraphNode`, runtime executors,
plan/cache keys, or the adapter ABI label. `OnnxModel::inference()` is now the model-bound graph
builder: it accepts graph tensor IDs, declares named output descriptors, returns
`InferenceOutputs`, and implements the shared `motionforge::graph::GraphNode` attachment protocol.
Typed `InferenceBuildError` and output lookup errors preserve failure categories. The legacy
adapter types remain internal to the optional ONNX crate while direct execution and the constrained
image `InferenceEffect` adapter are migrated in the next slice.

## 2026-10-26 ONNX Runtime CoreML provider

The optional `coreml` feature in `motionforge-onnx` enables only `ort/coreml`; the facade exposes
it through the opt-in `onnx-coreml` feature. CPU remains the default and CoreML is registered only
when an explicit CoreML policy requests it and the supplied ONNX Runtime advertises
`CoreMLExecutionProvider`. Required requests produce typed feature, availability, or registration
errors; preferred policies may fall back to CPU and expose that decision. Successful CoreML
sessions remain explicitly `HostStaging` with one input and one output copy. This is hardware-
accelerated provider selection, not device interop or zero-copy. Evidence is recorded in
`docs/audits/2026-10-26/onnx-zero-copy/g3-coreml-implementation.md`.

## 2026-10-26 ONNX CPU host-staging negotiation integration

The real CPU `OnnxExternalExecutor` now consumes the neutral zero-copy negotiation contract. It
advertises only host and backend-staging memory, with no native device allocation, provider I/O
binding, or cross-API synchronization capability. Strict graph `DeviceInterop` requests fail with
a typed interop error before input packing or `Session::run`; preferred requests return an
explicit `HostStaging` decision with one input and one output copy. `InferenceReport` exposes the
requested/actual provider and placement, fallback state, and copy counts. The existing real CPU
ONNX Runtime session and runtime environment behavior are unchanged. Evidence is recorded in
`docs/audits/2026-10-26/onnx-zero-copy/g1-g2-implementation.md`.

## 2026-10-26 ONNX RenderGraph zero-copy G0 contract

The neutral `motionforge::gpu` surface now exposes typed interop negotiation without claiming a
physical zero-copy implementation. `DeviceIdentity`, provider capabilities, memory/allocation
identities, synchronization tokens, leases, I/O binding plans, and execution reports are value
types with no `ort`, wgpu, Dawn, Metal, or native-handle dependency. Required requests reject a
capability gap; preferred requests report an explicit `HostStaging` fallback. Graph tensor
metadata accepts shared-external declarations for validation, but `RenderGraph::validate_zero_copy`
still rejects execution until a concrete adapter supplies and proves provider capabilities.

The contract covers exact device identity, contiguous aligned F32/NHWC binding validation,
allocation lifetime, backend/provider completion ordering, allocation identity, copy counts, and
interop cache identity. This is G0 only: no CPU adapter changes, physical import, I/O binding,
GPU provider, or zero-copy claim was added. Evidence is recorded in
`docs/audits/2026-10-26/onnx-zero-copy/`.

## 2026-10-26 ONNX RenderGraph G2 CPU provider

G2 completes the first real executable external provider. `motionforge-onnx` now implements the
neutral host-staged executor contract with an optional ONNX Runtime CPU adapter. The adapter owns
`ort` privately, loads a user-supplied runtime through `MOTIONFORGE_ONNX_RUNTIME` or normal runtime
discovery, performs real `Session::run`, and returns typed `HostTensorPayload` values through
`SegmentedExecutor::execute_host_staged`. `RuntimeConfig::from_env` parses
`MOTIONFORGE_ONNX_PROVIDER` and `MOTIONFORGE_REQUIRE_ONNX`; missing or incompatible runtime
libraries are typed failures, while non-strict integration tests report an explicit skip.

The checked-in test fixture generator creates a valid deterministic `Add(bias=1) -> Relu` ONNX
model. With ONNX Runtime 1.27.1 and `api-27`, the provider test executes both direct inference and
the full neutral RenderGraph segmented path, verifying `[-2, 2] -> [0, 3]`. The graph contract
still accepts only static contiguous F32 host/staging tensors. Device interop, provider-specific
I/O binding, GPU execution providers, and physical zero-copy remain deferred; no `ort` dependency
crosses neutral crates.
Evidence is recorded in `docs/audits/2026-10-26/onnx-render-graph/g2-implementation.md`.

## 2026-10-26 ONNX RenderGraph G0 neutral contract

`motionforge::gpu` exposes typed graph-owned tensor resources and `Pass::ExternalInference` without
importing `ort` or any concrete provider SDK. The contract accepts only static, contiguous `F32`
tensors in `Host` or `BackendStaging` memory; symbolic shapes, provider-owned/shared memory,
non-contiguous strides, and other scalar types are visible in the API and rejected with typed
errors until a lowering supports them. External passes carry model/signature identity, named
bindings, provider policy, and placement policy. Tensor resources participate in dependency
ordering, output liveness, and render-plan cache identity.

G1 adds `RenderPlan::segments` and the neutral `SegmentedExecutor`/`ExternalPassExecutor` contract.
It explicitly orders GPU submission, staging readback, external invocation, staging upload, lease
retirement, and the GPU suffix. `TraceExternalExecutor` proves this order and failure behavior
without a runtime or GPU. Plans without external passes retain the existing one-submit
`Executor` fast path. This is still an orchestration contract: it does not claim real staging
copies or ONNX Runtime execution; those remain G2. Evidence is in
`docs/audits/2026-10-26/onnx-render-graph/g0-implementation.md` and `g1-implementation.md`.

## 2026-10-26 scientific track S4 workflow references

The optional `scientific` facade now has four explicit namespaces below
`motionforge::scientific`: `metrics`, `registration`, `tracking`, and `volume`. The backend-neutral
CPU reference layer defines the hard semantics needed to validate scientific workflows: Dice/IoU
score two empty masks as one and a single empty mask as zero; boundary F1 uses a physical inclusive
tolerance; Hausdorff is zero for two empty sets and infinity for exactly one empty set. Bounded
integer translation registration maps moving coordinates into a calibrated reference space with
deterministic score ties. One-to-one tracking reports stable IDs, links, observed births, and
observed adjacent-frame deaths. The volume foundation includes owned binary volumes, 6/18/26
components, and spacing/origin-aware 3D region measurements.

`examples/scientific_workflow` is a public-facade-only fixture that writes semantic JSON and CSV
artifacts for probability thresholding, components, metrics, tracking, registration, and volume
measurements. It explicitly records `InferenceNode` as the executable external staging adapter:
G1 adds a neutral segmented graph orchestration contract and deterministic trace executor, while
G2 now provides a real CPU host-staged provider. No GPU scientific kernel, direct ONNX
interop, 3D watershed/morphology/distance transform/deconvolution, affine/deformable registration,
surface extraction, Arrow/Parquet, or Python bindings is claimed. Evidence is recorded in
`docs/audits/2026-10-26/scientific-track/s4-implementation.md`.

## 2026-10-26 scientific track S3 dataset and format adapters

The optional `scientific` facade exposes backend-neutral `motionforge::dataset` contracts for
canonical `T,C,Z,Y,X` metadata, physical calibration, bounded chunk geometry, deterministic
scheduling, and cross-tile label reconciliation. The optional `ome-tiff` and `ome-zarr` facade
features now add real file adapters through `motionforge::io`, without making either adapter a
default dependency.

`ome-tiff` writes/reads a valid multi-IFD OME-TIFF subset: uncompressed `uint16` grayscale planes,
`XYZCT` OME-XML, physical spacing, and origin plane positions. `ome-zarr` writes/reads a valid
Zarr v2 directory with `.zgroup`, `.zattrs` OME-NGFF 0.4 multiscales metadata, `0/.zarray`, and
uncompressed little-endian C-order chunk files. Both adapters reject unsupported scalar types and
storage modes with typed errors. OME-TIFF cannot preserve a logical `ChunkShape`; its read model
uses one `Y,X` plane per chunk, while OME-Zarr preserves the declared chunk shape.

`examples/scientific_formats` creates deterministic U16 OME-TIFF and OME-Zarr artifacts and the
example verifier reads both back through the public facade to compare pixels, dimensions, scalar
type, and physical calibration. S4 workflows remain unstarted. Evidence is in
`docs/audits/2026-10-26/scientific-track/s3-adapter-implementation.md`.

## 2026-10-26 scientific track S2 ONNX inference foundation

The optional `onnx` facade feature now isolates a new `motionforge-onnx` adapter from the default
build. It owns MotionForge `Tensor` values, explicit `NCHW`/`NHWC`/`CHW`/`HWC` conversions, model
SHA-256 descriptors, typed provider policies, host-staging placement, transfer/inference metrics,
and typed runtime failures. The first executable runtime path uses the current `ort 2.0.0-rc.15`
API with `default-features = false`, `load-dynamic`, and `api-27`; it loads a user-provided ONNX
Runtime shared library and never downloads binaries during a normal Cargo build. Required providers
fail explicitly, while preferred fallback is visible in the report. `OnnxExternalExecutor` connects
the adapter to the neutral segmented graph through typed host payloads. No `ort` type or error
crosses the facade or neutral crates, and direct device interop is explicitly unsupported until
ownership and synchronization contracts exist.

`examples/onnx_segmentation` is a deterministic policy/staging example with no model weights. It
records an explicit runtime skip rather than claiming inference coverage. Actual model execution is
covered by the generated Add/Relu fixture in provider integration tests and is available through
`OnnxModel::load`/`OnnxExternalExecutor` when a compatible runtime and separately licensed model
are supplied. S3 now has its adapter-independent dataset/chunk foundation; S4 is unchanged.
Evidence is in
`docs/audits/2026-10-26/scientific-track/s2-implementation.md`.

## 2026-10-26 scientific track S1 segmentation foundations

The first scientific slice is implemented behind the optional `scientific` facade feature. The
backend-neutral core now validates scalar types, named axes, tensor layouts/strides, physical
calibration, and affine coordinate metadata. The new `motionforge-science` crate owns typed
`BinaryMask`, normalized `ProbabilityMap`, canonical `LabelImage`, deterministic 2D 4/8-connected
components, spacing-aware Euclidean distance transforms, boundary sidecars, and calibration-aware
`RegionTable` measurements with stable CSV output. No ONNX, OME-TIFF/Zarr, tracking, 3D, or
backend-specific type was added. `examples/scientific_segmentation` produces owned input/output
fixtures and structured labels, distances, boundaries, CSV, and metrics; the public verifier
checks their semantics.

Focused S1 evidence is recorded in
`docs/audits/2026-10-26/scientific-track/s1-implementation.md`.

## 2026-10-26 GPU storage, reduction, and async execution slice

The neutral graph now supports validated byte-addressable storage resources, uploads, storage
bindings, dependency ordering, cache keys, and trace execution. The wgpu backend allocates and
recycles storage buffers, caches standalone WGSL storage pipelines/layouts, batches dispatches in
one command submission, and exposes typed asynchronous `u32`/`f32` readback tickets. A bounded
iteration API repeats a storage dispatch without host synchronization, which is the primitive for
future wavefront effects. The `gpu-storage` example verifies 37 non-aligned elements, two bounded
iterations, and real GPU readback through the public facade.

GPU statistics now have an executable RGBA8 mixed graph: texture upload, atomic partial histogram,
reduction, equalization LUT construction, and texture output are encoded in one backend submission.
`MixedComputePass` is the neutral texture/storage ABI; the wgpu backend caches its layouts and
pipelines by binding/access state. `GpuStatisticsPlan::into_equalization_graph` exposes the
complete path and `classic_processing` writes a real `gpu-equalize` artifact. Auto-levels still
uses the existing percentile plan until its uniform-bearing storage stages receive the same
graph treatment. The wgpu backend also exposes a real storage-only `histogram_rgba8` path with
GPU atomic accumulation and typed async readback; it is covered by the `gpu-storage` example.
A bounded GPU watershed wavefront shader now has explicit lowest/highest-marker tie policies and
`execute_watershed_with_report` returns labels, budget, unlabeled count, and a stability report
from one additional bounded probe round. The 32x20 example verifies `converged=true`. Metal
rejects storage-buffer and mixed graph passes explicitly rather than silently falling back.
Evidence is in
`docs/audits/2026-10-26/gpu-storage-statistics/implementation.md`.

## 2026-10-26 classic image-processing slice

The public facade now exposes a deterministic classic-processing reference layer for the first
four phases of the ImageJ-style feature expansion. Gray transformations include grayscale,
negative, fixed and adaptive thresholding, Laplacian edges, and named pseudocolor palettes.
Geometry includes crop, nearest/bilinear resize, exact flips, and quarter-turn rotation with
explicit output extents. Morphology includes binary and grayscale dilation/erosion, opening,
closing, gradient, top-hat, and black-hat operations with explicit channel, alpha, and border
policies. Statistics include encoded/linear-light brightness and RGB histograms, equalization,
percentile auto-levels/contrast, brightness alignment, and HDR-safe float alignment.

Marker-based binary watershed is available as a bounded deterministic CPU reference with explicit
labels, boundaries, connectivity, convergence, and typed validation errors. These reductions and
iterative label propagation deliberately remain host-side until the neutral storage-buffer,
reduction, and iterative-dispatch contracts are finalized; no silent GPU fallback is advertised.
The `classic-processing` example produces one PNG per operation plus histogram/watershed metrics,
and `verify-examples` compares representative outputs against the same public reference APIs,
checks dimensions and sample conservation, and rejects missing convergence evidence. The new
integration test imports only `motionforge`. GPU pointwise shader variants for the classic
operations remain a follow-up slice rather than pretending these CPU references are GPU paths.

## 2026-10-26 execution-path performance slice

The benchmark harness now reports separate CPU graph-build, GPU execution without readback, and
bounded-session-with-readback measurements for the same FHD nine-effect workload. The benchmark
README documents the dimensions, iteration controls, and interpretation limits. The wgpu session
now appends the texture-to-buffer copy to the processing command encoder, avoiding a second GPU
submission per frame. Per-frame texture views are created once per frame resource instead of once
per pass, shader source materialization is deferred until a pipeline cache miss, and plan texture
metadata uses O(1) graph-local ID lookup. Readback exposes `poll_readback_into` for callers that
can reuse host output storage, and the mapped staging buffer is copied directly into the packed
destination without an intermediate mapped-range allocation. Frame resource containers are also
reused after completion, preserving their capacity instead of reallocating per submission. The
FHD benchmark improved the session readback path from roughly 303 FPS to roughly 347 FPS on the
recorded machine; values are
regression evidence rather than portable hardware claims. CLI orchestration remains unchanged by
design in this slice. The post-change visual review inspected `examples/blur/{input,output}/frame-001.png`,
`examples/color/{input,output}/frame-001.png`, `examples/warp/{input,output}/frame-001.png`, and
`examples/optical_flare/{input,output}/frame-001.png`; intended blur, color change, preserved warp
detail, and configured flare sources were visible without grayscale collapse or new global blur.

The high-level graph/session path transfers the owned `ImageBuffer` payload into the graph without
cloning it and uses the combined execution/readback submission. Stateless graph plans cache their
validated topology and apply executable typed pointwise fusion before caching; temporal graphs
retain their explicit session state. The benchmark reports approximately 157–190 FPS for
synchronous single-frame processing, approximately 285–309 FPS for batched session processing,
and approximately 299–347 FPS for the reusable streaming session. Graph-session tests cover
ordered batching, compiled-plan fusion, and cache invalidation.

Packed `FrameEnvelope` values now also expose consuming `into_packed` accessors. Streaming hosts
can move decoder-owned pixel allocations directly into an owned session submission instead of
borrowing and copying them first; the existing borrowed accessors remain available for inspection.

## 2026-10-25 neutral CPU buffer slice

`motionforge::frame::ImageBuffer` is now a backend- and media-independent validated CPU buffer.
It can be constructed and passed to graph code with `--no-default-features`; `PackedImage` in the
FFmpeg facade remains a compatibility re-export of the same type. `FrameEnvelope::Document` stays
in the IO layer because it carries EXR/named-channel semantics. Native zero-copy GPU resource
imports remain a separate backend-specific slice. Evidence is in
`docs/audits/2026-10-25-frame-buffer/`.

## 2026-10-25 public facade organization slice

The `motionforge` facade now has canonical `prelude`, `algorithms`, `algorithms::shaders`,
`effects`, `gpu`, `color`, `io`, `wgpu`, and `metal` namespaces. They are facade-owned re-export
modules, so downstream code still depends only on `motionforge` and no runtime or per-dispatch
overhead is introduced. The small prelude contains graph construction/execution types rather than
every algorithm. Existing flat re-exports remain available as a pre-1.0 compatibility layer.
The namespace integration test builds and executes a blur graph through the trace backend, and
`docs/public-api.md` records the import policy.

## 2026-10-25 professional color-management slice

The public facade now exposes explicit `ColorProfile` and `ColorTransform` contracts without
changing the neutral `ColorMetadata` layout. Profiles model Rec. 709, Rec. 2020, and Display P3
primaries, full/limited range, alpha interpretation, and Linear/sRGB/PQ/HLG transfer functions.
The deterministic host transform covers primary conversion, range expansion/compression, HDR
transfer curves, and alpha preservation; the color-conversion WGSL path accepts the same PQ/HLG
transfer modes. `Curves` and `CurvesEffect` add a validated five-anchor per-channel tone-curve
operation with CPU reference and WGSL execution. `examples/color_management` and the shared
quality gate exercise the public profile API, while `examples/color` now includes curves after
the fused grade. `examples/color_management` now processes a float HDR EXR plane directly,
preserves out-of-range float values, and emits before/after tone-mapped previews with a strong
per-channel curve. `Sharpen`/`SharpenEffect` add a validated 3x3 unsharp-mask path and the
`post_correction` example composes it with Curves. No plugin work was performed.

## 2026-10-25 examples coverage slice

The public examples now cover the full current facade feature set. In addition to the existing
GPU effects, professional color, LUT, temporal graph, compositing, motion, warp, tiles, volume,
optical flare, and EXR examples, the suite includes standalone temporal blend/denoise/interpolation/
rolling-shutter references, semantic descriptor and tile lowering contracts, and exact packet-level
VFR output. `make examples-quality` runs all registered examples, and `verify-examples` checks
reference pixels, EXR topology, descriptor invariants, and FFprobe packet PTS. Examples depend only
on `motionforge`; generated media remains under per-example `input/` and `output/` directories.

## 2026-10-25 native transport slice

Native transport now covers the two production gaps from the previous audit. `VideoPacketWriter`
encodes caller-supplied monotonically increasing timestamps directly through libavcodec/libavformat
and keeps the rational time-base contract; the FFV1/NUT integration fixture verifies packet PTS for
`0`, `1/7`, and `5/7` without staging image files. The existing concat-based `VideoVfr` path
remains a compatibility fallback for environments that only need a simple file workflow.

`motionforge-exr-sys` is an internal OpenEXR 3 C++ bridge. `MultipartImageDocument` and
`DeepImageLayer` preserve ordered part identity, named channels, per-pixel deep sample counts, and
sample values through a narrow owned-buffer ABI. The facade re-exports only MotionForge models;
OpenEXR headers and bridge types do not leak into examples or applications. A facade example and
the example verifier round-trip a flat part plus a deep part. Flat scanline/tiled and deep
scanline/deep-tiled parts support half and float channels, portable owner/comments/pixel-aspect
metadata, and deterministic part ordering. The complete supported matrix is covered by a mixed
multipart round-trip fixture and the facade example.

## 2026-10-25 production-gap slice

The graph optimizer now has an executable typed fusion path for exposure followed by gamma:
`RenderPlan::fuse_pointwise` emits a fused WGSL module and `Executor::execute_optimized` runs it.
The wgpu quality gate compares fused and unfused output byte-for-byte on RGBA8.

Tile lowering now produces a validated backend-neutral `TileExecutionPlan` from a `TileGrid` and
ROI, including halo-preserving source windows. This is intentionally a schedule contract, not a
fake replay of full-frame shaders; backend execution still needs a tile-coordinate shader ABI.

Flat tiled EXR writing/reading is now explicit through `ImageDocument::write_tiled`; native
multipart transport additionally covers flat/deep scanline and one-level tiled parts with half and
float channels. The older Rust `exr` adapter remains the compatibility path for single-document
flat files, while the native bridge owns the complete supported multipart/deep matrix.

`Output::VideoVfr` now materializes timestamped frames and invokes FFmpeg's concat demuxer with
per-frame durations. The round-trip test verifies irregular VFR timing at the writer's declared
time-base precision; the existing CFR writer remains strict and rejects irregular PTS.

Detailed evidence and the remaining backend/EXR follow-up are in
`docs/audits/2026-10-25-production-gaps/`.

## 2026-10-25 next-slice update

The EXR float processing slice now has a validated plane reconstruction/replacement API,
single-envelope stream/sink transport, flat multi-layer round-trip coverage, and a
CLI Gaussian-blur path that executes a selected EXR plane on wgpu as RGBA32Float before writing
the document back. An unconditional exposure-shader clamp was removed after the new HDR readback
test caught it. Metadata attributes and cache/writer envelope migration are complete. Deep/tiled/
multipart EXR and sustained async benchmarks remain explicitly
open; details and evidence are in `docs/audits/2026-10-25-envelope-migration/`.

The autonomous roadmap 1–6 slice adds portable EXR owner/comments/pixel-aspect metadata, an
explicit flat-only EXR feature policy, HDR-safe output behavior for standard color shaders, a
bounded ordered `GraphSession`, and a release benchmark harness under `benchmarks/`.
The detailed handoff is in `docs/audits/2026-10-25-roadmap-1-6/`.

## Current state (historical snapshot)

`GraphSession` caches the validated render-plan topology for graphs whose input descriptor remains
unchanged. Each frame replaces only the upload payload and reuses its allocation; backend frame
slots and readback tickets retain their existing ownership and synchronization behavior. Temporal
graphs keep their explicit history state at the session boundary.

The public facade exposes `RenderGraph` as the sole composition API and `GraphSession` as the
high-level runtime. Backend integrations can use `motionforge::graph::Executor` directly, while
`EffectChain` remains an advanced unary adapter rather than a second composition model.

The target architecture is fixed in `docs/architecture.md` and ADR 0001. Existing crate
boundaries and APIs are considered provisional and may be reorganized to match that baseline.
The first neutral foundation is implemented: spatial descriptors, 1D/2D/3D validation,
graph-local texture IDs, external resource imports, compute pass declarations, plan validation,
and a generic executor with one-submit batching tests. `motionforge-algorithms` now contains a
validated CPU Gaussian-blur reference, workgroup sizing, initial WGSL shader assets, and a graph
builder that emits the two blur passes. `motionforge-wgpu` now provides GPU readback validation
through the plan-driven `WgpuBackend`; the obsolete standalone blur runner has been removed.
`motionforge-fx` now provides an object-safe heterogeneous effect chain, and the
CLI accepts `--blur` and `--sobel` GPU processing options. The wgpu backend owns resources in
explicit per-submission frame slots, retires and reuses transient textures by complete descriptor,
supports multiple in-flight frames, and exposes submission-scoped non-blocking readback tickets.
`motionforge-algorithms` also contains a Sobel graph primitive,
WGSL shader, and host reference implementation.
The CLI now uses typed `clap` arguments and writes processed video or image-sequence output.
Nix provides the FFmpeg development environment, and the repository has integration tests for
algorithm references, raw-frame cache streams, CLI parsing, and the public facade. Direct library
examples now live under `examples/blur/` and `examples/sobel/`; they contain source code and
input/output fixture locations only, while executable media validation belongs outside the
examples tree. `EffectContext` and `ShaderEffect` now provide a public portable extension point:
custom WGSL is carried by the neutral render plan and compiled by the selected backend.
The public facade also exposes professional color-correction primitives: standalone Gamma,
temperature/tint WhiteBalance, three-way LiftGammaGain, Saturation, Vibrance, and HueRotate,
alongside Levels, Exposure, and BrightnessContrast. Each has a deterministic RGBA8 reference
implementation, a typed effect node, and a WGSL execution path.
`ColorGrade` and `ColorGradeEffect` combine these compatible controls into one 128-byte uniform
payload and one GPU dispatch, while the individual nodes remain available for explicit ordering.
The first 3D resource slice is now executable: D3 graph uploads, dimension-specific wgpu bind
layouts/pipelines, and layered readback are covered by headless compute tests. The stock wgpu
backend now supports RGBA8, RGBA16, RGBA16Float, and RGBA32Float resources with format-aware
custom WGSL bindings. `DispatchShape` and `ShaderEffect` now expose the same D2/D3 unary shader
contract through the public facade, and `examples/volume` exercises it without internal crate
imports.
The first LUT slice is also implemented: normalized `.cube` parsing, CPU trilinear reference,
`Lut3dEffect`, optional LUT placement inside the fused `ColorGradeEffect`, a dedicated
2D-input/3D-LUT binding layout, GPU validation, and `examples/lut`. Explicit transfer-function
policy is now explicit through `TransferFunction::{Linear,Srgb}`; `.cube` domain mapping is
preserved in the CPU and GPU uniform contract. Decoded frames and raw caches preserve color
metadata and source frame rate.
`TraceBackend` is available through `motionforge::testing` for backend-neutral executor tests.
The optional macOS `motionforge-metal` backend now uses the dedicated `motionforge-metal-sys`
Objective-C++ bridge instead of the Rust `metal` crate. It owns the same neutral executor contract
as wgpu, supports D2/D3 and the four current RGBA formats, accepts up to four additional sampled
resources, caches native MSL pipelines, and has a bridge-level upload/compute/submission/readback
integration test. When a graph carries WGSL, Metal translates it to MSL through Naga at pipeline
creation time; all 27 checked-in production shader assets pass this translation quality gate.
Explicit MSL registration remains available for backend-specific tuned kernels.
All concrete backends now expose the neutral `BackendCapabilities` contract. Trace advertises the
full semantic model for graph tests, wgpu advertises D2/D3 and the four current formats, and
Metal advertises D2/D3, the four current formats, four auxiliary sampled resources, native MSL,
and the same WGSL shader path as wgpu through runtime translation.
Image-sequence inputs now accept `FrameRateSpec::Auto`; this delegates rate selection to the
demuxer and exposes the resolved constant rate through `FrameStream::frame_rate()`.
Long-running stream consumers now have a backend-neutral `CancellationToken`, `Progress`, and
`ProgressReporter` contract. `FrameStream::next_envelope_controlled` provides cooperative
cancellation and progress reporting while preserving the original streaming API.
The first temporal foundation slice now includes generic bounded `FrameHistory<T>` storage with
oldest-entry eviction, explicit reset, and a generation counter for stream isolation. It is
paired with the GPU-resident history contract described below.
`motionforge-algorithms` now also provides a deterministic RGBA8 luminance cross-correlation
translation reference with explicit displacement direction and confidence score. A graph-native
radix-2 GPU FFT now emits bit-reversal and row/column ping-pong stages over RGBA32Float complex
data, with strict wgpu readback comparison against the CPU oracle. `PhaseCorrelation` now builds
the complete GPU conversion, dual-FFT, cross-power, and inverse-FFT graph; strict wgpu validation
finds a translated-frame peak. `translation_from_correlation_surface` now provides typed
peak/confidence extraction and validates RGBA32Float readback shape. The deterministic
`dense_optical_flow_rgba8` Lucas–Kanade reference now produces a semantic dense field with
subpixel vectors and confidence values. `DenseOpticalFlow` now emits the corresponding two-input
RGBA8-to-RGBA32Float GPU pass, with strict readback comparison at a representative pixel.
The next temporal primitive is now complete as well:
`TranslationWarp` has a transparent-border RGBA8 CPU
reference, a backend-neutral one-pass graph builder, a WGSL implementation, a composable
`TranslationWarpEffect`, and headless wgpu validation against the reference output. The warp
contract now also includes `BilinearTranslationWarp`, a non-breaking subpixel variant with a
deterministic transparent-border CPU reference, public effect node, WGSL implementation, and
GPU validation within one byte of the reference output. `AffineWarp` now generalizes that same
sampling contract to a 2x3 output-to-input transform for rotation, scale, shear, and translation,
with CPU, graph, public-effect, and GPU validation.
The neutral core now also exposes the first professional data-model slice: semantic `ImageDesc`
and `ChannelRole` metadata, typed `ImageKind` values for color/mask/depth/flow/labels, clipped
`Roi`, halo-aware `TileShape`, and explicit `MemoryBudget` checks. These types remain independent
of graph allocation and backend handles, so tiled execution can be added without changing the
application-facing facade. `TextureDesc::byte_size` and budget-aware validation now connect the
semantic memory contract to concrete packed resource sizing without allocating anything.
`RenderGraph::create_image` and `import_image` now carry that semantic descriptor into
`TextureResource` and immutable `RenderPlan` values, while legacy texture-only graph construction
continues to use `None` metadata. Phase 5 now has a neutral `TileGrid` scheduler contract with
row-major tile iteration, core/source windows, edge padding, and explicit clamp/mirror/wrap/
constant/transparent border policies; it does not allocate one backend resource per tile.
The first tiled correctness slice is executable as `blur_rgba8_tiled`: it consumes `TileGrid`,
requires a kernel-sized halo, and matches the full-frame clamp reference on a partial tile grid.
The tiled path also exposes explicit border sampling policies for deterministic CPU fixtures.
`dense_optical_flow_rgba8_tiled` now schedules Lucas–Kanade work over partial tile grids, requires
the gradient-sized halo, writes only tile cores, and matches the full-frame field exactly.
`trajectory_from_dense_motion` now reduces consecutive fields into a confidence-weighted camera
trajectory for the stabilization pipeline. GPU
tile dispatch and backend-side ROI propagation remain next. The color-conversion primitive now provides an
explicit sRGB/linear and straight/premultiplied-alpha contract, a deterministic RGBA8 CPU
reference, a stable uniform payload, and a graph node that updates propagated color metadata.
Portable `EffectContext` shader passes now preserve `ImageDesc` kind, channel roles, color
metadata, and extent when creating their outputs, so custom effects do not silently erase the
semantic model.
The first Phase 6 slice is also executable: `RenderPlan::optimize_for` removes dead passes by
backward liveness from a selected output, and `RenderPlan::cache_key` covers descriptors,
semantic metadata, pass payloads, shader sources, and backend capabilities. Both contracts have
neutral unit tests; pass fusion and resource aliasing remain deliberately unclaimed until their
correctness conditions are represented explicitly.
Phase 7 now has a public temporal scheduling contract: `TemporalRequirements` describes history,
lookahead, latency, and discontinuity policy, while `EffectChain` aggregates those requirements
without exposing backend details. GPU history, timestamp discontinuity tracking, and the first
temporal effect are now implemented; host-level orchestration remains the active gap. The warp
family now includes validated projective 3x3
homographies with CPU reference, graph builder, public effect, WGSL implementation, and wgpu
output validation. `FrameTimeline` plus the facade-only `TimelineStream` now provide tested
index/timestamp discontinuity classification and explicit reset generations without retaining
frame pixels. The wgpu facade now exposes `GpuHistory`, a backend-owned bounded texture ring that
survives transient frame-slot recycling and has real GPU copy validation; history bindings into
compute graphs are now available through `RenderGraph::import_history_texture` plus
`WgpuBackend::bind_history`. History inputs are read-only graph resources, remain out of the
transient pool, and have an end-to-end GPU sampled-copy test. `TemporalBlendEffect` is the first
graph-native temporal effect: it declares one frame of reset-on-discontinuity history, consumes
a bound history ID, and has CPU/reference, graph, facade, and shader-contract tests. Automatic
host orchestration that rotates a `GpuHistory`, handles first-frame initialization, and applies
timeline resets is the next temporal slice.
`GpuTemporalSession` now provides that host-side bridge: it applies `TemporalScheduler`, resets
or binds the ring, reports whether the current graph may consume history, and commits the finished
frame back into the ring without exposing native texture handles.
The neutral `TemporalScheduler` now centralizes that policy: it maps timeline observations to
start, continue, reset-history, hold-history, or reject actions and increments a generation on
automatic resets. A GPU host can apply the action to `GpuHistory` without duplicating timestamp
and discontinuity logic.
The first stabilization building block is now available as `TrajectoryPoint`, validated
`smooth_trajectory`, and `stabilization_corrections`; it deliberately remains independent from
warp execution so trajectory policy can be benchmarked and replaced without changing the effect
API.
Layer compositing now has a public two-input `BlendEffect`/`BlendMode` contract covering the full
Photoshop mode family, including HSL modes and explicit `Behind`/`Clear`/`PassThrough` semantics.
Opacity and straight-alpha source-over behavior have deterministic CPU references, WGSL execution,
public facade tests, and GPU validation across every mode. Optional masks and layer-stack document
semantics remain later host concerns.
The cleanup implementation has now extracted all 25 production WGSL assets from Rust literals into
checked-in shader files while keeping internal shader access through `include_str!`. The
algorithm blend contract and temporal/compositing effect contracts are separate Rust modules, and
the wgpu compute-pipeline cache uses a typed key covering shader, dimensions, format, extra resource
dimensions, and source hash. Production writer lifecycle assumptions now return typed errors rather
than panicking at the FFmpeg stdin boundary. The effects crate now also isolates color effects in a
dedicated module while preserving its root re-export surface.

The second quality round has completed its analysis and first implementation pass. The dedicated
test role is `.agents/test-implementer.md`. Graph contracts now assert resources and payloads,
all checked-in WGSL assets pass Naga validation, and a facade-only graph executes through the
public trace backend. Strict GPU availability is available through `MOTIONFORGE_REQUIRE_GPU=1`.
The remaining gaps and follow-up work are recorded in
`docs/audits/2026-10-25-test-round-2/implementation-report.md`.

The first clean-room optical-flare slice is now implemented. `LensFlare` provides validated
normalized sources, glow/halo elements, and a deterministic RGBA8 CPU reference. `LensFlareEffect`
builds a backend-neutral portable WGSL pass and is re-exported by the `motionforge` facade. The
checked-in shader is covered by Naga validation, a complete graph contract test, a facade-only
integration test, and a wgpu example that transforms four real input frames. The clean-room
challenger, architecture, render, test, implementation, and handoff reports live under
`docs/audits/2026-10-25-optical-flare/`. HDR accumulation, extra element types, occlusion,
tracking, animation, textures, and 3D projection remain explicit follow-up phases rather than
being hidden behind the first RGBA8 slice.

Phase B now adds ring, streak, ghost, iris, and starburst primitives to the same validated CPU
reference and portable WGSL pass. One pass accepts up to eight procedural element records, and
the optical-flare example exercises the complete family. Naga validation, focused tests, the
full workspace suite, Metal translation, and real wgpu/FFmpeg output all pass. Stable user-owned
element IDs, HDR accumulation, and external texture inputs remain intentionally separate follow-up
contracts.

Phase C adds explicit `FlareOutput::{Rgba8, Rgba16Float, Rgba32Float}` policy and a neutral graph
helper for passes whose output format differs from the input. `LensFlareEffect` now requests that
format without exposing backend handles. The float resource contract is covered by fx tests, while
full numeric HDR readback above one is now covered by the wgpu quality gate.

The HDR gate caught and fixed an unconditional shader clamp: RGBA8 output clamps to one, while
RGBA16Float/RGBA32Float preserve linear energy above one. A 1x1 wgpu integration fixture now
reads back a float flare channel greater than one. Full workspace tests, Metal translation, and
format checks remain green.

Phase D adds graph-local external occlusion mattes for lens flares. `FlareOcclusion` validates a
threshold, softness, and luminance/alpha channel policy; the CPU reference applies the same
monotonic smoothstep visibility rule used by the checked-in occluded WGSL kernel. `LensFlareEffect`
accepts a public `TextureId` binding and selects a separate shader pass without exposing backend
handles or requiring a second effect-specific executor. The occluded shader preserves the existing
procedural element layout and supports the same HDR output flag. Naga validation, fx graph tests,
facade-only API tests, and a real wgpu 1x1 matte readback all pass, including a fully occluded
white matte producing a black flare output.

Phase E adds stable user-owned `FlareElementId` values without changing the existing
`FlareElement` enum constructors. `LensFlare::new_with_ids` validates duplicate IDs, while the
legacy `LensFlare::new` remains source-compatible with deterministic positional IDs. The new
`FlareAnimation` contract provides seeded sine/value-noise flicker, per-element shimmer, and a
border trigger evaluated from explicit `FlareFrame` metadata. Animation is resolved before the
existing one-pass parameter payload is emitted, so it adds no dispatches, backend handles, or
hidden global state. CPU reference, graph payload, facade-only, and example coverage all pass.

Phase F adds backend-neutral luminance source tracking as a separate contract from flare
rasterization. `LuminanceTracking` validates threshold, softness, scan scale, source limit, and
temporal stabilization. `detect_luminance_sources_rgba8` finds deterministic local bright-region
maxima with bounded output; `LuminanceTracker` matches each new source to the nearest previous
source, smooths its normalized position, and exposes `reset()` for stream boundaries. Results are
typed `TrackedFlareSource` values and can be applied explicitly through `LensFlare::with_source`.
CPU detection/stabilization tests and a facade-only integration test pass; no GPU readback or
effect-owned detector was introduced.

Phase G adds the first GPU source-extraction and batched-rendering slice. `LuminanceSourceExtraction`
emits one RGBA32Float graph resource containing confidence and luminance channels from an RGBA8
frame. `FlareSourceSet` validates up to eight source points, and `LensFlareEffect` renders the
complete procedural element stack for all sources in one dispatch through a dedicated WGSL
layout. Naga validation, graph/facade contracts, wgpu extraction readback, and wgpu multi-source
execution all pass.

Phase H closes the multi-source occlusion slice. RGBA8 external mattes now work with the batched
renderer, while `SourceConfidenceReduction` turns an RGBA32Float confidence map into a compact
graph-local `8x1` visibility texture. The confidence texture is consumed by a dedicated
multi-source shader without CPU readback or backend handles in the effect API. HDR output policy,
alpha/luminance matte selection, Naga validation, facade contracts, and real wgpu execution are
covered. Matte and confidence inputs are intentionally mutually exclusive so the graph has one
unambiguous visibility policy per flare effect.

## Active slice (historical snapshot)

The graph-first runtime now has unified typed outputs, ordered tensor-conversion steps, real
host-staged ONNX execution, logical/resource-handle allocation reports, semantic pointwise fusion,
and executable native tiled texture dispatch on wgpu and Metal within the documented capability
boundaries. Physical driver-memory aliasing and provider-native zero-copy remain unclaimed.

### Latest visual gate

The visual oracle inspected `examples/tiles/input/frame-001.png` against
`examples/tiles/output/frame-001.png` after the tiled workflow. Saturated blocks and the diagonal
edge remain correctly placed, Gaussian softening is confined to the high-frequency detail, and no
tile seams, grayscale collapse, or unexpected global blur were observed. Native wgpu and Metal
pixel correctness is additionally covered by adapter-gated CPU differential tests.

The allocation planner and buffer-output session also have facade-only examples and verifier
coverage. `gpu_storage` now exercises `GraphSession::new_buffer_output` with two ordered
submissions and an independent CPU reference; `allocation_plan` reports deterministic logical
slots, lifetimes, peak live resources, and external/history exclusions. These examples do not
claim physical aliasing or multi-output runtime support.

### 2026-10-27 follow-up plan audit

The follow-up audit found no untracked completed feature that was missing from the plan. The
remaining Phase 2/3 items are genuine runtime boundaries: physical driver-memory aliasing and
provider-specific zero-copy. Unified multi-output sessions, executable tensor conversion ordering,
real wgpu-to-provider host staging, executable native tiles, and semantic fusion now have bounded
runtime evidence recorded in the current status entries and graph runtime audits.

The implementation sequence for these runtime gaps is recorded in
`docs/plans/graph-runtime-completion.md`. Its ordered IR, unified outputs, executable conversions,
host-staged ONNX, backend handle reuse, native tile ABI, and semantic fusion slices are now
implemented within their stated boundaries; physical driver-memory aliasing and provider-specific
zero-copy remain deferred follow-up work.

Continue building temporal primitives on the same graph contract. The CLI keeps up to two GPU
submissions in flight and drains submission-scoped readbacks in order. The working roadmap is in
`docs/roadmap.md`.

The project-wide architecture review is recorded in
`docs/audits/2026-10-25-project-review.md`. Visual examples now have a behavior quality gate:
`make examples-quality` runs every registered example and verifies decoded input/output pixels
with effect-specific assertions. New visual effects must add an owned example and verifier rule
before they are considered complete. The verifier also compares blur, Sobel, tiled blur, and
translation warp outputs with independent public CPU references using bounded per-channel error,
so valid-looking PNGs with coordinate, binding, edge-workgroup, or intermediate-texture artifacts
do not pass silently.

The first flat OpenEXR document slice is implemented behind the public facade. `ImageDocument`,
`ImageLayer`, `ImageChannel`, and `ExrSampleType` support validated named layers and half/float
planar channels, including HDR values above one and alpha. A facade-only EXR example has
deterministic input/output fixtures and participates in `verify-examples`; malformed documents,
mixed precision, and round-trip behavior are covered by tests. The existing packed `Frame` remains
unchanged until the planned `FramePayload::{Packed, Document}` integration is backed by explicit
flattening and GPU plane contracts. Deep/multipart/tiled EXR, metadata preservation, and direct HDR
plane processing remain open. Evidence is in `docs/audits/2026-10-25-exr/implementation-report.md`.

The EXR document is now also available through `FrameEnvelope` and
`FramePayload::{Packed, Document}`. `PackedImage` preserves the allocation-efficient video path,
while document-to-packed conversion is explicit and returns a typed error instead of flattening.
The pre-1.0 envelope migration is complete: streams and sinks use `FrameEnvelope` exclusively,
while packed caches and the FFmpeg writer reject document payloads rather than flattening them.
Evidence is in `docs/audits/2026-10-25-envelope-migration/implementation-report.md`.

The autonomous roadmap 1–7 pass added a validated `StabilizationTransform` with explicit
transparent/zoom crop policy and a graph-native `StabilizationEffect`; the motion example now
executes that transform on real frames. `TileGrid::windows_for_roi` selects only intersecting
core tiles while preserving halo source windows. The graph exposes conservative
`pointwise_fusion_candidates` diagnostics and never treats unknown custom WGSL as fusible.
`ImageDocument::capabilities` reports the current flat-only EXR adapter explicitly. Temporal
coverage now includes host-measured `Deflicker`, thresholded `TemporalDenoiseEffect`, a two-input
`FrameInterpolationEffect`, and per-row `RollingShutterEffect`, each with CPU/reference or WGSL
contracts. `BlendEffect::build_layers_with_mask` applies reusable alpha masks in a separate graph
pass before every existing blend mode; the blend example exercises that path.

The remaining production gaps are deliberate: GPU tile lowering/ROI dispatch, executable WGSL
pass fusion (the current optimizer only reports safe candidates), multipart/tiled/deep EXR IO,
motion-compensated rather than threshold-only denoise/interpolation, and timestamp-preserving VFR
encoding. They remain tracked in `docs/audits/2026-10-25-roadmap-1-7/implementation-report.md`.

## Deferred decisions

- GPU integration tests need a CI or developer machine policy for adapters and headless mode.
- The exact physical split between `motionforge-graph` and `motionforge-backend` may wait until
  the first vertical slice proves the boundary.
- Full workspace tests require the repository Nix devShell because `ffmpeg-sys-next` needs FFmpeg
  headers, libraries, and pkg-config metadata.

## Next actions (historical snapshot; see the current release-readiness plan)

1. Integrate `ImageDocument` into the planned `FramePayload` envelope, keeping packed video as the
   zero-overhead fast path and making document flattening explicit and lossy.
2. Use `trajectory_from_dense_motion` and the existing smoothing/correction contract as the motion
   source for the first stabilization effect, then add its explicit crop/scale policy and tiled ROI
   contract.
3. Add optional blend masks and layer-stack semantics on top of the completed blend modes.
4. Measure fused color-grade execution against explicit multi-pass composition.
5. Add timestamp-aware muxing for true VFR output and a broader color metadata model.
6. Extend native Metal beyond the initial RGBA8 D2 slice using the capability contract as the
   compatibility boundary.
