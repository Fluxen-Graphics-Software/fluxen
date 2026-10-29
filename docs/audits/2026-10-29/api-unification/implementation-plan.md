# API Unification Implementation Plan

## Goal and constraints

The API unification implementation keeps `RenderGraph` as the sole composition API, preserves
advanced operations, and adds no runtime work, copies, passes, submissions, or blocking reads as a
side effect of ergonomic configuration.

Every behavior change was test-first. Each slice records focused verification and performance or
resource evidence. Hardware and optional-feature gates are reported only when actually executed.

## Work sequence and status

| Phase | Scope | Status |
|---|---|---|
| 0 | O(1) transactional graph-node attach rollback | Complete. Allocation regression: 0 B for no-op attach after a 16 MiB upload, versus 33,555,016 B before; rollback covers every graph-owned collection. `graph-attach/verification.md`, `graph-core/verification.md`. |
| 1 | Typed GPU Optical Flare element bound before graph mutation | Complete. CPU reference remains unrestricted; graph rollback and pixel behavior verified. `optical-flare/verification.md`. |
| 2 | Execute model-bound ONNX declarations via explicit host staging | Complete. Named multi-output facade path, copy/provider report, strict ONNX Runtime + GPU execution. `onnx/verification.md`. |
| 3 | Multifocus config validation and preparation timing | Complete. Invalid sharpness fails before graph changes; example reports preparation, attachment, execution and readback separately. Existing native-resolution, 15-image GPU and visual evidence remains applicable because this slice changes no pixels or shaders. `multifocus/verification.md`. |
| 4 | Scope auto-tile byte threshold honestly | Complete. Threshold is `max_output_bytes`, not a whole-graph or physical-VRAM budget; migration note added. `tiles-memory/migration.md`. |
| 5 | Add semantic Object Marker graph node | Complete. Typed config/output/status and explicit contour metadata lower to the existing GPU chain; mandatory GPU tests and visual review passed. `object-marker/verification.md`. |
| 6 | Add a graph-first Panorama convenience without hiding exact-bound readback | Complete. `PanoramaNode::new(Vec<TextureId>)` performs unordered all-pairs registration and GPU pose solving; the shuffled nine-source example and strict GPU suite pass. See `../panorama-unordered/verification.md`. |
| 7 | Normalize graph-node descriptors and spatial output extent | Complete. Statistics nodes derive input descriptors at attach; `AffineWarpNode` has an explicit output-extent override for crop/canvas geometry. `graph-core/verification.md`, `effects-spatial/verification.md`. |
| 8 | Close motion/statistics/scientific result metadata gaps | Complete for audited public boundaries. Dense flow exposes typed vector/confidence convention; distance images and segmentation metrics carry units; dataset calibration is revalidated. `motion-registration/`, `scientific-distance/`, `scientific-analysis/`, `scientific-data/verification.md`. |
| 9 | Clarify stateful effects/session construction | Complete audit. History compatibility is shape/extent/format based; existing ordinary, temporal and host-staged session boundaries remain explicit. `effects-temporal/verification.md`, `runtime-backends/verification.md`. |
| 10 | Review IO/EXR and streaming contracts | Complete. Deep EXR is rejected by flat-only APIs; high-rate CFR duplicate timestamps are rejected using frame-interval-aware tolerance. Existing chunk and streaming contracts retained. `io-images/verification.md`, `io-video/verification.md`. |
| 11 | Align CLI/examples with facade and measure scheduling | Complete bounded slice. Canonical facade imports, typed blur parsing, and moved pixel ownership; bounded Executor queue retained because no comparative GraphSession throughput evidence justifies changing scheduling. `cli/verification.md`. |
| 12 | Reconcile API docs and run integrated quality gates | Complete. Updated fixed-canvas example, focused strict-GPU regression, full example-quality, formatting, workspace Clippy, and workspace tests pass. |

## Capability disposition

| Audited area | Disposition |
|---|---|
| graph-core | Changed and verified: O(1) attach checkpoint/rollback and input-derived statistics node descriptors. `graph-core/verification.md`. |
| effects-spatial | Changed and verified: explicit affine output extent for crop/canvas geometry; default remains input extent. `effects-spatial/verification.md`. |
| effects-color | Changed and verified: `ColorGradeNode::with_lut` preserves existing upload-plus-compute plan. `effects-color/verification.md`. |
| effects-temporal | Changed and verified: history compatibility ignores irrelevant usage-flag differences while preserving shape/format checks. `effects-temporal/verification.md`. |
| blend-compositing | Changed and verified: reject unsupported blend inputs before graph mutation. `blend-compositing/verification.md`. |
| classic-morphology | Audited; existing CPU and GPU APIs expose distinct, bounded semantics and explicit convergence/budget results. No parity claim or wrapper was added. `classic-morphology/verification.md`. |
| object-marker | Changed and verified: typed semantic node over existing autosplit GPU stages; full-resolution execution and contour visual oracle reviewed. `object-marker/verification.md`. |
| multifocus | Changed and verified: early validation and measurable CPU preparation; existing GPU result and native-resolution example retained. `multifocus/verification.md`. |
| panorama | Changed and verified: unordered all-pairs GPU registration, content validation, GPU pose solving, and fixed-canvas weighted RGBA accumulation. The nine-source shuffled example passes the independent pixel oracle and visual review. `../panorama-unordered/verification.md`. |
| opticalflare | Changed and verified: typed GPU-only limit before mutation; CPU path remains unrestricted. `optical-flare/verification.md`. |
| statistics | Changed and verified: graph-facing nodes derive descriptors at attach; explicit low-level builder remains available. `graph-core/verification.md`. |
| motion-registration | Changed and verified for dense flow metadata and GPU reference; existing correlation and staged trajectory boundaries retained. `motion-registration/verification.md`. |
| inference-onnx | Changed and verified: model-bound graph attach through explicit host staging with named outputs and measured copies. `onnx/verification.md`. |
| cli-application | Changed and verified: canonical facade imports, typed config parsing, ownership transfer; no unsupported throughput claim. `cli/verification.md`. |
| io-video-streams | Changed and verified: high-rate CFR duplicate PTS regression fixed; VFR round-trip coverage retained. `io-video/verification.md`. |
| io-images-documents | Audited and verified: typed flat/multipart/deep EXR models preserved; flat-only deep rejection tested. `io-images/verification.md`. |
| scientific-data | Changed and verified: public calibration fields revalidated at dataset construction; chunk adapter contracts covered. `scientific-data/verification.md`. |
| scientific-analysis | Changed and verified: physical units carried by distance metrics; dimensionless scores remain dimensionless. `scientific-analysis/verification.md`. |
| runtime-backends | Audited and verified: GraphSession/Executor, backend capability errors, feature gates and copy boundaries remain explicit. `runtime-backends/verification.md`. |
| custom-extensions | Audited and verified: portable effect/node declaration and executor ownership remain distinct; attach rollback is covered. `custom-extensions/verification.md`. |
| tiles-memory | Changed and verified: renamed/scoped memory threshold and migration note avoid a false VRAM guarantee. `tiles-memory/migration.md`. |

## Integrated verification

- `nix develop --command cargo fmt --all -- --check` — passed.
- `nix develop --command cargo clippy --workspace --all-targets -- -D warnings` — passed after correcting a Clippy lint in ONNX payload decoding; the payload contract and output bytes are unchanged.
- `nix develop --command cargo test --workspace` — passed, including the GPU adapter tests, ONNX host-staged test, Metal tests available on this macOS host, scientific/IO adapter tests, and all doc tests.
- `nix develop --command make examples-quality` — passed for the nine-source Panorama example and all registered examples.
- Panorama visual oracle evidence is recorded in `panorama/verification.md`; Object Marker and Optical Flare evidence remains in their respective reports.

No commit or push was requested.
