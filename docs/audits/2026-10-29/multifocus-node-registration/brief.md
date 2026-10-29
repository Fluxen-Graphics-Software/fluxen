# Multifocus graph node and registration performance brief

## Goal

Expose the complete existing native-resolution multifocus operation as one configured
`motionforge::graph::GraphNode` attached through `RenderGraph::attach`, simplify the public example,
and materially accelerate CPU similarity registration without reducing alignment quality.

## Non-goals

- Add a second graph composition method or an application-facing execution layer.
- Make a GPU registration claim without executable backend evidence.
- Change the existing pre-aligned `FocusStack` contract.
- Add panorama or object-marker nodes in this slice.
- Change decoding, file output, or disk-build policy.

## Existing evidence

- `GraphNode` and `RenderGraph::attach` already provide validated, transactional graph lowering.
- `FocusStack` lowers the GPU fusion pyramid but expects pre-aligned graph textures.
- `SimilarityRegistration` needs CPU pixel slices; automatic crop needs its transforms before graph
  texture extents and affine parameters can be declared.
- On the 15-image example, parallel pair registration measured 7.87s in the debug profile and
  1.23–1.27s in release. The original sequential debug measurement was 40.27s. These timings are
  machine-specific; the release number is the performance baseline for algorithm work.
- New reproducible benchmark (`MOTIONFORGE_REGISTRATION_BENCH_SAMPLES=3`, release) measured the
  first pair at 0.555–0.556s median/p95 and the complete concurrent 14-pair batch at 1.213s median,
  1.239s p95, using eight workers. Fixture decode took 0.058s and proxy creation 0.006s.
- The existing semantic verifier requires max GPU/CPU pixel error <=6, adjacent edge support >=
  0.90, direct closure <=2px, crop within 2% of the target, and >=5% detail-energy improvement.

## Proposed public contract

- `MultifocusNode` lives at the `motionforge::graph` facade and implements the existing
  `GraphNode` trait.
- It accepts owned, validated `ImageBuffer` frames plus typed settings for registration, automatic
  crop, focus levels, optional contrast enhancement, and sharpening.
- `attach` synchronously performs CPU registration and crop control, then declares graph uploads,
  GPU affine warps, focus fusion, and requested post-processing. It never submits GPU work.
- A typed output exposes the result texture, output extent/crop, and registration diagnostics.
- Image pixel vectors are moved into graph uploads after control analysis to avoid another full
  frame clone where ownership allows.
- The example remains responsible for file decoding, graph execution, readback, and file output.

## Acceptance criteria

- A failing facade contract test precedes production changes and imports APIs only from
  `motionforge`.
- The example's graph-construction path uses one `MultifocusNode` attachment rather than manually
  building registration/crop/warp/fusion/sharpen stages.
- All current user settings have functional typed contracts; disk mode remains IO policy.
- CPU estimator optimizations are benchmarked in release mode on deterministic known transforms and
  the exact 15-frame fixture. No lower search budget or fewer candidates is accepted without the
  same transform and image-quality gates.
- Existing strict GPU and `make examples-quality` gates pass; representative output receives visual
  review.
- Performance claims state measured speedup and build profile. A 100x target is a hypothesis, not a
  completion requirement unless measured.

## Risks

- Synchronous CPU work inside `attach` must be documented and measured; it must not dispatch or
  read back GPU work.
- Crop dimensions depend on registration results, limiting a single-plan GPU registration path.
- Faster candidate search can change ambiguous-peak classification or introduce visible ghosting.
- An owned-image graph node changes upload ownership; graph uploads must remain the only persistent
  owner after attachment.
