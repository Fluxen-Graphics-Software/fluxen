# Multifocus quality and settings brief

## Goal

Make the example reflect the supplied settings from the original application and reduce the
observed softness relative to `/Users/vietnamveteran/Pictures/pano_etalon.png`:

- 15 original 1280x960 JPEGs participate in the stack at native source resolution;
- similarity registration is bounded by a real 200-iteration limit;
- automatic cropping returns the common valid region with the original inward safety margin;
- pyramid fusion and affine resampling run through the GPU `RenderGraph`;
- the existing GPU `SharpenNode` applies coefficient 1.0 after fusion;
- contrast enhancement remains disabled, and disk build mode is not added.

The reference image is 1213x912. It is a visual/extent target supplied by the user, not an absolute
path requirement for CI.

## Non-goals

- Do not add a second graph, session, or high-level pipeline API.
- Do not add sharpening options to `FocusStack` when the existing graph `SharpenNode` already
  expresses the requested post-fusion operation.
- Do not claim the 200 setting is used unless it bounds actual registration refinement work.
- Do not move the complete focus stack to CPU or silently fall back to 640x480 if native execution
  fails.
- Do not introduce contrast adjustment or disk-backed build mode.

## Current evidence

- `examples/multifocus/main.rs` currently downsamples source JPEGs from 1280x960 to 640x480 before
  upload, then builds 290 GPU passes. The 120x90 host registration proxy takes 27.540 s in one run;
  affine warp and fusion take 0.210 s on GPU.
- The native-resolution loss and missing `SharpenNode` both contribute to the softer result.
- The existing `AffineWarp::add_to_graph` preserves the source extent, so an actual 1213x912 crop
  needs a crop-aware output extent on that same graph operation.
- `SimilarityRegistrationConfig` currently has no iteration limit. Its deterministic refinement
  has fixed stages; the source application's 200 ITK optimizer iterations are not currently
  represented.
- The source application's automatic crop uses the intersection of transformed bounds with an
  additional inward margin. The current example uses a 1px interpolation margin and scales the
  valid region back up, rather than returning the cropped extent.

## Acceptance criteria

1. Add failing facade and GPU contract tests before production changes for crop-aware `AffineWarp`
   source/output extents, uniform parameters, workgroups, and non-aligned GPU pixels versus an
   independent CPU inverse-mapping oracle.
2. Add a real registration-iteration limit to `SimilarityRegistrationConfig`, expose actual
   iterations used in diagnostics, reject a zero limit, and prove the configured 200 bounds the
   search while retaining known-transform accuracy and periodic-alias rejection.
3. Change the example to upload all 15 original 1280x960 frames without CPU image downscaling;
   apply one GPU affine warp per frame into the computed common cropped extent, then GPU
   `FocusStack` and GPU `SharpenNode` with amount 1.0.
4. Keep automatic crop enabled, include the documented inward margin, and assert every output
   pixel samples valid source coordinates. No transparent-black border may enter focus scoring or
   the sharpening neighborhood.
5. Keep contrast enhancement disabled. The example graph and CPU oracle must have no contrast
   transform.
6. Update the verifier to reconstruct all 15 native-size warped inputs from the manifest, apply
   `focus_stack_rgba8` and `Sharpen::apply_rgba8`, compare decoded GPU pixels with a fixed tolerance,
   check output/crop extent and detail gain, and retain adjacent-edge and direct-closure checks.
7. Run strict GPU validation at native extent, `make examples-quality`, formatter, clippy/workspace
   gates, and the visual oracle against representative inputs, output, and the 1213x912 reference.
   Report graph passes, allocation-plan peak live resources/slot count, registration time, GPU time,
   and environmental/OOM failures without claiming logical slots are physical memory proof.

## Work classification

Public algorithm contract, GPU shader/graph operation, visual example, integration tests, performance,
and documentation. This is a continuation of the all-15 registration task.
