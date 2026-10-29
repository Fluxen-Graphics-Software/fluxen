# Multifocus quality/settings decision

## Chosen design

Keep the existing `RenderGraph` as the only composition API. The example uses the current public
graph path:

```text
decode native JPEGs
  -> estimate pairwise similarity on small host control proxies (limit 200 refinement iterations)
  -> compose transforms and find a common valid crop
  -> GPU AffineWarp into the crop extent
  -> GPU FocusStack across all 15 warped textures
  -> GPU SharpenNode(amount = 1.0)
  -> read back and write the cropped output
```

Extend the existing `AffineWarp` operation with an output-extent method rather than introducing a
crop pipeline or runner API. The existing same-extent method remains a convenience wrapper around
the new method. The GPU shader receives both source and output extents. The CPU inverse-mapping
reference accepts the same extents and remains independent from WGSL execution.

Add an actual `maximum_iterations` setting to `SimilarityRegistrationConfig`; it bounds the local
similarity refinement loop. `SimilarityTransform` reports refinement iterations used. The default
remains bounded and the example explicitly requests 200, matching the original application's
iteration limit as an upper bound, not as a claim of ITK algorithm parity.

Use existing `Sharpen`/`SharpenNode` after fusion. Do not add sharpening parameters to `FocusStack`.
Contrast enhancement remains off by adding no contrast node. The old disk/memory setting has no
meaning for the graph executor and is omitted. Automatic crop remains enabled and gains a tested
inward margin consistent with the source application's behavior.

## Why the 640x480 path is rejected

The current example discards three quarters of source pixels before upload, while the supplied
reference is 1213x912. Sharpening at 640x480 cannot recover that source detail. The 160x120
registration proxy remains host-side control work; it does not justify downsampling the actual
GPU warp/fusion inputs.

## Risks and falsifiers

- The native 15-image six-level graph can require hundreds of megabytes of transient storage. The
  allocation plan is a logical schedule, not physical VRAM proof. A strict GPU run is required; no
  silent lower-resolution fallback is allowed.
- Native transforms are estimated on 160x120 proxies and composed across adjacent frames. Tests must
  retain transform closure and adjacent-edge checks; visual inspection must reject accumulated
  drift, ghosting, halos, ringing, seams, or crop-edge artifacts.
- The 200 cap approximates an iteration limit but does not reproduce ITK similarity registration.
  The exact estimator behavior and iterations used are public diagnostics.
- Sharpen coefficient 1.0 may amplify noise or ringing. Verify its CPU reference, graph metadata,
  high-frequency response, and visual appearance against the supplied `pano_etalon.png`.

The supplied reference is kept as a repository fixture at
`examples/multifocus/reference/pano_etalon.png`, so visual checks can be repeated without depending
on the user's absolute `Pictures` path. Automated validation still uses the independent CPU
registration/fusion oracle; it does not treat the reference image as implementation truth.
