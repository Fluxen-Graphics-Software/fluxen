---
name: motionforge-visual-oracle
description: Inspect MotionForge image and video effect input/output frames for visual regressions, artifacts, and behavior mismatches after automated tests pass.
---

# Motionforge Visual Oracle

Use this skill when a MotionForge effect, shader, backend, example, or image-processing pipeline is
added or changed and its visual behavior needs review. It is an agent-assisted review layer; it
does not replace CPU references, GPU tests, integration tests, or `make examples-quality`.

## Review workflow

1. Identify the changed visual effects and their representative examples. Inspect the input and
   output for each changed effect with the available image viewer. For temporal effects, inspect at
   least two neighboring frames and compare consistency over time.
2. Compare the output with the documented contract, not with an arbitrary preference. Check that
   the intended operation is visible, the composition is preserved where expected, and configured
   source points, masks, borders, or regions are respected.
3. Look specifically for defects that simple pixel-difference thresholds miss: accidental blur or
   sharpening outside the affected region, halos, ringing, banding, clipping, seams, workgroup
   boundaries, isolated pixels, channel swaps, grayscale collapse, alpha loss, and unexpected
   color or contrast shifts.
4. Distinguish artifacts inherited from the input fixture from artifacts introduced by the effect.
   Synthetic test charts, overlays, checker patterns, and intentionally clipped colors may be
   present in the input.
5. If behavior is wrong, treat the observation as a bug signal. Inspect the relevant public API,
   example parameters, CPU reference, and shader bindings/coordinates before proposing a fix.
   Add a deterministic semantic assertion when the observation can be expressed numerically.
6. Record the inspected file paths, effect, expected behavior, observed behavior, and disposition
   in the implementation or audit report. State clearly whether the result passed, exposed a bug,
   or remains inconclusive.

## Evidence standard

A visual review is useful only when it names concrete evidence. Prefer observations such as
“the two configured flare sources appear near their requested normalized coordinates” or “the
warp preserves edge detail and translates the image without global softening” over “looks good”.
When a problem is found, capture the before/after paths and connect it to a reproducible test or
verifier rule.

Do not approve an effect solely because the output file differs from the input or because a PNG
decodes successfully. Do not reject an effect solely because a synthetic fixture contains input
artifacts that are unchanged in the output.


## Fluxen coverage

Apply [public and visual contracts](../../public-contracts.md#visual-oracle-review).
After semantic acceptance, review all affected examples in one session, including
indirect shader, color, IO and backend changes. Include ordinary and edge frames,
neighbors and resets for temporal effects. Record exact paths, expected and actual
behavior, regions, confidence, missed coverage and disposition per effect.
For masks use the [segmentation checklist](segmentation.md) in the same pass.
No viewer or missing output leaves the affected gate open. Return defects to
the owner and independently recheck corrected outputs.
