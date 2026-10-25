# Example behavior quality gate

`make examples-quality` is the acceptance gate for visual examples.

It performs two independent checks:

1. builds and runs every registered example binary;
2. decodes each input/output sequence through the public `motionforge` IO API and validates the
   behavior declared by `examples/verify.rs`.

The verifier checks dimensions, frame counts, changed-pixel coverage, effect-specific properties,
and CPU-reference agreement where the example parameters are fixed. It also reports maximum,
total, and bad-pixel error instead of accepting only a different file hash. These properties are
intentionally small and observable:

- blur, color, LUT, warp, tiles, and optical flare must change pixels while preserving color data;
- Sobel must produce a grayscale edge image;
- custom WGSL must perform the declared RGB inversion exactly within a small byte tolerance;
- temporal blend must preserve the first frame and change at least one later frame;
- volume must produce the declared non-empty 3D RGBA payload.

Blur, Sobel, tiled blur, and translation warp are compared against their independent public CPU
references with a bounded per-channel tolerance. This catches wrong bindings, coordinate flips,
workgroup edge bugs, stale intermediate textures, and accidental shader substitutions that still
produce a valid-looking PNG.

The gate is not a golden-image test. Exact images are too sensitive to backend/compiler details.
It is a behavioral regression gate; visual golden fixtures can be added later for quality tuning.

When adding an effect, add its example, input fixture, output policy, and a semantic verifier rule
in the same change. A graph pass-count test does not replace the example gate.

## Visual oracle review

After the automated gate passes, an agent must inspect representative input/output frames with a
visual image viewer. The review checks things that thresholds cannot describe reliably:

- whether the effect looks like the documented operation rather than a different filter;
- halos, ringing, banding, seams, workgroup boundaries, and isolated pixels;
- accidental blur or sharpening in unrelated areas;
- color shifts, grayscale collapse, alpha loss, clipping, and HDR highlight behavior;
- temporal consistency across at least two neighboring frames for temporal effects.

The reviewer records the inspected paths and a short observation in the implementation report.
This is deliberately an agent-assisted oracle, not an automated pass/fail claim: it complements
the CPU-reference and GPU execution gates.
