# MotionForge Lens Flare Clean-Room Specification

This document defines an independent MotionForge lens-flare system inspired by publicly
documented user-visible behavior of commercial compositing tools. It is a feature specification,
not a compatibility claim and not a reproduction of proprietary implementation details.

## Clean-room boundary

MotionForge may implement independently:

- behavior described in public product pages, manuals, and tutorials;
- generic lens-flare mathematics and image-processing techniques;
- a new public API, shader implementation, preset format, and asset set;
- deterministic tests based on mathematical fixtures and observable invariants.

MotionForge must not copy:

- source code, binaries, shaders, serialized presets, textures, photographs, UI artwork, or
  documentation text from any commercial product;
- commercial preset names, proprietary assets, or product-specific file formats;
- screenshots or renders as embedded test fixtures;
- reverse-engineered private behavior obtained through decompilation or unauthorized inspection.

The implementation uses generic names such as LensFlare, FlareElement, and FlareSource.

## Publicly documented capability map

The reference product publicly describes a lens-flare editor with core and custom lens objects,
preset browsing, 3D-light integration, multiple flares, real photographic textures, dynamic
triggering, chromatic aberration, 32-bit color, occlusion, luminance tracking, mask positioning,
shimmering, and flickering. These capabilities are documented on the official product page and
public Nuke documentation:

- <https://www.videocopilot.net/products/opticalflares>
- <https://video-copilot.gitbook.io/opticalflaresnuke/using-optical-flares-for-nuke/creating-a-lens-flare-from-scratch>
- <https://video-copilot.gitbook.io/opticalflaresnuke/using-optical-flares-for-nuke/dynamic-triggering-and-automatic-animation-of-lens-objects>
- <https://video-copilot.gitbook.io/opticalflaresnuke/using-optical-flares-for-nuke/lens-flare-obscuration>

## MotionForge model

The public API should expose a declarative flare scene rather than a monolithic effect with dozens
of unrelated fields:

    LensFlareEffect
      source: FlareSource
      elements: Vec<FlareElement>
      animation: FlareAnimation
      occlusion: Option<FlareOcclusion>
      output: FlareOutput

### Sources

FlareSource supports:

- normalized 2D point position;
- animated point trajectory supplied by the host;
- 3D light projection supplied by a future 3D host;
- bright-region extraction from an input image;
- mask/contour-derived positions.

The source contract must separate detection from rendering. A host can provide multiple source
points, and one effect instance can render all of them.

### Elements

Initial generic elements:

- Glow: radial or elliptical Gaussian-like emission;
- Halo: annular glow with inner and outer radius;
- Ring: thin annular reflection;
- Streak: directional anamorphic streak;
- Ghost: displaced reflection along the source-to-center axis;
- Iris: polygonal or circular aperture response;
- Starburst: configurable ray count and rotation;
- Texture: caller-provided RGBA sprite;
- Chromatic: wavelength-separated edge contribution.

Every element has a stable ID, normalized position along the flare axis, scale, rotation, color,
opacity, blend mode, and optional procedural animation. The element stack is user-owned and
serializable in a MotionForge-native format.

### Occlusion and tracking

FlareOcclusion accepts an alpha or luminance matte and exposes threshold, softness, and radius.
The occlusion factor is computed independently from flare generation so the same matte can be
shared by multiple sources.

LuminanceTracking exposes threshold, softness, downsample scale, maximum source count, and
temporal stabilization. It must have a deterministic CPU reference for tests.

### Animation

Animation is deterministic and seedable:

- border/center trigger curves;
- shimmer phase and speed;
- flicker amount, frequency, mode, and seed;
- source-relative ghost scaling;
- frame-index and timestamp input.

No hidden global random state is permitted. A host can reproduce a render from the scene,
parameters, frame index, and seed.

### Output

The internal render domain is linear HDR RGBA16Float or RGBA32Float. The final composite supports
additive, screen, and premultiplied-alpha policies. RGBA8 is an output conversion, not the
internal accumulation format.

The graph should be structured as:

    source extraction / projection
      -> optional luminance tracking
      -> optional occlusion
      -> element placement and animation
      -> element rasterization
      -> chromatic separation / texture processing
      -> HDR accumulation
      -> composite and output conversion

## Implementation phases

1. LensFlare data model, deterministic CPU reference, and one-pass procedural glow/halo WGSL.
2. Element stack with ring, streak, ghost, iris, and starburst primitives.
3. HDR accumulation and explicit blend/color policy.
4. Texture sprites with caller-owned image resources and linear sampling.
5. Source luminance tracking with temporal stabilization.
6. Alpha/luminance occlusion and mask positioning.
7. Seeded shimmer, flicker, and border-trigger animation.
8. 3D light projection contract, without coupling the effect to a scene engine.
9. Public preset serialization using a MotionForge-owned schema and original example presets.
10. GPU benchmarks and quality fixtures across wgpu and Metal.

The first implementation must remain a normal EffectNode and must not submit GPU work or access
backend-specific handles directly.

## Quality gates

- CPU and WGSL references agree on procedural element output within a documented tolerance.
- Linear HDR accumulation is tested separately from RGBA8 conversion.
- Every animation is deterministic for a fixed seed and frame index.
- Occlusion is monotonic with respect to matte coverage.
- Luminance tracking is stable under small noise changes.
- No test or preset depends on commercial product assets or screenshots.
- The example renders a visibly changed input sequence into examples/optical_flare/output/.
