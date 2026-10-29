# Blend and Compositing API Verification

## Contract gap

The blend WGSL declares RGBA8 storage output and the algorithm graph helper rejects non-RGBA8
inputs. However, `BlendEffect::build_layers` accepted any two matching D2 pixel formats. A pair of
Rgba16 textures could therefore produce a graph plan that cannot satisfy the shader's storage
format contract. The masked path also added its alpha-mask pass before calling the blend builder,
so unsupported source descriptors could leave partial graph work behind.

## Change and migration

`BlendEffect` now validates both source descriptors before declaring work. It requires D2 RGBA8
inputs with matching extents. The masked path performs this check before adding the mask pass.
Multi-input resources remain explicit, and valid plans retain one unmasked blend pass or the
existing apply-mask plus blend passes. No source pixel copy or upload was added.

No migration is needed for valid RGBA8 callers. Previously accepted non-RGBA8 plans now return the
existing typed `EffectError::Graph(GraphError::UnsupportedTextureFormat { .. })` during graph
attachment.

## Test-first evidence

Facade test `blend_node_rejects_formats_not_supported_by_its_rgba8_shader` was added before the
implementation change. With two matching Rgba16 graph inputs it failed because the current node
accepted a format unsupported by the shader. The assertion checks the typed error and that graph
attachment leaves no passes behind. A second facade test checks that a masked invalid blend is
rejected before its mask pass is declared. Existing facade/effect tests cover explicit two-input
reads, one-pass unmasked composition, and two-pass masked composition. A new direct-node test
asserts the exact `apply-mask` and `blend` resource edges and output write.

## Verification

- `cargo test -p motionforge --no-default-features --test direct_nodes` — passed (21 tests).
- Both new format-validation tests — passed individually.
- `masked_blend_keeps_explicit_mask_and_blend_passes` — passed with exact shader/resource assertions.
- `cargo test -p motionforge-fx --lib tests::blend_effect_composes_two_layer_inputs_without_backend_types -- --exact` — passed; confirms the unmasked effect emits one pass with explicit background/foreground reads.
- `cargo test -p motionforge-fx --test color_effects` — passed (10 tests).
- `cargo clippy -p motionforge-fx --no-default-features --lib -- -D warnings` — passed.
- `cargo fmt --all -- --check` — passed.
- The existing `public_api` target is gated on both `wgpu` and `ffmpeg`; enabling them failed in the external `ffmpeg-sys-next` build because the local macOS SDK linker rejected `libSystem.B.tbd`'s `arm64e.x1-macos` architecture (`ld: tapi error: malformed file`). The equivalent graph mask contract is covered by the new feature-independent facade test above.

GPU backend execution and visual review were not required for this validation-only contract change;
the shader and valid RGBA8 behavior are unchanged.
