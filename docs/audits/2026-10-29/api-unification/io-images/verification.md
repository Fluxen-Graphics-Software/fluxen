# Image documents and EXR API verification

## Verdict

The current document API already covers the audited flat, multipart, and deep EXR workflows
without requiring another wrapper. Keep packed frame processing distinct from document transport.
No production API or implementation change is justified by this audit.

## Evidence

- `ImageDocument` models flat layers and planar channels; `MultipartImageDocument` models ordered
  flat/deep parts and variable deep samples. Their distinct types prevent flattening deep topology.
- Flat scanline and tiled round trips are covered in `crates/io/exr.rs`; multipart coverage checks
  ordered parts, flat/deep data, scanline/tiled storage, Half/Float channel types, metadata, and
  per-pixel deep sample lists.
- `crates/motionforge/tests/public_api.rs::facade_round_trips_a_multichannel_exr_document`
  exercises the public facade with mixed Half/Float RGBA channels. The same file has a GPU-plane
  path test for explicitly selected EXR channels.
- `examples/verify.rs::verify_exr` compares decoded input/output documents, checks dimensions,
  layer/channel names, HDR values, multipart order, and deep topology.
- `PlaneSelection`, `select_plane`, RGBA32F interleave/deinterleave, and `replace_plane` make the
  conversion and allocation boundary explicit. Selection and replacement copy sample vectors;
  adding a wrapper around these calls would not remove those copies or reduce GPU setup.
- Added a regression assertion that `ImageDocument::read_with_policy(..., FlatOnly)` returns
  `UnsupportedExrFeature` for multipart/deep input, while `MultipartImageDocument::read` preserves
  it. This confirms the flat API does not silently flatten or discard deep samples.

## Boundaries

- EXR documents are materialized in host memory; this API does not claim chunked or lazy EXR IO.
- `ImageMetadata` preserves only owner, comments, and pixel aspect. Other EXR attributes,
  chromaticities, and data/display window origins are outside the current model and are not
  represented as round-tripped metadata.
- `ExrSampleType` describes serialized precision; channel samples in memory remain `f32`.
- `ImageDocument::read_with_policy(Native)` intentionally returns a typed direction to
  `MultipartImageDocument::read`, since the flat return type cannot preserve multipart/deep data.
- Packed video/cache paths continue to reject document payloads explicitly.

## Verification

- Test-first: added the typed deep-to-flat rejection assertion before changing production code;
  the focused test passed without implementation changes.
- `nix develop --command cargo test -p motionforge-io native_bridge_round_trips_multipart_and_deep_samples` — passed.
- `nix develop --command cargo test -p motionforge-io exr::tests` — 10 passed.
- `nix develop --command cargo test -p motionforge --test public_api facade_round_trips_a_multichannel_exr_document` — passed.
- `nix develop --command cargo clippy -p motionforge-io --lib --tests -- -D warnings` — passed.
- `rustfmt --check crates/io/exr.rs` — passed.
