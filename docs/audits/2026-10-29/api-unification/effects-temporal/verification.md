# Temporal Effects API Verification

## Disposition

Temporal history remains explicit: graph callers bind a history `TextureId`, and temporal
session callers retain the documented session lifecycle and discontinuity policy. No builder or
implicit scheduling API was added.

One concrete descriptor-validation inconsistency was found in `TemporalDenoiseEffect`. It compared
the entire input and history `TextureDesc`, including usage flags. A current-frame input commonly
needs both `SAMPLED` and `STORAGE`, while a history texture only needs `SAMPLED`; both are valid for
the same denoise shader when dimension, extent, and format match. `TemporalBlendEffect` already
checks those compatibility fields rather than requiring identical usage flags.

## Change and migration

Temporal Denoise now validates matching texture dimension, extent, and pixel format, matching the
temporal blend contract. Existing valid call sites are unchanged. A history resource with the same
image shape/format but a compatible usage set is accepted; mismatched shape or format continues to
return `EffectError::HistoryMismatch`. History remains explicitly provided, and no host readback,
measurement, or scheduling behavior changed.

## Test-first evidence

Added facade test `temporal_denoise_accepts_history_with_compatible_shape_and_format` before the
implementation change. It failed with `HistoryMismatch` when input usage was `SAMPLED|STORAGE` and
history usage was `SAMPLED`, despite identical D2 extent and RGBA8 format. After the change it
asserts attachment succeeds and the pass reads both input and designated history and writes the
returned output.

Existing direct-node coverage continues to assert that missing history and mismatched extent are
rejected transactionally.

## Verification

- RED: `cargo test -p motionforge --no-default-features --test direct_nodes temporal_denoise_accepts_history_with_compatible_shape_and_format -- --exact` — failed as expected with `HistoryMismatch` caused solely by usage flag difference.
- `cargo test -p motionforge --no-default-features --test direct_nodes` — passed (18 tests), including missing/mismatched history transactional cases.
- `cargo test -p motionforge-fx --test color_effects` — passed (10 tests).
- `cargo fmt --all -- --check` — passed after formatting the new test.
- `cargo clippy -p motionforge-fx --no-default-features --lib -- -D warnings` — passed.

No example output or temporal state transition changed; the visual oracle and example gate are not
applicable to this descriptor compatibility correction.
