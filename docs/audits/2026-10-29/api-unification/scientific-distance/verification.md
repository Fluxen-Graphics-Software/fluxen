# Scientific distance image API verification

## Contract

`motionforge::scientific::distance_transform` and its configured variant return `DistanceImage2d`.
The value carries width, height, validated `[x, y]` spacing, an explicit unit label, and row-major
values. `values()` borrows the existing allocation and `into_values()` moves it without copying.
The unit labels the numeric spacing scale and does not convert spacing or output values. The CPU
algorithm and its work are unchanged.

## Test-first evidence

Added facade assertions in `crates/motionforge/tests/scientific_segmentation.rs` before changing
production code. The red run used:

```text
cargo test -p motionforge --no-default-features --features scientific --test scientific_segmentation
```

It failed to compile because `distance_transform` still returned `Vec<f64>` and therefore had no
`width`, `height`, `spacing`, `values`, or `into_values` methods. The first attempt with default
features was blocked during `ffmpeg-sys-next` linking by the local SDK error `malformed file` in
`libSystem.B.tbd` (unknown `arm64e.x1-macos` architecture); disabling unrelated default features
allowed the intended contract-red result.

A follow-up facade test for unit metadata failed to compile because `DistanceTransformConfig` had no
`with_unit` method and `DistanceImage2d` had no `unit()` accessor. The implementation adds the
metadata without changing the transform's numeric calculations. The failing command was
`cargo test -p motionforge --no-default-features --features scientific --test scientific_segmentation distance_image_preserves_default_and_configured_unit_without_converting_values -- --exact`.

## Migration

Pre-1.0 callers that previously iterated the returned `Vec<f64>` should iterate
`distance.values()`. Callers that need ownership of the raw vector can use `distance.into_values()`.
`distance_transform(mask, spacing)` and `DistanceTransformConfig::euclidean(spacing)` default to
`Unit::Unitless`, preserving prior numerical behavior. Callers with calibrated spacing can select
the matching label with
`DistanceTransformConfig::euclidean(spacing).with_unit(Unit::Micrometer)` and inspect
`DistanceImage2d::unit()`. This annotates the supplied scale; it does not convert values. The
example now reads its text artifact through the borrowed accessor. Callers that construct
`DistanceTransformConfig` with a struct literal should add `unit: Unit::Unitless` or use
`DistanceTransformConfig::euclidean`. No output artifact format changed.

## Verification results

- `cargo test -p motionforge --no-default-features --features scientific --test scientific_segmentation`
  passed: 4 facade tests, including anisotropic row-major values, 1x1 extent, spacing, unit default
  and propagation, identical numerical values across unit labels, and ownership extraction.
- `cargo test -p motionforge-science` passed: 28 unit, integration, and documentation tests.
- `cargo clippy -p motionforge-science --all-targets -- -D warnings` passed.
- `rustfmt --edition 2024 --check crates/science/lib.rs crates/motionforge/lib.rs
  crates/motionforge/tests/scientific_segmentation.rs examples/scientific_segmentation/main.rs`
  passed.
- `cargo fmt --all -- --check` passed after formatting the scientific implementation and facade
  test changes.
- `cargo clippy -p motionforge --no-default-features --features scientific --tests -- -D warnings`
  is blocked by a concurrent Object Marker lint in `crates/motionforge/algorithm_nodes.rs:149`
  (`unnecessary_lazy_evaluations`). No lint was reported in the scientific distance code before
  Clippy stopped on that error.
- Default-feature test execution is unavailable in this environment because `ffmpeg-sys-next`
  linking fails against the local macOS SDK `.tbd` file; the scientific-only build and tests pass.

The distance algorithm remains quadratic and CPU-only, as required by this API-only slice; its
performance was not changed or claimed as part of this work.
