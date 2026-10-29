# Scientific Analysis API Verification

## Disposition

`DistanceImage2d` closes the immediate extent/value-shape gap: the distance output now owns its
row-major samples and carries width, height, and validated `[x, y]` spacing. Its borrowed and
consuming accessors preserve the existing allocation. A follow-up adds an explicit `Unit` label to
the configuration and output. As with metric units, it labels the caller-supplied numeric scale and
does not convert values.

A separate high-priority unit metadata gap existed in `scientific::metrics`: `MetricConfig`
described spacing and boundary tolerance as physical, but had no unit, and Hausdorff/evaluation
outputs were raw distance scalars with no unit metadata. A caller could not recover the configured
distance scale from a detached report.

## Change and migration

`MetricConfig::with_unit(Unit)` now labels the existing spacing/tolerance scale. `MetricConfig::new`
retains its previous numeric behavior and defaults to `Unit::Unitless`. `HausdorffDistance::unit` and
`SegmentationMetrics::distance_unit` carry that label with the returned distances. This does not
convert spacing, thresholds, or samples; callers remain responsible for supplying values already
expressed in the selected unit. Dice, IoU, and boundary F1 remain dimensionless scores.

Existing calls need no migration. Callers with calibrated input can opt in:

```rust
let config = MetricConfig::new(spacing_xy, tolerance)
    .unwrap()
    .with_unit(Unit::Micrometer);
```

## Test-first evidence

Added `metric_distance_results_retain_the_configured_unit` before implementation. Its red run
failed to compile because `MetricConfig::with_unit`, `HausdorffDistance::unit`, and
`SegmentationMetrics::distance_unit` did not exist. The test now covers the legacy Unitless default,
Micrometer propagation to Hausdorff and grouped results, the known anisotropic-spacing distance,
and unchanged dimensionless Dice/IoU values.

## Verification

- RED: `cargo test -p motionforge-science --test scientific_workflows metric_distance_results_retain_the_configured_unit -- --exact` failed to compile because the config and result unit API was absent.
- `cargo test -p motionforge-science` — passed (28 tests across unit, integration, and doc-test targets).
- `cargo test -p motionforge --no-default-features --features scientific --test scientific_workflows` — passed (1 facade test).
- `cargo clippy -p motionforge-science --all-targets -- -D warnings` — passed.
- `rustfmt --edition 2024 --check crates/science/metrics.rs crates/science/tests/scientific_workflows.rs` — passed.
- `cargo fmt --all -- --check` — passed in the integrated follow-up after concurrent workspace formatting completed.

No algorithm, image payload, graph, or GPU scheduling behavior changed. The distance output unit
metadata gap is now closed by the follow-up recorded in
`docs/audits/2026-10-29/api-unification/scientific-distance/verification.md`.
