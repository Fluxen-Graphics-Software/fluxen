# Color Effects API Verification

## Contract gap

`ColorGradeEffect` already accepted an optional `Lut3d` and lowered a grade plus LUT into one
compute pass after one graph upload. The named `ColorGradeNode` exposed the grade configuration,
but callers had to construct `ColorGradeEffect` themselves and use `from_effect` to reach the same
capability. That made the canonical node less convenient than the existing low-level effect API.

## Change and migration

Added `ColorGradeNode::with_lut(Lut3d)`. Existing construction remains valid:

```rust
let node = ColorGradeNode::new(input, grade);
```

The concise optional-LUT form is now:

```rust
let node = ColorGradeNode::new(input, grade).with_lut(lut);
```

Callers using `from_effect` do not need to migrate. The LUT value is moved into the existing
`ColorGradeEffect`; this wrapper adds no pixel processing, graph pass, copy, or backend behavior.
The LUT still requires one graph upload, and grade plus LUT still share one compute dispatch.

## Test-first evidence

Before adding the node method, the facade integration test
`color_grade_node_attaches_an_optional_lut_without_effect_wrapping` failed to compile because
`ColorGradeNode` had no `with_lut` method. After implementation it checks the 3D LUT upload data
size and descriptor, exact `motionforge.color-grade-lut` shader identity, input/LUT reads, output
write, workgroups, parameter size, and the two-pass upload-plus-compute plan.

The existing effect contract test independently checks the same one-upload/one-compute lowering.

## Verification

- `cargo test -p motionforge --no-default-features --test direct_nodes color_grade_node_attaches_an_optional_lut_without_effect_wrapping -- --exact` — passed.
- `cargo test -p motionforge-fx --test color_effects color_grade_with_lut_remains_one_compute_pass_plus_one_upload -- --exact` — passed.
- `cargo test -p motionforge --no-default-features --test direct_nodes` — passed (17 tests).
- `cargo fmt --all -- --check` — passed.
- `cargo clippy -p motionforge --no-default-features --lib -- -D warnings` — passed.
- `cargo clippy -p motionforge --no-default-features --tests -- -D warnings` — blocked by a concurrent unrelated `object_marker` integration test importing feature-gated `motionforge::GraphSession` without enabling `wgpu` (`crates/motionforge/tests/object_marker.rs:1113`). The `--lib` lint check passed; no object-marker files were changed in this slice.

No example pixels or visual effect behavior changed, so visual-oracle and example-output review
were not applicable to this graph declaration convenience method.
