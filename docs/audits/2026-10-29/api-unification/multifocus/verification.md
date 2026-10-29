# Multifocus API audit and validation timing

## Audit findings

The library-wide API plan's intended pattern already matches production defaults and example usage:

| Setting | Library default | Native example | Legacy disk mode |
|---|---:|---:|---|
| Maximum registration iterations | 200 | 200 | No library semantic |
| Automatic crop | `true` | `true` | No library semantic |
| Crop inset | 0.015 | 0.015 | No library semantic |
| Focus levels | 6 | 6 | No library semantic |
| Sharpness coefficient | 1.0 | 1.0 | No library semantic |
| Contrast enhancement | `false` | `false` | No library semantic |

The existing `MultifocusNode` fluent API should remain the application path; no additional builder
or composition layer is justified. Two contract gaps remained. First, sharpness validation ran
only after proxy generation, registration, crop calculation, and graph lowering. This meant an
invalid setting could waste substantial host work and could be hidden by an earlier registration
failure. RenderGraph already rolls back a failed `attach`, but transactional rollback alone did not
prevent that CPU work. Second, callers could observe total attachment and executor time in the
example, but `MultifocusOutput` did not expose a distinct CPU preparation duration for the proxy,
registration, and crop stage required by the API plan.

## Changes

- Validate `Sharpen` before proxy allocation, similarity registration, or graph declaration. The
  invalid setting retains the typed `MultifocusError::Sharpness` result.
- Add `MultifocusOutput::preparation_duration`, measured around proxy creation, registration, and
  crop/warp metadata preparation. It excludes validation, graph lowering, and GPU execution.
- Update the native example to report CPU preparation, total graph attachment, and executor work
  separately. The node continues to declare graph work only; it never submits GPU work.
- Document the duration boundary and the `[0, 4]` sharpness range. No pixel algorithm, settings
  default, upload, shader, or visual output changed.

## Test-first evidence

The facade regression uses blank 32x24 inputs and NaN sharpness. Before the fix, attachment
returned the low-confidence registration error instead of the invalid-sharpness error, proving that
registration preceded setting validation. The graph happened to remain empty because the graph's
attachment transaction rolled back the late failure. A separate facade assertion initially failed
to compile because `MultifocusOutput` had no `preparation_duration` field.

After the changes, the focused facade suite passes all four tests, including the existing graph
rollback case and metadata/plan checks. The valid-attachment timing assertion checks that reported
CPU preparation is no greater than the measured total attach wall time; it does not require a
nonzero clock tick, avoiding a timer-resolution assumption.

## Test-first and verification results

- Before production edits, the invalid-sharpness facade test failed its typed-error assertion:
  blank images caused registration to fail first rather than returning `MultifocusError::Sharpness`.
  This demonstrates the expensive control path preceded setting validation. After the fix the
  regression passes and the graph remains empty.
- Before adding `preparation_duration`, the facade timing assertion failed to compile because the
  output had no such field.
- `cargo test -p motionforge --no-default-features --features wgpu --test multifocus_facade`
  passed: 4 tests.
- `cargo clippy -p motionforge --no-default-features --features wgpu --test multifocus_facade -- -D warnings`
  passed.
- `cargo fmt --all -- --check` passed.
- `rustfmt --edition 2024 --check crates/motionforge/tests/multifocus_facade.rs
  examples/multifocus/main.rs` passed.
- `cargo check -p motionforge-examples --bin multifocus` was blocked while compiling
  `ffmpeg-sys-next`: the local macOS SDK linker rejects `libSystem.B.tbd` with `malformed file`
  and unknown `arm64e.x1-macos` architecture. The focused facade suite compiled the changed
  library code, but the example's updated timing print could not be checked through its FFmpeg
  dependent package in this environment.

No visual behavior changed, and no GPU work is performed by attach. GPU pixel and visual oracle
verification were not repeated for this timing/validation-only change. The native example command
now reports CPU preparation separately from total attach and executor submission/readback timing.

## Boundaries

`preparation_duration` is an observed host-control interval, not an end-to-end latency promise. It
is suitable for separating control preparation from the graph declaration and executor stages;
applications should measure their own decode, readback, and session costs. Performance measurements
remain workload-specific. The library has no setting corresponding to the legacy application's
disk build mode.
