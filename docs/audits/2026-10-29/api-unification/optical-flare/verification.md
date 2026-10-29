# Optical Flare GPU Element Bound Verification

## Test-first evidence

Added `crates/motionforge/tests/optical_flare_limits.rs` before changing production code. The first
focused run failed because the GPU graph accepted nine elements and silently encoded only the first
eight. The CPU reference test also confirms nine configured elements produce greater center
emission than eight for the deterministic fixture.

## Results

- `cargo test -p motionforge --test optical_flare_limits`: 2 passed.
- `cargo test -p motionforge-fx lens_flare`: 7 flare unit tests passed; other test binaries were
  invoked with the name filter and reported zero matching tests.
- `cargo fmt --all -- --check`: passed.
- `cargo clippy -p motionforge-fx --all-targets -- -D warnings`: passed.
- `cargo clippy -p motionforge --test optical_flare_limits -- -D warnings`: passed.
- `nix develop --command make examples-quality`: passed; optical flare pixel checks passed for all
  four frames and the verifier reported all registered examples passed.

The initial `make examples-quality` outside the Nix shell failed in the FFmpeg build script because
the system linker rejected `libSystem.B.tbd` from the installed SDK (`unknown architecture
arm64e.x1-macos`). Running the same full gate inside the repository's Nix development shell resolved
the toolchain mismatch.

The graph-level rejection test checks the exact typed error and verifies the graph retains only the
original input texture and no passes after rejection. No shader or pixels for supported scenes were
changed, so the existing visual output path remains identical; the new behavior only replaces
previously silent truncation with an explicit error.

## Visual oracle

Inspected:

- Input: `examples/optical_flare/input/frame-001.png`
- Output: `examples/optical_flare/output/frame-001.png`
- Input: `examples/optical_flare/input/frame-004.png`
- Output: `examples/optical_flare/output/frame-004.png`

Both configured flare sources appear in their intended regions. The chart, diagonal color edge,
and detail markers remain in place. No new seams or obvious clipping/banding appeared. These scenes
use no more than eight elements, so this visual review confirms the accepted GPU configuration path
is unchanged; the nine-element boundary is covered by the facade regression test.
