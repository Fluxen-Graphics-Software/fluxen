---
name: build-system
description: Plan and diagnose Fluxen Cargo, Make, Nix, platform, native dependency, CI, packaging and release builds.
---

# Build and distribution

Read [Makefile](../../../Makefile), [workspace](../../../Cargo.toml),
[toolchain](../../../rust-toolchain.toml), [dev shell](../../../flake.nix)
and the affected manifests. Check the selected target, profile, lockfile,
feature closure, environment and native prerequisites. Use the pinned
rustup toolchain inside the Nix shell. Check actual resolved tool versions
and paths before attributing a failure to source code.

## Launch and diagnose

The [launch owner](../../coordination.md#launching-checks) coordinates all
builds, tests, staging, diagnostic probes and retries across checkouts.
Use the [approved recipes](../motionforge-checks/SKILL.md) or the
[explicit queue](../motionforge-checks/QUEUE.md) for precise arguments.
Keep the shell warm, batch compatible work and avoid nesting launchers.
Set finite budgets for compilation and execution. Record the handle, inputs,
toolchain, platform, result and relevant log ranges. Check actual targets
and skips in the receipt.

Select from the current Makefile. These examples identify workloads for the
coordinator. Use Cargo package and feature arguments for narrower checks.

| Workload | Entry point |
| --- | --- |
| Debug workspace with all targets | `make build` |
| Single CLI with media | `cargo build -p fluxen-cli --bin mforge` |
| Facade without optional backends | `cargo check -p fluxen --no-default-features` |
| Optimized executables | `make release` |
| Native-assisted CLI bundle | `make release-cli` |
| Formatting and warnings | `make fmt-check` and `make lint` |
| Test selection and execution | `make test-plan`, `make test-affected`, `make test-fast`, `make test-full` |
| Inventory and diagnostics | `make test-inventory`, `make test-timings`, `make test-probe` |
| Fresh timing budget | `make test-budget TEST_RUNS=10 TEST_SECONDS=60` |
| Public consumer | `make check-external-consumer` |
| Dependency and identity boundaries | `make boundary-check` |
| Broad integration | `make test-ci` with additional resource, numerical and visual gates as required |

Use the [test tier definitions](../../test-tiers.md) to interpret coverage.
Check the source base and affected paths before selecting a tier. Preserve
the original failure through any diagnostic replay.

Use `cargo doc --no-deps` for selected documentation targets. The Make doc
recipe opens a browser. Use [local launch](../fluxen-launch/SKILL.md) for
interactive sessions. Avoid `make clean` as a first diagnostic. If stale
generated code, headers, native libraries or environment inputs are
suspected, compare tracked build inputs with what actually changed.
Inspect `build.rs` rerun declarations, `include!` paths, Cargo fingerprints
and feature unification. Rebuild the affected target in a disposable target
directory to isolate cache state. Record cold and warm timings separately.

## Platform checks

- **macOS** — verify host architecture, SDK, compiler and deployment
  target. For native Metal inspect the Objective-C++ bridge, ARC,
  exception handling and Metal/Foundation linking. Distinguish the
  `metal` feature from the wgpu Metal adapter. Check device and runtime
  availability independently from successful linking.
- **Linux** — verify target architecture, shared-library dependencies,
  loader search paths, symbol versions, minimum deployment ABI and GPU
  driver. Compare runtime and build hosts. Test the actual distribution
  on the intended minimum host before claiming compatibility.
- **Windows** — inspect the native target, MSVC or GNU toolchain,
  runtime, SDK, DLL discovery, executable suffixes and path handling.
  Check compiler flags and C++ standard for native bridges. Exercise
  actual Windows process and filesystem behavior on Windows. Record WSL
  as Linux. The flake supplies Darwin and Linux shells.
- **Native features** — inspect FFmpeg headers, codec libraries, bindgen
  and libclang for media. Check the OpenEXR package metadata and C++
  compiler for the native bridge. Verify the selected ONNX Runtime library,
  provider and model with the relevant feature and required-resource policy.
  Keep native SDKs, paths and flags confined to the adapters that use them.

Inspect target-specific dependency declarations and each affected `cfg`
branch, including disabled features. Record unavailable combinations by
target. Check published dependencies and package contents against
[public contracts](../../public-contracts.md). A local path build can
succeed while a published crate lacks a shader, readme or bridge header.

## Package and verify

For [release CLI](../../../docs/cli.md#native-assisted-release-bundle),
keep the media and native-PNG builds in separate target directories.
The [assembly script](../../../scripts/build_cli_bundle.py) stages
`mforge` and `mforge-media` together under `CLI_BUNDLE`. Verify the
resolved generation, hashes, executable mode and runtime dependencies.
Use a fresh destination on Windows. Test a supported native still, a
fallback to media with original arguments, and a rejected write that
preserves the existing destination. Exercise the assembled artifact
from a different directory. For a direct release use the standalone
`target/release/mforge`.

For CI compare the revision's actual job graph, artifacts, platform and
feature matrix with the local command. Inspect build and test dependencies
before diagnosing skipped release jobs. Verify artifact provenance, version,
checksums, licenses and intended package contents before distribution.
Signing, publishing, promoting, uploading or deleting releases require
their own authorization. Keep signing data out of logs and evidence.
