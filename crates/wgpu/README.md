# fluxen-wgpu

The wgpu execution backend for Fluxen render plans. It manages GPU execution resources, submission, and readback for the backend-neutral graph contracts.

## For application developers

Use the [`fluxen`](https://crates.io/crates/fluxen) facade with its `wgpu` feature and execute a graph with `GraphSession`. The `fluxen::wgpu` namespace exposes backend-specific integration for advanced callers. The default features of `fluxen` include `wgpu`.

A compatible wgpu adapter is required for GPU execution. The `internal-candidate-tests` feature is for workspace verification. See the [public API guide](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/public-api.md) for resource and readback contracts.

## License

GPL-3.0-or-later. See the [license](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/LICENSE).
