# fluxen-algorithms

Backend-neutral image and video algorithm configurations, CPU reference implementations, graph helpers, and shader sources used by Fluxen. The crate describes processing in terms of neutral resources; it does not own or submit work to a GPU device.

## For application developers

Use the [`fluxen`](https://crates.io/crates/fluxen) facade and its `fluxen::algorithms` namespace. Compose graph operations using `fluxen::graph::RenderGraph`; backend and execution details remain outside algorithm definitions.

The `internal-candidate-tests` feature is intended for workspace verification. See the [public API guide](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/public-api.md) and [numerical validation register](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/numerical-validation.md) for supported contracts and evidence.

## License

GPL-3.0-or-later. See the [license](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/LICENSE).
