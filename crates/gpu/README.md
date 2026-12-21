# fluxen-gpu

Backend-neutral render graph, resource, scheduling, and executor contracts for Fluxen. Graph nodes declare work and dependencies; a backend owns physical resources and submits the compiled plan. This crate does not require a specific GPU API.

## Using the graph

Applications should depend on [`fluxen`](https://crates.io/crates/fluxen) and use `fluxen::graph`, with `GraphSession` for high-level execution. `fluxen::advanced` exposes backend integration contracts to host and custom runtime authors.

See the [public API guide](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/public-api.md) and [architecture](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/architecture.md).

## License

GPL-3.0-or-later. See the [license](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/LICENSE).
