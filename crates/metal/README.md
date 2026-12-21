# fluxen-metal

The optional native Metal backend for Fluxen on macOS. It implements the backend-neutral execution contracts using the `fluxen-metal-sys` bridge.

## For application developers

Use the [`fluxen`](https://crates.io/crates/fluxen) facade with its `metal` feature; backend-specific integration is exposed through `fluxen::metal` on macOS. The native backend requires Apple Metal and the corresponding platform tooling.

Graphs remain backend-neutral; effects declare operations and do not submit GPU work themselves. See the [public API guide](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/public-api.md) for the supported contract.

## License

GPL-3.0-or-later. See the [license](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/LICENSE).
