# fluxen-metal-sys

Low-level C ABI bridge between the optional Fluxen Metal backend and Apple's Metal framework. It supplies opaque native handles and bridge functions; safe resource ownership and graph execution belong to the backend above it.

This is an internal implementation crate. Application code should use the [`fluxen`](https://crates.io/crates/fluxen) facade and its feature-gated `fluxen::metal` namespace instead. Native Metal support is for macOS and requires Apple's platform tooling.

See the [Fluxen architecture](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/architecture.md) for backend boundaries.

## License

GPL-3.0-or-later. See the [license](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/LICENSE).
