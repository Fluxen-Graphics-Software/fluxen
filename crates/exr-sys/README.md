# fluxen-exr-sys

Internal C++ bridge for Fluxen's OpenEXR transport. The crate owns the low-level ABI between Rust and OpenEXR; application-facing image-document operations are provided through the Fluxen IO facade.

Building requires OpenEXR development files discoverable as `OpenEXR` through `pkg-config`, plus a C++ compiler. Applications should depend on [`fluxen`](https://crates.io/crates/fluxen) and use `fluxen::io` with the appropriate feature instead of calling this bridge directly.

See the [public API guide](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/public-api.md) for image-document support and format contracts.

## License

GPL-3.0-or-later. See the [license](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/LICENSE).
