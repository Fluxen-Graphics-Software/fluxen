# fluxen-io

Media and image-document transport for Fluxen, including frame decoding and writing, audio helpers, and OpenEXR support. It wraps FFmpeg and native OpenEXR integration behind Fluxen types.

## For application developers

Use `fluxen::io` through the [`fluxen`](https://crates.io/crates/fluxen) facade with its `ffmpeg` feature. Building this crate requires compatible FFmpeg and OpenEXR development libraries; the OpenEXR bridge discovers its dependency through `pkg-config`.

The optional `ome-tiff` and `ome-zarr` features enable their respective scientific dataset paths. See the [public API guide](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/public-api.md) for format support, ownership, and streaming contracts.

## License

GPL-3.0-or-later. See the [license](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/LICENSE).
