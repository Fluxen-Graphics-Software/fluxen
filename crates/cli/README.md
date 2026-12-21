# Fluxen CLI

`fluxen-cli` provides the `mforge` command-line application for working with Fluxen graphs and media. It depends on the public `fluxen` facade rather than importing internal implementation crates.

## Run from the workspace

```sh
cargo run -p fluxen-cli -- --help
```

The default `media` feature builds `mforge` with FFmpeg transport and the wgpu backend. The `onnx` and `scientific` features opt into additional capabilities. `native-png` builds the separate `mforge-png` helper; it is not the default binary. Native media and OpenEXR dependencies require development libraries.

For command reference, graph files, supported formats, and runnable examples, see the [CLI guide](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/cli.md). The CLI package is distinct from the application-facing [`fluxen`](https://crates.io/crates/fluxen) library.

## License

GPL-3.0-or-later. See the [license](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/LICENSE).
