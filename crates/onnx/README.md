# fluxen-onnx

Optional ONNX inference integration for Fluxen tensors and graphs. The implementation uses ONNX Runtime without exposing `ort` types in the application-facing API.

## For application developers

Enable `onnx` on the [`fluxen`](https://crates.io/crates/fluxen) facade and use `fluxen::inference`. Build an `OnnxModel` and attach named tensor inputs and outputs to `fluxen::graph::RenderGraph`. Execution needs a compatible ONNX Runtime dynamic library; set `MOTIONFORGE_ONNX_RUNTIME` to its path when runtime discovery cannot find it.

Provider integrations are optional and must be supported by the installed runtime. The implementation crate exposes `coreml`, `cuda`, `tensorrt`, and `webgpu` features; facade users select the corresponding `onnx-*` feature. See the [inference contract](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/public-api.md).

## License

GPL-3.0-or-later. See the [license](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/LICENSE).
