# ONNX model-bound graph execution verification

## Contract

`OnnxModel::inference()` builds the graph operation consumed by `RenderGraph`. The supported
host-staged executor can execute that exact operation with named input/output bindings, return
numeric tensor payloads, and report the actual loaded provider and host copies. The legacy
`InferenceNode` constructor remains available for advanced integrations. Graph execution currently
supports one input tensor and CPU-loaded ONNX Runtime sessions; unsupported provider/input
combinations return typed errors rather than silently selecting another runtime.

## Test-first evidence

- Added `graph_signature_tests::attached_graph_signature_is_reconstructed_from_its_bindings`.
- RED: before adding signature reconstruction, the focused test failed to compile because
  `signature_hash_for_external_pass` did not exist. After implementation it passes.
- Added a public-facade integration test that builds a deterministic Add+ReLU ONNX model, attaches
  the model builder to `RenderGraph`, executes via the host-staged adapter, and checks both named
  output tensors numerically plus provider/copy metrics.
- Updated the real wgpu host-stage integration fixture to use the model-bound builder and bind two
  named outputs (`output`, `sum`), checking graph outputs and actual host transfers.

## Commands and results

- `cargo fmt --all -- --check` — passed.
- `nix develop -c bash -lc 'MOTIONFORGE_REQUIRE_ONNX=1 MOTIONFORGE_REQUIRE_GPU=1 cargo test -p motionforge-onnx --test host_staged_wgpu real_wgpu_host_staging_invokes_onnx_and_uploads_provider_bytes -- --nocapture'` — passed, 1 test; ONNX Runtime and wgpu adapter were available.
- `nix develop -c bash -lc 'MOTIONFORGE_REQUIRE_ONNX=1 cargo test -p motionforge --features onnx --test onnx_model_builder_facade -- --nocapture'` — passed, 1 test; public test imports MotionForge only through the `motionforge` facade.
- Outside Nix, the same focused facade test explicitly skipped because the ONNX Runtime dynamic library was unavailable. The strict Nix run above removes that environmental skip.

## Runtime and copy evidence

The exercised graph operation ran on the loaded CPU provider and returned the deterministic
Add+ReLU values for both named outputs. The executor report records one host input copy and two
host output copies; the wgpu integration also verifies graph submission/readback/upload accounting.
This is host-staged execution, not zero-copy provider interop.

## Remaining boundary

The model-bound host adapter currently accepts one graph input and CPU-loaded sessions. Models
loaded against a different provider and graph operations with unsupported input cardinality fail
with typed errors. CUDA zero-copy and multi-input model binding are outside this slice.
