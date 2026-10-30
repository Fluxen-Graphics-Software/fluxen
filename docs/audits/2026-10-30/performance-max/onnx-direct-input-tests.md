# Direct ONNX input copy contract tests

## Scope

Add a focused runtime contract for the direct `InferenceNode::run` input path. Matching-layout
F32 input must report no temporary input materialization while preserving numerical output,
host-staged placement, and existing copy-decision semantics. A differing layout must still be
converted correctly and report the converted input buffer size. This test does not claim that ORT
or a selected execution provider performs no internal copies.

## Test-first evidence

Added `direct_node_borrows_matching_f32_input_and_materializes_only_layout_conversion` and
`direct_node_materializes_differing_f32_layout_without_changing_values` in
`crates/onnx/tests/g2_provider.rs`. Both use the deterministic Add+ReLU ONNX fixture and check
output values for matching NHWC and NCHW-to-NHWC input layouts.

Command:

```sh
MOTIONFORGE_REQUIRE_ONNX=1 \
MOTIONFORGE_ONNX_RUNTIME=/nix/store/9vc3ba03s4c4w1ijfa5sqvgpiimbhsls-onnxruntime-1.27.1/lib/libonnxruntime.dylib \
DYLD_LIBRARY_PATH=/nix/store/9vc3ba03s4c4w1ijfa5sqvgpiimbhsls-onnxruntime-1.27.1/lib \
cargo test -p motionforge-onnx --test g2_provider \
  direct_node_ -- --nocapture
```

The runtime loaded and inference produced the expected values in both cases. The matching-layout
contract failed on current behavior, while the differing-layout conversion contract passed:

```text
assertion `left == right` failed
  left: 8
 right: 0
```

`InferenceNode::run` currently reports the original tensor byte length as `input_bytes` and always
builds an owned ORT tensor from a boxed F32 slice. The runtime-backed contract therefore exposes
the missing no-temporary-materialization behavior. The conversion case is included to guard the
existing layout conversion behavior after the implementation changes.

## Implementation handoff

In `InferenceNode::run`, reuse the input payload only when its layout matches the binding and it
can be safely viewed as aligned native-endian `f32` data; otherwise retain the explicit layout
conversion/materialization path. The existing graph-operation path uses
`OrtTensorRef::<f32>::from_array_view` and `prepare_host_f32_input` for this boundary. Verify the
pinned ORT API's borrow lifetime is valid through `Session::run`; keep the session lock and input
slice alive until the call completes. Preserve `HostStaging`, provider selection, and the current
`ExecutionDecision.input_copies` meaning. Set `TransferMetrics.input_bytes` to temporary input
materialization bytes, not total tensor size, and retain output ownership/copy reporting.

The runtime-dependent contract requires the ONNX Runtime dylib shown above. No workspace or wide
CI checks were run in this test-design slice.
