# ONNX legacy graph host-copy reduction

## Scope and decision

The legacy `OnnxExternalExecutor` graph adapter now passes matching-layout F32 host bytes through
the same checked borrow-or-decode boundary used by direct inference. It validates the byte view
without constructing an intermediate owned `Tensor`, then moves the output tensor's owned byte
buffer into `HostTensorPayload`. This removes two MotionForge-side full-tensor clones from each
legacy call. Unaligned input still uses the checked native-endian conversion buffer.

The public graph API, provider selection, and `HostStaging` placement are unchanged. In particular,
this is not device-resident ONNX inference: GPU readback/upload, provider-internal staging, and the
runtime-to-MotionForge output materialization remain. `TransferMetrics.input_bytes` counts temporary
MotionForge input storage; `ExecutionDecision.input_copies` and `output_copies` continue to report
the graph boundary's HostStaging copies.

## Test-first evidence

The legacy graph contract uses a real CPU ONNX Runtime Add+ReLU model and independent expected
values. Before implementation, its new accounting assertion failed because the old adapter's
report returned zero for a temporary input clone. After implementation, it asserts zero temporary
input bytes, eight output bytes for the fixture, one input and one output HostStaging copy, and the
expected `[0.0, 3.0]` output.

The production path reuses `InferenceNode::run_host_bytes`, which validates scalar type and shape,
keeps checked alignment handling, and owns any fallback buffer through the synchronous ORT call.
`Tensor::into_bytes` transfers output ownership rather than cloning its byte slice.

## Verification

Command:

```sh
cargo fmt --all -- --check
MOTIONFORGE_REQUIRE_ONNX=1 nix develop --command cargo test -p motionforge-onnx --all-targets
```

Formatting passed. All 28 tests passed with the required ONNX Runtime library, including the real
CPU provider and wgpu HostStaging integration: 9 unit tests, 5 CUDA contract tests, 8 graph/provider
tests, 1 wgpu HostStaging test, 1 runtime configuration test, and 4 zero-copy contract tests.
CUDA device execution was not requested by this suite and is not claimed.

## Performance evidence and limits

The isolated legacy graph benchmark used a synthetic Add+ReLU model, 640x360 F32 data, five warmups,
and 31 timed samples per run. Two old-copy baseline runs measured 0.824 ms and 0.933 ms median;
three candidate runs measured 0.712 ms, 0.692 ms, and 0.712 ms. The median of run medians fell from
0.8785 ms to 0.712 ms (18.9%). A prior three-run candidate set included 0.692 ms and was summarized
as 0.705 ms; use the directly reported per-run values above for reproducibility. All runs produced
the same output checksum (`9325412511042419267`). The local timings have noisy p95 tails and were
collected sequentially, so the measured latency difference is suggestive rather than a general
speedup guarantee.

The deterministic reduction is two full-size MotionForge clones removed per invocation: the
3,686,400-byte input `to_vec()` and the 3,686,400-byte output clone. One runtime output copy into
MotionForge-owned storage is still necessary for the current API. The GPU HostStaging path and its
device-host-device traffic were not changed or benchmarked as an optimization in this slice.

A final strict release benchmark (`MOTIONFORGE_REQUIRE_ONNX=1 MOTIONFORGE_REQUIRE_GPU=1`) produced
0.664 ms provider-only median, 0.256 ms for the model-bound graph provider segment, 0.691 ms for the
legacy graph adapter (31 samples, 5 warmups), and 5.218 ms for the complete HostStaging path (15
samples, 3 warmups). The full path used two GPU submissions, 7,372,800 readback bytes, and
3,686,400 upload bytes. The legacy checksum matched the old/candidate A/B runs. This is a new
candidate-only repeat, not another paired comparison; the full-path timing remains unpaired with
old code and no end-to-end speedup is attributed to clone removal.

## Next boundary

To pursue GPU-resident ONNX, the executor must prove real provider I/O binding, shared allocation
identity, device compatibility, lifetime retention, and synchronization at the adapter boundary.
The existing zero-copy certificate tests do not establish those runtime properties. Until then,
report only host-copy reduction and retain the typed HostStaging behavior.
