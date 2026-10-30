# ONNX direct input materialization decision

## Decision

Optimize `InferenceNode::run` without changing the public API or execution model. When the input
layout already matches the binding, borrow its bytes as native-endian `f32` only through a checked
alignment cast. If that is not possible, decode into an aligned owned buffer. When layouts differ,
retain the existing semantic permutation, then borrow or safely decode the converted tensor. Keep
the tensor owner and any fallback buffer alive through the synchronous `Session::run` call.

Report `TransferMetrics.input_bytes` as bytes in MotionForge-created temporary runtime input
storage: zero for a borrowed matching-layout input and the materialized buffer size for fallback
or layout conversion. This metric does not measure provider-internal staging. Keep
`ExecutionDecision.input_copies` and `HostStaging` behavior unchanged; this change makes no
zero-copy inference or device-residency claim.

## Evidence and falsification

The test-first runtime contract fails today for matching-layout input (`input_bytes` reports 8
instead of 0) and passes for layout conversion. The challenger confirms that `Tensor` owns
`Vec<u8>`, which does not guarantee `f32` alignment, so unchecked pointer casts are forbidden.
The existing graph path already has a checked borrow-or-decode helper and uses ORT's borrowed
`TensorRef`; reuse that boundary. A focused runtime test with aligned input and an independent
layout-conversion fixture falsifies incorrect values or accounting. Provider-internal copies remain
outside the observable contract.

## Ownership and scope

Owner: `crates/onnx/inference.rs`; focused contract tests are in
`crates/onnx/tests/g2_provider.rs`. This is an ONNX adapter implementation detail. No facade,
graph, backend, or public API changes are needed.
