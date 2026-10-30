# ONNX direct-input borrowing challenge

## Scope and verdict

Read-only challenge of the direct `InferenceNode::run` host input path. No code, tests, or benchmarks were changed or run.

The optimization is valid with a narrower claim: for an already matching-layout `Tensor`, MotionForge can avoid its own intermediate tensor clone and `Vec<f32>` materialization by borrowing a safely aligned native-endian F32 view and passing it to ORT's `TensorRef`. The pinned `ort` API constructs the `OrtValue` over the supplied slice pointer and retains the borrow lifetime; it does not copy that slice while creating the view. This establishes removal of a MotionForge host-side materialization, not end-to-end zero-copy execution. ORT may still stage CPU input to an accelerator provider during `Run()`.

When layouts differ, `Tensor::to_layout` performs a real permutation and must materialize a new buffer. That output can then be borrowed for the duration of `session.run`. Do not weaken this conversion or reinterpret the original bytes under the target shape.

## Findings

### High — matching-layout path currently performs avoidable host allocations

`crates/onnx/tensor.rs:144-146` returns `self.clone()` for equal layouts, cloning the full `Vec<u8>`. `crates/onnx/inference.rs:1008-1010` then calls `as_f32_slice`, which delegates to `f32_values()` and collects another `Vec<f32>`. The result is moved into a boxed slice for owned `OrtTensor::from_array`, so the final Vec-to-Box conversion can reuse its allocation, but it does not undo the preceding full byte clone and byte-to-float materialization. The work is avoidable for the matching-layout case.

**Smallest safe design:** keep the original `Tensor` borrowed; for matching layout, obtain `&[f32]` only through a checked native-endian/alignment cast (e.g. the already-existing `prepare_host_f32_input` logic); if that cast fails, materialize a native-endian aligned `Vec<f32>`. Build `OrtTensorRef::<f32>::from_array_view((shape, slice))`, then keep the owner and slice alive and unchanged until synchronous `session.run` returns. For mismatching layout, retain `to_layout` and apply the same checked view/fallback to that converted tensor.

### High — `Tensor` byte storage does not guarantee `f32` alignment

`Tensor` stores bytes in `Vec<u8>` (`crates/onnx/tensor.rs:40-45`), and `Tensor::from_bytes` accepts arbitrary byte-vector allocations after checking only length (`:64-95`). Although normal allocators often return stronger alignment than requested, Rust's `Vec<u8>` type does not promise `f32` alignment. A raw cast or `from_raw_parts` would therefore be unsound for all `Tensor` values. The existing graph helper correctly uses `bytemuck::try_cast_slice`, which rejects misalignment and falls back to decoding bytes with `f32::from_ne_bytes` (`crates/onnx/inference.rs:1723-1738`). Reuse this safety boundary; do not add an unchecked cast.

### Medium — ORT view lifetime is bounded by synchronous inference, but not by provider internals

The pinned `ort` source (`ort-2.0.0-rc.15/src/value/impl_tensor/create.rs:193-226`) documents `TensorRef::from_array_view` as a borrowed tensor, passes the slice pointer to `CreateTensorWithDataAsOrtValue`, and sets the ORT value as non-owning. `TensorRef<'a, T>` ties the wrapper to the input lifetime. In this path, the input owner and any fallback `Vec<f32>` must remain alive through `session.run`; constructing a local `TensorRef` before the call naturally enforces that. Do not move input ownership into a spawned/asynchronous inference call without extending the lease to completion.

ORT's C API documentation explicitly says `CreateTensorWithDataAsOrtValue` uses a user-supplied buffer and that `p_data` remains caller-owned. However, CPU-backed input to a non-CPU execution provider can still be copied by ORT as part of `Run()`. Thus “no MotionForge temporary input buffer” is supportable; “no input copy” or “zero-copy inference” is not established by this change.

### Medium — conversion accounting and staging-copy accounting describe different boundaries

`TransferMetrics.input_bytes` says it counts bytes materialized in a temporary runtime-input buffer (`crates/onnx/inference.rs:402-406`), but direct `InferenceNode::run` currently reports `input.byte_len()` unconditionally (`:1062-1065`). The graph operation instead reports `input_values.materialized_bytes()` (`:1651-1658`), which is zero for its borrowed path. A direct-path change should align `input_bytes` with actual MotionForge temporary materialization: zero for successful borrow, input size when fallback/layout conversion materializes (specify whether conversion and runtime packing are both counted; avoid double counting one allocation). `ExecutionDecision.input_copies` is a separate host-staging/provider decision (`:443-445`); do not set it to zero merely because the Rust wrapper borrowed memory, since provider-internal CPU-to-device staging is not observed here and its present meaning may include boundary staging rather than a Rust allocation.

The CoreML provider test currently asserts `transfer.input_bytes == input.byte_len()` (`crates/onnx/tests/coreml_provider.rs:56`), so it codifies the old metric behavior rather than independently verifying a copy. It will need an explicit update if this metric contract changes.

### Low — layout conversion remains necessary and safe when actually requested

`to_layout` returns a new `Tensor` for distinct layouts, permuting values by axis and constructing the target shape (`crates/onnx/tensor.rs:144-205`). This is an owning copy, and the input can then be borrowed from the converted tensor during inference. Falsifying this distinction would be a layout correctness bug: feeding source-order bytes with the target shape silently changes tensor semantics. Matching the layout only avoids permutation work; it does not mean the underlying tensor was initially aligned for F32.

## Falsifying contract tests for the implementation phase

1. **Matching layout, aligned bytes:** use a fixture whose byte buffer is demonstrably `f32`-aligned; assert independent expected output, zero `TransferMetrics.input_bytes`, and unchanged selected provider/placement. Instrument or expose the input view address in a test-only seam and assert it equals the `Tensor` payload address, so a hidden copy cannot satisfy the test.
2. **Matching layout, deliberately unaligned bytes:** construct valid F32 bytes at an offset address; assert no panic/UB, correct output bits including `-0.0` and a NaN payload if the model preserves them, and a reported materialization equal to the fallback allocation size.
3. **Different layouts:** use a non-symmetric NCHW/NHWC fixture with independently enumerated expected values; assert the converted shape and output values, and that conversion is reported as materialized. A symmetric fixture would fail to reveal accidental reinterpretation.
4. **Borrow lifetime:** run the synchronous API while the Tensor remains immutably borrowed; compile-time ownership must prevent dropping/mutating it before the call returns. If async inference is introduced, add a completion/lease test before allowing the borrowed path there.
5. **Provider-copy wording:** for CPU and an available accelerator provider, report MotionForge materialization separately from provider staging. Do not assert zero device transfer solely from the pointer-identity test.

## Evidence and primary sources

- Local implementation: `crates/onnx/tensor.rs:40-45,64-95,144-205`; `crates/onnx/inference.rs:989-1078,1590-1659,1710-1738`.
- Pinned local dependency source: `~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/ort-2.0.0-rc.15/src/value/impl_tensor/create.rs:193-226` (`TensorRef::from_array_view` constructs a non-owning view over the provided slice).
- ORT C API, [`CreateTensorWithDataAsOrtValue`](https://onnxruntime.ai/docs/api/c/struct_ort_api.html): documents the caller-supplied buffer and caller ownership.
- ORT, [I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html): documents that non-CPU EPs may copy CPU inputs during `Run()` when inputs are not already on the target device.
- ORT, [Device tensors](https://onnxruntime.ai/docs/performance/device-tensor.html): external device allocation wrapping and provider-specific device I/O binding are separate interop mechanisms.

## Challenge conclusion

Proceed with a checked borrowed `TensorRef` fast path, but name and report it as **MotionForge input-materialization avoidance**. Preserve owned layout conversion on mismatch and a safe aligned fallback. Keep the borrowed owner alive through synchronous `Run()`. Treat provider-internal transfers and GPU zero-copy as unmeasured and unchanged by this optimization.
