# ONNX provider and graph boundary research

## Scope and conclusion

This is a read-only investigation of the ONNX path. The current graph adapter is intentionally a host-staged CPU-provider adapter. CoreML is selectable for the direct `InferenceNode::run` API, but it is not currently a graph provider. The repository has CUDA zero-copy capability-certificate contracts, but they do not establish a real ONNX Runtime (ORT) I/O binding or GPU allocation import path.

The largest safe immediate candidate is host-side copy reduction in the direct node API: `InferenceNode::run` converts `Tensor` into a new layout tensor and then into another `Vec<f32>` before creating an owned ORT input. When input layout already matches, that can potentially become a borrowed aligned view, as already done by the graph-operation path. This is a CPU copy optimization; it does not remove GPU readback/upload at the graph boundary. A real no-copy GPU graph path is blocked until an adapter can prove provider/device identity, allocation import, lifetime, and producer/consumer synchronization for actual ORT calls.

## Existing implementation

- `crates/onnx/Cargo.toml` pins `ort = 2.0.0-rc.15` with dynamic loading; CoreML, CUDA, TensorRT, and WebGPU are optional features. The facade exposes these as feature-gated `onnx-*` features.
- `OnnxModel::load` advertises and registers CoreML when built and available. CoreML is configured with `ComputeUnits::All` and `error_on_failure()`. `InferenceNode::run` accepts `HostStaging`, locks the session, invokes ORT, copies the output into an owned `Tensor`, and reports one input and one output copy.
- `OnnxExternalExecutor::for_graph` currently accepts only CPU provider models. Both the legacy node path and operation path reject non-CPU graph provider requests with `UnsupportedGraphProvider`. `execute` rejects direct device leases with `HostInputsRequired`; the available method is `execute_host_staged`.
- The operation graph path validates model hash, operation signature, runtime ABI, binding descriptors, scalar type, and static shapes. For aligned native-endian F32 host bytes it borrows the input through a casted slice; otherwise it materializes an aligned F32 conversion buffer. ORT output is copied into a `Vec<u8>` for `HostTensorPayload`.
- The legacy graph-node path additionally clones the host payload bytes into `Tensor::from_bytes` before calling `InferenceNode::run`; that path then performs the node's layout/value conversion. This looks like avoidable extra host copying if that legacy route remains supported.
- `TransferMetrics` records temporary input materialization and output bytes. `ExecutionDecision` records host staging copy counts. These are useful observability surfaces but do not identify provider-internal transfers or GPU synchronization.
- `crates/onnx/tests/coreml_provider.rs` verifies provider selection and a direct staged invocation. It does not test a CoreML-backed graph adapter or device allocation sharing.
- `crates/onnx/tests/cuda_zero_copy.rs` tests a neutral zero-copy certificate with fake contract fixtures. It verifies identity, lease completion, and copy accounting, but it is not evidence of an operational ORT CUDA binding.

## Benchmark evidence and limits

The current graph benchmark, `benchmarks/src/bin/onnx_host_staged.rs`, uses a synthetic Add+ReLU model and CPU provider. The current performance audit records a median full host-staged path of 6.097 ms at 640x360 (15 samples after 3 warmups), with 7,372,800 bytes read back, 3,686,400 bytes uploaded, 3 host copies, and 2 GPU submissions. These timings are a pipeline measurement, not ONNX kernel latency, and the synthetic model does not represent a practical model's compute-to-transfer ratio.

The existing conversion microbenchmark found cast-plus-copy at about 97,083 ns versus flat-map expansion at 107,119 ns for 3.69 MB. This is only a conversion microbenchmark and does not justify GPU/provider work by itself. Input borrowing can remove one 3.69 MB temporary from that graph path when input bytes are aligned and F32-native-endian.

## Provider and device-memory findings

Official ORT documentation says non-CPU providers run most efficiently when inputs and outputs are already arranged on the target device; otherwise ORT copies CPU inputs to the device and copies outputs back. I/O Binding can bind input values and preallocated output values or output memory. The device-tensor documentation specifically demonstrates externally allocated CUDA memory wrapped as an ORT value without copying, and describes DirectML resource/queue management. These are provider-specific interop contracts, not a generic promise that any EP accepts arbitrary GPU memory.

ORT's CoreML documentation confirms that CoreML may use CPU, GPU, and Neural Engine and is only available when the loaded ORT binary was built with CoreML support. The reviewed CoreML provider and device-tensor documentation does not provide a documented Metal texture/shared-buffer `OrtValue` import contract comparable to the CUDA example. Therefore CoreML provider selection alone cannot justify claiming that a MotionForge Metal/wgpu allocation is shared with ORT or that execution is GPU-resident.

The library's graph boundary already requires explicit `DeviceIdentity`, allocation identity, ownership/lifetime lease, and synchronization evidence. A valid GPU inference adapter must demonstrate that ORT's actual provider consumes the same allocation, preserves it for the whole run, and returns completion synchronization compatible with the graph executor. A shared Apple GPU family or use of Metal by both components is insufficient evidence: resources, devices, command queues, and fences must be explicitly interoperable.

## Recommended next slice

1. First optimize and measure the direct host API and legacy graph adapter's avoidable copies, without changing provider claims. Reuse the existing aligned borrowed-F32 conversion logic in both entry points; when layouts differ, keep the explicit layout conversion. In the legacy graph path, avoid materializing `payload.bytes().to_vec()` if the tensor validation contract can consume a borrowed view. Keep output ownership explicit.
2. Extend the benchmark to include a representative real model and report model load separately from warm inference, input/output dimensions and bytes, selected EP, full graph latency, ORT-reported latency, conversion time, and host copy counts. On Apple hardware, test CPU and CoreML separately with CoreML required (no silent fallback) and report unavailable provider/runtime as an environment skip.
3. Treat GPU-resident graph inference as a separate architecture slice. Start with one provider for which the pinned ORT API and loaded runtime offer an executable interop contract (CUDA is the best documented candidate). Implement a concrete runtime adapter behind the existing graph executor boundary only after it can expose real I/O binding, resource lease retention, provider completion, and device identity. Do not promote the current certificate test into a production capability claim.
4. For CoreML, first obtain a primary-source/documented API and a working prototype that wraps/imports a real Metal allocation into ORT and synchronizes it. If that is unavailable in the pinned ORT/CoreML APIs, retain typed `UnsupportedGraphProvider` for CoreML and use the staged path.

## Test and measurement plan for the candidate

- Add a contract test before implementation for matching-layout F32 input: output must match the independent expected tensor, `input_bytes` must report zero temporary materialization, and provider/placement/copy decisions must remain unchanged. Add a differing-layout case to prove that conversion remains correct and observable.
- Add a legacy graph operation test that asserts input values and output pixels/tensor bytes against an independent CPU reference, checks the declared binding identity and shape, and verifies copy accounting for the optimized host boundary.
- Benchmark before/after using identical warmed inputs, at least 30 measured iterations, median and p95, 640x360 and one small case, and the synthetic model plus one representative real model. Separate conversion, ORT call, output materialization, and end-to-end graph time. Record allocations or copied bytes, not only elapsed time.
- For any future device path, require an executable backend test with non-aligned/tiny shape, exact input/output allocation IDs, same physical device identity, retained lease until provider completion, explicit producer-to-provider and provider-to-consumer synchronization, and zero host copies measured at the real adapter boundary. Run with a required-provider policy and make missing runtime/hardware an explicit skip, never a pass.
- Re-run the facade integration test, ONNX focused tests, workspace checks, and visual/example quality gates if a visual model example changes. Inspect representative image input/output for any image inference example.

## Typed blockers / non-claims

- **CoreML graph provider unsupported:** `OnnxExternalExecutor` is CPU-only and returns `UnsupportedGraphProvider` for CoreML graph passes.
- **No real CUDA interop proof in this crate:** the zero-copy certificate is a contract validation fixture, not a runtime `IoBinding` integration.
- **No documented CoreML Metal-memory binding established:** provider availability does not establish external Metal tensor import, shared allocation identity, or cross-queue synchronization.
- **Graph staging remains material:** wgpu readback and subsequent upload are part of the current graph route. Host input borrowing removes an intermediate CPU buffer only; it does not eliminate device-host-device transfers.
- **Benchmark generality limited:** synthetic Add+ReLU data cannot predict real model speedups or establish that CoreML is faster for every model.

## Primary sources

- ONNX Runtime, [I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html): binding target-device inputs and preallocated outputs to avoid transfers in `Run()`.
- ONNX Runtime, [Device tensors](https://onnxruntime.ai/docs/performance/device-tensor.html): externally allocated CUDA tensors, pinned memory, and DirectML device/resource synchronization examples.
- ONNX Runtime, [CoreML Execution Provider](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html): CoreML build/runtime requirements and provider configuration.
- ONNX Runtime, [Execution Providers](https://onnxruntime.ai/docs/execution-providers/): provider partitioning and supported-provider overview.

