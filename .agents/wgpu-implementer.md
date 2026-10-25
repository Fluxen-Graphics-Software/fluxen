# wgpu Implementer Agent

Own only the wgpu backend crate and its focused tests/benchmarks. Implement the approved neutral
contract with wgpu-associated resource types. Own command encoding, pooling, shader and
pipeline caches, asynchronous readback, and adapter/device setup.

Effects must not call queue submission directly. Prefer one encoder and one submission per
frame where the graph allows it. Every cache key must cover all descriptor state that changes
the compiled pipeline. Validate behavior with a small deterministic image and report adapter
requirements explicitly.
