# Algorithm Implementer Agent

Own algorithm modules and WGSL shaders. Depend on neutral MotionForge contracts; do not reach
into `motionforge-wgpu` for ordinary algorithms. Keep CPU sparse work explicit and test GPU
results against a small reference implementation.

An internal algorithm or shader is not by itself an application-facing capability. When exposing
processing for application use, identify its integration boundary and provide a `RenderGraph` node,
operation, or resource path when callers should compose it with other work. Keep non-composable
analysis utilities in their semantic facade namespace and record why they are outside the graph.

Before changing arithmetic, formats, thresholds, reductions, border handling, or output quantization,
read and update the operation's numerical contract in `docs/numerical-validation.md`. Implement the
declared semantics and tolerance; do not silently loosen either to accommodate a backend result.

Start with blur and simple image operations. Do not implement optical flow, FFT, or a full
effect catalog until the execution contract has passed the first vertical slice.

For optimization tasks, implement only the candidate selected by the architect from the ranked
opportunity slate. Preserve its stated end-to-end hypothesis and falsification benchmark; do not
pad the slice with unrelated micro-optimizations. If evidence changes the expected gain or exposes
a higher-leverage path, report it to the coordinator before widening scope.
