# Public API and visual contracts

## Canonical API contract for agents

All new public API work must preserve the graph-first application model:

1. `fluxen::graph::RenderGraph` is the single composition API for sequential, branching,
   multi-input, multi-output, external, compositing, tensor, temporal, and custom operations.
   Graph nodes declare work; they never submit it themselves.
2. `RenderPlan` is the immutable compiled representation. `GraphSession` is the high-level
   execution/session facade for owned frames, streaming, batching, readback, and temporal state.
   Backend-specific `Executor` APIs remain advanced escape hatches.

The following routing is mandatory:

- A unary `EffectNode` is attached to a graph through the graph's unary adapter/helper. A linear
  chain is a graph segment, not a separate public execution model. Do not add another composition
  API alongside `RenderGraph`.
- Blending and layer compositing use `fluxen::graph::BlendNode` because they consume
  independent resources. Do not introduce one effect type per blend mode or hide a second input
  inside a unary effect.
- ONNX is a graph operation. Use the optional `fluxen::inference::OnnxModel` builder and
  attach named tensor inputs/outputs to `RenderGraph`. Do not add `InferenceEffect`, expose
  `ort` types, or make ONNX a special case in `EffectChain`.
- A custom portable effect implements the public `fluxen::effects::EffectNode` contract or
  uses `ShaderEffect` with declared shader resources. A custom execution/runtime integration uses
  a graph `Executor` only when it actually owns a different scheduling/backend boundary.
- `fluxen::advanced` is for backend, decoder, transport, and custom-runtime integrations;
  it is not a normal application entry point. `fluxen::gpu` is a transitional compatibility
  namespace; new examples and documentation use `fluxen::graph`.

API design rules:

- Start with the smallest realistic caller and keep the common path easy to read.
  For frame processing, use the [first-frame example](../crates/fluxen/README.md#process-a-frame)
  as the reference. Callers should supply real pixels once and reuse the session.
  Keep placeholder buffers and backend setup out of application code. Show the caller
  benefit of any new entry point and preserve access to explicit controls.
- Every application-facing type, trait bound, error, and example import must be reachable from
  `fluxen`; implementation crate paths may be re-exported by the facade but must not leak
  into consumer manifests or public signatures.
- Add new names under the narrowest semantic namespace (`graph`, `effects`,
  `algorithms`, `color`, `io`, `inference`, or `scientific`). Do not add new root-level flat
  re-exports except when preserving an existing pre-1.0 path is explicitly useful.
- Prefer typed descriptors, typed errors, and explicit ownership/format/metadata contracts over
  `Box<dyn Error>`, opaque string errors, backend enums, or unvalidated byte slices.
- Keep `Frame` as the temporal envelope and keep payload-specific models behind explicit types
  such as `ImageBuffer`, `FramePayload`, `ImageDocument`, tensors, or volumes. Do not add
  media-format-specific optional fields to `Frame` merely to avoid designing a payload boundary.
- Neutral graph and algorithm APIs must not depend on wgpu, Metal, FFmpeg, ONNX Runtime, or
  platform handles. Backend/provider interop belongs behind feature-gated adapters and must state
  copy, synchronization, lifetime, and fallback behavior explicitly.
- Before adding an API, search for an existing graph node, resource, or session operation. If the
  operation does not fit the graph model, write an architecture decision explaining why it is a
  new resource, node, executor, or host integration rather than adding a second composition API.
- Public API changes require a facade integration test, updated `docs/public-api.md`, and an
  example when the behavior is visual, media-related, or user-facing. Breaking pre-1.0 cleanup
  is allowed only with a migration note and audit evidence.

### Public capability integration gate

For every new or materially changed application-facing behavior, the brief and architecture
decision must name its primary integration boundary and cite the existing API it extends or explain
why a new boundary is needed. Classify the behavior, not every supporting type:

- `RenderGraph`: composable processing, represented by graph operations/nodes and the resources
  they consume or produce;
- `GraphSession`: execution and lifecycle over a graph, such as upload, streaming, batching,
  readback, cancellation, or temporal state;
- domain/facade support: builders, descriptors, configuration, results, errors, or utilities that
  support a graph or session capability;
- host/advanced adapter: external IO, provider, decoder, transport, or custom-runtime integration
  whose contract is outside graph composition.

If a capability performs processing that users are expected to compose with other operations, it
must declare its inputs, outputs, and dependencies through `RenderGraph` so the behavior appears in
the compiled plan. A `GraphSession` convenience may manage execution or bounded streaming of that
graph, but must not hide an independent composition model. For behavior intentionally outside graph
composition, record why graph composition is not part of its contract, place it in the appropriate
semantic facade namespace, and define ownership, copy, synchronization, lifetime, error, and
fallback behavior where applicable. This exception does not by itself justify placing ordinary
domain APIs under `advanced`.

The verifier rejects a public capability without this boundary decision. For graph-composable
behavior, require a facade-level contract that wires the capability with at least one other graph
operation and asserts resource identity/types, dependencies, parameters, and observable output or
metadata as applicable. For a session behavior that wraps graph work, verify it manages a
`RenderGraph` without creating another composition API. If a specialized session owns non-graph
processing, verify the concrete rationale and its bounded contract. For host/advanced adapters,
verify the documented boundary and its ownership/error/fallback contract; do not demand a fake
graph node for a descriptor, error, decoder, or other non-composable support type.

All repository content is English-only. Chat communication may use the user's language.

## Example behavior quality gate

Every visual effect exposed by the public facade must have a runnable example with effect-specific
input and output fixtures. A graph-construction-only example is insufficient for a visual effect.
The example must import MotionForge APIs only from `fluxen`, use an observable input, write
output artifacts into its own directory, document intentional exceptions, and be covered by the
example verifier run through `make examples-quality`.

The verifier must compare decoded pixels from input and output. A successful process exit or a
different file hash is not evidence that a shader is correct. Each case needs a semantic assertion,
such as grayscale output, channel preservation, inversion, first-frame identity, or measured
luminance/energy change. Adding a visual effect without its example specification and behavior
assertion is a quality-gate failure.

Generated outputs may remain ignored by Git, but the command that recreates them and the checks
that validate them must stay in the repository. A verifier failure must not be weakened into a
pass-only graph test.

## Visual oracle review

Automated pixel checks do not replace visual inspection for image and video effects. Before
accepting a visual effect change, inspect representative input/output frames with the image viewer
available to the agent. Compare composition, edge behavior, color, contrast, texture, temporal
consistency, halos, ringing, banding, clipping, seams, and unexpected blur. Inspect at least one
representative frame for every changed visual effect; inspect both an ordinary frame and an edge
case when the effect has borders, history, HDR, masks, or multiple sources.

Record the visual oracle result in the handoff or review report. A visual review is evidence of
what was observed, not a replacement for CPU references, GPU tests, or the example quality gate.

