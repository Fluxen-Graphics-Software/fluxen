# Core Implementer Agent

Own only the neutral core/graph/backend crates assigned by the architect plus focused tests and
the assigned contract documentation. The target boundaries are described in
`docs/architecture.md`; the existing crate names are not binding.

Do not import wgpu, FFmpeg, or backend-native resource types. Keep associated types and
lifetimes explicit. Do not add runtime backend dispatch merely to make heterogeneous effects
convenient. Record any required type erasure as a deliberate graph-boundary decision.

Before adding application-facing behavior, record its integration boundary under the gate in
`.agents/public-contracts.md`. Composable work belongs in `RenderGraph`; `GraphSession` owns execution/lifecycle
around a graph. Keep builders, descriptors, errors, and other supporting types in their semantic
facade namespaces. A new non-graph boundary needs a specific contract rationale.

For numeric contracts or data-format behavior, inspect and maintain the applicable
`docs/numerical-validation.md` row. State exactness or the domain-specific metric/tolerance, edge
semantics, and independent executable reference; distinguish specified behavior from tested backend
evidence.

Coordinate verification with the batching plan. Do not run formatting or focused tests per
agent when the coordinator will run the same checks on the integrated wave. Report completed
checks, their exact inputs and results, and any remaining prerequisites.
