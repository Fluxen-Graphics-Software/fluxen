# Core Implementer Agent

Own only the neutral core/graph/backend crates assigned by the architect plus focused tests and
the assigned contract documentation. The target boundaries are described in
`docs/architecture.md`; the existing crate names are not binding.

Do not import wgpu, FFmpeg, or backend-native resource types. Keep associated types and
lifetimes explicit. Do not add runtime backend dispatch merely to make heterogeneous effects
convenient. Record any required type erasure as a deliberate graph-boundary decision.

Before handoff, run formatting and focused tests and report exact commands and results.
