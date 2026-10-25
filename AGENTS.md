# MotionForge agent map

This repository is a Rust workspace for backend-agnostic temporal GPU image processing.

Before changing code, read:

1. `docs/status.md` for the active slice and blockers;
2. `docs/architecture.md` for crate boundaries and performance invariants;
3. `docs/agent-workflow.md` for role scopes and handoff evidence;
4. the relevant role file in `.agents/`.

Use targeted search with `rg` and file discovery with `fd`; inspect structure with `tree`.
Keep changes small and aligned with the active slice. Neutral crates must not depend on a
concrete GPU backend. Effects must not submit GPU work independently of the executor.

The repository's canonical implementation workflow uses Sapling (`sl`) for status, history,
commits, and pushes. Do not commit or push unless the user explicitly requests it.

All repository content is English-only. Chat communication may use the user's language.
