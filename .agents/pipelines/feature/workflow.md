# Feature workflow

Use to add or intentionally change behavior. The
[coordinator](../../coordinator.md) uses the [GSD stages](../README.md). Formal tasks keep
evidence in `.planning/<task-key>/feature/`; T1 may stay inline.

- Identify existing contracts, affected crates and risks; decide ownership, integration
  boundary, migration and verification. For T2/T3 cover independent analysis and challenge plus an architecture decision; one
  independent read-only agent may combine compatible roles. T1 work may be handled inline.
- For formal work, track acceptance criteria by work ID through `implemented`, `reviewed` and
  `verified`. For lightweight work, one concise record can capture those outcomes. Keep untested
  criteria visible. A test implementer or the coordinator records the initial failing case for
  behavior changes, then the owning implementer completes the coherent batch.
- The verifier (or coordinator for T1) checks the integrated behavior using the
  [risk-selected checks](../../skills/motionforge-checks/SKILL.md). Run the affected semantic
  examples and visual oracle for changed visual effects; use full example quality for releases
  or broad visual changes.
