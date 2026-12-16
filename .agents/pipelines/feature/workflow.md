# Feature workflow

Use to add or intentionally change behavior. The
[coordinator](../../coordinator.md) runs the [GSD stages](../README.md)
in `.planning/<task-key>/feature/`.

- Use the [analyst](../../analyst.md) and [challenger](../../challenger.md)
  to identify existing contracts, affected crates, and risks. Use the
  [architect](../../architect.md) to decide crate ownership, the public
  integration boundary where applicable, migration, and verification.
- Assign stable work IDs to acceptance criteria and keep them from test
  design through verification. Record `implemented`, `reviewed`, and
  `verified` separately. Keep untested criteria visible as partial. The
  [test implementer](../../test-implementer.md) records the initial failing
  case. Route the implementation to the role that owns the affected
  contract, backend, algorithm, effect, or IO boundary.
- The [verifier](../../verifier.md) checks the integrated behavior with
  the [verification commands](../../skills/motionforge-checks/SKILL.md) and
  all gates selected by the task's risk and public contract. Run the
  example quality gate and visual oracle for a changed visual effect.
