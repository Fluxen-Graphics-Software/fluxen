---
name: code-safety
description: Review Fluxen logic, persistence, threading, resource lifetimes, unsafe boundaries, error handling, diagnostics and test safety.
---

# Code safety

Read [Rust policy](../rust-policy/SKILL.md) and the affected
[architecture contract](../../../docs/architecture.md). Trace the
successful operation and its early returns, cancellation, retry and
teardown. Inspect all affected conditional branches. Record a pre-existing
defect with its reproducer for the coordinator to route.

## Ownership and memory

- Use typed descriptors and checked conversions. Validate dimension
  products, offsets, row pitches, lengths and alignment before allocation
  or pointer arithmetic. Check empty, odd, oversized and truncated inputs.
  Keep unsafe operations narrow and document the invariant at each site.
- For native calls check representation, calling convention, nullability,
  buffer ownership, aliasing and lifetime. Pair each allocation with the
  correct release function. Keep raw handles inside the adapter. Verify
  partial construction, unwinding boundaries, callback lifetime and
  teardown after errors. Keep packed shader parameters in sync with host
  layout and workgroup bounds.
- Identify the owner of mutable state. Give workers immutable snapshots or
  explicitly leased data. Tie results to the submitted frame, revision and
  generation. Test an edit, replacement or stop while work is pending.
  Reject stale publication and preserve resources until their last consumer
  completes. Check repeated cancellation and restart.
- For condition variables check the predicate under the same mutex used
  for waiting. Recheck after each wakeup, coordinate predicate changes with
  notification and wake waiters at shutdown. Record lock order. Avoid
  holding locks across callbacks, blocking IO or device waits.
- Trace format, coordinate, alpha, color and time conversions at each
  boundary. Verify origin, handedness, signed orientation and degenerate
  cases with independent references. Follow the [numerical register](../../../docs/numerical-validation.md).

## Persistence and diagnostics

Check schema and version before resolving references. Preserve existing
data on unsupported inputs or failed writes. Exercise staged publication,
destination collisions, interrupted saves, sidecars and retry. Keep
reusable IDs stable through load, edit, undo and save. Follow the actual
format and its [persistence guidance](../../../docs/architecture/persistence-and-undo.md).

Keep diagnostics on the intended stream. Preserve machine-readable output
and binary payloads. Report the operation, relevant type or resource and
actionable failure without dumping source data, secrets, private paths or
the environment. Check user-facing errors and CLI exit status together.

## Tests

Use [test tiers](../../test-tiers.md), fixed fixtures and bounded resource
use. Prefer deterministic headless tests for logic. Keep real device,
codec and artifact boundaries in the integration case. Check missing
resources separately from failed assertions and enforce required-resource
settings. Never introduce empty cases or suppress failures. Preserve
contract tests during refactoring. For native interactions document manual
prerequisites, exact steps and expected observations using
[interactive validation](../interactive-validation/SKILL.md).
