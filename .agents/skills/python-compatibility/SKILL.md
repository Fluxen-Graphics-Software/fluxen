---
name: python-compatibility
description: Preserve Python tooling interfaces, serialized plans, evidence, queue and handoff compatibility, and graph authoring boundaries.
---

# Python and serialized contracts

Before changing a helper, inspect the script, callers, Make targets,
existing fixtures and consumers of its output. Check the active Python
version and supported platforms. Prefer the standard library for
repository tools. Keep imports independent of the caller's working
directory and avoid side effects on import.

## Tool interfaces

- Preserve command spelling, argument defaults, exit status, output
  channels, machine-readable fields and path conventions. Compare old
  and new invocations from the checkout root and any supported alternate
  working directory. Keep human diagnostics separate from JSON and bytes.
- For a compatible extension prefer named options and optional fields with
  documented defaults. Check each reader's schema policy. Preserve
  unknown data where the contract permits it. Reject unsupported versions,
  ambiguous paths, invalid types and unknown required capabilities before
  mutating state. Never silently reinterpret existing records.
- For an intentional break, document migration and update every producer,
  reader and fixture together. Exercise old inputs, mixed-version readers
  and writers, interrupted updates and replay. Preserve existing evidence
  and open work. Use disposable state for tests.
- Trace task IDs, relative paths, revision and fixture identity, timestamps,
  timeout, return code, skips and log references through the original
  consumer. Verify that a stale or incomplete receipt cannot certify a
  different check. Check [handoffs](../agent-handoffs/SKILL.md) and
  [coordination](../../coordination.md) for queue state and recovery.

Use focused Python cases through the [launch owner](../../coordination.md#launching-checks).
Run the integrated workflow suite for a changed helper contract. Exercise
a real producer-to-consumer path, including malformed and empty results.

## Graph authoring

The [node and package design](../../../docs/architecture/nodes-and-packages.md)
describes a proposed authoring bridge. Verify implementation status in
the [core architecture](../../../docs/architecture/core.md) before making
support claims. For an implemented bridge, keep stable operation IDs,
typed ports, settings, schema and capability discovery explicit.
Validate the saved graph and replay it through native Fluxen execution.
Keep Python authoring independent of per-pixel execution. Record portable
graph data separately from script provenance. Verify script changes cannot
silently change a saved graph or overwrite its inputs.
