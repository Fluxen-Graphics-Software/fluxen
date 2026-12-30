# First-party module scout

Read source and existing evidence only. Write the inventory, findings and candidate file per the
[handoff contract](../evidence.md). Start at the requested user operation,
trace entry points, data sizes, call frequency and transitions through local
libraries. Verify ownership from source, Cargo manifests, target
dependencies and call sites. Inspect native dependencies as well as Rust crates.
Exclude vendored code, generated files, external SDKs and system
libraries from edits. Record their cost at the closest owned caller.

For the entire application, enumerate live first-party product targets and
backends, map representative workloads (decode, graph compilation, execution,
readback, temporal reuse and export where present), and include shared
dependencies once. Use existing inventories only as hints. In MODULES.md list
each module, target, scenario, source evidence, inclusion or exclusion reason,
wave, coverage and gaps. Distinguish inspected, deferred and inaccessible paths.

Look first for redundant work in loops or callbacks, avoidable copies,
allocations, conversions, repeated lookups and unnecessary invalidation.
For each, identify why it runs, likely magnitude or unknowns, observable
invariants and a cheap falsification test. Record rejected ideas and searches
with no findings. Never infer a hot path solely from a source pattern.
