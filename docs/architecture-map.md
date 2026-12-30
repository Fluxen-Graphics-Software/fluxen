# Fluxen architecture map

The [IDEF index](../idef/index.json) connects the system hierarchy to selected workflows.
Start with the lookup entry matching the change. Read that record, the relevant steps and
the callers of any changed subprocess. The [architecture](architecture.md) describes the
broader design and the [numerical register](numerical-validation.md) records device evidence.

## Reading the map

- Systems under `idef/systems/` name a responsibility, a Rust declaration, its subsystems
  and the contracts it owns. The hierarchy describes ownership.
- Processes under `idef/processes/` list inputs, controls, outputs and ordered steps.
  A leaf points to its owning system and a declaration or contract message. A subprocess
  has its own record and evidence. Reuse it across callers.
- Internal references start at `idef/`. Source, control and check paths start at the
  repository root. Checks identify existing Rust fixtures or example verifiers to run
  for the changed boundary. A declaration anchor locates code for review.

For example, the [quick command](../idef/processes/render/quick.json) and
[panorama](../idef/processes/render/panorama.json) workflows share the
[graph runner](../idef/processes/render/graph.json). Its
[progress reporter](../idef/processes/render/progress.json) owns the terminal and JSON
reporting steps. A change to the phase labels therefore reaches both entry points.

For a single texture, follow [plan admission](../idef/processes/render/plan-budget.json)
to see which bytes count toward a limit and when the session creates a backend.
For an external provider, follow [host staging](../idef/processes/render/host-staged.json)
to trace tensor transfers and lease retirement across GPU submissions.

## Evidence and limits

Run `make architecture-check` through the [shared launcher](../.agents/coordination.md).
The [checker](../scripts/architecture_map.py) reads the complete map, rejects duplicate
fields, validates links and declaration anchors, and checks reachability and decomposition
cycles. Repeat `--changed PATH` for repository-relative paths to print impact hints.
Include both sides of a rename and deleted paths. The checker follows direct evidence,
system and contract references and transitive subprocess callers. Optional `watch`
directories include newly added and removed paths. Review the final diff
for dependencies beyond the mapped paths.

The [quick command contract](../idef/systems/cli/quick-commands.json) covers the token
guard, the parsed command variants, forwarding of the arguments to the named handlers
and the unreachable fallback. The [phase contract](../idef/systems/cli/progress-phases.json)
covers the exhaustive mapping from render phases to human labels. The checker compares
these finite surfaces in both directions against the supported Rust source shapes. A
different dispatcher shape requires updating the extraction and its regression fixtures.
Run the linked Rust tests for parsing, rendering, publication, failure handling and JSON
events. Record the actual platform, features, fixtures and resource availability.

The [visual review process](../idef/processes/quality/visual.json) includes a conservative
impact hint for shared image processing sources and examples. Determine which effects
can change, run their semantic checks and inspect representative frames using the
[visual oracle](../.agents/skills/motionforge-visual-oracle/SKILL.md). Record the artifacts
and observations for each affected effect. Honor mandatory GPU and numerical gates.

## Closeout

The coordinator compares the integrated diff with the boundary observations and handoffs.
Update the smallest affected record and evidence together. Review all callers and update
their documented behavior or references where needed. For a new durable boundary, record
the data, sequencing, ownership and failure behavior under the owning system or process.
Link it from its parent or the index. Add a specific lookup trigger for recurring tasks.
Register any new checked contract in the checker and test both incorrect records and
changes to the implementation. If the boundary is preserved, record why in the existing
verification report. Repeat affected checks when their inputs change.

## Outgoing revisions

The [pre-push helper](../scripts/architecture_pre_push.py) checks committed outgoing
snapshots independently of local edits. Use its `check` command with a full revision ID
to inspect one revision. The `install` command sets up the checkout-local hook and chains
an existing hook. A missing map, broken link or failed dispatch check rejects the push.
Changed paths provide review hints where the remote base is available.
