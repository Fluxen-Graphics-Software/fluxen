# Restoring a test suite

Use this procedure within the selected [pipeline](pipelines/README.md) for
multi-module recovery. Copy the [registry template](test-registry.template.tsv)
into the task audit. Keep the six tab-separated fields and one stable row per
module or independently owned fixture. Replace the example row with the actual
inventory. Keep the suite row separate. Use the module field as the work ID
across retries, commands, reports and [handoffs](skills/agent-handoffs/SKILL.md).

1. Compare [test inventory](test-tiers.md), test sources and actual discovery.
   Record disabled or missing cases and classify fixture dependencies. The root
   owns the registry, shared build rules, CI and integration.
2. Assign disjoint files to the route's test implementer or implementer.
   Move pending rows to active with a named owner. Dispatch the next ready
   module when a worker finishes or reports a blocker. Preserve each attempt.
3. Require a discoverable target, isolated deterministic fixtures, assertions
   on observable outputs or errors and a bounded run on the supported host.
   Capture the exact command, feature set, selected cases, outcome and log.
   Correct production behavior only against a demonstrated contract. Document
   obsolete requirements and keep equivalent or stronger coverage.
4. An independent reviewer checks assertions and fixture realism. Reject
   hidden skips, quarantines, removed assertions and weakened tolerances.
   Mark the row verified only after execution and review. For a blocked row
   retain the target, original failure, cause, attempted fix and smallest
   next command. Resolve or reassign it while continuing independent work.
5. Reconcile all rows with discovery. Run the integrated suite through
   `make test-full` and add required feature, resource and platform gates.
   Record the suite row separately. Close only after independent review of
   the complete registry and passing evidence. Report remaining external
   blockers and untested configurations explicitly.
