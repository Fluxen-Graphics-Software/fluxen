---
name: motionforge-checks
description: Select and run bounded MotionForge checks for Rust, Cargo features, GPU, media IO, examples, external consumers, and workflow tools.
---

# MotionForge checks

Use [Makefile](../../../Makefile) and the [project evidence rules](../../agent-workflow.md).
Record the work ID, exact command, timeout, result, elapsed time, evidence path,
and relevant Rust features, device, backend, and media prerequisites.

| Scope | Starting check |
| --- | --- |
| Agent rules or workflow docs | Review changed instructions, references, and a few risk scenarios. Run `make test-workflow-tools` only when workflow tooling or its contract changes; validate a formal contract only when one exists. |
| README or Rust docs | Check changed package contents and examples; run rustdoc only for affected crates and enabled features. Skip GPU, IO, examples and workspace tests when behavior is unchanged. |
| Local Rust change | A focused Cargo test with the relevant package, target, and features |
| Public entry point | Facade integration and `make check-external-consumer` |
| GPU behavior | Focused backend test, then `make test-gpu-required` when an adapter is mandatory |
| Media or visual behavior | Affected round-trip or pixel fixtures and semantic examples; visual oracle for changed visual effects. Use full `make examples-quality` for a release or broad changes. |
| Wide integrated change or release | Select applicable `make ci` layers once after integration, with Cargo/GPU runs serialized |

Use `scripts/run_with_timeout.py --timeout-seconds <seconds> -- <command>`
for commands outside the bounded Make targets. Match the relevant feature
combination and check affected `cfg` branches. Inspect native logs for adapter
or codec skips. Report unavailable resources and exit 124 separately from a
pass. Use the [numerical register](../../../docs/numerical-validation.md)
for tolerances and device evidence.

## Batch and reuse

For shared work use the [session launcher](../../coordination.md#launching-checks) for standard recipes
and the [explicit queue](QUEUE.md) for other bounded commands. The coordinator batches compatible checks and distributes results.

Wait until the coherent change wave is integrated, then select one minimal test batch for each
distinct risk. Do not run formatting, examples, screenshots or visual checks after each small edit.
For multiple changed effects, batch semantic verification and visually inspect each affected effect
and its required edge/temporal cases in one review session. An effect is affected when a shared
shader, backend, color conversion, IO or other dependency may change its output, even if its own
files are untouched. Preserve a batched red test before
behavior changes and cheap early falsifiers where needed.

Combine compatible Cargo packages in a
single invocation using repeated `-p` flags, or `--workspace` only when the entire workspace
is affected. For Rust documentation across many crates, prefer one `cargo doc --no-deps`
invocation with the relevant package selection and lint flags; do not launch one process per
file or crate solely for reporting. Check package contents with `cargo package --list` for the
affected package selection. `cargo package --list --workspace` combines the file lists without
package labels; use package-specific checks when attribution is required. Keep feature sets and
hardware-sensitive workloads distinct.

Accept a check already run by a delegate when its command, result, relevant inputs and
environment match the integrated tree. Rerun only after an input affecting the check changes or
a failure is corrected. Do not run a full suite just because multiple agents worked in parallel.

## Select affected checks

First reason from the actual diff and contract. Trace changed functions and callers, data and
control flow, ownership and synchronization, feature and platform branches, graph dependencies,
shared shaders, native boundaries, fixtures and observable outputs as relevant. Inspect existing
tests and examples for those paths. Identify plausible regressions and distinguish hypotheses from
facts; choose the smallest checks that can detect them, and expand when impact is uncertain.

The impact selector can supplement that analysis with direct Cargo packages and potential reverse
dependencies. It cannot infer semantic impact. It may miss affected tests and overestimate package impact.
Treat the output as a starting point. Add tests based on code reasoning even if omitted, and omit returned candidates only
when their behavior is demonstrably unaffected. If the selector is unavailable, use repository
search and Cargo metadata; do not block or assume no impact. Record a concise reason for the selected
checks and material exclusions, not a report for every unaffected file.

Pass only this task's workspace-relative or absolute paths (repeat `--path`):

```sh
python3 scripts/run_with_timeout.py --timeout-seconds 120 -- python3 scripts/select_affected_checks.py \
    --path crates/core/lib.rs --path crates/gpu/lib.rs
```

`--working-copy` instead reads `sl status` and includes all uncommitted and untracked files,
including other work; inspect the selection before acting. `--json` returns structured output.
Use `scripts/run_with_timeout.py` when invoking the selector as a bounded verifier. It does not
run tests. A matching `test_targets` entry is a candidate, not proof that other tests are
unaffected: shared test helpers, fixtures and `include!` paths can extend the impact.

The package graph conservatively includes optional, platform and dev dependencies, so its
reverse dependency list can overestimate impact. Select the smallest tests that exercise the
changed behavior and relevant consumers; do not automatically run every test in every returned
package. Inspect the diff: changes confined to Rust doc comments require documentation checks,
not runtime tests. For Cargo manifests, workspace configuration, build scripts, unknown paths,
shared shaders or native code, inspect feature/target boundaries and expand coverage as needed.
The selector cannot discover all dynamic, generated, fixture or GPU/IO/visual dependencies and
never replaces independent oracles, required-resource checks, or explicit release gates.

## Selecting integrated gates

Preview [affected tests and timing tiers](../../test-tiers.md) with
`make test-plan`. Supply the actual `TEST_BASE` for outgoing revisions.
Inspect commands, changed paths and [IDEF callers](../../../docs/architecture-map.md)
before execution. Use [test recovery](../../test-revival.md) for missing suites.
Run `make ci-wiring` for recipe or role changes and `make architecture-check`
for map changes. Use the [boundary audit](../../boundary-audit.md) for package
and identity checks. Run `make review-lint` before independent source review.
For paired scientific measurements use [artifact replay](../../pipelines/optimization/replay.md).
Keep all applicable visual and numerical gates in the plan even when a package
selector misses their inputs.
