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
| Agent workflow tooling | `make test-workflow-tools` and `make workflow-contract-check CONTRACT=<path>` |
| Local Rust change | A focused Cargo test with the relevant package, target, and features |
| Public entry point | Facade integration and `make check-external-consumer` |
| GPU behavior | Focused backend test, then `make test-gpu-required` when an adapter is mandatory |
| Media or visual behavior | Real fixtures, round-trip or pixel checks, `make examples-quality` and the visual oracle where applicable |
| Integrated workspace | Applicable `make ci` layers, with Cargo/GPU runs serialized |

Use `scripts/run_with_timeout.py --timeout-seconds <seconds> -- <command>`
for commands outside the bounded Make targets. Match the relevant feature
combination and check affected `cfg` branches. Inspect native logs for adapter
or codec skips. Report unavailable resources and exit 124 separately from a
pass. Use the [numerical register](../../../docs/numerical-validation.md)
for tolerances and device evidence.
