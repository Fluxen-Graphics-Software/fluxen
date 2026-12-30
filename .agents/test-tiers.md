# Test tiers and evidence

Use one [launcher](coordination.md) across checkouts. Select the smallest
check that establishes the contract at the current stage. Keep red and green
runs separate. Run the final batch on the integrated inputs. Use independent
review of the same evidence when the route permits it.

| Recipe | Scope |
| --- | --- |
| `make test-plan` | Preview Sapling changes, package impact, contracts and commands |
| `make test-affected` | Print and run the affected plan |
| `make test-fast` | Core, neutral GPU and algorithm packages plus Python tooling |
| `make test-full` | Default-feature workspace test harnesses and Python tooling |
| `make test-ci` | Existing serialized CI gates |
| `make test-inventory` | Cargo target and Python module inventory |
| `make test-budget TEST_RUNS=10 TEST_SECONDS=60` | Compare sequential prebuilt laps with a fresh native run |
| `make test-timings` | Latest measured harness durations, longest first |
| `make test-probe` | Diagnose the most recent recorded prebuilt process failures |

The fast tier is a development subset. Use actual timings before changing its
membership. Full and affected plans cover lib, bin and integration harnesses.
Examples have a separate quality gate. Check feature combinations, native
dependencies, doctests, public consumers and shared fixtures separately as
needed. Preserve mandatory GPU runs, numerical references and visual review.
The [checks skill](skills/motionforge-checks/SKILL.md) describes those gates.

## Scope and evidence

By default the plan uses `sl status` including untracked files. Set
`TEST_BASE` to the actual destination node for committed changes in the
outgoing checkout. A clean working copy alone provides no outgoing coverage.
The base selection widens code changes to the full suite. For an explicit
selection repeat `--path` with checkout-relative names, including both sides
of a rename. Use `--json` for the plan and `--run` for execution.

Cargo reverse dependencies are candidates. A changed integration test selects
its target unless other inputs widen the package. Deletions, unknown paths,
shared configuration and more than 100 inputs widen to the workspace. A
failed status or metadata lookup blocks planning. Inspect architecture
callers and contracts alongside package impact. Verify links, examples and
policy consistency separately for documentation or agent instructions.

Inspect `.cache/test-plan/` for the printed directory, plan, exact commands,
logs, timings and results. Record the base, input fingerprint, features,
platform, adapter, fixtures and coverage in the handoff. A no-test selection
provides no test evidence. Failed, timed-out, empty, skipped or incomplete
runs cannot establish passing coverage. Preserve original failures before
diagnostics. Use `scripts/test_diagnostics.py LOG --exit CODE --elapsed SECONDS`
through the bounded launcher for a summary. Supply `--previous FILE` to
compare assertion locations with an earlier summary.

Use matching launcher receipts only when the complete inputs, profile and
environment agree. The planner and budget always execute fresh tests.
Separate strict, CI, outgoing, red, green and measurement verdicts.

## Timing and probes

Budget measurement builds once and collects a native reference before timing.
Each lap launches every executable in its package directory and compares
the complete case multiset, including repeated names. Empty harnesses count
toward the inventory but cannot establish coverage by themselves. Changed
inputs, skipped cases, missing output and deadline violations stop the run.
The timer covers launch, collection and case verification. Compilation,
reference collection and the input fingerprint checks are outside the lap.
Require ten consecutive complete laps on the same host for qualification.
Record actual timings and platform details. Set the overall command timeout
to cover setup and all laps.

Inspect the printed `.cache/test-budget/` directory for `build.log`,
`native.log`, `reference.json`, per-lap logs and `results.json`, and the
completed laps in `summary.json`. Native Cargo remains authoritative for
custom runners or unsupported execution environments. Direct replay requires
a native host and available runtime libraries.

For an individual binary use the bounded launcher with
`python3 -B scripts/test_budget.py --probe PACKAGE:TARGET --backtrace`.
The probe prints the exit code, including hexadecimal form, and a short
excerpt. Retain the original assertion or crash. A passing probe cannot
replace a failed gate.

## Authoring

Identify the invariant, plausible regression and existing coverage before
adding a test. Keep fixtures deterministic, temporary directories private and
external resources isolated. Synchronize asynchronous work with observable
events and bounded waits. Release barriers and join producers on failure.
Do not hide failures with ignored cases, sleeps or unconditional skips.
Use explicit capability checks and record unsupported configurations.

For native interactions give QA the build, platform, permissions, fixtures,
initial state, reproducible steps and observable outcomes. Keep manual
evidence separate from automated tests and report pending scenarios explicitly.
