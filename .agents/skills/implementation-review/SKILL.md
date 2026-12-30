---
name: implementation-review
description: Independently review, audit or sanity-check Fluxen code, a change or a proposed commit with deterministic lint and six risk-based missions.
argument-hint: "[framework]"
---

# Implementation review

Review the checked plan, exact source state, resulting diff, and native
checks. Keep this review independent of implementation and read-only.
Use the [mission checklists](references/checklist.md) for all reviews.

## Scope and mode

For a diff, outstanding changes or pre-commit review use scoped `sl status`
and `sl diff`. For a revision use `sl show NODE` and inspect the corresponding
snapshot. Read changed lines with roughly 50 lines of context on each side.
Trace callers as needed. Report issues introduced or exposed by the change at
affected lines. For a file, directory or project audit use `fd` to enumerate
the requested sources and review all matched files. Record deletions and
renames. Keep unrelated work outside the review.

Enable framework mode on explicit `framework` requests. If at least two
signals appear in the first few files, suggest that mode and wait for
confirmation before adding its extra checks. Signals include facade re-exports,
public trait definitions, feature-gated exports, native ABI declarations and
published package metadata. In framework mode pass `--framework` to lint and
include the [framework checklist](references/framework.md) for every mission.
Apply mandatory repository public and safety contracts in either mode.

## 1. Deterministic lint

Give the coordinator the exact reviewed Rust, WGSL and Metal paths. Use the
[bounded launcher](../motionforge-checks/SKILL.md) with the review recipe.
For a single file the bounded command is

```sh
python3 scripts/run_with_timeout.py --timeout-seconds 60 -- python3 -B scripts/review_lint.py crates/fluxen/lib.rs
```

Pass explicit paths or `--files-from=-` with one path per line on stdin.
`make review-lint` defaults to present changed sources from Sapling, including
untracked files. Use explicit selection for narrower or historical reviews.
Collect all `FILE:LINE RULE MESSAGE` records before analysis. Exit 0 means no
hints, 1 means hints and 2 means invalid input or read failure. Record empty
coverage, missing Python, command failures and unsupported file types. Continue
manual review and disclose the gap. A timeout is a failed gate.

The scanner masks comments and literals and checks line patterns, local
context, crate boundaries and shader bindings. It cannot resolve types, macro
expansion, multiline declarations or control flow. A hit identifies a site
for verification. Inspect [sensitive patterns](references/patterns.md) and
record dispositions, including justified exceptions. Apply the changed-line
scope to full-file lint output.

## 2. Independent analysis

Record depth, risk, source snapshot and evidence. The coordinator assigns
stable IDs using [agent models](../agent-models/SKILL.md) and
[handoffs](../agent-handoffs/SKILL.md). Give each reviewer the scope,
read access, lint results, applicable checklists, contracts and native logs.
Reviewers trace symbols with `rg`, return Markdown and a JSON manifest,
and record empty missions as `no-findings`. The coordinator saves and
indexes the reports before consolidation.

- **Focused** uses one eligible independent reviewer for a bounded change
  with clear contracts and focused regression evidence. Screen all six
  missions and explain each exclusion.
- **Full** covers every affected mission for uncertain scope, shared state,
  concurrency, timers, ownership, teardown, resource limits, persistence,
  ABI, graph behavior, permissions, recovery or shared test infrastructure.
  Group related missions only if expertise and independence allow separate
  conclusions. Expand focused review on new evidence.
- **Follow-up** sends the delta, adjacent context, new lint output and prior
  findings to eligible original reviewers. Reuse complete evidence only
  for matching inputs. Reopen affected contracts after dependency changes.

Use judgment for graph contracts, ownership, threading and performance
(missions 1, 2, 3 and 6). Use engineering for scoped API and error review
(4 and 5). Promote concrete risks including races, cross-boundary teardown
and compatibility to critical. Record the reason when combining missions
or promoting a profile. Preserve required specialist and pipeline reviews.

## 3. Consolidation

Merge by file, line and issue. Keep one entry per issue and attach additional
evidence to it. Verify the same behavior against the documented graph, facade,
numerical and media contracts. Check before-and-after evidence for fixes and
independence of fixtures and oracles. Check bounded command inputs, skips and
resources. Route corrections to the owner and review material revisions.

| Confidence | Evidence | Disposition |
| --- | --- | --- |
| 90–100 | Direct violation with complete trace | Finding |
| 80–89 | Confirmed violation with a possible edge case | Finding |
| 60–79 | Likely issue with a missing fact | Investigation target |
| Below 60 | Suspicion only | Suppress |

Use at most ten investigation targets across all missions in descending
confidence. Keep the report in this order.

1. **Fluxen code review** with scope, snapshot, depth and reason, files reviewed,
   mission coverage, omissions, and counts by origin.
2. **Lint findings** with an L-NNN ID, title, severity, file and line, rule,
   confidence, concrete impact, smallest mitigation and reproducing test.
3. **Deep analysis findings** with a D-NNN ID and the same fields plus mission,
   symbols followed and the confirming trace.
4. **Investigation targets** with an I-NNN ID, title, file and line, mission,
   confidence, suspected impact, missing fact and specific falsifying check.
5. **Summary** with lint, deep and investigation counts per mission and totals.
   Distinguish confirmed defects from open questions and state review limitations.

Present mitigations in prose. Keep mandatory evidence gaps and gate failures
visible even when no code defect reaches the reporting threshold.
