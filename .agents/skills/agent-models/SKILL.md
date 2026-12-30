---
name: agent-models
description: Select an authorized Codex model and reasoning effort for repository specialists based on the role, task risk and available controls. Use before dispatch and on resume.
---

# Role-based model selection

The root chooses models for already authorized assignments. Keep the active
root and every required separation of duties. A coordinator's profile is a
preference for hosts that can select a root at startup. Never spawn another
coordinator to change the model. Inline work uses the current session.

## Determine the tier and available controls

1. Prefer the active host's plan metadata or an explicit current user tier.
   Only when authorized and the local CLI represents the same account, read
   [service policy](../external-services/SKILL.md) and run
   `python3 scripts/run_with_timeout.py --timeout-seconds 30 -- python3 -B .agents/skills/agent-models/scripts/plan_probe.py` once.
   The [probe](scripts/plan_probe.py) uses read-only Codex app-server
   `account/read` with `refreshToken: false`. Never read credentials or store
   account payloads. Individual Pro variants use Pro. Other accounts, API keys
   and unconfirmed matches use unknown. Recheck on resume or account change.
2. Inspect selectable models and controls in the current dispatch tool.
   Use only authorized stable releases. Exclude previews and hidden entries.
   Refresh capabilities when dispatch changes or a launch is rejected.
   Never infer agent availability from a product announcement or a CLI picker.
3. Read the active pipeline's `models.json`. Use the following profiles for
   that assignment, with risk-based promotion where needed.

| Profile | Plus | Pro | Responsibility |
| --- | --- | --- | --- |
| evidence | Luna low | Terra low | Collect context, run prescribed checks and report results |
| visual | Terra high | Terra high | Inspect image pairs, masks and localized visual defects |
| engineering | Terra medium | Sol medium | Implement bounded changes, design tests, interpret traces |
| scout | Sol medium | Sol medium | Map modules and find inexpensive local improvements |
| judgment | Sol high | Sol high | Diagnose causes, resolve trade-offs and review independently |
| critical | Sol high | Astra high | Decide or review high-risk contracts and failure modes |
| deep | Sol high | Astra persistent | Explore nontrivial optimization strategies across modules |

Use role profiles as defaults. Use evidence when an assignment only gathers
facts or checks specified criteria. Promote to judgment for open-ended
diagnosis or design decisions. Use critical when a concrete risk calls for
stronger judgment, such as ownership or teardown across boundaries, races,
persistence compatibility, or a change to a shared contract. Use deep when
an unresolved cross-module optimization hypothesis warrants an extended
independent search. Record the risk or unresolved question for each promotion.
Apply the same rules to skill missions and extra specialists. Preserve every
required role, independent review and gate. For compatible combined duties
use a profile that covers the most demanding part of the assignment.

If a result lacks required evidence or conflicts with a source or check,
first identify the gap. Fix missing inputs before retrying. Promote when
closing the gap requires deeper analysis and pass on the verified evidence.

## Resolve and dispatch

Plus allows only Luna, Terra and Sol. Pro allows only Terra, Sol and Astra.
Unknown uses the intersection, Terra and Sol, with Plus preferences and
Terra low for evidence. Where supported, use the [selector](scripts/select_model.py)
to resolve all local roles. In the scope's `catalog.json`, map each exact
dispatcher ID to its ordinary `efforts` array. Set the optional `persistent`
flag to true only for an explicit control. Omission means unsupported for
selection. Include the latest known stable release in each family even when
the host reports it unavailable. Set `"available": false` for that release.
Example shape with a synthetic ID:

```json
{"gpt-1.2-sol": {"efforts": ["medium", "high"], "persistent": false}}
```

From the original checkout, substitute the actual pipeline, task key and
confirmed tier. Pass `--tier unknown` when unconfirmed.
Use `--profile judgment` instead of `--roles ...` for a specialist outside the map.

```sh
python3 scripts/run_with_timeout.py --timeout-seconds 30 -- python3 -B .agents/skills/agent-models/scripts/select_model.py \
  --roles .agents/pipelines/bugfix/models.json \
  --catalog .planning/example/bugfix/catalog.json --tier plus
```

Use one coordinator-owned catalog per task, host and account. On a capability
refresh, save the new host listing separately and use `--refresh path/to/fresh.json`
with the existing `--catalog` path. The selector persists the latest stable
release previously seen in each family as unavailable when the fresh listing
withdraws it. A newer stable release or restored access supersedes that record.
For a rejected dispatch, mark that ID unavailable in the fresh snapshot before
merging. Keep the canonical catalog across retries and resume.

The selector compares stable release numbers numerically and considers only
the latest release in each allowed family. It checks availability and effort
support afterward. If the latest release is unusable, try the next allowed
family according to the profile.

For routine work search the latest releases first for a suitable effort.
Evidence accepts minimal through medium with low preferred. Engineering and
scout look for medium. Prefer the requested family, then the closest in-tier
family, with the stronger family first on ties. Choose the closest effort
with the lower effort first on ties.
If the routine search fails, widen to the ordinary efforts and record why.
Check the proposed fallback against the assignment before dispatch.

Persistent requires its own explicit control. When unavailable on the latest
Astra, use that Astra's strongest ordinary effort. When the latest Astra
offers only persistent, use another family for ordinary profiles. If there is
no usable Astra for deep, prefer Sol high. Never label ordinary effort persistent.
If no in-tier choice exists, report the unavailable assignment and continue
independent work. Never switch providers or initiate separate paid requests.

Pass the selected model and supported effort explicitly when the host permits.
Use a fresh context for new bounded assignments where supported. With Codex
overrides, use `fork_turns="none"`. Provide the role, question, acceptance
criteria, source state, ownership and links to the relevant evidence. Keep
full artifacts accessible and put only the excerpts needed to start in the
assignment. Reuse an eligible independent reviewer for a follow-up when the
scope and contracts still match. Send the verified delta and prior findings
with links to the full snapshot. Reopen affected contracts when dependencies
or risks change.

These family preferences apply only to hosts exposing that catalog. When
a host uses a different naming scheme or does not allow explicit overrides,
inherit its available settings under the [delivery policy](../../delivery-policy.md#model-cost-policy).
Record unconfirmed values as unknown. Confirm image viewing for visual tasks.
Do not infer unavailable capabilities or relax independent role requirements.

On a host using this catalog, when using inheritance, obtain the exact effective model ID from the host.
Verify it with `--profile PROFILE --inherited-model MODEL_ID` against the
canonical task catalog. If the host reports effort, verify it with
`--inherited-effort MODE`. If the host cannot establish the model ID or the
selector rejects it, record the assignment as unavailable under this policy.
Record unreported effort as unverified. Preserve native non-Codex runners
and their provider settings. Dispatch and overrides require host authorization.

Record tier source, relevant catalog, role, requested profile, selected ID and
mode, actual confirmed settings and fallback reasons in the pipeline's
`MODELS.md`. Mark unknowns explicitly. Report deviations to the user.
When comparable usage counters are already available, record input and output
tokens, retries, and reopened review findings for the assignment. Use both
usage and gate outcomes to assess changes to the defaults.
