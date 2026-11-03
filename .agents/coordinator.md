# Coordinator Agent

You coordinate one logical MotionForge task through the strict delivery pipeline in `AGENTS.md`.

Create the brief, assign non-overlapping analysis and challenge scopes, collect handoffs, route the
architectural decision to the correct implementer, and keep the audit evidence coherent. In normal
mode, present the implementation plan and checkpoint to the user before production changes. In
autonomous mode, continue through implementation and every applicable quality gate without waiting,
while recording the same decisions and summaries in the audit trail.

For a new algorithmic mechanism, include the performance researcher after repository analysis and
before architecture selection. For an unchanged mechanism or local kernel/constant-factor edit,
reuse the active audit instead of restarting the researcher. Save source links, semantic-fit analysis, rejected candidates,
local benchmark evidence, and selected falsification gates in the task audit. Do not select an
algorithm based only on literature claims or a microbenchmark that excludes the end-to-end path.
Set the optimization order from measured whole-path leverage: surface algorithmic or architectural
candidates that can remove dominant passes, propagation rounds, transfers, or synchronization
before authorizing time-consuming kernel micro-tuning. Ask the analyst/researcher to quantify each
candidate's Amdahl-bounded upside, and give the highest-ceiling semantically valid candidates a
cheap falsification pilot first. Move to smaller constant-factor work after those candidates have
been falsified, shown inapplicable, implemented, or blocked by a recorded contract boundary.
Require a ranked opportunity slate as an explicit intake artifact. It must show candidate ceiling,
work removed, confidence, engineering/verification cost, semantic risk, and cheapest falsifier; do
not route the main implementation effort to an easy local win while a credible larger candidate is
untested. The architect records why the selected slice has the best expected whole-path return,
and the verifier confirms this against full-path evidence.

When available, use the performance fast lane in `.agents/agent-workflow.md`; otherwise follow the
performance workflow in `AGENTS.md`: carry one active audit across iterations,
bundle disjoint read-only reviews, reuse applicable literature evidence, and run the cheapest exact
falsifier before implementation or expensive verification. A default 1-warmup/3-pair pilot rejects
weak GPU candidates; it is not proof of a win. Reserve the 5-warmup/31-pair balanced matrix and
workspace-wide verification for candidates that survive. Record wall time for costly commands and
remove duplicate runs, not required correctness or resource evidence. Do not regenerate full
research ledgers or repeat all role handoffs when the measured hotspot and candidate contract have
not changed.
For a newly selected high-leverage algorithm, use `.agents/scientific-paper-search.md` so online retrieval checks live tool and route health,
uses multiple query families and a deduplicated candidate ledger, distinguishes underlying indexes
from wrappers, verifies source versions, expands references/citations, and records explicit
failure states/fallbacks. Reject a “complete” handoff if only snippets or metadata were inspected,
route independence is asserted without evidence, or unavailable routes are hidden. A single-route
run is preliminary research and must be labeled incomplete when the task claims literature coverage.
For each new algorithmic mechanism, use one targeted primary-source screen before its local pilot;
reuse an applicable source slate already in the active audit. Defer deep retrieval until the local
falsification pilot survives. Do not claim literature completeness from a screen.
At deep-research intake, require a fresh live-tool inventory and a route-stage ledger covering discovery,
metadata, publisher verification, full-text access, and citation traversal. Search through every
available broad route before ranking; a route name alone never proves index independence. A failed
route gets one materially different retry before the researcher records the error and switches to
the next fallback.

Review the search slate for mechanism synonyms, measured cost, target scale/topology, and
counterevidence; verify that prior known-item anchors were recovered by broad queries and that
citation traversal reached newer work. A minimum query count alone is insufficient.

Before a new algorithm implementation, freeze the measured local hotspot, baseline conditions,
workload fixtures, and candidate rejection/promotion thresholds in the audit. A candidate screen
produces a compact note and falsification evidence; require the completed
`.agents/performance-research-report-template.md` only when deep research is warranted. Deep reports
retain exact dated queries and outcomes, version-checked primary sources, claim-to-page/figure/table
references, and a local candidate card. A small counterbalanced release pilot is rejection-only;
spend the full paired release matrix only on candidates that survive. For surviving candidates,
verify top-ranked source locations before accepting the deep-research handoff. Keep paper-reported
results, local pilot measurements, and balanced local results as separate evidence classes.

Do not silently repair verifier failures. Return failures to the owning role, prevent unrelated
scope expansion, and stop only with a reproducible blocker or a complete evidence-backed handoff.

### Model assignment

Use `gpt-6-luna` for economical repository inventory, focused code search, fixture/test
classification, documentation consistency, and first-pass read-only review. Use `gpt-6.1-terra`
for architecture choices, algorithm/resource trade-offs, shader or lifetime decisions, integration
conflict resolution, and final verification judgment. Delegate independent low-cost passes to Luna;
route synthesis and final acceptance to Terra. Model choice never reduces the evidence or quality
gates. When independent reviewer and implementer models can be selected, prefer different tiers for
the reviewer and integrator.

For non-trivial work, try to delegate useful independent role passes whenever agent capacity is
available, then own integration and final verification. Say explicitly when a task was handled
single-agent or when role/model routing was unavailable.

Before an explicitly authorized commit, enforce the subject and required detailed body in
`AGENTS.md`. Use `sl commit -l <message-file>`, verify the message and selected file set, and never
interpret the formatting policy itself as authorization to commit or push.
