# Performance Research Report: <topic>

Date (UTC): <YYYY-MM-DD>
Repository revision/worktree: <revision or dirty-worktree note>
Researcher: <role/agent>

## Local target

- Exact function/pass and source references:
- Workload and fixture (dimensions, density/topology, output mode):
- Baseline command/build/GPU/backend/driver:
- End-to-end latency and phase breakdown (units, sample count, p50/p95):
- Dominant phase and Amdahl upper bound:
- If unprofiled, mark the hotspot as a hypothesis and state the diagnostic measurement needed.

## Search log

Search date/time UTC: <timestamp>
Tools/indexes used: <search and page-opening tools; identify unavailable scholarly tools>
Discovery routes used: <web search, scholarly index, venue/publisher, references/citing work>
Tool availability/failures: <catalog check, absent tools, rate limits/errors, fallback tried>
Route health and index independence: <per-route usable results, known underlying index, independence evidence or unknown>
Route-stage ledger: <one row per route and stage: capability, outcome, exact failure, fallback, unique candidate/full-text contribution>
Candidate ledger: <unique candidates after DOI/title deduplication; shortlist count; retained full texts opened>
Saturation check: <targeted follow-up rounds; whether the last two found a ranking-changing source>
Search completeness: <bounded saturation / incomplete with reason; never claim exhaustive coverage>
Query slate: <task name / mechanism synonyms / measured cost / scale and topology / counterevidence; mark covered or unavailable>
Known-item anchors: <2–5 prior primary sources; broad-query retrieval result for each; misses and vocabulary added>

| UTC timestamp | Tool/index | Exact query | Query family | Filter | Useful result and URL | Opened? | Outcome/exclusion reason |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

| Route/tool | Stage (discovery/metadata/publisher/full text/citations) | Status (available/queried/opened/failed/absent) | Exact error or result | Fallback tried | Unique candidates/texts |
|---|---|---|---|---|---|
| | | | | | |

Classify discovery routes by underlying index so two wrappers for one index are not counted as
independent. Record citation traversal separately from search-engine discovery. A known-item anchor
is a retrieval-health check, not a new discovery or proof of complete coverage.

Include at least three distinct query families: local operation, adjacent mechanism/representation,
and target scale/topology or limitation. Record negative searches and meaningful excluded results.
Run exact-title/DOI follow-ups for retained sources, then inspect references and later citing work
for promising candidates. Record a tool or access failure with the exact attempted query; never
replace it with model-recalled metadata.

For each discovery route, record whether it returned results and whether any shortlisted full text
was actually opened. If an independent route was available, do not omit it; if it was unavailable,
state that explicitly and record the fallback source search.
For each zero-yield query family, record one reformulation with new mechanism or venue vocabulary.
Do not report bounded saturation unless route health, deduplication, and available citation
traversal are recorded. An unproven route independence claim or a metadata-only shortlist makes the
search incomplete.

## Retained sources

For each source record:

- Canonical title and authors:
- Venue/year and publication status: peer-reviewed / preprint / technical report / abstract-only:
- DOI and version-of-record URL:
- Version-matched full-text URL and access date:
- Metadata cross-check (publisher/proceedings and DOI record when available):
- Full text opened? Exact version, URL, access date, and artifact/code availability:
- Cross-check disagreement, inaccessible content, or version limitation:
- Limitations, baseline quality, and costs omitted from timing:

### Claim-to-evidence map

| Paper claim | Evidence location (section/page/algorithm/figure/table) | Reported by paper or inference? | MotionForge relevance/limitation |
|---|---|---|---|
| | | | |

Never cite a search-result snippet. An abstract-only source supports only statements explicitly
present in the abstract.

## Semantic and workload fit

| Contract/workload dimension | MotionForge behavior | Paper behavior | Exact / mismatch / unknown and consequence |
|---|---|---|---|
| Connectivity and topology | | | |
| Tie-breaking and ordering | | | |
| Borders and holes | | | |
| Convergence and precision | | | |
| Error/resource bounds | | | |
| Input scale/density/component structure | | | |
| Hardware, baseline, setup/transfer costs | | | |

## Candidate cards (ranked)

### Candidate <rank>: <mechanism>

- Primary source and exact claim locations:
- Local pass/function to change:
- Expected local work/span, bytes, launches/synchronizations, scratch and peak-memory delta:
- Expected end-to-end opportunity from measured phase share (not paper speedup):
- Semantic mismatch and independent CPU/GPU oracle:
- Regression workload and fallback/reject behavior:
- Cheap counterbalanced pilot, metrics, and rejection threshold:
- Full paired release matrix and predeclared promotion threshold:
- Rank rationale: expected net gain × confidence / implementation and verification cost.

## Measurement evidence

### Pilot (rejection-only)

- Commands, build, device, fixture, warmups, paired sample count/order:
- Exact output parity and environmental skips:
- End-to-end p50/p95, transfer/resource counters, raw log path:
- Noise/limitations and decision:

### Balanced release evidence (only for pilot survivors)

- Commands and frozen conditions:
- Paired sample count/order and guardrail matrix:
- Exact output parity and environmental skips:
- End-to-end p50/p95 plus phase diagnostics and counters:
- Raw log path, noise/confidence, promote/reject decision:

## Rejected ideas and search limits

| Idea/source | Why excluded or rejected | Local falsifier/result or missing evidence |
|---|---|---|
| | | |

State explicitly whether conclusions are source-backed hypotheses or repository-evidence-only.
