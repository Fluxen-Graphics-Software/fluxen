# Scientific Paper Search Playbook

Use this playbook for algorithm, GPU, systems, and performance research. It makes online paper
discovery repeatable while keeping source quality and local relevance separate. Follow
`.agents/performance-researcher.md` for the full local-analysis and candidate-evaluation workflow.

## Search as a retrieval funnel

The goal is high recall for relevant primary work at bounded search cost, not a large list of
loosely related papers. Search discovery is an input to source verification; provider rank and
snippet quality never determine technical relevance.

### Research depth gate

Choose the smallest research depth that can change the implementation decision:

- **No fresh search:** local instruction, allocation, or layout tuning that does not introduce an
  algorithmic mechanism. Reuse the active audit's sources and local measurements.
- **Candidate screen:** before a cheap falsification pilot for a new mechanism, run one batched,
  targeted search over the measured operation and its strongest mechanism synonym. Open a plausible
  primary source and check a counterexample or limitation. Label this a screen, not literature
  coverage; defer citation saturation for a candidate that has not survived its local falsifier.
- **Deep research:** after the candidate survives locally, or when the task explicitly asks for a
  literature review, run the full multi-route, version-resolution, claim-location, and bounded
  citation-saturation protocol below.

Reuse prior source work when its mechanism, claim, and publication version still apply. Refresh only
stale or decision-relevant facts. A fast screen must never be reported as a complete literature
search, and the full protocol remains mandatory before making a literature-backed production claim.

### Stable execution protocol

Run this protocol on every deep research task; do not assume tools or credentials persist between
sessions. Inspect the live tool catalog and retain only tool names and relevant capabilities in the
research log. Never dump the complete tool catalog into the report. Search, metadata resolution,
publisher verification, and full-text reading are separate stages and must each have their own
outcome.

When both are available, use the general web search route and the specialized web-search route in
the same discovery pass. In this environment these may appear as `web__run` and
`mcp__tavily__tavily_search`; tool names are examples, not a guarantee of availability. Send the
same conceptual slate with different wording to each, batch independent queries, and record exact
query strings, returned candidate count, errors, and opened URLs. Treat these routes as
*independence unknown* unless their underlying indexes are documented; two tools returning
overlapping results do not establish independent coverage. A synthesis/research endpoint may
generate leads, but does not count as an independent search route or as source evidence.

For each shortlisted DOI, resolve identity and publication metadata through at least one direct
scholarly/publisher route. If no scholarly connector exists, use the DOI landing page and/or a
public metadata endpoint such as Crossref, then the venue's own page. Metadata lookup is a fallback
for identity only; it cannot verify algorithm details. Open full text from the publisher or a
legitimate institutional/author repository. Try the publisher HTML/PDF, then search the exact title
plus `accepted manuscript`, `repository`, or the authors' institution. Do not use access-control
bypasses, and do not silently substitute a different preprint version.

Use bounded retries: retry a failing route once with a materially different query or direct URL;
after a second failure, mark it failed for this task and continue down the fallback ladder. If a
source cannot be opened, retain it only as an abstract-only/unverified lead. A run is incomplete
when no primary full text was opened, only one discovery route was usable despite another being
available, or source identity/version could not be checked. Continue useful research, but state the
precise missing evidence instead of claiming stable or complete retrieval.

### Retrieval reliability contract

Treat web research as a fault-tolerant retrieval pipeline, not as a single search call. At the
start of each task, build a compact capability table from the live tool catalog:

| Capability | Route(s) available in this run | Health |
|---|---|---|
| Broad web discovery | Named providers | queried / failed / absent |
| Scholarly metadata and citation graph | Structured indexes or APIs | queried / failed / absent |
| Publisher and proceedings verification | Venue, publisher, DOI record | opened / failed / absent |
| Full-text retrieval | Publisher PDF, repository copy, HTML | opened / abstract-only / failed |

Do not infer capability from a skill description, previous session, or search result. If a tool
fails, record its exact error and continue down the fallback ladder. Retrieval is healthy only when
at least one broad discovery route and one distinct verification route return usable results, and
at least one shortlisted primary text is opened. If available tools cannot meet that bar, mark the
research incomplete and identify the missing capability; do not lower the evidence standard.

Use this fallback ladder:

1. Inspect live search, scholarly metadata/citation, page-open, and PDF capabilities.
2. Query two broad-search providers with different underlying indexes when available. Batch the
   same query slate independently and log per-query yields, errors, and duplicates.
3. Query structured scholarly routes when available: Crossref for DOI/work metadata; OpenAlex or
   Semantic Scholar for discovery and citation edges; arXiv for preprints. Use current official
   API documentation. These indexes support discovery and metadata only, never technical claims.
4. Search the venue/publisher/proceedings and resolve DOI records directly. If full text is
   inaccessible, look for a legitimate version-matched institutional or author manuscript.
5. Expand references from opened primary texts and inspect later citing work through an independent
   citation source when available.

Classify routes by underlying index, not tool label. A wrapper over the same index is not an
independent route. If independence is unknown, record it as unknown and do not count it as proven.
When only one route exists, direct venue/repository retrieval is still useful, but coverage remains
incomplete unless independent discovery is demonstrated. Never bypass access controls.

### 0. Discover the tools available in this run

Do not assume that a particular search provider or scholarly connector is installed. Inspect the
current tool catalog for web search, scholarly metadata/search, and page/PDF opening capabilities;
record the tool names actually used. Treat search and source-reading as separate capabilities: a
search result is not evidence that its paper can be opened.

When two independent discovery routes are available, use both before ranking candidates. A route
means a distinct provider/index or a direct scholarly venue/repository search, not a second query
to the same index. A practical sequence is:

1. Batch at least three distinct query families through the general web-search route.
2. Repeat the highest-value concepts through an independent scholarly or web-search route, using
   alternate method names and the target venue/repository where possible.
3. Resolve retained titles directly at the publisher/proceedings and DOI landing/metadata record;
   then retrieve the best legally available full text from the publisher, author, or institutional
   repository.
4. Follow references and citing records from the retained primary sources for the bounded
   saturation check.

Classify routes by their underlying index, not by tool name. Two wrappers over the same search
index are one route. Prefer one broad web index plus one genuinely independent scholarly index or
venue/repository route. When available, use structured scholarly records (for example OpenAlex,
Crossref, Semantic Scholar, arXiv, DBLP, or publisher/proceedings search) to discover identifiers,
references, and citing works. These records are discovery and metadata evidence only. A general
web research/synthesis tool may widen vocabulary, but its generated summary is never primary-source
evidence. Record unavailable sources instead of implying they were queried.

If a route is absent, rate-limited, or errors, record the exact tool and failure, then continue with
the other route and direct source/repository searches. Do not label the search multi-route when it
used only one provider. Do not bypass paywalls or access controls. If the publisher page or PDF
cannot be parsed, try a version-matched accepted manuscript from a legitimate repository; if no
full text can be read, mark the item unverified/abstract-only and exclude detailed claims. Never
silently substitute a preprint for the version of record.

### 1. Turn the measured hotspot into query concepts

Write down the operation, current mechanism, known bottleneck, output contract, target scale, and
workload topology before searching. Generate query terms from at least four dimensions:

- operation and algorithm family;
- alternative mechanism or representation (for example frontier, block, scan, bitset, union-find,
  compression, or asynchronous iteration);
- target scale and workload structure (large images, sparse/dense, fragmented, high component count);
- cost or limitation (memory traffic, synchronization, launch overhead, scratch, convergence, or
  out-of-core behavior).

For non-trivial work, issue at least three distinct query families, not merely word-order variants.
Batch independent searches when the search tool supports it. Keep exact query strings, UTC time,
tool/index, filters, and opened result URLs in the report. Search snippets are discovery hints only.

Build a compact query slate before searching. It must cover these separate angles (combine them
into four to six batched queries where useful):

1. **Named task:** the local operation and known algorithm names.
2. **Mechanism synonyms:** the computational primitive independent of the application label (for
   example label propagation, graph traversal, relaxation, pointer jumping, path compression,
   connected components, stencil iteration, frontier processing, scan/compaction).
3. **Cost model:** the measured limiter, such as bytes moved, synchronization, launch count,
   convergence rounds, scratch capacity, or host/device transfer.
4. **Scale and topology:** large images and the local sparse, dense, long-path, or fragmented
   workload; include the target GPU/API family when relevant.
5. **Alternative and counterevidence:** competing algorithms, lower bounds, negative results,
   failure regimes, or papers reporting when a proposed method loses.

Derive synonyms from the implementation, papers already cited by the code/audits, and standard
terms in adjacent fields. Do not search only the name currently used by MotionForge. Keep the slate
and mark each angle covered, combined, or unavailable. The minimum number of query families is not
a substitute for coverage of these angles.

Before the broad search, assemble two to five **known-item anchors** from prior audits, code
citations, or domain-standard primary papers. Resolve each by exact title/DOI on one route, then
check whether the discovery routes can retrieve it by a mechanism query. This is a retrieval-health
check, not a discovery win and not evidence of completeness. If an anchor is missed, add its
terminology to the slate and record the miss; never silently count title lookup as broad-search
coverage.

### 2. Discover from more than one route

Use the available web search tool for batched keyword queries. If specialized scholarly search is
available in the session, use it as an additional discovery route, not as a substitute for opening
the source. Search exact titles, DOI strings, and distinctive method names after initial discovery.
Search the official venue or publisher, DOI landing page, and author or institutional repositories.

For promising papers, expand one hop through their references and later citing work. Use surveys to
find terminology and primary papers, not as sole support for algorithmic claims. Search for
corrections, retractions, errata, later versions, and artifact repositories where relevant.

Maintain a deduplicated candidate ledger before deep reading. Use DOI as the primary key, then
normalized title + first author + year when DOI is absent. Store all routes and aliases on the same
record so rediscovery does not inflate the count of unique papers. For each query family, record
result yield, unique candidates, candidate full texts opened, and retrieval failures. If a family
has no relevant result, reformulate it once with (a) terminology taken from a known primary paper
and (b) venue or repository terms. Do not spend retries on word-order variants.

Use staged retrieval to focus effort: broad recall, metadata/abstract triage, full text for the
strongest semantically plausible candidates, then citation expansion from those candidates. Rank
by contract fit, target scale/topology, measured cost, source quality, and ability to address the
measured local bottleneck; citation count and recency are supporting signals only.

Treat forward/backward citation traversal as a separate discovery route. For each top-ranked
primary paper, inspect its reference list and at least one later citing-work source when available.
Extract candidate titles/DOIs from the paper or scholarly metadata, then resolve them against the
publisher, proceedings, DOI record, or a legitimate manuscript repository. This step is especially
important when a method's name differs from current terminology.

Stop only after the query families and source checks above are complete and two consecutive
targeted search/forward-citation rounds produce no new primary source that changes the candidate
ranking. This is a bounded saturation check, not a claim that the literature is exhaustive.
Record each round separately, including the source titles added and whether they changed candidate
rank. Finding no new results in one route is not a saturation result if the independent route or
forward-citation step remains unsearched.

### 3. Resolve identity and version

For every retained work, resolve the canonical title/authors and DOI when available. Cross-check
publication metadata against the DOI record and the venue/publisher record; Crossref, OpenAlex, or
another scholarly index may help discover or cross-check metadata, but metadata indexes do not
prove the paper's technical claims. Record any disagreement and identify which document is the
version of record.

Prefer, in order: version-of-record full text; publisher-hosted accepted manuscript; institutional
repository or author-hosted manuscript whose version is matched to the published record; preprint
when no published version exists. Record the exact version and URL opened. Do not bypass access
controls. If only the abstract is accessible, label the work abstract-only and use it only for
claims stated explicitly in the abstract.

### 4. Read evidence, not just metadata

Open each retained primary source and record exact section, page, algorithm, equation, figure, or
table locations for each claim. Verify the location actually supports the wording. Separate:

- **Reported by the paper:** explicit result, bound, setup, or limitation in the source.
- **MotionForge inference:** a reasoned local hypothesis that still requires an executable test.

Capture hardware, workload dimensions/topology, baseline, timing boundary, setup and transfer
costs, memory use, artifact/code availability, and stated limitations. Never transfer a paper's
speedup to MotionForge or compare speedups across unrelated systems as if they share a baseline.

### 5. Fail closed when evidence is weak

If search is unavailable, record the exact attempted queries and tool failure; do not call the
search current or complete. If a primary source cannot be opened, keep it as an unverified lead and
do not use detailed claims from it. If searches produce no applicable primary work, report the
negative search and mark the result repository-evidence-only. Missing evidence is not evidence of
novelty or of a theoretical limit.

No paper proceeds to implementation without a local candidate card: exact hotspot, expected work
and byte changes, semantic mismatch, independent oracle, regression workload, cheap rejection
pilot, and predeclared promotion threshold. Literature ranks hypotheses; balanced end-to-end local
measurements select production changes.

## Retrieval quality and handoff gate

Before marking a search pass complete, report route capability/health and exact failures, index
independence, query-family coverage, anchor recovery, candidate counts after deduplication, retained
primary texts opened, version/full-text status, citation-expansion rounds, and why the bounded
search stopped. Increase depth when a high-impact candidate appears on one route only, an anchor is
missed, a retained source lacks full text, or a follow-up reveals a ranking-changing primary paper.
If the same route fails twice, stop retrying it in that task, preserve both failures, and use the
next fallback. Two empty rounds count as saturation only when they use distinct terminology and
include available forward/backward citation routes.

The report must include one row per route and stage (discovery, metadata, publisher, full text,
citations), including `available / queried / opened / failed / absent`, exact failure text where
applicable, the fallback attempted, and whether the route contributed a unique candidate or opened
text. Do not collapse a successful search result into a claim that the paper itself was accessible.

## Researcher self-check before handoff

- Did the query slate cover the named algorithm, neighboring mechanism vocabulary, measured cost,
  target scale/topology, and counterevidence?
- Were known-item anchors found by broad mechanism queries, or were any missed and added back as
  terminology?
- Were genuinely independent indexes used, rather than two interfaces to one index?
- Were references and later citing work checked for the highest-ranked primary sources?
- Can another researcher open each retained primary source and navigate to every cited claim
  location?
- Are source-reported results, local observations, and local inferences visibly separate?
- Is the candidate ledger deduplicated and are route health and independence evidenced?
- Did each zero-yield query family receive one meaningful terminology/venue reformulation?

If any answer is no, mark search coverage incomplete and state the next exact query or source route.
Do not compensate for a weak search by increasing confidence in the papers already found.
