# Project Documents, Recovery, and Undo/Redo

**Status: proposed desktop application subsystem.** The current CLI provides useful document/editor patterns, but it is not the persistent desktop project service described here.

## State ownership model

```mermaid
flowchart TB
    Project[Project document\nreproducible scientific intent]
    Workflow[Workflow graph document\nnode IDs, ports, parameters, outputs]
    Workspace[Workspace state\nselection, panels, viewer position]
    History[Undo journal\ntransactional edit commands]
    Runs[Run records and provenance]
    Runtime[Transient runtime\nRenderPlan, GraphSession, GPU handles, caches]
    Project --> Workflow
    Project --> Runs
    Workspace -. user/local state .-> Project
    History --> Workflow
    Workflow -->|compile on demand| Runtime
    Runtime -->|completed result metadata| Runs
```

### Project document: durable, reproducible state

Proposed durable project state contains:

- project ID, schema version and source-reference policy;
- one or more graph documents, stable node IDs, typed links, parameters and output selections;
- dataset references, selected series/axes/plane/ROI and imported metadata snapshots where needed;
- application-level annotations and user ruler calibration profiles with explicit scope/provenance;
- resolved node-package and model identities/digests, compatibility requirements and project lock;
- user-selected output policy and completed run manifests/artifact references.

Large dataset pixels, temporary staging files and GPU resources are not embedded by default. Paths are resolved using declared relative/absolute/URI rules, not guessed silently.

### Workspace state: restore the user's place

Workspace state restores which project/document/network was open, selected node/output, active dataset and plane, viewer zoom/pan/channel display, panel arrangement and visible tools. Keep personal layout and last selection separate from the shareable project core, while allowing explicitly saved named views when a lab wants to share them.

On restart, the app may reopen the last workspace checkpoint and selected graph. It recompiles and recreates runtime resources. It does not restore a live GPU session, vendor camera handle, in-flight mapping ticket, or exact worker process.

### Runtime state: ephemeral

`RenderPlan`, `GraphSession`, GPU textures/buffers/pipelines, decoder handles, camera sessions, preview cache entries and worker processes are runtime resources. Persist a run's inputs, configuration and terminal state, not opaque handles. A job active at crash/restart becomes `interrupted`; it is never reported as resumed unless it is explicitly rerun.

## Save, autosave and recovery contract

A document is changed by a revisioned transaction. A dirty revision is eligible for autosave after a short quiet interval and at explicit checkpoints (project switch, close, acquisition stop). Saves use a staged write, validate the staged document, flush where supported, atomically replace the current file, and retain a recoverable previous generation. Autosave failures keep the last valid file and leave the document dirty with an actionable diagnostic.

Open behavior:

1. Read and validate the envelope/version before resolving data or packages.
2. Migrate known older schemas deterministically in memory; save the migrated document only after explicit successful validation.
3. Reject a future unsupported major schema without overwriting it.
4. Preserve unknown/unavailable nodes as lossless disabled placeholders when the document format permits; never silently delete them or replace them with a same-named package.
5. Resolve data and package identities explicitly. Missing sources/dependencies are visible unresolved references, not silently substituted inputs.
6. Restore workspace view state, then compile when the user requests a preview/final run.

Multi-user/cloud editing is outside the first local-first contract. If two processes edit the same project, detect revision conflict and require an explicit reload/fork/merge decision rather than last-write-wins.

## Undo/redo system

Undo is an application document service, not a MotionForge graph/session feature. Each user-visible edit is one transaction with an inverse:

- add/remove node, including its settings, view position and incident connections;
- add/remove/replace a typed connection;
- change parameters; continuous drags/sliders coalesce to one committed command;
- reorder composite inputs, update graph output selection or change node promotion;
- add/edit/delete ROI, annotation or calibration-profile values;
- rename groups, move nodes, edit graph/network composition.

A destructive node deletion and all affected connection changes are one undo unit. Undo/redo restore stable IDs and exact connections. Commands that alter source files, write output artifacts, capture from hardware or submit a scientific run are not silently undone; those actions have their own explicit cancellation/delete/re-run semantics.

Keep a bounded in-memory history for responsiveness and a revisioned journal/checkpoint policy for restart recovery. Large image data is never copied into an undo record. A parameter edit invalidates only compiler/runtime outputs that depend on the changed revision; cache invalidation is keyed to document and source/package fingerprints.

## Existing implementation precedent

- `crates/cli/graph_document.rs` provides a versioned `.mfg` graph document with stable node IDs, validation and source rebinding.
- `crates/cli/editor_state.rs` owns CLI node/edge edits and bounded undo/redo state.
- `crates/cli/ui_state.rs` stores a separate versioned UI sidecar.
- `crates/cli/run_report.rs` defines a sanitized run summary, not a full scientific project or provenance bundle.

These are precedents to reuse selectively. They do not provide desktop autosave/recovery, collaborative edit, package locking, annotation storage or complete scientific run provenance today.

## Future acceptance contracts

- Edit, autosave, terminate the process during a staged write, reopen: the last valid revision or a recoverable draft survives; partial data never replaces the valid file.
- Save/load/migrate a graph and verify stable IDs, ports, typed connections, settings, selected outputs, axes, calibration references and unknown-node placeholders.
- Inject a future-version document and verify fail-closed behavior with original bytes preserved.
- Undo/redo edge replacement, cascading node removal, parameter coalescing and annotation/calibration edits; then save/reload and compare exact document state.
- Reopen a project with a missing package or dataset and verify there is no silent substitution or data loss.
- Reopen after a running job and verify the job is marked interrupted; explicitly rerunning creates a new run identity.
