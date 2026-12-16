# System Context and Application Subsystems

**Status: proposed application architecture.** MotionForge is the processing engine, not the desktop application. This plan is consistent with the host boundary described in [the product roadmap](../roadmap.md).

## System context

```mermaid
flowchart LR
    Researcher[Scientific researcher] <-->|commands, views, results| App[Scientific Imaging Workbench]
    Data[(Scientific datasets\nOME-TIFF / OME-Zarr / images)] <-->|metadata and bounded payload requests| App
    Models[(Model files and weights)] -->|explicit model identity| App
    App -->|typed graph and session calls| MF[MotionForge public facade]
    MF -->|selected execution| Device[GPU backend / host algorithms]
    MF <-->|optional typed tensor boundary| Provider[Inference provider]
    App <-->|project documents, outputs, run manifests| Store[(Project and artifact storage)]
    App -->|vendor adapter API| Camera[Camera acquisition adapter]
    Camera -->|owned timestamped frames| App
```

The application supports file-backed scientific workflows first. Camera acquisition and external package execution are proposed host integrations, not current MotionForge features.

## Application subsystem view

```mermaid
flowchart TB
    UI[Desktop shell and UI panels]
    Project[Project and document service]
    Dataset[Dataset catalog and access]
    Catalog[Node schema and package catalog]
    Compiler[Graph compiler and diagnostics]
    Jobs[Execution controller and batch scheduler]
    Measure[Measurement and calibration service]
    Acquire[Device acquisition adapters]
    Results[Result, provenance, and artifact publisher]
    MF[MotionForge facade\nRenderGraph → RenderPlan → GraphSession]
    Runtime[Selected backend / provider]
    Store[(Documents, datasets, package cache, artifacts)]

    UI -->|edit commands / view state| Project
    UI -->|dataset and plane selection| Dataset
    UI -->|node schemas| Catalog
    UI -->|annotation and unit requests| Measure
    UI -->|preview requests / status| Jobs
    UI -->|typed result views| Results
    Project -->|graph revision + input bindings| Compiler
    Catalog -->|types, parameters, capabilities| Compiler
    Dataset -->|descriptor + owned input payloads| Jobs
    Compiler -->|compiled RenderGraph + output selection| Jobs
    Jobs -->|session requests| MF
    MF -->|execution| Runtime
    Runtime -->|typed output resources| MF
    MF -->|readback / result payload| Results
    Results -->|pixel geometry / output data| Measure
    Measure -->|pixel values and calibrated presentation| Results
    Acquire -->|owned frames and acquisition metadata| Dataset
    Project <--> Store
    Dataset <--> Store
    Results <--> Store
```

### Subsystem responsibilities

| Subsystem | Owns | Interface to adjacent subsystems | Status |
|---|---|---|---|
| Desktop shell and panels | Windows, selection, layout, viewer gestures and inspector state | Commands and immutable view/result snapshots | Prototype UX only; no production desktop host |
| Project/document service | Versioned workflow, sources, node IDs, links, parameters, project settings and dirty state | `ProjectDocument` and revisioned edit commands | CLI document/editor precedents exist; desktop project service proposed |
| Dataset catalog/access | Source identity, metadata inspection, axes, selections and bounded payload access | Dataset descriptor, plane/chunk request, owned host payload | Partial library contracts and narrow local OME adapters |
| Node schema/package catalog | Built-in and installed node schemas, package metadata, dependencies and capabilities | `NodeSchema`, resolved package lock, installation result | Prototype store is visual only; package resolver proposed |
| Graph compiler/diagnostics | App node resolution, graph checks and lowering | `CompiledGraph` with node/port diagnostic mapping | Desktop compiler proposed; MotionForge graph validation exists |
| Execution controller | Job identity, queue limits, preview/final/batch modes, cancellation, progress, stale-result checks | `RunRequest`, `RunProgress`, terminal `RunResult` | GraphSession exists; desktop orchestration proposed |
| Measurement/calibration | Annotation geometry, user ruler, calibration scope, units and presentation | Pixel-space geometry + calibrated values | Pixel algorithms/domain support partial; user ruler UI is prototype-only |
| Acquisition adapters | Device discovery, permissions, capture lifecycle and vendor SDK ownership | Owned timestamped frame stream | Not implemented; prototype controls are simulated |
| Result/provenance/export | Typed outputs, run manifests and staged artifact publication | Named output resources, tables and artifact manifest | Library/CLI pieces partial; desktop results service proposed |
| Runtime/backend | Graph execution, allocations, shader pipelines, synchronization, readback | MotionForge backend/session contracts | wgpu and macOS Metal code exist; CPU references are not a general CPU graph backend |

## Ownership rules

- UI widgets hold IDs, settings and view state, never large scientific image payloads or GPU handles.
- The project stores source references and reproducibility metadata. Dataset access owns file/adapter handles and bounded host buffers.
- The compiler owns the mapping from application node IDs to MotionForge graph resources and passes. It rejects unsupported shape/format/capability combinations before creating a session.
- The execution controller owns cancellation and staleness policy. `GraphSession` owns graph execution/session behavior, not document edits or project history.
- The result publisher stages outputs and commits only after validation and successful writes. Partial output sets are not reported as complete.
- Camera adapters and extension runtimes are host/advanced integrations; their native handles do not cross into neutral core APIs.

## Data and control planes

**Data plane:** source → descriptor/selection → bounded host payload or declared graph resource → MotionForge graph/session → typed output → viewer, measurement service, or writer.

**Control plane:** user edit → document revision → schema/capability validation → compile diagnostics → preview/final/batch request → progress/cancel → revision check → result publication.

Pixel buffers do not pass through serialized graph documents or UI state. A source URI or dataset identity may be stored there; the payload stays in an adapter/session boundary.

## Proposed application interface contracts

These names are design vocabulary, not existing MotionForge APIs:

- `ProjectDocument`: versioned graph, source references, resolved package identities and project settings.
- `DatasetRef` / `DatasetMetadata`: source identity and immutable imported metadata snapshot.
- `PlaneSelection` / `ChunkRequest`: explicit axis/ROI/chunk selection with bounds and memory policy.
- `NodeSchema`: typed ports, parameter schema, data dimensionality and runtime capability requirements.
- `CompiledGraph`: a MotionForge `RenderGraph`, selected outputs and diagnostics mapped to app node IDs.
- `RunRequest`: graph revision, input bindings, output set, quality mode and cancellation/progress handles.
- `RunManifest`: source fingerprint, document revision, package/model digests, parameters and execution environment.

## Explicit non-goals for the first host

No promise of a generic remote execution service, arbitrary plugin ABI, arbitrary OME interoperability, GPU-resident live camera capture, or automatic tiled execution for every node. Each requires its own bounded contract and end-to-end validation.
