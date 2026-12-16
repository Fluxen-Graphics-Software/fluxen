# Node Authoring, Packages, and Python Boundaries

**Status: proposed application ecosystem.** The current Python node store and Wrangle are prototype UI only. Extension ABI and package formats remain open design work in [the project roadmap](../roadmap.md).

## Four different things called a node

1. **Node schema:** stable type ID, version, typed ports, parameter schema, capabilities and user-facing metadata.
2. **Node instance:** one stable ID and settings/links in a saved graph document.
3. **Graph composite / workflow template:** a packaged graph using existing node schemas; it does not necessarily contain executable code.
4. **Node implementation package:** code/shaders/assets that implement one or more schemas and must satisfy trust, compatibility and runtime rules.

Installing a workflow template and installing code are different actions with different security consequences.

## Authoring levels and trust tiers

| Tier | Contents | Execution and policy |
|---|---|---|
| Built-in MotionForge operation | Facade-backed graph node, domain algorithm or semantic optimized operation | Installed with the app/library; node declares work through `RenderGraph` where composition applies |
| Graph composite | Versioned graph definition and promoted parameters | Expanded/compiled by the host; dependency nodes must resolve; no arbitrary code execution |
| Portable WGSL node | Declared shader, resource layout, parameters and dispatch constraints | Validated and compiled by selected backend; capability/resource limits and timeouts/failure behavior required; it still runs as graph work |
| Python graph-authoring helper | Script/API used to construct typed nodes and settings through app bindings | Authoring-time bridge; output is an ordinary saved application graph lowered to native MotionForge nodes/primitives. Python is not an opaque per-pixel node |
| Python report script | Post-run consumer of immutable result tables, measurement values and a run manifest | Separate host subprocess with read-only inputs, explicit output directory, dependency lock, timeout and bounded resources |
| Native Rust extension | Backend-neutral implementation or adapter built for a specific host ABI | High-trust future tier only. Rust crate compilation/build scripts and native ABI are not sandboxed by a manifest |

Do not conflate the Python authoring context requested for driving native engine primitives with a Python processing callback such as `process(image) -> image`. If arbitrary Python image computation is later required, it is a distinct host-staged execution node: its data copies, dtype/layout, memory limit, environment, cancellation, timeout, determinism and error path must be explicit in the compiled plan. It cannot claim native GPU execution.

## Package manifest and project lock

A distributable package needs, at minimum:

- immutable package ID, semantic version and artifact/source digest;
- package kind and contained node schema IDs/versions;
- minimum/maximum application and MotionForge facade API versions;
- dependency constraints plus resolved transitive versions and digests;
- platform, architecture, required backend features, shader/resource capabilities and runtime requirements;
- license, origin, publisher identity/signature and declared permissions;
- referenced model/data asset IDs and hashes; large assets are separate downloads unless explicitly bundled;
- migration/compatibility metadata for saved node instances;
- verification entrypoints/fixtures and user-visible diagnostics.

A per-project lock records the exact resolved package graph and hashes. A repository index is a discovery service, not an authority to replace the locked version. Offline reopen uses the local immutable cache or shows a missing-package state. It never silently installs a newer same-named package.

## Install and update flow

```mermaid
flowchart LR
    Discover[Discover package] --> Resolve[Resolve versions and dependencies]
    Resolve --> Verify[Verify digest, signature, license, compatibility]
    Verify --> Stage[Stage in isolated package cache]
    Stage --> Validate[Validate schemas, capabilities and graph compatibility]
    Validate --> Commit[Commit install and update project lock]
    Validate -->|failure| Rollback[Discard staged package]
    Resolve -->|conflict| Reject[Report conflict; keep project unchanged]
```

Install/update is transactional. A failed package does not partially modify the package environment or project lock. Uninstalling a package referenced by a project leaves a missing-node placeholder and explicit dependency diagnostic. Package updates do not rewrite saved workflow documents until the user accepts a migration.

## Python APIs

### Graph authoring context (proposed)

The context should expose only typed builders and stable node schemas, for example: create a graph composite, instantiate known operation IDs, connect typed ports, set validated parameters, and declare outputs. The compiler checks the saved result and lowers supported native operations into the existing `RenderGraph`. Store the authored graph as ordinary nodes with stable IDs; record the authoring script hash/environment as optional provenance. Editing or rerunning the helper must not silently mutate an already saved graph.

### Report scripts (proposed)

A report script receives an immutable `RunManifest` plus explicitly selected tables/artifact references. It writes only to its declared output directory. It cannot update source images, the project graph, calibration profiles or MotionForge session state. Pin dependencies and interpreter version, limit filesystem/network access, bound execution time/memory, and record script digest and outputs.

### Prototype status

The supplied Python prototype's Wrangle parses syntax only and does not execute user code. Its extension install states and ONNX workflows are visual/simulated. Do not describe them as a working plugin or scripting runtime.

## Future acceptance contracts

- Resolve a fixture package's exact direct and transitive versions on a clean/offline machine and compare lock hashes.
- Attempt an incompatible, tampered or untrusted package: verification fails before commit, project and installed environment remain unchanged.
- Fail package installation halfway through staging and verify rollback; uninstall a referenced package and verify the document still loads with a missing-node placeholder.
- Load a graph from a newer package version and verify migration is explicit and round-trip-safe.
- Exercise resource, dispatch and malformed-output limits for portable shader packages.
- Verify Python graph authoring produces stable typed native nodes and a composed RenderGraph; separately verify a report script cannot write outside its output boundary or mutate graph/source inputs.
- Verify timeout/cancel kills the report worker and records a typed failed/cancelled run result.
