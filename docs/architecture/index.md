# Scientific Imaging Workbench Architecture

This document set describes a proposed scientific imaging desktop application built on the MotionForge library. It separates application responsibilities from the existing engine and labels proposed capabilities explicitly.

## Architecture levels

1. [System context and application subsystems](system.md)
2. [MotionForge core and scientific processing model](core.md)
3. [Project documents, recovery, and undo/redo](persistence-and-undo.md)
4. [Node authoring, packages, and Python boundaries](nodes-and-packages.md)
5. [Vendor camera acquisition](acquisition.md)
6. [Pixel measurements and application calibration](measurement-and-calibration.md)

The accepted library architecture remains in [architecture.md](../architecture.md). The project roadmap records library and host development status in [roadmap.md](../roadmap.md).

## Architecture decisions

- The desktop host owns project state, editable graph documents, acquisition services, node-package resolution, measurement annotations/calibration profiles, result presentation, and undo history.
- MotionForge owns backend-neutral processing composition and execution. `RenderGraph` is the sole processing composition API; `GraphSession` manages execution of a graph.
- App documents, runtime plans, backend allocations, and cached previews are separate types with separate lifetimes.
- The user-authored ruler calibration used by the measurement UI is application state. The current library also has an explicit `PhysicalCalibration` value for dataset/algorithm contracts; the distinction and migration question are documented in [measurement and calibration](measurement-and-calibration.md).
- Vendor SDKs, untrusted extensions, project serialization, and package registries do not enter neutral core crates.

## Capability status labels

- **Implemented**: supported by code and current stable documentation at the cited path.
- **Partial**: a narrow contract exists; the documented limits still apply.
- **Proposed**: product architecture only; no application implementation is claimed.

The diagrams show intended subsystem relationships. They are not evidence that a proposed subsystem already runs.
