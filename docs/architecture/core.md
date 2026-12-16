# MotionForge Core and Scientific Processing Model

**Status:** describes the current library architecture and its limits. The UI, project store, package installer, camera acquisition host, and ruler calibration editor are application systems, not MotionForge core responsibilities.

## Library dependency boundary

Applications import MotionForge APIs from the `motionforge` facade. Implementation crates and backend SDKs stay behind it. The current workspace package names and the facade namespaces are listed in [`crates/motionforge/lib.rs`](../../crates/motionforge/lib.rs).

```mermaid
flowchart TB
    App[Desktop app / CLI / service]
    Facade[motionforge public facade]
    Core[core data contracts]
    Graph[neutral graph / plan]
    Algo[algorithms and shader sources]
    FX[effects and graph adapters]
    Science[scientific domain / datasets]
    IO[media and scientific IO]
    Inference[optional ONNX adapter]
    WGPU[wgpu executor]
    Metal[Metal executor]
    App --> Facade
    Facade --> Core
    Facade --> Graph
    Facade --> Algo
    Facade --> FX
    Facade --> Science
    Facade --> IO
    Facade --> Inference
    Facade --> WGPU
    Facade --> Metal
    Core --> Graph
    Core --> Algo
    Core --> Science
    Graph --> WGPU
    Graph --> Metal
    Graph -. external tensor boundary .-> Inference
```

This is a responsibility diagram, not the exact Cargo dependency graph. The architecture invariant is that neutral data/graph/algorithm contracts do not depend on concrete GPU, camera, UI, or vendor SDK types.

## Three runtime concepts

```mermaid
flowchart LR
    Node[GraphNode / EffectNode\ndeclares work] --> Graph[RenderGraph\nlogical resources and dependencies]
    Graph --> Plan[RenderPlan\nvalidated immutable plan]
    Plan --> Session[GraphSession\ninputs, execute, readback, lifecycle]
    Session --> Backend[Executor<Backend>\nwgpu / Metal]
    Session --> Provider[optional external inference boundary]
```

- **Graph node:** declares typed operations, resource reads/writes, parameters and dependencies. A node does not allocate backend objects, submit commands, or wait for GPU work.
- **RenderGraph:** the only composition API for sequential, branching, multi-input and multi-output processing.
- **RenderPlan:** immutable, validated runtime representation; not a user project file.
- **GraphSession:** high-level execution, input upload, bounded batching/streaming, selected-output readback and temporal lifecycle for a graph.
- **Executor/backend:** selected at the execution boundary. Allocations, pipeline caches, synchronization and submission remain backend responsibilities.

A host operation that is not graph-composable must be named as a host/domain boundary. Do not place it in a second graph DSL or conceal it as a `GraphSession` feature.

## Data model families

### Pixel resources, scientific scalar data and channels

These are related but not interchangeable models:

- `TextureDesc` and `PixelFormat` describe backend-oriented textures and their resource use. The current graph texture formats are a selected set; they are not every scientific scalar type.
- `ImageBuffer`, `ImageDesc`, `ImageKind`, `ChannelRole`, `AlphaMode`, and color metadata describe owned CPU pixels and semantic image interpretation.
- Scientific `ScalarType`, `AxisSet`, `ScientificImageDesc`, `DatasetDesc`, and chunk contracts describe scalar-valued data and dataset axes. Canonical scientific axes are T, C, Z, Y and X; source storage order is explicit.
- `C` as a dataset axis (independent planes) is different from packed RGB/RGBA channel roles. `NamedPlaneSet` is a graph-level named-plane mapping; it is not unbounded image storage.
- Masks, probability maps, integer labels, motion/confidence fields, tensors and object tables have distinct semantic types and should remain distinct graph resources or host results.

An app must not silently cast U16/F32 scientific values to RGBA8 because an image viewer expects display pixels. Selection, numeric range conversion, pseudocolor and compositing are explicit operations.

### Regions, tiles and chunks

- `Roi` is a bounded pixel-space region.
- `TileShape`/`TileGrid` define 2D regions and neighborhood halos. Their presence does not mean every graph can automatically run tiled.
- Scientific `ChunkShape`/`ChunkCoord`/`ChunkBounds` cover multidimensional dataset storage requests. They are not graph texture tiles.
- `ChunkScheduler` provides a bounded host scheduling policy. The current narrow OME-Zarr path can process chunks with a bounded payload, but a general chunk-to-RenderGraph execution contract is not implied.

### Time and temporal state

`Frame`, timestamps, `FrameTimeline`, `FrameHistory`, temporal graph requirements and `GraphSession` state provide explicit temporal semantics. Dataset T axes and media presentation timestamps are separate concerns and need an app binding policy.

## Operation catalog for a scientific host

The table indicates where current public APIs generally live. A library helper being available does not automatically make it a graph node or GPU operation.

| Family | Current examples | Execution shape |
|---|---|---|
| Image transforms and filters | Blur, Sobel, threshold, morphology, warp, resize, color grade, curves, LUT, blend/shuffle | CPU reference helpers and/or graph operations depending on the specific API/backend |
| Statistics and analysis | Histograms, equalization, image statistics, phase correlation | Host algorithms and selected graph/GPU nodes |
| Segmentation/object processing | `BinaryMask`, `ProbabilityMap`, `LabelImage`, connected components, watershed, distance transforms, contours, `RegionTable` | Predominantly scientific domain/reference APIs; selected specialized operations have graph/GPU paths |
| Registration and tracking | Bounded translation registration, deterministic object association | Host/reference scientific operations; not all are graph-composable |
| 3D/volume | Volume descriptors/masks, connected components, volume region measurements | Initial owned CPU volume contract; not general 3D GPU image processing |
| Temporal/video | Frame streams, temporal denoise/blend, motion/stabilization, session state | Media host plus selected graph temporal operations |
| Tensor/inference | Tensor descriptors, `OnnxModel`, external inference pass and provider adapter | Explicit external operation boundary with typed transfer/provider semantics |
| Scientific IO | OME-TIFF and OME-Zarr adapters | Feature-gated IO boundary; narrow documented format subsets |

For the current exact adapter limits, do not generalize the labels in this table: the documented
OME-TIFF subset is multi-IFD uncompressed U16 grayscale with OME-XML XYZCT metadata; the documented
OME-Zarr subset is local, single-scale, uncompressed little-endian U16 Zarr v2 / OME-NGFF 0.4.
Compression, pyramids, remote stores and broad metadata interoperability remain outside those
contracts. See the [scientific dataset boundary](../architecture.md) and [current roadmap status](../roadmap.md).

Specific support and verification must be checked in the public API and numerical register for the operation being offered. The app node catalog should be generated from a curated compatibility map, not from every public Rust symbol.

## Specialized semantic nodes

These operations are specialized graph nodes, not alternate composition systems. Keep them visible as first-class nodes because they declare multi-pass semantics and have workload-specific execution strategies.

- **Object Marker:** `ObjectMarkerNode` consumes supported 2D input resources and declares segmentation, label/status and optional contour outputs. `GraphSession` handles execution/continuation and explicit readback. Do not describe the whole feature as an arbitrary-domain CPU node.
- **Multifocus:** `MultifocusNode` performs CPU registration/crop preparation while attaching the node, then declares uploads/warps/focus fusion and postprocessing in the graph. Its current input and preparation limits apply; it is not an arbitrary scientific-volume fusion method.
- **Panorama:** `PanoramaNode` declares pairwise registration/layout/stitch work for its supported still-image capture contract. It is not a general microscopy registration solution.
- **ONNX inference:** inference is a graph operation through typed tensor resources and an explicit external executor/provider boundary. The first executable provider is host-staged CPU; provider acceleration does not imply zero-copy.

Each node remains downstream-composable and appears in `RenderPlan`. Applications should test it with at least one neighboring graph operation and assert resource metadata and observable output.

## Primitive and backend roles

| Primitive/runtime | Intended role | Current boundary |
|---|---|---|
| Portable `GraphNode` / `EffectNode` | Reusable composable operation declaring graph work | Implemented; must not submit independently |
| `ShaderEffect` / WGSL shader source | Portable GPU compute declaration with explicit resources/parameters | Backend compiles and runs supported shaders; native shader escape hatches are backend-specific |
| Typed algorithms and CPU references | Reusable domain math and independent correctness oracle | Existing; CPU functions are not a generic CPU `Executor` |
| wgpu and native Metal | Concrete execution backends | Existing feature/OS-specific implementations; capability coverage differs |
| ONNX Runtime/provider adapter | External tensor processing integrated by a declared graph boundary | Optional and provider-specific; host staging and interop remain distinct |
| Python graph-authoring context | Proposed application authoring bridge that builds typed native nodes/primitives | Not implemented; Python must not become a hidden per-pixel graph executor |
| Python report script | Proposed post-run consumer of immutable result tables/manifests | Separate host process/permission boundary; not graph processing |
| Vendor camera adapter | Proposed acquisition source producing frames for a host/session | Not a MotionForge compute backend or current IO feature |

## Current gaps relevant to a scientific application

1. No general scalar-preserving graph texture path for every dataset `ScalarType`; format conversion must be explicit and capability-checked.
2. No generic streaming `DatasetDesc`/chunk source bound to arbitrary `RenderGraph` nodes. A selected-plane first slice is simpler and bounded.
3. No generic CPU `Executor` for running any RenderPlan. CPU scientific references and special domain algorithms are not equivalent to one.
4. No production camera acquisition facade or vendor SDK adapters.
5. No application-level manual ruler, annotation, calibration profile or measurement overlay system.
6. No stable third-party node package ABI, package manager, extension trust model, or Python execution runtime.
7. Not every scientific helper has a composable graph node, and support is not uniform across dimensions, formats or adapters.

## Library design invariants for future work

- Keep `motionforge` the sole application-facing crate.
- Processing expected to compose must declare graph inputs, outputs, resources and dependencies in `RenderGraph`.
- Keep provider/vendor/window-system types out of neutral graph and data contracts.
- Distinguish data conversion from display conversion and data metadata from processing values.
- Give each numerical operation an independent oracle, explicit domain, units, edge rules and backend evidence in [`numerical-validation.md`](../numerical-validation.md).
- Make resource ownership, copies, synchronization, lifetimes, failure and fallback explicit at adapter boundaries.
