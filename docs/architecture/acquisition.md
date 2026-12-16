# Vendor Camera and Image Acquisition

**Status: proposed host integration.** The MotionForge media IO currently supports file/video transport; no production camera or microscope acquisition API was found. Live controls in the supplied Python prototype are simulated.

## System boundary

A camera is an input source, not a processing backend and not a RenderGraph node. Vendor SDKs, permissions and native handles stay behind an application-owned acquisition adapter (or a separately isolated adapter process where vendor SDK stability requires it).

```mermaid
flowchart LR
    UI[Acquisition panel] -->|discover/configure/start/stop| Catalog[Device catalog and permission service]
    Catalog --> Adapter[Vendor adapter]
    Adapter --> Device[Camera / microscope]
    Device -->|owned frame + metadata| Adapter
    Adapter -->|bounded timestamped stream| Buffer[Acquisition queue]
    Buffer --> Dataset[Dataset/session input binding]
    Dataset -->|explicit frame binding| Graph[RenderGraph + GraphSession]
    Graph -->|typed result| Viewer[Live viewer / result store]
    Catalog -->|device state/errors| UI
    Buffer -->|dropped-frame / backpressure events| UI
```

MotionForge may receive captured images through existing explicit input/session contracts. It must not enumerate devices, load vendor SDKs or submit graph work from a camera callback.

## Adapter responsibilities

A vendor adapter owns device discovery, permission checks, device open/close, model-specific configuration, trigger/exposure/gain controls, acquisition start/stop, native callbacks and error mapping. It translates vendor buffers to owned or explicitly leased frame payloads with a stable format contract. Vendor pointers are never borrowed past the documented adapter lifetime and never become public neutral core types.

The application acquisition service owns capture-session state, buffer budgets, queue policy, user-visible lifecycle, settings persistence and integration with projects/run provenance. It turns frames into explicit stream/session inputs; `GraphSession` then executes the configured graph. Acquisition never hides an independent image-processing pipeline.

## Frame contract

Each captured frame should carry:

- monotonically increasing sequence number within a capture session;
- acquisition timestamp and clock-domain identity, plus wall-clock time only when useful;
- actual pixel format, scalar/sample layout, dimensions, channel mapping and color interpretation;
- exposure, gain, trigger mode, ROI/binning and device identity where the adapter reports them;
- source calibration/metadata as provenance, separate from an app-authored ruler profile;
- discontinuity/drop marker and reason when a frame is missing;
- ownership/lease information and a typed error state for decode/conversion failures.

Timestamp conversion to project or presentation time is explicit. The app does not replace missing timestamps with zero or reorder frames silently.

## Bounded queue and failure policy

Acquisition buffers have a configured maximum count/byte budget. The app selects a policy supported by the device:

1. Apply device/hardware backpressure when safe and available.
2. Otherwise stop or pause capture on saturation, or drop frames only under an explicit user policy that emits a sequence gap and increments a loss counter.
3. Never drop a frame silently in a scientific capture.

Device removal, permission denial, configuration rejection, queue saturation, timestamp discontinuity and adapter crash are distinct states. Stop/cancel closes the session and retires outstanding leases exactly once. Reconnect creates a new capture generation; it does not splice an unknown clock/session into an existing sequence.

## Adapter isolation and dependencies

Keep one adapter per vendor SDK/version behind a host interface. Probe hardware capabilities before showing controls. Unsupported properties are disabled with a reason instead of passed through as opaque vendor settings. SDK licensing, code signing, platform support and redistributable-runtime constraints belong in adapter/package metadata.

For unreliable or closed vendor runtimes, prefer a worker process with a narrow IPC schema, bounded shared-memory leases and health/restart policy. This is a deployment decision per adapter, not a core library requirement.

## Current versus proposed

- **Implemented:** file and video input streams and explicit graph session input contracts.
- **Not implemented:** production device discovery, permissions, live camera/microscope capture, vendor drivers, camera timestamps/drop handling, live hardware backpressure.
- **Prototype only:** UI controls and a simulated frame source; they do not access a real device.

## Future acceptance contracts

- Deterministic fake adapter: enumerate, open, configure, emit known pixels/sequence/timestamps, simulate a gap, deny permission, disconnect, cancel and stop.
- Bounded-queue test: verify exact maximum resident frame/byte count and observable backpressure or declared drop events.
- Lifecycle test: stop/restart releases resources once, increments capture generation, and does not merge clock domains.
- Hardware qualification on named vendor/model, SDK, OS and driver: verify pixel formats, ordering, timestamps, acquisition metadata, loss counters, shutdown and error recovery.
- End-to-end: captured frames bind into a composed MotionForge graph, output matches an independent reference, and acquisition metadata survives in a run manifest.
