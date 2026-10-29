# Object Marker semantic node

## Goal

Expose the current GPU-resident binary autosplit sequence as `motionforge::graph::ObjectMarkerNode`
attached through the existing `RenderGraph::attach` API.

## Contract

- Accept one graph-local 2D RGBA8 foreground mask.
- Preserve the existing opening, Euclidean distance, peak/fallback, connected-component, watershed,
  and optional labeled contour graph stages.
- Return graph-local labels/status and optional contour buffer descriptors. Attachment never claims
  to have decoded host rings.
- Keep all low-level stage builders available under `motionforge::algorithms`.
- Reject invalid settings and unsupported contour extent before graph mutation.

## Defaults

Threshold 128, elliptical opening radius 1, peak radius 2, 256 iteration budget, contours enabled;
these match `examples/object_marker` autosplit.

## Non-goals and risks

No OpenCV parity claim, automatic readback/session wrapper, retries, extra uploads, runtime backend
selection, or replacement shader kernels. Component and watershed iteration limits can be exhausted;
callers must read and inspect the final status word. Contour storage is fixed-capacity and bounded by
the existing 2,097,152-pixel limit.
