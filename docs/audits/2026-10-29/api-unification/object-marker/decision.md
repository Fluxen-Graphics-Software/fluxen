# Object Marker API decision

Use one `ObjectMarkerNode` with typed `ObjectMarkerConfig`, `ObjectMarkerOutput`, and
`ObjectMarkerError`. It declares the existing graph-native autosplit stages in their current order.
The single `labels_and_status` buffer contains `width * height` labels plus one trailing status word;
optional contour output carries the existing `GpuObjectContourEdges` descriptor. It does not contain
decoded host rings until the caller explicitly reads buffers and invokes the existing decoder.

All settings and input/contour bounds are validated before any pass is declared. The graph remains
the only composition model, and `GraphSession` remains the only high-level execution/readback path.
No shader, low-level algorithm, backend, or scheduling behavior changes. The example's standalone
threshold, morphology, distance, hole-fill, and contour demonstrations remain low-level showcases;
only its integrated autosplit path uses the semantic node.

The graph-local mask input is deliberate: it preserves resource reuse and avoids an implicit upload
or hidden host-image runner. This is additive pre-1.0 API; existing low-level graph composition has
no migration requirement.
