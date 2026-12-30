# Coordinate orientation and contour rings

Read the producer, consumer and [numerical register](../../../../docs/numerical-validation.md).
Identify the coordinate space before interpreting a sign. Distinguish pixel
indices, cell corners, sample centers, normalized texture coordinates, ROI
coordinates and physical axes. Track origin, axis direction, units and extent
across each transform. A y-axis flip reverses winding. Translation preserves
it. A reflected transform changes the sign of a signed area.

## Object Marker

The [GPU contour decoder](../../../../crates/algorithms/object_marker.rs)
returns closed rings in forward boundary order on the pixel-cell grid.
The first vertex is implicit at the end. Preserve cycle identity, order
and optional label. Outer and hole rings have opposite signs. The
[streamed contour path](../../../../crates/algorithms/object_contour_stream.rs)
uses a wider signed area type. Check ranges before narrowing.

For a top-left origin with y increasing down, the signed twice-area sum
of `x[i] * y[next] - x[next] * y[i]` is positive for clockwise traversal.
The [compact decoder fixture](../../../../crates/algorithms/algorithms_tests.rs)
uses (0,0), (3,0), (3,2), (0,2) and expects 12. Reversing the vertices
yields −12. Preserve the sign through comparisons and serialization.
Use a magnitude only for a metric defined as unsigned. Convert orientation
at a consumer boundary when its documented convention requires it.

Test a single pixel, a non-square region, a hole, touching labels and
a contour crossing a page boundary. Compare vertices, closure, label and
sign against independent expectations. Include translated and reflected
shapes, degeneracy and overflow at supported limits. For a regional preview
verify source origin and extent as well as local bytes. Exercise the
bottom-right pixel, a clipped border and a nonzero offset.
