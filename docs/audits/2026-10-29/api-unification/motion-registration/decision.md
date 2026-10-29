# Dense optical-flow output decision

Change only the graph adapter output from a bare `TextureId` to
`DenseOpticalFlowOutput { texture, field, confidence, pixel_format }`. Preserve the GPU texture as
the same graph resource, and derive extent from the actual created texture descriptor. Do not add
passes, uploads, readback, CPU conversion, or runtime work.

The existing shader stores `(dx, dy, confidence, 1.0)` as RGBA32Float. Its Lucas–Kanade temporal
difference is `current - reference`, and the solve negates that difference; the independent CPU
translation fixture confirms that when current moves right by one source pixel the reported `dx` is
positive one. Therefore the field convention is `ReferenceToCurrent`, with `PixelsPerFrame` units.
The third channel is clamped to normalized `[0, 1]`; the fourth is constant one. Border and singular
windows write zero displacement/confidence with alpha one. The typed output describes this layout;
it does not materialize or own host samples.

This is a pre-1.0 return-type change. Existing users that consumed the node result directly as a
`TextureId` must use `.texture`. Direct `DenseOpticalFlow::add_to_graph` and the CPU
`dense_optical_flow_rgba8` APIs are unchanged.
