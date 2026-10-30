# Object Marker Exact Distance Transform Candidate

## Decision

Prototype the exact separable lower-envelope Euclidean distance transform described by
Felzenszwalb and Huttenlocher, not PBA/PBA+. PBA+ is an exact GPU algorithm and its NUS reference
implementation reports power-of-two square dimensions, short-coordinate records, band merges, and
transposes. A direct WGSL port would either narrow the current arbitrary rectangular extent
contract or require substantial generalized band logic. The line-envelope method has a smaller
proof surface, preserves arbitrary rectangular inputs through fallback, and provides the same
linear total work bound without naming itself PBA.

Primary sources: Felzenszwalb and Huttenlocher, *Distance Transforms of Sampled Functions*,
Theory of Computing 8 (2012), <https://doi.org/10.4086/toc.2012.v008a019>; Cao et al., *Parallel
Banding Algorithm to Compute Exact Distance Transform with the GPU*, I3D 2010,
<https://doi.org/10.1145/1730804.1730818>; PBA+ authors' addendum and parameter notes,
<https://www.comp.nus.edu.sg/~tants/pba.html>.

## Candidate lowering

Keep `add_object_distance_to_graph` and the existing graph/executor API. No CPU submission,
readback, backend dependency, or public type is introduced.

1. **Horizontal 1D transform:** one GPU invocation owns one row. Sweep left-to-right and
   right-to-left, recording the minimum squared horizontal distance to a background site in a
   storage buffer. The second sweep writes the horizontal squared-distance texture and foreground
   alpha. Background remains exactly `red < 0.5`; alpha is exactly `red >= 0.5`.
2. **Vertical lower envelope:** one GPU invocation owns one column. Construct the ordered lower
   envelope of the row parabolas `horizontal_cost + (y - site_y)^2` in a per-column storage-buffer
   segment, then evaluate it at every output row and write `sqrt(distance_squared)`, zero G/B, and
   the preserved alpha.

Each dispatch is a global RenderGraph boundary. The asymptotic work is O(width*height); each row
and column is processed sequentially by one invocation, so GPU occupancy and memory coalescing are
the primary empirical risks. The candidate uses an intermediate RGBA32Float texture plus O(P)
scratch storage; at 1920x1080, the planned buffers are about 8.3 MiB and 16.6 MiB, respectively.

Use this path only when both dimensions are at most 2048. Costs are integer-valued and exactly
representable in `f32` over this bound, but breakpoint selection does not use floating-point
division. WGSL computes `ceil(numerator / denominator)` with signed integer division and explicit
positive-ceiling adjustment; for negative numerators, truncation toward zero is already ceiling.
All cost squares, parabola sums, numerator differences, and positive-ceiling adjustments fit in
signed 32-bit integers for axis lengths through 2048. This gives exact integer breakpoints and
prevents an integer sample from crossing an unequal parabola boundary. Equal-cost ties may select
either site because the resulting distance is identical. The per-column stack buffer is at most
32 MiB. For larger dimensions, keep the existing exact GPU row/column scan path; this preserves
behavior without adding an extent rejection. The candidate must also use checked byte-size
arithmetic before creating graph resources.

## Full-path performance evidence

On an M1 Pro Metal device, matched runs used 3 warmups and 11 measured calls per case. Values below
are median / p95 milliseconds for complete graph execution and readback (contour mode / label mode):

| Input and mask | Existing scan contour | FH contour | Existing scan labels | FH labels |
| --- | ---: | ---: | ---: | ---: |
| 640x360 sparse | 59.881 / 61.098 | 56.988 / 57.660 | 49.935 / 50.610 | 46.999 / 48.047 |
| 640x360 grid | 86.665 / 89.150 | 83.272 / 84.271 | 74.910 / 76.420 | 73.360 / 73.889 |
| 1920x1080 sparse | 368.085 / 371.242 | 288.930 / 290.273 | 273.182 / 274.832 | 198.961 / 201.405 |
| 1920x1080 grid | 555.381 / 561.802 | 476.116 / 485.177 | 462.818 / 463.425 | 386.820 / 393.324 |

The benchmark is end-to-end and includes readback, not an isolated shader timing. All compared
output labels and contour fixtures matched. A later no-intermediate experiment was reverted: its
paired timings varied substantially between runs and did not establish a reproducible complete-path
gain. Removing that RGBA32Float intermediate would save about 33.2 MiB at Full HD, but would require
extra reads from the row scratch buffer and input alpha source in the column pass. Keep the
intermediate for now; do not claim the memory reduction or speedup as delivered.

## Contract test added before implementation

`crates/motionforge/tests/object_marker.rs` now reads every output pixel through the public facade
and compares all RGBA32Float channels against a CPU brute-force nearest-background oracle. The
fixture matrix includes 1x1 background and foreground, 1x17, partial-workgroup 17x3, widths 31/32/33,
threshold bytes 127/128, sparse and dense deterministic masks, and empty foreground/background
sets. It passes on the current implementation with `MOTIONFORGE_REQUIRE_GPU=1` on Metal.

The contract test reads every output pixel through the public facade and compares all RGBA32Float
channels against a CPU brute-force nearest-background oracle. It includes 1x1 background and
foreground, 1x17, partial-workgroup 17x3, widths 31/32/33, threshold bytes 127/128, sparse and dense
deterministic masks, empty foreground/background sets, and extents on both sides of the 2048 path
bound. Graph metadata assertions verify the intermediate texture, both scratch buffers, shader
identities, bindings, parameters, workgroups, and the exact scan fallback for 2049x1. Strict GPU
oracle validation was rerun on Metal after restoring this topology: the public facade distance
transform integration suite passed 27/27 tests, including exact CPU-oracle comparisons and fallback
metadata.
