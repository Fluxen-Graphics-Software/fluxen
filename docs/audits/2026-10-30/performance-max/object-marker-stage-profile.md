# Object Marker isolated GPU stage profile

## Scope and contract

Added `object_marker_stages`, which invokes the existing public facade algorithms
`add_object_distance_to_graph`, `add_object_components_to_graph`, and
`add_object_watershed_to_graph` in separate graph sessions. This changes no production algorithm
or API. Components and watershed preserve the public finite iteration budget of 256 and compare
the entire returned labels-plus-status buffer against independent CPU references before recording
each sample. The distance stage compares all RGBA32Float output values against the public CPU
scientific Euclidean distance transform with explicit f32 tolerance and channel/alpha checks.

The component stage uses the same deterministic two-disk foreground fixture as the pipeline
benchmark. The watershed stage uses that foreground with deterministic precomputed center markers
and CPU-derived component labels. This is useful for locating the cost of the public recurrence
kernels, but it is not the actual pipeline watershed input: the integrated node obtains foreground,
markers, and components from prior blur, distance, peak, and labeling stages. Accordingly these
measurements are diagnostics only; do not add stage times to predict the full node or claim an
end-to-end improvement from them.

The application-facing graph API does not expose physical allocation telemetry. Reported scratch
is the sum of logical intermediate/output buffer sizes declared by these stage builders; it is not
peak device memory, and does not account for physical backend aliasing. Upload is the byte total of
the declared graph uploads (input image, uniforms, and for watershed the two precomputed label
buffers). Readback is the returned output buffer size. Dispatch count excludes upload operations.

## Method

Command: `WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 cargo run -p motionforge-benchmarks --release --bin object_marker_stages`

Host: Apple M1 Pro, Metal via explicit `WGPU_BACKEND=metal`. Each case used the default 256-round
budget, 3 untimed warmups, then 11 timed submissions including output readback; exact CPU
comparison ran on every warmup and timed result. The last strict-Metal run had noisy latency,
especially at 640x360, so treat these as a hotspot profile rather than a stable performance baseline. p95 uses nearest-rank selection. Inputs and CPU expected outputs are deterministic.

## Results

| Stage / extent | Compute dispatches | Readback bytes | Status | Median / p95 |
| --- | ---: | ---: | ---: | ---: |
| Distance 640x360 | 2 | 3,686,400 | — | 5.533 / 8.646 ms |
| Components 640x360, run 1 | 259 | 921,604 | 0 | 35.189 / 56.473 ms |
| Components 640x360, run 2 | 259 | 921,604 | 0 | 21.110 / 23.001 ms |
| Watershed 640x360, run 1 | 259 | 921,604 | 0 | 27.312 / 92.025 ms |
| Watershed 640x360, run 2 | 259 | 921,604 | 0 | 13.240 / 17.236 ms |
| Distance 1920x1080 | 2 | 33,177,600 | — | 13.782 / 17.231 ms |
| Components 1920x1080, run 1 | 259 | 8,294,404 | 0 | 121.915 / 144.158 ms |
| Components 1920x1080, run 2 | 259 | 8,294,404 | 0 | 109.626 / 113.727 ms |
| Watershed 1920x1080, run 1 | 259 | 8,294,404 | 0 | 44.916 / 61.295 ms |
| Watershed 1920x1080, run 2 | 259 | 8,294,404 | 0 | 32.247 / 38.444 ms |

The distance timings include output readback and CPU validation on every sample. The CPU
scientific EDT is distinct from the GPU WGSL row/column envelope path. Readback is larger than a
4-byte-per-pixel distance map because the current graph contract uses RGBA32Float.

Raw distance samples in milliseconds:

```text
distance 640x360: [8.645958, 6.225625, 4.459875, 5.994792, 4.375667, 4.356500, 8.613125, 5.533334, 4.797333, 4.649958, 6.236833]
distance 1920x1080: [14.178292, 15.756041, 13.781541, 16.520457, 11.668666, 13.120291, 11.560750, 12.977750, 12.481834, 17.230792, 14.131834]
```

Raw samples in milliseconds:

```text
components 640x360: [37.065583, 30.831333, 35.189166, 56.472542, 40.969292, 28.163375, 29.546042, 25.084292, 28.337000, 40.045125, 44.498708]
watershed 640x360: [26.152208, 27.311583, 19.570000, 18.051375, 23.648542, 60.340917, 92.024833, 28.836000, 36.090166, 29.535416, 20.262042]
components 1920x1080: [118.551375, 140.171125, 121.914875, 119.704459, 119.885375, 127.437583, 137.239375, 144.158167, 125.319417, 116.646666, 114.551792]
watershed 1920x1080: [38.059917, 41.952708, 61.295375, 38.963333, 44.163375, 41.543875, 59.234792, 44.916208, 46.552167, 45.974875, 60.316042]
```

The profile shows that component propagation is the largest isolated cost on the sparse-disk
fixture, particularly at Full HD: about 8x the distance stage and 3.4x the precomputed-input
watershed stage in the second run. The FH distance stage is measurable but is not the first target
for a more complex PBA+ port. Component timings vary between runs, so collect alternating
baseline/candidate samples before drawing smaller percentage conclusions. The CCL result is not
enough to justify changing its algorithm: the 30-round intra-tile relaxation has a proven
long-serpentine counterexample, and public finite-budget output and convergence status must remain
identical. A follow-up needs exact boundary-spanning and budget-sensitive references and must beat
complete-pipeline timing, not only this microbench.

## Verification

- `cargo fmt --all` — passed.
- `cargo check -p motionforge-benchmarks --bin object_marker_stages` — passed.
- `WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 cargo run -p motionforge-benchmarks --release --bin object_marker_stages` — the first run passed four component/watershed extent cases; after adding distance, the repeat run passed all six stage/extent combinations. Each used 3 warmups and 11 measured samples, with exact CPU label/status matching and per-pixel CPU distance validation.
- No production code changed. This benchmark is not a visual effect and adds no visual-oracle requirement.
