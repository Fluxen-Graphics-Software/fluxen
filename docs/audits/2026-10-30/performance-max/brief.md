# Performance Maximum Phase Brief

## Goal

Find and implement the highest-value, evidence-supported speed improvements in Panorama, ONNX,
Object Marker, and Multifocus while preserving each public behavior contract and MotionForge's
graph-first execution model.

## Non-goals

- Do not claim a global optimum or cross-device speedup from one Apple M1 Pro run.
- Do not weaken image quality, registration confidence, deterministic ordering, segmentation
  topology, typed failures, precision, or copy/lifetime/synchronization contracts to improve a
  benchmark number.
- Do not introduce a second execution API, hidden backend dispatch, silent host/GPU fallback, or
  GPU submissions from graph nodes.
- Do not optimize kernel-only time while omitting synchronization, staging, transfer, host decode,
  or required output materialization from the intended user path.

## Workstreams and initial evidence

- **Panorama:** unordered all-pairs registration is already GPU-resident. N=9 at 512x512 has a
  recorded 799.7 ms layout execution after source-feature reuse; the current path has 238 passes and
  the benchmark excludes final panorama readback/encoding. Target pair scoring, graph pass overhead,
  redundant-edge validation, and end-to-end output costs.
- **ONNX:** aligned host F32 tensor input can be borrowed, removing a 3.69 MB temporary for a
  640x360 RGBA input. A synthetic Add+ReLU provider-call comparison improved 0.423 to 0.331 ms,
  while the complete staged path is noisy and still dominated by copies/readback/submissions.
  Target the actual deployment boundary and representative models/providers.
- **Object Marker:** full-HD sparse/grid runs still take about 0.36–0.67 s, use 842–848 passes,
  and read back up to 74.6 MB. Contour packing reduced fixed contour transfer by one third, but did
  not establish a stable end-to-end latency gain. Target iterative pass/dispatch overhead,
  convergence, contour transfer, and production-like masks.
- **Multifocus:** 15 native frames require 14 CPU adjacent registrations. Four difficult pairs
  previously took 0.505–0.632 s each; a 14-pair batch measured 0.966 s median. Similarity fallback
  evaluates roughly 301,401 coarse candidates at 160x120. Registration and crop happen before graph
  execution. Target total time to final output, not attachment or device time alone.

## Acceptance criteria

1. Every accepted optimization has a contract test or deterministic executable fixture added before
   the production change, plus an independent reference where practical.
2. Benchmarks include warm-up, repeated samples, median/p95/raw samples, workload and device, and
   distinguish preparation, graph build/compile, execution, transfers/readback, host post-process,
   and final artifact materialization.
3. GPU claims run with `MOTIONFORGE_REQUIRE_GPU=1` on a real adapter. Device-internal work stays in
   the existing RenderGraph/Executor boundary; all control readbacks and replanning are counted.
4. Panorama placements, seam/pixel oracle, and visual review remain valid. Object Marker labels,
   watershed status, topology, contour ordering/area, and decoded artifacts remain valid. Multifocus
   transform RMS, confidence/rejection behavior, crop, and final image oracle remain valid. ONNX
   output bits, provider identity, copies, synchronization, and typed fallback remain explicit.
5. A candidate is accepted only if its complete intended path improves without violating the
   correctness/quality contract. Rejected alternatives retain measurements and reasons.
6. The phase closes with workspace CI, example pixel verification, required GPU validation, visual
   review for changed visual outputs, updated benchmark docs/status, and explicit unresolved limits.

## Risks

- Existing comparisons are concentrated on one M1 Pro and small deterministic or checked-in scenes.
- Several current benchmarks exclude downstream output materialization.
- Provider-native ONNX interop depends on provider APIs and concrete allocation/synchronization
  support; host staging must not be mislabeled zero-copy.
- Panorama all-pairs and Object Marker iterative stages may be limited by launch/synchronization
  count rather than arithmetic alone.
- Multifocus's current fallback is semantically conservative; changing search order can affect
  ambiguous or near-threshold transform selection.
