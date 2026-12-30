# Independent measurement owner

Own the [measurement record](../evidence.md), disposable harness and
before/after measurements. Submit exact workloads to the sole launch coordinator
and inspect the returned evidence independently. A user profile can
guide the workload or supply evidence that cannot be captured locally.

1. Apply the [Fluxen profiling contract](../../../profiler.md). Verify the
   optimized target, features, adapter and exact workload. Prefer an existing
   benchmark. Agree on exclusive ownership for any disposable harness edits.
2. Request a separate build and execution of the exact target on both
   versions. Confirm the process actually ran each time. Cached test results,
   compilation time, excluded tests and launcher latency cannot be samples.
   Record commands and toolchain.
3. Verify output against the unchanged implementation before timing. Use
   deterministic representative and boundary inputs, consume results, exclude
   setup unless measured, warm up equally and separate cold runs. Control
   host load, device, threads, data size, build flags and cache state. Preserve
   baseline binaries with their dependencies or rebuild verified snapshots
   without overwriting user work. Alternate order across paired runs where
   feasible. Record run order, raw values, dispersion and exceptions.
4. Use the [comparison helper](../../../../scripts/compare_measurements.py) for paired positive metrics.
   For zero-capable counts, unmatched traces or distributions report suitable
   absolute statistics and raw observations separately. Repeat noisy runs.
   Treat an effect within observed variation as inconclusive. A microbenchmark
   supports a local claim only. Measure the representative scenario as well
   whenever possible.
5. Save a reproducible probe source or patch, fixture recipe and sanitized logs
   in the assigned artifact directory. Remove only your temporary edits,
   including manifest changes, on success or failure. Check the diff against the
   initial state. Report any conflict or cleanup gap. Never weaken product tests.
