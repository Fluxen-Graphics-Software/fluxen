---
name: interactive-validation
description: Reproduce and validate MotionForge CLI, TUI, or preview interactions and diagnose automation, terminal, view, or profiling failures.
---

# Interactive validation

1. Record the actual build, fixture, terminal or view dimensions, control
   sequence, expected output, and intended observation. Use a fixture copy
   for actions that write or replace artifacts.
2. Prefer executable CLI/TUI tests for observable state and artifacts.
   For interactive checks, use the available terminal or UI tool and verify
   the target process and view. After failure, distinguish process exit,
   terminal or input capture, application rejection, and instrumentation
   interference. Reacquire current state before retrying based on a
   concrete observation.
3. Capture before/after state and artifact paths. Apply the repository's
   [visual oracle requirement](../../public-contracts.md#visual-oracle-review) when an image or video
   result changes. Inspect ordinary and edge-case output when applicable.
4. For latency or frame claims, record the build, device, workload,
   action markers and capture interval. Keep snapshots and accessibility
   polling outside the measured interval. Label test-harness latency and
   app latency separately. Export only necessary, sanitized trace data.
   Use an independent [profiler](../../profiler.md) for claimed gains.
