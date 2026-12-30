# Native macOS profiling

The pipeline names an independent profiler and the exact report location.
Confirm the user's authorization for native interaction and use the
[local launch owner](../../coordination.md#launching-checks) for
builds, staging and diagnostic launches.

1. Follow [interactive validation](SKILL.md) and [local launch](../fluxen-launch/SKILL.md).
   Record the build and process, macOS version, hardware, available display
   scale and refresh rate, fixture path and hash, and planned repetitions.
2. Verify startup and harmless input with one persistent app handle. Follow
   [macOS target recovery](../macos-ui-troubleshoot/SKILL.md) for a
   lost or untargetable window. Stop the production trace if a verified
   input target cannot be established after recovery.
3. Capture an idle baseline and separate verified interaction traces. Use
   Time Profiler for main-thread stacks and Animation Hitches for observed
   frames or hitches. Mark action start and end. Keep full accessibility
   reads outside the measured interval and use screenshot-only confirmation
   after a large terminal update. Capture accessibility overhead separately.
   Distinguish the terminal host, the `mforge` child and any media fallback.
   Match frame evidence to the observed process. Record terminal protocol,
   size, cell geometry and preview state. Separate terminal presentation
   from application request-to-readback, decode and GPU execution times.
4. Report exact commands and retain only sanitized exports under the
   assigned round. Avoid exporting the full trace table of contents.
   Remove raw bundles containing process environment data. Keep frame and
   hitch counts, durations, main-thread findings, interaction markers and
   the idle comparison when available.
5. Match repeated runs by build configuration, fixture, view scale and
   interaction. CPU samples, screenshots, automation latency and headless
   traces are supplemental. Preserve accessibility behavior. Record missing
   frame data explicitly and scope every conclusion to observed evidence.

Use the verdict `VALID`, `SUPPLEMENTAL` or `BLOCKED`. Record the fixture,
snapshot, commands, limitations and measurement artifacts in the pipeline's
report. Follow the [shared handoff](../agent-handoffs/SKILL.md).
