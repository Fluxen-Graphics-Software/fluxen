---
name: interactive-validation
description: Reproduce and validate Fluxen CLI, TUI, or preview interactions and diagnose automation, terminal, view, or profiling failures.
---

# Interactive validation

Read [local launch](../fluxen-launch/SKILL.md) and the [CLI guide](../../../docs/cli.md#tui-preview).
Use native interaction only when explicitly authorized. Keep native checks
separate from automated gates. Use the requested workspace if available.
If the window manager is unavailable, record the workspace limitation.
Avoid changing window-manager or system settings.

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

## Target recovery

On macOS use [troubleshooting](../macos-ui-troubleshoot/SKILL.md) before
retrying a stalled or rejected action. Check process, tab, PTY, visibility,
input binding and focus separately. Use the host's supported computer-use
tool for native input. Refresh accessibility indices before acting. Avoid
full accessibility reads during a timed action or immediately after a large
terminal update. Use screenshots outside the timed interval for confirmation.

Launch the selected checkout build with explicit features and a disposable
fixture. Record executable path, working directory, device and output location.
Confirm the expected process, window or terminal and harmless input first.
After a timeout reacquire the current process and view, inspect diagnostics,
permissions and stale handles, then retry only the failed step if safe.
Preserve unsaved work and avoid sending input to an uncertain target.
Use [native profiling](native-profile.md) for authorized macOS interaction traces.
Keep native steps outside automated checks. Include manual steps, expected
state, platform, observed result and remaining coverage in the handoff.

## TUI coverage

Use the exact reported sequence and adjacent states. Capture terminal rows,
columns, cell dimensions, display scale, protocol, mouse mode, selected
node and port, graph revision and source frame. Verify each relevant
transition against the executable contract.

- Compare pointer behavior with keyboard-only operation using `--no-mouse`.
  Check cable selection, disconnect, undo, redo and a compatible reconnect.
  Exercise narrow layouts and a resize when geometry changes.
- For preview use `p` on a selected image output. Check decoded ordinal,
  timestamp and playback state across navigation. For a regional test use
  Full quality, `r` and a drag. Check the reported source origin and extent,
  then `Esc` to restore the full frame. Compare the output against the
  reference pixels. Account for terminal half blocks and image padding.
- For a write or render inspect the resulting graph, sidecars and output
  artifacts. Check cancellation, destination preservation and terminal
  restoration where applicable. Record failures at the exact step.

Check any permission prompt against the authorized local build and tested
operation. Follow the active host's confirmation policy. Explain unexpected
or broader requests and leave unrelated permissions untouched. Keep sensitive
window contents, document data and environment values out of shared evidence.
