---
name: macos-ui-troubleshoot
description: Diagnose a missing macOS terminal, untargetable Fluxen session, failed pointer action, accessibility stall or native profiling interruption.
---

# macOS interaction recovery

Use before retrying input, declaring a crash or interpreting a trace.
Distinguish the `mforge` process and PTY, terminal app and window, visible
view, input focus, automation binding and application response. A terminal
can display the last frame after its child exits. An inventory entry alone
establishes neither a visible window nor a working input target.

## Recovery sequence

1. Record the failed operation, exact error, elapsed time, executable,
   PID, terminal, tab and expected state. Check whether the action
   already took effect. Preserve unsaved work. If the child exited,
   inspect its status and diagnostics before considering a new launch.
2. With the available computer-use tool, inspect the complete surface
   inventory. For CUA use the documented `cua.getState()` entry point
   and request a full refresh if supported. Inventory may omit windows,
   Spaces and foreground state. Compare a current screenshot with the
   target app handle. If missing, inspect all accessible displays, windows
   and Spaces, using read-only platform inventory where needed. Check
   window bounds, z-order, minimized state, selected tab and frontmost app.
   Record any unobservable state.
3. Rebind once to the verified terminal bundle or app using the documented
   `cua.getApp(...)` interface when available. Keep that handle. Refresh
   accessibility state before using an index. Check for transient menus,
   sheets, dialogs or another tab capturing input. Use only a verified
   action exposed by the current tree. A window raise can change z-order
   without activating its app. Follow [launch recovery](../fluxen-launch/SKILL.md)
   for authorized activation. Never inject events through an unrelated
   shell or guess a tool API.
4. For pointer errors record the screenshot pixel point, display, backing
   scale, logical window bounds, content origin and target cell. Map the
   point into the coordinate space required by the tool. Account for
   display offsets, mixed scales, title bar, terminal padding and cell
   dimensions. Check both window and content bounds after resizing. For
   a preview drag also check letterboxing, protocol, half-block aspect and
   source-image coordinates. Confirm mouse capture and compare with a
   keyboard control when applicable.
5. Make one safe input attempt after each distinct correction. Verify the
   result before continuing. When `windowNotFoundAtPosition` persists
   after a fresh binding with the app frontmost and the point inside the
   verified bounds, record unresolved pointer routing. Stop coordinate
   retries until the target condition changes. A visible screenshot alone
   cannot prove successful input.

## Distinguish application and harness delays

A full accessibility read can itself cause expensive work in the host
application. Use one initial read and avoid polling, especially during
drag, playback or high-volume terminal output. Check before and after
with screenshots outside the timed interval. If the terminal stalls,
compare separate idle, input and accessibility diagnostic intervals.
Check for PTY backpressure, terminal rendering, GPU waits and event-loop
progress. Keep host and child stacks separate. Preserve accessibility
and screen-reader semantics.

For a performance claim use the [independent native profile](../interactive-validation/native-profile.md).
If verified input remains unavailable, stop the production trace. Use an
attached PTY or deterministic headless fixture for supplemental evidence.
Report the exact unavailable observation, app and window state, inventory,
coordinates, errors, elapsed times, attempted recoveries and remaining
coverage. Keep screenshots and traces private and sanitize exports.
