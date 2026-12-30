---
name: fluxen-launch
description: Prepare and launch a verified checkout build of mforge for authorized CLI, TUI, preview or profiling work.
---

# Local launch

1. Confirm the requested checkout, revision, build profile, features and
   backend. Use [build-system](../build-system/SKILL.md) and the
   [launch owner](../../coordination.md#launching-checks) for a missing
   or stale build. Use `fluxen-cli` with `media` for the TUI. A standalone
   build defaults to `target/debug/mforge` or `target/release/mforge`.
   For the [release bundle](../../../docs/cli.md#native-assisted-release-bundle)
   verify both siblings in the same resolved generation. The launcher
   delegates TUI commands to `mforge-media`. Account for executable
   suffixes and explicit target directories.
2. Copy the test graph, referenced inputs and sidecars into a disposable
   directory. Verify rebinding, relative paths, animation tracks and every
   output destination. Use fresh destinations. Preserve any live user
   session. Exit only the previous disposable instance after verifying its
   state before changing startup arguments.
3. Record executable path and hash, working directory, arguments, fixture
   identity, terminal and device. Confirm read-only help and the command
   catalogue on the chosen executable. Use a real terminal or a dedicated
   PTY with the intended dimensions and protocol. Keep interactive sessions
   separate from automated gates. Coordinate exclusive access to shared
   GPU and fixture resources throughout the run.
4. Have the launch owner arrange the verified session in the selected terminal. Example arguments
   for a disposable graph and a keyboard-only control run follow. Use the
   actual paths and an agreed finite session budget.

   ```sh
   /absolute/checkout/target/debug/mforge tui /absolute/fixture/scene.mfg
   /absolute/checkout/target/debug/mforge tui /absolute/fixture/scene.mfg --no-mouse
   ```

   On macOS select the intended terminal window. If activation is needed
   and authorized, use the available native window controls. For an
   existing terminal app, LaunchServices can activate its verified app
   bundle with `open -a /absolute/path/to/Terminal.app`. Confirm the
   frontmost app, window and tab after activation. Never target a window
   by process name alone or launch a second copy to recover focus.
5. Verify the child process, input target, graph and harmless input
   before editing. For errors follow [interactive validation](../interactive-validation/SKILL.md).
   End the disposable session through the documented exit path. Confirm
   terminal restoration, process exit and fixture outputs. Retain the
   minimum sanitized evidence.
