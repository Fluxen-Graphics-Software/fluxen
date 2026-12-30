#!/usr/bin/env python3
"""Run one command with a wall-clock limit and process-group cleanup."""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def positive_finite(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be finite and greater than zero") from error
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return parsed


def non_negative_finite(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be finite and non-negative") from error
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return parsed


def signal_process_group(process: subprocess.Popen, signum: int) -> None:
    if os.name == "posix":
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.send_signal(signum)


def terminate(process: subprocess.Popen, grace_seconds: float) -> None:
    def force_stop(*_):
        # An enclosing deadline can expire while this group is already draining.
        signal_process_group(process, signal.SIGKILL)

    signal.signal(signal.SIGTERM, force_stop)
    signal_process_group(process, signal.SIGTERM)
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            if os.name != "posix":
                break
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    # Kill the whole group even if its leader exited: descendants may still be alive.
    signal_process_group(process, signal.SIGKILL)
    process.wait()


class InterruptedBySignal(Exception):
    def __init__(self, signum: int):
        self.signum = signum


def raise_for_signal(signum: int, _frame) -> None:
    raise InterruptedBySignal(signum)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-seconds", required=True, type=positive_finite)
    parser.add_argument("--termination-grace-seconds", type=non_negative_finite, default=2.0)
    parser.add_argument("--managed-marker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("provide a command after --")
    if os.name != "posix":
        print("warning: process-tree cleanup is unavailable on this platform", file=sys.stderr)

    try:
        process = subprocess.Popen(command, start_new_session=(os.name == "posix"))
    except OSError as error:
        print(f"could not start {command[0]!r}: {error}", file=sys.stderr)
        return 127

    try:
        signal.signal(signal.SIGTERM, raise_for_signal)
        if args.managed_marker:
            marker = args.managed_marker
            info = json.loads(marker.read_text())
            info["group"] = process.pid
            temporary = marker.with_suffix(".tmp")
            temporary.write_text(json.dumps(info))
            temporary.replace(marker)
        code = process.wait(timeout=args.timeout_seconds)
        if args.managed_marker:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            else:
                print("Managed check left a live descendant", file=sys.stderr)
                return code or 1
        return code
    except subprocess.TimeoutExpired:
        print(
            f"timed out after {args.timeout_seconds:g} seconds: {command!r}",
            file=sys.stderr,
            flush=True,
        )
        terminate(process, args.termination_grace_seconds)
        return 124
    except InterruptedBySignal as interruption:
        # A nested supervisor must finish before the enclosing process group is killed.
        grace = args.termination_grace_seconds
        if os.name == "posix" and os.getpgrp() != os.getpid():
            grace = min(grace, 0.1)
        terminate(process, grace)
        return 128 + interruption.signum
    except KeyboardInterrupt:
        terminate(process, args.termination_grace_seconds)
        return 130
    except BaseException:
        terminate(process, args.termination_grace_seconds)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
