#!/usr/bin/env python3
"""Share explicitly approved, serialized check results within a POSIX checkout."""

import argparse
import fcntl
import json
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from run_with_timeout import positive_finite


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / ".planning/fluxen-1-0/queue"


def identifier(value):
    """Accept labels safe for a single queue directory or file name."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", value):
        raise argparse.ArgumentTypeError("expected an alphanumeric label with optional . _ -")
    return value


def update(args, **changes):
    """Serialize short state transitions separately from the long-lived dispatcher lock."""
    path = QUEUE / args.wave / (args.batch + ".json")
    with (QUEUE / "state.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        spec = dict(wave=args.wave, batch=args.batch, input=args.input,
                    command=args.command, timeout_seconds=args.timeout_seconds)
        if path.exists():
            job = json.loads(path.read_text())
            if any(job[key] != value for key, value in spec.items()):
                raise ValueError("input, command or timeout differs from the submitted batch")
        elif args.action == "submit":
            job = dict(spec, status="queued", subscribers=[], submitted_at=time.time(),
                       log=str(path.with_suffix(".log").relative_to(ROOT)))
        else:
            raise ValueError("submit the batch before dispatch")
        if args.action == "submit":
            job["subscribers"] = sorted(set(job["subscribers"]) | {args.subscriber})
        else:
            required = "queued" if changes["status"] == "running" else "running"
            if job["status"] != required:
                raise ValueError(f"batch is {job['status']}, expected {required}")
            job.update(changes)
        path.parent.mkdir(exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(job, indent=2) + "\n")
        temporary.replace(path)
        return job


def dispatch(args):
    """Run only the repeated command line, never a command loaded from a request."""
    with (QUEUE / "dispatcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("dispatcher is busy", file=sys.stderr)
            return 75
        if args.action == "abandon":
            print(json.dumps(update(args, status="interrupted", finished_at=time.time())))
            return 0
        for path in QUEUE.glob("*/*.json"):
            if json.loads(path.read_text())["status"] == "running":
                raise ValueError(f"inspect interrupted dispatch before proceeding: {path}")
        job = update(args, status="running", started_at=time.time())
        start = time.monotonic()
        runner = [sys.executable, str(ROOT / "scripts/run_with_timeout.py"),
                  "--timeout-seconds", str(args.timeout_seconds), "--", *args.command]
        with (ROOT / job["log"]).open("x") as log:
            # Keep the resource leased if the dispatcher dies while the runner is active.
            with subprocess.Popen(runner, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True, pass_fds=(lock.fileno(),)) as child:
                stopping = False

                def stop_once(*_):
                    nonlocal stopping
                    if not stopping:
                        stopping = True
                        child.terminate()

                signal.signal(signal.SIGTERM, stop_once)
                signal.signal(signal.SIGINT, stop_once)
                code = child.wait()
        status = {0: "passed", 124: "timeout", 130: "interrupted", 143: "interrupted"}.get(
            code, "interrupted" if code < 0 else "failed"
        )
        result = update(args, status=status, finished_at=time.time(), exit_code=code,
                        elapsed_seconds=time.monotonic() - start)
        print(json.dumps(result))
        return code


def main():
    """Submit, inspect or approve one batch and return its command status on dispatch."""
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    status = actions.add_parser("status")
    status.add_argument("--subscriber", type=identifier)
    status.add_argument("--wave", type=identifier)
    for name in ("submit", "run", "abandon"):
        action = actions.add_parser(name)
        action.add_argument("--wave", type=identifier, required=True)
        action.add_argument("--batch", type=identifier, required=True)
        action.add_argument("--input", type=identifier, required=True)
        action.add_argument("--timeout-seconds", type=positive_finite, required=True)
        if name == "submit":
            action.add_argument("--subscriber", type=identifier, required=True)
        action.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    QUEUE.mkdir(parents=True, exist_ok=True)
    try:
        if args.action == "status":
            jobs = [json.loads(path.read_text()) for path in QUEUE.glob("*/*.json")]
            print(json.dumps(sorted(
                (job for job in jobs if (not args.wave or job["wave"] == args.wave)
                 and (not args.subscriber or args.subscriber in job["subscribers"])),
                key=lambda job: job["submitted_at"],
            )))
            return 0
        if args.command[:1] == ["--"]:
            args.command = args.command[1:]
        if not args.command:
            parser.error("provide a command after --")
        if args.action == "submit":
            print(json.dumps(update(args)))
            return 0
        return dispatch(args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
