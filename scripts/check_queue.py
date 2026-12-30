#!/usr/bin/env python3
"""Share explicitly approved, serialized check results across local POSIX checkouts."""

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from run_with_timeout import positive_finite


ROOT = Path(__file__).resolve().parents[1]
HOME = Path.home() / ".cache/fluxen/checks"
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


def reconcile():
    """Keep admission closed if an orphaned supervisor left a live process group."""
    marker = HOME / "active.json"
    if marker.is_symlink():
        raise ValueError("Invalid active launch marker")
    if not marker.exists():
        return
    info = json.loads(marker.read_text())
    group = info.get("group")
    if group is not None:
        if type(group) is not int or group <= 1:
            raise ValueError("Invalid active process group")
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            pass
        else:
            raise ValueError("Check processes still live. Retry after cleanup.")
    marker.unlink()


def reject_nested_launch():
    """Prevent a managed check from recursively dispatching another local check."""
    identifier = os.environ.get("FLUXEN_CHECK_ID")
    if identifier and (HOME / "active.json").is_file():
        if json.loads((HOME / "active.json").read_text()).get("id") == identifier:
            raise ValueError("Nested launches require a separate coordinator turn")


def ensure_idle():
    """Require the explicit queue's separate abandon procedure for stale work."""
    for path in QUEUE.glob("*/*.json"):
        if json.loads(path.read_text())["status"] == "running":
            raise ValueError(f"inspect interrupted dispatch before proceeding: {path}")


def execute(lock, command, timeout_seconds, log_path, *, attempt=None, session=None, on_exit=None):
    """Keep the per-user launch lock alive until the timeout supervisor exits."""
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        runner = [sys.executable, "-B", str(ROOT / "scripts/run_with_timeout.py"),
                  "--timeout-seconds", str(timeout_seconds)]
        environment = os.environ.copy()
        if attempt:
            marker = HOME / "active.json"
            environment["FLUXEN_CHECK_ID"] = attempt
            runner.extend(["--managed-marker", str(marker)])
            with marker.open("x") as stream:
                json.dump(dict(id=attempt, session=session, root=str(ROOT), pid=os.getpid()), stream)
        runner.extend(["--", *command])
        with log_path.open("x") as log:
            # Keep the resource leased if the dispatcher dies while the runner is active.
            with subprocess.Popen(runner, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True, pass_fds=(lock.fileno(),)) as child:
                stopping = False

                def stop_once(*_):
                    nonlocal stopping
                    if not stopping:
                        stopping = True
                        child.terminate()

                signal.signal(signal.SIGTERM, stop_once)
                signal.signal(signal.SIGINT, stop_once)
                code = _observe(child, log_path, on_exit) if attempt else child.wait()
        if attempt:
            marker.unlink()
        return code
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _observe(child, log_path, on_exit):
    """Publish the first diagnostic while the child runs and seal at exit."""
    started = time.monotonic()
    first = log_path.with_name("first.json")
    pattern = re.compile(r"^(?:FAIL: |ERROR: |Traceback |error(?:\[\w+\])?: |"
                         r"First failure: |Test gate failed: |.* \.\.\. FAILED$)")
    with log_path.open("rb") as stream:
        while True:
            try:
                code = child.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                code = None
            else:
                if on_exit:
                    on_exit()
            for _ in range(256):
                position = stream.tell()
                raw = stream.readline(8192)
                if not raw:
                    break
                if not raw.endswith(b"\n") and code is None and len(raw) < 8192:
                    stream.seek(position)
                    break
                message = raw.decode(errors="replace").strip()
                if pattern.match(message):
                    temp = first.with_suffix(".tmp")
                    temp.write_text(json.dumps(dict(message=message[:1200], seconds=time.monotonic() - started)))
                    temp.replace(first)
                    if code is None:
                        code = child.wait()
                        if on_exit:
                            on_exit()
                    return code
            if code is not None:
                return code


def dispatch(args):
    """Run only the repeated command line, never a command loaded from a request."""
    reject_nested_launch()
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (HOME / "dispatcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("dispatcher is busy", file=sys.stderr)
            return 75
        reconcile()
        if args.action == "abandon":
            print(json.dumps(update(args, status="interrupted", finished_at=time.time())))
            return 0
        ensure_idle()
        job = update(args, status="running", started_at=time.time())
        start = time.monotonic()
        code = execute(lock, args.command, args.timeout_seconds, ROOT / job["log"])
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
