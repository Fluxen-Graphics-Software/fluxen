"""Submit bounded Fluxen checks, dispatch compatible batches and export receipts."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import sys
import time
from uuid import uuid4

from agent_coord import Board, identity
from agent_queue import FOCUSED, Queue, find_python_requests
from check_queue import HOME, ROOT, ensure_idle, execute, positive_finite, reconcile, reject_nested_launch

MAKE_TARGETS = {"test", "test-gpu-required", "test-workflow-tools", "fmt-check", "lint",
                "doc", "build", "examples-quality", "check-external-consumer", "ci",
                "architecture-check", "test-affected", "test-budget", "test-inventory",
                "boundary-check", "review-lint", "test-fast", "test-full", "test-timings", "test-probe",
                "ci-wiring", "test-plan", "test-ci"}
PACKAGE = r"[a-zA-Z0-9_][a-zA-Z0-9_-]*"
PENDING = {"pending", "running"}
PYTHON_TEST = re.compile(r"tests/scripts/test_[a-zA-Z0-9_]+[.]py")
TASK = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}")
CHECK_ERRORS = (ValueError, OSError, sqlite3.Error)
RETENTION = 30 * 86400


def command(kind, targets):
    """Translate reviewed target names into fixed argument vectors without shell expansion."""
    if kind in FOCUSED and targets and all(re.fullmatch(PACKAGE, t) for t in targets):
        flags = ["--no-fail-fast"] if kind == "cargo-keep-going" else []
        return ["cargo", "test", "--locked", *flags, *(v for t in targets for v in ("-p", t)), "--", "--show-output"]
    if len(targets) == 1:
        target = targets[0]
        if kind == "integration" and re.fullmatch(f"{PACKAGE}:{PACKAGE}", target):
            package, test = target.split(":")
            return ["cargo", "test", "--locked", "-p", package, "--test", test, "--", "--show-output"]
        if kind == "python" and PYTHON_TEST.fullmatch(target):
            path = ROOT / target
            if path.resolve() == path and path.is_file():
                return [sys.executable, "-B", "-m", "unittest", "discover",
                        "-s", "tests/scripts", "-p", path.name]
        if kind == "make" and target in MAKE_TARGETS:
            return ["make", target]
    raise ValueError("Unsupported check kind or target")


def _stamp(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_mode, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def snapshot():
    """Hash local source, configuration and fixtures independently of generated evidence."""
    digest = hashlib.sha256()
    excluded = {".git", ".sl", ".planning", ".serena", ".direnv", ".secrets", ".cache", "target", "__pycache__"}
    for folder, dirs, names in os.walk(ROOT, onerror=_raise):
        relative = Path(folder).relative_to(ROOT)
        dirs[:] = sorted(d for d in dirs if d not in excluded
                         and not (relative.parts[:1] == ("examples",) and d in ("output", "cli-output")))
        for name in sorted(names):
            if name == ".DS_Store" or name.endswith(".pyc"):
                continue
            path = Path(folder) / name
            if path.is_symlink() or not path.is_file():
                continue
            digest.update(os.fsencode(relative / name) + b"\0")
            before = _stamp(path)
            digest.update(repr(before).encode())
            content = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    content.update(chunk)
            digest.update(content.digest())
            if _stamp(path) != before:
                raise ValueError(f"Input changed during capture: {relative / name}")
    return digest.hexdigest()


def _raise(error):
    raise error


def _context(args):
    ignored = {"_", "OLDPWD", "SHLVL", "CODEX_TOOL_CALL_ID", "CODEX_THREAD_ID", "CODEX_SESSION_ID",
               "CLAUDE_CODE_SESSION_ID", "FLUXEN_AGENT_SESSION", "FLUXEN_CHECK_ID"}
    environment = {k: v for k, v in os.environ.items() if k not in ignored}
    tools = {}
    for executable in (sys.executable, "python3", "cargo", "rustc", "make", "sl"):
        if path := shutil.which(executable):
            tools[executable] = (os.path.realpath(path), _stamp(Path(path)))
    settings = [platform.system(), platform.release(), platform.machine(), sys.version,
                tools, args.environment, args.timeout_seconds, environment]
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _verify(batch, result):
    from test_diagnostics import summarize

    log = Path(result["log"])
    code = result["exit"]
    aggregate = batch["kind"] == "make" and batch["targets"][0] in {
        "test-fast", "test-full", "test-affected", "test-budget", "test-probe"}
    summary = summarize(log, code, result["elapsed_seconds"], aggregate=aggregate)
    result["summary"] = summary
    result.update(executed=summary["executed"], skipped=summary["skipped"])
    first = log.with_name("first.json")
    if first.is_file():
        diagnostic = json.loads(first.read_text())
        result["first_seconds"] = diagnostic["seconds"]
        if code:
            result["first"] = diagnostic["message"]
    if code in (130, 143) or code < 0:
        return "interrupted"
    if code:
        return "failed"
    if result["final_snapshot"] != batch["snapshot"]:
        result["error"] = "Inputs changed while the check was running"
        return "changed"
    if batch["kind"] == "make":
        target = batch["targets"][0]
        if (target == "test-affected" and not summary["issues"] and not summary["skipped"]
                and not summary["executed"] and log.read_text(errors="replace").rstrip().endswith(
                    "Fluxen tests: no tests selected")):
            result["selection"] = "no tests selected"
            return "passed"
        if target not in ("test", "test-gpu-required", "test-workflow-tools", "test-fast",
                          "test-full", "test-affected", "test-budget", "test-probe", "ci", "test-ci"):
            return "passed"
    if batch["kind"] == "python":
        lines = log.read_text(errors="replace").strip().splitlines()
        if not lines or lines[-1] != "OK" or sum(line.startswith("Ran ") for line in lines) != 1:
            result["error"] = "Expected a complete unittest footer"
            return "failed"
    if summary["classification"] != "passed":
        result["error"] = "Unverified test evidence: " + summary["classification"]
        return "failed"
    return "passed"


def _run(queue, batch, lock, timeout, input_seconds):
    directory = HOME / batch["id"]
    try:
        directory.mkdir(mode=0o700)
        log = directory / "output.log"
        argv = command(batch["kind"], batch["targets"])
        start = time.monotonic()
        code = execute(lock, argv, timeout, log, attempt=batch["id"], session=identity(required=False),
                       on_exit=lambda: queue.seal(batch["id"]))
        elapsed = time.monotonic() - start
        previous = queue.latest(str(ROOT), batch["context"], batch["kind"])
        result = dict(exit=code, command=argv, timeout_seconds=timeout, log=str(log),
                      elapsed_seconds=elapsed, input_seconds=input_seconds, diagnostic=batch["stage"] == "probe",
                      final_snapshot=snapshot())
        if previous:
            result["previous"] = previous["id"]
        status = _verify(batch, result)
        result["verification_seconds"] = time.monotonic() - start - elapsed
        queue.finish(batch["id"], status, result)
        return code if code > 0 else int(status != "passed")
    except BaseException as error:
        queue.seal(batch["id"], allow_sealed=True)
        queue.finish(batch["id"], "interrupted", {"error": str(error)})
        raise


def _prune(queue):
    cutoff = time.time() - RETENTION
    if (HOME / "sessions.sqlite").is_file():
        with Board(HOME, ROOT, identity(required=False)) as board:
            expired = board.prune(cutoff)
    else:
        expired = queue.prune(cutoff)
    for attempt in expired:
        if re.fullmatch("[0-9a-f]{32}", attempt):
            shutil.rmtree(HOME / attempt, ignore_errors=True)
    for note in HOME.glob("*/local.json"):
        if (note.is_symlink() or note.parent.is_symlink()
                or not re.fullmatch("[0-9a-f]{32}", note.parent.name)):
            continue
        try:
            record = json.loads(note.read_text())
            if record["finished"] < cutoff and "exit" in record and "sha256" in record:
                shutil.rmtree(note.parent, ignore_errors=True)
        except (OSError, ValueError, KeyError, TypeError):
            continue


def _local(args, lock):
    script = ROOT / args.script
    relative = script.relative_to(ROOT / ".planning")
    if (len(relative.parts) < 3 or relative.parts[0] != args.task or not TASK.fullmatch(args.task)
            or script.resolve() != script or not script.is_file() or script.suffix != ".py"
            or not args.reason.strip()):
        raise ValueError("Use a reviewed task-local Python script and reason")
    if hashlib.sha256(script.read_bytes()).hexdigest() != args.sha256:
        raise ValueError("The reviewed script digest changed")
    attempt = uuid4().hex
    directory = HOME / attempt
    directory.mkdir(mode=0o700)
    log = directory / "output.log"
    note = directory / "local.json"
    record = dict(id=attempt, session=identity(), task=args.task, script=str(relative),
                  reason=args.reason, sha256=args.sha256, started=time.time(), log=str(log),
                  timeout_seconds=args.timeout_seconds)
    note.write_text(json.dumps(record))
    code = execute(lock, [sys.executable, "-B", str(script), *args.arguments],
                   args.timeout_seconds, log, attempt=attempt, session=record["session"])
    if hashlib.sha256(script.read_bytes()).hexdigest() != args.sha256:
        record["changed"] = True
    record.update(exit=code, finished=time.time(), elapsed_seconds=time.time() - record["started"])
    note.write_text(json.dumps(record))
    return code or int(record.get("changed", False)), record


def drain(queue, args):
    """Dispatch one bounded turn for this checkout, sharing the explicit queue's resource lock."""
    reject_nested_launch()
    only = {handle for group in args.only or () for handle in group}
    for handle in only:
        item = queue.status(handle)
        if item["root"] != str(ROOT) or item["context"] != _context(args):
            raise ValueError("Use the submitting checkout, environment and timeout")
    with (HOME / "dispatcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 75, {"busy": True}
        reconcile()
        recovered = queue.recover()
        if args.action == "recover":
            return 0, {"interrupted": recovered}
        ensure_idle()
        _prune(queue)
        if args.action == "local":
            return _local(args, lock)
        runs = []
        code = 0
        for _ in range(4):
            if queue.next_kind(str(ROOT), _context(args), only=only or None) is None:
                break
            start = time.monotonic()
            batch = queue.next_batch(str(ROOT), _context(args), snapshot(), only=only or None)
            if not batch:
                break
            runs.append(batch["id"])
            outcome = _run(queue, batch, lock, args.timeout_seconds, time.monotonic() - start)
            code = code or outcome
            if outcome in (124, 130, 143):
                break
        states = {h: queue.state(h) for h in only}
        if any(state not in PENDING | {"passed"} for state in states.values()):
            code = code or 1
        if any(item["root"] == str(ROOT) and item["context"] == _context(args)
               and (not only or item["id"] in only) for item in queue.pending()):
            code = code or 75
        return code, {"attempts": runs, "requests": states, "interrupted": recovered}


def export(receipt, path, work_id):
    """Create a fresh report and an intentionally unapproved draft for the assigned round."""
    if receipt["status"] in PENDING or not receipt["attempts"] or not re.fullmatch(r"[\w.-]+", work_id):
        raise ValueError("Expected a finished receipt and a stable work ID")
    folder = Path(path).absolute()
    existing = folder.suffix == ".md"
    if existing:
        if folder.resolve() != folder or not folder.is_file():
            raise ValueError("Expected an existing Markdown report")
        report_path, folder = folder, folder.parent
    else:
        report_path = folder / "REPORT.md"
    if folder.resolve() != folder or not re.fullmatch(
            r"[\w.-]+/(bugfix|feature|general|optimization)/handoffs/[\w-]+/w\d+/r\d+",
            folder.relative_to(ROOT / ".planning").as_posix()):
        raise ValueError("Expected an original checkout handoff directory")
    folder.mkdir(parents=True, exist_ok=True)
    relative = folder.relative_to(folder.parents[3])
    evidence = f"check-{receipt['id']}.json" if existing else "receipt.json"
    manifest = f"handoff-{receipt['id']}.draft.json" if existing else "handoff.json"
    entry = dict(id=work_id, status="needs-review", decision=None, decisionFile=None,
                 evidence=[str(relative / f) for f in (report_path.name, evidence)])
    draft = dict(version=1, task_id=receipt["task"], entries=[entry])
    report = f"# {work_id}\n\nCheck `{receipt['id']}` returned `{receipt['status']}`.\n"
    files = [(evidence, json.dumps(receipt, indent=2)), (manifest, json.dumps(draft, indent=2))]
    if not existing:
        files.insert(1, ("REPORT.md", report))
    for name, data in files:
        file = folder / name
        if existing and file.is_file() and not file.is_symlink() and file.read_text() == data + "\n":
            continue
        with file.open("x") as stream:
            stream.write(data + "\n")
    return {"draft": str(folder / manifest), "receipt": str(folder / evidence)}


def _compact(receipt):
    attempts = []
    for attempt in receipt["attempts"]:
        item = {key: attempt[key] for key in ("id", "status", "targets", "snapshot")}
        result = attempt["result"]
        for key in ("exit", "log", "error", "first", "first_seconds", "elapsed_seconds", "input_seconds",
                    "verification_seconds", "previous", "executed", "skipped", "diagnostic"):
            if key in result:
                item[key] = result[key]
        item["queue_seconds"] = max(0, attempt["started"] - receipt["submitted"])
        first = HOME / attempt["id"] / "first.json"
        if attempt["status"] in ("running", "sealed", "interrupted") and first.is_file():
            diagnostic = json.loads(first.read_text())
            item.update(first=diagnostic["message"], first_seconds=diagnostic["seconds"])
        attempts.append(item)
    view = dict(id=receipt["id"], status=receipt["status"], attempts=attempts)
    if attempts:
        view["latest"] = {key: attempts[-1][key] for key in ("id", "status")}
    if receipt["pending"] != receipt["targets"]:
        view["remaining"] = receipt["pending"]
    if receipt["failure"]:
        view["failure"] = receipt["failure"]
    return view


def _failures(receipt, attempt_id):
    attempts = [a for a in receipt["attempts"] if not attempt_id or a["id"] == attempt_id]
    if attempt_id and not attempts:
        raise ValueError("Attempt is not linked to this request")
    failures = []
    for attempt in attempts:
        if attempt["status"] == "passed":
            continue
        result = attempt["result"]
        item = {"id": attempt["id"], "status": attempt["status"], "result": result}
        if "log" in result:
            path = HOME / attempt["id"] / "output.log"
            if str(path) != result["log"] or path.resolve() != path:
                raise ValueError("Invalid attempt log path")
            lines = path.read_text(errors="replace").splitlines()
            item.update(tail=lines[-40:], truncated=len(lines) > 40)
        failures.append(item)
    return {"id": receipt["id"], "status": receipt["status"], "failures": failures}


def _submit(queue, args):
    if not TASK.fullmatch(args.task):
        raise ValueError("Expected a short task identifier")
    if getattr(args, "keep_going", False):
        if args.kind != "cargo" or len(args.targets) < 2:
            raise ValueError("--keep-going requires multiple Cargo packages")
        args.kind = "cargo-keep-going"
    command(args.kind, args.targets)
    sender = identity()
    stage = args.stage
    if args.kind == "make":
        target = args.targets[0]
        if target == "test-probe":
            if not args.reason.strip():
                raise ValueError("A diagnostic probe needs --reason")
            stage = "probe"
        elif target == "test-budget":
            if stage not in ("dev", "strict", "measure"):
                raise ValueError("Use measure or strict for a budget")
            stage = "strict" if stage == "strict" else "measure"
        elif stage == "dev" and target in ("ci", "test-ci", "test-gpu-required"):
            stage = "strict"
        elif stage == "dev" and target in ("test-full", "test-affected", "boundary-check", "architecture-check"):
            stage = "final"
    if stage == "dev" and os.getenv("MOTIONFORGE_REQUIRE_GPU") == "1":
        stage = "strict"
    pinned = snapshot() if stage != "dev" else None
    handle = queue.submit(args.task, str(ROOT), _context(args), stage, args.kind, args.targets,
                          evidence=args.expect, reason=args.reason, snapshot=pinned, sender=sender)
    print(f"Submitted {handle}", file=sys.stderr, flush=True)
    try:
        with Board(HOME, ROOT, sender) as board:
            board.submitted(args.task, handle)
    except CHECK_ERRORS as error:
        print(f"Session tracking unavailable for {handle}. Keep the handle. {error}", file=sys.stderr)
    return handle


def _process(queue, args):
    if args.action in ("drain", "recover", "local"):
        return drain(queue, args)
    if args.action == "request-python":
        handles = []
        for task, file in args.requests:
            item = argparse.Namespace(**vars(args))
            item.task, item.kind, item.targets = task, "python", [file]
            try:
                handles.append(_submit(queue, item))
            except CHECK_ERRORS + (KeyboardInterrupt,) as error:
                print(f"Use recover-python {task} {file} and verify receipt provenance.", file=sys.stderr)
                return (130 if isinstance(error, KeyboardInterrupt) else 1), dict(handles=handles, error=str(error))
        return 0, {"handles": handles}
    if args.action in ("request", "run"):
        handle = _submit(queue, args)
        if args.action == "request":
            return 0, {"id": handle}
        args.only = [[handle]]
        code, result = drain(queue, args)
        return code, dict(id=handle, status=queue.state(handle), **result)
    if args.action == "cancel":
        queue.cancel(args.handle, sender=identity())
        return 0, {"cancelled": args.handle}
    if args.action == "status" and args.attempt and not args.failures:
        raise ValueError("--attempt requires --failures")
    if not args.handle:
        if args.compact or args.failures or args.full:
            raise ValueError("Choose a request handle")
        return 0, queue.pending()
    receipt = queue.status(args.handle)
    if args.action == "export":
        return 0, export(receipt, args.path, args.id)
    status = receipt["status"]
    if args.failures:
        receipt = _failures(receipt, args.attempt)
    elif args.compact:
        receipt = _compact(receipt)
        status = receipt["status"]
    return (75 if status in PENDING else int(status != "passed")), receipt


def main():
    """Print one JSON response and preserve pending, timeout and failure exit codes."""
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    submit = actions.add_parser("request")
    run = actions.add_parser("run")
    dispatch = actions.add_parser("drain")
    local = actions.add_parser("local")
    python = actions.add_parser("request-python")
    for child in (submit, run, dispatch, local, python):
        child.add_argument("--timeout-seconds", type=positive_finite, default=1200.0)
        child.add_argument("--environment", default="default")
    for child in (submit, run, python):
        child.add_argument("--stage", default="dev", choices="dev red green final strict measure probe".split())
        child.add_argument("--expect", default="")
        child.add_argument("--reason", default="")
    for child in (submit, run):
        child.add_argument("--keep-going", action="store_true")
        child.add_argument("task")
        child.add_argument("kind")
        child.add_argument("targets", nargs="+")
    dispatch.add_argument("--only", action="append", nargs="+")
    local.set_defaults(only=None)
    local.add_argument("--reason", required=True)
    local.add_argument("--sha256", required=True)
    local.add_argument("task")
    local.add_argument("script")
    local.add_argument("arguments", nargs=argparse.REMAINDER)
    python.add_argument("pairs", nargs="+")
    recovery = actions.add_parser("recover-python")
    recovery.add_argument("task")
    recovery.add_argument("file")
    status = actions.add_parser("status")
    status.add_argument("handle", nargs="?")
    view = status.add_mutually_exclusive_group()
    view.add_argument("--compact", action="store_true")
    view.add_argument("--full", action="store_true")
    view.add_argument("--failures", action="store_true")
    status.add_argument("--attempt")
    actions.add_parser("recover").set_defaults(only=None)
    actions.add_parser("cancel").add_argument("handle")
    output = actions.add_parser("export")
    output.add_argument("handle")
    output.add_argument("path")
    output.add_argument("--id", required=True)
    args = parser.parse_args()
    try:
        if Path.cwd().resolve() != ROOT:
            raise ValueError("Run from the selected checkout root")
        if args.action == "recover-python":
            if not TASK.fullmatch(args.task) or not PYTHON_TEST.fullmatch(args.file):
                raise ValueError("Expected a task and Python test path")
            matches, overflow = find_python_requests(HOME / "checks.sqlite", root=str(ROOT),
                                                     sender=identity(), task=args.task, target=args.file)
            print(json.dumps(dict(matches=matches, ambiguous=len(matches) > 1, overflow=overflow)))
            return 0
        if args.action == "request-python":
            if len(args.pairs) % 2:
                raise ValueError("Expected TASK FILE pairs")
            args.requests = list(zip(args.pairs[::2], args.pairs[1::2]))
            for task, file in args.requests:
                if not TASK.fullmatch(task):
                    raise ValueError("Expected a short task identifier")
                command("python", [file])
            identity()
        HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
        with Queue(HOME / "checks.sqlite") as queue:
            code, data = _process(queue, args)
            print(json.dumps(data))
            return code
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
