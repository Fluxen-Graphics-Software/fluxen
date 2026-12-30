"""Validate committed architecture maps before a Git-backed Sapling push."""

import argparse
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CHECKER = Path("scripts/architecture_map.py")
PREVIOUS_HOOK = "pre-push.before-idef"
OBJECT_ID = re.compile(r"(?:[a-f0-9]{40}|[a-f0-9]{64})")
TIMEOUT_SECONDS = 60


def outgoing_tips(updates):
    """Deduplicate outgoing tips while retaining all remote bases for change hints."""
    tips = {}
    for row in updates.splitlines():
        _, local, _, remote = row.decode("utf-8", "surrogateescape").split()
        if not (OBJECT_ID.fullmatch(local) and OBJECT_ID.fullmatch(remote)):
            raise ValueError("Invalid object ID in pre-push input")
        if local.strip("0"):
            tips.setdefault(local, set()).add(remote)
    return tips


def _run(command, *, cwd=ROOT, data=None, capture=False, env=None):
    with subprocess.Popen(command, cwd=cwd, env=env, start_new_session=True,
                          stdin=subprocess.PIPE if data is not None else subprocess.DEVNULL,
                          stdout=subprocess.PIPE if capture else sys.stderr) as child:
        try:
            stdout, _ = child.communicate(data, timeout=TIMEOUT_SECONDS)
        except BaseException:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
        return subprocess.CompletedProcess(command, child.returncode, stdout)


def _sl(*args):
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["HGPLAIN"] = "1"
    return _run(["sl", *args], capture=True, env=env)


def _changed_paths(revision, bases):
    changed = set()
    for base in sorted(bases):
        if not base.strip("0"):
            continue
        result = _sl("status", "--rev", base, "--rev", revision, "--root-relative", "-0", "-n")
        if result.returncode:
            print(f"IDEF: source-change hints unavailable against {base[:12]}.", file=sys.stderr)
            continue
        changed.update(os.fsdecode(path) for path in result.stdout.split(b"\0") if path)
    return sorted(changed)


def _check_revision(revision, bases=()):
    if not OBJECT_ID.fullmatch(revision) or not revision.strip("0"):
        raise ValueError("Use a full outgoing commit ID")
    identity = _sl("log", "--rev", revision, "--template", "{node}")
    if identity.returncode or identity.stdout.strip() != revision.encode():
        raise ValueError(f"Unable to resolve exact outgoing revision {revision}")
    with tempfile.TemporaryDirectory(prefix="idef-pre-push-") as directory:
        snapshot = Path(directory) / "snapshot"
        archive = _sl("--config", "ui.archivemeta=false", "archive", "--rev", revision,
                      "--type", "files", "--no-decode", "--include", "glob:**", str(snapshot))
        if archive.returncode:
            raise ValueError(f"Unable to archive {revision}")
        if any(path.is_symlink() for path in snapshot.rglob("*")):
            raise ValueError(f"Symlink in outgoing snapshot {revision}")
        for required in ("idef/index.json", CHECKER):
            if not (snapshot / required).is_file():
                raise ValueError(f"{revision} has no committed {required}")
        command = [sys.executable, "-I", "-S", "-B", str(snapshot / CHECKER)]
        for path in _changed_paths(revision, bases):
            command.extend(["--changed", path])
        if _run(command, cwd=snapshot).returncode:
            raise ValueError(f"Architecture check failed for {revision}")


def _hook_path():
    root = _sl("root")
    if root.returncode or Path(os.fsdecode(root.stdout.rstrip(b"\n"))) != ROOT:
        raise ValueError("Expected the current Sapling checkout")
    metadata = ROOT / ".git"
    hooks = metadata / "hooks"
    if (metadata.is_symlink() or not metadata.is_dir() or hooks.is_symlink()
            or (metadata / "commondir").exists() or (metadata / "config").is_symlink()):
        raise ValueError("Expected a checkout-local default hooks directory")
    config = _sl("config", "core.hooksPath")
    if config.returncode != 1 or config.stdout:
        raise ValueError("Cannot verify default hooks directory")
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    for path in (metadata / "config", metadata / "config.worktree", Path.home() / ".gitconfig",
                 config_home / "git/config", Path("/etc/gitconfig")):
        if path.is_file() and re.search(rb"(?im)^\s*(?:hookspath\b|\[include)", path.read_bytes()):
            raise ValueError(f"Custom or indirect hook configuration in {path}")
    if any(key.startswith("GIT_CONFIG") or key in ("GIT_DIR", "GIT_COMMON_DIR")
           for key in os.environ):
        raise ValueError("Unexpected repository configuration overrides")
    return hooks / "pre-push"


def _wrapper(chained):
    command = shlex.join([sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()), "hook", "--"])
    marker = "chained" if chained else "standalone"
    return f'#!/bin/sh\n# Fluxen IDEF {marker}\nexec {command} "$0" "$@"\n'.encode()


def _existing_hook(path):
    if path.is_symlink():
        raise ValueError(f"Refusing symlink at {path}")
    if not path.exists():
        return None
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"Expected an executable regular hook at {path}")
    return path.read_bytes()


def _manage_hook(install):
    hook = _hook_path()
    previous = hook.with_name(PREVIOUS_HOOK)
    current = _existing_hook(hook)
    saved = _existing_hook(previous)
    wrapper = _wrapper(saved is not None)
    if current == wrapper:
        if not install:
            if saved is not None:
                os.replace(previous, hook)
            else:
                hook.unlink()
        return
    if not install or saved is not None:
        raise ValueError("Conflicting pre-push hook or backup, reconcile manually")
    if current and b"# Fluxen IDEF " in current:
        raise ValueError("Existing Fluxen wrapper belongs to another installation")
    hook.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="idef-hook-", dir=hook.parent) as directory:
        pending = Path(directory) / hook.name
        pending.write_bytes(_wrapper(current is not None))
        pending.chmod(0o755)
        if current is not None:
            os.link(hook, previous, follow_symlinks=False)
        try:
            os.replace(pending, hook)
        except OSError:
            if current is not None:
                previous.unlink()
            raise


def _hook(path, remote_name, remote_url):
    updates = sys.stdin.buffer.read()
    for revision, bases in outgoing_tips(updates).items():
        _check_revision(revision, bases)
    hook = Path(path).absolute()
    if hook != ROOT / ".git/hooks/pre-push" or hook.parent.is_symlink():
        raise ValueError("Expected the checkout-local pre-push path")
    previous = hook.with_name(PREVIOUS_HOOK)
    saved = _existing_hook(previous)
    current = _existing_hook(hook)
    if current is not None and current != _wrapper(saved is not None):
        raise ValueError("Pre-push wrapper or backup changed")
    if saved is not None:
        return _run([str(previous), remote_name, remote_url], cwd=Path.cwd(), data=updates).returncode
    return 0


def main():
    """Manage a local hook or validate the requested outgoing revisions."""
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("install")
    actions.add_parser("uninstall")
    actions.add_parser("check").add_argument("revision")
    hook = actions.add_parser("hook")
    hook.add_argument("path")
    hook.add_argument("name")
    hook.add_argument("url")
    args = parser.parse_args()
    try:
        if args.action == "check":
            _check_revision(args.revision)
        elif args.action == "hook":
            return _hook(args.path, args.name, args.url)
        else:
            _manage_hook(args.action == "install")
    except subprocess.TimeoutExpired:
        print(f"IDEF pre-push timed out after {TIMEOUT_SECONDS} seconds", file=sys.stderr)
        return 124
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"IDEF pre-push failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
