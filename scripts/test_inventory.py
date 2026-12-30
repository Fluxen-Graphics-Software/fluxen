"""Inspect configured Cargo harnesses and repository Python tests."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from run_with_timeout import positive_finite


ROOT = Path(__file__).resolve().parents[1]
CARGO = os.environ.get("CARGO", "cargo")
FULL = ["--workspace", "--exclude", "fluxen-examples", "--lib", "--bins", "--tests"]
FAST = ["-p", "fluxen-core", "-p", "fluxen-gpu", "-p", "fluxen-algorithms", "--lib"]
HARNESS = ["--", "--test-threads=1", "--show-output"]


def metadata():
    command = [CARGO, "metadata", "--locked", "--format-version", "1", "--no-deps"]
    return json.loads(subprocess.check_output(command, cwd=ROOT, timeout=90))


def packages(data):
    members = set(data["workspace_members"])
    return {p["id"]: p for p in data["packages"] if p["id"] in members}


def selection(data, names=None):
    """Select enabled test targets for the workspace default feature profile."""
    result = {}
    for package in packages(data).values():
        name = package["name"]
        if name == "fluxen-examples" or (names is not None and name not in names):
            continue
        enabled = {"default"}
        pending = ["default"]
        while pending:
            for feature in package.get("features", {}).get(pending.pop(), []):
                if feature not in enabled:
                    enabled.add(feature)
                    pending.append(feature)
        for target in package["targets"]:
            if not target["test"] or not set(target["kind"]) & {"lib", "bin", "test", "proc-macro"}:
                continue
            if not set(target.get("required-features", [])) <= enabled:
                continue
            key = name + ":" + target["name"]
            if key in result:
                raise ValueError(f"Ambiguous test target {key}")
            result[key] = target
    if not result:
        raise ValueError("No configured tests")
    return result


def materialize(data, selected, artifacts):
    """Match Cargo JSON artifacts to their exact declared harness and executable."""
    members = packages(data)
    programs = {}
    for artifact in artifacts:
        if artifact.get("reason") != "compiler-artifact" or not artifact["profile"]["test"]:
            continue
        target = artifact["target"]
        key = members[artifact["package_id"]]["name"] + ":" + target["name"]
        if key in programs:
            raise ValueError(f"Duplicate harness {key}")
        if key not in selected or selected[key]["src_path"] != target["src_path"]:
            raise ValueError(f"Unexpected harness {key}")
        binary = Path(artifact["executable"])
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError(f"Missing test executable {key}")
        programs[key] = binary
    if selected.keys() != programs.keys():
        raise ValueError(f"Missing Cargo harnesses: {sorted(selected.keys() - programs.keys())}")
    return programs


def python_tests(root=ROOT):
    return sorted(path.relative_to(root).as_posix() for path in (root / "tests/scripts").glob("test_*.py"))


def execute(command, log, *, cwd=ROOT, seconds=None):
    """Keep the original output and propagate a timeout or nonzero exit."""
    limit = positive_finite(str(seconds or os.getenv("TEST_TIMEOUT_SECONDS", "1200")))
    argv = [sys.executable, "-B", str(ROOT / "scripts/run_with_timeout.py"),
            "--timeout-seconds", str(limit), "--", *command]
    with log.open("xb") as stream:
        return subprocess.run(argv, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT).returncode


def prepare(data, directory):
    selected = selection(data)
    command = [CARGO, "test", "--locked", *FULL, "--no-run", "--message-format=json"]
    log = directory / "build.log"
    if code := execute(command, log):
        raise SystemExit(code)
    artifacts = (json.loads(line) for line in log.read_text().splitlines() if line.startswith("{"))
    return materialize(data, selected, artifacts)


def fingerprint(programs):
    """Identify the exact native binaries and inputs for one comparison series."""
    from agent_checks import snapshot

    digest = hashlib.sha256(snapshot().encode())
    digest.update(json.dumps(dict(os.environ), sort_keys=True).encode())
    for target, binary in sorted(programs.items()):
        digest.update(target.encode())
        digest.update(os.fsencode(binary))
        with binary.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    inventory = selection(metadata())
    python = python_tests()
    if args.json:
        print(json.dumps({"cargo": inventory, "python": python}, indent=2))
    else:
        for name, target in sorted(inventory.items()):
            print(name, target["kind"][0], Path(target["src_path"]).relative_to(ROOT))
        for filename in python:
            print(filename)
        print(f"{len(inventory)} Cargo harnesses, {len(python)} Python modules")


if __name__ == "__main__":
    main()
