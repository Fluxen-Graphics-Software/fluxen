"""Preview or execute affected Cargo, Python and architecture checks."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import architecture_map
import select_affected_checks as impact
import test_diagnostics
import test_inventory as inventory


ROOT = inventory.ROOT
PYTHON = [sys.executable, "-B"]
TOOLS = {"scripts/" + name + ".py" for name in (
    "test_diagnostics", "test_inventory", "test_plan", "test_budget")}
TOOLS.update({"scripts/agent_checks.py", "scripts/agent_queue.py", "scripts/agent_coord.py",
              "scripts/check_queue.py", "scripts/architecture_map.py",
              "scripts/architecture_pre_push.py", "scripts/review_lint.py",
              "scripts/boundary_audit.py", "scripts/ci_check.py", "scripts/replay_artifacts.py"})


def changes(base):
    command = ["sl", "status", "-0", "--root-relative"]
    if base:
        command.extend(["--rev", base])
    return impact.parse_status(subprocess.check_output(command, cwd=ROOT, timeout=90))


def make_plan(data, paths, architecture=None):
    """Union local graph impact with architecture contracts and conservative fallbacks."""
    root = Path(data["workspace_root"])
    paths = sorted({impact.normalize_path(path, root) for path in paths})
    if architecture is None:
        records = architecture_map.load_records(root)
        architecture = (architecture_map.affected_processes(records, paths),
                        architecture_map.affected_contracts(records, paths))
    processes, contracts = architecture
    tooling = [path for path in paths if path in TOOLS or path.startswith(("idef/", ".agents/"))]
    cargo = [path for path in paths if path not in tooling]
    plan = impact.plan(data, cargo)
    plan.update(paths=paths, processes=processes, contracts=contracts)
    deleted = [path for path in paths if not (root / path).is_file()]
    if (deleted or len(paths) > 100 or plan["scope"] == "workspace"
            or "fluxen-examples" in plan["affected_packages"]):
        plan.update(scope="workspace", test_targets={}, tooling_tests=inventory.python_tests(root),
                    affected_packages=sorted(p["name"] for p in inventory.packages(data).values()))
        plan["unmapped_paths"] = sorted(set(plan["unmapped_paths"]) | set(deleted))
    elif tooling and any(not path.endswith(".md") for path in tooling):
        plan["tooling_tests"] = inventory.python_tests(root)
        if plan["scope"] in ("none", "docs"):
            plan["scope"] = "tooling"
    if tooling and plan["scope"] == "none":
        plan["scope"] = "docs"
    plan["architecture"] = bool(processes or contracts or any(
        p.startswith("idef/") or p == "scripts/architecture_map.py" for p in paths))
    return plan


def commands(plan):
    if plan["architecture"]:
        yield [*PYTHON, "scripts/architecture_map.py",
               *(arg for path in plan["paths"] for arg in ("--changed", path))], False
    if plan["scope"] == "workspace":
        yield [inventory.CARGO, "test", "--locked", *inventory.FULL, *inventory.HARNESS], True
    elif plan["scope"] == "targeted":
        targets = plan["test_targets"]
        packages = sorted(set(plan["affected_packages"]) - targets.keys())
        if packages:
            yield [inventory.CARGO, "test", "--locked", "--lib", "--bins", "--tests",
                   *(arg for name in packages for arg in ("-p", name)), *inventory.HARNESS], True
        for package, tests in targets.items():
            yield [inventory.CARGO, "test", "--locked", "-p", package,
                   *(arg for test in tests for arg in ("--test", test)), *inventory.HARNESS], True
    if plan["tooling_tests"]:
        tests = plan["tooling_tests"]
        patterns = ["test_*.py"] if tests == inventory.python_tests() else [Path(t).name for t in tests]
        for pattern in patterns:
            yield [*PYTHON, "-m", "unittest", "discover", "-s", "tests/scripts", "-p", pattern], True


def run_plan(plan, directory):
    """Record every command and raw result before deciding whether the gate passed."""
    from agent_checks import snapshot

    start = snapshot()
    passed = skipped = 0
    reports = []
    for index, (command, tests) in enumerate(commands(plan)):
        log = directory / f"check-{index:02}.log"
        begin = time.monotonic()
        code = inventory.execute(command, log)
        result = test_diagnostics.summarize(log, code, time.monotonic() - begin)
        result.update(command=command, tests=tests)
        reports.append(result)
        (directory / "results.json").write_text(json.dumps(reports, indent=2))
        if code or (tests and result["classification"] != "passed"):
            print(log.read_text(errors="replace")[-4000:], file=sys.stderr)
            print("Test gate failed:", result["classification"], file=sys.stderr)
            return code or 1
        if tests:
            passed += result["executed"]
            skipped += result["skipped"]
    if snapshot() != start:
        raise ValueError("Inputs changed during execution")
    print(f"Fluxen tests: {passed} passed, {skipped} skipped" if passed else "Fluxen tests: no tests selected")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--path", action="append")
    source.add_argument("--fast", action="store_true")
    source.add_argument("--full", action="store_true")
    parser.add_argument("--base", default=os.environ.get("TEST_BASE"))
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.base and (args.path or args.fast or args.full):
        parser.error("Choose either a base or an explicit selection")
    try:
        paths = args.path or ([] if args.fast or args.full else changes(args.base))
        plan = make_plan(inventory.metadata(), paths)
        if args.base and plan["scope"] not in ("docs", "none"):
            plan.update(scope="workspace", test_targets={}, tooling_tests=inventory.python_tests())
        if args.fast:
            plan.update(scope="targeted", affected_packages=inventory.FAST[1::2],
                        tooling_tests=inventory.python_tests())
        elif args.full:
            plan.update(scope="workspace", tooling_tests=inventory.python_tests())
        plan["base"] = args.base
        plan["commands"] = [argv for argv, _ in commands(plan)]
        if args.json:
            print(json.dumps(plan, indent=2), flush=True)
        else:
            print("Scope:", plan["scope"], "base:", args.base or "working copy")
            for key in ("paths", "unmapped_paths", "affected_packages", "contracts", "processes", "commands"):
                print(key, json.dumps(plan[key]))
            print(plan["note"], flush=True)
        if args.run:
            cache = ROOT / ".cache/test-plan"
            cache.mkdir(parents=True, exist_ok=True)
            directory = Path(tempfile.mkdtemp(dir=cache))
            print("Evidence:", directory, flush=True)
            (directory / "plan.json").write_text(json.dumps(plan, indent=2))
            return run_plan(plan, directory)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print("Test gate failed:", error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
