"""Measure serial prebuilt libtest runs against a fresh native Cargo reference."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from run_with_timeout import positive_finite
import test_diagnostics as diagnostics
import test_inventory as inventory


REPORTS = inventory.ROOT / ".cache/test-budget"


def reference(programs, log):
    """Match every native test suite to the independently built executable list."""
    paths = {path.resolve(): target for target, path in programs.items()}
    result = {}
    for executable, output in diagnostics.suites(log):
        target = paths.get((inventory.ROOT / executable).resolve())
        if not target or target in result:
            raise ValueError(f"Unexpected or duplicate suite {executable}")
        result[target] = diagnostics.parse(output, allow_empty=True)
    if result.keys() != programs.keys():
        raise ValueError(f"Missing native test suites: {sorted(programs.keys() - result.keys())}")
    if not any(item["rows"] for item in result.values()):
        raise ValueError("No executed tests")
    return result


def write(path, data):
    path.write_text(json.dumps(data, indent=2))


def run_suite(programs, expected, directory, seconds, workdirs):
    """Include process launch, log collection and exact case verification in the budget."""
    directory.mkdir()
    start = time.monotonic()
    results = []
    for index, (target, binary) in enumerate(programs.items()):
        log = directory / f"{index:03}.log"
        remaining = seconds - (time.monotonic() - start)
        if remaining <= 0:
            raise SystemExit(124)
        begin = time.monotonic()
        command = [str(binary), *inventory.HARNESS[1:]]
        code = inventory.execute(command, log, cwd=workdirs[target.split(":")[0]], seconds=remaining)
        results.append(dict(target=target, exit=code, seconds=time.monotonic() - begin,
                            command=command, log=str(log)))
        write(directory / "results.json", results)
        if code:
            raise SystemExit(code)
        actual = diagnostics.parse(log.read_text(errors="replace"), allow_empty=True)
        diagnostics.compare(target, actual, expected[target])
    elapsed = time.monotonic() - start
    if elapsed > seconds:
        raise SystemExit(124)
    return elapsed


def measure(programs, expected, directory, runs, seconds, workdirs=None):
    """Stop at the first failed lap and preserve completed timings."""
    identity = inventory.fingerprint(programs)
    report = dict(limit_seconds=seconds, requested=runs, fingerprint=identity, elapsed_seconds=[])
    for index in range(1, runs + 1):
        lap = directory / f"run-{index:02}"
        elapsed = run_suite(programs, expected, lap, seconds, workdirs)
        if inventory.fingerprint(programs) != identity:
            raise ValueError("Inputs or executables changed during replay")
        report["elapsed_seconds"].append(elapsed)
        write(directory / "summary.json", report)
        print(f"Run {index}: {elapsed:.3f}s")
    return report


def timings():
    logs = sorted(REPORTS.glob("*/run-*/results.json"), key=lambda path: path.stat().st_mtime)
    if not logs:
        raise ValueError("No recorded test timings")
    print(logs[-1])
    for row in sorted(json.loads(logs[-1].read_text()), key=lambda item: -item["seconds"]):
        print(f"{row['seconds']:8.3f}s {row['target']} exit={row['exit']}")


def last_failures():
    logs = sorted(REPORTS.glob("*/run-*/results.json"), key=lambda path: path.stat().st_mtime)
    for path in reversed(logs):
        failures = [item["target"] for item in json.loads(path.read_text()) if item["exit"]]
        if failures:
            print("Original failures:", path)
            return failures
    raise ValueError("No failed prebuilt programs recorded")


def probe(targets, programs, directory, workdirs):
    """Run only freshly materialized harnesses and expose native exit and loader errors."""
    failed = passed = skipped = 0
    for index, target in enumerate(targets):
        if target not in programs:
            raise ValueError(f"Unknown test target {target}")
        log = directory / f"probe-{index:02}.log"
        command = [str(programs[target]), *inventory.HARNESS[1:]]
        code = inventory.execute(command, log, cwd=workdirs[target.split(":")[0]], seconds=120)
        print(f"{target} exit={code} ({code & 0xFFFFFFFF:#010x}) {log}")
        for line in log.read_text(errors="replace")[:4000].splitlines():
            print("|", line)
        summary = diagnostics.summarize(log, code, 0)
        passed += summary["executed"]
        skipped += summary["skipped"]
        failed = failed or code or int(summary["classification"] != "passed")
        if code == 124:
            break
    print(f"Fluxen tests: {passed} passed, {skipped} skipped")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--timings", action="store_true")
    mode.add_argument("--probe", action="append")
    mode.add_argument("--last-failures", action="store_true")
    parser.add_argument("--backtrace", action="store_true")
    parser.add_argument("--runs", type=int, default=os.getenv("TEST_RUNS", "1"))
    parser.add_argument("--seconds", type=positive_finite, default=os.getenv("TEST_SECONDS", "60"))
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    try:
        if args.timings:
            timings()
            return 0
        targets = last_failures() if args.last_failures else args.probe
        if args.backtrace:
            os.environ["RUST_BACKTRACE"] = "full"
        REPORTS.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(dir=REPORTS))
        print("Evidence:", directory, flush=True)
        data = inventory.metadata()
        workdirs = {p["name"]: Path(p["manifest_path"]).parent
                    for p in inventory.packages(data).values()}
        programs = inventory.prepare(data, directory)
        if targets:
            return probe(targets, programs, directory, workdirs)
        identity = inventory.fingerprint(programs)
        log = directory / "native.log"
        command = [inventory.CARGO, "test", "--locked", *inventory.FULL, *inventory.HARNESS]
        if code := inventory.execute(command, log):
            return code
        expected = reference(programs, log.read_text(errors="replace"))
        if inventory.fingerprint(programs) != identity:
            raise ValueError("Inputs changed during native reference")
        write(directory / "reference.json", expected)
        measure(programs, expected, directory, args.runs, args.seconds, workdirs)
        print(f"Fluxen tests: {sum(len(item['rows']) for item in expected.values())} passed, 0 skipped")
        return 0
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print("Test gate failed:", error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
