"""Read local libtest and unittest evidence without changing the original logs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


HEADER = re.compile(r"^[ \t]*Running [^\n]+?\(([^\n]+)\)[ \t]*$", re.M)
TOTAL = re.compile(
    r"^test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; "
    r"(\d+) measured; (\d+) filtered out; finished in ([\d.]+)s$", re.M)
ROW = re.compile(r"^test (.+?) \.\.\. (ok|FAILED|ignored)(?:, .+)?$", re.M)
SKIP = re.compile(r"^\s*skip(?:ping|ped)?\b.*", re.M | re.I)
ASSERTION = re.compile(r"^.*(?:panicked at|assertion failed|^FAIL:|^ERROR:|^error(?:\[.*?\])?:|"
                       r"^test .* \.\.\. FAILED|^.*(?:signal:|dyld:|not found|timed out)).*$", re.M)


def parse(output, *, allow_empty=False):
    """Require one complete unfiltered harness with matching case names and totals."""
    starts = re.findall(r"^running (\d+) tests?$", output, re.M)
    totals = TOTAL.findall(output)
    if len(starts) != 1 or len(totals) != 1:
        raise ValueError("Missing or repeated test header or footer")
    if output.index("running ") > output.index("test result:"):
        raise ValueError("Misordered test header or footer")
    status, passed, failed, ignored, measured, filtered, elapsed = totals[0]
    rows = [case for case, state in ROW.findall(output) if state == "ok"]
    if (status != "ok" or any(map(int, (failed, ignored, measured, filtered))) or SKIP.search(output)
            or int(passed) != len(rows) or len(ROW.findall(output)) != len(rows)
            or int(starts[0]) != len(rows) or (not rows and not allow_empty)):
        raise ValueError("Incomplete, skipped or unsuccessful test cases")
    return {"rows": sorted(rows), "seconds": float(elapsed)}


def compare(target, actual, expected):
    """Compare case identities including duplicates, independently of timing and order."""
    seen, wanted = Counter(actual["rows"]), Counter(expected["rows"])
    if seen != wanted:
        raise ValueError(f"{target} changed cases: missing {list((wanted - seen).items())[:3]}, "
                         f"unexpected {list((seen - wanted).items())[:3]}")


def suites(output):
    """Split Cargo's combined stdout/stderr by executable path."""
    headers = list(HEADER.finditer(output))
    for index, match in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(output)
        yield match[1], output[match.end():end]


def _complete_harnesses(text):
    starts = list(re.finditer(r"^running (\d+) tests?$", text, re.M))
    totals = list(TOTAL.finditer(text))
    if len(starts) != len(totals):
        return False
    end = 0
    for start, total in zip(starts, totals):
        if not end <= start.start() < total.start() or ROW.search(text, end, start.start()):
            return False
        cases = Counter(row[2] for row in ROW.finditer(text, start.end(), total.start()))
        expected = {"ok": int(total[2]), "FAILED": int(total[3]), "ignored": int(total[4])}
        if sum(expected.values()) != int(start[1]) or any(cases[k] != n for k, n in expected.items()):
            return False
        end = total.end()
    return not ROW.search(text, end)


def summarize(log, code, elapsed, *, previous=None, aggregate=False):
    """Keep process status, counts, skips and assertion locations separate."""
    text = Path(log).read_text(errors="replace")
    counts = TOTAL.findall(text)
    runtime_skips = len(SKIP.findall(text))
    skipped = sum(int(row[3]) for row in counts) + runtime_skips
    executed = sum(int(row[1]) for row in counts)
    diagnostics = dict.fromkeys(ASSERTION.findall(text))
    failures = sorted(diagnostics, key=lambda line: line.startswith("test ") and line.endswith("FAILED"))[:30]
    issues = []
    if not _complete_harnesses(text):
        issues.append("Incomplete libtest header, cases or footer")
    programs = []
    for target, output in suites(text):
        rows = TOTAL.findall(output)
        if len(rows) != 1:
            issues.append(f"{target}: missing or duplicate footer")
            continue
        _, passed, failed, ignored, _, _, seconds = rows[0]
        programs.append(dict(target=target, passed=int(passed), skipped=int(ignored),
                             failed=int(failed), seconds=float(seconds)))
    runs = re.findall(r"^Ran (\d+) tests? in ", text, re.M)
    for count in runs:
        executed += int(count)
    python_skips = sum(map(int, re.findall(r"^OK \(.*?skipped=(\d+)", text, re.M)))
    skipped += python_skips
    executed = max(0, executed - python_skips - runtime_skips)
    if runs and len(runs) != len(re.findall(r"^OK(?: \(.+\))?$", text, re.M)):
        issues.append("Missing successful unittest footer")
    if any(int(count) == 0 for count in runs):
        issues.append("Empty unittest run")
    if any(int(row[2]) or int(row[4]) or int(row[5]) for row in counts):
        issues.append("Failed, measured or filtered libtest cases")
    summaries = re.findall(r"^Fluxen tests: (\d+) passed, (\d+) skipped$", text, re.M)
    if summaries:
        if aggregate and len(summaries) == 1 and not (skipped or counts or runs):
            executed, skipped = map(int, summaries[0])
        else:
            issues.append("Unexpected or conflicting aggregate results")
    if code == 124:
        classification = "timeout"
    elif code < 0 or code in (130, 143):
        classification = "interrupted"
    elif code or any(row[0] == "FAILED" for row in counts) or re.search(r"^FAILED\b", text, re.M):
        classification = "failed"
    elif skipped:
        classification = "skipped"
    elif not executed or issues:
        classification = "incomplete"
    else:
        classification = "passed"
    hints = []
    if re.search(r"dyld:|Library not loaded|shared object file|DLL", text):
        hints.append("Inspect runtime dependencies and loader search paths")
    if "panicked at" in text:
        hints.append("Probe the failing target with RUST_BACKTRACE=full")
    if "adapter" in text.lower() and classification != "passed":
        hints.append("Check adapter availability and the selected backend")
    result = dict(classification=classification, executed=executed, skipped=skipped, exit=code,
                  elapsed_seconds=elapsed, failures=failures, programs=programs, hints=hints,
                  issues=issues, log=str(log))
    if previous is not None:
        before = set(previous["failures"])
        result["new_failures"] = sorted(set(failures) - before)
        result["recurring_failures"] = sorted(set(failures) & before)
    return result


def require_complete(command):
    """Stream a bounded caller's test command and reject missing or skipped coverage."""
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as directory:
        log = Path(directory) / "tests.log"
        with log.open("wb") as stream, subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as child:
            for line in child.stdout:
                stream.write(line)
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
        if child.returncode:
            return child.returncode
        summary = summarize(log, 0, time.monotonic() - start)
        if summary["classification"] != "passed":
            print("Required test coverage:", summary["classification"], file=sys.stderr)
            return 1
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["--require-complete"]:
        if len(sys.argv) < 3:
            parser.error("--require-complete needs a test command")
        return require_complete(sys.argv[2:])
    parser.add_argument("log", type=Path)
    parser.add_argument("--exit", type=int, required=True)
    parser.add_argument("--elapsed", type=float, required=True)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    previous = json.loads(args.previous.read_text()) if args.previous else None
    result = summarize(args.log, args.exit, args.elapsed, previous=previous)
    print(json.dumps(result, indent=2))
    return args.exit or int(result["classification"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
