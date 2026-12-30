#!/usr/bin/env python3
"""Validate and record accepted agent handoffs in a MotionForge task audit."""

import argparse
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


HANDOFF_PATH = re.compile(r"handoffs/[a-z0-9][a-z0-9_-]*/w[0-9]+/r[0-9]+/handoff\.json")
COMMON_STATUSES = ("complete", "partial", "blocked")
PIPELINE_STATUSES = {
    "general": ("answered", "no-findings", "implemented", "reviewed", "verified"),
    "bugfix": ("reproduced", "red", "implemented", "green", "reviewed", "verified"),
    "feature": ("implemented", "reviewed", "verified"),
    "optimization": (
        "discovered", "no-findings", "reviewed", "baselined", "implemented",
        "verified", "rejected", "reverted", "inconclusive", "awaiting-user-profile",
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        require(key not in fields, f"Duplicate JSON field: {key}")
        fields[key] = value
    return fields


def invalid_number(value):
    raise ValueError(f"Invalid JSON number: {value}")


def read_object(path):
    data = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=unique_fields,
        parse_constant=invalid_number,
    )
    require(isinstance(data, dict), f"Expected a JSON object in {path}")
    return data


def read_entries(path, task_id):
    data = read_object(path)
    require(type(data.get("version")) is int and data["version"] == 1,
            f"Expected version 1 in {path}")
    require(data.get("task_id") == task_id, f"Wrong task in {path}")
    require(isinstance(data.get("entries"), list) and data["entries"],
            f"Missing entries in {path}")
    return data["entries"]


def evidence_file(root, name):
    require(isinstance(name, str) and name and "\\" not in name,
            "Expected a relative evidence path")
    relative = Path(name)
    path = root / relative
    require(
        not relative.is_absolute()
        and ".." not in relative.parts
        and relative.as_posix() == name
        and path.resolve() == path,
        f"Unsafe evidence path: {name}",
    )
    require(path.is_file() and path.stat().st_size, f"Missing or empty evidence: {name}")
    return path


def check_candidate_file(root, entry):
    if "candidateFile" not in entry:
        return

    require(root.name == "optimization", "candidateFile is only valid in optimization")
    path = evidence_file(root, entry["candidateFile"])
    data = read_object(path)
    require(path.suffix == ".json" and type(data.get("version")) is int and data["version"] == 1,
            f"Expected a version 1 candidate JSON file: {path}")
    candidates = data.get("candidates")
    require(isinstance(candidates, list), f"Missing candidates in {path}")
    ids = set()
    for candidate in candidates:
        work_id = candidate.get("id") if isinstance(candidate, dict) else None
        require(isinstance(work_id, str) and work_id and not any(c.isspace() for c in work_id),
                f"Invalid candidate ID in {path}")
        require(work_id not in ids, f"Duplicate candidate ID in {path}: {work_id}")
        ids.add(work_id)
    if entry["status"] == "no-findings":
        require(not ids, f"Expected an empty candidate file for no findings: {path}")
    else:
        require(entry["id"] in ids, f"Candidate ID {entry['id']} is missing from {path}")


def submission_entries(root, task_id, name):
    require(isinstance(name, str) and HANDOFF_PATH.fullmatch(name), "Invalid handoff path")
    manifest = evidence_file(root, name)
    seen = set()
    for entry in read_entries(manifest, task_id):
        require(isinstance(entry, dict) and "handoff" not in entry,
                f"Expected an unindexed entry in {name}")
        work_id = entry.get("id")
        require(isinstance(work_id, str) and work_id and not any(c.isspace() for c in work_id),
                f"Expected a nonempty work ID without whitespace in {name}")
        require(work_id not in seen, f"Duplicate ID in {name}: {work_id}")
        seen.add(work_id)

        require(entry.get("status") in COMMON_STATUSES + PIPELINE_STATUSES[root.name],
                f"Invalid status for {work_id} in {root.name}")
        require(isinstance(entry.get("evidence"), list), f"Missing evidence for {work_id}")
        files = [evidence_file(root, reference) for reference in entry["evidence"]]
        require(any(path.parent == manifest.parent and path.suffix == ".md" for path in files),
                f"Missing local Markdown report for {work_id}")

        require("decision" in entry and "decisionFile" in entry,
                f"Missing decision fields for {work_id}")
        decision, source = entry["decision"], entry["decisionFile"]
        if decision is not None or source is not None:
            require(isinstance(decision, str) and decision.strip()
                    and evidence_file(root, source).suffix == ".md",
                    f"Invalid decision for {work_id}")

        check_candidate_file(root, entry)
        yield dict(entry, handoff=name)


def replace_index(index, task_id, entries):
    data = {"version": 1, "task_id": task_id, "entries": entries}
    output = NamedTemporaryFile("w", dir=index.parent, encoding="utf-8", delete=False)
    temporary = Path(output.name)
    try:
        with output:
            json.dump(data, output, ensure_ascii=False, allow_nan=False, indent=2)
            output.write("\n")
        temporary.replace(index)
    finally:
        temporary.unlink(missing_ok=True)


def check_latest_statuses(entries, expectations, pipeline):
    latest = {entry["id"]: entry["status"] for entry in entries}
    for expectation in expectations:
        work_id, separator, status = expectation.rpartition("=")
        require(work_id and separator and status in COMMON_STATUSES + PIPELINE_STATUSES[pipeline],
                f"Expected WORK_ID=STATUS for {pipeline}: {expectation}")
        require(work_id in latest, f"No accepted entry for {work_id}")
        require(latest[work_id] == status,
                f"Expected {work_id}={status}, latest accepted status is {latest[work_id]}")


def verify(audit, record=None, expectations=()):
    """Revalidate history and append a submission or an ordered wave atomically."""
    root = Path(audit).absolute()
    require(root.parent.parent.name == ".planning" and root.name in PIPELINE_STATUSES
            and root.resolve() == root and root.is_dir(),
            "Use the original .planning/<task-key>/<pipeline> directory")
    task_id = read_object(evidence_file(root, "task.json")).get("task_id")
    require(isinstance(task_id, str) and task_id.strip(), "Missing task_id in task.json")
    index = root / "INDEX.json"
    require(not index.is_symlink(), "Index must not be a symlink")
    entries = read_entries(index, task_id) if index.exists() else []
    accepted = {}
    for entry in entries:
        require(isinstance(entry, dict) and isinstance(entry.get("handoff"), str),
                "Expected an indexed handoff")
        accepted.setdefault(entry["handoff"], None)

    expected = [
        entry
        for name in accepted
        for entry in submission_entries(root, task_id, name)
    ]
    require(entries == expected, "Index differs from accepted handoffs")
    records = [record] if isinstance(record, str) else record or []
    new_submissions = [name for name in dict.fromkeys(records) if name not in accepted]
    for name in new_submissions:
        entries.extend(submission_entries(root, task_id, name))

    check_latest_statuses(entries, expectations, root.name)
    require(entries, "No accepted handoffs")
    if new_submissions:
        replace_index(index, task_id, entries)
    return len(entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--record", action="append", help="Relative handoff path in acceptance order (repeatable)")
    parser.add_argument("--expect", action="append", default=[], metavar="WORK_ID=STATUS",
                        help="Require a latest accepted work status (repeatable)")
    args = parser.parse_args()
    try:
        print(f"Verified {verify(args.audit, args.record, args.expect)} indexed entries")
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Invalid handoff: {error}\n")
