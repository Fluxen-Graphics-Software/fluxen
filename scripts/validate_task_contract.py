#!/usr/bin/env python3
"""Validate structure and evidence references in a MotionForge task contract."""

import argparse
import json
import math
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
TIERS = {"T0": 0, "T1": 1, "T2": 2, "T3": 3}
STATUSES = {"planned", "passed", "failed", "skipped", "not_applicable"}
DECISIONS = {"in_progress", "complete", "blocked"}
BASE_GATES = {
    "T0": {"scope_review", "relevant_checks"},
    "T1": {"scope_review", "relevant_checks", "focused_tests", "diff_review"},
    "T2": {
        "scope_review",
        "relevant_checks",
        "focused_tests",
        "diff_review",
        "architecture_or_contract",
        "risk_specific_validation",
    },
    "T3": {
        "scope_review",
        "relevant_checks",
        "focused_tests",
        "diff_review",
        "architecture_or_contract",
        "risk_specific_validation",
        "performance_evidence",
    },
}
FLAG_GATES = {
    "behavior": set(),
    "numerical": {"numerical_register", "independent_oracle"},
    "scientific": {"numerical_register", "independent_oracle"},
    "public_api": {"facade_integration"},
    "gpu": {"gpu_execution"},
    "shader": {"gpu_execution"},
    "visual": {"example_quality", "visual_oracle"},
    "io": {"io_round_trip"},
    "temporal": {"temporal_state_tests"},
    "performance": {"performance_benchmark", "output_parity"},
    "release": {"release_evidence"},
    "architecture": {"architecture_decision"},
    "cross_crate": {"architecture_decision"},
}
BOUNDARIES = {"none", "RenderGraph", "GraphSession", "domain_facade", "host_adapter"}
MARKDOWN_LINK = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
LINE_FRAGMENT = re.compile(r"L(\d+)(?:-L?(\d+))?")


def fail(message: str) -> None:
    raise ValueError(message)


def is_inside_root(path: Path) -> bool:
    try:
        path.relative_to(ROOT)
    except ValueError:
        return False
    return True


def require_string(obj: dict, key: str, *, allow_empty: bool = False) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        fail(f"{key} must be a non-empty string")
    return value


def validate_register_links() -> None:
    register = ROOT / "docs/numerical-validation.md"
    source = register.read_text(encoding="utf-8")
    for target in MARKDOWN_LINK.findall(source):
        if target.startswith(("https://", "http://", "mailto:", "#")):
            continue
        path_text, separator, fragment = target.partition("#")
        if not path_text:
            continue
        referenced = (register.parent / path_text).resolve()
        if not is_inside_root(referenced) or not referenced.exists():
            fail(f"numerical register has a broken local link: {target}")
        if separator and fragment.startswith("L"):
            match = LINE_FRAGMENT.fullmatch(fragment)
            if not match:
                fail(f"numerical register has an invalid source line link: {target}")
            line_count = len(referenced.read_text(encoding="utf-8").splitlines())
            first = int(match.group(1))
            last = int(match.group(2) or first)
            if first < 1 or last < first or last > line_count:
                fail(f"numerical register has an out-of-range source line link: {target}")


def validate(contract_path: Path) -> list[str]:
    try:
        contract_path = contract_path.resolve(strict=True)
    except FileNotFoundError:
        fail(f"contract file does not exist: {contract_path}")
    if not is_inside_root(contract_path):
        fail("task contract must be inside the repository")
    validate_register_links()
    try:
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        fail(f"invalid UTF-8 JSON contract: {error}")
    if not isinstance(contract, dict):
        fail("contract root must be a JSON object")

    if contract.get("schema_version") != 1:
        fail("schema_version must be 1")
    task_id = require_string(contract, "task_id")
    if task_id == "replace-with-date-and-slug":
        fail("task_id still contains the template placeholder")
    tier = contract.get("risk_tier")
    if tier not in TIERS:
        fail("risk_tier must be T0, T1, T2, or T3")
    require_string(contract, "goal")

    for field in ("classification", "non_goals", "files_scope", "acceptance_criteria", "risk_flags"):
        value = contract.get(field)
        if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
            fail(f"{field} must be an array of non-empty strings")
    for field in ("classification", "files_scope", "acceptance_criteria"):
        if not contract[field]:
            fail(f"{field} must contain at least one item")

    flags = set(contract["risk_flags"])
    unknown_flags = flags - set(FLAG_GATES)
    if unknown_flags:
        fail(f"unknown risk_flags: {', '.join(sorted(unknown_flags))}")
    minimum_tier = 0
    if "behavior" in flags:
        minimum_tier = 1
    high_impact_flags = {
        "numerical",
        "scientific",
        "public_api",
        "gpu",
        "shader",
        "visual",
        "io",
        "temporal",
        "architecture",
        "cross_crate",
    }
    if flags & high_impact_flags:
        minimum_tier = 2
    if flags & {"performance", "release"}:
        minimum_tier = 3
    if TIERS[tier] < minimum_tier:
        fail(f"risk flags require at least T{minimum_tier}, got {tier}")

    boundary = contract.get("integration_boundary")
    if not isinstance(boundary, dict) or boundary.get("kind") not in BOUNDARIES:
        fail("integration_boundary.kind must be one of: " + ", ".join(sorted(BOUNDARIES)))
    require_string(boundary, "rationale")
    if "public_api" in flags and boundary["kind"] == "none":
        fail("public_api risk requires an application-facing integration boundary")

    decision = contract.get("decision")
    if decision not in DECISIONS:
        fail("decision must be in_progress, complete, or blocked")
    blocker = contract.get("blocker", "")
    if not isinstance(blocker, str):
        fail("blocker must be a string")
    if decision == "blocked" and not blocker.strip():
        fail("blocked decision requires a reproducible blocker")

    gates = contract.get("gates")
    if not isinstance(gates, list):
        fail("gates must be an array")
    by_id = {}
    for gate in gates:
        if not isinstance(gate, dict):
            fail("each gate must be an object")
        gate_id = require_string(gate, "id")
        if gate_id in by_id:
            fail(f"duplicate gate id: {gate_id}")
        by_id[gate_id] = gate
        if gate.get("status") not in STATUSES:
            fail(f"gate {gate_id}: invalid status")
        batch_id = require_string(gate, "batch_id")
        if any(character.isspace() for character in batch_id):
            fail(f"gate {gate_id}: batch_id must not contain whitespace")
        timeout_seconds = gate.get("timeout_seconds")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            fail(f"gate {gate_id}: timeout_seconds must be finite and greater than zero")
        require_string(gate, "command", allow_empty=True)
        result = gate.get("result", "")
        if not isinstance(result, str):
            fail(f"gate {gate_id}: result must be a string")
        if gate["status"] != "planned" and not result.strip():
            fail(f"gate {gate_id}: {gate['status']} requires a result summary")
        reason = gate.get("reason", "")
        if not isinstance(reason, str):
            fail(f"gate {gate_id}: reason must be a string")
        if gate["status"] in {"skipped", "not_applicable"} and not reason.strip():
            fail(f"gate {gate_id}: {gate['status']} requires a reason")
        evidence = gate.get("evidence")
        if not isinstance(evidence, list) or any(
            not isinstance(path, str) or not path.strip() for path in evidence
        ):
            fail(f"gate {gate_id}: evidence must be an array of paths")
        for evidence_path in evidence:
            resolved = (ROOT / evidence_path).resolve()
            if not is_inside_root(resolved) or not resolved.exists():
                fail(f"gate {gate_id}: evidence path does not exist inside repository: {evidence_path}")
        if gate["status"] in {"passed", "failed"} and not gate["command"].strip():
            fail(f"gate {gate_id}: {gate['status']} requires the exact command")
        if gate["status"] != "planned" and not evidence:
            fail(f"gate {gate_id}: {gate['status']} requires an evidence path")

    required = set(BASE_GATES[tier])
    for flag in flags:
        required.update(FLAG_GATES[flag])
    missing = required - set(by_id)
    if missing:
        fail("missing required gates: " + ", ".join(sorted(missing)))

    if decision == "complete":
        incomplete = [
            gate_id
            for gate_id in sorted(required)
            if by_id[gate_id]["status"] != "passed"
        ]
        if incomplete:
            fail("complete decision requires every applicable gate to pass: " + ", ".join(incomplete))
    return sorted(required)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path, help="path to the task contract JSON")
    args = parser.parse_args()
    try:
        required = validate(args.contract)
    except (OSError, ValueError) as error:
        print(f"task contract invalid: {error}", file=sys.stderr)
        return 1
    print(f"task contract valid: {args.contract} ({len(required)} required gates)")
    print("Note: structural validation does not prove command execution or evidence quality.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
