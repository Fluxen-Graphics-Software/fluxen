#!/usr/bin/env python3
"""Check Fluxen's serial Make gates and the agent contracts that select them."""

import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
GATES = ("ci-wiring", "architecture-check", "boundary-check", "fmt-check", "lint",
         "test", "test-workflow-tools", "examples-quality", "check-external-consumer")
CHECKS = {
    "ci-wiring": "ci_check", "architecture-check": "architecture_map",
    "boundary-check": "boundary_audit", "review-lint": "review_lint",
    "test-plan": "test_plan", "test-affected": "test_plan", "test-fast": "test_plan",
    "test-full": "test_plan", "test-inventory": "test_inventory",
    "test-budget": "test_budget", "test-probe": "test_budget", "test-timings": "test_budget",
}


FLAGS = {
    "boundary-check": " --check", "test-affected": " --run", "test-fast": " --run --fast",
    "test-full": " --run --full", "test-probe": " --last-failures", "test-timings": " --timings",
    "review-lint": " $(REVIEW_FLAGS) $(if $(REVIEW_FILES),$(REVIEW_FILES),"
                   "$(if $(filter --files-from=-,$(REVIEW_FLAGS)),,--working-copy))",
}


def _recipe(source, target):
    matches = re.findall(rf"^{re.escape(target)}:[ \t]*(?:#.*)?\n((?:\t[^\n]*\n?)+)", source, re.M)
    if len(matches) != 1:
        raise ValueError(f"Expected one explicit {target} recipe without parallel prerequisites")
    return matches[0].strip()


def check(source):
    """Reject missing, concurrent, unbounded and ignored mandatory gates."""
    if _recipe(source, "ci").splitlines() != [
            ("" if i == 0 else "\t") + "$(MAKE) " + gate for i, gate in enumerate(GATES)]:
        raise ValueError("CI must call each gate serially and propagate its exit status")
    if _recipe(source, "test-ci") != "$(MAKE) ci":
        raise ValueError("test-ci must use the complete CI recipe")
    if not re.search(r"^BOUNDED_COMMAND = \$\(PYTHON\) scripts/run_with_timeout\.py "
                     r"--timeout-seconds \$\(COMMAND_TIMEOUT_SECONDS\) --$", source, re.M):
        raise ValueError("Missing bounded command supervisor")
    for gate, script in CHECKS.items():
        expected = f"$(BOUNDED_COMMAND) $(PYTHON) -B scripts/{script}.py"
        if _recipe(source, gate) != expected + FLAGS.get(gate, ""):
            raise ValueError(f"Check the bounded entry point for {gate}")
    required = {
        "test": ("scripts/run_with_timeout.py", "test --workspace --all-targets", "--exclude fluxen-examples", "--show-output"),
        "test-gpu-required": ("scripts/run_with_timeout.py", "MOTIONFORGE_REQUIRE_GPU=1", "--require-complete", "--test-threads=1", "--show-output"),
        "test-workflow-tools": ("$(BOUNDED_COMMAND)", "unittest discover -s tests/scripts", "test_*.py"),
        "lint": ("$(BOUNDED_COMMAND) $(CARGO) clippy", "--all-targets", "-D warnings"),
        "fmt-check": ("$(BOUNDED_COMMAND)", "fmt --all -- --check"),
        "examples-quality": ("scripts/run_with_timeout.py", "verify-examples", "MOTIONFORGE_REQUIRE_GPU=1"),
        "check-external-consumer": ("$(BOUNDED_COMMAND)", "scripts/check-external-consumer.sh"),
        "test-affected": ("--run",), "test-probe": ("--last-failures",),
    }
    for gate, tokens in required.items():
        recipe = _recipe(source, gate)
        if any(token not in recipe for token in tokens) or "||" in recipe or recipe.startswith("-"):
            raise ValueError(f"Incomplete or suppressed {gate} recipe")


def check_agents(root):
    """Verify local role discovery, skill links and the shared assistant entry point."""
    agents = root / ".agents"
    entry = root / "AGENTS.md"
    claude = root / "CLAUDE.md"
    if claude.resolve() != entry and claude.read_text().strip() != "@AGENTS.md":
        raise ValueError("CLAUDE.md must load the common agent instructions")
    text = entry.read_text()
    for name in ("general", "bugfix", "feature", "optimization"):
        route = agents / "pipelines" / name
        roles = {p.stem for p in (route / "roles").glob("*.md")}
        profiles = json.loads((route / "models.json").read_text())
        if set(profiles) != roles or not {"coordinator", "validator", "visual-validator"} <= roles:
            raise ValueError(f"Incomplete role map for {name}")
        if f".agents/pipelines/{name}/workflow.md" not in text:
            raise ValueError(f"Unreachable pipeline {name}")
    for path in (agents / "skills").glob("*/SKILL.md"):
        if path.relative_to(root).as_posix() not in text:
            raise ValueError(f"Missing skill trigger in AGENTS.md for {path.parent.name}")
    for doc in (entry, root / "AI-ENVIRONMENT.md", root / "docs/architecture-map.md", *agents.rglob("*.md")):
        body = doc.read_text()
        for link in re.findall(r"\]\(([^ )\n]+)\)", body):
            path, _, anchor = link.partition("#")
            if "://" in link or "<" in link:
                continue
            target = doc.parent / path if path else doc
            if not target.is_file():
                raise ValueError(f"{doc}: broken local link {link}")
            if anchor and target.suffix == ".md" and not re.fullmatch(r"L\d+(-L?\d+)?", anchor):
                titles = re.findall(r"^#+ (.+)$", target.read_text(), re.M)
                if anchor not in {re.sub(r"[^\w -]", "", t.lower()).replace(" ", "-") for t in titles}:
                    raise ValueError(f"{doc}: missing heading {link}")


if __name__ == "__main__":
    try:
        check((ROOT / "Makefile").read_text())
        check_agents(ROOT)
    except (OSError, ValueError) as error:
        sys.exit(f"CI wiring error: {error}")
    print("Verified serial CI gates, role maps and local agent references.")
