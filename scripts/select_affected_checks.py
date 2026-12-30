#!/usr/bin/env python3
"""Suggest a conservative local Cargo impact scope without running tests."""

import argparse
import json
import subprocess
import sys
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parent.parent
TOOL_TESTS = {
    "scripts/build_cli_bundle.py": "tests/scripts/test_build_cli_bundle.py",
    "scripts/compare_measurements.py": "tests/scripts/test_compare_measurements.py",
    "scripts/index_handoffs.py": "tests/scripts/test_index_handoffs.py",
    "scripts/run_with_timeout.py": "tests/scripts/test_run_with_timeout.py",
    "scripts/select_affected_checks.py": "tests/scripts/test_select_affected_checks.py",
    "scripts/validate_task_contract.py": "tests/scripts/test_validate_task_contract.py",
}
GLOBAL_INPUTS = {
    "Cargo.toml", "Cargo.lock", "Makefile", "rust-toolchain.toml", "rust-toolchain",
    "flake.nix", "flake.lock", "rustfmt.toml", ".gitignore",
}


def parse_status(data):
    """Parse NUL-delimited `sl status` records, preserving spaces and deletions."""
    paths = []
    for record in data.split(b"\0"):
        if not record:
            continue
        if len(record) < 3 or record[1:2] != b" " or record[:1] not in b"MAR!?":
            raise ValueError("unexpected Sapling status record")
        paths.append(record[2:].decode("utf-8", "surrogateescape"))
    return paths


def normalize_path(path, root):
    """Return a workspace-relative path, including for missing/deleted files."""
    root = Path(root).resolve()
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    try:
        relative = path.resolve(strict=False).relative_to(root)
    except ValueError as error:
        raise ValueError("path is outside the workspace: " + str(path)) from error
    return relative.as_posix()


def plan(metadata, changed_paths):
    """Compute a conservative package-level impact, never a complete test oracle."""
    root = Path(metadata["workspace_root"]).resolve()
    members = set(metadata.get("workspace_members", []))
    packages = [p for p in metadata["packages"] if not members or p["id"] in members]
    locations = {Path(p["manifest_path"]).resolve().parent: p for p in packages}
    by_name = {p["name"]: p for p in packages}
    if len(by_name) != len(packages):
        raise ValueError("workspace packages have ambiguous names")
    reverse = {name: set() for name in by_name}
    for pkg in packages:
        for dep in pkg["dependencies"]:
            dep_path = dep.get("path")
            local = locations.get(Path(dep_path).resolve()) if dep_path else None
            if local:
                reverse[local["name"]].add(pkg["name"])

    paths = sorted({normalize_path(path, root) for path in changed_paths})
    direct, runtime_roots, docs_packages = set(), set(), set()
    targets, package_wide, unmapped, tooling_tests = {}, set(), [], set()
    workspace_wide = False
    manual_review = bool(paths)
    for path in paths:
        pure = PurePosixPath(path)
        absolute = root / path
        owner = next(
            (locations[parent] for parent in (absolute, *absolute.parents) if parent in locations),
            None,
        )
        if owner:
            relative_to_package = absolute.relative_to(Path(owner["manifest_path"]).resolve().parent).as_posix()
            documentation_location = (
                relative_to_package == "README.md" or relative_to_package.startswith("docs/")
            )
        else:
            documentation_location = path.startswith(("docs/", ".agents/")) or len(pure.parts) == 1
        is_docs = pure.suffix.lower() in {".md", ".rst"} and documentation_location
        if is_docs:
            manual_review = True
            if owner:
                docs_packages.add(owner["name"])
            continue
        if path in TOOL_TESTS:
            tooling_tests.add(TOOL_TESTS[path])
            manual_review = True
            continue
        if path.startswith("tests/scripts/") and pure.name.startswith("test_") and pure.suffix == ".py":
            tooling_tests.add(path)
            manual_review = True
            continue
        if path in GLOBAL_INPUTS or path.startswith((".cargo/", "scripts/")):
            workspace_wide = manual_review = True
            unmapped.append(path)
            continue
        if not owner:
            workspace_wide = manual_review = True
            unmapped.append(path)
            continue
        name = owner["name"]
        direct.add(name)
        rel = absolute.relative_to(Path(owner["manifest_path"]).resolve().parent).as_posix()
        if rel.startswith("tests/"):
            manual_review = True
            matches = [
                target["name"] for target in owner["targets"]
                if "test" in target["kind"] and Path(target["src_path"]).resolve() == absolute
            ]
            if matches:
                targets.setdefault(name, set()).update(matches)
            else:
                package_wide.add(name)
                manual_review = True
        else:
            runtime_roots.add(name)
            package_wide.add(name)
            if rel in {"Cargo.toml", "build.rs"} or path.endswith((".wgsl", ".metal", ".cpp", ".h")):
                manual_review = True
    for name in package_wide:
        targets.pop(name, None)
    dependents = set()
    pending = list(runtime_roots)
    while pending:
        for name in reverse[pending.pop()]:
            if name not in dependents and name not in runtime_roots:
                dependents.add(name)
                pending.append(name)
    for name in dependents:
        targets.pop(name, None)
    if workspace_wide:
        scope = "workspace"
        affected = set(by_name)
        targets.clear()
    elif direct:
        scope = "targeted"
        affected = direct | dependents | docs_packages
    elif tooling_tests:
        scope = "tooling"
        affected = docs_packages
    elif paths:
        scope = "docs"
        affected = docs_packages
    else:
        scope = "none"
        affected = set()
    return {
        "scope": scope,
        "paths": paths,
        "direct_packages": sorted(direct),
        "dependent_packages": sorted(dependents - direct),
        "affected_packages": sorted(affected),
        "test_targets": {name: sorted(items) for name, items in sorted(targets.items())},
        "unmapped_paths": sorted(unmapped),
        "tooling_tests": sorted(tooling_tests),
        "manual_review": manual_review,
        "note": (
            "Candidates only: test targets may share helpers and fixtures. Review feature and "
            "target gates, include_str!/generated inputs, shaders, native code, GPU/IO/visual "
            "boundaries, unrelated working-copy edits, and prior evidence; Cargo metadata "
            "cannot prove test coverage."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--path", action="append", help="Task-owned changed path; repeat as needed"
    )
    selection.add_argument(
        "--working-copy", action="store_true",
        help="Use all changed paths from sl status, including unrelated local work",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable output")
    args = parser.parse_args()
    try:
        changed = args.path
        if args.working_copy:
            status = subprocess.run(
                ["sl", "status", "-0", "--root-relative"], cwd=ROOT,
                capture_output=True, check=True, timeout=90,
            )
            changed = parse_status(status.stdout)
        metadata_result = subprocess.run(
            ["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=ROOT,
            capture_output=True, text=True, check=True, timeout=90,
        )
        metadata = json.loads(metadata_result.stdout)
        result = plan(metadata, changed)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
        print("impact selection failed: " + str(error), file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("Scope:", result["scope"])
        for key in ("direct_packages", "dependent_packages", "affected_packages", "test_targets", "tooling_tests", "unmapped_paths"):
            print(key.replace("_", " ").capitalize() + ":", json.dumps(result[key], ensure_ascii=False))
        print("Manual review required:", "yes" if result["manual_review"] else "check semantic and feature coverage")
        print(result["note"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
