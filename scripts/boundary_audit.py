#!/usr/bin/env python3
"""Audit Fluxen package boundaries, product identity and resource ceilings."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ".agents/boundaries.json"
ROLES = {"facade", "application", "neutral", "backend", "adapter"}
BACKENDS = {"wgpu", "metal", "metal-rs", "objc2-metal", "ash", "vulkano", "glow"}
INTERNAL_IMPORT = re.compile(r"\bfluxen_\w+\b|\bfluxen-[\w-]+\s*=")
ARTIFACT_LEAK = re.compile(rb"motionforge(?!\.[a-z0-9_-]|_require_[a-z0-9_])", re.I)
FENCE = re.compile(r"(?ms)^[ \t]*\x60\x60\x60[^\n]*\n(.*?)^[ \t]*\x60\x60\x60")


def cargo_metadata(root):
    """Read declared workspace edges across targets without building or fetching."""
    result = subprocess.run(
        [os.environ.get("CARGO", "cargo"), "metadata", "--no-deps", "--format-version", "1", "--offline"],
        cwd=root, capture_output=True, text=True, timeout=30,
    )
    if result.returncode:
        raise ValueError(f"cargo metadata failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def workspace(metadata, policy, errors):
    members = set(metadata["workspace_members"])
    packages = {p["name"]: p for p in metadata["packages"] if p["id"] in members}
    roles = policy["packages"]
    if len(packages) != len(members) or not packages:
        raise ValueError("empty or ambiguous workspace membership")
    if (roles.get("fluxen") != "facade" or list(roles.values()).count("facade") != 1
            or set(roles.values()) - ROLES):
        raise ValueError("invalid package roles")
    for name in sorted(set(packages) ^ set(roles)):
        errors.append(f"{name}: workspace membership differs from policy")
    graph = {name: set() for name in packages}
    commands = set()
    for name, package in sorted(packages.items()):
        role = roles.get(name)
        if package["repository"] != policy["repository"]:
            errors.append(f"{name}: unexpected repository identity")
        for target in package["targets"]:
            if "lib" in target["kind"] and target["name"] != name.replace("-", "_"):
                errors.append(f"{name}: unexpected library name {target['name']}")
            if name == "fluxen-cli" and "bin" in target["kind"]:
                commands.add(target["name"])
        for dependency in package["dependencies"]:
            dep = dependency["name"]
            if dep in packages and dependency.get("kind") != "dev":
                graph[name].add(dep)
            if role == "application" and (dep.startswith("fluxen-") or dep in BACKENDS):
                errors.append(f"{name} -> {dep}: use the fluxen facade")
            if role == "neutral" and (dep in BACKENDS or roles.get(dep) in {"backend", "facade"}):
                errors.append(f"{name} -> {dep}: concrete backend in neutral package")
    if commands != set(policy["executables"]):
        errors.append("fluxen-cli: executable names differ from policy")
    return packages, graph


def measure_graph(graph, roles, errors, selected):
    """Measure production dependency closure, longest paths and consumer cost."""
    closures = {}

    def visit(name, stack=()):
        if name in closures:
            return closures[name]
        if name in stack:
            raise ValueError("dependency cycle: " + " -> ".join((*stack, name)))
        closure = {name}
        chain = (name,)
        for dep in sorted(graph[name]):
            children, tail = visit(dep, (*stack, name))
            closure.update(children)
            if len(tail) + 1 > len(chain):
                chain = (name, *tail)
        closures[name] = closure, chain
        return closures[name]

    if selected and selected not in graph:
        raise ValueError(f"unknown package: {selected}")
    for name in sorted(graph):
        visit(name)
    metrics = {"edges": sum(map(len, graph.values())), "max_depth": 0, "max_cost": 0}
    for name, (closure, chain) in sorted(closures.items()):
        reach = sum(name in other for other, _ in closures.values())
        cost = len(closure) * reach
        metrics["max_cost"] = max(metrics["max_cost"], cost)
        metrics["max_depth"] = max(metrics["max_depth"], len(chain) - 1)
        if roles.get(name) == "neutral":
            for dep in sorted(closure):
                if roles.get(dep) in {"backend", "facade"} and dep not in graph[name]:
                    errors.append(f"{name} -> {dep}: transitive boundary violation")
        if not selected or name == selected:
            print(f"{name}: weight={len(closure)} reach={reach} cost={cost}")
            print("  longest: " + " -> ".join(chain))
            print("  dependencies: " + ", ".join(sorted(closure - {name})))
    return metrics


def source_metrics(root, packages, roles, errors):
    """Count legacy tokens by owner and inspect application imports and snippets."""
    metrics = {}
    for name, package in sorted(packages.items()):
        folder = Path(package["manifest_path"]).parent
        folder.relative_to(root)
        counts = {}
        sources = [folder / "Cargo.toml", *sorted(folder.rglob("*.rs"))]
        for path in sources:
            relative = path.relative_to(root)
            if "target" in relative.parts:
                continue
            text = path.read_text(encoding="utf-8")
            count = text.lower().count("motionforge")
            if count:
                counts[relative] = count
            consumer = roles.get(name) == "application" or (
                name == "fluxen" and "tests" in path.relative_to(folder).parts
            )
            if consumer and path.suffix == ".rs" and INTERNAL_IMPORT.search(text):
                errors.append(f"{relative}: internal crate reference in consumer")
        metrics[f"legacy:{name}"] = sum(counts.values())
        for path, count in sorted(counts.items(), key=lambda item: -item[1])[:3]:
            print(f"  {path}: {count} legacy tokens")
    for path in [root / "README.md", *sorted((root / "docs").rglob("*.md")),
                 *sorted((root / "crates/fluxen").rglob("*.md"))]:
        for block in FENCE.findall(path.read_text(encoding="utf-8")):
            if INTERNAL_IMPORT.search(block):
                errors.append(f"{path.relative_to(root)}: internal crate in code block")
    return metrics


def artifact_contents(path):
    """Yield release files or ZIP members without extracting them to disk."""
    if path.is_dir():
        for item in sorted(path.rglob("*")):
            if item.is_file():
                yield from artifact_contents(item)
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                if not member.is_dir():
                    yield f"{path}:{member.filename}", archive.read(member)
    else:
        yield str(path), path.read_bytes()


def check_resources(root, artifacts, errors):
    """Check required release assets and optional supplied artifact bytes."""
    logo = root / "assets/logo.jpg"
    if not logo.is_file() or not logo.read_bytes().startswith(b"\xff\xd8\xff"):
        errors.append("assets/logo.jpg: missing or invalid JPEG signature")
    readme = (root / "README.md").read_text(encoding="utf-8")
    if "# Fluxen" not in readme or "assets/logo.jpg" not in readme:
        errors.append("README.md: missing Fluxen heading or logo reference")
    makefile = (root / "Makefile").read_text(encoding="utf-8")
    recipe = re.search(r"^test-gpu-required:.*\n((?:\t.*\n?)+)", makefile, re.M)
    if not recipe or not re.search(r"\bMOTIONFORGE_REQUIRE_GPU=1\b.*\btest\b", recipe[1]):
        errors.append("Makefile: missing MOTIONFORGE_REQUIRE_GPU=1 test recipe")
    for path in artifacts:
        found = False
        for member, data in artifact_contents(path):
            found = found or bool(data)
            if ARTIFACT_LEAK.search(data) or ARTIFACT_LEAK.search(data.replace(b"\0", b"")):
                errors.append(f"{member}: unexpected legacy identity")
        if not found:
            errors.append(f"{path}: empty artifact")
    return {"logo_bytes": logo.stat().st_size if logo.is_file() else 0}


def compare(metrics, limits, errors):
    for key in sorted(set(limits) | set(metrics)):
        if key not in metrics or type(limits.get(key)) is not int or limits[key] < 0:
            errors.append(f"{key}: missing, stale or invalid baseline")
            continue
        value = metrics[key]
        print(f"{key}: {value} (baseline {limits[key]})")
        if value > limits[key]:
            errors.append(f"{key}: {value} exceeds baseline {limits[key]}")


def main(argv=None, *, root=ROOT):
    """Report workspace structure, check the ratchet or explicitly refresh it."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--package", help="limit graph details to one package")
    parser.add_argument("--artifact", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    errors = []
    try:
        baseline = root / BASELINE
        policy = json.loads(baseline.read_text(encoding="utf-8"))
        if policy["version"] != 1 or not isinstance(policy["limits"], dict):
            raise ValueError("invalid boundary baseline")
        packages, graph = workspace(cargo_metadata(root), policy, errors)
        roles = policy["packages"]
        metrics = measure_graph(graph, roles, errors, args.package)
        metrics.update(source_metrics(root, packages, roles, errors))
        metrics.update(check_resources(root, args.artifact, errors))
        if args.check:
            compare(metrics, policy["limits"], errors)
        else:
            for key, value in sorted(metrics.items()):
                print(f"{key}: {value}")
        if errors:
            print("\n".join(errors), file=sys.stderr)
            return 1
        if args.update_baseline:
            policy["limits"] = metrics
            with tempfile.NamedTemporaryFile(dir=baseline.parent, delete=False) as output:
                output.write((json.dumps(policy, indent=2, sort_keys=True) + "\n").encode())
            Path(output.name).replace(baseline)
            print(f"Updated {BASELINE}")
        return 0
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError,
            zipfile.BadZipFile, RuntimeError) as error:
        for issue in errors:
            print(issue, file=sys.stderr)
        print(f"boundary audit: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
