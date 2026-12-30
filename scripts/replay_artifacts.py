#!/usr/bin/env python3
"""Replay a calibrated region measurement against two trusted mforge builds."""

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .run_with_timeout import terminate
else:
    from run_with_timeout import terminate


CHECK_TIMEOUT = 15
SCENARIO_LIMIT = 4096
PROVENANCE_LIMIT = 4 * 1024 * 1024
REPORT_LIMIT = 512 * 1024
REPLAY_SOURCES = {
    "Cargo.toml", "Cargo.lock", "crates/cli/Cargo.toml", "crates/cli/main.rs",
    "crates/cli/scientific_cli.rs", "crates/fluxen/lib.rs", "crates/science/lib.rs",
}
HEADER = ("region_id,pixel_area,physical_area,centroid_x,centroid_y,"
          "min_x,min_y,max_x,max_y,perimeter,circularity").split(",")
CONTROL = [
    ["1", "1", "0.250000", "0.000000", "0.000000", "0", "0", "1", "1", "4.000000", "0.785398"],
    ["2", "1", "0.250000", "1.000000", "1.000000", "1", "1", "2", "2", "4.000000", "0.785398"],
]


def unique_fields(pairs):
    """Reject ambiguous JSON field names at every nesting level."""
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"Duplicate field: {key}")
        record[key] = value
    return record


def read_limited(path, limit):
    """Read a regular file within the given byte budget."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"File exceeds {limit} bytes: {path}")
    return data


def checked_bounds(values):
    """Validate a positive rectangle inside the 40 by 30 mask."""
    if not isinstance(values, list) or len(values) != 4 or any(type(v) is not int for v in values):
        raise ValueError("Expected four integer coordinates")
    x, y, width, height = values
    if min(x, y) < 0 or min(width, height) <= 0 or x + width > 40 or y + height > 30:
        raise ValueError("Rectangle outside the mask")
    return tuple(values)


@dataclass(frozen=True)
class Scenario:
    """Keep the supplied mask and independent position assertion separate."""

    bounds: tuple = (2, 3, 4, 4)
    expected_bounds: tuple = (2, 3, 4, 4)
    rotate: bool = False

    def record(self):
        """Return the portable versioned scenario."""
        return {"version": 1, "fixture": "calibrated_regions_v1", "bounds": list(self.bounds),
                "expected_bounds": list(self.expected_bounds), "rotate": self.rotate}

    def fingerprint(self):
        """Identify the scenario independently of JSON formatting."""
        return sha256(json.dumps(self.record(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_scenario(path):
    """Load a closed scenario before selecting either executable."""
    record = json.loads(read_limited(path, SCENARIO_LIMIT), object_pairs_hook=unique_fields)
    if (not isinstance(record, dict) or record.keys() != Scenario().record().keys()
            or type(record["version"]) is not int or record["version"] != 1
            or record["fixture"] != "calibrated_regions_v1" or type(record["rotate"]) is not bool):
        raise ValueError("Unsupported replay scenario")
    return Scenario(checked_bounds(record["bounds"]), checked_bounds(record["expected_bounds"]),
                    record["rotate"])


def digest(path):
    """Hash a regular file incrementally."""
    if not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    hasher = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def revision(source):
    """Read the checkout's complete Sapling revision."""
    return subprocess.run(
        ["sl", "log", "-r", ".", "-T", "{node}"], cwd=source, check=True,
        text=True, capture_output=True, timeout=CHECK_TIMEOUT,
    ).stdout.strip()


def verify_provenance(manifest, artifact_digest, source):
    """Compare a trusted build record with the selected artifact and checkout."""
    raw = read_limited(manifest, PROVENANCE_LIMIT)
    record = json.loads(raw, object_pairs_hook=unique_fields)
    if (not isinstance(record, dict) or set(record) != {"version", "artifact_sha256", "revision", "inputs"}
            or type(record["version"]) is not int or record["version"] != 1
            or record["artifact_sha256"] != artifact_digest):
        raise ValueError("Invalid build record or artifact digest")
    files = record["inputs"]
    if not isinstance(files, dict) or not REPLAY_SOURCES.issubset(files) or len(files) > 40000:
        raise ValueError("Missing or excessive build inputs")
    node = revision(source)
    if not re.fullmatch(r"[a-f0-9]{40}", node) or node != record["revision"]:
        raise ValueError("Source revision mismatch")
    for name, expected in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != name:
            raise ValueError(f"Invalid source path: {name}")
        path = (source / relative).resolve(strict=True)
        if not path.is_relative_to(source) or digest(path) != expected:
            raise ValueError(f"Source input mismatch: {name}")
    return {"revision": node, "input_count": len(files), "record_sha256": sha256(raw).hexdigest()}


@dataclass(frozen=True)
class Build:
    """Pin one trusted executable and its optional source record."""

    executable: Path
    expected_digest: str
    source: Path
    manifest: Path

    def verify(self):
        """Check identities before and after the paired run."""
        if not self.source.is_dir() or digest(self.executable) != self.expected_digest:
            raise ValueError("Invalid checkout or artifact digest")
        provenance = None
        if self.manifest:
            provenance = verify_provenance(self.manifest, self.expected_digest, self.source)
        return {"artifact_sha256": self.expected_digest, "source_provenance": provenance}


def run_regions(executable, width, height, samples):
    """Run one headless measurement in a fresh directory and reopen its CSV."""
    with TemporaryDirectory() as folder:
        root = Path(folder)
        mask, output = root / "mask.txt", root / "regions.csv"
        mask.write_text(samples, encoding="ascii")
        command = [str(executable), "scientific", "regions", "-i", str(mask),
                   "--width", str(width), "--height", str(height), "--connectivity", "4",
                   "--spacing-x-um", "0.5", "--spacing-y-um", "0.5", "-o", str(output)]
        with subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, start_new_session=True) as process:
            try:
                code = process.wait(timeout=CHECK_TIMEOUT)
            finally:
                terminate(process, 0)
        if code:
            raise ValueError(f"mforge scientific regions exited with {code}")
        if mask.read_bytes() != samples.encode("ascii"):
            raise ValueError("The mask changed during replay")
        report = read_limited(output, REPORT_LIMIT)
        rows = list(csv.reader(io.StringIO(report.decode("ascii")), strict=True))
        if not rows or rows[0] != HEADER or any(len(row) != len(HEADER) for row in rows[1:]):
            raise ValueError("Invalid region CSV schema")
        return rows[1:]


def measure(executable, scenario):
    """Check independent calibrated geometry, a diagonal control and a retry."""
    x, y, width, height = scenario.bounds
    pixels = [[int(x <= col < x + width and y <= row < y + height)
               for col in range(40)] for row in range(30)]
    ex, ey, ew, eh = scenario.expected_bounds
    if scenario.rotate:
        pixels = list(zip(*pixels[::-1]))
        ex, ey, ew, eh = 30 - ey - eh, ex, eh, ew
    mask = "\n".join(" ".join(map(str, row)) for row in pixels) + "\n"
    args = (executable, len(pixels[0]), len(pixels), mask)
    control = run_regions(executable, 2, 2, "1 0\n0 1\n")
    rows = run_regions(*args)
    retry = run_regions(*args)
    if len(rows) != 1 or rows[0][0] != "1":
        raise ValueError("Expected one region with ID 1")
    row = rows[0]
    bounds = list(map(int, row[5:9]))
    count = int(row[1])
    area, cx, cy = map(float, row[2:5])
    perimeter, circularity = map(float, row[9:])
    if not all(map(math.isfinite, (area, cx, cy, perimeter, circularity))):
        raise ValueError("Non-finite region measurement")
    expected_perimeter = 2 * (ew + eh)
    checks = {
        "control": control == CONTROL,
        "stable_retry": rows == retry,
        "sensor_position": bounds == [ex, ey, ex + ew, ey + eh],
        "centroid": [cx, cy] == [ex + (ew - 1) / 2, ey + (eh - 1) / 2],
        "pixel_area": count == ew * eh,
        "calibrated_area": area == ew * eh / 4,
        "perimeter": perimeter == expected_perimeter,
        "circularity": circularity == round(4 * math.pi * ew * eh / expected_perimeter ** 2, 6),
    }
    return {"checks": checks, "region": dict(zip(HEADER, row)), "control": control, "retry": retry}


def compare(baseline, candidate):
    """Require a baseline failure, stable controls and a fully corrected candidate."""
    before, after = baseline["checks"], candidate["checks"]
    if before.keys() != after.keys() or not all(
            checks.get(key) is True for checks in (before, after) for key in ("control", "stable_retry")):
        return "inconclusive"
    if all(before.values()):
        return "no_baseline_failure"
    if all(after.values()):
        return "verified_fix"
    if any(before[key] and not after[key] for key in before):
        return "inconclusive"
    return "reproduced"


def selected_builds(args):
    """Accept only a complete pair with distinct digests and symmetric provenance."""
    builds = {}
    for name in ("baseline", "candidate"):
        path = getattr(args, name)
        expected = getattr(args, name + "_sha256")
        source = getattr(args, name + "_source")
        manifest = getattr(args, name + "_build_record")
        if not path or not source or not expected or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            raise ValueError("Provide both artifacts, SHA-256 digests and source checkouts")
        builds[name] = Build(path.resolve(strict=True), expected.lower(), source.resolve(strict=True), manifest)
    if builds["baseline"].expected_digest == builds["candidate"].expected_digest:
        raise ValueError("Replay requires distinct artifacts")
    if bool(builds["baseline"].manifest) != bool(builds["candidate"].manifest):
        raise ValueError("Provide both build records or omit both")
    return builds


def main(argv=None):
    """Save a scenario or emit one paired replay result as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate"):
        parser.add_argument("--" + name, type=Path)
        parser.add_argument("--" + name + "-sha256")
        parser.add_argument("--" + name + "-source", type=Path)
        parser.add_argument("--" + name + "-build-record", type=Path)
    parser.add_argument("--scenario", type=Path)
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--write-scenario", type=Path)
    args = parser.parse_args(argv)
    evidence = {}
    try:
        if args.scenario and args.rotate:
            raise ValueError("Use either a saved scenario or --rotate")
        scenario = read_scenario(args.scenario) if args.scenario else Scenario(rotate=args.rotate)
        evidence.update(scenario=scenario.record(), scenario_sha256=scenario.fingerprint())
        requested = any(value is not None for key, value in vars(args).items()
                        if key.startswith(("baseline", "candidate")))
        builds = selected_builds(args) if requested else {}
        if args.write_scenario:
            with args.write_scenario.open("x", encoding="utf-8") as destination:
                json.dump(scenario.record(), destination, indent=2, sort_keys=True)
                destination.write("\n")
        if not builds:
            if not args.write_scenario:
                raise ValueError("Select two complete builds or save a scenario")
            evidence["state"] = "scenario_saved"
        else:
            identities = {name: build.verify() for name, build in builds.items()}
            for name, build in builds.items():
                evidence[name] = {**identities[name], **measure(build.executable, scenario)}
            for name, build in builds.items():
                if build.verify() != identities[name]:
                    raise ValueError(f"Build record changed during replay: {name}")
            evidence["state"] = compare(evidence["baseline"], evidence["candidate"])
            evidence["source_verified"] = bool(builds["baseline"].manifest)
    except (OSError, ValueError, subprocess.SubprocessError, csv.Error, RecursionError) as error:
        evidence.update(state="inconclusive", reason=str(error))
    print(json.dumps(evidence, indent=2))
    return 0 if evidence["state"] in ("scenario_saved", "verified_fix") else 1


if __name__ == "__main__":
    raise SystemExit(main())
