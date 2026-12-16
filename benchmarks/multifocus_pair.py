#!/usr/bin/env python3
"""Compare complete CLI Multifocus with independently registered OpenCV fusion."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

from categorical_matte_pair import (
    PARITY_RATIO, decode_png, distribution, png_color_chunks, process,
)
from lens_flare_pair import image_extent

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples/multifocus"
REQUIRED_CAPTURE_COUNT = 15
BYTE_TOLERANCE = 6
POSE_TOLERANCE = 2.0
CORNERS_AND_CENTER = ((0, 0), (1279, 0), (0, 959), (1279, 959), (639.5, 479.5))


def read_oracle(path):
    with path.open(newline="") as source:
        records = list(csv.DictReader(source))
    if [int(record["frame"]) for record in records] != list(range(1, REQUIRED_CAPTURE_COUNT + 1)):
        raise ValueError("expected one oracle record per original capture in frame order")
    extent = (int(records[0]["output_width"]), int(records[0]["output_height"]))
    if any((int(record["output_width"]), int(record["output_height"])) != extent for record in records):
        raise ValueError("oracle records do not share one crop extent")
    maps = [tuple(float(record[k]) for k in ("x0", "x1", "x2", "y0", "y1", "y2"))
            for record in records]
    return extent, maps


def output_relative_map(motion, anchor):
    a, b, c, d, e, f = anchor
    determinant = a * e - b * d
    inverse = (e / determinant, -b / determinant, (b * f - e * c) / determinant,
               -d / determinant, a / determinant, (d * c - a * f) / determinant)
    g, h, i, j, k, l = motion
    n, o, p, q, r, s = inverse
    return (g * n + h * q, g * o + h * r, g * p + h * s + i,
            j * n + k * q, j * o + k * r, j * p + k * s + l)


def mapped_rms(first, second):
    a, b, c, d, e, f = (actual - expected for actual, expected in zip(first, second))
    return math.sqrt(sum((a * x + b * y + c) ** 2 + (d * x + e * y + f) ** 2
                         for x, y in CORNERS_AND_CENTER) / len(CORNERS_AND_CENTER))


def validate_geometry(text, expected_maps, extent):
    lines = text.splitlines()
    if len(lines) != REQUIRED_CAPTURE_COUNT + 1:
        raise AssertionError("OpenCV did not report the crop and all 15 input maps")
    tag, width, height, left, top = lines[0].split()
    if tag != "crop" or (int(width), int(height)) != extent:
        raise AssertionError(f"OpenCV reported an incompatible output crop: {lines[0]}")
    maps = []
    confidence = []
    overlap = []
    for index, line in enumerate(lines[1:], start=1):
        tag, ordinal, *values = line.split()
        coefficients = tuple(float(value) for value in values)
        if tag != "map" or int(ordinal) != index or len(coefficients) != 8:
            raise AssertionError(f"invalid OpenCV registration for capture {index}")
        if not all(math.isfinite(value) for value in coefficients):
            raise AssertionError(f"non-finite registration for capture {index}")
        maps.append(coefficients[:6])
        confidence.append(coefficients[6])
        overlap.append(coefficients[7])
    if min(confidence) <= 0.65 or min(overlap) < 0.5:
        raise AssertionError("OpenCV did not meet the registration validity thresholds")
    origin = math.hypot(float(left) - expected_maps[0][2], float(top) - expected_maps[0][5])
    cumulative = max(mapped_rms(output_relative_map(actual, maps[0]), output_relative_map(gold, expected_maps[0]))
                     for actual, gold in zip(maps, expected_maps))
    adjacent = max(mapped_rms(output_relative_map(actual, previous),
                              output_relative_map(gold, previous_gold))
                   for actual, previous, gold, previous_gold
                   in zip(maps[1:], maps, expected_maps[1:], expected_maps))
    if max(cumulative, adjacent, origin) > POSE_TOLERANCE:
        raise AssertionError(f"independent OpenCV geometry diverged: cumulative {cumulative}, "
                             f"adjacent {adjacent}, crop origin {origin}")
    return {"relative_pose_rms_max": cumulative, "adjacent_pose_rms_max": adjacent,
            "crop_origin_delta_px": origin, "min_confidence": min(confidence), "min_overlap": min(overlap)}


def validate_output(path, extent, reference):
    if list(path.parent.iterdir()) != [path] or image_extent(path) != extent:
        raise AssertionError(f"{path}: expected one PNG at the independently verified crop extent")
    metadata = png_color_chunks(path)
    if set(metadata) != {b"cICP", b"cHRM", b"gAMA", b"pHYs"}:
        raise AssertionError(f"{path}: missing color or pixel-dimension metadata")
    pixels = decode_png(path)
    if len(pixels) != extent[0] * extent[1] * 4 or pixels[3::4] != bytes((255,)) * (extent[0] * extent[1]):
        raise AssertionError(f"{path}: expected fully opaque RGBA8 at the common crop")
    if metadata != reference[0]:
        raise AssertionError(f"{path}: PNG metadata differs from the independently checked example")
    maximum = max(abs(actual - expected) for actual, expected in zip(pixels, reference[1]))
    if maximum > BYTE_TOLERANCE:
        raise AssertionError(f"{path}: maximum byte error {maximum} exceeds {BYTE_TOLERANCE}")
    return maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mforge", type=Path, required=True)
    parser.add_argument("--opencv", type=Path)
    parser.add_argument("--oracle-csv", type=Path, default=FIXTURE / "output/registration.csv")
    parser.add_argument("--oracle-png", type=Path, default=FIXTURE / "output/frame-001.png")
    parser.add_argument("--backend", default="metal")
    parser.add_argument("--opencv-threads", type=int, default=8)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--require-parity", action="store_true")
    options = parser.parse_args()
    if options.warmups < 0 or options.samples <= 0 or options.opencv_threads <= 0:
        parser.error("expected nonnegative warmups and positive samples and threads")
    if options.require_parity and options.check_only:
        parser.error("--require-parity requires timed samples")
    if not options.check_only and not options.opencv:
        parser.error("performance comparison requires --opencv and timed samples")
    mforge = options.mforge.resolve(strict=True)
    opencv = options.opencv.resolve(strict=True) if options.opencv else None
    inputs = sorted((FIXTURE / "input").glob("frame-*.jpg"))
    if len(inputs) != REQUIRED_CAPTURE_COUNT:
        raise ValueError("expected all 15 source JPEG captures")
    extent, oracle = read_oracle(options.oracle_csv)
    if image_extent(options.oracle_png) != extent:
        raise ValueError("reference output does not have the oracle extent")
    reference = (png_color_chunks(options.oracle_png), decode_png(options.oracle_png))
    build = []
    if opencv:
        full = process([str(opencv), "--build-info"], capture_output=True, text=True).stdout
        build = [line.strip() for line in full.splitlines() if any(
            key in line for key in ("OpenCV ", "Parallel framework:", "Baseline:", "PNG encoding:", "JPEG transport:"))]

    methods = ["mforge", "opencv"] if opencv else ["mforge"]
    maximum = {method: 0 for method in methods}
    sizes = {method: set() for method in methods}
    geometry = []
    stage_profiles = []
    measurements = []
    with tempfile.TemporaryDirectory(prefix="mforge-multifocus-pair-") as temporary:
        for index in range(1 if options.check_only else options.warmups + options.samples):
            order = methods if index % 2 == 0 else list(reversed(methods))
            pair = {"order": order, "ms": {}}
            for method in order:
                parent = Path(temporary) / f"{method}-{index:02d}"
                parent.mkdir()
                result = parent / "focus.png"
                if method == "mforge":
                    command = [str(mforge), "multifocus", "-i",
                               str(FIXTURE / "input/frame-%03d.jpg"), "-o", str(result)]
                else:
                    command = [str(opencv), str(options.opencv_threads), str(result), *(str(p) for p in inputs)]
                started = time.perf_counter_ns()
                execution = subprocess.run(command, capture_output=True, text=True, timeout=60,
                                           env=dict(os.environ, WGPU_BACKEND=options.backend,
                                                    MOTIONFORGE_REQUIRE_GPU="1"))
                pair["ms"][method] = (time.perf_counter_ns() - started) / 1_000_000
                if execution.returncode:
                    raise RuntimeError(f"{method}: {execution.stderr}")
                if method == "opencv":
                    geometry.append(validate_geometry(execution.stdout, oracle, extent))
                    stage_profiles.append({key: float(value) for key, value in
                                           re.findall(r"(\w+_ms)=([0-9.]+)", execution.stderr)})
                maximum[method] = max(maximum[method], validate_output(result, extent, reference))
                sizes[method].add(result.stat().st_size)
            if not options.check_only and index >= options.warmups:
                measurements.append(pair)

    report = {
        "boundary": "cold JPEG stack decode, independent registration, six-level focus fusion, sharpen, PNG publication",
        "capture_count": len(inputs), "output_extent": extent, "levels": 6,
        "opencv_threads": options.opencv_threads, "opencv_build": build, "backend": options.backend,
        "geometry_verification": geometry, "opencv_stage_diagnostics": stage_profiles,
        "max_byte_error_vs_verified_example": maximum, "pixel_tolerance": BYTE_TOLERANCE,
        "all_alpha_and_color_metadata_exact": True,
        "output_file_bytes": {method: sorted(values) for method, values in sizes.items()},
    }
    if measurements:
        ratio = statistics.median(pair["ms"]["mforge"] / pair["ms"]["opencv"] for pair in measurements)
        report.update(warmups=options.warmups, samples=measurements,
                      summary={method: distribution([pair["ms"][method] for pair in measurements]) for method in methods},
                      parity={"median_paired_mforge_over_opencv": ratio, "materiality_limit": PARITY_RATIO,
                              "passed": ratio <= PARITY_RATIO})
    print(json.dumps(report, indent=2))
    return 2 if options.require_parity and not report["parity"]["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
