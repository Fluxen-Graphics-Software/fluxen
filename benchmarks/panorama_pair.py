#!/usr/bin/env python3
"""Compare fresh file-to-file CLI Panorama and OpenCV using nine overlapping captures."""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time

from categorical_matte_pair import (
    PARITY_RATIO, TIMEOUT_SECONDS, decode_png, distribution, encode_png, png_color_chunks, process,
)
from lens_flare_pair import image_extent

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples/panorama"
sys.path.insert(0, str(FIXTURE))
from generate_fixture import FRAME_SIZE, SCENE_SIZE, TILE_ORIGINS, scene_pixel  # noqa: E402

ORDER = (0, 8, 1, 6, 3, 5, 2, 7, 4)
POSITIONS = tuple(TILE_ORIGINS[index] for index in ORDER)
FEATHER = 48
EXTENT = (SCENE_SIZE, SCENE_SIZE)
CLI_LAYOUT = re.compile(r'^Panorama output "pano": input "capture(\d+)" placement \((-?\d+), (-?\d+)\)$', re.M)
OPENCV_LAYOUT = re.compile(r"^position (\d+) (-?\d+) (-?\d+)$", re.M)
MARKERS = ((58, 62, (80, 26, 18)), (838, 58, (20, 75, 35)),
           (62, 838, (16, 44, 82)), (838, 838, (81, 65, 15)))


def run(method, options, inputs, output, extent):
    if method == "mforge":
        names = [f"capture{index}" for index in range(len(inputs))]
        command = [str(options.mforge)]
        for name, path in zip(names, inputs):
            command.extend(("-i", f"{name}=still:{path}"))
        pads = "".join(f"[{name}]" for name in names)
        geometry = f"width={extent[0]}:height={extent[1]}:origin-x=0:origin-y=0:feather={FEATHER}"
        sequence = output.with_name("frame-%03d.png")
        command.extend(("--filter-complex", f"{pads}panorama={geometry}[pano]", "-map", "[pano]",
                        "-o", str(sequence)))
    else:
        command = [str(options.opencv), str(extent[0]), str(extent[1]), str(FEATHER),
                   str(options.opencv_threads), str(output), *(str(path) for path in inputs)]
    return subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
                          env=dict(os.environ, WGPU_BACKEND=options.backend, MOTIONFORGE_REQUIRE_GPU="1"))


def layout(method, execution):
    if execution.returncode:
        raise AssertionError(f"{method} returned {execution.returncode}: {execution.stderr}")
    reported = (CLI_LAYOUT.findall(execution.stderr) if method == "mforge"
                else OPENCV_LAYOUT.findall(execution.stdout))
    placements = tuple((int(x), int(y)) for _, x, y in reported)
    if [int(index) for index, _, _ in reported] != list(range(len(placements))):
        raise AssertionError(f"{method}: placement diagnostics changed caller order")
    return placements


def reference_scene():
    pixels = bytearray()
    for y in range(SCENE_SIZE):
        for x in range(SCENE_SIZE):
            pixels.extend(scene_pixel(x, y))
    return pixels


def variant_reference(scene, extent):
    """The first tile keeps its RGB but has alpha 173; uncovered padding stays transparent."""
    width, height = extent
    output = bytearray(width * height * 4)
    for y in range(SCENE_SIZE):
        target = y * width * 4
        source = y * SCENE_SIZE * 4
        output[target:target + SCENE_SIZE * 4] = scene[source:source + SCENE_SIZE * 4]
    for y in range(FRAME_SIZE):
        for x in range(FRAME_SIZE):
            weights = [
                min(FEATHER, x - left + 1, y - top + 1, left + FRAME_SIZE - x, top + FRAME_SIZE - y)
                for left, top in POSITIONS
                if left <= x < left + FRAME_SIZE and top <= y < top + FRAME_SIZE
            ]
            # The first tile is always first among the contributing tiles in this region.
            denominator = sum(weights)
            numerator = 255 * denominator - (255 - 173) * weights[0]
            output[(y * width + x) * 4 + 3] = (2 * numerator + denominator) // (2 * denominator)
    return output


def verify_positive(method, execution, output, expected, metadata, extent, positions, opaque):
    actual = layout(method, execution)
    if actual != positions:
        raise AssertionError(f"{method}: expected placements {positions}, got {actual}")
    if list(output.parent.iterdir()) != [output] or image_extent(output) != extent:
        raise AssertionError(f"{method}: expected exactly one published PNG at extent {extent}")
    if png_color_chunks(output) != metadata:
        raise AssertionError(f"{method}: unexpected PNG color or physical pixel metadata")
    pixels = decode_png(output)
    if len(pixels) != len(expected):
        raise AssertionError(f"{method}: wrong decoded byte count")
    maximum = max(abs(actual - reference) for actual, reference in zip(pixels, expected))
    if maximum > 1:
        raise AssertionError(f"{method}: RGBA byte error {maximum} exceeds one level")
    if opaque:
        if any(alpha != 255 for alpha in pixels[3::4]):
            raise AssertionError(f"{method}: opaque inputs produced nonopaque output")
        for x, y, color in MARKERS:
            offset = (y * extent[0] + x) * 4
            if pixels[offset:offset + 3] != bytes(color):
                raise AssertionError(f"{method}: marker at ({x},{y}) changed")
        for seam in (192, 384, 576):
            for sample in (128, 256, 512, 704):
                for edge in (seam - 1, seam):
                    for x, y in ((edge, sample), (sample, edge)):
                        offset = (y * extent[0] + x) * 4
                        if pixels[offset:offset + 4] != expected[offset:offset + 4]:
                            raise AssertionError(f"{method}: seam at ({x},{y}) differs")
    else:
        if pixels[3] != 173 or pixels[-4:] != bytes(4):
            raise AssertionError(f"{method}: wrong exclusive alpha or transparent padding")
        if not any(173 < alpha < 255 for alpha in pixels[3::4]):
            raise AssertionError(f"{method}: no blended alpha in the controlled overlap")
    return maximum


def capture_files(directory):
    paths = []
    for index in ORDER:
        original = FIXTURE / f"input/frame-{index + 1:03}.png"
        path = directory / original.name
        encode_png(path, raw=decode_png(original), extent=(FRAME_SIZE, FRAME_SIZE))
        paths.append(path)
    return paths


def fresh_output(directory, name):
    return directory / name / "frame-001.png"


def correctness_controls(options, methods, directory, inputs, expected, metadata):
    flat = directory / "flat.png"
    repeated = directory / "periodic.png"
    changed = directory / "alpha-173.png"
    extent = (FRAME_SIZE, FRAME_SIZE)
    encode_png(flat, raw=bytes((42, 42, 42, 255)) * (FRAME_SIZE ** 2), extent=extent)
    periodic = bytearray()
    for y in range(FRAME_SIZE):
        for x in range(FRAME_SIZE):
            value = (((x // 8) % 4) * 49 + ((y // 8) % 4) * 37) % 256
            periodic.extend((value, value, value, 255))
    encode_png(repeated, raw=periodic, extent=extent)
    alpha = bytearray(decode_png(inputs[0]))
    alpha[3::4] = bytes((173,)) * (FRAME_SIZE ** 2)
    encode_png(changed, raw=alpha, extent=extent)
    padded = (SCENE_SIZE + 16, SCENE_SIZE + 16)
    variant = variant_reference(expected, padded)
    cases = {}
    for method in methods:
        output = fresh_output(directory, f"alpha-{method}")
        execution = run(method, options, [changed, *inputs[1:]], output, padded)
        cases[method] = {
            "alpha_variant_max_rgba_error": verify_positive(method, execution, output, variant, metadata,
                                                            padded, POSITIONS, opaque=False),
            "rejected": [],
        }
        for label, invalid_inputs, canvas, status in (
            ("flat", [flat, flat], (1024, 512), "ambigu"),
            ("periodic", [repeated, repeated], (1024, 512), "ambigu"),
            ("insufficient_canvas", inputs, (SCENE_SIZE - 16, SCENE_SIZE), "canvas"),
        ):
            output = fresh_output(directory, f"{label}-{method}")
            execution = run(method, options, invalid_inputs, output, canvas)
            diagnostic = (execution.stdout + execution.stderr).lower()
            if execution.returncode != 1 or output.parent.exists() or status not in diagnostic:
                raise AssertionError(f"{method} {label}: expected rejection with no artifact: {diagnostic}")
            cases[method]["rejected"].append(label)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mforge", type=Path, required=True)
    parser.add_argument("--opencv", type=Path)
    parser.add_argument("--backend", default="metal")
    parser.add_argument("--opencv-threads", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--require-parity", action="store_true")
    options = parser.parse_args()
    if options.require_parity and options.check_only:
        parser.error("--require-parity requires timed samples")
    if not options.opencv and (not options.check_only or options.require_parity):
        parser.error("a comparison requires --opencv")
    if options.warmups < 0 or options.samples <= 0 or options.opencv_threads <= 0:
        parser.error("expected nonnegative warmups and positive samples and threads")
    options.mforge = options.mforge.resolve(strict=True)
    methods = ["mforge"]
    build = []
    if options.opencv:
        options.opencv = options.opencv.resolve(strict=True)
        methods.append("opencv")
        info = process([str(options.opencv), "--build-info"], capture_output=True, text=True).stdout
        build = [line.strip() for line in info.splitlines() if any(
            key in line for key in ("OpenCV ", "Parallel framework:", "Baseline:", "Dispatched code generation:"))]

    measurements = []
    opencv_stage_profiles = []
    maximum = {method: 0 for method in methods}
    sizes = {method: set() for method in methods}
    expected = reference_scene()
    with tempfile.TemporaryDirectory(prefix="mforge-panorama-pair-") as temporary:
        directory = Path(temporary)
        inputs = capture_files(directory)
        metadata = png_color_chunks(inputs[0])
        controls = correctness_controls(options, methods, directory, inputs, expected, metadata)
        total = 1 if options.check_only else options.warmups + options.samples
        for index in range(total):
            order = methods if index % 2 == 0 else list(reversed(methods))
            pair = {"order": order, "ms": {}}
            for method in order:
                output = fresh_output(directory, f"{method}-{index:02d}")
                started = time.perf_counter_ns()
                execution = run(method, options, inputs, output, EXTENT)
                pair["ms"][method] = (time.perf_counter_ns() - started) / 1_000_000
                error = verify_positive(method, execution, output, expected, metadata, EXTENT,
                                        POSITIONS, opaque=True)
                if method == "opencv":
                    opencv_stage_profiles.append({
                        name: float(value) for name, value in
                        re.findall(r"(\w+_ms)=([0-9.]+)", execution.stderr)
                    })
                maximum[method] = max(maximum[method], error)
                sizes[method].add(output.stat().st_size)
            if not options.check_only and index >= options.warmups:
                measurements.append(pair)

    report = {
        "boundary": "fresh file-to-file process including nine PNGs, registration, layout, feather, and one published PNG",
        "platform": platform.platform(), "wgpu_backend": options.backend, "opencv_build": build,
        "opencv_threads": options.opencv_threads, "source_extent": [FRAME_SIZE, FRAME_SIZE],
        "canvas_extent": EXTENT, "placements_verified": POSITIONS, "feather_pixels": FEATHER,
        "controls": controls, "max_rgba_byte_error_vs_fixture": maximum, "color_metadata_exact": True,
        "opencv_stage_diagnostics": opencv_stage_profiles,
        "output_file_bytes": {method: sorted(values) for method, values in sizes.items()},
    }
    if measurements:
        ratio = statistics.median(row["ms"]["mforge"] / row["ms"]["opencv"] for row in measurements)
        report.update(warmups=options.warmups, samples=measurements,
                      summary={method: distribution([row["ms"][method] for row in measurements]) for method in methods},
                      parity={"median_paired_mforge_over_opencv": ratio, "materiality_limit": PARITY_RATIO,
                              "passed": ratio <= PARITY_RATIO})
    print(json.dumps(report, indent=2))
    return 2 if options.require_parity and not report["parity"]["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
