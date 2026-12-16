#!/usr/bin/env python3
"""Compare the static CLI Lens Flare example with a matched OpenCV implementation."""

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
import tempfile
import time

from categorical_matte_pair import (
    PARITY_RATIO, decode_png, distribution, encode_png, png_color_chunks, process,
    run_comparator, sync_opencv_png,
)

RGB_TOLERANCE = 2
ROOT = Path(__file__).resolve().parents[1]


def image_extent(path):
    with path.open("rb") as file:
        header = file.read(24)
    if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"{path}: expected a PNG with an IHDR")
    return struct.unpack_from(">II", header, 16)


def oracle(pixels, extent, scene):
    width, height = extent
    if len(pixels) != width * height * 4:
        raise ValueError("input is not tightly packed RGBA8")
    source, = scene["sources"]
    glow, = scene["elements"]
    assert glow["kind"] == "glow"
    output = bytearray(pixels)
    radius_squared = max(glow["radius"], 0.00001) ** 2
    aspect = width / height
    for row in range(height):
        dy = (row + 0.5) / height - source["y"]
        for column in range(width):
            dx = ((column + 0.5) / width - source["x"]) * aspect
            emission = math.exp(-(dx * dx + dy * dy) / radius_squared) * glow["intensity"] * 255
            offset = (row * width + column) * 4
            for channel, component in enumerate("rgb"):
                value = pixels[offset + channel] + glow["color"][component] * emission
                output[offset + channel] = min(255, math.floor(value + 0.5))
    return output


def verify(path, reference, extent, metadata):
    if image_extent(path) != extent or png_color_chunks(path) != metadata:
        raise AssertionError(f"{path.name}: extent or PNG metadata differs")
    decoded = decode_png(path)
    if len(decoded) != len(reference) or decoded[3::4] != reference[3::4]:
        raise AssertionError(f"{path.name}: decoded extent or exact alpha differs")
    maximum = max(abs(actual - expected) for actual, expected in zip(decoded, reference))
    if maximum > RGB_TOLERANCE:
        raise AssertionError(f"{path.name}: maximum byte error {maximum} exceeds {RGB_TOLERANCE}")
    return maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mforge", type=Path, required=True)
    parser.add_argument("--mforge-png-encoder", choices=["ffmpeg", "rust-png"], default="ffmpeg",
                        help="record the encoding path used by the supplied mforge build")
    parser.add_argument("--opencv-png-encoder", choices=["opencv", "ffmpeg"], default="opencv",
                        help="select in-process OpenCV PNG or the historical FFmpeg pipe")
    parser.add_argument("--opencv-png-sync", action=argparse.BooleanOptionalAction, default=None,
                        help="sync the staged file before linking (default for the native-assisted bundle)")
    parser.add_argument("--opencv", type=Path, required=True)
    parser.add_argument("--backend", default="metal")
    parser.add_argument("--opencv-threads", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--require-parity", action="store_true")
    options = parser.parse_args()
    if options.opencv_png_sync and options.opencv_png_encoder != "opencv":
        parser.error("--opencv-png-sync requires in-process OpenCV PNG")
    if options.warmups < 0 or options.samples <= 0 or options.opencv_threads <= 0:
        parser.error("expected nonnegative warmups and positive samples and threads")
    mforge = options.mforge.resolve(strict=True)
    opencv = options.opencv.resolve(strict=True)
    scene = ROOT / "examples/optical_flare/scene.json"
    original = ROOT / "examples/optical_flare/input/frame-001.png"
    cv_info = process([str(opencv), "--build-info"], capture_output=True, text=True).stdout
    fixture_extent = image_extent(original)
    fixture_rgba = decode_png(original)
    config = json.loads(scene.read_text())
    expected = oracle(fixture_rgba, fixture_extent, config)
    maximum = {"mforge": 0, "opencv": 0}
    sizes = {method: set() for method in maximum}
    measurements = []

    with tempfile.TemporaryDirectory(prefix="mforge-lens-flare-pair-") as directory:
        directory = Path(directory)
        source = directory / "plate.png"
        encode_png(source, raw=fixture_rgba, extent=fixture_extent)
        metadata = png_color_chunks(source)
        for index in range(options.warmups + options.samples):
            order = list(maximum) if index % 2 == 0 else list(reversed(maximum))
            pair = {"order": order, "ms": {}}
            for method in order:
                output = directory / f"{method}-{index:02d}.png"
                started = time.perf_counter_ns()
                if method == "mforge":
                    process([str(mforge), "-i", f"base=still:{source}", "--filter-complex",
                             f"[base]lens-flare=scene={scene}[out]", "-map", "[out]", "-o", str(output)],
                            env=dict(os.environ, WGPU_BACKEND=options.backend, MOTIONFORGE_REQUIRE_GPU="1"),
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                else:
                    run_comparator(
                        [str(opencv), str(source), str(scene), str(options.opencv_threads)],
                        output, options.opencv_png_encoder, extent=fixture_extent,
                        sync=sync_opencv_png(options),
                    )
                pair["ms"][method] = (time.perf_counter_ns() - started) / 1_000_000
                maximum[method] = max(maximum[method], verify(output, expected, fixture_extent, metadata))
                sizes[method].add(output.stat().st_size)
                output.unlink()
            if index >= options.warmups:
                measurements.append(pair)

    ratio = statistics.median(row["ms"]["mforge"] / row["ms"]["opencv"] for row in measurements)
    print(json.dumps({
        "boundary": "fresh file-to-file process including decode, JSON parse, static Lens Flare, PNG encode and publication",
        "png_encoders": {"mforge": options.mforge_png_encoder, "opencv": options.opencv_png_encoder},
        "opencv_png_sync_before_publish": sync_opencv_png(options),
        "extent": fixture_extent, "scene": config, "wgpu_backend": options.backend,
        "opencv_threads": options.opencv_threads, "opencv_optimized": True,
        "opencv_build": [line.strip() for line in cv_info.splitlines() if any(
            key in line for key in ("OpenCV ", "Parallel framework:", "Baseline:", "Dispatched code generation:", "PNG encoding:"))],
        "warmups": options.warmups, "samples": measurements,
        "summary": {method: distribution([row["ms"][method] for row in measurements]) for method in maximum},
        "parity": {"median_paired_mforge_over_opencv": ratio, "materiality_limit": PARITY_RATIO, "passed": ratio <= PARITY_RATIO},
        "color_metadata_exact": True, "alpha_exact": True, "rgb_byte_tolerance": RGB_TOLERANCE,
        "maximum_rgb_byte_error_vs_scalar": maximum,
        "output_file_bytes": {method: sorted(observed) for method, observed in sizes.items()},
    }, indent=2))
    return 2 if options.require_parity and ratio > PARITY_RATIO else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode(errors="replace") if isinstance(error.stderr, bytes) else error.stderr
        raise SystemExit(f"{error}: {detail}") from error
