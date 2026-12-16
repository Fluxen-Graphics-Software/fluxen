#!/usr/bin/env python3
"""Exact file-to-file categorical matte comparison with OpenCV and MotionForge."""

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import struct
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path

WIDTH, HEIGHT = 1921, 1081
LABEL_WIDTH, LABEL_HEIGHT = 960, 416
SELECTOR = 0xFFFFFFFF
OFFSET_X, OFFSET_Y = 17, -11
TIMEOUT_SECONDS = 30
PARITY_RATIO = 1.05


def process(command, **kwargs):
    return subprocess.run(command, check=True, timeout=TIMEOUT_SECONDS, **kwargs)


def encode_png(destination, raw=None, pipe=None, extent=(WIDTH, HEIGHT)):
    command = [
        "ffmpeg", "-y", "-f", "rawvideo", "-pixel_format", "rgba",
        "-video_size", f"{extent[0]}x{extent[1]}", "-framerate", "1/1",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-i", "pipe:0", "-frames:v", "1", "-update", "1",
        "-c:v", "png", "-pix_fmt", "rgba", str(destination),
    ]
    if pipe is not None:
        process(command, stdin=pipe, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    else:
        process(command, input=raw, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def decode_png(path):
    return process(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
         "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"],
        capture_output=True,
    ).stdout


def plate(foreground):
    pixel_row = bytearray(WIDTH * 4)
    image = bytearray()
    for y in range(HEIGHT):
        for x in range(WIDTH):
            index = x * 4
            if foreground:
                color = ((99 + x // 8 + y // 33) % 256,
                         (20 + x // 11 + y // 4) % 256,
                         (51 + x // 19 + y // 7) % 256)
            else:
                color = ((13 + x // 7 + y // 29) % 256,
                         (76 + x // 16 + y // 5) % 256,
                         (183 + x // 9 + y // 12) % 256)
            pixel_row[index] = color[0]
            pixel_row[index + 1] = color[1]
            pixel_row[index + 2] = color[2]
            pixel_row[index + 3] = 255
        image.extend(pixel_row)
    return image


def label_plane():
    category = [0, 0x000001FF, SELECTOR, 0xFFFFFFFE, SELECTOR]
    labels = []
    for row in range(LABEL_HEIGHT):
        values = [
            category[(column // 29 + row // 21) % len(category)]
            for column in range(LABEL_WIDTH)
        ]
        # The lower neighbor has a different class at the exact center tie.
        values[LABEL_WIDTH // 2 - 1] = 0x000001FF
        values[LABEL_WIDTH // 2] = SELECTOR
        labels.extend(values)
    return labels


def expected_rgba(background, foreground, labels):
    # Independent oracle: place the fitted rectangle in destination space, then
    # find the containing source cell with rational centers.
    scale = min(Fraction(WIDTH, LABEL_WIDTH), Fraction(HEIGHT, LABEL_HEIGHT))
    left = (WIDTH - LABEL_WIDTH * scale) / 2 + OFFSET_X
    top = (HEIGHT - LABEL_HEIGHT * scale) / 2 + OFFSET_Y
    x_cells = [math.floor((Fraction(2 * x + 1, 2) - left) / scale) for x in range(WIDTH)]
    y_cells = [math.floor((Fraction(2 * y + 1, 2) - top) / scale) for y in range(HEIGHT)]
    tie_column = WIDTH // 2 + OFFSET_X
    assert (Fraction(2 * tie_column + 1, 2) - left) / scale == LABEL_WIDTH // 2
    assert y_cells[0] < 0 and y_cells[-1] >= LABEL_HEIGHT

    result = bytearray(background)
    selected_pixels = 0
    for row, source_row in enumerate(y_cells):
        if not 0 <= source_row < LABEL_HEIGHT:
            continue
        for column, source_column in enumerate(x_cells):
            if (0 <= source_column < LABEL_WIDTH
                    and labels[source_row * LABEL_WIDTH + source_column] == SELECTOR):
                index = (row * WIDTH + column) * 4
                result[index:index + 4] = foreground[index:index + 4]
                selected_pixels += 1
    assert 0 < selected_pixels < WIDTH * HEIGHT
    return result, selected_pixels


def prepare_fixture(directory):
    background = directory / "background.png"
    foreground = directory / "foreground.png"
    matte = directory / "regions.mflabel"
    background_rgba = plate(False)
    foreground_rgba = plate(True)
    labels = label_plane()
    expected, selected_pixels = expected_rgba(background_rgba, foreground_rgba, labels)
    encode_png(background, raw=background_rgba)
    encode_png(foreground, raw=foreground_rgba)
    matte.write_bytes(
        struct.pack("<8s4I", b"MFLABEL\0", 1, LABEL_WIDTH, LABEL_HEIGHT, 0)
        + struct.pack(f"<{len(labels)}I", *labels)
    )
    return (background, foreground, matte), expected, selected_pixels


def run_mforge(binary, fixture, destination, backend):
    background, foreground, matte = fixture
    graph = (
        "[base][front][regions]blend=mode=normal:opacity=1:mask-fit=contain"
        f":mask-x={OFFSET_X}:mask-y={OFFSET_Y}:mask-channel=labels:mask-label={SELECTOR}[out]"
    )
    process(
        [str(binary), "-i", f"base=still:{background}", "-i", f"front=still:{foreground}",
         "-i", f"regions=labels:{matte}", "--filter-complex", graph, "--map", "[out]",
         "-o", str(destination)],
        env=dict(os.environ, MOTIONFORGE_REQUIRE_GPU="1", WGPU_BACKEND=backend),
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )


def run_comparator_with_png_output(command, destination, extent=(WIDTH, HEIGHT)):
    handle, temporary = tempfile.mkstemp(
        prefix=".opencv-", suffix=".png", dir=destination.parent
    )
    os.close(handle)
    staging = Path(temporary)
    try:
        with tempfile.TemporaryFile() as error_log:
            comparator = subprocess.Popen(
                command,
                stdout=subprocess.PIPE, stderr=error_log,
            )
            try:
                encode_png(staging, pipe=comparator.stdout, extent=extent)
                status = comparator.wait(timeout=TIMEOUT_SECONDS)
            except BaseException:
                comparator.kill()
                comparator.wait(timeout=TIMEOUT_SECONDS)
                raise
            finally:
                comparator.stdout.close()
            if status != 0:
                error_log.seek(0)
                raise RuntimeError(error_log.read().decode(errors="replace"))
        os.link(staging, destination)
    finally:
        staging.unlink(missing_ok=True)


def run_comparator(command, destination, encoder, extent=(WIDTH, HEIGHT), sync=False):
    if encoder == "opencv":
        args = [*command, str(destination)]
        if sync:
            args.append("--sync-file")
        process(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    else:
        run_comparator_with_png_output(command, destination, extent)


def run_opencv(binary, fixture, destination, threads, encoder, sync):
    command = [str(binary), *(str(path) for path in fixture), str(SELECTOR),
               str(OFFSET_X), str(OFFSET_Y), str(threads)]
    run_comparator(command, destination, encoder, sync=sync)


def sync_opencv_png(options):
    if options.opencv_png_sync is not None:
        return options.opencv_png_sync
    return options.opencv_png_encoder == "opencv" and options.mforge_png_encoder == "rust-png"


def verify(path, expected):
    result = decode_png(path)
    if result != expected:
        if len(result) != len(expected):
            detail = f"decoded length {len(result)}, expected {len(expected)}"
        else:
            first = next(i for i, pair in enumerate(zip(result, expected)) if pair[0] != pair[1])
            detail = f"byte {first}: decoded {result[first]}, expected {expected[first]}"
        raise AssertionError(f"{path.name}: {detail}")


def png_color_chunks(path):
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"{path.name}: invalid PNG signature")
    chunks = {}
    index = 8
    while index + 12 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, index)
        end = index + 12 + length
        if end > len(data):
            break
        if kind in (b"cICP", b"cHRM", b"gAMA", b"pHYs", b"sRGB", b"iCCP"):
            if kind in chunks:
                raise ValueError(f"{path.name}: duplicate PNG metadata chunk {kind!r}")
            chunks[kind] = data[index + 8 : end - 4]
        if kind == b"IEND" and length == 0 and end == len(data):
            return chunks
        index = end
    raise ValueError(f"{path.name}: missing terminal IEND")


def distribution(values):
    ordered = sorted(values)
    return {
        "median_ms": statistics.median(ordered),
        "p95_ms": ordered[math.ceil(len(ordered) * 0.95) - 1],
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opencv", type=Path, required=True, help="compiled OpenCV comparator")
    parser.add_argument("--mforge", type=Path, help="existing optimized release CLI")
    parser.add_argument("--mforge-png-encoder", choices=["ffmpeg", "rust-png"], default="ffmpeg",
                        help="record the encoding path used by the supplied mforge build")
    parser.add_argument("--opencv-png-encoder", choices=["opencv", "ffmpeg"], default="opencv",
                        help="select in-process OpenCV PNG or the historical FFmpeg pipe")
    parser.add_argument("--opencv-png-sync", action=argparse.BooleanOptionalAction, default=None,
                        help="sync the staged file before linking (default for the native-assisted bundle)")
    parser.add_argument("--cpu-only", action="store_true", help="validate only the OpenCV path")
    parser.add_argument("--backend", default="metal", help="required wgpu API for MotionForge")
    parser.add_argument("--opencv-threads", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--require-parity", action="store_true", help="fail if median ratio > 1.05")
    args = parser.parse_args()
    if args.opencv_png_sync and args.opencv_png_encoder != "opencv":
        parser.error("--opencv-png-sync requires in-process OpenCV PNG")
    if not args.cpu_only and args.mforge is None:
        parser.error("--mforge is required unless --cpu-only is selected")
    if args.warmups < 0 or args.samples < 1 or args.opencv_threads < 1:
        parser.error("warmups must be nonnegative and samples and threads positive")
    if args.cpu_only and args.require_parity:
        parser.error("--require-parity needs both backends")
    args.opencv = args.opencv.resolve(strict=True)
    if args.mforge:
        args.mforge = args.mforge.resolve(strict=True)
    return args


def main():
    args = parse_args()
    cv_build = process([str(args.opencv), "--build-info"], capture_output=True, text=True).stdout
    cv_settings = [line.strip() for line in cv_build.splitlines() if any(
        marker in line for marker in ("OpenCV ", "Parallel framework:", "Baseline:", "Dispatched code generation:", "PNG encoding:")
    )]
    ffmpeg = process(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    host = platform.platform()
    if platform.system() == "Darwin":
        processor = process(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    else:
        processor = platform.processor()

    with tempfile.TemporaryDirectory(prefix="mforge-categorical-matte-pair-") as temporary:
        directory = Path(temporary)
        fixture, expected, selected_pixels = prepare_fixture(directory)
        expected_metadata = png_color_chunks(fixture[0])
        if set(expected_metadata) != {b"cICP", b"cHRM", b"gAMA", b"pHYs"}:
            raise ValueError("the reference PNG is missing the expected color or pixel-dimension metadata")
        records = []
        methods = ["opencv"] if args.cpu_only else ["opencv", "mforge"]
        output_sizes = {method: set() for method in methods}
        for index in range(args.warmups + args.samples):
            order = methods if index % 2 == 0 else list(reversed(methods))
            pair = {"order": order, "ms": {}}
            for method in order:
                destination = directory / f"{method}-{index:02d}.png"
                started = time.perf_counter_ns()
                if method == "mforge":
                    run_mforge(args.mforge, fixture, destination, args.backend)
                else:
                    run_opencv(args.opencv, fixture, destination, args.opencv_threads,
                               args.opencv_png_encoder, sync_opencv_png(args))
                pair["ms"][method] = (time.perf_counter_ns() - started) / 1_000_000
                output_sizes[method].add(destination.stat().st_size)
                verify(destination, expected)
                if png_color_chunks(destination) != expected_metadata:
                    raise AssertionError(f"{destination.name}: output PNG metadata differs from the reference")
                destination.unlink()
            if index >= args.warmups:
                records.append(pair)

        result = {
            "workload": {
                "output_rgba8": [WIDTH, HEIGHT], "labels_u32": [LABEL_WIDTH, LABEL_HEIGHT],
                "mode": "opaque_normal", "fit": "contain", "offset": [OFFSET_X, OFFSET_Y],
                "selector": SELECTOR, "selected_pixels": selected_pixels,
                "decoded_rgba_sha256": hashlib.sha256(expected).hexdigest(),
            },
            "host": host, "processor": processor, "ffmpeg": ffmpeg,
            "opencv_build": cv_settings, "opencv_threads": args.opencv_threads,
            "opencv_binary": str(args.opencv), "opencv_optimized": True,
            "mforge_binary": str(args.mforge) if args.mforge else None,
            "wgpu_backend": None if args.cpu_only else args.backend,
            "boundary": "fresh file-to-file process including decode, processing, PNG encoding and publication",
            "png_encoders": {method: args.mforge_png_encoder if method == "mforge" else args.opencv_png_encoder
                             for method in methods},
            "opencv_png_sync_before_publish": sync_opencv_png(args),
            "warmups": args.warmups, "outputs_exact": True, "png_metadata_exact": True,
            "output_file_bytes": {method: sorted(sizes) for method, sizes in output_sizes.items()},
            "samples": records,
            "summary": {
                method: distribution([record["ms"][method] for record in records])
                for method in methods
            },
        }
        if not args.cpu_only:
            ratios = [record["ms"]["mforge"] / record["ms"]["opencv"] for record in records]
            median_ratio = statistics.median(ratios)
            result["parity"] = {
                "median_paired_mforge_over_opencv": median_ratio,
                "materiality_limit": PARITY_RATIO,
                "passed": median_ratio <= PARITY_RATIO,
            }
        print(json.dumps(result, indent=2))
    if args.require_parity and not result["parity"]["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        detail = error.stderr
        if isinstance(detail, bytes):
            detail = detail.decode(errors="replace")
        if detail:
            raise SystemExit(f"{error}: {detail}") from error
        raise
