"""Generate nine ordered RGBA8 crops from one overlapping 896x896 panorama scene."""

from pathlib import Path
import math
import struct
import zlib

SCENE_SIZE = 896
FRAME_SIZE = 512
TILE_ORIGINS = ((0, 0), (192, 0), (384, 0), (384, 192),
                (192, 192), (0, 192), (0, 384), (192, 384), (384, 384))


def chunk(kind, data):
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def hash_noise(x, y):
    value = (x * 0x9E3779B1 + y * 0x85EBCA77 + 0xC2B2AE3D) & 0xFFFFFFFF
    value ^= value >> 16
    value = (value * 0x7FEB352D) & 0xFFFFFFFF
    value ^= value >> 15
    value = (value * 0x846CA68B) & 0xFFFFFFFF
    value ^= value >> 16
    return (value & 15) - 7


def scene_pixel(x, y):
    noise = hash_noise(x, y)
    wave = int(18 * math.sin(x * 0.031) + 14 * math.cos(y * 0.043))
    color = (
        max(0, min(255, 32 + x * 72 // SCENE_SIZE + wave + noise)),
        max(0, min(255, 46 + y * 82 // SCENE_SIZE - wave // 2 + noise)),
        max(0, min(255, 72 + (x + y) * 68 // (2 * SCENE_SIZE) + wave // 3 + noise)),
        255,
    )

    markers = [
        (58, 62, 24, (242, 78, 54)),
        (838, 58, 26, (62, 226, 106)),
        (62, 838, 25, (48, 132, 246)),
        (838, 838, 27, (244, 196, 46)),
    ]
    for center_x, center_y, radius, tone in markers:
        dx = x - center_x
        dy = y - center_y
        distance = dx * dx + dy * dy
        if radius * radius * 0.7 <= distance <= radius * radius:
            color = (*tone, 255)
        elif distance < radius * radius * 0.7:
            color = (tone[0] // 3, tone[1] // 3, tone[2] // 3, 255)

    # Distinct high-contrast features cross each horizontal and vertical capture seam.
    for seam_x in (192, 384, 576):
        if seam_x - 16 <= x <= seam_x + 16 and 120 <= y <= 776:
            color = (24, 28, 34, 255) if x < seam_x else (246, 236, 52, 255)
    for seam_y in (192, 384, 576):
        if seam_y - 16 <= y <= seam_y + 16 and 120 <= x <= 776:
            color = (32, 34, 228, 255) if y < seam_y else (246, 72, 208, 255)
    return color


def encode_png(width, height, pixels):
    rows = []
    for y in range(height):
        row = bytearray([0])
        start = y * width * 4
        row.extend(pixels[start : start + width * 4])
        rows.append(row)
    raw = b"".join(rows)
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, level=9))
    png += chunk(b"IEND", b"")
    return png


def main():
    root = Path(__file__).parent / "input"
    root.mkdir(parents=True, exist_ok=True)
    scene = bytearray()
    for y in range(SCENE_SIZE):
        for x in range(SCENE_SIZE):
            scene.extend(scene_pixel(x, y))

    for index, (origin_x, origin_y) in enumerate(TILE_ORIGINS, start=1):
        frame = bytearray()
        for y in range(origin_y, origin_y + FRAME_SIZE):
            start = (y * SCENE_SIZE + origin_x) * 4
            frame.extend(scene[start : start + FRAME_SIZE * 4])
        output = root / f"frame-{index:03}.png"
        output.write_bytes(encode_png(FRAME_SIZE, FRAME_SIZE, frame))
        print(f"Wrote {output} ({FRAME_SIZE}x{FRAME_SIZE})")

if __name__ == "__main__":
    main()
