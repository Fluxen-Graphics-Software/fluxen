"""Generate the deterministic 640x360 Object Marker visual fixture using only Python stdlib."""
from pathlib import Path
import math
import struct
import zlib

WIDTH, HEIGHT = 640, 360
BACKGROUND = (28, 72, 108, 255)
FOREGROUND = (220, 24, 32, 255)

# Elliptical specimen-like regions with a few interior holes and detached objects.
ELLIPSES = [
    (150, 130, 88, 66),
    (310, 205, 110, 76),
    (492, 116, 62, 86),
    (505, 276, 38, 34),
    (110, 292, 28, 24),
]

def chunk(kind, data):
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

rows = []
for y in range(HEIGHT):
    row = bytearray([0])
    for x in range(WIDTH):
        color = BACKGROUND
        for cx, cy, rx, ry in ELLIPSES:
            dx = (x - cx) / rx
            dy = (y - cy) / ry
            radial = dx * dx + dy * dy
            # Add subtle deterministic internal structure while keeping all selected pixels red.
            texture = 0.94 + 0.06 * math.sin(x * 0.19) * math.sin(y * 0.17)
            if radial <= texture:
                color = FOREGROUND
                break
        row.extend(color)
    rows.append(row)

raw = b"".join(rows)
png = b"\x89PNG\r\n\x1a\n"
png += chunk(b"IHDR", struct.pack(">2I5B", WIDTH, HEIGHT, 8, 6, 0, 0, 0))
png += chunk(b"IDAT", zlib.compress(raw, level=9))
png += chunk(b"IEND", b"")
output = Path(__file__).parent / "input" / "showcase-001.png"
output.write_bytes(png)
print(f"Wrote {output} ({WIDTH}x{HEIGHT})")
