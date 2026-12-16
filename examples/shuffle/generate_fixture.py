from pathlib import Path
import struct
import zlib


WIDTH = 320
HEIGHT = 180
ROOT = Path(__file__).parent / "input"


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    body = kind + payload
    return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body))


def write_png(path: Path, pixels: bytes) -> None:
    rows = b"".join(
        b"\0" + pixels[y * WIDTH * 4 : (y + 1) * WIDTH * 4]
        for y in range(HEIGHT)
    )
    data = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 6, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress(rows, 9))
        + png_chunk(b"IEND", b"")
    )
    path.write_bytes(data)


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    primary = bytearray()
    secondary = bytearray()
    for y in range(HEIGHT):
        for x in range(WIDTH):
            checker = 28 if ((x // 20) + (y // 20)) % 2 else 0
            primary.extend((x * 255 // (WIDTH - 1), y * 255 // (HEIGHT - 1), 48 + checker, 255))
            dx = x - (WIDTH * 3 // 5)
            dy = y - (HEIGHT // 2)
            inside = dx * dx + dy * dy < 42 * 42
            blue = min(255, 24 + x * 150 // (WIDTH - 1) + y * 55 // (HEIGHT - 1))
            if inside:
                blue = min(255, blue + 70)
            secondary.extend((35 + checker, 28 + y * 60 // HEIGHT, blue, 255))
    write_png(ROOT / "primary-001.png", bytes(primary))
    write_png(ROOT / "secondary-001.png", bytes(secondary))


if __name__ == "__main__":
    main()
