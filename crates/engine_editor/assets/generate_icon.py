"""Render the original Patina Studio mark with the Python standard library.

Run python3 generate_icon.py to regenerate the assets, or pass --check to
verify them without writing. The desktop build consumes the checked-in files.
"""
import argparse
from pathlib import Path
from struct import pack
import zlib

ASSETS = Path(__file__).resolve().parent
SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)


def ramp(start, end):
    """One precomputed palette per folded face, from lit edge to shadow."""
    a, b = bytes.fromhex(start), bytes.fromhex(end)
    return [tuple((x * (255 - t) + y * t + 127) // 255 for x, y in zip(a, b))
            for t in range(256)]


TILE = ramp("17444B", "071726")
RIM = ramp("437174", "163039")
TOP_EDGE = ramp("9AFED3", "61ECC8")
SIDE_EDGE = ramp("27B9A6", "117C77")
COPPER_EDGE = ramp("FFDEA3", "FFBC84")
CROWN = ramp("BFFFE4", "61ECC8")
STEM = ramp("239C98", "0A5A63")
RIBBON = ramp("5CF5C5", "12AE9E")
TURN = ramp("13BAA4", "097675")
COPPER = ramp("FFC585", "E67742")
FOLD = ramp("D6733F", "9B3F2A")


def face(x, y):
    """A folded P. Both diagonal axes rise one unit for every two across."""
    u, v = y + x / 2, y - x / 2
    if 96 <= u < 128 and -48 <= v < 48:
        return CROWN[int(x)]
    if 48 <= x < 80 and 48 <= v < 188:
        return (SIDE_EDGE if x >= 78 else STEM)[int(y)]
    if 80 <= x < 120 and 128 <= u < 268:
        return (TOP_EDGE if u < 130 else RIBBON)[int(y)]
    if 120 <= x < 216:
        if 128 <= u < 168 and v >= -48:
            return (TOP_EDGE if u < 130 else RIBBON)[int(y)]
        if x >= 180 and 168 <= u < 202:
            return TURN[int((u - 168) * 7)]
        if 202 <= u < 238:
            if v < 22:
                return FOLD[int((x - 180) * 6)]
            palette = COPPER_EDGE if u < 204 else COPPER
            return palette[int((u - 202) * 5 + (x - 120) / 2)]
    return None


def sample(x, y):
    # Rounded petrol tile, a narrow lit rim and a low relief shadow.
    dx, dy = max(0, abs(x - 128) - 72), max(0, abs(y - 128) - 72)
    distance = dx * dx + dy * dy
    if distance > 56 * 56:
        return None
    depth = int((x + 2 * y) / 3)
    if distance > 54 * 54:
        return RIM[depth]
    mark = face(x, y)
    if mark:
        return mark
    if face(x - 2, y - 6):
        return (6, 25, 32)
    return TILE[depth]


def raster(size):
    # Area sample each size directly. Average visible colours separately
    # from coverage so transparent corners have no black or white fringe.
    grid = max(4, 256 // size)
    scale = 256 / (size * grid)
    samples = [[(pixel * grid + i + 0.5) * scale for i in range(grid)]
               for pixel in range(size)]
    pixels = bytearray()
    for ys in samples:
        for xs in samples:
            r = g = b = hits = 0
            for y in ys:
                for x in xs:
                    colour = sample(x, y)
                    if colour:
                        r += colour[0]
                        g += colour[1]
                        b += colour[2]
                        hits += 1
            n = max(1, hits)
            pixels.extend(((r + n // 2) // n, (g + n // 2) // n, (b + n // 2) // n,
                           (255 * hits + grid * grid // 2) // (grid * grid)))
    return bytes(pixels)


def chunk(kind, data):
    return pack(">I", len(data)) + kind + data + pack(">I", zlib.crc32(kind + data))


def png(side, rgba):
    header = pack(">IIBBBBB", side, side, 8, 6, 0, 0, 0)
    pitch = side * 4
    lines = b"".join(b"\0" + rgba[i:i + pitch] for i in range(0, len(rgba), pitch))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(lines, 9)) + chunk(b"IEND", b""))


def bitmap(side, rgba):
    # Legacy icon frames use bottom-up BGRA scanlines and a monochrome
    # transparency mask. Both bitmaps count towards the header height.
    header = pack("<IiiHHIIiiII", 40, side, side * 2, 1, 32, 0, len(rgba), 0, 0, 0, 0)
    stride = ((side + 31) // 32) * 4
    mask = bytearray(stride * side)
    bgra = bytearray()
    for row in range(side):
        for col in range(side):
            offset = ((side - 1 - row) * side + col) * 4
            r, g, b, a = rgba[offset:offset + 4]
            bgra.extend((b, g, r, a))
            if not a:
                mask[row * stride + col // 8] |= 0x80 >> (col % 8)
    return header + bgra + mask


def assets():
    directory = bytearray(pack("<HHH", 0, 1, len(SIZES)))
    data = bytearray()
    first = 6 + 16 * len(SIZES)
    for side in SIZES:
        pixels = raster(side)
        frame = bitmap(side, pixels) if side < 96 else png(side, pixels)
        extent = 0 if side == 256 else side
        directory.extend(pack("<BBBBHHII", extent, extent, 0, 0, 1, 32,
                              len(frame), first + len(data)))
        data.extend(frame)
        if side == 256:
            yield "patina.png", frame
    yield "patina.ico", bytes(directory + data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, payload in assets():
        path = ASSETS / name
        if args.check:
            if path.read_bytes() != payload:
                raise SystemExit(f"{name} is out of date. Run python3 generate_icon.py.")
        else:
            path.write_bytes(payload)
