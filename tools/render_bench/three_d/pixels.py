"""Verify saved 3D captures. Coordinates are zero-based from the top left.

Probe colours are stored bytes. A probe describes a pixel at a projected centre.
Use separate counters for the primitives and lights the GPU accepted.
"""

import math
from pathlib import Path
import struct
import zlib


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _unfilter(data, width, height, channels):
    stride = width * channels
    previous = bytes(stride)
    decoded = bytearray()
    for pos in range(0, (stride + 1) * height, stride + 1):
        method = data[pos]
        _require(method <= 4, "unknown PNG row filter")
        row = bytearray(data[pos + 1:pos + 1 + stride])
        if method == 2 and not any(row):
            row = previous
        elif method:
            for i, value in enumerate(row):
                left = row[i - channels] if i >= channels else 0
                up = previous[i]
                if method == 1:
                    prediction = left
                elif method == 2:
                    prediction = up
                elif method == 3:
                    prediction = (left + up) // 2
                else:
                    corner = previous[i - channels] if i >= channels else 0
                    a, b = abs(up - corner), abs(left - corner)
                    c = abs(left + up - 2 * corner)
                    prediction = left if a <= b and a <= c else up if b <= c else corner
                row[i] = (value + prediction) & 255
        decoded.extend(row)
        previous = row
    return decoded


def _decode(png, width, height, channels):
    """Accept one non-interlaced 8-bit RGB canvas or RGBA offscreen image."""
    _require(png.startswith(b"\x89PNG\r\n\x1a\n"), "invalid PNG signature")
    expected = struct.pack(">IIBBBBB", width, height, 8, 6 if channels == 4 else 2, 0, 0, 0)
    pos = 8
    stream = bytearray()
    previous = None
    started = False
    while True:
        _require(pos + 12 <= len(png), "truncated PNG chunk")
        length, tag = struct.unpack_from(">I4s", png, pos)
        end = pos + 8 + length
        _require(end + 4 <= len(png), "PNG chunk exceeds file length")
        _require(zlib.crc32(png[pos + 4:end]) == struct.unpack_from(">I", png, end)[0],
                 "PNG chunk CRC mismatch")
        if pos == 8:
            _require(tag == b"IHDR" and png[pos + 8:end] == expected, "wrong PNG dimensions or format")
        elif tag == b"IDAT":
            _require(previous == b"IDAT" or not started, "nonconsecutive PNG image chunks")
            started = True
            stream.extend(png[pos + 8:end])
        elif tag == b"IEND":
            _require(length == 0 and end + 4 == len(png) and stream, "invalid PNG end")
            break
        else:
            _require(tag.isalpha() and tag[0] & 32 and not tag[2] & 32 and
                     tag not in (b"tRNS", b"acTL", b"fcTL", b"fdAT"), "unsupported PNG chunk")
        previous = tag
        pos = end + 4

    size = height * (1 + width * channels)
    decoder = zlib.decompressobj()
    try:
        rows = decoder.decompress(stream, size + 1)
    except zlib.error as error:
        raise ValueError("corrupt PNG image stream") from error
    _require(len(rows) == size and decoder.eof and not decoder.unused_data,
             "wrong PNG stream length or trailing data")
    return _unfilter(rows, width, height, channels)


def _read(path, width, height, channels):
    # More than twice the largest uncompressed gate capture (1280 × 720 RGBA).
    limit = 8 * 1024 * 1024
    with path.open("rb") as source:
        png = source.read(limit + 1)
    _require(len(png) <= limit, "PNG exceeds 8 MiB capture limit")
    if channels is None:
        # Chromium can also return an RGBA surface. Preserve its alpha evidence,
        # especially on a failed presentation. _decode verifies the full IHDR.
        channels = 4 if png[25:26] == b"\x06" else 3
    return _decode(png, width, height, channels)


def _boxes(scene, sample):
    # 9 metres over 720 pixels. Each grid cell spans 34 × 18 pixels.
    count = 1024 if scene == "grid" else 64
    expected = [137, 188, 225]
    wrong = []
    nonblack_gaps = 0
    for index in range(count):
        x, y = 113 + index % 32 * 34, 81 + index // 32 * 18
        rgb = sample(x, y)["rgba"][:3]
        if any(abs(a - b) > 2 for a, b in zip(rgb, expected)):
            wrong.append(index + 1)
        nonblack_gaps += any(sample(x + 17, y)["rgba"][:3])
    result = dict(centres=count, matching_centres=count - len(wrong),
                  expected_rgb=expected, channel_tolerance=2, mismatched_item_ids=wrong,
                  nonblack_right_gap_pixels=nonblack_gaps)
    if scene != "grid":
        centre = sample(640, 360)
        r, g, b, _ = centre["rgba"]
        result["extra_box"] = dict(**centre, submitted=scene == "objects65",
                                   matches_red=r >= 253 and max(g, b) <= 2)
    return result


def _probes(scene, tick, width, height, raw):
    def sample(x, y):
        _require(0 <= x < width and 0 <= y < height, "probe outside image")
        pos = (y * width + x) * 4
        return dict(xy=[x, y], rgba=list(raw[pos:pos + 4]))

    if scene in ("grid", "objects64", "objects65"):
        return _boxes(scene, sample)

    # Both perspective fixtures face -Z and pitch down with no yaw or roll.
    if scene == "lights48":
        eye_y, eye_z, drop, run, fov = 4, 2, 4, 9, 50
    else:
        eye_y, eye_z, drop, run, fov = 2.35, 6.2, 1, 9.4, 44
    offset = min(tick, 150 - tick) / 300 if tick <= 225 else (tick - 300) / 300
    focal = height / (2 * math.tan(math.radians(fov / 2)))

    def project(x, y, z):
        distance, down = eye_z - z, eye_y - y
        factor = focal / (run * distance + drop * down)
        return sample(math.floor(width / 2 + (x - offset) * math.hypot(run, drop) * factor),
                      math.floor(height / 2 + (run * down - drop * distance) * factor))

    if scene == "lights48":
        # Match gpu_3d_m5.rs at the floor directly below each tied candidate.
        red, blue = project(-2.2, 0, -8.5), project(2.2, 0, -8.5)
        r, _, b, _ = red["rgba"]
        return dict(red_floor=red, blue_floor=blue, red_matches_m5=r > 140 and b < 60,
                    blue_matches_m5=blue["rgba"] == [0, 0, 0, 255])
    return dict(left_orb=project(-1.75, .92, .35), right_orb=project(1.75, .92, .35),
                pane=project(0, 1.48, -1.25), mirrored_fin=project(1.75 * .58, .52, .95),
                left_core=project(-2.35, .48, 1.55), right_core=project(2.35, .48, 1.55))


def _nonblack(rgb):
    return sum(pixel != (0, 0, 0) for pixel in struct.iter_unpack("BBB", rgb))


def inspect(path: Path, report: dict) -> dict:
    """Check PNG against raw bytes. compare.read_run checks the raw digest.

    Canvas differences count pixels with any changed RGB byte, excluding alpha.
    The maximum is the largest absolute channel difference in [0, 255].
    Missing canvas evidence is null. Picture differences remain observations.
    """
    width, height, scene, tick = (report.get(k) for k in ("width", "height", "scene", "tick"))
    if scene in ("grid", "objects64", "objects65"):
        expected = (1280, 720)
    elif scene == "lights48":
        expected = (240, 160)
    elif scene in ("flat", "lit", "motion", "resize", "recovery", "fog", "clear"):
        expected = (320, 180)
    else:
        raise ValueError("unknown scene")
    _require(type(width) is int and type(height) is int and (width, height) == expected,
             "invalid capture dimensions")
    _require(type(tick) is int and 0 <= tick <= (300 if scene == "motion" else 0), "invalid tick")
    pixels = width * height
    with path.with_suffix(".rgba").open("rb") as source:
        raw = source.read(4 * pixels + 1)
    _require(len(raw) == pixels * 4, "wrong RGBA length")
    _require(_read(path.with_suffix(".png"), width, height, 4) == raw, "PNG differs from RGBA")
    rgb = bytearray(raw)
    del rgb[3::4]
    canvas = None
    canvas_nonopaque = None
    try:
        screen = _read(path.with_suffix(".canvas.png"), width, height, None)
    except FileNotFoundError:
        pass
    else:
        canvas_nonopaque = 0
        if len(screen) == pixels * 4:
            canvas_nonopaque = pixels - screen[3::4].count(255)
            del screen[3::4]
        if screen == rgb:
            canvas = dict(changed_pixels=0, max_channel_delta=0)
        else:
            delta = bytes(abs(a - b) for a, b in zip(screen, rgb, strict=True))
            canvas = dict(changed_pixels=_nonblack(delta), max_channel_delta=max(delta))
    return dict(png_matches_rgba=True, nonuniform_rgb=rgb != rgb[:3] * pixels,
                nonblack_pixels=_nonblack(rgb), nonopaque_pixels=pixels - raw[3::4].count(255),
                canvas_rgb=canvas, canvas_nonopaque_pixels=canvas_nonopaque,
                probes=_probes(scene, tick, width, height, raw))
