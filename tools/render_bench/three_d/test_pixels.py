"""Run with python3 -B tools/render_bench/three_d/test_pixels.py."""

from io import BytesIO
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch
import zlib

if __package__:
    from . import pixels
else:
    import pixels


def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def png(width, height, channels, rows, tail=b""):
    header = struct.pack(">IIBBBBB", width, height, 8, 6 if channels == 4 else 2, 0, 0, 0)
    data = zlib.compress(rows) + tail
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", data[:3])
            + chunk(b"IDAT", data[3:]) + chunk(b"IEND", b""))


def capture(scene, width, height, *, probes=(), tick=0, canvas=None, override=None):
    raw = bytearray(b"\0\0\0\xff" * (width * height))
    for x, y, color in probes:
        pos = (y * width + x) * 4
        raw[pos:pos + 4] = bytes(color)

    def encode(data, channels):
        stride = width * channels
        rows = b"".join(b"\0" + data[i:i + stride] for i in range(0, len(data), stride))
        return png(width, height, channels, rows)

    files = {"run.rgba": raw, "run.png": encode(raw, 4)}
    if canvas is not None:
        files["run.canvas.png"] = encode(canvas, 3)
    if override:
        files.update(override)

    def reader(path, mode):
        if path.name not in files:
            raise FileNotFoundError(path)
        return BytesIO(files[path.name])

    with patch.object(Path, "open", reader):
        return pixels.inspect(Path("run.json"), dict(scene=scene, width=width, height=height, tick=tick))


class PixelTests(unittest.TestCase):
    def test_transparent_screen_is_a_failed_presentation_even_for_identical_rgb(self):
        transparent = png(320, 180, 4, bytes(180 * (1 + 320 * 4)))
        check = capture("flat", 320, 180, override={"run.canvas.png":transparent})
        self.assertEqual(check["canvas_nonopaque_pixels"], 320 * 180)
        self.assertEqual(check["nonopaque_pixels"], 0)
        self.assertEqual(check["canvas_rgb"]["changed_pixels"], 0)

    def test_rgb_filters_and_split_chunks(self):
        first = bytes([10, 20, 30, 40, 50, 60])
        second = bytes([20, 30, 40, 50, 60, 70])
        rows = (b"\x00" + first + bytes([1, 10, 20, 30, 30, 30, 30])
                + bytes([2] + [10] * 6) + bytes([3, 10, 15, 20, 15, 15, 15])
                + b"\x04" + bytes(6))
        self.assertEqual(pixels._decode(png(2, 5, 3, rows), 2, 5, 3), first * 2 + second * 3)

    def test_corrupt_images_are_refused(self):
        rows = bytes(5)
        valid = png(1, 1, 4, rows)
        for bad in (valid[:-1], valid + b"extra", valid[:30] + b"x" + valid[31:],
                    png(1, 1, 3, bytes(4)), png(1, 1, 4, b"\x05" + bytes(4)),
                    png(1, 1, 4, rows[:-1]), png(1, 1, 4, rows * 1000),
                    png(1, 1, 4, rows, zlib.compress(rows))):
            with self.assertRaises(ValueError):
                pixels._decode(bad, 1, 1, 4)
        with self.assertRaisesRegex(ValueError, "differs from RGBA"):
            capture("flat", 320, 180, override={"run.rgba": bytes(320 * 180 * 4)})
        with self.assertRaisesRegex(ValueError, "signature"):
            capture("flat", 320, 180, override={"run.canvas.png": b"bad"})
        with self.assertRaisesRegex(ValueError, "dimensions"):
            capture("flat", 321, 180)
        with self.assertRaisesRegex(ValueError, "tick"):
            capture("flat", 320, 180, tick=False)

    def test_alpha_blank_and_canvas_are_independent(self):
        blank = capture("flat", 320, 180)
        self.assertFalse(blank["nonuniform_rgb"])
        self.assertEqual(blank["nonblack_pixels"], 0)
        self.assertIsNone(blank["canvas_rgb"])
        rgb = bytes([3, 0, 7, 0, 0, 1]) + bytes(320 * 180 * 3 - 6)
        result = capture("flat", 320, 180, probes=[(0, 0, [1, 2, 3, 4])], canvas=rgb)
        self.assertTrue(result["png_matches_rgba"])
        self.assertTrue(result["nonuniform_rgb"])
        self.assertEqual(result["nonblack_pixels"], 1)
        self.assertEqual(result["nonopaque_pixels"], 1)
        self.assertEqual(result["canvas_rgb"], dict(changed_pixels=2, max_channel_delta=4))
        self.assertEqual(result, json.loads(json.dumps(result)))
        alpha = capture("flat", 320, 180, probes=[(0, 0, [0, 0, 0, 0])], canvas=bytes(len(rgb)))
        self.assertEqual(alpha["nonopaque_pixels"], 1)
        self.assertEqual(alpha["canvas_rgb"], dict(changed_pixels=0, max_channel_delta=0))

    def test_every_grid_centre_and_gap(self):
        points = [(113 + 34 * col, 81 + 18 * row, [135, 188, 227, 255])
                  for row in range(32) for col in range(32)]
        points[-1] = (1167, 639, [134, 188, 225, 255])
        points.append((130, 81, [0, 0, 1, 255]))
        result = capture("grid", 1280, 720, probes=points)["probes"]
        self.assertEqual(result["centres"], 1024)
        self.assertEqual(result["matching_centres"], 1023)
        self.assertEqual(result["mismatched_item_ids"], [1024])
        self.assertEqual(result["nonblack_right_gap_pixels"], 1)

    def test_dropped_item_and_tied_lights_are_observations(self):
        for name, red in [("objects64", False), ("objects65", False), ("objects65", True)]:
            extra = [(640, 360, [255, 0, 0, 255])] if red else []
            result = capture(name, 1280, 720, probes=extra)["probes"]
            self.assertEqual(result["centres"], 64)
            self.assertEqual(result["extra_box"]["submitted"], name == "objects65")
            self.assertEqual(result["extra_box"]["matches_red"], red)
        tie = capture("lights48", 240, 160, probes=[(86, 70, [141, 0, 59, 255])])["probes"]
        self.assertTrue(tie["red_matches_m5"])
        self.assertTrue(tie["blue_matches_m5"])
        self.assertEqual(tie["blue_floor"]["xy"], [153, 70])
        dropped = capture("lights48", 240, 160)["probes"]
        self.assertFalse(dropped["red_matches_m5"])

    def test_motion_projects_the_same_landmark_at_both_endpoints(self):
        def point(tick):
            return capture("motion", 320, 180, tick=tick)["probes"]["left_orb"]["xy"]
        self.assertEqual(point(0), point(300))
        self.assertLess(point(75)[0], point(0)[0])
        self.assertGreater(point(225)[0], point(0)[0])


if __name__ == "__main__":
    unittest.main()
