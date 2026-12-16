"""Refresh the README image from the current checkout with python3 tools/capture_studio.py.

Requires Studio's native build prerequisites, a headless wgpu adapter and ffmpeg.
Review the resulting PNG at README width for readable Files, map and guide tabs.
"""

import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "target"
IMAGE = ROOT / "docs/screenshots/patina-studio-files-map.png"
# Wide enough for the full Files panel, small enough for readable labels in the README.
WIDTH, HEIGHT = 1184, 752


def build_studio():
    # Use Cargo's actual artifact, even when several profiles or target triples exist.
    build = subprocess.run(
        ["cargo", "build", "--locked", "-p", "engine_editor", "--bin", "patina-studio",
         "--message-format=json-render-diagnostics"],
        cwd=ROOT, env=dict(os.environ, CARGO_INCREMENTAL="0", CARGO_TARGET_DIR=str(TARGET)),
        check=True, stdout=subprocess.PIPE, timeout=1800,
    )
    for line in build.stdout.splitlines():
        item = json.loads(line)
        if item["reason"] == "compiler-artifact" and item["target"]["name"] == "patina-studio":
            return Path(item["executable"])
    raise RuntimeError("Cargo did not produce the Studio executable")


def verify(png):
    with png.open("rb") as stream:
        header = stream.read(26)
    if header != b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + struct.pack(">IIBB", WIDTH, HEIGHT, 8, 6):
        raise ValueError(f"Expected a {WIDTH}x{HEIGHT} RGBA8 Studio PNG")

    # Decode only for inspection. Publish the original Studio bytes.
    pixels = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(png),
         "-frames:v", "1", "-pix_fmt", "rgba", "-f", "rawvideo", "-"],
        timeout=30,
    )
    if len(pixels) != WIDTH * HEIGHT * 4:
        raise ValueError("Incomplete Studio image")

    def region(left, top, right, bottom):
        for y in range(top, bottom, 2):
            for x in range(left, right, 2):
                i = (y * WIDTH + x) * 4
                if pixels[i + 3] == 255:
                    yield pixels[i:i + 3]

    # Check the teal Files selection, copper Play button and meadow separately.
    # A default Map rail or clipped window can still have plenty of green pixels.
    files = sum(g > 110 and g > r + 35 and b > r + 20
                for r, g, b in region(0, 90, 55, 140))
    play = sum(r > 150 and r > g + 40 and g > b + 20
               for r, g, b in region(WIDTH - 150, 20, WIDTH, 100))
    meadow = sum(g > 60 and g > max(r, b)
                 for r, g, b in region(WIDTH // 3, HEIGHT // 4, 3 * WIDTH // 4, 3 * HEIGHT // 4))
    if files < 20 or play < 300 or meadow < 5000:
        raise ValueError(f"Check the Files panel, Play button and map ({files=}, {play=}, {meadow=})")
    print(f"Checked {WIDTH}x{HEIGHT} RGBA8 ({files=}, {play=}, {meadow=})")


def main():
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is required to check the captured PNG before publishing.")
    studio = build_studio()
    # Stage beside the destination so replacement stays atomic even on a separate build volume.
    with tempfile.TemporaryDirectory(dir=IMAGE.parent, prefix=".studio-capture-") as work:
        png = Path(work) / IMAGE.name
        # Keep the built-in Meadowbrook, without opening or saving a user's project.
        subprocess.run(
            [studio, "--headless", "--files-demo", "--simple", "--theme", "dark",
             "--size", f"{WIDTH}x{HEIGHT}", "--ui-zoom", "1", "--screenshot", png],
            cwd=work, check=True, timeout=120,
        )
        verify(png)
        png.replace(IMAGE)
    print(f"Updated {IMAGE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
