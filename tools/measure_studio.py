#!/usr/bin/env python3
"""Measure native Studio on a private Linux Xvfb display (Python 3.11+).

Use a trusted Studio executable and a clean Meadowbrook project. The source is
read only. Every launch gets a verified copy, private HOME and a new display.
Linux requires Xvfb, libX11, libXtst, libXdamage and a Vulkan driver.
Use --icd system --expect-adapter NAME to check a different local adapter.
Timings end when the pixels are visible to X11 readback.

Run the 1280x800 Studio workspace in the dark theme from the repository root:
  python3 tools/measure_studio.py --binary target/release/patina-studio \\
    --project tools/distribution/templates/Meadowbrook --output target/timing-a \\
    --cold 5 --warm 10 --active 5 --reps 5

For a matched run, add --paired-baseline PATH with the older Files/Tiles
binary. The same probe alternates launch order across the two programs, with
separate cold and warm caches, the same Meadowbrook input and equivalent
pointer positions at 1280x800. Both paint Ground (-10,-6) at 100% zoom.
Inspect the saved proof images before comparing results. The per-layout
--preset switch remains available for single runs and calibration.

When the layout changes, run with --layout-only and a fresh output path.
Use --step move:311,266 --step click:311,266 to inspect the brush and tile,
or --step key:F5 --step key:Escape to inspect the Play and Edit screens.
Use --print-geometry for the chosen preset. Supply any overrides as a
JSON object via --geometry. Points use [x,y], rectangles [x,y,width,height],
and the pan scanline [x,y,width]. Recheck proof PNGs when comparing layouts.

timings.json schema v1 retains the earlier per-run first_useful_ms,
selected_row_layout_ms, latency_ms arrays and windows (elapsed_ms, CPU as
percent of one core, damage and pan observations). stats contains nearest-rank
percentiles over completed runs only. A failed or interrupted run is not a
score. Use --summarize to read an existing successful timing report offline.
Older Files/Tiles times cover a different action from the current Files/Objects
tabs. Compare like-for-like interactions and review the saved layout images.
The first brush hover starts at the initial pointer. Repeat hovers start at
Undo. Both are included in brush_hover_ms and also summarized separately.

A baseline built before map version 4 cannot open the current template. Give it
--baseline-project testdata/upgrade/preview2/Meadowbrook, the same map at version 3.
The two projects must hold the same data apart from the map's schema_version.
"""
import argparse
import contextlib
import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import select
import shutil
import statistics
import struct
import subprocess
import sys
import time
import zlib


# Pixel probes are deliberately explicit: resizing doesn't scale dock widths.
GEOMETRY = {
    "pointer": [440, 242],
    "meadow": [295, 253, 640, 384],
    "play_button": [918, 48, 82, 31],
    "play_pixel": [924, 52],
    "selected_map": [14, 182, 238, 34],
    # Ground (-10,-6), translated with the meadow by (-214,-14) from the
    # baseline brush [525,280] and sample [527,288]. Both use 100% zoom.
    "brush": [311, 266],
    "tile_pixel": [313, 274],
    "dirty_pixel": [17, 782],
    "undo": [166, 63],
    "objects_tab": [123, 291],
    "objects_highlight": [92, 277, 76, 12],
    "files_tab": [49, 291],
    "files_highlight": [21, 419, 227, 18],
    "before_play": [427, 214],
    "play_map_pixel": [792, 207],
    "pan": [595, 509],
    "pan_scanline": [277, 278, 365],
}
# Keep the earlier Files/Tiles targets independent of workspace layout changes.
BASELINE_GEOMETRY = {
    "pointer": [440, 242],
    "meadow": [525, 281, 590, 340],
    "play_button": [1153, 52, 110, 31],
    "play_pixel": [1161, 54],
    "selected_map": [75, 323, 279, 16],
    "brush": [525, 280],
    "tile_pixel": [527, 288],
    "dirty_pixel": [272, 58],
    "undo": [1080, 155],
    "tiles_tab": [24, 67],
    "tiles_thumbnail": [240, 292, 95, 26],
    "files_tab": [23, 118],
    "files_highlight": [259, 322, 48, 10],
    "before_play": [427, 214],
    "play_map_pixel": [792, 207],
    "pan": [595, 509],
    "pan_scanline": [398, 278, 365],
}
PRESETS = {"workspace": GEOMETRY, "baseline": BASELINE_GEOMETRY}
# Position both cursors relative to the same 20x12 grid. The clean selected
# file row's lower strip distinguishes the settled layout from the first
# transient frame. The Files tab stays put when the dirty badge shifts rows.
MATCHED = {
    "baseline": {
        "pointer": [654, 256], "meadow": [509, 267, 640, 384],
        "play_button": [1153, 52, 82, 31], "before_play": [641, 228],
        "pan": [809, 523], "pan_scanline": [491, 278, 365],
        "ready_row": [259, 331, 48, 10], "files_panel": [8, 97, 37, 20],
    },
    "workspace": {
        "pan_scanline": [277, 264, 365],
        "ready_row": [117, 432, 48, 10], "files_panel": [14, 281, 37, 20],
    },
}
PAN_SPAN = 72
CLOCK = time.perf_counter_ns
EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def elapsed(start):
    return round((CLOCK() - start) / 1e6, 3)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def manifest(root):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Use a project with regular files, found {path}")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = sha(path)
    return files


def save_png(path, raw, size):
    """Write the checked BGRX readback as lossless RGB without extra packages."""
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data)))

    w, h = size
    rgb = bytearray(3 * w * h)
    rgb[0::3], rgb[1::3], rgb[2::3] = raw[2::4], raw[1::4], raw[0::4]
    rows = b"".join(b"\0" + rgb[i:i + 3*w] for i in range(0, len(rgb), 3*w))
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(rows, 2)) + chunk(b"IEND", b""))


# Native Xlib ABI. XIDs and Time are unsigned long in Xlib, regardless of
# pointer width. No native handles or lengths are serialized as measurements.
I, U, XID = c.c_int, c.c_uint, c.c_ulong
Ptr = c.POINTER


class Display(c.Structure):
    pass


class Image(c.Structure):
    _fields_ = ([(k, I) for k in "w h xoffset format".split()]
                + [("data", Ptr(c.c_char))]
                + [(k, I) for k in "byte_order unit bit_order pad depth stride bpp".split()]
                + [(k, XID) for k in "red green blue".split()])


class Rect(c.Structure):
    _fields_ = [("x", c.c_short), ("y", c.c_short), ("w", c.c_ushort), ("h", c.c_ushort)]


class Damage(c.Structure):
    _fields_ = [("type", I), ("serial", XID), ("send", I), ("display", Ptr(Display)),
                ("drawable", XID), ("damage", XID), ("level", I), ("more", I),
                ("time", XID), ("area", Rect), ("geometry", Rect)]


class Event(c.Union):
    _fields_ = [("pad", c.c_long * 24), ("event", Damage)]  # XEvent in Xlib.h


def bind(library, name, result, *args):
    function = getattr(library, name)
    function.argtypes = args
    function.restype = result
    return function


class Desktop:
    """Use only the server-selected display made inside private_desktop."""

    def __init__(self, display, size):
        x = c.CDLL("libX11.so.6")
        test = c.CDLL("libXtst.so.6")
        damage = c.CDLL("libXdamage.so.1")
        d = Ptr(Display)
        self.close_display = bind(x, "XCloseDisplay", I, d)
        self.flush = bind(x, "XFlush", I, d)
        self.sync = bind(x, "XSync", I, d, I)
        self.get_image = bind(x, "XGetImage", Ptr(Image), d, XID, I, I, U, U, XID, I)
        self.destroy_image = bind(x, "XDestroyImage", I, Ptr(Image))
        self.motion = bind(test, "XTestFakeMotionEvent", I, d, I, I, I, XID)
        self.press = bind(test, "XTestFakeButtonEvent", I, d, U, I, XID)
        self.key = bind(test, "XTestFakeKeyEvent", I, d, U, I, XID)
        self.keycode = bind(x, "XKeysymToKeycode", c.c_ubyte, d, XID)
        self.keysym = bind(x, "XStringToKeysym", XID, c.c_char_p)
        self.tree = bind(x, "XQueryTree", I, d, XID, Ptr(XID), Ptr(XID), Ptr(Ptr(XID)), Ptr(U))
        self.geometry = bind(x, "XGetGeometry", I, d, XID, Ptr(XID), Ptr(I), Ptr(I),
                             Ptr(U), Ptr(U), Ptr(U), Ptr(U))
        self.free = bind(x, "XFree", I, Ptr(XID))
        self.focus = bind(x, "XSetInputFocus", I, d, XID, I, XID)
        self.watch = bind(damage, "XDamageCreate", XID, d, XID, I)
        self.pending = bind(x, "XPending", I, d)
        self.next_event = bind(x, "XNextEvent", I, d, Ptr(Event))
        query_damage = bind(damage, "XDamageQueryExtension", I, d, Ptr(I), Ptr(I))
        query_test = bind(test, "XTestQueryExtension", I, d, Ptr(I), Ptr(I), Ptr(I), Ptr(I))
        self.conn = bind(x, "XOpenDisplay", d, c.c_char_p)(display.encode("ascii"))
        if not self.conn:
            raise RuntimeError("Cannot open the private display")
        self.size = size
        self.root = bind(x, "XDefaultRootWindow", XID, d)(self.conn)
        self.socket = bind(x, "XConnectionNumber", I, d)(self.conn)
        event = I()
        if not query_test(self.conn, I(), I(), I(), I()) or not query_damage(self.conn, event, I()):
            self.close()
            raise RuntimeError("Xvfb requires XTEST and DAMAGE extensions")
        self.damage_type = event.value

    def close(self):
        self.close_display(self.conn)

    def focus_studio(self):
        root, parent, windows, count = XID(), XID(), Ptr(XID)(), U()
        if not self.tree(self.conn, self.root, root, parent, c.byref(windows), count):
            raise RuntimeError("XQueryTree failed")
        matches = []
        try:
            for index in range(count.value):
                x, y, w, h = I(), I(), U(), U()
                window = windows[index]
                if self.geometry(self.conn, window, root, x, y, w, h, U(), U()):
                    if (x.value, y.value) == (0, 0) and (w.value, h.value) == self.size:
                        matches.append(window)
        finally:
            if windows:
                self.free(windows)
        if len(matches) != 1:
            raise RuntimeError("Expected one Studio window covering the private display")
        self.focus(self.conn, matches[0], 1, 0)
        self.damage_id = self.watch(self.conn, matches[0], 0)
        self.sync(self.conn, 0)

    def events(self):
        """Return full-window XDamage ticks, keeping partial notifications distinct."""
        event, full, partial = Event(), [], 0
        while self.pending(self.conn):
            self.next_event(self.conn, event)
            e = event.event
            if e.type == self.damage_type and e.damage == self.damage_id:
                if (e.area.w, e.area.h) == self.size:
                    full.append(e.time)
                else:
                    partial += 1
        return full, partial

    def drain(self):
        self.sync(self.conn, 0)
        return self.events()

    def pixels(self, x=0, y=0, w=None, h=None):
        if w is None and h is None:
            w, h = self.size
        width, height = self.size
        if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
            raise ValueError(f"Pixel region outside {self.size}: {(x, y, w, h)}")
        image = self.get_image(self.conn, self.root, x, y, w, h, 0xffffff, 2)
        if not image:
            raise RuntimeError("XGetImage returned no pixels")
        try:
            im = image.contents
            fmt = (im.w, im.h, im.stride, im.bpp, im.byte_order, im.depth, im.red, im.green, im.blue)
            if not im.data or fmt != (w, h, 4*w, 32, 0, 24, 0xff0000, 0xff00, 0xff):
                raise RuntimeError(f"Expected depth 24 BGRX XImage, got {fmt}")
            # The validated screen cap bounds every read to at most 64 MiB.
            return c.string_at(im.data, 4 * w * h)
        finally:
            self.destroy_image(image)

    def move(self, x, y):
        if not (0 <= x < self.size[0] and 0 <= y < self.size[1]):
            raise ValueError(f"Motion outside {self.size}: {(x, y)}")
        if not self.motion(self.conn, 0, x, y, 0):
            raise RuntimeError("XTest motion failed")
        self.flush(self.conn)

    def button(self, button, down):
        if not self.press(self.conn, button, down, 0):
            raise RuntimeError("XTest button failed")
        self.flush(self.conn)

    def click(self):
        self.button(1, True)
        self.button(1, False)

    def tap(self, name):
        code = self.keycode(self.conn, self.keysym(name.encode("ascii")))
        for pressed in (1, 0):
            if not code or not self.key(self.conn, code, pressed, 0):
                raise RuntimeError(f"XTest key failed: {name}")
            self.flush(self.conn)


def environment(work, args, cache):
    env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "RUST_LOG": "warn,engine_editor=info"}
    for key in ("HOME", "TMPDIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
                "XDG_STATE_HOME", "XDG_RUNTIME_DIR", "XDG_CACHE_HOME"):
        path = cache if key == "XDG_CACHE_HOME" else work / key
        path.mkdir(exist_ok=True, mode=0o700)
        env[key] = str(path)
    if args.icd:
        env["VK_DRIVER_FILES"] = str(args.icd)
        if args.expect_adapter == "llvmpipe":
            env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    return env


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextlib.contextmanager
def private_desktop(work, env, args):
    def field(value):
        return struct.pack(">H", len(value)) + value

    auth = work / "Xauthority"
    auth.write_bytes(b"\xff\xff" + field(b"") + field(b"") + field(b"MIT-MAGIC-COOKIE-1")
                     + field(os.urandom(16)))
    auth.chmod(0o600)
    env["XAUTHORITY"] = str(auth)
    width, height = args.size
    with contextlib.ExitStack() as stack:
        stack.callback(auth.unlink, missing_ok=True)
        read, write = os.pipe()
        stack.callback(os.close, read)
        log = stack.enter_context((work / "xvfb.log").open("wb"))
        cmd = [str(args.xvfb), "-displayfd", str(write), "-nolisten", "tcp", "-auth", str(auth),
               "-screen", "0", f"{width}x{height}x24", "-dpi", "96", "-noreset"]
        try:
            server = subprocess.Popen(cmd, pass_fds=(write,), env=env, cwd=work,
                                      stdout=log, stderr=log, stdin=subprocess.DEVNULL)
        finally:
            os.close(write)
        stack.callback(stop, server)
        if not select.select([read], [], [], args.startup_timeout)[0]:
            raise TimeoutError("Xvfb did not start")
        number = os.read(read, 64).strip()
        if not number.isdigit() or server.poll() is not None:
            raise RuntimeError("Xvfb did not supply a display number")
        env["DISPLAY"] = ":" + number.decode("ascii")
        # XOpenDisplay reads the client's cookie from the calling process.
        old = os.environ.get("XAUTHORITY")
        os.environ["XAUTHORITY"] = str(auth)
        try:
            desktop = Desktop(env["DISPLAY"], args.size)
        finally:
            if old is None:
                del os.environ["XAUTHORITY"]
            else:
                os.environ["XAUTHORITY"] = old
        stack.callback(desktop.close)
        yield desktop


def gates(raw, width, g):
    """Baseline probes sample every eighth row and eighth column."""
    def count(box, test):
        x, y, w, h = box
        return sum(test(*raw[i:i+3]) for row in range(y, y+h, 8)
                   for i in range((row*width+x)*4, (row*width+x+w)*4, 32))

    return {
        "meadow": count(g["meadow"], lambda b, g, r: g > 90 and g > max(r, b)),
        "play": count(g["play_button"], lambda b, g, r: r > 180 and r > g+40 and g > b+25),
        "selected_map": count(g["selected_map"], lambda b, g, r: g >= 60 and g-r > 20 and b > 53 and r < 60),
    }


def check_alive(child):
    if child.poll() is not None:
        raise RuntimeError(f"Studio exited with status {child.returncode}, see studio.log")


def highlighted_count(data):
    return sum(green > 60 and green > r+20 and b > 53 and r < 60
               for b, green, r in zip(data[::16], data[1::16], data[2::16]))


def startup(p, child, start, args, run):
    first = layout = None
    attempts = last = 0
    until = start + args.startup_timeout * 1e9
    while CLOCK() < until:
        check_alive(child)
        attempts += 1
        # An inexpensive copper-button check avoids reading the entire black
        # display for every poll while the adapter starts.
        if p.pixels(*args.geometry["play_pixel"], 4, 2)[2] > 170:
            raw = p.pixels()
            ms = elapsed(start)
            counts = gates(raw, p.size[0], args.geometry)
            if counts["meadow"] > 1250 and counts["play"] > 25:
                if first is None:
                    first = raw
                    run.update(first_useful_ms=ms, last_preceding_probe_ms=last,
                               first_gate_pixels=counts, first_probe_count=attempts)
                if counts["selected_map"] >= 25:
                    if layout is None:
                        layout = raw
                        run.update(selected_row_layout_ms=ms, layout_gate_pixels=counts)
                    if not args.paired_baseline:
                        return first, layout, None
                    # Same raw frame as the startup probes, no second round trip.
                    x, y, w, h = args.geometry["ready_row"]
                    stride = 4 * p.size[0]
                    strip = b"".join(raw[i:i+4*w] for i in
                                     range(y*stride + 4*x, (y+h)*stride + 4*x, stride))
                    points = highlighted_count(strip)
                    if points > 72:
                        run.update(files_ready_ms=ms, ready_row_samples=points)
                        return first, layout, raw
        last = elapsed(start)
        time.sleep(0.0015)
    raise TimeoutError("Startup gate failed. Inspect failure.png and adjust --geometry.")


def cpu_seconds(pid):
    # Linux /proc/<pid>/stat fields 14+15, after the final ')' of comm.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def window(elapsed_ms, cpu, full, partial):
    return {
        "elapsed_ms": elapsed_ms,
        "studio_cpu_pct_one_core": round(cpu * 100_000 / elapsed_ms, 2),
        "full_damage": len(full),
        "partial_damage": partial,
        # X11 uses a wrapping 32-bit server time in milliseconds.
        "damage_intervals_ms": [(b-a) % (1 << 32) for a, b in zip(full, full[1:])],
    }


def pan(p, child, g, seconds):
    left, y, width = g["pan_scanline"]

    def edge():
        green = p.pixels(left, y, width, 1)[1::4]
        for i, value in enumerate(green):
            if value > 150:
                return left + i
        raise RuntimeError("Pan scanline has no visible meadow edge")

    x, cy = g["pan"]
    p.move(x, cy)
    time.sleep(0.2)
    p.button(2, True)
    time.sleep(0.07)
    p.drain()
    positions, visible, sent, full, partial = [edge()], [], [], [], 0
    cpu = cpu_seconds(child.pid)
    start = deadline = CLOCK()
    interval = 5_000_000  # 200 Hz target input, no catch-up bursts.
    end = start + seconds * 1e9
    while CLOCK() < end:
        now = CLOCK()
        if now >= deadline:
            index = (now-start) // interval
            dx = PAN_SPAN - abs(PAN_SPAN - (index * 2) % (2 * PAN_SPAN))
            p.move(x + dx, cy)
            sent.append(round((now-start) / 1e6, 3))
            deadline = start + (index+1)*interval
        updates, other = p.events()
        if updates or other:
            full.extend(updates)
            partial += other
            observed = edge()
            if observed != positions[-1]:
                positions.append(observed)
                visible.append(elapsed(start))
        else:
            select.select([p.socket], [], [], max((deadline-CLOCK()) * 1e-9, 0))
    result = window(elapsed(start), cpu_seconds(child.pid)-cpu, full, partial)
    p.button(2, False)
    if len(visible) <= 5 or max(positions) - min(positions) <= 30:
        raise RuntimeError("Insufficient changed meadow pixels during pan")
    result.update(edge_count=len(visible), edge_x=positions, edge_ms=visible, motion_sent_ms=sent,
                  edge_intervals_ms=[round(b-a, 3) for a, b in zip(visible, visible[1:])])
    return result


def exercise(p, child, work, args, run, proof):
    g = args.geometry
    run.update(latency_ms={}, latency_damage_counts={}, windows={},
               latency_full_damage_counts={}, latency_partial_damage_counts={},
               paint_observed_ms={"dirt_tile": [], "dirty_marker": []})

    proof_frames = {}

    def capture(label):
        if proof:
            if args.paired_baseline:
                proof_frames[label] = p.pixels()
            else:
                save_png(work / (label + ".png"), p.pixels(), p.size)

    def observe(label):
        p.drain()
        cpu = cpu_seconds(child.pid)
        start = CLOCK()
        time.sleep(args.idle_secs)
        ms = elapsed(start)
        consumed = cpu_seconds(child.pid) - cpu
        run["windows"][label] = window(ms, consumed, *p.drain())

    def measure(label, action, ready):
        run["pending_action"] = label
        p.drain()
        if ready():
            raise RuntimeError(f"Already in target state before {label}")
        full_count = partial_count = 0
        start = CLOCK()
        action()
        while CLOCK() - start < args.input_timeout * 1e9:
            full, partial = p.events()
            if not full and not partial:
                if select.select([p.socket], [], [], 0.05)[0]:
                    continue
                check_alive(child)
                # The server can publish damage while we are reading pixels.
                # Fail if a visible change has no corresponding event at all.
                if not ready():
                    continue
                full, partial = p.drain()
                if not full and not partial:
                    raise RuntimeError(f"No XDamage for the visible transition {label}")
            full_count += len(full)
            partial_count += partial
            if ready():
                run["latency_ms"].setdefault(label, []).append(elapsed(start))
                run["latency_damage_counts"].setdefault(label, []).append(full_count + partial_count)
                run["latency_full_damage_counts"].setdefault(label, []).append(full_count)
                run["latency_partial_damage_counts"].setdefault(label, []).append(partial_count)
                del run["pending_action"]
                return start
        raise TimeoutError(f"No expected pixels after {label}")

    def pixel(name):
        return p.pixels(*g[name], 1, 1)[:3]

    def painted(first=None):
        b, green, r = pixel("tile_pixel")
        dirt = r-green >= 26 and green-b >= 45
        if first is not None and dirt:
            first.setdefault("dirt_tile", CLOCK())
        # Read the marker independently even if dirt has yet to appear. The
        # timed action still requires both thresholds in the same check.
        dirty = pixel("dirty_pixel")[2] > 200
        if first is not None and dirty:
            first.setdefault("dirty_marker", CLOCK())
        return dirt and dirty

    def grass():
        b, green, r = pixel("tile_pixel")
        return green > r+20 and green > b+65 and pixel("dirty_pixel")[2] < 170

    def hover():
        b, green, r = pixel("tile_pixel")
        return r > green+8 and green > b+50 and pixel("dirty_pixel")[2] < 170

    def highlighted(name):
        return highlighted_count(p.pixels(*g[name])) > 72

    def objects():
        return highlighted("objects_highlight") and not highlighted("files_highlight")

    def tiles():
        # The old Tiles palette shows a meadow grass thumbnail.
        data = p.pixels(*g["tiles_thumbnail"])
        return sum(green > 140 and green > r+16
                   for green, r in zip(data[1::32], data[2::32])) > 170

    def files():
        return highlighted("files_highlight")

    def require_files(clean):
        if args.paired_baseline and not (
            highlighted("files_panel") and (not clean or highlighted("ready_row"))
        ):
            raise RuntimeError("Files panel or clean selected map row is missing")

    def playing():
        return pixel("play_pixel")[2] < 160 and pixel("play_map_pixel")[1] > 95

    def editing():
        return pixel("play_pixel")[2] > 170 and pixel("play_map_pixel")[1] < 65

    def settle(name, pause=0.075):
        p.move(*g[name])
        time.sleep(pause)

    for check in (files, grass, editing):
        if not check():
            raise RuntimeError(f"Unexpected initial pixels for {check.__name__}, verify --geometry")
    require_files(True)
    capture("edit")
    observe("idle_files")
    for i in range(args.reps):
        measure("brush_hover", lambda: p.move(*g["brush"]), hover)
        time.sleep(0.04)
        if args.paired_baseline:
            if not hover():
                raise RuntimeError("Brush preview did not persist until click")
            if not i:
                capture("hover")
        first = {}
        start = measure("paint_tile", p.click, lambda: painted(first))
        for key, values in run["paint_observed_ms"].items():
            # A threshold already met by the pre-click hover has no latency.
            seen = first[key]
            values.append(round((seen-start) / 1e6, 3) if seen >= start else None)
        time.sleep(0.05)
        settle("undo")
        if not painted():
            raise RuntimeError("The painted tile or dirty marker disappeared before Undo")
        require_files(False)
        if not i:
            capture("painted")
        measure("toolbar_undo", p.click, grass)
        time.sleep(0.07)
        if args.paired_baseline:
            require_files(True)
            if not grass():
                raise RuntimeError("Undo did not restore clean grass")
            if not i:
                capture("undone")
    panel, visible = ("tiles", tiles) if args.preset == "baseline" else ("objects", objects)
    for i in range(args.reps):
        settle(f"{panel}_tab")
        measure(f"files_to_{panel}", p.click, visible)
        time.sleep(0.30 if not i else 0.09)
        if not i:
            capture(panel)
            observe(f"idle_{panel}")
        settle("files_tab")
        measure(f"{panel}_to_files", p.click, files)
        time.sleep(0.09)
        require_files(True)
        if args.paired_baseline and not i:
            capture("files")
    settle("before_play", 0.2)
    for i in range(args.reps):
        measure("f5_play", lambda: p.tap("F5"), playing)
        time.sleep(0.14)
        if not i:
            capture("play")
            observe("play_stationary")
        measure("esc_stop", lambda: p.tap("Escape"), editing)
        time.sleep(0.13)
        require_files(True)
    run["windows"]["pan"] = pan(p, child, g, args.pan_secs)
    time.sleep(0.1)
    capture("pan_end")
    for label, raw in proof_frames.items():
        save_png(work / (label + ".png"), raw, p.size)


def layout_only(p, child, work, args):
    # No timing is reported. This path lets a changed toolbar be located before
    # adjusting startup gates, rather than weakening or silently rescaling them.
    for index, step in enumerate([None, *args.step]):
        if step is None:
            deadline = CLOCK() + args.startup_timeout * 1e9
            while CLOCK() < deadline:
                check_alive(child)
                if any(p.pixels()[1::256]):
                    break
                time.sleep(0.05)
            else:
                raise TimeoutError("Layout stayed black")
            p.focus_studio()
        elif step.startswith("key:"):
            p.tap(step[4:])
        else:
            verb, pair = step.split(":")
            p.move(*map(int, pair.split(",")))
            if verb == "click":
                p.click()
        time.sleep(args.layout_delay)
        check_alive(child)
        save_png(work / f"layout-{index:02}.png", p.pixels(), p.size)


def summary(values):
    values = sorted(values)
    if not values:
        return {"n": 0}

    def percentile(p):
        return values[math.ceil(p * len(values)) - 1]

    return {"n": len(values), "min": values[0], "p50": percentile(.5), "p95": percentile(.95),
            "p99": percentile(.99), "max": values[-1], "mean": round(statistics.mean(values), 3)}


def analyze(runs):
    out = {}
    for mode in ("fresh", "warm"):
        for field in ("first_useful_ms", "selected_row_layout_ms"):
            out[f"{mode}_{field}"] = summary(r[field] for r in runs if r["mesa_cache"] == mode)
        ready = [r["files_ready_ms"] for r in runs if r["mesa_cache"] == mode and "files_ready_ms" in r]
        if ready:
            out[f"{mode}_files_ready_ms"] = summary(ready)
    active = [r for r in runs if r.get("latency_ms")]
    if not active:
        return out
    for field in active[0]["latency_ms"]:
        out[field + "_ms"] = summary(v for r in active for v in r["latency_ms"][field])
    hovers = [r["latency_ms"]["brush_hover"] for r in active if r["latency_ms"].get("brush_hover")]
    if hovers:
        out["brush_hover_first_ms"] = summary(row[0] for row in hovers)
        out["brush_hover_repeat_ms"] = summary(v for row in hovers for v in row[1:])
    for key in ("dirt_tile", "dirty_marker"):
        samples = [v for r in active for v in r.get("paint_observed_ms", {}).get(key, [])]
        if samples:
            out[f"paint_{key}_observed_ms"] = summary(v for v in samples if v is not None)
    for name in active[0]["windows"]:
        rows = [r["windows"][name] for r in active]
        for key in ("damage_intervals_ms", "edge_intervals_ms"):
            data = [v for row in rows for v in row.get(key, [])]
            if data:
                out[f"{name}_{key}"] = summary(data)
        for key in ("full_damage", "edge_count"):
            if key in rows[0]:
                out[f"{name}_{key}_per_second"] = summary(
                    round(1000*row[key] / row["elapsed_ms"], 2) for row in rows)
        out[f"{name}_studio_cpu_pct_one_core"] = summary(row["studio_cpu_pct_one_core"] for row in rows)
    return out


def run_trial(args, index, run, project_files):
    run["phase"] = "project_copy"
    work = args.output / f"run-{index:02}"
    work.mkdir(mode=0o700)
    fresh = index < args.cold
    cache = (work if fresh else args.output / "run-00") / "XDG_CACHE_HOME"
    env = environment(work, args, cache)
    project = work / "Meadowbrook"
    shutil.copytree(args.project, project, symlinks=True)
    if manifest(project) != project_files:
        raise RuntimeError("Project copy differs from the input")

    width, height = args.size
    cmd = [str(args.binary), "--project", str(project), "--simple", "--size", f"{width}x{height}",
           "--theme", "dark", "--ui-zoom", "1"]
    run["phase"] = "display"
    with private_desktop(work, env, args) as p, (work / "studio.log").open("wb") as log:
        if not args.layout_only:
            p.move(*args.geometry["pointer"])
        run["phase"] = "layout" if args.layout_only else "startup"
        start = CLOCK()
        child = subprocess.Popen(cmd, cwd=work, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=log)
        try:
            if args.layout_only:
                layout_only(p, child, work, args)
            else:
                first, layout, ready = startup(p, child, start, args, run)
                p.focus_studio()
                time.sleep(0.48)
                if index == 0:
                    save_png(work / "first.png", first, p.size)
                    save_png(work / "layout.png", layout, p.size)
                    if ready is not None:
                        save_png(work / "files-ready.png", ready, p.size)
                first_active = args.cold + args.warm - args.active
                if index >= first_active:
                    run["phase"] = "exercise"
                    exercise(p, child, work, args, run, index == first_active)
            check_alive(child)
            run["phase"] = "adapter"
            log_text = (work / "studio.log").read_text(errors="replace")
            if args.paired_baseline and re.search(r"\bERROR\b|panicked at", log_text):
                raise RuntimeError("Studio logged an error or panic, see studio.log")
            match = re.search(r"Patina Studio GPU backend: (.+)", log_text)
            if not match:
                raise RuntimeError("Studio did not identify its adapter in studio.log")
            run["logged_adapter"] = match[1].strip()
            if not match[1].startswith(args.backend + " (") or args.expect_adapter not in match[1].partition(" (")[2]:
                raise RuntimeError(f"Unexpected GPU backend or adapter: {match[1]}")
        except Exception:
            with contextlib.suppress(OSError, RuntimeError):
                save_png(work / "failure.png", p.pixels(), p.size)
            raise
        finally:
            stop(child)
    run["phase"] = "verify_copy"
    after = manifest(project)
    lock = after.pop(".patina-studio.lock", None)
    if lock not in (None, EMPTY_SHA) or after != project_files:
        raise RuntimeError("The project copy changed on disk. Inspect its files before continuing.")
    run.update(project_unchanged=True, empty_studio_lock=lock is not None)
    del run["phase"]


def write_report(path, data):
    scratch = path.with_suffix(".pending")
    scratch.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    scratch.replace(path)


def launches(args):
    files = manifest(args.project)
    if "patina.project.json" not in files:
        raise ValueError("--project must contain patina.project.json")
    args.output.mkdir(parents=True, mode=0o700)
    width, height = args.size
    report = {
        "version": 1, "status": "in_progress",
        "mode": "layout" if args.layout_only else "timings",
        "paired": bool(args.paired_baseline),
        "date_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "command": sys.argv, "probe_sha256": sha(Path(__file__)),
        "studio_path": str(args.binary), "studio_sha256": sha(args.binary),
        "studio_bytes": args.binary.stat().st_size,
        "fixture": str(args.project), "meadowbrook_sha256": files,
        "platform": platform.platform(), "machine": platform.machine(),
        "cpu": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("model name")), None),
        "logical_cpus": len(os.sched_getaffinity(0)),
        "clock_ticks_per_second": os.sysconf("SC_CLK_TCK"),
        "display": f"Xvfb {width}x{height}x24 96dpi, private local X11, no window manager",
        "xvfb_path": str(args.xvfb), "backend_icd": str(args.icd) if args.icd else None,
        "geometry": args.geometry,
        "settings": {k: vars(args)[k] for k in ("preset", "size", "cold", "warm", "active", "reps",
                     "idle_secs", "pan_secs", "startup_timeout", "input_timeout", "backend",
                     "expect_adapter", "layout_delay", "step")},
        "notes": [
            "Executable identified by SHA-256. No source or build profile inferred.",
            "Fresh means isolated XDG_CACHE_HOME. Warm reuses the first launch's cache. "
            "Each run gets a private home and project copy. OS page cache is not flushed.",
            "Startup uses perf_counter_ns before Popen through meadow and Play pixel readback. "
            "Settled layout also requires the selected map row.",
            "Input timing includes local XTest injection and XGetImage after XDamage. Click targets "
            "are positioned first. Paint and Undo require both a tile and a dirty-state transition.",
            "Baseline opens the Tiles palette. Workspace opens Objects. Compare panel switches "
            "and panel idle windows only within the same preset.",
            "Latency damage counts include full and partial XDamage notifications. Several can "
            "arrive together. They do not count distinct frames.",
            "Paint samples dirt then the dirty marker in separate one-pixel reads. This adds one "
            "marker read when dirt is absent. Times record first observation, with null for a "
            "threshold already met before the click. The two reads can straddle a presentation.",
            "Pan targets 200 Hz pointer input. Edge intervals require a visible meadow movement. "
            "Full-window XDamage timestamps have 1 ms resolution and include unchanged redraws.",
            "Child CPU from /proc, 100% per logical CPU. Private virtual display only. "
            "No physical scanout or remote transport. Percentiles use empirical nearest rank.",
        ],
        "runs": [],
    }
    if args.paired_baseline:
        report["notes"].append(
            "files_ready_ms additionally requires the selected Files tree row at its settled "
            "position. The Files tab is checked while painted and the clean row after Undo.")
    path = args.output / ("layout.json" if args.layout_only else "timings.json")
    write_report(path, report)
    run = {}
    try:
        for index in range(1 if args.layout_only else args.cold + args.warm):
            run = {"run": index, "mesa_cache": "fresh" if index < args.cold else "warm"}
            run_trial(args, index, run, files)
            report["runs"].append(run)
            write_report(path, report)
            if not args.layout_only:
                print(args.preset, index, run["mesa_cache"], run["first_useful_ms"],
                      run["logged_adapter"], flush=True)
            yield run
        if sha(args.binary) != report["studio_sha256"] or manifest(args.project) != files:
            raise RuntimeError("Executable or input project changed during measurement")
        if not args.layout_only:
            report["stats"] = analyze(report["runs"])
        report["status"] = "complete"
    except GeneratorExit:
        report["status"] = "interrupted"
        raise
    except (Exception, KeyboardInterrupt) as exc:
        phase = run.get("phase", "verify_inputs")
        report.update(status="failed", error={
            "code": f"studio_probe.{phase}", "cause": type(exc).__name__,
            "message": str(exc) or "Probe interrupted",
            "hint": "Check the run logs and failure.png. Use --layout-only to verify pixel gates.",
        })
        if "phase" in run:
            report["failed_run"] = run
        raise
    finally:
        write_report(path, report)
    print(path)
    if "stats" in report:
        print(json.dumps(report["stats"], indent=2))


def project_data(root):
    """Every file's contents, with JSON parsed and a map's schema_version left out."""
    data = {}
    for name in manifest(root):
        content = (root / name).read_bytes()
        if name.endswith(".json"):
            content = json.loads(content)
            if name.endswith(".scene.json"):
                content.pop("schema_version", None)
        data[name] = content
    return data


def matched(args):
    """Alternate which executable runs first, with no concurrent benchmarks."""
    args.output.mkdir(parents=True, mode=0o700)
    path = args.output / "paired.json"
    result = {"status": "in_progress", "order": [], "probe_sha256": sha(Path(__file__))}
    write_report(path, result)
    trials = {}
    try:
        for name, binary in (("baseline", args.paired_baseline), ("workspace", args.binary)):
            side = argparse.Namespace(**vars(args))
            side.preset, side.binary, side.output = name, binary, args.output / name
            if name == "baseline" and args.baseline_project:
                side.project = args.baseline_project
            side.geometry = load_geometry(side)
            trials[name] = launches(side)
        # One real pair per launch index, including the isolated-cache launches.
        for index in range(args.cold + args.warm):
            names = list(trials)
            if index % 2:
                names.reverse()
            result["order"].append(names)
            for name in names:
                item = next(trials[name])
                adapter = result.setdefault("logged_adapter", item["logged_adapter"])
                if item["logged_adapter"] != adapter:
                    raise RuntimeError("Adapter changed during the paired measurement")
            write_report(path, result)
        # Each generator verifies its fixture and executable before completion.
        reports = {}
        for name, trial in trials.items():
            if next(trial, None) is not None:
                raise RuntimeError("Unexpected extra trial")
            reports[name] = json.loads((args.output / name / "timings.json").read_text())
        before, after = reports["baseline"], reports["workspace"]
        if args.baseline_project:
            if project_data(args.baseline_project) != project_data(args.project):
                raise RuntimeError("The two projects differ by more than the map version")
        elif before["meadowbrook_sha256"] != after["meadowbrook_sha256"]:
            raise RuntimeError("Different meadowbrook_sha256 between measured programs")
        for key in ("probe_sha256", "platform", "cpu", "logical_cpus",
                    "display", "backend_icd", "clock_ticks_per_second"):
            if before[key] != after[key]:
                raise RuntimeError(f"Different {key} between measured programs")
        # Limit deltas to equivalent visible outcomes. Keep different panel
        # transitions and complete raw traces in the individual reports.
        result["studio_sha256"] = {k: v["studio_sha256"] for k, v in reports.items()}
        result["meadowbrook_sha256"] = after["meadowbrook_sha256"]
        result["baseline_meadowbrook_sha256"] = before["meadowbrook_sha256"]
        result["comparisons_ms"] = {}
        for key in ("fresh_first_useful_ms", "warm_first_useful_ms",
                    "fresh_files_ready_ms", "warm_files_ready_ms",
                    "brush_hover_ms", "brush_hover_first_ms", "brush_hover_repeat_ms",
                    "paint_tile_ms", "toolbar_undo_ms", "f5_play_ms", "esc_stop_ms",
                    "pan_edge_intervals_ms"):
            old, new = before["stats"][key], after["stats"][key]
            if not old["n"] or not new["n"] or (old["n"] != new["n"] and not key.startswith("pan_")):
                raise RuntimeError(f"Missing or mismatched measurements for {key}")
            result["comparisons_ms"][key] = {
                "baseline": old, "workspace": new,
                "workspace_minus_baseline": {p: round(new[p]-old[p], 3) for p in ("p50", "p95", "max")},
            }
        result["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        result.update(status="failed", error=str(exc) or "Interrupted")
        raise
    finally:
        write_report(path, result)
        for trial in trials.values():
            trial.close()
    print(path)


def load_geometry(args):
    template = PRESETS[args.preset]
    if args.paired_baseline:
        template = {**template, **MATCHED[args.preset]}
    base = template.copy()
    if args.geometry:
        patch = json.loads(args.geometry.read_text())
        if not isinstance(patch, dict) or patch.keys() - base.keys():
            raise ValueError("Use keys from --print-geometry")
        base.update(patch)
    for name, item in base.items():
        if (not isinstance(item, list) or len(item) != len(template[name])
                or any(type(value) is not int for value in item)):
            raise ValueError(f"Invalid coordinates for {name}")
        if args.layout_only:
            continue
        x, y, *shape = item
        w, h = (shape + [1, 1])[:2]
        if name == "play_pixel":
            w, h = 4, 2
        if name == "pan":
            w += PAN_SPAN
        if not (0 <= x < x+w <= args.size[0] and 0 <= y < y+h <= args.size[1]):
            raise ValueError(f"{name} is outside --size. Recalibrate with --layout-only and --geometry.")
    return base


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--print-geometry", action="store_true", help="Print the default pixel gates")
    action.add_argument("--summarize", type=Path, help="Recompute stats from an earlier timings.json")
    action.add_argument("--layout-only", action="store_true", help="One untimed run for calibration")
    action.add_argument("--paired-baseline", type=Path,
                        help="Interleave this Files/Tiles Studio with the --binary workspace executable")
    parser.add_argument("--baseline-project", type=Path,
                        help="Same project in an older map version, for the --paired-baseline binary only")
    parser.add_argument("--binary", type=Path, help="Local executable, never built by this script")
    parser.add_argument("--project", type=Path, help="Clean Meadowbrook folder to copy each time")
    parser.add_argument("--output", type=Path, help="New folder for timings.json, logs and proof PNGs")
    parser.add_argument("--size", default="1280x800", help="Physical Xvfb and Studio size WxH")
    parser.add_argument("--preset", choices=PRESETS, default="workspace",
                        help="Layout and side panel gates. Workspace uses Objects, baseline uses Tiles")
    parser.add_argument("--geometry", type=Path, help="JSON coordinate overrides for the selected preset")
    parser.add_argument("--step", action="append", default=[], help="Layout-only action (repeatable)")
    parser.add_argument("--layout-delay", type=float, default=1.0, help="Seconds before each layout capture")
    parser.add_argument("--cold", type=int, default=5, help="Isolated cache launches, default 5")
    parser.add_argument("--warm", type=int, default=10, help="Reuse run 0 cache, default 10")
    parser.add_argument("--active", type=int, help="Exercise the last N runs, default last 5 warm runs")
    parser.add_argument("--reps", type=int, default=5, help="Input samples per active launch")
    parser.add_argument("--idle-secs", type=float, default=1.5)
    parser.add_argument("--pan-secs", type=float, default=1.4)
    parser.add_argument("--startup-timeout", type=float, default=10.0, help="Seconds each for Xvfb and Studio")
    parser.add_argument("--input-timeout", type=float, default=2.0, help="Seconds per visible transition")
    parser.add_argument("--xvfb", type=Path, default=Path("/usr/bin/Xvfb"))
    parser.add_argument("--icd", default="/usr/share/vulkan/icd.d/lvp_icd.json",
                        help="Explicit Vulkan driver JSON or 'system' for default selection")
    parser.add_argument("--backend", default="Vulkan", choices=("Vulkan", "Gl"))
    parser.add_argument("--expect-adapter", default="llvmpipe", help="Required adapter name substring")
    args = parser.parse_args()
    if args.print_geometry:
        print(json.dumps(PRESETS[args.preset], indent=2))
        return
    if args.summarize:
        report = json.loads(args.summarize.read_text())
        if (report.get("status", "complete") != "complete" or report.get("mode", "timings") != "timings"
                or not report.get("runs")):
            parser.error("A completed nonempty timing report is required")
        print(json.dumps(analyze(report["runs"]), indent=2, allow_nan=False))
        return

    if not args.project or not args.binary or not args.output:
        parser.error("Specify --binary, --project and --output")
    if sys.platform != "linux":
        parser.error("The local probe requires Linux /proc and Xvfb")
    args.project = args.project.resolve(strict=True)
    if args.baseline_project:
        if not args.paired_baseline:
            parser.error("--baseline-project needs --paired-baseline")
        args.baseline_project = args.baseline_project.resolve(strict=True)
    args.binary = args.binary.resolve(strict=True)
    args.xvfb = args.xvfb.resolve(strict=True)
    args.output = args.output.resolve()
    if args.output.is_relative_to(args.project) or args.output.exists():
        parser.error("--output must be a new directory outside the source project")
    if args.icd == "system":
        args.icd = None
    else:
        args.icd = Path(args.icd).resolve(strict=True)
    if not args.expect_adapter.strip():
        parser.error("Specify the expected adapter name")
    if not re.fullmatch(r"\d{1,4}x\d{1,4}", args.size):
        parser.error("--size expects WIDTHxHEIGHT")
    args.size = tuple(map(int, args.size.split("x")))
    if not all(1 <= value <= 4096 for value in args.size):
        parser.error("Use at most 4096 pixels per side")
    if args.layout_only:
        args.cold, args.warm, args.active = 1, 0, 0
    elif args.step:
        parser.error("--step requires --layout-only")
    if any(not re.fullmatch(r"(?:(?:click|move):\d{1,4},\d{1,4}|key:(?:F5|Escape))", step)
           for step in args.step):
        parser.error("Steps are move:x,y, click:x,y, key:F5 or key:Escape")
    if args.active is None:
        args.active = min(5, args.warm)
    if not (1 <= args.cold <= 200 and 0 <= args.warm <= 200-args.cold
            and 0 <= args.active <= args.cold+args.warm and 1 <= args.reps <= 100):
        parser.error("Use 1–200 launches including at least one cold, and 1–100 repetitions")
    if not all(0.1 <= seconds <= 120 for seconds in
               [args.startup_timeout, args.input_timeout, args.idle_secs, args.pan_secs, args.layout_delay]):
        parser.error("All durations must be between 0.1 and 120 seconds")
    if args.paired_baseline:
        if args.size != (1280, 800) or args.geometry or args.preset != "workspace":
            parser.error("Use default size and layout without --geometry for paired measurements")
        if not 1 <= args.active <= args.warm or args.reps < 2:
            parser.error("A pair needs warm active trials and at least two input repetitions")
        args.paired_baseline = args.paired_baseline.resolve(strict=True)
        if sha(args.binary) == sha(args.paired_baseline):
            parser.error("Supply distinct before and after executables")
        matched(args)
    else:
        args.geometry = load_geometry(args)
        for _ in launches(args):
            pass


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        sys.exit(f"Studio probe failed ({type(error).__name__}): {error}")
