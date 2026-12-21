#!/usr/bin/env python3
"""Check the shared workspace, cross-client Play and an X11 paste with real binaries.

From the repository root, run python3 -B tools/share_verify/workspace.py target/debug
after building patina-studio and patina-mcp together. Append --gl to remove
Vulkan and require the OpenGL fallback. Linux, Python 3.11+, Xvfb
with XTEST and DAMAGE, Mesa lavapipe and the X libraries used by measure_studio.
This standalone check leaves no screenshots, protocol logs or clipboard data.
"""
import contextlib
import ctypes as c
import json
import math
import os
from pathlib import Path
import re
import select
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
# Linked worktrees can share a single Cargo cache. Both executables and our
# temporary project must still live under that build's resolved target root.
TARGET = Path(os.environ.get("CARGO_TARGET_DIR") or ROOT / "target").resolve()
sys.path.insert(0, str(ROOT / "tools"))
import measure_studio as screen

SCENE = "scenes/meadowbrook.scene.json"
ACTORS = ["stdio:viewer", "stdio:artist"]
PLAY_ACTORS = [*ACTORS, "stdio:player"]
LIMIT = 16 * 1024  # Each diagnostics log and the X11 selection, in bytes.
TIMEOUT = 15


class Failure(Exception):
    """A static explanation safe to print even if Studio returned private data."""


def check(ok, message):
    if not ok:
        raise Failure(message)


def wait(probe, what):
    until = time.monotonic() + TIMEOUT
    while time.monotonic() < until:
        if result := probe():
            return result
        time.sleep(0.05)
    raise Failure("Timed out waiting for " + what)


class Agent:
    """Bound both the wait and the amount read. Never echo a raw response."""
    def __init__(self, proc, name, write, execute):
        self.proc, self.seq = proc, 0
        hello = self.rpc("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                       "clientInfo": {"name": name, "version": "1"}})
        check(hello["protocolVersion"] == "2025-11-25", "Unexpected protocol")
        self.send({"method": "notifications/initialized"})
        self.info = self.call("session_info")
        check(self.info["hosted_by"] == "studio" and self.info["scene"] == SCENE
              and self.info["actor"] == "stdio:" + name and self.info["execute"] is execute
              and self.info["permission"] == ("write" if write else "read"), "Wrong host or grant")

    def send(self, msg):
        line = json.dumps({"jsonrpc": "2.0", **msg}).encode() + b"\n"
        check(len(line) <= 4096 and self.proc.stdin.write(line) == len(line), "Incomplete request")

    def rpc(self, method, params):
        self.seq += 1
        self.send({"method": method, "params": params, "id": self.seq})
        end = time.monotonic() + TIMEOUT
        data = bytearray()
        while not data.endswith(b"\n"):
            remaining = end - time.monotonic()
            check(remaining > 0 and select.select([self.proc.stdout], [], [], remaining)[0],
                  "No reply to " + method)
            chunk = os.read(self.proc.stdout.fileno(), 65536)
            check(chunk and len(data) + len(chunk) <= 1024 * 1024, "EOF or oversized reply")
            data.extend(chunk)
        reply = json.loads(data)
        check(reply.get("id") == self.seq and reply.get("jsonrpc") == "2.0" and "result" in reply,
              "Bad envelope for " + method)
        return reply["result"]

    def call(self, name="viewport", args=None, refused=None):
        result = self.rpc("tools/call", {"name": name, "arguments": args or {}})
        body = result["structuredContent"]
        check(json.loads(result["content"][0]["text"]) == body, "Inconsistent " + name)
        check(result["isError"] is bool(refused), "Unexpected outcome for " + name)
        if refused:
            check(body["code"] == refused and body["mutated"] is False and body["path"]
                  and body["hint"] and "expected" in body and "got" in body,
                  "Expected non-mutating " + refused)
        return body


@contextlib.contextmanager
def agent(binary, project, env, name, write=False, *, execute=False):
    cmd = [binary, "--stdio", "--project", project] + (["--write"] if write else [])
    if execute:
        cmd.append("--execute")
    with subprocess.Popen(cmd, cwd=project.parent, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, bufsize=0, stderr=subprocess.DEVNULL) as child:
        try:
            yield Agent(child, name, write, execute)
            child.stdin.close()
            check(child.wait(timeout=TIMEOUT) == 0, "Bridge did not close cleanly")
        finally:
            screen.stop(child)


def frame(viewer, after=0, *, panel=False, menu=False, actors=ACTORS, target=None, revision=None):
    def probe():
        view = viewer.call()
        live, stats = view["display"]["studio"], view["display"]["stats"]
        if not live or not stats or int(stats["frame_id"]) <= after:
            return None
        panels, sharing = live["workspace"]["panels"], live["mcp"]
        if ("diagnostics" in panels) != panel or ("mcp" in panels) != menu:
            return None
        playing = target is not None and target["playing"]
        if target is not None:
            # A command reply can still contain the previous presentation.
            comments = target["drawer"] == "comments"
            if (int(view["view_revision"]) < revision or stats["playing"] is not playing
                    or ("comments" in panels) != comments or ("drawer" in panels) != comments):
                return None
            check(view["view_revision"] == str(revision) and view["studio_controls"] == target
                  and live["workspace"]["focus"] is target["focus"] and live["window"]["focused"] is True
                  and view["display"]["playing"] is live["play"]["playing"] is playing,
                  "Live workspace or Play state disagrees with the requested change")
        check(view["scene"] == live["project"]["path"] == sharing["shared_map"] == SCENE
              and live["workspace"]["surface"] == "map" and "map" in panels
              and live["project"]["dirty"] is False and live["project"]["scene"] == stats["scene"]
              and sharing["running"] and sharing["agents"] == actors and sharing["transport"] == "stdio",
              "Wrong project, workspace or clients")
        check(stats["frame_id"] == live["frame_id"] and stats["playing"] is playing
              and stats["resolution"]["window_px"] == live["window"]["size_px"] == [1280, 800]
              and stats["resolution"]["viewport_px"] == live["viewport"]["bounds_px"][2:],
              "Frame or viewport dimensions disagree")
        return view
    return wait(probe, "a presentation of the shared map")


def pixels(p, box, rgb):
    raw = p.pixels(*box)
    r, g, b = rgb
    return sum(abs(x-r) <= 4 and abs(y-g) <= 4 and abs(z-b) <= 4
               for x, y, z in zip(raw[2::4], raw[1::4], raw[::4]))


def toolbar(p, panel):
    # Patina Dark at 1280x800, 96 dpi and 1x zoom. Fail closed on layout drift.
    bg = (24, 61, 55)
    wait(lambda: pixels(p, (1144, 47, 124, 35), bg) > 1700
         and pixels(p, (1144, 47, 28, 35), (61, 190, 163)) >= 12
         and (pixels(p, (1058, 47, 65, 35), bg) > 800) == panel, "MCP running and Stats")


def button(p, *, copy=False):
    # Look for a raised button with text. Export log sits beside the mint Edit
    # label. Copy server JSON sits beneath the command inset, below sharing.
    y0, y1, edge = (290, 540, 62) if copy else (140, 188, 30)
    raw = p.pixels(880, y0-32, 250, y1-y0+48)

    def color(x, y):
        i = 4 * ((y-y0+32) * 250 + x-880)
        return raw[i:i+3]

    def near(x, y, bgr):
        return all(abs(a-b) <= 3 for a, b in zip(color(x, y), bgr, strict=True))

    for y in range(y0, y1):
        for x in range(948, 998, 2):
            if not all(near(x+dx, y+dy, (42, 39, 34))
                       for dy in (-10, 10) for dx in (-edge, -edge//2, edge//2, edge)):
                continue
            if sum(min(color(u, v)) > 145 for v in range(y-7, y+8)
                   for u in range(x-edge+1, x+edge)) < 40:
                continue
            if copy:
                if near(x, y-28, (23, 21, 18)) and near(x+85, y, (51, 48, 42)):
                    return x, y
            elif pixels(p, (x+42, y-10, 57, 21), (98, 213, 188)) > 5:
                return x, y
    return None


def click(p, point):
    p.move(*point)
    time.sleep(0.15)
    p.button(1, True)
    time.sleep(0.10)
    p.button(1, False)
    time.sleep(0.12)
    p.move(*screen.GEOMETRY["pointer"])


def paste(p, project, binary):
    # The private display's only clients are this Xlib connection and Studio.
    # Request one bounded UTF-8 paste in an unmapped window, never execute it.
    x, d = c.CDLL("libX11.so.6"), p.conn
    i, u, xid, ptr = screen.I, screen.U, screen.XID, screen.Ptr
    display = ptr(screen.Display)
    atom = screen.bind(x, "XInternAtom", xid, display, c.c_char_p, i)
    clip, utf8, prop = (atom(d, key, 0) for key in (b"CLIPBOARD", b"UTF8_STRING", b"PATINA_TEST"))
    owner = screen.bind(x, "XGetSelectionOwner", xid, display, xid)
    check(not owner(d, clip), "The fresh display already owns CLIPBOARD")
    create = screen.bind(x, "XCreateSimpleWindow", xid, display, xid, i, i, u, u, u, xid, xid)
    win = create(d, p.root, 0, 0, 1, 1, 0, 0, 0)
    click(p, wait(lambda: button(p, copy=True), "Copy server JSON"))
    wait(lambda: owner(d, clip), "Studio to publish the setup")
    convert = screen.bind(x, "XConvertSelection", i, display, xid, xid, xid, xid, xid)
    convert(d, clip, utf8, prop, win, 0)
    p.flush(d)
    notify = screen.bind(x, "XCheckTypedWindowEvent", i, display, xid, i, ptr(screen.Event))
    event = screen.Event()
    wait(lambda: notify(d, win, 31, event), "SelectionNotify")
    get = screen.bind(x, "XGetWindowProperty", i, display, xid, xid, c.c_long, c.c_long,
                      i, xid, ptr(xid), ptr(i), ptr(xid), ptr(xid), ptr(c.c_void_p))
    kind, fmt, count, rest, data = xid(), i(), xid(), xid(), c.c_void_p()
    status = get(d, win, prop, 0, LIMIT//4, 1, utf8, kind, fmt, count, rest, c.byref(data))
    try:
        check(status == 0 and data and kind.value == utf8 and fmt.value == 8
              and not rest.value and 0 < count.value <= LIMIT, "Malformed or oversized selection")
        expected = {"command": str(binary), "args": ["--stdio", "--project", str(project)],
                    "env": {"PATINA_SESSION_DIR": str(project.parent / "s")}}
        check(c.string_at(data, count.value) in {
            json.dumps(expected, ensure_ascii=False, sort_keys=order, separators=(",", ":")).encode()
            for order in (True, False)}, "Copied setup differs from read-only server JSON")
    finally:
        if data:
            screen.bind(x, "XFree", i, c.c_void_p)(data)


def measured_rows(sample):
    """Verify the values behind the panel before comparing the local export."""
    def elapsed(value):
        check(type(value) in (int, float) and math.isfinite(value) and value >= 0,
              "Expected a finite elapsed time")
        return "<0.001" if 0 < value < 0.001 else f"{value:.3f}"

    rows = sample["log_text"].splitlines()
    cpu = sample["cpu"]
    for label, key in [("Redraw to present", "frame_ms"), ("Update and UI", "ui_ms"),
                       ("Acquire", "acquire_ms"), ("Encode and submit", "encode_submit_ms")]:
        check(f"{label} ms = {elapsed(cpu[key])}" in rows, "CPU measurement differs from log")
    check(cpu["frame_ms"] > 0 and cpu["ui_ms"] > 0 and cpu["frame_ms"] >= cpu["ui_ms"],
          "CPU frame does not contain the update")
    check(f"Update step ms = {elapsed(cpu['update_dt_ms'])}" in rows and cpu["update_dt_ms"] > 0,
          "Update step differs from log")
    frame = sample["frame"]
    if frame["median_ms"] is None:
        check(frame["samples"] <= 1 and "Long intervals = 0" not in rows, "Pacing looked measured")
    else:
        # Nearest-rank reads over one window are ordered, and the counts are listed with them.
        check(frame["median_ms"] <= frame["p95_ms"] <= frame["p99_ms"] <= frame["worst_ms"]
              and frame["longest_long_run"] <= frame["long_intervals"] < frame["samples"],
              "Pacing reads are inconsistent")
        for label, key in [("Median", "median_ms"), ("p99", "p99_ms"), ("Worst", "worst_ms")]:
            check(f"{label} ms = {elapsed(frame[key])}" in rows, "Pacing differs from log")
        for label, key in [("Long intervals", "long_intervals"), ("Longest long run", "longest_long_run")]:
            check(f"{label} = {frame[key]}" in rows, "Pacing count differs from log")
    memory = sample["memory"]["resident_bytes"]
    check(isinstance(memory, str) and memory.isdecimal() and int(memory) > 0
          and f"Resident bytes = {memory}" in rows, "Missing process measurement")
    for label, key in [("Draw calls", "viewport_draw_calls"), ("Instances", "viewport_instances")]:
        count = sample["render"][key]
        check(type(count) is int and count > 0 and f"{label} = {count}" in rows,
              "Viewport count differs from log")

    gpu = sample["gpu"]
    source = gpu["frame_id"]
    if source is None:
        check(gpu["viewport_ms"] is None and gpu["ui_ms"] is None and "[GPU timestamps]" not in rows,
              "Unavailable GPU time looked measured")
    else:
        check(isinstance(source, str) and source.isdecimal() and int(source) < int(sample["frame_id"])
              and f"Source frame = {source}" in rows and "[GPU timestamps]" in rows,
              "Incorrect GPU source frame")
        check(any(gpu[key] is not None for key in ("viewport_ms", "ui_ms")), "Empty GPU sample")
        for label, key in [("Viewport", "viewport_ms"), ("Interface", "ui_ms")]:
            if gpu[key] is not None:
                check(gpu[key] > 0 and f"{label} ms = {elapsed(gpu[key])}" in rows,
                      "GPU measurement differs from log")


def diagnostics(p, viewer, sample, env, backend):
    measured_rows(sample)
    gpu = viewer.info["host_gpu"]
    check(gpu["backend"] == sample["adapter"]["backend"] == backend
          and gpu["adapter"] == sample["adapter"]["name"] and "llvmpipe" in gpu["adapter"].lower(),
          "Wrong or misreported renderer")
    w, h = sample["resolution"]["viewport_px"]
    common = ["Patina Studio diagnostics v1", 'Scene = "Meadowbrook Sample"', "Mode = Edit",
              "Window px = 1280 x 800", f"Viewport px = {w} x {h}", f"Backend = {backend}",
              "Entities = " + str(sample["world"]["entities"]), "Layers = " + str(sample["world"]["layers"]),
              "Project scenes = 1", "[CPU elapsed]"]

    def verify(raw, frame_id, timestamp):
        check(0 < len(raw) <= LIMIT and str(ROOT).encode() not in raw
              and b"[Network local check]" not in raw
              and all(row in raw.decode().splitlines() for row in common + [
                  "Frame = " + frame_id, "Captured Unix ms = " + timestamp]), "Invalid diagnostics log")

    verify(sample["log_text"].encode(), sample["frame_id"], sample["captured_unix_ms"])
    logs = Path(env["XDG_DATA_HOME"]) / "patina/logs"
    check(sample["network"]["source"] == "none" and not list(logs.glob("*.txt")), "Unexpected log")
    click(p, wait(lambda: button(p), "Export log"))
    path = wait(lambda: next(logs.glob("studio-*.txt"), None), "the exported file")
    latest = frame(viewer, int(sample["frame_id"]), panel=True)["display"]["stats"]
    measured_rows(latest)
    check(list(logs.glob("*.txt")) == [path] and not path.is_symlink(), "Expected one local log")
    match = re.fullmatch(r"studio-(\d+)-(\d+)-.+\.txt", path.name)
    check(match, "Unrecognized diagnostics filename")
    stamp, ident = match.groups()
    check(int(sample["frame_id"]) <= int(ident) <= int(latest["frame_id"]), "Stale log")
    with path.open("rb") as handle:
        data = handle.read(LIMIT + 1)
    verify(data, ident, stamp)
    # Hovering and clicking can cause a redraw. Compare exact bytes only at the same frame.
    for observed in (sample, latest):
        if observed["frame_id"] == ident:
            check(data == observed["log_text"].encode(), "Same frame produced different logs")
    return int(latest["frame_id"])


def request(view, *ops):
    return {"expected_revision": view["revision"], "expected_view_revision": view["view_revision"],
            "ops": ops, "dry_run": False}


def state(view):
    return tuple(view[k] for k in ("scene", "origin", "revision", "view_revision", "diagnostics_mode",
                                  "studio_controls", "audit", "can_undo", "can_redo"))


def exercise(p, viewer, writer, env, project, binary, backend):
    toolbar(p, False)
    first = frame(viewer)
    base, begin = first["studio_controls"], int(first["view_revision"])
    check(base["grid"] is True and not base["mcp"] and first["diagnostics_mode"] == "off"
          and "properties" in first["display"]["studio"]["workspace"]["panels"], "Unexpected workspace")
    check(first["studio_controls_schema"]["properties"]["grid"]["type"] == "boolean"
          and any(v["properties"]["op"].get("const") == "viewport.studio"
                  for v in first["ops_schema"]["items"]["oneOf"]), "Missing workspace schema")
    edit = request(first, {"op": "viewport.set_diagnostics", "mode": "panel"},
                   {"op": "viewport.studio", "controls": {"grid": False}})
    preview = viewer.call(args={**edit, "dry_run": True})
    expected = {**base, "grid": False}
    check(preview["studio_controls"] == expected and preview["diagnostics_mode"] == "panel"
          and preview["view_revision"] == first["view_revision"] and preview["audit"] == first["audit"]
          and preview["display"]["studio"]["viewport"]["diagnostics_mode"] == "off", "Bad preview")
    denial = viewer.call(args=edit, refused="permission_denied")
    check(denial["expected"] == "write" and denial["got"]["write"] is False
          and state(frame(viewer)) == state(first), "Reader could edit or got misleading guidance")
    toolbar(p, False)
    committed = writer.call(args=edit)
    writer.call(args=edit, refused="view_revision_conflict")
    panel = frame(viewer, int(first["display"]["stats"]["frame_id"]), panel=True)
    check(state(panel) == state(committed) and panel["view_revision"] == str(begin + 1)
          and panel["studio_controls"] == expected and panel["diagnostics_mode"] == "panel"
          and "properties" not in panel["display"]["studio"]["workspace"]["panels"], "Partial panel edit")
    toolbar(p, True)
    last = diagnostics(p, viewer, panel["display"]["stats"], env, backend)
    undo = request(panel, {"op": "viewport.undo"})
    viewer.call(args=undo, refused="permission_denied")
    writer.call(args=undo)
    restored = frame(viewer, last)
    check(restored["studio_controls"] == base and restored["diagnostics_mode"] == "off"
          and restored["can_redo"] and restored["view_revision"] == str(begin + 2)
          and restored["revision"] == first["revision"], "Incomplete undo")
    toolbar(p, False)

    click(p, (1206, 64))
    opened = frame(viewer, int(restored["display"]["stats"]["frame_id"]), menu=True)
    check(opened["studio_controls"]["mcp"], "MCP menu did not open")
    wait(lambda: pixels(p, (906, 100, 334, 142), (42, 48, 51)) > 26000, "MCP activity")
    paste(p, project, binary)
    writer.call(args=request(opened, {"op": "viewport.undo"}))
    final = frame(viewer, int(opened["display"]["stats"]["frame_id"]))
    toolbar(p, False)
    audit = final["audit"][-4:]
    check([(row["actor"], row["change"]) for row in audit] ==
          [(ACTORS[1], "edit"), (ACTORS[1], "undo"), ("studio", "edit"), (ACTORS[1], "undo")]
          and audit[0]["entry"] == audit[1]["entry"] and audit[2]["entry"] == audit[3]["entry"]
          and final["view_revision"] == str(begin + 4), "Wrong cross-client view history")
    history = viewer.call("history_list")
    check(final["studio_controls"] == base and final["origin"] == first["origin"]
          and first["revision"] == history["revision"] == final["revision"]
          and history["undo_count"] == history["redo_count"] == 0
          and viewer.call("session_info")["dirty"] is False, "Scene or workspace changed")


def tick(view):
    value = view["display"]["studio"]["play"]["tick"]
    if not view["studio_controls"]["playing"]:
        check(value is None, "Edit retained a live Play clock")
        return None
    check(isinstance(value, str) and re.fullmatch(r"0|[1-9][0-9]{0,19}", value)
          and int(value) < 2**64, "Missing or invalid Play tick")
    return int(value)


def check_canvas(p, view):
    # Inspect the real 2px copper Play stroke at the presented canvas edges.
    # The bottom edge moves up when the Comments drawer is actually drawn.
    x, y, w, h = view["display"]["studio"]["viewport"]["bounds_px"]
    bottom = y + h
    check(0 <= x and 320 <= w <= 1280 - x and 0 <= y and 180 <= h <= 800 - y,
          "Bad canvas bounds")
    playing = view["studio_controls"]["playing"]

    def visible():
        for top in (y, bottom - 4):
            count = pixels(p, (x + 12, top, w - 24, 4), (218, 138, 82))
            if (playing and count < (w - 24) * 0.7) or (not playing and count > w * 0.2):
                return False
        if view["studio_controls"]["drawer"] != "comments":
            return True
        if bottom + 90 >= 800 or pixels(p, (710, bottom + 12, 410, 64), (26, 30, 32)) <= 16000:
            return False
        band = p.pixels(12, bottom + 4, 450, 80)
        return sum(min(r, g, b) > 145 for r, g, b in zip(band[2::4], band[1::4], band[::4])) > 80

    # queue.present can return before the X server displays those pixels.
    wait(visible, "the Play border and drawer state on the private display")


def play_frame(p, viewer, prior, target):
    def number(view):
        return int(view["display"]["stats"]["frame_id"])

    revision = int(prior["view_revision"]) + 1

    def newer(view):
        return frame(viewer, number(view), actors=PLAY_ACTORS, target=target, revision=revision)

    observed = newer(prior)
    check_canvas(p, observed)
    start = tick(observed)
    if start is None:
        return observed
    # A single repeated sample (or a hung event loop) cannot prove a pause.
    # Require fresh presents spanning multiple 20 Hz ticks and recheck on resume.
    began = time.monotonic()
    count = 0
    while time.monotonic() - began < TIMEOUT:
        newer_view = newer(observed)
        check(state(newer_view) == state(observed), "Workspace changed between Play samples")
        observed = newer_view
        count += 1
        now = tick(observed)
        if target["comment_paused"]:
            check(now == start, "The paused game advanced")
            if count >= 3 and time.monotonic() - began >= 0.25:
                return observed
        elif now > start:
            return observed
    raise Failure("Insufficient Play clock or presentation evidence")


def pin_paused_play(viewer, player, paused):
    """The player pins the tick the person sees paused, through Studio's own pin, and it replays."""
    play = paused["display"]["studio"]["play"]
    recording = play["recording"]
    check(recording is not None and recording["tick"] == play["tick"] and recording["replay"] is True
          and recording["replay_unavailable"] is None, "Studio Play is not being recorded")
    at, before = int(recording["tick"]), int(play["pins_revision"])
    args = {"op": "create", "source": "studio_play", "note": "Agent pin at the paused tick",
            "expected_tick": recording["tick"]}
    plan = player.call("debug_pins", {**args, "dry_run": True})
    check(plan["mutated"] is False and plan["id"] is None and plan["tick"] == at
          and plan["session_id"] == recording["session_id"], "Unexpected Studio Play pin plan")
    player.call("debug_pins", {**args, "expected_tick": str(at + 1)}, refused="pin_tick_conflict")
    pin = player.call("debug_pins", args)
    check(pin["mutated"] is True and pin["tick"] == at and pin["has_replay"] is True
          and pin["session_id"] == recording["session_id"] and pin["actor"] == PLAY_ACTORS[2]
          and pin["pins_revision"] == str(before + 1), "The agent did not pin the paused tick")
    check(any(row["id"] == pin["id"] for row in viewer.call("debug_pins", {"op": "list"})["pins"]),
          "Another client cannot list the agent's pin")
    verified = viewer.call("debug_pins", {"op": "verify_replay", "id": pin["id"]})
    check(verified["verified"] is True and verified["simulated_ticks"] == at,
          "The agent's Studio Play pin does not replay")
    view = viewer.call()
    check(state(view) == state(paused) and tick(view) == at
          and view["display"]["studio"]["play"]["pins_revision"] == str(before + 1),
          "Pinning changed the paused workspace")
    return view


def exercise_play(p, viewer, writer, player):
    info = viewer.call("session_info")
    session = info["session"]
    activity = info["host_activity"]
    check(activity["agents"] == list(PLAY_ACTORS)
          and all(isinstance(activity[key], str) and activity[key].isdecimal()
                  for key in ("calls_served", "uptime_ms"))
          and int(activity["calls_served"]) > 0, "Missing or inaccurate Studio sharing activity")
    check(session["host"] == "studio" and
          [(a["actor"], a["kind"], a["write"], a["execute"]) for a in session["actors"]] ==
          [("studio", "person", True, True), (ACTORS[0], "agent", False, False),
           (ACTORS[1], "agent", True, False), (PLAY_ACTORS[2], "agent", True, True)],
          "The clients did not retain independent grants")
    first = frame(viewer, actors=PLAY_ACTORS)
    initial = viewer.call("history_list")["actions"]
    check_canvas(p, first)
    base = first["studio_controls"]
    fields = first["studio_controls_schema"]["properties"]
    check(all(fields[key]["type"] == "boolean" and base[key] is False
              for key in ("playing", "comment_paused", "focus"))
          and base["drawer"] == "closed" and first["diagnostics_mode"] == "off",
          "Expected a clean Edit workspace with Play and F9 controls")

    def studio(**controls):
        return {"op": "viewport.studio", "controls": controls}

    running = {**base, "playing": True}
    focused = {**running, "focus": True}
    resumed = {**running, "drawer": "comments"}
    paused = {**resumed, "comment_paused": True}
    stopped = {**base, "drawer": "comments"}
    pause, resume = studio(comment_paused=True), studio(comment_paused=False)
    undo, redo = {"op": "viewport.undo"}, {"op": "viewport.redo"}
    # The last column pairs each inverse with its original entry, by step.
    steps = [
        (player, studio(playing=True), running, None),
        (writer, studio(focus=True), focused, None),
        ("F9", pause, paused, None),
        (player, undo, focused, 3),
        (player, redo, paused, 3),
        (player, resume, resumed, None),
        (player, pause, paused, None),
        (player, studio(playing=False), stopped, None),
        (player, undo, paused, 8),
        (player, redo, stopped, 8),
        (writer, studio(drawer="closed"), base, None),
    ]
    for bad, code in [(pause, "studio_not_playing"),
                      (studio(playing=True, comment_paused=True), "invalid_view_batch")]:
        player.call(args=request(first, bad), refused=code)
    prior, entries, commands = first, {}, []
    for index, (source, op, target, original) in enumerate(steps, 1):
        edit = request(prior, op)
        preview = viewer.call(args={**edit, "dry_run": True})
        check(preview["studio_controls"] == target and preview["audit"] == prior["audit"]
              and preview["view_revision"] == prior["view_revision"]
              and preview["display"]["playing"] is prior["studio_controls"]["playing"],
              "Play preview changed the live view or proposed the wrong controls")
        viewer.call(args=edit, refused="permission_denied")
        if source is not writer:
            denied = writer.call(args=edit, refused="permission_denied")
            check(denied["expected"] == "writer with execute permission"
                  and denied["got"] == "no execute grant", "Unexpected execute refusal")
        if index == 7:
            lease = writer.call("session_lease", {"op": "acquire", "dry_run": False})["lease"]
            check(lease["mine"] and lease["holder"] == ACTORS[1], "Unexpected lease owner")
            blocked = player.call(args=edit, refused="lease_held")
            check(blocked["lease_id"] == lease["lease_id"], "Wrong lease refusal")
            release = {"op": "release", "lease_id": lease["lease_id"], "dry_run": False}
            check(writer.call("session_lease", release)["lease"] is None, "Lease not released")
        current = viewer.call()
        check(state(current) == state(prior), "Preview or refused tool mutated the view")
        if prior["studio_controls"]["comment_paused"]:
            check(tick(current) == tick(prior), "Refused action disturbed paused Play")

        if source == "F9":
            check(current["display"]["studio"]["window"]["focused"], "Studio lost keyboard focus")
            p.tap("F9")
            actor = "studio"
        else:
            actor = source.info["actor"]
            sent = source.call(args=edit)
            commands.append((actor, "write" if source is writer else "execute", sent["view_revision"]))
        view = play_frame(p, viewer, current, target)
        if source != "F9":
            check(state(sent) == state(view), "Agent reply disagrees with the displayed workspace")
        if target["playing"] and target["drawer"] != prior["studio_controls"]["drawer"]:
            old_h = prior["display"]["stats"]["resolution"]["viewport_px"][1]
            new_h = view["display"]["stats"]["resolution"]["viewport_px"][1]
            delta = old_h - new_h if target["drawer"] == "comments" else new_h - old_h
            check(delta >= 90, "Comments did not visibly resize the Play viewport")
        if index == 9:
            check(tick(view) == 0, "Undo Stop did not start a fresh paused session")
        row = view["audit"][-1]
        change = op["op"].split(".")[-1] if original else "edit"
        check(view["origin"] == first["origin"] and view["revision"] == first["revision"]
              and view["audit"][:-1] == prior["audit"] and row["actor"] == actor
              and row["change"] == change and row["view_revision"] == view["view_revision"],
              "Play command changed the document or has no matching actor audit")
        if original:
            check(row["entry"] == entries[original], "Undo or redo applied to a different command")
        else:
            check(row["entry"] not in entries.values(), "New action reused a history entry")
            entries[index] = row["entry"]
        prior = view
        if index == 7:
            prior = pin_paused_play(viewer, player, prior)

    history = viewer.call("history_list")
    actions = history["actions"][len(initial):]
    pins = [(a["actor"], a["tier"]) for a in actions if a["tool"] == "debug_pins"]
    check(pins == [(PLAY_ACTORS[2], "write"), (ACTORS[0], "read"), (ACTORS[0], "read")],
          "Unexpected or missing pin audit")
    check(history["actions"][:len(initial)] == initial and len(actions) == len(commands) + 2 + len(pins)
          and all(a["revision"] == first["revision"] for a in actions)
          and [a["label"] for a in actions if a["tool"] == "session_lease"] == ["acquire", "release"]
          and [(a["actor"], a["tier"], a["view_revision"]) for a in actions
               if a["tool"] == "viewport" and a["scene"] == SCENE] == commands,
          "Unexpected or missing agent command audit")
    check(history["undo_count"] == history["redo_count"] == 0
          and history["revision"] == first["revision"] and viewer.call("session_info")["dirty"] is False,
          "The Play exercise edited the project")


def prove(directory, work, backend):
    studio, mcp = directory / "patina-studio", directory / "patina-mcp"
    check(all(path.is_file() and path.resolve().is_relative_to(TARGET)
              and os.access(path, os.X_OK) for path in (studio, mcp)),
          "Build both binaries in the configured Cargo target directory first")
    source = ROOT / "tools/distribution/templates/Meadowbrook"
    files = screen.manifest(source)
    check(set(files) == {"patina.project.json", SCENE, "behaviors/guide.pscript"}, "Unexpected fixture")
    project = work / "Meadowbrook"
    shutil.copytree(source, project, symlinks=True)
    check(screen.manifest(project) == files, "Fixture copy differs")
    icds = sorted(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"))
    if backend == "gl":
        icd = work / "absent-icd.json"
    else:
        check(icds and icds[0].is_file(), "Missing lavapipe ICD")
        icd = icds[0]
    options = SimpleNamespace(size=(1280, 800), geometry=screen.GEOMETRY, paired_baseline=None, startup_timeout=45,
                              xvfb="/usr/bin/Xvfb", icd=icd, expect_adapter="llvmpipe")
    env = screen.environment(work, options, work / "cache")
    # All processes share this private cwd. A short relative session
    # directory fits Unix sockets even in a deep checkout. JSON uses its absolute path.
    (work / "s").mkdir(mode=0o700)
    env["PATINA_SESSION_DIR"] = "s"
    with screen.private_desktop(work, env, options) as p, contextlib.ExitStack() as stack:
        # Before launching Studio, our only child is Xvfb. Check the already
        # connected Xlib descriptor before any pixel, input or selection operation.
        with socket.fromfd(p.socket, socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            fmt = struct.Struct("iII")
            pid, uid, _ = fmt.unpack(sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, fmt.size))
            check(pid > 0 and uid == os.getuid() and os.waitid(
                os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None, "Unexpected display")
        p.move(*screen.GEOMETRY["pointer"])
        cmd = [studio, "--project", project, "--share", "--simple", "--size", "1280x800",
               "--theme", "dark", "--ui-zoom", "1"]
        start = screen.CLOCK()
        child = subprocess.Popen(cmd, env=env, cwd=work, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stack.callback(screen.stop, child)
        screen.startup(p, child, start, options, {})
        p.focus_studio()
        viewer = stack.enter_context(agent(mcp, project, env, "viewer"))
        writer = stack.enter_context(agent(mcp, project, env, "artist", True))
        exercise(p, viewer, writer, env, project, mcp, backend)
        # The clipboard check above must finish with the original two clients.
        player = stack.enter_context(agent(mcp, project, env, "player", write=True, execute=True))
        exercise_play(p, viewer, writer, player)
        screen.check_alive(child)
    after = screen.manifest(project)
    for lock in (".patina-mcp.lock", ".patina-studio.lock"):
        check(after.pop(lock, None) in (None, screen.EMPTY_SHA), "Unexpected lock content")
    check(after == files == screen.manifest(source), "Authored files changed")


if __name__ == "__main__":
    try:
        check(sys.platform == "linux" and len(sys.argv) >= 2 and sys.argv[2:] in ([], ["--gl"]),
              "Run python3 -B tools/share_verify/workspace.py target/debug [--gl] on Linux")
        backend = "gl" if "--gl" in sys.argv[2:] else "vulkan"
        with tempfile.TemporaryDirectory(dir=TARGET) as tmp:
            prove(Path(sys.argv[1]).resolve(strict=True), Path(tmp), backend)
        print(f"PASS  Studio {backend} grants, diagnostics, X11 paste, Play, F9, an agent's Play pin, Stop and cross-client history.")
    except Failure as error:
        sys.exit(f"FAIL  {error}")
    except Exception as error:
        # Do not print private paths, setup text, messages or host records on failure.
        trace = error.__traceback__
        while trace.tb_next:
            trace = trace.tb_next
        sys.exit(f"FAIL  {type(error).__name__} in {trace.tb_frame.f_code.co_name} line {trace.tb_lineno}")
