#!/usr/bin/env python3
"""Check the visible shared workspace with two real stdio clients and an X11 paste.

From the repository root, run python3 -B tools/share_verify/workspace.py target/debug
after building patina-studio and patina-mcp together. Linux, Python 3.11+, Xvfb
with XTEST and DAMAGE, Mesa lavapipe and the X libraries used by measure_studio.
This standalone check leaves no screenshots, protocol logs or clipboard data.
"""
import contextlib
import ctypes as c
import json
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
sys.path.insert(0, str(ROOT / "tools"))
import measure_studio as screen

SCENE = "scenes/meadowbrook.scene.json"
ACTORS = ["stdio:viewer", "stdio:artist"]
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
    def __init__(self, proc, name, write):
        self.proc, self.seq = proc, 0
        hello = self.rpc("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                       "clientInfo": {"name": name, "version": "1"}})
        check(hello["protocolVersion"] == "2025-11-25", "Unexpected protocol")
        self.send({"method": "notifications/initialized"})
        self.info = self.call("session_info")
        check(self.info["hosted_by"] == "studio" and self.info["scene"] == SCENE
              and self.info["actor"] == "stdio:" + name and self.info["execute"] is False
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
def agent(binary, project, env, name, write=False):
    cmd = [binary, "--stdio", "--project", project] + (["--write"] if write else [])
    with subprocess.Popen(cmd, cwd=project.parent, env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, bufsize=0, stderr=subprocess.DEVNULL) as child:
        try:
            yield Agent(child, name, write)
            child.stdin.close()
            check(child.wait(timeout=TIMEOUT) == 0, "Bridge did not close cleanly")
        finally:
            screen.stop(child)


def frame(viewer, after=0, *, panel=False, menu=False):
    def probe():
        view = viewer.call()
        live, stats = view["display"]["studio"], view["display"]["stats"]
        if not live or not stats or int(stats["frame_id"]) <= after:
            return None
        panels, sharing = live["workspace"]["panels"], live["mcp"]
        if ("diagnostics" in panels) != panel or ("mcp" in panels) != menu:
            return None
        check(view["scene"] == live["project"]["path"] == sharing["shared_map"] == SCENE
              and live["workspace"]["surface"] == "map" and "map" in panels
              and live["project"]["dirty"] is False and live["project"]["scene"] == stats["scene"]
              and sharing["running"] and sharing["agents"] == ACTORS and sharing["transport"] == "stdio",
              "Wrong project, workspace or clients")
        check(stats["frame_id"] == live["frame_id"] and stats["playing"] is False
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


def diagnostics(p, viewer, sample, env):
    gpu = viewer.info["host_gpu"]
    check(gpu["backend"] == sample["adapter"]["backend"] == "vulkan"
          and gpu["adapter"] == sample["adapter"]["name"] and "llvmpipe" in gpu["adapter"].lower(),
          "Wrong or misreported renderer")
    w, h = sample["resolution"]["viewport_px"]
    common = ["Patina Studio diagnostics v1", 'Scene = "Meadowbrook Sample"', "Mode = Edit",
              "Window px = 1280 x 800", f"Viewport px = {w} x {h}", "Backend = vulkan",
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


def exercise(p, viewer, writer, env, project, binary):
    def request(view, *ops):
        return {"expected_revision": view["revision"], "expected_view_revision": view["view_revision"],
                "ops": ops, "dry_run": False}

    def state(view):
        return tuple(view[k] for k in ("scene", "origin", "revision", "view_revision", "diagnostics_mode",
                                      "studio_controls", "audit", "can_undo", "can_redo"))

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
    last = diagnostics(p, viewer, panel["display"]["stats"], env)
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


def prove(directory, work):
    studio, mcp = directory / "patina-studio", directory / "patina-mcp"
    check(all(path.is_file() and path.resolve().is_relative_to(ROOT / "target")
              and os.access(path, os.X_OK) for path in (studio, mcp)),
          "Build both binaries in this checkout's target directory first")
    source = ROOT / "testdata/upgrade/preview2/Meadowbrook"
    files = screen.manifest(source)
    check(set(files) == {"patina.project.json", SCENE, "behaviors/guide.pscript"}, "Unexpected fixture")
    project = work / "Meadowbrook"
    shutil.copytree(source, project, symlinks=True)
    check(screen.manifest(project) == files, "Fixture copy differs")
    icds = sorted(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"))
    check(icds and icds[0].is_file(), "Missing lavapipe ICD")
    options = SimpleNamespace(size=(1280, 800), geometry=screen.GEOMETRY, startup_timeout=45,
                              xvfb="/usr/bin/Xvfb", icd=icds[0], expect_adapter="llvmpipe")
    env = screen.environment(work, options, work / "cache")
    # The three processes share this private cwd. A short relative session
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
        exercise(p, viewer, writer, env, project, mcp)
        screen.check_alive(child)
    after = screen.manifest(project)
    for lock in (".patina-mcp.lock", ".patina-studio.lock"):
        check(after.pop(lock, None) in (None, screen.EMPTY_SHA), "Unexpected lock content")
    check(after == files == screen.manifest(source), "Authored files changed")


if __name__ == "__main__":
    try:
        check(sys.platform == "linux" and len(sys.argv) == 2,
              "Run python3 -B tools/share_verify/workspace.py target/debug on Linux")
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
            prove(Path(sys.argv[1]).resolve(strict=True), Path(tmp))
        print("PASS  Shared Studio workspace, grants, diagnostics, cross-client undo and X11 setup paste.")
    except Failure as error:
        sys.exit(f"FAIL  {error}")
    except Exception as error:
        # Do not print private paths, setup text, messages or host records on failure.
        trace = error.__traceback__
        while trace.tb_next:
            trace = trace.tb_next
        sys.exit(f"FAIL  {type(error).__name__} in {trace.tb_frame.f_code.co_name} line {trace.tb_lineno}")
