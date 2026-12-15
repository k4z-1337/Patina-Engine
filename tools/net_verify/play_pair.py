"""Run the desktop Play x2 gate in a private Xvfb display on Linux.

Build patina-studio and patina-mcp first. Run from the repository root with
python3 tools/net_verify/play_pair.py [target/debug].
"""
import ctypes as c
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile
import time


def until(check, label):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(.04)
    raise TimeoutError(label)


class Desktop:
    """Drive only the two named windows on the isolated display."""

    def __init__(self):
        x = self.x = c.CDLL("libX11.so.6")
        self.xtst = c.CDLL("libXtst.so.6")
        ptr, xid = c.c_void_p, c.c_ulong
        x.XOpenDisplay.argtypes = [c.c_char_p]
        x.XOpenDisplay.restype = ptr
        self.display = x.XOpenDisplay(None)
        assert self.display
        x.XDefaultRootWindow.argtypes = [ptr]
        x.XDefaultRootWindow.restype = xid
        x.XQueryTree.argtypes = [ptr, xid, c.POINTER(xid), c.POINTER(xid),
                                 c.POINTER(c.POINTER(xid)), c.POINTER(c.c_uint)]
        x.XFetchName.argtypes = [ptr, xid, c.POINTER(c.c_char_p)]
        x.XFree.argtypes = [ptr]
        x.XSetInputFocus.argtypes = [ptr, xid, c.c_int, xid]
        x.XStringToKeysym.argtypes = [c.c_char_p]
        x.XStringToKeysym.restype = xid
        x.XKeysymToKeycode.argtypes = [ptr, xid]
        x.XSync.argtypes = [ptr, c.c_int]
        self.xtst.XTestFakeKeyEvent.argtypes = [ptr, c.c_uint, c.c_int, xid]

    def windows(self):
        root, parent = c.c_ulong(), c.c_ulong()
        children, count = c.POINTER(c.c_ulong)(), c.c_uint()
        x, disp = self.x, self.display
        assert x.XQueryTree(disp, x.XDefaultRootWindow(disp), c.byref(root),
                            c.byref(parent), c.byref(children), c.byref(count))
        found = {}
        for window in children[:count.value]:
            name = c.c_char_p()
            if x.XFetchName(disp, window, c.byref(name)):
                for client in (1, 2):
                    if name.value == f"Patina Play x2 - Client {client}".encode():
                        assert client not in found
                        found[client] = window
                x.XFree(name)
        x.XFree(children)
        return found

    def focus(self, window):
        self.x.XSetInputFocus(self.display, window, 2, 0)
        self.x.XSync(self.display, 0)

    def key(self, name, down):
        code = self.x.XKeysymToKeycode(self.display, self.x.XStringToKeysym(name.encode()))
        assert code and self.xtst.XTestFakeKeyEvent(self.display, code, down, 0)
        self.x.XSync(self.display, 0)


def markers(window, path):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "x11grab",
                    "-draw_mouse", "0", "-window_id", str(window), "-i", os.environ["DISPLAY"],
                    "-frames:v", "1", str(path)], check=True, timeout=8)
    raw = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-i", str(path),
                                   "-vf", "crop=iw:ih-140:0:60", "-pix_fmt", "rgb24",
                                   "-f", "rawvideo", "-"], timeout=8)
    points = []
    for color in (bytes.fromhex("62d5bc"), bytes.fromhex("eba477")):
        pixels = [i // 3 for i in range(0, len(raw), 3) if raw[i:i+3] == color]
        if len(pixels) < 200:
            return None
        points.append([round(sum(p % 560 for p in pixels) / len(pixels)),
                       round(sum(p // 560 for p in pixels) / len(pixels))])
    return points


def exercise(agent, out):
    desktop = Desktop()
    request_id = 0

    def rpc(method, params):
        nonlocal request_id
        request_id += 1
        print(json.dumps(dict(jsonrpc="2.0", id=request_id, method=method, params=params)),
              file=agent.stdin, flush=True)
        assert select.select([agent.stdout], [], [], 20)[0], method
        response = json.loads(agent.stdout.readline())
        assert response["id"] == request_id and "result" in response, response
        return response["result"]

    rpc("initialize", dict(protocolVersion="2025-11-25", capabilities={},
                           clientInfo=dict(name="desktop-pair-test", version="1")))
    print('{"jsonrpc":"2.0","method":"notifications/initialized"}', file=agent.stdin, flush=True)

    def call(**arguments):
        result = rpc("tools/call", dict(name="net_preset", arguments=arguments))
        assert not result["isError"], result
        return result["structuredContent"]

    def read():
        state = call(op="pair_status")
        assert state["views"][0] == state["views"][1]
        return state

    def commit(op):
        return call(op="pair", commands=[dict(op=op)], expected_revision=read()["revision"])

    def opened():
        current = desktop.windows()
        return current if len(current) == 2 else None

    def capture(label):
        return [until(lambda: markers(windows[i], out / f"{label}-{i}.png"), "client markers")
                for i in (1, 2)]

    start = commit("start")
    assert start["tick"] == 1
    windows = until(opened, "two visible client windows")
    before = capture("initial")
    last = start["views"][0]
    for client, key in [(1, "Left"), (2, "s")]:
        desktop.focus(windows[client])
        desktop.key(key, True)
        try:
            until(lambda: read()["views"][0][client-1] != last[client-1], key)
        finally:
            desktop.key(key, False)
        until(lambda: read()["axes"] == [[0, 0], [0, 0]], "released axes")
        state = read()
        new = state["views"][0]
        assert new[2-client] == last[2-client]
        assert new[0][0] < 0 and new[0][1] == 0 and new[1][0] == 1536
        assert client == 1 or new[1][1] > 0
        last = new
    after = capture("moved")
    for old, new in zip(before, after):
        assert new[0][0] < old[0][0] and new[1][1] > old[1][1], (old, new)
    desktop.key("Escape", True)
    desktop.key("Escape", False)
    until(lambda: not read()["running"] and not desktop.windows(), "Esc closes both")
    assert commit("undo")["digest"] == state["digest"]
    until(opened, "MCP undo reopens both")
    assert not commit("stop")["running"]
    until(lambda: not desktop.windows(), "MCP stop closes both")
    assert not read()["running"]
    print(json.dumps(dict(tick=state["tick"], positions_q64=last, before=before, after=after)))


def run(bin_dir):
    out = Path("target/pair-proof")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir="target") as tmp, (out / "studio.log").open("w") as log:
        scratch = Path(tmp).resolve()
        project = scratch / "project"
        shutil.copytree("tools/distribution/templates/Meadowbrook", project)
        scene = "scenes/meadowbrook.scene.json"
        original = (project / scene).read_bytes()
        sessions = scratch / "s"
        env = dict(os.environ, PATINA_SESSION_DIR=str(sessions), XDG_RUNTIME_DIR=str(scratch),
                   WGPU_BACKEND="vulkan", WINIT_X11_SCALE_FACTOR="1")
        env.pop("WAYLAND_DISPLAY", None)
        studio = subprocess.Popen([bin_dir / "patina-studio", "--project", project, "--share"],
                                  env=env, stdout=log, stderr=log)
        try:
            until(lambda: list(sessions.glob("*.json")) or studio.poll() is not None, "sharing")
            assert studio.poll() is None, "see target/pair-proof/studio.log"
            with subprocess.Popen([bin_dir / "patina-mcp", "--stdio", "--execute", "--project",
                                   project, "--scene", scene], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=log, text=True, env=env) as agent:
                try:
                    exercise(agent, out)
                finally:
                    agent.terminate()
            assert studio.poll() is None and (project / scene).read_bytes() == original
        finally:
            studio.terminate()
            studio.wait(timeout=10)


if __name__ == "__main__":
    if "--private-display" in sys.argv:
        run(Path(sys.argv[2]))
    else:
        subprocess.run(["xvfb-run", "-a", "-s", "-screen 0 1920x1080x24 -nolisten tcp",
                        sys.executable, __file__, "--private-display",
                        sys.argv[1] if len(sys.argv) > 1 else "target/debug"], check=True, timeout=120)
