"""Linux capture helper for crossing.mjs. Only the test's private Xvfb receives input."""
import base64
import ctypes as c
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import tempfile
import time


def stop(process):
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


class Keys:
    """Address the game's named window on the new display, never the caller's desktop."""

    def __init__(self, display):
        x = self.x = c.CDLL("libX11.so.6")
        self.test = c.CDLL("libXtst.so.6")
        ptr, xid = c.c_void_p, c.c_ulong
        x.XOpenDisplay.argtypes = [c.c_char_p]
        x.XOpenDisplay.restype = ptr
        x.XCloseDisplay.argtypes = [ptr]
        x.XDefaultRootWindow.argtypes = [ptr]
        x.XDefaultRootWindow.restype = xid
        x.XQueryTree.argtypes = [ptr, xid, c.POINTER(xid), c.POINTER(xid),
                                 c.POINTER(c.POINTER(xid)), c.POINTER(c.c_uint)]
        x.XFetchName.argtypes = [ptr, xid, c.POINTER(c.c_char_p)]
        x.XFree.argtypes = [ptr]
        x.XSetInputFocus.argtypes = [ptr, xid, c.c_int, xid]
        x.XGetInputFocus.argtypes = [ptr, c.POINTER(xid), c.POINTER(c.c_int)]
        x.XKeysymToKeycode.argtypes = [ptr, xid]
        x.XSync.argtypes = [ptr, c.c_int]
        self.test.XTestFakeKeyEvent.argtypes = [ptr, c.c_uint, c.c_int, xid]
        self.d = x.XOpenDisplay(display.encode())
        if not self.d:
            raise RuntimeError("Cannot open the test display")
        self.window = None

    def find_player(self):
        x, d = self.x, self.d
        root, parent = c.c_ulong(), c.c_ulong()
        children, count = c.POINTER(c.c_ulong)(), c.c_uint()
        if not x.XQueryTree(d, x.XDefaultRootWindow(d), c.byref(root), c.byref(parent),
                            c.byref(children), c.byref(count)):
            return False
        try:
            for win in children[:count.value] if count.value else ():
                name = c.c_char_p()
                if x.XFetchName(d, win, c.byref(name)):
                    player = name.value == b"Patina 2D scene"
                    x.XFree(name)
                    if player:
                        self.window = win
                        return True
        finally:
            if children:
                x.XFree(children)
        return False

    def right(self, down):
        x, d = self.x, self.d
        x.XSetInputFocus(d, self.window, 2, 0)
        focus, revert = c.c_ulong(), c.c_int()
        x.XGetInputFocus(d, c.byref(focus), c.byref(revert))
        code = x.XKeysymToKeycode(d, 0xff53)  # XK_Right
        if focus.value != self.window or not code or not self.test.XTestFakeKeyEvent(d, code, down, 0):
            raise RuntimeError("Cannot send Right to the exported player")
        x.XSync(d, 0)


def reply(**message):
    print(json.dumps(message), flush=True)


def capture(exe, display):
    keys = Keys(display)
    env = {**os.environ, "DISPLAY": display, "WGPU_BACKEND": "vulkan",
           "WINIT_X11_SCALE_FACTOR": "1", "RUST_LOG": "warn,engine_render=info"}
    env.pop("WAYLAND_DISPLAY", None)
    env.pop("WAYLAND_SOCKET", None)
    env.pop("XAUTHORITY", None)
    with tempfile.TemporaryFile() as log:
        started = time.monotonic()
        game = subprocess.Popen([exe], env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 30
            selected = None
            while time.monotonic() < deadline and game.poll() is None:
                # pread leaves the game process's file position untouched.
                text = os.pread(log.fileno(), 1 << 20, 0).decode(errors="replace")
                selected = re.search(r"engine_render adapter: (.*) \((\w+), (\w+)\)", text)
                if selected and keys.find_player():
                    break
                time.sleep(.05)
            else:
                raise RuntimeError("No Vulkan player window and adapter log")
            adapter, backend, device = selected.groups()
            if backend != "Vulkan":
                raise RuntimeError(f"Expected Vulkan, selected {backend}")
            reply(adapter=adapter, backend=backend, deviceType=device)
            for line in sys.stdin:
                if game.poll() is not None:
                    raise RuntimeError(f"Export exited with {game.returncode}")
                command = line.strip()
                if command in ("down", "up"):
                    keys.right(command == "down")
                    reply(ok=True)
                elif command == "frame":
                    # Read the real window, excluding the pointer. Keep the exact
                    # 3x frame for evidence and sample its centre texels in JS.
                    raw = subprocess.check_output([
                        "ffmpeg", "-loglevel", "error", "-f", "x11grab", "-draw_mouse", "0",
                        "-window_id", str(keys.window), "-i", display, "-frames:v", "1",
                        "-pix_fmt", "rgba", "-threads", "1", "-f", "rawvideo", "-"
                    ], timeout=10)
                    if len(raw) != 960 * 540 * 4:
                        raise RuntimeError(f"Expected 960x540 RGBA, got {len(raw)} bytes")
                    elapsed = time.monotonic() - started
                    # Read the high-water mark of this player, excluding the capture tool.
                    status = Path(f"/proc/{game.pid}/status").read_text(encoding="utf-8")
                    peak = re.search(r"^VmHWM:\s+(\d+) kB$", status, re.M)
                    reply(frame=base64.b64encode(raw).decode("ascii"),
                          elapsedMs=round(elapsed * 1000, 2),
                          peakRssKiB=int(peak[1]) if peak else None)
                else:
                    raise ValueError("Unknown capture command")
        except Exception:
            print(os.pread(log.fileno(), 1 << 20, 0).decode(errors="replace")[-3000:], file=sys.stderr)
            raise
        finally:
            stop(game)
            keys.x.XCloseDisplay(keys.d)


if __name__ == "__main__":
    # -displayfd allocates a fresh server atomically. Never fall back to DISPLAY.
    executable = Path(sys.argv[1]).resolve(strict=True)
    server = subprocess.Popen(["Xvfb", "-displayfd", "1", "-screen", "0", "1280x800x24",
                               "-nolisten", "tcp", "-noreset"], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE)
    try:
        if not select.select([server.stdout], [], [], 10)[0]:
            raise RuntimeError("Xvfb did not start")
        number = server.stdout.readline().strip()
        if not number.isdigit() or server.poll() is not None:
            raise RuntimeError("No private display available")
        capture(executable, ":" + number.decode("ascii"))
    finally:
        stop(server)
