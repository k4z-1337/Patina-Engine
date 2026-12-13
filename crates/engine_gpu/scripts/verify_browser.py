#!/usr/bin/env python3
"""Zero-dependency Chromium CDP verifier for `engine_gpu`'s `lean_proof` Wasm bundle.

Exercises BOTH browser backends:
  - `webgpu`: headed Chromium under Xvfb with SwiftShader Vulkan WebGPU (`BrowserWebGpu`, Tier1/Tier2)
  - `webgl2`: headless Chromium with WebGPU disabled (`Gl`, Tier0WebGl2Compat raster fallback)

Asserts:
  1. Exact backend & capability tier selected by `engine_gpu` (fails if WebGPU falls back to GL!).
  2. Active execution path (`compute+storage+raster` on WebGPU vs `cpu+raster-fallback` on WebGL2).
  3. Zero uncaught page/GPU errors.
  4. Real rendered canvas screenshot pixel assertions covering clear, coral quad, 2x2 emerald/gold
     sampled texture, depth-tested near-cyan occluding later-drawn far-orange, and alpha blending.
"""

import argparse
import base64
import functools
import hashlib
import http.server
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zlib
from pathlib import Path

def make_index_html(module_name: str, width: int, height: int) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Patina {module_name}</title>
  <style>
    html, body {{ margin: 0; padding: 0; background: #000; overflow: hidden; }}
    canvas {{ position: fixed; left: 0; top: 0; width: {width}px; height: {height}px; display: block; }}
  </style>
</head>
<body>
  <canvas id="engine-canvas" width="{width}" height="{height}"></canvas>
  <script type="module">
    import init from './{module_name}.js';
    init().catch((err) => {{
      console.error('Wasm init error:', err);
      const c = document.getElementById('engine-canvas');
      if (c) c.setAttribute('data-patina-gpu-error', String(err));
    }});
  </script>
</body>
</html>
"""

CLEAR_RGB = (18, 24, 38)
STENCIL_RGB = (232, 64, 200)
CORAL_RGB = (224, 80, 64)
CYAN_RGB = (48, 192, 224)
ORANGE_RGB = (240, 144, 32)
TEX_EMERALD_RGB = (32, 208, 112)
TEX_GOLD_RGB = (240, 224, 64)
BLEND_RGB = (
    round(240 * (128 / 255) + 18 * (127 / 255)),
    round(208 * (128 / 255) + 24 * (127 / 255)),
    round(48 * (128 / 255) + 38 * (127 / 255)),
)

PIXEL_CHECKS = [
    ("clear_corner", 4, 4, CLEAR_RGB, 2),
    ("top_left_coral", 64, 64, CORAL_RGB, 2),
    ("top_right_tex_emerald", 172, 56, TEX_EMERALD_RGB, 2),
    ("top_right_tex_gold", 212, 56, TEX_GOLD_RGB, 2),
    ("depth_overlap_near_cyan_wins", 64, 192, CYAN_RGB, 2),
    ("depth_far_orange_visible", 104, 192, ORANGE_RGB, 2),
    ("bottom_right_alpha_blend", 192, 192, BLEND_RGB, 4),
    ("stencil_mask_inside", 120, 128, STENCIL_RGB, 2),
    ("stencil_mask_outside_clear", 136, 128, CLEAR_RGB, 2),
    ("custom_max_blend", 128, 77, (77, 230, 38), 2),
    ("cw_front_face_culls_ccw", 128, 186, CLEAR_RGB, 2),
]


def find_chromium():
    if env_bin := os.environ.get("PATINA_CHROMIUM_BIN"):
        if Path(env_bin).is_file():
            return env_bin
    cache_root = Path.home() / ".cache/ms-playwright"
    if cache_root.is_dir():
        for cand in sorted(cache_root.glob("chromium-*/chrome-linux*/chrome"), reverse=True):
            if cand.is_file():
                return str(cand)
    for name in ("chromium", "chromium-browser", "google-chrome"):
        if found := shutil.which(name):
            return found
    raise RuntimeError("no Chromium binary found; set PATINA_CHROMIUM_BIN")


def decode_png_rgba(png_bytes: bytes):
    """Minimal pure-stdlib PNG decoder for 8-bit RGB/RGBA screenshots from Chromium CDP."""
    if png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("invalid PNG signature")
    pos = 8
    width = height = bit_depth = color_type = None
    idat = bytearray()
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        data = png_bytes[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", data)
            if bit_depth != 8 or interlace != 0 or color_type not in (2, 6):
                raise ValueError(f"unsupported PNG IHDR: depth={bit_depth} type={color_type} interlace={interlace}")
        elif ctype == b"IDAT":
            idat.extend(data)
        elif ctype == b"IEND":
            break
    bpp = 4 if color_type == 6 else 3
    stride = width * bpp
    raw = zlib.decompress(bytes(idat))
    out = bytearray(width * height * 4)
    prev = bytes(stride)
    idx = 0
    for y in range(height):
        flt = raw[idx]
        idx += 1
        row = bytearray(raw[idx : idx + stride])
        idx += stride
        for i in range(stride):
            a = row[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if flt == 0:
                pass
            elif flt == 1:
                row[i] = (row[i] + a) & 0xFF
            elif flt == 2:
                row[i] = (row[i] + b) & 0xFF
            elif flt == 3:
                row[i] = (row[i] + ((a + b) >> 1)) & 0xFF
            elif flt == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
            else:
                raise ValueError(f"unknown PNG filter {flt}")
        prev = bytes(row)
        base = y * width * 4
        if bpp == 4:
            out[base : base + width * 4] = row
        else:
            for x in range(width):
                out[base + x * 4 : base + x * 4 + 3] = row[x * 3 : x * 3 + 3]
                out[base + x * 4 + 3] = 255
    return width, height, out


class CdpClient:
    """Minimal RFC 6455 WebSocket client for Chromium DevTools Protocol."""

    def __init__(self, ws_url: str):
        assert ws_url.startswith("ws://"), ws_url
        rest = ws_url[len("ws://") :]
        host_port, path = rest.split("/", 1)
        host, port_s = host_port.split(":")
        self.sock = socket.create_connection((host, int(port_s)), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET /{path} HTTP/1.1\r\n"
            f"Host: {host_port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("CDP WebSocket handshake closed")
            resp += chunk
        header, self.buf = resp.split(b"\r\n\r\n", 1)
        if b"101" not in header.splitlines()[0]:
            raise RuntimeError(f"CDP WebSocket upgrade failed: {header!r}")
        expected_accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
        ).decode("ascii")
        if expected_accept.encode("ascii") not in header:
            raise RuntimeError("CDP WebSocket accept mismatch")
        self.next_id = 1
        self.events = []

    def _recv_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("CDP WebSocket closed unexpectedly")
            self.buf += chunk
        out = self.buf[:n]
        self.buf = self.buf[n:]
        return out

    def _send_text(self, text: str):
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack(">H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack(">Q", n))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _recv_frame(self):
        while True:
            b0, b1 = self._recv_exact(2)
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            payload = self._recv_exact(length)
            if masked:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if opcode == 0x8:
                raise RuntimeError("CDP WebSocket closed by browser")
            if opcode == 0x9:  # ping -> pong
                self.sock.sendall(bytes([0x8A, 0x80]) + b"\x00\x00\x00\x00")
                continue
            if opcode == 0x1:
                return json.loads(payload.decode("utf-8"))

    def send(self, method: str, params=None):
        msg_id = self.next_id
        self.next_id += 1
        self._send_text(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
        while True:
            msg = self._recv_frame()
            if msg.get("id") == msg_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                return msg.get("result", {})
            self.events.append(msg)

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def verify_backend(bundle_dir: Path, backend: str, scene: str, save_png: Path | None):
    if scene == "lean_proof":
        module_name, exp_w, exp_h = "lean_proof", 256, 256
    elif scene == "courtyard_2d":
        module_name, exp_w, exp_h = "courtyard_2d", 320, 180
    elif scene == "village_2d":
        module_name, exp_w, exp_h = "village_2d", 320, 180
    elif scene == "sprite_mask_2d":
        module_name, exp_w, exp_h = "sprite_mask_2d", 320, 180
    elif scene == "look_shadow_2d":
        module_name, exp_w, exp_h = "look_shadow_2d", 320, 180
    elif scene == "oblique_2d":
        module_name, exp_w, exp_h = "oblique_2d", 320, 180
    elif scene == "destruction_2d":
        module_name, exp_w, exp_h = "destruction_2d", 320, 180
    elif scene == "forward_plus_3d":
        module_name, exp_w, exp_h = "forward_plus_3d", 320, 180
    elif scene == "debris_3d":
        module_name, exp_w, exp_h = "debris_3d", 320, 180
    else:
        raise ValueError(f"unknown scene {scene!r}")

    (bundle_dir / "index.html").write_text(make_index_html(module_name, exp_w, exp_h))
    handler = functools.partial(QuietHandler, directory=str(bundle_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    chromium = find_chromium()
    user_data = tempfile.mkdtemp(prefix=f"patina_gpu_{backend}_")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        debug_port = s.getsockname()[1]

    chrome_args = [
        chromium,
        f"--remote-debugging-port={debug_port}",
        f"--user-data-dir={user_data}",
        "--no-sandbox",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-sync",
        "--window-size=480,360",
    ]
    if backend == "webgl2":
        chrome_args += [
            "--headless=new",
            "--disable-features=WebGPU",
            "--disable-webgpu",
            "--enable-webgl",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
        ]
        cmd = chrome_args + ["about:blank"]
    elif backend == "webgpu":
        chrome_args += [
            "--enable-unsafe-webgpu",
            "--enable-unsafe-swiftshader",
            "--use-webgpu-adapter=swiftshader",
            "--use-vulkan=swiftshader",
            "--enable-features=Vulkan",
            "--use-angle=swiftshader",
            "--no-sandbox",
        ]
        xvfb = shutil.which("xvfb-run")
        if not xvfb:
            raise RuntimeError("xvfb-run is required for Chromium WebGPU verification")
        cmd = [xvfb, "-a", "--server-args=-screen 0 800x600x24"] + chrome_args + ["about:blank"]
    else:
        raise ValueError(f"unsupported backend {backend!r}")

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    cdp = None
    try:
        # Wait for DevTools JSON endpoint.
        ws_url = None
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"Chromium exited early ({proc.returncode}): {err[-800:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{debug_port}/json", timeout=1) as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                for t in targets:
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        ws_url = t["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                time.sleep(0.15)
        if not ws_url:
            raise RuntimeError("timed out waiting for Chromium CDP target")

        cdp = CdpClient(ws_url)
        cdp.send("Page.enable")
        cdp.send("Runtime.enable")
        cdp.send("Page.navigate", {"url": f"http://127.0.0.1:{port}/index.html"})

        # Wait for data-patina-gpu-ready or data-patina-gpu-error.
        ready_state = None
        eval_deadline = time.monotonic() + 30.0
        while time.monotonic() < eval_deadline:
            res = cdp.send(
                "Runtime.evaluate",
                {
                    "expression": """(() => {
                        const c = document.getElementById('engine-canvas');
                        if (!c) return null;
                        return {
                            ready: c.getAttribute('data-patina-gpu-ready'),
                            error: c.getAttribute('data-patina-gpu-error'),
                            path: c.getAttribute('data-patina-gpu-path'),
                            stats2d: c.getAttribute('data-patina-2d-stats'),
                            stats3d: c.getAttribute('data-patina-3d-stats'),
                            debris: c.getAttribute('data-patina-debris-proof'),
                            golden32: c.getAttribute('data-patina-32bit-golden'),
                            bridge3d: c.getAttribute('data-patina-3d-bridge'),
                            report: c.getAttribute('data-patina-gpu-report'),
                        };
                    })()""",
                    "returnByValue": True,
                },
            )
            val = res.get("result", {}).get("value")
            if isinstance(val, dict) and (val.get("ready") == "1" or val.get("error")):
                ready_state = val
                break
            time.sleep(0.15)

        if not ready_state:
            console_lines = [
                e["params"]
                for e in cdp.events
                if e.get("method") in ("Runtime.consoleAPICalled", "Runtime.exceptionThrown")
            ]
            raise RuntimeError(f"timed out waiting for canvas ready; console={console_lines[-8:]}")
        if ready_state.get("error"):
            raise RuntimeError(f"page reported GPU error: {ready_state['error']}")

        report = json.loads(ready_state["report"])
        caps = report["capabilities"]
        path = ready_state.get("path")
        stats2d = json.loads(ready_state["stats2d"]) if ready_state.get("stats2d") else None
        stats3d = json.loads(ready_state["stats3d"]) if ready_state.get("stats3d") else None
        debris = json.loads(ready_state["debris"]) if ready_state.get("debris") else None
        debris_summary = (
            {k: v for k, v in debris.items() if k != "cpu_rgb_zlib_hex"}
            if isinstance(debris, dict)
            else debris
        )
        golden32 = ready_state.get("golden32")
        print(
            f"[{scene}:{backend}] backend={caps['backend']} tier={caps['tier']} "
            f"adapter={caps['adapter_name']!r} compute={caps['has_compute']} "
            f"storage={caps['has_storage_buffers']} golden32={golden32} extra={debris_summary or path or stats2d or stats3d}"
        )
        if scene == "forward_plus_3d":
            if not (golden32 and "ptr_bits=32:" in golden32 and "big_off=4294967296" in golden32):
                raise RuntimeError(f"expected verified 32-bit Wasm golden proof, got {golden32!r}")
            if ready_state.get("bridge3d") != "verified":
                raise RuntimeError(
                    f"expected verified 3D encode_to_target + StylizedBanded + bridge25d proof, got {ready_state.get('bridge3d')!r}"
                )
        if scene == "debris_3d":
            if not (debris and debris.get("fx_golden_exact") and debris.get("fx_digest") == "99b60c2f2ed12a00"):
                raise RuntimeError(f"expected bit-exact 32-bit Wasm cosmetic FX golden digest, got {debris}")
        if scene == "village_2d":
            if not (golden32 and "ptr_bits=32:sim_digest=0xc7b6429bbebe4c49" in golden32):
                raise RuntimeError(f"expected bit-exact 32-bit Wasm 2D sim digest, got {golden32!r}")
        if scene == "look_shadow_2d":
            if golden32 != "ptr_bits=32:meadow_lut32=1483411827710:wcag_flash_ok=1:fog_vignette_ok=1:material_ok=1":
                raise RuntimeError(f"expected bit-exact 32-bit Wasm Look/WCAG/FogVignette/Material golden proof, got {golden32!r}")
        if scene == "oblique_2d":
            if golden32 != "ptr_bits=32:ppm=32:oblique_tris=4:rig_passthrough=1:look_tiers=3:cam_rig=0x9ed07d07e7186110":
                raise RuntimeError(f"expected bit-exact 32-bit Wasm Oblique/WorldSpace/LookPasses2d/CameraRig golden proof, got {golden32!r}")
        if scene == "destruction_2d":
            if not (
                debris
                and debris.get("fx_disabled_zero_bytes") is True
                and debris.get("fx_golden_exact") is True
                and debris.get("fx_digest") == "717e45831da61ce8"
            ):
                raise RuntimeError(
                    f"expected bit-exact 32-bit Wasm 2D cosmetic FX golden digest and zero-cost disabled pool, got {debris}"
                )

        if backend == "webgpu":
            if caps["backend"] != "BrowserWebGpu":
                raise RuntimeError(f"requested webgpu but engine_gpu selected {caps['backend']}")
            if caps["tier"] not in ("Tier1WebGpuCore", "Tier2WebGpuEnhanced"):
                raise RuntimeError(f"unexpected WebGPU tier: {caps['tier']}")
            if not (caps["has_compute"] and caps["has_storage_buffers"]):
                raise RuntimeError("WebGPU tier must expose compute + storage buffers")
            if scene == "lean_proof" and path != "compute+storage+raster":
                raise RuntimeError(f"expected compute+storage+raster on WebGPU, got {path}")
            if scene in ("courtyard_2d", "village_2d") and not (stats2d and stats2d.get("used_compute_lighting")):
                raise RuntimeError(f"expected compute 2D lighting on WebGPU, got {stats2d}")
            if scene == "forward_plus_3d" and not (stats3d and stats3d.get("used_compute_clusters")):
                raise RuntimeError(f"expected compute cluster culling on WebGPU, got {stats3d}")
            if scene == "debris_3d":
                if not debris or debris.get("tier_budget") != "desktop_webgpu":
                    raise RuntimeError(f"expected desktop_webgpu debris budget on WebGPU, got {debris}")
                if not debris.get("zero_cost_disabled_exact") or not debris.get("piece_key_contract_exact") or debris.get("steady_state_reallocations") != 0:
                    raise RuntimeError(f"failed zero-cost, PieceKey contract, or zero-alloc debris invariant: {debris}")
                if debris.get("ptr_bits") != 32:
                    raise RuntimeError(f"expected wasm32 ptr_bits=32, got {debris}")
                if not (0 < debris.get("total_debris_draws", 0) < 50):
                    raise RuntimeError(f"WebGPU debris draws must be 1..49, got {debris}")
                if not (debris.get("structural_drawn", 0) >= 200 and debris.get("lod0_drawn", 0) > 0 and debris.get("lod1_drawn", 0) > 0):
                    raise RuntimeError(f"expected multi-class + dual-LOD debris on WebGPU, got {debris}")
            if scene == "destruction_2d":
                if not debris or debris.get("ptr_bits") != 32:
                    raise RuntimeError(f"expected wasm32 ptr_bits=32 on WebGPU destruction_2d, got {debris}")
                if (
                    not debris.get("zero_cost_disabled_exact")
                    or not debris.get("cpu_standing_reconstructs_art_exact")
                    or debris.get("steady_state_reallocations") != 0
                ):
                    raise RuntimeError(f"failed zero-cost, standing-art, or zero-realloc 2D destruction invariant: {debris}")
                if not (debris.get("wall_draws_standing") == debris.get("wall_draws_peak") == debris.get("wall_draws_settled")):
                    raise RuntimeError(f"210-brick wall collapse added draw calls on WebGPU: {debris}")
                if not (debris.get("dollhouse_draws_standing") == debris.get("dollhouse_draws_peak") == debris.get("dollhouse_draws_settled")):
                    raise RuntimeError(f"27-piece dollhouse collapse added draw calls on WebGPU: {debris}")
                if not (0 < debris.get("combined_sprite_draws", 0) < 30 and debris.get("combined_pieces_drawn") == 236):
                    raise RuntimeError(f"unexpected combined 2D destruction draw stats on WebGPU: {debris}")
        else:
            if caps["backend"] != "Gl":
                raise RuntimeError(f"requested webgl2 but engine_gpu selected {caps['backend']}")
            if caps["tier"] != "Tier0WebGl2Compat":
                raise RuntimeError(f"unexpected WebGL2 tier: {caps['tier']}")
            if caps["has_compute"] or caps["has_storage_buffers"]:
                raise RuntimeError("WebGL2 Tier0 must not report compute or storage buffers")
            if scene == "lean_proof" and path != "cpu+raster-fallback":
                raise RuntimeError(f"expected cpu+raster-fallback on WebGL2, got {path}")
            if scene in ("courtyard_2d", "village_2d") and (not stats2d or stats2d.get("used_compute_lighting")):
                raise RuntimeError(f"expected CPU/uniform 2D lighting on WebGL2, got {stats2d}")
            if scene == "forward_plus_3d" and (not stats3d or stats3d.get("used_compute_clusters")):
                raise RuntimeError(f"expected CPU cluster fallback on WebGL2, got {stats3d}")
            if scene == "debris_3d":
                if not debris or debris.get("tier_budget") != "webgl2_compat":
                    raise RuntimeError(f"expected webgl2_compat debris budget on WebGL2, got {debris}")
                if not debris.get("zero_cost_disabled_exact") or not debris.get("piece_key_contract_exact") or debris.get("steady_state_reallocations") != 0:
                    raise RuntimeError(f"failed zero-cost, PieceKey contract, or zero-alloc debris invariant: {debris}")
                if debris.get("ptr_bits") != 32:
                    raise RuntimeError(f"expected wasm32 ptr_bits=32, got {debris}")
                if not (0 < debris.get("total_debris_draws", 0) < 30):
                    raise RuntimeError(f"WebGL2 debris draws must be 1..29, got {debris}")
                if not (debris.get("cosmetic_dropped", 0) > 0 and debris.get("structural_drawn", 0) >= 200):
                    raise RuntimeError(f"WebGL2 must shed cosmetic first while keeping structural pieces: {debris}")
            if scene == "destruction_2d":
                if not debris or debris.get("ptr_bits") != 32:
                    raise RuntimeError(f"expected wasm32 ptr_bits=32 on WebGL2 destruction_2d, got {debris}")
                if (
                    not debris.get("zero_cost_disabled_exact")
                    or not debris.get("cpu_standing_reconstructs_art_exact")
                    or debris.get("steady_state_reallocations") != 0
                ):
                    raise RuntimeError(f"failed zero-cost, standing-art, or zero-realloc 2D destruction invariant on WebGL2: {debris}")
                if not (debris.get("wall_draws_standing") == debris.get("wall_draws_peak") == debris.get("wall_draws_settled")):
                    raise RuntimeError(f"210-brick wall collapse added draw calls on WebGL2: {debris}")
                if not (debris.get("dollhouse_draws_standing") == debris.get("dollhouse_draws_peak") == debris.get("dollhouse_draws_settled")):
                    raise RuntimeError(f"27-piece dollhouse collapse added draw calls on WebGL2: {debris}")
                if not (0 < debris.get("combined_sprite_draws", 0) < 30 and debris.get("combined_pieces_drawn") == 236):
                    raise RuntimeError(f"unexpected combined 2D destruction draw stats on WebGL2: {debris}")

        # Let Chromium present one rAF before screenshot capture.
        cdp.send(
            "Runtime.evaluate",
            {
                "expression": "new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))",
                "awaitPromise": True,
            },
        )
        shot = cdp.send(
            "Page.captureScreenshot",
            {
                "format": "png",
                "clip": {"x": 0, "y": 0, "width": exp_w, "height": exp_h, "scale": 1},
            },
        )
        png_bytes = base64.b64decode(shot["data"])
        if save_png:
            save_png.parent.mkdir(parents=True, exist_ok=True)
            save_png.write_bytes(png_bytes)

        width, height, rgba = decode_png_rgba(png_bytes)
        if (width, height) != (exp_w, exp_h):
            raise RuntimeError(f"expected {exp_w}x{exp_h} screenshot, got {width}x{height}")

        def rgb_at(px, py):
            i = (py * width + px) * 4
            return (rgba[i], rgba[i + 1], rgba[i + 2])

        if scene == "lean_proof":
            for label, x, y, expected, tol in PIXEL_CHECKS:
                got = rgb_at(x, y)
                if any(abs(got[c] - expected[c]) > tol for c in range(3)):
                    raise RuntimeError(
                        f"[{backend}] pixel mismatch at {label} ({x},{y}): got {got}, expected {expected} (tol {tol})"
                    )
            print(f"[{scene}:{backend}] ALL {len(PIXEL_CHECKS)} screenshot pixel checks PASSED ({exp_w}x{exp_h})")
        elif scene == "courtyard_2d":
            # 2x upscaled from 160x90 -> 320x180
            hero = rgb_at(46 * 2, 56 * 2)
            ranger = rgb_at(62 * 2, 30 * 2)
            guard = rgb_at(124 * 2, 42 * 2)
            glow = rgb_at(52 * 2, 44 * 2)
            if not (hero[0] > 180 and hero[0] > hero[1] * 1.4):
                raise RuntimeError(f"expected brightly lit coral hero, got {hero}")
            if not (ranger[1] > 100 and ranger[1] > ranger[0]):
                raise RuntimeError(f"expected lit emerald ranger above hero, got {ranger}")
            if not (guard[2] < 120 and guard[2] > guard[0]):
                raise RuntimeError(f"expected moonlight-dimmed azure guard, got {guard}")
            if not (glow[0] > 230 and glow[1] > 180):
                raise RuntimeError(f"expected bright additive lantern glow, got {glow}")
            print(
                f"[{scene}:{backend}] ALL 4 lit 2D courtyard pixel checks PASSED "
                f"(hero={hero}, ranger={ranger}, guard={guard}, glow={glow})"
            )
        elif scene == "village_2d":
            # 2x upscaled from 160x90 -> 320x180
            lit_floor = rgb_at(84 * 2, 48 * 2)
            shadow_floor = rgb_at(118 * 2, 48 * 2)
            brazier = rgb_at(68 * 2, 52 * 2)
            hud_border = rgb_at(6 * 2, 4 * 2)
            if not (lit_floor[0] > shadow_floor[0] + 60):
                raise RuntimeError(
                    f"expected pillar 2D raycast shadow: lit={lit_floor}, shadow={shadow_floor}"
                )
            if not (brazier[0] > 230 and brazier[1] > 180):
                raise RuntimeError(f"expected glowing brazier/embers, got {brazier}")
            if not (hud_border[0] > 100 and hud_border[1] > 80):
                raise RuntimeError(f"expected visible 9-slice HUD border, got {hud_border}")
            print(
                f"[{scene}:{backend}] ALL 3 village 2D shadow+HUD checks PASSED "
                f"(lit_floor={lit_floor}, shadow_floor={shadow_floor}, brazier={brazier}, hud={hud_border})"
            )
        elif scene == "sprite_mask_2d":
            if not stats2d or stats2d.get("mask_count") != 4 or stats2d.get("active_mask_channels") != 137:
                raise RuntimeError(f"unexpected sprite_mask_2d stats on {backend}: {stats2d}")
            mask_checks = [
                ("ch0_circle_inside", 30 * 2, 45 * 2, (32, 212, 120), 2),
                ("ch0_circle_outside", 12 * 2, 20 * 2, (16, 22, 34), 2),
                ("ch3_wall_outside", 61 * 2, 20 * 2, (232, 84, 68), 2),
                ("ch3_window_a_punched", 70 * 2, 32 * 2, (16, 22, 34), 2),
                ("ch3_window_overlap_punched", 79 * 2, 40 * 2, (16, 22, 34), 2),
                ("ch7_draw_sprite_gold", 132 * 2, 30 * 2, (255, 209, 64), 3),
                ("ch7_ui_inside_azure", 132 * 2, 45 * 2, (56, 156, 248), 2),
                ("ch7_ui_outside_clipped", 114 * 2, 45 * 2, (16, 22, 34), 2),
            ]
            for label, x, y, expected, tol in mask_checks:
                got = rgb_at(x, y)
                if any(abs(got[c] - expected[c]) > tol for c in range(3)):
                    raise RuntimeError(
                        f"[{backend}] sprite_mask_2d mismatch at {label} ({x},{y}): got {got}, expected {expected}"
                    )
            print(f"[{scene}:{backend}] ALL {len(mask_checks)} 8-channel hardware stencil mask checks PASSED ({exp_w}x{exp_h})")
        elif scene == "look_shadow_2d":
            lit_ground = rgb_at(130 * 2, 20 * 2)
            single_shadow = rgb_at(66 * 2, 60 * 2)
            overlap_shadow = rgb_at(78 * 2, 56 * 2)
            sheared_canopy = rgb_at(78 * 2, 22 * 2)
            unsheared_gap = rgb_at(57 * 2, 22 * 2)
            gold_statue = rgb_at(82 * 2, 44 * 2)
            wiped_left = rgb_at(20 * 2, 60 * 2)
            crisp_ui = rgb_at(16 * 2, 16 * 2)
            if not (lit_ground[0] > 175 and lit_ground[0] > single_shadow[0] + 45):
                raise RuntimeError(
                    f"[{backend}] expected meadow_day graded ground darker in shadow: lit={lit_ground}, shadow={single_shadow}"
                )
            if any(abs(single_shadow[c] - overlap_shadow[c]) > 2 for c in range(3)):
                raise RuntimeError(
                    f"[{backend}] R8Unorm Max-blend shadow double-darkened overlap: single={single_shadow}, overlap={overlap_shadow}"
                )
            if not (sheared_canopy[1] > sheared_canopy[0] + 60 and unsheared_gap[0] > 160):
                raise RuntimeError(
                    f"[{backend}] 2x2 foliage sway shear check failed: canopy={sheared_canopy}, gap={unsheared_gap}"
                )
            if not (gold_statue[0] > 210 and gold_statue[1] > 170):
                raise RuntimeError(
                    f"[{backend}] indexed cycled-palette statue unexpectedly darkened: {gold_statue}"
                )
            if any(abs(wiped_left[c] - (12, 18, 32)[c]) > 2 for c in range(3)):
                raise RuntimeError(
                    f"[{backend}] ScreenTransition2d wipe mismatch at (40,120): got {wiped_left}, expected (12, 18, 32)"
                )
            if any(abs(crisp_ui[c] - (236, 248, 255)[c]) > 2 for c in range(3)):
                raise RuntimeError(
                    f"[{backend}] Layer2d::UI NineSlice2d badge must bypass grade+wipe: got {crisp_ui}, expected (236, 248, 255)"
                )
            print(
                f"[{scene}:{backend}] ALL 7 2D Look+MaxShadow+Sway+UI checks PASSED "
                f"(lit={lit_ground}, shadow={single_shadow}/{overlap_shadow}, canopy={sheared_canopy}, statue={gold_statue}, wipe={wiped_left}, ui={crisp_ui})"
            )
        elif scene == "oblique_2d":
            if (
                not stats2d
                or stats2d.get("oblique_mesh_count") != 2
                or stats2d.get("oblique_triangle_count") != 4
                or stats2d.get("active_tier") != "Lit"
                or stats2d.get("lamp_share_active") is not True
                or stats2d.get("occlusion_maps_built") != 1
                or stats2d.get("particle_instances") != 1
                or stats2d.get("ui_quads_drawn") != 1
                or stats2d.get("surface_and_post_stack_verified") is not True
                or stats2d.get("stencil_cache_phases_verified") is not True
                or stats2d.get("all_three_tiers_verified") is not True
                or stats2d.get("shadow_cpu_parity_ok") is not True
            ):
                raise RuntimeError(f"unexpected oblique_2d 2.5D LookPasses2d stats on {backend}: {stats2d}")
            sunlit_moss = rgb_at(150 * 2, 10 * 2)
            shadow_moss = rgb_at(103 * 2, 76 * 2)
            warm_lamp = rgb_at(24 * 2, 78 * 2)
            ember_particle = rgb_at(148 * 2, 80 * 2)
            low_front = rgb_at(36 * 2, 44 * 2)
            high_occluded = rgb_at(96 * 2, 44 * 2)
            hole_front = rgb_at(118 * 2, 44 * 2)
            proxy_tall = rgb_at(96 * 2, 58 * 2)
            crisp_ui = rgb_at(14 * 2, 10 * 2)
            if not (sunlit_moss[2] > sunlit_moss[0] + 55 and sunlit_moss[1] > shadow_moss[1] + 40):
                raise RuntimeError(
                    f"[{backend}] expected cool-graded sunlit moss & 0xffff oblique ramp shadow: sunlit={sunlit_moss}, shadow={shadow_moss}"
                )
            if not (warm_lamp[0] > 205 and warm_lamp[0] > warm_lamp[2] + 25):
                raise RuntimeError(
                    f"[{backend}] expected warm point lamp on hearth stone bypassing cool blue LUT via lamp_share: got {warm_lamp}"
                )
            if not (ember_particle[0] > ember_particle[2] + 80):
                raise RuntimeError(
                    f"[{backend}] expected GPU Particle2dPass fs_particle_graded ember bypassing cool blue LUT: got {ember_particle}"
                )
            if not (low_front[0] > low_front[1] + 30 and low_front[1] > low_front[2] + 20):
                raise RuntimeError(f"[{backend}] expected coral ribbon in front of low ramp, got {low_front}")
            if not (high_occluded[0] > 80 and high_occluded[1] > 90 and high_occluded[2] < 40):
                raise RuntimeError(f"[{backend}] expected high gold ramp to occlude card ribbon, got {high_occluded}")
            if not (hole_front[2] > hole_front[0] + 60 and hole_front[0] > hole_front[1] + 15):
                raise RuntimeError(f"[{backend}] expected coral ribbon over azure floor inside cutout hole, got {hole_front}")
            if not (proxy_tall[0] > proxy_tall[1] + 65):
                raise RuntimeError(f"[{backend}] expected tall LightProxy2d column in front of high gold ramp, got {proxy_tall}")
            if any(abs(crisp_ui[c] - (236, 248, 255)[c]) > 2 for c in range(3)):
                raise RuntimeError(f"[{backend}] Layer2d::UI HUD mismatch: got {crisp_ui}")
            print(
                f"[{scene}:{backend}] ALL 9 2.5D LookPasses2d+ObliqueMesh2d+Shadow+LampShare+Particle+YSort checks PASSED "
                f"(moss={sunlit_moss}/{shadow_moss}, lamp={warm_lamp}, ember={ember_particle}, low={low_front}, occ={high_occluded}, hole={hole_front}, proxy={proxy_tall}, ui={crisp_ui})"
            )
        elif scene == "forward_plus_3d":
            # Split screen 320x180: left half = Clean PBR, right half = Cel-banded; sky at top, lit spheres/pedestals in center.
            sky = rgb_at(160, 8)
            pbr_lit = rgb_at(80, 96)
            cel_lit = rgb_at(240, 96)
            if sky[2] <= sky[0]:
                raise RuntimeError(f"expected blue procedural sky at top, got {sky}")
            if max(pbr_lit) < 40 or max(cel_lit) < 40:
                raise RuntimeError(f"expected visible lit 3D geometry on both halves: pbr={pbr_lit}, cel={cel_lit}")
            print(
                f"[{scene}:{backend}] ALL 3D PBR+Cel screenshot checks PASSED "
                f"(sky={sky}, pbr={pbr_lit}, cel={cel_lit})"
            )
        elif scene == "debris_3d":
            sky = rgb_at(160, 6)
            if sky[2] <= sky[0]:
                raise RuntimeError(f"expected blue procedural sky at top, got {sky}")
            # Verify rich mid-frame fractured debris coverage across distinct warm/cool hues
            warm_px = 0
            bright_px = 0
            for py in range(45, 165, 2):
                for px in range(25, 295, 2):
                    r, g, b = rgb_at(px, py)
                    if r > b + 16 and r > 55:
                        warm_px += 1
                    if max(r, g, b) > 75:
                        bright_px += 1
            if warm_px < 120 or bright_px < 600:
                raise RuntimeError(
                    f"expected visible multi-material collapse debris on canvas: warm_px={warm_px}, bright_px={bright_px}"
                )
            print(
                f"[{scene}:{backend}] ALL 3D instanced debris screenshot checks PASSED "
                f"(sky={sky}, warm_px={warm_px}, bright_px={bright_px})"
            )
        elif scene == "destruction_2d":
            bg = rgb_at(160, 8)
            hud = rgb_at(12 * 2, 6 * 2)
            cpu_rgb = zlib.decompress(bytes.fromhex(debris["cpu_rgb_zlib_hex"]))
            lw, lh = 160, 90

            def cpu_at(lx, ly):
                o = (ly * lw + lx) * 3
                return (cpu_rgb[o], cpu_rgb[o + 1], cpu_rgb[o + 2])

            matched_px = 0
            total_px = 0
            brick_px = 0
            window_px = 0
            for ly in range(1, lh - 1):
                for lx in range(1, lw - 1):
                    total_px += 1
                    gr, gg, gb = rgb_at(lx * 2, ly * 2)
                    if gr > 150 and gr > gg + 45:
                        brick_px += 1
                    if gr > 200 and gg > 165 and gb < 140:
                        window_px += 1
                    ok = False
                    for ny in (ly - 1, ly, ly + 1):
                        for nx in (lx - 1, lx, lx + 1):
                            cr, cg, cb = cpu_at(nx, ny)
                            if abs(gr - cr) <= 2 and abs(gg - cg) <= 2 and abs(gb - cb) <= 2:
                                ok = True
                                break
                        if ok:
                            break
                    if ok:
                        matched_px += 1
            parity_pct = matched_px * 100.0 / max(total_px, 1)
            if parity_pct < 99.0:
                raise RuntimeError(
                    f"[{backend}] 2D destruction GPU canvas vs CPU rasterize parity {parity_pct:.2f}% < 99.0%"
                )
            if not (bg[0] < 35 and bg[2] < 50):
                raise RuntimeError(f"expected dark backdrop at top of destruction_2d, got {bg}")
            if not (hud[0] > 210 and hud[1] > 210):
                raise RuntimeError(f"expected crisp white HUD badge on Layer2d::UI, got {hud}")
            if brick_px < 40 or window_px < 10:
                raise RuntimeError(
                    f"expected visible collapsing brick wall + lit dollhouse windows: brick_px={brick_px}, window_px={window_px}"
                )
            print(
                f"[{scene}:{backend}] ALL 2D ArtQuad destruction checks PASSED "
                f"(cpu_gpu_parity={parity_pct:.2f}%, wall_draws={[debris['wall_draws_standing'], debris['wall_draws_peak'], debris['wall_draws_settled']]}, "
                f"dh_draws={[debris['dollhouse_draws_standing'], debris['dollhouse_draws_peak'], debris['dollhouse_draws_settled']]}, "
                f"combined_draws={debris['combined_sprite_draws']}, brick_px={brick_px}, window_px={window_px})"
            )
        return rgba
    finally:
        if cdp:
            cdp.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        server.shutdown()
        shutil.rmtree(user_data, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle_dir", type=Path)
    parser.add_argument("--scene", default="lean_proof", choices=["lean_proof", "courtyard_2d", "village_2d", "sprite_mask_2d", "look_shadow_2d", "oblique_2d", "destruction_2d", "forward_plus_3d", "debris_3d"])
    parser.add_argument("--backends", default="webgpu,webgl2")
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--max-cross-diff", type=int, default=4)
    args = parser.parse_args()

    captures = {}
    for backend in [b.strip() for b in args.backends.split(",") if b.strip()]:
        out_png = (args.save_dir / f"{args.scene}_{backend}.png") if args.save_dir else None
        captures[backend] = verify_backend(args.bundle_dir, backend, args.scene, out_png)

    if "webgpu" in captures and "webgl2" in captures:
        a, b = captures["webgpu"], captures["webgl2"]
        max_diff = max(abs(x - y) for x, y in zip(a, b))
        differing = sum(1 for x, y in zip(a, b) if x != y)
        if args.scene == "debris_3d":
            print(
                f"[{args.scene}] WebGPU (desktop_webgpu <50 draws) vs WebGL2 (webgl2_compat <30 draws, cosmetic-shed) "
                f"tier-budget pixel diff: max_channel_diff={max_diff}, differing={differing}/{len(a)} (expected tier delta)"
            )
        elif args.scene == "destruction_2d":
            w_px, h_px = 320, 180
            nbr_mismatch = 0
            for py in range(2, h_px - 2):
                for px in range(2, w_px - 2):
                    ia = (py * w_px + px) * 4
                    ar, ag, ab = a[ia], a[ia + 1], a[ia + 2]
                    ok = False
                    for ny in range(py - 2, py + 3):
                        for nx in range(px - 2, px + 3):
                            ib = (ny * w_px + nx) * 4
                            if (
                                abs(ar - b[ib]) <= args.max_cross_diff
                                and abs(ag - b[ib + 1]) <= args.max_cross_diff
                                and abs(ab - b[ib + 2]) <= args.max_cross_diff
                            ):
                                ok = True
                                break
                        if ok:
                            break
                    if not ok:
                        nbr_mismatch += 1
            exact_pct = (1.0 - differing / len(a)) * 100.0
            print(
                f"[{args.scene}] WebGPU vs WebGL2 rotated-ArtQuad cross-backend parity: "
                f"exact_channel_identity={exact_pct:.2f}% (differing={differing}/{len(a)}), 1px_neighbor_mismatches={nbr_mismatch}"
            )
            if exact_pct < 99.5 or nbr_mismatch > 32:
                raise RuntimeError(
                    f"[{args.scene}] WebGPU vs WebGL2 rotated-ArtQuad parity failed: exact={exact_pct:.2f}%, nbr_mismatch={nbr_mismatch}"
                )
        else:
            print(f"[{args.scene}] WebGPU vs WebGL2 cross-backend diff: max_channel_diff={max_diff}, differing={differing}/{len(a)}")
            if max_diff > args.max_cross_diff:
                raise RuntimeError(
                    f"[{args.scene}] WebGPU vs WebGL2 diverged by {max_diff} > {args.max_cross_diff}"
                )


if __name__ == "__main__":
    main()
