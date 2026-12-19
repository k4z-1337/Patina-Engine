"""Run a pinned local 3D bundle sequentially. No network service or uploaded results."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

if __package__:
    from .compare import ANCHORS, DEVICES, DIAGNOSTICS, PLAN, TIMING, read_run
    from .pixels import inspect as inspect_pixels
else:
    from compare import ANCHORS, DEVICES, DIAGNOSTICS, PLAN, TIMING, read_run
    from pixels import inspect as inspect_pixels

HERE = Path(__file__).resolve().parent
BROWSER = ("webgpu", "webgl2")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def requests(device, apis, sides, smoke):
    def series(mode, scenes, rounds):
        for repeat in range(1, rounds + 1):
            for scene in scenes:
                for tick in ANCHORS if scene == "motion" else (0,):
                    for api in apis:
                        for side in sides if repeat % 2 else sides[::-1]:
                            yield side, dict(device_class=device, backend=api, scene=scene,
                                             tick=tick, mode=mode, run=repeat)
    if smoke:
        yield from series("smoke", TIMING, 1)
        return
    # Independent untimed captures. Extra flat/lit/grid diagnostic records
    # are single pass-query probes on software only, never additional series.
    diagnostic = TIMING + DIAGNOSTICS if device == "software" else DIAGNOSTICS
    yield from series("diagnostic", diagnostic, 1)
    for mode in (("control",) if device == "software" else ("ordinary", "timed")):
        yield from series(mode, TIMING, PLAN[mode][0])


def stamp(side, request):
    return "-".join([side, *(str(request[k]) for k in ("device_class", "backend", "scene", "tick", "mode", "run"))])


def verify_bundle(root, device, apis):
    manifest = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
    sides = manifest["sides"]
    if sides not in ("B", "AB") or device not in manifest["devices"]:
        raise ValueError("client or device missing from bundle")
    if not re.fullmatch("[a-f0-9]{40}", manifest["revision"]) or not re.fullmatch("[a-f0-9]{40}", manifest["tree"]):
        raise ValueError("a pinned commit and tree are required")
    required = set()
    if any(api in BROWSER for api in apis):
        required.add("browser.mjs")
        for side in sides.lower():
            required.update([f"site/bench_{side}.js", f"site/bench_{side}_bg.wasm"])
        if not shutil.which("node"):
            raise ValueError("browser checks need Node and Playwright")
    if any(api not in BROWSER for api in apis):
        required.update(native_name(side) for side in sides)
    if required - manifest["files"].keys():
        raise ValueError("selected clients missing from bundle")
    for name, expected in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or digest(path) != expected:
            raise ValueError(f"missing or changed bundle file {name}")
    return manifest


def native_name(side):
    return f"render-bench-3d-{side.lower()}" + (".exe" if os.name == "nt" else "")


def pressure():
    snapshot = {"utc_ns": time.time_ns()}
    if hasattr(os, "getloadavg"):
        snapshot["loadavg"] = os.getloadavg()
    for key in ("cpu", "memory", "io"):
        source = Path("/proc/pressure") / key
        if source.is_file():
            snapshot[key] = source.read_text().strip()
    return snapshot


def validate(path, side, request, manifest):
    _, run = read_run(path)
    if any(run[k] != v for k, v in request.items()) or run["side"] != side:
        raise ValueError("record does not match requested run")
    if run["revision"] != manifest["revision"] or run["profile"] != "release":
        raise ValueError("wrong client revision or profile")
    if run.get("stats_changed_frames"):
        raise ValueError("frame counters changed during the fixed workload")
    checked = {k: run[k] for k in ("input_sha256", "rgba_sha256", "adapter", "driver", "issues")}
    if request["backend"] in BROWSER:
        check = inspect_pixels(path, run)
        if check["canvas_rgb"] is None:
            raise ValueError("presented canvas missing")
        checked["canvas_rgb"] = check["canvas_rgb"]
        if check["canvas_nonopaque_pixels"]:
            checked.update(status="presentation_failed",
                           nonopaque_pixels=check["canvas_nonopaque_pixels"])
    return checked


def execute(root, out, side, request, manifest):
    name = stamp(side, request)
    stem = out / "data" / name
    log = out / "logs" / (name + ".log")
    api = request["backend"]
    text = json.dumps(request, separators=(",", ":"))
    env = os.environ.copy()
    if api in BROWSER:
        cmd = ["node", str(root / "browser.mjs"), side, text, str(root / "site"), str(stem)]
    else:
        cmd = [str(root / native_name(side)), text, str(stem)]
        env.update(WGPU_BACKEND=api, PATINA_EXPECT_GPU_BACKEND=api)
    attempt = dict(name=name, side=side, request=request, log=log.name, command=cmd,
                   before=pressure(), status="pending")
    with log.open("xb") as stream:
        try:
            proc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env,
                                  stdin=subprocess.DEVNULL, timeout=240, check=False)
            attempt["exit"] = proc.returncode
            attempt["status"] = "captured" if proc.returncode == 0 else "unavailable"
        except subprocess.TimeoutExpired:
            attempt["status"] = "timeout"
    attempt["after"] = pressure()
    attempt["log_sha256"] = digest(log)
    if attempt["status"] == "captured":
        try:
            attempt.update(validate(stem.with_suffix(".json"), side, request, manifest))
        except (KeyError, ValueError, OSError, TypeError) as err:
            attempt.update(status="invalid", detail=str(err))
    return attempt


def collect(args):
    root, out = args.bundle.resolve(), args.output.resolve()
    apis = tuple(args.backend or DEVICES[args.device])
    if len(set(apis)) != len(apis) or set(apis) - set(DEVICES[args.device]):
        raise ValueError("choose unique backends for this device")
    manifest = verify_bundle(root, args.device, apis)
    out.mkdir(parents=True, exist_ok=False)
    for child in ("data", "logs"):
        (out / child).mkdir()
    host = dict(bundle=manifest, device=args.device, apis=apis, smoke=args.smoke,
                os=platform.platform(), machine=platform.machine(), processor=platform.processor(),
                logical_cpus=os.cpu_count(), notes=args.notes, python=sys.version,
                timer_resolution_ns=round(time.get_clock_info("perf_counter").resolution * 1e9),
                initial=pressure(), script_sha256=digest(Path(__file__)))
    if args.device == "software":
        host["software_environment"] = {k: os.getenv(k) for k in (
            "LIBGL_ALWAYS_SOFTWARE", "MESA_LOADER_DRIVER_OVERRIDE", "VK_ICD_FILENAMES", "EGL_PLATFORM")}
    (out / "host.json").write_text(json.dumps(host, indent=2), encoding="utf-8")
    captures = 0
    schedule = list(requests(args.device, apis, manifest["sides"], args.smoke))
    with (out / "attempts.jsonl").open("x", encoding="utf-8") as receipt:
        for index, (side, request) in enumerate(schedule, 1):
            print(f"[{index}/{len(schedule)}] {stamp(side, request)}", flush=True)
            item = execute(root, out, side, request, manifest)
            print(json.dumps(item, separators=(",", ":")), file=receipt, flush=True)
            if item["status"] == "captured":
                captures += 1
            else:
                print(f"{item['status']} — see logs/{item['log']}", flush=True)
                if item["status"] in ("invalid", "timeout"):
                    raise ValueError(f"collection stopped at {item['name']}: {item.get('detail', item['status'])}")
    print(f"Collected {captures}/{len(schedule)}. See attempts.jsonl for every result.")
    return 0 if captures == len(schedule) else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=list(DEVICES))
    p.add_argument("output", type=Path, help="new directory for this session")
    p.add_argument("--bundle", type=Path, default=HERE)
    p.add_argument("--backend", action="append", help="repeat for selected APIs, defaults to this device's full list")
    p.add_argument("--smoke", action="store_true", help="three short preflight cases only")
    p.add_argument("--notes", default="unrecorded", help="machine, power, thermal state and other load")
    args = p.parse_args()
    try:
        return collect(args)
    except (ValueError, OSError, KeyError) as err:
        p.exit(2, f"3D collection stopped: {err}\n")


if __name__ == "__main__":
    sys.exit(main())
