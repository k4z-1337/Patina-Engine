#!/usr/bin/env python3
"""Runs the head-to-head benchmark: every scene, renderer variant and backend, several
interleaved processes each, and keeps every raw report.

    python3 tools/render_bench/run.py --out DIR [--runs 5] [--frames 300] [--warmup 60]
        [--backends vulkan,gl] [--scenes a,b] [--bin-dir target/release]

Writes DIR/raw.json (every report, with its load average and exit status), DIR/summary.json
(medians across runs) and DIR/summary.md, and the last frame of each first run as a PNG with a
diff of each lean capture against the current one. Build first:

    cargo build --release -p render_bench --features current --bin render-bench-current
    cargo build --release -p render_bench --features lean --bin render-bench-lean
    cargo build --release -p render_bench --bin render-bench-compare
    cargo build --release -p render_bench --features meadowbrook --bin render-bench-extract-meadowbrook

The meadowbrook scene is the real template's first frame, extracted by the engine into
DIR/meadowbrook-scene before any run; every other scene is generated inside each process.

On Mesa lavapipe (vulkan) and llvmpipe (gl) every time is a CPU time of a software rasterizer:
it says nothing about real-GPU frame times.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys

SCENES = ["meadowbrook", "sprites-10k", "sprites-100k", "textures-31", "textures-256", "tilemap", "text-glyphs", "lights-64", "lights-300", "ui-hud"]
VARIANTS = [
    ("current", "render-bench-current", []),
    ("lean-native", "render-bench-lean", ["--table-mode", "native"]),
    ("lean-bounded", "render-bench-lean", ["--table-mode", "bounded"]),
]
BACKEND_ENV = {
    "vulkan": {
        "WGPU_BACKEND": "vulkan",
        "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/lvp_icd.json",
    },
    "gl": {
        "WGPU_BACKEND": "gl",
        "EGL_PLATFORM": "surfaceless",
        "LIBGL_ALWAYS_SOFTWARE": "1",
    },
}
FIELDS = [
    ("frames", "cpu_submit_ns", "p50"),
    ("frames", "cpu_submit_ns", "p95"),
    ("frames", "wall_to_idle_ns", "p50"),
    ("frames", "wall_to_idle_ns", "p95"),
    ("frames", "heap_allocations", "p50"),
    ("frames", "heap_bytes", "p50"),
    ("frames", "draw_calls", None),
    ("startup", "main_to_first_frame_ns", None),
    ("startup", "device_ns", None),
    ("memory", "rss_bytes", None),
    ("memory", "peak_rss_bytes", None),
    ("memory", "gpu_allocated_bytes", None),
    ("memory", "renderer_estimate_bytes", None),
]


def field(report, path):
    section, name, stat = path
    value = report[section][name]
    if stat is not None and value is not None:
        value = value[stat]
    return value


def run_one(bin_dir, binary, extra, scene, backend, args, capture):
    env = dict(os.environ)
    env.update(BACKEND_ENV[backend])
    source = ["--scene-file", args.meadowbrook_dir] if scene == "meadowbrook" else ["--scene", scene]
    cmd = [
        os.path.join(bin_dir, binary),
        *source,
        "--warmup", str(args.warmup),
        "--frames", str(args.frames if scene != "sprites-100k" else args.frames_100k),
    ] + extra
    if args.presorted:
        cmd.append("--presorted")
    if capture:
        cmd += ["--capture", capture]
    load = os.getloadavg()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
    entry = {
        "command": cmd,
        "backend_env": BACKEND_ENV[backend],
        "loadavg_before": list(load),
        "exit": proc.returncode,
        "stderr": proc.stderr[-4000:],
    }
    if proc.returncode == 0:
        entry["report"] = json.loads(proc.stdout)
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--frames-100k", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--backends", default="vulkan,gl")
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument("--bin-dir", default="target/release")
    parser.add_argument("--presorted", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    args.meadowbrook_dir = os.path.join(args.out, "meadowbrook-scene")
    if "meadowbrook" in args.scenes.split(","):
        subprocess.run(
            [os.path.join(args.bin_dir, "render-bench-extract-meadowbrook"), args.meadowbrook_dir],
            check=True,
        )

    raw = []
    for backend in args.backends.split(","):
        for scene in args.scenes.split(","):
            for run in range(args.runs):
                # Interleaved: each run goes through every variant before the next run.
                for name, binary, extra in VARIANTS:
                    capture = None
                    if run == 0:
                        capture = os.path.join(args.out, f"{backend}-{scene}-{name}.png")
                        # A capture left by an earlier invocation must never be diffed as this one's.
                        if os.path.exists(capture):
                            os.remove(capture)
                    entry = run_one(args.bin_dir, binary, extra, scene, backend, args, capture)
                    entry.update({"backend": backend, "scene": scene, "variant": name, "run": run})
                    raw.append(entry)
                    status = "ok" if entry["exit"] == 0 else f"exit {entry['exit']}"
                    print(f"{backend} {scene} {name} run {run}: {status}", file=sys.stderr)
                    # Kept after every run, so an interrupted benchmark loses nothing measured.
                    with open(os.path.join(args.out, "raw.json"), "w") as f:
                        json.dump(raw, f, indent=1)

    summary = []
    for backend in args.backends.split(","):
        for scene in args.scenes.split(","):
            current_png = os.path.join(args.out, f"{backend}-{scene}-current.png")
            first_ok = {
                e["variant"] for e in raw
                if (e["backend"], e["scene"], e["run"]) == (backend, scene, 0) and e["exit"] == 0
            }
            for name, _, _ in VARIANTS:
                runs = [e for e in raw if (e["backend"], e["scene"], e["variant"]) == (backend, scene, name)]
                ok = [e["report"] for e in runs if e["exit"] == 0]
                row = {"backend": backend, "scene": scene, "variant": name, "runs": len(runs), "ok": len(ok)}
                if not ok:
                    row["refused"] = runs[0]["stderr"].strip().splitlines()[-1] if runs and runs[0]["stderr"].strip() else "failed"
                else:
                    env = ok[0]["environment"]
                    row["environment"] = env
                    row["hashes"] = sorted({r["capture_fnv1a64"] for r in ok})
                    for path in FIELDS:
                        values = [field(r, path) for r in ok]
                        key = ".".join(p for p in path if p)
                        if any(v is None for v in values):
                            row[key] = None
                        else:
                            row[key] = statistics.median(values)
                            row[key + ".spread"] = [min(values), max(values)]
                    png = os.path.join(args.out, f"{backend}-{scene}-{name}.png")
                    if name != "current" and {name, "current"} <= first_ok and os.path.exists(png) and os.path.exists(current_png):
                        diff_png = os.path.join(args.out, f"{backend}-{scene}-{name}-diff.png")
                        proc = subprocess.run(
                            [os.path.join(args.bin_dir, "render-bench-compare"), current_png, png, diff_png],
                            capture_output=True, text=True,
                        )
                        row["diff_vs_current"] = json.loads(proc.stdout) if proc.returncode == 0 else proc.stderr.strip()
                summary.append(row)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    ms = lambda ns: "-" if ns is None else f"{ns / 1e6:.3f}"
    mib = lambda b: "-" if b is None else f"{b / 1048576:.1f}"
    lines = [
        "| backend | scene | variant | CPU submit p50/p95 ms | wall-to-idle p50/p95 ms | draws | allocs/frame | main to first frame ms | RSS / peak MiB | GPU alloc MiB | diff vs current |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in summary:
        if "refused" in row:
            lines.append(f"| {row['backend']} | {row['scene']} | {row['variant']} | refused: {row['refused']} |||||||||")
            continue
        d = row.get("diff_vs_current")
        diff = "-" if d is None else (d if isinstance(d, str) else f"{d['differing_pixels']} px, max {d['max_channel_diff']}")
        lines.append(
            f"| {row['backend']} | {row['scene']} | {row['variant']} | "
            f"{ms(row['frames.cpu_submit_ns.p50'])} / {ms(row['frames.cpu_submit_ns.p95'])} | "
            f"{ms(row['frames.wall_to_idle_ns.p50'])} / {ms(row['frames.wall_to_idle_ns.p95'])} | "
            f"{row['frames.draw_calls']:.0f} | {row['frames.heap_allocations.p50']:.0f} | "
            f"{ms(row['startup.main_to_first_frame_ns'])} | "
            f"{mib(row['memory.rss_bytes'])} / {mib(row['memory.peak_rss_bytes'])} | "
            f"{mib(row['memory.gpu_allocated_bytes'])} | {diff} |"
        )
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
