#!/usr/bin/env python3
"""Compare saved renderer evidence offline. Usage: compare.py DATA_DIRECTORY OUTPUT_DIRECTORY."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from urllib.parse import quote
import zlib

DEVICES = {
    "software": ("vulkan", "gl", "webgpu", "webgl2"),
    "integrated": ("vulkan", "webgpu", "webgl2"),
    "5080": ("dx12", "vulkan", "webgpu", "webgl2"),
}
TIMING = ("flat", "lit", "grid")
DIAGNOSTICS = ("objects64", "objects65", "lights48", "fog", "clear", "motion", "resize", "recovery")
ANCHORS = (0, 75, 150, 225, 300)
# Repetitions, warmup frames, measured CPU frames. GPU timestamp runs
# use a distinct continuous loop. Their CPU data never enters ordinary runs.
PLAN = {"control": (3, 30, 120), "ordinary": (5, 60, 300), "timed": (3, 60, None)}
SAMPLES = ("cpu_ns", "prep_ns", "encode_ns", "submit_ns", "idle_ns", "allocs", "alloc_bytes")
NS_PER_60HZ = 1_000_000_000 // 60
PNG = b"\x89PNG\r\n\x1a\n"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def uint(value, field, bits=64):
    require(type(value) is int and 0 <= value < 1 << bits, f"{field} must be a u{bits}")
    return value


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def dimensions(scene):
    if scene in ("grid", "objects64", "objects65"):
        return 1280, 720
    if scene == "lights48":
        return 240, 160
    return 320, 180


def planned_rows():
    for device, apis in DEVICES.items():
        for backend in apis:
            for scene in TIMING:
                for mode in (("control",) if device == "software" else ("ordinary", "timed")):
                    yield device, backend, scene, mode, 0
            for scene in DIAGNOSTICS:
                for tick in (ANCHORS if scene == "motion" else (0,)):
                    yield device, backend, scene, "diagnostic", tick


def distribution(pairs):
    """Nearest ranks within a run. Retain the original ID of the first maximum."""
    if not pairs:
        return None
    ordered = sorted(value for _, value in pairs)
    size = len(ordered)
    return {
        "n": size, "zero": ordered.count(0), "min": ordered[0], "max": ordered[-1],
        "worst_frame": max(pairs, key=lambda pair: pair[1])[0],
        **{f"p{p}": ordered[(size * p - 1) // 100] for p in (50, 95, 99)},
    }


def spread(values):
    if not values:
        return None
    values = sorted(values)
    n = len(values)
    low, high = values[(n - 1) // 2], values[n // 2]
    return {"runs": n, "min": values[0], "median": low + (high - low) // 2, "max": values[-1]}


def metrics(report, issues):
    samples = report["samples"]
    intervals = report["intervals_ns"]
    require(isinstance(samples, list) and isinstance(intervals, list), "expected sample arrays")
    frames = [uint(s["frame"], "frame") for s in samples]
    require(frames == sorted(set(frames)), "duplicate or unordered frame ID")
    if any(i != frame for i, frame in enumerate(frames)):
        issues.append("CPU frame IDs are incomplete")
    mode = report["mode"]
    if mode in PLAN:
        _, warmup, measured = PLAN[mode]
        if warmup != report["warmup"] or (measured is not None and measured != len(samples)):
            issues.append(f"unexpected {report['warmup']} warmup and {len(samples)} CPU frames")
        if mode != "control" and len(intervals) != 300:
            issues.append(f"{len(intervals)}/300 continuous intervals")
    data = {}
    for field in SAMPLES:
        pairs = [(s["frame"], uint(s[field], field)) for s in samples if s.get(field) is not None]
        data[field] = distribution(pairs)
        if (pairs or field == "cpu_ns") and len(pairs) != len(samples):
            issues.append(f"{len(pairs)}/{len(samples)} {field} samples")
        if field.endswith("_ns") and data[field] and data[field]["zero"]:
            issues.append(f"{data[field]['zero']} zero {field} samples")
    data["interval_ns"] = distribution([(i, uint(v, "interval_ns")) for i, v in enumerate(intervals)])
    if intervals:
        data["interval_ns"]["over_60hz"] = sum(v > NS_PER_60HZ for v in intervals)
        if data["interval_ns"]["zero"]:
            issues.append("zero continuous intervals recorded")
    return data


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON key")
    return obj


def finite(value):
    number = float(value)
    require(math.isfinite(number), "non-finite JSON number")
    return number


def pixels(path, report):
    raw = path.with_suffix(".rgba")
    require(raw.stat().st_size == report["width"] * report["height"] * 4, "wrong RGBA length")
    data = raw.read_bytes()
    require(sha256(data) == report["rgba_sha256"], "RGBA digest mismatch")
    return data


def read_run(path):
    payload = path.read_bytes()
    report = json.loads(payload, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)
    require(isinstance(report, dict) and uint(report["schema"], "schema") == 1, "expected schema 1")
    device, api, scene, mode, tick = (report[k] for k in ("device_class", "backend", "scene", "mode", "tick"))
    require(report["side"] in ("A", "B"), "invalid side")
    require(device in DEVICES and api in DEVICES[device], "wrong device class or backend")
    require(report["software"] is (device == "software"), "software flag differs from device class")
    require(scene in TIMING + DIAGNOSTICS, "unknown fixture")
    allowed = ("control",) if device == "software" else ("ordinary", "timed")
    require(mode in ("smoke", "diagnostic") or (scene in TIMING and mode in allowed),
            f"invalid mode {mode!r} for {device} {scene}")
    require(uint(tick, "tick") <= (300 if scene == "motion" else 0), "unexpected tick")
    require(uint(report["run"], "run", 32) >= 1, "run IDs begin at 1")
    uint(report["warmup"], "warmup", 32)
    uint(report["startup_ns"], "startup_ns")
    for key in ("adapter", "driver", "revision"):
        require(isinstance(report[key], str) and report[key].strip(), f"missing {key}")
    for key in ("input_sha256", "rgba_sha256"):
        require(isinstance(report[key], str) and re.fullmatch(r"[0-9a-f]{64}", report[key]), f"invalid {key}")
    for key in ("stats", "memory", "settings", "gpu"):
        require(isinstance(report[key], dict), f"missing {key} object")
    width, height = dimensions(scene)
    actual = uint(report["width"], "width", 32), uint(report["height"], "height", 32)
    require(actual == (width, height), f"expected {scene} {width}×{height}, got {actual}")
    raw = pixels(path, report)
    with path.with_suffix(".png").open("rb") as file:
        require(file.read(26) == PNG + struct.pack(">I4sIIBB", 13, b"IHDR", width, height, 8, 6),
                "expected RGBA8 PNG with matching dimensions")
        file.seek(-12, os.SEEK_END)
        require(file.read() == b"\0\0\0\0IEND\xaeB\x60\x82", "missing PNG end chunk")
    issues = []
    if scene in TIMING and raw[3::4] != b"\xff" * (width * height):
        issues.append("nonopaque timing image")
    hidden = re.search("llvmpipe|swiftshader|lavapipe|software|unexposed", report["adapter"], re.I)
    if device != "software" and (hidden or (device == "5080" and "5080" not in report["adapter"])):
        issues.append("physical adapter identity unverified")
    if report["startup_ns"] == 0:
        issues.append("zero initialization time")
    run = {k: v for k, v in report.items() if k not in ("samples", "intervals_ns")}
    run.update(file=path.name, report_sha256=sha256(payload), metrics=metrics(report, issues), issues=issues)
    return (device, api, scene, mode, tick), run


def png(width, height, pixels):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    stride = width * 4
    require(len(pixels) == stride * height, "image length differs from dimensions")
    raw = b"".join(b"\0" + pixels[i:i + stride] for i in range(0, len(pixels), stride))
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return PNG + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def sheet(width, height, images):
    columns = min(len(images), 5)
    grid = []
    stride = width * 4
    for base in range(0, len(images), columns):
        line = images[base:base + columns]
        line += [bytes(stride * height)] * (columns - len(line))
        grid.extend(image[i:i + stride] for i in range(0, stride * height, stride) for image in line)
    return png(width * columns, len(grid) // columns, b"".join(grid))


def difference(width, height, left, right):
    require(len(left) == len(right) == width * height * 4, "different image lengths")
    delta = bytearray(abs(a - b) for a, b in zip(left, right))
    changed = sum(delta[i:i + 4] != b"\0\0\0\0" for i in range(0, len(delta), 4))
    maximum = max(delta)
    alpha = delta[3::4]
    delta[3::4] = b"\xff" * (width * height)
    images = {"abs-rgb": bytes(delta)}
    if any(alpha):
        for channel in range(3):
            delta[channel::4] = alpha
        images["abs-alpha"] = bytes(delta)
    return {"changed_pixels": changed, "max_channel_delta": maximum}, images


def counters(obj, prefix):
    """Report numeric fields as given. Some passes count the same draw twice."""
    for key, value in obj.items():
        name = f"{prefix}.{key}"
        if isinstance(value, dict):
            yield from counters(value, name)
        elif type(value) is int and value >= 0:
            yield name, uint(value, name)


def summarize(runs):
    result = {"startup_ns": spread([r["startup_ns"] for r in runs]), "metrics": {}, "counters": {}}
    for field in (*SAMPLES, "interval_ns"):
        samples = [(r["run"], r["metrics"][field]) for r in runs if r["metrics"][field]]
        if not samples:
            result["metrics"][field] = None
            continue
        index, worst = max(samples, key=lambda pair: pair[1]["max"])
        stats = {p: spread([value[p] for _, value in samples]) for p in ("p50", "p95", "p99")}
        stats["worst"] = {"run": index, "frame": worst["worst_frame"], "value": worst["max"]}
        stats["samples"] = sum(v["n"] for _, v in samples)
        if field == "interval_ns":
            stats["over_60hz"] = sum(v["over_60hz"] for _, v in samples)
        result["metrics"][field] = stats
    fields = defaultdict(list)
    for run in runs:
        for section in ("stats", "memory"):
            for name, value in counters(run[section], section):
                fields[name].append(value)
    result["counters"] = {name: spread(values) for name, values in fields.items()}
    result["runs"] = runs
    return result


def repeats(key, side):
    # Ordinary and timestamp captures use the same inputs. Smoke tests and
    # separate per-pass probes must never contaminate the timing series.
    device, backend, scene, mode, tick = key
    return device, backend, scene, "ordinary" if mode == "timed" else mode, tick, side


def compare_row(key, sides, data, output, variants):
    device, backend, scene, mode, tick = key
    row = dict(device_class=device, backend=backend, scene=scene, mode=mode, tick=tick)
    count = PLAN[mode][0] if mode in PLAN else 1
    row["expected_runs"] = count
    notes = row["issues"] = []
    all_runs = []
    for side in ("A", "B"):
        by_id = sides[side]
        runs = [by_id[i] for i in sorted(by_id)]
        if not runs:
            notes.append(f"{side} pending")
            continue
        if sorted(by_id) != list(range(1, count + 1)):
            notes.append(f"{side} expected runs 1–{count}, received {sorted(by_id)}")
        notes.extend(f"{side}{r['run']} {issue}" for r in runs for issue in r["issues"])
        if len(variants[repeats(key, side)]) != 1:
            notes.append(f"{side} input or image varied across repeats")
        if any(r["settings"] != runs[0]["settings"] for r in runs):
            notes.append(f"{side} settings varied across runs")
        row[side] = summarize(runs)
        all_runs.extend(runs)
    for field in ("input_sha256", "revision", "adapter", "driver"):
        if len({r[field] for r in all_runs}) > 1:
            notes.append(f"{field} differs")
    if all_runs:
        notes.append("visual and effective workload review pending")
    if device != "software":
        notes.append("hardware verification pending")
    if mode not in PLAN:
        notes.append("outside speed ranking")
    common = sorted(sides["A"].keys() & sides["B"].keys())
    if common:
        # Report the first common run. All repeats, including timestamp
        # runs, have independent raw-byte hashes in the evidence above.
        number = common[0]
        a, b = (sides[side][number] for side in ("A", "B"))
        width, height = dimensions(scene)
        left, right = (pixels(data / r["file"], r) for r in (a, b))
        diff, images = difference(width, height, left, right)
        stem = f"{device}-{backend}-{scene}-{mode}-{tick}"
        diff["run"] = number
        for label, image in images.items():
            diff[label] = f"images/{stem}-{label}.png"
            (output / diff[label]).write_bytes(png(width, height, image))
        diff["sheet"] = f"images/{stem}.png"
        (output / diff["sheet"]).write_bytes(sheet(width, height, [left, right, *images.values()]))
        row["diff"] = diff
    return row


def compare(data, output):
    require(data.is_dir() and data.resolve() != output.resolve(), "choose distinct input and output directories")
    (output / "images").mkdir(parents=True, exist_ok=True)
    groups = defaultdict(lambda: {"A": {}, "B": {}})
    variants = defaultdict(set)
    motion = defaultdict(dict)
    errors = []
    for path in sorted(data.glob("*.json")):
        try:
            key, run = read_run(path)
            device, backend, scene, mode, tick = key
            side = run["side"]
            bucket = groups[key][side]
            require(run["run"] not in bucket, f"duplicate {side} run {run['run']} for {key}")
            bucket[run["run"]] = run
            variants[repeats(key, side)].add((run["input_sha256"], run["rgba_sha256"]))
            if scene == "motion" and mode == "diagnostic" and run["run"] == 1:
                motion[device, backend, side][tick] = run
        except KeyError as exc:
            errors.append(f"{path.name} — missing required field {exc}")
        except (ValueError, OSError, TypeError, AttributeError) as exc:
            errors.append(f"{path.name} — {exc}")
    keys = sorted(set(planned_rows()) | groups.keys())
    rows = [compare_row(key, groups[key], data, output, variants) for key in keys]
    strips = []
    for (device, backend, side), by_tick in sorted(motion.items()):
        ticks = sorted(by_tick)
        frames = [pixels(data / by_tick[t]["file"], by_tick[t]) for t in ticks]
        name = f"images/{device}-{backend}-{side}-motion.png"
        (output / name).write_bytes(sheet(*dimensions("motion"), frames))
        strips.append(dict(device_class=device, backend=backend, side=side, ticks=ticks,
                           missing_anchors=sorted(set(ANCHORS) - by_tick.keys()), file=name))
    return {"schema": 1, "hardware_verification": "pending", "visual_review": "pending",
            "errors": errors, "rows": rows, "motion": strips}


def markdown(report, data, output):
    def link(path):
        return quote(os.path.relpath(data / path, output).replace(os.sep, "/"))

    def clean(text):
        return str(text).replace("|", r"\|").replace("\n", " ")

    def span(values, factor=1):
        if values is None:
            return "—"
        def text(field):
            return str(values[field]) if factor == 1 else f"{values[field] / factor:.4f}"
        return f"{text('median')} [{text('min')}–{text('max')}]"

    lines = [
        "# 3D renderer observations", "",
        "A is the integrated renderer. B is the standalone renderer. Software runs are diagnostic only. "
        "Physical verification and visual review remain open. No speed verdict.", "",
        "Times are in ms. Each entry is the median [minimum–maximum] of nearest-rank percentiles "
        "across observed runs, rounding half units down for incomplete sets. "
        "Worst gives the largest sample, run and zero-based frame. The 60 Hz count applies "
        "only to continuous intervals above 16,666,666 ns (16.67 ms reference).", "",
        "Initialization ends before the first draw. Idle includes preparation, encoding and submission. "
        "A dash means unreported. GPU data stays in each run record pending query coverage and "
        "boundary checks. A CPU duration cannot establish a GPU span or display cadence.", "",
        "Each sheet shows A, B, absolute RGB difference and, when needed, absolute alpha difference. "
        "The inputs are top-left RGBA8 with verified SHA-256. Linked PNGs have header and end checks only. "
        "Image equality alone cannot establish equivalent work.", "",
    ]
    if report["errors"]:
        lines += ["## Invalid evidence", "", *[f"- {clean(error)}" for error in report["errors"]], ""]
    pending = []
    for row in report["rows"]:
        title = " / ".join(str(row[k]) for k in ("device_class", "backend", "scene", "mode"))
        title += f" / tick {row['tick']}"
        if "A" not in row and "B" not in row:
            pending.append(f"| {title} | {' · '.join(row['issues'])} |")
            continue
        lines += [f"## {title}", "", clean(" · ".join(row["issues"])), ""]
        if "diff" in row:
            d = row["diff"]
            lines += [f"[Sheet]({d['sheet']}) for run {d['run']}, {d['changed_pixels']:,} pixels differ, "
                      f"maximum channel delta {d['max_channel_delta']}.", ""]
        for side in ("A", "B"):
            if side not in row:
                continue
            group = row[side]
            runs = group["runs"]
            sizes = dimensions(row["scene"])
            info = f"{runs[0]['adapter']} / {runs[0]['driver']}"
            lines += [f"**{side}** {sizes[0]}×{sizes[1]} · {clean(info)} · "
                      f"{len(runs)}/{row['expected_runs']} runs · "
                      f"initialization {span(group['startup_ns'], 1_000_000)} ms", ""]
            lines += [" · ".join(f"[run {r['run']}]({link(r['file'])}) "
                                 f"[PNG]({link(Path(r['file']).with_suffix('.png'))})" for r in runs), ""]
            if any(group["metrics"].values()):
                lines += ["| Metric | Samples | p50 | p95 | p99 | Worst (run, frame) | Above 1/60 s |",
                          "|---|---:|---:|---:|---:|---:|---:|"]
                for name, metric in group["metrics"].items():
                    label = name.removesuffix("_ns")
                    if metric is None:
                        lines.append(f"| {label} | — | — | — | — | — | — |")
                        continue
                    unit = 1_000_000 if name.endswith("_ns") else 1
                    p = " | ".join(span(metric[f"p{rank}"], unit) for rank in (50, 95, 99))
                    w = metric["worst"]
                    worst = f"{w['value'] / unit:.4f}" if unit != 1 else str(w["value"])
                    lines.append(f"| {label} | {metric['samples']} | {p} | {worst} ({w['run']}, "
                                 f"{w['frame']}) | {metric.get('over_60hz', '—')} |")
                lines.append("")
            counters = group["counters"]
            lines += ["Reported counters are separate estimates. Draw fields may overlap. "
                      "Live resource bytes differ from residency.", ""]
            if counters:
                lines += ["| Field | Runs | Median [range] |", "|---|---:|---:|"]
                lines += [f"| {clean(name)} | {values['runs']} | {span(values)} |"
                          for name, values in sorted(counters.items())] + [""]
            else:
                lines += ["No numeric draw or memory fields supplied.", ""]
    if report["motion"]:
        lines += ["## Motion strips", ""]
        for strip in report["motion"]:
            lines.append(f"- [{strip['device_class']} / {strip['backend']} / {strip['side']}]"
                         f"({strip['file']}) ticks {strip['ticks']}. Missing anchors {strip['missing_anchors']}.")
        lines.append("")
    if pending:
        lines += ["## Awaiting evidence", "", "No paired observations supplied for these rows. "
                  "See runner logs for any refusal or missing device.", "",
                  "| Device / backend / scene / mode / tick | Open |", "|---|---|", *pending, ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        report = compare(args.data, args.output)
        text = markdown(report, args.data, args.output)
        (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (args.output / "summary.md").write_text(text, encoding="utf-8")
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    for message in report["errors"]:
        print(message, file=sys.stderr)
    return int(bool(report["errors"]))


if __name__ == "__main__":
    sys.exit(main())
