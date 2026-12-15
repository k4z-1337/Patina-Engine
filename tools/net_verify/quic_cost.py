"""Compare two release engine_net test binaries on Linux loopback.

Run each case in balanced blocks, with no competing builds. Both binaries
must include the same transport_cost tests. Redirect stdout to keep the
per-process results as well as pooled and paired statistics.
"""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import time


def run(binary, case, cores):
    command = [binary, f"measure_quic_{case}", "--ignored", "--nocapture", "--test-threads=1"]
    deadline = time.monotonic() + 0.08
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as child:
        try:
            if cores and case == "inputs":
                pin_workers(child, cores, deadline)
            stdout, _ = child.communicate(timeout=60)
        except BaseException:
            child.kill()
            raise
        if child.returncode:
            raise RuntimeError(f"{command} failed with {child.returncode}: {stdout[-500:]}")
    return parse(stdout, case)


def pin_workers(child, cores, deadline):
    # Only touch the spawned benchmark process. The input test pauses for
    # 100 ms after connect, before warmup. Never measure a partial assignment.
    assigned = {}
    while time.monotonic() < deadline:
        # Linux initially reports a new thread under its parent's name.
        # Wait for both worker names before setting any affinities.
        assigned = {}
        for task in Path(f"/proc/{child.pid}/task").iterdir():
            tid = int(task.name)
            name = (task / "comm").read_text()
            if name.startswith("patina-quic-ser"):
                cpu = cores[1]
            elif name.startswith("patina-quic-cli"):
                cpu = cores[2]
            else:
                cpu = cores[0]
            assigned[tid] = cpu
        if sorted(assigned.values()) == sorted([cores[0], *cores]):
            for tid, cpu in assigned.items():
                os.sched_setaffinity(tid, {cpu})
            if time.monotonic() < deadline:
                return
            break
        time.sleep(0.0005)
    raise RuntimeError(f"Could not pin poller/server/client before warmup: {assigned}")


def parse(stdout, case):
    values = defaultdict(list)
    for line in stdout.splitlines():
        if case == "connect" and "CONNECT " in line:
            ns, tx, rx, sent, received = map(int, line.split("CONNECT ")[-1].split())
            values["connect_us"].append(ns / 1000)
            values["setup_bytes"].append(tx + rx)
            values["setup_datagrams"].append(sent + received)
        if case == "inputs" and "INPUT " in line:
            n, size, ns, tx, sent = map(int, line.split("INPUT ")[-1].split())
            if n not in (1, 64) or size != 25:
                raise ValueError(f"Unexpected input sample: {line}")
            values[f"us_per_input_{n}"].append(ns / (1000 * n))
            values[f"bytes_per_input_{n}"].append(tx / n)
            values[f"datagrams_per_input_{n}"].append(sent / n)
    fields, samples = (3, 50) if case == "connect" else (6, 500)
    if len(values) != fields or any(len(v) != samples for v in values.values()):
        raise ValueError(f"Incomplete {case} samples: {[(k, len(v)) for k, v in values.items()]}")
    return values


def summary(samples):
    v = sorted(samples)
    return dict(median=median(v), p95=v[math.ceil(len(v)*0.95)-1], p99=v[math.ceil(len(v)*0.99)-1])


def compare(binaries, case, blocks, cores):
    pooled = [defaultdict(list), defaultdict(list)]
    ratios = defaultdict(list)
    orders = [(0, 1, 1, 0), (1, 0, 0, 1)] * (blocks // 2)
    random.Random(17).shuffle(orders)
    for index, order in enumerate(orders):
        paired = [defaultdict(list), defaultdict(list)]
        for arm in order:
            data = run(binaries[arm], case, cores)
            for key, samples in data.items():
                pooled[arm][key].extend(samples)
                paired[arm][key].extend(samples)
            print(json.dumps(dict(block=index, arm=arm, case=case,
                                  stats={k: summary(v) for k, v in data.items()})), flush=True)
        for key in paired[0]:
            if not key.startswith(("us_", "connect_us")):
                continue
            baseline = summary(paired[0][key])
            for metric, value in summary(paired[1][key]).items():
                ratios[f"{key}_{metric}"].append(value / baseline[metric])
    print(json.dumps(dict(case=case, blocks=blocks,
                          pooled=[{k: summary(v) for k, v in arm.items()} for arm in pooled],
                          block_ratios={k: summary(v) for k, v in ratios.items()})), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--case", choices=("inputs", "connect"), required=True)
    parser.add_argument("--blocks", type=int, required=True)
    parser.add_argument("--cores", type=int, nargs=3, metavar=("POLL", "SERVER", "CLIENT"),
                        help="Pin the input test to three different physical cores on Linux")
    args = parser.parse_args()
    if args.blocks < 2 or args.blocks % 2:
        parser.error("--blocks must be a positive even number")
    if args.cores and (args.case != "inputs" or len(set(args.cores)) != 3):
        parser.error("--cores requires the inputs case and three distinct CPUs")
    compare([args.before.resolve(), args.after.resolve()], args.case, args.blocks, args.cores)
