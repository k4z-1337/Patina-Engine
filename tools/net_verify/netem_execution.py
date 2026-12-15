"""Execution half of netem_plan. Imported only on explicit execution or in unit tests."""
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import netem_plan as plan


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def read(*args):
    return subprocess.check_output(args, text=True, timeout=10).strip()


def mutate(command):
    argv = command.split()
    plan.validate_command(argv)
    subprocess.run(argv, check=True, timeout=15)


def namespace_id(name):
    stat = Path("/run/netns", name).stat()
    return stat.st_dev, stat.st_ino


def snapshot(out, label):
    # Read only. Do not write to a service, signal it, or log its command line.
    state = {}
    try:
        for key, query in (
            ("links", "ip -br link"), ("addresses", "ip -br address"),
            ("routes", "ip route"), ("routes6", "ip -6 route"),
            ("rules", "ip rule"), ("qdiscs", "tc qdisc show"),
            ("namespaces", "ip netns list"),
        ):
            state[key] = sorted(read(*query.split()).splitlines())
        for name, pattern in (("DBZFE", "dbzfe-server"), ("Clipper", "clipper serve")):
            state[name] = sorted(read("pgrep", "-f", pattern).split())
            require(state[name], f"{name} absent")
        return state
    finally:
        (out / f"{label}.json").write_text(json.dumps(state, indent=2))


def check_host(before, after, created):
    names = {line.split()[0] for line in after["namespaces"]}
    require(set(created) <= names, "created namespace disappeared")
    remaining = [line for line in after["namespaces"] if line.split()[0] not in created]
    require(before == dict(after, namespaces=remaining), "host or service state changed")
    for ns, identity in created.items():
        require(namespace_id(ns) == identity, f"namespace replaced: {ns}")


def remove_owned(ns, identity):
    require(namespace_id(ns) == identity, f"refusing to remove replaced namespace {ns}")
    mutate(f"sudo -n ip netns del {ns}")


@contextmanager
def link(out):
    before = snapshot(out, "before")
    plan.preflight([line.split()[0] for line in before["namespaces"]],
                   [line.split()[0].split("@")[0] for line in before["links"]],
                   [addr for line in before["addresses"] for addr in line.split()[2:]])
    created = {}
    try:
        with ExitStack() as cleanup:
            for cmd in plan.MODULES:
                mutate(cmd)
            for (ns, _, _), cmd in zip(plan.LINKS, plan.CREATE, strict=True):
                # Register each successful creation independently. A competing
                # second namespace must never be removed on partial setup.
                mutate(cmd)
                identity = namespace_id(ns)
                cleanup.callback(remove_owned, ns, identity)
                created[ns] = identity
            for cmd in plan.SETUP:
                check_identity(created)
                mutate(cmd)

            def verify(label):
                check_host(before, snapshot(out, label), created)

            verify("after_setup")
            yield created, verify
    finally:
        check_host(before, snapshot(out, "after_teardown"), {})


def check_identity(created):
    for ns, _, _ in plan.LINKS:
        require(ns in created and namespace_id(ns) == created[ns], f"unowned namespace {ns}")


def now():
    return time.monotonic_ns() // 1_000_000


def shape(created, name, previous):
    # Both ends were born in our empty namespaces. Refuse an unexpected
    # root instead of replacing a qdisc we did not install.
    check_identity(created)
    for ns, dev, _ in plan.LINKS:
        roots = json.loads(read("sudo", "-n", "tc", "-n", ns, "-j", "qdisc", "show", "dev", dev))
        require([q["kind"] for q in roots] == ["netem" if previous else "noqueue"],
                f"unexpected qdisc on {ns}/{dev}")
    start = now()
    for command in plan.shape(name):
        check_identity(created)
        mutate(command)
    return start, now()


def wait_until(condition, seconds, error):
    deadline = now() + seconds * 1000
    while not condition():
        require(now() < deadline, error)
        time.sleep(0.02)


@contextmanager
def workload(out, created, server):
    check_identity(created)
    ns, exe, args = (("patina-a", "patina-net-server", plan.SERVER) if server else
                     ("patina-b", "net_soak", plan.CLIENT))
    binary = out / exe
    # Drop privileges before executing any project code. Pin the resulting
    # child with a pidfd so a timeout can never signal a reused PID.
    pidfile = out / (exe + ".pid")
    launch = ("import os,sys;open(sys.argv[1],'x').write(str(os.getpid()));"
              "os.execv(sys.argv[2],sys.argv[2:])")
    argv = ["sudo", "-n", "ip", "netns", "exec", ns, "sudo", "-n", "-u",
            f"#{os.getuid()}", "--", sys.executable, "-I", "-c", launch,
            str(pidfile), str(binary), *args]
    log = out / ("server.out" if server else "bots.jsonl")
    with log.open("x") as stdout, (out / (exe + ".err")).open("x") as stderr:
        proc = subprocess.Popen(argv, cwd=out, stdout=stdout, stderr=stderr)
        fd = None
        verified = False
        try:
            wait_until(lambda: pidfile.exists() and pidfile.stat().st_size, 10, "missing PID")
            pid = int(pidfile.read_text())
            fd = os.pidfd_open(pid)
            wait_until(lambda: os.path.realpath(f"/proc/{pid}/exe") == str(binary),
                       5, "child executable mismatch")
            verified = True
            yield proc, log
        finally:
            try:
                if proc.poll() is None and verified:
                    try:
                        signal.pidfd_send_signal(fd, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    if verified:
                        signal.pidfd_send_signal(fd, signal.SIGKILL)
                        proc.wait(timeout=5)
                    raise
            finally:
                if fd is not None:
                    os.close(fd)


def drain(stream, events, origin):
    while True:
        pos = stream.tell()
        line = stream.readline()
        if not line.endswith("\n"):
            stream.seek(pos)
            return
        event = json.loads(line)
        event["observed_ms"] = now() - origin
        events.append(event)


def schedule(out, created, verify, host, bots, stream, cancelled):
    from netem_receipt import summarize
    origin = now()
    end = origin
    # The first clean profile was installed before starting the server.
    events, outages, changes = [], [], []
    next_check = origin + 60_000
    try:
        for index, (name, seconds, _) in enumerate(plan.PROFILES * plan.ROUNDS):
            require(not cancelled, "interrupted")
            if index:
                start, done = shape(created, name, True)
            else:
                start = done = origin
            changes.append(dict(name=name, start_ms=start-origin, applied_ms=done-origin))
            (out / "profile.new").write_text(name)
            (out / "profile.new").replace(out / "profile")
            if name == "outage":
                outages.append(dict(start_ms=start-origin))
            if name == "recovery":
                outages[-1].update(restore_start_ms=start-origin, restore_end_ms=done-origin)
            # Hold 100% loss for the entire 15 s after BOTH ends are shaped.
            # Recovery absorbs setup skew, keeping hour boundaries fixed.
            end += seconds * 1000
            deadline = done + 15_000 if name == "outage" else end
            require(done - start < 1000 and done < deadline, "impairment transition took over one second")
            verify(f"phase-{index}")
            while now() < deadline:
                require(not cancelled, "interrupted")
                require(host.poll() is None, "server stopped early")
                require(bots.poll() is None or now() >= origin + plan.SECONDS*1000 - 100,
                        "bots stopped early")
                drain(stream, events, origin)
                if now() >= next_check:
                    verify(f"monitor-{next_check}")
                    next_check = now() + 60_000
                time.sleep(min(0.02, max(0, deadline - now()) / 1000))
        require(bots.wait(timeout=15) == 0, "client failed")
        drain(stream, events, origin)
        report = summarize(events, outages)
        (out / "rejoins.json").write_text(json.dumps(report, indent=2))
        require(report["ok"], "rejoin proof failed, see rejoins.json")
    finally:
        (out / "changes.json").write_text(json.dumps(changes, indent=2))
        (out / "observed.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))


def run():
    root = Path(__file__).resolve().parents[2]
    require(os.getuid() != 0 and hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"),
            "run only as the authorized unprivileged Linux operator")
    os.chdir(root)
    head = read("git", "rev-parse", "HEAD")
    require(os.environ.get("PATINA_APPROVED_SOAK_REVISION") == head,
            "requires explicit approval for the exact revision")
    require(not read("git", "status", "--porcelain"), "checkout must be clean")
    out = Path(tempfile.mkdtemp(prefix="netem-", dir=root/"target"))
    print(f"Local receipts: {out}", flush=True)
    (out / "revision").write_text(head)
    (out / "profile").write_text("clean")
    for file in ("patina-net-server", "examples/net_soak"):
        shutil.copy2(root/"target/release"/file, out/Path(file).name)
    cancelled = []
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda num, _: cancelled.append(num))
    with link(out) as (created, verify):
        shape(created, "clean", False)
        with workload(out, created, True) as (host, log):
            wait_until(lambda: "\n" in log.read_text(), 10, "no server ready line")
            ready = json.loads(log.read_text().splitlines()[0])
            require(ready["quic_addr"] == "10.99.0.1:4433", "unexpected QUIC address")
            (out / "ready.json").write_text(json.dumps(ready))
            with workload(out, created, False) as (bots, trace), trace.open() as stream:
                schedule(out, created, verify, host, bots, stream, cancelled)
        require(host.returncode == 0, "server shutdown or replay export failed")
        require(not cancelled, "interrupted")
    proof = json.loads(read(str(out/"net_soak"), "--verify-replay", str(out/"replay.json")))
    frames = json.loads((out/"replay.json").read_text())["frames"]
    (out/"verification.json").write_text(json.dumps(proof))
    require(frames and proof["result"]["verified"]
            and proof["result"]["ticks_verified"] == len(frames), "retained replay failed")
    print(f"Retained replay verified ({len(frames)} ticks). See {out}/rejoins.json.")


if __name__ == "__main__":
    sys.exit("Use netem_plan.py to inspect the plan.")
