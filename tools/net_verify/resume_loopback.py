"""Exercise a long-lived dedicated match across a real QUIC outage on Linux loopback.

Build patina-net-server and net_soak with quic in release mode first. Run from
the repository root. The output directory must be new. No system network changes.
"""
import argparse
from contextlib import ExitStack
import heapq
import json
from pathlib import Path
import random
import selectors
import socket
import subprocess
import time

LOCAL = "127.0.0.1"
BOTS = 12
CUT = 125
RESTORE = CUT + 15
DURATION = RESTORE + 10
SEED = 3073
BIN = Path("target/release")
SOAK = BIN / "examples/net_soak"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def udp(stack):
    sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
    sock.bind((LOCAL, 0))
    sock.setblocking(False)
    return sock


def relay(stack, front, server, bots, start):
    """Use a separate upstream source port for each client. Drop queued traffic too."""
    poll = stack.enter_context(selectors.DefaultSelector())
    poll.register(front, selectors.EVENT_READ)
    upstream = {}
    pending = []
    sequence = 0
    rng = random.Random(SEED)
    drops = [0, 0]
    while bots.poll() is None:
        now = time.monotonic() - start
        require(now < DURATION + 10, "soak client did not finish")
        down = CUT <= now < RESTORE
        if down:
            pending.clear()
        while pending and pending[0][0] <= now:
            _, _, sock, addr, packet = heapq.heappop(pending)
            sock.sendto(packet, addr)
        timeout = min(0.01, pending[0][0] - now) if pending else 0.01
        for key, _ in poll.select(timeout):
            packet, addr = key.fileobj.recvfrom(65535)
            if addr[0] != LOCAL:
                continue
            toward_host = key.fileobj is front
            if not toward_host and addr != server:
                continue
            now = time.monotonic() - start
            if CUT <= now < RESTORE:
                drops[int(toward_host)] += 1
                continue
            if rng.randrange(100) == 0:
                continue
            if toward_host:
                if addr not in upstream:
                    require(len(upstream) < 128, "unexpected client churn")
                    upstream[addr] = udp(stack)
                    poll.register(upstream[addr], selectors.EVENT_READ, addr)
                sock, destination = upstream[addr], server
            else:
                sock, destination = front, key.data
            sequence += 1
            due = now + rng.randint(10, 30) / 1000
            heapq.heappush(pending, (due, sequence, sock, destination, packet))
    require(bots.returncode == 0, "net_soak failed")
    require(all(drops), "outage saw no traffic in one direction")
    return drops


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise


def exercise(out):
    out.mkdir(parents=True)
    with ExitStack() as stack:
        def log(name):
            return stack.enter_context((out / name).open("w"))

        host = subprocess.Popen([
            BIN / "patina-net-server", "--bind", f"{LOCAL}:0", "--preset", "fps",
            "--dev-loopback-cert", "--export-replay", out / "replay.json",
        ], stdout=subprocess.PIPE, stderr=log("host.err"), text=True)
        stack.callback(stop, host)
        with selectors.DefaultSelector() as ready:
            ready.register(host.stdout, selectors.EVENT_READ)
            require(ready.select(10), "server startup timed out")
        line = host.stdout.readline()
        addr, port = json.loads(line)["quic_addr"].rsplit(":", 1)
        require(addr == LOCAL, "expected loopback server")
        (out / "ready.json").write_text(line)
        front = udp(stack)
        start = time.monotonic()
        bots = subprocess.Popen([
            SOAK, "--ready-file", out / "ready.json", "--server-addr",
            f"{LOCAL}:{front.getsockname()[1]}", "--bots", str(BOTS),
            "--duration-secs", str(DURATION), "--report-every-secs", "1", "--join-events",
        ], stdout=log("bots.jsonl"), stderr=log("bots.err"))
        stack.callback(stop, bots)
        drops = relay(stack, front, (addr, int(port)), bots, start)
        stop(host)
        require(host.returncode == 0, "dedicated host failed")
    return drops


def check_joins(lines):
    # A fresh login can put the online count back at 12 while losing every player.
    summary = lines[-1]
    require(summary["event"] == "soak_summary" and summary["bots_welcomed_at_end"] == BOTS,
            "missing final roster")
    counts = summary["overall"]["quic"]
    require(counts["resumed_same_player"] == BOTS and counts["resumed_new_player"] == 0
            and counts["rejects"] == 0, "resume rejected or player identity changed")
    timings = []
    players = set()
    for bot in range(1, BOTS + 1):
        events = [e for e in lines if e.get("bot") == bot]
        require([e["event"] for e in events] == ["soak_welcome", "soak_first_state"] * 2,
                f"bot {bot} needs exactly two welcomes and two first states")
        initial, first, resume, state = events
        player = initial["player"]
        require(not initial["resumed"] and resume["resumed"] and player not in players
                and all(e["player"] == player for e in events), f"bot {bot} lost its player")
        players.add(player)
        require(0 <= initial["now_ms"] <= first["now_ms"] < CUT * 1000
                and RESTORE * 1000 <= resume["now_ms"] <= state["now_ms"] < DURATION * 1000
                and state["tick"] > first["tick"], f"bot {bot} missing recovery after outage")
        timings.append(dict(bot=bot, player=player, welcome_ms=resume["now_ms"] - RESTORE * 1000,
                            state_ms=state["now_ms"] - RESTORE * 1000, state_tick=state["tick"]))
    return timings


def check_journal(frames, timings, proof):
    # The journal is a moving window. Require evidence of both sides of this
    # outage, even if a truncated suffix alone would still verify successfully.
    require(frames and proof["verified"] and proof["ticks_verified"] == len(frames),
            "incomplete replay verification")
    # Replay verifies the frames it receives. Dropping a quiet tick can leave
    # every later movement checksum intact, even across the entire outage.
    state_ticks = {t["player"]: t["state_tick"] for t in timings}
    departed, resumed, inputs = set(), {}, set()
    for expected, frame in enumerate(frames, start=frames[0]["tick"]):
        tick = frame["tick"]
        require(tick == expected, f"expected journal tick {expected}, got {tick}")
        for event in frame.get("events", []):
            kind, peer = event["kind"], event["peer"]
            if kind == "input":
                inputs.add(peer)
            elif kind == "join":
                require(peer not in inputs and peer not in resumed, "duplicate peer")
                player = event["player"]
                require(player in state_ticks, "unexpected or duplicate resumed player")
                state = state_ticks.pop(player)
                require(type(state) is int and tick <= state <= frames[-1]["tick"],
                        f"player {player} first state tick {state} outside resumed replay")
                resumed[peer] = (player, state)
            elif kind == "leave" and peer in resumed:
                player, state = resumed[peer]
                require(state < tick, f"player {player} first state after disconnect at tick {tick}")
            elif kind == "leave":
                require(peer in inputs, "missing pre-outage input")
                departed.add(peer)
    require(len(resumed) == BOTS and not state_ticks, "retained journal lacks the resumed roster")
    require(len(departed) == BOTS and resumed.keys() <= inputs,
            "missing disconnects or resumed inputs")


def verify(out, drops):
    proof = json.loads(subprocess.check_output(
        [SOAK, "--verify-replay", out / "replay.json"], timeout=30))
    lines = [json.loads(line) for line in (out / "bots.jsonl").read_text().splitlines()]
    timings = check_joins(lines)
    frames = json.loads((out / "replay.json").read_text())["frames"]
    check_journal(frames, timings, proof["result"])
    report = dict(seed=SEED, cut_s=CUT, restore_s=RESTORE, drops_to_clients=drops[0],
                  drops_to_host=drops[1], after_restore=timings, replay=proof,
                  first_tick=frames[0]["tick"], last_tick=frames[-1]["tick"])
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for local logs and replay")
    directory = parser.parse_args().out
    verify(directory, exercise(directory))
