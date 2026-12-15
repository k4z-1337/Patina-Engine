#!/usr/bin/env python3
"""Studio's real window answers a shared session's agent with no input events (ADR-0014 Phase 2).

Starts `patina-studio --project <fresh> --share` on an Xvfb display (Linux), then a
`patina-mcp --stdio --write` agent on the same project. Nobody touches the window: every
answer comes from the agent's wake. Checks that the agent is told Studio hosts, reports the
answer latency, paints a tile under its own actor, and is told `session_host_gone` once
Studio closes.

Usage: python3 tools/share_verify/studio_window.py [--display :97]
Needs Xvfb and the debug binaries: cargo build -p engine_editor --bin patina-studio
-p engine_mcp --bin patina-mcp. Everything it makes is in a temporary folder it removes.
"""
import argparse, json, os, pathlib, shutil, subprocess, sys, tempfile, time

ENGINE = pathlib.Path(__file__).resolve().parents[2]
TARGET = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", ENGINE / "target")) / "debug"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--display", default=":97")
    args = ap.parse_args()
    work = pathlib.Path(tempfile.mkdtemp(prefix="patina-share-"))
    proj, sess = work / "project", work / "sessions"
    sess.mkdir(mode=0o700)
    env = dict(os.environ, PATINA_SESSION_DIR=str(sess), DISPLAY=args.display)
    xvfb = subprocess.Popen(["Xvfb", args.display, "-screen", "0", "1600x1000x24", "-nolisten", "tcp"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)
    log = open(work / "studio.log", "w")
    studio = subprocess.Popen([str(TARGET / "patina-studio"), "--project", str(proj), "--share"],
                              env=env, stdout=log, stderr=subprocess.STDOUT)
    agent = None
    try:
        start = time.time()
        while not any(p.suffix == ".json" for p in sess.iterdir()):
            assert studio.poll() is None, "Studio exited before sharing"
            assert time.time() - start < 120, "Studio did not share within 120 s"
            time.sleep(0.2)
        agent = subprocess.Popen([str(TARGET / "patina-mcp"), "--stdio", "--write", "--project", str(proj)],
                                 env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        ids = [0]

        def rpc(method, params=None):
            ids[0] += 1
            agent.stdin.write(json.dumps({"jsonrpc": "2.0", "id": ids[0], "method": method,
                                          "params": params or {}}) + "\n")
            agent.stdin.flush()
            line = agent.stdout.readline()
            assert line, "the agent closed"
            reply = json.loads(line)
            assert reply.get("id") == ids[0], reply
            return reply

        def call(name, arguments):
            reply = rpc("tools/call", {"name": name, "arguments": arguments})
            assert not reply["result"]["isError"], reply
            return reply["result"]["structuredContent"]

        rpc("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                           "clientInfo": {"name": "window-check", "version": "1"}})
        agent.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        agent.stdin.flush()
        info = call("session_info", {})
        assert info["hosted_by"] == "studio", info
        latencies = []
        for _ in range(40):
            began = time.time()
            call("session_info", {})
            latencies.append((time.time() - began) * 1000)
        latencies.sort()
        print(f"answered with no input events: p50 {latencies[20]:.1f} ms, "
              f"p95 {latencies[37]:.1f} ms, max {latencies[-1]:.1f} ms")
        revision = call("history_list", {})["revision"]
        call("transaction_apply", {"expected_revision": revision, "label": "Paint", "dry_run": False,
                                   "edits": [{"op": "tile.paint", "layer": "Ground", "cell": [3, 3], "tile": 2}]})
        actions = call("history_list", {})["actions"]
        assert actions[-1]["actor"] == "stdio:window-check", actions
        studio.terminate()
        studio.wait(timeout=30)
        gone = rpc("tools/call", {"name": "session_info", "arguments": {}})
        assert gone["error"]["data"]["code"] == "session_host_gone", gone
        print(f"OK: {info['scene']} hosted by Studio; the agent's paint is in Studio's history; "
              "closing Studio tells the agent session_host_gone")
        return 0
    finally:
        for p in (agent, studio, xvfb):
            if p and p.poll() is None:
                p.kill()
        log.close()
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
