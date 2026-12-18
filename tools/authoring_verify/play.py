"""Check saved journeys, actual captures and a deliberate regression in an authored project."""
import hashlib
import json
import platform
import subprocess

from client import require


PLAY = "playtest_bot_run"


def record(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify_strip(run, names, backend):
    require(run["backend"] == backend, f"expected {backend} got {run['backend']}")
    checkpoints = {row["name"]: row for row in run["checkpoints"]}
    require([frame["checkpoint"] for frame in run["frames"]] == names, "wrong strip order")
    x = 0
    for frame in run["frames"]:
        check = checkpoints[frame["checkpoint"]]
        for key in ("step", "tick", "script_tick", "state_digest"):
            require(frame[key] == check[key], f"{key} differs at {frame['checkpoint']}")
        width, height = frame["crop"][2:]
        require(frame["rect"] == [x, 0, width, height] and height == run["height"],
                f"bad strip placement for {frame['checkpoint']}")
        require(frame["play_revision"] == run["revision"], "wrong scene revision")
        x += width
    require(x == run["width"], "strip width")


def budget(client, run, limit):
    peak = run["cost"]["frame"]
    require(peak["max_us"] >= peak["p95_us"], "invalid CPU profile")

    def measured(micros):
        return client.call("scene_validate", {"budget": {
            "run_id": run["run_id"], "frame_max_us": micros, "systems": {"studio.play.step": micros},
        }})

    report = measured(limit)
    require(report["errors"] == 0, f"CPU or scene gate failed: {report['problems']}")
    evidence = report["budget"]
    for key in ("run_id", "revision", "content_digest", "build", "scene"):
        require(evidence[key] == run[key], f"stale budget field {key}")
    require([c["offender"] for c in evidence["checks"]] == ["frame", "studio.play.step"],
            "wrong profile scope")
    for check in evidence["checks"]:
        require(check["status"] == "within_limit" and check["max_us"] == peak["max_us"],
                f"peak CPU budget check failed: {check}")
    # Prove the refusal path without assuming a minimum wall-clock execution time.
    if peak["max_us"] > 1:
        over = measured(peak["max_us"] - 1)["problems"]
        require(any(p["code"] == "budget.exceeded" and p["offender"] == "studio.play.step"
                    and p["step"] == peak["step"] for p in over), "missing peak step diagnosis")
    return evidence


def play(client, goal, backend, out, limit):
    name, journey = goal["id"], goal["journey"]
    plan = client.call("scene_validate", {"journey": journey})
    require(plan["errors"] == 0 and not plan["journey"]["executed"], str(plan["problems"]))
    run = client.call(PLAY, {"journey": journey, "expected_revision": client.revision(),
                             "profile": True}, png=out / f"{name}.png")
    require(run["input_digest"] == plan["journey"]["input_digest"], "input schedule changed")
    require(run["complete"] and run["passed"] and not run["mutated"], f"{name} incomplete")
    checks = run["checkpoints"]
    require([c["name"] for c in checks] == [s["name"] for s in journey["steps"] if s["op"] == "check"],
            f"{name} missed checkpoints")
    require(all(c["passed"] for c in checks), f"{name} failed checks")
    events = run["lifecycle"]
    require([e["op"] for e in events] == ["save", "close", "reopen", "restart"],
            f"{name} did not save, reopen and restart")
    saved, _, loaded, reset = events
    require(saved["state_digest"] == loaded["state_digest"] and len(saved["slot_digest"]) == 64,
            "state did not survive a cold restore")
    require(reset["tick"] == "0" and reset["state_digest"] == checks[0]["state_digest"],
            "restart differed from the start")
    ending = next(c for c in checks if c["name"] == goal["ending"])
    require(int(loaded["step"]) <= int(ending["step"]) < int(reset["step"]) and ending["expected"],
            f"{name} lacks an ending between reload and restart")
    require(goal["ending"] in journey["captures"], "no image of the ending")
    verify_strip(run, journey["captures"], backend)
    profile = budget(client, run, limit)
    record(out / f"{name}.json", {"preflight": plan, "result": run, "budget": profile})
    peak = run["cost"]["frame"]
    print(f"  {name} reached {goal['ending']}, {len(checks)} checks, "
          f"{run['cost']['samples']} steps, CPU p95 {peak['p95_us']} µs, max {peak['max_us']} µs")
    return run


def same_result(a, b):
    for key in ("scene", "build", "input_digest", "content_digest", "state_digest",
                "prefix_digest", "checkpoints", "lifecycle"):
        require(a[key] == b[key], f"replay changed {key}")


def break_and_repair(client, goal, good, out, backend):
    # The workshop player walks east from (-2, 0) before talking to Mira.
    tx = {"label": "Block the path to Mira", "edits": [
        {"op": "tile.paint", "layer": "Collision", "cell": [-1, 0], "tile": 1},
    ]}
    edit = client.transaction(tx)
    diff = edit["review"]["diff"]
    require(len(diff) == 1 and diff[0]["path"] == "/tile_layers/Collision/cells/-1,0"
            and diff[0]["after"] == 1, f"unexpected change {diff}")
    client.save()
    replay = {"replay": good["run_id"], "expected_revision": client.revision()}
    client.call(PLAY, replay, failure="journey_content")
    bad = client.call(PLAY, dict(replay, compare=True), failure="journey_checkpoint",
                      png=out / "blocked.png")
    require(bad["failed_checkpoint"] == "one_in_the_jar" and bad["hint"],
            f"incorrect diagnosis {bad['failed_checkpoint']}")
    require(bad["transaction"]["entry"] == edit["entry"], "wrong breaking edit")
    verify_strip(bad, goal["journey"]["captures"], backend)
    step = bad["first_divergent_step"]
    partial = client.call(PLAY, dict(replay, compare=True, through_step=step))
    require(not partial["complete"] and partial["state_digest"] == bad["difference"]["got"],
            "divergence does not reproduce")
    client.call("undo", {"expected_revision": client.revision()})
    client.save()
    fixed = client.call(PLAY, dict(replay, expected_revision=client.revision()),
                        png=out / "repaired.png")
    same_result(good, fixed)
    require((out / "repaired.png").read_bytes() == (out / (goal["id"] + ".png")).read_bytes(),
            "repair did not restore the four captures")
    changes = client.call(PLAY, {"expected_revision": client.revision(), "compare": True,
                                 "bisect": [r["run_id"] for r in (good, bad, fixed)]})
    require([(t["kind"], t["first_divergent_step"]) for t in changes["transitions"]] ==
            [("regression", step), ("repair", step)], "expected a regression and its repair")
    record(out / "repair.json", {"edit": edit, "failed": bad, "divergence": partial,
                                  "repaired": fixed, "comparison": changes})
    print(f"  {tx['label']} changed step {step}. Undo restored the replay and pixels.")


def export_game(client, out, game, first_line):
    host = {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}[platform.system()]
    for target in ("web", host):
        plan, saved = client.preview_apply("scene_export", {
            "expected_revision": client.revision(), "target": target,
        })
        require(plan["ready"] and saved["target"] == target, f"cannot export {target}: {plan}")
        directory = client.project / saved["directory"]
        for path, expected in saved["files"].items():
            require(hashlib.sha256((directory / path).read_bytes()).hexdigest() == expected,
                    f"export digest differs for {path}")
        entry = client.project / saved["entry"]
        if target == "web":
            require(entry.is_file() and any(directory.rglob("*.wasm")), "missing browser build")
        else:
            binary = entry
            if target == "macos":
                binary, = (directory / p for p in saved["files"] if "/Contents/MacOS/" in p)
            smoke = subprocess.check_output(
                [binary, "--smoke-ticks", "100", "--smoke-move", "1,0", "--smoke-interact"],
                text=True, timeout=120, cwd=out)
            require("PATINA_AUTHORED_SCENE_READY" in smoke, smoke)
            dialogue = [s for s in smoke.splitlines() if s.startswith("PATINA_DIALOGUE ")]
            require(len(dialogue) == 1 and dialogue[0].endswith(": " + first_line), smoke)
            saved["native_smoke"] = smoke
            if game == "platformer":
                # Start fresh each time. Holding Up through touchdown must
                # produce one arc and a stable landing on the starting pier.
                saved["jump"] = {}
                for tick, y in [(1, 32), (22, -41.5), (100, 32)]:
                    held = subprocess.check_output(
                        [binary, "--smoke-ticks", str(tick), "--smoke-move", "0,-1"],
                        text=True, timeout=120, cwd=out)
                    require(any(line.startswith("PATINA_AUTHORED_SCENE_READY ")
                                and f"player=-256,{y}" in line.split()
                                for line in held.splitlines()), f"jump tick {tick}: {held}")
                    saved["jump"][str(tick)] = held
        saved["first_dialogue"] = first_line
        record(out / f"export-{target}.json", saved)
        print(f"  {target} export verified at {entry}")
