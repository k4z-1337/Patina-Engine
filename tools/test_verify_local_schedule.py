"""Prove local build scheduling with short child processes and recorded commands."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import verify_local as gate


CHILD = r"""
import json, os, sys, time
from pathlib import Path

root = Path(__file__).parent
name, mode, literal = sys.argv[1:]
deadline = time.monotonic() + 5

def mark(event):
    with (root / "events").open("a") as f:
        f.write(name + event + "\n")

def wait_for(event):
    while event not in (root / "events").read_text().splitlines():
        if time.monotonic() >= deadline:
            raise SystemExit(91)
        time.sleep(0.01)

mark("+")
print(json.dumps([name, literal, os.environ["RUSTFLAGS"], int(os.environ["CARGO_BUILD_JOBS"])]),
      flush=True)
if mode == "parallel" and name in ("a", "b"):
    wait_for("b+" if name == "a" else "a+")
elif name == "red":
    wait_for("peer+")
    raise SystemExit(23)
elif name == "peer":
    # The other lane fails first. Allow cancellation or a bounded clean drain.
    wait_for("red+")
    while time.monotonic() < deadline:
        if any(s["status"] == "failed" for s in json.loads((root / "report.json").read_text())["steps"]):
            break
        time.sleep(0.02)
    else:
        raise SystemExit(92)  # Publication timeout must not look like a clean drain.
mark("-")
"""


class GateOverlap(unittest.TestCase):
    def prepare(self, jobs, mode):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with (patch.object(gate, "TARGET", Path(tmp.name)),
              patch.object(gate, "tree", return_value="a" * 40),
              patch.dict(os.environ, CARGO_BUILD_JOBS=str(jobs))):
            self.g = gate.Gate()
        self.root = self.g.output
        self.mode = mode
        self.script = self.root / "lane helper.py"
        self.script.write_text(CHILD)

    def argv(self, name):
        return (sys.executable, "-I", "-B", str(self.script), name, self.mode, "literal $PWD")

    def events(self):
        return (self.root / "events").read_text().splitlines()

    def rows(self):
        rows = json.loads((self.root / "report.json").read_text())["steps"]
        self.assertNotIn("running", [r["status"] for r in rows])
        self.assertEqual(len({r["log"] for r in rows}), len(rows))
        return rows

    def success(self, jobs):
        left = (self.argv("a"), self.argv("aa"))
        right = (self.argv("b"), self.argv("bb"))
        self.g.overlap(left, right, RUSTFLAGS="-D warnings")
        rows = self.rows()
        self.assertCountEqual([tuple(shlex.split(r["command"])) for r in rows], left + right)
        limits = {}
        for row in rows:
            args = shlex.split(row["command"])
            self.assertEqual((row["status"], row["exit_code"]), ("passed", 0))
            name, literal, flags, count = json.loads((self.root / row["log"]).read_text())
            self.assertEqual((name, literal, flags), (args[-3], args[-1], "-D warnings"))
            self.assertGreater(count, 0)
            if jobs < 4:
                self.assertNotIn("lane", row)
                self.assertEqual(count, jobs)
            else:
                self.assertEqual(row["argv"], args)
                self.assertEqual(row["lane"], "native" if name.startswith("a") else "web")
                self.assertEqual(row["env_delta"], {"RUSTFLAGS": flags, "CARGO_BUILD_JOBS": str(count)})
            limits[name] = count
        self.assertEqual(self.g.env["CARGO_BUILD_JOBS"], str(jobs))
        self.assertNotIn("RUSTFLAGS", self.g.env)
        events = self.events()
        if jobs < 4:
            self.assertEqual(events, ["a+", "a-", "aa+", "aa-", "b+", "b-", "bb+", "bb-"])
        for side in ("a", "b"):
            self.assertEqual([e for e in events if e.startswith(side)],
                             [side + "+", side + "-", side * 2 + "+", side * 2 + "-"])
        active = set()
        for event in events:
            if event.endswith("+"):
                active.add(event[:-1])
                self.assertLessEqual(sum(limits[name] for name in active), jobs)
            else:
                active.remove(event[:-1])
        self.assertFalse(active)

    def test_odd_budget_stays_within_the_job_limit(self):
        self.prepare(5, "parallel")
        self.success(5)

    def test_two_streams_share_budget_and_join(self):
        self.prepare(4, "parallel")
        self.success(4)

    def test_one_job_is_serial(self):
        self.prepare(1, "serial")
        self.success(1)

    def test_two_and_three_jobs_still_run_serially(self):
        for jobs in (2, 3):
            with self.subTest(jobs=jobs):
                self.prepare(jobs, "serial")
                self.success(jobs)

    def test_failure_stops_queued_steps_and_consumers(self):
        self.prepare(4, "failure")
        with self.assertRaises((subprocess.CalledProcessError, RuntimeError)):
            self.g.overlap((self.argv("red"), self.argv("queued-left")),
                           (self.argv("peer"), self.argv("queued-right")), RUSTFLAGS="-D warnings")
            self.g.run(*self.argv("consumer"), RUSTFLAGS="-D warnings")
        self.assertCountEqual([e for e in self.events() if e.endswith("+")], ["red+", "peer+"])
        rows = {shlex.split(r["command"])[-3]: r for r in self.rows()}
        self.assertEqual((rows["red"]["status"], rows["red"]["exit_code"]), ("failed", 23))
        peer = rows["peer"]
        self.assertIn((peer["status"], peer["exit_code"]),
                      (("passed", 0), ("cancelled", 0), ("cancelled", -signal.SIGKILL)))
        if peer["exit_code"] == 0:
            self.assertIn("peer-", self.events())

    def test_pressure_is_optional_and_cannot_excuse_a_failed_step(self):
        self.prepare(4, "pressure")
        for data, result in (
            ("some avg10=0.07 total=4294967299\nfull avg10=0.05 total=7\n", 4294967299),
            ("full avg10=1 total=99\n", None),
            ("some avg10=0.25 total=?\nfull avg10=2 total=6", None),
        ):
            with patch.object(Path, "read_text", return_value=data):
                self.assertEqual(gate.cpu_pressure_us(), result)
        with patch.object(Path, "read_text", side_effect=PermissionError):
            self.assertIsNone(gate.cpu_pressure_us())
        with patch.object(gate, "cpu_pressure_us", side_effect=[100, 5100, None, None]):
            with self.assertRaises(subprocess.CalledProcessError):
                self.g.run(sys.executable, "-I", "-B", "-c", "raise SystemExit(5)")
            self.g.run(sys.executable, "-I", "-B", "-c", "pass")
        bad, good = self.rows()
        self.assertEqual((bad["status"], bad["cpu_pressure_us"]), ("failed", 5000))
        self.assertNotIn("cpu_pressure_us", good)
        self.assertEqual(good["status"], "passed")
        self.assertEqual(gate.gpu.prior_red_runs(self.root.parent, self.g.report["tree"]),
                         [{"run": self.root.name, "steps": [bad["log"]]}])

    def test_prior_failures_without_a_failed_command_stay_visible(self):
        self.prepare(4, "errors")
        self.assertEqual(self.g.report["gate_pid"], os.getpid())
        for steps, logs in (([], ["report.json"]),
                            ([{"status": "cancelled", "log": "001.log"}], ["001.log"])):
            self.g.report.update(steps=steps, status="failed")
            self.g.save()
            self.assertEqual(gate.gpu.prior_red_runs(self.root.parent, self.g.report["tree"]),
                             [{"run": self.root.name, "steps": logs}])

    def test_simultaneous_failure_retains_the_peers_exit_code(self):
        self.prepare(5, "errors")
        with self.assertRaises(gate.asyncio.CancelledError):
            with self.g._record(("other",), {}, lane="native") as (row, _):
                row["exit_code"] = 31
                raise gate.asyncio.CancelledError()
        self.assertEqual(self.rows()[0]["status"], "failed")

    def test_disk_or_spawn_error_closes_every_started_row(self):
        self.prepare(4, "errors")
        with patch.object(gate.os, "statvfs", return_value=os.statvfs_result(
                (4096, 4096, 100, 9, 9, 0, 0, 0, 0, 255))):
            with self.assertRaisesRegex(RuntimeError, "90%"):
                self.g.overlap((self.argv("left"),), (self.argv("right"),))
        self.assertFalse((self.root / "events").exists())
        with self.assertRaisesRegex(RuntimeError, "missing-build-command"):
            self.g.overlap((self.argv("left"),), (("missing-build-command",),))
        self.assertTrue(all(row["status"] != "passed" for row in self.rows()))

    def test_failure_or_interruption_stops_both_process_groups(self):
        # Each child starts a grandchild holding a file lock. A lock that
        # remains held after cancellation means work escaped the gate.
        import fcntl
        import time

        self.prepare(4, "interrupt")
        child = self.root / "child.py"
        child.write_text(r"""
import fcntl, os, signal, subprocess, sys, time
from pathlib import Path
root, role, mode = Path(__file__).parent, sys.argv[1], sys.argv[2]
if role.endswith("-lock"):
    with (root / role).open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (root / (role + "-ready")).touch()
        end = time.monotonic() + 30
        while root.exists() and time.monotonic() < end:
            time.sleep(0.05)
else:
    worker = subprocess.Popen([sys.executable, "-I", "-B", __file__, role + "-lock", mode])
    end = time.monotonic() + 5
    while len(list(root.glob("*-lock-ready"))) != 2:
        if time.monotonic() > end:
            os._exit(91)
        time.sleep(0.01)
    if mode == "fail" and role == "native":
        os._exit(23)
    if mode == "prior-kill" and role == "native":
        os.kill(os.getpid(), signal.SIGKILL)
    worker.wait()
""")
        driver = self.root / "driver.py"
        driver.write_text(r"""
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import verify_local as gate
gate.TARGET = Path(__file__).parent
gate.tree = lambda: "interrupt"
def command(role):
    return ((sys.executable, "-I", "-B", sys.argv[2], role, sys.argv[3]),)
run = gate.Gate()
run.env["CARGO_BUILD_JOBS"] = "4"
if sys.argv[3] == "prior-kill":
    # Cancel this private driver exactly when the kernel reports an independently
    # killed leader. Leave it waitable for the real cleanup and attribution path.
    waitid = gate.os.waitid
    def interrupt(kind, pid, options):
        status = waitid(kind, pid, options)
        if (status and options & gate.os.WNOWAIT and status.si_code == gate.os.CLD_KILLED
                and status.si_status == gate.signal.SIGKILL):
            gate.os.waitid = waitid
            (gate.TARGET / "waitable-kill").touch()
            gate.os.kill(gate.os.getpid(), gate.signal.SIGTERM)
            raise gate.asyncio.CancelledError()
        return status
    gate.os.waitid = interrupt
run.overlap(command("native"), command("web"))
""")
        for mode in ("fail", "interrupt", "prior-kill"):
            for ready in self.root.glob("*-lock-ready"):
                ready.unlink()
            runs = self.root / "local-gate"
            before = set(runs.glob("*/report.json"))
            cmd = [sys.executable, "-I", "-B", driver, Path(gate.__file__).parent, child, mode]
            with (self.root / f"{mode}.log").open("w+b") as out:
                process = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
                try:
                    end = time.monotonic() + 5
                    while (len(list(self.root.glob("*-lock-ready"))) < 2 and
                           time.monotonic() < end and process.poll() is None):
                        time.sleep(0.01)
                    if mode == "interrupt":
                        process.terminate()
                    process.wait(timeout=5)
                except BaseException:
                    process.kill()
                    process.wait(timeout=2)
                    raise
                out.seek(0)
                log = out.read()
                self.assertNotEqual(process.returncode, 0, log)
                self.assertEqual(len(list(self.root.glob("*-lock-ready"))), 2, log)
            latest, = set(runs.glob("*/report.json")) - before
            rows = json.loads(latest.read_text())["steps"]
            self.assertEqual(len(rows), 2)
            result = {r["lane"]: (r["status"], r["exit_code"], r.get("cancel_requested")) for r in rows}
            stopped = ("cancelled", -signal.SIGKILL, True)
            self.assertEqual(result["web"], stopped, log)
            if mode == "prior-kill":
                self.assertTrue((self.root / "waitable-kill").is_file(), log)
                self.assertEqual(result["native"], ("failed", -signal.SIGKILL, False), log)
            else:
                expected = ("failed", 23, None) if mode == "fail" else stopped
                self.assertEqual(result["native"], expected, log)
            for role in ("native", "web"):
                with (self.root / f"{role}-lock").open() as lock:
                    end = time.monotonic() + 2
                    while True:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            if time.monotonic() >= end:
                                self.fail(f"{role} grandchild still running after {mode}")
                            time.sleep(0.01)


class WasmBuildGroups(unittest.TestCase):
    @staticmethod
    def metadata(*targets):
        return {"packages": [{"name": "engine", "targets": list(targets)}]}

    def test_exact_ordered_features_only(self):
        def example(name, *features):
            return {"kind": ["example"], "name": name, "required-features": list(features)}

        data = self.metadata(
            {"kind": ["lib"], "name": "engine"},
            {"kind": ["test"], "name": "sprite_masks"},
            {"kind": ["example"], "name": "clear"},
            example("first_light_3d", "mesh3d"),
            example("oblique_world2d", "render", "input"),
            example("reverse", "input", "render"),
            example("simple", "render"),
            example("sprite_masks", "render", "input"),
            example("sprites"),
        )
        data["packages"].insert(0, {
            "name": "engine_editor",
            "targets": [example("clear", "mesh3d"), example("unrelated")],
        })
        prefix = ("cargo", "build", "--locked", "--package", "engine",
                  "--target", "wasm32-unknown-unknown", "--profile", "wasm-release")
        examples, actual = gate.wasm_plan(data)
        self.assertEqual(list(examples), sorted(examples))
        self.assertEqual(examples["clear"], [])
        self.assertEqual(examples["reverse"], ["input", "render"])
        self.assertEqual(examples["first_light_3d"], ["mesh3d"])
        self.assertNotIn("unrelated", examples)
        self.assertIsInstance(actual, list)
        self.assertCountEqual(actual, [
            prefix + ("--example", "clear", "--example", "sprites"),
            prefix + ("--example", "oblique_world2d", "--example", "sprite_masks",
                      "--features", "render,input"),
        ])

    def test_invalid_metadata_never_yields_a_partial_plan(self):
        good = {"kind": ["example"], "name": "clear"}
        engine = self.metadata(good)["packages"][0]
        for data in (
            {}, {"packages": {}}, {"packages": [{"name": "other", "targets": [good]}]},
            {"packages": [engine, engine]}, {"packages": [{"name": "engine"}]},
            {"packages": [{"name": "engine", "targets": {}}]},
            self.metadata({"kind": ["lib"], "name": "engine"}),
            self.metadata(good, good),
            self.metadata(good, {**good, "required-features": ["render"]}),
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                gate.wasm_plan(data)
        for invalid in (
            {"name": "missing_kind"}, {"kind": "example"}, {"kind": ["example", 1]},
            {"kind": ["example"]}, {"kind": ["example"], "name": ""},
            {"kind": ["example"], "name": 2},
            *({"kind": ["example"], "name": "bad", "required-features": value}
              for value in (None, "render", ["render", 42])),
        ):
            with self.subTest(target=invalid), self.assertRaises(ValueError):
                gate.wasm_plan(self.metadata(good, invalid))


class Schedule(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(gate, "TARGET", directory))
        self.enterContext(patch.object(gate, "tree", return_value="test-tree"))
        self.enterContext(patch.object(gate.shutil, "which", return_value=sys.executable))
        self.g = gate.Gate()
        self.work = directory / "work"
        self.work.mkdir()

    def test_metadata_warnings_do_not_pollute_json(self):
        data = WasmBuildGroups.metadata(*({"kind": ["example"], "name": name} for name in ("a", "b")))

        data["target_directory"] = str(gate.TARGET)

        def cargo(argv, **options):
            self.assertEqual(argv, ("cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"))
            options["stderr"].write(b"warning: message from cargo\n")
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(data).encode())

        with patch.object(subprocess, "run", side_effect=cargo):
            self.assertEqual(list(self.g._wasm_groups()), gate.wasm_plan(data)[1])
        row, = self.g.report["steps"]
        self.assertEqual(row["example_features"], {"a": [], "b": []})
        self.assertEqual(row["target_directory"], str(gate.TARGET))
        self.assertIn("warning", (self.g.output / "001.log").read_text())

    def test_metadata_refuses_an_unexpected_target_before_prebuild(self):
        data = WasmBuildGroups.metadata({"kind": ["example"], "name": "demo"})
        for value in (None, str(self.work), 0):
            data["target_directory"] = value
            response = subprocess.CompletedProcess([], 0, stdout=json.dumps(data).encode())
            with (self.subTest(value=value), patch.object(subprocess, "run", return_value=response),
                  self.assertRaisesRegex(ValueError, "Expected one Cargo target")):
                self.g._wasm_groups()
            row = self.g.report["steps"][-1]
            self.assertEqual(row["status"], "failed")
            self.assertNotIn("groups", row)

    def test_metadata_records_only_the_three_available_warm_windows(self):
        self.g.env["CARGO_BUILD_JOBS"] = "8"
        for count in (0, 1, 4):
            targets = [{"kind": ["example"], "name": "solo"}]
            targets.extend({"kind": ["example"], "name": f"{name}{i}", "required-features": [f"f{i}"]}
                           for i in range(count) for name in ("a", "b"))
            data = WasmBuildGroups.metadata(*targets)
            data["target_directory"] = str(gate.TARGET)
            response = subprocess.CompletedProcess([], 0, stdout=json.dumps(data).encode())
            with (self.subTest(count=count), patch.object(subprocess, "run", return_value=response),
                  patch.object(self.g, "run"), patch.object(self.g, "overlap") as overlap):
                self.g.linux()
                row = self.g.report["steps"][-1]
                self.assertEqual(set(row["example_features"]), {t["name"] for t in targets})
                web = [list(cmd) for call in overlap.call_args_list for cmd in call.args[1]]
                self.assertEqual(web.pop(), shlex.split(gate.SIZE_REPORT))
                self.assertEqual(len(web), min(3, count))
                self.assertEqual(len({tuple(cmd) for cmd in web}), len(web))
                self.assertEqual(web, [list(cmd) for cmd in gate.wasm_plan(data)[1][:3]])
                self.assertEqual(row["groups"], web)

    def schedule(self, jobs):
        self.g.env["CARGO_BUILD_JOBS"] = str(jobs)
        calls, windows = [], []
        groups = [("cargo", "build", "warm", str(i)) for i in range(3)]
        export = self.work / "path"
        export.write_text(str(self.work / "game"))

        def run(*argv, **env):
            calls.append((tuple(map(str, argv)), env))
            return export

        def overlap(native, web, **env):
            windows.append((len(calls), native, web))
            for cmd in (*native, *web):
                run(*cmd, **env)

        with (patch.object(self.g, "run", side_effect=run),
              patch.object(self.g, "overlap", side_effect=overlap),
              patch.object(self.g, "_wasm_groups", return_value=iter(groups)) as plan):
            self.g.linux()
            self.g.frames(self.work)
            self.g.bundle(self.work)
        self.assertEqual(plan.call_count, int(jobs >= 4))
        return calls, windows

    def test_linux_keeps_hosted_commands_and_isolates_deadlines(self):
        # Both schedules share declarations. Check them against an independent
        # source to catch a command or flag dropped from both at once.
        import yaml

        workflow = yaml.safe_load((gate.ROOT / ".github/workflows/ci.yml").read_text())
        hosted = []
        for step in workflow["jobs"]["check-and-test"]["steps"]:
            for raw in step.get("run", "").splitlines():
                line = raw.strip()
                if line.startswith(("python3 ", "cargo ", "node --test ",
                                    "tools/check_destruction_off.sh", ".github/scripts/check-")):
                    hosted.append(tuple(shlex.split(line)))
            if hosted and "size-report" in hosted[-1]:
                break
        self.assertIn("size-report", hosted[-1])
        local = {"tools/test_verify_local_gpu_parity.py", "tools/test_verify_local_schedule.py"}
        for jobs in (1, 2, 3, 4, 8):
            with self.subTest(jobs=jobs):
                calls, windows = self.schedule(jobs)
                commands, extras = [], []
                for argv, env in calls[2:]:
                    if "tools/distribution" in argv:
                        break
                    self.assertEqual(env, {"RUSTFLAGS": "-D warnings"})
                    extras.extend(local.intersection(argv))
                    if "warm" not in argv and (not local.intersection(argv) or argv in hosted):
                        commands.append(argv)
                self.assertCountEqual(extras, local)
                self.assertEqual(commands, hosted)
                for _, native, web in windows:
                    for cmd in (*native, *web):
                        if "test" in cmd:
                            self.assertNotIn("--workspace", cmd)
                            self.assertFalse({"engine_net", "engine_platform"}.intersection(cmd), cmd)
                        self.assertFalse({"xvfb-run", "node", "python3"}.intersection(cmd), cmd)

    def test_low_job_counts_keep_the_original_release_interleaving(self):
        serial, _ = self.schedule(1)
        profile = next(i for i, (cmd, _) in enumerate(serial) if "--profile-frames" in cmd and "--release" in cmd)
        self.assertEqual([cmd[1] for cmd, _ in serial[profile - 1:profile + 2]], ["build", "run", "build"])
        self.assertIn("authored_scene", serial[profile - 1][0])
        self.assertIn("patina-mcp", serial[profile + 1][0])
        start = next(i for i, (cmd, _) in enumerate(serial) if cmd[-2:] == ("--workspace", "--bins"))
        players = [(cmd[1], cmd[cmd.index("--example") + 1]) for cmd, _ in serial[start + 1:start + 8]]
        expected = [("build", "overworld")]
        for suffix in ("", "_dynamics", "_destruction"):
            expected.extend((action, "authored_scene" + suffix) for action in ("build", "run"))
        self.assertEqual(players, expected)
        for jobs in (2, 3):
            with self.subTest(jobs=jobs):
                self.assertEqual(self.schedule(jobs)[0], serial)

    def test_parallel_schedule_keeps_all_checks_flags_and_joins(self):
        serial, _ = self.schedule(1)
        parallel, windows = self.schedule(8)
        self.assertEqual(len(windows), 6)
        original = [(argv, env) for argv, env in parallel if "warm" not in argv]
        self.assertCountEqual(original, serial)
        self.assertEqual(len(parallel), len(serial) + 3)
        for index, (offset, native, web) in enumerate(windows[:3]):
            self.assertEqual(web, (("cargo", "build", "warm", str(index)),))
            for cmd in native:
                self.assertNotIn("test", cmd)
                self.assertNotIn("node", cmd)
            self.assertEqual(parallel[offset][1], {"RUSTFLAGS": "-D warnings"})
        _, tail, report = windows[3]
        self.assertEqual(report, (["cargo", "run", "-p", "xtask", "--", "size-report", "--release"],))
        self.assertTrue(all("engine_net" not in cmd for cmd in tail))
        for offset, native, web in windows[4:]:
            self.assertTrue(all(cmd[:2] == ("cargo", "build") for cmd in native))
            self.assertTrue(all("web-build" in cmd for cmd in web))
            for _, env in parallel[offset:offset + len(native) + len(web)]:
                self.assertFalse(env)
        profile, release = windows[4:]
        self.assertIn("--profile-frames", profile[2][0])
        self.assertEqual((len(release[1]), len(release[2])), (4, 3))
        self.assertTrue(all("--profile-frames" not in cmd for cmd in release[2]))
        self.assertIn("tools/distribution/authored_smoke.py", parallel[release[0] + 7][0])

    def test_crossing_and_bundle_failures_block_consumers(self):
        for action in (self.g.frames, self.g.bundle):
            with (self.subTest(action=action.__name__), patch.object(self.g, "run") as run,
                  patch.object(self.g, "overlap", side_effect=RuntimeError("build failed"))):
                self.g.env["CARGO_BUILD_JOBS"] = "8"
                with self.assertRaisesRegex(RuntimeError, "build failed"):
                    action(self.work)
                for call in run.call_args_list:
                    self.assertFalse({"tools/export_verify/build_scenes.py", "tools/distribution/bundle.py",
                                      "tools/distribution/authored_smoke.py"}.intersection(call.args))


if __name__ == "__main__":
    unittest.main()
