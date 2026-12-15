"""Check the command boundary without running a workload or entering a namespace."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import netem_execution as driver
import netem_plan as plan


class ChildLauncher(unittest.TestCase):
    def run_child(self, folder, uid, euid):
        # Run the exact launcher with its usual argv. The child can only report
        # the attempted exec, and its working directory has no workload binary.
        prelude = """
import json, os, sys
uid, euid = map(int, sys.argv[1:3])
del sys.argv[1:3]
os.getuid = lambda: uid
os.geteuid = lambda: euid
def blocked_exec(path, args):
    print(json.dumps([os.getpid(), path, args]))
os.execv = blocked_exec
"""
        return subprocess.run(
            [sys.executable, "-I", "-B", "-c", prelude + plan.LAUNCH,
             str(uid), str(euid), "child.pid", "./never-run", "arg"],
            cwd=folder, capture_output=True, text=True, timeout=10, check=False,
        )

    def test_root_or_mismatched_ids_refused_before_pid_or_exec(self):
        for uid, euid in ((0, 0), (0, 1001), (1001, 0), (1001, 1002)):
            with self.subTest(uid=uid, euid=euid), tempfile.TemporaryDirectory() as folder:
                result = self.run_child(folder, uid, euid)
                self.assertFalse((Path(folder) / "child.pid").exists())
                self.assertEqual(result.stdout, "")
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stderr.strip(), "expected unprivileged child")

    def test_matching_nonzero_ids_record_child_pid_and_forward_argv(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.run_child(folder, 1001, 1001)
            self.assertEqual(result.returncode, 0, result.stderr)
            pid = int((Path(folder) / "child.pid").read_text())
            self.assertEqual(json.loads(result.stdout), [pid, "./never-run", ["./never-run", "arg"]])


class CommandBoundary(unittest.TestCase):
    def setUp(self):
        self.owned = {"patina-a": (1, 42), "patina-b": (1, 43)}
        state = patch.object(driver, "namespace_id", side_effect=self.owned.get)
        state.start()
        self.addCleanup(state.stop)

    def test_shape_cannot_read_before_validation(self):
        with patch.object(driver, "read", side_effect=AssertionError("unvalidated read")), \
                patch.object(driver, "mutate", side_effect=AssertionError("unexpected change")), \
                patch.object(plan, "validate_command", side_effect=ValueError("halt")) as guard:
            with self.assertRaisesRegex(ValueError, "halt"):
                driver.shape(self.owned, "clean", False)
            guard.assert_called_once()
            self.assertIn(list(guard.call_args.args[0]), plan.plan()["commands"])

    def test_workload_cannot_open_process_before_validation(self):
        for server in (True, False):
            with tempfile.TemporaryDirectory() as folder, \
                    patch.object(driver.subprocess, "Popen", side_effect=AssertionError("unexpected spawn")), \
                    patch.object(plan, "validate_command", side_effect=ValueError("halt")) as guard:
                with self.assertRaisesRegex(ValueError, "halt"), driver.workload(Path(folder), self.owned, server):
                    self.fail("unvalidated workload")
                guard.assert_called_once()
                self.assertIn(list(guard.call_args.args[0]), plan.plan()["commands"])

    def test_every_shaping_call_matches_the_printed_order(self):
        seen = []

        def fake_read(*args):
            seen.append(list(args))
            return '[{"kind":"noqueue"}]' if len(seen) <= 2 else '[{"kind":"netem"}]'

        def fake_mutate(command):
            seen.append(command.split())

        with patch.object(driver, "read", side_effect=fake_read), \
                patch.object(driver, "mutate", side_effect=fake_mutate):
            for index, (name, _, _) in enumerate(plan.PROFILES * plan.ROUNDS):
                driver.shape(self.owned, name, index != 0)
        self.assertEqual(seen, [cmd for cmd in plan.plan()["commands"] if cmd[2] == "tc"])

    def test_both_workload_calls_match_the_preview_in_the_private_directory(self):
        launches = [argv for argv in plan.plan()["commands"] if argv[2:5] == ["ip", "netns", "exec"]]
        for server, expected in zip((True, False), launches, strict=True):
            with tempfile.TemporaryDirectory() as folder, \
                    patch.object(driver.subprocess, "Popen", side_effect=OSError("blocked")) as popen:
                out = Path(folder)
                with self.assertRaisesRegex(OSError, "blocked"), driver.workload(out, self.owned, server):
                    self.fail("unexpected spawn")
                self.assertEqual(list(popen.call_args.args[0]), expected)
                self.assertEqual(popen.call_args.kwargs["cwd"], out)

    def test_valid_commands_cannot_be_substituted_for_other_roles(self):
        with patch.object(driver, "read", side_effect=AssertionError("unexpected query")), \
                patch.object(plan, "inspection", return_value=plan.inspection("patina-b", "pb0")):
            with self.assertRaises(ValueError):
                driver.shape(self.owned, "clean", False)
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(driver.subprocess, "Popen", side_effect=AssertionError("unexpected spawn")), \
                patch.object(plan, "workload_argv", return_value=plan.workload_argv(False)):
            with self.assertRaises(ValueError), driver.workload(Path(folder), self.owned, True):
                self.fail("wrong workload")
        with patch.object(driver.subprocess, "run", side_effect=AssertionError("unexpected mutation")):
            with self.assertRaises(ValueError):
                driver.mutate(" ".join(plan.inspection("patina-a", "pa0")))
