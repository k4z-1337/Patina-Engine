"""Exercise the CI wrapper with short, finite stand-ins for cargo test."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest


WRAPPER = Path(__file__).with_name("report-test-failure.py")


class ReportTestFailure(unittest.TestCase):
    def invoke(self, program, *options, actions=True):
        # The outer deadline also bounds regressions in the wrapper itself.
        return subprocess.run(
            [sys.executable, str(WRAPPER), *options, sys.executable, "-u", "-c",
             textwrap.dedent(program)],
            env={**os.environ, "GITHUB_ACTIONS": "true" if actions else "false"},
            capture_output=True, text=True, encoding="utf-8", timeout=12,
        )

    def test_without_limits_preserves_output_and_status(self):
        passed = self.invoke("print('passed')")
        self.assertEqual(passed.returncode, 0, passed.stderr)
        self.assertEqual(passed.stdout, "passed\n")
        failed = self.invoke("print('test bad ... FAILED'); raise SystemExit(17)", actions=False)
        self.assertEqual(failed.returncode, 17, failed.stderr)
        self.assertEqual(failed.stdout, "test bad ... FAILED\n")

    def test_failure_annotations_are_unchanged(self):
        result = self.invoke("""
            import sys
            print('test math::adds ... FAILED')
            print('---- math::adds stdout ----')
            print('expected 100%', file=sys.stderr)
            raise SystemExit(101)
        """, "--idle-seconds", "4", "--total-seconds", "6")
        self.assertEqual(result.returncode, 101, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            "test math::adds ... FAILED",
            "---- math::adds stdout ----",
            "expected 100%",
            "::error title=Rust tests failed::test math::adds ... FAILED%0Atest math::adds ... FAILED",
            "::error title=Failed%3A math%3A%3Aadds::expected 100%25",
        ])

    def timeout_annotation(self, result, reason):
        self.assertEqual(result.returncode, 124, result.stderr)
        errors = [line for line in result.stdout.splitlines() if line.startswith("::error ")]
        self.assertEqual(len(errors), 1, result.stdout)
        self.assertTrue(errors[0].startswith("::error title=Rust tests timed out::"), errors)
        self.assertIn(reason, errors[0].lower())
        return errors[0]

    def test_idle_preserves_slow_test_outside_the_tail(self):
        result = self.invoke("""
            import time
            print('     Running tests/net.rs')
            print('test net::pending has been running for over 60 seconds')
            for i in range(15):
                print(f'completed {i}')
            print('stalled at 30%', end='')
            time.sleep(5)
        """, "--idle-seconds", "1", "--total-seconds", "8")
        annotation = self.timeout_annotation(result, "idle")
        self.assertIn("Running tests/net.rs", annotation)
        self.assertIn("test net::pending has been running for over 60 seconds", annotation)
        self.assertIn("completed 14", annotation)
        self.assertIn("stalled at 30%25", annotation)

    def test_eof_grace_preserves_late_failure_status(self):
        # Exit after the one-second deadline but inside the exit grace period.
        result = self.invoke("""
            import os, time
            print("finished output")
            os.close(1)
            os.close(2)
            time.sleep(1.2)
            os._exit(17)
        """, "--idle-seconds", "1", "--total-seconds", "8", actions=False)
        self.assertEqual(result.returncode, 17, result.stdout + result.stderr)
        self.assertEqual(result.stdout, "finished output\n")

    def test_idle_after_child_closes_output_but_keeps_running(self):
        started = time.monotonic()
        result = self.invoke("""
            import os, time
            os.close(1)
            os.close(2)
            time.sleep(6)
        """, "--idle-seconds", "1", "--total-seconds", "8")
        self.timeout_annotation(result, "idle")
        self.assertLess(time.monotonic() - started, 5, "waited for the silent child")

    def test_idle_after_child_exits_with_output_inherited_by_grandchild(self):
        # The lock proves the grandchild actually stopped, even if the wrapper
        # simply closes its end of the pipe or reaps only the group leader.
        with tempfile.NamedTemporaryFile() as probe:
            result = self.invoke(f"""
                import fcntl, os, signal, time
                if os.fork():
                    os._exit(0)
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                lock = open({probe.name!r}, 'r')
                fcntl.flock(lock, fcntl.LOCK_EX)
                print('grandchild running')
                time.sleep(6)
            """, "--idle-seconds", "1", "--total-seconds", "8")
            self.assertIn("grandchild running", self.timeout_annotation(result, "idle"))
            self.assert_grandchild_stopped(probe)

    def assert_grandchild_stopped(self, probe):
        import fcntl

        deadline = time.monotonic() + 1
        while True:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                self.assertLess(time.monotonic(), deadline, "grandchild still alive")
                time.sleep(0.01)

    def test_cancellation_stops_the_process_group(self):
        import select

        for sig, status in [(signal.SIGTERM, 143), (signal.SIGINT, 130)]:
            with self.subTest(signal=sig), tempfile.NamedTemporaryFile() as probe:
                program = textwrap.dedent(f"""
                    import fcntl, os, select, signal
                    if os.fork():
                        os.wait()
                        os._exit(0)
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                    signal.signal(signal.SIGINT, signal.SIG_IGN)
                    lock = open({probe.name!r}, 'r')
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    print('ready')
                    select.select([0], [], [], 15)
                """)
                with subprocess.Popen(
                    [sys.executable, str(WRAPPER), "--idle-seconds", "20",
                     "--total-seconds", "30", sys.executable, "-u", "-c", program],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                ) as wrapper:
                    try:
                        self.assertTrue(select.select([wrapper.stdout], [], [], 5)[0])
                        self.assertEqual(os.read(wrapper.stdout.fileno(), 64), b"ready\n")
                        wrapper.send_signal(sig)
                        self.assertEqual(wrapper.wait(timeout=6), status)
                        self.assert_grandchild_stopped(probe)
                    finally:
                        # EOF frees the fake process tree even if cancellation failed.
                        wrapper.stdin.close()
                        if wrapper.poll() is None:
                            wrapper.kill()
                            wrapper.wait(timeout=3)

    def test_progress_resets_idle_deadline(self):
        result = self.invoke("""
            import sys, time
            for i in range(8):
                print(i, end='', file=sys.stderr)
                time.sleep(0.2)
        """, "--idle-seconds", "1", "--total-seconds", "8")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout, "01234567")

    def test_progress_cannot_extend_total_deadline(self):
        result = self.invoke("""
            import time
            for i in range(25):
                print(f'progress {i}')
                time.sleep(0.2)
        """, "--idle-seconds", "3", "--total-seconds", "1")
        self.assertIn("progress", self.timeout_annotation(result, "total"))

    def test_limits_must_be_paired_positive_integers(self):
        for option, other in [("--idle-seconds", "--total-seconds"),
                              ("--total-seconds", "--idle-seconds")]:
            for value in (None, "0", "-1", "1.5"):
                with self.subTest(option=option, value=value):
                    options = [other, "2"]
                    if value is not None:
                        options.extend([option, value])
                    result = self.invoke("print('ran')", *options)
                    self.assertNotIn(result.returncode, (0, 124))
                    self.assertNotIn("ran", result.stdout)


if __name__ == "__main__":
    unittest.main()
