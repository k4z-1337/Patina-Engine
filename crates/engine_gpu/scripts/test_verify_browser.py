"""Browser-free checks for `verify_browser.py`'s page-error and `--backends` handling.

Run: python3 -B -m unittest discover -s crates/engine_gpu/scripts -b
"""

import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_browser  # noqa: E402


def console(kind, *values):
    return {
        "method": "Runtime.consoleAPICalled",
        "params": {"type": kind, "args": [{"type": "string", "value": v} for v in values]},
    }


def exception(description):
    return {
        "method": "Runtime.exceptionThrown",
        "params": {"exceptionDetails": {"text": "Uncaught", "exception": {"description": description}}},
    }


class PageErrorTests(unittest.TestCase):
    def test_uncaught_exception_fails_the_run(self):
        events = [exception("Error: injected at lean_proof.js:1")]
        self.assertEqual(verify_browser.page_errors(events), ["uncaught exception: Error: injected at lean_proof.js:1"])
        with self.assertRaisesRegex(RuntimeError, r"\[lean_proof:webgpu\]: 1 page error\(s\).*injected"):
            verify_browser.fail_on_page_errors("[lean_proof:webgpu]", events)

    def test_exception_without_an_exception_object_uses_its_text(self):
        events = [{"method": "Runtime.exceptionThrown", "params": {"exceptionDetails": {"text": "Uncaught (in promise)"}}}]
        self.assertEqual(verify_browser.page_errors(events), ["uncaught exception: Uncaught (in promise)"])

    def test_error_and_failed_assert_console_messages_fail_the_run(self):
        events = [console("error", "Wasm init error:", "boom"), console("assert", "Assertion failed")]
        self.assertEqual(
            verify_browser.page_errors(events),
            ["console.error: Wasm init error: boom", "console.assert: Assertion failed"],
        )
        with self.assertRaisesRegex(RuntimeError, r"2 page error\(s\)"):
            verify_browser.fail_on_page_errors("[debris_3d:webgl2]", events)

    def test_non_string_console_arguments_are_rendered(self):
        events = [
            {
                "method": "Runtime.consoleAPICalled",
                "params": {"type": "error", "args": [{"type": "number", "value": 7}, {"type": "object", "description": "GPUValidationError"}]},
            }
        ]
        self.assertEqual(verify_browser.page_errors(events), ["console.error: 7 GPUValidationError"])

    def test_other_console_levels_and_events_pass(self):
        events = [
            console("log", "ready"),
            console("info", "adapter"),
            console("warning", "slow frame"),
            console("debug", "x"),
            {"method": "Page.loadEventFired", "params": {}},
            {"method": "Runtime.executionContextCreated", "params": {"context": {}}},
        ]
        self.assertEqual(verify_browser.page_errors(events), [])
        verify_browser.fail_on_page_errors("[lean_proof:webgl2]", events)


class BackendArgumentTests(unittest.TestCase):
    def test_known_backends_parse_in_order(self):
        self.assertEqual(verify_browser.parse_backends("webgpu,webgl2"), ["webgpu", "webgl2"])
        self.assertEqual(verify_browser.parse_backends(" webgl2 "), ["webgl2"])

    def test_empty_unknown_and_repeated_backends_are_rejected(self):
        for raw in ("", " ", ",", " , "):
            with self.assertRaisesRegex(ValueError, "names no backend"):
                verify_browser.parse_backends(raw)
        with self.assertRaisesRegex(ValueError, r"unknown backend\(s\) \['gl'\]"):
            verify_browser.parse_backends("webgpu,gl")
        with self.assertRaisesRegex(ValueError, "names a backend twice"):
            verify_browser.parse_backends("webgpu,webgpu")

    def test_main_exits_nonzero_on_an_empty_backend_list_before_launching_a_browser(self):
        for raw in ("", "webgl"):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as exit_info:
                verify_browser.main(["/nonexistent-bundle", "--backends", raw])
            self.assertEqual(exit_info.exception.code, 2)
            self.assertIn("--backends", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
