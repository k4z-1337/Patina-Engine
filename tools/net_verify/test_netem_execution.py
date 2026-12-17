"""Synthetic failure injection. Never enter the execution CLI or a real namespace."""
from contextlib import ExitStack
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch, call

import netem_execution as driver
import netem_plan as plan


class OperatorIdentity(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path("/synthetic/checkout")
        stack.enter_context(patch.object(driver.Path, "resolve",
                                         return_value=self.root / "tools/net_verify/netem_execution.py"))
        self.uid = stack.enter_context(patch.object(driver.os, "getuid", create=True))
        self.euid = stack.enter_context(patch.object(driver.os, "geteuid", create=True))
        self.chdir = stack.enter_context(patch.object(driver.os, "chdir",
                                                      side_effect=AssertionError("stop at chdir")))
        # Both pidfd capabilities must be present so only the identity check can refuse.
        for module, name in ((driver.os, "pidfd_open"), (driver.signal, "pidfd_send_signal"),
                             (driver, "read"), (driver.subprocess, "check_output"),
                             (driver.subprocess, "run"), (driver.subprocess, "Popen")):
            blocked = stack.enter_context(patch.object(module, name, create=True,
                                                       side_effect=AssertionError(name)))
            self.addCleanup(blocked.assert_not_called)

    def test_root_and_mismatched_ids_stop_before_chdir(self):
        for uid, euid in ((0, 0), (0, 1001), (1001, 0), (1001, 1002)):
            with self.subTest(uid=uid, euid=euid):
                self.uid.return_value, self.euid.return_value = uid, euid
                with self.assertRaisesRegex(RuntimeError, "unprivileged Linux operator"):
                    driver.run()
                self.chdir.assert_not_called()

    def test_matching_unprivileged_ids_reach_mocked_chdir(self):
        self.uid.return_value = self.euid.return_value = 1001
        with self.assertRaisesRegex(AssertionError, "stop at chdir"):
            driver.run()
        self.chdir.assert_called_once_with(self.root)


class ServiceSnapshots(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        self.pids = {"dbzfe-server": "103\n101", "clipper serve": "202"}

        def synthetic_read(*args):
            if args[0] in ("ip", "tc"):
                return ""
            self.assertEqual(args[:2], ("pgrep", "-f"))
            result = self.pids.get(args[2], 1)
            if isinstance(result, int):
                raise subprocess.CalledProcessError(result, args)
            return result

        reader = patch.object(driver, "read", side_effect=synthetic_read)
        self.read = reader.start()
        self.addCleanup(reader.stop)

    def test_both_services_are_recorded_by_pid(self):
        state = driver.snapshot(self.out, "before")
        self.read.assert_any_call("pgrep", "-f", "dbzfe-server")
        self.read.assert_any_call("pgrep", "-f", "clipper serve")
        recorded = json.loads((self.out / "before.json").read_text())
        self.assertEqual(recorded, state)
        self.assertEqual(recorded["DBZFE"], ["101", "103"])
        self.assertEqual(recorded["Clipper"], ["202"])

    def test_missing_service_stops_and_records_the_failed_snapshot(self):
        for name, pattern in (("DBZFE", "dbzfe-server"), ("Clipper", "clipper serve")):
            with self.subTest(name=name):
                original = self.pids.pop(pattern)
                with self.assertRaisesRegex(RuntimeError, f"{name} absent"):
                    driver.snapshot(self.out, name)
                recorded = json.loads((self.out / f"{name}.json").read_text())
                self.assertEqual(recorded[name], [])
                self.pids[pattern] = original

    def test_empty_output_and_query_errors_fail_closed(self):
        self.pids["dbzfe-server"] = ""
        with self.assertRaisesRegex(RuntimeError, "DBZFE absent"):
            driver.snapshot(self.out, "empty")
        self.pids["dbzfe-server"] = 2
        with self.assertRaises(subprocess.CalledProcessError):
            driver.snapshot(self.out, "failed")

    def test_replaced_pid_with_unchanged_service_count_aborts(self):
        before = driver.snapshot(self.out, "before")
        self.pids["dbzfe-server"] = "101\n104"
        after = driver.snapshot(self.out, "during")
        self.assertEqual(len(before["DBZFE"]), len(after["DBZFE"]))
        with self.assertRaisesRegex(RuntimeError, "state changed"):
            driver.check_host(before, after, {})


class Ownership(unittest.TestCase):
    def setUp(self):
        self.before = dict(namespaces=["other"], links=["eth0 UP"], addresses=["eth0 UP 192.0.2.3/24"],
                           DBZFE=["101"], Clipper=["202"])
        self.inside = dict(self.before, namespaces=["other", "patina-a", "patina-b"])
        self.ids = {"patina-a": (1, 42), "patina-b": (1, 43)}
        for name in ("mutate", "snapshot", "namespace_id", "read"):
            mock = patch.object(driver, name)
            setattr(self, name, mock.start())
            self.addCleanup(mock.stop)
        self.namespace_id.side_effect = self.ids.get

    def test_no_mutations_before_preflight(self):
        for collision in (dict(namespaces=["patina-b"]), dict(links=["pa0@if4 UP"]),
                          dict(addresses=["eth0 UP 10.99.0.2/24"])):
            self.snapshot.return_value = dict(self.before, **collision)
            with self.assertRaises(ValueError), driver.link(None):
                self.fail("collision went through")
            self.mutate.assert_not_called()

    def test_metric_between_addresses_is_metadata_and_remains_in_snapshot(self):
        rows = ["eth0 UP 192.0.2.3/24 metric 100 2001:db8::1/64 fe80::2/64",
                "eth1 DOWN", "eth2 UP 203.0.113.1/28 metric 4294967295"]
        before = dict(self.before, addresses=rows.copy())
        inside = dict(self.inside, addresses=rows.copy())
        self.snapshot.side_effect = [before, inside, before]
        with patch.object(plan, "preflight", wraps=plan.preflight) as check:
            with driver.link(None):
                self.assertEqual(before["addresses"], rows)
        self.assertEqual(check.call_args.args[2],
                         ["192.0.2.3/24", "2001:db8::1/64", "fe80::2/64", "203.0.113.1/28"])
        self.assertEqual(self.mutate.call_args_list,
                         list(map(call, plan.MODULES + plan.CREATE + plan.SETUP + plan.DELETE)))

    def test_metric_never_hides_an_overlapping_address_or_prefix(self):
        for addresses in ("192.0.2.1/24 metric 0 10.99.0.12/32",
                          "2001:db8::1/64 metric 30 10.99.1.1/16 metric 42",
                          "10.99.0.2/24 metric 100 2001:db8::1/64"):
            self.snapshot.return_value = dict(self.before, addresses=["eth0 UP " + addresses])
            with self.assertRaisesRegex(ValueError, "overlaps"), driver.link(None):
                self.fail("overlap passed preflight")
            self.mutate.assert_not_called()

    def test_malformed_address_or_metric_cannot_reach_setup(self):
        for fields in ("metric 10", "192.0.2.1", "bad/32", "192.0.2.1/24 other 1",
                       "192.0.2.1/24 metric 5 metric 10", "192.0.2.1/24 metric",
                       "192.0.2.1/24 metric 10.99.0.2/24", "192.0.2.1/24 metric 4294967296",
                       "192.0.2.1/24 metric -1", "192.0.2.1/24 metric ١"):
            self.snapshot.return_value = dict(self.before, addresses=["eth0 UP " + fields])
            with self.subTest(fields=fields), self.assertRaises(ValueError), driver.link(None):
                self.fail("incomplete or unknown address data passed preflight")
            self.mutate.assert_not_called()

    def test_changed_metric_still_fails_host_comparison(self):
        before = dict(self.before, addresses=["eth0 UP 192.0.2.1/24 metric 10"])
        inside = dict(self.inside, addresses=["eth0 UP 192.0.2.1/24 metric 20"])
        self.snapshot.side_effect = [before, inside, before]
        with self.assertRaisesRegex(RuntimeError, "state changed"), driver.link(None):
            self.fail("metric drift missed")
        self.assertEqual(self.mutate.call_args_list[-2:], list(map(call, plan.DELETE)))

    def test_partial_creation_only_releases_owned_namespace(self):
        self.snapshot.return_value = self.before

        def fail_second(cmd):
            if cmd == plan.CREATE[1]:
                raise RuntimeError("already exists")
        self.mutate.side_effect = fail_second
        with self.assertRaisesRegex(RuntimeError, "already exists"), driver.link(None):
            self.fail("link created")
        self.assertEqual(self.mutate.call_args_list[-1], call(plan.DELETE[1]))
        self.assertNotIn(call(plan.DELETE[0]), self.mutate.call_args_list)

    def test_host_or_service_drift_aborts_then_checks_teardown(self):
        for change in (dict(DBZFE=["102"]), dict(Clipper=[]), dict(links=["eth0 DOWN"])):
            self.snapshot.side_effect = [self.before, dict(self.inside, **change), self.before]
            with self.assertRaisesRegex(RuntimeError, "state changed"), driver.link(None):
                self.fail("drift ignored")
            self.assertEqual(self.mutate.call_args_list[-2:], list(map(call, plan.DELETE)))
            self.assertEqual(self.snapshot.call_args, call(None, "after_teardown"))

    def test_replaced_namespace_is_never_deleted(self):
        self.snapshot.side_effect = [self.before, self.inside, self.before]
        with self.assertRaisesRegex(RuntimeError, "replaced namespace"), driver.link(None):
            self.ids["patina-b"] = (1, 90)
        self.assertNotIn(call(plan.DELETE[0]), self.mutate.call_args_list)
        self.assertEqual(self.mutate.call_args, call(plan.DELETE[1]))

    def test_unexpected_qdisc_blocks_both_ends(self):
        self.read.side_effect = ['[{"kind":"netem"}]', '[{"kind":"other"}]']
        with self.assertRaisesRegex(RuntimeError, "unexpected qdisc"):
            driver.shape(self.ids, "outage", True)
        self.mutate.assert_not_called()

    def test_partial_line_waits_for_completion(self):
        stream = io.StringIO('{"event":"ok"}\n{"event":"par')
        events = []
        with patch.object(driver, "now", return_value=204):
            driver.drain(stream, events, 100)
        self.assertEqual(events, [dict(event="ok", observed_ms=104)])
        self.assertEqual(stream.read(), '{"event":"par')
