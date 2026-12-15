"""Synthetic failure injection. Never enter the execution CLI or a real namespace."""
import io
import unittest
from unittest.mock import patch, call

import netem_execution as driver
import netem_plan as plan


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
