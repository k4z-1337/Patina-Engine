"""Deterministic controls for the optional Linux affinity step."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

if __package__:
    from . import quic_cost
else:
    import quic_cost


class PinWorkers(unittest.TestCase):
    def pin(self, times, names):
        tasks = [Path(str(tid)) for tid in range(1, 5)]
        with (patch.object(quic_cost.time, "monotonic", side_effect=times),
              patch.object(quic_cost.time, "sleep"),
              patch.object(Path, "iterdir", return_value=tasks),
              patch.object(Path, "read_text", side_effect=names),
              patch.object(quic_cost.os, "sched_setaffinity", create=True) as apply):
            quic_cost.pin_workers(SimpleNamespace(pid=1), [3, 4, 5], 0.08)
            return apply.call_args_list

    def test_new_thread_inherits_parent_name_until_renamed(self):
        partial = ["test", "poll", "patina-quic-ser", "poll"]
        ready = [*partial[:3], "patina-quic-cli"]
        calls = self.pin([0.01, 0.02, 0.03], partial + ready)
        self.assertCountEqual(calls, [call(1, {3}), call(2, {3}), call(3, {4}), call(4, {5})])

    def test_late_assignment_cannot_count_as_pinned(self):
        with self.assertRaisesRegex(RuntimeError, "before warmup"):
            self.pin([0.01, 0.09], ["test", "poll", "patina-quic-ser", "patina-quic-cli"])
