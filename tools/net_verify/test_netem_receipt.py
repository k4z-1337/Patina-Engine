"""Synthetic three-hour captures. These tests never open sockets or run a soak."""
import unittest

if __package__:
    from .netem_receipt import summarize
else:
    from netem_receipt import summarize


def capture():
    cuts = [3_000_000, 6_600_000, 10_200_000]
    outages = [dict(start_ms=t, restore_start_ms=t + 15_000, restore_end_ms=t + 15_100)
               for t in cuts]
    events = []
    for epoch, origin in enumerate([0] + [o["restore_start_ms"] for o in outages]):
        for bot in range(1, 13):
            # Connect attempts can start during the outage. The bot clock starts
            # 300 ms later than the driver's clock.
            started = origin - 3000 if epoch else 0
            welcome = origin + 2000 + bot
            for name, observed in (("soak_welcome", welcome),
                                   ("soak_transport", welcome + (20 if bot % 2 == 0 else 81)),
                                   ("soak_first_state", welcome + 80)):
                now = observed - 300
                row = dict(event=name, bot=bot, player=1000 + bot, observed_ms=observed,
                           now_ms=now, transport="quic", connect_started_ms=started,
                           since_connect_ms=now - started, negotiated_group=None,
                           datagrams_sent=None, datagrams_received=None)
                if name == "soak_welcome":
                    row["resumed"] = epoch > 0
                elif name == "soak_first_state":
                    row["tick"] = 100 + epoch * 200_000
                else:
                    row.update(negotiated_group="X25519MLKEM768", datagrams_sent=4,
                               datagrams_received=2)
                events.append(row)
        events.append(dict(event="soak_interval", observed_ms=origin + 60_000))
    events.sort(key=lambda e: e["observed_ms"])
    counts = dict(welcomes=48, resumed_same_player=36, resumed_new_player=0, rejects=0,
                  disconnects={"timeout": 40})
    events.append(dict(event="soak_summary", observed_ms=10_800_300, duration_secs=10_800,
                       quic_bots=12, ws_bots=0, bots_welcomed_at_end=12,
                       overall=dict(quic=counts)))
    return events, outages


def record(events, name, epoch, bot):
    return [e for e in events if e["event"] == name and e["bot"] == bot][epoch]


class NetemReceipt(unittest.TestCase):
    def test_all_48_connections_have_independent_proof_and_supervisor_times(self):
        events, outages = capture()
        result = summarize(events, outages)
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(len(result["initial"]), 12)
        self.assertEqual(len(result["outages"]), 3)
        for cycle in result["outages"]:
            self.assertEqual(len(cycle["bots"]), 12)
            for bot, row in enumerate(cycle["bots"], 1):
                self.assertEqual((row["bot"], row["player"]), (bot, 1000 + bot))
                self.assertEqual((row["welcome_ms"], row["state_ms"]), (2000 + bot, 2080 + bot))
                self.assertEqual(row["negotiated_group"], "X25519MLKEM768")
                self.assertEqual((row["datagrams_sent"], row["datagrams_received"]), (4, 2))

    def test_ten_seconds_inclusive_then_late_even_if_restore_finished_later(self):
        events, outages = capture()
        state = record(events, "soak_first_state", 3, 12)
        state["observed_ms"] = outages[2]["restore_start_ms"] + 10_000
        self.assertTrue(summarize(events, outages)["ok"])
        state["observed_ms"] += 1
        result = summarize(events, outages)
        self.assertFalse(result["ok"])
        self.assertEqual(result["outages"][2]["bots"][11]["state_ms"], 10_001)
        self.assertTrue(any("state_ms" in e and "bot 12" in e for e in result["errors"]))

    def test_no_early_welcome_or_missing_state_hidden_by_later_cycles(self):
        events, outages = capture()
        record(events, "soak_welcome", 1, 1)["observed_ms"] = outages[0]["restore_start_ms"] - 1
        events.remove(record(events, "soak_first_state", 2, 7))
        result = summarize(events, outages)
        self.assertFalse(result["ok"])
        self.assertTrue(any("before restoration" in e for e in result["errors"]))
        self.assertTrue(any("missing soak_first_state" in e for e in result["errors"]))
        self.assertEqual(result["outages"][0]["bots"][0]["welcome_ms"], -1)
        self.assertIsNone(result["outages"][1]["bots"][6]["state_ms"])
        self.assertEqual(result["outages"][2]["bots"][6]["state_ms"], 2087)

    def test_transport_evidence_must_be_per_attempt_hybrid_and_bidirectional(self):
        for change in ("absent", "duplicate", "other_attempt", "fallback", "tx", "rx"):
            with self.subTest(change=change):
                events, outages = capture()
                proof = record(events, "soak_transport", 0 if change == "absent" else 2, 5)
                if change == "absent":
                    events.remove(proof)
                elif change == "duplicate":
                    events.insert(events.index(proof), proof.copy())
                elif change == "other_attempt":
                    proof["connect_started_ms"] -= 1
                    proof["since_connect_ms"] += 1
                elif change == "fallback":
                    proof["negotiated_group"] = "X25519"
                else:
                    proof["datagrams_sent" if change == "tx" else "datagrams_received"] = 0
                self.assertFalse(summarize(events, outages)["ok"])

    def test_aggregate_success_does_not_hide_wrong_players_sessions_or_stale_ticks(self):
        for name, field, value in [
            ("soak_welcome", "resumed", False), ("soak_welcome", "player", 1012),
            ("soak_first_state", "tick", 200_100), ("soak_first_state", "player", 900),
            ("soak_first_state", "transport", "ws"), ("soak_transport", "player", 777),
            ("soak_transport", "since_connect_ms", None),
        ]:
            with self.subTest(name=name, field=field):
                events, outages = capture()
                record(events, name, 2, 9)[field] = value
                self.assertFalse(summarize(events, outages)["ok"])
        events, outages = capture()
        for event in events:
            if event.get("bot") == 2:
                event["player"] = 1001
        self.assertFalse(summarize(events, outages)["ok"])

    def test_extra_reconnect_and_missing_or_inconsistent_summary_fail(self):
        events, outages = capture()
        welcome = record(events, "soak_welcome", 3, 3)
        events.insert(events.index(welcome), welcome.copy())
        self.assertFalse(summarize(events, outages)["ok"])
        events, outages = capture()
        self.assertFalse(summarize(events[:-1], outages)["ok"])
        for key in ("welcomes", "resumed_same_player", "resumed_new_player", "rejects"):
            with self.subTest(key=key):
                events, outages = capture()
                events[-1]["overall"]["quic"][key] += 1
                self.assertFalse(summarize(events, outages)["ok"])

    def test_short_overlapping_or_missing_outages_fail(self):
        events, outages = capture()
        self.assertFalse(summarize(events, outages[:2])["ok"])
        self.assertFalse(summarize(events, [outages[0], *outages[:2]])["ok"])
        outages[1]["start_ms"] += 101
        self.assertFalse(summarize(events, outages)["ok"])


if __name__ == "__main__":
    unittest.main()
