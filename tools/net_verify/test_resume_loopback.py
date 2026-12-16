"""Negative controls for the loopback receipt. These need no sockets."""
import unittest

from resume_loopback import BOTS, DURATION, RESTORE, check_joins, check_journal


class ResumeReceipt(unittest.TestCase):
    def setUp(self):
        self.lines = []
        # The retained window starts mid-match. Bot 1 rejoins a tick later.
        self.frames = [dict(tick=tick, events=[]) for tick in range(100, 107)]
        for bot in range(1, BOTS + 1):
            for resumed, start in [(False, 0), (True, RESTORE * 1000)]:
                self.lines.extend([
                    dict(event="soak_welcome", now_ms=start + 50, bot=bot,
                         player=bot, resumed=resumed),
                    dict(event="soak_first_state", now_ms=start + 70, bot=bot,
                         player=bot, tick=104 if resumed else 1),
                ])
            self.frames[0]["events"].append(dict(kind="input", peer=bot))
            self.frames[1]["events"].append(dict(kind="leave", peer=bot))
            join = self.frames[4 if bot == 1 else 3]
            join["events"].append(dict(kind="join", peer=bot + BOTS, player=bot))
            self.frames[5]["events"].append(dict(kind="input", peer=bot + BOTS))
            self.frames[6]["events"].append(dict(kind="leave", peer=bot + BOTS))
        self.lines.append(dict(event="soak_summary", bots_welcomed_at_end=BOTS,
                               overall={"quic": dict(resumed_same_player=BOTS,
                                                     resumed_new_player=0, rejects=0)}))

    def test_aggregate_recovery_cannot_hide_a_fresh_join(self):
        self.assertEqual(check_joins(self.lines)[0]["state_ms"], 70)
        self.lines[2]["resumed"] = False
        with self.assertRaisesRegex(RuntimeError, "lost its player"):
            check_joins(self.lines)

    def test_welcome_alone_does_not_prove_play_resumed(self):
        del self.lines[3]
        with self.assertRaisesRegex(RuntimeError, "two first states"):
            check_joins(self.lines)

    def verify(self):
        check_journal(self.frames, check_joins(self.lines),
                      dict(verified=True, ticks_verified=len(self.frames)))

    def test_verified_suffix_must_include_inputs_on_both_sides(self):
        self.verify()
        inputs = self.frames[0]["events"]
        first = inputs.pop(0)
        with self.assertRaisesRegex(RuntimeError, "pre-outage input"):
            self.verify()
        inputs.insert(0, first)
        self.frames[5]["events"].pop()
        with self.assertRaisesRegex(RuntimeError, "resumed inputs"):
            self.verify()

    def test_first_state_must_arrive_while_the_client_is_running(self):
        self.lines[3]["now_ms"] = DURATION * 1000
        with self.assertRaisesRegex(RuntimeError, "recovery after outage"):
            self.verify()

    def test_first_state_must_belong_to_its_own_rejoined_player(self):
        self.verify()  # A state on the join tick is valid.
        for tick in (103, 104.5, 106, 107):
            with self.subTest(tick=tick):
                self.lines[3]["tick"] = tick
                with self.assertRaisesRegex(RuntimeError, "player 1"):
                    self.verify()

    def test_verified_frames_cannot_skip_an_idle_outage_tick(self):
        del self.frames[2]
        with self.assertRaisesRegex(RuntimeError, "tick 102"):
            self.verify()

    def test_first_state_of_a_still_connected_player_stays_inside_the_journal(self):
        # Bot 1 is still connected when the journal ends, so no leave bounds its state.
        last = self.frames[-1]
        last["events"] = [e for e in last["events"] if e["peer"] != BOTS + 1]
        self.lines[3]["tick"] = 106
        self.verify()
        self.lines[3]["tick"] = 107
        with self.assertRaisesRegex(RuntimeError, "player 1 first state tick 107 outside resumed replay"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
