"""Negative controls for the loopback receipt. These need no sockets."""
import unittest

from resume_loopback import BOTS, RESTORE, check_joins, check_journal


class ResumeReceipt(unittest.TestCase):
    def setUp(self):
        self.lines = []
        self.events = []
        for bot in range(1, BOTS + 1):
            for resumed, start in [(False, 0), (True, RESTORE * 1000)]:
                self.lines.extend([
                    dict(event="soak_welcome", now_ms=start + 50, bot=bot,
                         player=bot, resumed=resumed),
                    dict(event="soak_first_state", now_ms=start + 70, bot=bot,
                         player=bot, tick=start + 1),
                ])
            self.events.extend([
                dict(kind="input", peer=bot), dict(kind="leave", peer=bot),
                dict(kind="join", peer=bot + BOTS, player=bot),
                dict(kind="input", peer=bot + BOTS),
            ])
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

    def test_verified_suffix_must_include_inputs_on_both_sides(self):
        def verify(events):
            check_journal([dict(events=events)], check_joins(self.lines),
                          dict(verified=True, ticks_verified=1))

        verify(self.events)
        with self.assertRaisesRegex(RuntimeError, "pre-outage input"):
            verify(self.events[1:])
        with self.assertRaisesRegex(RuntimeError, "resumed inputs"):
            verify(self.events[:-1])


if __name__ == "__main__":
    unittest.main()
