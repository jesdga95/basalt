from __future__ import annotations

import unittest

from serve.tests import test_parallel


class SessionAffinity(test_parallel.PickSlot):
    """A session header keeps a conversation in its own slot, so the next turn continues the K/V already there."""

    def test_subagent_spares_parent_when_an_older_session_holds_spare_slots(self):
        e = self.engine(4)
        for i, owner in enumerate(("old", "old", "live", "live")):
            e.claim_slot(i, owner)
        e.slot_used = [1, 2, 3, 4]
        e.slot_held = [16000, 16000, 200000, 150000]
        e.slot_busy[3] = True
        meet = [0, 0, 7000, 7000]
        self.assertEqual(e.pick_slot(meet, 30000, "live"), 0)
        self.assertEqual(e.slot_owner[0], "old")  # selection is read-only
        self.assertEqual(e.pick_slot(meet, 30000, "live", turns={2}), 2)
        self.assertEqual(e.pick_slot(meet, 30000, "live", prefer=2), 2)
        self.assertIsNone(e.pick_slot(meet, 30000, "live", pin_session=True))
        self.assertEqual(e.pick_slot([0, 0, 20000, 7000], 30000, "live"), 2)
        e.slot_held[0:2] = [210000, 210000]
        self.assertEqual(e.pick_slot(meet, 30000, "live"), 2)
        e.slot_held[0:2] = [16000, 16000]
        e.slot_busy[3] = False
        self.assertEqual(e.pick_slot(meet, 30000, "live"), 2)
        e.slot_busy[3] = True
        e.slot_busy[1] = True
        self.assertEqual(e.pick_slot(meet, 30000, "live"), 2)
        e.slot_busy[1] = False
        e.slot_used[1] = 5
        self.assertEqual(e.pick_slot(meet, 30000, "live"), 2)
        e.slot_used[1] = 2
        e.claim_slot(1, "other")
        self.assertEqual(e.pick_slot(meet, 30000, "live"), 2)

    def test_new_serial_sessions_keep_separate_slots(self):
        for same_head in (False, True):
            with self.subTest(same_head=same_head):
                e = self.engine(3)
                tick = 0
                for group in ("old", "new"):
                    for turn in range(4):
                        size = 14152 + 165 * turn
                        picks, reused = [], []
                        for branch in "ABC":
                            session = f"{group}-{branch}"
                            meet = [0] * e.batch
                            with e.slot_cv:
                                for b, owner in e.slot_owner.items():
                                    if owner == session:
                                        meet[b] = e.slot_held[b]
                                    elif same_head or owner.startswith(group):
                                        meet[b] = 3167
                                b = e.pick_slot(meet, size, session)
                                e.claim_slot(b, session)
                                tick += 1
                                e.slot_held[b], e.slot_used[b] = size, tick
                            picks.append(b)
                            reused.append(meet[b])
                        self.assertEqual(picks, [0, 1, 2], (group, turn))
                        if turn:
                            self.assertEqual(reused, [size - 165] * 3)

    def test_new_serial_session_can_take_an_older_comparable_history(self):
        e = self.engine(3)
        for b, owner in enumerate(("long", "old", "recent")):
            e.claim_slot(b, owner)
        e.slot_held, e.slot_used = [30000, 16000, 14000], [1, 2, 3]
        meet = [0, 0, 3167]
        self.assertEqual(e.pick_slot(meet, 14152, "new"), 1)
        self.assertEqual(e.slot_owner, {0: "long", 1: "old", 2: "recent"})
        e.slot_held[1] = 17168    # the older histories exceed the permitted displacement
        self.assertEqual(e.pick_slot(meet, 14152, "new"), 2)

    def test_new_serial_session_preserves_strong_matches_and_busy_policy(self):
        e = self.engine(3)
        for b, owner in enumerate(("old", "old", "recent")):
            e.claim_slot(b, owner)
        e.slot_held, e.slot_used = [30000, 16000, 14000], [1, 2, 3]
        meet = [0, 0, 3167]
        self.assertEqual(e.pick_slot(meet, 6000, "new"), 2)  # more than half the prompt
        self.assertEqual(e.pick_slot([0, 0, 7000], 14152, "new"), 2)  # half the held conversation
        self.assertEqual(e.pick_slot([0, 0, 14000], 14152, "new"), 2)
        self.assertEqual(e.pick_slot(meet, 14152, "new", turns={2}), 2)
        e.slot_cancelled = [False, False, True]
        self.assertEqual(e.pick_slot(meet, 14152, "new"), 2)
        e.slot_cancelled[2] = False
        e.slot_busy[0] = True
        self.assertEqual(e.pick_slot(meet, 14152, "new"), 2)

    def test_a_client_can_omit_the_replys_thinking(self):
        e = self.engine(3)
        e.claim_slot(0, "s")
        e.claim_slot(2, "s")
        e._send = lambda line, **kw: None
        # The same length can be the latest turn of one slot and a shared system prompt of another.
        e._drain_control = lambda *a, **kw: "PMATCH 1 1216:1400 0:0 1216:7000:turn"
        meet, turns = e._meet(1, born=e.gen)
        self.assertEqual(e.pick_slot(meet, 1250, "s", turns=turns), 2)
        self.assertEqual(e.slot_held, [1400, 0, 7000])
        self.assertEqual(e.pick_slot(meet, 1250, "other", turns=turns), 1)
        self.assertEqual(e.pick_slot(meet, 1250, turns=turns), 1)
        self.assertEqual(e.pick_slot(meet, 1250, "s"), 1)  # a different prompt with only the shared head
        self.assertEqual(e.pick_slot([1216, 0, 0], 1250, "s", turns=turns), 1)  # the slot changed

    def test_another_adapters_slot_is_spared_and_not_continued(self):
        """The engine tells a slot of another adapter as 0:<held>: no prefix to go on from, but a conversation to keep."""
        e = self.engine(3)
        sent = []
        e._send = lambda line, **kw: sent.append(line)
        e._drain_control = lambda *a, **kw: "PMATCH 7 0:9000 0:0 1216:1216"
        meet, turns = e._meet(7, born=e.gen, adapter="Qwen4%20pi")
        self.assertEqual((meet, turns, e.slot_held), ([0, 0, 1216], set(), [9000, 0, 1216]))
        self.assertEqual(e.pick_slot(meet, 9100, turns=turns), 2)
        e._drain_control = lambda *a, **kw: "PMATCH 7 0:9000 0:0 0:1216"
        meet, turns = e._meet(7, born=e.gen)
        self.assertEqual(e.pick_slot(meet, 9100, turns=turns), 1)        # the empty one
        self.assertEqual(sent, ["PMATCH 7 adapter=Qwen4%20pi", "PMATCH 7"])

    def test_a_move_off_the_sessions_slot_is_logged(self):
        # #2885: a turn that parts from its own slot inside the slot's last reply, with no turn checkpoint there, goes
        # to an empty slot and reads everything again; the server log says so and why.
        e = self.engine(3)
        e.claim_slot(0, "s")
        e._send = lambda line, **kw: None
        e._drain_control = lambda *a, **kw: "PMATCH 1 584157:585600 0:0 0:0"
        meet, turns = e._meet(1, born=e.gen)
        self.assertEqual(e.pick_slot(meet, 587182, "s", turns=turns), 1)
        # the engine marks the slot's turn when the prompt keeps the chain's anchor (the user turn's end): it stays
        e._drain_control = lambda *a, **kw: "PMATCH 1 584157:585600:turn 0:0 0:0"
        meet_t, turns_t = e._meet(1, born=e.gen)
        self.assertEqual(e.pick_slot(meet_t, 587182, "s", turns=turns_t), 0)
        self.assertIsNone(e.slot_choice_note(0, meet_t, 587182, "s", turns_t))
        note = e.slot_choice_note(1, meet, 587182, "s", turns)
        self.assertIn("slot 0 holds 584157 of them (585600 held)", note)
        self.assertIn("no turn checkpoint", note)
        self.assertIsNone(e.slot_choice_note(0, meet, 587182, "s", turns))      # its own slot: nothing to say
        e.slot_busy[0] = True
        self.assertIn("it is busy", e.slot_choice_note(1, meet, 587182, "s", turns))
        e.slot_busy[0] = False
        self.assertIsNone(e.slot_choice_note(1, meet, 587182, "t", turns))      # another session's slot: kept by design
        self.assertIsNone(e.slot_choice_note(1, [1000, 0, 0], 1050, "s"))       # a short shared head: no line
        # Another session owning a longer-matching slot must not hide bypassing this session's own matching slot.
        e2 = self.engine(3); e2.claim_slot(0, "other"); e2.claim_slot(1, "s"); e2.slot_held = [600000, 585600, 0]
        masked = e2.slot_choice_note(2, [600000, 584157, 0], 587182, "s", ())
        self.assertIn("slot 1 holds 584157 of them (585600 held)", masked)
        self.assertIn("no turn checkpoint", masked)
        e3 = self.engine(3); e3.claim_slot(0, "other"); e3.slot_held = [600000, 0, 0]
        self.assertIsNone(e3.slot_choice_note(1, [600000, 0, 0], 605000, "s", ()))
        e4 = self.engine(3); e4.claim_slot(0, "other"); e4.slot_held = [600000, 585600, 0]
        self.assertIn("slot 1 holds 584157 of them (585600 held)", e4.slot_choice_note(2, [600000, 584157, 0], 587182, None, ()))

    def test_a_repeated_session_takes_its_own_slot(self):
        e = self.engine(3)
        self.hold(e, [[1, 2, 3, 4], [1, 2], [9, 9]])
        e.slot_used = [0.0, 1.0, 2.0]
        # the longest held prefix would be slot 0; the session owns slot 1 and that wins
        self.assertEqual(self.pick(e, [1, 2, 3, 4, 5], session="s1"), 0)
        e.claim_slot(1, "s1")
        self.assertEqual(self.pick(e, [1, 2, 3, 4, 5], session="s1"), 1)
        self.assertEqual(e.slot_owner, {1: "s1"})

    def test_a_prompt_the_sessions_slots_hold_none_of_takes_an_unowned_slot(self):
        """A second conversation of the session (a subagent's) must not overwrite the one its slot holds: with no
        slot of its own holding the start of the prompt, an unowned one is taken first."""
        e = self.engine(3)
        self.hold(e, [[1, 2, 3, 4], [7, 8], []])
        e.claim_slot(0, "s1")
        self.assertEqual(self.pick(e, [5, 6, 7], session="s1"), 2)   # no match anywhere: an empty slot
        e.claim_slot(2, "s1")
        self.assertEqual(e.slot_owner, {0: "s1", 2: "s1"})
        e.claim_slot(1, "s2")
        self.hold(e, [[1, 2, 3, 4], [7, 8], [3, 4]])
        e.slot_used = [5.0, 0.0, 1.0]
        self.assertEqual(self.pick(e, [5, 6, 7], session="s1"), 2)   # nothing unowned: its own least recently used

    def test_another_sessions_slot_is_taken_only_when_no_unowned_one_is_free(self):
        e = self.engine(3)
        self.hold(e, [[], [], []])
        e.claim_slot(0, "s1")
        e.claim_slot(1, "s2")
        # slot 2 is unowned, so a third session gets it rather than evicting anyone
        self.assertEqual(self.pick(e, [7], session="s3"), 2)
        # with no unowned slot free, a session takes another's - the least recently used of them
        e.slot_busy = [True, True, True]
        self.assertIsNone(self.pick(e, [7], session="s3"))
        e.slot_busy = [False, False, True]
        e.slot_used = [5.0, 1.0, 0.0]
        self.assertEqual(self.pick(e, [7], session="s3"), 1)   # slot 1 is the least recently used of {0, 1}
        e.claim_slot(1, "s3")
        # s2 lost its slot and s3 owns it now; one slot, one owner
        self.assertNotIn("s2", set(e.slot_owner.values()))
        self.assertEqual(e.slot_owner, {0: "s1", 1: "s3"})

    def test_a_session_keeps_every_slot_its_conversations_took(self):
        """A session may run several conversations at once (parallel agents, a retry): each keeps its slot, so the
        second one does not free the first (whose K/V the next turn of that conversation continues)."""
        e = self.engine(3)
        e.claim_slot(0, "s1")
        e.claim_slot(2, "s1")
        self.assertEqual(e.slot_owner, {0: "s1", 2: "s1"})

    def test_a_sessions_own_slots_are_picked_by_the_held_prefix(self):
        e = self.engine(3)
        self.hold(e, [[1, 2, 3, 4], [1, 2], []])
        e.claim_slot(0, "s1")
        e.claim_slot(1, "s1")
        e.claim_slot(2, "s2")
        self.assertEqual(self.pick(e, [1, 2, 3, 4, 5], session="s1"), 0)   # the slot holding the longer start
        self.assertEqual(self.pick(e, [1, 2, 9], session="s1"), 1)
        e.slot_used = [5.0, 1.0, 0.0]
        self.assertEqual(self.pick(e, [7, 8], session="s1"), 2)            # no match: the empty slot
        self.hold(e, [[1, 2, 3, 4], [1, 2], [9]])
        self.assertEqual(self.pick(e, [7, 8], session="s1"), 1)            # all occupied: its least recently used

    def test_sessionless_replacement_releases_the_previous_owner(self):
        e = self.engine(2)
        e.claim_slot(0, "old")
        e.claim_slot(1, "other")
        e.slot_used = [1.0, 2.0]
        e.slot_held = [4096, 2048]
        self.assertEqual(e.pick_slot([0, 0], 1200), 0)
        e.claim_slot(0, None)
        e.slot_busy[0] = True
        # The old session has no request running and can take the other idle slot.
        self.assertEqual(e.pick_slot([0, 0], 5000, "old", pin_session=True), 1)
        self.assertEqual(e.slot_owner, {1: "other"})

    def test_sessionless_turn_stays_on_a_reclaimed_slot(self):
        e = self.engine(2)
        e.claim_slot(1, "old")
        e.slot_busy[0] = True
        self.assertEqual(e.pick_slot([0, 0], 584157), 1)
        e.claim_slot(1, None)
        e.slot_busy[0] = False
        e.slot_held = [2048, 585600]
        self.assertEqual(e.pick_slot([2048, 584157], 587182, turns={1}), 1)

    def test_no_session_behaves_exactly_as_before(self):
        e = self.engine(3)
        self.hold(e, [[1, 2, 3], [], [1, 2, 3, 4, 5]])
        e.slot_used = [5.0, 0.0, 9.0]
        before = [self.pick(e, p) for p in ([1, 2, 3, 4, 5, 6], [1, 2, 3, 9], [7, 8], [1, 2, 3])]
        e.claim_slot(0, None)            # an unowned slot stays unowned
        self.assertEqual(e.slot_owner, {})
        after = [self.pick(e, p, None) for p in ([1, 2, 3, 4, 5, 6], [1, 2, 3, 9], [7, 8], [1, 2, 3])]
        self.assertEqual(before, after)

    def test_empty_owned_slot_is_reused_when_prompt_cache_is_off(self):
        """With prompt-cache=0 (slot_held == 0), a session's free empty slot is reused instead of drifting."""
        e = self.engine(3)
        self.hold(e, [[], [], []])
        e.claim_slot(0, "s1")
        self.assertEqual(self.pick(e, [1, 2, 3], session="s1"), 0)
        self.assertEqual(e.slot_owner, {0: "s1"})
        # When slot 0 holds a non-matching cached conversation, s1 still takes an unowned slot instead of clobbering it.
        self.hold(e, [[9, 8, 7], [], []])
        self.assertEqual(self.pick(e, [1, 2, 3], session="s1"), 1)

    def test_sessionless_miss_reclaims_an_older_idle_tiny_owned_slot(self):
        e = self.engine(2)
        e.slot_owner, e.slot_held, e.slot_used = {0: "old", 1: "old"}, [167, 167], [1.0, 2.0]
        for tick, (size, meet, held, want, owners) in enumerate((
            (34638, [0, 0], 34938, 0, {1: "old"}),
            (36695, [34938, 0], 36795, 0, {1: "old"}),
            (187299, [0, 0], 187324, 1, {}),
            (187383, [0, 187324], 187394, 1, {}),
            (36669, [34938, 0], 36795, 0, {}),
        ), start=3):
            slot = e.pick_slot(meet, size)
            self.assertEqual(slot, want)
            e.claim_slot(slot, None)
            e.slot_held[slot], e.slot_used[slot] = held, float(tick)
            self.assertEqual(e.slot_owner, owners)

        e.claim_slot(1, "old")
        e.slot_held, e.slot_used = [1337, 167], [2.0, 1.0]
        self.assertEqual(e.pick_slot([0, 0], 100000), 1)
        self.assertEqual(e.slot_owner, {1: "old"})
        for held in ([1336, 167], [500, 0], [187394, 1024]):
            e.slot_held = list(held)
            self.assertEqual(e.pick_slot([0, 0], 100000), 0)
        e.slot_held = [187394, 167]
        self.assertEqual(e.pick_slot([2400, 0], 100000), 1)
        self.assertEqual(e.pick_slot([0, 0], 100000, "s3"), 0)
        self.assertEqual(e.pick_slot([0, 0], 100000, prefer=0), 0)
        self.assertEqual(e.pick_slot([0, 0], 100000, turns={0}), 0)
        e.slot_held = [10000, 167]
        self.assertEqual(e.pick_slot([2400, 0], 100000), 0)
        e.slot_held, e.slot_cancelled = [187394, 167], [True, False]
        self.assertEqual(e.pick_slot([0, 0], 100000), 0)

        e3 = self.engine(3)
        e3.slot_owner, e3.slot_held, e3.slot_used = {1: "old", 2: "old"}, [187394, 167, 50000], [2.0, 1.0, 1.5]
        self.assertEqual(e3.pick_slot([0, 0, 0], 100000), 1)
        e3.slot_busy[2] = True
        self.assertEqual(e3.pick_slot([0, 0, 0], 100000), 0)
        e3.slot_busy[2], e3.slot_used[2] = False, 2.0
        self.assertEqual(e3.pick_slot([0, 0, 0], 100000), 0)


if __name__ == "__main__":
    unittest.main()
