from __future__ import annotations

import unittest

from serve.tests import test_parallel


class SlotHint(unittest.TestCase):
    """Where a request's next pass goes: the slot its last pass ended in (`pick_slot`'s `prefer`, `slot_hint`)."""
    engine = test_parallel.PickSlot.engine

    def test_a_wrap_up_pass_returns_to_the_slot_its_last_pass_ended_in(self):
        # Four conversations idle in four slots, each holding 117 tokens; the next pass of each keeps only 98 of them
        # (the last pass ran on past what the next prompt keeps), so no slot looks like a continuation of its prompt.
        def run(hinted):
            e = self.engine(4)
            e.gen = 1
            e.slot_held = [117] * 4
            e.slot_used = [1.0, 2.0, 3.0, 4.0]
            stamps = [{} for _ in range(4)]
            for i in range(4):
                e.stamp_slot(stamps[i], i)
            where = {i: i for i in range(4)}            # the slot each conversation's cache sits in
            now, misses = 10.0, 0
            for i in (3, 0, 2, 1):                      # the order the wrap-up passes arrive in
                meet = [98 if where.get(i) == b else 0 for b in range(4)]
                slot = e.pick_slot(meet, 110, prefer=e.slot_hint(stamps[i]) if hinted else None)
                if where.get(i) != slot:                # read again from the start, over whatever the slot held
                    misses += 1
                    for j in [j for j, b in where.items() if b == slot]:
                        del where[j]
                    where[i] = slot
                now += 1.0
                e._hold(slot, 110)
                e.slot_used[slot] = now
            return misses
        self.assertGreaterEqual(run(False), 2)          # each miss wipes a conversation whose pass has not come yet
        self.assertEqual(run(True), 0)

    def test_the_preferred_slot_only_where_it_is_the_requests_to_take(self):
        e = self.engine(3)
        e.slot_held = [100, 100, 100]
        e.slot_used = [0.0, 5.0, 9.0]
        meet = [0, 0, 90]                               # slot 2 keeps 90 of its 100 tokens: not a continuation
        self.assertEqual(e.pick_slot(meet, 110), 0)     # without the hint the least recently used slot goes
        self.assertEqual(e.pick_slot(meet, 110, prefer=2), 2)
        self.assertEqual(e.pick_slot([0, 0, 0], 110, prefer=2), 0)          # it covers nothing of the prompt
        self.assertEqual(e.pick_slot(meet, 110, prefer=None), 0)
        e.slot_busy[2] = True
        self.assertEqual(e.pick_slot(meet, 110, prefer=2), 0)               # busy: never waited for
        e.slot_busy[2] = False
        # ownership: the session's own or an unowned slot; another session's is not taken, even with no session
        self.assertEqual(e.pick_slot(meet, 110, "s", prefer=2), 2)
        e.claim_slot(2, "s")
        self.assertEqual(e.pick_slot(meet, 110, "s", prefer=2), 2)
        self.assertEqual(e.pick_slot(meet, 110, "t", prefer=2), 0)
        self.assertEqual(e.pick_slot(meet, 110, None, prefer=2), 0)
        e.slot_owner.clear()
        self.assertEqual(e.pick_slot(meet, 110, None, prefer=2), 2)

    def test_the_preferred_slot_does_not_outrank_a_better_prefix(self):
        e = self.engine(3)
        e.slot_held = [100, 117, 100]
        e.slot_used = [5.0, 0.0, 9.0]
        # slot 0's conversation is continued whole (100 of 100 kept); slot 1 is the hint, keeping 98 of its 117
        self.assertEqual(e.pick_slot([100, 98, 0], 150, prefer=1), 0)
        # a long start shared with another slot ranks above the hint too
        e.slot_held = [2900, 117, 0]
        self.assertEqual(e.pick_slot([1500, 98, 0], 1600, prefer=1), 0)
        # the session's own slot with the hint wins over an unowned slot that holds nothing of the prompt
        e.slot_held = [0, 117, 0]
        e.claim_slot(1, "s")
        self.assertEqual(e.pick_slot([0, 98, 0], 110, "s", prefer=1), 1)

    def test_a_short_match_on_the_preferred_own_slot_does_not_outrank_an_unowned_start(self):
        e = self.engine(3)
        e.slot_held = [100, 100, 100]
        e.slot_used = [0.0, 1.0, 2.0]
        e.claim_slot(0, "s")
        meet = [1, 100, 0]                              # the hint matches one token; unowned slot 1 is continued whole
        self.assertEqual(e.pick_slot(meet, 150, "s"), 1)
        self.assertEqual(e.pick_slot(meet, 150, "s", prefer=0), 1)
        e.slot_held = [100, 4000, 100]                  # a long start shared with an unowned slot ranks above it too
        self.assertEqual(e.pick_slot([1, 1500, 0], 1600, "s", prefer=0), 1)
        e.slot_held = [117, 117, 100]
        self.assertEqual(e.pick_slot([98, 98, 0], 110, "s", prefer=0), 0)   # a tie goes to the hint
        self.assertEqual(e.pick_slot([1, 0, 0], 150, "s", prefer=0), 0)     # no unowned slot holds a start: it stands in
        self.assertEqual(e.pick_slot([0, 0, 0], 150, "s", prefer=0), 1)     # it covers nothing: the least recently used
        e.slot_held = [100, 100, 100]
        self.assertEqual(e.pick_slot([100, 0, 0], 150, "s", prefer=0), 0)   # continued whole: no hint needed

    def test_a_pinned_session_keeps_its_own_slot_whatever_the_hint(self):
        e = self.engine(3)
        e.slot_held = [100, 100, 100]
        e.slot_used = [0.0, 5.0, 9.0]
        e.claim_slot(0, "s")
        self.assertEqual(e.pick_slot([0, 0, 90], 110, "s", pin_session=True, prefer=2), 0)
        e.slot_busy[0] = True                           # its own slot is busy: waits, whatever the hint
        self.assertIsNone(e.pick_slot([0, 0, 90], 110, "s", pin_session=True, prefer=2))

    def test_a_slot_hint_ends_when_the_slot_is_used_or_the_engine_restarts(self):
        e = self.engine(2)
        e.gen = 1
        stamps = {}
        e.stamp_slot(stamps, 1)
        self.assertEqual(stamps, {"last_slot": (1, 1, 0)})
        self.assertEqual(e.slot_hint(stamps), 1)
        self.assertIsNone(e.slot_hint({}))
        self.assertIsNone(e.slot_hint(None))
        e._hold(1, 5)                               # another request held the slot since
        self.assertIsNone(e.slot_hint(stamps))
        e.stamp_slot(stamps, 1)
        e.slot_busy[1] = True
        self.assertIsNone(e.slot_hint(stamps))
        e.slot_busy[1] = False
        self.assertEqual(e.slot_hint(stamps), 1)
        e.gen = 2                                   # the engine restarted
        self.assertIsNone(e.slot_hint(stamps))
        e.gen = 1
        e.slot_epoch, e.slot_busy = [0], [False]    # and came back with fewer slots: the stamp's index is out of range
        self.assertIsNone(e.slot_hint(stamps))

    def test_a_slot_hint_is_the_requests_own(self):
        e = self.engine(3)
        e.gen = 1
        first, second = {}, {}
        e.stamp_slot(first, 1)
        e.stamp_slot(None, 0)                       # an engine call without stamps records nothing
        self.assertEqual(e.slot_hint(first), 1)
        self.assertIsNone(e.slot_hint(second))      # an unrelated request has no hint
        self.assertEqual(second, {})
        e.slot_held = [100, 100, 100]
        e.slot_used = [9.0, 5.0, 0.0]
        meet = [0, 90, 0]                           # the unrelated prompt shares 90 tokens with slot 1's conversation
        self.assertEqual(e.pick_slot(meet, 110, prefer=e.slot_hint(second)), 2)   # still the least recently used
        self.assertEqual(e.pick_slot(meet, 110, prefer=e.slot_hint(first)), 1)

    def test_another_sessions_empty_slot_before_displacing_an_idle_conversation(self):
        e = self.engine(4)
        for b, owner in enumerate(("old", "old", "live", "live")):
            e.claim_slot(b, owner)
        e.slot_busy[3] = True
        e.slot_held = [0, 0, 200000, 150000]
        e.slot_used = [2, 1, 3, 4]
        meet = [0, 0, 7000, 7000]
        self.assertEqual(e.pick_slot(meet, 30000, "live"), 1)
        self.assertEqual(e.slot_owner[1], "old")
        self.assertEqual(e.pick_slot(meet, 30000, "live", prefer=2), 2)
        self.assertEqual(e.pick_slot([0, 0, 200000, 0], 200100, "live"), 2)
        e.slot_busy[1] = True
        self.assertEqual(e.pick_slot(meet, 30000, "live"), 0)
        e.slot_held[0] = 16000
        self.assertEqual(e.pick_slot(meet, 30000, "live"), 2)
        e.slot_busy[3] = False
        e.slot_held[0] = e.slot_held[3] = 0
        self.assertEqual(e.pick_slot([0, 0, 7000, 0], 30000, "live"), 3)


if __name__ == "__main__":
    unittest.main()
