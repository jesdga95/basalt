"""The side slot (--side-context): the slot a client's short calls take beside its conversations."""
import threading
import time
import unittest
import urllib.error

from serve.engine.process import ProcessEngine
from serve.tests import test_parallel


class PickSlotWithSide(unittest.TestCase):
    def engine(self, n, side):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.batch, e.side_slot = n, side
        e.slot_order = list(range(n))
        e.slot_busy = [False] * n
        e.slot_held = [0] * n
        e.slot_used = [0.0] * n
        e.slot_owner = {}
        return e

    def test_an_ordinary_request_never_gets_the_side_slot(self):
        e = self.engine(3, 2)
        e.slot_held = [3, 0, 5]                                  # the side slot holds the longest start: still not its
        self.assertEqual(e.pick_slot([3, 0, 5], 6), 0)
        e.slot_busy[0] = True
        self.assertEqual(e.pick_slot([0, 0, 0], 8), 1)
        e.slot_busy[1] = True
        self.assertIsNone(e.pick_slot([0, 0, 0], 8))                 # both conversation slots busy: it waits, the side slot idle
        self.assertEqual(e.main_slots(), [0, 1])

    def test_a_side_call_takes_only_the_side_slot(self):
        e = self.engine(3, 2)
        self.assertEqual(e.pick_slot([7, 8], 8, side=True), 2)
        e.slot_busy[2] = True
        self.assertIsNone(e.pick_slot([7, 8], 8, side=True))         # busy: it waits; the conversation slots are not offered
        e.slot_busy[2] = False
        e.side_slot = None                                        # an engine without one
        self.assertIsNone(e.pick_slot([7, 8], 8, side=True))

    def test_the_side_call_fits_or_falls_back(self):
        e = self.engine(3, 2)
        e.max_context, e.slot_ctx = 4096, (4096, 4096, 1024)
        self.assertEqual(e._route_side(list(range(100)), 50, {"cache_slot": "side"}, False), (True, 50))
        self.assertEqual(e._route_side(list(range(100)), 2000, {"cache_slot": "side"}, False), (False, 2000))   # answer too long
        self.assertEqual(e._route_side(list(range(100)), 2000, {"cache_slot": "side"}, True), (True, 1024 - 8 - 100))   # a cap: cut to the room
        self.assertEqual(e._route_side(list(range(1100)), 5, {"cache_slot": "side"}, True), (False, 5))          # prompt too long
        self.assertEqual(e._route_side(list(range(100)), 50, {}, False), (False, 50))                           # not asked
        self.assertEqual(e._route_side(list(range(100)), 50, {"cache_slot": "main"}, False), (False, 50))
        e.side_slot = None
        self.assertEqual(e._route_side(list(range(100)), 50, {"cache_slot": "side"}, False), (False, 50))


class SideSlot(test_parallel.ParallelCase):
    def requests(self):
        return [x.split() for x in self.log.read_text().splitlines() if x.startswith(("GEN", "BGEN", "SGEN"))]

    def test_the_engine_reports_the_side_slot_and_the_contexts(self):
        self.start(3, ready=4096, side=1024)
        self.assertEqual((self.engine.batch, self.engine.side_slot), (3, 2))
        self.assertEqual(self.engine.slot_ctx, (4096, 4096, 1024))
        self.assertEqual([self.engine.slot_context(b) for b in range(3)], [4096, 4096, 1024])
        self.assertEqual(self.engine.side_context(), 1024)

    def test_a_side_request_goes_to_the_side_slot_as_a_batch_request(self):
        self.start(3, ready=4096, side=1024)
        side = self.chat("sort this request", cache_slot="side")
        self.assertEqual(side["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual([r[:2] for r in self.requests()], [["BGEN", "2"]])
        self.chat("an ordinary one")
        self.chat("another one", cache_slot="main")
        self.assertNotIn(["BGEN", "2"], [r[:2] for r in self.requests()[1:]])     # whatever slot (or solo) they took, not the side's

    def test_ordinary_requests_never_take_the_side_slot(self):
        self.start(3, ready=4096, side=1024)
        texts = ["first question LONGREPLY", "second question, longer", "a third one waits for a conversation slot"]
        out, errors = {}, []

        def go(t):
            try:
                out[t] = self.chat(t)["choices"][0]["message"]["content"]
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)
        threads = [threading.Thread(target=go, args=(t,)) for t in texts]
        for th in threads:
            th.start()
            time.sleep(0.05)
        for th in threads:
            th.join(30)
        self.assertEqual(errors, [])
        self.assertEqual(len(out), 3)
        batch = [r for r in self.requests() if r[0] == "BGEN"]
        self.assertTrue(batch)
        self.assertNotIn("2", [r[1] for r in batch], self.requests())        # three requests, two slots: the third waited
        self.assertFalse(any(self.engine.slot_busy))

    def test_a_busy_side_slot_queues_side_calls_without_taking_a_conversation_slot(self):
        self.start(3, ready=4096, side=1024)
        out, errors = [], []

        def go(i):
            try:
                out.append(self.chat(f"side call number {i} LONGREPLY", cache_slot="side")["choices"][0]["message"]["content"])
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)
        threads = [threading.Thread(target=go, args=(i,)) for i in range(3)]
        seen = []
        for th in threads:
            th.start()
            time.sleep(0.05)
        deadline = time.time() + 30
        while any(th.is_alive() for th in threads) and time.time() < deadline:
            with self.engine.slot_cv:
                seen.append((list(self.engine.slot_busy), self.engine.side_queued))
            time.sleep(0.01)
        for th in threads:
            th.join(30)
        self.assertEqual(errors, [])
        self.assertEqual(len(out), 3)
        self.assertEqual([r[:2] for r in self.requests()], [["BGEN", "2"]] * 3)
        self.assertTrue(all(not busy[0] and not busy[1] for busy, _ in seen), "a side call held a conversation slot")
        self.assertTrue(any(queued > 0 for _, queued in seen), "no side call was seen waiting")
        active = [int(r[3]) for r in self.requests()]
        self.assertEqual(active, [0, 0, 0], active)                          # one at a time in the side slot
        self.assertEqual(self.engine.side_queued, 0)

    def test_an_over_long_side_prompt_falls_back_to_the_ordinary_slots(self):
        self.start(3, ready=4096, side=1024)
        reply = self.chat("long " * 400, cache_slot="side")                  # about 2000 tokens: over the side slot's 1024
        self.assertEqual(reply["choices"][0]["message"]["content"], "ok, done.")
        self.assertNotIn("2", [r[1] for r in self.requests()])

    def test_a_bad_cache_slot_is_a_400(self):
        self.start(3, ready=4096, side=1024)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.chat("hi", cache_slot="both")
        self.assertEqual(cm.exception.code, 400)
        self.assertIn("cache_slot", cm.exception.read().decode())
