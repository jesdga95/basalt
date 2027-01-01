"""Restarted slot waiters rejoin a prefix flight without reserving the leader's slots."""
import queue
import threading
import unittest

from serve.engine.process import ProcessEngine, WakeEvent
from serve.engine.process_prefix import PrefixFlight, prefix_key
from serve.engine.slots import AdmissionQueue


class PrefixRestart(unittest.TestCase):
    def restarted_waiters(self, room_wait):
        engine = ProcessEngine("unused", [], lazy=True)
        engine.gen, engine.batch, engine.starting = 1, 2, False
        engine.info = {"prefix_min": 2048, "continuous": 1}
        engine.max_context = 32768
        engine.alive = lambda: True
        engine.ctl, engine.admission = threading.Lock(), AdmissionQueue()
        engine.waiting, engine.admitting, engine.ctl_epoch = 0, 0, 0
        engine.wait_lens = []
        engine.slot_order, engine.slot_busy = [0, 1], [True, True]
        engine.slot_held, engine.slot_epoch = [0, 0], [0, 0]
        engine.slot_used, engine.slot_thread = [0.0, 0.0], [None, None]
        engine.slot_cancelled, engine.slot_owner = [False, False], {}
        engine.slot_q = [queue.Queue(), queue.Queue()]
        engine.slot_ends, engine._yielded, engine._ctl_erred = 0, None, False
        prompt = [11] * 8193
        ready = PrefixFlight(1, 1, len(prompt), prefix_key({}, None, None, False),
                             pending=False, ready=True)
        engine.prefix_flights = [ready]
        sequence = {1: 1, 2: 0}
        sent, reads = [], []

        def hold(ids, embeddings, expected_gen=None):
            self.assertEqual(expected_gen, engine.gen)
            sequence[engine.gen] += 1
            return sequence[engine.gen], len(ids), engine.gen

        engine._hold_prompt = hold
        engine._head = lambda handle, peers, born: {peer: len(prompt) for peer in peers}
        engine._meet = lambda handle, born: ([0, 0], set())
        engine._send = lambda line, **kwargs: sent.append(line)

        def control(cancel, token, **kwargs):
            reads.append(sent[-1])
            engine._ctl_result = ("admit", False)
            engine.last = {"finish": "length", "reused": 0 if len(reads) == 1 else len(prompt) - 1}
            token(42)
            yield None

        engine._control = control
        blocked, parked = threading.Event(), set()
        pick = engine.pick_slot

        def pick_slot(*args, **kwargs):
            slot = pick(*args, **kwargs)
            if engine.gen == 1 and slot is None:
                parked.add(threading.get_ident())
                if len(parked) == 2:
                    blocked.set()
            return slot

        engine.pick_slot = pick_slot
        previous_room = engine.admission.arrive()
        if room_wait:
            engine.admission.room_refused(previous_room, engine.slot_ends)
        cancels = [WakeEvent(), WakeEvent()]
        heartbeats = [threading.Event(), threading.Event()]
        outputs, errors = [[], []], [None, None]

        def request(index):
            try:
                for item in engine.generate_batched(prompt, 1, {}, cancels[index]):
                    outputs[index].append(item)
                    if item is None:
                        heartbeats[index].set()
            except BaseException as error:
                errors[index] = error

        workers = [threading.Thread(target=request, args=(index,), daemon=True) for index in range(2)]
        leader = None
        for worker in workers:
            worker.start()
        try:
            self.assertTrue(blocked.wait(5), "both requests reached the old engine's slot queue")
            with engine.slot_cv:
                self.assertFalse(engine.ctl.locked())
                self.assertEqual(len(engine.admission), 0 if room_wait else 2)
                self.assertEqual(len(engine.admission.room), 3 if room_wait else 0)
                engine.gen = 2
                engine.slot_busy = [False, False]
                engine.admission.room_leave(previous_room)
                leader, size = engine._begin_prefix(prompt, None, {}, None, False, expected_gen=2)
                engine.slot_cv.notify_all()
            for heartbeat in heartbeats:
                self.assertTrue(heartbeat.wait(5), "a restarted waiter joined the new leader's flight")
            with engine.slot_cv:
                self.assertEqual(engine.prefix_waiting, 2)
                self.assertEqual(engine.slot_busy, [False, False])
                self.assertEqual((engine.waiting, engine.admitting, engine.wait_lens), (0, 0, []))
                self.assertEqual((len(engine.admission), len(engine.admission.room)), (0, 0))
                self.assertFalse(engine.ctl.locked())
            self.assertEqual(reads, [])
            first = list(engine._generate_batched(prompt, leader, size, 1, {}, WakeEvent(), None, None, None))
            self.assertEqual([item for item in first if item is not None], [42])
            for worker in workers:
                worker.join(5)
                self.assertFalse(worker.is_alive(), "the leader's checkpoint released its restarted follower")
            self.assertEqual(errors, [None, None])
            self.assertEqual([[item for item in output if item is not None] for output in outputs], [[42], [42]])
            self.assertEqual(len(reads), 3)
            self.assertTrue(reads[0].endswith(" #1"), reads)
        finally:
            for cancel in cancels:
                cancel.set()
            with engine.slot_cv:
                engine.slot_cv.notify_all()
            for worker in workers:
                worker.join(5)
            if leader is not None:
                engine._prefix_release(leader)
                engine._free_prompt(leader)
            engine._prefix_release({"flight": ready})
        self.assertEqual((engine.prefix_waiting, engine.prompt_waiting, engine.waiting, engine.admitting), (0, 0, 0, 0))
        self.assertEqual((engine.prefix_flights, engine.prompt_waiters, engine.wait_lens), ([], [], []))
        self.assertEqual(engine.prompt_permits, {})
        self.assertEqual(engine.slot_busy, [False, False])
        self.assertEqual((len(engine.admission), len(engine.admission.room)), (0, 0))
        self.assertFalse(engine.ctl.locked())

    def test_slot_waiters_release_claims_before_following_a_restarted_leader(self):
        self.restarted_waiters(room_wait=False)

    def test_room_waiters_release_claims_before_following_a_restarted_leader(self):
        self.restarted_waiters(room_wait=True)


if __name__ == "__main__":
    unittest.main()
