"""A request's `priority`: the lower number goes first wherever requests wait, those with the same one in arrival order."""
import contextlib
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.config import build_parser, checked_sampling, model_settings, slots_text
from serve.engine.mock import MockEngine
from serve.engine.process import ReadWaiter
from serve.engine.process_prefix import PrefixFlight
from serve.engine.slots import AdmissionQueue, Reply, has_room, held_slots
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router
from serve.service import Service
from serve.start_checks import check_settings
from serve.tests.test_parallel import ParallelCase
from serve.tests.test_slot_queue_limits import SlotLimits, say
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"
MIXED = [("first", 0), ("late", 5), ("second", 0), ("urgent", -1), ("most urgent", -5), ("urgent too", -1)]
IN_ORDER = ["most urgent", "urgent", "urgent too", "first", "second", "late"]


def until(ready, what="the state the test waits for"):
    end = time.monotonic() + 10
    while not ready():
        if time.monotonic() > end:
            raise AssertionError(f"{what} did not come")
        time.sleep(0.005)


def finish(case, threads):
    for t in threads:
        t.join(20)
    case.assertFalse([t for t in threads if t.is_alive()], "a request hung")


class Lines(unittest.TestCase):
    def test_the_slot_line(self):
        line = AdmissionQueue()
        tickets = {name: line.join(priority=p) for name, p in MIXED}
        order = []
        while tickets:
            name = next(n for n, t in tickets.items() if line.may_go(t))
            order.append(name)
            line.leave(tickets.pop(name))
        self.assertEqual(order, IN_ORDER)

    def test_the_line_for_kv_room(self):
        line = AdmissionQueue()
        places = {name: line.arrive(Reply(p)) for name, p in MIXED}
        for place in places.values():
            line.room_refused(place, 1)
        order = []
        while places:
            name = next(n for n, p in places.items() if line.room_may_ask(p, 2, False))
            order.append(name)
            line.room_leave(places.pop(name))
        self.assertEqual(order, IN_ORDER)

    def test_a_reply_that_goes_on_is_ahead_of_those_as_urgent(self):
        line, reply = AdmissionQueue(), Reply()
        reply.slot = 0
        waits, goes_on = line.join(), line.join(goes_on=True)
        self.assertEqual([line.may_go(t) for t in (waits, goes_on)], [False, True])
        urgent = line.join(priority=-1)
        self.assertEqual([line.may_go(t) for t in (goes_on, urgent)], [False, True])
        refused, place = line.arrive(), line.arrive(reply)
        line.room_refused(refused, 1)
        self.assertEqual([line.room_may_ask(p, 2, False) for p in (place, refused)], [True, False])

    def test_the_slot_kept_for_a_reply_that_goes_on(self):
        line, reply = AdmissionQueue(), Reply()
        line.replies.append(reply)
        self.assertEqual(line.kept_slots(0, 1), set())                      # it has not run yet
        reply.slot, reply.gen = 0, 1
        self.assertEqual([line.kept_slots(p, 1) for p in (-1, 0, 5)], [set(), {0}, {0}])
        self.assertEqual(line.kept_slots(0, 2), set())                      # the engine restarted


class Validation(unittest.TestCase):
    def test_only_whole_numbers(self):
        for good in (None, 0, -3, 7):
            checked_sampling({"priority": good})
        for bad in ("high", 1.5, True, [1], {}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "^priority: expected an integer"):
                checked_sampling({"priority": bad})


class SingleStream(unittest.TestCase):
    """An engine without slots: the service's own line."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "</think>\n\nok", max_context=4096)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(TEMPLATE))
        self.svc.fifo.acquire()

    def queue(self, name, priority, raw=False, cancel=None):
        ids, cancel = self.tok.encode(name), cancel or threading.Event()
        ahead = len(self.svc.turns)
        events = self.svc.run_raw(ids, 8, {"priority": priority}, cancel) if raw else \
            self.svc.run(ids, True, None, 64, {"priority": priority}, cancel)
        t = threading.Thread(target=lambda: list(events), daemon=True)
        t.start()
        until(lambda: len(self.svc.turns) == ahead + 1)
        return t

    def order(self):
        return [self.tok.decode(ids) for ids, _ in self.engine.requests]

    def test_the_lower_number_runs_first(self):
        threads = [self.queue(name, p, raw=i % 2 == 1) for i, (name, p) in enumerate(MIXED)]
        self.svc.fifo.release()
        finish(self, threads)
        self.assertEqual(self.order(), IN_ORDER)
        self.assertEqual(len(self.svc.turns), 0)

    def test_a_cancelled_request_leaves_the_line(self):
        cancel = threading.Event()
        with mock.patch("serve.service_turn.QUEUE_BEAT_S", 0.02):
            gone = self.queue("gone", -1, cancel=cancel)
            stays = self.queue("stays", 0)
            cancel.set()
            finish(self, [gone])
            self.assertEqual(len(self.svc.turns), 1)
            self.svc.fifo.release()
            finish(self, [stays])
        self.assertEqual(self.order(), ["stays"])
        self.assertFalse(self.svc.fifo.locked())
        self.assertEqual(self.svc.status["queued"], 0)


class EngineCase(ParallelCase):
    def ask(self, text, priority=None, path="/v1/chat/completions", **more):
        body = {"model": "basalt", "messages": [{"role": "user", "content": text}], "max_tokens": 16, **more}
        if path == "/v1/chat/completions":
            body["reasoning_effort"] = "none"
        if priority is not None:
            body["priority"] = priority
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode())

    @contextlib.contextmanager
    def engine_with(self, *args, **kw):
        """An engine for one part of a test, ended with it."""
        self.start(*args, **kw)
        try:
            yield
        finally:
            self.tearDown()

    def later(self, *args, **kw):
        t = threading.Thread(target=self.ask, args=args, kwargs=kw, daemon=True)
        t.start()
        return t

    def busy(self, *slots):
        with self.engine.slot_cv:
            for b in range(self.engine.batch):
                self.engine.slot_busy[b] = b in slots
            self.engine.slot_cv.notify_all()

    def runs(self, kind="BGEN"):
        """(slot, prompt length) of each run the engine was sent, in order."""
        return [(f[1], int(f[2])) for f in map(str.split, self.log.read_text().splitlines()) if f[0] == kind]

    def assertIdle(self):
        e = self.engine
        until(lambda: not any(e.slot_busy), "an idle engine")
        self.assertEqual((e.waiting, e.wait_lens, len(e.admission), e.admission.room, e.ctl_priority), (0, [], 0, [], None))
        self.assertFalse(e.ctl.locked())
        until(lambda: not e.admission.replies, "the end of every reply")
        self.assertEqual(getattr(e, "prompt_permits", {}), {})


class EngineSlots(EngineCase):
    def test_waiting_for_a_slot(self):
        self.start(2)
        self.busy(0, 1)
        threads = []
        for i, (_, priority) in enumerate(MIXED):
            threads.append(self.later("x" * 100 * (i + 1), priority))
            until(lambda: len(self.engine.admission) == i + 1)
        self.busy(0)
        finish(self, threads)
        sizes = [size for _, size in self.runs()]
        rank = [sorted(sizes).index(size) for size in sizes]        # the prompt lengths rise in arrival order
        self.assertEqual([MIXED[i][0] for i in rank], IN_ORDER)
        self.busy()
        self.assertIdle()

    def test_a_cancelled_request_leaves_nothing_behind(self):
        self.start(2)
        self.busy(0, 1)
        cancel = threading.Event()
        gone = threading.Thread(target=lambda: list(self.engine.generate_batched([1, 2, 3], 4, {"priority": -1}, cancel)), daemon=True)
        gone.start()
        until(lambda: len(self.engine.admission) == 1)
        stays = self.later("stays")
        until(lambda: len(self.engine.admission) == 2)
        cancel.set()
        finish(self, [gone])
        self.assertEqual(len(self.engine.admission), 1)
        self.busy(0)
        finish(self, [stays])
        self.assertEqual(len(self.runs()), 1)
        self.busy()
        self.assertIdle()

    def test_requests_waiting_through_an_engine_restart_run(self):
        self.start(2)
        self.busy(0, 1)
        threads = [self.later("ordinary"), self.later("urgent", -1)]
        until(lambda: len(self.engine.admission) == 2)
        real, script = subprocess.Popen, str(Path(self.tmp.name) / "fake_engine.py")
        with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, script, *cmd[1:]], **kw)):
            self.engine.restart()
        finish(self, threads)
        self.assertIdle()

    def control_order(self, waiters, passed=0):
        """`waiters`: (name, prompt length, gave way, priority); they come one after another and wait for the control lines ->
        the order they get them. `passed`: the tokens that passed the first one already."""
        e, order = self.engine, []

        def take(name, plen, gave_way, priority):
            for _ in e._take_control(threading.Event(), plen, after_epoch=e.ctl_epoch if gave_way else None, priority=priority):
                pass
            order.append(name)
            e._release_control()
        threads = [threading.Thread(target=take, args=w, daemon=True) for w in waiters]
        with e.ctl:
            for n, th in enumerate(threads, 1):
                th.start()
                until(lambda: len(e.wait_lens) == n)
            e.wait_lens[0].passed = passed
        finish(self, threads)
        self.assertIdle()
        return order

    def test_waiting_for_the_control_lines(self):
        self.start(2)
        self.assertEqual(self.control_order([("short", 10, False, 0), ("long", 9000, False, -1)]), ["long", "short"])
        self.assertEqual(self.control_order([("late", 10, False, 3), ("gave way", 2800, True, 0), ("urgent", 9000, False, -1)]),
                         ["urgent", "gave way", "late"])
        # a read that gave way is no reason for a more urgent one to wait
        self.assertEqual(self.control_order([("gave way", 100, True, 0), ("urgent", 9000, False, -1)]), ["urgent", "gave way"])

    def test_a_long_request_gets_its_turn_within_its_priority(self):
        self.start(2)
        names = self.control_order([("long", 2048, False, 0)] + [("short", 100, False, 0)] * 12 + [("urgent", 100, False, -1)] * 3)
        self.assertEqual(names, ["urgent"] * 3 + ["short"] * 8 + ["long"] + ["short"] * 4)      # urgent ones do not count
        for gave_way in (False, True):          # its turn has come, but not before a more urgent one
            with self.subTest(gave_way=gave_way):
                names = self.control_order([("long", 2048, gave_way, 0), ("short", 100, False, 0), ("urgent", 9000, False, -1)], 4096)
                self.assertEqual(names, ["urgent", "long", "short"])
        names = self.control_order([("background", 2048, False, 1), ("ordinary", 9000, False, 0)], 4096)
        self.assertEqual(names, ["ordinary", "background"])

    def test_a_free_slot_waits_for_the_more_urgent_request_at_the_control_lines(self):
        """The ordinary request in the slot line does not take the slot a more urgent one is about to ask for."""
        self.start(2)
        e = self.engine
        self.assertFalse(e._behind_read(10))
        e.wait_lens.append(ReadWaiter(9000, priority=-1))
        self.assertTrue(e._behind_read(10))
        self.assertFalse(e._behind_read(10, -1))
        e.wait_lens.clear()
        self.assertTrue(all(x is None for x in e._take_control(threading.Event(), 9000, priority=-1)))
        self.assertTrue(e._behind_read(10))
        self.assertFalse(e._behind_read(10, -1))
        e._release_control()
        self.assertFalse(e._behind_read(10))

    def test_a_freed_slot_is_not_claimed_ahead_of_it(self):
        self.start(2)
        self.busy(0, 1)
        e = self.engine
        ordinary = self.later("ordinary")
        until(lambda: len(e.admission) == 1)
        urgent = ReadWaiter(9000, priority=-1)
        with e.slot_cv:
            e.wait_lens.append(urgent)
        self.busy(0)
        time.sleep(0.6)
        self.assertEqual((e.slot_busy, len(e.admission)), ([True, False], 1))
        with e.slot_cv:
            e.wait_lens.remove(urgent)
            e.slot_cv.notify_all()
        finish(self, [ordinary])
        self.busy()
        self.assertIdle()

    def test_a_read_gives_way_to_a_more_urgent_one_of_any_length(self):
        self.start(2)
        e = self.engine
        e.wait_lens.append(ReadWaiter(9000, priority=-1))
        self.assertEqual(e._shorter_waiting(100), 9000)
        self.assertEqual(e._shorter_waiting(100, room=0), 9000)             # the passes others had do not count against it
        self.assertEqual(e._shorter_waiting(100, priority=-1), 0)
        self.assertEqual(e._shorter_waiting(100, priority=-2), 0)
        e.wait_lens[0] = ReadWaiter(10, priority=1)
        self.assertEqual(e._shorter_waiting(9000), 0)                       # a less urgent one waits, however short
        e.wait_lens[0] = ReadWaiter(9000, priority=-1)
        e.slot_busy[:] = [True, True]
        self.assertEqual(e._shorter_waiting(100), 0)                        # it has no slot to run in
        e.wait_lens[0] = ReadWaiter(9000, priority=-1, seated=True)
        self.assertEqual(e._shorter_waiting(100), 9000)
        e.slot_busy[:] = [False, False]
        e.wait_lens.clear()

    def test_a_long_read_is_passed_by_a_more_urgent_long_one(self):
        self.start(2)
        long = self.later("a" * 3000)
        until(lambda: self.runs("GEN"))
        urgent = self.later("b" * 2900, -1)
        finish(self, [long, urgent])
        lines = [x.split() for x in self.log.read_text().splitlines()]
        self.assertIn("YIELD", [f[0] for f in lines])
        sizes = [size for _, size in self.runs()]
        self.assertLess(sizes[0], 3000)                                     # the urgent one, then the rest of the first
        self.assertGreater(sizes[1], 3000)
        self.assertIdle()

    def test_a_read_past_its_half_still_gives_way(self):
        self.start(3, ready=16384)
        self.busy(1)
        long = self.later("a" * 6000)
        until(lambda: (self.engine.progress or [0])[0] > 3500)
        self.assertTrue(self.engine._ends_soon(6000))
        urgent = self.later("urgent", -1)
        finish(self, [long, urgent])
        self.assertIn("YIELD", self.log.read_text())
        self.busy()
        self.assertIdle()

    def test_a_running_reply_keeps_its_place(self):
        """A request alone on the engine moves into a slot once another waits: a more urgent one does not take it first."""
        for slots in (1, 2):
            with self.subTest(slots=slots), self.engine_with(slots, prefix=slots == 1):
                running = self.later("LONGREPLY", max_tokens=200)
                until(lambda: self.runs("GEN"))
                time.sleep(0.15)                                            # it generates
                urgent = self.later("u" * 500, -1)
                finish(self, [running, urgent])
                sizes = [int(x.split()[2]) for x in self.log.read_text().splitlines() if "GEN" in x.split()[0]]
                self.assertTrue(sizes[0] < sizes[1] < 500 < sizes[2], sizes)    # solo, on in its slot, the urgent one
                self.assertIdle()

    def test_a_lone_run_does_not_pass_a_request_in_the_slot_line(self):
        """A slot is free and the request it goes to has not taken it yet."""
        self.start(2, slot0_solo=True, solo_any=True)
        e = self.engine
        for n, priority in enumerate((-1, 0), 1):
            with e.slot_cv:
                first = e.admission.join(priority=priority)
            other = self.later("other")
            until(lambda: len(e.admission) == 2)
            with e.slot_cv:
                e.admission.leave(first)
                e.slot_cv.notify_all()
            finish(self, [other])
            self.assertEqual((len(self.runs("SGEN")), len(self.runs())), (0, n), priority)
        with e.slot_cv:                                                     # it waits for KV room, not for a slot
            first = e.admission.arrive()
            e.admission.room_refused(first, e.slot_ends)
        other = self.later("other")
        until(lambda: len(e.admission.room) == 2)
        with e.slot_cv:
            e.admission.room_leave(first)
            e.slot_cv.notify_all()
        finish(self, [other])
        self.assertEqual((len(self.runs("SGEN")), len(self.runs())), (0, 3))
        self.assertIdle()

    def test_a_shared_start_is_not_awaited_from_a_less_urgent_request(self):
        self.start(2)
        e = self.engine
        e.info["prefix_min"] = 10
        leader = PrefixFlight(1, e.gen, 5000, "k", {})
        e.prefix_flights = [leader]
        for priority, waits in ((0, True), (4, True), (-1, False)):
            follower = PrefixFlight(2, e.gen, 5000, "k", {1: 4000}, priority=priority)
            self.assertIs(e._prefix_blocked(follower), waits, priority)
        e.prefix_flights = []

    def test_the_place_for_a_held_prompt(self):
        self.start(2)
        e, order, held = self.engine, [], [object() for _ in range(64 + 4 * 2)]
        e.prompt_permits = {p: e.gen for p in held}

        def reserve(name, priority):
            it = e._reserve_prompt(threading.Event(), priority=priority)
            while True:
                try:
                    next(it)
                except StopIteration as end:
                    order.append(name)
                    e._release_prompt(end.value)
                    return
        threads = []
        for i, (name, priority) in enumerate(MIXED):
            threads.append(threading.Thread(target=reserve, args=(name, priority), daemon=True))
            threads[-1].start()
            until(lambda: len(e.prompt_waiters) == i + 1)
        with e.slot_cv:
            e.prompt_permits.pop(held.pop())
            e.slot_cv.notify_all()
        finish(self, threads)
        self.assertEqual(order, IN_ORDER)
        e.prompt_permits = {}


class KeptSlots(EngineCase):
    """`priority-slots`: the last slots take only requests with a priority below 0."""

    def start(self, slots, kept=1, **kw):
        super().start(slots, **kw)
        self.engine.priority_slots = kept

    def hold_in(self, slot, tokens):
        e = self.engine
        with e.slot_cv:
            e.slot_held[slot] = tokens

    def test_which_slot(self):
        self.start(3)
        e = self.engine

        def pick(priority, *busy, meet=(0, 0, 0), **kw):
            e.slot_busy[:] = [b in busy for b in range(3)]
            try:
                return e.pick_slot(list(meet), 5000, priority=priority, **kw)
            finally:
                e.slot_busy[:] = [False] * 3
        self.assertIn(pick(0), (0, 1))
        self.assertIsNone(pick(0, 0, 1))                                    # the only free one is kept
        self.assertIsNone(pick(7, 0, 1))
        self.assertEqual([pick(-1), pick(-1, 0), pick(-1, 0, 1)], [2, 2, 2])
        self.assertIn(pick(-1, 2), (0, 1))                                  # kept one busy: any other
        self.assertEqual(pick(-1, 1, 2), 0)
        self.assertIsNone(pick(-1, 0, 1, 2))
        # the conversation held in the kept slot does not let an ordinary request in, not even a pinned session's
        e.slot_held[:] = [0, 0, 4000]
        self.assertIn(pick(0, meet=(0, 0, 4000)), (0, 1))
        self.assertIsNone(pick(0, 0, 1, meet=(0, 0, 4000)))
        e.claim_slot(2, "s")
        for pin in (False, True):
            self.assertIn(pick(0, meet=(0, 0, 4000), session="s", pin_session=pin), (0, 1))
            self.assertIsNone(pick(0, 0, 1, meet=(0, 0, 4000), session="s", pin_session=pin))
        self.assertIn("it is kept for requests with a priority below 0", e.slot_choice_note(0, [0, 0, 4000], 5000, "s"))
        # an urgent request goes on where its last pass ended, and a pinned session stays in its slot
        e.slot_held[:] = [0, 4000, 0]
        self.assertEqual(pick(-1, meet=(0, 4000, 0)), 2)
        self.assertEqual(pick(-1, meet=(0, 4000, 0), prefer=1), 1)
        e.claim_slot(1, "p")
        self.assertEqual(pick(-1, meet=(0, 4000, 0), session="p", pin_session=True), 1)
        e.slot_held[:], e.slot_owner = [0, 0, 0], {}

    def test_an_engine_that_grants_fewer_slots_leaves_one_to_the_others(self):
        self.start(4, kept=3, fit=2)
        self.assertEqual((self.engine._slots_for(0), self.engine._slots_for(-1)), ([0], [0, 1]))
        self.assertEqual([held_slots(n, slots) for n, slots in ((0, 4), (1, 2), (3, 2), (2, 1), (1, 0))], [0, 1, 1, 0, 0])

    def test_an_urgent_request_starts_beside_an_ordinary_one_while_others_wait(self):
        self.start(2)
        self.busy(0)                                                        # an ordinary request runs
        waiting = []
        for n in (1, 2):
            waiting.append(self.later("w" * 100 * n))
            until(lambda: len(self.engine.admission) == n)
        self.ask("u" * 500, -1)
        self.assertEqual([slot for slot, _ in self.runs()], ["1"])
        time.sleep(0.6)                                                     # past the waiters' own look at the slots
        self.assertEqual((len(self.runs()), len(self.engine.admission)), (1, 2))
        self.busy()
        finish(self, waiting)
        self.assertEqual([slot for slot, _ in self.runs()], ["1", "0", "0"])
        self.assertLess(self.runs()[1][1], self.runs()[2][1])
        self.assertIdle()

    def test_the_console_lists_the_most_urgent_first(self):
        self.start(2)
        self.busy(0, 1)
        waiting = []
        for n, priority in enumerate((None, -1, 3, -1), 1):
            waiting.append(self.later("w" * 100 * n, priority))
            until(lambda: len(self.engine.admission) == n)
        queue = self.svc.slot_table()[1]
        self.assertEqual([r["priority"] for r in queue], [-1, -1, 0, 3])
        self.assertLess(queue[0]["prompt_tokens"], queue[1]["prompt_tokens"])       # the earlier of the two
        self.busy()
        finish(self, waiting)
        self.assertIdle()

    def test_an_urgent_request_takes_an_ordinary_slot_when_the_kept_one_is_busy(self):
        self.start(2)
        self.busy(1)
        self.ask("urgent", -1)
        self.assertEqual([slot for slot, _ in self.runs()], ["0"])
        self.busy()
        self.assertIdle()

    def test_a_lone_run_in_a_slot(self):
        """An engine that runs a lone request on a slot's own state."""
        self.start(2, slot0_solo=True, solo_any=True)
        self.ask("ordinary")
        self.ask("urgent", -1)
        self.hold_in(1, 0)
        self.ask("ordinary again")
        self.assertEqual([slot for slot, _ in self.runs("SGEN")], ["0", "1", "0"])

    def test_a_change_in_the_kept_slot_wakes_no_ordinary_request(self):
        """One that waits for a slot takes the control lines only for a slot it may use."""
        self.start(2)
        self.busy(0)
        e = self.engine
        waiting = self.later("ordinary")
        until(lambda: len(e.admission) == 1)
        with e.slot_cv:
            epoch = e.ctl_epoch
            e._hold(1, 100)
            e.slot_cv.notify_all()
        time.sleep(0.6)
        self.assertEqual(e.ctl_epoch, epoch)
        self.busy()
        finish(self, [waiting])
        self.assertIdle()

    def test_ordinary_requests_run_one_at_a_time_beside_the_kept_slot(self):
        self.start(2)
        e, most = self.engine, [0]
        pick = e.pick_slot

        def watch(*a, **kw):
            most[0] = max(most[0], sum(e.slot_busy))
            self.assertFalse(e.slot_busy[1])
            return pick(*a, **kw)
        e.pick_slot = watch
        threads = [self.later(f"LONGREPLY {i}", max_tokens=60) for i in range(4)]
        finish(self, threads)
        self.assertLessEqual(most[0], 1)
        self.assertNotIn("1", [slot for slot, _ in self.runs()])
        self.assertIdle()

    def test_a_read_gives_way_only_to_a_request_that_has_a_slot_to_go_to(self):
        self.start(2)
        e = self.engine
        e.slot_busy[:] = [True, False]                                      # the read runs in the ordinary slot
        e.wait_lens.append(ReadWaiter(10))
        self.assertEqual(e._shorter_waiting(9000), 0)
        e.wait_lens[0] = ReadWaiter(10, priority=-1)
        self.assertEqual(e._shorter_waiting(9000), 10)
        e.slot_busy[:] = [False, False]                                     # a solo read that would wait in a slot of its own
        self.assertEqual(e._shorter_waiting(9000, free=2), 10)
        e.wait_lens[0] = ReadWaiter(10)
        self.assertEqual(e._shorter_waiting(9000, free=2), 0)
        e.slot_busy[:] = [True, False]
        e.wait_lens[0] = ReadWaiter(10, priority=-1, seated=True)
        self.assertEqual(e._shorter_waiting(9000, free=2), 0)               # none for this read to wait in
        e.slot_busy[:] = [False, False]
        e.wait_lens.clear()

    def test_a_read_does_not_give_way_to_a_request_whose_only_free_slot_waits_for_a_next_pass(self):
        self.start(2, kept=0)
        e = self.engine
        reply = Reply(0)
        reply.slot, reply.gen, reply.idle_since = 1, e.gen, time.monotonic()
        e.admission.replies.append(reply)
        e.slot_busy[:] = [True, False]
        e.wait_lens.append(ReadWaiter(10))
        self.assertEqual(e._shorter_waiting(4096), 0)
        e.wait_lens[0] = ReadWaiter(10, goes_on=True)                       # the reply itself comes back to its slot
        self.assertEqual(e._shorter_waiting(4096), 10)
        e.wait_lens[0] = ReadWaiter(10, priority=-1)
        self.assertEqual(e._shorter_waiting(4096), 10)
        e.slot_busy[:] = [False, False]                                     # a solo read, which needs the other slot itself
        e.wait_lens[0] = ReadWaiter(10)
        self.assertEqual(e._shorter_waiting(4096, free=2), 0)
        e.wait_lens[0] = ReadWaiter(10, goes_on=True)
        self.assertEqual(e._shorter_waiting(4096, free=2), 10)
        e.slot_busy[:] = [True, False]
        e.wait_lens[0] = ReadWaiter(10)
        reply.idle_since -= Reply.KEEP_S                                    # the hold is over
        self.assertEqual(e._shorter_waiting(4096), 10)
        e.slot_busy[:] = [False, False]
        e.wait_lens.clear()
        e.admission.replies.remove(reply)

    def test_a_long_read_is_not_stopped_for_an_ordinary_request(self):
        self.start(2)
        long = self.later("a" * 3000)
        until(lambda: self.runs("GEN"))
        short = self.later("short")
        finish(self, [long, short])
        self.assertNotIn("YIELD", self.log.read_text())
        self.assertIdle()

    def test_a_place_for_an_urgent_prompt(self):
        self.start(2)
        e, cap = self.engine, 64 + 4 * 2
        e.prompt_permits = {object(): e.gen for _ in range(cap - 1)}        # the last place
        it = e._reserve_prompt(threading.Event())
        self.assertIsNone(next(it))                                         # an ordinary one waits: it is kept
        urgent = e._reserve_prompt(threading.Event(), priority=-1)
        with self.assertRaises(StopIteration) as got:
            next(urgent)
        self.assertIsNotNone(got.exception.value)
        it.close()
        e.prompt_permits = {}
        self.assertEqual(e.prompt_waiters, [])


class Room(unittest.TestCase):
    def test_against_every_way_to_seat_the_requests(self):
        """has_room, by class of request, against slots taken one by one."""
        for slots in range(1, 6):
            for held in range(slots):
                for ordinary in range(slots - held + 1):
                    for urgent in range(slots - ordinary + 1):
                        spare = max(0, urgent - held)                       # those the kept slots have no room for
                        self.assertEqual(has_room(0, slots, held, ordinary, urgent), ordinary + spare < slots - held)
                        self.assertEqual(has_room(-1, slots, held, ordinary, urgent), ordinary + urgent < slots)

    def test_requests_the_router_let_through_early_take_no_kept_slot(self):
        self.assertTrue(has_room(-1, 2, 1, 5, 0))


class RouterSlots(SlotLimits):
    MAX_QUEUE = 10

    def test_an_ordinary_turn_waits_beside_a_free_kept_slot(self):
        self.engines["A"].batch, self.engines["A"].priority_slots = 2, 1

        def join(priority=0):
            return self.router.join(self.svcs["A"], generation=True, priority=priority)
        first, second, urgent, urgent2 = join(), join(), join(-1), join(-1)
        self.assertEqual([t.state for t in (first, second, urgent, urgent2)], ["granted", "waiting", "granted", "waiting"])
        self.router.leave(first)
        self.assertTrue(self.router.wait(urgent2, 5))                       # an ordinary slot, the kept one is busy
        self.assertEqual(second.state, "waiting")
        self.router.leave(urgent)
        self.assertTrue(self.router.wait(second, 5))
        for t in (second, urgent2):
            self.router.leave(t)
        self.assertEqual((dict(+self.router.in_flight), dict(+self.router.urgent_in_flight)), ({}, {}))


class RouterPool(SlotLimits):
    NAMES = ("A", "B")

    def make_router(self):
        a, b = self.svcs["A"], self.svcs["B"]
        for e in self.engines.values():
            e.batch, e.priority_slots = 2, 1
        return Router([a], pools={a: [a, b]})

    def test_an_ordinary_turn_goes_to_the_replica_with_an_ordinary_slot(self):
        a, b = self.svcs["A"], self.svcs["B"]

        def join(priority=0, session=None):
            return self.router.join(a, generation=True, priority=priority, session=session)
        first = join(session="s")
        self.assertTrue(self.router.wait(first, 5))
        again = join(session="s")                                           # its replica has only the kept slot left
        self.assertEqual({first.replica, again.replica}, {a, b})
        waits = join()
        self.assertEqual(waits.state, "waiting")
        urgent = [join(-1), join(-1)]
        self.assertEqual({t.replica for t in urgent}, {a, b})
        for t in (*urgent, waits, again, first):
            self.router.leave(t)


class Option(unittest.TestCase):
    def check(self, *argv):
        a, _, _, engine_words = model_settings(build_parser(), ["--mock-engine", *argv])[0]
        check_settings(a, [], [])
        return a.priority_slots, engine_words

    def test_it_is_smaller_than_max_running(self):
        self.assertEqual(self.check(), (0, []))
        self.assertEqual(self.check("--max-running", "2", "--priority-slots", "1"), (1, ["--max-running", "2"]))
        for argv in (("--priority-slots", "1"), ("--max-running", "2", "--priority-slots", "2"),
                     ("--max-running", "2", "--priority-slots", "-1")):
            with self.subTest(argv=argv), self.assertRaisesRegex(ValueError, "--priority-slots .* smaller than --max-running"):
                self.check(*argv)

    def test_the_server_gives_it_to_the_engine(self):
        with tempfile.TemporaryDirectory() as d:
            conf = Path(d) / "conf.json"
            conf.write_text(json.dumps({"version": 2, "server": {"port": 0},
                                        "models": [{"model": "m.basalt", "max-running": 3, "priority-slots": 2}]}))
            server = subprocess.Popen([sys.executable, str(TEMPLATE.with_name("server.py")), "--mock-engine", "--config", str(conf)],
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            stop = threading.Timer(30, server.kill)
            stop.start()
            try:
                line = next((x for x in server.stdout if "slots 3" in x), "no line")
            finally:
                stop.cancel()
                server.kill()
                server.communicate()
        self.assertIn("2 of them kept for requests with a priority below 0", line)

    def test_the_start_line(self):
        self.assertEqual(slots_text(2, 4096, "on", 2, 1), "slots 2 \u00d7 up to 4096 ctx, 1 of them kept for requests with a priority below 0")
        self.assertEqual(slots_text(2, 4096, "on", 2), "slots 2 \u00d7 up to 4096 ctx")


class RouterLine(SlotLimits):
    MAX_QUEUE = 2

    def join(self, priority, name="A", **kw):
        return self.router.join(self.svcs[name], generation=True, priority=priority, **kw)

    def test_the_queue(self):
        self.router.max_queue = 10
        running = self.join(0)
        self.assertTrue(self.router.wait(running, 5))
        turns = {name: self.join(p) for name, p in MIXED}
        order = []
        self.assertEqual([r["priority"] for r in self.router.metrics(self.svcs["A"])["live"]["queue"]], sorted(p for _, p in MIXED))
        while turns:
            self.router.leave(running)
            until(lambda: any(self.router.wait(t, 0) for t in turns.values()))
            granted = [n for n, t in turns.items() if self.router.wait(t, 0)]
            self.assertEqual(len(granted), 1)
            order += granted
            running = turns.pop(granted[0])
        self.router.leave(running)
        self.assertEqual(order, IN_ORDER)
        self.assertEqual((list(self.router.queue), dict(+self.router.in_flight)), ([], {}))

    def test_a_full_queue_counts_the_requests_ahead(self):
        turns = [self.join(p) for p in (0, 0, 0)]
        self.assertEqual(self.join(0).state, "failed")
        turns.append(self.join(-1))
        self.assertEqual(turns[-1].state, "waiting")
        self.assertEqual(self.router.queue[0], turns[-1])
        for t in reversed(turns):
            self.router.leave(t)
        self.assertFalse(self.router.queue)


class RouterSwap(SlotLimits):
    NAMES = ("A", "B")

    def test_an_urgent_request_passes_the_ones_waiting_for_a_swap(self):
        svc = self.svcs
        first = self.router.join(svc["A"], generation=True)
        self.assertTrue(self.router.wait(first, 5))
        other = self.router.join(svc["B"], generation=True)             # needs A gone: later turns for A queue behind it
        behind = self.router.join(svc["A"], generation=True)
        urgent = self.router.join(svc["A"], generation=True, priority=-1)
        self.assertEqual((other.state, behind.state, urgent.state), ("waiting", "waiting", "granted"))
        for t in (urgent, behind, first, other):
            self.router.leave(t)


class Endpoints(unittest.TestCase):
    """The field over HTTP: each API's requests wait for the one engine by priority."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "</think>\n\nok", max_context=4096)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(TEMPLATE))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def body(self, path, text, **more):
        if path in ("/v1/completions", "/api/v1/generate"):
            return {"prompt": text, "max_tokens": 8, "max_length": 8, **more}
        if path == "/v1/responses":
            return {"input": text, "max_output_tokens": 32, **more}
        return {**say(text), "model": "m", "max_tokens": 32, **more}

    PATHS = ("/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/completions", "/api/v1/generate")

    def test_an_urgent_request_goes_first(self):
        for path in self.PATHS:
            for stream in (False, True) if path != "/api/v1/generate" else (False,):
                with self.subTest(path=path, stream=stream):
                    self.engine.requests.clear()
                    threads, replies = [], []
                    self.svc.fifo.acquire()
                    for i, (text, more) in enumerate((("plain", {}), ("hasty", {"priority": -1}))):
                        body = self.body(path, text, stream=stream, **more)
                        threads.append(threading.Thread(target=lambda b=body: replies.append(self.post(path, b)), daemon=True))
                        threads[-1].start()
                        until(lambda: len(self.svc.turns) == i + 1)
                    self.assertEqual([r["priority"] for r in self.svc.slot_table()[1]], [-1, 0])
                    self.svc.fifo.release()
                    finish(self, threads)
                    self.assertEqual([code for code, _ in replies], [200, 200], replies)
                    prompts = [self.tok.decode(ids) for ids, _ in self.engine.requests]
                    self.assertEqual(["hasty" in p for p in prompts], [True, False])

    def test_an_urgent_request_runs_beside_an_ordinary_one(self):
        """Two slots, one kept: the ordinary requests run one at a time, the urgent one beside the first."""
        self.engine.batch, self.engine.priority_slots, self.engine.delay = 2, 1, 0.05
        for path in self.PATHS[:2]:
            with self.subTest(path=path):
                self.engine.requests.clear()
                self.engine.peak, done, threads = 0, [], []

                def go(name, **more):
                    t = threading.Thread(target=lambda: done.append((name, self.post(path, self.body(path, name, **more))[0])),
                                         daemon=True)
                    t.start()
                    threads.append(t)
                go("first")
                until(lambda: self.engine.busy == 1)
                go("second")
                until(lambda: len(self.engine.admission) == 1)
                time.sleep(0.1)
                self.assertEqual((self.engine.busy, len(self.engine.admission)), (1, 1))
                go("hasty", priority=-1)
                until(lambda: self.engine.urgent == 1)
                self.assertEqual((self.engine.busy, len(self.engine.admission)), (2, 1))
                finish(self, threads)
                self.assertEqual(sorted(done), [("first", 200), ("hasty", 200), ("second", 200)])
                prompts = [self.tok.decode(ids) for ids, _ in self.engine.requests]
                self.assertEqual([next(n for n in ("first", "second", "hasty") if n in p) for p in prompts],
                                 ["first", "hasty", "second"])
                self.assertEqual((self.engine.busy, self.engine.urgent, len(self.engine.admission)), (0, 0, 0))

    def test_the_console_names_kept_slots_and_priorities(self):
        for slots, kept, reserved in ((3, 1, [2]), (3, 2, [1, 2]), (3, 0, []), (2, 5, [1]), (0, 1, [])):
            with self.subTest(slots=slots, kept=kept):
                self.engine.batch, self.engine.priority_slots = slots, kept
                self.assertEqual([row["id"] for row in self.svc.slot_table()[0] if row["reserved"]], reserved)
        for more in ({}, {"priority": -1}, {"priority": "high"}):
            self.post(self.PATHS[0], self.body(self.PATHS[0], "hi", **more))
        self.assertEqual([r["priority"] for r in self.svc.monitor.snapshot()["requests"]], [0, -1, 0])   # newest first

    def test_a_running_slot_has_its_requests_priority(self):
        self.engine.batch, self.engine.delay = 2, 0.2
        for path in ("/v1/messages", "/v1/completions"):
            with self.subTest(path=path):
                t = threading.Thread(target=self.post, args=(path, self.body(path, "hasty", priority=-1)), daemon=True)
                t.start()
                until(lambda: any(r["is_processing"] for r in self.svc.slot_table()[0]))
                self.assertEqual([r["priority"] for r in self.svc.slot_table()[0]], [-1, None])
                finish(self, [t])
                self.assertEqual([r["priority"] for r in self.svc.slot_table()[0]], [None, None])

    def test_a_bad_value_is_a_400(self):
        for path in self.PATHS:
            for bad in ("high", 1.5, True):
                with self.subTest(path=path, bad=bad):
                    code, text = self.post(path, self.body(path, "hi", priority=bad))
                    self.assertEqual(code, 400)
                    self.assertIn("priority: expected an integer", text)
        self.assertEqual(self.engine.requests, [])


del ParallelCase, SlotLimits        # their own tests run in their own files


if __name__ == "__main__":
    unittest.main()
