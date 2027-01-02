"""A reply of several passes keeps its place in line and its slot between them."""
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest import mock

from serve.engine.errors import EngineDied
from serve.engine.slots import Reply
from serve.tests.test_priority import EngineCase, finish, until


class Passes(EngineCase):
    """A reply of several engine passes: here the thinking budget ends the first."""
    SLOTS = {"continuous": True, "slot0_solo": True, "solo_any": True}

    def reply(self, name, size, **more):
        return self.later(f"LONGREPLY {name}" + "x" * size, path="/v1/messages", max_tokens=200,
                          thinking={"type": "enabled", "budget_tokens": 20}, **more)

    def run_pass(self, prompt, priority=0, **kw):
        t = threading.Thread(target=lambda: list(self.engine.generate(list(prompt), 8, {"priority": priority}, threading.Event(), **kw)),
                             daemon=True)
        t.start()
        return t

    def pause(self):
        """Holds the first reply between its passes, until the test sets the second event."""
        between, go, real = threading.Event(), threading.Event(), self.svc._continuation

        def paused(**kw):
            if not between.is_set():
                between.set()
                go.wait(10)
            return real(**kw)
        self.svc._continuation = paused
        return between, go

    def order(self):
        """The replies by prompt length, in the order their passes ran: a second pass extends the first by under 200."""
        return "".join("ABCD"[(int(f[2]) - 200) // 400] for f in map(str.split, self.log.read_text().splitlines())
                       if f[0] in ("BGEN", "SGEN"))

    def test_the_next_pass_runs_before_those_that_wait(self):
        for modes in (self.SLOTS, {"slot0_solo": True, "solo_any": True}):
            with self.subTest(modes=modes), self.engine_with(2, **modes):
                self.engine.priority_slots = 1
                between, go = self.pause()
                threads = [self.reply("", 100)]
                self.assertTrue(between.wait(10))
                for n in (1, 2, 3):
                    threads.append(self.reply("", 100 + 400 * n))
                    until(lambda: len(self.engine.admission) == n)
                time.sleep(0.6)                                             # past the waiters' own look at the slots
                self.assertEqual(self.order(), "A")
                go.set()
                finish(self, threads)
                self.assertEqual(self.order(), "AABBCCDD")
                self.assertIdle()

    def test_a_long_read_gives_way_to_the_next_pass_of_a_reply(self):
        self.start(2, continuous=True)
        stamps = {}
        with self.engine.reply_place(stamps, 0):
            finish(self, [self.run_pass(b"a" * 100, stamps=stamps)])
            long = self.run_pass(b"b" * 4000)
            until(lambda: len(self.runs()) == 2)
            finish(self, [self.run_pass(b"a" * 150, stamps=stamps), long])  # only the reply's own slot is free
        self.assertIn("YIELD", self.log.read_text())
        self.assertIdle()

    def test_a_reply_that_moves_gives_its_old_slot_up_before_it_reads(self):
        self.start(2, continuous=True)
        e, stamps = self.engine, {}
        with e.reply_place(stamps, 0):
            finish(self, [self.run_pass(b"a" * 100, stamps=stamps)])
            old = stamps["reply"].slot
            with e.slot_cv:
                e.slot_busy[old] = True                                     # a more urgent request took it
            long = self.run_pass(b"b" * 4000, stamps=stamps)
            until(lambda: len(self.runs()) == 2)
            with e.slot_cv:
                e.slot_busy[old] = False
                e.slot_cv.notify_all()
            finish(self, [self.run_pass(b"f" * 60), long])
        self.assertIn("YIELD", self.log.read_text())
        self.assertIdle()

    def test_without_kept_slots_each_goes_on_in_its_own(self):
        self.start(2, **self.SLOTS)
        threads = []
        for n in range(4):
            threads.append(self.reply("", 100 + 400 * n))
            until(lambda: len(self.runs()) + len(self.engine.admission) > n)
        finish(self, threads)
        slots = {}
        for name, (slot, _) in zip(self.order(), self.runs()):
            slots.setdefault(name, []).append(slot)
        self.assertEqual({name: len(set(s)) for name, s in slots.items()}, dict.fromkeys("ABCD", 1), slots)
        for name in "AB":                                                   # both passes before any that waited
            self.assertLess(self.order().rindex(name), min(self.order().index(c) for c in "CD"), self.order())
        self.assertIdle()

    def test_a_more_urgent_request_takes_the_slot_between_two_passes(self):
        self.start(2, **self.SLOTS)
        self.engine.priority_slots = 1
        between, go = self.pause()
        first = self.reply("", 100)
        self.assertTrue(between.wait(10))
        with self.engine.slot_cv:
            self.engine.slot_busy[1] = True                                 # the kept slot runs another urgent one
        waiting = self.reply("", 500)
        until(lambda: len(self.engine.admission) == 1)
        self.ask("x" * 1100, -1)
        self.assertEqual(self.order(), "AC")
        go.set()
        finish(self, [first, waiting])
        self.assertEqual(self.order(), "ACABB")
        self.busy()
        self.assertIdle()

    def test_the_next_pass_needs_no_new_place_for_its_prompt(self):
        self.start(2, **self.SLOTS)
        e = self.engine
        between, go = self.pause()
        first = self.reply("", 100)
        self.assertTrue(between.wait(10))
        others = [object() for _ in range(64 + 4 * 2 - len(e.prompt_permits))]
        with e.slot_cv:
            e.prompt_permits.update((p, e.gen) for p in others)
        go.set()
        finish(self, [first])
        for p in others:
            e._release_prompt(p)
        self.assertEqual(self.order(), "AA")
        self.assertIdle()

    def test_the_slot_is_free_again_when_the_reply_ends_between_two_passes(self):
        def error(cancel):
            raise ValueError("between two passes")

        def restart(cancel):
            real = subprocess.Popen
            script = str(Path(self.tmp.name) / "fake_engine.py")
            with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, script, *cmd[1:]], **kw)):
                self.engine.restart()
        ends = {"cancel": threading.Event.set, "error": error, "restart": restart, "client gone": None}
        for name, end in ends.items():
            with self.subTest(end=name), self.engine_with(2, **self.SLOTS):
                self.engine.priority_slots = 1
                between, go, cancel = threading.Event(), threading.Event(), threading.Event()
                real = self.svc._continuation

                def continuation(**kw):
                    between.set()
                    go.wait(10)
                    if end:
                        end(cancel)
                    return real(**kw)
                self.svc._continuation = continuation
                ids = self.svc.tok.encode("LONGREPLY" + "x" * 291)
                events = self.svc.run(ids, True, None, 200, {"thinking_budget_tokens": 20}, cancel)

                def consume():
                    try:
                        for _ in events:
                            if end is None and between.is_set():
                                break                                       # it leaves on the first event after the pass
                    except (ValueError, EngineDied):
                        pass
                    events.close()
                reply = threading.Thread(target=consume, daemon=True)
                reply.start()
                self.assertTrue(between.wait(10))
                waiting = self.later("x" * 500)
                until(lambda: len(self.engine.admission) == 1)
                go.set()
                finish(self, [reply, waiting])
                self.svc._continuation = real
                self.assertIdle()

    def test_the_next_pass_does_not_wait_for_the_read_of_a_request_that_waits_for_its_slot(self):
        """Both start the same, and an urgent request in between took what the slot held of it."""
        self.start(2, prefix=True, left=True, ready=8192, **self.SLOTS)
        e, start, stamps = self.engine, b"s" * 3000, {}
        e.priority_slots = 1
        with e.reply_place(stamps, 0):
            finish(self, [self.run_pass(start + b"first", stamps=stamps)])
            with e.slot_cv:
                e.slot_busy[1] = True                                       # the kept slot runs another urgent one
            waiting = self.run_pass(start + b"waits")
            until(lambda: len(e.admission) == 1)
            finish(self, [self.run_pass(b"u" * 300, -1)])
            finish(self, [self.run_pass(start + b"goes on", stamps=stamps)])
        finish(self, [waiting])
        self.assertEqual([size for _, size in self.runs()], [3005, 300, 3007, 3005])
        self.busy()
        self.assertIdle()

    def test_one_that_waits_for_a_kept_slot_leaves_the_others_to_those_behind_it(self):
        self.start(3, **self.SLOTS)
        e, stamps = self.engine, {}
        with e.reply_place(stamps, 0):
            finish(self, [self.run_pass(b"a" * 100, session="s", stamps=stamps)])
            pinned = self.run_pass(b"p" * 200, session="s", pin_session=True)
            until(lambda: len(e.admission) == 1)
            other = self.run_pass(b"o" * 300)
            other.join(5)
            self.assertFalse(other.is_alive())
            finish(self, [self.run_pass(b"a" * 150, session="s", pin_session=True, stamps=stamps)])
            self.assertTrue(pinned.is_alive())
        finish(self, [pinned])
        runs = self.runs()
        self.assertEqual([size for _, size in runs], [100, 300, 150, 200])
        self.assertEqual(len({slot for slot, size in runs if size != 300}), 1, runs)
        self.assertIdle()

    def test_a_pinned_session_waits_for_the_next_pass_in_its_slot(self):
        self.start(3, **self.SLOTS)
        e, reply = self.engine, Reply()
        with e.slot_cv:
            e.claim_slot(0, "s")
            reply.slot, reply.gen = 0, e.gen
            e.admission.replies.append(reply)
            picks = [e.pick_slot([0, 0, 0], 100, "s", pin_session=True, goes_on=goes_on) for goes_on in (False, True)]
            other = e.pick_slot([0, 0, 0], 100, "s")
            e.admission.replies.remove(reply)
        self.assertEqual(picks, [None, 0])
        self.assertIn(other, (1, 2))

    def test_a_client_that_takes_nothing_gives_the_slot_up(self):
        self.start(2, **self.SLOTS)
        self.engine.priority_slots = 1
        between, go = self.pause()
        with mock.patch.object(Reply, "KEEP_S", 0.5):
            first = self.reply("", 100)
            self.assertTrue(between.wait(10))
            began = time.monotonic()
            self.ask("x" * 700)
            self.assertLess(time.monotonic() - began, 5)                    # woken by the end of the hold
            self.assertEqual(self.order(), "AB")
            go.set()
            finish(self, [first])
        self.assertEqual(self.order(), "ABA")
        self.assertIdle()
