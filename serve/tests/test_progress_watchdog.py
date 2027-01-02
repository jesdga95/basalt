"""Unchanged output must not extend a request's progress deadline.

The engine may keep writing transport and progress lines while a request is not moving.  PP and PL
carry the prompt's absolute position (generate/adapter.cpp: base + n), PT is written once per
request, RESUME once with the reused prefix, and a BT window always carries its tokens.  Only
forward progress moves the silence deadline; a queue that stays populated must not postpone the
expiry.  These tests use a fake clock and fake queues: no sleeps and no real watchdog waits.
"""
import os
import queue
import sys
import threading
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from serve.engine.errors import EngineSilent, EngineError  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.engine.process_control import (  # noqa: E402
    DeadlinePassed, ProgressDeadline, ProgressPump, _NO_LINE,
)


class FakeClock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now

    def tick(self, seconds):
        self.now += seconds


class FakeQueue:
    """A queue whose blocking get can feed an endless backlog and advance the fake clock per line."""

    def __init__(self, lines=(), endless=None, tick=0.0, clock=None):
        self.lines = list(lines)
        self.endless = endless
        self.tick = tick
        self.clock = clock
        self.gets = 0
        self.drains = 0

    def get(self, timeout=None):
        self.gets += 1
        if self.tick and self.clock is not None:
            # the clock only moves when someone asks for a line: a deterministic stand-in for time passing
            self.clock.tick(self.tick)
        if self.lines:
            return self.lines.pop(0)
        if self.endless is not None:
            return self.endless
        raise queue.Empty

    def get_nowait(self):
        self.drains += 1
        if self.lines:
            return self.lines.pop(0)
        if self.endless is not None:
            return self.endless
        raise queue.Empty

    def empty(self):
        return True                 # the admission flushes the slot queue; the loop then sees the endless feed


class IdleThenQueue:
    """A queue whose first line crosses the old deadline, then stays quiet for `idle` gets before the rest.

    `get_nowait()` also refuses to skip that quiet interval, so an expiring latch that was not revalidated cannot drain
    its way to the terminal line without the clock moving.  This models the real pump after progress has extended the
    deadline: the queue is empty for a short time, then the terminal line arrives.
    """

    def __init__(self, lines, *, tick, idle, idle_tick, clock):
        self.lines = list(lines)
        self.tick = tick
        self.idle = idle
        self.idle_tick = idle_tick
        self.clock = clock
        self.gets = 0
        self.drains = 0
        self.started = False

    def get(self, timeout=None):
        self.gets += 1
        if self.started:
            if self.idle:
                self.idle -= 1
                self.clock.tick(self.idle_tick)
                raise queue.Empty
            self.clock.tick(self.idle_tick)
        else:
            self.clock.tick(self.tick)
            self.started = True
        if self.lines:
            return self.lines.pop(0)
        raise queue.Empty

    def get_nowait(self):
        self.drains += 1
        if not self.started:
            self.started = True
            if self.lines:
                return self.lines.pop(0)
            raise queue.Empty
        if self.idle:
            self.idle -= 1
            self.clock.tick(self.idle_tick)
            raise queue.Empty
        if self.lines:
            return self.lines.pop(0)
        raise queue.Empty

    def empty(self):
        return True


class DeadlineSemantics(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()

    def deadline(self, silence=10.0, prompt_len=0):
        return ProgressDeadline(silence, prompt_len, now=self.clock)

    def test_pp_advances_only_past_the_high_water_position(self):
        d = self.deadline()
        self.assertTrue(d.pp(100, 0.0))
        self.assertEqual(d.progress_at, 1000.0)
        d.advance()                                   # a known moment; the next PP must move past 100
        self.assertFalse(d.pp(100, 0.0), "the same position is not progress")
        self.assertFalse(d.pp(50, 0.0), "a lower position is not progress")
        self.assertFalse(d.pp(100, 0.0), "alternating back to the high-water position is not progress")
        self.assertTrue(d.pp(150, 0.0))
        self.assertFalse(d.pp(100, 0.0))
        self.assertFalse(d.pp(150, 0.0))

    def test_pp_gives_the_next_chunk_its_own_allowance(self):
        d = self.deadline(silence=10.0)
        self.clock.tick(1.0)
        d.pp(1000, 100.0)                             # 10 s at 100 tok/s x PP_SLACK 3 = 30 s
        self.assertEqual(d.allow, 30.0)
        d.pp(1100, 100.0)                             # 1 s x 3 = 3 s: the 10 s silence wins
        self.assertEqual(d.allow, 10.0)
        small = self.deadline(silence=1.0)
        small.pp(1000, 100.0)                         # the 30 s chunk allowance beats the 1 s silence
        self.assertEqual(small.allow, 30.0)

    def test_pl_advances_only_past_the_high_water_position(self):
        d = self.deadline()
        self.assertTrue(d.live(100, 8000))
        self.assertFalse(d.live(100, 8000), "an identical display is not progress")
        self.assertFalse(d.live(50, 8000), "a backward display is not progress")
        self.assertTrue(d.live(200, 8000))
        self.assertFalse(d.live(100, 8000))
        self.assertFalse(d.live(200, 8000), "alternating back to the high-water position is not progress")
        self.assertTrue(d.live(300, 8000), "a valid next position is progress")
        self.assertTrue(d.live(400, 8000), "a new chunk continues the absolute position")

    def test_pt_resume_token_and_window(self):
        d = self.deadline()
        self.assertTrue(d.pt(500, 64))
        self.assertFalse(d.pt(500, 64), "a repeated PT is not progress")
        self.assertFalse(d.pt(500, 128), "the same token count with another max_new is not prompt progress")
        self.assertTrue(d.pt(501, 64), "a new tokenization is progress")
        self.assertFalse(d.pt(500, 64), "alternating back to a smaller PT is not progress")
        self.assertFalse(d.pt(501, 64), "a repeated high-water PT is not progress")
        self.assertFalse(d.pt(400, 64), "a decreasing PT is not progress")
        self.assertFalse(d.resume(0), "a zero reused prefix says nothing new")
        self.assertTrue(d.resume(100))
        self.assertFalse(d.resume(100), "a repeated RESUME is not progress")
        self.assertFalse(d.resume(50), "a smaller reused prefix is not progress")
        self.assertFalse(d.window(0), "a window with no tokens is not progress")
        self.assertTrue(d.window(1))
        self.assertTrue(d.token())

    def test_allowance_boundaries(self):
        d = self.deadline(silence=2.0, prompt_len=32768)
        self.assertAlmostEqual(d.allow, 2.0 + 32768 / 50.0)
        self.assertFalse(d.expired(self.clock.now + d.allow - 0.01))
        self.assertTrue(d.expired(self.clock.now + d.allow))
        off = self.deadline(silence=0.0)
        self.assertFalse(off.expired(self.clock.now + 10_000))
        self.assertEqual(off.wait(self.clock.now), 0.5)

    def test_another_slots_finished_window_is_progress_while_this_request_waits(self):
        d = self.deadline(silence=1.0)
        self.clock.tick(1.4)                          # past this request's own allowance
        self.assertTrue(d.expired(self.clock.now))
        other = self.clock.now - 0.2                  # another slot's window ended inside the wait
        self.assertFalse(d.expired(self.clock.now, batch_progress=other))
        self.assertEqual(d.deadline(batch_progress=other), other + d.allow)


class PumpTests(unittest.TestCase):
    def test_a_continuous_backlog_of_non_progress_lines_still_expires(self):
        clock = FakeClock()
        lines = FakeQueue(endless="INFO waiting", tick=0.2, clock=clock)
        d = ProgressDeadline(0.2, now=clock)
        pump = ProgressPump(lines, d, lambda: 0.0)
        with self.assertRaises(DeadlinePassed):
            for _ in range(400):
                pump.next()
                pump.note_line()
        self.assertLess(lines.gets + lines.drains, 350, "the pump must stop after a bounded drain")

    def test_a_terminal_already_received_is_returned_before_the_raise(self):
        clock = FakeClock()
        lines = FakeQueue(["INFO a", "INFO b", "INFO c", "DONE 1 1 0 1 stop"], tick=0.2, clock=clock)
        d = ProgressDeadline(0.2, now=clock)
        pump = ProgressPump(lines, d, lambda: 0.0)
        seen = []
        with self.assertRaises(DeadlinePassed):
            for _ in range(20):
                seen.append(pump.next())
                pump.note_line()
        self.assertIn("DONE 1 1 0 1 stop", seen)

    def test_genuine_progress_clears_the_drain(self):
        clock = FakeClock()
        lines = FakeQueue(["INFO a", "PP 100 1000 1 100.0"], tick=0.2, clock=clock)
        d = ProgressDeadline(0.2, now=clock)
        pump = ProgressPump(lines, d, lambda: 0.0)
        first = pump.next()
        pump.note_line()
        self.assertEqual(first, "INFO a")
        self.assertTrue(pump.expiring, "the INFO line alone must start the drain")
        self.assertEqual(pump.next(), "PP 100 1000 1 100.0")
        d.pp(100, 100.0)                             # the caller's PP handling
        pump.note_line()
        self.assertFalse(pump.expiring, "genuine progress ends the drain")

    def test_progress_noted_before_dispatch_does_not_poison_the_next_wait(self):
        """The callers note_line() when a line is received, before handling it; a line that then records genuine
        progress must clear the latch that the old deadline set."""
        clock = FakeClock()
        lines = FakeQueue(["PP 100 1000 1 100.0"], tick=0.2, clock=clock)
        d = ProgressDeadline(0.2, now=clock)
        pump = ProgressPump(lines, d, lambda: 0.0)
        self.assertEqual(pump.next(), "PP 100 1000 1 100.0")
        pump.note_line()                              # caller order: before handling; old deadline has just passed
        self.assertTrue(pump.expiring)
        d.pp(100, 100.0)                              # the handler extends the allowance
        self.assertIs(pump.next(), _NO_LINE)
        self.assertFalse(pump.expiring)
        self.assertEqual(pump.drained, 0)

    def test_progress_during_an_active_drain_resets_the_drain_from_the_caller_order(self):
        clock = FakeClock()
        lines = FakeQueue(["INFO a", "INFO b", "PP 100 1000 1 100.0"], tick=0.2, clock=clock)
        d = ProgressDeadline(0.2, now=clock)
        pump = ProgressPump(lines, d, lambda: 0.0)
        self.assertEqual(pump.next(), "INFO a")
        pump.note_line()
        self.assertTrue(pump.expiring)
        self.assertEqual(pump.next(), "INFO b")
        pump.note_line()
        self.assertEqual(pump.next(), "PP 100 1000 1 100.0")
        pump.note_line()                              # seen before handling: the latch is still set
        self.assertTrue(pump.expiring)
        self.assertEqual(pump.drained, 2)
        d.pp(100, 100.0)                              # the handler extends the allowance
        self.assertIs(pump.next(), _NO_LINE)
        self.assertFalse(pump.expiring)
        self.assertEqual(pump.drained, 0, "a renewed allowance resets the bounded-drain count")

    def test_shared_progress_clears_a_stale_latch_without_a_new_line(self):
        clock = FakeClock()
        lines = FakeQueue(["INFO a"], tick=0.2, clock=clock)
        d = ProgressDeadline(0.2, now=clock)
        shared = {"at": 0.0}
        pump = ProgressPump(lines, d, lambda: shared["at"])
        self.assertEqual(pump.next(), "INFO a")
        pump.note_line()
        self.assertTrue(pump.expiring)
        shared["at"] = clock.now - 0.05              # another slot's window ended inside this request's allowance
        self.assertIs(pump.next(), _NO_LINE)
        self.assertFalse(pump.expiring)

    def test_a_renewed_deadline_still_expires_when_no_more_progress_comes(self):
        clock = FakeClock()
        lines = FakeQueue(["PP 100 1000 1 100.0"], tick=0.2, clock=clock)
        d = ProgressDeadline(0.2, now=clock)
        pump = ProgressPump(lines, d, lambda: 0.0)
        self.assertEqual(pump.next(), "PP 100 1000 1 100.0")
        pump.note_line()
        d.pp(100, 100.0)                              # the renewed allowance is 3.0 s
        clock.tick(3.01)
        with self.assertRaises(DeadlinePassed):
            pump.next()

    def test_the_eof_sentinel_and_an_empty_queue_are_distinct(self):
        clock = FakeClock()
        d = ProgressDeadline(10.0, now=clock)
        lines = FakeQueue()
        pump = ProgressPump(lines, d, lambda: 0.0)
        self.assertIs(pump.next(), _NO_LINE)
        clock.tick(20.0)
        with self.assertRaises(DeadlinePassed):
            pump.next()
        eof = FakeQueue([None])
        self.assertIs(ProgressPump(eof, d, lambda: 0.0).next(), None)


class ControlReaderTest(unittest.TestCase):
    def _engine(self, lines):
        eng = object.__new__(ProcessEngine)
        eng.lines = lines
        eng.sent = []
        eng._send = eng.sent.append
        eng._ctl_mode = "solo"
        eng._ctl_result = None
        eng.progress = None
        eng.prefill_tok_s_mean = None
        eng._last_done = None
        eng._parse_done = lambda line: None
        eng.silence_s = 0.2
        eng.batch_progress = 0.0
        eng.proc = mock.Mock()
        eng.proc.poll.return_value = None
        eng.slot_cv = threading.Condition()
        eng.gen = 1
        eng.ended = False
        eng._batch_timeout = lambda proc, what: (_ for _ in ()).throw(EngineSilent(what))
        return eng

    def test_a_continuous_backlog_of_unchanged_lines_still_expires(self):
        clock = FakeClock()
        lines = FakeQueue(endless="INFO waiting", tick=0.2, clock=clock)
        eng = self._engine(lines)
        with mock.patch("time.monotonic", clock):
            gen = eng._control(threading.Event(), lambda t: None)
            with self.assertRaises(EngineSilent):
                for _ in range(400):
                    next(gen)
        self.assertLess(lines.gets + lines.drains, 350)

    def test_a_terminal_already_in_the_backlog_is_handled(self):
        clock = FakeClock()
        lines = FakeQueue(["INFO a", "INFO b", "DONE 1 1 0 1 stop"], tick=0.2, clock=clock)
        eng = self._engine(lines)
        with mock.patch("time.monotonic", clock):
            list(eng._control(threading.Event(), lambda t: None))
        self.assertEqual(eng._last_done, "DONE 1 1 0 1 stop")
        self.assertEqual(eng._ctl_result, ("done", None))

    def test_genuine_pp_progress_is_not_a_stall(self):
        clock = FakeClock()
        lines = FakeQueue([f"PP {i * 100} 1000 1 1000.0" for i in range(1, 61)], tick=0.1, clock=clock)
        eng = self._engine(lines)
        with mock.patch("time.monotonic", clock):
            gen = eng._control(threading.Event(), lambda t: None)
            seen = []
            for item in gen:
                seen.append(item)
                if len(seen) >= 60:
                    break
        self.assertEqual(len(seen), 60)
        self.assertIsNone(seen[0])

    def test_pp_across_the_old_deadline_then_a_short_idle_completes(self):
        clock = FakeClock()
        lines = IdleThenQueue(["PP 100 1000 1 100.0", "DONE 1 1 0 1 stop"],
                              tick=0.2, idle=2, idle_tick=0.05, clock=clock)
        eng = self._engine(lines)
        with mock.patch("time.monotonic", clock):
            out = list(eng._control(threading.Event(), lambda t: None))
        self.assertEqual(out, [None])
        self.assertEqual(eng._ctl_result, ("done", None))
        self.assertEqual(lines.drains, 0, "the stale latch must not enter the drain branch")

    def test_a_prompt_read_that_moves_is_shared_progress(self):
        # A slot preempted for a long read's KV room gets no window until the read ends (#3462): the read's own PP and
        # PL past their high-water positions are what the waiting slots' deadlines see.
        clock = FakeClock()
        lines = FakeQueue(["PL 100 1000", "PP 200 1000 1 100.0"], tick=0.1, clock=clock)
        eng = self._engine(lines)
        with mock.patch("time.monotonic", clock):
            gen = eng._control(threading.Event(), lambda t: None)
            next(gen)
            self.assertEqual(eng.batch_progress, clock.now)
            clock.tick(0.15)
            next(gen)
            self.assertEqual(eng.batch_progress, clock.now)

    def test_a_prompt_read_that_repeats_its_position_is_not_shared_progress(self):
        clock = FakeClock()
        lines = FakeQueue(["PP 100 1000 1 100.0", "PL 120 1000", "PP 100 1000 1 100.0", "PP 50 1000 1 100.0",
                           "PL 120 1000", "PL 110 1000"], tick=0.05, clock=clock)
        eng = self._engine(lines)
        with mock.patch("time.monotonic", clock):
            gen = eng._control(threading.Event(), lambda t: None)
            next(gen)
            next(gen)
            moved = eng.batch_progress
            for _ in range(4):
                clock.tick(0.01)
                next(gen)
        self.assertEqual(eng.batch_progress, moved, "a repeated or lower position must not keep the slots alive")

    def test_a_waiting_slot_outlives_a_read_longer_than_its_allowance(self):
        # The slot's own deadline (silence 0.2 s here) would pass during a 2 s read; the read's progress carries it.
        clock = FakeClock()
        lines = FakeQueue([f"PL {i * 10} 1000" for i in range(1, 21)], tick=0.1, clock=clock)
        eng = self._engine(lines)
        slot = ProgressDeadline(eng.silence_s, now=clock)
        with mock.patch("time.monotonic", clock):
            for _ in eng._control(threading.Event(), lambda t: None):
                self.assertFalse(slot.expired(clock.now, eng.batch_progress))
                if lines.gets >= 20:
                    break
        self.assertGreaterEqual(clock.now - slot.progress_at, 9 * eng.silence_s)

    def test_an_engine_error_is_still_raised(self):
        clock = FakeClock()
        lines = FakeQueue(["ERR the prompt does not fit"], tick=0.1, clock=clock)
        eng = self._engine(lines)
        with mock.patch("time.monotonic", clock):
            with self.assertRaises(EngineError):
                list(eng._control(threading.Event(), lambda t: None))


class FakeAdmission:
    """The admission queue the batch path asks for room: always grants it here."""

    waiters = room = ()

    def arrive(self, reply):
        return 1

    def kept_slots(self, priority, gen):
        return set()

    def leave(self, ticket):
        pass

    def room_leave(self, place):
        pass

    def room_may_ask(self, *args):
        return True

    def join(self, session, blocked=None, priority=0, goes_on=False):
        return 1

    def may_go(self, ticket, busy, kept):
        return True

    def room_refused(self, *args):
        pass


class BatchReaderTest(unittest.TestCase):
    def _engine(self, q):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ctl = threading.Lock()
        e.slot_cv = threading.Condition()
        e.admission = FakeAdmission()
        e.slot_ends = 0
        e.batch = 1
        e.max_context = 4096
        e.info = {"slot0_solo": 1}
        e.gen = 1
        e.slot_busy = [False]
        e.slot_held = [0]
        e.slot_epoch = [0]
        e.slot_used = [0.0]
        e.slot_order = [0]
        e.slot_owner = {}
        e.slot_thread = [None]
        e.slot_q = [q]
        e.slot_live = [None]
        e.waiting = 0
        e.ctl_epoch = 0
        e.silence_s = 0.2
        e._yielded = None
        e._ctl_erred = False
        e._send = lambda line, **kw: None
        e.alive = lambda: True
        e.eos_ids = lambda: set()
        e._hold_prompt = lambda ids, emb: (1, len(ids))
        e._meet = lambda handle, born: ([0], set())
        e.proc = mock.Mock()
        e.last = None
        e._note_bdone = lambda *a, **k: None
        e._bdone_last = lambda *a, **k: None
        e._carry_run = lambda *a, **k: None
        e._note_first_reused = lambda *a, **k: None
        e.prompt_progress = lambda: {}
        e.sampling_keys = lambda s: ""

        def take(cancel, prompt_size, after_epoch=None, **_kw):
            if False:
                yield None
            return True

        def control(cancel, on_tok, **kw):
            e._ctl_result = (1, 1)          # continues: the request moves into the batch slot
            if False:
                yield None

        e._take_control = take
        e._control = control
        e.pick_slot = lambda meet, size, session=None, pin_session=False, turns=None, prefer=None, **_kw: 0
        e._may_go_solo = lambda *a, **k: False
        e._release_control = lambda: None
        e._hold = lambda slot, size, **k: None
        e._count_window = lambda n: None
        e._batch_timeout = lambda proc, what: (_ for _ in ()).throw(EngineSilent(what))
        return e

    def test_a_continuous_backlog_of_the_slot_queue_still_expires(self):
        clock = FakeClock()
        q = FakeQueue(endless="INFO waiting", tick=0.2, clock=clock)
        e = self._engine(q)
        with mock.patch("time.monotonic", clock):
            with self.assertRaises(EngineSilent):
                list(e._generate_batched([1, 2, 3], {"handle": 1, "gen": 1}, 3, 4, {},
                                         threading.Event(), None, None, None))
        self.assertLess(q.gets + q.drains, 350, "the batch reader must stop after a bounded drain")

    def test_bt_across_the_old_deadline_then_a_short_idle_completes(self):
        clock = FakeClock()
        q = IdleThenQueue(["BT 0 90", "BDONE 0 1 stop"], tick=0.2, idle=2, idle_tick=0.05, clock=clock)
        e = self._engine(q)
        e.batch_progress = 0.0                 # the per-request clock.window(), not shared progress, must clear the latch
        with mock.patch("time.monotonic", clock):
            tokens = list(e._generate_batched([1, 2, 3], {"handle": 1, "gen": 1}, 3, 4, {},
                                              threading.Event(), None, None, None))
        self.assertEqual(tokens, [90])
        self.assertEqual(q.drains, 0, "the stale latch must not enter the drain branch")


class FakeProc:
    def __init__(self, lines):
        self.stdout = iter(lines)

    def terminate(self):
        pass


class SlotReaderProgressTest(unittest.TestCase):
    """The process reader's batch_progress update: only a real slot window or completion is shared progress."""

    def _reader_engine(self, lines):
        e = object.__new__(ProcessEngine)
        e.proc = FakeProc(lines)
        e.lines = queue.Queue()
        e.prompt_q = queue.Queue()
        e.trace_q = queue.Queue()
        e.cache_q = queue.Queue()
        e.slot_q = [queue.Queue()]
        e.console = types.SimpleNamespace(feed=lambda line: None)
        e.conversation = {}
        e.conversation_totals = None
        e.slot_cv = threading.Condition()
        e.slot_ends = 0
        e.batch_progress = 0.0
        e.ended = False
        e.info = {}
        e.log = None
        return e

    def _pump(self, e, clock):
        with mock.patch("time.monotonic", clock):
            e._pump()

    def test_only_a_token_bearing_bt_or_a_bdone_refreshes_batch_progress(self):
        for line, expected in (("BP 0 1 2", False), ("BT 0", False), ("INFO waiting", False),
                               ("BT 0 90", True), ("BDONE 0 10 stop", True)):
            clock = FakeClock(1000.0)
            e = self._reader_engine([line])
            self._pump(e, clock)
            self.assertEqual(e.batch_progress > 0, expected, line)

    def test_non_progress_slot_lines_cannot_bypass_the_pump(self):
        clock = FakeClock(1000.0)
        e = self._reader_engine(["BP 0 1 2", "BT 0", "INFO waiting"])
        self._pump(e, clock)
        self.assertEqual(e.batch_progress, 0.0)
        deadline = ProgressDeadline(0.2, now=clock)
        lines = FakeQueue(endless="INFO waiting", tick=0.2, clock=clock)
        pump = ProgressPump(lines, deadline, lambda: e.batch_progress)
        with self.assertRaises(DeadlinePassed):
            for _ in range(400):
                pump.next()
                pump.note_line()
        self.assertLess(lines.gets + lines.drains, 350)

    def test_a_genuine_bt_extends_the_shared_allowance(self):
        clock = FakeClock(1000.0)
        e = self._reader_engine(["BT 0 90"])
        self._pump(e, clock)
        self.assertEqual(e.batch_progress, 1000.0)
        deadline = ProgressDeadline(0.2, now=clock)
        clock.tick(0.15)
        e.proc = FakeProc(["BT 0 91"])
        self._pump(e, clock)
        self.assertAlmostEqual(e.batch_progress, 1000.15)
        self.assertFalse(deadline.expired(1000.3, e.batch_progress))
        self.assertTrue(deadline.expired(1000.3, 0.0))

    def test_a_wait_heartbeat_refreshes_batch_progress(self):
        clock = FakeClock(1000.0)
        e = self._reader_engine(["WAIT 0 1234"])
        self._pump(e, clock)
        self.assertEqual(e.batch_progress, 1000.0)
        deadline = ProgressDeadline(0.2, now=clock)
        self.assertFalse(deadline.expired(1000.15, e.batch_progress))
        self.assertTrue(deadline.expired(1000.25, 0.0))


if __name__ == "__main__":
    unittest.main()
