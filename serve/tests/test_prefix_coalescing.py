"""Long prompt followers through the real scheduler and a controlled protocol engine."""
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.errors import EngineDied, EngineError
from serve.engine.process import ProcessEngine, WakeEvent
from serve.engine.process_prefix import PrefixFlight, prefix_key
from serve.prompt import PromptText
from serve.tests import test_parallel
from serve.util.text import ByteTokenizer


class RequestThread(threading.Thread):
    def __init__(self, engine, ids, *, cancel=None, sampling=None, session=None, pin=False):
        super().__init__(daemon=True)
        self.engine, self.ids = engine, ids
        self.cancel = cancel or WakeEvent()
        self.sampling, self.session, self.pin = sampling or {}, session, pin
        self.events, self.error, self.last = [], None, {}

    def run(self):
        try:
            self.events = []
            for item in self.engine.generate(self.ids, 32, self.sampling, self.cancel,
                                             session=self.session, pin_session=self.pin):
                self.events.append(item)
            self.last = dict(self.engine.last)
        except BaseException as exc:
            self.error = exc

    @property
    def tokens(self):
        return [t for t in self.events if t is not None]


class PrefixCoalescing(test_parallel.ParallelCase):
    def start_prefix(self, slots=6, *, gate=False, continuous=True, left=False):
        self.workers = []
        self.start(slots, ready=200000, reuse=True, prefix=True, prefill_gate=gate,
                   continuous=continuous, slot_cache=True, left=left)

    def worker(self, ids, **kwargs):
        worker = RequestThread(self.engine, ids, **kwargs)
        self.workers.append(worker)
        worker.start()
        return worker

    def wait_for(self, condition, why, seconds=10):
        end = time.monotonic() + seconds
        while not condition():
            self.assertLess(time.monotonic(), end, why)
            time.sleep(0.005)

    def reads(self):
        if not self.log.exists():
            return []
        return [(int(words[2]), int(words[3])) for words in
                (line.split() for line in self.log.read_text().splitlines()) if words[:1] == ["READ"]]

    def joined(self, workers, errors=()):
        for worker in workers:
            worker.join(15)
            self.assertFalse(worker.is_alive(), "a request did not finish")
            if worker not in errors:
                self.assertIsNone(worker.error)
                if not worker.cancel.is_set():
                    self.assertEqual(worker.tokens, list(b"ok, done.") + [257])

    def clean(self):
        self.wait_for(lambda: not any(self.engine.slot_busy), "all slots free")
        e = self.engine
        self.assertEqual((e.waiting, e.wait_lens, getattr(e, "prefix_waiting", 0)), (0, [], 0))
        self.assertEqual((len(e.admission), len(e.admission.room)), (0, 0))
        self.assertEqual(getattr(e, "prefix_flights", []), [])
        self.assertEqual(getattr(e, "prompt_waiting", 0), 0)
        self.assertEqual(getattr(e, "prompt_permits", {}), {})
        self.assertEqual(getattr(e, "prompt_waiters", []), [])
        self.assertFalse(e.ctl.locked())
        self.assertEqual(e.queue_depth(), 0)

    def tearDown(self):
        if getattr(self, "engine", None) and self.engine.alive():
            self.engine._send("PREFILL ok")
        for worker in getattr(self, "workers", []):
            if worker.is_alive():
                worker.cancel.set()
                worker.join(5)
        super().tearDown()

    def cold(self, prompts):
        self.start_prefix(gate=True)
        first = self.worker(prompts[0])
        self.wait_for(lambda: len(self.reads()) == 1, "leader entered prefill")
        rest = [self.worker(ids) for ids in prompts[1:]]
        self.wait_for(lambda: getattr(self.engine, "prefix_waiting", 0) == len(rest), "followers coalesced")
        self.assertEqual(self.reads(), [(len(prompts[0]), 0)])
        self.assertEqual(sum(self.engine.slot_busy), 1)
        self.assertEqual((self.engine.waiting, len(self.engine.admission), len(self.engine.admission.room)), (0, 0, 0))
        self.engine._send("PREFILL ok")
        self.joined([first, *rest])
        self.clean()
        return first, rest

    def test_cold_six_identical_long_prompts_read_once(self):
        prompt = [11] * 97171
        self.cold([prompt] * 6)
        self.assertEqual(self.reads(), [(97171, 0)] + [(97171, 97170)] * 5)

    def test_cold_six_shared_prefixes_read_the_shared_part_once(self):
        shared = [11] * 16384
        self.cold([shared + [21 + i] * 512 for i in range(6)])
        self.assertEqual(self.reads(), [(16896, 0)] + [(16896, 16384)] * 5)

    def test_six_stages_have_no_redundant_full_read(self):
        self.start_prefix()
        prompt, before = [11] * 97171, 0
        for stage, copies in enumerate((1, 1, 3, 6, 6, 1)):
            with self.subTest(stage=stage + 1):
                jobs = [self.worker(prompt) for _ in range(copies)]
                self.joined(jobs)
                rows = self.reads()[before:]
                self.assertEqual(len(rows), copies)
                self.assertEqual([reused for _, reused in rows], [0] if stage == 0 else [97170] * copies)
                before += copies
                self.clean()

    def test_solo_leader_moves_to_batch_before_followers_read(self):
        self.start_prefix(gate=True, continuous=False)
        prompt = [11] * 97171
        first = self.worker(prompt)
        self.wait_for(lambda: self.reads(), "solo leader entered prefill")
        rest = [self.worker(prompt) for _ in range(4)]
        self.wait_for(lambda: getattr(self.engine, "prefix_waiting", 0) == 4, "solo followers wait")
        self.engine._send("PREFILL ok")
        self.joined([first, *rest])
        rows = self.reads()
        self.assertEqual(sum(reused == 0 for _, reused in rows), 1, rows)
        kinds = [line.split()[0] for line in self.log.read_text().splitlines()]
        self.assertEqual(kinds[0], "GEN")
        self.assertIn("BGEN", kinds)
        self.clean()

    def test_short_identical_prompts_do_not_join_a_prefix_wait(self):
        self.start_prefix(gate=True)
        first = self.worker([11] * 128)
        self.wait_for(lambda: self.reads(), "first short read")
        other = self.worker([11] * 128)
        self.wait_for(lambda: self.engine.waiting == 1, "ordinary control waiter")
        self.assertEqual(getattr(self.engine, "prefix_waiting", 0), 0)
        self.assertEqual(getattr(self.engine, "prefix_flights", []), [])
        self.engine._send("PREFILL ok")
        self.joined([first, other])
        self.clean()

    def test_unrelated_short_request_passes_followers_and_a_yielded_leader(self):
        self.start_prefix(gate=True)
        prompt = [11] * 97171
        first = self.worker(prompt)
        self.wait_for(lambda: self.reads(), "long leader entered prefill")
        followers = [self.worker(prompt) for _ in range(3)]
        self.wait_for(lambda: getattr(self.engine, "prefix_waiting", 0) == 3, "three followers wait")
        short = self.worker([19] * 64)
        self.wait_for(lambda: self.engine.waiting == 1, "short request waits for control")
        self.assertEqual(len(self.engine.admission), 0)
        self.engine._send("PREFILL ok")
        self.joined([first, *followers, short])
        rows = self.reads()
        self.assertEqual(rows[1][0], 64, rows)
        self.assertTrue(any(line.startswith("YIELD ") for line in self.log.read_text().splitlines()))
        self.assertEqual(sum(reused == 0 and size == 97171 for size, reused in rows), 1, rows)
        self.clean()

    def test_a_much_shorter_shared_prefix_keeps_yield_priority(self):
        self.start_prefix(gate=True)
        first = self.worker([11] * 97171)
        self.wait_for(lambda: self.reads(), "long leader entered prefill")
        follower = self.worker([11] * 16384 + [19] * 512)
        self.wait_for(lambda: self.engine.waiting == 1, "short shared request waits for control")
        self.assertEqual(getattr(self.engine, "prefix_waiting", 0), 0)
        self.engine._send("PREFILL ok")
        self.joined([first, follower])
        self.assertEqual(self.reads()[1][0], 16896)
        self.assertTrue(any(line.startswith("YIELD ") for line in self.log.read_text().splitlines()))
        self.clean()

    def test_cancelled_leader_promotes_one_follower(self):
        self.start_prefix(gate=True)
        prompt = [11] * 32769
        first = self.worker(prompt)
        self.wait_for(lambda: self.reads(), "leader entered prefill")
        rest = [self.worker(prompt) for _ in range(2)]
        self.wait_for(lambda: getattr(self.engine, "prefix_waiting", 0) == 2, "followers wait")
        first.cancel.set()
        self.wait_for(lambda: len(self.reads()) == 2, "a follower took leadership")
        self.assertEqual(self.reads(), [(32769, 0), (32769, 0)])
        self.assertEqual(getattr(self.engine, "prefix_waiting", 0), 1)
        self.engine._send("PREFILL ok")
        self.joined([first, *rest])
        self.assertEqual(first.tokens, [])
        self.assertEqual(self.reads()[-1], (32769, 32768))
        self.clean()

    def test_failed_leader_wakes_followers(self):
        self.start_prefix(gate=True)
        prompt = [11] * 32769
        first = self.worker(prompt)
        self.wait_for(lambda: self.reads(), "leader entered prefill")
        rest = [self.worker(prompt) for _ in range(2)]
        self.wait_for(lambda: getattr(self.engine, "prefix_waiting", 0) == 2, "followers wait")
        self.engine._send("PREFILL error")
        self.joined([first, *rest], errors=(first,))
        self.assertIsInstance(first.error, EngineError)
        self.assertEqual(self.reads(), [(32769, 0), (32769, 0), (32769, 32768)])
        self.clean()

    def test_bwait_releases_the_flight_and_retries(self):
        self.start_prefix(gate=True)
        prompt = [11] * 32769
        first = self.worker(prompt)
        self.wait_for(lambda: self.reads(), "leader entered prefill")
        rest = [self.worker(prompt) for _ in range(2)]
        self.wait_for(lambda: getattr(self.engine, "prefix_waiting", 0) == 2, "followers wait")
        self.engine._send("PREFILL wait")
        self.joined([first, *rest])
        self.assertIn("BWAIT", [line.split()[0] for line in self.log.read_text().splitlines()])
        self.assertEqual(sum(reused == 0 for _, reused in self.reads()), 2)  # refused attempt and successful leader
        self.clean()

    def test_follower_cancel_has_no_ticket_slot_or_control_to_release(self):
        self.start_prefix(gate=True)
        first = self.worker([11] * 32769)
        self.wait_for(lambda: self.reads(), "leader entered prefill")
        follower = self.worker([11] * 32769)
        self.wait_for(lambda: getattr(self.engine, "prefix_waiting", 0) == 1, "follower waits")
        start = time.monotonic()
        follower.cancel.set()
        self.joined([follower])
        self.assertLess(time.monotonic() - start, 0.5)
        self.assertEqual(getattr(self.engine, "prefix_waiting", 0), 0)
        self.assertEqual((len(self.engine.admission), self.engine.waiting, sum(self.engine.slot_busy)), (0, 0, 1))
        self.engine._send("PREFILL ok")
        self.joined([first])
        self.clean()

    def test_waiting_follower_keeps_heartbeat_yields(self):
        self.start_prefix(gate=True)
        self.engine.PREFIX_BEAT_S = 0.02
        first = self.worker([11] * 32769)
        self.wait_for(lambda: self.reads(), "leader entered prefill")
        follower = self.worker([11] * 32769)
        self.wait_for(lambda: follower.events.count(None) >= 2, "follower heartbeats continue")
        self.assertEqual(len(self.reads()), 1)
        self.engine._send("PREFILL ok")
        self.joined([first, follower])
        self.clean()

    def test_closing_a_waiting_follower_releases_its_registration(self):
        self.start_prefix(gate=True)
        first = self.worker([11] * 32769)
        self.wait_for(lambda: self.reads(), "leader entered prefill")
        follower = self.engine.generate([11] * 32769, 32, {}, WakeEvent())
        self.assertIsNone(next(follower))
        self.assertEqual(getattr(self.engine, "prefix_waiting", 0), 1)
        follower.close()
        self.assertEqual(getattr(self.engine, "prefix_waiting", 0), 0)
        self.assertEqual(len(self.engine.prefix_flights), 1)
        self.engine._send("PREFILL ok")
        self.joined([first])
        self.clean()

    def test_waiting_followers_attach_to_restarted_engine(self):
        self.start_prefix(gate=True)
        first = self.worker([11] * 32769)
        self.wait_for(lambda: self.reads(), "leader entered prefill")
        rest = [self.worker([11] * 32769) for _ in range(2)]
        self.wait_for(lambda: getattr(self.engine, "prefix_waiting", 0) == 2, "followers wait")
        e, born = self.engine, self.engine.gen
        with e.slot_cv:
            e.starting = True
        e.proc.kill()
        e.proc.wait(timeout=5)
        script, real = Path(self.tmp.name) / "fake_engine.py", subprocess.Popen
        with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            e.restart(tries=1)
        self.assertGreater(e.gen, born)
        self.wait_for(lambda: len(self.reads()) == 2, "a new leader entered prefill")
        self.wait_for(lambda: getattr(e, "prefix_waiting", 0) == 1, "a new follower coalesced")
        e._send("PREFILL ok")
        self.joined([first, *rest], errors=(first,))
        self.assertIsInstance(first.error, EngineDied)
        self.assertEqual(self.reads(), [(32769, 0), (32769, 0), (32769, 32768)])
        self.clean()

    def test_a_dead_engine_wakes_every_waiter(self):
        self.start_prefix(gate=True)
        first = self.worker([11] * 32769)
        self.wait_for(lambda: self.reads(), "leader entered prefill")
        rest = [self.worker([11] * 32769) for _ in range(2)]
        self.wait_for(lambda: getattr(self.engine, "prefix_waiting", 0) == 2, "followers wait")
        self.engine.proc.kill()
        self.engine.proc.wait(timeout=5)
        self.joined([first, *rest], errors=(first, *rest))
        self.assertTrue(all(isinstance(job.error, EngineDied) for job in [first, *rest]))
        self.clean()

    def test_more_requests_than_held_handles_wait_without_evicting_the_leader(self):
        self.start_prefix(slots=2, gate=True)
        cap, prompt = 64 + 4 * self.engine.batch, [11] * 2049
        first = self.worker(prompt)
        self.wait_for(lambda: self.reads(), "leader entered prefill")
        rest = [self.worker(prompt) for _ in range(cap)]
        self.wait_for(lambda: getattr(self.engine, "prompt_waiting", 0) == 1, "held prompt table is full", seconds=20)
        self.wait_for(lambda: getattr(self.engine, "prefix_waiting", 0) == cap - 1, "held followers wait", seconds=20)
        self.assertEqual(len(self.engine.prompt_permits), cap)
        self.assertEqual(sum(self.engine.slot_busy), 1)
        self.assertEqual((self.engine.waiting, len(self.engine.admission)), (0, 0))
        self.engine._send("PREFILL ok")
        self.joined([first, *rest])
        self.assertEqual(self.reads(), [(2049, 0)] + [(2049, 2048)] * cap)
        self.clean()

    def test_cancelled_waiter_for_a_prompt_handle_leaves_no_permit(self):
        self.start_prefix(gate=True)
        e = self.engine
        permits = [object() for _ in range(64 + 4 * e.batch)]
        with e.slot_cv:
            e.prompt_permits = {permit: e.gen for permit in permits}
        waiting = self.worker([11] * 8193)
        self.wait_for(lambda: getattr(e, "prompt_waiting", 0) == 1, "request waits for a handle")
        waiting.cancel.set()
        self.joined([waiting])
        self.assertEqual(len(e.prompt_permits), len(permits))
        self.assertEqual(self.reads(), [])
        for permit in permits:
            e._release_prompt(permit)
        self.clean()

    def test_one_running_slot_never_joins_a_prefix_flight(self):
        self.start_prefix(slots=1)
        jobs = [self.worker([11] * 8193) for _ in range(2)]
        self.joined(jobs)
        self.assertEqual(self.engine.batch, 1)
        self.assertEqual(getattr(self.engine, "prefix_flights", []), [])
        self.clean()

    def test_pinned_followers_do_not_block_another_session(self):
        self.start_prefix(gate=True)
        prompt = [11] * 32769
        first = self.worker(prompt, session="one", pin=True)
        self.wait_for(lambda: self.reads(), "pinned leader entered prefill")
        follower = self.worker(prompt, session="one", pin=True)
        self.wait_for(lambda: getattr(self.engine, "prefix_waiting", 0) == 1, "pinned follower waits")
        short = self.worker([19] * 64, session="two", pin=True)
        self.wait_for(lambda: self.engine.waiting == 1, "other session waits for control")
        self.engine._send("PREFILL ok")
        self.joined([first, follower, short])
        self.assertEqual(sum(owner == "one" for owner in self.engine.slot_owner.values()), 1)
        self.assertIn("two", self.engine.slot_owner.values())
        self.assertEqual(self.reads()[1][0], 64)
        self.clean()

    def test_text_prompts_are_compared_by_the_engine_without_python_tokenization(self):
        self.start_prefix(gate=True)
        tok = ByteTokenizer()
        prompts = [PromptText(tok, "a" * 8192 + str(i)) for i in range(3)]
        with mock.patch.object(tok, "encode", side_effect=AssertionError("server tokenized the prompt")):
            first = self.worker(prompts[0])
            self.wait_for(lambda: self.reads(), "text leader entered prefill")
            rest = [self.worker(p) for p in prompts[1:]]
            self.wait_for(lambda: getattr(self.engine, "prefix_waiting", 0) == 2, "text followers wait")
            self.engine._send("PREFILL ok")
            self.joined([first, *rest])
        self.assertEqual(self.reads(), [(8193, 0), (8193, 8192), (8193, 8192)])
        self.clean()

    def test_the_next_turn_of_a_held_conversation_waits_for_no_shared_start(self):
        self.start_prefix(gate=True, left=True)
        self.engine._send("PREFILL ok")
        tok, head = ByteTokenizer(), "a" * 8192
        chat = head + "b" * 4000
        self.joined([self.worker(PromptText(tok, chat))])
        self.engine._send("PREFILL hold")
        other = self.worker(PromptText(tok, head + "c" * 9000))
        self.wait_for(lambda: len(self.reads()) == 2, "another conversation reads the start they share")
        turn = self.worker(PromptText(tok, chat + "next"))
        self.wait_for(lambda: self.engine.waiting == 1, "the next turn stands in the line")
        self.assertEqual(getattr(self.engine, "prefix_waiting", 0), 0, "it waits for a start its own slot holds")
        self.engine._send("PREFILL ok")
        self.joined([other, turn])
        self.clean()

    def test_context_failure_before_admission_releases_the_flight(self):
        self.start_prefix()
        failed = self.worker(PromptText(ByteTokenizer(), "a" * 200001))
        self.joined([failed], errors=(failed,))
        self.assertIsInstance(failed.error, ValueError)
        self.assertEqual(self.reads(), [])
        self.clean()


class PrefixKeys(unittest.TestCase):
    def test_ready_process_waits_for_restart_publication_before_control_is_owned(self):
        from serve.engine.process import ProcessEngine
        e = ProcessEngine("unused", [], lazy=True)
        e.gen, e.starting, e.waiting, e.ctl_epoch, e.admitting = 1, True, 0, 0, 0
        e.wait_lens = []
        e.alive = lambda: True
        rejected, done, errors = threading.Event(), threading.Event(), []

        class ObservedLock:
            def __init__(self):
                self.lock = threading.Lock()

            def acquire(self, **kwargs):
                return self.lock.acquire(**kwargs)

            def release(self):
                self.lock.release()
                rejected.set()

        e.ctl = ObservedLock()

        def acquire():
            try:
                list(e._take_control(WakeEvent(), 8193))
                e._release_control()
            except BaseException as error:
                errors.append(error)
            finally:
                done.set()

        waiter = threading.Thread(target=acquire, daemon=True)
        waiter.start()
        try:
            self.assertTrue(rejected.wait(2), "control was not released during restart publication")
            self.assertFalse(done.is_set())
        finally:
            with e.slot_cv:
                e.starting = False
                e.slot_cv.notify_all()
            waiter.join(2)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual((e.waiting, e.wait_lens, e.admitting), (0, [], 0))

    def test_a_prompt_reply_retains_its_own_generation_after_a_restart(self):
        from serve.engine.process import ProcessEngine
        e = ProcessEngine("unused", [], lazy=True)
        e.gen = 1

        def exchange(payload, expected_gen=None):
            e.gen = 2
            return "PROMPT 7 3", 1

        e._prompt_exchange = exchange
        self.assertEqual(e._hold_prompt([1, 2, 3], None), (7, 3, 1))

    def test_a_restart_before_a_reserved_prompt_is_written_cannot_leak_a_handle(self):
        import queue
        from types import SimpleNamespace
        from serve.engine.process import ProcessEngine
        e = ProcessEngine("unused", [], lazy=True)
        e.gen, e.batch, e.info = 1, 2, {"prefix_min": 2048}
        e.alive = lambda: True
        e.prompt_lock, e.prompt_q = threading.Lock(), queue.Queue()
        writes = []
        e.proc = SimpleNamespace(stdin=SimpleNamespace(write=writes.append, flush=lambda: None))

        class RestartingLock:
            def __enter__(self):
                e.gen = 2

            def __exit__(self, *args):
                pass

        e.wlock = RestartingLock()
        with self.assertRaisesRegex(EngineDied, "before this request's prompt was sent"):
            list(e.generate_batched([11] * 8193, 8, {}, WakeEvent()))
        self.assertEqual(writes, [])
        self.assertEqual((e.prompt_permits, e.prompt_waiting, e.prompt_waiters), ({}, 0, []))
        self.assertEqual(getattr(e, "prefix_flights", []), [])
        self.assertFalse(e.prompt_lock.locked())

    def test_a_closed_handle_waiter_releases_only_its_queue_entry(self):
        from serve.engine.process import ProcessEngine
        e = ProcessEngine("unused", [], lazy=True)
        e.gen, e.batch = 1, 2
        e.alive = lambda: True
        e.prompt_permits = {object(): 1 for _ in range(72)}
        wait = e._reserve_prompt(WakeEvent())
        self.assertIsNone(next(wait))
        self.assertEqual(e.prompt_waiting, 1)
        wait.close()
        self.assertEqual((e.prompt_waiting, e.prompt_waiters, len(e.prompt_permits)), (0, [], 72))

    def test_old_permits_can_renew_ahead_of_new_arrivals_after_a_smaller_restart(self):
        from serve.engine.process import ProcessEngine
        e = ProcessEngine("unused", [], lazy=True)
        e.gen, e.batch = 2, 2
        e.alive = lambda: True
        permits = [object() for _ in range(88)]
        e.prompt_permits = {permit: 1 for permit in permits}
        cancel = WakeEvent()
        new = e._reserve_prompt(cancel)
        self.assertIsNone(next(new))
        old = e._reserve_prompt(WakeEvent(), permits[0])
        with self.assertRaises(StopIteration) as ended:
            next(old)
        self.assertIs(ended.exception.value, permits[0])
        self.assertEqual(e.prompt_permits[permits[0]], 2)
        self.assertEqual(len(e.prompt_permits), 88)
        cancel.set()
        with self.assertRaises(StopIteration):
            next(new)
        self.assertEqual((e.prompt_waiting, e.prompt_waiters), (0, []))

    def test_freed_handles_target_the_process_that_owned_them(self):
        from serve.engine.process import ProcessEngine
        e = ProcessEngine("unused", [], lazy=True)
        e.gen, e.proc = 1, object()
        e.alive = lambda: True
        process, sent = e.proc, []

        def send(line, *, target):
            e.gen, e.proc = 2, object()
            sent.append((line, target[0]))

        e._send = send
        e._free_prompt({"handle": 9, "gen": 1})
        e._free_prompt({"handle": 9, "gen": 1})
        self.assertEqual(sent, [("PFREE 9", process)])

    def test_restarting_process_cannot_receive_a_previous_process_free(self):
        from serve.engine.process import ProcessEngine
        e = ProcessEngine("unused", [], lazy=True)
        e.gen, e.proc, e.starting = 1, object(), True
        e.alive = lambda: True
        e._send = mock.Mock()
        e._free_prompt({"handle": 9, "gen": 1})
        e._send.assert_not_called()

    def test_state_keys_and_session_boundaries_are_distinct(self):
        from serve.prompt import ADAPTER_KEY
        base = prefix_key({}, None, None, False)
        self.assertEqual(base, prefix_key({"temperature": 0.5}, None, None, False))
        for sampling, session, pinned in (({ADAPTER_KEY: "lora-a"}, None, False),
                                          ({"think_close": 9}, None, False),
                                          ({"thinking_temperature": 0.7}, None, False),
                                          ({}, "session", False), ({}, None, True)):
            self.assertNotEqual(base, prefix_key(sampling, None, session, pinned))

    def test_media_identity_comes_from_bytes_and_includes_manifest_handles(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "a", Path(directory) / "b"
            a.write_bytes(b"SVM1\nfirst\n")
            b.write_bytes(a.read_bytes())
            self.assertEqual(prefix_key({}, a, None, False), prefix_key({}, b, None, False))
            b.write_bytes(b"SVM1\nsecond\n")
            self.assertNotEqual(prefix_key({}, a, None, False), prefix_key({}, b, None, False))
            b.unlink()
            self.assertNotEqual(prefix_key({}, b, None, False), prefix_key({}, b, None, False))

    def test_dependency_order_is_acyclic_and_ready_prefixes_do_not_wait(self):
        from serve.engine.process import ProcessEngine
        e = ProcessEngine("unused", [], lazy=True)
        e.gen, e.info = 1, {"prefix_min": 2048}
        first = PrefixFlight(1, 1, 10000, ())
        second = PrefixFlight(2, 1, 10000, (), {1: 9999})
        third = PrefixFlight(3, 1, 10000, (), {1: 9999, 2: 9999})
        e.prefix_flights = [first, second, third]
        with e.slot_cv:
            self.assertFalse(e._prefix_blocked(first))
            self.assertTrue(e._prefix_blocked(second))
            self.assertTrue(e._prefix_blocked(third))
            first.pending, first.ready = False, True
            self.assertFalse(e._prefix_blocked(second))
            self.assertFalse(e._prefix_blocked(third))
            e.gen = 2
            self.assertFalse(e._prefix_blocked(second))

    def test_a_shared_start_is_ready_once_the_read_has_passed_it(self):
        """Three agents with one system prompt: the first is long, the others need only the start they share with it."""
        e = ProcessEngine.__new__(ProcessEngine)
        e.gen, e.info, e.slot_cv = 1, {"prefix_min": 2048}, threading.Condition()
        lead = PrefixFlight(1, 1, 121550, ("k",))
        second = PrefixFlight(2, 1, 75455, ("k",), {1: 4772})
        third = PrefixFlight(3, 1, 49408, ("k",), {1: 4772, 2: 4772})
        twin = PrefixFlight(4, 1, 121600, ("k",), {1: 121000, 2: 4772, 3: 4772})
        e.prefix_flights = [lead, second, third, twin]
        self.assertEqual([e._prefix_blocked(f) for f in e.prefix_flights], [False, True, True, True])
        e._prefix_read({"flight": lead}, 4096)
        self.assertEqual([e._prefix_blocked(f) for f in e.prefix_flights], [False, True, True, True])
        e._prefix_read({"flight": lead}, 6144)
        self.assertEqual([e._prefix_blocked(f) for f in e.prefix_flights], [False, False, False, True],
                         "the twin still waits for the rest they share")
        e._prefix_read({"flight": lead}, 121100)
        self.assertFalse(e._prefix_blocked(twin))

    def test_ready_watermark_survives_the_leader_leaving(self):
        from serve.engine.process import ProcessEngine
        e = ProcessEngine("unused", [], lazy=True)
        e.gen, e.info = 1, {"prefix_min": 2048}
        first = PrefixFlight(1, 1, 10000, ())
        second = PrefixFlight(2, 1, 10000, (), {1: 9999})
        third = PrefixFlight(3, 1, 10000, (), {1: 9999, 2: 9999})
        e.prefix_flights = [first, second, third]
        e._prefix_ready({"flight": first})
        e._prefix_release({"flight": first})
        with e.slot_cv:
            self.assertFalse(e._prefix_blocked(second))
            self.assertFalse(e._prefix_blocked(third))
            self.assertEqual(third.available, 9999)

    def test_malformed_engine_comparisons_fail_without_a_false_match(self):
        from serve.engine.process import ProcessEngine
        e = ProcessEngine("unused", [], lazy=True)
        e.gen = 1
        for response in ("PHEAD ERR gone", "PHEAD 8 1:-1", "PHEAD 8 2:9999", "PHEAD 8 1:1 1:2", "PHEAD 8"):
            with self.subTest(response=response):
                e._prompt_exchange = lambda payload, expected_gen=None: (response, e.gen)
                with self.assertRaises(EngineError):
                    e._head(8, [1], 1)
        e._prompt_exchange = lambda payload, expected_gen=None: ("PHEAD 8 1:2048", e.gen)
        self.assertEqual(e._head(8, [1], 1), {1: 2048})


if __name__ == "__main__":
    unittest.main()
