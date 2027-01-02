"""Exercise the Python engine boundary with real pipes, without loading a model."""
import subprocess
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from serve.engine.errors import EngineDied, EngineStartError
from serve.engine.process import ProcessEngine
from serve.engine.process_lines import conversation_facts

CHILD = """
import sys
held = False
for line in sys.argv[1:]:
    print(line, flush=True)
for line in sys.stdin:
    if line == "QUIT\\n":
        break
    if line == "STATS\\n":
        print("TRACE online", flush=True)
    elif line == "DELAY\\n":
        print("CONV restored=9 restored_ms=2", flush=True)
        print("INFO stale=1", flush=True)
        print("BDONE 0 1 stop", flush=True)
        print("ERR old child", flush=True)
    elif line.startswith("GEN "):
        print("T 7", flush=True)
    elif line.startswith("PROMPTI "):
        held = True
        print("PROMPT 1 1", flush=True)
    elif line.startswith("PMATCH "):
        print("PMATCH 1 0:0 0:0" if held else "ERR the held prompt is gone", flush=True)
    elif line.startswith("SGEN 1 "):
        print("PP 2 8 1 100", flush=True)
    elif line.startswith("BYIELD 1"):
        print("YIELDED 1 3")
        print("DONE 0 8 1 0 cancel 0 0 0", flush=True)
        sys.exit(1)
    elif line.startswith("BGEN 1 "):
        print("PP 2 8 1 100")
        print("BWAIT 1", flush=True)
        sys.exit(1)
    elif line.startswith("BGEN 0 4 "):
        print("T 6")
        print("DONE 1 1 1 0 length 0 0 0")
        print("BADM 0 1", flush=True)
        sys.exit(1)
    elif line.startswith("BGEN "):
        print("DONE 0 1 1 0 length")
        print("BADM 0 2")
        print("BT 0 7 8", flush=True)
    else:
        print("TRACE " + line.strip(), flush=True)
"""


class ProcessRunTest(unittest.TestCase):
    def setUp(self):
        self.engine = ProcessEngine("fake", [], lazy=True)
        self.addCleanup(self.engine.close)
        self.headers = ["READY 4096 stop"]
        self.children = []

        def launch(argv, **kw):
            self.assertEqual(argv, ["fake", "--serve"])
            child = subprocess.Popen([sys.executable, "-u", "-c", CHILD, *self.headers], **kw)
            self.children.append(child)
            return child

        patch = mock.patch("serve.engine.lifeline.popen", launch)
        patch.start()
        self.addCleanup(patch.stop)

    def start(self):
        self.engine.restart(tries=1)
        self.assertEqual(self.engine.trace_q.get(timeout=5), "TRACE online\n")

    def test_delayed_output_and_eof_belong_to_retired_child(self):
        entered, release = threading.Event(), threading.Event()

        def delayed(line):
            entered.set()
            release.wait(15)
            return conversation_facts(line)

        self.headers.insert(0, "INFO batch_slots=2")
        self.start()
        e = self.engine
        old_reader, old_lines, old_slot = e.pump, e.lines, e.slot_q[0]
        with mock.patch("serve.engine.process_run.conversation_facts", delayed):
            try:
                e._send("DELAY")
                self.assertTrue(entered.wait(5))
                # The child exits while the reader is still handling its last burst.
                self.start()
                self.assertTrue(old_reader.is_alive())
            finally:
                release.set()
                old_reader.join(5)
        self.assertFalse(old_reader.is_alive())
        self.assertTrue(self.children[0].stdout.closed)
        self.assertEqual(old_slot.get_nowait(), "BDONE 0 1 stop\n")
        self.assertIsNone(old_slot.get_nowait())
        self.assertEqual(old_lines.get_nowait(), "ERR old child\n")
        self.assertIsNone(old_lines.get_nowait())
        self.assertIsNone(e.last_err)
        self.assertNotIn("stale", e.info)
        self.assertEqual(e.conversation, {})
        self.assertIsNone(e.conversation_totals)
        self.assertEqual(e.slot_ends, 0)
        self.assertTrue(e.lines.empty() and e.slot_q[0].empty())
        self.assertTrue(e.alive())

    def test_abandoned_solo_reply_cannot_drain_or_kill_replacement(self):
        e = self.engine
        e.silence_s = 0.5
        self.start()
        reply = e.generate([1], 3, {}, threading.Event())
        self.assertEqual(next(reply), 7)
        self.start()
        reply.close()
        self.assertTrue(e.alive())

    def test_old_solo_reader_cannot_consume_replacement_tokens(self):
        e = self.engine
        self.start()
        reply = e.generate([1], 3, {}, threading.Event())
        self.assertEqual(next(reply), 7)
        self.start()
        e._send("GEN 3 2")
        with self.assertRaises(EngineDied):
            next(reply)
        self.assertEqual(e.lines.get(timeout=5), "T 7\n")

    def test_old_slot_cannot_yield_a_buffered_token_or_stop_the_replacement(self):
        self.headers.insert(0, "INFO batch_slots=2 continuous=1")
        e = self.engine
        for when in ("between tokens", "before cancel", "during cancel"):
            with self.subTest(when=when):
                self.start()
                cancel = threading.Event()
                reply = e.generate([1], 3, {}, cancel)
                self.assertEqual(next(reply), 7)
                send = e._send

                def restart_before_write(*args, **kwargs):
                    self.start()
                    return send(*args, **kwargs)

                if when != "during cancel":
                    self.start()
                if when != "between tokens":
                    cancel.set()
                with mock.patch.object(e, "_send", restart_before_write if when == "during cancel" else send):
                    with self.assertRaises(EngineDied):
                        next(reply)
                send("ping")
                self.assertEqual(e.trace_q.get(timeout=5), "TRACE ping\n")

    def test_cancel_finishing_after_a_restart_cannot_free_the_new_slot(self):
        self.headers.insert(0, "INFO batch_slots=2 continuous=1")
        e = self.engine
        caller = threading.current_thread()
        restart = self.start

        class Handoff(threading.Condition):
            armed = False
            replacement = None

            def __enter__(self):
                if self.armed and threading.current_thread() is caller and e.slot_held[0]:
                    self.armed = False              # restart just before the old request takes the lock
                    restart()
                    self.replacement = e.generate([2], 3, {}, threading.Event())
                    next(self.replacement)
                return super().__enter__()

        e.slot_cv = Handoff()
        self.start()
        cancel = threading.Event()
        old = e.generate([1], 3, {}, cancel)
        self.assertEqual(next(old), 7)
        cancel.set()
        e.slot_q[0].put("BDONE 0 2 cancel\n")
        e.slot_cv.armed = True
        self.assertEqual(list(old), [])
        self.assertIsNotNone(e.slot_cv.replacement)
        try:
            self.assertEqual(e.slot_busy, [True, False])
        finally:
            e.slot_q[0].put("BDONE 0 2 cancel\n")
            e.slot_cv.replacement.close()

    def test_prompt_match_cannot_pollute_a_replacement_child(self):
        self.headers.insert(0, "INFO batch_slots=2 continuous=1")
        self.start()
        e = self.engine
        original = e._send

        def send(text, **kw):
            if text.startswith("PMATCH ") and len(self.children) == 1:
                e.proc.kill()
                e.proc.wait(timeout=2)
                self.start()
            return original(text, **kw)

        with mock.patch.object(e, "_send", send), self.assertRaises(EngineDied):
            next(e.generate([1], 3, {}, threading.Event()))
        reply = e.generate([2], 3, {}, threading.Event())
        try:
            self.assertEqual(next(reply), 7)
        finally:
            e.slot_q[0].put("BDONE 0 2 cancel")
            reply.close()

    def test_control_commands_cannot_cross_a_restart_between_drain_and_send(self):
        e = self.engine
        self.start()
        send = e._send

        def restart_before_write(*args, **kwargs):
            self.start()
            return send(*args, **kwargs)

        for command in (e.trace, e.clear_cache):
            with self.subTest(command=command.__name__), mock.patch.object(e, "_send", restart_before_write):
                with self.assertRaises(EngineDied):
                    command(timeout=1)
                send("ping")
                self.assertEqual(e.trace_q.get(timeout=5), "TRACE ping\n")

    @staticmethod
    def fail_output_reader():
        original = threading.Thread.start

        def fail_reader(thread):
            if thread.name == "read_output":
                raise RuntimeError("cannot start reader")
            original(thread)

        return mock.patch.object(threading.Thread, "start", fail_reader)

    def test_failed_restart_during_batch_admission_keeps_old_request_off_new_slots(self):
        e = self.engine
        e.silence_s = 1.0    # bound a wait on a failed child's empty queue
        for failure in ("handshake", "reader"):
            with self.subTest(failure=failure):
                self.headers = ["INFO batch_slots=2 continuous=1", "READY 4096 stop"]
                self.start()
                reply = e.generate([1], 4, {}, threading.Event())
                self.assertEqual(next(reply), 6)    # first token before the request takes its slot queue
                self.assertEqual(self.children[-1].wait(timeout=5), 1)
                e.pump.join(timeout=5)
                generation = e.gen
                if failure == "handshake":
                    self.headers = ["READY invalid"]
                    with self.assertRaises(EngineStartError):
                        e.restart(tries=1)
                else:
                    with self.fail_output_reader(), self.assertRaisesRegex(RuntimeError, "cannot start reader"):
                        e.restart(tries=1)
                self.assertEqual(e.gen, generation)
                used = e.slot_used.copy()
                with self.assertRaises(EngineDied):
                    next(reply)
                self.assertEqual(e.slot_used, used)

    def test_stale_yield_or_room_refusal_cannot_update_replacement_slots(self):
        e = self.engine
        e.silence_s = 1.0
        for mode in ("slot0_solo=1 solo_any_slot=1", "continuous=1"):
            with self.subTest(mode=mode):
                self.headers = [f"INFO batch_slots=2 {mode}", "READY 4096 stop"]
                self.start()
                reply = e.generate(list(range(8)), 3, {}, threading.Event())
                shorter = mock.patch.object(e, "_shorter_waiting", return_value="solo" in mode)
                with mock.patch.object(e, "pick_slot", return_value=1), shorter:
                    self.assertIsNone(next(reply))    # paused after prompt progress
                self.assertEqual(self.children[-1].wait(timeout=5), 1)
                e.pump.join(timeout=5)
                self.assertEqual(e.slot_busy, [False, True])
                self.headers = ["INFO batch_slots=1", "READY 4096 stop"]
                self.start()
                with self.assertRaises(EngineDied):
                    next(reply)
                self.assertEqual(e.slot_busy, [False])
                self.assertIsNone(e._yielded)

    def test_failed_restart_between_slot_release_and_drain(self):
        self.headers.insert(0, "INFO batch_slots=2 continuous=1")
        e = self.engine
        self.start()
        reply = e.generate([1], 3, {}, threading.Event())
        self.assertEqual(next(reply), 7)
        drain = e._release_slot_when_done

        def restart_before_drain(*args, **kwargs):
            with self.fail_output_reader(), self.assertRaisesRegex(RuntimeError, "cannot start reader"):
                e.restart(tries=1)
            with mock.patch.object(e, "_send", side_effect=AssertionError("sent to the replacement")):
                return drain(*args, **kwargs)

        with mock.patch.object(e, "_release_slot_when_done", side_effect=restart_before_drain) as release:
            reply.close()
        release.assert_called_once()

    def test_output_thread_start_failure_reaps_child(self):
        e = self.engine
        with self.fail_output_reader():
            with self.assertRaisesRegex(RuntimeError, "cannot start reader"):
                e.restart(tries=1)
        self.assertFalse(e.alive() or e.starting or e.loading)
        self.assertIsNotNone(self.children[-1].poll())
        self.assertTrue(self.children[-1].stdout.closed)
        self.assertEqual(e.gen, 0)
        self.start()

    def test_bad_handshake_is_reaped_and_next_launch_can_serve(self):
        e = self.engine
        for headers in (["READY"], ["READY invalid"], ["INFO batch_slots=bad", "READY 128"]):
            with self.subTest(headers=headers):
                self.headers = headers
                with self.assertRaises(EngineStartError):
                    e.restart(tries=1)
                self.assertFalse(e.loading or e.starting or e.alive())
                self.assertIsNotNone(self.children[-1].poll())
                self.assertTrue(self.children[-1].stdout.closed)
                self.assertTrue(self.children[-1].stdin.closed)
                self.assertEqual(e.gen, 0)
        self.headers = ["READY 128"]
        self.start()
        self.assertEqual((e.gen, e.max_context, e.can_stop), (1, 128, False))

    def test_concurrent_restarts_keep_one_live_child_and_preserve_waiters(self):
        e = self.engine
        locks = (e.slot_cv, e.ctl, e.admission, e.prompt_lock, e.trace_lock, e.cache_lock)
        barrier = threading.Barrier(4, timeout=10)

        def restart():
            barrier.wait()
            e.restart(tries=1)

        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(restart) for _ in range(4)]
            for job in jobs:
                job.result(timeout=15)
        self.assertEqual(locks, (e.slot_cv, e.ctl, e.admission, e.prompt_lock, e.trace_lock, e.cache_lock))
        self.assertEqual(e.gen, 4)
        self.assertEqual([p for p in self.children if p.poll() is None], [e.proc])
        self.assertEqual(e.trace_q.get(timeout=5), "TRACE online\n")
        e._send("ping")
        self.assertEqual(e.trace_q.get(timeout=5), "TRACE ping\n")
        e.unload()
        self.assertTrue(all(p.poll() is not None for p in self.children))
