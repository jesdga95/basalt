"""Requests decoding together in the engine's batch slots (--max-running N).

A fake engine script speaking GEN / BGEN / BT / BDONE / BADM / BSTOP runs behind the real ProcessEngine and Service."""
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

from serve.frontend import ChatTemplate
from serve.engine.process import ProcessEngine
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

# The fake engine: one token every STEP seconds per active slot (a "window" serves every active slot at once);
# GEN (solo) streams T lines; BGEN reads the prompt (one T line, DONE), answers BADM and continues in the slot.
# A window gives a slot up to MULTI tokens in ONE line, `BT <slot> <id> [<id> ..]`.
# Every reply is the bytes of "ok, done." then <|im_end|> (ByteTokenizer: 257). A request with logprobs=K gets a
# P line ahead of each T line (BP <slot> ahead of a BT line): the pick at -0.25, then K alternatives.
from serve.tests._fake_batch import FAKE_BATCH


class PickSlot(unittest.TestCase):
    def engine(self, n):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.batch = n
        e.slot_order = list(range(n))
        e.slot_busy = [False] * n
        e.slot_held = [0] * n
        e.slot_used = [0.0] * n
        e.slot_epoch = [0] * n
        e.slot_owner = {}
        e.slot_thread = [None] * n
        return e

    def hold(self, e, held):
        """The slots' idle conversations (id lists): what the engine holds, and what it would say each covers of a prompt."""
        self.held = held
        e.slot_held = [len(h) for h in held]

    def pick(self, e, prompt, session=None):
        meet = [len(h) if h and len(h) < len(prompt) and prompt[:len(h)] == h else 0 for h in self.held]
        return e.pick_slot(meet, len(prompt), session)

    def test_the_slot_that_holds_the_conversation(self):
        e = self.engine(3)
        self.hold(e, [[1, 2, 3], [], [1, 2, 3, 4, 5]])
        e.slot_used = [5.0, 0.0, 9.0]
        self.assertEqual(self.pick(e, [1, 2, 3, 4, 5, 6]), 2)       # the longest held start
        self.assertEqual(self.pick(e, [1, 2, 3, 9]), 0)
        self.assertEqual(self.pick(e, [7, 8]), 1)                    # no match: the empty slot first
        e.slot_busy[1] = True
        self.assertEqual(self.pick(e, [7, 8]), 0)                    # then the one used longest ago
        e.slot_busy = [True] * 3
        self.assertIsNone(self.pick(e, [7, 8]))
        e.slot_busy = [False] * 3
        self.assertEqual(self.pick(e, [1, 2, 3]), 1)                 # a held prompt is never the WHOLE prompt

    def test_a_partial_match_does_not_outrank_a_slot_that_holds_nothing(self):
        e = self.engine(2)
        e.slot_held = [4000, 0]                     # slot 0 holds a large idle conversation, slot 1 holds nothing
        e.slot_used = [0.0, 5.0]
        prompt = [1, 2, 3] + [9] * 37
        self.assertEqual(e.pick_slot([3, 0], len(prompt)), 1)        # 3 of its 40 tokens: a shared head, not a continuation
        self.assertEqual(e.pick_slot([4000, 0], 4040), 0)            # all 4000: the conversation's own slot
        self.assertEqual(e.pick_slot([3, 0], len(prompt), "s"), 1)   # and the session's own slot does not change that

    def test_a_long_shared_head_goes_to_the_slot_that_holds_it(self):
        e = self.engine(3)
        e.slot_held = [7000, 0, 6900]               # slots 0 and 2 hold chats that start with the same system prompt
        e.slot_used = [5.0, 0.0, 1.0]
        self.assertEqual(e.pick_slot([6700, 0, 6700], 6750), 2)     # its checkpoint, not the empty slot; the older chat first
        self.assertEqual(e.pick_slot([6700, 0, 0], 6750), 0)
        self.assertEqual(e.pick_slot([1000, 0, 0], 1050), 1)        # below the minimum: the empty slot keeps slot 0's chat
        self.assertEqual(e.pick_slot([7000, 0, 6700], 7050), 0)     # a continuation still outranks a shared head
        # A live session-owned slot holding another conversation is not clobbered by a shared head when an unowned slot is free.
        e.claim_slot(0, "s1")
        self.assertEqual(e.pick_slot([6700, 0, 0], 6750, "s1"), 1)

    def test_a_short_shared_head_takes_an_empty_slot(self):
        e = self.engine(4)
        e.slot_held = [9000, 0, 137000, 111000]     # three long chats share a 2400-token start; one lost its slot
        e.slot_used = [5.0, 0.0, 1.0, 2.0]
        self.assertEqual(e.pick_slot([0, 0, 2400, 2400], 135000), 1)
        self.assertEqual(e.pick_slot([0, 0, 137000, 2400], 138000), 2)     # a continuation keeps its slot
        self.assertEqual(e.pick_slot([0, 0, 2400, 0], 2500), 1)            # also when it is most of the prompt
        e.slot_cancelled = [False, False, True, False]
        self.assertEqual(e.pick_slot([0, 0, 2400, 2400], 135000), 2)       # a cancelled slot is reused as before
        e.slot_cancelled = [False] * 4
        e.slot_busy[1] = True
        self.assertEqual(e.pick_slot([0, 0, 2400, 2400], 135000), 2)       # nothing empty: the older of the two
        e.slot_busy[1] = False
        e.slot_owner = {0: "a", 1: "b", 2: "c", 3: "d"}
        self.assertEqual(e.pick_slot([0, 0, 2400, 2400], 135000), 1)       # every slot owned, no session named

    def test_an_empty_slot_waits_for_half_a_start_and_for_the_last_pass(self):
        e = self.engine(2)
        e.slot_held = [10000, 0]
        for size in (5500, 11000):
            self.assertEqual(e.pick_slot([4999, 0], size), 1)              # under half of what the slot holds
            self.assertEqual(e.pick_slot([5000, 0], size), 0)
        for meet in (1023, 1024):
            self.assertEqual(e.pick_slot([meet, 0], 11000, prefer=0), 0)   # the slot its last pass ended in
        e.slot_owner = {0: "a", 1: "b"}
        self.assertEqual(e.pick_slot([1024, 0], 11000, prefer=0), 1)       # not when another session owns it

    def test_short_chats_leave_a_long_one_alone(self):
        e = self.engine(2)
        e.slot_held, e.slot_used = [100000, 0], [1.0, 0.0]      # a long chat, then short ones with its 2,700-token start
        for size in (3500, 11000, 135000):
            self.assertEqual(e.pick_slot([2700, 0], size), 1)
        e.slot_held, e.slot_used = [100000, 3600], [1.0, 2.0]
        self.assertEqual(e.pick_slot([2700, 2700], 3500), 1)    # no slot is empty: the short chat's, though used later
        self.assertEqual(e.pick_slot([99000, 2700], 101000, turns={0}), 0)
        e.slot_held = [100000, 30000]
        self.assertEqual(e.pick_slot([2700, 2700], 3500), 0)    # two long ones: the older
        e.slot_held = [100000, 500]
        self.assertEqual(e.pick_slot([2700, 0], 3500), 1)       # a small chat without the start is cheaper too
        e.slot_held = [100000, 2000]
        self.assertEqual(e.pick_slot([49000, 1100], 50000), 0)  # not where most of the start would be read again
        e.slot_held = [22000, 0]
        self.assertEqual(e.pick_slot([4000, 0], 4600, turns={0}), 0)    # its own latest turn
        self.assertEqual(e.pick_slot([4000, 0], 4600, "s", turns={0}), 0)
        self.assertEqual(e.pick_slot([4000, 0], 4600, prefer=0), 0)
        e.slot_owner = {0: "a", 1: "b"}
        self.assertEqual(e.pick_slot([10000, 0], 21000, "s", turns={0}), 1)     # not in another session's slot
        e.slot_owner = {}
        e.slot_held = [100000, 3600]
        e.claim_slot(1, "s")
        self.assertEqual(e.pick_slot([2700, 2700], 3500, "s"), 1)       # the session's own short chat

    def test_short_chats_do_not_share_one_slot_while_another_is_empty(self):
        e = self.engine(3)
        e.slot_held, e.slot_used = [100000, 21500, 0], [1.0, 2.0, 0.0]
        self.assertEqual(e.pick_slot([20000, 20000, 0], 21500), 2)
        for start, grow in ((20000, 1900), (20000, 200), (2700, 200)):      # none empty: they part once they have grown
            e = self.engine(2)
            e.slot_held, e.slot_used = [100000, start + 100], [1.0, 2.0]
            where, size, lost = {"A": 1}, {"A": start + 100, "B": start}, 0
            for turn in range(40):
                chat = "BA"[turn % 2]
                meet = [start, start]
                if chat in where:
                    meet[where[chat]] = size[chat]
                slot = e.pick_slot(meet, size[chat] + grow)
                lost += size[chat] - meet[slot]
                size[chat] += grow
                where = {c: b for c, b in where.items() if b != slot}
                where[chat] = slot
                e.slot_held[slot], e.slot_used[slot] = size[chat], 3.0 + turn
            self.assertLess(lost, 10000)
            self.assertNotEqual(where["A"], where["B"])
        e = self.engine(3)
        e.slot_held, e.slot_used = [5000, 0, 100000], [1.0, 0.0, 2.0]
        e.claim_slot(0, "s")
        e.claim_slot(1, "s")
        self.assertEqual(e.pick_slot([2700, 0, 2700], 5000, "s"), 1)        # the session's own empty slot

    def test_a_kept_turn_beats_an_empty_slot(self):
        e = self.engine(2)
        e.slot_held = [22000, 0]                    # the chat came back cut to under half of what its slot holds
        self.assertEqual(e.pick_slot([10000, 0], 21000, turns={0}), 0)
        self.assertEqual(e.pick_slot([10000, 0], 21000), 1)                # a shared start alone

    def test_an_unowned_turn_competes_with_shorter_continuations(self):
        e = self.engine(3)
        e.slot_held = [2048, 585600, 0]
        meet = [2048, 584157, 0]
        self.assertEqual(e.pick_slot(meet, 587182, turns={1}), 1)
        self.assertEqual(e.pick_slot(meet, 587182), 0)  # a shared start alone
        e.claim_slot(1, "other")
        self.assertEqual(e.pick_slot(meet, 587182, turns={1}), 0)

    def test_an_unowned_turn_below_the_shared_head_minimum(self):
        e = self.engine(2)
        e.slot_held = [0, 2000]
        self.assertEqual(e.pick_slot([0, 800], 900, turns={1}), 1)
        self.assertEqual(e.pick_slot([0, 800], 900), 0)

    def test_a_cancelled_slot_reuses_its_checkpoint(self):
        e = self.engine(3)
        e.slot_held = [400, 0, 400]                 # below SHARED_HEAD_MIN: slot 0 ended cancelled, slot 2 ended normally
        e.slot_cancelled = [True, False, False]
        e.slot_used = [5.0, 0.0, 1.0]
        self.assertEqual(e.pick_slot([350, 0, 0], 380), 0)          # cancelled slot reuses its checkpoint even below 1024
        self.assertEqual(e.pick_slot([0, 0, 350], 380), 1)          # live non-cancelled slot below 1024 is still protected
        # On a tie at >= SHARED_HEAD_MIN, a cancelled slot is reused ahead of a live idle slot.
        e.slot_held = [7000, 0, 7000]
        e.slot_cancelled = [True, False, False]
        e.slot_used = [5.0, 0.0, 1.0]
        self.assertEqual(e.pick_slot([6700, 0, 6700], 6750), 0)
        # Session-owned cancelled slot is reused ahead of an unowned empty slot (both below and above SHARED_HEAD_MIN).
        e.claim_slot(0, "s1")
        e.slot_held = [400, 0, 0]
        e.slot_cancelled = [True, False, False]
        self.assertEqual(e.pick_slot([350, 0, 0], 380, "s1"), 0)
        e.slot_held = [7000, 0, 0]
        self.assertEqual(e.pick_slot([6700, 0, 0], 6750, "s1"), 0)
        # Non-cancelled early BSTOP (e.g. stop string or budget wrap-up) must not flag the slot as cancelled.
        e.slot_cancelled = [False, False, False]
        e._hold(0, 400, cancelled=False)
        self.assertFalse(e.slot_cancelled[0])


class GiveWayCancel(unittest.TestCase):
    """A prompt read that gave way and was then cancelled leaves no yield record behind, and one sent back to wait for
    KV room stays its request's own (process_batch.py)."""

    def engine(self, slot_busy, picked, yielded):
        import queue
        from serve.engine.process import AdmissionQueue

        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ctl = threading.Lock()
        e.slot_cv = threading.Condition()
        e.admission = AdmissionQueue()
        e.slot_ends = 0
        e.batch = 2
        e.max_context = 4096
        e.info = {"slot0_solo": 1}
        e.gen = 1
        e.slot_busy = list(slot_busy)
        e.slot_held = [0, 0]
        e.slot_epoch = [0, 0]
        e.slot_used = [1.0, 0.0]
        e.slot_order = [0, 1]
        e.slot_owner = {}
        e.slot_thread = [None, None]
        e.slot_q = [queue.Queue(), queue.Queue()]
        e.slot_live = [None, None]
        e.waiting = 0
        e.ctl_epoch = 0
        e._yielded = None
        self.sent = []
        e._send = lambda line, **_kw: self.sent.append(line)
        e.alive = lambda: True
        e.eos_ids = lambda: set()
        e._hold_prompt = lambda ids, emb, expected_gen=None: (1, len(ids), e.gen)
        e._meet = lambda handle, born: ([0, 0], set())

        def take_control(cancel, prompt_size, after_epoch=None):
            e.ctl.acquire()
            if False:
                yield None
            return True

        def control(cancel, on_tok, **kw):
            e._yielded = yielded              # YIELDED <slot> <tokens> from the engine
            cancel.set()                      # and the client closed while the read waited to resume
            e._ctl_result = ("cancel", False)
            if False:
                yield None

        e._take_control = take_control
        e._control = control
        e.pick_slot = lambda meet, size, session=None, pin_session=False, turns=None, prefer=None: picked
        return e

    def test_first_admission_notices_a_prompt_being_submitted(self):
        for busy, waiting, incoming in [(False, 0, True), (False, 0, False), (True, 0, True), (False, 1, False)]:
            with self.subTest(busy=busy, waiting=waiting, incoming=incoming):
                e = self.engine([busy, False], 1, None)
                e.info["continuous"] = 1
                e.waiting = waiting
                if incoming:
                    e.prompt_lock.acquire()
                    self.addCleanup(e.prompt_lock.release)
                list(e._generate_batched([1, 2], {"handle": 1, "gen": 1}, 2, 4, {}, threading.Event(), None, None, None))
                command, = [x for x in self.sent if x.startswith("BGEN ")]
                self.assertEqual(" more=1" in command, bool(waiting or (incoming and not busy)))

    def test_a_given_way_read_that_is_cancelled_clears_its_yield(self):
        """The read gave way, the client left: `_yielded` is cleared, so the next admission is its own."""
        e = self.engine([True, False], 1, (1, 40))
        cancel = threading.Event()
        list(e._generate_batched(list(range(60)), {"handle": 1, "gen": 1}, 60, 4, {}, cancel, None, None, None))
        self.assertIsNone(e._yielded, "the cancelled read's yield was left for the next admission")
        self.assertEqual([x.split()[:2] for x in self.sent if x.startswith("BGEN ")], [["BGEN", "1"]], self.sent)

    def test_cancel_after_yield_counts_the_furthest_prompt_position(self):
        from serve.service_core import prompt_tokens_seen, request_timings

        # A read reaches 500. It can resume there or at an earlier checkpoint and read some tokens twice.
        for resume, read, seen, waiting in ((500, 150, 650, None), (450, 150, 600, None),
                                            (450, 20, 500, None), (500, 150, 650, "control"),
                                            (450, 150, 600, "kv"), (450, 150, 600, "close")):
            with self.subTest(resume=resume, read=read, waiting=waiting):
                e = self.engine([waiting == "kv", False], 1, None)
                e.info["continuous"] = 1
                runs = iter(((100, 400, (1, 500)), (resume, read, (1, seen) if waiting else None), (0, 0, None)))
                take = e._take_control

                def take_control(cancel, plen, after_epoch=None):
                    if waiting == "close" and e.slot_held[1] == seen:
                        yield None  # the client leaves during a queue heartbeat
                    if waiting == "control" and e.slot_held[1] == seen:
                        cancel.set()
                        return False
                    return (yield from take(cancel, plen, after_epoch))

                def control(cancel, on_tok, **kw):
                    cached, fresh, e._yielded = next(runs)
                    if waiting == "kv" and not e._yielded:
                        e._ctl_result = ("wait",)  # BWAIT has no DONE of its own
                        cancel.set()
                        return iter(())
                    e._parse_done(f"DONE 0 800 120.0 0.0 cancel 0 0 {cached} 0 0 0 0 0.0 {fresh} 0 0 100.0")
                    e._ctl_result = ("badm", False)
                    if e._yielded is None:
                        cancel.set()
                    return iter(())

                e._control = control
                e._take_control = take_control
                stream = e._generate_batched(list(range(800)), {"handle": 1, "gen": 1}, 800, 4, {},
                                             threading.Event(), None, None, None)
                if waiting == "close":
                    self.assertIsNone(next(stream))
                    stream.close()
                else:
                    list(stream)
                self.assertEqual(e.last["reused"], 100)
                self.assertEqual(e.last["prompt_ms"], 240.0)
                self.assertEqual(prompt_tokens_seen(800, e.last), seen)
                timing = request_timings(seen, 0, e.last)
                self.assertEqual(timing["prompt_n"], seen - 100)
                self.assertEqual(timing["read_ms"], 200.0)
                self.assertEqual(timing["read_per_second"], (400 + read) / 0.2)

    def test_a_request_sent_back_to_wait_holds_its_prompt_again_before_freeing_the_old_one(self):
        """BWAIT, then room: the engine holds the prompt under a new handle before the old one is freed, so a read of it
        that gave way in a slot passes to the new handle instead of being let go."""
        e = self.engine([False, False], 1, None)
        handles = iter(range(2, 10))
        runs = iter([("wait",), ("cancel", False)])

        def hold_prompt(ids, emb, expected_gen=None):
            h = next(handles)
            self.sent.append(f"HOLD {h}")
            return h, len(ids), e.gen

        def control(cancel, on_tok, **kw):
            e._ctl_result = next(runs)        # BWAIT first, then the client closes during the second admission
            if e._ctl_result[0] == "cancel":
                cancel.set()
            if False:
                yield None

        e._hold_prompt = hold_prompt
        e._control = control
        cancel = threading.Event()
        list(e._generate_batched(list(range(60)), {"handle": 1, "gen": 1}, 60, 4, {}, cancel, None, None, None))
        self.assertEqual([x.split()[-1] for x in self.sent if x.startswith("BGEN ")], ["#1", "#2"], self.sent)
        self.assertLess(self.sent.index("HOLD 2"), self.sent.index("PFREE 1"), self.sent)


class ParallelCase(unittest.TestCase):
    """The real ProcessEngine and Service over HTTP, the fake engine behind them."""

    def start(self, slots, fit=None, slot_cache=False, fail=False, ready=None, multi=None, drafts=False, counts=False,
              nopp=False, reuse=False, slot0_solo=False, solo_any=False, pms=False, windows=False, bwait=0,
              continuous=False, share_head=False, prefix=False, prefill_gate=False, left=False):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_engine.py"
        script.write_text(FAKE_BATCH, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        real = subprocess.Popen
        extra = ["--max-running", str(slots)] + (["--fit", str(fit)] if fit is not None else []) + ["--log", str(self.log)]
        extra += ["--slotcache"] if slot_cache else []
        extra += ["--left"] if left else []
        extra += ["--fail-window"] if fail else []
        extra += ["--bdone-drafts"] if drafts else []
        extra += ["--draft-counts"] if counts else []
        extra += ["--ready", str(ready)] if ready else []
        extra += ["--multi", str(multi)] if multi else []
        extra += ["--nopp"] if nopp else []
        extra += ["--reuse"] if reuse else []
        extra += ["--slot0solo"] if slot0_solo else []
        extra += ["--soloany"] if solo_any else []
        extra += ["--pms"] if pms else []
        extra += ["--windows"] if windows else []
        extra += ["--bwait", str(bwait)] if bwait else []
        extra += ["--continuous"] if continuous else []
        extra += ["--share-head"] if share_head else []
        extra += ["--prefix"] if prefix else []
        extra += ["--prefill-gate"] if prefill_gate else []
        with mock.patch.object(subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = ProcessEngine("basalt", extra)
        tok = ByteTokenizer()
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
        if getattr(self, "engine", None):
            self.engine.unload()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def chat(self, text, max_tokens=64):
        body = {"model": "basalt", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return json.loads(r.read().decode())


class ParallelService(ParallelCase):
    def test_the_engine_tokenizes_the_text_once_and_the_prompt_is_freed(self):
        self.start(2)
        self.assertEqual(self.chat("hello")["choices"][0]["message"]["content"], "ok, done.")
        freed = Path(str(self.log) + ".free")
        deadline = time.time() + 10
        while not freed.exists() and time.time() < deadline:
            time.sleep(0.02)
        self.assertEqual(freed.read_text().split(), ["PFREE"])
        self.assertEqual([x.split()[0] for x in self.log.read_text().splitlines()], ["GEN"])

    def test_a_prompt_over_the_context_is_refused_before_the_stream_starts(self):
        self.start(2, ready=1024)
        for stream in (False, True):
            body = {"model": "basalt", "messages": [{"role": "user", "content": "long " * 1100}], "max_tokens": 16,
                    "stream": stream}
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(req, timeout=30)
            self.assertEqual(cm.exception.code, 400)
            self.assertIn("request exceeds the context window", cm.exception.read().decode())

    def test_engine_reports_fewer_slots(self):
        self.start(4, fit=2)
        self.assertEqual(self.engine.batch, 2)
        concurrency = self.get("/v1/status")["concurrency"]
        self.assertEqual((concurrency["requested"], concurrency["serving"]), (4, 2))
        info = self.get("/metrics")["engine"]
        self.assertEqual((info["batch_slots_asked"], info["batch_slots_granted"]), (4, 2))
        self.assertNotIn("batch_slots_reason", info)   # an engine that gives only the count

    def test_metrics_replace_the_slot_decision_on_restart(self):
        self.start(4)
        script = Path(self.tmp.name) / "fake_engine.py"
        real = subprocess.Popen
        with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            script.write_text('import sys\nsys.argv.extend(["--fit", "0"])\n'
                              'print("INFO batch_slots_reason=whole_context_slot_does_not_fit batch_slots_cuda=1 '
                              'batch_slots_needed_mib=16919 batch_slots_free_mib=14621")\n' + FAKE_BATCH, encoding="utf-8")
            self.engine.restart()
            m = self.get("/metrics")
            self.assertEqual(m["live"]["slots"]["total"], 1)
            self.assertEqual({k: v for k, v in m["engine"].items() if k.startswith("batch_slots")},
                             {"batch_slots_asked": 4, "batch_slots_granted": 1,
                              "batch_slots_reason": "whole_context_slot_does_not_fit", "batch_slots_cuda": 1,
                              "batch_slots_needed_mib": 16919, "batch_slots_free_mib": 14621})
            script.write_text(FAKE_BATCH, encoding="utf-8")
            self.engine.restart()
            m = self.get("/metrics")
            self.assertEqual(m["live"]["slots"]["total"], 4)
            self.assertEqual({k: v for k, v in m["engine"].items() if k.startswith("batch_slots")},
                             {"batch_slots_asked": 4, "batch_slots_granted": 4, "batch_slots": 4})

    def test_engine_turns_batching_off(self):
        self.start(4, fit=0)
        self.assertEqual(self.engine.batch, 0)
        self.assertEqual(self.chat("hi")["choices"][0]["message"]["content"], "ok, done.")

    def test_concurrent_requests_share_the_slots(self):
        self.start(2)
        # the first one decodes long enough for the others to arrive while it runs (also on a busy PC)
        texts = ["first question LONGREPLY", "second question, longer", "a third one waits for a slot"]
        reply = {t: "ok, " + "la " * 15 + "done." if "LONGREPLY" in t else "ok, done." for t in texts}
        out, errors, seen = {}, [], []

        def go(t):
            try:
                out[t] = self.chat(t)
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)

        threads = [threading.Thread(target=go, args=(t,)) for t in texts]
        for th in threads:
            th.start()
            time.sleep(0.05)
        deadline = time.time() + 30
        while any(th.is_alive() for th in threads) and time.time() < deadline:
            m = self.get("/metrics")["live"]
            seen.append(m)
            time.sleep(0.01)
        for th in threads:
            th.join(30)
        self.assertEqual(errors, [])
        for t in texts:
            self.assertEqual(out[t]["choices"][0]["message"]["content"], reply[t])
        # /metrics showed the running requests, and one was admitted while another decoded in a slot (the fake logs
        # how many slots were active at each admission)
        self.assertTrue(any(m["state"] == "generating" for m in seen))
        admitted = [int(x.split()[3]) for x in self.log.read_text().splitlines() if x.startswith("BGEN")]
        self.assertIn(1, admitted)
        # every request recorded its own row; nothing is left running
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 3)
            self.assertEqual(self.svc.live_reqs, {})
            self.assertFalse(self.svc.status["busy"])
        self.assertEqual(sorted(r["output_tokens"] for r in self.svc.history),
                         sorted(len(reply[t]) + 1 for t in texts))
        # never more than two in the slots at once (the fake logs how many were active at each admission)
        active = [int(x.split()[3]) for x in self.log.read_text().splitlines() if x.startswith("BGEN")]
        self.assertTrue(all(a <= 1 for a in active), active)

    def race(self, first, second, delay=0.15, max_tokens=64):
        """`first` sent, `second` after `delay` seconds; -> {text: (reply, seconds it took)}"""
        res = {}

        def go(t):
            t0 = time.time()
            r = self.chat(t, max_tokens=max_tokens)
            res[t] = (r["choices"][0]["message"]["content"], time.time() - t0)
        a = threading.Thread(target=go, args=(first,))
        a.start()
        time.sleep(delay)
        go(second)
        a.join(30)
        return res

    def test_an_admission_without_kv_room_waits_for_a_slot_to_end(self):
        # BWAIT: the engine had no KV room for the second request beside the first; it asks again after the first's
        # BDONE and is served
        self.start(2, bwait=1)
        res = self.race("first question LONGREPLY", "second question")
        self.assertEqual(res["first question LONGREPLY"][0], "ok, " + "la " * 15 + "done.")
        self.assertEqual(res["second question"][0], "ok, done.")
        log = self.log.read_text().splitlines()
        self.assertIn("BWAIT", [x.split()[0] for x in log])
        self.assertEqual([x.split()[0] for x in log].count("BGEN"), 2, log)

    def test_a_request_without_kv_room_is_not_passed_by_a_newer_one(self):
        # BWAIT: the second request waits for room beside the first; the third, which arrives while it waits and finds a
        # free slot, goes after the second, not before it
        self.start(3, bwait=1)
        out = {}

        def go(t):
            out[t] = self.chat(t)["choices"][0]["message"]["content"]
        texts = ["first question LONGREPLY", "second", "third one, with a longer prompt"]
        threads = [threading.Thread(target=go, args=(t,)) for t in texts]
        for th in threads:
            th.start()
            time.sleep(0.15)
        for th in threads:
            th.join(30)
        self.assertEqual(out[texts[1]], "ok, done.")
        self.assertEqual(out[texts[2]], "ok, done.")
        log = self.log.read_text().splitlines()
        self.assertIn("BWAIT", [x.split()[0] for x in log])
        lens = [int(x.split()[2]) for x in log if x.startswith("BGEN")]
        self.assertEqual(len(lens), 3, log)
        self.assertLess(lens[1], lens[2], log)

    def test_a_long_prompt_gives_way_to_a_short_one(self):
        """A long solo prompt read gives way at a chunk boundary to a short request, then continues and is answered."""
        self.start(2)
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertEqual(res[short_q][0], "ok, done.")
        # the long read takes ~1 s (3,000 tokens, 32 a chunk, 10 ms a chunk): the short one did not wait for it
        self.assertLess(res[short_q][1], res[long_q][1] - 0.5, res)
        log = self.log.read_text().splitlines()
        self.assertTrue(any(x.startswith("YIELD ") for x in log), log)
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 2)
        self.assertFalse(any(self.engine.slot_busy))

    def test_a_long_read_gives_way_a_bounded_number_of_times(self):
        """Short requests keep arriving: the read gives way a bounded number of times (PASS_MIN), then runs to the end."""
        self.start(3, nopp=True)
        long_q = "long " * 700
        out, errors = {}, []

        def go(t, n=64):
            try:
                out[t] = self.chat(t, max_tokens=n)["choices"][0]["message"]["content"]
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)
        a = threading.Thread(target=go, args=(long_q,))
        a.start()
        shorts = []
        for i in range(8):
            time.sleep(0.25)
            t = threading.Thread(target=go, args=(f"short {i}",))
            t.start()
            shorts.append(t)
        for t in shorts + [a]:
            t.join(60)
        self.assertEqual(errors, [])
        self.assertEqual(out[long_q], "ok, done.")
        self.assertEqual([out[f"short {i}"] for i in range(8)], ["ok, done."] * 8)
        yields = [x for x in self.log.read_text().splitlines() if x.startswith("YIELD ")]
        self.assertGreaterEqual(len(yields), 1)
        self.assertLessEqual(len(yields), max(1, len(long_q) // ProcessEngine.PASS_MIN), yields)
        self.assertFalse(any(self.engine.slot_busy))

    def test_a_long_request_waiting_its_turn_does_not_block_the_free_slot(self):
        """Two long requests wait for a slot. The first reads; the second is next in the slot line and may not read before
        the first has ended. A short request takes the slot that is free meanwhile."""
        self.start(2, multi=1, ready=8192)
        first, second = "aaaa " * 1200, "bbbb " * 1300
        done, errors, threads = {}, [], []

        def go(t, n):
            try:
                self.assertTrue(self.chat(t, max_tokens=n)["choices"][0]["message"]["content"])
                done[t] = time.time()
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)

        def send(t, n, until):
            threads.append(threading.Thread(target=go, args=(t, n)))
            threads[-1].start()
            deadline = time.time() + 5
            while not until() and time.time() < deadline:
                time.sleep(0.005)
            self.assertTrue(until(), t)
        e = self.engine
        send("one LONGREPLY", 64, lambda: self.log.exists() and "GEN" in self.log.read_text())
        send("two LONGREPLY", 40, lambda: sum(e.slot_busy) == 2)
        send(first, 64, lambda: len(e.admission) == 1)
        send(second, 64, lambda: len(e.admission) == 2)
        deadline = time.time() + 20
        while not (len(done) == 2 and sum(e.slot_busy) == 1) and time.time() < deadline:
            time.sleep(0.005)
        send("short", 64, lambda: "short" in done or first in done)
        for th in threads:
            th.join(30)
        self.assertEqual(errors, [])
        log = self.log.read_text().splitlines()
        self.assertLess(done["short"], done[first], log)
        self.assertLess(done[first], done[second], log)
        self.assertFalse(any(e.slot_busy))

    def test_a_read_that_gave_way_finishes_before_another_long_one_starts(self):
        """Two long prompts and short ones: each short one interrupts the read that runs, and the second long read
        starts once the first has ended."""
        self.start(4, nopp=True)
        first, second = "aaaa " * 600, "bbbb " * 700
        out, errors = {}, []

        def go(t):
            try:
                out[t] = self.chat(t, max_tokens=16)["choices"][0]["message"]["content"]
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)
        threads = []
        for t, delay in ((first, 0.0), (second, 0.2), ("short one", 0.2), ("short two", 0.4)):
            time.sleep(delay)
            threads.append(threading.Thread(target=go, args=(t,)))
            threads[-1].start()
        for th in threads:
            th.join(30)
        self.assertEqual(errors, [])
        self.assertEqual(sorted(out.values()), ["ok, done."] * 4)
        log = self.log.read_text().splitlines()
        self.assertTrue(any(x.startswith("YIELD ") for x in log), log)
        longs = [n for n in (int(x.split()[2]) for x in log if x.startswith("BGEN")) if n > 1000]
        self.assertEqual(longs, sorted(longs), log)     # every run of the first (shorter) one, then the second's
        self.assertFalse(any(self.engine.slot_busy))

    def control_order(self, waiters):
        """`waiters`: (name, prompt length, gave way); all wait for the control lines -> the order they get them in"""
        e, order = self.engine, []

        def take(name, plen, gave_way):
            for _ in e._take_control(threading.Event(), plen, after_epoch=e.ctl_epoch if gave_way else None):
                pass
            order.append(name)
            e._release_control()
        threads = [threading.Thread(target=take, args=w) for w in waiters]
        with e.ctl:
            for th in threads:
                th.start()
            deadline = time.time() + 10
            while len(e.wait_lens) < len(waiters) and time.time() < deadline:
                time.sleep(0.01)
        for th in threads:
            th.join(20)
        self.assertFalse(any(th.is_alive() for th in threads))
        self.assertEqual((e.waiting, e.wait_lens), (0, []))
        return order

    def test_a_read_that_gave_way_is_passed_only_by_much_shorter_ones(self):
        self.start(2)
        self.assertEqual(self.control_order([("long", 3000, False), ("gave way", 2800, True), ("short", 100, False)]),
                         ["short", "gave way", "long"])
        # the short request it gave way to has left: it does not wait for the long one instead
        self.assertEqual(self.control_order([("long", 3000, False), ("gave way", 2800, True)]), ["gave way", "long"])
        # more than half its length: it waits for the read
        self.assertEqual(self.control_order([("medium", 1500, False), ("gave way", 2800, True)]), ["gave way", "medium"])
        # a longer read that gave way lets one under half its length pass, also when that one gave way itself
        self.assertEqual(self.control_order([("gave way", 2800, True), ("half", 1200, True), ("new", 1300, False)]),
                         ["half", "new", "gave way"])

    def test_a_request_waiting_for_a_slot_leaves_the_control_lines(self):
        """Every slot is taken: the request waits for one without holding the control lines (a read that gave way
        waits in its slot for them), and runs once a slot frees."""
        self.start(2)
        with self.engine.slot_cv:
            self.engine.slot_busy[:] = [True, True]
        res = {}
        th = threading.Thread(target=lambda: res.setdefault("r", self.chat("waits for a slot")))
        th.start()
        time.sleep(1.0)
        self.assertTrue(th.is_alive())
        self.assertFalse(self.engine.ctl.locked())
        self.assertFalse(any(x.startswith("BGEN") for x in self.log.read_text().splitlines()))
        with self.engine.slot_cv:
            self.engine.slot_busy[1] = False
            self.engine.slot_cv.notify_all()
        th.join(30)
        self.assertEqual(res["r"]["choices"][0]["message"]["content"], "ok, done.")
        with self.engine.slot_cv:
            self.engine.slot_busy[0] = False

    def test_reads_that_gave_way_in_every_slot_do_not_stall(self):
        """Two long reads, then short requests: no read gives way to a request that finds no free slot, and
        nothing stalls with every slot holding a read that gave way (issue #2)."""
        self.start(2)
        out, errors = {}, []

        def go(t):
            try:
                out[t] = self.chat(t, max_tokens=16)["choices"][0]["message"]["content"]
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)
        texts = [("aaaa " * 600, 0.0), ("bbbb " * 700, 0.05), ("short one", 0.6), ("short two", 0.1)]
        threads = []
        for t, delay in texts:
            time.sleep(delay)
            threads.append(threading.Thread(target=go, args=(t,)))
            threads[-1].start()
        for th in threads:
            th.join(20)
        self.assertFalse(any(th.is_alive() for th in threads))
        self.assertEqual(errors, [])
        self.assertEqual(sorted(out.values()), ["ok, done."] * 4)
        self.assertFalse(any(self.engine.slot_busy))

    def test_no_way_given_to_a_long_one(self):
        """Two prompts of about the same length: no BYIELD (it only goes to a much shorter one)."""
        self.start(2)
        res = self.race("long " * 600, "lung " * 600)
        self.assertEqual(sorted(r[0] for r in res.values()), ["ok, done."] * 2)
        self.assertFalse(any(x.startswith("YIELD ") for x in self.log.read_text().splitlines()))

    def test_left_alone_it_goes_back_to_the_solo_path(self):
        """A request left alone in a slot returns to the solo path (needs INFO slot_cache=1)."""
        self.start(2, slot_cache=True)
        res = {}
        long = threading.Thread(target=lambda: res.setdefault("long", self.chat("LONGREPLY please", max_tokens=200)))
        long.start()
        time.sleep(0.05)
        short = self.chat("short", max_tokens=200)
        long.join(30)
        self.assertEqual(short["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual(res["long"]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        kinds = [x.split()[0] for x in self.log.read_text().splitlines()]
        # solo, then both in slots, then the long one alone again: a GEN after the BGENs
        self.assertIn("BGEN", kinds)
        self.assertEqual(kinds[-1], "GEN", kinds)
        self.assertFalse(any(self.engine.slot_busy))
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 2)


class SessionAffinity(PickSlot):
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

    def test_a_client_can_omit_the_replys_thinking(self):
        e = self.engine(3)
        e.claim_slot(0, "s")
        e.claim_slot(2, "s")
        e._send = lambda line: None
        # The same length can be the latest turn of one slot and a shared system prompt of another.
        e._drain_control = lambda *a, **kw: "PMATCH 1 1216:1400 0:0 1216:7000:turn"
        meet, turns = e._meet(1, born=1)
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
        e._send = sent.append
        e._drain_control = lambda *a, **kw: "PMATCH 7 0:9000 0:0 1216:1216"
        meet, turns = e._meet(7, born=1, adapter="Qwen4%20pi")
        self.assertEqual((meet, turns, e.slot_held), ([0, 0, 1216], set(), [9000, 0, 1216]))
        self.assertEqual(e.pick_slot(meet, 9100, turns=turns), 2)
        e._drain_control = lambda *a, **kw: "PMATCH 7 0:9000 0:0 0:1216"
        meet, turns = e._meet(7, born=1)
        self.assertEqual(e.pick_slot(meet, 9100, turns=turns), 1)        # the empty one
        self.assertEqual(sent, ["PMATCH 7 adapter=Qwen4%20pi", "PMATCH 7"])

    def test_a_move_off_the_sessions_slot_is_logged(self):
        # #2885: a turn that parts from its own slot inside the slot's last reply, with no turn checkpoint there, goes
        # to an empty slot and reads everything again; the server log says so and why.
        e = self.engine(3)
        e.claim_slot(0, "s")
        e._send = lambda line: None
        e._drain_control = lambda *a, **kw: "PMATCH 1 584157:585600 0:0 0:0"
        meet, turns = e._meet(1, born=1)
        self.assertEqual(e.pick_slot(meet, 587182, "s", turns=turns), 1)
        # the engine marks the slot's turn when the prompt keeps the chain's anchor (the user turn's end): it stays
        e._drain_control = lambda *a, **kw: "PMATCH 1 584157:585600:turn 0:0 0:0"
        meet_t, turns_t = e._meet(1, born=1)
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


if __name__ == "__main__":
    unittest.main()
