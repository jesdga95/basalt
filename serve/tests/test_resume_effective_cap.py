"""Post-respell prompt length and effective cap on RESUME: continuations, shutdown and batch handoffs."""
import http.client
import json
import queue
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from serve.engine.errors import EngineError
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.engine.slots import AdmissionQueue
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prompt import CLIP_KEY, CTX_SLACK, PromptText
from serve.service import Service
from serve.service_core import pass_effective
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CTX = 8192
TOOLS = [
    {"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "done", "parameters": {"type": "object", "properties": {}}}},
]
BASH_TOOLS = [
    {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}},
]
CALL = ("<tool_call>\n<function=bash>\n<parameter=command>\ncd /tmp && ls -la\n</parameter>\n</function>\n"
        "</tool_call>")
STRAY = ("the reply text is:\n```\n```python\ncode\n```\n<tool_call>...\n```\nso the call is read.\n\n" + CALL)
CLOSE = "</think>\n\n"
END = "<|im_end|>"


def respell_cap(grown: int, n: int, want: int, ctx: int, clip: bool) -> int:
    """Matches src/program/serve/prefix_anchor.hpp."""
    if grown <= n:
        return want
    if ctx <= 8 or grown >= ctx - 8:
        return 0
    room = ctx - 8 - grown
    if want <= room:
        return want
    return room if clip and want == ctx - 8 - n else 0


class RespellEngine(MockEngine):
    """Simulates prepare_prompt + restore(respell_cap) + RESUME <reused> <eff_prompt> <eff_cap>."""

    takes_text = True

    def __init__(self, tok, max_context=CTX):
        super().__init__(tok, "x", max_context=max_context)
        self.passes = []
        self.delta = 5
        self.script = None
        self.last = {}
        self._ptl = threading.local()
        self.on_token = None
        self.on_last_token = None
        self.interrupt_at = None
        self.force_finish = None
        self.emit_resume_fields = True
        self.soft_stop_at = None
        self.soft_window = 1  # window width used when stop_soon fires (1: immediate; >1: finishes current window)
        self.soft_seen = False

    def prompt_progress(self):
        return dict(getattr(self._ptl, "state", None) or {})

    def _pass_delta(self) -> int:
        if callable(self.delta):
            return int(self.delta(len(self.passes)))
        if isinstance(self.delta, (list, tuple)):
            return int(self.delta[min(len(self.passes), len(self.delta) - 1)])
        return int(self.delta)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
        self._ptl.state = None
        clip = bool((sampling or {}).get(CLIP_KEY))
        if isinstance(ids, PromptText):
            clip = clip or bool(ids.clip)
            n = len(ids.ids())
            if ids.clip:
                max_new = min(max_new, self.max_context - CTX_SLACK - n)
            if max_new < 1:
                raise ValueError(f"context_no_room prompt={n} context={self.max_context}")
            ids.set_counted(n, max_new)
            yield None
            ids = ids.ids()
        n = len(ids)
        if n + max_new > self.max_context - CTX_SLACK:
            raise ValueError(f"context_overflow prompt={n} max_new={max_new} context={self.max_context}: too long")
        delta = self._pass_delta()
        cap = respell_cap(n + delta, n, max_new, self.max_context, clip)
        reread = cap == 0
        eff_prompt = n if reread else n + delta
        eff_cap = max_new if reread else cap
        assert eff_prompt + eff_cap <= self.max_context - CTX_SLACK
        if self.emit_resume_fields:
            self._ptl.state = {"cache": 0 if reread else eff_prompt - 1, "prompt": eff_prompt, "cap": eff_cap}
        else:
            self._ptl.state = {"cache": 0 if reread else eff_prompt - 1}
        rec = dict(prompt=n, eff_prompt=eff_prompt, asked=max_new, cap=eff_cap, reread=reread, clip=clip, out=0)
        self.passes.append(rec)
        text = self.script(self.tok.decode(ids), eff_cap)
        end = self.tok.encode(END, parse_special=True) if text.endswith(END) else []
        raw_toks = self.tok.encode(text.removesuffix(END)) + end
        toks = raw_toks[:eff_cap]
        finish = "length" if len(toks) == eff_cap else "stop"
        closed_early = False
        try:
            for idx, t in enumerate(toks):
                if cancel.is_set():
                    finish = "cancel"
                    break
                if self.interrupt_at is not None and idx >= self.interrupt_at:
                    finish = "cancel"
                    break
                rec["out"] += 1
                if self.soft_stop_at is not None and rec["out"] == self.soft_stop_at and stop_soon is not None:
                    stop_soon.set()
                if self.on_token is not None:
                    self.on_token(rec["out"], eff_cap)
                if self.on_last_token is not None and idx == len(toks) - 1:
                    self.on_last_token()
                yield t
                if t in end:
                    finish = "stop"
                    break
                if stop_soon is not None and stop_soon.is_set():
                    self.soft_seen = True
                    if self.soft_window <= 1 or rec["out"] % self.soft_window == 0:
                        finish = "cancel"
                        break
        except GeneratorExit:
            closed_early = True
            raise
        finally:
            if closed_early and finish == "length" and rec["out"] < eff_cap:
                finish = "cancel"
            if self.force_finish is not None:
                finish = self.force_finish
            last = {
                "generated": rec["out"],
                "prompt_tokens": eff_prompt,
                "prompt_ms": 1.0,
                "decode_ms": 1.0,
                "finish": finish,
                "reused": 0 if reread else eff_prompt - 1,
            }
            if self.emit_resume_fields:
                last["effective_cap"] = eff_cap
                last["effective_prompt"] = eff_prompt
            self.last = last


def _bare_process_engine(batch=0, max_context=CTX):
    eng = object.__new__(ProcessEngine)
    eng.batch = batch
    eng.max_context = max_context
    eng.info = {"text_prompt": 1, "slot_context": max_context}
    eng.can_stop = True
    eng.silence_s = 5.0
    eng.lines = queue.Queue()
    eng.slot_cv = threading.Condition()
    eng.prompt_lock = threading.Lock()
    eng.wlock = threading.Lock()
    eng.gen = 1
    eng.ended = False
    eng.last = {}
    eng.progress = None
    eng.prefill_tok_s_mean = None
    eng.read_ms = 0.0
    eng._sent = []

    class _Stdin:
        def write(self_s, data):
            for ln in data.splitlines():
                if ln:
                    eng._sent.append(ln)

        def flush(self_s):
            pass

    eng.proc = SimpleNamespace(stdin=_Stdin(), poll=lambda: None)
    eng.alive = lambda: True
    if batch:
        eng._yielded = None
        eng.ctl = threading.Lock()
        eng.ctl_epoch = 0
        eng.waiting = 0
        eng.admitting = 0
        eng.slot_order = list(range(batch))
        eng.slot_busy = [False] * batch
        eng.slot_held = [0] * batch
        eng.slot_epoch = [0] * batch
        eng.slot_used = [0.0] * batch
        eng.slot_owner = {}
        eng.slot_thread = [None] * batch
        eng.slot_q = [queue.Queue() for _ in range(batch)]
        eng.slot_ends = 0
        eng.wait_lens = []
        eng._waiting_sizes = {}
        eng.admission = AdmissionQueue()
        eng._may_go_solo = lambda rem, again, emb: False
        eng._solo_kept = lambda *a, **k: None
        eng._note_bdone = lambda *a, **k: None
        eng._hold = lambda *a, **k: None
    return eng


class ResumeProtocolTests(unittest.TestCase):
    def test_note_resume_keeps_legacy_two_field_and_parses_extended_fields(self):
        eng = _bare_process_engine()
        eng._reset_read()
        eng._note_resume("RESUME 120")
        self.assertEqual(eng.prompt_progress(), {"cache": 120})
        eng._parse_done("DONE 10 128 1.0 2.0 length 0 0 120")
        self.assertNotIn("effective_cap", eng.last)
        self.assertNotIn("effective_prompt", eng.last)

        eng._reset_read()
        eng._note_resume("RESUME 120 133 8051")
        self.assertEqual(eng.prompt_progress(), {"cache": 120, "prompt": 133, "cap": 8051})
        eng._parse_done("DONE 10 133 1.0 2.0 length 0 0 120")
        self.assertEqual(eng.last["effective_cap"], 8051)
        self.assertEqual(eng.last["effective_prompt"], 133)

    def test_solo_wire_protocol_carries_resume_effective_cap(self):
        eng = _bare_process_engine(batch=0)
        for ln in [
            "PT 100 8084",
            "RESUME 99 140 8044",
            "T 65",
            "T 66",
            "DONE 2 140 1.0 1.0 length 0 0 99",
        ]:
            eng.lines.put(ln)
        pt = PromptText(ByteTokenizer(), "hello", clip=True)
        out = [x for x in eng._generate_once(pt, 8084, {}, threading.Event(), None, None, None, False) if x is not None]
        self.assertEqual(out, [65, 66])
        self.assertEqual(eng.last["effective_prompt"], 140)
        self.assertEqual(eng.last["effective_cap"], 8044)

    def slot_run(self, mode, tokens, produced, reason, *, cap=128, soft=None, later=()):
        eng = _bare_process_engine(batch=2)
        eng.info["continuous"] = 1
        eng.slot_busy[0] = True
        del eng._hold  # use the real slot accounting
        release = eng._release_control

        def handoff():
            release()
            # A different admission can finish before this slot drains.
            eng.lines.put(f"BADM 0 {3 - mode}")
            list(eng._control(threading.Event(), self.fail))

        def send(cmd, **kwargs):
            eng._sent.append(cmd)
            if cmd.startswith("PMATCH "):
                eng.lines.put("PMATCH 1 0:0 0:0")
            elif cmd.startswith("BGEN "):
                if mode == 1:
                    eng.lines.put("T 65")
                eng.lines.put(f"DONE {2 - mode} 3 1.0 0.0 length 0 0 0")
                eng.lines.put(f"BADM 1 {mode}")
                if tokens:
                    eng.slot_q[1].put("BT 1 " + " ".join(map(str, tokens)))
                if later:
                    eng.slot_q[1].put("BT 1 " + " ".join(map(str, later)))
                eng.slot_q[1].put(f"BDONE 1 {produced} {reason} 1.0")

        eng._release_control = handoff
        eng._send = send
        return eng, eng._generate_batched([1, 2, 3], {"handle": 1, "gen": 1}, 3, cap, {},
                                          threading.Event(), None, None, soft)

    def test_slot_completion_counts_its_own_admission_after_control_handoff(self):
        for mode, tokens in ((1, [66, 67]), (2, [65, 66, 67])):
            with self.subTest(mode=mode):
                eng, gen = self.slot_run(mode, tokens, 3, "length", cap=3)
                self.assertEqual(list(gen), [65, 66, 67])
                self.assertEqual(eng.slot_held[1], 5)

    def test_unexpected_slot_end_is_not_a_token_limit(self):
        for received, produced, reason in ((0, 128, "stop"), (1, 128, "length"), (22, 22, "cancel")):
            with self.subTest(received=received, reason=reason):
                eng, gen = self.slot_run(2, [65] * received, produced, reason)
                with self.assertRaisesRegex(EngineError, f"slot 1.*{received}"):
                    list(gen)
                self.assertEqual(eng.slot_busy, [True, False])
                self.assertNotIn("BSTOP 1", eng._sent)

    def test_slot_close_at_eos_checks_for_a_missing_token(self):
        for mode, tokens in ((1, [66, 257]), (2, [65, 66, 257])):
            with self.subTest(mode=mode):
                eng, gen = self.slot_run(mode, tokens, 4, "stop")
                # Service stops reading at EOS, before the generator reaches BDONE.
                self.assertEqual(next(gen), 65)
                self.assertEqual(next(gen), 66)
                self.assertEqual(next(gen), 257)
                with self.assertRaisesRegex(EngineError, "slot 1.*received 3"):
                    gen.close()
                self.assertEqual(eng.slot_busy, [True, False])
                self.assertEqual(eng.slot_held[1], 0)

    def test_slot_close_on_the_admission_token_counts_it_once(self):
        eng, gen = self.slot_run(1, [66, 67], 3, "cancel")
        self.assertEqual(next(gen), 65)
        gen.close()
        self.assertEqual(eng._sent.count("BSTOP 1"), 1)
        self.assertEqual(eng.slot_busy, [True, False])
        self.assertEqual(eng.slot_held[1], 5)

    def test_slot_close_counts_the_rest_of_the_window_and_queued_tokens(self):
        eng, gen = self.slot_run(1, [66, 67], 5, "cancel", later=[68, 69])
        self.assertEqual(next(gen), 65)
        self.assertEqual(next(gen), 66)
        gen.close()
        self.assertEqual(eng._sent.count("BSTOP 1"), 1)
        self.assertEqual(eng.slot_busy, [True, False])
        self.assertEqual(eng.slot_held[1], 7)

    def test_requested_soft_stop_keeps_the_last_window(self):
        soft = threading.Event()
        eng, gen = self.slot_run(1, [66, 67], 3, "cancel", soft=soft)
        self.assertEqual(next(gen), 65)
        soft.set()
        self.assertEqual(list(gen), [66, 67])
        self.assertEqual(eng._sent.count("BSTOP 1"), 1)
        self.assertEqual(eng.slot_held[1], 5)

    def test_batch_handoff_preserves_shortened_cap_across_solo_and_slot(self):
        eng = _bare_process_engine(batch=2)
        eng.info["slot_context"] = 8192
        canon_n = 8134  # room = 50; respell +40 -> eff_prompt = 8174, eff_cap = 10

        def fake_send(cmd, **_kw):
            eng._sent.append(cmd)
            if cmd.startswith("PMATCH "):
                eng.lines.put("PMATCH 1 0:0 0:0")
            elif cmd.startswith("GEN "):
                eng.lines.put("RESUME 8173 8174 10")
                eng.lines.put("T 65")
                eng.lines.put("T 66")
                eng.lines.put("T 67")
                eng.lines.put("DONE 3 8174 1.0 1.0 cancel 0 0 8173")
            elif cmd.startswith("BGEN "):
                eng.lines.put("RESUME 8176 8177 7")
                eng.lines.put("T 68")
                eng.lines.put("DONE 1 8177 0.5 0.5 length 0 0 8176")
                eng.lines.put("BADM 0 1")
                eng.slot_q[0].put("BT 0 69 70 71 72 73 74")
                eng.slot_q[0].put("BDONE 0 7 length 1.0 0 0 1")

        eng._send = fake_send
        eng._hold_prompt = lambda ids, emb, expected_gen=None: (1, canon_n, eng.gen)

        held = {"handle": 1, "gen": 1}
        out = [x for x in eng._generate_batched([65] * canon_n, held, canon_n, 50, {CLIP_KEY: True},
                                                threading.Event(), None, None, None) if x is not None]
        self.assertEqual(len(out), 10)
        bgen_cmds = [c for c in eng._sent if c.startswith("BGEN ")]
        self.assertEqual(len(bgen_cmds), 1)
        self.assertEqual(int(bgen_cmds[0].split()[2]), 7)
        self.assertEqual(eng.last["effective_cap"], 10)
        self.assertEqual(eng.last["effective_prompt"], 8174)

    def test_bwait_with_and_without_pp_discards_provisional_resume_metadata(self):
        canon_n = 8134  # room = 50
        for with_pp in (False, True):
            with self.subTest(with_pp=with_pp):
                eng = _bare_process_engine(batch=2)
                eng.info["continuous"] = 1
                attempts = [0]

                def fake_send(cmd, **_kw):
                    eng._sent.append(cmd)
                    if cmd.startswith("PMATCH "):
                        eng.lines.put("PMATCH 1 0:0 0:0")
                    elif cmd.startswith("BGEN "):
                        attempts[0] += 1
                        if attempts[0] == 1:
                            # First attempt respells to +40 (eff_cap=10), then hits BWAIT
                            eng.lines.put("RESUME 8100 8174 10")
                            if with_pp:
                                eng.lines.put("PP 8120 8174 1.0 20000.0")
                            eng.lines.put("BWAIT 0")
                        else:
                            # Retry uses canonical spelling (cap=50) and succeeds
                            eng.lines.put("RESUME 0 8134 50")
                            eng.lines.put("T 65")
                            eng.lines.put("DONE 1 8134 1.0 1.0 length 0 0 0")
                            eng.lines.put("BADM 0 1")
                            eng.slot_q[0].put("BT 0 " + " ".join(["66"] * 49))
                            eng.slot_q[0].put("BDONE 0 50 length 2.0 0 0 1")

                eng._send = fake_send
                eng._hold_prompt = lambda ids, emb, expected_gen=None: (1, canon_n, eng.gen)

                held = {"handle": 1, "gen": 1}
                out = [x for x in eng._generate_batched([65] * canon_n, held, canon_n, 50, {CLIP_KEY: True},
                                                        threading.Event(), None, None, None) if x is not None]
                self.assertEqual(len(out), 50)
                bgen_cmds = [c for c in eng._sent if c.startswith("BGEN ")]
                self.assertEqual([int(c.split()[2]) for c in bgen_cmds], [50, 50])
                self.assertEqual(eng.last["effective_cap"], 50)
                self.assertEqual(eng.last["effective_prompt"], 8134)

    def test_byield_retry_discards_provisional_resume_metadata(self):
        canon_n = 8134  # room = 50
        eng = _bare_process_engine(batch=2)
        eng.info["continuous"] = 1
        attempts = [0]

        def fake_send(cmd, **_kw):
            eng._sent.append(cmd)
            if cmd.startswith("PMATCH "):
                eng.lines.put("PMATCH 1 0:0 0:0")
            elif cmd.startswith("BGEN "):
                attempts[0] += 1
                if attempts[0] == 1:
                    eng.lines.put("RESUME 8100 8174 10")
                    eng.lines.put("PP 8120 8174 1.0 20000.0")
                    eng.lines.put("YIELDED 0 8120")
                    eng.lines.put("DONE 0 8174 1.0 0.0 cancel 0 0 8100")
                    eng.lines.put("BADM 0 0")
                else:
                    eng.lines.put("RESUME 0 8134 50")
                    eng.lines.put("T 65")
                    eng.lines.put("DONE 1 8134 1.0 1.0 length 0 0 0")
                    eng.lines.put("BADM 0 1")
                    eng.slot_q[0].put("BT 0 " + " ".join(["66"] * 49))
                    eng.slot_q[0].put("BDONE 0 50 length 2.0 0 0 1")

        eng._send = fake_send
        eng._hold_prompt = lambda ids, emb, expected_gen=None: (1, canon_n, eng.gen)

        held = {"handle": 1, "gen": 1}
        out = [x for x in eng._generate_batched([65] * canon_n, held, canon_n, 50, {CLIP_KEY: True},
                                                threading.Event(), None, None, None) if x is not None]
        self.assertEqual(len(out), 50)
        bgen_cmds = [c for c in eng._sent if c.startswith("BGEN ")]
        self.assertEqual([int(c.split()[2]) for c in bgen_cmds], [50, 50])
        self.assertEqual(eng.last["effective_cap"], 50)
        self.assertEqual(eng.last["effective_prompt"], 8134)

    def test_batch_handoff_updates_effective_prompt_when_spelling_changes(self):
        # Solo run uses respelled prompt (+40) then hands off after 3 tokens to a batch slot with canonical spelling
        # (and vice versa): effective_prompt must reflect the final committed spelling in pass-start coordinates.
        for solo_delta, slot_delta, expected_room in ((40, 0, 40), (0, 40, 0)):
            with self.subTest(solo_delta=solo_delta, slot_delta=slot_delta):
                eng = _bare_process_engine(batch=2)

                def fake_send(cmd, **_kw):
                    eng._sent.append(cmd)
                    if cmd.startswith("PMATCH "):
                        eng.lines.put("PMATCH 1 0:0 0:0")
                    elif cmd.startswith("GEN "):
                        p = 7964 + solo_delta
                        for ln in (f"RESUME {p - 1} {p} 180", "T 65", "T 66", "T 67",
                                   f"DONE 3 {p} 1.0 1.0 cancel 0 0 {p - 1}"):
                            eng.lines.put(ln)
                    elif cmd.startswith("BGEN "):
                        p = 7967 + slot_delta
                        for ln in (f"RESUME {p - 1} {p} 177", "T 66",
                                   f"DONE 1 {p} 1.0 1.0 length 0 0 {p - 1}", "BADM 0 1"):
                            eng.lines.put(ln)
                        eng.slot_q[0].put("BT 0 " + " ".join(["65"] * 176))
                        eng.slot_q[0].put("BDONE 0 177 length 2.0 0 0 29")

                eng._send = fake_send
                eng._hold_prompt = lambda ids, emb, expected_gen=None: (1, 7964, eng.gen)
                prior = eng.last
                out = [x for x in eng._generate_batched([65] * 7964, {"handle": 1, "gen": 1}, 7964, 180,
                                                        {CLIP_KEY: True}, threading.Event(), None, None, None)
                       if x is not None]
                self.assertEqual(len(out), 180)
                self.assertEqual(eng.last["effective_prompt"], 7964 + slot_delta)
                _, room_left, _ = pass_effective(eng, prior, 180, 220, 180, 180, rest_of_ctx=True, drained=True)
                self.assertEqual(room_left, expected_room)

    def test_live_pass_effective_after_handoff_does_not_double_count_pre_handoff_output(self):
        # Solo emits 180 tokens, then hands off to a batch slot with remaining cap 302 (total cap 482) under both
        # BADM 1 (admission emits first token) and BADM 2 (admission emits 0 tokens; slot emits all).
        # At token 326 live during the slot run, pass_effective() must report 482 - 326 = 156 tokens left, not 0.
        canon_n = 7702  # canonical room = 482
        for mode in (1, 2):
            with self.subTest(badm_mode=mode):
                eng = _bare_process_engine(batch=2)

                def fake_send(cmd, **_kw):
                    eng._sent.append(cmd)
                    if cmd.startswith("PMATCH "):
                        eng.lines.put("PMATCH 1 0:0 0:0")
                    elif cmd.startswith("GEN "):
                        eng.lines.put(f"RESUME {canon_n - 1} {canon_n} 482")
                        for _ in range(180):
                            eng.lines.put("T 65")
                        eng.lines.put(f"DONE 180 {canon_n} 1.0 1.0 cancel 0 0 {canon_n - 1}")
                    elif cmd.startswith("BGEN "):
                        p2 = canon_n + 180
                        first = 2 - mode
                        eng.lines.put(f"RESUME {p2 - 1} {p2} 302")
                        if first:
                            eng.lines.put("T 66")
                        eng.lines.put(f"DONE {first} {p2} 1.0 1.0 length 0 0 {p2 - 1}")
                        eng.lines.put(f"BADM 0 {mode}")
                        eng.slot_q[0].put("BT 0 " + " ".join(["66"] * (151 - first)))
                        eng.slot_q[0].put("BDONE 0 151 cancel 1.0 0 0 1")

                eng._send = fake_send
                eng._hold_prompt = lambda ids, emb, expected_gen=None: (1, canon_n, eng.gen)
                prior = eng.last
                gen = eng._generate_batched([65] * canon_n, {"handle": 1, "gen": 1}, canon_n, 482,
                                            {CLIP_KEY: True}, threading.Event(), None, None, None)
                live_seen = None
                live_default = None
                count = 0
                try:
                    for t in gen:
                        if t is None:
                            continue
                        count += 1
                        if count == 326:
                            live_seen = pass_effective(eng, prior, 482, 482, count, count, rest_of_ctx=True, live=True)
                            live_default = pass_effective(eng, prior, 482, 482, count, count, rest_of_ctx=True)
                            break
                finally:
                    gen.close()
                self.assertEqual(live_seen, (482, 156, False))
                self.assertEqual(live_default, (482, 156, False))


class RespellContinuationAndShutdownTests(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = RespellEngine(self.tok)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.thinking_loop_tokens = 0        # the made-up thinking repeats itself
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def chat(self, prompt_text="x" * 3000, expect_status=200, **kw):
        body = {"model": "basalt", "messages": [{"role": "user", "content": prompt_text}], **kw}
        status, data = self.post("/v1/chat/completions", body)
        self.assertEqual(status, expect_status, data)
        return data

    def raw(self, prompt_text="x" * 3000, expect_status=200, **kw):
        body = {"model": "basalt", "prompt": prompt_text, **kw}
        status, data = self.post("/v1/completions", body)
        self.assertEqual(status, expect_status, data)
        return data

    def _run_clipped_forced_call(self, delta, margin_before_cap=0, stop_during_test=False):
        self.svc.answer_room = 0
        self.engine.delta = delta
        after = {"n": None}

        def script(text, cap):
            if text.rstrip().endswith("<tool_call>"):
                return "<function=search>\n<parameter=q>\n" + "z" * CTX
            lead = 40 if after["n"] is None else cap - margin_before_cap - len(CLOSE) - after["n"]
            return ("tu" * CTX)[:lead] + CLOSE + "a" * CTX

        self.engine.script = script
        self.chat(tools=TOOLS, tool_choice="required")
        after["n"] = self.engine.passes[0]["out"] - 40 - len(CLOSE)
        self.engine.passes.clear()
        if stop_during_test:
            # Trigger stopping deterministically mid-pass of the request under test (not during calibration)
            self.engine.on_token = lambda count, eff_cap: self.svc.stopping.set() if count == 50 else None
        return self.chat(tools=TOOLS, tool_choice="required")["choices"][0]

    def test_clipped_forced_call_small_delta_ends_in_one_pass(self):
        choice = self._run_clipped_forced_call(delta=5)
        self.assertEqual(len(self.engine.passes), 1)
        self.assertEqual(choice["finish_reason"], "length")

    def test_clipped_forced_call_equal_delta_ends_in_one_pass(self):
        choice = self._run_clipped_forced_call(delta=14)
        self.assertEqual(len(self.engine.passes), 1)
        self.assertEqual(choice["finish_reason"], "length")

    def test_clipped_forced_call_large_delta_avoids_extra_pass_and_reread(self):
        choice = self._run_clipped_forced_call(delta=40)
        self.assertEqual(len(self.engine.passes), 1)
        self.assertFalse(self.engine.passes[0]["reread"])
        self.assertEqual(choice["finish_reason"], "length")
        self.assertNotIn("<tool_call>", choice["message"].get("content") or "")

    def test_clipped_forced_call_early_close_without_physical_room_avoids_reread(self):
        choice = self._run_clipped_forced_call(delta=40, margin_before_cap=8)
        self.assertEqual(len(self.engine.passes), 1)
        self.assertEqual(choice["finish_reason"], "length")

    def test_clipped_forced_call_early_close_with_physical_room_continues_without_reread(self):
        choice = self._run_clipped_forced_call(delta=40, margin_before_cap=25)
        self.assertEqual(len(self.engine.passes), 2)
        self.assertFalse(self.engine.passes[1]["reread"])
        self.assertGreaterEqual(self.engine.passes[1]["out"], 1)
        self.assertEqual(choice["finish_reason"], "length")

    def test_soft_stop_at_shortened_cap_does_not_resume(self):
        self.svc.answer_room = 0
        self.engine.delta = 5
        self.engine.script = lambda text, cap: ("tu" * CTX)[:cap]
        self.chat(enable_thinking=True)
        eff_cap = self.engine.passes[0]["cap"]
        self.engine.passes.clear()
        self.engine.soft_stop_at = eff_cap
        choice = self.chat(enable_thinking=True)["choices"][0]
        self.assertEqual(len(self.engine.passes), 1)
        self.assertEqual(choice["finish_reason"], "length")

    def test_soft_stop_selection_uses_live_resume_room_with_window_delay(self):
        # Uncapped request with answer_room=81 (no explicit reasoning_budget_tokens, so `capped` is False and the
        # pass actually reaches the live hard-vs-soft stop check). Canonical room = 482 -> auto budget = 401; with
        # delta = 70 effective room = 412 (only 11 + 0..3 tokens left at budget). Use answer_room=81, canon_room=482
        # -> budget = 482 - 81 - 74 (wrap_up) = 327; delta = 141 -> effective room = 341 (14 left at budget: 11 close
        # + 3 for "ok<|im_end|>"). A 7-token soft-stop window would overrun to 329 (leaving 0 answer tokens); live
        # RESUME room forces an immediate hard stop at 327 (soft_seen stays False) so the answer completes with "stop".
        self.svc.answer_room = 81
        self.engine.delta = 141
        self.engine.soft_window = 7
        self.engine.script = lambda text, cap: (
            "ok" + END if "</think>" in text.split("<|im_start|>assistant")[-1] else ("tu" * CTX)
        )
        choice = self.chat(prompt_text="x" * (7702 - 244))["choices"][0]
        self.assertFalse(self.engine.soft_seen, "live RESUME room must trigger hard stop instead of soft stop")
        self.assertEqual(len(self.engine.passes), 2)
        self.assertFalse(self.engine.passes[1]["reread"])
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["content"], "ok")

    def test_budget_pass_near_full_context_downgrades_wrapup_and_keeps_respell(self):
        self.svc.answer_room = 0
        self.engine.delta = 40
        self.engine.script = lambda text, cap: (
            "ok" + END if "</think>" in text.split("<|im_start|>assistant")[-1] else ("tu" * CTX)
        )
        choice = self.chat(prompt_text="x" * 7706, reasoning_budget_tokens=180)["choices"][0]
        self.assertEqual(len(self.engine.passes), 2)
        self.assertFalse(self.engine.passes[1]["reread"])
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["content"], "ok")

    def test_explicit_smaller_max_tokens_with_fit_max_tokens_preserves_answer_pass(self):
        # Canonical prompt 7964 (room 220), explicit max_tokens=210 (< 220) with --fit-max-tokens (clip=True),
        # budget=180, delta=40. Pass 1 fits in the respelled context (180 == 8184 - 8004), but pass 2 must still
        # run (refusing respell) to honor the explicit smaller max_tokens=210.
        self.svc.answer_room = 0
        self.svc.fit_max_tokens = True
        self.engine.delta = 40
        self.engine.script = lambda text, cap: (
            "ok" + END if "</think>" in text.split("<|im_start|>assistant")[-1] else ("tu" * CTX)
        )
        choice = self.chat(prompt_text="x" * (7964 - 244), max_tokens=210, reasoning_budget_tokens=180)["choices"][0]
        self.assertEqual(len(self.engine.passes), 2)
        self.assertTrue(self.engine.passes[1]["reread"])
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["content"], "ok")

    def test_completed_budget_pass_at_exact_physical_limit_keeps_length_on_shutdown_cancel_race(self):
        # Canonical prompt 7964 (room 220), no max_tokens, budget=180, delta=40 -> eff_prompt=8004, eff_cap=180 == cap.
        # Pass 1 delivers all 180 tokens that physically fit; STOP arrives on the final token (finish="cancel") while
        # stopping is set -> must keep 200 length, not 503.
        self.svc.answer_room = 0
        self.engine.delta = 40
        self.engine.script = lambda text, cap: "tu" * CTX
        self.engine.on_last_token = self.svc.stopping.set
        self.engine.force_finish = "cancel"
        data = self.chat(prompt_text="x" * (7964 - 244), reasoning_budget_tokens=180, expect_status=200)
        self.assertEqual(data["choices"][0]["finish_reason"], "length")
        self.assertEqual(len(self.engine.passes), 1)
        self.assertEqual(self.engine.passes[0]["out"], 180)

    def test_markup_retry_after_eos_keeps_rest_of_context_respell_eligibility(self):
        # Pass 1 ends on ordinary EOS with dead tool markup (STRAY). The retry pass replaces that EOS with the note's
        # leading IM_END, so pass 2 must still ask for exact canonical room (ctx - 8 - len(prompt2)) and keep respell.
        self.engine.delta = 40
        self.engine.script = lambda text, cap: (
            CALL + END if "tool call that was not run" in text else STRAY + END
        )
        data = self.chat(enable_thinking=False, tools=BASH_TOOLS, expect_status=200)
        self.assertEqual(len(self.engine.passes), 2)
        p2 = self.engine.passes[1]
        self.assertEqual(p2["asked"], CTX - CTX_SLACK - p2["prompt"])
        self.assertFalse(p2["reread"], f"retry pass lost rest-of-context respell eligibility: {p2}")
        self.assertEqual(data["choices"][0]["finish_reason"], "tool_calls")

    def test_chat_shortened_cap_during_shutdown_keeps_length(self):
        self.engine.delta = 40
        self.engine.script = lambda text, cap: "a" * CTX
        self.engine.on_last_token = self.svc.stopping.set
        data = self.chat(enable_thinking=False, expect_status=200)
        self.assertEqual(data["choices"][0]["finish_reason"], "length")
        self.assertEqual(self.engine.passes[0]["out"], self.engine.passes[0]["asked"] - 40)

    def test_raw_shortened_cap_during_shutdown_keeps_length(self):
        self.engine.delta = 40
        self.engine.script = lambda text, cap: "a" * CTX
        self.engine.on_last_token = self.svc.stopping.set
        data = self.raw(expect_status=200)
        self.assertEqual(data["choices"][0]["finish_reason"], "length")
        self.assertEqual(self.engine.passes[0]["out"], self.engine.passes[0]["asked"] - 40)

    def test_chat_room_exhausted_during_shutdown_keeps_length(self):
        choice = self._run_clipped_forced_call(delta=40, margin_before_cap=8, stop_during_test=True)
        self.assertTrue(self.svc.stopping.is_set())
        self.assertEqual(choice["finish_reason"], "length")

    def test_chat_genuine_interrupt_during_shutdown_errors(self):
        self.engine.delta = 40
        self.engine.interrupt_at = 50

        def trigger(text, cap):
            self.svc.stopping.set()
            return "a" * CTX

        self.engine.script = trigger
        data = self.chat(enable_thinking=False, expect_status=503)
        self.assertIn("the server is stopping", json.dumps(data))

    def test_raw_genuine_interrupt_during_shutdown_errors(self):
        self.engine.delta = 40
        self.engine.interrupt_at = 50

        def trigger(text, cap):
            self.svc.stopping.set()
            return "a" * CTX

        self.engine.script = trigger
        data = self.raw(expect_status=503)
        self.assertIn("the server is stopping", json.dumps(data))

    def test_stop_race_on_final_token_of_shortened_cap_keeps_length(self):
        self.engine.delta = 40
        self.engine.script = lambda text, cap: "a" * CTX
        self.engine.on_last_token = self.svc.stopping.set
        self.engine.force_finish = "cancel"
        data = self.chat(enable_thinking=False, expect_status=200)
        self.assertEqual(data["choices"][0]["finish_reason"], "length")


class RequestBudgetCapTests(unittest.TestCase):
    def test_thinking_that_ends_before_the_requests_own_budget_keeps_the_whole_cap(self):
        """The request's budget (1536) caps the clipped first pass, the answer room then lowers it: the thinking ends by
        itself long before either, and the answer still gets the rest of max_new."""
        tok = ByteTokenizer()
        eng = RespellEngine(tok)
        eng.delta = 0
        words = "".join(f"{i} " for i in range(5000))
        full = words[:300] + CLOSE + words[:3000] + END

        def script(prompt, _cap):
            said = prompt.rsplit("<think>\n", 1)[-1]
            return full[len(said):]
        eng.script = script
        svc = Service(eng, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.fit_max_tokens = True
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], None, {"enable_thinking": True}, 2048)
        done = [v for k, v in svc.run(ids, thinking, None, max_new, {"reasoning_budget_tokens": 1536}, threading.Event())
                if k == "done"][0]
        self.assertEqual(done["completion_tokens"], 2048)


if __name__ == "__main__":
    unittest.main()
