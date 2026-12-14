"""Post-respell prompt length and effective cap on RESUME: continuations, shutdown and batch handoffs."""
import http.client
import json
import queue
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.engine.slots import AdmissionQueue
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prompt import CLIP_KEY, CTX_SLACK, PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CTX = 8192
TOOLS = [
    {"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "done", "parameters": {"type": "object", "properties": {}}}},
]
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
        self.on_last_token = None
        self.interrupt_at = None
        self.force_finish = None
        self.emit_resume_fields = True
        self.soft_stop_at = None

    def prompt_progress(self):
        return dict(getattr(self._ptl, "state", None) or {})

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
        cap = respell_cap(n + self.delta, n, max_new, self.max_context, clip)
        reread = cap == 0
        eff_prompt = n if reread else n + self.delta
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
        toks = (self.tok.encode(text.removesuffix(END)) + end)[:eff_cap]
        finish = "length"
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
            if self.on_last_token is not None and idx == len(toks) - 1:
                self.on_last_token()
            yield t
            if t in end:
                finish = "stop"
                break
            if stop_soon is not None and stop_soon.is_set():
                finish = "cancel"
                break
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


def _bare_process_engine(batch=0):
    eng = object.__new__(ProcessEngine)
    eng.batch = batch
    eng.max_context = CTX
    eng.info = {"text_prompt": 1, "slot_context": CTX}
    eng.can_stop = True
    eng.silence_s = 5.0
    eng.lines = queue.Queue()
    eng.slot_cv = threading.Condition()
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

    def test_batch_handoff_preserves_shortened_cap_across_solo_and_slot(self):
        eng = _bare_process_engine(batch=2)
        eng.ctl = threading.Lock()
        eng.ctl_epoch = 0
        eng.waiting = 0
        eng.admitting = 0
        eng.slot_order = [0, 1]
        eng.slot_busy = [False, False]
        eng.slot_held = [0, 0]
        eng.slot_epoch = [0, 0]
        eng.slot_used = [0.0, 0.0]
        eng.slot_owner = {}
        eng.slot_thread = [None, None]
        eng.slot_q = [queue.Queue(), queue.Queue()]
        eng.slot_ends = 0
        eng.wait_lens = []
        eng._waiting_sizes = {}
        eng.admission = AdmissionQueue()

        def fake_send(cmd):
            eng._sent.append(cmd)
            if cmd.startswith("PMATCH "):
                eng.lines.put("PMATCH 1 0:0 0:0")
            elif cmd.startswith("GEN "):
                eng.lines.put("RESUME 99 140 10")
                eng.lines.put("T 65")
                eng.lines.put("T 66")
                eng.lines.put("T 67")
                eng.lines.put("DONE 3 140 1.0 1.0 cancel 0 0 99")
            elif cmd.startswith("BGEN "):
                eng.lines.put("RESUME 142 143 7")
                eng.lines.put("T 68")
                eng.lines.put("DONE 1 143 0.5 0.5 length 0 0 142")
                eng.lines.put("BADM 0 1")
                eng.slot_q[0].put("BT 0 69 70 71 72 73 74")
                eng.slot_q[0].put("BDONE 0 7 length 1.0 0 0 1")

        eng._send = fake_send
        eng._hold_prompt = lambda ids, emb: (1, 100)
        eng._may_go_solo = lambda rem, again, emb: False
        eng._solo_kept = lambda *a, **k: None
        eng._note_bdone = lambda *a, **k: None
        eng._hold = lambda *a, **k: None

        held = {"handle": 1, "gen": 1}
        out = [x for x in eng._generate_batched([65] * 100, held, 100, 50, {}, threading.Event(), None, None, None)
               if x is not None]
        self.assertEqual(len(out), 10)
        bgen_cmds = [c for c in eng._sent if c.startswith("BGEN ")]
        self.assertEqual(len(bgen_cmds), 1)
        self.assertEqual(int(bgen_cmds[0].split()[2]), 7)
        self.assertEqual(eng.last["effective_cap"], 10)
        self.assertEqual(eng.last["effective_prompt"], 140)


class RespellContinuationAndShutdownTests(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = RespellEngine(self.tok)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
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

    def _run_clipped_forced_call(self, delta, margin_before_cap=0):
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
        self.engine.on_last_token = self.svc.stopping.set
        choice = self._run_clipped_forced_call(delta=40, margin_before_cap=8)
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


if __name__ == "__main__":
    unittest.main()
