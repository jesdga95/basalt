"""Tests for non-blocking SSE burst draining in EngineSolo and Service."""
from __future__ import annotations

import queue
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from serve.engine.process_control import _WAKE
from serve.engine.process_solo import EngineSolo
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.tests.test_server import CTX, ROOT
from serve.util.text import ByteTokenizer


class _FakePipe:
    def __init__(self):
        self.written = []

    def write(self, data):
        self.written.append(data)

    def flush(self):
        pass


class _FakeProc:
    def __init__(self):
        self.stdin = _FakePipe()


class _FakeRun:
    def __init__(self, lines):
        self.proc = _FakeProc()
        self.wlock = threading.Lock()
        self.lines = lines


class _DummySolo(EngineSolo):
    def __init__(self, lines, max_context=CTX):
        self._run = _FakeRun(lines)
        self.max_context = max_context
        self.silence_s = 5.0
        self.can_stop = True
        self.info = {}
        self.last = None
        self.progress = None

    def alive(self):
        return True

    def _reset_read(self):
        pass

    def _start_read(self):
        pass

    def _end_read(self):
        pass

    def sampling_keys(self, sampling):
        return ""

    def _parse_done(self, line):
        self.last = {"finish": "stop"}

    def _died(self):
        return RuntimeError("died")

    def _silent(self, msg, run):
        return RuntimeError(msg)


class _BurstMockEngine:
    def __init__(self, tok: ByteTokenizer, tokens: list[int], burst_groups: list[list[int]]):
        self.tok = tok
        self.tokens = tokens
        self.burst_groups = burst_groups
        self.max_context = CTX
        self.eos_ids = lambda: set()
        self.stop_ids = set()
        self.last = None
        self._local = threading.local()

    def has_buffered_token(self) -> bool:
        return bool(getattr(self._local, "more", False))

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None,
                 pin_session=False, stamps=None):
        try:
            for grp in self.burst_groups:
                for i, t in enumerate(grp):
                    self._local.more = (i + 1 < len(grp))
                    yield t
        finally:
            self._local.more = False
        self.last = {"finish": "stop", "reused": 0}


class TestSseBurstDrain(unittest.TestCase):
    def test_engine_solo_drains_burst_and_preserves_done_and_logprobs(self):
        q: queue.Queue = queue.Queue()
        q.put("T 65\n")
        q.put("P 66 -0.1\n")
        q.put("T 66\n")
        q.put(_WAKE)
        q.put("T 67\n")
        q.put("DONE 3 3 1.0 1.0 stop\n")
        eng = _DummySolo(q)
        cancel = threading.Event()
        got = []
        more_flags = []
        for tok in eng.generate([1, 2], 16, {}, cancel):
            got.append((int(tok), getattr(tok, "lp", None)))
            more_flags.append(eng.has_buffered_token())
        self.assertEqual([t for t, _ in got], [65, 66, 67])
        self.assertIsNone(got[0][1])
        self.assertIsNotNone(got[1][1])
        self.assertIsNone(got[2][1])
        self.assertEqual(more_flags, [True, True, False])
        self.assertFalse(eng.has_buffered_token())
        self.assertEqual(eng.last, {"finish": "stop"})

    def test_engine_solo_early_close_uses_pending_done(self):
        q: queue.Queue = queue.Queue()
        q.put("T 65\n")
        q.put("T 66\n")
        q.put("T 67\n")
        q.put("DONE 3 3 1.0 1.0 stop\n")
        eng = _DummySolo(q)
        cancel = threading.Event()
        gen = eng.generate([1], 16, {}, cancel)
        self.assertEqual(int(next(gen)), 65)
        self.assertTrue(eng.has_buffered_token())
        gen.close()  # must not hang even though DONE was already popped into pending_lines
        self.assertFalse(eng.has_buffered_token())
        self.assertEqual(eng.last, {"finish": "stop"})

    def test_engine_solo_single_token_has_no_buffered_flag(self):
        q: queue.Queue = queue.Queue()
        q.put("T 65\n")
        eng = _DummySolo(q)
        cancel = threading.Event()
        gen = eng.generate([1], 16, {}, cancel)
        self.assertEqual(int(next(gen)), 65)
        self.assertFalse(eng.has_buffered_token())
        q.put("DONE 1 1 1.0 1.0 stop\n")
        gen.close()

    def test_service_coalesces_burst_into_single_content_event(self):
        tok = ByteTokenizer()
        text = "Hello world from a fast suffix burst!"
        toks = tok.encode(text)
        eng = _BurstMockEngine(tok, toks, [toks])
        svc = Service(eng, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        content_events = []
        done = None
        for kind, val in svc.run([1, 2, 3], False, [], 64, {}, threading.Event()):
            if kind == "event" and val.kind == "content":
                content_events.append(val.text)
            elif kind == "done":
                done = val
        self.assertEqual("".join(content_events), text)
        self.assertEqual(len(content_events), 1)
        self.assertEqual(done["completion_tokens"], len(toks))

    def test_reasoning_burst_coalesces_and_preserves_transitions(self):
        from serve.models.mistral5 import Mistral5, Mistral5Template
        import re

        class _ThinkTok(ByteTokenizer):
            def __init__(self):
                super().__init__()
                self.specials = {"[THINK]": 300, "[/THINK]": 301, "[TOOL_CALLS]": 302, "[ARGS]": 303, "</s>": 304}
                self.rev = {v: k for k, v in self.specials.items()}
                self._re = re.compile("|".join(re.escape(k) for k in sorted(self.specials, key=len, reverse=True)))

            def encode(self, text: str, parse_special: bool = False, plain=(), cuts=()) -> list[int]:
                if not parse_special:
                    return super().encode(text)
                out = []
                pos = 0
                for m in self._re.finditer(text):
                    if m.start() > pos:
                        out.extend(super().encode(text[pos:m.start()]))
                    out.append(self.specials[m.group(0)])
                    pos = m.end()
                if pos < len(text):
                    out.extend(super().encode(text[pos:]))
                return out

            def decode(self, ids: list[int], errors: str = "replace") -> str:
                parts = []
                for i in ids:
                    if i in self.rev:
                        parts.append(self.rev[i])
                    else:
                        parts.append(super().decode([i], errors=errors))
                return "".join(parts)

        tok = _ThinkTok()
        seq = tok.encode('[THINK]Step one thinking smoothly[/THINK]Done![TOOL_CALLS]ping[ARGS]{"x":1}</s>', parse_special=True)
        eng = _BurstMockEngine(tok, seq, [seq])
        eng.eos_ids = lambda: {304}
        svc = Service(eng, tok, Mistral5Template(), dialect=Mistral5())
        events = []
        done = None
        for kind, val in svc.run([1, 2], True, [{"name": "ping"}], 128, {}, threading.Event()):
            if kind == "event":
                events.append((val.kind, val.text))
            elif kind == "done":
                done = val
        reasoning = "".join(t for k, t in events if k == "reasoning")
        content = "".join(t for k, t in events if k == "content")
        self.assertEqual(reasoning, "Step one thinking smoothly")
        self.assertEqual(content, "Done!")
        self.assertTrue(any(k == "tool_call" for k, _ in events))
        self.assertEqual(sum(1 for k, _ in events if k == "reasoning"), 1)
        self.assertIsNotNone(done)

    def _make_think_tok(self):
        import re

        class _ThinkTok(ByteTokenizer):
            def __init__(self):
                super().__init__()
                self.specials = {"[THINK]": 300, "[/THINK]": 301, "[TOOL_CALLS]": 302, "[ARGS]": 303, "</s>": 304}
                self.rev = {v: k for k, v in self.specials.items()}
                self._re = re.compile("|".join(re.escape(k) for k in sorted(self.specials, key=len, reverse=True)))

            def encode(self, text: str, parse_special: bool = False, plain=(), cuts=()) -> list[int]:
                if not parse_special:
                    return super().encode(text)
                out, pos = [], 0
                for m in self._re.finditer(text):
                    if m.start() > pos:
                        out.extend(super().encode(text[pos:m.start()]))
                    out.append(self.specials[m.group(0)])
                    pos = m.end()
                if pos < len(text):
                    out.extend(super().encode(text[pos:]))
                return out

            def decode(self, ids: list[int], errors: str = "replace") -> str:
                return "".join(self.rev[i] if i in self.rev else ByteTokenizer.decode(self, [i], errors=errors) for i in ids)

        return _ThinkTok()

    def test_reasoning_loop_stop_fires_mid_burst(self):
        from unittest import mock
        from serve.models.mistral5 import Mistral5, Mistral5Template
        tok = self._make_think_tok()
        seq = [300, 65, 65, 65, 65, 65, 65, 65, 65]
        # Yield the burst on pass 1 only; pass 2 (after loop-stop wrap) ends cleanly.
        eng = _BurstMockEngine(tok, seq, [seq])
        orig_gen = eng.generate
        calls = 0

        def one_shot(*a, **kw):
            nonlocal calls
            calls += 1
            if calls == 1:
                yield from orig_gen(*a, **kw)
            else:
                eng.last = {"finish": "stop", "reused": 0}

        eng.generate = one_shot
        svc = Service(eng, tok, Mistral5Template(), dialect=Mistral5())
        svc.thinking_loop_tokens = 4
        with mock.patch.object(svc, "answer_budget", return_value=0):
            evs = []
            for kind, val in svc.run([1], True, [], 64, {}, threading.Event()):
                if kind == "event":
                    evs.append((val.kind, val.text))
        joined = "".join(t for k, t in evs if k == "reasoning")
        self.assertEqual(joined.count("A"), 4)
        self.assertGreaterEqual(calls, 2)

    def test_budget_and_phase_thinking_disable_reasoning_burst(self):
        from unittest import mock
        from serve.models.mistral5 import Mistral5, Mistral5Template
        tok = self._make_think_tok()
        seq = [300] + [ord(c) for c in "abcdef"]
        eng = _BurstMockEngine(tok, seq, [seq])
        orig_gen = eng.generate
        calls = 0

        def one_shot(*a, **kw):
            nonlocal calls
            calls += 1
            if calls == 1:
                max_new = a[1]
                for i, t in enumerate(orig_gen(*a, **kw)):
                    if i >= max_new:
                        break
                    yield t
            else:
                eng.last = {"finish": "stop", "reused": 0}

        eng.generate = one_shot
        svc = Service(eng, tok, Mistral5Template(), dialect=Mistral5())
        svc.reasoning_budget_tokens = 3
        with mock.patch.object(svc, "answer_budget", return_value=3):
            evs = []
            for kind, val in svc.run([1], True, [], 64, {}, threading.Event()):
                if kind == "event":
                    evs.append((val.kind, val.text))
        self.assertEqual("".join(t for k, t in evs if k == "reasoning"), "ab")
        self.assertGreaterEqual(calls, 2)

        # Verify burst actually skips parser.feed on plain reasoning tokens when budget=0.
        seq_b = tok.encode("[THINK]Step one thinking smoothly[/THINK]Done!", parse_special=True)
        eng_b = _BurstMockEngine(tok, seq_b, [seq_b])
        svc_b = Service(eng_b, tok, Mistral5Template(), dialect=Mistral5())
        orig_parser = Mistral5.parser
        feeds = []

        def tracked_parser(self_d, *a, **kw):
            p = orig_parser(self_d, *a, **kw)
            orig_feed = p.feed

            def feed(text, *fa, **fkw):
                feeds.append(text)
                return orig_feed(text, *fa, **fkw)
            p.feed = feed
            return p

        with mock.patch.object(svc_b, "answer_budget", return_value=0), \
             mock.patch.object(Mistral5, "parser", tracked_parser):
            evs_b = [(val.kind, val.text) for kind, val in svc_b.run([1], True, [], 64, {}, threading.Event()) if kind == "event"]
        self.assertEqual("".join(t for k, t in evs_b if k == "reasoning"), "Step one thinking smoothly")
        self.assertEqual("".join(t for k, t in evs_b if k == "content"), "Done!")
        self.assertLess(len(feeds), 10)

        # phase_thinking transition on [/THINK] closes cleanly with buffered tokens
        seq2 = tok.encode("[THINK]hi there[/THINK]answer", parse_special=True)
        eng2 = _BurstMockEngine(tok, seq2, [seq2])
        svc2 = Service(eng2, tok, Mistral5Template(), dialect=Mistral5())
        with mock.patch.object(svc2, "answer_budget", return_value=0):
            evs2 = []
            for kind, val in svc2.run([1], True, [], 64, {"_phase_thinking": True}, threading.Event()):
                if kind == "event":
                    evs2.append((val.kind, val.text))
        self.assertEqual("".join(t for k, t in evs2 if k == "reasoning"), "hi there")
        self.assertEqual("".join(t for k, t in evs2 if k == "content"), "answer")

    def test_handler_skips_flush_while_has_buffered_token(self):
        import io
        from serve.handler_chat import ChatRoutes

        class _CountingFile(io.BytesIO):
            def __init__(self):
                super().__init__()
                self.flushes = 0

            def flush(self):
                self.flushes += 1

        class _FakeSvc:
            class _Eng:
                def __init__(self):
                    self.more = False
                    self.info = {}
                    self.eos_ids = staticmethod(lambda: set())

                def has_buffered_token(self):
                    return self.more

            def __init__(self):
                self.engine = self._Eng()
                self.dialect = type("D", (), {
                    "openai_to_messages": staticmethod(lambda req: ([], [], {})),
                    "forced_opening": staticmethod(lambda *a: ""),
                    "format_kwargs": staticmethod(lambda *a: {}),
                })()
                self.monitor = type("M", (), {"capture": staticmethod(lambda g, k: g)})()

            chat_tools = Service.chat_tools

            def require_grammar(self, fmt):
                pass

            def require_more_samplers(self, req):
                pass

            def grammar_for(self, *a, **kw):
                return None

            def reasoning_budget(self, req):
                return 0

            def load(self):
                pass

            def prepare(self, *a, **kw):
                return [1], False, 16

        class _H(ChatRoutes):
            def __init__(self, svc):
                self.svc = svc
                self.wfile = _CountingFile()
                self.headers = {}
                self.command = "POST"
                self.path = "/v1/chat/completions"
                self.live = None

            def _explicit_grammar(self, req, g, tools=None):
                return g

            def _open_live(self, *a, **kw):
                pass

            def _take_turn(self, *a, **kw):
                pass

            def _image_access(self):
                return None

            def _sse(self):
                pass

            def _client_cancel(self):
                return threading.Event()

            def _session_id(self, req):
                return None

            def _pin_session(self):
                return False

            def _session_date_kw(self, kw, req, session, *, pin: bool = True):
                return kw, (lambda: None)

            def _json(self, code, body):
                raise AssertionError(f"unexpected json {code}: {body}")

        svc = _FakeSvc()
        h = _H(svc)
        from unittest import mock

        def fake_chunks(*a, **kw):
            for idx in range(4):
                svc.engine.more = (idx < 3)
                yield {"i": idx}

        with mock.patch("serve.handler_chat.openai_chunks", side_effect=fake_chunks):
            h._openai({"stream": True})
        # 3 buffered chunks skip flush, 4th chunk flushes, final [DONE] flushes => 2 flushes total (not 5).
        self.assertEqual(h.wfile.flushes, 2)
        self.assertIn(b"data: [DONE]\n\n", h.wfile.getvalue())

    def test_engine_solo_calls_end_read_during_burst(self):
        calls = []

        class _ProgSolo(_DummySolo):
            def _end_read(self):
                calls.append("end_read")

        q: queue.Queue = queue.Queue()
        q.put("T 65\n")
        q.put("T 66\n")
        q.put("DONE 2 2 1.0 1.0 stop\n")
        eng = _ProgSolo(q)
        eng.progress = object()
        got = [int(t) for t in eng.generate([1], 16, {}, threading.Event())]
        self.assertEqual(got, [65, 66])
        self.assertGreaterEqual(len(calls), 2)

    def test_custom_control_mark_flushes_burst(self):
        mark = "\U000F2000"
        tok = ByteTokenizer()

        class _MarkTok(ByteTokenizer):
            def decode(self, ids: list[int], errors: str = "replace") -> str:
                return "".join(mark if i == 300 else ByteTokenizer.decode(self, [i], errors=errors) for i in ids)

        mtok = _MarkTok()
        seq = tok.encode("hello ") + [300] + tok.encode("world")
        eng = _BurstMockEngine(mtok, seq, [seq])
        svc = Service(eng, mtok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        orig_parser = svc.dialect.parser
        feeds = []

        def tracked_parser(*a, **kw):
            p = orig_parser(*a, **kw)
            orig_feed = p.feed

            def feed(text, *fa, **fkw):
                feeds.append(text)
                return orig_feed(text, *fa, **fkw)

            p.feed = feed
            return p

        from unittest import mock
        with mock.patch.object(type(svc), "marks", new_callable=mock.PropertyMock, return_value={300: mark}), \
             mock.patch.object(svc.dialect, "parser", tracked_parser):
            evs = [val.text for kind, val in svc.run([1], False, [], 64, {}, threading.Event())
                   if kind == "event" and val.kind == "content"]
        self.assertEqual("".join(evs), f"hello {mark}world")
        self.assertTrue(any(mark in f for f in feeds))
        self.assertGreaterEqual(len(feeds), 2)

    def test_reasoning_burst_counts_codeblock_fences_once(self):
        from unittest import mock
        from serve.models.mistral5 import Mistral5, Mistral5Template
        from serve.service_think import ThinkWatch
        tok = self._make_think_tok()
        # One complete fenced code block inside a single reasoning burst, split across
        # plain tokens (including a fence spanning a token boundary) and ending on [/THINK].
        # Split the two ``` runs across tokens explicitly without losing any characters.
        parts = ["[THINK]", "plan\n", "``", "`py\n", "x = 1\n", "``", "`\n", "ok", "[/THINK]", "done"]
        seq = []
        for p in parts:
            seq.extend(tok.encode(p, parse_special=True))
        eng = _BurstMockEngine(tok, seq, [seq])
        svc = Service(eng, tok, Mistral5Template(), dialect=Mistral5())
        svc.thinking_max_codeblocks = 2
        watches = []
        fences_seen = []
        seen = []
        orig_init = ThinkWatch.__init__
        orig_stag = ThinkWatch.stagnated

        def tracked_init(self_w, *a, **kw):
            watches.append(self_w)
            return orig_init(self_w, *a, **kw)

        def tracked_stag(self_w, piece, reasoning, max_cb):
            if reasoning:
                seen.append(piece)
            res = orig_stag(self_w, piece, reasoning, max_cb)
            fences_seen.append(self_w.fences)
            return res

        with mock.patch.object(svc, "answer_budget", return_value=0), \
             mock.patch.object(ThinkWatch, "__init__", tracked_init), \
             mock.patch.object(ThinkWatch, "stagnated", tracked_stag):
            evs = [(val.kind, val.text) for kind, val in svc.run([1], True, [], 128, {}, threading.Event())
                   if kind == "event"]
        self.assertEqual("".join(t for k, t in evs if k == "reasoning"), "plan\n```py\nx = 1\n```\nok")
        self.assertEqual("".join(t for k, t in evs if k == "content"), "done")
        # Exactly one code block (2 fence runs): must not re-scan merged burst text or trigger max_codeblocks=2.
        self.assertEqual("".join(seen).count("```"), 2)
        self.assertEqual(max(fences_seen), 2)
        self.assertEqual(len(watches), 1)
        self.assertEqual(watches[0].fences, 0)  # reset cleanly on [/THINK]

        # Same check when the burst ends on a non-marker token while still in reasoning (hits line 478 flush).
        seq_open = []
        for p in ["[THINK]", "plan\n", "```py\n", "x = 1\n", "```\n", "tail"]:
            seq_open.extend(tok.encode(p, parse_special=True))
        eng2 = _BurstMockEngine(tok, seq_open, [seq_open])
        svc2 = Service(eng2, tok, Mistral5Template(), dialect=Mistral5())
        svc2.thinking_max_codeblocks = 2
        watches.clear()
        fences_seen.clear()
        seen.clear()
        with mock.patch.object(svc2, "answer_budget", return_value=0), \
             mock.patch.object(ThinkWatch, "__init__", tracked_init), \
             mock.patch.object(ThinkWatch, "stagnated", tracked_stag):
            evs2 = [(val.kind, val.text) for kind, val in svc2.run([1], True, [], 128, {}, threading.Event())
                    if kind == "event"]
        self.assertEqual("".join(t for k, t in evs2 if k == "reasoning"), "plan\n```py\nx = 1\n```\ntail")
        self.assertEqual("".join(seen).count("```"), 2)
        self.assertEqual(max(fences_seen), 2)
        self.assertEqual(watches[0].fences, 2)

    def test_mistral5_content_newlines_before_call_match_burst_and_single(self):
        from unittest import mock
        from serve.models.mistral5 import Mistral5, Mistral5Template

        tok = self._make_think_tok()
        tools = [{"name": "ping"}]
        for text in ('Hello\n\n[TOOL_CALLS]ping[ARGS]{"x":1}</s>',
                     '[THINK]plan[/THINK]\n\nHello\n\n[TOOL_CALLS]ping[ARGS]{"x":1}</s>'):
            seq = tok.encode(text, parse_special=True)
            results = {}
            for mode, bursts in (("single", [[t] for t in seq]), ("burst", [seq])):
                eng = _BurstMockEngine(tok, seq, bursts)
                eng.eos_ids = lambda: {304}
                svc = Service(eng, tok, Mistral5Template(), dialect=Mistral5())
                with mock.patch.object(svc, "answer_budget", return_value=0):
                    evs = [val for kind, val in svc.run([1, 2], True, tools, 128, {}, threading.Event())
                           if kind == "event"]
                results[mode] = ("".join(e.text for e in evs if e.kind == "content"),
                                 [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"])
            with self.subTest(text=text):
                self.assertEqual(results["single"], ("Hello\n\n", [("ping", {"x": 1})]))
                self.assertEqual(results["burst"], results["single"])


if __name__ == "__main__":
    unittest.main()
