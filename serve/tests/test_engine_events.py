"""Engine events on the mock engine: prompts, deaths, hang-ups, draft counts, shares and repeated tokens."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))   # the real tokenizer
from serve.frontend import ChatTemplate  # noqa: E402
from serve.engine.errors import EngineDied  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.engine.progress import start_failure_hint  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402
from serve.tests.test_server import CTX, ANSWER, ROOT  # noqa: E402


class RecordingPrompt(MockEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.last_ids = list(ids)
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class DyingEngine(MockEngine):
    """An engine that dies after a few tokens of its first answer, and comes back when restarted."""

    def __init__(self, tok, script, max_context):
        super().__init__(tok, script, max_context=max_context)
        self.dead, self.restarts, self.die_after = False, 0, 5

    def alive(self):
        return not self.dead

    def restart(self):
        self.dead, self.die_after = False, None
        self.restarts += 1

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        for i, t in enumerate(super().generate(ids, max_new, sampling, cancel, embeddings)):
            if self.die_after is not None and i == self.die_after:
                self.dead = True
                raise EngineDied("the engine stopped unexpectedly (exit code -9)")
            yield t


class SlowPromptEngine(MockEngine):
    """Reads a "long prompt" for up to 20 s without a token (the engine sends nothing then), stopping on cancel."""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.cancelled_after = None
        t0 = time.monotonic()
        while time.monotonic() - t0 < 20:
            if cancel.is_set():
                self.cancelled_after = time.monotonic() - t0
                return
            time.sleep(0.05)
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class SessionOnTheMockEngine(unittest.TestCase):
    """A session header, or the body's session_id, reaches the engine; the mock engine takes it and answers."""

    def test_the_session_is_accepted(self):
        tok = ByteTokenizer()
        sessions = []

        class Recording(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                sessions.append(session)
                return super().generate(ids, max_new, sampling, cancel, embeddings, session)
        svc = Service(Recording(tok, "ok", max_context=CTX), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions"
        try:
            for headers, extra in (({"x-session-id": "s1"}, {}), ({}, {"session_id": "s2"}), ({}, {})):
                body = {"model": "basalt", "max_tokens": 20, "reasoning_effort": "none",
                        "messages": [{"role": "user", "content": "hi"}], **extra}
                req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json", **headers})
                with urllib.request.urlopen(req, timeout=30) as r:
                    self.assertEqual(r.status, 200)
                    self.assertEqual(json.loads(r.read())["choices"][0]["message"]["content"], "ok")
        finally:
            httpd.shutdown()
            httpd.server_close()
        self.assertEqual(sessions, ["s1", "s2", None])

    def test_the_bare_mock_engine_takes_a_session(self):
        tok = ByteTokenizer()
        out = list(MockEngine(tok, "ok").generate(tok.encode("hi"), 8, {}, threading.Event(), session="s1"))
        self.assertTrue(out)


class ClientHangUp(unittest.TestCase):
    """A client hanging up during a long prompt read cancels the request within about a second."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = SlowPromptEngine(tok, "</think>\n\nOK", max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def hang_up(self, stream):
        import socket as so
        body = json.dumps({"model": "basalt", "max_tokens": 20, "stream": stream,
                           "messages": [{"role": "user", "content": "a long prompt"}]}).encode()
        c = so.create_connection(("127.0.0.1", self.port))
        c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        time.sleep(1.0)
        c.close()
        t0 = time.monotonic()
        while self.engine.cancelled_after is None and time.monotonic() - t0 < 10:
            time.sleep(0.05)
        self.assertIsNotNone(self.engine.cancelled_after, "the request was not cancelled")
        self.assertLess(self.engine.cancelled_after, 3.0)

    def test_non_streamed(self):
        self.hang_up(False)

    def test_streamed(self):
        self.hang_up(True)


class EngineDeath(unittest.TestCase):
    """A dead engine is an error (not "length"), and the next request starts it again."""

    def test_error_then_restart(self):
        tok = ByteTokenizer()
        eng = DyingEngine(tok, "</think>\n\n" + ANSWER, max_context=CTX)
        svc = Service(eng, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            def post(body):
                req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=30) as r:
                        return r.status, r.read().decode()
                except urllib.error.HTTPError as e:
                    with e:
                        return e.code, e.read().decode()
            msgs = [{"role": "user", "content": "hi"}]
            code, text = post({"model": "basalt", "messages": msgs, "max_tokens": 50, "stream": True})
            self.assertEqual(code, 200)
            self.assertIn('"error"', text)
            self.assertIn("stopped unexpectedly", text)
            self.assertTrue(text.rstrip().endswith("data: [DONE]"))
            self.assertEqual(svc.metrics()["requests"][0]["finish"], "error")
            code, text = post({"model": "basalt", "messages": msgs, "max_tokens": 50})
            self.assertEqual(code, 200, text)
            self.assertEqual(eng.restarts, 1)
            self.assertEqual(json.loads(text)["usage"]["completion_tokens"], 50)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_engine_err_mid_stream(self):
        """The engine's ERR after the stream started reaches the client as an error event, not a 400."""
        class ErrEngine(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                yield None                                  # a prompt-progress heartbeat: the stream has started
                raise ValueError("verify: layer 31 never rang (an illegal memory access was encountered)")

        tok = ByteTokenizer()
        svc = Service(ErrEngine(tok, ANSWER, max_context=CTX), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            for path, body in [("/v1/chat/completions", {"model": "basalt", "stream": True, "max_tokens": 20,
                                                          "messages": [{"role": "user", "content": "hi"}]}),
                               ("/v1/messages", {"model": "basalt", "stream": True, "max_tokens": 20,
                                                 "messages": [{"role": "user", "content": "hi"}]})]:
                req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    text = r.read().decode()
                self.assertIn("illegal memory access", text, path)
                self.assertNotIn("HTTP/1", text, path)
                self.assertEqual(svc.metrics()["requests"][0]["finish"], "error")
        finally:
            httpd.shutdown()
            httpd.server_close()


class DoneLineEngine(MockEngine):
    """The mock engine whose `last` comes from a DONE line, parsed as ProcessEngine parses it."""

    def __init__(self, *a, done_lines=(), **kw):
        super().__init__(*a, **kw)
        self.done_lines = list(done_lines)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        try:
            yield from super().generate(ids, max_new, sampling, cancel, embeddings)
        finally:
            ProcessEngine._parse_done(self, self.done_lines.pop(0))


class DraftCounts(unittest.TestCase):
    """GET /metrics gives each request's draft counts (None when the DONE line has none)."""

    def test_drafts_in_history(self):
        tok = ByteTokenizer()
        engine = DoneLineEngine(tok, "</think>\n\nok", max_context=CTX, done_lines=[
            "DONE 4 20 40.0 30.0 stop 7 12 0",                  # 7 of 12 drafts accepted
            "DONE 4 20 40.0 30.0 stop",                          # an engine that reports no drafts
            "DONE 4 20 40.0 30.0 stop 3 5 0 9 10"])
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            for _ in range(3):
                body = json.dumps({"model": "basalt", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]})
                with urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", data=body.encode(),
                                                                   headers={"Content-Type": "application/json"}),
                                            timeout=30) as r:
                    self.assertEqual(r.status, 200)
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                m = json.loads(r.read())
        finally:
            httpd.shutdown()
            httpd.server_close()
        rows = m["requests"]                                      # newest first
        self.assertEqual([(r["drafts_offered"], r["drafts_accepted"]) for r in rows], [(5, 3), (None, None), (12, 7)])


class PcieShare(unittest.TestCase):
    """The hit rate stays the VRAM share of lookups; PCIe-read experts get their own share."""

    def test_history(self):
        tok = ByteTokenizer()
        engine = DoneLineEngine(tok, "</think>\n\nok", max_context=CTX, done_lines=[
            "DONE 4 20 40.0 30.0 stop 3 5 0 60 100 0 0 0.0 20 25",     # 25 more over PCIe: 20% of 125 routed
            "DONE 4 20 40.0 30.0 stop 3 5 0 60 100 0 0 0.0 20 0",
            "DONE 4 20 40.0 30.0 stop 3 5 0 60 100 0 0 0.0 20"])       # an older engine
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            for _ in range(3):
                list(svc.run(tok.encode("hi"), False, None, 10, {}, threading.Event()))
        rows = list(svc.history)
        self.assertEqual([r["hit_rate"] for r in rows], [0.6, 0.6, 0.6])
        self.assertEqual([r["pcie_share"] for r in rows], [0.2, 0.0, None])
        self.assertIn("end=length  hit=60.0%  pcie=20.0%", out.getvalue())


class SsdShare(unittest.TestCase):
    """The decode's lookups read from the expert file are their own share of everything routed."""

    def test_history(self):
        tok = ByteTokenizer()
        engine = DoneLineEngine(tok, "</think>\n\nok", max_context=CTX, done_lines=[
            "DONE 4 20 40.0 30.0 stop 3 5 0 60 100 0 5 0.0 20 25",     # 5 of 125 routed from the file: 4%
            "DONE 4 20 40.0 30.0 stop 3 5 0 60 100 0 0 0.0 20 25"])
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            for _ in range(2):
                list(svc.run(tok.encode("hi"), False, None, 10, {}, threading.Event()))
        self.assertEqual([r["ssd_share"] for r in svc.history], [0.04, None])
        self.assertIn("pcie=20.0%  ssd=4.0%", out.getvalue())

    def test_spill_in_metrics(self):
        from serve.service_core import spill_of
        info = {"expert_slots": 9, "spill_experts": 320, "spill_total": 15360, "spill_bytes": 2751463424}
        self.assertEqual(spill_of(info), {"experts": 320, "total": 15360, "bytes": 2751463424})
        self.assertEqual(info, {"expert_slots": 9})                 # the raw words leave the engine block
        self.assertIsNone(spill_of({"spill_experts": 0, "spill_total": 15360, "spill_bytes": 0}))
        self.assertIsNone(spill_of({}))                              # an engine that reports no spill


class RepeatedToken(unittest.TestCase):
    """A reply that repeats one token is served as the model writes it: "length" only at max_tokens."""

    def run_reply(self, script, max_new):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, script, max_context=CTX), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        events, done = [], None
        with contextlib.redirect_stdout(io.StringIO()):
            for kind, x in svc.run(tok.encode("hi"), False, None, max_new, {}, threading.Event()):
                if kind == "event":
                    events.append(x)
                elif kind == "done":
                    done = x
        return done, "".join(ev.text or "" for ev in events if ev.kind == "content")

    def test_a_long_run_ends_where_the_model_ends_it(self):
        done, text = self.run_reply("ok " + "0" * 1000 + " fine", 3000)
        self.assertEqual((done["finish"], done["completion_tokens"]), ("stop", 3 + 1000 + 5 + 1))
        self.assertEqual(text, "ok " + "0" * 1000 + " fine")

    def test_length_is_max_tokens(self):
        done, text = self.run_reply("0" * 3000, 1000)
        self.assertEqual((done["finish"], done["completion_tokens"]), ("length", 1000))
        self.assertEqual(text, "0" * 1000)


class DraftHeadHint(unittest.TestCase):
    """A start that stopped at "the draft head does not fit" says what to change, from this start's log lines."""

    def log(self, text, before=""):
        d = tempfile.mkdtemp()
        p = Path(d) / "engine.log"
        p.write_text(before + text, encoding="utf-8")
        return str(p), len(before.encode())

    def test_the_engines_hint_is_relayed(self):
        p, off = self.log("basalt mtp: the draft head over 106299 tokens needs 348 MiB of VRAM and 120 MiB is free.\n"
                          "basalt mtp: hint: free VRAM (...)\n"
                          "basalt serve: mtp: the draft head does not fit\n")
        h = start_failure_hint(p, off)
        self.assertIn("the draft head does not fit", h)
        self.assertIn("348 MiB", h)
        self.assertIn("free VRAM", h)

    def test_without_the_engines_hint_the_server_gives_one(self):
        p, off = self.log("basalt serve: mtp: the draft head does not fit\n")
        self.assertIn("--spec 0", start_failure_hint(p, off))

    def test_other_failures_and_earlier_starts_add_nothing(self):
        p, off = self.log("basalt serve: cannot open the pack\n")
        self.assertEqual(start_failure_hint(p, off), "")
        # an earlier start's failure (before this start's offset) is not this one's
        p, off = self.log("basalt serve: cannot open the pack\n",
                          before="basalt serve: mtp: the draft head does not fit\n")
        self.assertEqual(start_failure_hint(p, off), "")
        self.assertEqual(start_failure_hint(None, 0), "")
        self.assertEqual(start_failure_hint(str(Path(tempfile.mkdtemp()) / "missing.log"), 0), "")
