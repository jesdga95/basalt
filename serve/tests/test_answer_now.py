"""Answer now: a client closes a running reply's thinking by its request id or session."""
from __future__ import annotations

import json
import sys
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.live import AnswerNowRefused, LiveRequests  # noqa: E402
from serve.service_core import REASONING_CLOSE  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CLOSE = REASONING_CLOSE.split("</think>")[0]          # what the close adds to the reasoning text


class SlowThinker(MockEngine):
    """Thinks THOUGHT one byte every DELAY s, then answers; a prompt that ends the thinking gets the answer at once, and
    one that carries part of the thinking goes on from there. Like the engine, a set `stop_soon` ends the pass at
    the end of its window (WINDOW tokens, counted from the thinking's start), the window's tokens still coming.
    `thinking` is set once the reply is THINKING_AT tokens into its thinking; `answering` once it writes the answer."""
    THOUGHT = "Weighing the options one by one. " * 60
    ANSWER = "The answer is 4."
    DELAY = 0.001
    THINKING_AT = 8
    WINDOW = 3
    ANSWER_DELAY = 0.0          # a pause per answer byte, to catch a reply while it answers
    hook = None                 # called with each thinking token's position before it is yielded

    def __init__(self, tok, batch: int = 0):
        super().__init__(tok, "x", max_context=1 << 16, batch=batch)
        self.prompts = []
        self.thinking, self.answering = threading.Event(), threading.Event()
        self.soft = threading.local()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
        self.soft.ev = stop_soon
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)

    def _run(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        text = self.tok.decode(ids)
        soft = getattr(self.soft, "ev", None)
        done = text.endswith("</think>\n\n")
        mark = self.tok.encode("<think>\n")
        start = max(i + len(mark) for i in range(len(ids) - len(mark) + 1) if ids[i:i + len(mark)] == mark)
        at = len(ids) - start                           # thinking tokens the prompt already carries
        thought = b"" if done else (self.THOUGHT + "</think>\n\n").encode()[at:]
        for k, t in enumerate(list(thought)[:max_new]):
            if cancel.is_set():
                return
            if at + k == self.THINKING_AT:
                self.thinking.set()
            if self.hook is not None:
                self.hook(at + k)
            time.sleep(self.DELAY)
            yield t
            if soft is not None and soft.is_set() and (at + k + 1) % self.WINDOW == 0:
                return
        self.answering.set()
        for t in (self.tok.encode(self.ANSWER) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            time.sleep(self.ANSWER_DELAY)
            yield t


class AnswerNowServer(unittest.TestCase):
    batch = 0

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = SlowThinker(self.tok, batch=self.batch)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.thinking_loop_tokens = 0        # the made-up thinking repeats itself
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None):
        """-> (status, headers, parsed JSON or raw SSE text)."""
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, headers={
            "Content-Type": "application/json", "anthropic-version": "2023-06-01", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read().decode()
                return r.status, r.headers, json.loads(raw) if not (body or {}).get("stream") else raw
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.headers, json.loads(e.read())

    def answer_now(self, body=None, headers=None):
        code, _, b = self.request("/v1/answer_now", body or {}, headers)
        return code, b

    def chat_body(self, path, stream):
        msgs = [{"role": "user", "content": "2+2?"}]
        if path == "/v1/responses":
            return {"model": "basalt", "input": "2+2?", "max_output_tokens": 20000, "stream": stream}
        body = {"model": "basalt", "messages": msgs, "max_tokens": 20000, "stream": stream}
        if path == "/v1/messages":
            body["thinking"] = {"type": "enabled", "budget_tokens": 4096}
        return body

    def in_background(self, fn):
        out = {}
        th = threading.Thread(target=lambda: out.setdefault("r", fn()), daemon=True)
        th.start()
        return th, out

    @staticmethod
    def texts(path, stream, b):
        """(reasoning, answer) of a reply in any API shape."""
        if stream:
            evs = [json.loads(line[6:]) for line in b.splitlines() if line.startswith("data: {")]
            if path == "/v1/messages":
                d = [e["delta"] for e in evs if e["type"] == "content_block_delta"]
                return "".join(x.get("thinking", "") for x in d), "".join(x.get("text", "") for x in d)
            if path == "/v1/responses":
                return ("".join(e["delta"] for e in evs if e["type"] == "response.reasoning_text.delta"),
                        "".join(e["delta"] for e in evs if e["type"] == "response.output_text.delta"))
            d = [e["choices"][0]["delta"] for e in evs if e.get("choices")]
            return "".join(x.get("reasoning_content") or "" for x in d), "".join(x.get("content") or "" for x in d)
        if path == "/v1/messages":
            return ("".join(c.get("thinking", "") for c in b["content"] if c["type"] == "thinking"),
                    "".join(c.get("text", "") for c in b["content"] if c["type"] == "text"))
        if path == "/v1/responses":
            out = b["output"]
            return ("".join(c["text"] for o in out if o["type"] == "reasoning" for c in o.get("content") or []),
                    "".join(c["text"] for o in out if o["type"] == "message" for c in o["content"]))
        m = b["choices"][0]["message"]
        return m.get("reasoning_content") or "", m.get("content") or ""

    def check_closed(self, path, stream, b, rid=None):
        reasoning, answer = self.texts(path, stream, b)
        self.assertEqual(answer, SlowThinker.ANSWER)
        self.assertTrue(reasoning.endswith(CLOSE), reasoning[-40:])
        thought = reasoning[:-len(CLOSE)]
        self.assertTrue(SlowThinker.THOUGHT.startswith(thought))
        self.assertGreaterEqual(len(thought), SlowThinker.THINKING_AT)
        self.assertLess(len(thought), len(SlowThinker.THOUGHT) // 2)
        self.assertTrue(self.tok.decode(self.engine.prompts[-1]).endswith(thought + REASONING_CLOSE))
        if rid is not None and stream:
            self.assertIn(rid, b)                                   # the response's own id is the request id
        elif rid is not None:
            self.assertEqual(b["id"], rid)

    def test_by_session_every_api(self):
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    self.engine.thinking.clear()
                    th, out = self.in_background(lambda: self.request(path, self.chat_body(path, stream),
                                                                      {"x-session-id": "s1"}))
                    self.assertTrue(self.engine.thinking.wait(10))
                    code, b = self.answer_now(headers={"x-session-id": "s1"})
                    self.assertEqual((code, b["state"], b["object"]), (200, "thinking", "answer_now"), b)
                    th.join(30)
                    code, headers, reply = out["r"]
                    self.assertEqual(code, 200)
                    self.assertEqual(headers["X-Request-Id"], b["request_id"])
                    self.check_closed(path, stream, reply, b["request_id"])

    def test_by_the_request_id_header_of_a_stream(self):
        for path in ("/v1/chat/completions", "/v1/messages"):
            with self.subTest(path=path):
                self.engine.thinking.clear()
                req = urllib.request.Request(self.base + path, data=json.dumps(self.chat_body(path, True)).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    rid = r.headers["X-Request-Id"]
                    self.assertTrue(self.engine.thinking.wait(10))
                    code, b = self.answer_now({"request_id": rid})
                    self.assertEqual((code, b["request_id"], b["state"]), (200, rid, "thinking"), b)
                    raw = r.read().decode()
                self.check_closed(path, True, raw, rid)
                self.assertTrue(rid.startswith("chatcmpl-" if "chat" in path else "msg_"))

    def test_by_the_clients_request_id(self):
        self.engine.thinking.clear()
        th, out = self.in_background(lambda: self.request("/v1/chat/completions",
                                                          self.chat_body("/v1/chat/completions", False),
                                                          {"x-client-request-id": "quecto-7"}))
        self.assertTrue(self.engine.thinking.wait(10))
        code, b = self.answer_now({"request_id": "quecto-7"})
        self.assertEqual(code, 200, b)
        th.join(30)
        self.check_closed("/v1/chat/completions", False, out["r"][2], b["request_id"])
        code, b = self.answer_now({"request_id": "quecto-7"})       # afterwards: finished
        self.assertEqual((code, b["error"]["state"], b["error"]["code"]), (409, "finished", "not_thinking"))

    def test_a_delivered_reply_is_finished_before_its_handler_ends(self):
        # The handler closes the live entry only after it has written the reply; a client that asks in between hears
        # "finished", the state the generation left, not the state the reply was in while it was written.
        self.engine.THOUGHT = "Short. "
        with mock.patch.object(self.httpd.router.live, "close"):     # the handler's finally has not run yet
            code, _, _ = self.request("/v1/chat/completions", self.chat_body("/v1/chat/completions", False),
                                      {"x-client-request-id": "late-close"})
            self.assertEqual(code, 200)
            code, b = self.answer_now({"request_id": "late-close"})
        self.assertEqual((code, b["error"]["state"], b["error"]["code"]), (409, "finished", "not_thinking"))

    def test_a_window_that_ends_inside_a_character_goes_on_to_a_clean_point(self):
        """Asked at token 5, the first window ends at byte 8, inside the third character: the reply goes on for one more
        window and closes at byte 12, after the fourth."""
        self.engine.THOUGHT, self.engine.WINDOW = "\u20ac" * 600, 4     # three bytes a character, windows of four
        live = self.httpd.router.live
        self.engine.hook = lambda k: k == 5 and live.answer_now(session="eur")
        code, _, b = self.request("/v1/chat/completions", self.chat_body("/v1/chat/completions", False),
                                  {"x-session-id": "eur"})
        self.assertEqual(code, 200)
        self.assertEqual(self.texts("/v1/chat/completions", False, b), ("\u20ac" * 4 + CLOSE, SlowThinker.ANSWER))
        self.assertEqual(len(self.engine.prompts), 3)
        self.assertTrue(self.tok.decode(self.engine.prompts[-1]).endswith("\u20ac" * 4 + REASONING_CLOSE))

    def test_unasked_reply_is_unchanged(self):
        code, _, b = self.request("/v1/chat/completions", self.chat_body("/v1/chat/completions", False))
        self.assertEqual(code, 200)
        m = b["choices"][0]["message"]
        self.assertEqual((m["reasoning_content"], m["content"]), (SlowThinker.THOUGHT, SlowThinker.ANSWER))
        self.assertEqual(len(self.engine.prompts), 1)

    def test_refusals_name_the_state(self):
        code, b = self.answer_now({"request_id": "chatcmpl-nope"})
        self.assertEqual((code, b["error"]["code"]), (404, "unknown_request"))
        code, b = self.answer_now(headers={"x-session-id": "nobody"})
        self.assertEqual((code, b["error"]["code"]), (404, "unknown_session"))
        code, b = self.answer_now()
        self.assertEqual((code, b["error"]["code"]), (400, "no_target"))
        code, b = self.answer_now({"request_id": 5})
        self.assertEqual(code, 400)
        # already answering
        self.engine.answering.clear()
        self.engine.ANSWER_DELAY = 0.2
        th, out = self.in_background(lambda: self.request("/v1/chat/completions",
                                                          self.chat_body("/v1/chat/completions", False),
                                                          {"x-session-id": "s2"}))
        self.assertTrue(self.engine.answering.wait(30))
        time.sleep(0.3)                                            # the first answer token is out
        code, b = self.answer_now(headers={"x-session-id": "s2"})
        self.assertEqual((code, b["error"]["state"]), (409, "answering"), b)
        self.assertIn("already answering", b["error"]["message"])
        th.join(30)
        self.assertEqual(self.texts("/v1/chat/completions", False, out["r"][2]),
                         (SlowThinker.THOUGHT, SlowThinker.ANSWER))
        # thinking off
        self.engine.ANSWER_DELAY, self.engine.THOUGHT = 0.2, ""
        self.engine.answering.clear()
        body = {**self.chat_body("/v1/chat/completions", False), "reasoning_effort": "none"}
        th, out = self.in_background(lambda: self.request("/v1/chat/completions", body, {"x-session-id": "s3"}))
        self.assertTrue(self.engine.answering.wait(30))
        code, b = self.answer_now(headers={"x-session-id": "s3"})
        self.assertEqual((code, b["error"]["code"]), (409, "not_thinking"), b)
        self.assertIn("thinking off", b["error"]["message"])
        th.join(30)

    def test_by_llama_cpp_s_control_route(self):
        """llama.cpp's web UI asks with POST /v1/chat/completions/control {action: "reasoning_end", id}."""
        path = "/v1/chat/completions"
        req = urllib.request.Request(self.base + path, data=json.dumps(self.chat_body(path, True)).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            rid = r.headers["X-Request-Id"]
            self.assertTrue(self.engine.thinking.wait(10))
            code, _, b = self.request(path + "/control", {"action": "reasoning_end", "id": rid})
            self.assertEqual((code, b["success"], b["request_id"], b["state"]), (200, True, rid, "thinking"), b)
            raw = r.read().decode()
        self.check_closed(path, True, raw, rid)
        code, _, b = self.request(path + "/control", {"action": "reasoning_end", "id": rid})     # finished
        self.assertEqual((code, b["success"], b["error"]["code"]), (409, False, "not_thinking"))

    def test_control_route_refusals(self):
        path = "/v1/chat/completions/control"
        code, _, b = self.request(path, {"action": "reasoning_end", "id": "chatcmpl-nope"})
        self.assertEqual((code, b["success"], b["error"]["code"]), (404, False, "unknown_request"))
        for body in ({"action": "stop", "id": "chatcmpl-nope"}, {"action": "reasoning_end"}, {"action": "reasoning_end", "id": 5}):
            self.assertEqual(self.request(path, body)[0], 400, body)

    def test_capabilities_in_props(self):
        """/props names Basalt and what it offers in one added key; llama.cpp's own fields stay as they were."""
        code, _, props = self.request("/props")
        self.assertEqual(code, 200)
        self.assertEqual(props["basalt"], {"version": None, "capabilities": ["answer_now", "logprobs", "documents"]})
        self.assertEqual(set(props), {"default_generation_settings", "total_slots", "model_alias", "chat_template",
                                      "modalities", "models_autoload", "is_sleeping", "chat_template_caps", "ui_agent",
                                      "basalt"})
        self.assertIs(props["ui_agent"], True)          # Llama Chat's tools and MCP: on, run in the browser
        self.svc.build = {"version": "0.4.0", "commit": "4503d9a78a"}    # the binary's --version, read once at start
        _, _, props = self.request("/props")
        self.assertEqual((props["build_info"], props["basalt"]["version"]), ("basalt 0.4.0", "0.4.0"))
        # "video" while the encoder reads video, and not when it found no FFmpeg
        base = ["answer_now", "logprobs", "documents"]
        for state, caps in (("on FFmpeg 8 (test)", base + ["video"]), ("off no FFmpeg libraries found", base)):
            self.svc.vision = type("V", (), {"video_state": lambda _self, s=state: s})()
            _, _, props = self.request("/props")
            self.assertEqual(props["basalt"]["capabilities"], caps, state)
            self.assertEqual(props["modalities"]["video"], len(caps) == len(base) + 1)
        self.svc.vision = None


class AnswerNowBatchSlots(AnswerNowServer):
    """The same over concurrent slots: one reply closes its thinking, the other runs on untouched."""
    batch = 2

    def test_only_the_named_request_closes(self):
        self.engine.thinking.clear()
        path = "/v1/chat/completions"
        a, out_a = self.in_background(lambda: self.request(path, self.chat_body(path, False), {"x-session-id": "a"}))
        b, out_b = self.in_background(lambda: self.request(path, self.chat_body(path, False), {"x-session-id": "b"}))
        self.assertTrue(self.engine.thinking.wait(10))
        time.sleep(0.05)
        code, r = self.answer_now(headers={"x-session-id": "a"})
        self.assertEqual(code, 200, r)
        a.join(30)
        b.join(30)
        reasoning, answer = self.texts(path, False, out_a["r"][2])
        self.assertTrue(reasoning.endswith(CLOSE))
        self.assertEqual(self.texts(path, False, out_b["r"][2]), (SlowThinker.THOUGHT, SlowThinker.ANSWER))
        self.assertGreaterEqual(self.engine.peak, 2)


class LiveRegistry(unittest.TestCase):
    def test_a_queued_request_takes_it_and_the_newest_of_a_session_is_named(self):
        live = LiveRequests()
        old = live.open("chatcmpl-1", "s")
        new = live.open("chatcmpl-2", "s")
        self.assertEqual(live.answer_now(session="s"), {"object": "answer_now", "request_id": "chatcmpl-2",
                                                        "state": "queued"})
        self.assertTrue(new.answer_now.is_set())
        self.assertFalse(old.answer_now.is_set())

    def test_finished_ids_are_remembered_and_bounded(self):
        from serve import live as live_module
        live = LiveRequests()
        for k in range(live_module.FINISHED_KEPT + 5):
            live.close(live.open(f"r{k}"))
        with self.assertRaises(AnswerNowRefused) as e:
            live.answer_now("r0")
        self.assertEqual(e.exception.status, 404)
        with self.assertRaises(AnswerNowRefused) as e:
            live.answer_now(f"r{live_module.FINISHED_KEPT}")
        self.assertEqual((e.exception.status, e.exception.state), (409, "finished"))
        self.assertEqual(live.live, {})


class Inkling2AnswerNow(unittest.TestCase):
    """On Inkling 2 (thinks_in_blocks), parser.state starts in "between": /v1/answer_now during the opening header
    must see "thinking" (200), not a spurious 409 "answering", while after answer text it returns 409 "answering"."""

    def test_between_before_answer_accepts_answer_now_and_after_answer_refuses(self):
        from serve.models.inkling2 import END, END_TURN, HEADER, OWN_TOKENS, TEXT, THINK, Inkling2

        FIXTURES = Path(__file__).resolve().parent / "fixtures"
        OFFICIAL = (FIXTURES / "inkling2_chat_template.jinja").read_text(encoding="utf-8")

        class InkTok(ByteTokenizer):
            SPECIALS = list(OWN_TOKENS)

        tok = InkTok()
        dialect = Inkling2()
        at_header, proceed = threading.Event(), threading.Event()
        at_after_content, proceed_end = threading.Event(), threading.Event()
        mode = {"phase": "header"}

        class InkEngine(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                prompt = self.tok.decode(ids)
                if prompt.endswith(END + HEADER) and THINK in prompt:
                    # the wrap opened the model turn: the answer block follows the header already in the prompt
                    seq = self.tok.encode(TEXT + "4." + END + END_TURN, parse_special=True)
                    for t in seq[:max_new]:
                        if cancel.is_set():
                            return
                        yield t
                    return
                if prompt.endswith(END) and THINK in prompt:
                    seq = self.tok.encode(HEADER + TEXT + "4." + END + END_TURN, parse_special=True)
                    for t in seq[:max_new]:
                        if cancel.is_set():
                            return
                        yield t
                    return
                if mode["phase"] == "header":
                    # Pause right after <|message_model|> while parser.state is still "between"
                    yield self.tok.encode(HEADER, parse_special=True)[0]
                    at_header.set()
                    proceed.wait(10)
                    rest = self.tok.encode(THINK + ("thinking " * 40) + END + HEADER + TEXT + "4." + END + END_TURN,
                                           parse_special=True)
                    for t in rest[:max_new - 1]:
                        if cancel.is_set():
                            return
                        time.sleep(0.001)
                        yield t
                else:
                    # Emit content block and pause in "between" AFTER content was emitted
                    for t in self.tok.encode(HEADER + TEXT + "Done." + END, parse_special=True):
                        yield t
                    at_after_content.set()
                    proceed_end.wait(10)
                    yield self.tok.encode(END_TURN, parse_special=True)[0]

        eng = InkEngine(tok, "x", max_context=1 << 16)
        svc = Service(eng, tok, dialect.template(OFFICIAL), dialect=dialect, model_name="ink")
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            def post(path, body, headers=None):
                req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json", **(headers or {})})
                try:
                    with urllib.request.urlopen(req, timeout=30) as r:
                        return r.status, json.loads(r.read())
                except urllib.error.HTTPError as e:
                    with e:
                        return e.code, json.loads(e.read())

            # 1) Calling /v1/answer_now right after <|message_model|> ("between", before any answer) -> 200 thinking
            out = {}
            th = threading.Thread(target=lambda: out.setdefault("r", post("/v1/chat/completions", {
                "model": "ink", "messages": [{"role": "user", "content": "2+2?"}], "max_tokens": 500},
                {"x-session-id": "ink1"})), daemon=True)
            th.start()
            self.assertTrue(at_header.wait(10))
            time.sleep(0.05)  # let Service.run process HEADER token and update live.state
            code, b = post("/v1/answer_now", {}, {"x-session-id": "ink1"})
            self.assertEqual((code, b.get("state")), (200, "thinking"), b)
            proceed.set()
            th.join(30)
            self.assertEqual(out["r"][0], 200, out["r"])
            self.assertEqual(out["r"][1]["choices"][0]["message"]["content"], "4.")

            # 2) Calling /v1/answer_now in "between" AFTER content block closed -> 409 answering
            mode["phase"] = "after_content"
            out2 = {}
            th2 = threading.Thread(target=lambda: out2.setdefault("r", post("/v1/chat/completions", {
                "model": "ink", "messages": [{"role": "user", "content": "2+2?"}], "max_tokens": 500},
                {"x-session-id": "ink2"})), daemon=True)
            th2.start()
            self.assertTrue(at_after_content.wait(10))
            time.sleep(0.05)
            code2, b2 = post("/v1/answer_now", {}, {"x-session-id": "ink2"})
            self.assertEqual((code2, b2["error"]["state"]), (409, "answering"), b2)
            proceed_end.set()
            th2.join(30)
            self.assertEqual(out2["r"][0], 200)
        finally:
            proceed.set()
            proceed_end.set()
            httpd.shutdown()
            httpd.server_close()



class AnswerNowRawCompletion(unittest.TestCase):
    """A raw completion has no thinking to close: once its reply is out, answer now refuses it as finished."""

    def test_a_delivered_completion_is_finished_before_its_handler_ends(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "hello"), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def post(path, body, headers=None):
            req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", **(headers or {})})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.loads(e.read())

        try:
            with mock.patch.object(httpd.router.live, "close"):     # the handler's finally has not run yet
                code, _ = post("/v1/completions", {"model": "basalt", "prompt": "hi", "max_tokens": 5},
                               {"x-client-request-id": "raw-1"})
                self.assertEqual(code, 200)
                code, b = post("/v1/answer_now", {"request_id": "raw-1"})
            self.assertEqual(code, 409, b)
            self.assertEqual((b["error"]["state"], b["error"]["code"]), ("finished", "not_thinking"))
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
