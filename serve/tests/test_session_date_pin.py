"""The per-session date pin over HTTP: Muse Glimmer's `Current date:` line stays put across midnight
when a session is named, an explicit date wins, and previews create no pin."""
from __future__ import annotations

import http.client
import itertools
import json
import unittest
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from serve.engine.errors import EngineDied
from serve.engine.mock import MockEngine
from serve.engine.process import request_err
from serve.handler import serve
from serve.models.museglimmer import EOT, IMAGE_END, IMAGE_START, OWN_TOKENS, VID_END, VID_SEP, VID_START, MuseGlimmer
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "museglimmer_chat_template.jinja").read_text(encoding="utf-8")
USER = [{"role": "user", "content": "hi"}]
PICTURE = [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]
PICTURE_TURN = [{"role": "user", "content": PICTURE}]
OVER_CONTEXT_TURN = [{"role": "user", "content": "x" * 8192}]
# Two turns the prompt refuses: a picture with no vision on the server, and a prompt over the context.
# Each pins nothing when it is the first turn, and moves nothing when it is an override.
REJECTIONS = (("an image with no vision", PICTURE_TURN), ("a prompt over the context", OVER_CONTEXT_TURN))
# The three chat routes and the request each takes, and the tool part of a forced call on it — the same tool in
# each route's shape, and a choice that makes the reply call it — for the tests that walk all of them.
SCHEMA = {"type": "object", "properties": {"where": {"type": "string"}}}
ROUTES = {"chat": ("/v1/chat/completions", {"messages": USER, "max_tokens": 20},
                   {"tools": [{"type": "function", "function": {"name": "get_weather", "parameters": SCHEMA}}],
                    "tool_choice": "required"}),
          "responses": ("/v1/responses", {"input": "hi", "max_output_tokens": 20},
                        {"tools": [{"type": "function", "name": "get_weather", "parameters": SCHEMA}],
                         "tool_choice": "required"}),
          "messages": ("/v1/messages", {"messages": USER, "max_tokens": 20},
                       {"tools": [{"name": "get_weather", "input_schema": SCHEMA}],
                        "tool_choice": {"type": "any"}})}
DIED = "the engine stopped unexpectedly (exit code -9)"
CTX = 4096
DAY_ONE, DAY_TWO = datetime(2026, 1, 2), datetime(2026, 1, 3)


class Tok(ByteTokenizer):
    SPECIALS = list(OWN_TOKENS) + [IMAGE_START, IMAGE_END, VID_START, VID_END, VID_SEP]


def glimmer_service():
    tok = Tok()
    engine = MockEngine(tok, "x", max_context=CTX)
    engine.scripts = [tok.encode(" to=user<|message|>answer" + EOT, parse_special=True)]
    engine.script = engine.scripts[0]
    dialect = MuseGlimmer()
    return Service(engine, tok, dialect.template(TEMPLATE), model_name="glimmer", dialect=dialect)


def counted(ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
    """The production engine counts a text prompt in generate: `prepare` renders it and returns it, and the context
    refusal arrives while the reply is primed. `MockEngine` has no `takes_text`, so without this the over-context
    case would be refused in `prepare` and never reach that later refusal."""
    ids.settle(len(ids.ids()), max_new, CTX)
    yield 0


def dies(ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
    """An engine that ends before it has answered: `primed` holds the death until the reply is replayed."""
    raise EngineDied(DIED)
    yield 0                                     # a generator, so the failure lands on its first read


def dies_after_answering(ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
    """An engine that answers and then ends: it had the prompt when it spoke."""
    yield 0
    raise EngineDied(DIED)


def heartbeat_then_dies(ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
    """A heartbeat, then the engine ends: a `None` says the engine is alive, not that it took the prompt."""
    yield None
    raise EngineDied(DIED)


def pt_then_room(ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
    """The engine's PT line — a progress line, `None` — and then the KV pool refusing the prompt: the line goes out
    before the admission it asks for, so the count is known on a request that ends refused."""
    n = len(ids.ids())
    ids.settle(n, max_new, CTX)
    yield None
    raise request_err(f"context_kv_room prompt={n}: prompt ({n} tokens) exceeds the context the KV pool has room "
                      "for (mock)")


@contextmanager
def clock_at(day):
    """Patch the module `datetime` Muse Glimmer renders with, at `day`."""
    with patch("serve.models.museglimmer.datetime") as mocked:
        mocked.now.return_value = day
        yield


class SessionDatePin(unittest.TestCase):
    def setUp(self):
        self.svc = glimmer_service()
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.svc.stop)
        self.port = self.httpd.server_address[1]

    def post(self, path, body, session=None, raw=False):
        headers = {"Content-Type": "application/json"}
        if session is not None:
            headers["x-opencode-session-id"] = session
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("POST", path, json.dumps(body), headers)
            r = c.getresponse()
            out = r.read()
            return r.status, out.decode() if raw else json.loads(out)   # raw: a stream's events, not one JSON body
        finally:
            c.close()

    def chat(self, session=None, **extra):
        return self.post("/v1/chat/completions", {"model": "glimmer", "messages": USER, "max_tokens": 20, **extra},
                         session)

    def preview(self, session=None, **extra):
        return self.post("/apply-template", {"messages": USER, **extra}, session)

    def pinned(self, session):
        return self.httpd.router.session_dates.lookup(session)

    def test_first_request_pins_and_midnight_keeps_the_identical_prompt(self):
        with clock_at(DAY_ONE):
            self.assertEqual(self.chat(session="s1")[0], 200)
            first = self.svc.engine.requests[-1][0]
        with clock_at(DAY_TWO):
            self.assertEqual(self.chat(session="s1")[0], 200)
            second = self.svc.engine.requests[-1][0]
        self.assertEqual(first, second)  # identical ids: the whole prefix, date line included, is reused
        self.assertEqual(self.pinned("s1"), "2026-01-02")

    def test_the_first_render_keeps_the_date_the_request_read(self):
        # the clock moves between the dialect's read and the render: the prompt keeps the resolved date,
        # not whatever the template's own clock says when the render happens
        with patch("serve.models.museglimmer.datetime") as clock:
            days = itertools.cycle([DAY_ONE, DAY_TWO])
            clock.now.side_effect = lambda: next(days)
            self.assertEqual(self.chat(session="s1")[0], 200)
        self.assertIn("Current date: 2026-01-02.", self.svc.tok.decode(self.svc.engine.requests[-1][0]))
        self.assertEqual(self.pinned("s1"), "2026-01-02")

    def test_no_session_header_uses_todays_date_each_request(self):
        with clock_at(DAY_ONE):
            self.chat()
            first = self.svc.engine.requests[-1][0]
        with clock_at(DAY_TWO):
            self.chat()
            second = self.svc.engine.requests[-1][0]
        self.assertNotEqual(first, second)  # the date token moves with the clock
        self.assertEqual(len(self.httpd.router.session_dates), 0)

    def test_explicit_date_overrides_the_pin_and_seeds_it(self):
        with clock_at(DAY_ONE):
            self.assertEqual(self.chat(session="s1")[0], 200)
            self.assertEqual(self.pinned("s1"), "2026-01-02")
        with clock_at(DAY_TWO):
            status, out = self.chat(session="s1", chat_template_kwargs={"current_date": "2026-02-02"})
            self.assertEqual(status, 200)
            self.assertIn("Current date: 2026-02-02.", self.svc.tok.decode(self.svc.engine.requests[-1][0]))
            self.assertEqual(self.pinned("s1"), "2026-02-02")  # the explicit date is now the pin
            self.assertEqual(self.chat(session="s1")[0], 200)  # and later requests keep it, not today
            self.assertIn("Current date: 2026-02-02.", self.svc.tok.decode(self.svc.engine.requests[-1][0]))

    def test_explicit_null_date_is_absent(self):
        with clock_at(DAY_ONE):
            self.assertEqual(self.chat(session="s1", chat_template_kwargs={"current_date": None})[0], 200)
        self.assertEqual(self.pinned("s1"), "2026-01-02")

    def test_invalid_explicit_date_is_a_400(self):
        self.assertEqual(self.chat(session="s1", chat_template_kwargs={"current_date": "2026-1-2"})[0], 400)
        self.assertEqual(self.pinned("s1"), None)  # a refused render pins nothing

    def test_a_rejected_first_turn_leaves_no_pin(self):
        for session, (why, body) in zip(("s1", "s2"), REJECTIONS):
            with self.subTest(why=why), clock_at(DAY_TWO):
                self.assertEqual(self.chat(session=session, messages=body, max_tokens=20)[0], 400)
                self.assertIsNone(self.pinned(session))
                self.assertEqual(self.chat(session=session)[0], 200)    # the first valid render pins today
                self.assertIn("Current date: 2026-01-03.", self.svc.tok.decode(self.svc.engine.requests[-1][0]))

    def test_a_rejected_override_keeps_the_prior_pin(self):
        for session, (why, body) in zip(("s1", "s2"), REJECTIONS):
            with self.subTest(why=why), clock_at(DAY_ONE):
                self.assertEqual(self.chat(session=session)[0], 200)
                self.assertIn("Current date: 2026-01-02.", self.svc.tok.decode(self.svc.engine.requests[-1][0]))
                with clock_at(DAY_TWO):
                    status, _ = self.post("/v1/chat/completions",
                                          {"model": "glimmer", "messages": body, "max_tokens": 20,
                                           "chat_template_kwargs": {"current_date": "2026-01-04"}}, session)
                    self.assertEqual(status, 400)
                    self.assertEqual(self.post("/v1/chat/completions", {"model": "glimmer", "messages": USER,
                                                                        "max_tokens": 20}, session)[0], 200)
                    self.assertIn("Current date: 2026-01-02.", self.svc.tok.decode(self.svc.engine.requests[-1][0]))

    @contextmanager
    def engine(self, generate, *, takes_text=True):
        """The engine with `generate` in place of its own, and `takes_text` as given: a text prompt is the engine's
        to count, and without it `prepare` sends ids the engine never tokenizes."""
        with patch.object(self.svc.engine, "takes_text", takes_text, create=True), \
             patch.object(self.svc.engine, "generate", generate):
            yield

    def test_a_rejected_first_turn_leaves_no_pin_on_the_text_path(self):
        for stream, session in ((False, "s1"), (True, "s2")):
            with self.subTest(stream=stream), clock_at(DAY_TWO), self.engine(counted):
                body = {"model": "glimmer", "messages": OVER_CONTEXT_TURN, "max_tokens": 20, "stream": stream}
                self.assertEqual(self.post("/v1/chat/completions", body, session)[0], 400)
                self.assertIsNone(self.pinned(session))
            with clock_at(DAY_TWO):
                self.assertEqual(self.chat(session=session)[0], 200)   # the first valid render pins today
                self.assertIn("Current date: 2026-01-03.",
                              self.svc.tok.decode(self.svc.engine.requests[-1][0]))

    def test_a_rejected_override_keeps_the_prior_pin_on_the_text_path(self):
        for stream, session in ((False, "s1"), (True, "s2")):
            with self.subTest(stream=stream), clock_at(DAY_ONE):
                self.assertEqual(self.chat(session=session)[0], 200)
                self.assertIn("Current date: 2026-01-02.", self.svc.tok.decode(self.svc.engine.requests[-1][0]))
                with clock_at(DAY_TWO), self.engine(counted):
                    body = {"model": "glimmer", "messages": OVER_CONTEXT_TURN, "max_tokens": 20, "stream": stream,
                            "chat_template_kwargs": {"current_date": "2026-01-04"}}
                    self.assertEqual(self.post("/v1/chat/completions", body, session)[0], 400)
                with clock_at(DAY_TWO):
                    self.assertEqual(self.chat(session=session)[0], 200)
                    self.assertIn("Current date: 2026-01-02.", self.svc.tok.decode(self.svc.engine.requests[-1][0]))

    def test_responses_and_messages_refuse_a_text_prompt_without_pinning(self):
        with clock_at(DAY_TWO), self.engine(counted):
            self.assertEqual(self.post("/v1/responses", {"model": "glimmer", "input": "x" * 8192,
                                                         "max_output_tokens": 20}, "resp")[0], 400)
            self.assertEqual(self.post("/v1/messages", {"model": "glimmer", "messages": OVER_CONTEXT_TURN,
                                                        "max_tokens": 20}, "anth")[0], 400)
        self.assertIsNone(self.pinned("resp"))
        self.assertIsNone(self.pinned("anth"))

    def test_a_dead_engine_before_the_count_pins_nothing(self):
        for name, (path, ask, forced) in ROUTES.items():
            for stream in (False, True):
                session = f"new-{name}-{int(stream)}"
                with self.subTest(route=name, stream=stream), clock_at(DAY_TWO), self.engine(dies):
                    status, out = self.post(path, {**ask, "stream": stream}, session, raw=True)
                    self.assertEqual(status, 200 if stream else 503)   # a stream carries the failure in-band
                    self.assertIn(DIED, out)
                self.assertIsNone(self.pinned(session))
        with clock_at(DAY_TWO):
            self.assertEqual(self.chat(session="new-chat-0")[0], 200)   # the first turn that answers pins today
            self.assertIn("Current date: 2026-01-03.", self.svc.tok.decode(self.svc.engine.requests[-1][0]))

    def test_a_dead_engine_before_the_count_keeps_the_prior_pin(self):
        for name, (path, ask, forced) in ROUTES.items():
            for stream in (False, True):
                session = f"pinned-{name}-{int(stream)}"
                with self.subTest(route=name, stream=stream), clock_at(DAY_ONE):
                    self.assertEqual(self.post(path, ask, session)[0], 200)
                    self.assertEqual(self.pinned(session), "2026-01-02")
                with clock_at(DAY_TWO), self.engine(dies):
                    _, out = self.post(path, {**ask, "stream": stream,
                                              "chat_template_kwargs": {"current_date": "2026-01-04"}},
                                       session, raw=True)
                    self.assertIn(DIED, out)
                    self.assertEqual(self.pinned(session), "2026-01-02")   # the failed override moved nothing

    def forced(self, path, ask, forced, session=None, *, stream=False, date=None):
        """A forced tool call with thinking off: the forced opening ends the prompt, and on the text path the server
        resolves it into ids itself before the engine is called."""
        kw = {"enable_thinking": False}
        if date is not None:
            kw["current_date"] = date
        return self.post(path, {**ask, **forced, "stream": stream, "chat_template_kwargs": kw}, session, raw=True)

    def test_a_forced_call_the_engine_never_answered_pins_nothing(self):
        for name, (path, ask, forced) in ROUTES.items():
            for stream in (False, True):
                session = f"forced-{name}-{int(stream)}"
                with self.subTest(route=name, stream=stream), clock_at(DAY_TWO), self.engine(dies):
                    status, out = self.forced(path, ask, forced, session, stream=stream)
                    self.assertEqual(status, 200 if stream else 503)
                    self.assertIn(DIED, out)
                self.assertIsNone(self.pinned(session))

    def test_a_forced_call_that_dies_keeps_the_prior_pin(self):
        for name, (path, ask, forced) in ROUTES.items():
            for stream in (False, True):
                session = f"forced-old-{name}-{int(stream)}"
                with self.subTest(route=name, stream=stream), clock_at(DAY_ONE):
                    self.assertEqual(self.chat(session=session)[0], 200)        # an ordinary turn pins today
                    self.assertEqual(self.pinned(session), "2026-01-02")
                with clock_at(DAY_TWO), self.engine(dies):
                    _, out = self.forced(path, ask, forced, session, stream=stream, date="2026-01-04")
                    self.assertIn(DIED, out)
                    self.assertEqual(self.pinned(session), "2026-01-02")       # the failed override moved nothing

    def test_a_successful_forced_call_pins_the_date(self):
        for name, (path, ask, forced) in ROUTES.items():
            session = f"forced-ok-{name}"
            # the engine tokenizes: the text path, whose forced opening the server resolves into ids
            with self.subTest(route=name), clock_at(DAY_ONE), \
                 patch.object(self.svc.engine, "takes_text", True, create=True):
                self.assertEqual(self.forced(path, ask, forced, session)[0], 200)
                self.assertEqual(self.pinned(session), "2026-01-02")
            with clock_at(DAY_TWO):
                self.assertEqual(self.chat(session=session)[0], 200)    # the next turn keeps the pinned date
                self.assertIn("Current date: 2026-01-02.", self.svc.tok.decode(self.svc.engine.requests[-1][0]))

    def test_an_id_prompt_the_engine_never_answered_pins_nothing(self):
        for stream, session in ((False, "ids-new"), (True, "ids-stream")):
            with self.subTest(stream=stream), clock_at(DAY_TWO), self.engine(dies, takes_text=False):
                status, out = self.post("/v1/chat/completions",
                                        {"model": "glimmer", "messages": USER, "max_tokens": 20, "stream": stream},
                                        session, raw=True)
                self.assertEqual(status, 200 if stream else 503)
                self.assertIn(DIED, out)
            self.assertIsNone(self.pinned(session))

    def test_an_engine_that_answered_before_it_died_pins_the_date(self):
        for stream, session in ((False, "half"), (True, "half-stream")):
            with self.subTest(stream=stream), clock_at(DAY_TWO), self.engine(dies_after_answering):
                status, _ = self.post("/v1/chat/completions",
                                      {"model": "glimmer", "messages": USER, "max_tokens": 20, "stream": stream},
                                      session, raw=True)
                self.assertEqual(status, 200 if stream else 503)   # the answer started, then the engine ended
                self.assertEqual(self.pinned(session), "2026-01-03")

    def test_a_heartbeat_before_the_engine_died_pins_nothing(self):
        for name, (path, ask, _forced) in ROUTES.items():
            for stream in (False, True):
                session = f"beat-{name}-{int(stream)}"
                with self.subTest(route=name, stream=stream), clock_at(DAY_TWO), self.engine(heartbeat_then_dies):
                    status, out = self.post(path, {**ask, "stream": stream}, session, raw=True)
                    self.assertEqual(status, 200 if stream else 503)   # a stream carries the failure in-band
                    self.assertIn(DIED, out)
                self.assertIsNone(self.pinned(session))

    def test_a_prompt_the_kv_pool_refused_pins_nothing(self):
        for name, (path, ask, _forced) in ROUTES.items():
            for stream in (False, True):
                session = f"kv-{name}-{int(stream)}"
                with self.subTest(route=name, stream=stream), clock_at(DAY_TWO), self.engine(pt_then_room):
                    status, out = self.post(path, {**ask, "stream": stream}, session, raw=True)
                    self.assertEqual(status, 200 if stream else 400)
                    self.assertIn("exceeds the context the KV pool has room for", out)
                self.assertIsNone(self.pinned(session))
        with clock_at(DAY_TWO):
            self.assertEqual(self.chat(session="kv-chat-0")[0], 200)   # the first turn that answers pins today
            self.assertIn("Current date: 2026-01-03.", self.svc.tok.decode(self.svc.engine.requests[-1][0]))

    def test_apply_template_honors_the_pin_but_creates_none(self):
        with clock_at(DAY_ONE):
            self.assertEqual(self.preview(session="s1")[1]["prompt"].count("Current date: 2026-01-02."), 1)
            self.assertIsNone(self.pinned("s1"))  # a preview is side-effect-free
        with clock_at(DAY_TWO):
            self.assertIn("Current date: 2026-01-03.", self.preview(session="s1")[1]["prompt"])
        with clock_at(DAY_ONE):
            self.assertEqual(self.chat(session="s1")[0], 200)
        with clock_at(DAY_TWO):
            self.assertIn("Current date: 2026-01-02.", self.preview(session="s1")[1]["prompt"])  # the pin shows
            self.assertIn("Current date: 2026-01-02.",
                          self.preview(session="s1", chat_template_kwargs={"current_date": "2026-01-02"})[1]["prompt"])

    def test_count_tokens_does_not_create_a_pin(self):
        with clock_at(DAY_ONE):
            status, _ = self.post("/v1/messages/count_tokens", {"model": "glimmer", "messages": USER}, "s1")
            self.assertEqual(status, 200)
        self.assertIsNone(self.pinned("s1"))
        with clock_at(DAY_ONE):
            self.assertEqual(self.post("/v1/messages", {"model": "glimmer", "messages": USER, "max_tokens": 20},
                                       "s1")[0], 200)
        self.assertEqual(self.pinned("s1"), "2026-01-02")

    def test_responses_and_messages_pin_the_date(self):
        with clock_at(DAY_ONE):
            self.assertEqual(self.post("/v1/responses", {"model": "glimmer", "input": "hi",
                                                         "max_output_tokens": 20}, "resp")[0], 200)
            self.assertEqual(self.post("/v1/messages", {"model": "glimmer", "messages": USER, "max_tokens": 20},
                                       "anth")[0], 200)
        self.assertEqual(self.pinned("resp"), "2026-01-02")
        self.assertEqual(self.pinned("anth"), "2026-01-02")
        with clock_at(DAY_TWO):
            self.assertIn("Current date: 2026-01-02.", self.preview(session="resp")[1]["prompt"])
            self.assertIn("Current date: 2026-01-02.", self.preview(session="anth")[1]["prompt"])

    def test_responses_explicit_date_seeds_the_pin(self):
        with clock_at(DAY_TWO):
            self.assertEqual(self.post("/v1/responses", {"model": "glimmer", "input": "hi", "max_output_tokens": 20,
                                                         "chat_template_kwargs": {"current_date": "2026-01-02"}}, "s1")[0], 200)
        self.assertEqual(self.pinned("s1"), "2026-01-02")


class OtherDialectsUnaffected(unittest.TestCase):
    def test_a_dialect_with_no_session_date_pins_nothing(self):
        from serve.models.qwen import Qwen
        from serve.tests.test_reasoning_effort import qwen_service

        svc = qwen_service()
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(svc.stop)
        c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
        c.request("POST", "/v1/chat/completions",
                  json.dumps({"model": "qwen", "messages": USER, "max_tokens": 5}),
                  {"Content-Type": "application/json", "x-opencode-session-id": "s1"})
        self.assertEqual(c.getresponse().status, 200)
        self.assertEqual(len(httpd.router.session_dates), 0)
        self.assertIsNone(Qwen().session_date())


if __name__ == "__main__":
    unittest.main()
