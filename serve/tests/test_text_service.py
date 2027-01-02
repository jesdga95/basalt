"""The server with a text-prompt engine: usage and message_start carry the engine's token count, and a prompt over the
context is still a 400 before the stream starts."""
import http.client
import json
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prompt import CTX_SLACK, PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CTX = 4096


class TextEngine(MockEngine):
    """Counts the text like an engine would (one token per byte here) and answers with the script."""
    takes_text = True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        if isinstance(ids, PromptText):
            self.seen_text = ids.text
            n = len(ByteTokenizer().encode(ids.text, parse_special=True))   # what an engine would count
            room = CTX - CTX_SLACK - n
            if ids.clip:
                if room < 1:
                    raise ValueError(ids.explain(f"context_no_room prompt={n} context={CTX}: prompt ({n} tokens) leaves no room to answer in the context ({CTX})"))
                max_new = min(max_new, room)
            elif max_new > room:
                raise ValueError(ids.explain(f"context_overflow prompt={n} max_new={max_new} context={CTX}: prompt ({n} tokens) + max_new ({max_new}) exceeds the context ({CTX})"))
            ids.set_counted(n, max_new)
            yield None
            ids = ids.ids()
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class TextService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = TextEngine(tok, "ok", max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read().decode()
        finally:
            c.close()

    def chat(self, content, **kw):
        return {"model": "basalt", "messages": [{"role": "user", "content": content}], **kw}

    def test_usage_carries_the_engines_count_and_the_text_is_what_the_template_rendered(self):
        status, body = self.post("/v1/chat/completions", self.chat("hi", max_tokens=8))
        self.assertEqual(status, 200, body)
        usage = json.loads(body)["usage"]
        want = len(ByteTokenizer().encode(self.engine.seen_text, parse_special=True))
        self.assertEqual(usage["prompt_tokens"], want)
        self.assertIn("<|im_start|>user\nhi<|im_end|>", self.engine.seen_text)

    def test_lone_surrogates_in_chat_content_reach_both_prompt_paths_as_replacement_text(self):
        request = self.chat("broken \ud83d, intact 🚀, and broken \udfff", max_tokens=8)
        expected = "broken �, intact 🚀, and broken �"
        for takes_text in (True, False):
            with self.subTest(takes_text=takes_text), mock.patch.object(self.engine, "takes_text", takes_text):
                status, body = self.post("/v1/chat/completions", request)
                self.assertEqual(status, 200, body)
                self.assertIn(expected, self.engine.tok.decode(self.engine.last_prompt))
        status, body = self.post("/apply-template", request)
        self.assertEqual(status, 200, body)
        self.assertIn(expected, json.loads(body)["prompt"])

    def test_anthropic_message_start_has_the_counted_input_tokens(self):
        status, body = self.post("/v1/messages", {"model": "basalt", "max_tokens": 8, "stream": True,
                                                  "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200, body)
        start = [json.loads(line[5:]) for line in body.splitlines() if line.startswith("data:")][0]
        self.assertEqual(start["type"], "message_start")
        self.assertEqual(start["message"]["usage"]["input_tokens"],
                         len(ByteTokenizer().encode(self.engine.seen_text, parse_special=True)))

    def test_responses_usage_carries_the_engines_count(self):
        for stream in (False, True):
            status, body = self.post("/v1/responses", {"model": "basalt", "input": "hi " * 50, "max_output_tokens": 8,
                                                       "stream": stream})
            self.assertEqual(status, 200, body)
            if stream:
                events = [json.loads(line[5:]) for line in body.splitlines() if line.startswith("data:")]
                response = [e for e in events if e.get("type") == "response.completed"][0]["response"]
            else:
                response = json.loads(body)
            usage = response["usage"]
            self.assertEqual(usage["input_tokens"], len(ByteTokenizer().encode(self.engine.seen_text, parse_special=True)))
            self.assertEqual(usage["total_tokens"], usage["input_tokens"] + usage["output_tokens"])

    def test_ceiling_before_engine_tokenization(self):
        with mock.patch.object(self.svc, "max_output_tokens", 1):
            for args in ({}, {"max_tokens": CTX * 2}):
                status, body = self.post("/v1/chat/completions", self.chat("hi", **args))
                self.assertEqual(status, 200, body)
                self.assertEqual(json.loads(body)["usage"]["completion_tokens"], 1)

    def test_floor_before_engine_tokenization(self):
        msgs = [{"role": "user", "content": "hi"}]
        with mock.patch.object(self.svc, "min_output_tokens", 32):
            for max_new, want in ((8, 32), (32, 32), (100, 100), (None, CTX - CTX_SLACK), (0, CTX - CTX_SLACK)):
                with self.subTest(max_new=max_new):
                    _, _, got = self.svc._prepare_text(msgs, None, {}, max_new, None)
                    self.assertEqual(got, want)
            with mock.patch.object(self.svc, "min_output_tokens", 0):
                self.assertEqual(self.svc._prepare_text(msgs, None, {}, 8, None)[2], 8)
            self.assertEqual(self.svc._prepare_text(msgs, None, {}, 8, None)[2], 32)
            # a floor past the context bound is held to the bound, the room the engine would settle
            with mock.patch.object(self.svc, "min_output_tokens", CTX * 2):
                self.assertEqual(self.svc._prepare_text(msgs, None, {}, 8, None)[2], CTX - CTX_SLACK)
        # the ceiling still wins over the floor
        with mock.patch.object(self.svc, "min_output_tokens", 32), mock.patch.object(self.svc, "max_output_tokens", 16):
            self.assertEqual(self.svc._prepare_text(msgs, None, {}, 8, None)[2], 16)

    def test_a_prompt_over_the_context_is_a_400_before_streaming(self):
        for stream in (False, True):
            status, body = self.post("/v1/chat/completions", self.chat("y" * (CTX + 10), max_tokens=8, stream=stream))
            self.assertEqual(status, 400, body)
            self.assertIn("exceeds the context window", json.loads(body)["error"]["message"])

    def test_an_unset_cap_is_clipped_to_the_room(self):
        status, body = self.post("/v1/chat/completions", self.chat("hi"))
        self.assertEqual(status, 200, body)


if __name__ == "__main__":
    unittest.main()
