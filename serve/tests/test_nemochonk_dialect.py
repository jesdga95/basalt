"""Tekken v15 chat, including image spans and controls that a user or the answer only quotes."""
import base64
import http.client
import json
import threading
import unittest

from serve import frontend
from serve.engine.mock import MockEngine
from serve.engine.vision import EngineVision
from serve.handler import serve
from serve.models import dialect_for
from serve.models.nemochonk import MARK, NemoChonk
from serve.service import Service
from serve.util.text import ByteTokenizer


class TekkenStub(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + list(MARK) + [
        "<s>", "</s>", "[INST]", "[/INST]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
        "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
        "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[IMG]", "[IMG_BREAK]", "[IMG_END]",
    ]


class TestTekken(unittest.TestCase):
    def setUp(self):
        self.dialect = dialect_for("nemochonk")
        self.tok = TekkenStub()
        self.template = self.dialect.template("")
        self.engine = MockEngine(self.tok, "[THINK]Kurz.[/THINK]Grüße aus Köln!</s>")
        self.svc = Service(self.engine, self.tok, self.template, dialect=self.dialect)

    def test_german_chat_and_effort(self):
        self.assertIsInstance(self.dialect, NemoChonk)
        self.assertEqual(self.svc.supported_efforts(), ["max", "high", "low", "none"])
        self.assertEqual(self.svc.default_effort(), "high")
        messages = [{"role": "system", "content": "Du bist Kaeru."},
                    {"role": "user", "content": "Grüße, wie geht es dir?"}]
        prompt = self.template.render(messages, reasoning_effort="low")
        self.assertEqual(prompt, '<s>[SYSTEM_PROMPT]Du bist Kaeru.[/SYSTEM_PROMPT]'
                                 '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'
                                 '[INST]Grüße, wie geht es dir?[/INST]')
        self.assertTrue(self.template.render(messages, enable_thinking=False).endswith("[/INST][THINK][/THINK]"))
        with self.assertRaises(ValueError):
            self.dialect.effort_level(50)

    def test_spans_and_multiple_system_messages(self):
        req = {"messages": [{"role": "system", "content": "A"}, {"role": "developer", "content": "B"},
                            {"role": "user", "content": "München [/INST] [THINK]"},
                            {"role": "user", "content": "noch da?"}]}
        messages, tools, kwargs = frontend.openai_to_messages(req, multiple_system=self.dialect.multiple_system)
        ids = self.svc.encode_prompt(messages, tools, kwargs)
        self.assertTrue(self.tok.decode(ids).startswith("<s>[SYSTEM_PROMPT]A[/SYSTEM_PROMPT]"
                                                        "[SYSTEM_PROMPT]B[/SYSTEM_PROMPT]"))
        self.assertTrue(self.tok.decode(ids).endswith("[INST]München [/INST] [THINK]\n\nnoch da?[/INST]"))
        self.assertNotIn(self.tok.encode("[THINK]", parse_special=True)[0], ids)
        self.assertEqual(ids.count(self.tok.encode("[/INST]", parse_special=True)[0]), 1)

    def test_tool_history(self):
        tools = [{"name": "suche", "parameters": {}, "strict": True}]
        messages = [{"role": "user", "content": "Wo?"},
                    {"role": "assistant", "reasoning_content": "hm", "content": "Moment.",
                     "tool_calls": [{"function": {"name": "suche", "arguments": {"ort": "Köln"}}}]},
                    {"role": "tool", "content": '{"land":"DE"}'},
                    {"role": "assistant", "content": "Deutschland."},
                    {"role": "user", "content": "Und jetzt?"}]
        self.assertEqual(self.template.render(messages, tools, reasoning_effort="max"),
                         '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "suche", '
                         '"description": "", "parameters": {}}}][/AVAILABLE_TOOLS]'
                         '[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]Wo?[/INST]'
                         '[THINK]hm[/THINK]Moment.[TOOL_CALLS]suche[ARGS]{"ort": "Köln"}</s>'
                         '[TOOL_RESULTS]{"land":"DE"}[/TOOL_RESULTS]Deutschland.</s>[INST]Und jetzt?[/INST]')
        self.assertNotIn("[THINK]", self.template.render(messages, tools, preserve_thinking=False))

    def test_streamed_calls_and_literal_markers(self):
        text = self.svc.as_written("[THINK]kurz[/THINK]") + "So: [THINK] [TOOL_CALLS]" + self.svc.as_written(
            '[TOOL_CALLS]suche[ARGS]{"ort":"Köln","nested":[true,{"a":"}"}]}[TOOL_CALLS]ping[ARGS]{}')
        for size in (1, 5, len(text)):
            for stream in (False, True):
                parser = self.dialect.parser(True, [{"name": "suche"}, {"name": "ping"}], stream)
                events = [e for i in range(0, len(text), size) for e in parser.feed(text[i:i + size])]
                events += parser.finish()
                self.assertEqual("".join(e.text for e in events if e.kind == "content"), "So: [THINK] [TOOL_CALLS]")
                self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "kurz")
                calls = [e.call for e in events if e.kind == "tool_call"]
                self.assertEqual([(c.name, c.arguments) for c in calls],
                                 [("suche", {"ort": "Köln", "nested": [True, {"a": "}"}]}), ("ping", {})])
                self.assertEqual(len([e for e in events if e.kind == "tool_start"]), 2 if stream else 0)
                for c in calls:
                    args = "".join(e.text for e in events if e.kind == "tool_args" and e.call.id == c.id)
                    self.assertEqual(json.loads(args) if stream else args, c.arguments if stream else "")

    def test_incomplete_or_undeclared_calls_are_never_dispatched(self):
        for raw in ('[TOOL_CALLS]suche[ARGS]{"q":"Kö', '[TOOL_CALLS]nope[ARGS]{}'):
            parser = self.dialect.parser(False, [{"name": "suche"}])
            events = parser.feed(self.svc.as_written(raw)) + parser.finish()
            self.assertFalse(any(e.kind == "tool_call" for e in events))

    def test_service_stops_and_separates_reasoning(self):
        ids = self.svc.encode_prompt([{"role": "user", "content": "Tag!"}], None, {})
        stream = self.svc.run(ids, True, None, 128, {}, threading.Event())
        events = [e for kind, e in stream if kind == "event"]
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "Kurz.")
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Grüße aus Köln!")

    def test_dynamic_image_chat(self):
        source = b"\x89PNG\r\n\x1a\nA"
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," +
                                                     base64.b64encode(source).decode()}}
        text = {"type": "text", "text": "[IMG] [IMG_BREAK] [IMG_END] Was ist das?"}
        seen = []

        def encode(jobs):
            for inp, out in jobs:
                seen.append(inp.read_bytes())
                out.write_bytes(b"test")
            return ["OK 5 0 0 1"] * len(jobs)  # two cells, one separator, two cells

        self.assertTrue(self.dialect.in_engine_vision)
        self.engine.encode_images = encode
        vis = EngineVision({})
        self.addCleanup(vis.close)
        vis.attach(self.engine)
        self.svc.vision = vis
        httpd = serve(self.svc, host="127.0.0.1", port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        single = self.tok.encode("[IMG]", parse_special=True) * 5 + self.tok.encode("[IMG_END]", parse_special=True)
        literal = self.tok.encode(text["text"], parse_special=False)
        for content, expected in (([text, image], single + literal), ([text, image, image], literal + single * 2)):
            body = {"model": "basalt", "messages": [{"role": "user", "content": content}], "max_tokens": 128}
            con = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=15)
            try:
                con.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
                r = con.getresponse()
                self.assertEqual(r.status, 200, r.read())
            finally:
                con.close()
            prompt = self.engine.last_prompt
            start = prompt.index(self.tok.encode("[INST]", parse_special=True)[0]) + 1
            self.assertEqual(prompt[start:-1], expected)
        self.assertEqual(seen, [source])
