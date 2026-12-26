"""Use the bundled Qwen3.x template to check tool serialization at the rendering and HTTP boundaries."""
from __future__ import annotations

import http.client
import json
import unittest
from pathlib import Path

from serve import frontend
from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models.qwen import Qwen
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8")

WEATHER_FN = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer"}},
        "required": ["city"],
    },
}


def declared_tools(prompt: str) -> list[dict]:
    """Parse the JSON lines inside `<tools>...</tools>` from a rendered Qwen prompt."""
    body = prompt.split("<tools>\n", 1)[1].split("\n</tools>", 1)[0]
    return [json.loads(line) for line in body.splitlines() if line]


class QwenRendererTest(unittest.TestCase):
    def setUp(self):
        self.template = Qwen().template(SOURCE)

    def test_no_tool_inputs_render_no_tools_block(self):
        msgs = [{"role": "user", "content": "hi"}]
        baseline = frontend.ChatTemplate(SOURCE).render(msgs)
        for tools in (None, []):
            with self.subTest(tools=tools):
                rendered = self.template.render(msgs, tools=tools)
                self.assertEqual(rendered, baseline)
                self.assertNotIn("<tools>", rendered)

    def test_bare_and_wrapped_direct_calls_render_single_openai_wrapper(self):
        msgs = [{"role": "user", "content": "Weather in Tokyo?"}]
        expected = [{"type": "function", "function": WEATHER_FN}]
        for tools in ([WEATHER_FN], expected):
            with self.subTest(shape=list(tools[0].keys())):
                snapshot = json.loads(json.dumps(tools))
                prompt = self.template.render(msgs, tools=tools)
                self.assertEqual(declared_tools(prompt), expected)
                self.assertEqual(tools, snapshot)


class QwenHttpBoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "</think>\n\nok", max_context=8192)
        cls.dialect = Qwen()
        cls.svc = Service(cls.engine, cls.tok, cls.dialect.template(SOURCE), model_name="qwen3",
                          dialect=cls.dialect, grammar=True)
        cls.httpd = serve(cls.svc, port=0)

    @classmethod
    def tearDownClass(cls):
        cls.svc.stop()
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def test_apply_template_renders_openai_wrapped_tools_and_history(self):
        body = {
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}},
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "20C sunny"},
            ],
            "tools": [{"type": "function", "function": WEATHER_FN}],
        }
        status, out = self.post("/apply-template", body)
        self.assertEqual(status, 200, out)
        self.assertEqual(declared_tools(out["prompt"]), [{"type": "function", "function": WEATHER_FN}])
        self.assertIn("<function=get_weather>\n<parameter=city>\nParis\n</parameter>", out["prompt"])
        history = "<tool_response>\n20C sunny\n</tool_response>"
        self.assertIn(history, out["prompt"])

        status, none_out = self.post("/apply-template", {**body, "tool_choice": "none"})
        self.assertEqual(status, 200, none_out)
        self.assertEqual(declared_tools(none_out["prompt"]), declared_tools(out["prompt"]))
        through_result = out["prompt"].index(history) + len(history)
        self.assertTrue(none_out["prompt"].startswith(out["prompt"][:through_result]))
        self.assertIn("Do not call tools", none_out["prompt"][through_result:])

    def test_none_preserves_an_assistant_prefill_and_leaves_a_tool_free_prompt_alone(self):
        body = {"messages": [{"role": "user", "content": "Weather?"},
                             {"role": "assistant", "content": "Today it is"}],
                "chat_template_kwargs": {"enable_thinking": False}}
        for tools in ([], [{"type": "function", "function": WEATHER_FN}]):
            with self.subTest(tools=tools):
                status, out = self.post("/apply-template", {**body, "tools": tools, "tool_choice": "none"})
                self.assertEqual(status, 200, out)
                self.assertTrue(out["prompt"].endswith("Today it is"))
                self.assertEqual("Do not call tools" in out["prompt"], bool(tools))
                if not tools:
                    self.assertEqual((status, out), self.post("/apply-template", body))

    def test_openai_anthropic_and_responses_render_wrapped_tools_and_keep_grammar(self):
        cases = (
            (
                "/v1/chat/completions",
                {
                    "model": "qwen3",
                    "messages": [{"role": "user", "content": "Weather in Paris?"}],
                    "tools": [{"type": "function", "function": WEATHER_FN}],
                },
            ),
            (
                "/v1/messages",
                {
                    "model": "qwen3",
                    "max_tokens": 32,
                    "messages": [{"role": "user", "content": "Weather in Paris?"}],
                    "tools": [{
                        "name": WEATHER_FN["name"],
                        "description": WEATHER_FN["description"],
                        "input_schema": WEATHER_FN["parameters"],
                    }],
                },
            ),
            (
                "/v1/responses",
                {
                    "model": "qwen3",
                    "input": "Weather in Paris?",
                    "tools": [{"type": "function", **WEATHER_FN}],
                },
            ),
        )
        for path, payload in cases:
            with self.subTest(path=path):
                status, body = self.post(path, payload)
                self.assertEqual(status, 200, body)
                ids, sampling = self.engine.requests[-1]
                self.assertEqual(declared_tools(self.tok.decode(ids)),
                                 [{"type": "function", "function": WEATHER_FN}])
                grammar = sampling["_grammar"]
                self.assertEqual(grammar["kind"], "tools")
                self.assertEqual(grammar["tools"][0]["function"]["name"], "get_weather")

                choice = {"type": "none"} if path == "/v1/messages" else "none"
                disabled = {**payload, "tool_choice": choice}
                status, body = self.post(path, disabled)
                self.assertEqual(status, 200, body)
                final_ids, sampling = self.engine.requests[-1]
                self.assertFalse(sampling.get("_grammar"))
                prefix = self.tok.decode(ids).partition("Weather in Paris?")[0] + "Weather in Paris?"
                self.assertTrue(self.tok.decode(final_ids).startswith(prefix))
                if path == "/v1/messages":
                    status, count = self.post(path + "/count_tokens", disabled)
                    self.assertEqual(status, 200, count)
                    self.assertEqual(count["input_tokens"], len(final_ids))

    def test_literal_control_tags_in_tool_description_stay_plain_text(self):
        class QwenSpecialTokenizer(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>"]
            ALWAYS = ("<think>", "</think>")

        tok = QwenSpecialTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=8192), tok, Qwen().template(SOURCE), dialect=Qwen())
        plain_tools = [{"name": "t", "description": "plain", "parameters": {"type": "object"}}]
        quoted_tools = [{"name": "t", "description": "prints </tool_call>, </think>, and <|im_end|>",
                         "parameters": {"type": "object"}}]
        plain_ids = svc.encode_prompt([{"role": "user", "content": "hi"}], plain_tools, {})
        quoted_ids = svc.encode_prompt([{"role": "user", "content": "hi"}], quoted_tools, {})
        self.assertEqual(declared_tools(tok.decode(quoted_ids)), [{"type": "function", "function": quoted_tools[0]}])
        for tag in ("</think>", "</tool_call>", "<|im_end|>"):
            tid = tok.encode(tag, parse_special=True)[0]
            self.assertEqual(quoted_ids.count(tid), plain_ids.count(tid), tag)


if __name__ == "__main__":
    unittest.main()
