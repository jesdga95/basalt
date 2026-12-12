"""The plain-llama dialect (Nanbeige4.3-33B): the template rendered as its chat template writes it, the thinking
switch mapped to the template's, and the reply's thinking, answer and XML tool calls parsed, whole and in pieces.
Text only: no engine pack, no vision."""

import random
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.models import dialect_for
from serve.models.llama import Llama
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = (
    Path(__file__).resolve().parent / "fixtures" / "nanbeige_chat_template.jinja"
).read_text(encoding="utf-8")
TOOLS = [
    {
        "name": "get_weather",
        "description": "Get weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }
]
USER = {"role": "user", "content": "hi"}
SYSTEM_DEFAULT = "<|im_start|>system\n你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。<|im_end|>\n"
CALL_TEXT = (
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nIstanbul\n</parameter"
    ">\n</function>\n</tool_call>"
)


class LlamaTokenizer(ByteTokenizer):
    """One id per byte, and the family's tags as specials."""

    SPECIALS = ByteTokenizer.SPECIALS + [
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<think>",
        "</think>",
    ]


def service(script="ok"):
    tok = LlamaTokenizer()
    dialect = Llama()
    engine = MockEngine(tok, script, max_context=4096)
    end = tok.encode(dialect.stop_texts[0], parse_special=True)
    engine.scripts = [tok.encode(script, parse_special=True) + end]
    engine.script = engine.scripts[0]
    return Service(
        engine, tok, dialect.template(TEMPLATE), model_name="llama", dialect=dialect
    )


def parse(text, chunk=None, tools=TOOLS, thinking=False, stream_tools=True):
    """The events of `text`: fed whole or in pieces (an int's width, or a random.Random's)."""
    p = Llama().parser(thinking, tools, stream_tools)
    events = []
    if chunk is None:
        events += p.feed(text)
    elif isinstance(chunk, random.Random):
        i = 0
        while i < len(text):
            n = chunk.randint(1, 9)
            events += p.feed(text[i : i + n])
            i += n
    else:
        for i in range(0, len(text), chunk):
            events += p.feed(text[i : i + chunk])
    return events + p.finish()


def merged(events):
    """Adjacent reasoning and content events joined; tool calls as (name, arguments)."""
    out = []
    for e in events:
        if e.kind in ("reasoning", "content"):
            if out and out[-1][0] == e.kind:
                out[-1] = (e.kind, out[-1][1] + e.text)
            else:
                out.append((e.kind, e.text))
    return [(k, t) for k, t in out] + [
        (e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"
    ]


class RenderTests(unittest.TestCase):
    def render(self, messages, tools=None, **kwargs):
        return (
            Llama()
            .template(TEMPLATE)
            .render(messages, tools=tools, add_generation_prompt=True, **kwargs)
        )

    def test_a_question(self):
        self.assertEqual(
            self.render([USER]),
            SYSTEM_DEFAULT
            + "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n",
        )

    def test_a_system_message_replaces_the_default(self):
        self.assertEqual(
            self.render([{"role": "system", "content": "be brief"}, USER]),
            "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n",
        )

    def test_thinking_off_ends_in_the_empty_block(self):
        self.assertTrue(
            self.render([USER], enable_thinking=False).endswith(
                "<|im_start|>assistant\n" "<think>\n\n</think>\n\n"
            )
        )

    def test_tools_are_declared_in_the_system_turn(self):
        r = self.render([USER], tools=TOOLS)
        self.assertIn("# Tools", r)
        self.assertIn('"name": "get_weather"', r)
        self.assertIn("<tool_call>\n<function=example_function_name>\n", r)
        self.assertIn("</tool_call><|im_end|>\n<|im_start|>user\n", r)

    def test_a_model_turn_keeps_its_thinking_and_its_call(self):
        msgs = [
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "content": "Let me check.",
                "tool_calls": [
                    {
                        "id": "c1",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "Istanbul"},
                        },
                    }
                ],
            },
        ]
        r = self.render(msgs, tools=TOOLS)
        self.assertIn(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nIstanbul\n</parameter"
            ">\n</function>\n</tool_call><|im_end|>\n",
            r,
        )

    def test_an_old_turn_loses_its_thinking_when_preserve_is_off(self):
        msgs = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "t1"},
            USER,
        ]
        r = self.render(msgs, preserve_thinking=False)
        self.assertIn("<|im_start|>assistant\n<think>\n\n</think>\n\na1<|im_end|>\n", r)
        self.assertNotIn("t1", r)


class EffortTests(unittest.TestCase):
    def test_the_registry(self):
        self.assertIsInstance(dialect_for("llama"), Llama)
        self.assertEqual(Llama().name, "llama")

    def test_the_template_has_no_levels(self):
        self.assertEqual(Llama().supported_efforts(), ["none"])
        self.assertEqual(Llama().effort_level("high"), "high")
        with self.assertRaises(ValueError):
            Llama().effort_level(3)

    def test_a_level_only_says_whether_thinking_is_on(self):
        self.assertEqual(Llama().template_kwargs({"reasoning_effort": "high"}), {})
        self.assertEqual(
            Llama().template_kwargs({"enable_thinking": False}),
            {"enable_thinking": False},
        )

    def test_preserve_reasoning_is_the_template_switch(self):
        self.assertEqual(
            Llama().template_kwargs({"preserve_reasoning": False}),
            {"preserve_thinking": False},
        )

    def test_the_forced_opening_is_the_call(self):
        self.assertEqual(
            Llama().forced_opening("get_weather"),
            "<tool_call>\n<function=get_weather>\n",
        )
        self.assertEqual(Llama().forced_opening(None), "<tool_call>\n")


class ParseTests(unittest.TestCase):
    def test_a_thinking_reply(self):
        m = merged(
            parse(
                "hmm the weather\n</think>\n\nIt is sunny in Istanbul.", thinking=True
            )
        )
        self.assertEqual(len(m), 2)
        self.assertEqual(m[0][0], "reasoning")
        self.assertIn("hmm", m[0][1])
        self.assertEqual(m[1], ("content", "It is sunny in Istanbul."))

    def test_a_call_after_the_answer(self):
        self.assertEqual(
            merged(parse("Let me check.\n" + CALL_TEXT)),
            [("content", "Let me check."), ("get_weather", {"city": "Istanbul"})],
        )

    def test_pieces_give_the_same_events(self):
        self.assertEqual(merged(parse(CALL_TEXT, chunk=1)), merged(parse(CALL_TEXT)))
        self.assertEqual(
            merged(parse(CALL_TEXT, chunk=random.Random(7))), merged(parse(CALL_TEXT))
        )

    def test_a_call_is_streamed_as_it_is_written(self):
        events = parse(CALL_TEXT, stream_tools=True)
        self.assertEqual(
            [e.kind for e in events if e.kind in ("tool_start", "tool_call")],
            ["tool_start", "tool_call"],
        )
        self.assertTrue(
            any(e.kind == "tool_args" and "Istanbul" in e.text for e in events)
        )

    def test_control_tags_stay_text(self):
        tags = Llama().literal_tags(["<tool_response>"])
        self.assertIn("<tool_response>", tags)


class ServiceTests(unittest.TestCase):
    def test_the_server_renders_and_encodes(self):
        svc = service()
        prompt = svc.render_prompt([USER], None, {})
        self.assertTrue(prompt.startswith(SYSTEM_DEFAULT))
        ids = svc.tok.encode(prompt, parse_special=True)
        self.assertIn(svc.tok.encode("<|im_start|>", parse_special=True)[0], ids)

    def test_the_service_refuses_an_image(self):
        svc = service()
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hi"},
                    {"type": "image_url", "image_url": {"url": "http://x/y.png"}},
                ],
            }
        ]
        with self.assertRaises(Exception):
            svc._check_images(msgs, ["http://x/y.png"])


if __name__ == "__main__":
    unittest.main()
