"""The Llama-3 dialect (serve.models.llama3): the pack's `pre`/template pick it, its turns end on the role-end tokens,
it thinks nothing, and it takes no tool calls until `<|python_tag|>` reply parsing lands.
"""

from __future__ import annotations

import unittest

from serve.models import chat_protocol, dialect_for
from serve.models.llama import Llama
from serve.models.llama3 import Llama3, Llama3Parser

# the two shapes a plain-llama pack's Jinja template comes in
LLAMA3_TEMPLATE = (
    "{%- if messages[0]['role'] == 'system' -%}{{ '<|start_header_id|>system<|end_header_id|>' }}{%- endif -%}"
    "<|start_header_id|>assistant<|end_header_id|><|python_tag|>"
)
CHATML_TEMPLATE = "{{ '<|im_start|>' + message['role'] + '\n\n' }}<|im_end|>"


class PackPick(unittest.TestCase):
    def test_pre_names_llama3_protocol(self):
        """A pack converted from a Llama-3 checkpoint (its pre-tokenizer is only Llama-3's) is Llama-3's chat."""
        self.assertEqual(chat_protocol({"tokenizer.ggml.pre": "llama3"}), "llama3")
        self.assertIsNone(chat_protocol({"tokenizer.ggml.pre": "llama"}))

    def test_protocol_picks_the_dialect(self):
        self.assertIsInstance(dialect_for("llama", None, "llama3"), Llama3)
        self.assertIsInstance(dialect_for("llama", None, None), Llama)

    def test_template_picks_the_dialect(self):
        """A pack converted without the protocol key is told by what its own template writes."""
        self.assertIsInstance(dialect_for("llama", LLAMA3_TEMPLATE, None), Llama3)
        self.assertIsInstance(dialect_for("llama", CHATML_TEMPLATE, None), Llama)


class DialectShape(unittest.TestCase):
    def setUp(self):
        self.d = dialect_for("llama", None, "llama3")

    def test_turn_enders(self):
        """<|eot_id|> ends a turn; <|eom_id|> ends the template's built-in-tool branch, <|end_of_text|> the bare one."""
        self.assertEqual(
            self.d.stop_texts, ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>")
        )

    def test_nothing_is_thought(self):
        """The template writes no thinking block: nothing is forced closed, and the reply parser never starts in it."""
        self.assertEqual(self.d.reasoning_close, "")
        self.assertEqual(self.d.reasoning_wrap_up, "")
        self.assertFalse(self.d.grammar_bans_thinking)
        p = self.d.parser(thinking=True, tools=None)
        self.assertEqual(
            p.state, "content"
        )  # thinking asked for, and still no thinking block

    def test_levels_are_the_switch_only(self):
        self.assertEqual(self.d.supported_efforts(), ["none"])
        self.assertEqual(self.d.effort_level("high"), "none")
        with self.assertRaises(ValueError):
            self.d.effort_level(7)

    def test_template_gets_no_switch(self):
        """Neither the effort nor the thinking switch reaches a template that reads neither."""
        kwargs = self.d.template_kwargs(
            {"reasoning_effort": "low", "enable_thinking": False, "temperature": 0.6}
        )
        self.assertEqual(kwargs, {"temperature": 0.6})

    def test_one_call_per_turn(self):
        self.assertTrue(self.d.caps["supports_tool_calls"])
        self.assertFalse(
            self.d.caps["supports_parallel_tool_calls"]
        )  # the template raises on a second call
        self.assertTrue(self.d.caps["supports_system_role"])

    def test_template_renders(self):
        """The model's own template drives the prompt: the role tags come out as the template writes them."""
        t = self.d.template(LLAMA3_TEMPLATE)
        out = t.render(
            [{"role": "user", "content": "Merhaba"}],
            tools=None,
            add_generation_prompt=True,
        )
        self.assertIn("<|start_header_id|>assistant<|end_header_id|>", out)


if __name__ == "__main__":
    unittest.main()


TOOLS = [
    {
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }
]

CALL = '<|python_tag|>{"name":"get_weather","parameters":{"city":"İstanbul"}}<|eot_id|>'


def events(parser, chunks):
    out = []
    for c in chunks:
        out += parser.feed(c)
    return out + parser.finish()


def kinds(evts):
    return [e.kind for e in evts]


class ParserTest(unittest.TestCase):
    def parser(self, chunks, tools=TOOLS, stream=True):
        p = Llama3Parser(thinking=True, tools=tools, stream_tools=stream)
        out = []
        for c in chunks:
            out += p.feed(c)
        return out + p.finish(), p

    def test_answer_then_call(self):
        """Text up to the tag is the answer; the tag opens a call whose JSON is read and handed over."""
        evts, _ = self.parser(["Havayı ", "kontrol ", "ediyorum.", CALL])
        self.assertEqual(
            kinds(evts)[:1] + kinds(evts)[-3:],
            ["content", "tool_start", "tool_args", "tool_call"],
        )
        self.assertEqual(
            "".join(e.text for e in evts if e.kind == "content"),
            "Havayı kontrol ediyorum.",
        )
        self.assertEqual(evts[-3].call.name, "get_weather")
        self.assertEqual(evts[-1].call.name, "get_weather")
        self.assertEqual(evts[-1].call.arguments, {"city": "İstanbul"})

    def test_fed_a_character_at_a_time_the_call_is_read_once(self):
        """Character by character: the name opens as soon as it is written, the arguments stream, and exactly one
        call is handed over with the same arguments the whole body holds."""
        evts, _ = self.parser(list(CALL))
        self.assertEqual(
            [kinds(evts).count(k) for k in ("tool_start", "tool_call")], [1, 1]
        )
        args = "".join(e.text for e in evts if e.kind == "tool_args")
        self.assertIn('"city"', args)
        self.assertIn("İstanbul", args)
        self.assertEqual(
            [e for e in evts if e.kind == "tool_call"][-1].call.arguments,
            {"city": "İstanbul"},
        )

    def test_no_tools_offered_means_no_calls(self):
        """`tool_choice: none` offers no tools: what the model writes as a call is text."""
        evts, _ = self.parser([CALL], tools=None)
        self.assertEqual(kinds(evts), ["content"])
        self.assertEqual(evts[0].text, CALL)

    def test_an_unfinished_call_goes_on_as_text(self):
        evts, _ = self.parser(["Haval", '<|python_tag|>{"name":"get_weather","par'])
        self.assertNotIn("tool_call", kinds(evts))
        self.assertEqual(
            "".join(e.text for e in evts),
            'Haval<|python_tag|>{"name":"get_weather","par',
        )

    def test_a_body_that_is_not_a_call_stays_text(self):
        evts, _ = self.parser(["<|python_tag|>not json at all<|eot_id|>"])
        self.assertNotIn("tool_call", kinds(evts))
        self.assertEqual(
            "".join(e.text for e in evts), "<|python_tag|>not json at all<|eot_id|>"
        )

    def test_two_calls_in_a_row_after_an_answer(self):
        """A turn ends on its call; a following answer is read again as text (one call per turn)."""
        evts, _ = self.parser([CALL, "21 derece ve açık.", CALL])
        self.assertEqual(
            kinds(evts),
            [
                "tool_start",
                "tool_args",
                "tool_call",
                "content",
                "tool_start",
                "tool_args",
                "tool_call",
            ],
        )
        self.assertEqual(evts[3].text, "21 derece ve açık.")


class ParserImports(unittest.TestCase):
    def test_the_dialect_hands_out_the_parser(self):
        d = dialect_for("llama", None, "llama3")
        self.assertIsInstance(d.parser(thinking=True, tools=TOOLS), Llama3Parser)
