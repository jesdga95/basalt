"""The Dory 2.0 dialect: the release's ChatML template rendered with the server's effort switches, the shared Qwen
parser reading its calls, and the architecture's place in the registry. Text only: no engine, no pack."""
import unittest
from pathlib import Path

from serve.frontend import effort_kwargs
from serve.models import dialect_for
from serve.models.dory2 import Dory2
from serve.models.qwen import Qwen
from serve.util.text import IM_END

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TEMPLATE = (FIXTURES / "dory2_chat_template.jinja").read_text(encoding="utf-8")
TOOLS = [{"name": "get_weather", "description": "The weather of a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
MESSAGES = [{"role": "user", "content": "Weather in Paris?"}]


def kwargs_for(effort):
    """The template kwargs a request naming `effort` gets, through the dialect's own effort mapping."""
    dialect = Dory2()
    kw = effort_kwargs(effort)
    if "reasoning_effort" in kw:
        kw = dict(kw, reasoning_effort=dialect.effort_level(kw["reasoning_effort"]))
    return dialect.template_kwargs(kw)


def render(messages=MESSAGES, tools=None, **kwargs):
    return Dory2().template(TEMPLATE).render(messages, tools=tools, **kwargs)


class Registry(unittest.TestCase):
    def test_the_architecture_selects_it(self):
        self.assertIsInstance(dialect_for("dory2"), Dory2)

    def test_it_is_the_shared_qwen_dialect_with_its_own_name_and_effort(self):
        self.assertIsInstance(Dory2(), Qwen)
        self.assertEqual(Dory2().name, "dory2")
        self.assertFalse(Dory2().caps["supports_preserve_reasoning"])


class Effort(unittest.TestCase):
    def test_none_switches_thinking_off(self):
        self.assertEqual(kwargs_for("none"), {"enable_thinking": False})

    def test_low_and_medium_set_the_medium_effort_flag(self):
        for level in ("low", "medium"):
            self.assertEqual(kwargs_for(level), {"medium_effort": True}, level)

    def test_higher_efforts_set_neither_flag(self):
        for level in ("high", "max", "xhigh"):
            self.assertEqual(kwargs_for(level), {}, level)

    def test_the_flags_render_where_the_template_puts_them(self):
        plain = render(add_generation_prompt=True, **kwargs_for("high"))
        self.assertTrue(plain.endswith("<|im_start|>assistant\n<think>\n"))
        self.assertNotIn("reasoning effort: efficient", plain)
        medium = render(**kwargs_for("medium"))
        self.assertIn("Weather in Paris?\n\n{reasoning effort: efficient}<|im_end|>", medium)
        off = render(**kwargs_for("none"))
        self.assertTrue(off.endswith("<|im_start|>assistant\n<think></think>"))


class Template(unittest.TestCase):
    def test_a_call_and_its_result_render_in_the_release_form(self):
        history = [{"role": "user", "content": "Weather in Paris?"},
                   {"role": "assistant", "content": "", "tool_calls": [
                       {"id": "c1", "type": "function",
                        "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                   {"role": "tool", "tool_call_id": "c1", "content": "18 C"}]
        prompt = render(history, tools=TOOLS)
        self.assertIn("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
                      prompt)
        self.assertIn("<tool_response>\n18 C\n</tool_response>", prompt)


class Stops(unittest.TestCase):
    def test_only_the_releases_end_tokens_end_a_reply(self):
        self.assertEqual(Dory2.stop_texts, (IM_END, "</s>"))
        self.assertNotIn("<|endoftext|>", Dory2.stop_texts)


class Parser(unittest.TestCase):
    def test_the_shared_parser_reads_the_release_call_form(self):
        parser = Dory2().parser(True, TOOLS)
        text = ("</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
                "</function>\n</tool_call><|im_end|>")
        events = parser.feed("Thinking" + text) + parser.finish()
        calls = [e.call for e in events if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Paris"})])
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "Thinking")


if __name__ == "__main__":
    unittest.main()
