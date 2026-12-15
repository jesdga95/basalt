"""The Nemotron-H dialect: the release's chat template rendered with the server's Jinja settings, its switches mapped
from the frontend's, and the reply parsed into reasoning, answer and calls. Text only: no engine, no pack."""
import unittest
from pathlib import Path

from serve.models import dialect_for
from serve.models.nemotronh import NemotronH

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TEMPLATE = (FIXTURES / "nemotronh_chat_template.jinja").read_text(encoding="utf-8")
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "The weather of a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                                                           "days": {"type": "integer"}},
                                                          "required": ["city"]}}}]
MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"}]


def render(messages, tools=None, **kwargs):
    return NemotronH().template(TEMPLATE).render(messages, tools=tools, add_generation_prompt=True, **kwargs)


def parse(text, thinking=True):
    p = NemotronH().parser(thinking=thinking, tools=[t["function"] for t in TOOLS])
    events = p.feed(text) + p.finish()
    return ("".join(e.text for e in events if e.kind == "reasoning"),
            "".join(e.text for e in events if e.kind == "content"),
            [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"])


class Registry(unittest.TestCase):
    def test_every_architecture_name_of_the_pack_selects_it(self):
        # meta.arch `nemotronh`; the gguf_kv general.architecture `nemotron_h_moe`, or `nemotron_h` without routed experts
        for arch in ("nemotronh", "nemotron_h_moe", "nemotron_h"):
            self.assertIsInstance(dialect_for(arch), NemotronH)

    def test_the_turn_ends_at_the_packs_eos(self):
        self.assertEqual(dialect_for("nemotron_h_moe").stop_texts, ("<|im_end|>",))


class Template(unittest.TestCase):
    def test_a_turn_with_tools_opens_the_reply_in_thinking(self):
        out = render(MESSAGES, tools=TOOLS)
        self.assertTrue(out.startswith("<|im_start|>system\nBe brief."))
        self.assertIn("<function=example_function_name>", out)       # the call form the template teaches
        self.assertIn("get_weather", out)
        self.assertTrue(out.endswith("<|im_start|>assistant\n<think>\n"))

    def test_thinking_off_closes_the_block_in_the_prompt(self):
        self.assertTrue(render(MESSAGES, enable_thinking=False).endswith("<|im_start|>assistant\n<think></think>"))

    def test_keeping_earlier_thinking_is_the_templates_truncate_switch(self):
        d = NemotronH()
        self.assertEqual(d.template_kwargs({"preserve_reasoning": True}), {"truncate_history_thinking": False})
        self.assertEqual(d.template_kwargs({"preserve_reasoning": False}), {"truncate_history_thinking": True})
        self.assertEqual(d.template_kwargs({"enable_thinking": True}), {"enable_thinking": True})
        history = [{"role": "user", "content": "a"},
                   {"role": "assistant", "content": "b", "reasoning_content": "secret plan"},
                   {"role": "user", "content": "c"}]
        kept = NemotronH().template(TEMPLATE).render(history, add_generation_prompt=True, **d.template_kwargs({"preserve_reasoning": True}))
        dropped = NemotronH().template(TEMPLATE).render(history, add_generation_prompt=True, **d.template_kwargs({"preserve_reasoning": False}))
        self.assertIn("secret plan", kept)
        self.assertNotIn("secret plan", dropped)


class Parser(unittest.TestCase):
    def test_reasoning_answer_and_a_call(self):
        text = ("Paris, three days.\n</think>\n\nLet me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n"
                "</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>")
        reasoning, answer, calls = parse(text)
        self.assertEqual(reasoning.strip(), "Paris, three days.")
        self.assertEqual(answer.strip(), "Let me check.")
        self.assertEqual(calls, [("get_weather", {"city": "Paris", "days": 3})])


if __name__ == "__main__":
    unittest.main()
