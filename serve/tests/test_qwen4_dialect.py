"""The Qwen4 dialect: a template that writes thinking compactly (`<think>reasoning</think>answer`), its effort in the system turn
and tool results in a role of their own, selected by what the template does; the reply parsed into reasoning, content and the
`<tool_call><function=...>` calls Qwen3.5 writes too. Text only: no engine, no pack."""
import json
import unittest

from serve import frontend
from serve.models import dialect_for
from serve.models.qwen import Qwen, Qwen4, is_qwen4_template

# the shape of the Qwen4-35B-A3B template, reduced to what the dialect depends on
QWEN4 = """\
{%- set effort = 'off' if enable_thinking is false else (reasoning_effort | default('high', true)) -%}
{%- if effort not in ('xhigh', 'high', 'low', 'off') -%}{{- raise_exception('Unexpected reasoning effort ' ~ effort) -}}{%- endif -%}
{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.' -}}
{%- if tools -%}{{- '\\n\\n# Tools\\n<tools>\\n' -}}{%- for tool in tools -%}{{- tool | tojson -}}{{- '\\n' -}}{%- endfor -%}{{- '</tools>' -}}{%- endif -%}
{{- '<|im_end|>\\n' -}}
{%- for message in messages -%}
{%- if message.role in ('system', 'user') -%}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}
{%- elif message.role == 'assistant' -%}
{{- '<|im_start|>assistant\\n<think>' + (message.get('reasoning_content') or '') + '</think>' + (message.content or '') -}}
{%- for call in message.get('tool_calls') or [] -%}
{{- '<tool_call>\\n<function=' ~ call.function.name ~ '>\\n' -}}
{%- for k, v in call.function.arguments | items -%}{{- '<parameter=' ~ k ~ '>\\n' ~ (v if v is string else v | tojson) ~ '\\n</parameter>\\n' -}}{%- endfor -%}
{{- '</function>\\n</tool_call>' -}}
{%- endfor -%}
{{- '<|im_end|>\\n' -}}
{%- elif message.role == 'tool' -%}{{- '<|im_start|>tool\\n' + message.content + '\\n<|im_end|>\\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think>' -}}{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}{%- endif -%}
"""
# Qwen3.5's way of writing thinking off
QWEN35 = ("{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}"
          "{%- if enable_thinking is defined and enable_thinking is false -%}{{- '<think>\\n\\n</think>\\n\\n' -}}"
          "{%- else -%}{{- '<think>\\n' -}}{%- endif -%}{%- endif -%}")


def events(text, thinking=True, tools=None, cuts=()):
    p = Qwen4().parser(thinking, tools)
    out, last = [], 0
    for c in list(cuts) + [len(text)]:
        out += p.feed(text[last:c])
        last = c
    return out + p.finish()


def split(evs):
    return ("".join(e.text for e in evs if e.kind == "reasoning"), "".join(e.text for e in evs if e.kind == "content"),
            [e.call for e in evs if e.kind == "tool_call"])


class SelectionTest(unittest.TestCase):
    def test_the_template_picks_the_dialect(self):
        self.assertTrue(is_qwen4_template(QWEN4))
        self.assertFalse(is_qwen4_template(QWEN35))
        self.assertFalse(is_qwen4_template("{{ broken"))
        self.assertIsInstance(dialect_for("qwen4exp", QWEN4), Qwen4)
        self.assertNotIsInstance(dialect_for("qwen4exp", QWEN35), Qwen4)
        self.assertIsInstance(dialect_for("qwen4exp", QWEN35), Qwen)
        self.assertIsInstance(dialect_for("qwen4exp"), Qwen)          # no template: Flash-Next's dialect, as before
        self.assertNotIsInstance(dialect_for(None), Qwen4)

    def test_closing_is_compact(self):
        d = Qwen4()
        self.assertEqual(d.reasoning_close, "</think>")
        self.assertTrue(d.reasoning_wrap_up.endswith("</think>") and not d.reasoning_wrap_up.endswith("\n\n"))
        self.assertEqual(Qwen().reasoning_close, "\n</think>\n\n")


class EffortTest(unittest.TestCase):
    def test_levels_the_template_takes(self):
        d = Qwen4()
        self.assertEqual([d.effort_level(x) for x in ("low", "medium", "high", "max")], ["low", "high", "high", "xhigh"])
        with self.assertRaises(ValueError):
            d.effort_level(40)

    def test_every_client_effort_renders(self):
        t = frontend.ChatTemplate(QWEN4)
        d = Qwen4()
        msgs = [{"role": "user", "content": "hi"}]
        for client in ("low", "medium", "high", "xhigh", "max"):
            kw = frontend.effort_kwargs(client)
            kw["reasoning_effort"] = d.effort_level(kw["reasoning_effort"])
            self.assertIn(f"Reasoning effort is set to {kw['reasoning_effort']}.", t.render(msgs, **kw))
        self.assertTrue(t.render(msgs, enable_thinking=False).endswith("<think></think>"))
        self.assertTrue(t.render(msgs).endswith("assistant\n<think>"))


class ParserTest(unittest.TestCase):
    def test_compact_thinking_then_the_answer(self):
        for cuts in ((), (5, 9), tuple(range(1, 40, 3))):
            r, c, calls = split(events("let me see</think>The answer is 4.", cuts=cuts))
            self.assertEqual((r, c, calls), ("let me see", "The answer is 4.", []), cuts)

    def test_thinking_off_is_all_content(self):
        r, c, _ = split(events("Hello.", thinking=False))
        self.assertEqual((r, c), ("", "Hello."))

    def test_a_call_straight_after_the_thinking(self):
        text = ("need the file</think><tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n"
                "<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>")
        tools = [{"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "n": {"type": "integer"}}}}]
        for cuts in ((), (20, 60), tuple(range(2, len(text), 7))):
            r, c, calls = split(events(text, tools=tools, cuts=cuts))
            self.assertEqual((r, c.strip()), ("need the file", ""), cuts)
            self.assertEqual([(x.name, x.arguments) for x in calls], [("read", {"path": "a.py", "n": 3})], cuts)

    def test_content_then_a_call(self):
        text = "I'll look.<tool_call>\n<function=ls>\n</function>\n</tool_call>"
        r, c, calls = split(events(text, thinking=False, tools=[{"name": "ls", "parameters": {"type": "object", "properties": {}}}]))
        self.assertEqual((c, [x.name for x in calls]), ("I'll look.", ["ls"]))

    def test_the_tool_call_the_template_writes_parses_back(self):
        t = frontend.ChatTemplate(QWEN4)
        msgs = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "ok", "reasoning_content": "hm",
                "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": {"x": 1, "y": "z"}}}]}]
        prompt = t.render(msgs, add_generation_prompt=False)
        turn = prompt.split("<|im_start|>assistant\n<think>")[1].split("<|im_end|>")[0]
        r, c, calls = split(events(turn, tools=[{"name": "f", "parameters": {"type": "object", "properties": {
            "x": {"type": "integer"}, "y": {"type": "string"}}}}]))
        self.assertEqual((r, c), ("hm", "ok"))
        self.assertEqual([(x.name, x.arguments) for x in calls], [("f", {"x": 1, "y": "z"})])

    def test_the_tool_role_renders_in_its_own_turn(self):
        t = frontend.ChatTemplate(QWEN4)
        out = t.render([{"role": "user", "content": "q"}, {"role": "tool", "content": "42"}])
        self.assertIn("<|im_start|>tool\n42\n<|im_end|>\n", out)


if __name__ == "__main__":
    unittest.main()
