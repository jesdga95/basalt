"""The Qwen4 dialect: a template that writes thinking compactly (`<think>reasoning</think>answer`), its effort in the system turn
and tool results in a role of their own, selected by what the template does; the reply parsed into reasoning, content and the
`<tool_call><function=...>` calls Qwen3.5 writes too. Text only: no engine, no pack."""
import json
import os
import unittest

from serve import frontend
from serve.models import dialect_for
from serve.models.qwen import Qwen
from serve.models.qwen4 import MARK, TAG_OF, Qwen4, _as_text, is_qwen4_template
from serve.models.qwen4_encoding import Qwen4ChatEncoder


class TestQwen4ForcedOpening(unittest.TestCase):
    def test_required_tool_choice(self):
        for dialect in (Qwen(), Qwen4()):
            self.assertEqual(dialect.forced_opening(None), "<tool_call>\n")

    def test_named_tool_choice_unchanged(self):
        for dialect in (Qwen(), Qwen4()):
            self.assertEqual(dialect.forced_opening("search"), "<tool_call>\n<function=search>\n")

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


def controls(text):
    """`text` as the parser reads it when the model writes its tags as control tokens (the Detokenizer's marks)."""
    for tag, mark in MARK.items():
        text = text.replace(tag, mark)
    return text


def events(text, thinking=True, tools=None, cuts=()):
    text = controls(text)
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


class VideoTextTest(unittest.TestCase):
    def test_the_templates_own_delimiters_stay_around_the_groups(self):
        # the sequence Qwen4VLProcessor builds for 6 sampled frames of a 30 fps clip: only the pad is replaced
        got = Qwen4().video_text([0.3, 1.6], 2)
        want = ("<|vision_start|><0.3 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|>"
                "<1.6 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|><|vision_end|>")
        self.assertEqual(got, want)

    def test_qwen35_replaces_the_whole_marker(self):
        self.assertEqual(Qwen().video_text([0.3], 1), "<0.3 seconds><|vision_start|><|video_pad|><|vision_end|>")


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
    def test_orphan_controls_at_the_end_of_prose(self):
        tools = [{"name": "read", "parameters": {"type": "object"}}]
        tail = "\n</parameter>\n</function>\n</tool_call>"
        for cuts in ((), tuple(range(1, 55))):
            for end in (tail, tail + "\n", "<tool_call>"):
                self.assertEqual(split(events("Story." + end, False, tools, cuts)), ("", "Story.", []))
            for text in ("Example:" + tail + "\nMore", "Example:\n```" + tail):
                self.assertEqual(split(events(text, False, tools, cuts)), ("", text, []))
        parser = Qwen4().parser(False, tools)
        self.assertEqual(split(parser.feed("Literal" + tail) + parser.finish())[1], "Literal" + tail)

    def test_orphan_controls_with_crlf_after_thinking(self):
        tools = [{"name": "read", "parameters": {"type": "object"}}]
        tail = "\r\n</parameter>\r\n</function>\r\n</tool_call>"
        for cuts in ((), tuple(range(1, 100))):
            reply = "Thought</think>Story." + tail + "\r\n"
            self.assertEqual(split(events(reply, True, tools, cuts)), ("Thought", "Story.", []))
            for text in ("Example:" + tail + "\r\nMore", "Example:\r\n```" + tail):
                self.assertEqual(split(events(text, False, tools, cuts)), ("", text, []))
        parser = Qwen4().parser(False, tools)
        self.assertEqual(split(parser.feed("Literal" + tail) + parser.finish())[1], "Literal" + tail)

    def test_compact_thinking_then_the_answer(self):
        for cuts in ((), (5, 9), tuple(range(1, 40, 3))):
            r, c, calls = split(events("let me see</think>The answer is 4.", cuts=cuts))
            self.assertEqual((r, c, calls), ("let me see", "The answer is 4.", []), cuts)

    def test_thinking_off_is_all_content(self):
        r, c, _ = split(events("Hello.", thinking=False))
        self.assertEqual((r, c), ("", "Hello."))

    def test_native_calls_are_text_without_tools(self):
        call = "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
        for tools in (None, []):
            for thinking, reasoning, content in ((False, "", "Before\n" + call + "\nAfter"),
                                                 (True, "checking\n" + call, "Answer."),
                                                 (True, "checking", call + "\nDone.")):
                text = reasoning + "</think>" + content if thinking else content
                for cuts in ((), range(1, len(controls(text)))):
                    evs = events(text, thinking, tools, cuts)
                    self.assertTrue(all(e.kind in ("reasoning", "content") for e in evs), evs)
                    self.assertEqual(split(evs), (reasoning, content, []), cuts)

    def test_call_end_token_is_not_part_of_an_open_argument(self):
        tools = [{"name": "write", "parameters": {"type": "object", "properties": {
            "text": {"type": "string"}, "note": {"type": ["string", "null"]}, "count": {"type": "integer"}}}}]
        # An actual end token arrives without </parameter>. Only the literal tag belongs to the argument.
        for name, value, expected in (("text", 'end = "</tool_call>"', 'end = "</tool_call>"'),
                                      ("text", "partial </para", "partial </para"),
                                      ("note", "hello", "hello"), ("count", "12", 12)):
            text = MARK["<tool_call>"] + f"\n<function=write>\n<parameter={name}>\n" + value + MARK["</tool_call>"]
            for step in (1, 3, len(text)):
                with self.subTest(name=name, value=value, step=step):
                    parser = Qwen4().parser(False, tools)
                    evs = [e for i in range(0, len(text), step) for e in parser.feed(text[i:i + step])]
                    evs += parser.finish()
                    self.assertEqual([e.call.arguments for e in evs if e.kind == "tool_call"], [{name: expected}])
                    self.assertEqual(json.loads("".join(e.text for e in evs if e.kind == "tool_args")), {name: expected})

    def test_a_value_that_quotes_a_call_end_streams_whole(self):
        end = "\n</parameter>\n</function>\n</tool_call>"
        tools = [{"name": "write", "parameters": {"type": "object", "properties": {
            "text": {"type": "string"}, "note": {"type": ["string", "null"]}}}}]
        for value in ("old" + end + "\nmore", "old" + end,
                      "a" + end + "\n<tool_call>\n<function=f>\n<parameter=p>\nb" + end + "\nc"):
            for name in ("text", "note"):                       # streamed as it arrives, and once it is whole
                # the call's own tags are control tokens, the quoted ones ordinary text
                text = (MARK["<tool_call>"] + f"\n<function=write>\n<parameter={name}>\n" + value +
                        "\n</parameter>\n</function>\n" + MARK["</tool_call>"])
                for step in (1, 3, len(text)):
                    with self.subTest(value=value, name=name, step=step):
                        parser = Qwen4().parser(False, tools)
                        evs = [e for i in range(0, len(text), step) for e in parser.feed(text[i:i + step])]
                        evs += parser.finish()
                        self.assertEqual([e.call.arguments for e in evs if e.kind == "tool_call"], [{name: value}])
                        self.assertEqual(json.loads("".join(e.text for e in evs if e.kind == "tool_args")), {name: value})

        # cut inside the value: no call that holds only its beginning
        text = (MARK["<tool_call>"] + "\n<function=write>\n<parameter=text>\nold" + end + "\nmore")
        parser = Qwen4().parser(False, tools)
        evs = parser.feed(text) + parser.finish(capped=True)
        self.assertEqual([e.call for e in evs if e.kind == "tool_call"], [])

    def test_a_call_straight_after_the_thinking(self):
        text = ("need the file</think><tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n"
                "<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>")
        tools = [{"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "n": {"type": "integer"}}}}]
        for cuts in ((), (20, 60), tuple(range(2, len(text), 7))):
            r, c, calls = split(events(text, tools=tools, cuts=cuts))
            self.assertEqual((r, c.strip()), ("need the file", ""), cuts)
            self.assertEqual([(x.name, x.arguments) for x in calls], [("read", {"path": "a.py", "n": 3})], cuts)

    def test_a_fence_closed_against_the_thinkings_end_closes(self):
        # #1306: "```</think>" ends the thinking's last line, so the fence it closes no longer holds the answer
        text = ("like this:\n```py\nx = 1\n```</think>I'll write it:<tool_call>\n<function=ls>\n</function>\n</tool_call>")
        tools = [{"name": "ls", "parameters": {"type": "object", "properties": {}}}]
        for cuts in ((), tuple(range(1, len(text))), tuple(range(2, len(text), 7))):
            r, c, calls = split(events(text, tools=tools, cuts=cuts))
            self.assertEqual((c, [x.name for x in calls]), ("I'll write it:", ["ls"]), cuts)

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


class ControlsTest(unittest.TestCase):
    """The thinking controls of Qwen4's native encoder (also vLLM's qwen4 renderer and parser): `thinking` is `enable_thinking` and wins
    over it, an effort of off or none is thinking off, and only a thinking-off request renders `<think></think>`."""

    def kwargs(self, **req):
        return frontend.openai_to_messages({"messages": [{"role": "user", "content": "hi"}], **req})[2]

    def test_thinking_off_from_any_field(self):
        for req in ({"chat_template_kwargs": {"thinking": False}}, {"chat_template_kwargs": {"enable_thinking": False}},
                    {"chat_template_kwargs": {"reasoning_effort": "off"}}, {"chat_template_kwargs": {"reasoning_effort": "none"}},
                    {"reasoning_effort": "none"}, {"enable_thinking": False},
                    {"chat_template_kwargs": {"reasoning_effort": "none", "enable_thinking": False}}):
            self.assertEqual(self.kwargs(**req), {"enable_thinking": False}, req)

    def test_thinking_on(self):
        self.assertEqual(self.kwargs(), {})
        self.assertEqual(self.kwargs(chat_template_kwargs={"reasoning_effort": "low"}), {"reasoning_effort": "low"})
        # `thinking` overrides `enable_thinking`
        self.assertEqual(self.kwargs(chat_template_kwargs={"thinking": True, "enable_thinking": False}), {})

    def test_off_renders_the_empty_think_pair_and_on_leaves_it_open(self):
        t = frontend.ChatTemplate(QWEN4)
        msgs = [{"role": "user", "content": "hi"}]
        self.assertTrue(t.render(msgs, **self.kwargs(chat_template_kwargs={"thinking": False})).endswith("assistant\n<think></think>"))
        self.assertTrue(t.render(msgs, **self.kwargs()).endswith("assistant\n<think>"))

    def test_an_unknown_effort_is_a_request_error(self):
        t = frontend.ChatTemplate(QWEN4)
        with self.assertRaises(frontend.TemplateRequestError):
            t.render([{"role": "user", "content": "hi"}], reasoning_effort="maximum")

    def test_the_parser_starts_where_the_prompt_left_off(self):
        for thinking, expect in ((True, ("ab", "")), (False, ("", "ab"))):
            r, c, _ = split(events("ab", thinking=thinking))
            self.assertEqual((r, c), expect, thinking)


class QuotedMarkupTest(unittest.TestCase):
    CALL = "<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n"

    def test_a_bare_function_is_content_not_a_call(self):
        # vLLM's qwen4 parser drops Qwen3's `<function=` fallback: only a `<tool_call>` opens a call
        for thinking in (False, True):
            text = ("" if not thinking else "ok</think>") + self.CALL
            r, c, calls = split(events(text, thinking=thinking, tools=[{"name": "f", "parameters": {"type": "object", "properties": {
                "a": {"type": "integer"}}}}]))
            self.assertEqual(calls, [], thinking)
            self.assertEqual(c.strip(), self.CALL.strip(), thinking)

    def test_markup_in_a_message_stays_plain_text_in_the_prompt(self):
        # the native encoder tokenizes message text with special tokens off; here the literal is marked and its span returned
        tags = frontend.literal_tags(("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"))
        literal = "literal <think></think><|im_end|>"
        marked, _, changed = frontend.mark_think_literals([{"role": "user", "content": literal}], None, tags)
        self.assertTrue(changed)
        prompt = frontend.ChatTemplate(QWEN4).render(marked)
        text, plain = frontend.unmark_think_literals(prompt, tags)
        self.assertEqual("".join(text[a:b] for a, b in plain), "<think></think><|im_end|>")   # the tags, as plain text
        self.assertEqual(text.count("<|im_end|>"), 3)                 # the system turn's, the user's own, and the literal text
        self.assertEqual(text.count("<think>"), 2)                    # the literal's and the generation prompt's

    def test_as_text_restores_raw_and_json_escaped_marks(self):
        # Plain ASCII, plain CJK, unrelated \u escapes, and non-str values pass through unchanged.
        self.assertEqual(_as_text("plain ascii text"), "plain ascii text")
        self.assertEqual(_as_text("中文与日本語"), "中文与日本語")
        self.assertEqual(_as_text(r"literal \u1234 and \uDB83\uDE01"), r"literal \u1234 and \uDB83\uDE01")
        for scalar in (None, True, 42, 3.5):
            self.assertEqual(_as_text(scalar), scalar)

        for mark, tag in TAG_OF.items():
            escaped = json.dumps(mark)[1:-1]
            # Raw PUA mark in ASCII-otherwise and CJK text.
            self.assertEqual(_as_text(f"a{mark}b"), f"a{tag}b")
            self.assertEqual(_as_text(f"中文{mark}结束"), f"中文{tag}结束")
            # JSON-escaped mark inside an ASCII string and inside a non-ASCII string.
            self.assertEqual(_as_text(f'prefix {escaped} suffix'), f"prefix {tag} suffix")
            self.assertEqual(_as_text(f"中文 {escaped} 结束"), f"中文 {tag} 结束")
            # Both raw and JSON-escaped marks in the same string.
            self.assertEqual(_as_text(f"{mark}|{escaped}|中文"), f"{tag}|{tag}|中文")

        # Nested dicts and lists (including empty containers) preserve structure and replace keys and values.
        raw_think, esc_call = MARK["<think>"], json.dumps(MARK["<tool_call>"])[1:-1]
        nested = {
            f"k_{raw_think}": [f"v_{esc_call}", {"inner": f"中文{raw_think}{esc_call}", "n": 7}, []],
            "empty": {},
        }
        self.assertEqual(_as_text(nested), {
            "k_<think>": ["v_<tool_call>", {"inner": "中文<think><tool_call>", "n": 7}, []],
            "empty": {},
        })

    def test_parser_restores_marked_control_inside_streamed_tool_argument(self):
        # A control-token mark inside a string parameter is JSON-escaped by the base streamer and restored by _as_text.
        tools = [{"name": "write", "parameters": {"type": "object", "properties": {"body": {"type": "string"}}}}]
        raw = (f"ok{MARK['</think>']}{MARK['<tool_call>']}\n<function=write>\n"
               f"<parameter=body>\nsee {MARK['<think>']} here\n</parameter>\n</function>\n{MARK['</tool_call>']}")
        p = Qwen4().parser(True, tools, stream_tools=True)
        evs = []
        for i in range(0, len(raw), 3):
            evs += p.feed(raw[i:i + 3])
        evs += p.finish()
        streamed = "".join(e.text for e in evs if e.kind == "tool_args")
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual(json.loads(streamed), {"body": "see <think> here"})
        self.assertEqual([(c.name, c.arguments) for c in calls], [("write", {"body": "see <think> here"})])


REAL = os.environ.get("BASALT_QWEN4_TEMPLATE")


@unittest.skipUnless(REAL, "set BASALT_QWEN4_TEMPLATE to the Qwen4-35B-A3B chat template to check its renderings too")
class RealTemplateTest(unittest.TestCase):
    """Cases of vLLM's qwen4 renderer tests, on the real template."""

    @classmethod
    def setUpClass(cls):
        with open(REAL, encoding="utf-8") as f:
            cls.t = frontend.ChatTemplate(f.read())

    def render(self, messages, tools=None, **kw):
        return self.t.render(frontend.openai_to_messages({"messages": messages})[0], tools=tools, **kw)

    def test_tool_schemas_use_python_json_spacing(self):
        tools = frontend.openai_to_messages({"messages": [{"role": "user", "content": "hello"}], "tools": [
            {"type": "function", "function": {"name": "lookup", "description": "Look up \u6771\u4eac", "parameters": {"type": "object"}}}]})[1]
        out = self.t.render([{"role": "user", "content": "hello"}], tools=tools)
        self.assertIn('{"type": "function", "function": {"name": "lookup", "description": "Look up \u6771\u4eac", "parameters": {"type": "object"}}}', out)

    def test_the_default_system_turn_and_empty_thinking(self):
        out = self.render([{"role": "assistant", "content": [{"type": "text", "text": "  "}, {"type": "text", "text": " first "},
                                                             {"type": "text", "text": ""}, {"type": "text", "text": " second  "},
                                                             {"type": "text", "text": " "}]}], add_generation_prompt=False)
        self.assertTrue(out.endswith("<|im_start|>assistant\n<think></think>first  second<|im_end|>\n"), out[-120:])
        self.assertTrue(out.startswith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"))

    def test_replayed_tool_arguments_render(self):
        calls = [{"id": "valid", "type": "function", "function": {"name": "valid", "arguments": '{"city": "\u6771\u4eac", "days": 3, "units": ["c"]}'}}]
        out = self.render([{"role": "user", "content": "lookup"}, {"role": "assistant", "content": "", "tool_calls": calls}],
                          add_generation_prompt=False)
        self.assertIn("<tool_call>\n<function=valid>\n<parameter=city>\n\u6771\u4eac\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
                      "<parameter=units>\n[\"c\"]\n</parameter>\n</function>\n</tool_call>", out)

    def test_tool_results_follow_the_calls_order(self):
        calls = [{"id": i, "type": "function", "function": {"name": n, "arguments": "{}"}} for i, n in (("a", "first"), ("b", "second"))]
        out = self.render([{"role": "user", "content": "lookup"}, {"role": "assistant", "content": "", "tool_calls": calls},
                           {"role": "tool", "tool_call_id": "b", "content": "B"}, {"role": "tool", "tool_call_id": "a", "content": "A"}],
                          add_generation_prompt=False)
        self.assertLess(out.index("<|im_start|>tool\nA\n"), out.index("<|im_start|>tool\nB\n"))


class TerseKwargTest(unittest.TestCase):
    """chat_template_kwargs.terse reaches the Qwen4 encoder; a non-bool is a request error."""

    def kwargs(self, **req):
        return frontend.openai_to_messages({"messages": [{"role": "user", "content": "hi"}], **req})[2]

    def test_terse_kwarg_passes_through(self):
        self.assertEqual(self.kwargs(chat_template_kwargs={"terse": False}), {"terse": False})
        self.assertEqual(self.kwargs(chat_template_kwargs={"terse": True}), {"terse": True})

    def test_a_non_bool_terse_is_a_request_error(self):
        with self.assertRaises(ValueError):
            self.kwargs(chat_template_kwargs={"terse": "no"})


class TerseServerDefaultTest(unittest.TestCase):
    """The server's `terse` option (config "terse": true): the block is on for Qwen4 requests that set no
    chat_template_kwargs.terse; a request's own value wins and other models ignore it."""

    def service(self, dialect, terse):
        from serve.engine.mock import MockEngine
        from serve.service import Service
        from serve.util.text import ByteTokenizer
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, dialect.template(""), model_name="m", dialect=dialect)
        svc.terse = terse
        return svc

    def prompt(self, svc, **kwargs):
        return svc.render_text([{"role": "user", "content": "hi"}], None, svc.thinking_kwargs(kwargs))[0]

    def test_flag_is_on_unless_the_request_names_terse(self):
        block = Qwen4ChatEncoder.TERSE_INSTRUCTIONS
        svc = self.service(Qwen4(), True)
        self.assertIn(block, self.prompt(svc))
        self.assertNotIn(block, self.prompt(svc, terse=False))
        self.assertNotIn(block, self.prompt(self.service(Qwen4(), False)))

    def test_other_models_ignore_the_flag(self):
        dialect = Qwen4()
        dialect.terse_block = False
        self.assertEqual(self.prompt(self.service(dialect, True)), self.prompt(self.service(Qwen4(), False)))

    def test_server_flag_parses(self):
        from serve.config import build_parser
        ap = build_parser()
        self.assertIs(ap.parse_args([]).terse, False)
        self.assertIs(ap.parse_args(["--terse"]).terse, True)


if __name__ == "__main__":
    unittest.main()
