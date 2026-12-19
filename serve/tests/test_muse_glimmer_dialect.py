import json
import random
import unittest
from pathlib import Path

from serve.frontend import openai_to_messages
from serve.models import dialect_for
from serve.models.muse_glimmer import (
    EOM, EOS, EOT, MARKED, MSG, OWN_MARKS, START,
    MuseGlimmer, MuseGlimmerParser,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "serve" / "tests" / "fixtures" / "muse_glimmer_chat_template.jinja"
ADAPTER = ROOT / "src" / "models" / "muse_glimmer" / "adapter.cpp"

PARAM_CLOSE = "</atem:parameter>"
INVOKE_CLOSE = "</atem:invoke>"
CALLS_CLOSE = "</atem:function_calls>"


def param(name, value):
    return f'<atem:parameter name="{name}">{value}{PARAM_CLOSE}\n'


def invoke(name, params=""):
    return f'<atem:invoke name="{name}">\n{params}{INVOKE_CLOSE}\n'


def call_message(inner, recipient="get_weather", end=EOM):
    return f" to={recipient}{MSG}<atem:function_calls>\n{inner}{CALLS_CLOSE}{end}"


def _tool(name, props, required=()):
    return {"type": "function", "function": {"name": name, "description": "test tool",
            "parameters": {"type": "object", "properties": props, "required": list(required)}}}


TOOLS = [
    _tool("get_weather", {
        "city": {"type": "string"},
        "days": {"type": "integer"},
        "ratio": {"type": "number"},
        "flag": {"type": "boolean"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "cfg": {"type": "object", "properties": {"a": {"type": "string"}}},
        "maybe": {"type": ["string", "null"]},
        "any": {},
    }, required=["city"]),
    _tool("ping", {}),
    _tool("f", {"s": {"type": "string"}, "n": {"type": "integer"}}),
]


def parse(text, tools=TOOLS, by_id=False, chunk=None, stream_tools=True):
    p = MuseGlimmerParser(thinking=True, tools=tools, by_id=by_id, stream_tools=stream_tools)
    events = []
    if chunk:
        for i in range(0, len(text), chunk):
            events += p.feed(text[i:i + chunk])
    else:
        events = p.feed(text)
    events += p.finish()
    reasoning = "".join(e.text for e in events if e.kind == "reasoning")
    content = "".join(e.text for e in events if e.kind == "content")
    calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
    streamed, order = {}, []
    for e in events:
        if e.kind == "tool_start":
            streamed[e.call.id] = ""
            order.append(e.call.id)
        elif e.kind == "tool_args":
            streamed[e.call.id] += e.text
    return reasoning, content, calls, [streamed[i] for i in order]


def mark(text):
    for tok in (START, MSG, EOM, EOT, EOS):
        text = text.replace(tok, OWN_MARKS[tok])
    return text


class StreamingParity(unittest.TestCase):
    def all_splits(self, text, want, tools=TOOLS, by_id=False):
        n = len(text)
        plans = [[], list(range(1, n))] + [[i] for i in range(1, n)]
        plans += [sorted(random.Random(s).sample(range(1, n), min(6, n - 1))) for s in range(20)]
        for cuts in plans:
            pieces, last = [], 0
            for c in cuts + [n]:
                pieces.append(text[last:c])
                last = c
            p = MuseGlimmerParser(thinking=True, tools=tools, by_id=by_id)
            events = []
            for piece in pieces:
                events += p.feed(piece)
            events += p.finish()
            got = ("".join(e.text for e in events if e.kind == "reasoning"),
                   "".join(e.text for e in events if e.kind == "content"),
                   [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"])
            self.assertEqual(got, want, cuts[:10])
            streamed, order = {}, []
            for e in events:
                if e.kind == "tool_start":
                    streamed[e.call.id] = ""
                    order.append(e.call.id)
                elif e.kind == "tool_args":
                    streamed[e.call.id] += e.text
            for args, (_, arguments) in zip([streamed[i] for i in order], got[2]):
                self.assertEqual(json.loads(args), arguments, cuts[:10])

    def test_reasoning_then_answer(self):
        text = " to=self<|message|>thinking hard" + EOM + "<|start|>assistant to=user<|message|>Hello"
        self.all_splits(text, ("thinking hard", "Hello", []))

    def test_reasoning_then_answer_marked(self):
        text = mark(" to=self<|message|>thinking hard" + EOM + "<|start|>assistant to=user<|message|>Hello")
        self.all_splits(text, ("thinking hard", "Hello", []), by_id=True)

    def test_commentary_is_content(self):
        text = " to=commentary<|message|>working on it" + EOM + "<|start|>assistant to=user<|message|>done"
        self.all_splits(text, ("", "working on itdone", []))

    def test_single_call(self):
        text = call_message(invoke("get_weather", param("city", "Paris") + param("days", "3")))
        self.all_splits(text, ("", "", [("get_weather", {"city": "Paris", "days": 3})]))

    def test_single_call_marked(self):
        text = mark(call_message(invoke("get_weather", param("city", "Paris") + param("days", "3"))))
        self.all_splits(text, ("", "", [("get_weather", {"city": "Paris", "days": 3})]), by_id=True)

    def test_reasoning_then_call(self):
        text = " to=self<|message|>hmm" + EOM + "<|start|>" + call_message(invoke("get_weather", param("city", "Paris")))
        self.all_splits(text, ("hmm", "", [("get_weather", {"city": "Paris"})]))

    def test_call_then_start_without_eom(self):
        text = call_message(invoke("get_weather", param("city", "Paris")), end="") + "<|start|>assistant to=user<|message|>hi"
        self.all_splits(text, ("", "hi", [("get_weather", {"city": "Paris"})]))

    def test_partial_control_prefix_is_not_emitted_early(self):
        p = MuseGlimmerParser(thinking=True, tools=TOOLS, by_id=False)
        events = p.feed(" to=user<|message|>hello<|eo")
        self.assertEqual([(e.kind, e.text) for e in events], [("content", "hello")])
        self.assertEqual(p.feed("m|>"), [])
        p2 = MuseGlimmerParser(thinking=True, tools=TOOLS, by_id=False)
        self.assertEqual([(e.kind, e.text) for e in p2.feed(" to=user<|message|>hello<|e")], [("content", "hello")])
        self.assertEqual("".join(e.text for e in p2.finish()), "<|e")

    def test_empty_feed_and_finish(self):
        p = MuseGlimmerParser(thinking=True, tools=TOOLS, by_id=False)
        self.assertEqual(p.feed("") + p.finish(), [])

    def test_stray_eot_stripped_and_incomplete_header_dropped(self):
        _, content, _, _ = parse(" to=user<|message|>Hello" + EOT)
        self.assertEqual(content, "Hello")
        _, content_m, _, _ = parse(mark(" to=user<|message|>Hello" + EOT), by_id=True)
        self.assertEqual(content_m, "Hello")
        p = MuseGlimmerParser(thinking=True, tools=TOOLS, by_id=False)
        p.feed(" to=self")
        self.assertEqual(p.finish(), [])
        p2 = MuseGlimmerParser(thinking=True, tools=TOOLS, by_id=False)
        p2.feed(START)
        self.assertEqual(p2.finish(), [])

    def test_invoke_markup_in_user_text_and_reasoning_is_not_a_call(self):
        text = " to=user<|message|>use " + invoke("get_weather", param("city", "Paris")) + "like this"
        _, content, calls, _ = parse(text)
        self.assertEqual(calls, [])
        self.assertIn("<atem:invoke", content)
        text2 = " to=self<|message|>example: " + invoke("get_weather", param("city", "Paris")) + EOM + "<|start|>assistant to=user<|message|>ok"
        reasoning, content2, calls2, _ = parse(text2)
        self.assertEqual((calls2, content2), ([], "ok"))
        self.assertIn("<atem:invoke", reasoning)


class ToolCalls(unittest.TestCase):
    def test_typed_arguments(self):
        text = call_message(invoke("get_weather",
            param("city", "Paris") + param("days", "3") + param("ratio", "1.5") + param("flag", "true")
            + param("tags", '["a", "b"]') + param("cfg", '{"a": "x"}') + param("maybe", "null")
            + param("any", "123")))
        _, _, calls, _ = parse(text)
        self.assertEqual(calls, [("get_weather", {"city": "Paris", "days": 3, "ratio": 1.5, "flag": True,
            "tags": ["a", "b"], "cfg": {"a": "x"}, "maybe": None, "any": 123})])

    def test_string_argument_keeps_json_looking_text_and_whitespace(self):
        text = call_message(invoke("get_weather", param("city", "123") + param("days", "3")))
        self.assertEqual(parse(text)[2], [("get_weather", {"city": "123", "days": 3})])
        value = "  line1\n  line2  "
        self.assertEqual(parse(call_message(invoke("get_weather", param("city", value))))[2],
                         [("get_weather", {"city": value})])

    def test_empty_invoke_and_containers(self):
        self.assertEqual(parse(call_message(invoke("ping")))[2], [("ping", {})])
        text = call_message(invoke("get_weather", param("city", "") + param("tags", "[]") + param("cfg", "{}")))
        self.assertEqual(parse(text)[2], [("get_weather", {"city": "", "tags": [], "cfg": {}})])

    def test_parallel_calls_in_one_block_and_separate_messages(self):
        t1 = call_message(invoke("get_weather", param("city", "Paris")) + invoke("ping"))
        self.assertEqual(parse(t1)[2], [("get_weather", {"city": "Paris"}), ("ping", {})])
        t2 = call_message(invoke("get_weather", param("city", "Paris"))) + "<|start|>" + call_message(invoke("ping"), recipient="ping")
        self.assertEqual(parse(t2)[2], [("get_weather", {"city": "Paris"}), ("ping", {})])
        self.assertEqual(parse(t2, chunk=1)[2], [("get_weather", {"city": "Paris"}), ("ping", {})])

    def test_attribute_html_entities_unescaped_body_preserved(self):
        text = call_message(invoke("get&amp;weather", param("city&amp;name", "a &amp; b")))
        _, _, calls, _ = parse(text)
        self.assertEqual(calls, [("get&weather", {"city&name": "a &amp; b"})])

    def test_tool_event_order_and_stream_tools_false(self):
        p = MuseGlimmerParser(thinking=True, tools=TOOLS, by_id=False)
        events = p.feed(call_message(invoke("get_weather", param("city", "Paris")))) + p.finish()
        self.assertEqual([e.kind for e in events], ["tool_start", "tool_args", "tool_call"])
        self.assertEqual(json.loads(events[1].text), {"city": "Paris"})
        self.assertEqual(events[0].call.id, events[2].call.id)
        p2 = MuseGlimmerParser(thinking=True, tools=TOOLS, by_id=False, stream_tools=False)
        events2 = p2.feed(call_message(invoke("get_weather", param("city", "Paris")))) + p2.finish()
        self.assertEqual([(e.kind, e.call.name) for e in events2], [("tool_call", "get_weather")])


class DialectSurface(unittest.TestCase):
    def test_dialect_for_and_metadata(self):
        d = dialect_for("muse_glimmer")
        self.assertIsInstance(d, MuseGlimmer)
        self.assertIsInstance(dialect_for("muse-glimmer"), MuseGlimmer)
        self.assertEqual(d.name, "muse_glimmer")
        self.assertEqual(d.stop_texts, (EOT, EOS))
        self.assertEqual(d.marked_controls, MARKED)
        self.assertEqual(d.reasoning_close, EOM)
        self.assertEqual(d.answer_lead, START + "assistant to=user" + MSG)

    def test_effort_levels_and_template_kwargs(self):
        d = MuseGlimmer()
        self.assertEqual([d.effort_level(x) for x in ("low", "medium", "high", "xhigh", "max")],
                         ["low", "medium", "high", "xhigh", "xhigh"])
        self.assertEqual(d.effort_level("bogus"), "low")
        with self.assertRaises(ValueError):
            d.effort_level(3)
        self.assertEqual(d.template_kwargs({"enable_thinking": False, "preserve_reasoning": True, "x": 1}),
                         {"x": 1, "bos_token": "<|begin_of_text|>", "reasoning_effort": "low"})

    def test_forced_opening_and_literal_tags(self):
        d = MuseGlimmer()
        self.assertEqual(d.forced_opening(None), START + "assistant to=")
        self.assertEqual(d.nothink_force(d.forced_opening(None)), " to=")
        text = d.nothink_force(d.forced_opening("get_weather")) + param("city", "Paris") + INVOKE_CLOSE + "\n" + CALLS_CLOSE + EOM
        self.assertEqual(parse(text)[2], [("get_weather", {"city": "Paris"})])
        text2 = d.nothink_force(d.forced_opening(None)) + "get_weather" + MSG + "<atem:function_calls>\n" + invoke("get_weather", param("city", "Paris")) + EOM
        self.assertEqual(parse(text2)[2], [("get_weather", {"city": "Paris"})])
        after_think = " to=self" + MSG + "plan" + EOM + d.forced_opening("get_weather") + param("city", "Paris") + INVOKE_CLOSE + "\n" + CALLS_CLOSE + EOT
        r3, c3, calls3, _ = parse(after_think)
        self.assertEqual((r3, c3, calls3), ("plan", "", [("get_weather", {"city": "Paris"})]))
        self.assertEqual(parse('{"a":1}')[1], '{"a":1}')
        self.assertEqual(parse(" to=user")[1], "")
        tags = d.literal_tags(["<|start|>"])
        for tok, mark_char in OWN_MARKS.items():
            self.assertEqual(tags[tok], mark_char)


class AdapterParity(unittest.TestCase):
    def test_adapter_forms_match_template_and_parser(self):
        text = ADAPTER.read_text(encoding="utf-8")
        for name, value in (
            ("call_open", "<|message|><atem:function_calls>\\n"),
            ("fn_open", '<atem:invoke name="'),
            ("fn_mid", '">\\n'),
            ("param_open", '<atem:parameter name="'),
            ("param_mid_text", '">'),
            ("param_mid_value", '">'),
            ("param_close", PARAM_CLOSE + "\\n"),
            ("text_end", PARAM_CLOSE),
            ("fn_close", INVOKE_CLOSE + "\\n"),
            ("fn_close_empty", INVOKE_CLOSE + "\\n"),
            ("call_close", CALLS_CLOSE),
            ("next_call_open", "<|eom|><|start|>assistant to="),
            ("trigger", "<|message|><atem:function_calls>"),
            ("header", START),
            ("msg_open", MSG),
            ("think_close", EOM),
        ):
            cpp = value.replace('"', '\\"')
            self.assertIn(f'f.{name} = "{cpp}";', text, name)
        self.assertIn("f.recipient_named_call = true;", text)


class Render(unittest.TestCase):
    def setUp(self):
        self.dialect = MuseGlimmer()
        self.renderer = self.dialect.template(FIXTURE.read_text(encoding="utf-8"))

    def render(self, messages, **kw):
        return self.renderer.render(messages, add_generation_prompt=True, **kw)

    def test_simple_and_reasoning_round_trip(self):
        out = self.render([{"role": "user", "content": "hi"}])
        self.assertTrue(out.startswith("<|start|>system<|message|>"))
        self.assertTrue(out.endswith("<|start|>user<|message|>hi<|eot|><|start|>assistant"))
        out2 = self.render([{"role": "user", "content": "q"},
                            {"role": "assistant", "content": "done", "reasoning_content": "hmm"}])
        self.assertIn("<|start|>assistant to=self<|message|>hmm" + EOM, out2)
        self.assertIn("<|start|>assistant to=user<|message|>done<|eot|>", out2)

    def test_tool_results_by_id_positional_and_unmatched_fallback(self):
        out = self.render([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}},
                {"id": "c2", "type": "function", "function": {"name": "ping", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "pong"},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"}], tools=TOOLS)
        self.assertIn('<|start|>tool ping<|message|><tool_output name="ping">\npong', out)
        self.assertIn('<|start|>tool get_weather<|message|><tool_output name="get_weather">\nsunny', out)
        out_pos = self.render([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "tool_call_id": "WRONG", "content": "sunny"}])
        self.assertNotIn("tool WRONG", out_pos)
        self.assertIn("<|start|>tool get_weather<|message|>", out_pos)

    def test_openai_request_with_json_string_arguments(self):
        req = {"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather",
                 "arguments": '{"city": "Paris", "days": 3}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"}],
            "tools": TOOLS[:1]}
        messages, tools, _ = openai_to_messages(req)
        out = self.render(messages, tools=tools)
        self.assertIn('<|start|>tool get_weather<|message|><tool_output name="get_weather">\nsunny', out)


if __name__ == "__main__":
    unittest.main()
