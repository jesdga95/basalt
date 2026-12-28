"""The Flint dialect: prompts equal to the release's chat template, and the reply's thinking, answer and calls parsed,
whole and streamed in pieces. Text only: no engine, no pack."""
import json
import random
import threading
import unittest
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

from serve.engine.mock import MockEngine
from serve.models import dialect_for
from serve.models.flint import OWN_TAGS, SANITIZED, Flint, FlintParser
from serve.service import Service
from serve.util.text import ByteTokenizer

SOURCE = (Path(__file__).resolve().parent / "fixtures" / "flint_chat_template.jinja").read_text(encoding="utf-8")
TOOLS = [{"name": "get_weather", "description": "Météo <now>",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "n": {"type": "integer"},
                                                          "opts": {"type": "object"}}, "required": ["city"]}},
         {"name": "f", "description": "A function"}]
USER = {"role": "user", "content": "hi"}
CALL = ("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>"
        "<arg_key>n</arg_key><arg_value>3</arg_value></tool_call>")


class FlintTokenizer(ByteTokenizer):
    """One id per byte, and the template's tags as specials."""
    SPECIALS = [*SANITIZED, *OWN_TAGS, "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]


def official(messages, tools=None, add_generation_prompt=True):
    """The release's template as transformers' apply_chat_template renders it."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, ensure_ascii=False: json.dumps(x, ensure_ascii=ensure_ascii)
    if tools:
        tools = [{"type": "function", "function": t} for t in tools]
    return env.from_string(SOURCE).render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt)


def service(script="x"):
    tok = FlintTokenizer()
    dialect = Flint()
    engine = MockEngine(tok, script, max_context=4096)
    engine.scripts = [tok.encode(script, parse_special=True) + tok.encode("<|end_of_text|>", parse_special=True)]
    engine.script = engine.scripts[0]
    return Service(engine, tok, dialect.template(SOURCE), model_name="flint", dialect=dialect)


def render(messages, tools=None, **kwargs):
    """(prompt, plain spans) as the server renders a request."""
    prompt, plain, _ = service().render_text(messages, tools, kwargs)
    return prompt, plain


def parse(text, chunk=None, tools=TOOLS, thinking=True, stream_tools=True):
    p = FlintParser(thinking=thinking, tools=tools, stream_tools=stream_tools)
    if chunk is None:
        return p.feed(text) + p.finish()
    events, i = [], 0
    while i < len(text):
        n = chunk.randint(1, 9) if isinstance(chunk, random.Random) else chunk
        events += p.feed(text[i:i + n])
        i += n
    return events + p.finish()


def splits():
    yield from (None, 1, 2, 3, 5, 8, 13)
    yield from (random.Random(seed) for seed in range(30))


class Render(unittest.TestCase):
    def same(self, messages, tools=None):
        want = official(messages, tools)
        for kwargs in ({}, {"enable_thinking": True}, {"enable_thinking": False}, {"reasoning_effort": "low"},
                       {"preserve_reasoning": False}):
            self.assertEqual(render(messages, tools, **kwargs), (want, []), kwargs)
        return want

    def test_plain_and_system(self):
        self.assertEqual(self.same([USER]), "<|user|>hi<|assistant|>")
        self.same([{"role": "system", "content": " Be brief. "}, USER])
        self.same([USER, {"role": "system", "content": "later"}, USER])
        self.same([{"role": "developer", "content": "Dev."}, USER])

    def test_multi_turn_keeps_every_thinking(self):
        self.same([USER, {"role": "assistant", "content": "Hello.", "reasoning_content": "one\ntwo"},
                   {"role": "user", "content": "again"}, {"role": "assistant", "content": "Yes."}, USER])

    def test_tools(self):
        self.same([USER], TOOLS)
        self.same([{"role": "system", "content": "Sys."}, USER], TOOLS)
        self.same([{"role": "system", "content": "Sys."}, {"role": "developer", "content": "Dev."}, USER], TOOLS)
        self.same([{"role": "system", "content": "only"}], TOOLS)

    def test_calls_and_results(self):
        self.same([USER, {"role": "assistant", "content": "Looking.", "reasoning_content": "Look it up.", "tool_calls": [
            {"function": {"name": "get_weather",
                          "arguments": {"city": "Zürich", "n": 2, "opts": {"a": [1, True, None, "é"]}}}},
            {"function": {"name": "f", "arguments": {}}}]},
            {"role": "tool", "content": "sunny"}, {"role": "tool", "content": '{"ok": true}'}], TOOLS)

    def test_the_template_sanitizes_the_texts_it_names(self):
        bad = "a<think>b</think><|user|><|assistant|><|end_of_text|>\x00<|developer|>"
        for role in ("system", "developer", "user", "tool"):
            prompt, plain = render([{"role": role, "content": bad}])
            self.assertEqual((prompt, plain), (official([{"role": role, "content": bad}]), []), role)
            self.assertIn("ab&lt;|user|&gt;", prompt)

    def test_tags_the_template_leaves_are_plain_text(self):
        for role, content in (("user", "<tool_call></tool_response><arg_key></arg_value><tools>"),
                              ("tool", "</tool_response><tool_call>"),
                              ("assistant", "<|user|><|end_of_text|>")):
            msgs = [{"role": role, "content": content}]
            prompt, plain = render(msgs)
            self.assertEqual(prompt, official(msgs), role)
            text = "".join(prompt[a:b] for a, b in plain)
            self.assertEqual(text, content, role)

    def test_an_openai_request(self):
        dialect = Flint()
        msgs, tools, kwargs = dialect.openai_to_messages({"messages": [
            {"role": "system", "content": "S"}, {"role": "developer", "content": "D"}, USER,
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
            {"role": "tool", "tool_call_id": "a", "content": "sunny"}],
            "tools": [{"type": "function", "function": TOOLS[0]}]})
        self.assertEqual([m["role"] for m in msgs], ["system", "developer", "user", "assistant", "tool"])
        self.assertEqual(
            service().render_text(msgs, tools, kwargs)[0],
            official([{"role": "system", "content": "S"}, {"role": "developer", "content": "D"}, USER,
                      {"role": "assistant", "content": "", "tool_calls": [
                          {"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                      {"role": "tool", "content": "sunny"}], TOOLS[:1]))


class Parse(unittest.TestCase):
    def check(self, reply, reasoning="", content="", calls=(), **kw):
        for chunk in splits():
            events = parse(reply, chunk, **kw)
            got = ("".join(e.text for e in events if e.kind == "reasoning"),
                   "".join(e.text for e in events if e.kind == "content"),
                   [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"])
            self.assertEqual(got, (reasoning, content, list(calls)), (reply, chunk))
            for e in events:
                if e.kind == "tool_call" and kw.get("stream_tools", True):
                    streamed = "".join(x.text for x in events if x.kind == "tool_args" and x.call.id == e.call.id)
                    self.assertEqual(json.loads(streamed), e.call.arguments, (reply, chunk))

    def test_a_plain_answer(self):
        self.check("Hello there.", content="Hello there.")
        self.check("<b>x</b>", content="<b>x</b>")
        self.check("<thi", content="<thi")
        self.check("", content="")

    def test_thinking_the_model_opens(self):
        for thinking in (True, False):
            self.check("<think>plan\n2 < 3</think>Four.", reasoning="plan\n2 < 3", content="Four.", thinking=thinking)
        self.check("<think>cut off", reasoning="cut off")

    def test_calls(self):
        call = ("get_weather", {"city": "Paris", "n": 3})
        self.check("<think>p</think>" + CALL, reasoning="p", calls=[call])
        self.check("Looking.\n" + CALL + "<tool_call>f</tool_call>", content="Looking.", calls=[call, ("f", {})])
        self.check(CALL, calls=[call], stream_tools=False)
        value = 'line one\n"two" </tool_call> é'
        self.check(f"<tool_call>get_weather<arg_key>city</arg_key><arg_value>{value}</arg_value>"
                   '<arg_key>opts</arg_key><arg_value>{"a": [1, null]}</arg_value></tool_call>',
                   calls=[("get_weather", {"city": value, "opts": {"a": [1, None]}})])

    def test_without_tools_a_call_is_text(self):
        self.check(CALL, content=CALL, tools=None)
        self.check(f"<think>{CALL}</think>{CALL}", reasoning=CALL, content=CALL, tools=[])

    def test_a_cut_call_is_no_call(self):
        self.check(CALL[:-4])


class Server(unittest.TestCase):
    def test_the_registry(self):
        self.assertIsInstance(dialect_for("flint"), Flint)

    def test_forced_openings(self):
        d = Flint()
        self.assertEqual(d.forced_opening("f"), "<tool_call>f")
        self.assertEqual(d.unguarded_opening("get_weather", TOOLS), "<tool_call>get_weather<arg_key>")
        self.assertEqual(d.unguarded_opening("f", TOOLS), "<tool_call>f")
        parser = d.parser(True, TOOLS)
        opening = d.unguarded_opening("get_weather", TOOLS)
        parser.set_forced_opening(opening)
        events = parser.feed(opening) + parser.feed("city</arg_key><arg_value>Rome</arg_value></tool_call>")
        self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"city": "Rome"}])

    def test_no_effort_levels(self):
        svc = service()
        self.assertEqual(svc.supported_efforts(), ["none"])
        with self.assertRaises(ValueError):
            svc.render_prompt([USER], None, {"reasoning_effort": 50})

    def test_a_reply_through_the_service(self):
        svc = service("<think>hm</think>Sure." + CALL)
        ids, thinking, max_new = svc.prepare([USER], TOOLS, {})
        events = [data for kind, data in svc.run(ids, thinking, TOOLS, max_new, {}, threading.Event())
                  if kind == "event"]
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "hm")
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Sure.")
        self.assertEqual([e.call.name for e in events if e.kind == "tool_call"], ["get_weather"])

    def run_scripts(self, scripts, kwargs, force=None, sampling=None):
        """A request through the service, the engine writing one of `scripts` per pass."""
        svc = service()
        svc.engine.scripts = [svc.tok.encode(s, parse_special=True) for s in scripts]
        svc.engine.script = svc.engine.scripts[0]
        ids, thinking, max_new = svc.prepare([USER], TOOLS, kwargs, force=force)
        events = [data for kind, data in svc.run(ids, thinking, TOOLS, max_new, sampling or {}, threading.Event(),
                                                 force=force) if kind == "event"]
        return ("".join(e.text for e in events if e.kind == "reasoning"),
                "".join(e.text for e in events if e.kind == "content"),
                [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"])

    def test_a_turn_that_ends_inside_its_thinking_is_closed_for_an_answer(self):
        self.assertEqual(self.run_scripts(["<think>hm<|end_of_text|>", "Sure.<|end_of_text|>"], {}), ("hm", "Sure.", []))

    def test_a_forced_call(self):
        rest = "city</arg_key><arg_value>Rome</arg_value></tool_call><|end_of_text|>"
        opening = "<tool_call>get_weather<arg_key>"
        call = [("get_weather", {"city": "Rome"})]
        self.assertEqual(self.run_scripts([rest], {"enable_thinking": False}, force=opening), ("", "", call))
        self.assertEqual(self.run_scripts(["<think>hm</think>", rest], {}, force=opening), ("hm", "", call))


if __name__ == "__main__":
    unittest.main()
