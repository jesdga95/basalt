"""Muse Glimmer 1.5's dialect: the template rendered with the dialect's variables, the effort levels, and the reply's
recipient blocks parsed into reasoning, content and Atem tool calls, whole and streamed. Text only: no engine, no pack.
Test cases follow PierpaoloPernici's community port."""
import json
import unittest
from pathlib import Path

from serve.frontend import TemplateRequestError, openai_to_messages
from serve.models import dialect_for
from serve.models.museglimmer import (CALLS, CALLS_END, EOM, EOT, END_TEXT, FRAMING, IMAGE_PAD, M_EOM, M_EOT, M_MESSAGE, M_START, MARK,
                                      MESSAGE, ROLE, START, VIDEO_PAD, GlimmerParser, MuseGlimmer)
from serve.tests.support import merged

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "museglimmer_chat_template.jinja").read_text(encoding="utf-8")
REPLIES = Path(__file__).resolve().parents[2] / "tests" / "data" / "museglimmer" / "replies.json"
WEATHER = [{"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "n": {"type": "integer"}, "opts": {"type": "object"}}, "required": ["city"]}}]


def written(text):
    """`text` as the Detokenizer passes it on when each framing token's spelling in it was the token itself."""
    for tag in FRAMING:
        text = text.replace(tag, MARK[tag])
    return text


def parse(text, chunk=None, tools=None, thinking=True, stream_tools=True):
    return parse_written(written(text), chunk, tools, thinking, stream_tools=stream_tools)


def parse_written(text, chunk=None, tools=None, thinking=True, stream_tools=True):
    p = GlimmerParser(thinking, tools, stream_tools=stream_tools)
    events = []
    if chunk is None:
        events += p.feed(text)
    else:
        for i in range(0, len(text), chunk):
            events += p.feed(text[i:i + chunk])
    return events + p.finish()


class LongValueAccumulation(unittest.TestCase):
    TOOLS = [{"name": "f", "parameters": {"type": "object", "properties": {
        "s": {"type": "string"}, "o": {"type": "object"}}}}]

    def test_values_and_argument_bytes_survive_chunking(self):
        body = 'é 漢 🙂\r\nline\rend "q" \\ </atem:paramX> <|eot|> ' * 3
        value = body + EOM                      # a framing token is spelled out
        head = written(" to=f" + MESSAGE) + CALLS + '<atem:invoke name="f"><atem:parameter name="s">'
        reply = (head + body + MARK[EOM] + '</atem:parameter>'
                 '<atem:parameter name="o">{"k": "🙂é", "n": [1, 2]}</atem:parameter></atem:invoke>'
                 '<atem:invoke name="f"><atem:parameter name="s"></atem:parameter></atem:invoke>'
                 '<atem:invoke name="f"><atem:parameter name="s">ok</atem:parameter></atem:invoke>'
                 + CALLS_END + written(EOT))
        expected = [{"s": value, "o": {"k": "🙂é", "n": [1, 2]}}, {"s": ""}, {"s": "ok"}]
        wire = "".join(json.dumps(a, ensure_ascii=False, separators=(",", ":")) for a in expected)
        for chunk in (None, *range(1, len(reply) + 1)):
            events = parse_written(reply, chunk, self.TOOLS)
            self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], expected, chunk)
            self.assertEqual("".join(e.text for e in events if e.kind == "tool_args").encode(),
                             wire.encode(), chunk)
        for chunk in (None, 1, 3, 7):
            events = parse_written(head + "abc </atem:para", chunk, self.TOOLS)
            self.assertFalse([e for e in events if e.kind == "tool_call"], chunk)
            self.assertEqual("".join(e.text for e in events if e.kind == "tool_args"), '{"s":"abc ', chunk)


class Template(unittest.TestCase):
    def render(self, messages, tools=None, **kwargs):
        d = MuseGlimmer()
        kw = d.template_kwargs({"current_date": "2026-01-02", **kwargs})
        return d.template(TEMPLATE).render(messages, tools=tools, add_generation_prompt=True, **kw)

    def test_effort_levels(self):
        msgs = [{"role": "user", "content": "hi"}]
        text = self.render(msgs)
        self.assertTrue(text.startswith("<|begin_of_text|><|start|>system<|message|>"))
        self.assertIn("<|start|>user<|message|>hi<|eot|><|start|>assistant", text)
        for level, strength in (("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)):
            self.assertIn(f"Reasoning strength: {strength}.", self.render(msgs, reasoning_effort=level), level)
        self.assertIn("Reasoning strength: 512.", text)
        self.assertIn("Reasoning strength: 8.", self.render(msgs, enable_thinking=False))
        with self.assertRaises(TemplateRequestError):
            self.render(msgs, reasoning_effort="none")

    def test_reasoning_and_tool_round(self):
        msgs = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "reasoning_content": "think",
                 "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Paris", "n": 3}}}]},
                {"role": "tool", "content": "sunny", "tool_call_id": "c1"}]
        text = self.render(msgs, tools=WEATHER)
        self.assertIn("<|start|>assistant to=self<|message|>think<|eom|>", text)
        self.assertIn('<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n'
                      '<atem:parameter name="city">Paris</atem:parameter>\n<atem:parameter name="n">3</atem:parameter>\n'
                      '</atem:invoke>\n</atem:function_calls><|eot|>', text)
        self.assertIn('<|start|>tool get_weather<|message|><tool_output name="get_weather">\nsunny\n</tool_output><|eot|>'
                      "<|start|>assistant", text)

    def test_invoke_in_a_string_argument_round_trips_as_text(self):
        tools = [{"name": "write_file", "parameters": {"type": "object", "properties": {"content": {"type": "string"}}}},
                 {"name": "list_files", "parameters": {"type": "object", "properties": {}}}]
        args = {"content": 'Example: <atem:invoke name="list_files"></atem:invoke>\nEnd.'}
        call = {"id": "c1", "function": {"name": "write_file", "arguments": args}}
        msgs = [{"role": "user", "content": "Write the example."},
                {"role": "assistant", "content": "", "tool_calls": [call]}]
        text = MuseGlimmer().template(TEMPLATE).render(msgs, tools=tools, add_generation_prompt=False)
        reply = text.rsplit(START + "assistant", 1)[1]
        for stream in (True, False):
            for chunk in (None, 1):
                for body in (reply, reply.removesuffix(EOT)):
                    events = parse(body, chunk, tools, stream_tools=stream)
                    self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                                     [("write_file", args)])
                cut = reply.split("</atem:parameter>")[0]
                self.assertFalse(any(e.kind == "tool_call" for e in parse(cut, chunk, tools, stream_tools=stream)))

    def test_openai_messages_render_the_tool_round(self):
        body = {"messages": [{"role": "user", "content": "hi"},
                             {"role": "assistant", "content": "",
                              "tool_calls": [{"id": "c1", "type": "function",
                                              "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
                             {"role": "tool", "tool_call_id": "c1", "content": "sunny"}],
                "tools": [{"type": "function", "function": WEATHER[0]}]}
        msgs, tools, kwargs = openai_to_messages(body)
        text = self.render(msgs, tools=tools, **kwargs)
        self.assertIn('<atem:parameter name="city">Paris</atem:parameter>', text)
        self.assertIn('<|start|>tool get_weather<|message|><tool_output name="get_weather">\nsunny\n</tool_output>', text)

    def test_openai_unmatched_tool_result_uses_fallback_name(self):
        body = {"messages": [{"role": "user", "content": "turn on the desk lamp"},
                             {"role": "assistant", "content": "I checked the room state."},
                             {"role": "tool", "tool_call_id": "ctx-1", "content": "light.desk_lamp: off"},
                             {"role": "user", "content": "what about now?"}]}
        msgs, tools, kwargs = openai_to_messages(body)
        text = self.render(msgs, tools=tools, **kwargs)
        self.assertIn("turn on the desk lamp", text)
        self.assertIn("I checked the room state.", text)
        self.assertIn('<|start|>tool tool<|message|><tool_output name="tool">\nlight.desk_lamp: off\n</tool_output>', text)
        self.assertIn("what about now?", text)


class Controls(unittest.TestCase):
    def test_forced_opening_parses_as_a_call(self):
        d = MuseGlimmer()
        opening = d.forced_opening("get_weather")
        self.assertTrue(opening.startswith(" to=get_weather" + MESSAGE + "<atem:function_calls>"))
        events = parse(opening + '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>' + EOT,
                       tools=WEATHER)
        self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "Paris"}))

    def test_registry_and_vision_placeholders(self):
        d = dialect_for("museglimmer")
        self.assertIsInstance(d, MuseGlimmer)
        self.assertEqual((d.image_pad, d.video_pad), (IMAGE_PAD, VIDEO_PAD))
        self.assertEqual(d.stop_texts, (EOT, END_TEXT))


class Parse(unittest.TestCase):
    def test_headerless_text_after_eom_stays_in_the_previous_channel(self):
        plan = " to=self" + MESSAGE + "Plan." + EOM
        answer = START + "assistant to=user" + MESSAGE + "Done." + EOT
        for reply, want in (
            (plan + "More." + EOM + answer, [("reasoning", "Plan.More."), ("content", "Done.")]),
            (" to=user" + MESSAGE + "First." + EOM + "More." + answer, [("content", "First.More.Done.")]),
            (plan + "More." + EOT, [("reasoning", "Plan.More.")]),
            (plan + "More.", [("reasoning", "Plan.More.")]),
            (plan + " to=user" + MESSAGE + "Done.", [("reasoning", "Plan."), ("content", "Done.")]),
            (" to=user" + MESSAGE + "First." + EOM + "More." + EOT, [("content", "First.More.")]),
        ):
            text = written(reply)
            for tools in (None, WEATHER):
                for chunk in (None, 1, 3, 7):
                    self.assertEqual(merged(parse(reply, chunk, tools)), want, (reply, bool(tools), chunk))
                for cut in range(len(text) + 1):
                    parser = GlimmerParser(True, tools)
                    events = parser.feed(text[:cut]) + parser.feed(text[cut:]) + parser.finish()
                    self.assertEqual(merged(events), want, (reply, bool(tools), cut))

    def test_reasoning_then_content(self):
        reply = " to=self" + MESSAGE + "Let me see." + EOM + START + "assistant to=user" + MESSAGE + "Four." + EOT
        for chunk in (None, 1, 2, 5, 11):
            self.assertEqual(merged(parse(reply, chunk)), [("reasoning", "Let me see."), ("content", "Four.")], chunk)

    def test_typed_tool_values_and_chunks(self):
        reply = (" to=get_weather" + MESSAGE + "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                 "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                 "<atem:parameter name=\"n\">3</atem:parameter>\n"
                 "<atem:parameter name=\"opts\">{\"a\": 1}</atem:parameter>\n"
                 "</atem:invoke>\n</atem:function_calls>" + EOT)
        for chunk in (None, 1, 3, 7, 13):
            events = parse(reply, chunk, WEATHER)
            self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "Paris", "n": 3, "opts": {"a": 1}}), chunk)

    def test_an_unfinished_invoke_cannot_take_the_next_calls_arguments(self):
        reply = (" to=get_weather" + MESSAGE + '<atem:function_calls><atem:invoke name="other">'
                 '<atem:invoke name="get_weather"><atem:parameter name="city">Paris</atem:parameter>'
                 '</atem:invoke></atem:function_calls>' + EOT)
        for stream in (True, False):
            for chunk in (None, 1):
                events = parse(reply, chunk, WEATHER, stream_tools=stream)
                calls = [e for e in merged(events) if e[0] == "call"]
                self.assertEqual(calls, [("call", "get_weather", {"city": "Paris"})])

    def test_tool_call_flushed_without_the_turn_end(self):
        reply = (" to=get_weather" + MESSAGE + "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                 "<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>")
        self.assertEqual(merged(parse(reply, tools=WEATHER))[-1], ("call", "get_weather", {"city": "Paris"}))

    def test_a_call_cut_in_the_middle_is_not_text(self):
        whole = ("<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                 "</atem:invoke>\n</atem:function_calls>")
        head = " to=commentary" + MESSAGE + "Looking." + EOM + START + "assistant to=get_weather" + MESSAGE
        for stream_tools in (True, False):
            for end in (0, 10, whole.index("Paris") + 2, whole.index("</atem:invoke>")):
                for chunk in (None, 1, 7):
                    events = parse(head + whole[:end], chunk, WEATHER, stream_tools=stream_tools)
                    self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Looking.",
                                     (stream_tools, end, chunk))
                    self.assertFalse([e for e in events if e.kind == "tool_call"], (stream_tools, end, chunk))
                    if not stream_tools:
                        self.assertFalse([e for e in events if e.kind in ("tool_start", "tool_args")],
                                         (stream_tools, end, chunk))

    def test_streams_tool_start_and_arguments_before_the_message_ends(self):
        parser = GlimmerParser(True, WEATHER)
        events = parser.feed(written(" to=get_weather" + MESSAGE + "<atem:function_calls>\n<atem:invoke name=\"get_weather\">"))
        self.assertEqual(events, [])
        events = parser.feed("<atem:parameter name=\"city\">Par")
        self.assertTrue(any(e.kind == "tool_args" and "Par" in e.text for e in events))

    def test_streamed_arguments_match_for_every_chunking(self):
        reply = (" to=get_weather" + MESSAGE + "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                 "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                 "<atem:parameter name=\"n\">3</atem:parameter>\n"
                 "<atem:parameter name=\"opts\">{\"a\": 1}</atem:parameter>\n"
                 "</atem:invoke>\n</atem:function_calls>" + EOT)
        for chunk in range(1, len(reply) + 1):
            events = parse(reply, chunk, WEATHER)
            streamed = "".join(e.text for e in events if e.kind == "tool_args")
            call = next(e.call for e in events if e.kind == "tool_call")
            self.assertEqual(json.loads(streamed), call.arguments, chunk)
            self.assertEqual(streamed, json.dumps(call.arguments, ensure_ascii=False, separators=(",", ":")), chunk)

    def test_text_after_the_first_parameter_close_leaves_the_call_incomplete(self):
        head = (' to=get_weather' + MESSAGE + CALLS + '<atem:invoke name="get_weather">'
                '<atem:parameter name="city">before</atem:parameter>')
        for tail in ('after</atem:parameter>', ' stray text ', '</atem:parameter>',
                     'after<atem:parameter name="n">3</atem:parameter>'):
            reply = head + tail + '</atem:invoke>' + CALLS_END + EOT
            for stream in (True, False):
                for chunk in (None, *range(1, len(reply) + 1)):
                    events = parse(reply, chunk, WEATHER, stream_tools=stream)
                    self.assertFalse([e for e in events if e.kind in ("tool_call", "content")], (tail, stream, chunk))
                    streamed = "".join(e.text for e in events if e.kind == "tool_args")
                    self.assertEqual(streamed, '{"city":"before"' if stream else "", (tail, stream, chunk))

    def test_bad_parameter_tail_does_not_consume_the_next_message(self):
        block = (' to=get_weather' + MESSAGE + CALLS + '<atem:invoke name="get_weather">'
                 '<atem:parameter name="city">Paris</atem:parameter></atem:invoke>'
                 '<atem:invoke name="get_weather"><atem:parameter name="city">before</atem:parameter>'
                 'after</atem:parameter></atem:invoke>' + CALLS_END)
        for boundary in (EOM + START + "assistant", ""):
            for stream in (True, False):
                for chunk in (None, 1, 7):
                    reply = block + boundary + ' to=user' + MESSAGE + 'Done.' + EOT
                    events = parse(reply, chunk, WEATHER, stream_tools=stream)
                    self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"city": "Paris"}])
                    self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Done.")

    def test_multiple_calls_nullable_and_verbatim_strings(self):
        tools = [{"name": "get_weather", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "maybe": {"type": ["string", "null"]}, "n": {"type": "integer"}}}}]
        reply = (" to=get_weather" + MESSAGE + "<atem:function_calls>\n"
                 "<atem:invoke name=\"get_weather\">\n"
                 "<atem:parameter name=\"city\">A \"quoted\" \\ path\nnext</atem:parameter>\n"
                 "<atem:parameter name=\"maybe\">null</atem:parameter>\n"
                 "</atem:invoke>\n"
                 "<atem:invoke name=\"get_weather\">\n"
                 "<atem:parameter name=\"n\">3</atem:parameter>\n"
                 "</atem:invoke>\n</atem:function_calls>" + EOT)
        expected = [{"city": "A \"quoted\" \\ path\nnext", "maybe": None}, {"n": 3}]
        buffered = parse(reply, tools=tools, stream_tools=False)
        self.assertEqual([e.call.arguments for e in buffered if e.kind == "tool_call"], expected)
        for chunk in (None, *range(1, len(reply) + 1)):
            events = parse(reply, chunk, tools)
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual([c.arguments for c in calls], expected, chunk)
            streamed = {}
            for e in events:
                if e.kind == "tool_start":
                    streamed[e.call.id] = ""
                elif e.kind == "tool_args":
                    streamed[e.call.id] += e.text
            for call in calls:
                self.assertEqual(json.loads(streamed[call.id]), call.arguments, chunk)
                self.assertEqual(streamed[call.id], json.dumps(call.arguments, ensure_ascii=False, separators=(",", ":")), chunk)

    def test_non_streaming_keeps_whole_call_events(self):
        reply = (" to=get_weather" + MESSAGE + "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                 "<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>" + EOT)
        parser = GlimmerParser(True, WEATHER, stream_tools=False)
        events = parser.feed(written(reply)) + parser.finish()
        self.assertFalse([e for e in events if e.kind in ("tool_start", "tool_args")])
        self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "Paris"}))

    def test_no_invoke_is_content(self):
        events = parse(" to=get_weather" + MESSAGE + "<atem:function_calls>hello</atem:function_calls>" + EOT, tools=WEATHER)
        self.assertEqual(merged(events), [("content", "<atem:function_calls>hello</atem:function_calls>")])

    def test_plain_text_and_cut_off(self):
        self.assertEqual(merged(parse("plain words")), [("content", "plain words")])
        self.assertEqual(merged(parse(" to=user" + MESSAGE + "cut off")), [("content", "cut off")])

    def test_without_tools_the_call_body_is_content(self):
        events = parse(" to=get_weather" + MESSAGE + "<atem:function_calls>" + EOT, tools=None)
        self.assertFalse([e for e in events if e.kind in ("tool_start", "tool_call")])
        self.assertEqual(merged(events), [("content", "<atem:function_calls>")])

    def test_bare_header_opens_tool_call_after_text_or_reasoning(self):
        call = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n'
                '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>' + EOT)
        for opener, kind, body in ((" to=commentary", "content", "Checking."), (" to=self", "reasoning", "Plan.")):
            for sep in ((" ", "", START + ROLE + " ") if kind == "reasoning" else (" ", "")):
                reply = opener + MESSAGE + body + sep + "to=get_weather" + MESSAGE + call
                for chunk in (None, 1, 3, 7):
                    self.assertEqual(
                        [x for x in merged(parse(reply, chunk, WEATHER)) if x[0] != "args"],
                        [(kind, body), ("call", "get_weather", {"city": "Paris"})],
                        (opener, sep, chunk),
                    )

    def test_explicit_tool_header_whitespace_at_every_split(self):
        call = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n'
                '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        for gap in (" ", "  ", "\n\t  "):
            reply = written(" to=self" + MESSAGE + "Plan." + START + ROLE + gap + "to=get_weather" + MESSAGE + call + EOT)
            for cut in range(len(reply) + 1):
                p = GlimmerParser(True, WEATHER)
                events = p.feed(reply[:cut]) + p.feed(reply[cut:]) + p.finish()
                self.assertEqual([e for e in merged(events) if e[0] != "args"],
                                 [("reasoning", "Plan."), ("call", "get_weather", {"city": "Paris"})], (gap, cut))

    def test_explicit_tool_prefix_lookback_is_bounded(self):
        from serve.models.museglimmer import _BARE_HEADER_MAX

        role, head = M_START + ROLE, "to=get_weather"
        room = _BARE_HEADER_MAX - len(role + head)
        for gap in (room, room + 1):
            prefix = role + " " * gap
            reply = " to=self" + M_MESSAGE + prefix + head + M_MESSAGE
            p = GlimmerParser(True, WEATHER)
            events = []
            for ch in reply:
                events.extend(p.feed(ch))
                self.assertLessEqual(len(p.buf), _BARE_HEADER_MAX)
            expected = [] if gap == room else [("reasoning", START + ROLE + " " * room)]
            self.assertEqual(merged(events), expected)
            self.assertEqual(merged(GlimmerParser(True, WEATHER).feed(reply)), expected)
            self.assertEqual(p.state, "call")

    def test_recap_cannot_interrupt_thinking_with_an_unselected_tool(self):
        parser = GlimmerParser(True, WEATHER + [{"name": "other"}])
        parser.forced_tool = "other"
        body = "Think. to=get_weather" + MESSAGE + "Recap."
        events = parser.feed(written(" to=self" + MESSAGE + body + EOT))
        self.assertEqual(merged(events + parser.finish()), [("reasoning", body)])

    def test_recap_stays_in_thought_until_message_end(self):
        for prefix in ("\n\nassistant", "<assistant", "Think.", "Ask the assistant",
                       START + "user" + MESSAGE + "Turn." + START + "assistant"):
            body = prefix + " to=user" + MESSAGE + "Recap. to=commentary" + MESSAGE + "Still thinking."
            for tools in (None, WEATHER):
                for chunk in (None, *range(1, len(body) + 1)):
                    reply = " to=self" + MESSAGE + body
                    self.assertEqual(merged(parse(reply + EOT, chunk, tools)), [("reasoning", body)])
                    for start in ("", START + "assistant"):
                        answer = EOM + start + " to=user" + MESSAGE + "Done." + EOT
                        self.assertEqual(merged(parse(reply + answer, chunk, tools)),
                                         [("reasoning", body), ("content", "Done.")])

    def test_bare_header_switches_text_and_reasoning_recipients(self):
        reply = (" to=self" + MESSAGE + "Think."
                 + EOM + " to=commentary" + MESSAGE + "Working."
                 + "to=self" + MESSAGE + "More."
                 + EOM + " to=user" + MESSAGE + "Done." + EOT)
        for chunk in (None, 1, 3, 7):
            self.assertEqual(
                merged(parse(reply, chunk)),
                [("reasoning", "Think."), ("content", "Working."), ("reasoning", "More."), ("content", "Done.")],
                chunk,
            )

    def test_back_to_back_tool_calls_and_trailing_text_with_bare_header(self):
        c1 = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n'
              '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        c2 = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n'
              '<atem:parameter name="city">London</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        reply = " to=get_weather" + MESSAGE + c1 + " to=get_weather" + MESSAGE + c2 + EOT
        for chunk in (None, 1, 3, 7):
            self.assertEqual(
                [x for x in merged(parse(reply, chunk, WEATHER)) if x[0] != "args"],
                [("call", "get_weather", {"city": "Paris"}), ("call", "get_weather", {"city": "London"})],
                chunk,
            )
        # First call is emitted as soon as the second bare header finishes, before <|eot|>.
        p = GlimmerParser(True, WEATHER)
        early = p.feed(" to=get_weather" + M_MESSAGE + c1 + " to=get_weather" + M_MESSAGE)
        self.assertEqual([x for x in merged(early) if x[0] != "args"], [("call", "get_weather", {"city": "Paris"})])
        self.assertEqual(p.recipient, "get_weather")
        self.assertEqual([x for x in merged(p.feed(c2 + M_EOT) + p.finish()) if x[0] != "args"],
                         [("call", "get_weather", {"city": "London"})])
        reply_with_text = " to=get_weather" + MESSAGE + c1 + " to=user" + MESSAGE + "Sunny." + EOT
        for chunk in (None, 1, 3, 7):
            self.assertEqual(
                [x for x in merged(parse(reply_with_text, chunk, WEATHER)) if x[0] != "args"],
                [("call", "get_weather", {"city": "Paris"}), ("content", "Sunny.")],
                chunk,
            )

    def test_bare_header_with_constrain_routes_and_holds_back_partials(self):
        call = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n'
                '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        reply = (" to=commentary" + MESSAGE + "Checking."
                 + " to=get_weather constrain=json" + MESSAGE + call
                 + " to=self constrain=json" + MESSAGE + "Think."
                 + EOM + " to=commentary constrain=json" + MESSAGE + "Almost."
                 + " to=self constrain=json" + MESSAGE + "Again."
                 + EOM + " to=user constrain=json" + MESSAGE + "Done." + EOT)
        for chunk in (None, 1, 3, 7):
            self.assertEqual(
                [x for x in merged(parse(reply, chunk, WEATHER)) if x[0] != "args"],
                [("content", "Checking."), ("call", "get_weather", {"city": "Paris"}),
                 ("reasoning", "Think."), ("content", "Almost."),
                 ("reasoning", "Again."), ("content", "Done.")],
                chunk,
            )
        for header, want in (
            (" to=get_weather constrain=json" + MESSAGE, ("call", "get_weather")),
            (" to=user constrain=json" + MESSAGE, ("content", "user")),
            (" to=commentary constrain=json" + MESSAGE, ("content", "commentary")),
            (" to=self constrain=json" + MESSAGE, ("reasoning", "self")),
        ):
            p = GlimmerParser(True, WEATHER)
            p.feed(written(header))
            self.assertEqual((p.state, p.recipient), want, header)
        # While streaming 1 char at a time, partial constrain= prefixes stay buffered.
        for partial in (" to=get_weather ", " to=get_weather c", " to=get_weather con",
                        " to=get_weather constrain", " to=get_weather constrain=",
                        " to=get_weather constrain=json"):
            p = GlimmerParser(True, WEATHER)
            emitted = []
            for ch in " to=commentary" + M_MESSAGE + "Hi." + partial:
                emitted += p.feed(ch)
            self.assertEqual(merged(emitted), [("content", "Hi.")], partial)
            self.assertEqual(merged(p.finish()), [("content", partial)], partial)

    def test_a_header_names_what_stands_after_to(self):
        """The recipient without the blanks around it and up to a note: the grammar holds a reply to the same one
        (tests/program/grammar_guard_calls_test.cpp)."""
        call = CALLS + '\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n' + CALLS_END
        for head in (" to=get_weather ", " to= get_weather", "  to=get_weather\n ", "to=get_weather", " to=get_weather\u00a0",
                     " to=get_weather constrain=json", " to=get_weather  constrain=json"):
            for chunk in (None, 1, 3, 7):
                reply = " to=user" + MESSAGE + "Hi." + EOM + START + "assistant" + head + MESSAGE + call + EOT
                events = [e for e in merged(parse(reply, chunk, WEATHER)) if e[0] != "args"]
                self.assertEqual(events, [("content", "Hi."), ("call", "get_weather", {"city": "Paris"})], (head, chunk))
        for head in (" to=", " to= ", " to=\u00a0\n", " to= constrain=json", " to=  constrain=json"):
            self.assertEqual(merged(parse(head + MESSAGE + "plan" + EOT, None, WEATHER)), [("content", "plan")], head)
        # in the middle of a text a blank after the name makes it text there too
        text = "plan to=get_weather " + MESSAGE + "plan"
        self.assertEqual(merged(parse(" to=user" + MESSAGE + text + EOT, None, WEATHER)), [("content", text)])

    def test_replies_the_grammar_guard_reads_as_well(self):
        """Split headers, quoted tags and calls that are cut: the file says how each ends here and at the guard."""
        file = json.loads(REPLIES.read_text(encoding="utf-8"))
        tools = [{"name": "fact", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
                 {"name": "ping", "parameters": {"type": "object", "properties": {}}}]
        for case in file["replies"]:
            reply = case["reply"]
            for part in ("call", "nosuch", "opened"):
                reply = reply.replace("{" + part + "}", file[part])
            tokens = [written(t) for t in reply.split("\u00b7")]
            text = "".join(tokens)
            for chunk in (0, 1, 3, 7, len(text)):   # 0: token by token
                parser = GlimmerParser(True, tools)
                events = []
                for piece in tokens if chunk == 0 else (text[i:i + chunk] for i in range(0, len(text), chunk)):
                    events += parser.feed(piece)
                ends = [list(e) for e in merged(events + parser.finish()) if e[0] != "args"]
                self.assertEqual(ends, case["parser"], (case["name"], chunk))

    def test_quoted_bare_header_stays_in_reasoning(self):
        quoted = "Literal to=user" + MESSAGE + " secret"
        for chunk in (None, 1, 3, 7):
            reply = " to=self" + M_MESSAGE + quoted + M_EOT
            self.assertEqual(merged(parse_written(reply, chunk)), [("reasoning", quoted)], chunk)

    def test_bare_header_quoted_tool_stays_in_reasoning(self):
        quoted = " to=get_weather" + MESSAGE + CALLS + '\n<atem:invoke name="get_weather"></atem:invoke>' + CALLS_END
        for chunk in (None, 1, 3, 7):
            reply = " to=self" + M_MESSAGE + quoted + M_EOT
            self.assertEqual(merged(parse_written(reply, chunk, WEATHER)), [("reasoning", quoted)], chunk)

    def test_bare_header_negative_plain_text_and_eof_tails(self):
        cases = [
            "I want to go to the shop, to=be or not to be.",
            "walk over to",
            "hello to=",
            "hello to=get_weather con",
            "`--set-upstream to=origin`",
            "Photo=Bild und auto=Wagen",
            "x = dict(to=1)",
        ]
        for text in cases:
            for chunk in (None, 1, 3, 7):
                self.assertEqual(merged(parse(text, chunk, WEATHER)), [("content", text)], (text, chunk))
        for tail in ("to", "to=", " to=get_weather con"):
            reply = " to=user" + MESSAGE + "end " + tail
            for chunk in (None, 1, 3, 7):
                self.assertEqual(merged(parse(reply, chunk, WEATHER)), [("content", "end " + tail)], (tail, chunk))
        # A bare header stuck onto a word inside a text message stays text.
        glued = "xto=get_weather" + MESSAGE + "nope"
        for chunk in (None, 1, 3, 7):
            self.assertEqual(merged(parse(" to=user" + MESSAGE + glued, chunk, WEATHER)), [("content", glued)], chunk)

    def test_bare_header_length_limit_matches_full_and_streaming(self):
        from serve.models.museglimmer import _BARE_HEADER_MAX

        prefix = "to=self constrain="
        exact_n = _BARE_HEADER_MAX - len(prefix) - len(MESSAGE)
        # Exact limit (with and without leading space): recognized identically whole and chunked.
        for lead in ("", " "):
            reply = " to=user" + MESSAGE + "plan." + lead + prefix + "a" * exact_n + MESSAGE + "answer" + EOT
            for chunk in (None, 1, 3, 7):
                self.assertEqual(
                    merged(parse(reply, chunk, WEATHER)),
                    [("content", "plan."), ("reasoning", "answer")],
                    (lead, chunk),
                )
        # One character past limit stays in the original message.
        for lead in ("", " "):
            over = lead + prefix + "a" * (exact_n + 1) + MESSAGE + "answer"
            reply = " to=user" + MESSAGE + "plan." + over + EOT
            for chunk in (None, 1, 3, 7):
                self.assertEqual(
                    merged(parse(reply, chunk, WEATHER)),
                    [("content", "plan." + over)],
                    (lead, chunk),
                )
        # Review counterexample: 500-char constrain value exceeds the 512-char core cap in both modes.
        over = "plan. to=self constrain=" + "a" * 500 + MESSAGE + "answer"
        # An overlong false bare header does not mask a valid short bare header after it.
        before = "plan. to=a-" + "b" * 500 + "-"
        for chunk in (None, 1, 3, 7):
            self.assertEqual(merged(parse(" to=user" + MESSAGE + over + EOT, chunk, WEATHER)), [("content", over)])
            reply = " to=user" + MESSAGE + before + "to=self" + MESSAGE + "ok" + EOT
            self.assertEqual(merged(parse(reply, chunk, WEATHER)), [("content", before), ("reasoning", "ok")])
        # The streaming holdback buffer stays strictly bounded at _BARE_HEADER_MAX.
        p = GlimmerParser(True, WEATHER)
        for ch in " to=self" + M_MESSAGE + "plan. to=user constrain=" + "a" * 2000:
            p.feed(ch)
            self.assertLessEqual(len(p.buf), _BARE_HEADER_MAX)


class JsonAnswer(unittest.TestCase):
    """Under a JSON format the content is the value alone: an update before it is shown with the thinking."""

    def test_an_update_is_not_part_of_a_json_answer(self):
        reply = (" to=self" + MESSAGE + "Add them." + EOM + START + "assistant to=commentary" + MESSAGE + "Adding." + EOM
                 + START + "assistant to=user" + MESSAGE + '{"n": 5}' + EOT)
        for grammar, want in (({"kind": "json_schema", "schema": {}}, [("reasoning", "Add them.Adding."), ("content", '{"n": 5}')]),
                              ({"kind": "tools"}, [("reasoning", "Add them."), ("content", 'Adding.{"n": 5}')]),
                              (None, [("reasoning", "Add them."), ("content", 'Adding.{"n": 5}')])):
            parser = MuseGlimmer().parser_for_prompt([], None, True, None, grammar=grammar)
            self.assertEqual(merged(parser.feed(written(reply)) + parser.finish()), want, grammar)


class ForcedCall(unittest.TestCase):
    """A forced call (tool_choice required) after the model opened a commentary message: the message ends first, so
    the call is a message of its own and the parser reads it."""

    class Tok:
        def encode(self, text, parse_special=False):
            return [text]

    def test_an_open_commentary_message_is_closed_before_the_forced_call(self):
        from serve.service_think import ServiceThink
        svc = ServiceThink.__new__(ServiceThink)
        svc.dialect, svc.tok = MuseGlimmer(), self.Tok()
        force = MuseGlimmer().forced_opening("get_weather")
        parser = GlimmerParser(True, WEATHER)
        parser.feed(written(" to=commentary" + MESSAGE + "Checking."))
        self.assertEqual(parser.state, "content")
        extra, close_n, left, stop = svc._continuation(
            ended_thinking=False, wrap=False, resumed=False, quoted=False, force=force, room_left=100, parser=parser,
            tail="", n=0, thought=0, thinking_n=0, looped=False, asked=False, reopened=False, loop_reason="", run_n=0,
            marker="")
        self.assertEqual(extra, [EOM + START + "assistant", force])
        self.assertEqual((close_n, left, stop), (1, None, None))
        events = parser.feed(written(EOM + START + "assistant" + force + "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                                     "</atem:invoke>\n</atem:function_calls>" + EOT)) + parser.finish()
        self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "Paris"}))

    def test_message_prefix_finishes_a_truncated_bare_header(self):
        # A bare `to=...` header after <|eom|> (no <|start|>assistant) or at the prompt's start is still a header in
        # buf: finish it as an empty message and open a fresh assistant header for the forced call.
        for lead in ("", " to=self" + MESSAGE + "plan" + EOM):
            for space in ("", " "):
                with self.subTest(lead=lead, space=space):
                    parser = GlimmerParser(True, WEATHER)
                    parser.feed(written(lead + space + "to=get_weather"))
                    self.assertEqual((parser.state, parser.buf), ("header", space + "to=get_weather"))
                    self.assertEqual(parser.message_prefix(), MESSAGE + EOM + START + ROLE)


class RequiredMultiTool(unittest.TestCase):
    """Issue #3445: tool_choice='required' with 2+ tools enforces call_head eagerly from gprompt0 on the forced pass."""

    TWO_TOOLS = WEATHER + [{"name": "get_time", "description": "t", "parameters": {
        "type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]}}]

    class GlimmerByteTok:
        def __init__(self):
            from serve.util.text import ByteTokenizer
            from serve.models.museglimmer import BOS
            self._specials = list(ByteTokenizer.SPECIALS) + [BOS, START, MESSAGE, EOM, EOT, END_TEXT]
            self._s2i = {s: 256 + i for i, s in enumerate(self._specials)}
            self._i2s = {256 + i: s for i, s in enumerate(self._specials)}

        def encode(self, text, parse_special=False, plain=None, cuts=None):
            if not parse_special:
                return list(text.encode("utf-8"))
            out, i = [], 0
            markers = sorted(self._s2i, key=len, reverse=True)
            while i < len(text):
                hit = next((m for m in markers if text.startswith(m, i)), None)
                if hit is not None:
                    out.append(self._s2i[hit])
                    i += len(hit)
                else:
                    out.extend(text[i].encode("utf-8"))
                    i += 1
            return out

        def decode(self, ids, skip_special=False):
            buf, out = bytearray(), []
            for t in ids:
                if t in self._i2s:
                    if buf:
                        out.append(buf.decode("utf-8", errors="replace"))
                        buf.clear()
                    if not skip_special:
                        out.append(self._i2s[t])
                elif 0 <= t < 256:
                    buf.append(t)
            if buf:
                out.append(buf.decode("utf-8", errors="replace"))
            return "".join(out)

    class RecordingEngine:
        def __init__(self, tok, replies):
            self.tok = tok
            self.replies = list(replies)
            self.calls = []
            self.max_context = 8192
            self.last = None

        def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
            self.calls.append((list(ids), dict(sampling or {})))
            text = self.replies.pop(0) if self.replies else EOT
            for t in self.tok.encode(text, parse_special=True)[:max_new]:
                if cancel.is_set():
                    return
                yield t

    def _run(self, replies, thinking, budget=0, max_new=240, *, tok=None, tools=None):
        import threading
        from serve.api.grammar import GPROMPT_KEY, REQUEST_KEY
        from serve.service import Service
        tok = tok or self.GlimmerByteTok()
        tools = tools or self.TWO_TOOLS
        eng = self.RecordingEngine(tok, replies)
        d = MuseGlimmer()
        svc = Service(eng, tok, d.template(TEMPLATE), dialect=d)
        svc.grammar_engine = True
        svc.answer_room = 0
        prompt_tools, offered, force = svc.chat_tools("required", tools)
        kwargs = {"current_date": "2026-01-02", "enable_thinking": thinking, "reasoning_effort": "high"}
        ids, enabled, max_new = svc.prepare([{"role": "user", "content": "hi"}], prompt_tools, kwargs, max_new, force)
        self.assertEqual(enabled, thinking)
        sampling = {REQUEST_KEY: svc.grammar_for(offered, "required", None, None)}
        if budget:
            sampling["reasoning_budget_tokens"] = budget
        events, done = [], None
        for kind, x in svc.run(ids, thinking, offered, max_new, sampling, threading.Event(), force=force):
            if kind == "event":
                events.append(x)
            elif kind == "done":
                done = x
        return tok, eng.calls, events, done, GPROMPT_KEY, REQUEST_KEY

    def test_required_multi_tool_keeps_merged_recipient_token(self):
        from serve.service import Service
        from tools.tokenizer import BYTE_TO_UNICODE, Tokenizer
        # Glimmer can write "=get" as one token. Only the second name needs that split.
        special = self.GlimmerByteTok()._specials
        vocab = [BYTE_TO_UNICODE[b] for b in range(256)] + ["=get"]
        tok = Tokenizer(vocab + special, [], [1] * len(vocab) + [3] * len(special), "museglimmer")
        tools = [dict(WEATHER[0], name="read_file"), WEATHER[0]]
        call = ("=get_weather" + MESSAGE + "<atem:function_calls>\n"
                "<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>" + EOT)
        self.assertEqual(tok.encode(call)[0], tok.ids["=get"])
        for thinking in (False, True):
            with self.subTest(thinking=thinking):
                replies = ([" to=self" + MESSAGE + "plan" + EOM + EOT] if thinking else []) + [call]
                _, calls, events, done, gpk, rk = self._run(replies, thinking, tok=tok, tools=tools)
                self.assertEqual(len(calls), 1 + thinking)
                ids, sampling = calls[-1]
                self.assertEqual(sampling[rk]["tool_choice"], "required")
                self.assertIs(sampling[rk]["think"], False)
                self.assertEqual(ids[sampling[gpk]:], tok.encode(" to"))
                self.assertIn(("call", "get_weather", {"city": "Paris"}), merged(events))

        d = MuseGlimmer()
        svc = Service(self.RecordingEngine(tok, []), tok, d.template(TEMPLATE), dialect=d, grammar=False)
        self.assertEqual(svc.chat_tools("required", tools)[2], " to=")
        self.assertEqual(svc.chat_tools("required", [tools[0], dict(tools[1], strict=True)])[2], " to")
        svc.grammar = True
        self.assertEqual(svc.chat_tools("required", WEATHER)[2], d.forced_opening("get_weather"))
        named = {"type": "function", "function": {"name": "get_weather"}}
        self.assertEqual(svc.chat_tools(named, tools)[2], d.forced_opening("get_weather"))
        self.assertIsNone(svc.chat_tools("auto", tools)[2])
        svc.grammar_engine = False
        self.assertEqual(svc.chat_tools("required", tools)[2], " to=")

    def test_nothink_required_multi_tool_sets_think_false_and_gprompt(self):
        call = ("get_weather" + MESSAGE + "<atem:function_calls>\n"
                "<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>" + EOT)
        tok, calls, events, done, gpk, rk = self._run([call], thinking=False)
        self.assertEqual(len(calls), 1)
        ids0, s0 = calls[0]
        self.assertIs(s0[rk].get("think"), False)
        self.assertEqual(tok.decode(ids0[s0[gpk]:]), " to=")
        self.assertEqual(done["finish"], "stop")
        self.assertIn(("call", "get_weather", {"city": "Paris"}), merged(events))

    def test_thinking_required_multi_tool_recovers_from_header_eot_and_commentary(self):
        call = ("get_weather" + MESSAGE + "<atem:function_calls>\n"
                "<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>" + EOT)
        cases = (
            ("empty header", EOT, " to="),
            ("partial recipient", " to=" + EOT, MESSAGE + EOM + START + "assistant to="),
            ("recipient", " to=user" + EOT, MESSAGE + EOM + START + "assistant to="),
            ("commentary header", " to=commentary" + EOT, MESSAGE + EOM + START + "assistant to="),
            ("after reasoning", " to=self" + MESSAGE + "plan" + EOM + START + "assistant to=" + EOT,
             MESSAGE + EOM + START + "assistant to="),
            ("after eom", " to=self" + MESSAGE + "plan" + EOM + EOT, START + "assistant to="),
            ("after eom start", " to=self" + MESSAGE + "plan" + EOM + START + EOT, "assistant to="),
            ("partial assistant", " to=self" + MESSAGE + "plan" + EOM + START + "assi" + EOT, "assistant to="),
            ("after eom start assistant", " to=self" + MESSAGE + "plan" + EOM + START + "assistant" + EOT, " to="),
            ("commentary", " to=commentary" + MESSAGE + "Checking." + EOT, " to="),
            ("after reasoning trailing space", " to=self" + MESSAGE + "plan " + EOT,
             EOM + START + "assistant to="),
            ("after reasoning partial bare header", " to=self" + MESSAGE + "plan to=get_weather" + EOT,
             EOM + START + "assistant to="),
            ("after eom partial bare header", " to=self" + MESSAGE + "plan" + EOM + " to=get_weather" + EOT,
             MESSAGE + EOM + START + "assistant to="),
        )
        for label, first, expect_tail in cases:
            with self.subTest(case=label):
                tok, calls, events, done, gpk, rk = self._run([first, call], thinking=True)
                self.assertEqual(len(calls), 2)
                self.assertNotIn("think", calls[0][1][rk])
                ids1, s1 = calls[1]
                self.assertIs(s1[rk].get("think"), False)
                self.assertEqual(tok.decode(ids1[s1[gpk]:]), " to=")
                self.assertTrue(tok.decode(ids1).endswith(expect_tail))
                self.assertEqual(done["finish"], "stop")
                self.assertIn(("call", "get_weather", {"city": "Paris"}), merged(events))

    def test_thinking_required_multi_tool_eot_mid_bare_header_keeps_reasoning_and_forces_call(self):
        call = ("get_weather" + MESSAGE + "<atem:function_calls>\n"
                "<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>" + EOT)
        for tail in ("plan ", "plan to=get_weather"):
            with self.subTest(tail=tail):
                tok, calls, events, done, gpk, rk = self._run([" to=self" + MESSAGE + tail + EOT, call], thinking=True)
                self.assertEqual(len(calls), 2)
                self.assertEqual(done["finish"], "stop")
                self.assertTrue(tok.decode(calls[1][0]).endswith(EOM + START + "assistant to="))
                self.assertIn(("reasoning", tail), merged(events))
                self.assertIn(("call", "get_weather", {"city": "Paris"}), merged(events))

    def test_thinking_required_multi_tool_eot_after_overlong_header_held_tail_forces_call(self):
        call = ("get_weather" + MESSAGE + "<atem:function_calls>\n"
                "<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>" + EOT)
        for tail in (" to=get_weather", " "):
            with self.subTest(tail=tail):
                tok, calls, events, done, gpk, rk = self._run(
                    ["x" * 512 + tail + EOT, call], thinking=True, max_new=900)
                self.assertEqual(len(calls), 2)
                self.assertEqual(done["finish"], "stop")
                self.assertTrue(tok.decode(calls[1][0]).endswith(EOM + START + "assistant to="))
                self.assertIn(("content", "x" * 512 + tail), merged(events))
                self.assertIn(("call", "get_weather", {"city": "Paris"}), merged(events))

    def test_thinking_required_multi_tool_budget_and_ended_thinking(self):
        call = ("get_weather" + MESSAGE + "<atem:function_calls>\n"
                "<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>" + EOT)
        # ended_thinking inside to=self
        tok, calls, events, done, gpk, rk = self._run([" to=self" + MESSAGE + "hmm" + EOT, call], thinking=True)
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[1][1][rk].get("think"), False)
        self.assertEqual(tok.decode(calls[1][0][calls[1][1][gpk]:]), " to=")
        self.assertIn(("call", "get_weather", {"city": "Paris"}), merged(events))
        # budget wrap (header is 9 bytes, so 2 passes before wrap; the wrap-up cue needs room before the call)
        tok_b, calls_b, events_b, done_b, gpk_b, rk_b = self._run(
            [" to=self" + MESSAGE + "long thought " * 3, "more thought", call], thinking=True, budget=30, max_new=300)
        self.assertEqual(len(calls_b), 3)
        self.assertNotIn("think", calls_b[0][1][rk_b])
        self.assertIs(calls_b[2][1][rk_b].get("think"), False)
        self.assertEqual(tok_b.decode(calls_b[2][0][calls_b[2][1][gpk_b]:]), " to=")
        self.assertIn(("call", "get_weather", {"city": "Paris"}), merged(events_b))


class QuotedMarkers(unittest.TestCase):
    """The parser reads the framing tokens by id (the Detokenizer's marks). A message that writes a marker's characters
    as text, most often reasoning about the reply format, keeps them in its body, whole and in any chunk size."""

    CHUNKS = (None, 1, 2, 5, 11)

    def text_of(self, events):
        return {kind: "".join(e.text for e in events if e.kind == kind) for kind in ("reasoning", "content")}

    def test_private_use_characters_are_not_framing_tokens(self):
        for char in "\U000f2602\U000f2603\U000f2604\U000f2605":
            value = "x" + char + "y"
            reply = (" to=self" + M_MESSAGE + value + M_EOM + M_START + "assistant to=user" + M_MESSAGE
                     + value + M_EOT)
            for chunk in (None, 1, 5):
                with self.subTest(char=ord(char), chunk=chunk):
                    self.assertEqual(merged(parse_written(reply, chunk)), [("reasoning", value), ("content", value)])

    def test_private_use_characters_in_tool_values(self):
        value = "x\U000f2602\U000f2603\U000f2604\U000f2605y"
        reply = (' to=get_weather' + M_MESSAGE + '<atem:invoke name="get_weather">'
                 '<atem:parameter name="city">' + value + '</atem:parameter></atem:invoke>' + M_EOT)
        for chunk in (None, 1, 5):
            for stream in (False, True):
                events = parse_written(reply, chunk, WEATHER, stream_tools=stream)
                self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"city": value}])
                if stream:
                    self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")),
                                     {"city": value})

    def test_quoted_markers_stay_in_the_reasoning(self):
        quoted = "format: `<|eom|><|start|>assistant` suffix"
        reply = " to=self" + M_MESSAGE + quoted + M_EOM + M_START + "assistant to=user" + M_MESSAGE + "OK" + M_EOT
        for chunk in self.CHUNKS:
            self.assertEqual(self.text_of(parse_written(reply, chunk)), {"reasoning": quoted, "content": "OK"}, chunk)

    def test_a_quoted_message_marker_stays_in_the_reasoning(self):
        quoted = "the header ends at `<|message|>`"
        reply = " to=self" + M_MESSAGE + quoted + M_EOM + M_START + "assistant to=user" + M_MESSAGE + "OK" + M_EOT
        for chunk in self.CHUNKS:
            self.assertEqual(self.text_of(parse_written(reply, chunk)), {"reasoning": quoted, "content": "OK"}, chunk)

    def test_reasoning_that_quotes_markers_before_a_call(self):
        quoted = "Key: reasoning_close = EOM + START + ROLE  i.e. `<|eom|><|start|>assistant` . That should work?"
        call = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris'
                '</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        reply = (" to=self" + M_MESSAGE + quoted + M_EOM + M_START + "assistant to=get_weather" + M_MESSAGE + call
                 + M_EOT)
        for chunk in self.CHUNKS:
            events = parse_written(reply, chunk, WEATHER)
            self.assertEqual(self.text_of(events), {"reasoning": quoted, "content": ""}, chunk)
            self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "Paris"}), chunk)

    def test_quoted_markers_stay_in_the_answer_and_in_a_call(self):
        answer = "End the turn with `<|eot|>`, not `<|eom|>`."
        call = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">a<|eom|>'
                '<|start|>b</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        reply = (" to=user" + M_MESSAGE + answer + M_EOM + M_START + "assistant to=get_weather" + M_MESSAGE + call
                 + M_EOT)
        for chunk in self.CHUNKS:
            events = parse_written(reply, chunk, WEATHER)
            self.assertEqual(self.text_of(events), {"reasoning": "", "content": answer}, chunk)
            self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "a<|eom|><|start|>b"}), chunk)


if __name__ == "__main__":
    unittest.main()
