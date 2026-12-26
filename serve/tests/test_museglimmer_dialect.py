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

    def test_first_parameter_close_wins_inside_a_string_value(self):
        tools = [{"name": "get_weather", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}}}}]
        reply = (" to=get_weather" + MESSAGE + "<atem:function_calls><atem:invoke name=\"get_weather\">"
                 "<atem:parameter name=\"city\">before</atem:parameter>after</atem:parameter>"
                 "</atem:invoke></atem:function_calls>" + EOT)
        for chunk in (None, *range(1, len(reply) + 1)):
            events = parse(reply, chunk, tools)
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual([call.arguments for call in calls], [{"city": "before"}], chunk)
            streamed = "".join(e.text for e in events if e.kind == "tool_args")
            self.assertEqual(streamed, json.dumps(calls[0].arguments, ensure_ascii=False, separators=(",", ":")), chunk)
            self.assertFalse([e for e in events if e.kind == "content"], chunk)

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
            for sep in (" ", ""):
                reply = opener + MESSAGE + body + sep + "to=get_weather" + MESSAGE + call
                for chunk in (None, 1, 3, 7):
                    self.assertEqual(
                        [x for x in merged(parse(reply, chunk, WEATHER)) if x[0] != "args"],
                        [(kind, body), ("call", "get_weather", {"city": "Paris"})],
                        (opener, sep, chunk),
                    )

    def test_bare_header_switches_text_and_reasoning_recipients(self):
        reply = (" to=self" + MESSAGE + "Think."
                 + " to=commentary" + MESSAGE + "Working."
                 + "to=self" + MESSAGE + "More."
                 + " to=user" + MESSAGE + "Done." + EOT)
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
                 + " to=commentary constrain=json" + MESSAGE + "Almost."
                 + " to=self constrain=json" + MESSAGE + "Again."
                 + " to=user constrain=json" + MESSAGE + "Done." + EOT)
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

        prefix = "to=user constrain="
        exact_n = _BARE_HEADER_MAX - len(prefix) - len(MESSAGE)
        # Exact limit (with and without leading space): recognized identically whole and chunked.
        for lead in ("", " "):
            reply = " to=self" + MESSAGE + "plan." + lead + prefix + "a" * exact_n + MESSAGE + "answer" + EOT
            for chunk in (None, 1, 3, 7):
                self.assertEqual(
                    merged(parse(reply, chunk, WEATHER)),
                    [("reasoning", "plan."), ("content", "answer")],
                    (lead, chunk),
                )
        # One character past limit (with and without leading space): stays reasoning identically whole and chunked.
        for lead in ("", " "):
            over = lead + prefix + "a" * (exact_n + 1) + MESSAGE + "answer"
            reply = " to=self" + MESSAGE + "plan." + over + EOT
            for chunk in (None, 1, 3, 7):
                self.assertEqual(
                    merged(parse(reply, chunk, WEATHER)),
                    [("reasoning", "plan." + over)],
                    (lead, chunk),
                )
        # Review counterexample: 500-char constrain value exceeds the 512-char core cap in both modes.
        review_reply = " to=self" + MESSAGE + "plan. to=user constrain=" + "a" * 500 + MESSAGE + "answer" + EOT
        self.assertEqual(merged(parse(review_reply, 1, WEATHER)), merged(parse(review_reply, None, WEATHER)))
        # An overlong false bare header does not mask a valid short bare header after it.
        after = " to=a-" + "b" * 500 + "-to=user" + MESSAGE + "ok"
        reply_after = " to=self" + MESSAGE + "plan." + after + EOT
        for chunk in (None, 1, 3, 7):
            self.assertEqual(merged(parse(reply_after, chunk, WEATHER)), merged(parse(reply_after, None, WEATHER)), chunk)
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

    def _run(self, replies, thinking, budget=0, max_new=240):
        import threading
        from serve.api.grammar import GPROMPT_KEY, REQUEST_KEY
        from serve.service import Service
        tok = self.GlimmerByteTok()
        eng = self.RecordingEngine(tok, replies)
        d = MuseGlimmer()
        svc = Service(eng, tok, d.template(TEMPLATE), dialect=d)
        svc.grammar_engine = True
        svc.answer_room = 0
        force = d.forced_opening(None)
        self.assertEqual(force, " to=")
        prompt = d.template(TEMPLATE).render(
            [{"role": "user", "content": "hi"}], tools=self.TWO_TOOLS, add_generation_prompt=True,
            current_date="2026-01-02", reasoning_effort="high")
        if not thinking:
            prompt += force
        ids = tok.encode(prompt, parse_special=True)
        sampling = {REQUEST_KEY: {"kind": "tools", "tools": self.TWO_TOOLS, "tool_choice": "required"}}
        if budget:
            sampling["reasoning_budget_tokens"] = budget
        events, done = [], None
        for kind, x in svc.run(ids, thinking, self.TWO_TOOLS, max_new, sampling, threading.Event(), force=force):
            if kind == "event":
                events.append(x)
            elif kind == "done":
                done = x
        return tok, eng.calls, events, done, GPROMPT_KEY, REQUEST_KEY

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


class ThinkingWrapUp(unittest.TestCase):
    """Forced thinking closes and bounded reopens with tools or on plain replies without tools."""

    THOUGHT = " to=self" + MESSAGE + "still thinking about the problem here " * 3
    # the model ends the to=user message the server opened and addresses the next one to itself
    REOPEN = EOM + START + "assistant to=self" + MESSAGE

    class GlimmerByteTok:
        """ByteTokenizer extended with Muse Glimmer's framing markers as single token IDs."""

        def __init__(self):
            from serve.util.text import ByteTokenizer
            from serve.models.museglimmer import BOS
            self._inner = ByteTokenizer()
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

    class ScriptEngine:
        def __init__(self, tok, replies):
            self.tok = tok
            self.replies = list(replies)
            self.prompts = []
            self.max_context = 8192
            self.last = None

        def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
            self.prompts.append(self.tok.decode(ids))
            text = self.replies.pop(0) if self.replies else "done" + EOT
            for t in self.tok.encode(text, parse_special=True)[:max_new]:
                if cancel.is_set():
                    return
                yield t

    def _run(self, replies, tools=None, reasoning_budget=24, max_new=120, wrap_up_mode="model", max_codeblocks=0,
             answer_room=0, thinking=True, grammar=None):
        import threading
        from serve.api.grammar import REQUEST_KEY
        from serve.service import Service
        tok = self.GlimmerByteTok()
        eng = self.ScriptEngine(tok, replies)
        d = MuseGlimmer()
        svc = Service(eng, tok, d.template(TEMPLATE), dialect=d)
        svc.reasoning_wrap_up_mode = wrap_up_mode
        svc.thinking_max_codeblocks = max_codeblocks
        svc.answer_room = answer_room
        kwargs = {"reasoning_effort": "high"} if thinking else {"enable_thinking": False}
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], tools,
                                             {"current_date": "2026-01-02", **kwargs}, max_new)
        sampling = {"reasoning_budget_tokens": reasoning_budget} if reasoning_budget else {}
        if grammar:
            sampling[REQUEST_KEY] = grammar
        events, done = [], None
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, threading.Event()):
            if kind == "event":
                events.append(x)
            elif kind == "done":
                done = x
        return eng.prompts, events, done

    @staticmethod
    def _text(events, kind):
        return "".join(e.text for e in events if e.kind == kind)

    def test_budget_without_tools_opens_user_message_model_and_bare(self):
        # Header (" to=self<|message|>") is 9 tokens, so pass 1 consumes 9 header + 21 thought tokens and pass 2
        # finishes the remaining 9 tokens of the 30-token budget before wrapping.
        thought = " to=self" + MESSAGE + "still thinking about the problem here " * 3
        for mode, expect_cue in (("model", True), ("bare", False)):
            with self.subTest(mode=mode):
                prompts, events, done = self._run([thought, "still thinking more", "final answer" + EOT], tools=None,
                                                  reasoning_budget=30, max_new=200, wrap_up_mode=mode)
                self.assertEqual(len(prompts), 3)
                lead = MuseGlimmer.reasoning_wrap_up if expect_cue else MuseGlimmer.reasoning_close
                self.assertTrue(prompts[2].endswith(lead + " to=user" + MESSAGE))
                self.assertEqual(done["finish"], "stop")
                content = "".join(e.text for e in events if e.kind == "content")
                self.assertEqual(content, "final answer")

    def test_budget_with_tools_allows_tool_call(self):
        thought = " to=self" + MESSAGE + "thinking about calling weather " * 3
        call = (" to=get_weather" + MESSAGE + "<atem:function_calls>\n"
                "<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>" + EOT)
        prompts, events, done = self._run([thought, "more thought", call], tools=WEATHER,
                                          reasoning_budget=30, max_new=300)
        self.assertEqual(len(prompts), 3)
        self.assertTrue(prompts[2].endswith(MuseGlimmer.reasoning_wrap_up))
        self.assertFalse(prompts[2].endswith(" to=user" + MESSAGE))
        self.assertEqual(done["finish"], "stop")
        self.assertIn(("call", "get_weather", {"city": "Paris"}), merged(events))

    def test_budget_with_tools_catches_reopened_self_thinking(self):
        thought = " to=self" + MESSAGE + "thinking about calling weather " * 3
        reopen = " to=self" + MESSAGE + "endless second thought"
        prompts, events, done = self._run([thought, "more thought", reopen, "direct answer" + EOT], tools=WEATHER,
                                          reasoning_budget=30, max_new=300)
        self.assertEqual(len(prompts), 4)
        self.assertTrue(prompts[2].endswith(MuseGlimmer.reasoning_wrap_up))
        self.assertTrue(prompts[3].endswith(" to=self" + MESSAGE + MuseGlimmer.reasoning_close + " to=user" + MESSAGE))
        self.assertEqual(done["finish"], "stop")
        reasoning = "".join(e.text for e in events if e.kind == "reasoning")
        self.assertNotIn("endless second thought", reasoning)
        content = "".join(e.text for e in events if e.kind == "content")
        self.assertEqual(content, "direct answer")

    def test_thinking_max_codeblocks_wraps_museglimmer_reasoning(self):
        fenced = " to=self" + MESSAGE + "draft\n```py\n1\n```\n```py\n2\n```\nmore"
        prompts, events, done = self._run([fenced, "answer" + EOT], tools=None, reasoning_budget=0,
                                          max_new=200, max_codeblocks=2)
        self.assertEqual(len(prompts), 2)
        self.assertTrue(prompts[1].endswith(MuseGlimmer.reasoning_close + " to=user" + MESSAGE))
        self.assertEqual(done["finish"], "stop")
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "answer")

        reopen = " to=self" + MESSAGE + "still looping"
        prompts_t, events_t, done_t = self._run([fenced, reopen, "answer" + EOT], tools=WEATHER, reasoning_budget=0,
                                                max_new=240, max_codeblocks=2)
        self.assertEqual(len(prompts_t), 3)
        self.assertTrue(prompts_t[2].endswith(MuseGlimmer.reasoning_close + " to=user" + MESSAGE))
        self.assertEqual(done_t["finish"], "stop")
        self.assertNotIn("still looping", "".join(e.text for e in events_t if e.kind == "reasoning"))
        self.assertEqual("".join(e.text for e in events_t if e.kind == "content"), "answer")

    def test_budget_without_tools_catches_reopened_self_thinking(self):
        prompts, events, done = self._run(
            [self.THOUGHT, "still thinking more", self.REOPEN + "endless second thought " * 30, "direct answer" + EOT],
            tools=None, reasoning_budget=30, max_new=300)
        self.assertEqual(self._text(events, "content"), "direct answer")
        self.assertNotIn("endless second thought", self._text(events, "reasoning"))
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(done["reasoning_wrap_up"], "budget")
        self.assertEqual(len(prompts), 4)
        self.assertTrue(prompts[2].endswith(MuseGlimmer.reasoning_wrap_up + " to=user" + MESSAGE))
        self.assertTrue(prompts[3].endswith(self.REOPEN + MuseGlimmer.reasoning_close + " to=user" + MESSAGE))

    def test_without_tools_a_grammar_can_reach_the_models_own_answer_header(self):
        header = EOM + START + "assistant to="
        for recipient in ("self", "commentary"):
            with self.subTest(recipient=recipient):
                reply = (header + recipient + MESSAGE + "Checking." + header + "user" + MESSAGE
                         + '{"n": 5}' + EOT)
                _, events, done = self._run([self.THOUGHT, "still thinking more", reply],
                                            reasoning_budget=30, max_new=300, grammar={"kind": "json_object"})
                self.assertIn("Checking.", self._text(events, "reasoning"))
                self.assertEqual(self._text(events, "content"), '{"n": 5}')
                self.assertEqual(done["finish"], "stop")

    def test_reopened_self_thinking_is_closed_twice_at_most(self):
        from serve.api.grammar import grammar_spec
        last = self.REOPEN + "third thought" + EOM + START + "assistant to=user" + MESSAGE + "late answer" + EOT
        for tools in (None, WEATHER):
            with self.subTest(tools=bool(tools)):
                # with tools the close leaves the next message's header open: the model writes the recipient at once
                first = " to=self" + MESSAGE if tools else self.REOPEN
                prompts, events, done = self._run(
                    [self.THOUGHT, "still thinking more", first + "second thought", self.REOPEN + "another thought", last],
                    tools=tools, reasoning_budget=30, max_new=400, grammar=grammar_spec(True, tools, None, tools, None))
                reasoning = self._text(events, "reasoning")
                self.assertNotIn("second thought", reasoning)
                self.assertNotIn("another thought", reasoning)
                self.assertIn("third thought", reasoning)
                self.assertEqual(self._text(events, "content"), "late answer")
                self.assertEqual(done["finish"], "stop")
                self.assertEqual(len(prompts), 5)

    def test_reopened_self_thinking_after_answer_text_is_closed_and_the_answer_goes_on(self):
        for said in (" ", "First part. "):
            with self.subTest(said=said):
                prompts, events, done = self._run(
                    [self.THOUGHT, "still thinking more", said + self.REOPEN + "endless second thought " * 30,
                     "the rest" + EOT], tools=None, reasoning_budget=30, max_new=300)
                self.assertEqual(self._text(events, "content"), said + "the rest")
                kinds = [e.kind for e in events if e.kind in ("reasoning", "content")]
                self.assertNotIn("reasoning", kinds[kinds.index("content"):])   # no thinking after the text sent
                self.assertEqual(done["finish"], "stop")
                self.assertEqual(len(prompts), 4)

    def test_loop_or_turn_end_close_without_tools_catches_reopened_self_thinking(self):
        fenced = " to=self" + MESSAGE + "draft\n```py\n1\n```\n```py\n2\n```\nmore"
        ended = " to=self" + MESSAGE + "hmm" + EOT
        for label, first, more in (("code blocks", fenced, {"max_codeblocks": 2}), ("turn end", ended, {}),
                                   ("turn end, thinking requested off", ended, {"thinking": False})):
            with self.subTest(close=label):
                prompts, events, done = self._run(
                    [first, self.REOPEN + "endless second thought " * 30, "answer" + EOT], tools=None,
                    reasoning_budget=0, max_new=300, **more)
                self.assertEqual(self._text(events, "content"), "answer")
                self.assertNotIn("endless second thought", self._text(events, "reasoning"))
                self.assertEqual(done["finish"], "stop")
                self.assertEqual(done["reasoning_wrap_up"], "loop")
                self.assertEqual(len(prompts), 3)
                self.assertTrue(prompts[2].endswith(self.REOPEN + MuseGlimmer.reasoning_close + " to=user" + MESSAGE))

    def test_a_second_self_message_is_left_alone_while_the_server_has_not_closed_the_thinking(self):
        reply = (" to=self" + MESSAGE + "first thought" + self.REOPEN + "second thought" + EOM + START
                 + "assistant to=user" + MESSAGE + "answer" + EOT)
        for budget in (0, 200):
            with self.subTest(budget=budget):
                prompts, events, done = self._run([reply], tools=None, reasoning_budget=budget, max_new=300)
                self.assertEqual(self._text(events, "reasoning"), "first thoughtsecond thought")
                self.assertEqual(self._text(events, "content"), "answer")
                self.assertEqual(done["finish"], "stop")
                self.assertEqual(len(prompts), 1)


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
