"""Muse Glimmer 1.5's dialect: the template rendered with the dialect's variables, the effort levels, and the reply's
recipient blocks parsed into reasoning, content and Atem tool calls, whole and streamed. Text only: no engine, no pack.
Test cases follow PierpaoloPernici's community port."""
import unittest
from pathlib import Path

from serve.frontend import TemplateRequestError, openai_to_messages
from serve.models import dialect_for
from serve.models.museglimmer import EOM, EOT, END_TEXT, IMAGE_PAD, MESSAGE, START, VIDEO_PAD, GlimmerParser, MuseGlimmer
from serve.tests.support import merged

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "museglimmer_chat_template.jinja").read_text(encoding="utf-8")
WEATHER = [{"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "n": {"type": "integer"}, "opts": {"type": "object"}}, "required": ["city"]}}]


def parse(text, chunk=None, tools=None, thinking=True):
    p = GlimmerParser(thinking, tools)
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

    def test_tool_call_flushed_without_the_turn_end(self):
        reply = (" to=get_weather" + MESSAGE + "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                 "<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>")
        self.assertEqual(merged(parse(reply, tools=WEATHER))[-1], ("call", "get_weather", {"city": "Paris"}))

    def test_plain_text_and_cut_off(self):
        self.assertEqual(merged(parse("plain words")), [("content", "plain words")])
        self.assertEqual(merged(parse(" to=user" + MESSAGE + "cut off")), [("content", "cut off")])

    def test_without_tools_the_call_body_is_content(self):
        events = parse(" to=get_weather" + MESSAGE + "<atem:function_calls>" + EOT, tools=None)
        self.assertFalse([e for e in events if e.kind in ("tool_start", "tool_call")])
        self.assertEqual(merged(events), [("content", "<atem:function_calls>")])


class JsonAnswer(unittest.TestCase):
    """Under a JSON format the content is the value alone: an update before it is shown with the thinking."""

    def test_an_update_is_not_part_of_a_json_answer(self):
        reply = (" to=self" + MESSAGE + "Add them." + EOM + START + "assistant to=commentary" + MESSAGE + "Adding." + EOM
                 + START + "assistant to=user" + MESSAGE + '{"n": 5}' + EOT)
        for grammar, want in (({"kind": "json_schema", "schema": {}}, [("reasoning", "Add them.Adding."), ("content", '{"n": 5}')]),
                              ({"kind": "tools"}, [("reasoning", "Add them."), ("content", 'Adding.{"n": 5}')]),
                              (None, [("reasoning", "Add them."), ("content", 'Adding.{"n": 5}')])):
            parser = MuseGlimmer().parser_for_prompt([], None, True, None, grammar=grammar)
            self.assertEqual(merged(parser.feed(reply) + parser.finish()), want, grammar)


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
        parser.feed(" to=commentary" + MESSAGE + "Checking.")
        self.assertEqual(parser.state, "content")
        extra, close_n, left, stop = svc._continuation(
            ended_thinking=False, wrap=False, resumed=False, quoted=False, force=force, room_left=100, parser=parser,
            tail="", n=0, thought=0, thinking_n=0, looped=False, asked=False, reopened=False, loop_reason="", run_n=0,
            marker="")
        self.assertEqual(extra, [EOM + START + "assistant", force])
        self.assertEqual((close_n, left, stop), (1, None, None))
        events = parser.feed(EOM + START + "assistant" + force + "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                             "</atem:invoke>\n</atem:function_calls>" + EOT) + parser.finish()
        self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "Paris"}))


if __name__ == "__main__":
    unittest.main()
