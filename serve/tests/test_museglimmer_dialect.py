"""Muse Glimmer 1.5's dialect: the template rendered with the dialect's variables, the effort levels, and the reply's
recipient blocks parsed into reasoning, content and Atem tool calls, whole and streamed. Text only: no engine, no pack.
Test cases follow PierpaoloPernici's community port."""
import unittest
from pathlib import Path

from serve.frontend import TemplateRequestError, openai_to_messages
from serve.models import dialect_for
from serve.models.museglimmer import (EOM, EOT, END_TEXT, FRAMING, IMAGE_PAD, M_EOM, M_EOT, M_MESSAGE, M_START, MARK,
                                      MESSAGE, START, VIDEO_PAD, GlimmerParser, MuseGlimmer)
from serve.tests.support import merged

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "museglimmer_chat_template.jinja").read_text(encoding="utf-8")
WEATHER = [{"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "n": {"type": "integer"}, "opts": {"type": "object"}}, "required": ["city"]}}]


def written(text):
    """`text` as the Detokenizer passes it on when each framing token's spelling in it was the token itself."""
    for tag in FRAMING:
        text = text.replace(tag, MARK[tag])
    return text


def parse(text, chunk=None, tools=None, thinking=True):
    return parse_written(written(text), chunk, tools, thinking)


def parse_written(text, chunk=None, tools=None, thinking=True):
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

    def test_a_call_cut_in_the_middle_is_not_text(self):
        whole = ("<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                 "</atem:invoke>\n</atem:function_calls>")
        head = " to=commentary" + MESSAGE + "Looking." + EOM + START + "assistant to=get_weather" + MESSAGE
        for end in (0, 10, whole.index("Paris") + 2, whole.index("</atem:invoke>")):
            for chunk in (None, 1, 7):
                events = parse(head + whole[:end], chunk, WEATHER)
                self.assertEqual(merged(events), [("content", "Looking.")], (end, chunk))
                self.assertFalse([e for e in events if e.kind in ("tool_start", "tool_args", "tool_call")], (end, chunk))

    def test_plain_text_and_cut_off(self):
        self.assertEqual(merged(parse("plain words")), [("content", "plain words")])
        self.assertEqual(merged(parse(" to=user" + MESSAGE + "cut off")), [("content", "cut off")])

    def test_without_tools_the_call_body_is_content(self):
        events = parse(" to=get_weather" + MESSAGE + "<atem:function_calls>" + EOT, tools=None)
        self.assertFalse([e for e in events if e.kind in ("tool_start", "tool_call")])
        self.assertEqual(merged(events), [("content", "<atem:function_calls>")])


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

    def _run(self, replies, thinking, budget=0):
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
        for kind, x in svc.run(ids, thinking, self.TWO_TOOLS, 240, sampling, threading.Event(), force=force):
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
        # budget wrap (header is 9 bytes, so 2 passes before wrap)
        tok_b, calls_b, events_b, done_b, gpk_b, rk_b = self._run(
            [" to=self" + MESSAGE + "long thought " * 3, "more thought", call], thinking=True, budget=30)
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
