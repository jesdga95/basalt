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


class ThinkingWrapUp(unittest.TestCase):
    """Issue #3523: Muse Glimmer closes thinking with a wrap-up cue, opens to=user<|message|> when no tools are
    offered, and catches a reopened to=self<|message|> when tools kept the recipient open."""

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
             answer_room=0):
        import threading
        from serve.service import Service
        tok = self.GlimmerByteTok()
        eng = self.ScriptEngine(tok, replies)
        d = MuseGlimmer()
        svc = Service(eng, tok, d.template(TEMPLATE), dialect=d)
        svc.reasoning_wrap_up_mode = wrap_up_mode
        svc.thinking_max_codeblocks = max_codeblocks
        svc.answer_room = answer_room
        ids = tok.encode(d.template(TEMPLATE).render(
            [{"role": "user", "content": "hi"}], tools=tools, add_generation_prompt=True,
            current_date="2026-01-02", reasoning_effort="high"), parse_special=True)
        sampling = {"reasoning_budget_tokens": reasoning_budget} if reasoning_budget else {}
        events, done = [], None
        for kind, x in svc.run(ids, True, tools, max_new, sampling, threading.Event()):
            if kind == "event":
                events.append(x)
            elif kind == "done":
                done = x
        return eng.prompts, events, done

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


if __name__ == "__main__":
    unittest.main()
