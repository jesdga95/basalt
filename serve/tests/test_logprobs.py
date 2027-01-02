"""OpenAI `logprobs` / `top_logprobs`: the request check, the engine's P and BP lines, and the entries the API returns.

The real ProcessEngine, Service and HTTP handler run over the fake engine of test_parallel, solo and in batch slots."""
import json
import threading
import unittest
import urllib.error
import urllib.request

from serve.api import logprobs
from serve.api.anthropic import anthropic_collect, anthropic_events
from serve.api.openai import openai_chunks, openai_collect
from serve.api.responses import Assembler, ResponsesError, requested_logprobs
from serve.frontend import Event, ToolCall
from serve.tests import test_parallel


class Check(unittest.TestCase):
    def test_fields(self):
        self.assertIsNone(logprobs.checked({}))
        self.assertIsNone(logprobs.checked({"logprobs": False}))
        self.assertEqual(logprobs.checked({"logprobs": True}), 0)
        self.assertEqual(logprobs.checked({"logprobs": True, "top_logprobs": 20}), 20)
        for bad in ({"logprobs": "yes"}, {"logprobs": True, "top_logprobs": 21}, {"logprobs": True, "top_logprobs": -1},
                    {"logprobs": True, "top_logprobs": 2.0}, {"logprobs": True, "top_logprobs": True},
                    {"top_logprobs": 3}, {"logprobs": False, "top_logprobs": 3}):
            with self.assertRaises(ValueError):
                logprobs.checked(bad)

    def test_engine_key(self):
        self.assertEqual(logprobs.engine_key(None), "")
        self.assertEqual(logprobs.engine_key(0), " logprobs=0")
        self.assertEqual(logprobs.engine_key(5), " logprobs=5")

    def test_gen_line(self):
        from serve.engine.process import ProcessEngine
        base = {"temperature": 0.7, "top_p": 0.9, "seed": 3}
        self.assertNotIn("logprobs", ProcessEngine.sampling_keys(base))                       # unasked: the line as before
        self.assertNotIn("logprobs", ProcessEngine.sampling_keys({**base, logprobs.REQUEST_KEY: None}))
        self.assertEqual(ProcessEngine.sampling_keys({**base, logprobs.REQUEST_KEY: 4}),
                         ProcessEngine.sampling_keys(base) + " logprobs=4")

    def test_line_and_token(self):
        parsed = logprobs.parse_line("7 -0.5 7:-0.5 9:-1.25".split())
        self.assertEqual(parsed, (7, -0.5, [(7, -0.5), (9, -1.25)]))
        self.assertIsNone(logprobs.parse_line(["7"]))
        t = logprobs.token(7, parsed)
        self.assertEqual(t, 7)
        self.assertEqual(t.lp, (-0.5, [(7, -0.5), (9, -1.25)]))
        self.assertIsNone(getattr(logprobs.token(8, parsed), "lp", None))   # a line for another id is not this pick's


def lp(token, value=-0.5):
    return {"token": token, "logprob": value, "bytes": list(token.encode()), "top_logprobs": []}


class FakeService:
    """Service.run's events for a reply that thinks, answers and makes two calls."""
    model = "m"

    def run(self, *a, **kw):
        a, b = ToolCall("read", {"path": "x"}), ToolCall("bash", {"cmd": "ls"})
        yield "logprobs", ("reasoning", lp("hm"), None)
        yield "event", Event("reasoning", "hm")
        yield "logprobs", ("content", lp("Hi"), None)
        yield "event", Event("content", "Hi")
        yield "logprobs", ("tool", lp("<call"), 0)
        yield "logprobs", ("tool", lp(">", -2.0), 0)
        yield "event", Event("tool_call", call=a)
        yield "logprobs", ("tool", lp("<call"), 1)
        yield "event", Event("tool_call", call=b)
        yield "done", {"finish": "stop", "completion_tokens": 6}


class Channels(unittest.TestCase):
    def test_allowed_tools_remap_stream_and_logprobs(self):
        from serve.api.openai import chat_tool_choice

        choice = {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "bash"}]}
        req = {"tool_choice": choice, logprobs.REQUEST_KEY: 0}
        declared = [{"name": "read"}, {"name": "bash"}]
        offered, mode, _ = chat_tool_choice(req, declared)
        self.assertEqual((offered, mode), ([{"name": "bash"}], "auto"))
        chunks = list(openai_chunks(FakeService(), req, [1, 2], True, offered, 64, None))
        calls = [call for c in chunks for ch in c["choices"] for call in ch["delta"].get("tool_calls", [])]
        self.assertEqual([(c["index"], c["function"]["name"]) for c in calls], [(0, "bash")])
        result = openai_collect(iter(chunks))["choices"][0]
        self.assertEqual(result["finish_reason"], "tool_calls")
        self.assertEqual(result["logprobs"]["tool_calls"], [{"index": 0, "content": [lp("<call")]}])
        with self.assertRaises(ValueError):
            chat_tool_choice(req, [{"name": "read"}])

    def test_reasoning_and_tool_calls(self):
        r = openai_collect(openai_chunks(FakeService(), {logprobs.REQUEST_KEY: 0}, [1, 2], True, [], 64, None))
        part = r["choices"][0]["logprobs"]
        self.assertEqual([e["token"] for e in part["content"]], ["Hi"])
        self.assertEqual([e["token"] for e in part["reasoning_content"]], ["hm"])
        self.assertEqual([(t["index"], [e["token"] for e in t["content"]]) for t in part["tool_calls"]],
                         [(0, ["<call", ">"]), (1, ["<call"])])
        self.assertEqual(r["choices"][0]["finish_reason"], "tool_calls")

    def test_off(self):
        r = openai_collect(openai_chunks(FakeService(), {}, [1, 2], True, [], 64, None))
        self.assertNotIn("logprobs", r["choices"][0])
        m = anthropic_collect(anthropic_events(FakeService(), {}, [1, 2], True, [], 64, None))
        self.assertNotIn("logprobs", m)
        self.assertTrue(all("logprobs" not in e for _, e in anthropic_events(FakeService(), {}, [1, 2], True, [], 64, None)))

    def test_anthropic(self):
        events = list(anthropic_events(FakeService(), {logprobs.REQUEST_KEY: 0}, [1, 2], True, [], 64, None))
        deltas = [e for name, e in events if name == "content_block_delta"]
        self.assertEqual([[x["token"] for x in e["logprobs"]] for e in deltas], [["hm"], ["Hi"], ["<call", ">"], ["<call"]])
        m = anthropic_collect(iter(events))
        self.assertEqual([b["type"] for b in m["content"]], ["thinking", "text", "tool_use", "tool_use"])
        part = m["logprobs"]
        self.assertEqual([e["token"] for e in part["content"]], ["Hi"])
        self.assertEqual([e["token"] for e in part["reasoning_content"]], ["hm"])
        self.assertEqual([(t["index"], [e["token"] for e in t["content"]]) for t in part["tool_calls"]],
                         [(0, ["<call", ">"]), (1, ["<call"])])

    def test_openai_collect_logprobs_many_chunks(self):
        # verifies linear-time accumulation across thousands of chunks
        n = 4000
        chunks = [{"id": "c", "created": 1, "model": "m",
                   "choices": [{"index": 0, "delta": {"content": "a"}, "finish_reason": None,
                                "logprobs": {"content": [lp("a")]}}]} for _ in range(n)]
        chunks.append({"id": "c", "created": 1, "model": "m",
                       "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 1, "completion_tokens": n, "total_tokens": n + 1}})
        out = openai_collect(chunks)
        self.assertEqual(len(out["choices"][0]["logprobs"]["content"]), n)
        self.assertEqual(len(out["choices"][0]["message"]["content"]), n)


class ChannelRules(unittest.TestCase):
    """Channels over a parser's states and events, token by token, as Service.run feeds it."""

    def test_thinking_answer_and_held_tokens(self):
        c, out = logprobs.Channels(thinking=True), []
        out += c.token(lp("Let"), "reasoning", "reasoning", [Event("reasoning", "Let")])
        out += c.token(lp("</th"), "reasoning", "reasoning", [])             # a held piece of the close
        out += c.token(lp("ink>"), "reasoning", "content", [])               # the close: in neither text
        out += c.token(lp("\n\n"), "content", "content", [])                # the blank after it: held
        out += c.token(lp("Hi"), "content", "content", [Event("content", "Hi")])
        self.assertEqual([(ch, e["token"]) for ch, e, _ in out], [("reasoning", "Let"), ("content", "Hi")])

    def test_held_reasoning_text_goes_with_the_close(self):
        c = logprobs.Channels(thinking=True)
        self.assertEqual(c.token(lp("\n"), "reasoning", "reasoning", []), [])
        out = c.token(lp("</think>"), "reasoning", "content", [Event("reasoning", "\n")])
        self.assertEqual([(ch, e["token"]) for ch, e, _ in out], [("reasoning", "\n")])

    def test_split_reasoning_close_after_held_whitespace(self):
        from serve.models.deepseek41 import DeepseekParser

        close = "</think>"
        for gap in (" ", "\t", "\n"):
            for cut in range(len(close)):
                with self.subTest(gap=gap, cut=cut):
                    parser = DeepseekParser(thinking=True, tools=[{"name": "read"}])
                    channels, out = logprobs.Channels(True), []
                    for piece in ("plan", gap, close[:cut], close[cut:], "answer"):
                        if piece:
                            before = parser.state
                            events = parser.feed(piece)
                            out.extend(channels.token(lp(piece), before, parser.state, events))
                    out.extend(channels.finish(parser.finish()))
                    self.assertEqual([(ch, e["token"]) for ch, e, _ in out],
                                     [("reasoning", "plan"), ("reasoning", gap), ("content", "answer")])

    def test_split_reasoning_close_and_next_opener_share_a_token(self):
        from serve.models.deepseek41 import DeepseekParser

        parser = DeepseekParser(thinking=True, tools=[{"name": "read"}])
        channels = logprobs.Channels(True)
        text, tokens = [], []
        for piece in ("plan", " ", "</th", "ink><"):
            before = parser.state
            events = parser.feed(piece)
            text.extend(ev.text for ev in events if ev.kind == "reasoning")
            entries = channels.token(lp(piece), before, parser.state, events)
            tokens.extend(e["token"] for ch, e, _ in entries if ch == "reasoning")
        self.assertEqual("".join(text), "plan ")
        self.assertEqual("".join(tokens), "".join(text))

    def test_held_literal_before_a_complete_reasoning_close(self):
        from serve.models.mistral5 import Mistral5Parser

        for literal in ("<", "</", "</s"):
            with self.subTest(literal=literal):
                parser = Mistral5Parser()
                parser.feed("[THINK]a")
                channels = logprobs.Channels(True)
                events = parser.feed(literal)
                self.assertEqual(channels.token(lp(literal), "reasoning", parser.state, events), [])
                events = parser.feed("[/THINK]")
                self.assertEqual([(ev.kind, ev.text) for ev in events], [("reasoning", literal)])
                out = channels.token(lp("[/THINK]"), "reasoning", parser.state, events)
                self.assertEqual([(ch, e["token"]) for ch, e, _ in out], [("reasoning", literal)])

    def test_calls_and_their_markup(self):
        a, b = ToolCall("read", {}), ToolCall("bash", {})
        c, out = logprobs.Channels(thinking=False), []
        out += c.token(lp("\n\n"), "content", "content", [])
        out += c.token(lp("<calls>"), "content", "call", [])
        out += c.token(lp("<invoke read>"), "call", "call", [Event("tool_start", call=a)])
        out += c.token(lp("</invoke>"), "call", "call", [Event("tool_call", call=a)])
        out += c.token(lp("<invoke bash>"), "call", "call", [])
        out += c.token(lp("</invoke>"), "call", "call", [Event("tool_call", call=b)])
        out += c.token(lp("</calls>"), "call", "content", [])
        out += c.finish([])
        self.assertEqual([(ch, i, e["token"]) for ch, e, i in out],
                         [("tool", 0, "\n\n"), ("tool", 0, "<calls>"), ("tool", 0, "<invoke read>"),
                          ("tool", 0, "</invoke>"), ("tool", 1, "<invoke bash>"), ("tool", 1, "</invoke>"),
                          ("tool", 1, "</calls>")])

    def test_written_by_the_server(self):
        c = logprobs.Channels(thinking=True)
        out = c.token(lp("hm"), "reasoning", "reasoning", [])
        out += c.token(None, "reasoning", "content", [Event("reasoning", "hm")])   # the budget's close
        self.assertEqual([(ch, e["token"]) for ch, e, _ in out], [("reasoning", "hm")])

    def test_finish_after_unclosed_tool_start_keeps_call_index(self):
        # call 0 opened (tool_start) and cut off before tool_call: index must stay 0, never -1
        a, b = ToolCall("read", {}), ToolCall("bash", {})
        c = logprobs.Channels(thinking=False)
        out = c.token(lp("<call"), "call", "call", [Event("tool_start", call=a)])
        out += c.token(lp("arg"), "call", "call", [])
        out += c.finish([])
        self.assertEqual([(ch, i, e["token"]) for ch, e, i in out], [("tool", 0, "<call"), ("tool", 0, "arg")])
        # call 0 done, call 1 opened and cut off: pending tokens belong to call 1, not call 0
        c2 = logprobs.Channels(thinking=False)
        out2 = c2.token(lp("<a"), "call", "call", [Event("tool_start", call=a)])
        out2 += c2.token(lp("/>"), "call", "call", [Event("tool_call", call=a)])
        out2 += c2.token(lp("<b"), "call", "call", [Event("tool_start", call=b)])
        out2 += c2.token(lp("tail"), "call", "call", [])
        out2 += c2.finish([])
        self.assertEqual([(ch, i, e["token"]) for ch, e, i in out2],
                         [("tool", 0, "<a"), ("tool", 0, "/>"), ("tool", 1, "<b"), ("tool", 1, "tail")])

    def test_inkling2_framing_tokens_stay_out_of_logprobs(self):
        from serve.models.inkling2 import END, END_TURN, HEADER, TEXT, THINK, TOOL_JSON, Inkling2Parser

        frame = {HEADER, THINK, TEXT, END, END_TURN}
        tools = [{"name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]

        def drive(tokens, stream_tools=True):
            p, c, out = Inkling2Parser(thinking=True, tools=tools, stream_tools=stream_tools), logprobs.Channels(True), []
            for tok in tokens:
                st0 = p.state
                evs = p.feed(tok)
                out += c.token(lp(tok), st0, p.state, evs)
            out += c.finish(p.finish())
            return out

        # Single-token specials: thinking + content (with trailing space held by _XmlCalls) + tool call + trailing header
        seq = [HEADER, THINK, "Let", " me", END,
               HEADER, TEXT, "Hi", " ", END,
               HEADER, TEXT, "there", END,
               HEADER, "search", TOOL_JSON, '{"name":"search","args":{"q":"1"}}', END,
               END, HEADER]
        for stream_tools in (True, False):
            out = drive(seq, stream_tools=stream_tools)
            leaked = [e["token"] for _, e, _ in out if e["token"] in frame]
            self.assertEqual(leaked, [], stream_tools)
            self.assertEqual("".join(e["token"] for ch, e, _ in out if ch == "reasoning"), "Let me")
            self.assertEqual("".join(e["token"] for ch, e, _ in out if ch == "content"), "Hi there")
            self.assertEqual([e["token"] for ch, e, i in out if ch == "tool" and i == 0],
                             ["search", TOOL_JSON, '{"name":"search","args":{"q":"1"}}'])

        # Split framing tokens across sub-tokens also never leak
        split_seq = ["<|mess", "age_model|>", "<|content_", "thinking|>", "hm", "<|end_", "message|>",
                     "<|mess", "age_model|>", "<|content_", "text|>", "ok", "<|end_", "message|>"]
        out2 = drive(split_seq)
        self.assertEqual([(ch, e["token"]) for ch, e, _ in out2], [("reasoning", "hm"), ("content", "ok")])
        # END_TURN fed in between stays out
        c = logprobs.Channels(thinking=True)
        self.assertEqual(c.token(lp(END_TURN), "between", "between", []), [])
        self.assertEqual(c.finish([]), [])

    def test_museglimmer_framing_tokens_stay_out_of_logprobs(self):
        from serve.models.museglimmer import EOM, EOT, MARK, MESSAGE, START, GlimmerParser

        frame = {START, MESSAGE, EOM, EOT, " to", "=", "self", "user", "assistant", "search"}
        tools = [{"name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]
        call_body = ('<atem:function_calls>\n<atem:invoke name="search">\n'
                     '<atem:parameter name="q">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')

        def drive(tokens, stream_tools=True):
            p, c, out = GlimmerParser(thinking=True, tools=tools, stream_tools=stream_tools), logprobs.Channels(True), []
            for tok in tokens:
                st0 = p.state
                evs = p.feed(MARK.get(tok, tok))     # a framing token reaches the parser as its mark
                out += c.token(lp(tok), st0, p.state, evs)
            out += c.finish(p.finish())
            return out

        seq = [" to", "=", "self", MESSAGE, "Let", " me", EOM,
               START, "assistant", " to", "=", "user", MESSAGE, "Hi", " ", "there", EOM,
               START, "assistant", " to", "=", "search", MESSAGE, call_body, EOM,
               START, "assistant", " to", "=", "user", MESSAGE, "Done", EOT]
        for stream_tools in (True, False):
            out = drive(seq, stream_tools=stream_tools)
            leaked = [e["token"] for ch, e, _ in out if ch in ("reasoning", "content") and e["token"] in frame]
            self.assertEqual(leaked, [], stream_tools)
            self.assertEqual("".join(e["token"] for ch, e, _ in out if ch == "reasoning"), "Let me")
            self.assertEqual("".join(e["token"] for ch, e, _ in out if ch == "content"), "Hi thereDone")
            self.assertEqual("".join(e["token"] for ch, e, i in out if ch == "tool" and i == 0), call_body)

        # A marker's characters written as text, split over tokens, are the message's text and keep their entries
        split_seq = [" to", "=", "self", MESSAGE, "hm `", "<|e", "om|>", "`", EOM,
                     START, "assistant", " to=search", MESSAGE, call_body, EOM,
                     START, "assistant to=user", MESSAGE, "ok", EOT]
        out2 = drive(split_seq)
        self.assertEqual([(ch, e["token"]) for ch, e, _ in out2 if ch in ("reasoning", "content")],
                         [("reasoning", "hm `"), ("reasoning", "<|e"), ("reasoning", "om|>"), ("reasoning", "`"),
                          ("content", "ok")])
        self.assertEqual("".join(e["token"] for ch, e, i in out2 if ch == "tool" and i == 0), call_body)

        # Plain text with no <|message|> terminated by EOT keeps its text tokens in content logprobs.
        out3 = drive(["Hello", " world", EOT])
        self.assertEqual([(ch, e["token"]) for ch, e, _ in out3], [("content", "Hello"), ("content", " world")])

        # Overlong text (>512 chars) with no <|message|> falls back to content and keeps its held tokens.
        long_seq = ["a" * 300, "b" * 250, EOT]
        out4 = drive(long_seq)
        self.assertEqual("".join(e["token"] for ch, e, _ in out4), "a" * 300 + "b" * 250)

        # Standalone EOT fed in header emits nothing.
        c = logprobs.Channels(thinking=True)
        self.assertEqual(c.token(lp(EOT), "header", "header", []), [])
        self.assertEqual(c.finish([]), [])


class Responses(unittest.TestCase):
    def test_request(self):
        self.assertIsNone(requested_logprobs({}))
        self.assertIsNone(requested_logprobs({"top_logprobs": 3}))       # OpenAI sends them only when included
        self.assertEqual(requested_logprobs({"include": ["message.output_text.logprobs"]}), 0)
        self.assertEqual(requested_logprobs({"include": ["message.output_text.logprobs"], "top_logprobs": 4}), 4)
        with self.assertRaises(ResponsesError):
            requested_logprobs({"top_logprobs": 21})

    def test_output_text(self):
        asm = Assembler({"top_logprobs": 2}, "m", 3, {}, False)
        events = asm.start()
        asm.logprob("reasoning", lp("hm"))
        events += asm.feed(Event("reasoning", "hm"))
        asm.logprob("content", lp("He"))
        asm.logprob("content", lp("llo"))
        events += asm.feed(Event("content", "Hello"))
        asm.logprob("content", lp("!"))
        events += asm.feed(Event("content", "!"))
        events += asm.finish({"finish": "stop", "completion_tokens": 4})
        deltas = [e for e in events if e["type"] == "response.output_text.delta"]
        self.assertEqual([[x["token"] for x in e["logprobs"]] for e in deltas], [["He", "llo"], ["!"]])
        done = [e for e in events if e["type"] == "response.output_text.done"][0]
        self.assertEqual([x["token"] for x in done["logprobs"]], ["He", "llo", "!"])
        final = events[-1]["response"]
        self.assertEqual(final["top_logprobs"], 2)
        msg = [o for o in final["output"] if o["type"] == "message"][0]
        self.assertEqual([x["token"] for x in msg["content"][0]["logprobs"]], ["He", "llo", "!"])
        self.assertNotIn("logprobs", [o for o in final["output"] if o["type"] == "reasoning"][0])   # not asked

    def test_reasoning_and_call_items(self):
        asm = Assembler({logprobs.REQUEST_KEY: 0}, "m", 3, {}, False)
        events = asm.start()
        asm.logprob("reasoning", lp("hm"))
        events += asm.feed(Event("reasoning", "hm"))
        call = ToolCall("read", {"path": "x"})
        asm.logprob("tool", lp("<call"), 0)
        events += asm.feed(Event("tool_start", call=call))
        asm.logprob("tool", lp("args"), 0)
        events += asm.feed(Event("tool_args", "{}", call=call))
        events += asm.feed(Event("tool_call", call=call))
        asm.logprob("tool", lp("</calls>"), 0)                  # markup after the call's event
        events += asm.finish({"finish": "stop", "completion_tokens": 4})
        out = events[-1]["response"]["output"]
        self.assertEqual([x["token"] for x in out[0]["logprobs"]], ["hm"])
        self.assertEqual([x["token"] for x in out[1]["logprobs"]], ["<call", "args", "</calls>"])
        rdelta = [e for e in events if e["type"] == "response.reasoning_text.delta"][0]
        self.assertEqual([x["token"] for x in rdelta["logprobs"]], ["hm"])
        adelta = [e for e in events if e["type"] == "response.function_call_arguments.delta"][0]
        self.assertEqual([x["token"] for x in adelta["logprobs"]], ["<call", "args"])

    def test_tool_search_call_keeps_logprobs_aligned_with_following_call(self):
        asm = Assembler({logprobs.REQUEST_KEY: 0}, "m", 3,
                        {"tool_search": (None, "tool_search", "tool_search")}, False)
        events = asm.start()
        ts = ToolCall("tool_search", {"query": "weather"})
        asm.logprob("tool", lp("TS_TOK"), 0)
        events += asm.feed(Event("tool_call", call=ts))
        asm.logprob("tool", lp("TS_END"), 0)
        gw = ToolCall("get_weather", {"city": "Paris"})
        asm.logprob("tool", lp("GW_TOK"), 1)
        events += asm.feed(Event("tool_start", call=gw))
        events += asm.feed(Event("tool_args", '{"city":"Paris"}', call=gw))
        events += asm.feed(Event("tool_call", call=gw))
        events += asm.finish({"finish": "stop", "completion_tokens": 3})
        out = events[-1]["response"]["output"]
        self.assertEqual(out[0]["type"], "tool_search_call")
        self.assertEqual([x["token"] for x in out[0]["logprobs"]], ["TS_TOK", "TS_END"])
        self.assertEqual(out[1]["type"], "function_call")
        self.assertEqual([x["token"] for x in out[1]["logprobs"]], ["GW_TOK"])

    def test_responses_flushes_residual_content_and_reasoning_logprobs(self):
        # Residual tokens held back at close() (reasoning -> message transition and end-of-stream)
        asm = Assembler({logprobs.REQUEST_KEY: 0}, "m", 3, {}, False)
        events = asm.start()
        asm.logprob("reasoning", lp("hm"))
        events += asm.feed(Event("reasoning", "hm"))
        asm.logprob("reasoning", lp("..."))               # trailing reasoning token without another delta
        asm.logprob("content", lp("Hi"))
        events += asm.feed(Event("content", "Hi"))
        asm.logprob("content", lp("!"))                   # trailing answer token held back at end-of-stream
        events += asm.finish({"finish": "stop", "completion_tokens": 4})
        r_deltas = [e for e in events if e["type"] == "response.reasoning_text.delta"]
        t_deltas = [e for e in events if e["type"] == "response.output_text.delta"]
        self.assertEqual([x["token"] for e in r_deltas for x in e["logprobs"]], ["hm", "..."])
        self.assertEqual([x["token"] for e in t_deltas for x in e["logprobs"]], ["Hi", "!"])
        t_done = [e for e in events if e["type"] == "response.output_text.done"][0]
        self.assertEqual([x["token"] for x in t_done["logprobs"]], ["Hi", "!"])
        rs, msg = events[-1]["response"]["output"]
        self.assertEqual([x["token"] for x in rs["logprobs"]], ["hm", "..."])
        self.assertEqual([x["token"] for x in msg["content"][0]["logprobs"]], ["Hi", "!"])

        # Residual tokens arriving after items already closed (before finish()) attach to last matching item
        asm2 = Assembler({logprobs.REQUEST_KEY: 0}, "m", 3, {}, False)
        events2 = asm2.start()
        asm2.logprob("reasoning", lp("r1"))
        events2 += asm2.feed(Event("reasoning", "r1"))
        asm2.logprob("content", lp("c1"))
        events2 += asm2.feed(Event("content", "c1"))
        call = ToolCall("read", {})
        events2 += asm2.feed(Event("tool_call", call=call))
        asm2.logprob("reasoning", lp("r2"))
        asm2.logprob("content", lp("c2"))
        events2 += asm2.finish({"finish": "stop", "completion_tokens": 4})
        out2 = events2[-1]["response"]["output"]
        self.assertEqual([x["token"] for x in out2[0]["logprobs"]], ["r1", "r2"])
        self.assertEqual([x["token"] for x in out2[1]["content"][0]["logprobs"]], ["c1", "c2"])
        self.assertEqual((asm2.lps, asm2.lps_reasoning), ([], []))


class Api(unittest.TestCase):
    start = test_parallel.ParallelService.start
    tearDown = test_parallel.ParallelService.tearDown

    def post(self, body, stream=False):
        body = {"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64,
                "reasoning_effort": "none", "stream": stream, **body}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read().decode()
        if not stream:
            return json.loads(raw)
        return [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: {")]

    def check_entries(self, content, entries, top):
        self.assertEqual("".join(e["token"] for e in entries), content)
        for e in entries:
            self.assertEqual(e["logprob"], -0.25)
            self.assertEqual(bytes(e["bytes"]).decode(), e["token"])
            self.assertEqual(len(e["top_logprobs"]), top)
            if top:
                self.assertEqual(e["top_logprobs"][0]["token"], e["token"])
                self.assertEqual(e["top_logprobs"][-1]["logprob"], -0.25 - 2 * (top - 1))

    def test_solo(self):
        self.start(0)
        r = self.post({"logprobs": True, "top_logprobs": 3})
        choice = r["choices"][0]
        self.assertEqual(choice["message"]["content"], "ok, done.")
        self.check_entries("ok, done.", choice["logprobs"]["content"], 3)

    def test_without_logprobs_nothing_changes(self):
        self.start(0)
        r = self.post({})
        self.assertNotIn("logprobs", r["choices"][0])
        self.assertNotIn("logprobs", r["choices"][0]["message"])

    def test_streaming(self):
        self.start(0)
        chunks = self.post({"logprobs": True}, stream=True)
        entries, text = [], ""
        for c in chunks:
            ch = c["choices"][0]
            text += ch["delta"].get("content") or ""
            if ch["delta"].get("content"):
                self.assertIn("logprobs", ch)       # a content delta carries its tokens' entries
            entries += (ch.get("logprobs") or {}).get("content") or []
        self.assertEqual(text, "ok, done.")
        self.check_entries(text, entries, 0)

    def test_batch_slots(self):
        self.start(2)
        out = {}

        def go(i):
            out[i] = self.post({"logprobs": True, "top_logprobs": 2 + i, "max_tokens": 64})
        threads = [threading.Thread(target=go, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for i, r in out.items():
            choice = r["choices"][0]
            self.assertEqual(choice["message"]["content"], "ok, done.")
            self.check_entries("ok, done.", choice["logprobs"]["content"], 2 + i)

    def test_responses_endpoint(self):
        self.start(0)
        body = {"model": "basalt", "input": "hi", "max_output_tokens": 64, "reasoning": {"effort": "none"},
                "include": ["message.output_text.logprobs"], "top_logprobs": 2}
        req = urllib.request.Request(self.base + "/v1/responses", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            out = json.loads(r.read().decode())
        part = [o for o in out["output"] if o["type"] == "message"][0]["content"][0]
        self.assertEqual(part["text"], "ok, done.")
        self.check_entries("ok, done.", part["logprobs"], 2)

    def messages(self, body, stream=False):
        body = {"model": "basalt", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}], "stream": stream, **body}
        req = urllib.request.Request(self.base + "/v1/messages", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read().decode()
        return [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: {")] if stream else json.loads(raw)

    def test_anthropic_messages(self):
        self.start(0)
        m = self.messages({"logprobs": True, "top_logprobs": 2})
        text = "".join(b.get("text", "") for b in m["content"])
        self.assertEqual(text, "ok, done.")
        self.check_entries(text, m["logprobs"]["content"], 2)
        events = self.messages({"logprobs": True}, stream=True)
        deltas = [e for e in events if e["type"] == "content_block_delta"]
        self.check_entries(text, [x for e in deltas if e["delta"]["type"] == "text_delta" for x in e["logprobs"]], 0)
        # the fake ends inside the thinking: the server closes it, and its own newline has no entry
        thought = "".join(e["delta"]["thinking"] for e in deltas if e["delta"]["type"] == "thinking_delta").rstrip("\n")
        self.check_entries(thought, [x for e in deltas if e["delta"]["type"] == "thinking_delta" for x in e["logprobs"]], 0)
        self.assertNotIn("logprobs", self.messages({}))
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.messages({"top_logprobs": 2})
        self.assertEqual(e.exception.code, 400)

    def test_stop_string(self):
        self.start(0)
        r = self.post({"logprobs": True, "stop": [" done"]})
        choice = r["choices"][0]
        self.assertEqual(choice["message"]["content"], "ok,")
        self.check_entries("ok,", choice["logprobs"]["content"], 0)

    def test_responses_streaming(self):
        self.start(0)
        body = {"model": "basalt", "input": "hi", "max_output_tokens": 64, "reasoning": {"effort": "none"}, "stream": True,
                "include": ["message.output_text.logprobs"], "top_logprobs": 1}
        req = urllib.request.Request(self.base + "/v1/responses", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            events = [json.loads(l[6:]) for l in r.read().decode().splitlines() if l.startswith("data: {")]
        deltas = [e for e in events if e["type"] == "response.output_text.delta"]
        text = "".join(e["delta"] for e in deltas)
        self.assertEqual(text, "ok, done.")
        self.check_entries(text, [x for e in deltas for x in e["logprobs"]], 1)
        done = [e for e in events if e["type"] == "response.output_text.done"][0]
        self.check_entries(text, done["logprobs"], 1)

    def test_bad_request(self):
        self.start(0)
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post({"top_logprobs": 2})
        self.assertEqual(e.exception.code, 400)
        self.assertIn("top_logprobs", json.loads(e.exception.read().decode())["error"]["message"])

    def test_engine_refusal_is_a_400(self):
        self.start(0)
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post({"logprobs": True, "messages": [{"role": "user", "content": "PIPELINED"}]})
        self.assertEqual(e.exception.code, 400)
        self.assertIn("pipelined", json.loads(e.exception.read().decode())["error"]["message"])
        self.assertEqual(self.post({})["choices"][0]["message"]["content"], "ok, done.")   # the engine serves on


class ToolMarkupHoldLogprobs(unittest.TestCase):
    """ToolMarkupHold defers parser.finish() and hold.release() until lp_channels.finish() runs, and clears dropped
    dead-markup logprobs on retry."""

    TOOLS = [{"name": "ping", "description": "d", "parameters": {"type": "object", "properties": {}}}]

    def _run_service(self, scripts, stream=False):
        from pathlib import Path
        from serve.frontend import ChatTemplate
        from serve.service import Service
        from serve.util.text import ByteTokenizer

        class RawBytes(ByteTokenizer):
            def token_bytes(self, tid):
                return bytes([tid]) if tid < 256 else self.decode([tid]).encode()

        root = Path(__file__).resolve().parents[2]
        tok = RawBytes()
        queue = list(scripts)
        prompts = []

        class LpEngine:
            max_context = 200000

            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                prompts.append(list(ids))
                text = queue.pop(0)
                for tid in tok.encode(text, parse_special=True)[:max_new]:
                    t = logprobs.Token(tid)
                    t.lp = (-0.25, [(tid, -0.25)])
                    yield t

        svc = Service(LpEngine(), tok, ChatTemplate.from_file(root / "serve/chat_template.jinja"))
        req = {"stream": stream, logprobs.REQUEST_KEY: 1}
        chunks = openai_chunks(svc, req, tok.encode("hi"), False, self.TOOLS, 2000, threading.Event())
        out = list(chunks) if stream else openai_collect(chunks)
        return out, prompts

    def test_trailing_bracket_after_tool_call_stays_in_content_logprobs(self):
        call = "<tool_call>\n<function=ping>\n</function>\n</tool_call><"
        out, _ = self._run_service([call], stream=False)
        choice = out["choices"][0]
        self.assertEqual(choice["message"]["content"], "<")
        self.assertEqual([e["token"] for e in choice["logprobs"]["content"]], ["<"])
        tc_tokens = [e["token"] for e in choice["logprobs"]["tool_calls"][0]["content"]]
        self.assertEqual(tc_tokens[-1], ">")
        self.assertNotIn("<", tc_tokens[-2:])

    def test_streaming_partial_opener_carries_logprobs_on_its_content_chunk(self):
        chunks, _ = self._run_service(["hi <tool"], stream=True)
        seen = []
        for c in chunks:
            ch = c["choices"][0]
            txt = ch["delta"].get("content") or ""
            lps = [e["token"] for e in ((ch.get("logprobs") or {}).get("content") or [])]
            if txt == "<tool":
                self.assertEqual(lps, ["<", "t", "o", "o", "l"])
            elif not txt and lps:
                self.fail(f"unexpected empty-delta chunk carrying content logprobs: {c}")
            seen.append((txt, lps))
        self.assertIn("<tool", [t for t, _ in seen])

    def test_retry_keeps_dsml_logprobs_only_with_the_original_text(self):
        from serve.tests.test_tool_markup_retry import DSML_BLOCK

        prefix = "<tool_call>\nprose\n"
        for retry in ("", "ok"):
            with self.subTest(retry=retry):
                out, prompts = self._run_service([prefix + DSML_BLOCK, retry])
                self.assertEqual(len(prompts), 2)
                choice = out["choices"][0]
                text = prefix + (retry or DSML_BLOCK)
                self.assertEqual(choice["message"]["content"], text)
                raw = bytes(b for e in choice["logprobs"]["content"] for b in e["bytes"])
                self.assertEqual(raw, text.encode())

    def test_dead_markup_retry_drops_dead_tokens_and_keeps_prose_logprobs(self):
        call = "<tool_call>\n<function=ping>\n</function>\n</tool_call>"
        # Pure dead markup (dead[0] == 0): dropped markup tokens must not leak into retry reply logprobs.
        pure_dead = "<tool_call>\nnot-a-call\n</tool_call>"
        out, prompts = self._run_service([pure_dead, call], stream=False)
        self.assertEqual(len(prompts), 2)
        choice = out["choices"][0]
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "ping")
        self.assertEqual(choice["logprobs"]["content"], [])
        self.assertEqual("".join(e["token"] for e in choice["logprobs"]["tool_calls"][0]["content"]), call)

        # Prose before dead markup: prose logprobs stay aligned with prose; dead markup logprobs are dropped.
        with_prose = (
            "first part.\n```\n```python\ncode\n```\n<tool_call>...</tool_call>\n```\nsecond part.\n\n"
            "<tool_call>\nnot-a-call\n</tool_call>"
        )
        out2, prompts2 = self._run_service([with_prose, "ok"], stream=False)
        self.assertEqual(len(prompts2), 2)
        choice2 = out2["choices"][0]
        content = choice2["message"]["content"]
        self.assertNotIn("not-a-call", content)
        self.assertIn("first part.", content)
        self.assertIn("second part.", content)
        self.assertTrue(content.endswith("ok"))
        lp_text = "".join(e["token"] for e in choice2["logprobs"]["content"])
        self.assertEqual(lp_text, content)

        # dead[0] > 0 inside hold.held: hold.split(dead[0]) emits held prose before the dead block while drop() drops it.
        held_prose = "<tool_call>\nprose\n<tool_call>\nnot-a-call\n</tool_call>"
        out3, prompts3 = self._run_service([held_prose, "ok"], stream=False)
        self.assertEqual(len(prompts3), 2)
        choice3 = out3["choices"][0]
        content3 = choice3["message"]["content"]
        self.assertIn("prose", content3)
        self.assertNotIn("not-a-call", content3)
        self.assertTrue(content3.endswith("ok"))
        lp_text3 = "".join(e["token"] for e in choice3["logprobs"]["content"])
        self.assertEqual(lp_text3, content3)
        self.assertNotIn("not-a-call", lp_text3)


class DroppedCallLogprobs(unittest.TestCase):
    TOOLS = [{"name": "ping", "description": "d", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]

    def _run_dialect(self, dialect, script, max_tokens=2000, stream=False, tok=None):
        from pathlib import Path
        from serve.frontend import ChatTemplate
        from serve.service import Service
        from serve.util.text import ByteTokenizer

        root = Path(__file__).resolve().parents[2]
        tok = tok or ByteTokenizer()

        class LpEngine:
            max_context = 200000

            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                for tid in tok.encode(script, parse_special=True)[:max_new]:
                    t = logprobs.Token(tid)
                    t.lp = (-0.25, [(tid, -0.25)])
                    yield t

        svc = Service(LpEngine(), tok, ChatTemplate.from_file(root / "serve/chat_template.jinja"), dialect=dialect)
        req = {"stream": stream, logprobs.REQUEST_KEY: 1}
        chunks = openai_chunks(svc, req, tok.encode("hi"), False, self.TOOLS, max_tokens, threading.Event())
        return list(chunks) if stream else openai_collect(chunks)

    def test_museglimmer_truncated_call_drops_pending_logprobs(self):
        from serve.models.museglimmer import END_TEXT, EOM, EOT, MESSAGE, START, MuseGlimmer
        from serve.util.text import ByteTokenizer

        # Give MuseGlimmer specials single token ids so Service.stop_ids does not treat raw ASCII bytes as stops.
        class GlimmerByteTok(ByteTokenizer):
            SPECIALS = {s: 300 + i for i, s in enumerate((START, MESSAGE, EOM, EOT, END_TEXT))}
            INV = {v: k for k, v in SPECIALS.items()}

            def encode(self, text, parse_special=False):
                if not parse_special:
                    return super().encode(text, False)
                out, i = [], 0
                while i < len(text):
                    hit = next((s for s in self.SPECIALS if text.startswith(s, i)), None)
                    if hit:
                        out.append(self.SPECIALS[hit])
                        i += len(hit)
                    else:
                        out.extend(super().encode(text[i], False))
                        i += 1
                return out

            def decode(self, ids):
                return "".join(self.INV[i] if i in self.INV else super().decode([i]) for i in ids)

            def token_bytes(self, tid):
                return self.INV[tid].encode("utf-8") if tid in self.INV else bytes([tid])

        gtok = GlimmerByteTok()
        truncated = " to=ping" + MESSAGE + '<atem:function_calls>\n<atem:invoke name="ping">'
        for stream in (False, True):
            out = self._run_dialect(MuseGlimmer(), truncated, stream=stream, tok=gtok)
            if stream:
                content = [e["token"] for c in out for e in ((c["choices"][0].get("logprobs") or {}).get("content") or [])]
                tools = [t for c in out for t in ((c["choices"][0].get("logprobs") or {}).get("tool_calls") or [])]
                self.assertEqual(content, [])
                self.assertEqual(tools, [])
            else:
                choice = out["choices"][0]
                self.assertIsNone(choice["message"]["content"])
                self.assertEqual(choice["logprobs"]["content"], [])
                self.assertNotIn("tool_calls", choice["logprobs"])

        first_body = '<atem:function_calls>\n<atem:invoke name="ping">\n<atem:parameter name="q">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
        two = (" to=ping" + MESSAGE + first_body + EOM +
               START + "assistant to=ping" + MESSAGE + '<atem:function_calls>\n<atem:invoke name="ping">cut')
        out2 = self._run_dialect(MuseGlimmer(), two, stream=False, tok=gtok)
        choice2 = out2["choices"][0]
        self.assertEqual(choice2["logprobs"]["content"], [])
        self.assertEqual([t["index"] for t in choice2["logprobs"]["tool_calls"]], [0])
        self.assertEqual("".join(e["token"] for e in choice2["logprobs"]["tool_calls"][0]["content"]), first_body)

    def test_qwen_capped_call_drops_pending_logprobs(self):
        first = '<tool_call>\n<function=ping>\n<parameter=q>1</parameter>\n</function>\n</tool_call>'
        cut = '<tool_call>\n<function=ping>\n<parameter=q>hello'
        out = self._run_dialect(None, cut, max_tokens=len(cut), stream=False)
        choice = out["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        self.assertEqual(choice["logprobs"]["content"], [])
        self.assertNotIn("tool_calls", choice["logprobs"])

        both = first + cut
        standalone = self._run_dialect(None, first, max_tokens=len(first), stream=False)
        standalone_tc0 = [e["token"] for e in standalone["choices"][0]["logprobs"]["tool_calls"][0]["content"]]
        out2 = self._run_dialect(None, both, max_tokens=len(both), stream=False)
        choice2 = out2["choices"][0]
        self.assertEqual(choice2["finish_reason"], "length")
        self.assertEqual(choice2["logprobs"]["content"], [])
        self.assertEqual([t["index"] for t in choice2["logprobs"]["tool_calls"]], [0])
        tc0 = [e["token"] for e in choice2["logprobs"]["tool_calls"][0]["content"]]
        self.assertEqual(tc0, standalone_tc0)


if __name__ == "__main__":
    unittest.main()
