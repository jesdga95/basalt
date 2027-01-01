"""Muse Glimmer bare zero-argument tool-call synthesis and guards (empty messages addressed with `to=TOOL`)."""
import json
import threading
import unittest

from serve.api.grammar import REQUEST_KEY as GRAMMAR_KEY, grammar_spec
from serve.api.openai import openai_chunks, openai_collect
from serve.models.mistral5 import ARGS as M5_ARGS, CALL as M5_CALL, EOS as M5_EOS, Mistral5
from serve.models.museglimmer import CALLS, CALLS_END, EOM, EOT, MESSAGE, START, GlimmerParser, MuseGlimmer
from serve.service import Service
from serve.tests import test_museglimmer_dialect as _mg


def _collect_openai(chunks, stream: bool) -> tuple[str | None, list[tuple[str, dict]], str]:
    if stream:
        items = list(chunks)
        finish = items[-1]["choices"][0]["finish_reason"]
        by_idx = {}
        content = []
        for c in items:
            delta = c["choices"][0]["delta"]
            if delta.get("content"):
                content.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                ent = by_idx.setdefault(tc["index"], {"name": "", "args": ""})
                fn = tc.get("function") or {}
                if fn.get("name"):
                    ent["name"] = fn["name"]
                if fn.get("arguments"):
                    ent["args"] += fn["arguments"]
        return finish, [(by_idx[i]["name"], json.loads(by_idx[i]["args"])) for i in sorted(by_idx)], "".join(content)
    out = openai_collect(chunks)
    finish = out["choices"][0]["finish_reason"]
    msg = out["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    return finish, [(tc["function"]["name"], json.loads(tc["function"]["arguments"])) for tc in tcs], msg.get("content") or ""


class _CancelAfterTextEngine(_mg.RequiredMultiTool.RecordingEngine):
    def __init__(self, tok, text, cancel_ev):
        super().__init__(tok, [text])
        self.cancel_ev = cancel_ev

    def generate(self, ids_, max_new, sampling, cancel, embeddings=None, session=None):
        for t in self.tok.encode(self.replies[0], parse_special=True):
            yield t
        self.cancel_ev.set()


class _Mistral5ByteTok:
    SPECIAL = (M5_CALL, M5_ARGS, M5_EOS)

    def __init__(self):
        self.s2i = {s: 256 + i for i, s in enumerate(self.SPECIAL)}
        self.i2s = {v: k for k, v in self.s2i.items()}
        self.eos_id = self.s2i[M5_EOS]

    def piece_id(self, s):
        return self.s2i.get(s, -1)

    def encode(self, text, parse_special=True):
        out, i = [], 0
        while i < len(text):
            if parse_special:
                hit = next((s for s in self.SPECIAL if text.startswith(s, i)), None)
                if hit is not None:
                    out.append(self.s2i[hit])
                    i += len(hit)
                    continue
            out.extend(text[i].encode("utf-8"))
            i += 1
        return out

    def decode(self, ids, skip_special=False):
        buf, out = bytearray(), []
        for t in ids:
            if t >= 256:
                if buf:
                    out.append(buf.decode("utf-8", "replace"))
                    buf.clear()
                if not skip_special:
                    out.append(self.i2s[t])
            else:
                buf.append(t)
        if buf:
            out.append(buf.decode("utf-8", "replace"))
        return "".join(out)


class BareZeroArgToolCall(unittest.TestCase):
    """An empty message with a strict `to=TOOL` header whose schema clearly permits `{}` emits a `{}` call,
    guarded against token caps, cancellation, named `tool_choice` mismatches, single-call limits, and synthetic closes."""

    ZERO_ARG = [{"name": "get_trending", "description": "t",
                 "parameters": {"type": "object", "properties": {}, "required": []}}]
    OPTIONAL_ARG = [{"name": "clock", "description": "c",
                     "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}]

    def test_empty_and_whitespace_message_emits_bare_call(self):
        for body in ("", " \n "):
            for suffix in (EOT, EOM, ""):
                reply = " to=get_trending" + MESSAGE + body + suffix
                for stream_tools in (True, False):
                    for chunk in (None, 1, 3, 7):
                        events = _mg.parse(reply, chunk, self.ZERO_ARG, stream_tools=stream_tools)
                        calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
                        self.assertEqual(calls, [("get_trending", {})], (body, suffix, stream_tools, chunk))
                        self.assertFalse([e for e in events if e.kind == "content"])
                        if stream_tools:
                            self.assertEqual("".join(e.text for e in events if e.kind == "tool_args"), "{}")
                        else:
                            self.assertFalse([e for e in events if e.kind in ("tool_start", "tool_args")])

    def test_empty_message_for_declared_names_starting_with_digit_or_hyphen(self):
        for name in ("7day_trending", "-clock", "7day.trending"):
            tools = [{"name": name, "parameters": {"type": "object", "properties": {}}}]
            for end in (EOM, EOT, ""):
                for stream_tools in (True, False):
                    with self.subTest(name=name, end=end, stream_tools=stream_tools):
                        events = _mg.parse(" to=" + name + MESSAGE + end, 1, tools, stream_tools=stream_tools)
                        calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
                        self.assertEqual(calls, [(name, {})])

    def test_parallel_bare_calls_and_required_or_unknown_ignored(self):
        tools = self.ZERO_ARG + self.OPTIONAL_ARG + _mg.WEATHER
        reply = " to=get_trending" + MESSAGE + EOM + START + "assistant to=clock" + MESSAGE + EOT
        for stream_tools in (True, False):
            events = _mg.parse(reply, 3, tools, stream_tools=stream_tools)
            self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                             [("get_trending", {}), ("clock", {})])
        for recipient in ("get_weather", "no_such_tool"):
            for suffix in (EOT, ""):
                for stream_tools in (True, False):
                    events = _mg.parse(" to=" + recipient + MESSAGE + suffix, None, tools, stream_tools=stream_tools)
                    self.assertEqual(events, [], (recipient, suffix, stream_tools))

    def test_malformed_headers_do_not_synthesize_bare_call_while_valid_constrain_and_atem_work(self):
        bad_heads = (
            "clock", "assistantclock", " clock", "assistant clock",
            "assistantto=clock", " to= clock", " to=clock constrain=x trailing text", " to=clock constrain=",
        )
        for bad_head in bad_heads:
            for suffix in (EOT, EOM, ""):
                for stream_tools in (True, False):
                    events = _mg.parse(bad_head + MESSAGE + suffix, 1, self.OPTIONAL_ARG, stream_tools=stream_tools)
                    self.assertEqual(events, [], (bad_head, suffix, stream_tools))

        good_heads = (" to=clock", "assistant to=clock", " to=clock constrain=json", "assistant to=clock constrain=atem")
        for good_head in good_heads:
            for stream_tools in (True, False):
                events = _mg.parse(good_head + MESSAGE + EOT, 1, self.OPTIONAL_ARG, stream_tools=stream_tools)
                calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
                self.assertEqual(calls, [("clock", {})], (good_head, stream_tools))

        # Explicit ATEM calls keep their existing compatibility on relaxed headers.
        for relaxed_head in ("clock", "assistantto=clock"):
            explicit = relaxed_head + MESSAGE + CALLS + '<atem:invoke name="clock"></atem:invoke>' + CALLS_END + EOT
            for stream_tools in (True, False):
                events = _mg.parse(explicit, 1, self.OPTIONAL_ARG, stream_tools=stream_tools)
                calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
                self.assertEqual(calls, [("clock", {})], (relaxed_head, stream_tools))

    def test_rejecting_and_uncertain_schemas_do_not_emit_bare_call(self):
        reject_schemas = (
            {"type": "object", "properties": {"name": {"type": "string"}}, "minProperties": 1},
            {"type": "object", "allOf": [{"required": ["name"]}]},
            {"$ref": "#/$defs/args", "$defs": {"args": {"type": "object", "required": ["name"]}}},
            {"type": "object", "anyOf": [{"required": ["a"]}, {"required": ["b"]}]},
            {"type": "object", "oneOf": [{"required": ["a"]}]},
            {"type": "object", "not": {"maxProperties": 0}},
            {"type": "object", "const": {"mode": "fast"}},
            {"type": "object", "enum": [{"mode": "a"}]},
            {"type": "string"},
            {"type": None},
            {"required": None},
            {"minProperties": None},
            {"maxProperties": None},
            {"properties": None},
            {"$schema": "http://json-schema.org/draft-03/schema#",
             "properties": {"x": {"type": "string", "required": True}}},
            {"$schema": "http://example.com/custom-schema#", "type": "object"},
            {"$schema": None, "type": "object"},
            {"type": "object", "properties": {"x": {"type": "string", "required": True}}},
        )
        for schema in reject_schemas:
            tools = [{"name": "lookup", "description": "l", "parameters": schema}]
            for suffix in (EOT, ""):
                for stream_tools in (True, False):
                    for chunk in (None, 1):
                        events = _mg.parse(" to=lookup" + MESSAGE + suffix, chunk, tools, stream_tools=stream_tools)
                        self.assertEqual(events, [], (schema, suffix, stream_tools, chunk))

        allow_schemas = (
            None,
            {},
            {"type": "object", "properties": {"tz": {"type": "string"}}, "additionalProperties": False},
            {"type": "object", "minProperties": 0},
            {"type": ["object", "null"]},
            {"$schema": "http://json-schema.org/draft-07/schema#", "type": "object", "properties": {}},
            {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
             "properties": {"tz": {"type": "string"}}},
        )
        for schema in allow_schemas:
            tool = {"name": "lookup", "description": "l"}
            if schema is not None:
                tool["parameters"] = schema
            for suffix in (EOT, ""):
                for stream_tools in (True, False):
                    events = _mg.parse(" to=lookup" + MESSAGE + suffix, 1, [tool], stream_tools=stream_tools)
                    calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
                    self.assertEqual(calls, [("lookup", {})], (schema, suffix, stream_tools))

    def test_capped_and_cancelled_finish_drop_unclosed_bare_header_without_affecting_other_dialects(self):
        for stream_tools in (True, False):
            p = GlimmerParser(True, self.OPTIONAL_ARG, stream_tools=stream_tools)
            self.assertEqual(p.feed(_mg.written(" to=clock" + MESSAGE)) + p.finish(capped=True), [], stream_tools)

        tok = _mg.RequiredMultiTool.GlimmerByteTok()
        d = MuseGlimmer()
        header = " to=clock" + MESSAGE
        header_len = len(tok.encode(header, parse_special=True))
        prompt = d.template(_mg.TEMPLATE).render(
            [{"role": "user", "content": "what time is it?"}], tools=self.OPTIONAL_ARG,
            add_generation_prompt=True, current_date="2026-01-02", reasoning_effort="low")
        ids = tok.encode(prompt, parse_special=True)
        full_reply = (header + CALLS + '\n<atem:invoke name="clock">\n'
                      '<atem:parameter name="tz">UTC</atem:parameter>\n</atem:invoke>\n' + CALLS_END + EOT)

        # Token cap right after the recipient header: length, no fabricated call.
        for stream in (True, False):
            eng = _mg.RequiredMultiTool.RecordingEngine(tok, [full_reply])
            svc = Service(eng, tok, d.template(_mg.TEMPLATE), dialect=d)
            svc.answer_room = 0
            fin, calls, _ = _collect_openai(
                openai_chunks(svc, {"stream": stream}, ids, True, self.OPTIONAL_ARG, header_len, threading.Event()),
                stream,
            )
            self.assertEqual((fin, calls), ("length", []), stream)

            # Explicit EOT after the empty header still emits clock({}).
            eng2 = _mg.RequiredMultiTool.RecordingEngine(tok, [header + EOT])
            svc2 = Service(eng2, tok, d.template(_mg.TEMPLATE), dialect=d)
            svc2.answer_room = 0
            fin2, calls2, _ = _collect_openai(
                openai_chunks(svc2, {"stream": stream}, ids, True, self.OPTIONAL_ARG, 64, threading.Event()),
                stream,
            )
            self.assertEqual((fin2, calls2), ("tool_calls", [("clock", {})]), stream)

        # Cancellation right after the unclosed recipient header must not synthesize clock({}) in either mode.
        for stream in (True, False):
            cancel = threading.Event()
            eng = _CancelAfterTextEngine(tok, header, cancel)
            svc = Service(eng, tok, d.template(_mg.TEMPLATE), dialect=d)
            svc.answer_room = 0
            items = list(svc.run(ids, True, self.OPTIONAL_ARG, 64, {"stream": stream}, cancel, stream_tools=stream))
            done = next(v for k, v in items if k == "done")
            evs = [v for k, v in items if k == "event"]
            self.assertEqual(done["finish"], "cancel", stream)
            self.assertFalse([e for e in evs if e.kind in ("tool_start", "tool_args", "tool_call")], stream)

        # Other dialects with capped_finish (e.g. Mistral5) keep their existing cancel finish() behavior unchanged.
        m5 = Mistral5()
        m5_tok = _Mistral5ByteTok()
        m5_prompt = m5.template("").render([{"role": "user", "content": "weather"}], tools=_mg.WEATHER)
        m5_ids = m5_tok.encode(m5_prompt, parse_special=True)
        partial = M5_CALL + "get_weather" + M5_ARGS + '{"city":"Par'
        for stream in (True, False):
            cancel = threading.Event()
            eng = _CancelAfterTextEngine(m5_tok, partial, cancel)
            svc = Service(eng, m5_tok, m5.template(""), dialect=m5)
            svc.answer_room = 0
            items = list(svc.run(m5_ids, False, _mg.WEATHER, 64, {"stream": stream}, cancel, stream_tools=stream))
            done = next(v for k, v in items if k == "done")
            evs = [v for k, v in items if k == "event"]
            self.assertEqual(done["finish"], "cancel", stream)
            self.assertTrue(any(e.kind == "content" for e in evs), stream)

    def test_parallel_tool_calls_false_enforces_single_call_across_bare_and_atem(self):
        tok = _mg.RequiredMultiTool.GlimmerByteTok()
        d = MuseGlimmer()
        tools = self.ZERO_ARG + self.OPTIONAL_ARG + _mg.WEATHER
        prompt = d.template(_mg.TEMPLATE).render(
            [{"role": "user", "content": "run"}], tools=tools,
            add_generation_prompt=True, current_date="2026-01-02", reasoning_effort="low")
        ids = tok.encode(prompt, parse_special=True)

        atem_weather = (CALLS + '\n<atem:invoke name="get_weather">\n'
                        '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n' + CALLS_END)
        atem_clock = CALLS + '\n<atem:invoke name="clock"></atem:invoke>\n' + CALLS_END
        two_atem_same_block = (
            CALLS + '\n<atem:invoke name="clock"></atem:invoke>\n'
            '<atem:invoke name="get_trending"></atem:invoke>\n' + CALLS_END
        )

        replies = (
            ("two_bare_same", " to=clock" + MESSAGE + EOM + START + "assistant to=clock" + MESSAGE + EOT,
             [("clock", {})], [("clock", {}), ("clock", {})], ""),
            ("two_bare_diff", " to=clock" + MESSAGE + EOM + START + "assistant to=get_trending" + MESSAGE + EOT,
             [("clock", {})], [("clock", {}), ("get_trending", {})], ""),
            ("bare_then_atem", " to=clock" + MESSAGE + EOM + START + "assistant to=get_weather" + MESSAGE + atem_weather + EOT,
             [("clock", {})], [("clock", {}), ("get_weather", {"city": "Paris"})], ""),
            ("atem_then_bare", " to=get_weather" + MESSAGE + atem_weather + EOM + START + "assistant to=clock" + MESSAGE + EOT,
             [("get_weather", {"city": "Paris"})], [("get_weather", {"city": "Paris"}), ("clock", {})], ""),
            ("two_atem_one_block", " to=clock" + MESSAGE + two_atem_same_block + EOT,
             [("clock", {})], [("clock", {}), ("get_trending", {})], ""),
            ("two_atem_two_msgs", " to=clock" + MESSAGE + atem_clock + EOM + START + "assistant to=get_weather" + MESSAGE + atem_weather + EOT,
             [("clock", {})], [("clock", {}), ("get_weather", {"city": "Paris"})], ""),
            ("atem_then_noncall_text", " to=clock" + MESSAGE + atem_clock + EOM + START + "assistant to=clock" + MESSAGE + "Done." + EOM + EOT,
             [("clock", {})], [("clock", {})], "Done."),
            ("bare_then_noncall_text", " to=clock" + MESSAGE + EOM + START + "assistant to=clock" + MESSAGE + "Done." + EOM + EOT,
             [("clock", {})], [("clock", {})], "Done."),
        )

        for label, reply, want_single, want_multi, want_content in replies:
            for parallel in (False, True):
                for use_grammar in (True, False):
                    for stream in (True, False):
                        with self.subTest(case=label, parallel=parallel, grammar=use_grammar, stream=stream):
                            eng = _mg.RequiredMultiTool.RecordingEngine(tok, [reply])
                            svc = Service(eng, tok, d.template(_mg.TEMPLATE), dialect=d)
                            svc.answer_room = 0
                            req = {"stream": stream, "parallel_tool_calls": parallel}
                            if use_grammar:
                                req[GRAMMAR_KEY] = grammar_spec(True, tools, "auto", tools, None, parallel=parallel)
                            fin, calls, content = _collect_openai(
                                openai_chunks(svc, req, ids, True, tools, 512, threading.Event()),
                                stream,
                            )
                            self.assertEqual(fin, "tool_calls")
                            self.assertEqual(calls, want_single if not parallel else want_multi)
                            self.assertEqual(content, want_content)

        # In streaming mode, a blocked second call must not emit a second tool_start event.
        p = GlimmerParser(True, tools, stream_tools=True)
        d.configure_tool_calls(p, None, parallel=False)
        reply = " to=clock" + MESSAGE + EOM + START + "assistant to=get_weather" + MESSAGE + atem_weather + EOT
        evs = []
        for ch in _mg.written(reply):
            evs += p.feed(ch)
        evs += p.finish()
        self.assertEqual([e.call.name for e in evs if e.kind == "tool_start"], ["clock"])
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"], [("clock", {})])

    def test_cut_streamed_invoke_stays_open_and_uses_the_single_call_slot(self):
        # An argument reached the client, but the model never wrote the invoke close.
        reply = (" to=clock" + MESSAGE + CALLS + '<atem:invoke name="clock">'
                 '<atem:parameter name="tz">UTC</atem:parameter>' + CALLS_END + EOM
                 + START + "assistant to=get_trending" + MESSAGE + EOT)
        for parallel in (False, True):
            parser = GlimmerParser(True, self.OPTIONAL_ARG + self.ZERO_ARG, stream_tools=True)
            MuseGlimmer().configure_tool_calls(parser, None, parallel=parallel)
            events = []
            for ch in _mg.written(reply):
                events.extend(parser.feed(ch))
            events.extend(parser.finish())
            starts = [e.call.name for e in events if e.kind == "tool_start"]
            self.assertEqual(starts, ["clock", "get_trending"] if parallel else ["clock"])
            args = "".join(e.text for e in events if e.kind == "tool_args" and e.call.name == "clock")
            self.assertEqual(args, '{"tz":"UTC"')
            self.assertEqual([e.call.name for e in events if e.kind == "tool_call"],
                             ["get_trending"] if parallel else [])

    def test_named_tool_choice_rejects_mismatched_bare_call_and_prevents_duplicates(self):
        tok = _mg.RequiredMultiTool.GlimmerByteTok()
        d = MuseGlimmer()
        tools = _mg.WEATHER + self.OPTIONAL_ARG
        prompt = d.template(_mg.TEMPLATE).render(
            [{"role": "user", "content": "check"}], tools=tools,
            add_generation_prompt=True, current_date="2026-01-02", reasoning_effort="high")
        ids = tok.encode(prompt, parse_special=True)
        h_clock = " to=clock" + MESSAGE
        weather_tail = '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>' + CALLS_END + EOT
        clock_tail = "</atem:invoke>" + CALLS_END + EOT

        cases = (
            ("header_eot_force_weather", "get_weather", [h_clock + EOT, weather_tail],
             240, "tool_calls", [("get_weather", {"city": "Paris"})]),
            ("header_eom_eot_force_weather", "get_weather", [h_clock + EOM + EOT, weather_tail],
             240, "tool_calls", [("get_weather", {"city": "Paris"})]),
            ("header_eot_force_weather_no_room", "get_weather", [h_clock + EOT],
             len(tok.encode(h_clock, parse_special=True)) + 1, "length", []),
            ("header_eot_force_clock", "clock", [h_clock + EOT],
             240, "tool_calls", [("clock", {})]),
            ("header_eom_eot_force_clock", "clock", [h_clock + EOM + EOT],
             240, "tool_calls", [("clock", {})]),
            ("synthetic_close_force_clock", "clock", [" to=clock" + EOT, clock_tail],
             240, "tool_calls", [("clock", {})]),
            ("synthetic_close_force_weather", "get_weather", [" to=clock" + EOT, weather_tail],
             240, "tool_calls", [("get_weather", {"city": "Paris"})]),
        )
        for label, forced_name, replies, max_new, want_finish, want_calls in cases:
            for stream in (True, False):
                with self.subTest(case=label, stream=stream):
                    eng = _mg.RequiredMultiTool.RecordingEngine(tok, replies)
                    svc = Service(eng, tok, d.template(_mg.TEMPLATE), dialect=d)
                    svc.answer_room = 0
                    force = d.forced_opening(forced_name)
                    fin, calls, _ = _collect_openai(
                        openai_chunks(svc, {"stream": stream}, ids, True, tools, max_new,
                                      threading.Event(), force=force),
                        stream,
                    )
                    self.assertEqual((fin, calls), (want_finish, want_calls))


if __name__ == "__main__":
    unittest.main()
