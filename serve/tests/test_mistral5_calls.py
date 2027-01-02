"""Mistral 5 replies through the OpenAI-compatible server against a scripted engine (no GPU, no pack): the reasoning in
`reasoning_content`, the answer in `content`, one or several `[TOOL_CALLS]name[ARGS]{json}` calls as `tool_calls` whole and
streamed, the tool results of a follow-up turn in the prompt, tool_choice, and the effort mapping."""
import json
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

from serve.api import logprobs, responses
from serve.api.anthropic import anthropic_collect
from serve.api.openai import openai_chunks, openai_collect
from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models.mistral5 import EOS, Mistral5, Mistral5Template
from serve.service import Service
from serve.util.text import ByteTokenizer

SPECIALS = ["<s>", EOS, "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
            "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[THINK]", "[/THINK]",
            "[TOOL_CALLS]", "[ARGS]", "[IMG]"]


class Tok(ByteTokenizer):
    SPECIALS = SPECIALS


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "weather",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}},
         {"type": "function", "function": {"name": "time", "description": "clock", "parameters": {"type": "object", "properties": {}}}}]
ONE = '[THINK]The user wants the weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
TWO = ONE + '[TOOL_CALLS]time[ARGS]{}'
ANSWER = "[THINK]Easy.[/THINK]It is 4."


class Base(unittest.TestCase):
    def service(self, *scripts):
        self.tok = tok = Tok()
        self.engine = MockEngine(tok, "x", max_context=8192)
        self.engine.scripts = [tok.encode(s + EOS, parse_special=True) for s in scripts]
        self.engine.script = self.engine.scripts[0]
        dialect = Mistral5()
        return Service(self.engine, tok, dialect.template(""), model_name="m5", dialect=dialect)

    def serve(self, *scripts):
        self.httpd = serve(self.service(*scripts), port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, body, stream=False, path="/v1/chat/completions"):
        req = urllib.request.Request(self.base + path, data=json.dumps({"model": "m5", "max_tokens": 200, **body}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read().decode()
        return raw if stream else json.loads(raw)

    def prompt(self):
        return self.tok.decode(self.engine.last_prompt)

    def streamed(self, body):
        """-> (reasoning, content, [(name, arguments text)], finish)"""
        reasoning = content = ""
        names, args, finish = {}, {}, None
        for line in self.post({**body, "stream": True}, stream=True).splitlines():
            if not line.startswith("data: {"):
                continue
            c = json.loads(line[6:])["choices"][0]
            d = c["delta"]
            reasoning += d.get("reasoning_content") or ""
            content += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                names.setdefault(tc["index"], tc["function"].get("name"))
                args[tc["index"]] = args.get(tc["index"], "") + (tc["function"].get("arguments") or "")
            finish = c["finish_reason"] or finish
        return reasoning, content, [(names[i], args[i]) for i in sorted(names)], finish


class Replies(Base):
    MSG = [{"role": "user", "content": "weather in Paris and the time?"}]

    @mock.patch("serve.service.KEEPALIVE_S", 0)
    def test_buffered_calls_keep_both_streams_alive_without_revealing_the_call(self):
        good = '[TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}'
        fn = TOOLS[0]["function"]
        for path, tools in (("/v1/chat/completions", TOOLS),
                            ("/v1/messages", [{"name": fn["name"], "input_schema": fn["parameters"]}])):
            for case, script, cap in (("valid", good, 200), ("malformed", good[:-2], 200), ("capped", good, 22)):
                with self.subTest(path=path, case=case):
                    self.serve(script)
                    run = self.engine.generate
                    self.engine.generate = lambda *a, **k: (t if t is None else logprobs.token(t, (t, -0.5, []))
                                                            for t in run(*a, **k))
                    body = {"messages": self.MSG, "tools": tools, "max_tokens": cap, "stream": True, "logprobs": True}
                    raw = self.post(body, stream=True, path=path)
                    events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
                    if path == "/v1/messages":
                        self.assertIn('event: ping\ndata: {"type": "ping"}', raw)
                        beats = [i for i, e in enumerate(events) if e == {"type": "ping"}]
                        calls = [i for i, e in enumerate(events) if e.get("content_block", {}).get("type") == "tool_use"]
                        if case != "valid":
                            self.assertNotIn("input_json_delta", raw)
                    else:
                        choices = [e["choices"][0] for e in events]
                        beats = [i for i, c in enumerate(choices) if c["delta"] == {} and c["finish_reason"] is None]
                        calls = [i for i, c in enumerate(choices) if c["delta"].get("tool_calls")]
                    self.assertTrue(beats)
                    self.assertEqual(bool(calls), case == "valid")
                    if calls:
                        self.assertLess(beats[0], calls[0])
                    for i in beats:
                        self.assertNotIn("logprobs", json.dumps(events[i]))
                        self.assertNotIn("get_weather", json.dumps(events[i]))
                        self.assertNotIn("Paris", json.dumps(events[i]))

    def test_pending_tool_call_only_in_live_monitor_detail(self):
        header = "[TOOL_CALLS]get_weather[ARGS]"
        start = '{"city":"Paris'
        prefix = start.ljust(2048, "x") + "["  # A literal bracket crosses the preview limit.
        raw = prefix + ' and Dublin"}'
        cut = len(Tok().encode(header + prefix + " and", parse_special=True))

        def check(case, script, cap):
            svc = self.service(header + script)
            req = {"messages": self.MSG, "tools": TOOLS, "stream": True, "max_tokens": cap,
                   "reasoning_budget": -1}
            messages, tools, kw = svc.dialect.openai_to_messages(req)
            ids, thinking, limit = svc.prepare(messages, tools, kw, cap)
            monitor = svc.monitor
            rid = monitor.begin("/v1/chat/completions", req)["id"]
            chunks, previews = [], []
            checkpoints = {len(self.tok.encode(header + text, parse_special=True)) for text in (start, prefix)}
            run = self.engine.generate

            def watched(*args, **kwargs):
                for i, token in enumerate(run(*args, **kwargs)):
                    if i in checkpoints:  # The previous token has reached the parser, before the next arrives.
                        detail = monitor.snapshot(rid)
                        self.assertEqual(detail["tool_calls"], [])
                        self.assertNotIn("pending_tool_call", monitor.snapshot()["requests"][0])
                        self.assertNotIn("tool_calls", json.dumps(chunks))
                        previews.append(detail.get("pending_tool_call"))
                    yield token

            self.engine.generate = watched
            stream = openai_chunks(svc, req, ids, thinking, tools, limit, threading.Event())
            chunks.extend(monitor.capture(stream, "openai"))
            self.assertNotIn("pending_tool_call", monitor.snapshot(rid))
            monitor.finish()
            final = monitor.snapshot(rid)
            self.assertNotIn("pending_tool_call", final)
            self.assertNotIn("pending_tool_call", json.dumps(chunks))
            choice = openai_collect(chunks)["choices"][0]
            if case == "valid":
                self.assertEqual(choice["message"]["tool_calls"][0]["function"], {"name": "get_weather", "arguments": raw})
                self.assertEqual([c["arguments"] for c in final["tool_calls"]], [raw])
            else:
                self.assertNotIn("tool_calls", json.dumps(chunks))
                self.assertEqual(final["tool_calls"], [])
                self.assertEqual(final["output"], header + script if case == "malformed" else "")
            self.assertEqual(previews, [{"name": "get_weather", "arguments": text[-2048:],
                                         "truncated": len(text) > 2048, "unvalidated": True} for text in (start, prefix)])

        for case, script, cap in (("valid", raw, 4096), ("malformed", prefix, 4096), ("capped", raw, cut)):
            with self.subTest(case=case):
                check(case, script, cap)

    @mock.patch("serve.service.KEEPALIVE_S", 0)
    def test_cancel_hides_the_preview_before_the_generator_closes(self):
        svc = self.service(ONE)
        req = {"messages": self.MSG, "tools": TOOLS, "stream": True}
        messages, tools, kw = svc.dialect.openai_to_messages(req)
        ids, thinking, limit = svc.prepare(messages, tools, kw, 200)
        rid = svc.monitor.begin("/v1/chat/completions", req)["id"]
        cancel = threading.Event()
        stream = svc.run(ids, thinking, tools, limit, req, cancel)
        for kind, _ in stream:
            if kind == "ping" and "pending_tool_call" in svc.monitor.snapshot(rid):
                break
        else:
            self.fail("no live tool preview")
        cancel.set()
        self.assertNotIn("pending_tool_call", svc.monitor.snapshot(rid))
        stream.close()
        svc.monitor.finish()
        self.assertEqual(svc.monitor.snapshot(rid)["tool_calls"], [])

    def test_malformed_arguments_are_only_text_even_in_a_stream(self):
        # Reject non-finite numbers even inside arrays or shadowed by a duplicate key.
        for raw in ('{"wait": "20}', '{"}', '{" }', '["Paris"]', '',
                    '{"x":NaN,"x":0}', '{"x":Infinity}', '{"x":-Infinity}', '{"x":[1e999]}'):
            with self.subTest(raw=raw):
                text = '[TOOL_CALLS]get_weather[ARGS]' + raw
                self.serve(text)
                body = {"messages": self.MSG, "tools": TOOLS}
                choice = self.post(body)["choices"][0]
                self.assertEqual(choice["message"]["content"], text)
                self.assertFalse(choice["message"].get("tool_calls"))
                self.assertEqual(self.streamed(body), ("", text, [], "stop"))

    def test_finite_exponent_and_quoted_nan_still_stream(self):
        raw = '{"value":-1.25e2,"city":"NaN"}'
        self.serve("[TOOL_CALLS]get_weather[ARGS]" + raw)
        self.assertEqual(self.streamed({"messages": self.MSG, "tools": TOOLS}),
                         ("", "", [("get_weather", raw)], "tool_calls"))

    def test_valid_call_after_invalid_arguments_still_streams(self):
        bad = '[TOOL_CALLS]get_weather[ARGS]{"city":'
        self.serve(bad + '[TOOL_CALLS]time[ARGS]{}')
        self.assertEqual(self.streamed({"messages": self.MSG, "tools": TOOLS}),
                         ("", bad, [("time", "{}")], "tool_calls"))

    def test_valid_call_after_opener_without_args_streams_and_keeps_logprobs(self):
        second = '[TOOL_CALLS]time[ARGS]{}'

        def post_with_logprobs(script, extra):
            self.serve(script)
            run = self.engine.generate
            self.engine.generate = lambda *a, **k: (t if t is None else logprobs.token(t, (t, -0.5, []))
                                                    for t in run(*a, **k))
            return self.post({"messages": self.MSG, "tools": TOOLS, "logprobs": True, **extra})["choices"][0]

        for bad in ('[TOOL_CALLS]get_weather', '[TOOL_CALLS]'):
            with self.subTest(bad=bad):
                choice = post_with_logprobs(bad + second, {})
                self.assertEqual(choice["finish_reason"], "tool_calls")
                self.assertEqual(choice["message"]["content"], bad)
                self.assertEqual([(c["function"]["name"], c["function"]["arguments"]) for c in choice["message"]["tool_calls"]],
                                 [("time", "{}")])
                probs = choice["logprobs"]
                self.assertEqual("".join(e["token"] for e in probs["content"]), bad)
                self.assertEqual(["".join(e["token"] for e in g["content"]) for g in probs["tool_calls"]], [second])
                self.assertEqual(self.streamed({"messages": self.MSG, "tools": TOOLS}),
                                 ("", bad, [("time", "{}")], "tool_calls"))
                # Under tool_choice="required" with thinking off, the prompt supplies the first opener.
                tail = bad[len("[TOOL_CALLS]"):]
                choice = post_with_logprobs(tail + second, {"tool_choice": "required",
                                                            "chat_template_kwargs": {"enable_thinking": False}})
                probs = choice["logprobs"]
                self.assertEqual(choice["message"]["content"], bad)
                self.assertEqual("".join(e["token"] for e in probs["content"]), tail)
                self.assertEqual(["".join(e["token"] for e in g["content"]) for g in probs["tool_calls"]], [second])

    def test_malformed_arguments_stay_text_in_messages_and_responses(self):
        text = '[TOOL_CALLS]get_weather[ARGS]{"city":"Paris}'
        self.serve(text)
        fn = TOOLS[0]["function"]
        messages = {"messages": self.MSG, "tools": [{"name": fn["name"], "input_schema": fn["parameters"]}]}
        responses = {"input": "weather?", "tools": [{"type": "function", **fn}]}
        for path, body, forbidden in (("/v1/messages", messages, "tool_use"),
                                      ("/v1/responses", responses, "function_call")):
            with self.subTest(path=path):
                reply = self.post(body, path=path)
                self.assertNotIn(forbidden, json.dumps(reply))
                blocks = reply["content"] if path == "/v1/messages" else reply["output"][-1]["content"]
                self.assertEqual(blocks[0]["text"], text)
                sse = self.post({**body, "stream": True}, stream=True, path=path)
                self.assertNotIn(forbidden, sse)
                self.assertIn("[TOOL_CALLS]get_weather[ARGS]", sse)

    def test_reasoning_and_answer_split(self):
        self.serve(ANSWER)
        m = self.post({"messages": self.MSG})["choices"][0]
        self.assertEqual((m["message"]["reasoning_content"], m["message"]["content"], m["finish_reason"]), ("Easy.", "It is 4.", "stop"))
        self.assertEqual(self.streamed({"messages": self.MSG})[:2], ("Easy.", "It is 4."))

    def test_one_call_whole_and_streamed(self):
        self.serve(ONE)
        c = self.post({"messages": self.MSG, "tools": TOOLS})["choices"][0]
        self.assertEqual(c["finish_reason"], "tool_calls")
        self.assertEqual(c["message"]["reasoning_content"], "The user wants the weather.")
        (call,) = c["message"]["tool_calls"]
        self.assertEqual((call["function"]["name"], json.loads(call["function"]["arguments"])), ("get_weather", {"city": "Paris"}))
        reasoning, content, calls, finish = self.streamed({"messages": self.MSG, "tools": TOOLS})
        self.assertEqual((reasoning, content, finish), ("The user wants the weather.", "", "tool_calls"))
        self.assertEqual([(n, json.loads(a)) for n, a in calls], [("get_weather", {"city": "Paris"})])

    def test_stream_tool_args_opt_in_sends_argument_deltas(self):
        for value, expected in ((True, None), (False, 1), ("false", 1), ("true", 1), (1, 1), (0, 1)):
            with self.subTest(value=value):
                self.serve(ONE)
                raw = self.post({"messages": self.MSG, "tools": TOOLS, "stream_tool_args": value, "stream": True}, stream=True)
                args, finish = [], None
                for line in raw.splitlines():
                    if not line.startswith("data: {"):
                        continue
                    choice = json.loads(line[6:])["choices"][0]
                    finish = choice["finish_reason"] or finish
                    for call in choice["delta"].get("tool_calls") or []:
                        piece = call["function"].get("arguments") or ""
                        if piece:
                            args.append(piece)
                if expected is None:
                    self.assertGreater(len(args), 1)
                else:
                    self.assertEqual(len(args), expected)
                self.assertEqual("".join(args), '{"city": "Paris"}')
                self.assertEqual(finish, "tool_calls")

    def test_invalid_stream_tool_args_warns_once(self):
        svc = self.service(ONE)
        with mock.patch("serve.service.print") as warning:
            for value in ("false", "true", 1, 0):
                self.assertFalse(svc._stream_tool_args_enabled({"stream_tool_args": value}))
            self.assertTrue(svc._stream_tool_args_enabled({"stream_tool_args": True}))
            self.assertFalse(svc._stream_tool_args_enabled({"stream_tool_args": False}))
        warning.assert_called_once()
        self.assertIn("stream_tool_args must be a boolean", warning.call_args.args[0])

    def test_stream_tool_args_stays_buffered_on_non_streaming_responses(self):
        rtools = [{"type": "function", **t["function"]} for t in TOOLS]
        malformed = '[TOOL_CALLS]get_weather[ARGS]{"city":"Paris}'
        embedded = '[TOOL_CALLS]get_weather[ARGS]{"wait":"300}[TOOL_CALLS]get_weather[ARGS]{"}'
        long_call = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris, the capital of France"}'
        for stream_kw in ({}, {"stream": False}):
            base_body = {"input": "weather?", "tools": rtools, "stream_tool_args": True, **stream_kw}
            with self.subTest(case="valid", stream_kw=stream_kw):
                self.serve(ONE)
                reply = self.post(base_body, path="/v1/responses")
                self.assertEqual(reply["status"], "completed")
                calls = [item for item in reply["output"] if item["type"] == "function_call"]
                self.assertEqual([(c["status"], c["name"], c["arguments"]) for c in calls],
                                 [("completed", "get_weather", '{"city": "Paris"}')])
            with self.subTest(case="malformed", stream_kw=stream_kw):
                self.serve(malformed)
                reply = self.post(base_body, path="/v1/responses")
                self.assertEqual(reply["status"], "completed")
                self.assertEqual([item["type"] for item in reply["output"]], ["message"])
                self.assertEqual(reply["output"][0]["content"][0]["text"], malformed)
            with self.subTest(case="embedded_retry", stream_kw=stream_kw):
                self.serve(embedded, ONE)
                reply = self.post({**base_body, "max_output_tokens": 1024, "reasoning_budget": -1},
                                  path="/v1/responses")
                self.assertEqual(self.engine.turns, 2)
                self.assertEqual(reply["status"], "completed")
                calls = [item for item in reply["output"] if item["type"] == "function_call"]
                self.assertEqual([(c["status"], c["name"], c["arguments"]) for c in calls],
                                 [("completed", "get_weather", '{"city": "Paris"}')])
                self.assertFalse([item for item in reply["output"] if item["type"] == "message"])
            with self.subTest(case="capped", stream_kw=stream_kw):
                self.serve(long_call)
                reply = self.post({**base_body, "max_output_tokens": 22}, path="/v1/responses")
                self.assertEqual(reply["status"], "incomplete")
                self.assertEqual(reply["output"], [])
        # Streaming /v1/responses with stream_tool_args: true still streams argument deltas live.
        self.serve(ONE)
        raw = self.post({"input": "weather?", "tools": rtools, "stream_tool_args": True, "stream": True},
                        stream=True, path="/v1/responses")
        events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        deltas = [e["delta"] for e in events if e.get("type") == "response.function_call_arguments.delta"]
        self.assertGreater(len(deltas), 1)
        self.assertEqual("".join(deltas), '{"city": "Paris"}')
        self.assertEqual(events[-1]["type"], "response.completed")

    def test_several_calls_whole_and_streamed(self):
        self.serve(TWO)
        calls = self.post({"messages": self.MSG, "tools": TOOLS})["choices"][0]["message"]["tool_calls"]
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls],
                         [("get_weather", {"city": "Paris"}), ("time", {})])
        self.assertEqual(len({c["id"] for c in calls}), 2)
        streamed = self.streamed({"messages": self.MSG, "tools": TOOLS})[2]
        self.assertEqual([(n, json.loads(a)) for n, a in streamed], [("get_weather", {"city": "Paris"}), ("time", {})])

    def test_a_call_cut_at_max_tokens_is_no_answer_text(self):
        reply = '[THINK]ok[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris, the capital of France"}'
        for cap in (12, 17, 30):            # inside the name, right after [ARGS], inside the arguments
            with self.subTest(cap=cap):
                self.serve(reply)
                c = self.post({"messages": self.MSG, "tools": TOOLS, "max_tokens": cap})["choices"][0]
                self.assertEqual(c["finish_reason"], "length")
                self.assertFalse(c["message"].get("content"))
                self.assertFalse(c["message"].get("tool_calls"))
                self.serve(reply)
                _, content, calls, finish = self.streamed({"messages": self.MSG, "tools": TOOLS, "max_tokens": cap})
                self.assertEqual((content, calls, finish), ("", [], "length"))

    def test_required_call_logprobs_keep_the_next_opener_with_its_call(self):
        # The prompt supplies the first opener. Only the second is a generated token.
        second = "[TOOL_CALLS]time[ARGS]{}"
        for first in ("time[ARGS]{}", "time[ARGS]{bad}"):
            with self.subTest(first=first):
                self.serve(first + second)
                run = self.engine.generate
                self.engine.generate = lambda *a, **k: (t if t is None else logprobs.token(t, (t, -0.5, []))
                                                        for t in run(*a, **k))
                body = {"messages": self.MSG, "tools": TOOLS, "tool_choice": "required", "logprobs": True,
                        "chat_template_kwargs": {"enable_thinking": False}}
                choice = self.post(body)["choices"][0]
                probs = choice["logprobs"]
                content = "".join(e["token"] for e in probs["content"])
                calls = ["".join(e["token"] for e in group["content"]) for group in probs["tool_calls"]]
                self.assertEqual((content, calls), (first, [second]) if "bad" in first else ("", [first, second]))

    def test_a_dropped_call_leaves_no_logprobs(self):
        reply = '[THINK]ok[/THINK]Looking.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        for cap in (18, 30, 200):
            with self.subTest(cap=cap):
                self.serve(reply)
                run = self.engine.generate
                self.engine.generate = lambda *a, **k: (t if t is None else logprobs.token(t, (t, -0.5, [])) for t in run(*a, **k))
                c = self.post({"messages": self.MSG, "tools": TOOLS, "max_tokens": cap, "logprobs": True})["choices"][0]
                self.assertEqual("".join(e["token"] for e in c["logprobs"]["content"]), "Looking.")
                self.assertEqual((c["message"]["content"], bool(c["message"].get("tool_calls"))), ("Looking.", cap == 200))

    def test_a_call_cut_before_its_arguments_is_not_announced(self):
        reply = '[THINK]ok[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        self.serve(reply)
        self.assertEqual(self.streamed({"messages": self.MSG, "tools": TOOLS, "max_tokens": 17})[2], [])
        body = {"model": "m5", "messages": self.MSG, "max_tokens": 17, "stream": True, "thinking": {"type": "enabled", "budget_tokens": 1024},
                "tools": [{"name": t["function"]["name"], "input_schema": t["function"]["parameters"]} for t in TOOLS]}
        self.serve(reply)
        with urllib.request.urlopen(urllib.request.Request(self.base + "/v1/messages", data=json.dumps(body).encode(),
                                                           headers={"Content-Type": "application/json"}), timeout=20) as r:
            self.assertNotIn("tool_use", r.read().decode())

    def test_tool_results_in_a_follow_up_turn(self):
        self.serve(ONE, "[THINK]Done.[/THINK]Sunny in Paris.")
        first = self.post({"messages": self.MSG, "tools": TOOLS})["choices"][0]["message"]
        msgs = self.MSG + [{"role": "assistant", "content": first["content"], "reasoning_content": first["reasoning_content"],
                            "tool_calls": first["tool_calls"]},
                           {"role": "tool", "tool_call_id": first["tool_calls"][0]["id"], "content": "Sunny, 21C"}]
        r = self.post({"messages": msgs, "tools": TOOLS})["choices"][0]["message"]
        self.assertEqual(r["content"], "Sunny in Paris.")
        text = self.prompt()
        self.assertIn('[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>[TOOL_RESULTS]Sunny, 21C[/TOOL_RESULTS]', text)
        self.assertIn("[AVAILABLE_TOOLS]", text)

    def test_several_results_in_one_turn(self):
        self.serve(TWO, "ok")
        first = self.post({"messages": self.MSG, "tools": TOOLS})["choices"][0]["message"]
        msgs = self.MSG + [{"role": "assistant", "content": None, "tool_calls": first["tool_calls"]}] + [
            {"role": "tool", "tool_call_id": c["id"], "content": r} for c, r in zip(first["tool_calls"], ("Sunny", "noon"))]
        self.post({"messages": msgs, "tools": TOOLS})
        self.assertIn("</s>[TOOL_RESULTS]Sunny[/TOOL_RESULTS][TOOL_RESULTS]noon[/TOOL_RESULTS]", self.prompt())

    def test_messages_keep_late_instructions_and_generated_arguments_separate(self):
        tool = {"name": "lookup_item", "input_schema": {"type": "object", "required": ["index"],
                                                       "properties": {"index": {"type": "integer"}}}}
        history = [{"role": "user", "content": "Look up items 1 through 6 in order."}]
        for i in range(1, 6):
            call = {"type": "tool_use", "id": f"call_{i}", "name": "lookup_item", "input": {"index": i}}
            result = {"type": "tool_result", "tool_use_id": call["id"], "content": "ok"}
            history.extend([{"role": "assistant", "content": [call]}, {"role": "user", "content": [result]}])

        def check(update, scripts, index, text="", *, direct=False, named=False):
            with self.subTest(update=update, direct=direct, named=named):
                turns = list(history)
                tail = '[TOOL_CALLS]lookup_item[ARGS]{"index": 5}</s>[TOOL_RESULTS]ok[/TOOL_RESULTS]'
                if not direct:
                    turns.append({"role": "user", "content": "Continue."})
                    tail += "[INST]Continue.[/INST]"
                if update:
                    turns.append({"role": "system", "content": update})
                    tail += f"[SYSTEM_PROMPT]{update}[/SYSTEM_PROMPT]"
                req = {"system": "A later system message can change the next index.", "messages": turns, "tools": [tool]}
                if named:
                    req["tool_choice"] = {"type": "tool", "name": "lookup_item"}
                self.serve(*scripts)
                reply = self.post(req, path="/v1/messages")
                prompt = self.tok.decode(self.engine.requests[0][0])
                self.assertTrue(prompt.endswith(tail), prompt)
                if named:
                    self.assertEqual(self.prompt(), prompt + text + "[TOOL_CALLS]lookup_item[ARGS]")
                calls = [(b["name"], b["input"]) for b in reply["content"] if b["type"] == "tool_use"]
                self.assertEqual(calls, [] if index is None else [("lookup_item", {"index": index})])
                self.assertEqual("".join(b["text"] for b in reply["content"] if b["type"] == "text"), text)
                self.assertEqual(reply["stop_reason"], "end_turn" if index is None else "tool_use")

        rule = "Use index 951 for the next lookup_item call."
        wrapped = json.dumps({"operator": rule})
        raw = 'lookup_item[ARGS]{"index": 951}'
        next_call = '[TOOL_CALLS]lookup_item[ARGS]{"index": 6}'
        check(None, (next_call,), 6)
        check(rule, ("[TOOL_CALLS]" + raw,), 951)
        check(wrapped, (raw,), None, raw)
        check(f"<operator>{rule}</operator>", (next_call,), 6)   # A valid call can ignore the update.
        check("次の検索には 951 を使ってください。", ("[TOOL_CALLS]" + raw,), 951, direct=True)
        # A named choice can open the call after the first token of text.
        with mock.patch.object(Tok, "SPECIALS", SPECIALS + ["lookup"]):
            check(wrapped, ("lookup", '{"index": 951}'), 951, "lookup", named=True)

    def test_tool_choice_required_opens_the_call(self):
        for choice, script, ends in (("required", 'get_weather[ARGS]{"city": "Rome"}', "[TOOL_CALLS]"),
                                     ({"type": "function", "function": {"name": "get_weather"}}, '{"city": "Rome"}',
                                      "[TOOL_CALLS]get_weather[ARGS]")):
            with self.subTest(choice=choice):
                self.serve(script)
                c = self.post({"messages": self.MSG, "tools": TOOLS, "tool_choice": choice,
                               "chat_template_kwargs": {"enable_thinking": False}})["choices"][0]
                self.assertEqual(c["finish_reason"], "tool_calls", c)
                self.assertEqual(json.loads(c["message"]["tool_calls"][0]["function"]["arguments"]), {"city": "Rome"})
                self.assertEqual(len(self.engine.requests), 1)
                self.assertFalse(c["message"].get("content"))
                self.assertTrue(self.prompt().endswith(ends), self.prompt()[-60:])

    def test_tool_choice_none_keeps_declarations_and_disables_calls_at_the_end(self):
        self.serve(ANSWER)
        self.post({"messages": self.MSG, "tools": TOOLS, "tool_choice": "none"})
        self.assertIn("[AVAILABLE_TOOLS]", self.prompt())
        self.assertIn("Do not call tools", self.prompt().split("[/INST]")[-1])

    def test_a_call_with_no_tools_offered_is_text_where_it_is_written(self):
        call = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        thinking, answer = "plan" + call, "Look:\n" + call + "\n" + call + "\nDone."
        for offer in ({}, {"tools": []}, {"tools": TOOLS, "tool_choice": "none"}):
            with self.subTest(offer=offer):
                self.serve(f"[THINK]{thinking}[/THINK]{answer}")
                body = {"messages": self.MSG, "max_tokens": 400, **offer}
                c = self.post(body)["choices"][0]
                self.assertEqual((c["message"]["reasoning_content"], c["message"]["content"], c["finish_reason"]),
                                 (thinking, answer, "stop"))
                self.assertFalse(c["message"].get("tool_calls"))
                self.assertEqual(self.streamed(body), (thinking, answer, [], "stop"))


class NamedToolReplies(Base):
    WEATHER = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
    TIME = '[TOOL_CALLS]time[ARGS]{}'
    APIS = ("/v1/messages", "/v1/chat/completions", "/v1/responses")

    def service(self, *scripts):
        service = super().service(*scripts)
        service.grammar = service.grammar_engine = False
        return service

    def request(self, path, name=None, stream=False):
        if path == "/v1/responses":
            tools = [{"type": "function", **tool["function"]} for tool in TOOLS]
            choice = {"type": "function", "name": name} if name else "required"
            return {"input": Replies.MSG[0]["content"], "max_output_tokens": 200,
                    "tools": tools, "tool_choice": choice, "stream": stream}
        if path == "/v1/messages":
            tools = [{"name": fn["name"], "input_schema": fn["parameters"]} for fn in (t["function"] for t in TOOLS)]
            choice = {"type": "tool", "name": name} if name else {"type": "any"}
        else:
            tools = TOOLS
            choice = {"type": "function", "function": {"name": name}} if name else "required"
        return {"messages": Replies.MSG, "tools": tools, "tool_choice": choice, "stream": stream}

    def outcome(self, path, name, stream):
        body = self.request(path, name, stream)
        reply = self.post(body, stream=stream, path=path)
        if stream:
            frames = [json.loads(line[6:]) for line in reply.splitlines() if line.startswith("data: {")]
            if path == "/v1/messages":
                blocks = [frame["content_block"] for frame in frames if frame["type"] == "content_block_start"]
                wire_names = [block["name"] for block in blocks if block["type"] == "tool_use"]
                reply = anthropic_collect((frame["type"], frame) for frame in frames)
            elif path == "/v1/responses":
                items = [frame["item"] for frame in frames if frame["type"] == "response.output_item.added"]
                wire_names = [item["name"] for item in items if item["type"] == "function_call"]
                self.assertEqual(frames[-1]["type"], "response.completed")
                reply = responses.collect(frames)
            else:
                deltas = [frame["choices"][0]["delta"] for frame in frames]
                functions = [call["function"] for delta in deltas for call in delta.get("tool_calls") or []]
                wire_names = [function["name"] for function in functions if function.get("name")]
                reply = openai_collect(frames)
        if path == "/v1/messages":
            blocks = reply["content"]
            text = "".join(block["text"] for block in blocks if block["type"] == "text")
            reasoning = "".join(block["thinking"] for block in blocks if block["type"] == "thinking")
            calls = [(block["name"], block["input"]) for block in blocks if block["type"] == "tool_use"]
            self.assertEqual(reply["stop_reason"], "tool_use" if calls else "end_turn")
        elif path == "/v1/responses":
            self.assertEqual(reply["status"], "completed")
            output = reply["output"]

            def pieces(kind):
                return "".join(part["text"] for item in output if item["type"] == kind for part in item["content"])

            text, reasoning = pieces("message"), pieces("reasoning")
            calls = [(item["name"], json.loads(item["arguments"])) for item in output if item["type"] == "function_call"]
        else:
            choice = reply["choices"][0]
            message = choice["message"]
            text = message.get("content") or ""
            reasoning = message.get("reasoning_content") or ""
            calls = [(fn["name"], json.loads(fn["arguments"]))
                     for fn in (c["function"] for c in message.get("tool_calls") or [])]
            self.assertEqual(choice["finish_reason"], "tool_calls" if calls else "stop")
        if stream:
            self.assertEqual(wire_names, [name for name, _ in calls])
        return text, reasoning, calls

    def test_named_choice_rejects_other_native_tool(self):
        weather = [("get_weather", {"city": "Paris"})]
        for path in self.APIS:
            for stream in (False, True):
                cases = ((self.TIME, []), (self.WEATHER + self.TIME, weather), (self.TIME + self.WEATHER, weather))
                for script, calls in cases:
                    with self.subTest(path=path, stream=stream, script=script):
                        self.serve(script)
                        self.assertEqual(self.outcome(path, "get_weather", stream), (self.TIME, "", calls))
                        self.assertEqual(len(self.engine.requests), 1)
                        offered = self.prompt().split("[AVAILABLE_TOOLS]", 1)[1].split("[/AVAILABLE_TOOLS]", 1)[0]
                        self.assertEqual({tool["function"]["name"] for tool in json.loads(offered)}, {"get_weather", "time"})

    def test_native_and_continued_calls_keep_their_requested_choice(self):
        weather = [("get_weather", {"city": "Paris"})]
        arguments = '{"city": "Paris"}'
        cases = (
            ("get_weather", (self.WEATHER,), "", "", weather),
            (None, (self.TIME,), "", "", [("time", {})]),
            ("get_weather", ("[THINK]Check the city.[/THINK]", arguments), "", "Check the city.", weather),
            ("get_weather", ("X", arguments), "X", "", weather),
        )
        for path in self.APIS:
            for stream in (False, True):
                for name, scripts, text, thought, calls in cases:
                    with self.subTest(path=path, stream=stream, name=name, scripts=scripts):
                        self.serve(*scripts)
                        self.assertEqual(self.outcome(path, name, stream), (text, thought, calls))
                        self.assertEqual(len(self.engine.requests), len(scripts))
                        if len(scripts) > 1:
                            self.assertTrue(self.prompt().endswith("[TOOL_CALLS]get_weather[ARGS]"))

    def test_missing_or_unknown_named_tool_is_still_a_request_error(self):
        self.serve(self.WEATHER)
        for path in self.APIS:
            missing = self.request(path, "get_weather")
            missing["tools"] = []
            unknown = self.request(path, "other")
            for request in (missing, unknown):
                with self.subTest(path=path, choice=request["tool_choice"], tools=bool(request["tools"])):
                    with self.assertRaises(urllib.error.HTTPError) as caught:
                        self.post(request, path=path)
                    self.assertEqual(caught.exception.code, 400)
                    self.assertIn("tool_choice", caught.exception.read().decode())
        self.assertEqual(self.engine.requests, [])


class Effort(Base):
    def effort(self, **kw):
        self.serve(ANSWER)
        self.post({"messages": [{"role": "user", "content": "x"}], **kw})
        text = self.prompt()
        return json.loads(text.split("[MODEL_SETTINGS]")[1].split("[/MODEL_SETTINGS]")[0])["reasoning_effort"]

    def test_levels(self):
        for given, want in (({}, "high"), ({"reasoning_effort": "low"}, "low"), ({"reasoning_effort": "minimal"}, "low"),
                            ({"reasoning_effort": "medium"}, "high"), ({"reasoning_effort": "high"}, "high"),
                            ({"reasoning_effort": "xhigh"}, "max"), ({"reasoning_effort": "max"}, "max"),
                            ({"chat_template_kwargs": {"enable_thinking": False}}, "low")):
            with self.subTest(given=given):
                self.assertEqual(self.effort(**given), want)

    def test_a_number_is_refused(self):
        self.serve(ANSWER)
        with self.assertRaises(Exception):
            self.post({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": 5})


class Format(Base):
    """A JSON response format's schema in the prompt's settings, on each route that renders a request."""
    USER = [{"role": "user", "content": "x"}]
    SCHEMA = {"type": "object", "properties": {"z": {"type": "string"}, "a": {"type": "number"}},
              "required": ["z", "a"], "additionalProperties": False}
    CHAT = {"response_format": {"type": "json_schema", "json_schema": {"name": "w", "schema": SCHEMA}}}
    RESPONSES = {"text": {"format": {"type": "json_schema", "name": "w", "schema": SCHEMA}}}
    ANTHROPIC = {"output_config": {"format": {"type": "json_schema", "schema": SCHEMA}}}
    WANT = {"json_schema": SCHEMA, "reasoning_effort": "high"}

    def to(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps({"model": "m5", **body}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode())

    @staticmethod
    def settings(prompt):
        return json.loads(prompt.split("[MODEL_SETTINGS]")[1].split("[/MODEL_SETTINGS]")[0])

    def test_the_schema_is_in_the_settings_on_each_route(self):
        self.serve('{"z": "x", "a": 1}')
        for path, body in (("/v1/chat/completions", {"messages": self.USER, "max_tokens": 50, **self.CHAT}),
                           ("/v1/responses", {"input": "x", **self.RESPONSES}),
                           ("/v1/messages", {"messages": self.USER, "max_tokens": 50, **self.ANTHROPIC})):
            with self.subTest(path=path):
                self.engine.last_prompt = None
                self.to(path, body)
                self.assertEqual(self.settings(self.prompt()), self.WANT)
        rendered = self.to("/apply-template", {"messages": self.USER, **self.CHAT})["prompt"]
        self.assertEqual(self.settings(rendered), self.WANT)

    def test_the_token_count_is_the_prompt_with_its_schema(self):
        self.serve('{"z": "x", "a": 1}')
        count = self.to("/v1/messages/count_tokens", {"messages": self.USER, **self.ANTHROPIC})["input_tokens"]
        self.assertGreater(count, self.to("/v1/messages/count_tokens", {"messages": self.USER})["input_tokens"])
        self.to("/v1/messages", {"messages": self.USER, "max_tokens": 50, **self.ANTHROPIC})
        self.assertEqual(count, len(self.engine.last_prompt))

    def test_an_invalid_format_is_refused_where_it_is_rendered(self):
        self.serve("x")
        bad = {"type": "json_schema"}                    # no schema: a 400 on the chat route and on /v1/messages
        for path, body in (("/apply-template", {"messages": self.USER, "response_format": bad}),
                           ("/v1/messages/count_tokens", {"messages": self.USER, "output_config": {"format": bad}})):
            with self.subTest(path=path):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    self.to(path, body)
                self.assertEqual(e.exception.code, 400)


class PreserveReasoning(Base):
    def rendered_prompt(self, body):
        before = len(self.engine.requests)
        text = self.post(body, path="/apply-template")["prompt"]
        self.assertEqual(len(self.engine.requests), before)
        reply = self.post(body)["choices"][0]["message"]
        self.assertEqual(reply["reasoning_content"], "Easy.")
        self.assertEqual(self.prompt(), text)
        return text

    def test_opt_out_keeps_only_the_current_assistant_group(self):
        self.serve(ANSWER)
        user = {"role": "user", "content": "Look up the weather and the time."}
        first = {"role": "assistant", "content": "Checking weather.", "reasoning_content": "History-one.",
                 "tool_calls": [{"id": "weather", "type": "function", "function": {
                     "name": "get_weather", "arguments": '{"city":"Paris"}'}}]}
        second = {"role": "assistant", "content": None, "reasoning": "History-two.",
                  "tool_calls": [{"id": "clock", "type": "function", "function": {"name": "time", "arguments": "{}"}}]}
        weather = {"role": "tool", "tool_call_id": "weather", "content": "Sunny."}
        clock = {"role": "tool", "tool_call_id": "clock", "content": "Noon."}
        history = [user, first, weather, second, clock]
        tail = [{"role": "assistant", "content": "Good", "reasoning": "Current-one."},
                {"role": "assistant", "content": "weather.", "reasoning_content": "Current-two."}]
        plain = [user, {"role": "assistant", "content": "First answer.", "reasoning": "Earlier."},
                 {"role": "user", "content": "Go on."}]
        old = ("History-one.", "History-two.")
        current = ("Current-one.", "Current-two.")
        cases = (
            ("tool_results", history, old, ()),
            ("assistant_prefill", history + tail, old, current),
            ("pending_call", history[:-1], old[:1], old[1:]),
            ("late_system", history + tail + [{"role": "system", "content": "Report the results."}], old + current, ()),
            ("plain_turn", plain, ("Earlier.",), ()),
            ("plain_prefill", plain + tail, ("Earlier.",), current),
        )
        for label, messages, earlier, active in cases:
            for effort in ("high", "max"):
                with self.subTest(label=label, effort=effort):
                    body = {"messages": messages, "tools": TOOLS, "reasoning_effort": effort}
                    default = self.rendered_prompt(body)
                    keep = self.rendered_prompt({**body, "chat_template_kwargs": {"preserve_reasoning": True}})
                    drop = self.rendered_prompt({**body, "chat_template_kwargs": {"preserve_reasoning": False}})
                    self.assertEqual(default, keep)
                    for thought in (*earlier, *active):
                        self.assertEqual(default.count(f"[THINK]{thought}[/THINK]"), 1)
                    without_history = [
                        {key: value for key, value in m.items()
                         if key not in ("reasoning", "reasoning_content") or value not in earlier}
                        for m in messages
                    ]
                    self.assertEqual(drop, self.rendered_prompt({**body, "messages": without_history}))


class Prompt(unittest.TestCase):
    def test_tools_and_settings_come_before_the_first_user_turn(self):
        out = Mistral5Template().render([{"role": "system", "content": "S"}, {"role": "user", "content": "x"}],
                                        tools=[t["function"] for t in TOOLS])
        self.assertLess(out.index("[AVAILABLE_TOOLS]"), out.index("[MODEL_SETTINGS]"))
        self.assertLess(out.index("[MODEL_SETTINGS]"), out.index("[INST]"))


if __name__ == "__main__":
    unittest.main()
