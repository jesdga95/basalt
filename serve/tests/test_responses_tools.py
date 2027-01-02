from __future__ import annotations

import json
import unittest
from unittest import mock

from serve.api.responses import ENCRYPTED_PREFIX, input_messages
from serve.tests import test_responses
from serve.tests.test_responses import ANSWER, CALL, TOOLS


class ToolRoundTrip(test_responses.Server):
    script = [CALL, ANSWER]

    def test_function_call_round_trip(self):
        user = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "what is in a.txt?"}]}
        code, events = self.post({"model": "basalt", "instructions": "You are a coding agent.", "input": [user],
                                  "tools": TOOLS, "store": False, "stream": True,
                                  "include": ["reasoning.encrypted_content"], "reasoning": {"summary": "auto"},
                                  "parallel_tool_calls": True, "tool_choice": "auto"})
        self.assertEqual(code, 200)
        first_prompt = self.tok.decode(self.engine.last_prompt)
        types = [e["type"] for e in events]
        n_args = types.count("response.function_call_arguments.delta")
        self.assertGreater(n_args, 0)
        call_part = types[types.index("response.output_text.done") + 2:]
        self.assertEqual(call_part, ["response.output_item.done", "response.output_item.added",
                                     *["response.function_call_arguments.delta"] * n_args,
                                     "response.function_call_arguments.done", "response.output_item.done",
                                     "response.completed"])
        output = events[-1]["response"]["output"]
        self.assertEqual([o["type"] for o in output], ["reasoning", "message", "function_call"])
        fc = output[2]
        self.assertEqual((fc["name"], json.loads(fc["arguments"]), fc["status"]),
                         ("exec_command", {"cmd": "cat a.txt"}, "completed"))
        self.assertTrue(fc["call_id"])
        added = next(e for e in events if e["type"] == "response.output_item.added"
                     and e["item"]["type"] == "function_call")
        self.assertEqual((added["item"]["call_id"], added["item"]["arguments"]), (fc["call_id"], ""))
        # the client sends everything back plus the result: the prompt continues where the model stopped
        code, r = self.post({"model": "basalt", "instructions": "You are a coding agent.", "tools": TOOLS, "store": False,
                             "input": [user, *output, {"type": "function_call_output", "call_id": fc["call_id"],
                                                       "output": "before"}]})
        self.assertEqual(code, 200, r)
        second_prompt = self.tok.decode(self.engine.last_prompt)
        self.assertTrue(second_prompt.startswith(first_prompt + CALL + "<|im_end|>"), second_prompt[-600:])
        self.assertIn("<tool_response>\nbefore\n</tool_response>", second_prompt)
        self.assertEqual(r["output"][-1]["content"][0]["text"], "The file says before.")

    def test_namespace_and_custom_calls_come_back_under_their_own_names(self):
        self.engine.scripts = [self.tok.encode(
            "</think>\n\n<tool_call>\n<function=multi_agent_v1.spawn_agent>\n<parameter=message>\nhi\n</parameter>\n"
            "</function>\n</tool_call>\n<tool_call>\n<function=apply_patch>\n<parameter=input>\n*** Begin Patch\n"
            "</parameter>\n</function>\n</tool_call><|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        tools = [{"type": "namespace", "name": "multi_agent_v1", "description": "Agents.", "tools": [
            {"type": "function", "name": "spawn_agent", "strict": False,
             "parameters": {"type": "object", "properties": {"message": {"type": "string"}}}}]},
            {"type": "custom", "name": "apply_patch", "description": "Edit files."}]
        code, r = self.post({"model": "basalt", "input": "go", "tools": tools})
        self.assertEqual(code, 200, r)
        ns, custom = r["output"]
        self.assertEqual((ns["type"], ns["namespace"], ns["name"], json.loads(ns["arguments"])),
                         ("function_call", "multi_agent_v1", "spawn_agent", {"message": "hi"}))
        self.assertEqual((custom["type"], custom["name"], custom["input"]),
                         ("custom_tool_call", "apply_patch", "*** Begin Patch"))
        msgs = input_messages({"input": [{"role": "user", "content": "go"}, ns, custom,
                                         {"type": "function_call_output", "call_id": ns["call_id"], "output": "1"},
                                         {"type": "custom_tool_call_output", "call_id": custom["call_id"],
                                          "output": "2"}]})
        self.assertEqual([c["function"]["name"] for c in msgs[1]["tool_calls"]],
                         ["multi_agent_v1.spawn_agent", "apply_patch"])

    def test_hosted_search_round_trip_advertises_the_discovered_namespace(self):
        self.engine.scripts = [self.tok.encode(
            "</think>\n\n<tool_call>\n<function=tool_search>\n<parameter=query>\ngoal\n</parameter>\n"
            "</function>\n</tool_call><|im_end|>", parse_special=True), self.tok.encode(
            "</think>\n\n<tool_call>\n<function=goals.update_goal>\n<parameter=status>\ncomplete\n</parameter>\n"
            "</function>\n</tool_call><|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        tools = [{"type": "tool_search", "execution": "client"}]
        user = {"role": "user", "content": "Complete the goal."}
        code, events = self.post({"model": "basalt", "input": [user], "tools": tools, "stream": True})
        self.assertEqual(code, 200, events)
        self.assertFalse(any("function_call_arguments" in e["type"] for e in events))
        search, = events[-1]["response"]["output"]
        self.assertEqual((search["type"], search["execution"], search["arguments"]),
                         ("tool_search_call", "client", {"query": "goal"}))
        result = {"type": "tool_search_output", "call_id": search["call_id"], "execution": "client",
                  "tools": [{"type": "namespace", "name": "goals", "tools": [
                      {"type": "function", "name": "update_goal", "parameters": {
                          "type": "object", "properties": {"status": {"type": "string"}}}}]}]}
        with mock.patch.object(self.svc, "grammar_for", wraps=self.svc.grammar_for) as grammar:
            code, response = self.post({"model": "basalt", "input": [user, search, result], "tools": tools})
        self.assertEqual(code, 200, response)
        offered = grammar.call_args.args[0]
        self.assertEqual(sorted(t["name"] for t in offered), ["goals.update_goal", "tool_search"])
        call, = response["output"]
        self.assertEqual((call["type"], call["namespace"], call["name"], json.loads(call["arguments"])),
                         ("function_call", "goals", "update_goal", {"status": "complete"}))

    def test_hosted_search_reuses_prompt_prefix_across_discoveries(self):
        self.engine.scripts = [
            self.tok.encode(
                "</think>\n\n<tool_call>\n<function=tool_search>\n<parameter=query>\nalpha\n</parameter>\n"
                "</function>\n</tool_call><|im_end|>", parse_special=True),
            self.tok.encode(
                "</think>\n\n<tool_call>\n<function=alpha_fn>\n<parameter=key>\nk1\n</parameter>\n"
                "</function>\n</tool_call><|im_end|>", parse_special=True),
            self.tok.encode(
                "</think>\n\n<tool_call>\n<function=tool_search>\n<parameter=query>\nbeta\n</parameter>\n"
                "</function>\n</tool_call><|im_end|>", parse_special=True),
            self.tok.encode(
                "</think>\n\n<tool_call>\n<function=beta_fn>\n<parameter=item>\nb2\n</parameter>\n"
                "</function>\n</tool_call><|im_end|>", parse_special=True),
        ]
        self.engine.script = self.engine.scripts[0]
        tools = [{"type": "tool_search", "execution": "client"}]
        user1 = {"role": "user", "content": "Long context prefix. " * 60}
        code, r1 = self.post({"model": "basalt", "input": [user1], "tools": tools})
        self.assertEqual(code, 200, r1)
        s1, = r1["output"]
        self.assertEqual(s1["type"], "tool_search_call")
        p1 = self.engine.last_prompt

        fn1 = {"type": "function", "name": "alpha_fn", "description": "Fetch alpha.", "defer_loading": True,
               "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}
        res1 = {"type": "tool_search_output", "call_id": s1["call_id"], "execution": "client", "tools": [fn1]}
        code, r2 = self.post({"model": "basalt", "input": [user1, s1, res1], "tools": tools})
        self.assertEqual(code, 200, r2)
        p2 = self.engine.last_prompt
        self.assertEqual(p2[:len(p1)], p1)
        c1, = r2["output"]
        self.assertEqual((c1["type"], c1["name"], json.loads(c1["arguments"])),
                         ("function_call", "alpha_fn", {"key": "k1"}))

        out1 = {"type": "function_call_output", "call_id": c1["call_id"], "output": "alpha-ok"}
        user2 = {"role": "user", "content": "Now find beta."}
        code, r3 = self.post({"model": "basalt", "input": [user1, s1, res1, c1, out1, user2], "tools": tools})
        self.assertEqual(code, 200, r3)
        p3 = self.engine.last_prompt
        self.assertEqual(p3[:len(p2)], p2)
        s2, = r3["output"]
        self.assertEqual(s2["type"], "tool_search_call")

        fn2 = {"type": "function", "name": "beta_fn", "description": "Fetch beta.", "defer_loading": True,
               "parameters": {"type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"]}}
        res2 = {"type": "tool_search_output", "call_id": s2["call_id"], "execution": "client", "tools": [fn2]}
        code, r4 = self.post({"model": "basalt", "input": [user1, s1, res1, c1, out1, user2, s2, res2],
                              "tools": tools})
        self.assertEqual(code, 200, r4)
        p4 = self.engine.last_prompt
        self.assertEqual(p4[:len(p3)], p3)
        c2, = r4["output"]
        self.assertEqual((c2["type"], c2["name"], json.loads(c2["arguments"])),
                         ("function_call", "beta_fn", {"item": "b2"}))


class InterruptedToolCall(test_responses.Server):
    script = ("</think>\n\n<tool_call>\n<function=read_forecast>\n"
              "<parameter=city>\nMon")

    def test_eos_mid_tool_call_is_an_incomplete_response(self):
        tools = [{"type": "function", "name": "read_forecast", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"],
        }}]
        for stream in (False, True):
            with self.subTest(stream=stream):
                code, result = self.post({"input": "Get the forecast.", "tools": tools, "stream": stream})
                self.assertEqual(code, 200, result)
                if stream:
                    self.assertEqual(result[-1]["type"], "response.incomplete")
                    self.assertNotIn("response.completed", [event["type"] for event in result])
                    result = result[-1]["response"]
                self.assertEqual(result["status"], "incomplete")
                self.assertIsNone(result["incomplete_details"])
                call = next(item for item in result["output"] if item["type"] == "function_call")
                self.assertEqual(call["status"], "incomplete")
                self.assertEqual(call["name"], "read_forecast")


class AssemblerStreaming(unittest.TestCase):
    def test_in_progress_and_failed_flush_buffered_deltas(self):
        from serve.api.responses import Assembler
        from serve.frontend import Event, ToolCall

        asm = Assembler({"input": "hi"}, "basalt", 4, {}, True, rid="resp_flush")
        asm.start()
        asm.feed(Event("reasoning", "step "))
        asm.feed(Event("reasoning", "1"))
        mid_r = asm.in_progress()["response"]["output"]
        self.assertEqual(mid_r[0]["content"][0]["text"], "step 1")
        self.assertEqual(mid_r[0]["summary"], [])
        asm.feed(Event("reasoning", " + 2"))
        mid_r2 = asm.in_progress()["response"]["output"]
        self.assertEqual(mid_r2[0]["content"][0]["text"], "step 1 + 2")

        asm.feed(Event("content", "Hello"))
        asm.feed(Event("content", " 世界"))
        mid_c = asm.in_progress()["response"]["output"]
        self.assertEqual(mid_c[1]["content"][0]["text"], "Hello 世界")
        asm.feed(Event("content", "!"))

        call = ToolCall("read", {"path": "a.txt"}, id="c1")
        asm.feed(Event("tool_start", call=call))
        asm.feed(Event("tool_args", '{"path":', call=call))
        mid_t = asm.in_progress()["response"]["output"]
        self.assertEqual(mid_t[2]["arguments"], '{"path":')
        asm.feed(Event("tool_args", '"a.txt"}', call=call))
        asm.feed(Event("tool_call", call=call))

        done_evs = asm.finish({"finish": "stop", "completion_tokens": 10})
        final = done_evs[-1]["response"]
        self.assertNotIn("timings", done_evs[-1])
        self.assertNotIn("timings", final)
        self.assertEqual(final["output"][0]["content"][0]["text"], "step 1 + 2")
        self.assertTrue(final["output"][0]["encrypted_content"].startswith(ENCRYPTED_PREFIX))
        self.assertEqual(final["output"][1]["content"][0]["text"], "Hello 世界!")
        self.assertEqual(final["output"][2]["arguments"], '{"path":"a.txt"}')

        # failed() mid-stream must flush pending chunks into the incomplete item before closing it.
        asm_fail = Assembler({"input": "hi"}, "basalt", 4, {}, False, rid="resp_fail")
        asm_fail.start()
        asm_fail.feed(Event("content", "partial "))
        asm_fail.feed(Event("content", "text"))
        failed_ev = asm_fail.failed("engine error")
        self.assertEqual(failed_ev["response"]["status"], "failed")
        self.assertEqual(failed_ev["response"]["output"][0]["status"], "incomplete")
        self.assertEqual(failed_ev["response"]["output"][0]["content"][0]["text"], "partial text")

    def test_summary_channel_carries_the_thinking_and_its_logprobs_alone(self):
        from serve.api.logprobs import REQUEST_KEY as LP_KEY
        from serve.api.responses import Assembler
        from serve.frontend import Event

        def lp(tok):
            return {"token": tok, "logprob": -0.1, "bytes": list(tok.encode()), "top_logprobs": []}

        asm = Assembler({"input": "hi", "reasoning": {"summary": "auto"}, LP_KEY: 0}, "basalt", 4, {}, True,
                        rid="resp_sum")
        evs = asm.start()
        for tok in ("step ", "1"):
            asm.logprob("reasoning", lp(tok))
            evs += asm.feed(Event("reasoning", tok))
        mid = asm.in_progress()["response"]["output"][0]
        self.assertEqual((mid["summary"], "content" in mid), ([{"type": "summary_text", "text": "step 1"}], False))
        asm.logprob("reasoning", lp("</think>"))         # a held token: flushed on the summary channel at close
        evs += asm.feed(Event("content", "ok"))
        evs += asm.finish({"finish": "stop", "completion_tokens": 4})
        self.assertFalse([e for e in evs if e["type"].startswith("response.reasoning_text")])
        deltas = [e for e in evs if e["type"] == "response.reasoning_summary_text.delta"]
        self.assertEqual([e["delta"] for e in deltas], ["step ", "1", ""])
        self.assertEqual([[x["token"] for x in e["logprobs"]] for e in deltas], [["step "], ["1"], ["</think>"]])
        rs = evs[-1]["response"]["output"][0]
        self.assertEqual(rs["summary"], [{"type": "summary_text", "text": "step 1"}])
        self.assertNotIn("content", rs)
        self.assertEqual(len(rs["logprobs"]), 3)
        self.assertEqual(input_messages({"input": [{"role": "user", "content": "hi"}, rs,
                                                   {"role": "assistant", "content": "ok"}]})[1]["reasoning_content"],
                         "step 1")

    def test_long_streams_and_multi_call_logprobs(self):
        from serve.api.logprobs import REQUEST_KEY as LP_KEY
        from serve.api.responses import Assembler
        from serve.frontend import Event, ToolCall

        def lp(tok):
            return {"token": tok, "logprob": -0.1, "bytes": list(tok.encode()), "top_logprobs": []}

        asm = Assembler({"input": "hi", LP_KEY: 0}, "basalt", 8, {}, False, rid="resp_long")
        evs = asm.start()
        n_r, n_c = 2000, 2000
        for i in range(n_r):
            tok = f"r{i % 10}"
            asm.logprob("reasoning", lp(tok))
            evs += asm.feed(Event("reasoning", tok))
        for i in range(n_c):
            tok = f"c{i % 10}"
            asm.logprob("content", lp(tok))
            evs += asm.feed(Event("content", tok))

        n_calls = 12
        for ci in range(n_calls):
            call = ToolCall(f"fn_{ci}", {}, id=f"call_{ci}")
            evs += asm.feed(Event("tool_start", call=call))
            pieces = ['{"k":"', *([f"v{ci}"] * 20), '"}']
            for piece in pieces:
                asm.logprob("tool", lp(piece), ci)
                evs += asm.feed(Event("tool_args", piece, call=call))
            asm.logprob("tool", lp("end"), ci)
            evs += asm.feed(Event("tool_call", call=call))

        evs += asm.finish({"finish": "stop", "completion_tokens": n_r + n_c + n_calls * 23})
        self.assertEqual([e["sequence_number"] for e in evs], list(range(len(evs))))
        self.assertEqual(sum(1 for e in evs if e["type"] == "response.reasoning_text.delta"), n_r)
        self.assertFalse([e for e in evs if e["type"].startswith("response.reasoning_summary")])
        out = evs[-1]["response"]["output"]
        self.assertEqual(len(out), 2 + n_calls)
        self.assertEqual(out[0]["content"][0]["text"], "".join(f"r{i % 10}" for i in range(n_r)))
        self.assertEqual(out[0]["summary"], [])
        self.assertEqual(len(out[0]["logprobs"]), n_r)
        self.assertEqual(out[1]["content"][0]["text"], "".join(f"c{i % 10}" for i in range(n_c)))
        self.assertEqual(len(out[1]["content"][0]["logprobs"]), n_c)
        for ci in range(n_calls):
            item = out[2 + ci]
            self.assertEqual(item["arguments"], '{"k":"' + f"v{ci}" * 20 + '"}')
            self.assertEqual(len(item["logprobs"]), 23)
            self.assertEqual(item["logprobs"][-1]["token"], "end")

    def test_commentary_or_thinking_between_parallel_calls_stays_one_turn_and_keeps_result_order(self):
        from serve.api.responses import Assembler
        from serve.frontend import Event, ToolCall
        from serve.models.qwen4 import Qwen4

        c1 = ToolCall("read_a", {"path": "a.txt"}, id="call_1")
        c2 = ToolCall("read_b", {"path": "b.txt"}, id="call_2")
        cases = (
            ([Event("reasoning", "Check a"), Event("content", "First."), Event("tool_call", call=c1),
              Event("content", "Now check b."), Event("tool_call", call=c2)],
             "First.\nNow check b.", "Check a"),
            ([Event("reasoning", "Check a"), Event("tool_call", call=c1),
              Event("reasoning", "Check b"), Event("tool_call", call=c2)],
             "", "Check a\nCheck b"),
        )
        results = (
            [{"type": "function_call_output", "call_id": "call_1", "output": "OUT_A"},
             {"type": "function_call_output", "call_id": "call_2", "output": "OUT_B"}],
            [{"type": "function_call_output", "call_id": "call_2", "output": "OUT_B"},
             {"type": "function_call_output", "call_id": "call_1", "output": "OUT_A"}],
        )
        for stream, want_content, want_reasoning in cases:
            asm = Assembler({"input": "hi"}, "basalt", 10, {}, False)
            asm.start()
            for ev in stream:
                asm.feed(ev)
            output = asm.finish({"finish": "stop", "completion_tokens": 12})[-1]["response"]["output"]
            for pair in results:
                msgs = input_messages({"input": [{"role": "user", "content": "Compare"}, *output, *pair]})
                self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "tool", "tool"])
                self.assertEqual(msgs[1]["content"], want_content)
                self.assertEqual(msgs[1].get("reasoning_content"), want_reasoning)
                self.assertEqual([c["function"]["name"] for c in msgs[1]["tool_calls"]], ["read_a", "read_b"])
                self.assertEqual([m["content"] for m in msgs[2:]], ["OUT_A", "OUT_B"])
                rendered = Qwen4().template("").render(msgs)
                self.assertLess(rendered.index("OUT_A"), rendered.index("OUT_B"))

    def test_trailing_assistant_text_or_thinking_after_tool_call_keeps_gemma4_tool_output(self):
        from pathlib import Path
        from serve.api.responses import Assembler
        from serve.frontend import Event, ToolCall
        from serve.models.gemma4 import Gemma4

        c1 = ToolCall("read_a", {"path": "a.txt"}, id="call_1")
        gemma4_src = (Path(__file__).resolve().parent / "fixtures" / "gemma4_chat_template.jinja").read_text(
            encoding="utf-8"
        )
        gemma4 = Gemma4().template(gemma4_src)
        for tail, field, text in ((Event("content", "Checking..."), "content", "Checking..."),
                                  (Event("reasoning", "Wait for result"), "reasoning_content", "Wait for result")):
            asm = Assembler({"input": "hi"}, "basalt", 10, {}, False)
            asm.start()
            asm.feed(Event("tool_call", call=c1))
            asm.feed(tail)
            output = asm.finish({"finish": "stop", "completion_tokens": 8})[-1]["response"]["output"]
            msgs = input_messages({"input": [
                {"role": "user", "content": "Read"},
                *output,
                {"type": "function_call_output", "call_id": "call_1", "output": "TOOL_RESULT_TEXT"},
            ]})
            self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "tool"])
            self.assertEqual(msgs[1].get(field), text)
            prompt = gemma4.render(msgs, bos_token="<bos>", enable_thinking=True)
            self.assertIn("TOOL_RESULT_TEXT", prompt)

    def test_thinking_after_a_completed_non_tool_turn_still_starts_a_new_turn(self):
        msgs = input_messages({"input": [
            {"role": "user", "content": "q"},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "r1"}]},
            {"type": "message", "role": "assistant", "content": "a1"},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "r2"}]},
            {"type": "function_call", "call_id": "c1", "name": "exec_command", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
        ]})
        self.assertEqual(msgs, [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
            {"role": "assistant", "content": "", "reasoning_content": "r2",
             "tool_calls": [{"function": {"name": "exec_command", "arguments": {}}}]},
            {"role": "tool", "content": "ok"},
        ])

    def test_long_fragmented_tool_turn_joins_once_with_newline_and_image_boundaries(self):
        import tracemalloc

        img_a = "data:image/png;base64,iVBORw0KGgo="
        img_b = "data:image/png;base64,R0lGODlhAQABAAAAACw="
        boundary_items = [
            {"role": "user", "content": "inspect"},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "part1 "}]},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "part2"}]},
            {"type": "function_call", "call_id": "c1", "name": "read_a", "arguments": "{}"},
            {"type": "message", "role": "assistant", "content": "alpha\n"},
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "beta"},
                {"type": "input_image", "image_url": img_a},
                {"type": "output_text", "text": "gamma"},
            ]},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "mid\n"}]},
            {"type": "function_call", "call_id": "c2", "name": "read_b", "arguments": "{}"},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "tail"}]},
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "delta"},
                {"type": "input_image", "image_url": img_b},
            ]},
        ]
        # Verify both end-of-input turn closure and explicit tool-output closure.
        for suffix in ([], [{"type": "function_call_output", "call_id": "c1", "output": "ok"}]):
            msgs = input_messages({"input": [*boundary_items, *suffix]})
            self.assertEqual(msgs[1]["reasoning_content"], "part1 part2\nmid\ntail")
            self.assertEqual(msgs[1]["content"], [
                {"type": "text", "text": "alpha\nbeta"},
                {"type": "image", "source": img_a},
                {"type": "text", "text": "gamma\ndelta"},
                {"type": "image", "source": img_b},
            ])

        n = 2000
        chunk_c = "c" * 32
        chunk_r = "r" * 32
        long_items = [
            {"role": "user", "content": "go"},
            {"type": "function_call", "call_id": "c0", "name": "step", "arguments": "{}"},
        ]
        for _ in range(n):
            long_items.append({"type": "message", "role": "assistant", "content": chunk_c})
            long_items.append({"type": "reasoning", "content": [{"type": "reasoning_text", "text": chunk_r}]})
            long_items.append({"type": "function_call", "call_id": "cx", "name": "noop", "arguments": "{}"})
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            msgs = input_messages({"input": long_items})
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(msgs[1]["content"], "\n".join([chunk_c] * n))
        self.assertEqual(msgs[1]["reasoning_content"], "\n".join([chunk_r] * n))
        self.assertEqual(len(msgs[1]["tool_calls"]), n + 1)
        # Single-pass join stays well under 16 MiB (quadratic copying of 2000 x 32-char fragments exceeded 130M chars).
        self.assertLess(peak, 16 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
