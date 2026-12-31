"""A client that keeps one assistant message per user turn sends every tool call of the turn in that message, followed
by all the results. The model wrote them step by step (calls, results, calls, results); the merged form moves each
later call in front of the earlier results, so the prompt stops continuing what the engine holds and the turn is read
again. DeepSeek's call ids carry the response that issued them; openai_to_messages puts the steps back."""
import unittest

from serve.frontend import openai_to_messages
from serve.models.deepseek41 import DeepseekParser, DeepseekTemplate

TOOLS = [
    {"type": "function", "function": {"name": "tide_table", "description": "Tide times for a harbour.",
     "parameters": {"type": "object", "properties": {"harbour": {"type": "string"}}, "required": ["harbour"]}}},
    {"type": "function", "function": {"name": "ferry_times", "description": "Ferry departures between two harbours.",
     "parameters": {"type": "object", "properties": {"origin": {"type": "string"}, "destination": {"type": "string"}},
                    "required": ["origin", "destination"]}}},
]
USER = {"role": "user", "content": "Can I take the ferry from Port Alder to Greywick at low tide tomorrow?"}
# two calls of a first response, one of a second, one of a third
A1, A2, B1, C1 = "call_3f9a1c0b7d2e4a61_1", "call_3f9a1c0b7d2e4a61_2", "call_c04d55e1920b4b7e_1", "call_5a7e2b9914cf4d03_1"
OLD1, OLD2 = "call_3f9a1c0b7d2e4a6188c5e0d1", "call_91be07aa4c3d4f02a7716b2e"     # ids without a response mark


def call(cid):
    """A call whose argument names it, so it can be told apart after the conversion drops the ids."""
    return {"id": cid, "type": "function", "function": {"name": "tide_table", "arguments": {"harbour": cid}}}


def result(cid):
    return {"role": "tool", "tool_call_id": cid, "content": f"{cid} " * 200}


def asst(calls, content=None):
    return {"role": "assistant", "content": content, "tool_calls": calls}


def convert(messages):
    return openai_to_messages({"messages": messages})[0]


def shape(messages):
    """(role, the calls it makes or the call it answers) for each converted message."""
    def of(m):
        if m["role"] == "tool":
            return str(m["content"]).split()[0]
        return tuple(c["function"]["arguments"]["harbour"] for c in m.get("tool_calls") or ()) or None
    return [(m["role"], of(m)) for m in messages]


def prompt(messages):
    msgs, tools, kwargs = openai_to_messages({"messages": messages, "tools": TOOLS})
    return DeepseekTemplate().render(msgs, tools=tools, add_generation_prompt=True, **kwargs)


def kept(before, after):
    """Characters of the prompt `before` that the prompt `after` continues."""
    n = 0
    while n < min(len(before), len(after)) and before[n] == after[n]:
        n += 1
    return n


class Steps(unittest.TestCase):
    def test_parser_ids_name_the_response(self):
        a, b = DeepseekParser(tools=[{"name": "x"}]), DeepseekParser(tools=[{"name": "x"}])
        self.assertRegex(a.step, r"\A[0-9a-f]{16}\Z")
        self.assertNotEqual(a.step, b.step)

    def test_merged_turn_is_split_by_response(self):
        merged = [USER, asst([call(A1), call(A2), call(B1)]), result(A1), result(A2), result(B1)]
        self.assertEqual(shape(convert(merged)), [("user", None), ("assistant", (A1, A2)), ("tool", A1), ("tool", A2),
                                                  ("assistant", (B1,)), ("tool", B1)])

    def test_merged_requests_continue_the_previous_prompt(self):
        """Three responses of one turn, as a merging client sends them request by request: each prompt continues
        the one before it, as the stepwise form does."""
        s1, s2, s3 = [call(A1), call(A2)], [call(B1)], [call(C1)]
        ra, rb, rc = [result(A1), result(A2)], [result(B1)], [result(C1)]
        stepwise = [[USER], [USER, asst(s1), *ra], [USER, asst(s1), *ra, asst(s2), *rb],
                    [USER, asst(s1), *ra, asst(s2), *rb, asst(s3), *rc]]
        merged = [[USER], [USER, asst(s1), *ra], [USER, asst(s1 + s2), *ra, *rb], [USER, asst(s1 + s2 + s3), *ra, *rb, *rc]]
        for requests in (stepwise, merged):
            prompts = [prompt(r) for r in requests]
            for before, after in zip(prompts, prompts[1:]):
                self.assertGreaterEqual(kept(before, after), len(before) - 16)      # all but the generation prompt
        self.assertEqual([prompt(r) for r in merged], [prompt(r) for r in stepwise])

    def test_stepwise_history_is_untouched(self):
        steps = [USER, asst([call(A1)]), result(A1), asst([call(B1)]), result(B1)]
        self.assertEqual(shape(convert(steps)), [("user", None), ("assistant", (A1,)), ("tool", A1), ("assistant", (B1,)), ("tool", B1)])

    def test_calls_of_one_response_stay_together(self):
        """Four calls issued together are one step, whatever a merged turn of four single calls would look like."""
        ids = [f"call_3f9a1c0b7d2e4a61_{n}" for n in range(1, 5)]
        together = [USER, asst([call(i) for i in ids]), *[result(i) for i in ids]]
        self.assertEqual(shape(convert(together)), [("user", None), ("assistant", tuple(ids)), *[("tool", i) for i in ids]])

    def test_ids_without_a_mark_keep_their_order(self):
        """Another server's ids, older ids, or a mix of marked and unmarked ones: the message is left as it was sent."""
        for calls in ([call(OLD1), call(OLD2)], [call("toolu_01"), call("call_abc")], [call(OLD1), call(A1), call(B1)],
                      [call(A1), call(OLD1), call(B1)], [call(A1), call(B1), call(OLD1)]):
            ids = tuple(c["id"] for c in calls)
            merged = [USER, asst(calls), *[result(i) for i in ids]]
            self.assertEqual(shape(convert(merged)), [("user", None), ("assistant", ids), *[("tool", i) for i in ids]])

    def test_results_in_reverse_order_stay_with_their_call(self):
        merged = [USER, asst([call(A1), call(A2), call(B1), call(C1)]), result(C1), result(B1), result(A2), result(A1)]
        in_order = [USER, asst([call(A1), call(A2), call(B1), call(C1)]), result(A1), result(A2), result(B1), result(C1)]
        self.assertEqual(shape(convert(merged)), [("user", None), ("assistant", (A1, A2)), ("tool", A1), ("tool", A2),
                                                  ("assistant", (B1,)), ("tool", B1), ("assistant", (C1,)), ("tool", C1)])
        self.assertEqual(prompt(merged), prompt(in_order))

    def test_one_response_split_by_another_is_left_alone(self):
        merged = [USER, asst([call(A1), call(B1), call(A2)]), result(A1), result(B1), result(A2)]
        self.assertEqual(shape(convert(merged))[1], ("assistant", (A1, B1, A2)))

    def test_result_of_an_unknown_call_leaves_the_message(self):
        merged = [USER, asst([call(A1), call(B1)]), result(A1), result(C1)]
        self.assertEqual(shape(convert(merged))[1], ("assistant", (A1, B1)))

    def test_missing_or_repeated_results_leave_the_history_as_sent(self):
        """Only a turn with exactly one result for every call is put back; anything else keeps the order it came in."""
        calls = [call(A1), call(A2), call(B1)]
        for results in ([B1, A1], [B1, A1, A1], [A1, A2, B1, B1], [A1, A1, B1], []):
            merged = [USER, asst(calls), *[result(i) for i in results]]
            with self.subTest(results=results):
                self.assertEqual(shape(convert(merged)), [("user", None), ("assistant", (A1, A2, B1)), *[("tool", i) for i in results]])
                self.assertEqual(shape(convert([*merged, {"role": "user", "content": "and then?"}]))[1],
                                 ("assistant", (A1, A2, B1)))

    def test_last_step_keeps_reasoning_precedence_and_validation(self):
        def merged(**fields):
            return convert([USER, {**asst([call(A1), call(B1)]), **fields}, result(A1), result(B1)])

        for primary, expected in (("", None), (None, "backup"), ("first", "first")):
            with self.subTest(primary=primary):
                messages = merged(reasoning_content=primary, reasoning="backup")
                self.assertNotIn("reasoning_content", messages[1])
                self.assertEqual(messages[3].get("reasoning_content"), expected)
        for key in ("reasoning_content", "reasoning"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"{key} must be a string"):
                merged(**{key: False})

    def test_closing_text_follows_the_last_step(self):
        merged = [USER, asst([call(A1), call(B1)], "The 07:20 ferry works."), result(A1), result(B1),
                  {"role": "user", "content": "thanks"}]
        self.assertEqual(shape(convert(merged)), [("user", None), ("assistant", (A1,)), ("tool", A1), ("assistant", (B1,)),
                                                  ("tool", B1), ("assistant", None), ("user", None)])


if __name__ == "__main__":
    unittest.main()
