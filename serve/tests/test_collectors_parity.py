"""Parity and scaling tests for Anthropic and OpenAI stream collectors and event emitters."""
from __future__ import annotations

import json
import unittest

from serve.api import logprobs
from serve.api.anthropic import anthropic_collect, anthropic_events
from serve.api.openai import openai_chunks, openai_collect
from serve.frontend import Event, ToolCall


def _canonical(obj) -> str:
    """Serialize preserving exact dict key insertion order."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=False)


def _lp(token: str, value: float = -0.25) -> dict:
    return {"token": token, "logprob": value, "bytes": list(token.encode("utf-8")), "top_logprobs": []}


class _ListService:
    def __init__(self, items, model: str = "test-model"):
        self._items = items
        self.model = model

    def run(self, *args, **kwargs):
        yield from self._items


class _LiveId:
    def __init__(self, rid: str):
        self.id = rid


class AnthropicEventsTests(unittest.TestCase):
    def test_multi_block_stream_events_and_key_order(self):
        c0 = ToolCall("lookup", {"q": "alpha"}, id="call_0")
        c1 = ToolCall("calc", {"x": 1, "y": 2}, id="call_1")
        items = [
            ("ping", None),
            ("logprobs", ("reasoning", _lp("th"), None)),
            ("event", Event("reasoning", "th")),
            ("event", Event("reasoning", "")),
            ("logprobs", ("reasoning", _lp("ink"), None)),
            ("event", Event("reasoning", "ink")),
            ("logprobs", ("content", _lp("Hi"), None)),
            ("event", Event("content", "Hi")),
            ("event", Event("content", "")),
            ("logprobs", ("content", _lp("!"), None)),
            ("event", Event("content", "!")),
            ("logprobs", ("tool", _lp("{"), 0)),
            ("event", Event("tool_start", call=c0)),
            ("event", Event("tool_args", '{"q":', call=c0)),
            ("logprobs", ("tool", _lp("}"), 0)),
            ("event", Event("tool_args", '"alpha"}', call=c0)),
            ("event", Event("tool_call", call=c0)),
            ("logprobs", ("tool", _lp("c1"), 1)),
            ("event", Event("tool_call", call=c1)),
            ("logprobs", ("tool", _lp("end"), 1)),
            ("done", {"finish": "stop", "completion_tokens": 12, "reused": 2,
                      "timings": {"predicted_n": 12}}),
        ]
        svc = _ListService(items)
        req = {"stream": True, logprobs.REQUEST_KEY: 0}
        events = list(anthropic_events(svc, req, [1, 2, 3, 4, 5], True, [], 64, None, live=_LiveId("msg_fixed")))

        # Check block start/stop sequence and exact key ordering of block dicts
        starts = [e["content_block"] for item in events if item is not None
                  for name, e in (item,) if name == "content_block_start"]
        self.assertEqual([list(b.keys()) for b in starts], [
            ["type", "thinking", "signature"],
            ["type", "text"],
            ["type", "id", "name", "input"],
            ["type", "id", "name", "input"],
        ])
        self.assertEqual([b["type"] for b in starts], ["thinking", "text", "tool_use", "tool_use"])

        collected = anthropic_collect(events)
        expected = {
            "id": "msg_fixed",
            "type": "message",
            "role": "assistant",
            "model": "test-model",
            "content": [
                {"type": "thinking", "thinking": "think", "signature": ""},
                {"type": "text", "text": "Hi!"},
                {"type": "tool_use", "id": "call_0", "name": "lookup", "input": {"q": "alpha"}},
                {"type": "tool_use", "id": "call_1", "name": "calc", "input": {"x": 1, "y": 2}},
            ],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 3, "output_tokens": 12, "cache_read_input_tokens": 2},
            "timings": {"predicted_n": 12},
            "logprobs": {
                "content": [_lp("Hi"), _lp("!")],
                "reasoning_content": [_lp("th"), _lp("ink")],
                "tool_calls": [
                    {"index": 0, "content": [_lp("{"), _lp("}")]},
                    {"index": 1, "content": [_lp("c1"), _lp("end")]},
                ],
            },
        }
        self.assertEqual(_canonical(collected), _canonical(expected))

    def test_events_without_logprobs_and_stop_sequence(self):
        items = [
            ("event", Event("reasoning", "step")),
            ("event", Event("content", "ans")),
            ("done", {"finish": "stop", "completion_tokens": 3, "stop_sequence": "END"}),
        ]
        events = list(anthropic_events(_ListService(items), {"stream": True}, [1, 2], True, [], 64, None,
                                       live=_LiveId("msg_seq")))
        for item in events:
            if item is not None:
                self.assertNotIn("logprobs", item[1])
        collected = anthropic_collect(events)
        self.assertEqual(collected["stop_reason"], "stop_sequence")
        self.assertEqual(collected["stop_sequence"], "END")
        self.assertEqual(collected["content"], [
            {"type": "thinking", "thinking": "step", "signature": ""},
            {"type": "text", "text": "ans"},
        ])

    def test_events_large_stream(self):
        n = 40_000
        c0 = ToolCall("write", {"data": ""}, id="call_big")
        items = [("event", Event("reasoning", "r")) for _ in range(10_000)]
        items += [("event", Event("content", "t")) for _ in range(15_000)]
        items.append(("event", Event("tool_start", call=c0)))
        items.append(("event", Event("tool_args", '{"s":"', call=c0)))
        items += [("event", Event("tool_args", "x", call=c0)) for _ in range(n - 25_002)]
        items.append(("event", Event("tool_args", '"}', call=c0)))
        items.append(("event", Event("tool_call", call=c0)))
        items.append(("done", {"finish": "stop", "completion_tokens": n}))

        events = list(anthropic_events(_ListService(items), {"stream": True}, [1], True, [], n, None,
                                       live=_LiveId("msg_big")))
        collected = anthropic_collect(events)
        self.assertEqual(len(collected["content"]), 3)
        self.assertEqual(collected["content"][0]["thinking"], "r" * 10_000)
        self.assertEqual(collected["content"][1]["text"], "t" * 15_000)
        self.assertEqual(collected["content"][2]["input"], {"s": "x" * (n - 25_002)})
        self.assertEqual(collected["stop_reason"], "tool_use")


class AnthropicCollectEdgeCasesTests(unittest.TestCase):
    def _msg_start(self, mid: str = "msg_1"):
        return ("message_start", {"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": "m", "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 4, "output_tokens": 0}}})

    def test_partial_json_empty_invalid_and_unclosed(self):
        # Empty partial_json closed cleanly parses as empty object
        events = [
            self._msg_start(),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "tool_use", "id": "t0", "name": "noop", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "input_json_delta", "partial_json": ""}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("content_block_start", {"type": "content_block_start", "index": 1,
                                     "content_block": {"type": "tool_use", "id": "t1", "name": "bad", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                     "delta": {"type": "input_json_delta", "partial_json": '{"broken'}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
            ("content_block_start", {"type": "content_block_start", "index": 2,
                                     "content_block": {"type": "tool_use", "id": "t2", "name": "ok", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 2,
                                     "delta": {"type": "input_json_delta", "partial_json": '{"k":'}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 2,
                                     "delta": {"type": "input_json_delta", "partial_json": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 2,
                                     "delta": {"type": "input_json_delta", "partial_json": '"v"}'}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 2}),
            ("message_delta", {"type": "message_delta",
                               "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                               "usage": {"output_tokens": 5}}),
            ("message_stop", {"type": "message_stop"}),
        ]
        msg = anthropic_collect(events)
        self.assertEqual(_canonical(msg["content"]), _canonical([
            {"type": "tool_use", "id": "t0", "name": "noop", "input": {}},
            {"type": "tool_use", "id": "t2", "name": "ok", "input": {"k": "v"}},
        ]))

    def test_empty_partial_json_without_stop_drops_block(self):
        events = [
            self._msg_start(),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "tool_use", "id": "t0", "name": "f", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "input_json_delta", "partial_json": ""}}),
        ]
        msg = anthropic_collect(events)
        self.assertEqual(msg["content"], [])
        self.assertEqual(msg["stop_reason"], "end_turn")

    def test_tool_block_without_deltas_kept_when_unclosed(self):
        events = [
            self._msg_start(),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "tool_use", "id": "t0", "name": "f", "input": {}}}),
        ]
        msg = anthropic_collect(events)
        self.assertEqual(_canonical(msg["content"]), _canonical([
            {"type": "tool_use", "id": "t0", "name": "f", "input": {}},
        ]))

    def test_unclosed_text_and_thinking_and_initial_values_preserved(self):
        events = [
            self._msg_start(),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "thinking", "thinking": "pre:", "signature": "sig1"}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "thinking_delta", "thinking": "a"}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "thinking_delta", "thinking": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "thinking_delta", "thinking": "b"}}),
            # Next block starts without content_block_stop on previous block
            ("content_block_start", {"type": "content_block_start", "index": 1,
                                     "content_block": {"type": "text", "text": "hello "}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                     "delta": {"type": "text_delta", "text": "world"}}),
        ]
        msg = anthropic_collect(events)
        self.assertEqual(_canonical(msg["content"]), _canonical([
            {"type": "thinking", "thinking": "pre:ab", "signature": "sig1"},
            {"type": "text", "text": "hello world"},
        ]))

    def test_message_delta_without_message_start_and_empty_logprobs(self):
        events = [
            None,
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "tool_use", "id": "t0", "name": "f", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "input_json_delta", "partial_json": "{}"},
                                     "logprobs": []}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta",
                               "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                               "usage": {"output_tokens": 1}}),
        ]
        msg = anthropic_collect(events)
        expected = {
            "id": "",
            "type": "message",
            "role": "assistant",
            "model": "",
            "content": [{"type": "tool_use", "id": "t0", "name": "f", "input": {}}],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 1},
            "logprobs": {"content": [], "tool_calls": [{"index": 0, "content": []}]},
        }
        self.assertEqual(_canonical(msg), _canonical(expected))


class OpenAICollectTests(unittest.TestCase):
    def _chunk(self, delta: dict, finish: str | None = None, *, logprobs_part_obj=None,
               usage=..., timings=None):
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        if logprobs_part_obj is not None:
            choice["logprobs"] = logprobs_part_obj
        out = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 123, "model": "m",
               "choices": [choice]}
        if usage is not ...:
            out["usage"] = usage
        if timings is not None:
            out["timings"] = timings
        return out

    def test_multi_tool_calls_out_of_order_split_name_and_args_with_logprobs(self):
        chunks = [
            None,
            self._chunk({"role": "assistant", "content": ""}),
            self._chunk({"reasoning_content": "plan "}, logprobs_part_obj={"content": [], "reasoning_content": [_lp("plan")]}),
            self._chunk({"reasoning_content": ""}),
            self._chunk({"reasoning_content": "now"}),
            self._chunk({"content": "hi "}, logprobs_part_obj={"content": [_lp("hi")]}),
            self._chunk({"content": ""}),
            self._chunk({"content": "there"}),
            # Out-of-order tool call indices with chunked name and arguments
            self._chunk({"tool_calls": [{"index": 1, "id": "call_1", "type": "function",
                                         "function": {"name": "sec", "arguments": '{"b":'}}]},
                        logprobs_part_obj={"content": [], "tool_calls": [{"index": 1, "content": [_lp("1a")]}]}),
            self._chunk({"tool_calls": [{"index": 0, "id": "call_0", "type": "function",
                                         "function": {"name": "first", "arguments": '{"a": 1'}}]}),
            self._chunk({"tool_calls": [{"index": 1, "id": "", "function": {"name": "ond", "arguments": " 2}"}},
                                        {"index": 0, "function": {"arguments": "}"}}]},
                        logprobs_part_obj={"content": [], "tool_calls": [{"index": 1, "content": [_lp("1b")]}]}),
            self._chunk({}, "tool_calls",
                        usage={"prompt_tokens": 5, "completion_tokens": 9, "total_tokens": 14},
                        timings={"predicted_n": 9}),
        ]
        out = openai_collect(iter(chunks))
        expected = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 123,
            "model": "m",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "hi there",
                    "reasoning_content": "plan now",
                    "tool_calls": [
                        {"id": "call_0", "type": "function", "function": {"name": "first", "arguments": '{"a": 1}'}},
                        {"id": "call_1", "type": "function", "function": {"name": "second", "arguments": '{"b": 2}'}},
                    ],
                },
                "finish_reason": "tool_calls",
                "logprobs": {
                    "content": [_lp("hi")],
                    "reasoning_content": [_lp("plan")],
                    "tool_calls": [{"index": 1, "content": [_lp("1a"), _lp("1b")]}],
                },
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 9, "total_tokens": 14},
            "timings": {"predicted_n": 9},
        }
        self.assertEqual(_canonical(out), _canonical(expected))

    def test_missing_index_content_none_usage_none_and_incomplete_json_filter(self):
        # Tool calls with omitted index default to len(by_index)
        chunks = [
            self._chunk({"role": "assistant", "content": ""}),
            self._chunk({"tool_calls": [{"id": "c0", "function": {"name": "ok", "arguments": '{"x": 1}'}}]}),
            self._chunk({"tool_calls": [{"id": "c1", "function": {"name": "cut", "arguments": '{"y":'}}]}),
            self._chunk({}, "stop", usage=None),
        ]
        out = openai_collect(chunks)
        expected = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 123,
            "model": "m",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c0", "type": "function", "function": {"name": "ok", "arguments": '{"x": 1}'}},
                    ],
                },
                "finish_reason": "stop",
            }],
            "usage": None,
        }
        self.assertEqual(_canonical(out), _canonical(expected))

    def test_empty_and_heartbeat_streams_key_order(self):
        expected = {
            "id": "",
            "object": "chat.completion",
            "created": 0,
            "model": "",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": None},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        self.assertEqual(_canonical(openai_collect([])), _canonical(expected))
        self.assertEqual(_canonical(openai_collect([None, None])), _canonical(expected))

    def test_usage_only_trailing_chunk_is_collected(self):
        items = [
            ("event", Event("content", "hi")),
            ("done", {"finish": "stop", "completion_tokens": 3, "reused": 1, "reasoning_tokens": 0}),
        ]
        chunks = openai_chunks(_ListService(items), {"stream": True}, [1, 2], True, [], 16, None,
                               include_usage=True, live=_LiveId("chatcmpl-usage"))
        out = openai_collect(chunks)
        self.assertEqual(out["choices"][0]["message"]["content"], "hi")
        self.assertEqual(out["choices"][0]["finish_reason"], "stop")
        self.assertEqual(out["usage"]["prompt_tokens"], 2)
        self.assertEqual(out["usage"]["completion_tokens"], 3)
        self.assertEqual(out["usage"]["total_tokens"], 5)
        self.assertEqual(out["usage"]["prompt_tokens_details"]["cached_tokens"], 1)

    def test_large_tool_call_and_reasoning_stream(self):
        n = 40_000
        c0 = ToolCall("emit", {"payload": ""}, id="call_0")
        items = [("event", Event("reasoning", "r")) for _ in range(10_000)]
        items += [("event", Event("content", "c")) for _ in range(10_000)]
        items.append(("event", Event("tool_start", call=c0)))
        items.append(("event", Event("tool_args", '{"payload":"', call=c0)))
        items += [("event", Event("tool_args", "a", call=c0)) for _ in range(n - 20_002)]
        items.append(("event", Event("tool_args", '"}', call=c0)))
        items.append(("event", Event("tool_call", call=c0)))
        items.append(("done", {"finish": "stop", "completion_tokens": n}))

        chunks = openai_chunks(_ListService(items), {"stream": True}, [1, 2], True, [], n, None,
                               live=_LiveId("chatcmpl-big"))
        out = openai_collect(chunks)
        msg = out["choices"][0]["message"]
        self.assertEqual(msg["content"], "c" * 10_000)
        self.assertEqual(msg["reasoning_content"], "r" * 10_000)
        self.assertEqual(len(msg["tool_calls"]), 1)
        self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]),
                         {"payload": "a" * (n - 20_002)})
        self.assertEqual(out["choices"][0]["finish_reason"], "tool_calls")


if __name__ == "__main__":
    unittest.main()
