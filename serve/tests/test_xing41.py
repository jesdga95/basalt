"""Unit and streaming-parity tests for the Xing4.1-Flash serve dialect and parser."""
import json
import random
import unittest

from serve.models import dialect_for
from serve.models import xing41 as x41

TOOLS = [
    {
        "name": "write_file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "count": {"type": "integer"},
                "meta": {"type": "object"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "ping",
        "parameters": {"type": "object", "properties": {}},
    },
]


def _run(make_parser, chunks):
    p = make_parser()
    events = []
    for c in chunks:
        events.extend(p.feed(c))
    events.extend(p.finish())
    return events


def _summarize(events):
    reasoning, content, calls = [], [], []
    streamed, order = {}, []
    for ev in events:
        if ev.kind == "reasoning":
            reasoning.append(ev.text)
        elif ev.kind == "content":
            content.append(ev.text)
        elif ev.kind == "tool_start":
            streamed[ev.call.id] = []
            order.append(ev.call.id)
        elif ev.kind == "tool_args":
            streamed[ev.call.id].append(ev.text)
        elif ev.kind == "tool_call":
            calls.append((ev.call.name, ev.call.arguments))
    return "".join(reasoning), "".join(content), calls, ["".join(streamed[i]) for i in order]


def _marker_boundary_chunks(text: str) -> list[str]:
    cuts = set()
    for m in (x41.THINK, x41.THINK_END, x41.CALL, x41.CALL_END, x41.KEY, x41.KEY_END, x41.VALUE, x41.VALUE_END):
        idx = text.find(m)
        while idx >= 0:
            for off in (1, len(m) // 2, len(m) - 1):
                if 0 < idx + off < len(text):
                    cuts.add(idx + off)
            idx = text.find(m, idx + 1)
    out, last = [], 0
    for pos in sorted(cuts):
        out.append(text[last:pos])
        last = pos
    if last < len(text):
        out.append(text[last:])
    return out


class TestXing41Dialect(unittest.TestCase):
    def test_dialect_registration_and_openings(self):
        d = dialect_for("xing41")
        self.assertEqual(d.name, "xing41")
        self.assertEqual(d.stop_texts, ("<_end>", "<_user>", "<_observation>"))
        self.assertEqual(d.reasoning_close, "</think>")
        self.assertEqual(d.forced_opening("write_file"), "<tool_call>write_file")
        self.assertEqual(d.unguarded_opening("write_file", TOOLS), "<tool_call>write_file<param_key>")
        self.assertEqual(d.unguarded_opening("ping", TOOLS), "<tool_call>ping")

    def test_reasoning_content_and_parallel_calls_streaming_parity(self):
        sample = (
            "<think>Let me inspect the request.\nStep 2.</think>\n"
            "Running two tools now.\n"
            "<tool_call>write_file"
            "<param_key>path</param_key><param_value>/tmp/a.txt</param_value>"
            "<param_key>count</param_key><param_value>42</param_value>"
            "<param_key>meta</param_key><param_value>{\"ok\": true}</param_value>"
            "</tool_call>\n"
            "<tool_call>ping</tool_call>"
        )
        make = lambda: x41.Xing41Parser(thinking=True, tools=TOOLS, stream_tools=True)
        whole = _summarize(_run(make, [sample]))
        self.assertEqual(whole[0], "Let me inspect the request.\nStep 2.")
        self.assertEqual(whole[1], "Running two tools now.")
        self.assertEqual(
            whole[2],
            [
                ("write_file", {"path": "/tmp/a.txt", "count": 42, "meta": {"ok": True}}),
                ("ping", {}),
            ],
        )
        self.assertEqual([json.loads(s) for s in whole[3]], [whole[2][0][1], {}])

        # Exact parity under marker-boundary splits, 1-char streaming, and random chunks.
        self.assertEqual(_summarize(_run(make, _marker_boundary_chunks(sample))), whole)
        self.assertEqual(_summarize(_run(make, list(sample))), whole)
        rng = random.Random(12345)
        for _ in range(10):
            chunks, i = [], 0
            while i < len(sample):
                step = rng.randint(1, 7)
                chunks.append(sample[i:i + step])
                i += step
            self.assertEqual(_summarize(_run(make, chunks)), whole)

    def test_incomplete_param_does_not_steal_next_call_value(self):
        tools = [
            {"name": "alpha", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}},
            {"name": "beta", "parameters": {"type": "object", "properties": {"b": {"type": "string"}}}},
        ]
        cases = (
            (
                "<tool_call>alpha<param_key>a</param_key></tool_call>"
                "<tool_call>beta<param_key>b</param_key><param_value>two</param_value></tool_call>",
                [("alpha", {}), ("beta", {"b": "two"})],
            ),
            (
                "<tool_call>alpha<param_key>a</tool_call>"
                "<tool_call>beta<param_key>b</param_key><param_value>two</param_value></tool_call>",
                [("alpha", {}), ("beta", {"b": "two"})],
            ),
            (
                "<tool_call>alpha<param_key>a</param_key><param_key>b</param_key>"
                "<param_value>two</param_value></tool_call>",
                [("alpha", {"b": "two"})],
            ),
        )
        for sample, expected_calls in cases:
            for stream_tools in (True, False):
                make = lambda st=stream_tools: x41.Xing41Parser(thinking=False, tools=tools, stream_tools=st)
                whole = _summarize(_run(make, [sample]))
                self.assertEqual(whole[2], expected_calls)
                if stream_tools:
                    self.assertEqual([json.loads(s) for s in whole[3]], [args for _, args in expected_calls])
                self.assertEqual(_summarize(_run(make, list(sample))), whole)
                for split in range(1, len(sample)):
                    self.assertEqual(_summarize(_run(make, [sample[:split], sample[split:]])), whole)

    def test_no_tools_keeps_tags_as_plain_text(self):
        text = "Example: <tool_call>ping</tool_call>"
        make = lambda: x41.Xing41Parser(thinking=False, tools=None)
        reasoning, content, calls, _ = _summarize(_run(make, list(text)))
        self.assertEqual(reasoning, "")
        self.assertEqual(content, text)
        self.assertEqual(calls, [])

    def test_truncated_call_dropped_cleanly_at_finish(self):
        text = "Intro.\n<tool_call>write_file<param_key>path</param_key><param_value>/tmp/incomp"
        make = lambda: x41.Xing41Parser(thinking=False, tools=TOOLS)
        _, content, calls, _ = _summarize(_run(make, [text]))
        self.assertEqual(content, "Intro.")
        self.assertEqual(calls, [])

    def test_forced_opening_filters_wrong_tool(self):
        text = "<tool_call>ping</tool_call>"
        p = x41.Xing41Parser(thinking=False, tools=TOOLS)
        p.set_forced_opening("<tool_call>write_file<param_key>")
        events = p.feed(text) + p.finish()
        _, _, calls, _ = _summarize(events)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
