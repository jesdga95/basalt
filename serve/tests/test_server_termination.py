from __future__ import annotations

import json
import unittest
import urllib.error
import urllib.request

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_server import CTX, ROOT
from serve.util.text import ByteTokenizer


class StatusNeedsTheKey(unittest.TestCase):
    """/status shows the end of the answer being written, so it needs the key like /v1/*."""

    def test_status(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=CTX), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.api_key = "k3y"
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}/status"
        try:
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(base, timeout=10)
            self.assertEqual(e.exception.code, 401)
            e.exception.close()
            req = urllib.request.Request(base, headers={"Authorization": "Bearer k3y"})
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(r.status, 200)
                self.assertNotIn("tail", json.loads(r.read()))
        finally:
            httpd.shutdown()
            httpd.server_close()


class ToolCallTerminators(unittest.TestCase):
    """A value that contains </parameter> or </tool_call> (a file documenting the call format) is kept whole."""
    CONTENT = ("Close each value with </parameter> and the call with </function></tool_call>.\n"
               "<parameter=x>\nnot a parameter\n</parameter>\nend")
    SCHEMA = [{"name": "write", "parameters": {"properties": {"path": {"type": "string"},
                                                              "content": {"type": "string"}}}}]

    def run_parser(self, stream_tools, step):
        from serve.frontend import OutputParser
        text = ("</think>\n\n<tool_call>\n<function=write>\n<parameter=path>\ndoc.md\n</parameter>\n"
                f"<parameter=content>\n{self.CONTENT}\n</parameter>\n</function>\n</tool_call>")
        p = OutputParser(thinking=True, tools=self.SCHEMA, stream_tools=stream_tools)
        evs = []
        for i in range(0, len(text), step):
            evs += p.feed(text[i:i + step])
        evs += p.finish()
        return evs

    def test_values_keep_the_terminators(self):
        for stream_tools in (False, True):
            for step in (1, 7, 10_000):
                with self.subTest(stream_tools=stream_tools, step=step):
                    evs = self.run_parser(stream_tools, step)
                    calls = [e.call for e in evs if e.kind == "tool_call"]
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0].arguments, {"path": "doc.md", "content": self.CONTENT})
                    self.assertFalse([e for e in evs if e.kind == "content" and e.text.strip()])
                    if stream_tools:
                        streamed = "".join(e.text for e in evs if e.kind == "tool_args")
                        self.assertEqual(json.loads(streamed), {"path": "doc.md", "content": self.CONTENT})


class UnfinishedToolCall(unittest.TestCase):
    """A call the output ends inside is not reported as whole: no closed JSON, no tool_calls/tool_use finish."""
    CALL = ("</think>\n\n<tool_call>\n<function=write>\n<parameter=path>\nnotes.txt\n</parameter>\n"
            "<parameter=content>\n")
    CUT = CALL + "first half of the fi"                            # the model's turn ends here
    WHOLE = CALL + "all of it\n</parameter>\n</function>\n</tool_call>"
    PROPS = {"path": {"type": "string"}, "content": {"type": "string"}}

    def test_parser(self):
        from serve.frontend import OutputParser
        schema = [{"name": "write", "parameters": {"properties": self.PROPS}}]
        for text, content in ((self.CUT, None), (self.WHOLE, "all of it"),
                              (self.WHOLE[:-len("</tool_call>")], "all of it")):   # only </tool_call> missing: whole
            for step in (1, 7, 10_000):
                with self.subTest(end=text[-12:], step=step):
                    p = OutputParser(thinking=True, tools=schema, stream_tools=True)
                    evs = []
                    for i in range(0, len(text), step):
                        evs += p.feed(text[i:i + step])
                    evs += p.finish()
                    streamed = "".join(e.text for e in evs if e.kind == "tool_args")
                    calls = [e for e in evs if e.kind == "tool_call"]
                    if content is None:
                        self.assertEqual((calls, streamed), ([], '{"path":"notes.txt","content":"first half of the fi'))
                    else:
                        self.assertEqual(len(calls), 1)
                        self.assertEqual(json.loads(streamed), {"path": "notes.txt", "content": content})

    def answers(self, script, max_tokens=500):
        """(finish reason, the call's arguments) from OpenAI and Anthropic, whole and streamed, for the model's `script`."""
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, script, max_context=CTX), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        tools = {"openai": [{"type": "function", "function": {"name": "write", "parameters": {
                     "type": "object", "properties": self.PROPS}}}],
                 "anthropic": [{"name": "write", "input_schema": {"type": "object", "properties": self.PROPS}}]}
        out = {}
        try:
            for api, path in (("openai", "/v1/chat/completions"), ("anthropic", "/v1/messages")):
                for stream in (False, True):
                    body = {"model": "basalt", "max_tokens": max_tokens, "stream": stream, "tools": tools[api],
                            "messages": [{"role": "user", "content": "save my notes"}]}
                    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={
                        "Content-Type": "application/json", "anthropic-version": "2023-06-01"})
                    with urllib.request.urlopen(req, timeout=30) as r:
                        raw = r.read().decode()
                    if stream:
                        evs = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
                        if api == "openai":
                            out[api, stream] = (evs[-1]["choices"][0]["finish_reason"], "".join(
                                (tc.get("function") or {}).get("arguments") or "" for e in evs
                                for tc in e["choices"][0]["delta"].get("tool_calls") or []))
                        else:
                            out[api, stream] = (evs[-2]["delta"]["stop_reason"], "".join(
                                e["delta"]["partial_json"] for e in evs if e["type"] == "content_block_delta"
                                and e["delta"]["type"] == "input_json_delta"))
                    elif api == "openai":
                        c = json.loads(raw)["choices"][0]
                        out[api, stream] = (c["finish_reason"], [tc["function"]["arguments"]
                                                                 for tc in c["message"].get("tool_calls") or []])
                    else:
                        m = json.loads(raw)
                        out[api, stream] = (m["stop_reason"], [b["input"] for b in m["content"] if b["type"] == "tool_use"])
        finally:
            httpd.shutdown()
            httpd.server_close()
        return out

    def test_a_cut_call(self):
        cut = '{"path":"notes.txt","content":"first half of the fi'
        self.assertEqual(self.answers(self.CUT), {
            ("openai", False): ("stop", []), ("openai", True): ("stop", cut),    # whole answers leave the cut
            ("anthropic", False): ("end_turn", []),                      # call out: it has no arguments to give
            ("anthropic", True): ("end_turn", cut)})

    def test_a_call_cut_at_the_token_limit(self):
        """The same cut by max_tokens: "length" / "max_tokens"; whole answers leave the call out in both APIs."""
        a = self.answers(self.CUT + "rest of the file, never reached" * 40, max_tokens=len(self.CUT))
        self.assertEqual((a["openai", False], a["anthropic", False]), (("length", []), ("max_tokens", [])))
        self.assertEqual((a["openai", True][0], a["anthropic", True][0]), ("length", "max_tokens"))

    def test_collect_keeps_calls_whose_arguments_parse(self):
        from serve.api.openai import openai_collect

        def chunk(delta, finish=None):
            return {"id": "c", "created": 1, "model": "m", "usage": {},
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        whole = {"index": 0, "id": "a", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}
        cut = {"index": 1, "id": "b", "type": "function", "function": {"name": "g", "arguments": '{"y": "ha'}}
        for finish, want in (("stop", ["a"]), ("length", ["a"]), ("tool_calls", ["a", "b"])):
            with self.subTest(finish=finish):
                msg = openai_collect([chunk({"tool_calls": [whole]}), chunk({"tool_calls": [cut]}),
                                      chunk({}, finish)])["choices"][0]["message"]
                self.assertEqual([c["id"] for c in msg["tool_calls"]], want)
        msg = openai_collect([chunk({"tool_calls": [cut]}), chunk({}, "stop")])["choices"][0]["message"]
        self.assertNotIn("tool_calls", msg)

    def test_a_whole_call(self):
        whole = {"path": "notes.txt", "content": "all of it"}
        a = self.answers(self.WHOLE)
        self.assertEqual((a["openai", False][0], [json.loads(x) for x in a["openai", False][1]]), ("tool_calls", [whole]))
        self.assertEqual((a["openai", True][0], json.loads(a["openai", True][1])), ("tool_calls", whole))
        self.assertEqual(a["anthropic", False], ("tool_use", [whole]))
        self.assertEqual((a["anthropic", True][0], json.loads(a["anthropic", True][1])), ("tool_use", whole))

    def test_literal_parameter_closers(self):
        content = "a\n</parameter>\nb\n</parameter>"
        whole = {"path": "notes.txt", "content": content}
        a = self.answers(self.CALL + content + "\n</parameter>\n</function>\n</tool_call>")
        self.assertEqual((a["openai", False][0], [json.loads(x) for x in a["openai", False][1]]), ("tool_calls", [whole]))
        self.assertEqual((a["openai", True][0], json.loads(a["openai", True][1])), ("tool_calls", whole))
        self.assertEqual(a["anthropic", False], ("tool_use", [whole]))
        self.assertEqual((a["anthropic", True][0], json.loads(a["anthropic", True][1])), ("tool_use", whole))


if __name__ == "__main__":
    unittest.main()
