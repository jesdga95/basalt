"""Frontend request validation and enum schema decoding parity."""
from __future__ import annotations

import http.client
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import (ChatTemplate, OutputParser, _decode_param, _text_kinds,  # noqa: E402
                            anthropic_to_messages, openai_to_messages, parse_tool_call)
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")


def deep_array(levels: int) -> str:
    """A JSON array nested `levels` deep: the text a client that double-encodes a request field sends."""
    return "[" * levels + "]" * levels


def deep_object(levels: int) -> str:
    """A JSON object nested `levels` deep."""
    return '{"a": ' * levels + "1" + "}" * levels


class EnumDecodingParity(unittest.TestCase):
    """_text_kinds and _decode_param match C++ schema_tools.cpp for string and mixed/nullable enums."""

    def test_all_string_enum_without_type_stays_string(self):
        schema = {"enum": ["true", "false", "123", "null"]}
        self.assertEqual(_text_kinds(schema), (True, False))
        for raw in ("true", "false", "123", "null"):
            self.assertEqual(_decode_param(raw, schema), raw)

    def test_nullable_or_mixed_enum_is_json_decoded(self):
        nullable_enum = {"type": ["string", "null"], "enum": ["fast", "slow", None]}
        self.assertEqual(_text_kinds(nullable_enum), (False, False))
        self.assertEqual(_decode_param('"fast"', nullable_enum), "fast")
        self.assertIsNone(_decode_param("null", nullable_enum))

        mixed_enum = {"enum": ["fast", 1, True]}
        self.assertEqual(_text_kinds(mixed_enum), (False, False))
        self.assertEqual(_decode_param('"fast"', mixed_enum), "fast")
        self.assertEqual(_decode_param("1", mixed_enum), 1)
        self.assertIs(_decode_param("true", mixed_enum), True)

    def test_empty_enum_falls_through_to_type(self):
        self.assertEqual(_text_kinds({"type": "string", "enum": []}), (True, False))
        self.assertEqual(_text_kinds({"enum": []}), (False, False))

    def test_string_choice_unions_round_trip_in_tool_calls(self):
        from serve.models.qwen4_encoding import Qwen4ChatEncoder

        for union in ("anyOf", "oneOf"):
            schema = {"description": "Status", union: [
                {"type": "string", "enum": ["pending", "completed", "null"]},
                {"const": "deleted"},
            ]}
            tool = {"name": "set_status", "parameters": {"type": "object", "properties": {"status": schema}}}
            self.assertEqual(_text_kinds(schema), (True, False))
            for value in ("completed", "deleted", "null"):
                body = f"<function=set_status>\n<parameter=status>\n{value}\n</parameter>\n</function>"
                call = parse_tool_call(body, tool)
                self.assertEqual(call.arguments, {"status": value})
                segments = Qwen4ChatEncoder()._tool_call_segments(
                    {"type": "function", "function": {"name": call.name, "arguments": call.arguments}},
                    trainable=False,
                )
                self.assertEqual("".join(segment.text for segment in segments), f"<tool_call>\n{body}\n</tool_call>")
                p = OutputParser(thinking=False, tools=[tool], stream_tools=True)
                events = [e for ch in f"<tool_call>\n{body}\n</tool_call>" for e in p.feed(ch)] + p.finish()
                self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), call.arguments)

        mixed = {"anyOf": [{"enum": ["pending"]}, {"type": "null"}]}
        self.assertEqual(_text_kinds(mixed), (False, False))
        self.assertIsNone(_decode_param("null", mixed))
        for unsupported in (
            {"oneOf": [{"const": "same"}, {"enum": ["same", "other"]}]},
            {"anyOf": [{"const": "x", "pattern": "^y"}, {"const": "z"}]},
            {"anyOf": [{"const": 2}, {"const": "z"}]},
            {"anyOf": [{"const": "a<b"}, {"const": "z"}]},
        ):
            self.assertEqual(_text_kinds(unsupported), (False, False))

    def test_parse_and_stream_tool_calls_with_enums(self):
        tool = {"name": "cfg", "parameters": {"type": "object", "properties": {
            "flag": {"enum": ["true", "false"]},
            "mode": {"type": ["string", "null"], "enum": ["fast", "slow", None]},
        }}}
        body = ('<function=cfg>\n<parameter=flag>\ntrue\n</parameter>\n'
                '<parameter=mode>\n"fast"\n</parameter>\n</function>')
        self.assertEqual(parse_tool_call(body, tool).arguments, {"flag": "true", "mode": "fast"})
        full = f"<tool_call>\n{body}\n</tool_call>"
        for step in (1, 7, len(full)):
            p = OutputParser(thinking=False, tools=[tool], stream_tools=True)
            evts = []
            for i in range(0, len(full), step):
                evts.extend(p.feed(full[i:i + step]))
            evts.extend(p.finish())
            streamed = "".join(e.text for e in evts if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), {"flag": "true", "mode": "fast"})


class MalformedInputValidation(unittest.TestCase):
    """Malformed message/tool shapes raise ValueError (HTTP 400) or normalize cleanly for Jinja."""

    def test_openai_malformed_inputs_raise_value_error(self):
        bad_reqs = [
            {"messages": [{"content": "missing role"}]},
            {"messages": [{"role": None, "content": "null role"}]},
            {"messages": [{"role": 123, "content": "int role"}]},
            {"messages": [{"role": "user", "content": 12345}]},
            {"messages": [{"role": "user", "content": [{"type": "text", "text": 42}]}]},
            {"messages": [{"role": "assistant", "content": "hi", "reasoning_content": 99}]},
            {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": "not-a-dict"},
            {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": [1, 2]},
            {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": 42},
            {"messages": [{"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": 123, "arguments": "{}"}}]}]},
        ]
        for req in bad_reqs:
            with self.subTest(req=req), self.assertRaises(ValueError):
                openai_to_messages(req)

    def test_anthropic_malformed_inputs_raise_value_error(self):
        bad_reqs = [
            {"messages": [{"content": "missing role"}]},
            {"messages": [{"role": "", "content": "empty role"}]},
            {"messages": [{"role": "user", "content": 123}]},
            {"messages": [{"role": "user", "content": ["not-a-dict"]}]},
            {"messages": [{"role": "user", "content": [123]}]},
            {"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": 123}]}]},
            {"messages": [{"role": "assistant", "content": [{"type": "tool_use", "name": None, "input": {}}]}]},
            {"system": 123, "messages": [{"role": "user", "content": "hi"}]},
        ]
        for req in bad_reqs:
            with self.subTest(req=req), self.assertRaises(ValueError):
                anthropic_to_messages(req)

    def test_anthropic_tool_result_error(self):
        def result(**fields):
            block = {"type": "tool_result", "tool_use_id": "call", **fields}
            messages, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [block]}]})
            return messages[0]["content"]

        self.assertEqual(result(is_error=True), "[tool error]")
        self.assertEqual(result(is_error=True, content="timeout"), "[tool error]\ntimeout")
        parts = [{"type": "text", "text": s} for s in ("first", "second")]
        self.assertEqual(result(is_error=True, content=parts).parts, ("[tool error]\n", "first", "second"))
        self.assertEqual(result(is_error=False, content=parts).parts, result(content=parts).parts)
        self.assertEqual(result(content="timeout"), "timeout")
        for value in (0, 1, None, "false", "true", [], {}):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "is_error"):
                result(is_error=value)

    def test_non_dict_tool_properties_raise_validation_error(self):
        from serve.api.responses import ResponsesError, request_tools
        for bad in (["a"], "foo", True):
            with self.subTest(properties=bad):
                with self.assertRaises(ValueError):
                    openai_to_messages({"messages": [{"role": "user", "content": "hi"}],
                                        "tools": [{"type": "function", "function": {
                                            "name": "f", "parameters": {"type": "object", "properties": bad}}}]})
                with self.assertRaises(ValueError):
                    anthropic_to_messages({"messages": [{"role": "user", "content": "hi"}],
                                           "tools": [{"name": "f", "input_schema": {
                                               "type": "object", "properties": bad}}]})
                with self.assertRaises(ResponsesError):
                    request_tools({"input": "hi", "tools": [{"type": "function", "name": "f",
                                                             "parameters": {"type": "object", "properties": bad}}]})

    def test_anthropic_null_thinking_and_non_dict_tool_args_normalize_and_render(self):
        # thinking: null must not crash with TypeError in "".join(reasoning)
        msgs, _, _ = anthropic_to_messages({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": None},
                {"type": "tool_use", "id": "t1", "name": "f", "input": [1, 2, 3]},
            ]},
        ]})
        self.assertEqual(msgs[1]["tool_calls"][0]["function"]["arguments"], {"arguments": [1, 2, 3]})
        rendered = TEMPLATE.render(msgs, enable_thinking=False)
        self.assertIn("<parameter=arguments>", rendered)

        # OpenAI non-dict tool_calls arguments (JSON array/scalar or raw list/int) normalize to {"arguments": value}
        for raw_args, expected in (("[1, 2]", {"arguments": [1, 2]}), ("123", {"arguments": 123}),
                                   ([1, 2], {"arguments": [1, 2]}), (False, {"arguments": False}),
                                   (None, {}), ("", {})):
            with self.subTest(raw_args=raw_args):
                omsgs, _, _ = openai_to_messages({"messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": raw_args}}]},
                ]})
                self.assertEqual(omsgs[1]["tool_calls"][0]["function"]["arguments"], expected)
                TEMPLATE.render(omsgs, enable_thinking=False)

    def test_unparsable_tool_call_in_history_renders_as_written(self):
        # a call the model cut off mid-string: the client answered it with an error, and the next request carries it
        cut = '{"path": "dungeon.html", "content": "<html>unterminated'
        history = [
            {"role": "user", "content": "write it"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "write", "arguments": cut}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "arguments are not valid JSON"},
        ]
        msgs, _, _ = openai_to_messages({"messages": history})
        self.assertEqual(msgs[1]["tool_calls"][0]["function"]["arguments"], {"arguments": cut})
        self.assertIn(cut, TEMPLATE.render(msgs, enable_thinking=False))

        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, TEMPLATE)
        httpd = serve(svc, port=0)
        try:
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
            try:
                c.request("POST", "/v1/chat/completions", body=json.dumps({"model": "basalt", "messages": history}).encode(),
                          headers={"Content-Type": "application/json"})
                r = c.getresponse()
                raw = r.read().decode()
                self.assertEqual(r.status, 200, raw)
            finally:
                c.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_http_routes_return_400_for_malformed_requests(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, TEMPLATE)
        httpd = serve(svc, port=0)
        port = httpd.server_address[1]
        try:
            cases = [
                ("/v1/chat/completions", {"model": "basalt", "messages": [{"content": "no role"}]}),
                ("/v1/chat/completions", {"model": "basalt", "messages": [{"role": "user", "content": 7}]}),
                ("/v1/chat/completions", {"model": "basalt", "messages": [{"role": "user", "content": "hi"}],
                                          "chat_template_kwargs": "bad"}),
                ("/v1/messages", {"model": "basalt", "messages": [{"content": "no role"}]}),
                ("/v1/messages", {"model": "basalt", "messages": [{"role": "user", "content": ["bad"]}]}),
                ("/v1/chat/completions", {"model": "basalt", "messages": [{"role": "user", "content": "hi"}],
                                          "tools": [{"type": "function", "function": {
                                              "name": "f", "parameters": {"type": "object", "properties": ["a"]}}}]}),
                ("/v1/messages", {"model": "basalt", "messages": [{"role": "user", "content": "hi"}],
                                  "tools": [{"name": "f", "input_schema": {
                                      "type": "object", "properties": "foo"}}]}),
                ("/v1/responses", {"model": "basalt", "input": "hi",
                                   "tools": [{"type": "function", "name": "f",
                                              "parameters": {"type": "object", "properties": True}}]}),
                ("/v1/chat/completions", {"model": "basalt", "messages": [{"role": "user", "content": "hi"}],
                                          "tools": deep_array(10000)}),
                ("/v1/chat/completions", {"model": "basalt", "messages": deep_array(10000)}),
            ]
            for path, body in cases:
                with self.subTest(path=path, body=body):
                    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                    try:
                        c.request("POST", path, body=json.dumps(body).encode(),
                                  headers={"Content-Type": "application/json"})
                        r = c.getresponse()
                        raw = r.read().decode()
                        self.assertEqual(r.status, 400, raw)
                    finally:
                        c.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_non_finite_json_numbers_are_a_400(self):
        # Raw bodies keep 1e400 / NaN as text: a decoder hook must refuse them before any request field sees them.
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, TEMPLATE)
        httpd = serve(svc, port=0)
        port = httpd.server_address[1]

        def post(path, body: bytes):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                c.request("POST", path, body=body,
                          headers={"Content-Type": "application/x-ndjson" if path.endswith("/stream")
                                   else "application/json"})
                r = c.getresponse()
                return r.status, r.read().decode()
            finally:
                c.close()

        try:
            cases = [
                ("/v1/responses", b'{"model":"basalt","input":"hi","metadata":{"x":1e400}}', "1e400"),
                ("/v1/responses", b'{"model":"basalt","input":"hi","metadata":{"x":NaN}}', "NaN"),
                ("/v1/chat/completions",
                 b'{"model":"basalt","messages":[{"role":"user","content":"hi"}],"temperature":1e400}', "1e400"),
            ]
            for path, body, named in cases:
                with self.subTest(path=path, body=body):
                    status, raw = post(path, body)
                    self.assertEqual(status, 400, raw)
                    error = json.loads(raw)["error"]
                    self.assertEqual(error["type"], "invalid_request_error")
                    self.assertIn(named, error["message"])

            status, raw = post("/v1/responses", b'{"input":"hi","metadata":{"x":1e' + b'9' * 4096 + b'}}')
            self.assertEqual(status, 400)
            self.assertLess(len(json.loads(raw)["error"]["message"]), 128)

            status, raw = post("/v1/responses", b'{"model":"basalt","input":"hi","metadata":{"x":1}}')
            self.assertEqual(status, 200, raw)
            self.assertEqual(json.loads(raw)["metadata"], {"x": 1})

            # The streaming-input path decodes its first line before any field is read.
            status, raw = post("/v1/completions/stream", b'{"max_tokens":1e400}\n')
            self.assertEqual(status, 400, raw)
            error = json.loads(raw)["error"]
            self.assertEqual(error["type"], "invalid_request_error")
            self.assertIn("not valid JSON", error["message"])
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_a_very_deep_grammar_schema_string_is_a_400(self):
        # a grammar_schema string the JSON decoder itself overflows on, and one that parses but nests past the
        # depth bound, are both a 400 rather than a dropped connection (--gbnf-grammar on)
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, TEMPLATE, gbnf_grammar=True)
        httpd = serve(svc, port=0)
        try:
            for schema, expected in ((deep_array(10000), "grammar_schema"),
                                     (deep_object(150), "nests more than 100 levels deep")):
                with self.subTest(expected=expected):
                    c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
                    try:
                        c.request("POST", "/v1/chat/completions",
                                  body=json.dumps({"model": "basalt", "messages": [{"role": "user", "content": "hi"}],
                                                   "grammar_schema": schema}).encode(),
                                  headers={"Content-Type": "application/json"})
                        r = c.getresponse()
                        raw = r.read().decode()
                        self.assertEqual(r.status, 400, raw)
                        error = json.loads(raw)["error"]
                        self.assertEqual(error["type"], "invalid_request_error")
                        self.assertIn(expected, error["message"])
                    finally:
                        c.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_a_very_deep_tool_call_arguments_string_is_history(self):
        # a call whose arguments nest absurdly deep is history like any other unparsable call: the string goes to
        # the template as written, and the request is answered, not dropped. Both a string the JSON decoder itself
        # overflows on (~10000 deep) and one that decodes but nests past the bound (~3000 deep: the template's
        # tojson would recurse to death on the parsed value) stay the string.
        deeps = (deep_array(10000), deep_array(3000), deep_object(3000))
        for deep in deeps:
            msgs, _, _ = openai_to_messages({"messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "write", "arguments": deep}}]},
            ]})
            self.assertEqual(msgs[1]["tool_calls"][0]["function"]["arguments"], {"arguments": deep})

        tok = ByteTokenizer()
        # the deep strings are thousands of tokens: a context that leaves room to answer them
        svc = Service(MockEngine(tok, "ok", max_context=65536), tok, TEMPLATE)
        httpd = serve(svc, port=0)
        try:
            for deep in deeps:
                c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
                try:
                    history = [
                        {"role": "user", "content": "write it"},
                        {"role": "assistant", "content": "", "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "write", "arguments": deep}}]},
                        {"role": "tool", "tool_call_id": "c1", "content": "arguments are not valid JSON"},
                    ]
                    c.request("POST", "/v1/chat/completions",
                              body=json.dumps({"model": "basalt", "messages": history}).encode(),
                              headers={"Content-Type": "application/json"})
                    r = c.getresponse()
                    raw = r.read().decode()
                    self.assertEqual(r.status, 200, raw)
                finally:
                    c.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
