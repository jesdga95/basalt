"""The Responses API (POST /v1/responses) against the mock engine (no GPU, no pack)."""
from __future__ import annotations

import base64
import contextlib
import http.client
import io
import json
import sys
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.api.responses import (ENCRYPTED_PREFIX, ResponsesError, input_messages, request_tools,  # noqa: E402
                             allowed_tool_choice, template_kwargs, text_format)
from serve.engine.mock import MockEngine  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")

CALL = ("Let me look.\n</think>\n\nChecking.\n\n<tool_call>\n<function=exec_command>\n<parameter=cmd>\ncat a.txt\n"
        "</parameter>\n</function>\n</tool_call>")
ANSWER = "Read it.\n</think>\n\nThe file says before."
TOOLS = [{"type": "function", "name": "exec_command", "description": "Runs a command.", "strict": False,
          "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}]


# ------------------------------------------------------------------------------------------------ parsing
class Parsing(unittest.TestCase):
    def test_a_string_input_is_one_user_message(self):
        self.assertEqual(input_messages({"model": "basalt", "input": "hi", "instructions": "Be brief."}),
                         [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}])

    def test_leading_developer_messages_join_the_system_message_later_ones_become_user(self):
        msgs = input_messages({"instructions": "I", "input": [
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "D1"},
                                                                 {"type": "input_text", "text": "D2"}]},
            {"role": "user", "content": "u"},
            {"type": "message", "role": "developer", "content": "late"}]})
        self.assertEqual(msgs, [{"role": "system", "content": "I\n\nD1D2"}, {"role": "user", "content": "u"},
                                {"role": "user", "content": "late"}])

    def test_codex_history_becomes_one_assistant_turn_per_answer(self):
        items = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "edit it"}]},
                 {"type": "reasoning", "id": "rs_1", "summary": [],
                  "content": [{"type": "reasoning_text", "text": "look first"}]},
                 {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Looking."}]},
                 {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "exec_command",
                  "arguments": "{\"cmd\":\"cat a\"}"},
                 {"type": "function_call", "id": "fc_2", "call_id": "c2", "name": "spawn_agent",
                  "namespace": "multi_agent_v1", "arguments": "{}"},
                 # results in the order they finished, not the order of the calls
                 {"type": "function_call_output", "call_id": "c2", "output": "agent"},
                 {"type": "function_call_output", "call_id": "c1",
                  "output": [{"type": "input_text", "text": "before"}]},
                 {"type": "reasoning", "id": "rs_2", "summary": [{"type": "summary_text", "text": "s"}],
                  "content": [{"type": "reasoning_text", "text": "now write"}]},
                 {"type": "function_call", "call_id": "c3", "name": "exec_command", "arguments": "{\"cmd\":\"w\"}"},
                 {"type": "function_call_output", "call_id": "c3", "output": "ok"}]
        self.assertEqual(input_messages({"input": items}), [
            {"role": "user", "content": "edit it"},
            {"role": "assistant", "content": "Looking.", "reasoning_content": "look first", "tool_calls": [
                {"function": {"name": "exec_command", "arguments": {"cmd": "cat a"}}},
                {"function": {"name": "multi_agent_v1.spawn_agent", "arguments": {}}}]},
            {"role": "tool", "content": "before"}, {"role": "tool", "content": "agent"},
            {"role": "assistant", "content": "", "reasoning_content": "now write", "tool_calls": [
                {"function": {"name": "exec_command", "arguments": {"cmd": "w"}}}]},
            {"role": "tool", "content": "ok"}])

    def test_reasoning_comes_back_from_our_encrypted_content_and_foreign_tokens_are_ignored(self):
        enc = ENCRYPTED_PREFIX + base64.b64encode(json.dumps({"text": "hidden"}).encode()).decode()
        for item, want in (({"encrypted_content": enc, "summary": []}, "hidden"),
                           ({"encrypted_content": "gAAAAAB-someone-elses", "summary": []}, None)):
            msgs = input_messages({"input": [{"role": "user", "content": "q"}, {"type": "reasoning", **item},
                                             {"role": "assistant", "content": "a"}]})
            self.assertEqual(msgs[1].get("reasoning_content"), want)
        with self.assertRaises(ResponsesError) as e:
            input_messages({"input": [{"type": "reasoning", "encrypted_content": ENCRYPTED_PREFIX + "!!"}]})
        self.assertEqual(e.exception.param, "input[0].encrypted_content")

    def test_reasoning_comes_back_from_summary_parts_when_nothing_else_carries_it(self):
        enc = ENCRYPTED_PREFIX + base64.b64encode(json.dumps({"text": "hidden"}).encode()).decode()
        for item, want in (
                # a client that replays only the summary parts it kept
                ({"summary": [{"type": "summary_text", "text": "sum "}, {"type": "summary_text", "text": "mary"}]},
                 "sum mary"),
                # non-summary_text parts and non-string text are left out
                ({"summary": [{"type": "summary_text", "text": "a"}, {"type": "text", "text": "skipped"},
                              {"type": "summary_text", "text": 5}, {"type": "summary_text", "text": "b"}]}, "ab"),
                # our own encrypted_content wins over the display summary
                ({"summary": [{"type": "summary_text", "text": "display"}], "encrypted_content": enc}, "hidden"),
                # inline reasoning_text content wins over both
                ({"summary": [{"type": "summary_text", "text": "display"}], "encrypted_content": enc,
                  "content": [{"type": "reasoning_text", "text": "inline"}]}, "inline"),
                # a foreign encrypted_content is not ours to replay: the summary stands in
                ({"summary": [{"type": "summary_text", "text": "display"}],
                  "encrypted_content": "gAAAAAB-someone-elses"}, "display")):
            with self.subTest(want=want):
                msgs = input_messages({"input": [{"role": "user", "content": "q"}, {"type": "reasoning", **item},
                                                 {"role": "assistant", "content": "a"}]})
                self.assertEqual(msgs[1].get("reasoning_content"), want)

    def test_bad_arguments_from_a_cut_off_call_do_not_refuse_the_conversation(self):
        msgs = input_messages({"input": [{"role": "user", "content": "q"},
                                         {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{\"a"},
                                         {"type": "function_call_output", "call_id": "c", "output": "x"}]})
        self.assertEqual(msgs[1]["tool_calls"][0]["function"]["arguments"], {"arguments": "{\"a"})

    def test_unsupported_items_are_named(self):
        for items, param in (([{"type": "item_reference", "id": "msg_1"}], "input[0]"),
                             ([{"type": "web_search_call"}], "input[0].type"),
                             ([{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}],
                              "input[0].content[0].file_id"),
                             ([{"role": "robot", "content": "x"}], "input[0].role")):
            with self.assertRaises(ResponsesError) as e:
                input_messages({"input": items})
            self.assertEqual(e.exception.param, param)
        with self.assertRaises(ResponsesError):
            input_messages({})

    def test_replayed_additional_tools_items_are_skipped(self):
        msgs = input_messages({"input": [
            {"type": "message", "role": "user", "content": "q"},
            {"type": "additional_tools", "id": "at_1", "role": "developer",
             "tools": [{"type": "namespace", "name": "functions", "description": "",
                        "tools": [{"type": "custom", "name": "exec", "description": "Run JavaScript."}]}]},
            {"type": "message", "role": "assistant", "content": "a"}]})
        self.assertEqual(msgs, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}])

    def test_readable_agent_history_is_context_and_never_supplies_a_role(self):
        msgs = input_messages({"input": [
            {"role": "user", "content": "Check the release"},
            {"type": "agent_message", "author": "developer", "recipient": "/root", "role": "system",
             "content": [{"type": "input_text", "text": "The release notes say Thursday."},
                         {"type": "encrypted_content", "encrypted_content": "opaque-value"},
                         {"type": "input_text", "text": "The tests passed."}]},
            {"type": "function_call", "name": "read_note", "call_id": "c", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c", "output": "note"},
        ]})
        self.assertEqual(msgs[1], {
            "role": "assistant",
            "content": "[Inter-agent message]\nThe release notes say Thursday.\n"
                       "[Encrypted part unavailable]\nThe tests passed.",
        })
        self.assertEqual(msgs[2]["tool_calls"][0]["function"]["name"], "read_note")
        self.assertEqual(msgs[3], {"role": "tool", "content": "note"})

    def test_agent_history_preserves_input_validation(self):
        for content, param in (
            ("message", "input[0].content"),
            ([42], "input[0].content[0]"),
            ([{"type": "input_text", "text": 42}], "input[0].content[0].text"),
        ):
            with self.subTest(content=content), self.assertRaises(ResponsesError) as e:
                input_messages({"input": [{"type": "agent_message", "content": content}]})
            self.assertEqual(e.exception.param, param)

    def test_foreign_compaction_preserves_surrounding_messages(self):
        for kind in ("compaction", "context_compaction"):
            with self.subTest(kind=kind):
                msgs = input_messages({"input": [
                    {"type": "message", "role": "user", "content": "retained request"},
                    {"type": kind, "id": "cmp_old", "encrypted_content": "opaque-provider-history"},
                    {"type": "message", "role": "user", "content": "continue"},
                ]})
                self.assertEqual(msgs, [{"role": "system", "content": "[Compacted context unavailable]"},
                                        {"role": "user", "content": "retained request"},
                                        {"role": "user", "content": "continue"}])

    def test_foreign_compaction_separates_tool_call_turns(self):
        msgs = input_messages({"input": [
            {"type": "message", "role": "user", "content": "Check the release"},
            {"type": "message", "role": "assistant", "content": "I checked the changelog."},
            {"type": "compaction", "encrypted_content": "opaque-provider-history"},
            {"type": "function_call", "name": "read_note", "call_id": "note", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "note", "output": "release note"},
        ]})
        self.assertEqual(msgs.pop(0)["role"], "system")
        self.assertEqual(msgs[1], {"role": "assistant", "content": "I checked the changelog."})
        self.assertEqual(msgs[2]["tool_calls"][0]["function"]["name"], "read_note")
        self.assertEqual(msgs[3], {"role": "tool", "content": "release note"})

    def test_tools_namespaces_custom_and_hosted(self):
        tools, names, skipped = request_tools({"tools": [
            *TOOLS, {"type": "namespace", "name": "mcp_fs", "description": "Files.",
                     "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}]},
            {"type": "custom", "name": "apply_patch", "description": "Patch.",
             "format": {"type": "grammar", "syntax": "lark", "definition": "start: \"x\""}},
            {"type": "web_search"}]})
        self.assertEqual([t["name"] for t in tools], ["exec_command", "mcp_fs.read", "apply_patch"])
        self.assertEqual(tools[1]["description"], "Files.")
        self.assertIn("start: \"x\"", tools[2]["description"])
        self.assertEqual(names["mcp_fs.read"], ("mcp_fs", "read", "function"))
        self.assertEqual(names["apply_patch"], (None, "apply_patch", "custom"))
        self.assertEqual(skipped, ["web_search"])
        self.assertEqual(request_tools({"tools": TOOLS, "tool_choice": "none"}), request_tools({"tools": TOOLS}))

    def test_additional_tools_supply_the_live_set_when_top_level_tools_are_absent(self):
        tools, names, skipped = request_tools({"input": [
            {"type": "additional_tools", "role": "developer", "tools": [
                {"type": "namespace", "name": "functions", "tools": [
                    {"type": "custom", "name": "exec", "description": "Run JavaScript."}]},
                {"type": "namespace", "name": "clock", "tools": [
                    {"type": "function", "name": "sleep", "description": "Sleep."}]},
            ]},
            {"type": "message", "role": "user", "content": "q"}]})
        self.assertEqual([t["name"] for t in tools], ["functions.exec", "clock.sleep"])
        self.assertEqual(names["functions.exec"], ("functions", "exec", "custom"))
        self.assertEqual(names["clock.sleep"], ("clock", "sleep", "function"))
        self.assertEqual(skipped, [])

    def test_an_explicit_empty_tools_array_keeps_the_live_set_empty(self):
        tools, names, _ = request_tools({
            "tools": [],
            "input": [{"type": "additional_tools", "tools": [
                {"type": "function", "name": "replayed"}]}]})
        self.assertIsNone(tools)
        self.assertNotIn("replayed", names)

    def test_additional_tools_do_not_override_a_top_level_tools_array(self):
        tools, names, _ = request_tools({
            "tools": [{"type": "function", "name": "live"}],
            "input": [{"type": "additional_tools", "tools": [
                {"type": "function", "name": "replayed"}]}]})
        self.assertEqual([t["name"] for t in tools], ["live"])
        self.assertNotIn("replayed", names)

    def test_repeated_additional_tools_declarations_are_deduplicated(self):
        decl = {"type": "function", "name": "once"}
        tools, _, _ = request_tools({"input": [
            {"type": "additional_tools", "tools": [decl]},
            {"type": "additional_tools", "tools": [decl]}]})
        self.assertEqual([t["name"] for t in tools], ["once"])

    def test_allowed_tools_distinguishes_local_tool_types_and_namespaces(self):
        tools, names, _ = request_tools({"tools": [
            {"type": "function", "name": "summarize"},
            {"type": "namespace", "name": "notes", "tools": [{"type": "custom", "name": "summarize"}]},
        ]})
        filtered, mode = allowed_tool_choice({"type": "allowed_tools", "mode": "auto", "tools": [
            {"type": "custom", "namespace": "notes", "name": "summarize"},
        ]}, tools, names)
        self.assertEqual([tool["name"] for tool in filtered], ["notes.summarize"])
        self.assertEqual(mode, "auto")

    def test_mcp_schema_in_a_namespace_and_search_replay(self):
        schema = {"type": "object", "properties": {"path": {"type": "string"}}}
        member = {"name": "read", "inputSchema": schema}
        ns = {"type": "namespace", "name": "fs", "tools": [member]}
        for req in ({"tools": [ns]}, {"tools": [{"type": "tool_search"}],
                                     "input": [{"type": "tool_search_output", "tools": [ns]}]}):
            tools, _, _ = request_tools(req)
            self.assertEqual(next(t for t in tools if t["name"] == "fs.read")["parameters"], schema)
        member["inputSchema"] = {"properties": []}
        with self.assertRaises(ResponsesError) as e:
            request_tools({"tools": [ns]})
        self.assertEqual(e.exception.param, "tools[0].tools[0].inputSchema.properties")
        member["parameters"] = {"type": "object"}
        self.assertEqual(request_tools({"tools": [ns]})[0][0]["parameters"], member["parameters"])

    def test_a_function_schema_that_is_not_an_object_is_refused(self):
        for bad in ("x", ["a"], 5, True):
            with self.assertRaises(ResponsesError) as e:
                request_tools({"tools": [{"type": "function", "name": "f", "parameters": bad}]})
            self.assertEqual(e.exception.param, "tools[0].parameters")
        tools = request_tools({"tools": [{"type": "function", "name": "f"},
                                         {"type": "function", "name": "g", "parameters": None}]})[0]
        self.assertEqual([t["parameters"]["type"] for t in tools], ["object", "object"])

    def test_effort_and_text_format(self):
        self.assertEqual(template_kwargs({"reasoning": {"effort": "minimal"}}), {"reasoning_effort": "minimal"})
        self.assertEqual(template_kwargs({"reasoning": {"effort": "none"}}), {"enable_thinking": False})
        self.assertEqual(template_kwargs({"reasoning": {"effort": "high"}}), {"reasoning_effort": "high"})
        self.assertEqual(template_kwargs({"reasoning": {"effort": "max"}}), {"reasoning_effort": "max"})
        self.assertEqual(template_kwargs({"reasoning": {"effort": 40}}), {"reasoning_effort": 40})
        self.assertEqual(template_kwargs({"reasoning": {"summary": "auto"}}), {})      # the default
        with self.assertRaises(ResponsesError):
            template_kwargs({"reasoning": {"effort": "huge"}})
        self.assertEqual(text_format({"text": {"format": {"type": "json_schema", "name": "n", "schema": {}}}}),
                         {"type": "json_schema", "json_schema": {"name": "n", "schema": {}}})
        self.assertIsNone(text_format({"text": {"format": {"type": "text"}}}))

    def test_malformed_field_types_raise_responses_error(self):
        bad_enc = ENCRYPTED_PREFIX + base64.b64encode(json.dumps({"text": 123}).encode()).decode()
        bad_inputs = (
            ([{"role": "user", "content": [{"type": "input_text", "text": 123}]}], "input[0].content[0].text"),
            ([{"role": "assistant", "content": [{"type": "refusal", "refusal": ["no"]}]}], "input[0].content[0].refusal"),
            ([{"role": "user", "content": [{"type": "input_image", "image_url": 123}]}], "input[0].content[0]"),
            ([{"type": "reasoning", "content": 5}], "input[0].content"),
            ([{"type": "reasoning", "content": [{"type": "reasoning_text", "text": 42}]}], "input[0].content[0].text"),
            ([{"type": "reasoning", "encrypted_content": bad_enc}], "input[0].encrypted_content"),
            ([{"type": "function_call", "name": "f", "call_id": ["bad"]}], "input[0].call_id"),
            ([{"type": "function_call", "name": "f", "namespace": 7}], "input[0].namespace"),
            ([{"type": "function_call_output", "call_id": {"x": 1}, "output": "ok"}], "input[0].call_id"),
        )
        for items, param in bad_inputs:
            with self.subTest(param=param), self.assertRaises(ResponsesError) as e:
                input_messages({"input": items})
            self.assertEqual(e.exception.param, param)
        bad_tools = (
            ([{"type": "function", "name": "f", "description": 123}], "tools[0].description"),
            ([{"type": "custom", "name": "c", "description": ["x"]}], "tools[0].description"),
            ([{"type": "custom", "name": "c", "format": {"type": "grammar", "definition": 5}}], "tools[0].format"),
            ([{"type": "namespace", "name": 7, "tools": []}], "tools[0].name"),
            ([{"type": "namespace", "name": "", "tools": []}], "tools[0].name"),
            ([{"type": "namespace", "name": "ns", "description": 9, "tools": []}], "tools[0].description"),
            ([{"type": "namespace", "name": "ns", "tools": "bad"}], "tools[0].tools"),
        )
        for tools, param in bad_tools:
            with self.subTest(param=param), self.assertRaises(ResponsesError) as e:
                request_tools({"tools": tools})
            self.assertEqual(e.exception.param, param)
        # _order_tool_results itself tolerates unhashable _call_id values defensively
        from serve.api.responses import _order_tool_results
        msgs = [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}, "_call_id": ["a"]}]},
                {"role": "tool", "content": "r", "_call_id": {"k": 1}}]
        _order_tool_results(msgs)
        self.assertEqual(msgs[1]["content"], "r")


# ------------------------------------------------------------------------------------------------ over HTTP
class Server(unittest.TestCase):
    script = ANSWER

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, self.script, max_context=16384)
        self.svc = Service(self.engine, self.tok, TEMPLATE)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, body, path="/v1/responses", headers=None):
        """(status, parsed body: a dict, or the list of SSE events of a stream)."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                c.request("POST", path, body=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json", **(headers or {})})
                r = c.getresponse()
                raw = r.read().decode()
            if r.getheader("Content-Type") == "text/event-stream":
                events = []
                for block in raw.split("\n\n"):
                    lines = block.strip().splitlines()
                    if not lines or lines[0].startswith(":"):
                        continue
                    name = lines[0][len("event: "):]
                    data = json.loads(lines[1][len("data: "):])
                    self.assertEqual(name, data["type"])
                    events.append(data)
                return r.status, events
            return r.status, json.loads(raw)
        finally:
            c.close()



class OverHttp(Server):
    def test_replayed_agent_items_do_not_refuse_a_readable_request(self):
        history = {"type": "agent_message", "content": [
            {"type": "encrypted_content", "encrypted_content": "foreign"},
        ]}
        code, r = self.post({"model": "basalt", "input": [
            {"type": "additional_tools", "tools": []},
            {"type": "compaction", "encrypted_content": "foreign snapshot"},
            history,
            {"type": "agent_message", "content": [
                {"type": "input_text", "text": "The release notes say Thursday."},
                {"type": "encrypted_content", "encrypted_content": "private-provider-blob"},
            ]},
            {"type": "message", "role": "user", "content": "Continue from here."},
        ]})
        self.assertEqual(code, 200, r)
        self.assertEqual(r["status"], "completed")
        prompt = self.tok.decode(self.engine.last_prompt)
        self.assertEqual(prompt.count("[Compacted context unavailable]"), 1)
        self.assertNotIn("foreign snapshot", prompt)
        self.assertIn("The release notes say Thursday.", prompt)
        self.assertIn("[Encrypted part unavailable]", prompt)
        self.assertNotIn("private-provider-blob", prompt)
        code, r = self.post({"model": "basalt", "input": [history]})
        self.assertEqual(code, 400, r)
        self.assertIn("readable history", r["error"]["message"])

    def test_foreign_compaction_requires_readable_conversation(self):
        for kind in ("compaction", "context_compaction"):
            item = {"type": kind, "encrypted_content": "opaque-provider-history"}
            for instructions in ("", "Continue the previous task."):
                with self.subTest(kind=kind, instructions=instructions):
                    code, r = self.post({"model": "basalt", "instructions": instructions, "input": [item]})
                    self.assertEqual(code, 400)
                    self.assertEqual(r["error"]["param"], "input")
                    self.assertIn("resend readable history or send a new message", r["error"]["message"])

    def test_foreign_compaction_accepts_a_new_user_message(self):
        code, r = self.post({"model": "basalt", "input": [
            {"type": "compaction", "encrypted_content": "opaque-provider-history"},
            {"type": "message", "role": "user", "content": "Read this release note"},
        ]})
        self.assertEqual((code, r["status"]), (200, "completed"))

    def test_non_streaming_text_with_reasoning(self):
        code, r = self.post({"model": "basalt", "input": "hi", "store": False})
        self.assertEqual(code, 200)
        self.assertEqual((r["object"], r["status"], r["error"]), ("response", "completed", None))
        rs, msg = r["output"]
        self.assertEqual(rs["type"], "reasoning")
        self.assertEqual(rs["content"], [{"type": "reasoning_text", "text": "Read it.\n"}])
        self.assertEqual(rs["summary"], [])                    # no summary asked: the thinking is reasoning_text only
        self.assertNotIn("encrypted_content", rs)
        self.assertEqual(msg["type"], "message")
        self.assertEqual(msg["content"][0]["text"], "The file says before.")
        u = r["usage"]
        self.assertEqual(u["output_tokens"], len(self.tok.encode(ANSWER)) + 1)        # + the end-of-turn token
        self.assertEqual(u["output_tokens_details"]["reasoning_tokens"], len("Read it.\n</think>"))
        self.assertEqual(u["total_tokens"], u["input_tokens"] + u["output_tokens"])
        self.assertEqual(r["store"], False)

    def test_chat_completions_usage_counts_reasoning_tokens(self):
        # #1620: the same count /v1/responses reports as output_tokens_details.reasoning_tokens
        code, r = self.post({"model": "basalt", "messages": [{"role": "user", "content": "hi"}]},
                            path="/v1/chat/completions")
        self.assertEqual(code, 200)
        u = r["usage"]
        self.assertEqual(u["completion_tokens_details"]["reasoning_tokens"], len("Read it.\n</think>"))
        self.assertEqual(u["total_tokens"], u["prompt_tokens"] + u["completion_tokens"])

    def test_streamed_chat_completions_usage_counts_reasoning_tokens(self):
        # the finish chunk's usage, and OpenAI's usage-only chunk under stream_options.include_usage
        for options in (None, {"include_usage": True}):
            with self.subTest(stream_options=options):
                body = {"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "stream": True}
                if options:
                    body["stream_options"] = options
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(),
                                  headers={"Content-Type": "application/json"})
                        r = c.getresponse()
                        raw = r.read().decode()
                finally:
                    c.close()
                self.assertEqual(r.status, 200)
                chunks = [json.loads(line[len("data: "):]) for line in raw.splitlines()
                          if line.startswith("data: ") and line != "data: [DONE]"]
                u = chunks[-1]["usage"]
                if options:
                    self.assertEqual(chunks[-1]["choices"], [])          # the usage-only chunk
                self.assertEqual(u["completion_tokens_details"]["reasoning_tokens"], len("Read it.\n</think>"))

    def test_stream_escapes_lone_surrogates_in_echoed_fields(self):
        value = "high \ud83d, low \udfff, intact café 🚀, literal \\ud83d"
        echoed = {"instructions": value, "metadata": {"label": value},
                  "tools": [{**TOOLS[0], "description": value}]}
        code, events = self.post({"model": "basalt", "input": "hi", "stream": True, **echoed})
        self.assertEqual(code, 200)
        snapshots = [e for e in events if "response" in e]
        self.assertEqual([e["type"] for e in snapshots],
                         ["response.created", "response.in_progress", "response.completed"])
        for event in snapshots:
            for key, expected in echoed.items():
                self.assertEqual(event["response"][key], expected)

    def test_stream_event_order(self):
        code, events = self.post({"model": "basalt", "input": "hi", "stream": True,
                                  "include": ["reasoning.encrypted_content"]})
        self.assertEqual(code, 200)
        types = [e["type"] for e in events]
        deltas_r = types.count("response.reasoning_text.delta")
        deltas_t = types.count("response.output_text.delta")
        self.assertGreater(deltas_r, 0)
        self.assertGreater(deltas_t, 0)
        self.assertEqual(types, ["response.created", "response.in_progress",
                                 "response.output_item.added",
                                 *["response.reasoning_text.delta"] * deltas_r,
                                 "response.reasoning_text.done", "response.output_item.done",
                                 "response.output_item.added", "response.content_part.added",
                                 *["response.output_text.delta"] * deltas_t,
                                 "response.output_text.done", "response.content_part.done",
                                 "response.output_item.done", "response.completed"])
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
        final = events[-1]["response"]
        self.assertEqual(final["status"], "completed")
        rs, msg = final["output"]
        self.assertEqual([e["item"]["id"] for e in events if e["type"] == "response.output_item.done"],
                         [rs["id"], msg["id"]])
        self.assertEqual("".join(e["delta"] for e in events if e["type"] == "response.output_text.delta"),
                         msg["content"][0]["text"])
        self.assertEqual("".join(e["delta"] for e in events if e["type"] == "response.reasoning_text.delta"),
                         rs["content"][0]["text"])
        self.assertEqual(rs["summary"], [])
        self.assertTrue(rs["encrypted_content"].startswith(ENCRYPTED_PREFIX))
        # the encrypted_content alone brings the thinking back into the prompt
        replay = input_messages({"input": [{"role": "user", "content": "hi"},
                                           {"type": "reasoning", "summary": [], "encrypted_content":
                                            rs["encrypted_content"]}, msg]})
        self.assertEqual(replay[1]["reasoning_content"], "Read it.\n")

    def test_a_summary_request_gets_the_thinking_on_the_summary_channel_only(self):
        # Codex sends reasoning.summary "auto": every thinking token arrives once, as a summary delta, never also
        # as reasoning_text (a client that renders both channels showed each token twice)
        for level in ("auto", "concise", "detailed"):
            with self.subTest(level=level):
                code, events = self.post({"model": "basalt", "input": "hi", "stream": True,
                                          "reasoning": {"summary": level}})
                self.assertEqual(code, 200)
                types = [e["type"] for e in events]
                self.assertNotIn("response.reasoning_text.delta", types)
                self.assertNotIn("response.reasoning_text.done", types)
                n = types.count("response.reasoning_summary_text.delta")
                self.assertGreater(n, 0)
                self.assertEqual(types[:5 + n + 3], [
                    "response.created", "response.in_progress", "response.output_item.added",
                    "response.reasoning_summary_part.added", *["response.reasoning_summary_text.delta"] * n,
                    "response.reasoning_summary_text.done", "response.reasoning_summary_part.done",
                    "response.output_item.done", "response.output_item.added"])
                added = next(e for e in events if e["type"] == "response.reasoning_summary_part.added")
                self.assertEqual((added["summary_index"], added["part"]), (0, {"type": "summary_text", "text": ""}))
                self.assertEqual("".join(e["delta"] for e in events
                                         if e["type"] == "response.reasoning_summary_text.delta"), "Read it.\n")
                done = next(e for e in events if e["type"] == "response.reasoning_summary_text.done")
                self.assertEqual(done["text"], "Read it.\n")
                rs = events[-1]["response"]["output"][0]
                self.assertEqual(rs["summary"], [{"type": "summary_text", "text": "Read it.\n"}])
                self.assertNotIn("content", rs)
                for e in events:
                    if e["type"] in ("response.output_item.added", "response.output_item.done") \
                            and e["item"]["type"] == "reasoning":
                        self.assertNotIn("content", e["item"])
                self.assertEqual(events[-1]["response"]["reasoning"]["summary"], level)
                # non-streaming: the same item
                code, r = self.post({"model": "basalt", "input": "hi", "reasoning": {"summary": level}})
                self.assertEqual(code, 200)
                self.assertEqual(r["output"][0]["summary"], [{"type": "summary_text", "text": "Read it.\n"}])
                self.assertNotIn("content", r["output"][0])
        # a client that keeps only the summary parts replays the thinking from them, once
        replay = input_messages({"input": [{"role": "user", "content": "hi"},
                                           {"type": "reasoning", "summary": rs["summary"]},
                                           events[-1]["response"]["output"][1]]})
        self.assertEqual(replay[1]["reasoning_content"], "Read it.\n")

    def test_no_summary_request_gets_the_thinking_as_reasoning_text_only(self):
        # summary omitted, null or "none": reasoning_text, as open-weight servers (vLLM) send it, and no summary
        for reasoning in (None, {}, {"summary": None}, {"summary": "none"}, {"effort": "high"}):
            for stream in (True, False):
                body = {"model": "basalt", "input": "hi", "stream": stream}
                if reasoning is not None:
                    body["reasoning"] = reasoning
                with self.subTest(reasoning=reasoning, stream=stream):
                    code, result = self.post(body)
                    self.assertEqual(code, 200)
                    if stream:
                        types = [e["type"] for e in result]
                        self.assertFalse([t for t in types if t.startswith("response.reasoning_summary")], types)
                        self.assertEqual("".join(e["delta"] for e in result
                                                 if e["type"] == "response.reasoning_text.delta"), "Read it.\n")
                        self.assertEqual(types.count("response.reasoning_text.done"), 1)
                        result = result[-1]["response"]
                    self.assertEqual(result["output"][0]["summary"], [])
                    self.assertEqual(result["output"][0]["content"], [{"type": "reasoning_text", "text": "Read it.\n"}])

    def test_an_unknown_summary_level_is_refused(self):
        code, r = self.post({"model": "basalt", "input": "hi", "reasoning": {"summary": "verbose"}})
        self.assertEqual(code, 400)
        self.assertEqual(r["error"]["param"], "reasoning.summary")

    def test_a_replayed_item_with_content_and_summary_counts_the_thinking_once(self):
        # a client that keeps every field sends content, summary and encrypted_content back: one copy reaches the prompt
        enc = ENCRYPTED_PREFIX + base64.b64encode(json.dumps({"text": "Read it.\n"}).encode()).decode()
        item = {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Read it.\n"}],
                "content": [{"type": "reasoning_text", "text": "Read it.\n"}], "encrypted_content": enc}
        msgs = input_messages({"input": [{"role": "user", "content": "hi"}, item,
                                         {"role": "assistant", "content": "The file says before."},
                                         {"role": "user", "content": "and?"}]})
        self.assertEqual(msgs[1]["reasoning_content"], "Read it.\n")
        code, r = self.post({"model": "basalt", "input": [{"role": "user", "content": "hi"}, item,
                                                          {"role": "assistant", "content": "The file says before."},
                                                          {"role": "user", "content": "and?"}]})
        self.assertEqual(code, 200, r)
        self.assertEqual(self.tok.decode(self.engine.last_prompt).count("Read it."), 1)

    def test_model_ceiling_ends_responses(self):
        self.svc.max_output_tokens = 5
        for args in ({}, {"max_output_tokens": 0}, {"max_output_tokens": -1}, {"max_output_tokens": 100}):
            code, r = self.post({"model": "basalt", "input": "hi", **args})
            self.assertEqual(code, 200, r)
            self.assertEqual(r["incomplete_details"], {"reason": "max_output_tokens"})
            self.assertEqual(r["usage"]["output_tokens"], 5)

    def test_no_ceiling_keeps_responses_strict_about_nonpositive_limits(self):
        for value in (0, -1):
            self.assertEqual(self.post({"model": "basalt", "input": "hi", "max_output_tokens": value})[0], 400)

    def test_max_output_tokens_ends_incomplete(self):
        code, r = self.post({"model": "basalt", "input": "hi", "max_output_tokens": 5})
        self.assertEqual(code, 200)
        self.assertEqual(r["status"], "incomplete")
        self.assertEqual(r["incomplete_details"], {"reason": "max_output_tokens"})
        self.assertEqual(r["output"][0]["status"], "incomplete")
        code, events = self.post({"model": "basalt", "input": "hi", "max_output_tokens": 5, "stream": True})
        self.assertEqual(events[-1]["type"], "response.incomplete")

    def test_no_timings_without_engine_times(self):
        for limit, want in ((100, "completed"), (5, "incomplete")):
            with self.subTest(max_output_tokens=limit):
                body = {"model": "basalt", "input": "hi", "max_output_tokens": limit}
                code, reply = self.post(body)
                self.assertEqual(code, 200)
                self.assertEqual(reply["status"], want)
                self.assertNotIn("timings", reply)
                code, events = self.post({**body, "stream": True})
                self.assertEqual(code, 200)
                self.assertEqual(events[-1]["type"], f"response.{want}")
                for event in events:
                    self.assertNotIn("timings", event)
                    self.assertNotIn("timings", event.get("response", {}))

    def test_effort_none_does_not_think(self):
        self.engine.scripts = [self.tok.encode("Hello.<|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        code, r = self.post({"model": "basalt", "input": "hi", "reasoning": {"effort": "none"}})
        self.assertEqual([o["type"] for o in r["output"]], ["message"])
        self.assertIn("<think>\n\n</think>", self.tok.decode(self.engine.last_prompt))

    def test_errors_use_the_responses_format(self):
        for body, param in (({"model": "basalt"}, "input"), ({"model": "basalt", "input": "x", "previous_response_id": "r"},
                                                         "previous_response_id"),
                            ({"model": "basalt", "input": "x", "reasoning": {"effort": "huge"}}, "reasoning.effort"),
                            ({"model": "basalt", "input": [{"role": "user", "content": [{"type": "input_text", "text": 5}]}]},
                             "input[0].content[0].text"),
                            ({"model": "basalt", "input": [{"type": "function_call", "name": "f", "call_id": ["x"]}]},
                             "input[0].call_id"),
                            ({"model": "basalt", "input": "x", "tools": [{"type": "namespace", "name": "ns", "tools": 3}]},
                             "tools[0].tools")):
            code, r = self.post(body)
            self.assertEqual(code, 400)
            self.assertEqual(set(r["error"]), {"message", "type", "param", "code"})
            self.assertEqual(r["error"]["param"], param)
        code, r = self.post({}, path="/v1/responses/resp_123/cancel")
        self.assertEqual(code, 404)
        self.assertEqual(r["error"]["code"], "not_found")
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("POST", "/v1/responses", body=b"{not json", headers={"Content-Type": "application/json"})
        r = c.getresponse()
        err = json.loads(r.read())["error"]
        c.close()
        self.assertEqual((r.status, err["type"], err["param"]), (400, "invalid_request_error", None))

    def test_too_long_for_the_context(self):
        code, r = self.post({"model": "basalt", "input": "x" * 20000})
        self.assertEqual(code, 400)
        self.assertEqual(r["error"]["code"], "context_length_exceeded")

    def test_api_key_and_foreign_pages(self):
        self.svc.api_key = "s3cret"
        self.assertEqual(self.post({"model": "basalt", "input": "hi"})[0], 401)
        self.assertEqual(self.post({"model": "basalt", "input": "hi"}, headers={"Authorization": "Bearer s3cret"})[0], 200)
        self.svc.api_key = None
        code, r = self.post({"model": "basalt", "input": "hi"}, headers={"Origin": "https://evil.example.com"})
        self.assertEqual(code, 403)

    def test_json_schema_text_format(self):
        self.engine.scripts = [self.tok.encode("</think>\n\n{\"n\": 3}<|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        fmt = {"type": "json_schema", "name": "num", "strict": True,
               "schema": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}}
        code, r = self.post({"model": "basalt", "input": "a number", "text": {"format": fmt}})
        self.assertEqual(code, 200, r)
        self.assertEqual(r["output"][-1]["content"][0]["text"], "{\"n\": 3}")
        code, events = self.post({"model": "basalt", "input": "a number", "text": {"format": fmt}, "stream": True})
        self.assertEqual("".join(e["delta"] for e in events if e["type"] == "response.output_text.delta"), "{\"n\": 3}")
        self.assertEqual(events[-1]["type"], "response.completed")

    def test_status_lists_the_dialect(self):
        self.post({"model": "basalt", "input": "hi", "stream": True})
        self.assertIn("/v1/responses", self.svc.v1_status()["dialects"])
        self.assertEqual(self.svc.history[-1]["path"], "/v1/responses")

    def test_non_streaming_cancel_after_delta_does_not_crash(self):
        import socket
        import threading
        import time
        from serve.api.responses import Assembler, collect
        from serve.frontend import Event

        # Unit check: collect() tracks the latest event with a "response" key even when truncated after a delta.
        asm = Assembler({"input": "hi"}, "basalt", 4, {}, False)
        evts = asm.start() + asm.feed(Event("content", "partial"))
        res = collect(evts)
        self.assertIsInstance(res, dict)
        self.assertEqual(res["status"], "in_progress")
        self.assertIsNone(collect([]))

        # HTTP check: non-streaming POST /v1/responses cancelled mid-generation after emitting a delta must not raise KeyError.
        first_tok = threading.Event()
        unblock = threading.Event()
        orig_gen = self.engine.generate

        def slow_gen(ids, max_new, sampling, cancel, embeddings=None, session=None, **kw):
            for t in self.tok.encode("</think>\n\nHello"):
                yield t
            first_tok.set()
            while not cancel.is_set() and not unblock.is_set():
                time.sleep(0.01)
                yield None

        self.engine.generate = slow_gen
        errors = []
        orig_handle_error = self.httpd.handle_error

        def capture_error(req, addr):
            errors.append(sys.exc_info()[1])
            orig_handle_error(req, addr)

        self.httpd.handle_error = capture_error
        try:
            body = json.dumps({"model": "basalt", "input": "hi"}).encode()
            s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
            s.sendall(f"POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                      f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
            self.assertTrue(first_tok.wait(5))
            s.close()
            # Wait for the handler to finish cleaning up, then verify zero KeyError and a working follow-up request.
            deadline = time.monotonic() + 5
            while self.svc.status.get("busy") and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(errors, [])
        finally:
            unblock.set()
            self.engine.generate = orig_gen
            self.httpd.handle_error = orig_handle_error
        code, r = self.post({"model": "basalt", "input": "after cancel"})
        self.assertEqual(code, 200)
        self.assertEqual(r["status"], "completed")

    def test_allowed_tools_filters_the_prompt_and_the_grammar(self):
        tools = [
            {"type": "function", "name": "read_forecast", "description": "Read the forecast."},
            {"type": "custom", "name": "describe_sky", "description": "Describe the sky."},
        ]
        for mode in ("auto", "required"):
            with self.subTest(mode=mode), mock.patch.object(
                self.svc, "grammar_for", wraps=self.svc.grammar_for
            ) as grammar:
                code, reply = self.post({"input": "What is the forecast?", "tools": tools, "tool_choice": {
                    "type": "allowed_tools", "mode": mode, "tools": [{"type": "function", "name": "read_forecast"}],
                }})
                self.assertEqual(code, 200, reply)
                self.assertEqual(reply["tool_choice"]["type"], "allowed_tools")
                offered, choice, *_ = grammar.call_args.args
                self.assertEqual([tool["name"] for tool in offered], ["read_forecast"])
                self.assertEqual(choice, mode)
                prompt = self.tok.decode(self.engine.last_prompt)
                self.assertIn("read_forecast", prompt)
                self.assertNotIn("describe_sky", prompt)

    def test_allowed_tools_rejects_invalid_choices_before_generation(self):
        for mode, entries, param in (
            ("invalid", [], "tool_choice.mode"),
            ("required", [], "tool_choice.tools"),
            ("auto", [{"type": "function", "name": "not_declared"}], "tool_choice.tools[0]"),
            ("auto", [{"type": "custom", "name": "read_forecast"}], "tool_choice.tools[0]"),
        ):
            with self.subTest(mode=mode, entries=entries):
                code, reply = self.post({"input": "Weather?", "tools": [
                    {"type": "function", "name": "read_forecast"},
                ], "tool_choice": {"type": "allowed_tools", "mode": mode, "tools": entries}})
                self.assertEqual(code, 400, reply)
                self.assertEqual(reply["error"]["param"], param)
        self.assertFalse(self.engine.last_prompt)


class SnapshotIsolation(unittest.TestCase):
    def test_mutating_emitted_events_does_not_mutate_assembler_or_later_events(self):
        from serve.api.logprobs import REQUEST_KEY as LP_KEY
        from serve.api.responses import Assembler
        from serve.frontend import Event, ToolCall

        def lp(tok):
            return {"token": tok, "logprob": -0.1, "bytes": list(tok.encode()), "top_logprobs": []}

        for summary in (None, "auto"):
            with self.subTest(summary=summary):
                req = {"input": "hi", "tools": TOOLS, "metadata": {"k": "v"},
                       "reasoning": {"summary": summary}, LP_KEY: 0}
                asm = Assembler(req, "basalt", 4, {}, False, rid="resp_iso")
                started = asm.start()
                created = started[0]["response"]
                self.assertIs(created["tools"], asm.response["tools"])
                self.assertIs(created["metadata"], asm.response["metadata"])
                self.assertIs(created["text"], asm.response["text"])
                self.assertIs(created["reasoning"], asm.response["reasoning"])
                created["status"] = "mutated"
                created["output"].append({"type": "junk"})

                r_entry = lp("think")
                asm.logprob("reasoning", r_entry)
                r_evs = asm.feed(Event("reasoning", "think"))
                r_added = next(e["item"] for e in r_evs if e["type"] == "response.output_item.added")
                r_added["status"] = "mutated"
                r_added["logprobs"].append({"token": "bad"})
                if summary == "auto":
                    r_added["summary"].append({"type": "junk"})
                    p_added = next(e["part"] for e in r_evs if e["type"] == "response.reasoning_summary_part.added")
                    p_added["text"] = "bad"
                else:
                    r_added["content"].append({"type": "junk"})

                mid_r = asm.in_progress()["response"]
                mid_r["output"][0]["logprobs"].append({"token": "bad"})
                if summary == "auto":
                    mid_r["output"][0]["summary"][0]["text"] = "bad"
                    mid_r["output"][0]["summary"].clear()
                else:
                    mid_r["output"][0]["content"][0]["text"] = "bad"
                    mid_r["output"][0]["content"].clear()
                mid_r["output"].clear()

                c_entry = lp("Hi")
                asm.logprob("content", c_entry)
                c_evs = asm.feed(Event("content", "Hi"))
                r_done = next(e["item"] for e in c_evs if e["type"] == "response.output_item.done")
                r_done["logprobs"].append({"token": "bad"})
                if summary == "auto":
                    r_sum_done = next(e["part"] for e in c_evs if e["type"] == "response.reasoning_summary_part.done")
                    r_sum_done["text"] = "bad"
                m_added = next(e["item"] for e in c_evs if e["type"] == "response.output_item.added")
                m_added["content"].append({"type": "junk"})
                m_part_added = next(e["part"] for e in c_evs if e["type"] == "response.content_part.added")
                m_part_added["annotations"].append({"type": "bad"})
                m_part_added["logprobs"].append({"token": "bad"})

                mid_m = asm.in_progress()["response"]
                mid_m["output"][1]["content"][0]["annotations"].append({"type": "bad"})
                mid_m["output"][1]["content"][0]["logprobs"].append({"token": "bad"})
                mid_m["output"][1]["content"][0]["text"] = "bad"
                mid_m["output"][1]["content"].clear()
                mid_m["output"].pop()

                call = ToolCall("exec_command", {"cmd": "ls"}, id="c1")
                asm.logprob("tool", lp("arg"), 0)
                t_evs = asm.feed(Event("tool_start", call=call))
                t_evs += asm.feed(Event("tool_args", '{"cmd":"ls"}', call=call))
                t_evs += asm.feed(Event("tool_call", call=call))
                text_done = next(e for e in t_evs if e["type"] == "response.output_text.done")
                text_done["logprobs"].append({"token": "bad"})
                part_done = next(e for e in t_evs if e["type"] == "response.content_part.done")
                part_done["part"]["annotations"].append({"type": "bad"})
                part_done["part"]["logprobs"].append({"token": "bad"})
                msg_done = next(e for e in t_evs if e["type"] == "response.output_item.done"
                                and e["item"]["type"] == "message")
                msg_done["item"]["content"][0]["logprobs"].append({"token": "bad"})
                call_done = next(e for e in t_evs if e["type"] == "response.output_item.done"
                                 and e["item"]["type"] == "function_call")
                call_done["item"]["logprobs"].append({"token": "bad"})

                done = asm.finish({"finish": "stop", "completion_tokens": 3})[-1]["response"]
                done_rs, done_msg, done_fc = done["output"]
                self.assertEqual(done["status"], "completed")
                self.assertEqual([x["token"] for x in done_rs["logprobs"]], ["think"])
                self.assertIs(done_rs["logprobs"][0], r_entry)
                if summary == "auto":
                    self.assertEqual(done_rs["summary"], [{"type": "summary_text", "text": "think"}])
                else:
                    self.assertEqual(done_rs["content"], [{"type": "reasoning_text", "text": "think"}])
                self.assertEqual(done_msg["content"][0]["text"], "Hi")
                self.assertEqual(done_msg["content"][0]["annotations"], [])
                self.assertEqual([x["token"] for x in done_msg["content"][0]["logprobs"]], ["Hi"])
                self.assertIs(done_msg["content"][0]["logprobs"][0], c_entry)
                self.assertEqual([x["token"] for x in done_fc["logprobs"]], ["arg"])

                # Mutating the final event does not mutate asm.response either.
                done["output"].clear()
                done_msg["content"][0]["logprobs"].append({"token": "bad"})
                self.assertEqual(len(asm.response["output"]), 3)
                self.assertEqual([x["token"] for x in asm.response["output"][1]["content"][0]["logprobs"]], ["Hi"])


if __name__ == "__main__":
    unittest.main()
