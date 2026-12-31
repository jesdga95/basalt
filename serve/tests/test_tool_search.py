"""Codex's hosted tool_search: passthrough, the dedicated call item, replayed history and re-advertisement."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.api.responses import Assembler, ResponsesError, _search_arguments, input_messages, request_tools  # noqa: E402
from serve.frontend import Event, ToolCall  # noqa: E402

TS_DECL = {"type": "tool_search", "execution": "client", "description": "# Tool discovery",
           "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}


def fn(name, desc="", params=None):
    return {"type": "function", "name": name, "description": desc,
            "parameters": params if params is not None else {"type": "object", "properties": {}}}


def tso(call_id, tools):
    return {"type": "tool_search_output", "call_id": call_id, "status": "completed",
            "execution": "client", "tools": tools}


GOALS_NS = {"type": "namespace", "name": "goals", "description": "Tools in the goals namespace.",
            "tools": [fn("update_goal", "Update the goal.",
                         {"type": "object", "properties": {"status": {"type": "string"}}, "required": ["status"]}),
                      fn("get_goal", "Get the goal.")]}
TSO1 = tso("ts1", [GOALS_NS])


class ToolSearchPassthrough(unittest.TestCase):
    def test_declaration_passes_through_with_its_own_schema(self):
        decl = {"type": "tool_search", "execution": "client", "description": "# Tool discovery",
                "parameters": {"type": "object",
                               "properties": {"query": {"type": "string"}, "limit": {"type": "number"}},
                               "required": ["query"]}}
        tools, names, skipped = request_tools({"tools": [
            {"type": "function", "name": "exec_command",
             "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
            decl, {"type": "web_search"}]})
        self.assertIn("tool_search", [t["name"] for t in tools])
        self.assertIs([t for t in tools if t["name"] == "tool_search"][0]["parameters"], decl["parameters"])
        self.assertEqual(names["tool_search"], (None, "tool_search", "tool_search"))
        self.assertEqual(names["exec_command"], (None, "exec_command", "function"))
        self.assertEqual(skipped, ["web_search"])

    def test_bare_declaration_gets_the_fallback_schema(self):
        tools, names, _ = request_tools({"tools": [{"type": "tool_search"}]})
        params = [t for t in tools if t["name"] == "tool_search"][0]["parameters"]
        self.assertEqual(set(params["properties"]), {"query", "limit"})
        self.assertEqual(params["required"], ["query"])
        self.assertEqual(names["tool_search"], (None, "tool_search", "tool_search"))

    def test_server_execution_is_not_advertised(self):
        tools, names, skipped = request_tools({"tools": [{"type": "tool_search", "execution": "server"}],
                                                "input": [TSO1]})
        self.assertIsNone(tools)
        self.assertEqual(names, {})
        self.assertEqual(skipped, ["tool_search"])

    def test_hosted_name_cannot_collide_with_a_function(self):
        for declared in ([TS_DECL, fn("tool_search")], [fn("tool_search"), TS_DECL], [TS_DECL, TS_DECL]):
            with self.subTest(declared=declared), self.assertRaisesRegex(ResponsesError, "conflicts"):
                request_tools({"tools": declared})
        with self.assertRaisesRegex(ResponsesError, "fixed name"):
            request_tools({"tools": [{**TS_DECL, "name": "different"}]})


class SearchArguments(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(_search_arguments({"query": "x"}), {"query": "x"})
        self.assertEqual(_search_arguments('{"query": "x", "limit": 2}'), {"query": "x", "limit": 2})
        self.assertEqual(_search_arguments("not json"), {"query": "not json"})
        self.assertEqual(_search_arguments(None), {})
        self.assertEqual(_search_arguments("[1,2]"), {"query": "[1,2]"})


class ToolSearchCallItem(unittest.TestCase):
    def test_dedicated_item_shape(self):
        names = request_tools({"tools": [TS_DECL]})[1]
        asm = Assembler({}, "qwen4:latest", 0, names, False)
        tc = ToolCall(name="tool_search", arguments={})
        evs = asm.feed(Event("tool_start", call=tc))
        evs += asm.feed(Event("tool_args", text='{"query": "update', call=tc))
        tc.arguments = {"query": "update goal", "limit": 3}
        evs += asm.feed(Event("tool_call", call=tc))
        evs += asm.finish({"finish": "stop"})
        types = [e["type"] for e in evs]
        done = [e["item"] for e in evs if e["type"] == "response.output_item.done"]
        added = [e["item"] for e in evs if e["type"] == "response.output_item.added"]
        self.assertEqual(done[-1]["type"], "tool_search_call")
        self.assertEqual(done[-1].get("execution"), "client")
        self.assertEqual(done[-1].get("arguments"), {"query": "update goal", "limit": 3})
        self.assertEqual(done[-1].get("call_id"), tc.id)
        self.assertNotIn("name", done[-1])
        self.assertEqual(done[-1].get("status"), "completed")
        self.assertEqual(added[0]["type"], "tool_search_call")
        self.assertFalse(any("function_call_arguments" in t for t in types))
        self.assertTrue(any(e["type"] == "response.completed" for e in evs))

    def test_function_calls_unchanged(self):
        asm = Assembler({}, "qwen4:latest", 0, {"exec_command": (None, "exec_command", "function")}, False)
        tc = ToolCall(name="exec_command", arguments={})
        evs = asm.feed(Event("tool_start", call=tc))
        evs += asm.feed(Event("tool_args", text='{"cmd": "dir"}', call=tc))
        tc.arguments = {"cmd": "dir"}
        evs += asm.feed(Event("tool_call", call=tc))
        evs += asm.finish({"finish": "stop"})
        fc = [e["item"] for e in evs if e["type"] == "response.output_item.done"][-1]
        self.assertEqual(fc["type"], "function_call")
        self.assertIsInstance(fc["arguments"], str)
        self.assertEqual(json.loads(fc["arguments"]), {"cmd": "dir"})
        types = [e["type"] for e in evs]
        self.assertIn("response.function_call_arguments.delta", types)
        self.assertIn("response.function_call_arguments.done", types)

    def test_unannounced_call(self):
        names = request_tools({"tools": [TS_DECL]})[1]
        asm = Assembler({}, "qwen4:latest", 0, names, False)
        tc = ToolCall(name="tool_search", arguments={"query": "goal complete"})
        evs = asm.feed(Event("tool_call", call=tc))
        evs += asm.finish({"finish": "stop"})
        it = [e["item"] for e in evs if e["type"] == "response.output_item.done"][-1]
        self.assertEqual(it["type"], "tool_search_call")
        self.assertEqual(it["arguments"], {"query": "goal complete"})


class ReplayedHistory(unittest.TestCase):
    def test_replayed_call_and_output(self):
        msgs = input_messages({"input": [
            {"type": "message", "role": "user", "content": "find the goal tools"},
            {"type": "tool_search_call", "call_id": "ts_1", "execution": "client",
             "arguments": {"query": "update goal"}},
            {"type": "tool_search_output", "call_id": "ts_1", "status": "completed", "execution": "client",
             "tools": [{"type": "function", "name": "update_goal", "description": "Update the goal.",
                        "parameters": {"type": "object", "properties": {"status": {"type": "string"}}}}]}]})
        asst = [m for m in msgs if m["role"] == "assistant"]
        toolm = [m for m in msgs if m["role"] == "tool"]
        self.assertEqual(asst[0]["tool_calls"][0]["function"]["name"], "tool_search")
        self.assertEqual(asst[0]["tool_calls"][0]["function"]["arguments"], {"query": "update goal"})
        self.assertIn("update_goal", toolm[0]["content"])
        self.assertTrue(all("_call_id" not in m for m in msgs))

    def test_bare_call_and_empty_tools(self):
        msgs = input_messages({"input": [
            {"type": "tool_search_call", "call_id": "ts_2", "execution": "client"},
            {"type": "tool_search_output", "call_id": "ts_2", "status": "completed",
             "execution": "client", "tools": []}]})
        self.assertEqual(msgs[0]["tool_calls"][0]["function"]["arguments"], {})
        self.assertIn("No matching", msgs[1]["content"])


class RedeclareFoundTools(unittest.TestCase):
    def test_namespace_members_are_advertised_flat_and_keep_their_namespace(self):
        tools, names, _ = request_tools({"tools": [TS_DECL], "input": [TSO1]})
        tnames = [t["name"] for t in tools]
        self.assertIn("goals.update_goal", tnames)
        self.assertIn("goals.get_goal", tnames)
        self.assertNotIn("update_goal", tnames)
        self.assertEqual(names["goals.update_goal"], ("goals", "update_goal", "function"))
        self.assertEqual(names["tool_search"], (None, "tool_search", "tool_search"))

    def test_search_history_advertises_functions_and_custom_tools(self):
        found = [fn("read"), {"name": "list"}, {"type": "custom", "name": "label"},
                 {"type": "web_search", "name": "search"}]
        namespace = {"type": "namespace", "name": "files", "tools": found}
        tools, names, _ = request_tools({"tools": [TS_DECL], "input": [tso("s", [*found, namespace])]})
        self.assertEqual(set(names), {"tool_search", "read", "list", "label",
                                      "files.read", "files.list", "files.label"})
        self.assertEqual(names["label"], (None, "label", "custom"))
        self.assertEqual(names["files.label"], ("files", "label", "custom"))
        label = next(t for t in tools if t["name"] == "files.label")
        self.assertEqual(label["parameters"]["required"], ["input"])

    def test_discovered_custom_tool_respects_direct_declaration_and_grammar_format(self):
        direct = {"type": "custom", "name": "apply", "description": "direct"}
        discovered_collision = {"type": "custom", "name": "apply", "description": "discovered"}
        discovered_grammar = {"type": "custom", "name": "patch", "description": "Edit.",
                              "format": {"type": "grammar", "syntax": "lark", "definition": 'start: "ok"'}}
        bad_grammar = {"type": "custom", "name": "bad",
                       "format": {"type": "grammar", "syntax": 123, "definition": "x"}}
        tools, names, _ = request_tools(
            {"tools": [TS_DECL, direct],
             "input": [tso("s", [discovered_collision, discovered_grammar, bad_grammar])]})
        self.assertEqual(names["apply"], (None, "apply", "custom"))
        self.assertEqual(names["patch"], (None, "patch", "custom"))
        self.assertNotIn("bad", names)
        apply_tools = [t for t in tools if t["name"] == "apply"]
        self.assertEqual(len(apply_tools), 1)
        self.assertEqual(apply_tools[0]["description"], "direct")
        patch = next(t for t in tools if t["name"] == "patch")
        self.assertIn("lark grammar", patch["description"])
        self.assertIn('start: "ok"', patch["description"])

    def test_discovered_namespaced_custom_tool_leaves_as_custom_tool_call(self):
        found = {"type": "namespace", "name": "notes", "description": "Notes.",
                 "tools": [{"type": "custom", "name": "write"}]}
        _, names, _ = request_tools({"tools": [TS_DECL], "input": [tso("s", [found])]})
        asm = Assembler({}, "qwen4:latest", 0, names, False)
        tc = ToolCall(name="notes.write", arguments={"input": "hello"})
        evs = asm.feed(Event("tool_call", call=tc))
        evs += asm.finish({"finish": "stop"})
        item = [e["item"] for e in evs if e["type"] == "response.output_item.done"][-1]
        self.assertEqual(item["type"], "custom_tool_call")
        self.assertEqual(item.get("namespace"), "notes")
        self.assertEqual(item.get("name"), "write")
        self.assertEqual(item.get("input"), "hello")

    def test_flat_entry_stays_plain(self):
        tools, names, _ = request_tools({"tools": [TS_DECL], "input": [tso("ts2", [fn("update_up_next", "d")])]})
        self.assertIn("update_up_next", [t["name"] for t in tools])
        self.assertEqual(names["update_up_next"], (None, "update_up_next", "function"))

    def test_duplicates_are_dropped(self):
        tools, _, _ = request_tools({"tools": [TS_DECL, fn("goals.update_goal", "advertised")],
                                     "input": [TSO1, tso("ts3", [GOALS_NS])]})
        n = [t["name"] for t in tools]
        self.assertEqual(n.count("goals.update_goal"), 1)
        self.assertEqual([t for t in tools if t["name"] == "goals.update_goal"][0]["description"], "advertised")

    def test_malformed_entries_are_skipped(self):
        bad = tso("x", ["garbage", None, {"type": "web_search"},
                       {"type": "namespace", "name": "", "tools": [fn("x")]}, fn(""),
                       {"type": "namespace", "name": "bad", "tools": 3},
                       {"type": "namespace", "name": "bad2", "tools": "not a list"},
                       {"type": "namespace", "name": "outer", "tools": [GOALS_NS, fn("good")]}])
        tools, _, _ = request_tools({"tools": [TS_DECL], "input": [bad]})
        self.assertEqual(sorted(t["name"] for t in tools), ["outer.good", "tool_search"])

    def test_historical_search_without_current_declaration_does_not_add_tools(self):
        tools, names, _ = request_tools({"input": [TSO1]})
        self.assertIsNone(tools)
        self.assertEqual(names, {})
        tools, names, _ = request_tools({"tools": [fn("tool_search")], "input": [TSO1]})
        self.assertEqual([t["name"] for t in tools], ["tool_search"])
        self.assertEqual(names, {"tool_search": (None, "tool_search", "function")})

    def test_discovered_namespace_description_is_preserved(self):
        tools, _, _ = request_tools({"tools": [TS_DECL], "input": [TSO1]})
        found = next(t for t in tools if t["name"] == "goals.update_goal")
        self.assertEqual(found["description"], "Tools in the goals namespace.\n\nUpdate the goal.")

    def test_namespaced_call_leaves_with_its_namespace(self):
        names = request_tools({"tools": [TS_DECL], "input": [TSO1]})[1]
        asm = Assembler({}, "qwen4:latest", 0, names, False)
        tc = ToolCall(name="goals.update_goal", arguments={"status": "complete"})
        evs = asm.feed(Event("tool_call", call=tc))
        evs += asm.finish({"finish": "stop"})
        item = [e["item"] for e in evs if e["type"] == "response.output_item.done"][-1]
        self.assertEqual(item["type"], "function_call")
        self.assertEqual(item.get("name"), "update_goal")
        self.assertEqual(item.get("namespace"), "goals")
        self.assertEqual(json.loads(item["arguments"]), {"status": "complete"})

    def test_hosted_drop_and_normal_tools_regression(self):
        tools, _, skipped = request_tools({"tools": [fn("exec_command", params={"type": "object",
                "properties": {"cmd": {"type": "string"}}}), TS_DECL, {"type": "web_search"}],
                "input": [TSO1]})
        self.assertEqual(skipped, ["web_search"])
        self.assertEqual(sorted(t["name"] for t in tools),
                         sorted(["exec_command", "tool_search", "goals.update_goal", "goals.get_goal"]))


if __name__ == "__main__":
    unittest.main()
