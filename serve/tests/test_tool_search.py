"""Codex's hosted tool_search: passthrough, the dedicated call item, replayed history and re-advertisement."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.api.grammar import grammar_spec  # noqa: E402
from serve.api.responses import (Assembler, ResponsesError, _search_arguments, allowed_tool_choice,  # noqa: E402
                                 input_messages, request_tools)
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import Event, ToolCall, ToolsWithDeferred  # noqa: E402
from serve.models.deepseek41 import DeepSeek41  # noqa: E402
from serve.models.museglimmer import MuseGlimmer  # noqa: E402
from serve.models.qwen4 import Qwen4  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

GLIMMER_TEMPLATE = (Path(__file__).parent / "fixtures" / "museglimmer_chat_template.jinja").read_text(encoding="utf-8")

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
        self.assertNotIn("patch", [t["name"] for t in tools.eager])
        self.assertIn("patch", [t["name"] for t in tools])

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

    def test_discovered_custom_tool_stays_out_of_initial_prompt_prefix(self):
        from serve.api.responses import input_messages
        found = {"type": "namespace", "name": "notes", "description": "Notes.",
                 "tools": [{"type": "custom", "name": "write", "description": "Write a note.",
                            "format": {"type": "grammar", "syntax": "lark", "definition": 'start: "ok"'}}]}
        req = {"tools": [TS_DECL], "input": [
            {"role": "user", "content": "find notes"},
            {"type": "tool_search_call", "call_id": "s", "execution": "client", "arguments": {"query": "notes"}},
            tso("s", [found]),
        ]}
        tools, names, _ = request_tools(req)
        self.assertEqual(names["notes.write"], ("notes", "write", "custom"))
        self.assertEqual([t["name"] for t in tools.eager], ["tool_search"])
        self.assertEqual(sorted(t["name"] for t in tools), ["notes.write", "tool_search"])
        msgs = input_messages(req)
        tool_msg = next(m for m in msgs if m["role"] == "tool")
        self.assertIn("notes.write", tool_msg["content"])
        self.assertIn("Write a note.", tool_msg["content"])
        self.assertIn("lark grammar", tool_msg["content"])

    def test_live_deferred_function_wins_over_inline_search_parameters(self):
        live = {**fn("write", "Current", {"type": "object", "properties": {"text": {"type": "string"}}}),
                "defer_loading": True}
        old = {"type": "object", "properties": {"body": {"type": "string"}}}
        for ns in (None, "notes"):
            for key in ("parameters", "inputSchema"):
                with self.subTest(ns=ns, key=key):
                    decl = live
                    found = {"type": "function", "name": "write", "description": "Old", key: old}
                    if ns:
                        decl = {"type": "namespace", "name": ns, "tools": [decl]}
                        found = {"type": "namespace", "name": ns, "tools": [found]}
                    req = {"tools": [TS_DECL, decl], "input": [tso("s", [found])]}
                    tools, _, _ = request_tools(req)
                    expanded, = json.loads(input_messages(req)[-1]["content"])
                    self.assertEqual(expanded["parameters"], live["parameters"])
                    self.assertIn(expanded, tools)
                    req["tools"] = [TS_DECL]
                    replay, = json.loads(input_messages(req)[-1]["content"])
                    self.assertEqual(replay["parameters"], old)

    def test_live_deferred_custom_tool_wins_over_replayed_definition_in_prompt(self):
        from serve.api.responses import input_messages
        for ns in (None, "notes"):
            with self.subTest(namespace=ns):
                live_tool = {"type": "custom", "name": "write", "defer_loading": True,
                             "format": {"type": "grammar", "syntax": "lark", "definition": 'start: "green"'}}
                replayed_tool = {"type": "custom", "name": "write",
                                 "format": {"type": "grammar", "syntax": "lark", "definition": 'start: "RED123"'}}
                if ns:
                    decl = {"type": "namespace", "name": ns, "tools": [live_tool]}
                    found = {"type": "namespace", "name": ns, "tools": [replayed_tool]}
                    flat = f"{ns}.write"
                else:
                    decl, found, flat = live_tool, replayed_tool, "write"
                req = {"tools": [TS_DECL, decl], "input": [
                    {"role": "user", "content": "find write"},
                    {"type": "tool_search_call", "call_id": "s", "execution": "client", "arguments": {"query": "write"}},
                    tso("s", [found]),
                ]}
                tools, names, _ = request_tools(req)
                self.assertEqual(names[flat], (ns, "write", "custom"))
                live_desc = next(t for t in tools if t["name"] == flat)["description"]
                self.assertIn('start: "green"', live_desc)
                self.assertNotIn('RED123', live_desc)
                msgs = input_messages(req)
                tool_msg = next(m for m in msgs if m["role"] == "tool")
                expanded = json.loads(tool_msg["content"])
                self.assertEqual(expanded[0]["name"], flat)
                self.assertIn('start: "green"', expanded[0]["description"])
                self.assertNotIn("RED123", expanded[0]["description"])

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


class PrefixStability(unittest.TestCase):
    def test_discovery_keeps_leading_prefix_stable_across_dialects(self):
        base_tools = [TS_DECL, fn("exec_command", "Run a shell command.",
                                  {"type": "object", "properties": {"cmd": {"type": "string"}}})]
        long_user = {"type": "message", "role": "user", "content": "Review the architecture. " * 120}
        alpha_fn = {**fn("alpha_lookup", "Look up alpha records.",
                         {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}),
                    "defer_loading": True}
        beta_fn = {**fn("beta_report", "Generate beta report.",
                        {"type": "object", "properties": {"region": {"type": "string"}}}),
                   "defer_loading": True}
        turn1 = [long_user]
        turn2 = turn1 + [
            {"type": "tool_search_call", "call_id": "ts_a", "execution": "client", "arguments": {"query": "alpha"}},
            tso("ts_a", [alpha_fn]),
        ]
        turn3 = turn2 + [
            {"type": "function_call", "call_id": "fc_a", "name": "alpha_lookup", "arguments": '{"id":"42"}'},
            {"type": "function_call_output", "call_id": "fc_a", "output": "ok"},
            {"type": "message", "role": "assistant", "content": "Alpha record 42 checked."},
            {"type": "message", "role": "user", "content": "Now fetch beta and goals."},
        ]
        turn4 = turn3 + [
            {"type": "tool_search_call", "call_id": "ts_b", "execution": "client", "arguments": {"query": "beta goals"}},
            tso("ts_b", [beta_fn, GOALS_NS]),
        ]
        for dialect, source in ((DeepSeek41(), ""), (Qwen4(), ""), (MuseGlimmer(), GLIMMER_TEMPLATE)):
            with self.subTest(dialect=dialect.name):
                tok = ByteTokenizer()
                svc = Service(MockEngine(tok, "ok"), tok, dialect.template(source), dialect=dialect)

                def render(items, choice=None):
                    req = {"tools": base_tools, "input": items}
                    msgs = input_messages(req, dialect.late_system)
                    tools, names, _ = request_tools(req)
                    tools, resolved = allowed_tool_choice(choice, tools, names)
                    prompt_tools, offered, _ = svc.chat_tools(resolved, tools, req.get("tools"))
                    text = svc.render_text(msgs, prompt_tools, {"current_date": "2026-01-02"})[0]
                    return text, tools, offered, names

                p1, t1, _, _ = render(turn1)
                self.assertNotIsInstance(t1, ToolsWithDeferred)
                # Strip only the trailing assistant generation marker from the first turn to check prefix preservation.
                p1_anchor = p1[:p1.index("Review the architecture.") + len("Review the architecture.")]
                p2, t2, o2, n2 = render(turn2)
                self.assertIsInstance(t2, ToolsWithDeferred)
                self.assertEqual([t["name"] for t in t2.eager], [t["name"] for t in t1])
                self.assertTrue(p2.startswith(p1_anchor))
                self.assertEqual(p2.count("Look up alpha records."), 1)
                self.assertGreater(p2.index("Look up alpha records."), len(p1_anchor))
                self.assertIn("alpha_lookup", [t["name"] for t in o2])
                self.assertIn("alpha_lookup", n2)

                p3, _, _, _ = render(turn3)
                p4, t4, o4, n4 = render(turn4)
                self.assertTrue(p3.startswith(p1_anchor))
                self.assertTrue(p4.startswith(p1_anchor))
                self.assertEqual(p4.count("Look up alpha records."), 1)
                self.assertEqual(p4.count("Generate beta report."), 1)
                self.assertIn("goals.update_goal", p4[len(p1_anchor):])
                self.assertNotIn("goals.update_goal", p4[:len(p1_anchor)])
                self.assertEqual(sorted(t["name"] for t in o4),
                                 ["alpha_lookup", "beta_report", "exec_command", "goals.get_goal",
                                  "goals.update_goal", "tool_search"])
                self.assertEqual(n4["goals.update_goal"], ("goals", "update_goal", "function"))

                # Grammar sees the full set including discovered schemas.
                spec = grammar_spec(True, o4, "auto", base_tools, None)
                self.assertIn("alpha_lookup", {t["function"]["name"] for t in spec["tools"]})
                self.assertIn("goals.update_goal", {t["function"]["name"] for t in spec["tools"]})

                # tool_choice="none" also preserves the leading prefix.
                p4_none, _, o4_none, _ = render(turn4, choice="none")
                self.assertIsNone(o4_none)
                self.assertTrue(p4_none.startswith(p1_anchor))
                self.assertIn("Do not call tools", p4_none)

    def test_allowed_tool_choice_preserves_deferred_split(self):
        req = {"tools": [TS_DECL, fn("exec_command")], "input": [TSO1]}
        tools, names, _ = request_tools(req)
        self.assertIsInstance(tools, ToolsWithDeferred)
        choice = {"type": "allowed_tools", "mode": "auto", "tools": [
            {"type": "function", "name": "exec_command"},
            {"type": "function", "namespace": "goals", "name": "update_goal"},
        ]}
        filtered, mode = allowed_tool_choice(choice, tools, names)
        self.assertEqual(mode, "auto")
        self.assertIsInstance(filtered, ToolsWithDeferred)
        self.assertEqual([t["name"] for t in filtered.eager], ["exec_command"])
        self.assertEqual(sorted(t["name"] for t in filtered), ["exec_command", "goals.update_goal"])

    def test_top_level_defer_loading_stays_out_of_prefix_and_expands_references(self):
        deferred_fn = {**fn("secret_tool", "Secret action.",
                            {"type": "object", "properties": {"k": {"type": "string"}}}), "defer_loading": True}
        deferred_ns = {**GOALS_NS, "defer_loading": True}
        req = {"tools": [TS_DECL, deferred_fn, deferred_ns], "input": [
            {"type": "tool_search_call", "call_id": "ts_r", "execution": "client", "arguments": {"query": "secret"}},
            tso("ts_r", [{"type": "tool_reference", "tool_name": "secret_tool"},
                         {"type": "tool_reference", "tool_name": "goals.update_goal"}]),
        ]}
        tools, names, _ = request_tools(req)
        self.assertIsInstance(tools, ToolsWithDeferred)
        self.assertEqual([t["name"] for t in tools.eager], ["tool_search"])
        self.assertEqual(sorted(t["name"] for t in tools),
                         ["goals.get_goal", "goals.update_goal", "secret_tool", "tool_search"])
        self.assertEqual(names["goals.update_goal"], ("goals", "update_goal", "function"))
        msgs = input_messages(req)
        expanded = json.loads(msgs[-1]["content"])
        self.assertEqual([t["name"] for t in expanded], ["secret_tool", "goals.update_goal"])
        self.assertIn("k", expanded[0]["parameters"]["properties"])

    def test_additional_tools_defer_loading_expands_references_and_respects_empty_tools(self):
        deferred_ns = {**GOALS_NS, "defer_loading": True}
        extra_item = {"type": "additional_tools", "tools": [TS_DECL, deferred_ns]}
        call_item = {"type": "tool_search_call", "call_id": "ts_r", "execution": "client",
                     "arguments": {"query": "goal"}}
        ref_tso = tso("ts_r", [{"type": "tool_reference", "tool_name": "goals.update_goal"}])

        # Responses Lite: omitted top-level `tools` reads declarations from `additional_tools` (deduped)
        lite_req = {"instructions": "Be concise.", "input": [
            extra_item, extra_item,
            {"type": "message", "role": "user", "content": "Update my goal."},
            call_item, ref_tso,
        ]}
        tools, names, _ = request_tools(lite_req)
        self.assertIsInstance(tools, ToolsWithDeferred)
        self.assertEqual([t["name"] for t in tools.eager], ["tool_search"])
        self.assertEqual(sorted(t["name"] for t in tools),
                         ["goals.get_goal", "goals.update_goal", "tool_search"])
        self.assertEqual(names["goals.update_goal"], ("goals", "update_goal", "function"))

        msgs = input_messages(lite_req)
        expanded = json.loads(msgs[-1]["content"])
        self.assertEqual([t["name"] for t in expanded], ["goals.update_goal"])
        self.assertIn("Update the goal.", expanded[0]["description"])

        # Multi-dialect rendering: description appears once in the history (not in the leading prefix).
        for dialect, source in ((DeepSeek41(), ""), (Qwen4(), ""), (MuseGlimmer(), GLIMMER_TEMPLATE)):
            with self.subTest(dialect=dialect.name):
                tok = ByteTokenizer()
                svc = Service(MockEngine(tok, "ok"), tok, dialect.template(source), dialect=dialect)
                d_msgs = input_messages(lite_req, dialect.late_system)
                prompt_text = svc.render_text(d_msgs, tools, {"current_date": "2026-01-02"})[0]
                anchor = prompt_text[:prompt_text.index("Update my goal.") + len("Update my goal.")]
                self.assertNotIn("Update the goal.", anchor)
                self.assertEqual(prompt_text.count("Update the goal."), 1)
                self.assertGreater(prompt_text.index("Update the goal."), len(anchor))

        # Explicit top-level `tools: []` suppresses `additional_tools` in both request_tools and _deferred_index.
        suppressed = {"tools": [], "input": [extra_item, call_item, ref_tso]}
        s_tools, s_names, _ = request_tools(suppressed)
        self.assertIsNone(s_tools)
        self.assertEqual(s_names, {})
        s_msgs = input_messages(suppressed)
        self.assertEqual(json.loads(s_msgs[-1]["content"]),
                         [{"type": "tool_reference", "tool_name": "goals.update_goal"}])

    def test_declared_deferred_custom_tool_expands_reference(self):
        notes_ns = {
            "type": "namespace", "name": "notes", "description": "Plain notes.", "defer_loading": True,
            "tools": [{"type": "custom", "name": "write", "description": "Append a plain note.",
                       "format": {"type": "grammar", "syntax": "lark", "definition": 'start: /[a-z]+/'}}],
        }
        top_custom = {"type": "custom", "name": "scratchpad", "description": "Raw scratchpad.", "defer_loading": True}
        call_item = {"type": "tool_search_call", "call_id": "ts_c", "execution": "client",
                     "arguments": {"query": "notes"}}
        ref_tso = tso("ts_c", [{"type": "tool_reference", "tool_name": "notes.write"},
                               {"type": "tool_reference", "tool_name": "scratchpad"}])
        req = {"instructions": "Be concise.", "tools": [TS_DECL, notes_ns, top_custom], "input": [
            {"type": "message", "role": "user", "content": "Save a note."},
            call_item, ref_tso,
        ]}
        tools, names, _ = request_tools(req)
        self.assertIsInstance(tools, ToolsWithDeferred)
        self.assertEqual([t["name"] for t in tools.eager], ["tool_search"])
        self.assertEqual(names["notes.write"], ("notes", "write", "custom"))
        self.assertEqual(names["scratchpad"], (None, "scratchpad", "custom"))

        msgs = input_messages(req)
        expanded = json.loads(msgs[-1]["content"])
        self.assertEqual([t["name"] for t in expanded], ["notes.write", "scratchpad"])
        self.assertIn("Append a plain note.", expanded[0]["description"])
        self.assertIn("lark grammar", expanded[0]["description"])
        self.assertEqual(expanded[0]["parameters"],
                         {"type": "object",
                          "properties": {"input": {"type": "string", "description": "the raw input"}},
                          "required": ["input"]})
        self.assertEqual(expanded[1]["description"], "Raw scratchpad.")

        for dialect, source in ((DeepSeek41(), ""), (Qwen4(), ""), (MuseGlimmer(), GLIMMER_TEMPLATE)):
            with self.subTest(dialect=dialect.name):
                tok = ByteTokenizer()
                svc = Service(MockEngine(tok, "ok"), tok, dialect.template(source), dialect=dialect)
                d_msgs = input_messages(req, dialect.late_system)
                prompt_text = svc.render_text(d_msgs, tools, {"current_date": "2026-01-02"})[0]
                anchor = prompt_text[:prompt_text.index("Save a note.") + len("Save a note.")]
                self.assertNotIn("Append a plain note.", anchor)
                self.assertEqual(prompt_text.count("Append a plain note."), 1)
                self.assertGreater(prompt_text.index("Append a plain note."), len(anchor))

    def test_search_output_expansion_respects_byte_limit(self):
        req = {"tools": [TS_DECL], "input": [TSO1]}
        size = len(input_messages(req)[-1]["content"].encode())
        with patch("serve.api.responses.MAX_TOOL_REFERENCE_BYTES", size):
            input_messages(req)
            with self.assertRaisesRegex(ResponsesError, "64 MiB"):
                input_messages({"tools": [TS_DECL], "input": [TSO1, tso("ts2", [GOALS_NS])]})

    def test_repeated_references_stop_expanding_at_the_byte_limit(self):
        tool = {**fn("lookup", "café"), "defer_loading": True}
        ref = {"type": "tool_reference", "tool_name": "lookup"}
        req = {"tools": [TS_DECL, tool], "input": [tso("s", [ref])]}
        size = len(input_messages(req)[-1]["content"].encode())

        class References(list):
            def __iter__(self):
                yield from super().__iter__()
                raise AssertionError("read past the expansion limit")

        ns = {"type": "namespace", "name": "ns", "tools": References([ref, ref])}
        with patch("serve.api.responses.MAX_TOOL_REFERENCE_BYTES", size - 1):
            with self.assertRaisesRegex(ResponsesError, "64 MiB"):
                input_messages(req)
        for entries in (References([ref, ref]), [ns]):
            with self.subTest(namespace=entries[0]["type"] == "namespace"), patch(
                    "serve.api.responses.MAX_TOOL_REFERENCE_BYTES", size):
                with self.assertRaisesRegex(ResponsesError, "64 MiB"):
                    input_messages({**req, "input": [tso("s", entries)]})


if __name__ == "__main__":
    unittest.main()
