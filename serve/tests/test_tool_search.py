"""Codex's hosted tool_search: the declaration reaches the model as a plain function tool."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.api.responses import request_tools  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
