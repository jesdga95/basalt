"""Messages API tool search: deferred schemas belong to the result that loads them."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from serve.api.grammar import grammar_spec
from serve.engine.mock import MockEngine
from serve.frontend import anthropic_to_messages, forced_call
from serve.models.museglimmer import MuseGlimmer
from serve.models.qwen4 import Qwen4
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = (Path(__file__).parent / "fixtures" / "museglimmer_chat_template.jinja").read_text(encoding="utf-8")
EAGER = [{"name": "Read", "defer_loading": False}, {"name": "ToolSearch"}]
DEFERRED = [{"name": "TaskCreate", "description": "Create a task", "defer_loading": True,
             "input_schema": {"type": "object", "properties": {"title": {"type": "string"}}}},
            {"name": "TaskUpdate", "description": "Update a task", "defer_loading": True}]
USER = [{"role": "user", "content": "Add a task and start it."}]


def result(parts):
    return USER + [{"role": "assistant", "content": [
        {"type": "tool_use", "id": "c1", "name": "ToolSearch", "input": {"query": "tasks"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": parts}]}]


def ref(name):
    return {"type": "tool_reference", "tool_name": name}


class DeferredTools(unittest.TestCase):
    def test_search_keeps_the_prompt_prefix_and_adds_the_schemas_at_the_result(self):
        first = EAGER + [{"name": "DeferredToolPlaceholder", "defer_loading": True}]
        history = result([ref("TaskUpdate"), ref("TaskCreate")])
        for dialect, source in ((MuseGlimmer(), TEMPLATE), (Qwen4(), "")):
            with self.subTest(dialect=dialect.name):
                tok = ByteTokenizer()
                svc = Service(MockEngine(tok, "ok"), tok, dialect.template(source), dialect=dialect)

                def render(messages, tools, choice=None):
                    m, t, kw = anthropic_to_messages({"messages": messages, "tools": tools})
                    prompt_tools, _, _ = svc.chat_tools(choice, t)
                    return svc.render_text(m, prompt_tools, dict(kw, current_date="2026-01-02"))[0]

                before = render(USER, EAGER)
                self.assertEqual(render(USER, first), before)
                self.assertEqual(render(USER, DEFERRED), render(USER, []))
                after = render(history, first[::-1] + DEFERRED)
                self.assertTrue(after.startswith(before))
                self.assertIn("ToolSearch", before)
                self.assertNotIn("DeferredToolPlaceholder", after)
                self.assertLess(after.index("tasks"), after.index("Update a task"))
                self.assertLess(after.index("Update a task"), after.index("Create a task"))
                self.assertEqual(after.count("Create a task"), 1)
                self.assertIn('"title"', after)

                none = {"type": "none"}
                self.assertEqual(render(USER, DEFERRED, none), render(USER, []))
                final = render(history, first[::-1] + DEFERRED, none)
                self.assertTrue(final.startswith(before))
                self.assertEqual(final.count("Create a task"), 1)
                self.assertLess(final.index("Create a task"), final.index("Do not call tools"))

    def test_references_only_expand_deferred_names_and_keep_surrounding_parts(self):
        parts = [{"type": "text", "text": "before"}, ref("Read"), ref("missing"), ref([]), ref("TaskCreate"),
                 {"type": "image", "source": {"type": "url", "url": "https://example.org/a.png"}},
                 ref("TaskUpdate"), {"type": "text", "text": "after"}]
        messages, tools, _ = anthropic_to_messages({"messages": result(parts), "tools": EAGER + DEFERRED})
        content = messages[-1]["content"]
        self.assertEqual([p["type"] for p in content], ["text", "text", "image", "text", "text"])
        self.assertEqual((content[0], content[-1]), (parts[0], parts[-1]))
        self.assertEqual(json.loads(content[1]["text"]), [tools[2]])
        self.assertEqual(json.loads(content[3]["text"]), [tools[3]])

    def test_document_does_not_absorb_adjacent_tool_definitions(self):
        doc = {"type": "document", "title": "deck", "source": {"type": "content", "content": [
            {"type": "text", "text": "slide one"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}]}}
        messages, tools, _ = anthropic_to_messages({
            "messages": result([ref("TaskCreate"), doc, ref("TaskUpdate")]), "tools": DEFERRED})
        content = messages[-1]["content"]
        self.assertEqual(json.loads(content[0]["text"]), [tools[0]])
        self.assertEqual(json.loads(content[-1]["text"]), [tools[1]])
        self.assertEqual([p["source"] for p in content if p["type"] == "image"], ["data:image/png;base64,AA=="])

    def test_search_expands_only_the_current_requests_definitions(self):
        history = result([ref("TaskUpdate"), ref("TaskCreate")])
        req = {"messages": history, "tools": EAGER + DEFERRED}
        messages, tools, _ = anthropic_to_messages(req)
        self.assertEqual(json.loads(messages[-1]["content"]), [tools[3], tools[2]])
        self.assertEqual(anthropic_to_messages(dict(req, tools=EAGER))[0][-1]["content"], "")
        self.assertEqual(anthropic_to_messages(req)[0], messages)

    def test_deferred_tool_still_has_a_schema_and_can_be_forced(self):
        msgs, tools, _ = anthropic_to_messages({"messages": result(ref("TaskCreate")), "tools": DEFERRED})
        self.assertEqual(json.loads(msgs[-1]["content"]), [tools[0]])
        choice = {"type": "tool", "name": "TaskCreate"}
        self.assertIs(forced_call(choice, tools)[0], tools)
        spec = grammar_spec(True, tools, choice, DEFERRED, None)
        self.assertEqual(spec["tools"][0]["function"]["parameters"]["properties"],
                         DEFERRED[0]["input_schema"]["properties"])

    def test_deferred_strict_tool_keeps_prefix_and_suppresses_additional_properties(self):
        strict_deferred = [{**DEFERRED[0], "strict": True}]
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, Qwen4().template(""), dialect=Qwen4())
        m_eager, t_eager, kw_eager = anthropic_to_messages({"messages": USER, "tools": EAGER})
        m_both, t_both, kw_both = anthropic_to_messages({"messages": USER, "tools": EAGER + strict_deferred})
        self.assertEqual(svc.render_text(m_both, svc.chat_tools(None, t_both)[0], kw_both)[0],
                         svc.render_text(m_eager, svc.chat_tools(None, t_eager)[0], kw_eager)[0])
        msgs, tools, _ = anthropic_to_messages({"messages": result(ref("TaskCreate")), "tools": EAGER + strict_deferred})
        self.assertEqual(json.loads(msgs[-1]["content"]), [tools[2]])
        self.assertTrue(tools[2]["strict"])
        spec = grammar_spec(False, tools, {"type": "tool", "name": "TaskCreate"}, EAGER + strict_deferred, None)
        by_name = {t["function"]["name"]: t["function"] for t in spec["tools"]}
        self.assertEqual(by_name["TaskCreate"], tools[2])
        self.assertNotIn("additionalProperties", by_name["TaskCreate"]["parameters"])

    def test_repeated_references_share_one_expansion_limit_across_results(self):
        history = result([ref("TaskCreate")])
        req = {"messages": history, "tools": DEFERRED}
        size = len(anthropic_to_messages(req)[0][-1]["content"].encode())
        with patch("serve.frontend.MAX_TOOL_REFERENCE_BYTES", size):
            anthropic_to_messages(req)
            with self.assertRaisesRegex(ValueError, "tool_reference"):
                anthropic_to_messages(dict(req, messages=history + history[1:]))
