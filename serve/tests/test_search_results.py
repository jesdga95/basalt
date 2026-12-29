"""Anthropic `search_result` blocks: their text reaches the prompt under its source and title, in a user turn and in a tool
result."""
from __future__ import annotations

import unittest

from serve.frontend import anthropic_to_messages
from serve.tests import test_documents


def search_result(*texts, title="Setup guide", source="https://example.com/setup") -> dict:
    return {"type": "search_result", "source": source, "title": title,
            "content": [{"type": "text", "text": t} for t in texts], "citations": {"enabled": True}}


class SearchResults(unittest.TestCase):
    FRAMED = '<search_result source="https://example.com/setup" title="Setup guide">\nThe port is 9473.\n</search_result>'

    def test_in_a_tool_result(self):
        messages, _, _ = anthropic_to_messages({"messages": [
            {"role": "user", "content": "Which port?"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "search", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
                search_result("The port is 9473."), search_result("Six.", title="Workers", source="kb/workers")]}]}]})
        self.assertEqual(messages[2]["content"], self.FRAMED + "\n\n\n\n"
                         '<search_result source="kb/workers" title="Workers">\nSix.\n</search_result>')

    def test_beside_deferred_tools(self):
        messages, _, _ = anthropic_to_messages({
            "tools": [{"name": "read", "input_schema": {"type": "object"}, "defer_loading": True}],
            "messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [search_result("The port is 9473.")]}]}]})
        self.assertEqual(messages[0]["content"], self.FRAMED)

    def test_in_a_user_turn(self):
        messages, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [
            search_result("The port is 9473."), {"type": "text", "text": "Which port?"}]}]})
        self.assertEqual(messages[0]["content"], self.FRAMED + "\n\nWhich port?")

    def test_text_blocks_stay_apart(self):
        messages, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [
            search_result("The port is 9473.", "It is fixed.")]}]})
        self.assertIn("The port is 9473.\nIt is fixed.\n</search_result>", messages[0]["content"])

    def test_source_and_title_stay_on_the_opening_line(self):
        messages, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [
            search_result("x", title='a "b"\nc', source="d\ne")]}]})
        self.assertEqual(messages[0]["content"], '<search_result source="d e" title="a \'b\' c">\nx\n</search_result>')

    def test_malformed(self):
        good = search_result("x")
        for bad, says in (({"source": None}, "source"), ({"title": 3}, "title"), ({"content": None}, "content"),
                          ({"content": "x"}, "content"), ({"content": [{"type": "image"}]}, "text blocks"),
                          ({"content": [{"type": "text", "text": 1}]}, "text blocks")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, says):
                anthropic_to_messages({"messages": [{"role": "user", "content": [{**good, **bad}]}]})


class OverHttp(unittest.TestCase):
    post = test_documents.OverHttp.post

    def test_search_results_reach_the_prompt_and_the_count(self):
        def body(*texts):
            return {"max_tokens": 16, "thinking": {"type": "disabled"}, "messages": [
                {"role": "user", "content": "Which port?"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "search", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                              "content": [search_result(*texts)]}]}]}
        status, reply, prompt = self.post("/v1/messages", body("The port is 9473."))
        self.assertEqual(status, 200, reply)
        self.assertIn("The port is 9473.", prompt)
        counts = [self.post("/v1/messages/count_tokens", body(text))[1]["input_tokens"] for text in ("a", "a" * 101)]
        self.assertEqual(counts[1] - counts[0], 100)
        status, reply, _ = self.post("/v1/messages", {"max_tokens": 16, "messages": [{"role": "user", "content": [
            {"type": "search_result", "source": "s", "title": "t"}]}]})
        self.assertEqual(status, 400, reply)
        self.assertIn("search_result", reply["error"]["message"])

    def test_parallel_search_results_have_the_same_prompt_and_count_in_either_order(self):
        calls = [{"type": "tool_use", "name": "search", "id": k, "input": {}} for k in ("a", "b")]
        first = {"type": "tool_result", "tool_use_id": "a", "content": [search_result("Café", title="First")]}
        second = {"type": "tool_result", "tool_use_id": "b", "is_error": True,
                  "content": [search_result("Partial answer", title="Second")]}
        prompts = []
        for results in ([first, second], [second, first]):
            body = {"max_tokens": 16, "thinking": {"type": "disabled"}, "messages": [
                {"role": "user", "content": "Compare."}, {"role": "assistant", "content": calls},
                {"role": "user", "content": results}]}
            status, reply, prompt = self.post("/v1/messages", body)
            self.assertEqual(status, 200, reply)
            status, counts, _ = self.post("/v1/messages/count_tokens", body)
            self.assertEqual(status, 200, counts)
            self.assertEqual(counts["input_tokens"], reply["usage"]["input_tokens"])
            prompts.append(prompt)
        self.assertEqual(prompts[0], prompts[1])
        self.assertLess(prompts[0].index("Café"), prompts[0].index("[tool error]"))
        self.assertLess(prompts[0].index("[tool error]"), prompts[0].index("Partial answer"))
