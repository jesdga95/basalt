"""The `grammar` key of the engine request and the `grammar` server option, against the mock engine."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.api.grammar import engine_key, grammar_spec  # noqa: E402
from serve.config import GRAMMAR_DEFAULT, build_parser, grammar_words  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FN = {"name": "get_weather", "description": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
TOOL = {"type": "function", "function": FN}
TOOL_ADDITIONAL = {"type": "function", "function": {**FN, "parameters": {**FN["parameters"], "additionalProperties": True}}}
STRICT_TOOL = {"type": "function", "function": {**FN, "strict": True}}
SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}}


class Fixture:
    grammar = False

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "</think>\n\n{\"a\": 1}", max_context=4096)
        cls.svc = Service(cls.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), grammar=cls.grammar)
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def sent(self, path, body):
        """The grammar value the engine received for one request (None: no key)."""
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
        return self.engine.requests[-1][1].get("_grammar")

    def refused(self, path, body):
        """(status, error body) of a request the server answers with an HTTP error."""
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=30)
        return cm.exception.code, json.loads(cm.exception.read())["error"]

    def chat(self, **extra):
        return self.sent("/v1/chat/completions", {"model": "basalt", "messages": [{"role": "user", "content": "hi"}], **extra})

    def json_schema(self, **spec):
        return {"type": "json_schema", "json_schema": {"name": "s", "schema": SCHEMA, **spec}}


class GrammarOff(Fixture, unittest.TestCase):
    def test_default_is_the_named_constant(self):
        self.assertEqual(build_parser().get_default("grammar"), GRAMMAR_DEFAULT)
        self.assertTrue(GRAMMAR_DEFAULT)

    def test_no_key_without_strict(self):
        self.assertIsNone(self.chat(tools=[TOOL]))
        self.assertIsNone(self.chat(response_format={"type": "text"}))

    def test_chat_json_format_is_refused(self):
        msgs = [{"role": "user", "content": "hi"}]
        for fmt in (self.json_schema(), {"type": "json_object"}):
            code, err = self.refused("/v1/chat/completions", {"model": "basalt", "messages": msgs, "response_format": fmt})
            self.assertEqual(code, 400)
            self.assertEqual(err["type"], "invalid_request_error")
            self.assertIn("need grammar enabled", err["message"])

    def test_responses_json_format_is_refused(self):
        for fmt in ({"type": "json_schema", "name": "s", "schema": SCHEMA}, {"type": "json_object"}):
            code, err = self.refused("/v1/responses", {"model": "basalt", "input": "hi", "text": {"format": fmt}})
            self.assertEqual(code, 400)
            self.assertEqual(err["param"], "text.format")
            self.assertIn("text.format json_schema and json_object (structured output) need grammar enabled", err["message"])

    def test_anthropic_json_format_is_refused(self):
        code, err = self.refused("/v1/messages", {"model": "basalt", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}],
                                                  "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}}})
        self.assertEqual(code, 400)
        self.assertEqual(err["type"], "invalid_request_error")
        self.assertIn("output_config.format json_schema", err["message"])
        self.assertIn("need grammar enabled", err["message"])

    def test_anthropic_output_format_is_refused(self):
        code, _ = self.refused("/v1/messages", {"model": "basalt", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}],
                                                "output_format": {"type": "json_schema", "schema": SCHEMA}})
        self.assertEqual(code, 400)

    def test_responses_text_format_is_allowed(self):
        self.assertIsNone(self.sent("/v1/responses", {"model": "basalt", "input": "hi", "text": {"format": {"type": "text"}}}))

    def test_strict_json_schema(self):
        self.assertEqual(self.chat(response_format=self.json_schema(strict=True)),
                         {"kind": "json_schema", "schema": SCHEMA})

    def test_strict_tool(self):
        g = self.chat(tools=[STRICT_TOOL], tool_choice="required")
        self.assertEqual(g, {"kind": "tools", "tools": [STRICT_TOOL], "tool_choice": "required"})

    def test_anthropic_strict_tool(self):
        g = self.sent("/v1/messages", {"model": "basalt", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}],
                                       "tools": [{"name": "get_weather", "strict": True,
                                                  "input_schema": FN["parameters"]}]})
        self.assertEqual(g["kind"], "tools")
        self.assertEqual(g["tools"][0]["function"],
                         {"name": "get_weather", "description": "", "parameters": FN["parameters"], "strict": True})

    def test_anthropic_tools_without_strict(self):
        self.assertIsNone(self.sent("/v1/messages", {"model": "basalt", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}],
                                                     "tools": [{"name": "t", "input_schema": {"type": "object"}}]}))

    def test_responses_strict_tool(self):
        g = self.sent("/v1/responses", {"model": "basalt", "input": "hi", "tools": [{"type": "function", "name": "get_weather", "strict": True,
                                                                   "parameters": FN["parameters"]}]})
        self.assertEqual(g["kind"], "tools")
        self.assertEqual(g["tools"][0]["function"],
                         {"name": "get_weather", "description": "", "parameters": FN["parameters"], "strict": True})

    def test_responses_additional_and_discovered_strict_tools_enable_grammar(self):
        strict_fn = {"type": "function", "name": "get_weather", "description": "weather", "strict": True,
                     "parameters": FN["parameters"]}
        g = self.sent("/v1/responses", {
            "model": "basalt",
            "input": [{"type": "additional_tools", "tools": [strict_fn]}, {"role": "user", "content": "hi"}],
        })
        self.assertEqual(g, {"kind": "tools", "tools": [STRICT_TOOL], "tool_choice": "auto"})

        g2 = self.sent("/v1/responses", {
            "model": "basalt",
            "tools": [{"type": "tool_search", "execution": "client"}],
            "input": [
                {"role": "user", "content": "hi"},
                {"type": "tool_search_call", "call_id": "s1", "arguments": {"query": "weather"}},
                {"type": "tool_search_output", "call_id": "s1", "tools": [
                    {"type": "namespace", "name": "wx", "tools": [strict_fn]},
                ]},
            ],
        })
        self.assertIsNotNone(g2)
        by_name = {t["function"]["name"]: t["function"] for t in g2["tools"]}
        self.assertEqual(by_name["wx.get_weather"],
                         {"name": "wx.get_weather", "description": "weather", "parameters": FN["parameters"], "strict": True})
        self.assertTrue(by_name["tool_search"]["parameters"].get("additionalProperties"))

    def test_chat_tools_guards_forced_opening_for_normalized_strict_tool(self):
        from serve.models.glm5next import CALL, KEY, Glm5Next
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"),
                      grammar=False, dialect=Glm5Next())
        req_fn = {**FN, "parameters": {**FN["parameters"], "required": ["city"]}}
        choice = {"type": "function", "name": "get_weather"}
        _, _, unguarded = svc.chat_tools(choice, [req_fn], None)
        _, _, guarded = svc.chat_tools(choice, [{**req_fn, "strict": True}], None)
        self.assertEqual(unguarded, CALL + "get_weather" + KEY)
        self.assertEqual(guarded, CALL + "get_weather")

    def test_chat_outer_strict_tool_keeps_parameters_closed(self):
        inner = dict(FN)
        _, normalized, _ = openai_to_messages({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "strict": True, "function": inner}],
        })
        self.assertNotIn("strict", inner)
        self.assertEqual(normalized, [{**FN, "strict": True}])
        g = self.chat(tools=[{"type": "function", "strict": True, "function": inner}])
        self.assertEqual(g, {"kind": "tools", "tools": [STRICT_TOOL], "tool_choice": "auto"})
        explicit_false = {"type": "function", "strict": True, "function": {**FN, "strict": False}}
        g2 = self.chat(tools=[explicit_false])
        self.assertTrue(g2["tools"][0]["function"]["parameters"].get("additionalProperties"))

    def test_strict_json_format_with_plain_tools(self):
        g = self.chat(tools=[TOOL], response_format=self.json_schema(strict=True))
        self.assertEqual(g, {"kind": "json_schema", "schema": SCHEMA, "tools": [TOOL_ADDITIONAL]})

    def test_responses_strict_schema(self):
        g = self.sent("/v1/responses", {"model": "basalt", "input": "hi", "text": {"format": {"type": "json_schema", "name": "s",
                                                                            "schema": SCHEMA, "strict": True}}})
        self.assertEqual(g, {"kind": "json_schema", "schema": SCHEMA})


class GrammarOn(Fixture, unittest.TestCase):
    grammar = True

    def test_tools(self):
        g = self.chat(tools=[TOOL])
        self.assertEqual(g, {"kind": "tools", "tools": [TOOL_ADDITIONAL], "tool_choice": "auto"})

    def test_tools_strict_keeps_closed(self):
        g = self.chat(tools=[STRICT_TOOL])
        self.assertEqual(g, {"kind": "tools", "tools": [STRICT_TOOL], "tool_choice": "auto"})

    def test_tools_with_existing_additional_properties_kept(self):
        closed = {"type": "function", "function": {**FN, "parameters": {**FN["parameters"], "additionalProperties": False}}}
        g = self.chat(tools=[closed])
        self.assertEqual(g["tools"], [closed])

    def test_tool_choice_none_offers_no_tools(self):
        self.assertIsNone(self.chat(tools=[TOOL], tool_choice="none"))

    def test_json_object(self):
        self.assertEqual(self.chat(response_format={"type": "json_object"}), {"kind": "json_object"})

    def test_json_schema(self):
        self.assertEqual(self.chat(response_format=self.json_schema()), {"kind": "json_schema", "schema": SCHEMA})

    def test_plain_chat_has_no_key(self):
        self.assertIsNone(self.chat())
        self.assertIsNone(self.chat(response_format={"type": "text"}))

    def test_anthropic_tools(self):
        g = self.sent("/v1/messages", {"model": "basalt", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}],
                                        "tools": [{"name": "get_weather", "description": "weather",
                                                   "input_schema": FN["parameters"]}], "tool_choice": {"type": "any"}})
        self.assertEqual(g, {"kind": "tools", "tools": [TOOL_ADDITIONAL], "tool_choice": {"type": "any"}})

    def test_anthropic_strict_tools_keep_parameters_closed(self):
        g = self.sent("/v1/messages", self.anthropic(tools=[
            {"name": "strict_eager", "description": "eager", "strict": True, "input_schema": FN["parameters"]},
            {"name": "strict_deferred", "description": "later", "strict": True, "defer_loading": True,
             "input_schema": FN["parameters"]},
            {"name": "loose_tool", "description": "loose", "strict": False, "input_schema": FN["parameters"]},
        ]))
        by_name = {t["function"]["name"]: t["function"] for t in g["tools"]}
        self.assertEqual(by_name["strict_eager"],
                         {"name": "strict_eager", "description": "eager", "parameters": FN["parameters"], "strict": True})
        self.assertEqual(by_name["strict_deferred"],
                         {"name": "strict_deferred", "description": "later", "parameters": FN["parameters"], "strict": True})
        self.assertNotIn("strict", by_name["loose_tool"])
        self.assertTrue(by_name["loose_tool"]["parameters"].get("additionalProperties"))

    def test_responses_tools(self):
        g = self.sent("/v1/responses", {"model": "basalt", "input": "hi", "tools": [{"type": "function", "name": "get_weather",
                                                                   "description": "weather",
                                                                   "parameters": FN["parameters"]}]})
        self.assertEqual(g["kind"], "tools")
        self.assertEqual(g["tools"], [TOOL_ADDITIONAL])

    def test_responses_strict_tools_keep_parameters_closed(self):
        g = self.sent("/v1/responses", {
            "model": "basalt",
            "input": "hi",
            "tools": [
                {"type": "function", "name": "strict_top", "description": "top", "strict": True,
                 "parameters": FN["parameters"]},
                {"type": "function", "name": "loose_top", "description": "loose", "strict": False,
                 "parameters": FN["parameters"]},
                {"type": "namespace", "name": "crm", "description": "CRM", "tools": [
                    {"type": "function", "name": "strict_ns", "description": "ns", "strict": True,
                     "parameters": FN["parameters"]},
                    {"type": "function", "name": "loose_ns", "description": "ns",
                     "parameters": FN["parameters"]},
                ]},
            ],
        })
        by_name = {t["function"]["name"]: t["function"] for t in g["tools"]}
        self.assertEqual(by_name["strict_top"],
                         {"name": "strict_top", "description": "top", "parameters": FN["parameters"], "strict": True})
        self.assertEqual(by_name["crm.strict_ns"],
                         {"name": "crm.strict_ns", "description": "CRM\n\nns", "parameters": FN["parameters"], "strict": True})
        self.assertNotIn("strict", by_name["loose_top"])
        self.assertTrue(by_name["loose_top"]["parameters"].get("additionalProperties"))
        self.assertNotIn("strict", by_name["crm.loose_ns"])
        self.assertTrue(by_name["crm.loose_ns"]["parameters"].get("additionalProperties"))

    def test_responses_strict_empty_and_omitted_parameters(self):
        g = self.sent("/v1/responses", {
            "model": "basalt",
            "input": "hi",
            "tools": [
                {"type": "function", "name": "strict_omitted", "strict": True},
                {"type": "function", "name": "strict_null", "strict": True, "parameters": None},
                {"type": "function", "name": "strict_empty", "strict": True, "parameters": {}},
                {"type": "function", "name": "loose_empty", "parameters": {}},
            ],
        })
        by_name = {t["function"]["name"]: t["function"] for t in g["tools"]}
        self.assertEqual(by_name["strict_omitted"]["parameters"], {"type": "object", "properties": {}})
        self.assertEqual(by_name["strict_null"]["parameters"], {"type": "object", "properties": {}})
        self.assertEqual(by_name["strict_empty"]["parameters"], {})
        self.assertEqual(by_name["loose_empty"]["parameters"],
                         {"type": "object", "properties": {}, "additionalProperties": True})

    def test_responses_json_object(self):
        self.assertEqual(self.sent("/v1/responses", {"model": "basalt", "input": "hi", "text": {"format": {"type": "json_object"}}}),
                         {"kind": "json_object"})

    def anthropic(self, **extra):
        return {"model": "basalt", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}], **extra}

    def test_anthropic_json_schema(self):
        want = {"kind": "json_schema", "schema": SCHEMA}
        fmt = {"type": "json_schema", "schema": SCHEMA}
        for stream in (False, True):
            self.assertEqual(self.sent("/v1/messages", self.anthropic(stream=stream, output_config={"format": fmt})), want)
        self.assertEqual(self.sent("/v1/messages", self.anthropic(output_config={"effort": "low", "format": fmt})), want)

    def test_anthropic_output_format_alias(self):
        fmt = {"type": "json_schema", "schema": SCHEMA}
        self.assertEqual(self.sent("/v1/messages", self.anthropic(output_format=fmt)), {"kind": "json_schema", "schema": SCHEMA})

    def test_anthropic_plain_has_no_key(self):
        self.assertIsNone(self.sent("/v1/messages", self.anthropic()))
        self.assertIsNone(self.sent("/v1/messages", self.anthropic(stream=True, output_config={"effort": "low"})))

    def test_anthropic_bad_format(self):
        for body in ({"output_config": {"format": {"type": "json_schema"}}},
                     {"output_config": {"format": {"type": "text"}}},
                     {"output_format": {"type": "json_schema", "schema": {"type": "string"}}}):
            code, err = self.refused("/v1/messages", self.anthropic(**body))
            self.assertEqual((code, err["type"]), (400, "invalid_request_error"))


    def test_json_format_with_tools(self):
        want = {"kind": "json_schema", "schema": SCHEMA, "tools": [TOOL_ADDITIONAL]}
        self.assertEqual(self.chat(tools=[TOOL], response_format=self.json_schema()), want)
        self.assertEqual(self.chat(tools=[TOOL], tool_choice="auto", response_format={"type": "json_object"}),
                         {"kind": "json_object", "tools": [TOOL_ADDITIONAL]})
        self.assertEqual(self.sent("/v1/responses", {"model": "basalt", "input": "hi", "tools": [
            {"type": "function", **FN}], "text": {"format": {"type": "json_schema", "name": "s", "schema": SCHEMA,
                                                             "strict": True}}}), want)
        self.assertEqual(self.sent("/v1/messages", self.anthropic(
            tools=[{"name": "get_weather", "description": "weather", "input_schema": FN["parameters"]}],
            tool_choice={"type": "auto"}, output_config={"format": {"type": "json_schema", "schema": SCHEMA}})), want)

    def test_json_format_with_a_forced_call_is_the_call(self):
        g = self.chat(tools=[TOOL], tool_choice="required", response_format=self.json_schema())
        self.assertEqual(g, {"kind": "tools", "tools": [TOOL_ADDITIONAL], "tool_choice": "required"})

    def test_json_format_with_tool_choice_none_is_the_format(self):
        g = self.chat(tools=[TOOL], tool_choice="none", response_format=self.json_schema())
        self.assertEqual(g, {"kind": "json_schema", "schema": SCHEMA})

    def test_responses_json_answer_with_tools(self):
        req = urllib.request.Request(self.base + "/v1/responses", data=json.dumps(
            {"model": "basalt", "input": "hi", "tools": [{"type": "function", **FN}],
             "text": {"format": {"type": "json_schema", "name": "s", "schema": SCHEMA, "strict": True}}}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            out = json.loads(r.read())["output"]
        self.assertEqual([o["type"] for o in out if o["type"] != "reasoning"], ["message"])
        self.assertEqual(json.loads(out[-1]["content"][0]["text"]), {"a": 1})

    def test_responses_namespaced_tool_choice_flattens_for_grammar(self):
        g = self.sent("/v1/responses", {
            "model": "basalt",
            "input": "hi",
            "tools": [{"type": "namespace", "name": "crm", "description": "CRM", "tools": [
                {"type": "function", "name": "get_user", "description": "get user",
                 "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}
            ]}],
            "tool_choice": {"type": "function", "namespace": "crm", "name": "get_user"},
        })
        self.assertEqual(g["kind"], "tools")
        self.assertEqual(g["tools"][0]["function"]["name"], "crm.get_user")
        self.assertEqual(g["tool_choice"], {"type": "function", "function": {"name": "crm.get_user"}})

    def test_gprompt_set_for_forced_tool_without_thinking_and_after_thinking(self):
        import threading
        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        # 1) enable_thinking=False with forced tool choice: pass 1 sets _gprompt before the forced opening
        eng1 = MockEngine(tok, '<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call>', max_context=4096)
        svc1 = Service(eng1, tok, tpl, grammar=True)
        msgs = [{"role": "user", "content": "hi"}]
        ids, thinking, max_new = svc1.prepare(msgs, [TOOL], {"enable_thinking": False}, 64,
                                              force=svc1.dialect.forced_opening("get_weather"))
        g = svc1.grammar_for([TOOL], {"type": "function", "function": {"name": "get_weather"}}, [TOOL], None)
        list(svc1.run(ids, thinking, [TOOL], max_new, {"_grammar": g}, threading.Event(),
                      force=svc1.dialect.forced_opening("get_weather")))
        req_ids, req_samp = eng1.requests[0]
        gp = req_samp.get("_gprompt")
        self.assertIsNotNone(gp)
        self.assertEqual(tok.decode(req_ids[gp:]), svc1.dialect.forced_opening("get_weather"))

        # 2) thinking closes itself then pass 2 opens forced call: pass 2 sets _gprompt right before forced opening
        eos = tok.encode("<|im_end|>", parse_special=True)[0]
        replies = iter(["hmm</think>", '<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call>'])

        class TwoPass(MockEngine):
            def generate(self, prompt_ids, max_new, sampling, cancel, **kw):
                self.requests.append((list(prompt_ids), dict(sampling)))
                text = next(replies)
                for tid in self.tok.encode(text, parse_special=True):
                    yield tid
                yield eos

        eng2 = TwoPass(tok, "", max_context=4096)
        svc2 = Service(eng2, tok, tpl, grammar=True)
        ids2, thinking2, max_new2 = svc2.prepare(msgs, [TOOL], {"enable_thinking": True}, 128,
                                                 force=svc2.dialect.forced_opening("get_weather"))
        list(svc2.run(ids2, thinking2, [TOOL], max_new2, {"_grammar": g}, threading.Event(),
                      force=svc2.dialect.forced_opening("get_weather")))
        self.assertEqual(len(eng2.requests), 2)
        self.assertNotIn("_gprompt", eng2.requests[0][1])
        p2_ids, p2_samp = eng2.requests[1]
        gp2 = p2_samp.get("_gprompt")
        self.assertIsNotNone(gp2)
        self.assertIn("<tool_call>", tok.decode(p2_ids[gp2:]))

        # 3) plain thinking-budget wrap-up for json_object (no force): pass 2 must NOT set _gprompt (avoids feeding \n\n)
        replies3 = iter(["abcde", '{"a": 1}'])

        class WrapPass(MockEngine):
            def generate(self, prompt_ids, max_new, sampling, cancel, **kw):
                self.requests.append((list(prompt_ids), dict(sampling)))
                text = next(replies3)
                for tid in self.tok.encode(text, parse_special=True):
                    yield tid
                yield eos

        eng3 = WrapPass(tok, "", max_context=4096)
        svc3 = Service(eng3, tok, tpl, grammar=True)
        ids3, thinking3, max_new3 = svc3.prepare(msgs, None, {"enable_thinking": True}, 128)
        list(svc3.run(ids3, thinking3, None, max_new3,
                      {"_grammar": {"kind": "json_object"}, "reasoning_max_tokens": 5}, threading.Event()))
        self.assertEqual(len(eng3.requests), 2)
        self.assertNotIn("_gprompt", eng3.requests[1][1])


class EngineWithoutTheFlag(unittest.TestCase):
    def test_no_key_sent(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), grammar=True,
                      grammar_engine=False)
        self.assertIsNone(svc.grammar_for([TOOL], None, [STRICT_TOOL], None))


class Wire(unittest.TestCase):
    def test_key_is_one_word(self):
        keys = ProcessEngine.sampling_keys({"_grammar": {"kind": "json_schema", "schema": {"description": "a b\n"}}})
        self.assertEqual(len(keys.split()), 1)
        self.assertEqual(json.loads(keys.split("grammar=")[1]),
                         {"kind": "json_schema", "schema": {"description": "a b\n"}})

    def test_no_spec_no_key(self):
        self.assertEqual(engine_key(None), "")
        self.assertNotIn("grammar", ProcessEngine.sampling_keys({"_grammar": None}))
        self.assertNotIn("gprompt", ProcessEngine.sampling_keys({"_gprompt": 42}))

    def test_gprompt_wire_key(self):
        keys = ProcessEngine.sampling_keys({"_grammar": {"kind": "json_object"}, "_gprompt": 42})
        self.assertIn(" gprompt=42", keys)

    def test_engine_words(self):
        self.assertEqual(grammar_words({"--kv"}), [])           # an engine without the flag
        self.assertEqual(grammar_words(None), [])
        self.assertEqual(grammar_words({"--grammar"}), ["--grammar", "on"])

    def test_off_forms(self):
        from serve.config import model_settings, parse_settings
        ap = build_parser()
        self.assertTrue(parse_settings(ap, ["--grammar"])[0].grammar)
        self.assertFalse(parse_settings(ap, ["--no-grammar"])[0].grammar)
        with tempfile.TemporaryDirectory() as d:
            for value, cli, want in ((True, [], True), (False, [], False), (True, ["--no-grammar"], False),
                                     (False, ["--grammar"], True)):
                p = Path(d) / "c.json"
                p.write_text(json.dumps({"models": [{"model": "m.basalt", "grammar": value}]}))
                self.assertEqual(model_settings(build_parser(), ["--config", str(p)] + cli)[0][0].grammar, want)


ONE_CARD = {"devices": "0", "cards": [{"smi": 0}], "notes": [], "warning": "", "error": ""}


class EngineStart(unittest.TestCase):
    """What main() hands the engine when `grammar` comes from the config file or the command line."""

    def engine_args(self, server_block, cli=(), flags=("--grammar", "--kv")):
        from unittest import mock
        from serve import server
        seen = {}

        class Stop(Exception):
            pass

        def fake(binary, args, **kw):
            seen["args"] = list(args)
            raise Stop
        with tempfile.TemporaryDirectory() as d:
            eng = Path(d) / "eng"
            eng.write_bytes(b"")
            conf = Path(d) / "c.json"
            conf.write_text(json.dumps({"models": [{"model": "m.basalt", **server_block}]}))
            (Path(d) / "m.basalt").write_bytes(b"")              # the launch check wants the file to exist
            argv = ["x", "--config", str(conf), "--engine-bin", str(eng), "--port", "0", *cli]
            tokdir = Path(d) / "tok"
            tokdir.mkdir()
            (tokdir / "vocab.json").write_text("{}")
            (tokdir / "merges.txt").write_text("")
            (tokdir / "token_type.json").write_text("[]")
            cfg = {"engine_bin": str(eng), "args": ["--serve"], "log": None, "tokenizer": {n: (tokdir / n).read_bytes() for n in ("vocab.json", "merges.txt", "token_type.json")}}
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(server, "signal"), mock.patch.object(server, "serve"), \
                    mock.patch("serve.engine.modelfile.model_config", return_value=cfg), \
                    mock.patch.dict(sys.modules, {"tokenizer": types.SimpleNamespace(Tokenizer=lambda *a, **k: ByteTokenizer())}), \
                    mock.patch.object(server, "ProcessEngine", fake), \
                    mock.patch.object(server, "engine_flags_of", return_value=set(flags)), \
                    mock.patch("serve.start_models.model_plan", return_value=ONE_CARD):
                try:
                    server.main()
                except Stop:
                    pass
        return seen["args"]

    def test_config_file(self):
        for block in ({"grammar": True}, {"grammar": False}, {}):
            self.assertEqual(self.engine_args(block), ["--serve", "--gpu", "0", "--grammar", "on"], block)

    def line(self, block, cli=()):
        import io
        from contextlib import redirect_stdout
        out = io.StringIO()
        with redirect_stdout(out):
            self.engine_args(block, cli)
        return next(x for x in out.getvalue().splitlines() if x.startswith("[server] m.basalt"))

    def test_startup_line(self):
        self.assertEqual(self.line({}), "[server] m.basalt")
        self.assertEqual(self.line({"grammar": True}), "[server] m.basalt  grammar=on")
        self.assertEqual(self.line({"grammar": True}, ["--no-grammar"]), "[server] m.basalt  grammar=off")
        self.assertEqual(self.line({}, ["--grammar"]), "[server] m.basalt  grammar=on")

    def test_command_line(self):
        self.assertEqual(self.engine_args({}, ["--grammar"]), ["--serve", "--gpu", "0", "--grammar", "on"])

    def test_engine_without_the_flag(self):
        self.assertEqual(self.engine_args({"grammar": True}, flags=("--kv",)), ["--serve", "--gpu", "0"])


class GrammarSpec(unittest.TestCase):
    """Direct unit checks on grammar_spec: non-mutation, validation order, and exact JSON output."""

    @staticmethod
    def _nested_tools():
        shared_params = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "filters": {
                    "type": "object",
                    "properties": {
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "range": {"type": "object", "properties": {"lo": {"type": "integer"}, "hi": {"type": "integer"}}},
                    },
                },
            },
            "required": ["query"],
        }
        return [
            {"type": "function", "extra": "keep", "function": {"name": "wrapped_open", "parameters": shared_params}},
            {"type": "function", "function": {"name": "wrapped_strict", "strict": True, "parameters": shared_params}},
            {"name": "flat_open", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}},
            {"name": "flat_closed", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "additionalProperties": False}},
            {"name": "flat_already_open", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "additionalProperties": True}},
            {"name": "flat_no_params"},
            {"name": "flat_strict_no_params", "strict": True},
            {"name": "flat_null_params", "parameters": None},
        ]

    def test_parallel_false_is_in_the_spec_only_when_asked(self):
        tools = self._nested_tools()
        self.assertNotIn("parallel", grammar_spec(True, tools, "auto", tools, None))
        self.assertNotIn("parallel", grammar_spec(True, tools, "auto", tools, None, True))
        for tc in ("auto", "required", {"type": "function", "function": {"name": "flat_open"}}):
            self.assertIs(grammar_spec(True, tools, tc, tools, None, False)["parallel"], False)
        fmt = {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}
        self.assertIs(grammar_spec(True, tools, "auto", tools, fmt, False)["parallel"], False)

    def test_input_tools_are_never_mutated(self):
        tools = self._nested_tools()
        before = json.dumps(tools, sort_keys=True)
        nested_tags = tools[0]["function"]["parameters"]["properties"]["filters"]["properties"]["tags"]
        for enabled in (False, True):
            for tc in (None, "auto", "required", {"type": "function", "function": {"name": "flat_open"}}, "none"):
                spec = grammar_spec(enabled, tools, tc, tools, None)
                self.assertEqual(json.dumps(tools, sort_keys=True), before)
                self.assertNotIn("additionalProperties", tools[0]["function"]["parameters"])
                self.assertNotIn("additionalProperties", tools[2]["parameters"])
                self.assertNotIn("parameters", tools[5])
                self.assertIsNotNone(spec)
                self.assertEqual(list(spec["tools"][0].keys()), ["type", "extra", "function"])
                self.assertEqual(spec["tools"][0]["extra"], "keep")
                self.assertIs(
                    spec["tools"][0]["function"]["parameters"]["properties"]["filters"]["properties"]["tags"],
                    nested_tags,
                )
        non_strict = [t for t in self._nested_tools() if not (t.get("strict") or (t.get("function") or {}).get("strict"))]
        non_strict_before = json.dumps(non_strict, sort_keys=True)
        self.assertIsNone(grammar_spec(False, non_strict, "auto", non_strict, None))
        self.assertEqual(json.dumps(non_strict, sort_keys=True), non_strict_before)

    def test_exact_json_output_matrix(self):
        base_params = {"type": "object", "properties": {"city": {"type": "string"}, "meta": {"type": "object", "properties": {"k": {"type": "string"}}}}}
        variants = [
            ("omitted_ap", {"name": "t", "parameters": dict(base_params)},
             {"type": "function", "function": {"name": "t", "parameters": {**base_params, "additionalProperties": True}}},
             {"type": "function", "function": {"name": "t", "parameters": dict(base_params), "strict": True}}),
            ("ap_false", {"name": "t", "parameters": {**base_params, "additionalProperties": False}},
             {"type": "function", "function": {"name": "t", "parameters": {**base_params, "additionalProperties": False}}},
             {"type": "function", "function": {"name": "t", "parameters": {**base_params, "additionalProperties": False}, "strict": True}}),
            ("ap_true", {"name": "t", "parameters": {**base_params, "additionalProperties": True}},
             {"type": "function", "function": {"name": "t", "parameters": {**base_params, "additionalProperties": True}}},
             {"type": "function", "function": {"name": "t", "parameters": {**base_params, "additionalProperties": True}, "strict": True}}),
            ("missing_params", {"name": "t"},
             {"type": "function", "function": {"name": "t", "parameters": {"additionalProperties": True}}},
             {"type": "function", "function": {"name": "t", "strict": True}}),
            ("null_params", {"name": "t", "parameters": None},
             {"type": "function", "function": {"name": "t", "parameters": None}},
             {"type": "function", "function": {"name": "t", "parameters": None, "strict": True}}),
        ]
        choices = [
            (None, "auto"),
            ("auto", "auto"),
            ("required", "required"),
            ({"type": "function", "function": {"name": "t"}}, {"type": "function", "function": {"name": "t"}}),
            ({"type": "function", "namespace": "crm", "name": "t"}, {"type": "function", "function": {"name": "crm.t"}}),
            ("none", "none"),
        ]
        for label, raw_fn, want_non_strict, want_strict in variants:
            for strict in (False, True):
                fn = {**raw_fn, "strict": True} if strict else dict(raw_fn)
                wrapped = {"type": "function", "function": dict(fn)}
                want_call = want_strict if strict else want_non_strict
                for shape, tools in (("flat", [fn]), ("wrapped", [wrapped])):
                    for enabled in (False, True):
                        for tc, want_tc in choices:
                            with self.subTest(label=label, strict=strict, shape=shape, enabled=enabled, tc=tc):
                                snapshot = json.dumps(tools, sort_keys=True)
                                got = grammar_spec(enabled, tools, tc, tools, None)
                                self.assertEqual(json.dumps(tools, sort_keys=True), snapshot)
                                if enabled or strict:
                                    want = {"kind": "tools", "tools": [want_call], "tool_choice": want_tc}
                                    self.assertEqual(json.dumps(got), json.dumps(want))
                                    self.assertEqual(engine_key(got), engine_key(want))
                                else:
                                    self.assertIsNone(got)

    def test_response_format_and_namespace_strict(self):
        strict_fmt = {"type": "json_schema", "json_schema": {"name": "s", "schema": SCHEMA, "strict": True}}
        plain_fmt = {"type": "json_schema", "json_schema": {"name": "s", "schema": SCHEMA}}
        tools = [dict(FN)]
        # enabled=False + strict schema + tool_choice=auto merges tools; forced choice without strict tools yields None
        self.assertEqual(
            grammar_spec(False, tools, "auto", tools, strict_fmt),
            {"kind": "json_schema", "schema": SCHEMA, "tools": [TOOL_ADDITIONAL]},
        )
        self.assertIsNone(grammar_spec(False, tools, "required", tools, strict_fmt))
        self.assertIsNone(grammar_spec(False, tools, "auto", tools, plain_fmt))
        # strict inside a Responses namespace activates grammar even with enabled=False
        ns_raw = [{"type": "namespace", "name": "crm", "tools": [{"type": "function", "name": "get_weather", "strict": True}]}]
        got = grammar_spec(False, tools, "required", ns_raw, strict_fmt)
        self.assertEqual(got, {"kind": "tools", "tools": [TOOL_ADDITIONAL], "tool_choice": "required"})

    def test_validation_order(self):
        # invalid tool_choice still raises even when grammar would otherwise short-circuit to None
        for bad in ("sometimes", 7, {"type": "banana"}, {"type": "function"}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "tool_choice"):
                grammar_spec(False, [TOOL], bad, [TOOL], None)
        # empty tools returns answer without validating tool_choice
        self.assertIsNone(grammar_spec(False, None, "sometimes", None, None))
        self.assertIsNone(grammar_spec(False, [], "sometimes", [], None))
        self.assertEqual(
            grammar_spec(True, None, "sometimes", None, {"type": "json_object"}),
            {"kind": "json_object"},
        )
        # missing schema on active json_schema raises KeyError before tool_choice validation
        with self.assertRaises(KeyError):
            grammar_spec(True, [TOOL], "sometimes", [TOOL], {"type": "json_schema", "json_schema": {"name": "s"}})

    def test_non_boolean_strict_opens_parameters(self):
        for bad in ("false", "true", 1, None):
            tool = {**FN, "strict": bad}
            with self.subTest(strict=bad):
                self.assertIsNone(grammar_spec(False, [tool], "auto", [tool], None))
                got = grammar_spec(True, [tool], "auto", [tool], None)
                self.assertTrue(got["tools"][0]["function"]["parameters"].get("additionalProperties"))


if __name__ == "__main__":
    unittest.main()
