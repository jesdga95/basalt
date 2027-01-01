"""Adapter entries: `base` and `adapter` in a config file, their errors, and requests that name them (mock engines)."""
from __future__ import annotations

import http.client
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve import adapters  # noqa: E402
from serve.adapted import AdaptedService, route_chat  # noqa: E402
from serve.config import bench_args, build_parser, load_config_file, model_settings, start_items  # noqa: E402
from serve.config_check import problems  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate, TextParts  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.prompt import ADAPTER_KEY  # noqa: E402
from serve.router import Router  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.startup import Registry  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

BASE = {"alias": "Qwen4", "model": "q.basalt", "temperature": 0.9}
MSGS = [{"role": "user", "content": "hi"}]


class Files(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.here = Path(self.dir.name).resolve()

    def file(self, *entries, **sections) -> str:
        path = self.here / "c.json"
        path.write_text(json.dumps({"version": 2, **sections, "models": list(entries)}), encoding="utf-8")
        return str(path)


class Config(Files):
    def test_adapter_output_limit_inherits_from_engine(self):
        path = self.file({**BASE, "max-output-tokens": 16},
                         {"alias": "brief", "base": "Qwen4", "adapter": "a", "max-output-tokens": 4},
                         {"alias": "normal", "base": "Qwen4", "adapter": "b"}, engine={"max-output-tokens": 32})
        a, _, _, _ = model_settings(build_parser(), ["--config", path])[0]
        self.assertEqual([own.max_output_tokens for _, own in a.adapters], [4, 32])

    def test_the_base_engine_gets_every_entry_by_name(self):
        path = self.file({"alias": "tone/1, new", "base": "Qwen4", "adapter": ["a", {"file": "b.gguf", "scale": 0.8}]},
                         {**BASE, "adapter": "always"},
                         {"alias": "steered", "base": "Qwen4", "temperature": 0.2, "reasoning-effort": "low",
                          "adapter": {"file": "~/v.gguf", "mode": "project", "layers": [4, 44], "decode-only": True}},
                         engine={"top-p": 0.9, "kv": "int8"})
        settings = model_settings(build_parser(), ["--config", path])
        self.assertEqual(len(settings), 1)
        a, _, words, _ = settings[0]
        got = [words[i + 1] for i, w in enumerate(words) if w == "--adapter"]
        self.assertEqual(got, [str(self.here / "always"), str(self.here / "a") + ",name=tone/1%2C%20new", str(self.here / "b.gguf") + ",scale=0.8,name=tone/1%2C%20new",
                               str(Path.home() / "v.gguf") + ",layers=4-44,mode=project,decode-only=1,name=steered"])
        self.assertEqual([(e.alias, own.temperature, own.top_p, own.reasoning_effort) for e, own in a.adapters],
                         [("tone/1, new", None, 0.9, None), ("steered", 0.2, 0.9, "low")])
        self.assertEqual([x for x in start_items(words, []) if x.startswith("adapter")], [f"adapter={self.here / 'always'}"])
        self.assertEqual((a.temperature, a.adapter_files), (0.9, [str(self.here / "always")]))

    def test_fit_prompt_uses_engine_defaults_with_independent_overrides(self):
        path = self.file({**BASE, "fit-prompt": False},
                         {"alias": "inherit", "base": "Qwen4", "adapter": "a"},
                         {"alias": "disable", "base": "Qwen4", "adapter": "b", "fit-prompt": False},
                         engine={"fit-prompt": True})
        (a, _, words, _), = model_settings(build_parser(), ["--config", path])
        self.assertFalse(a.fit_prompt)
        self.assertEqual([own.fit_prompt for _, own in a.adapters], [True, False])
        self.assertNotIn("--fit-prompt", words)

    def test_routes_belong_to_one_base(self):
        child = {"alias": "code", "adapter": "a", "base": "Qwen4"}
        rule = {"adapter": "code", "match": ["write code", "исправ*"]}
        path = self.file(child, {**BASE, "adapter-routes": [rule]})
        a, _, words, _ = model_settings(build_parser(), ["--config", path])[0]
        self.assertEqual(a.adapter_routes[0][1], "code")
        self.assertNotIn("--adapter-routes", words)
        self.assertEqual(problems(path), [])
        for bad in ("code", [{}], [{**rule, "adapter": "Qwen4"}], [{**rule, "adapter": "other"}],
                    [{**rule, "match": []}]):
            self.assertIn("adapter-routes", str(problems(self.file({**BASE, "adapter-routes": bad}, child))))
        for bad in (None, "code", [42], ["  "], ["*"], ["a*b"]):
            path = self.file({**BASE, "adapter-routes": [{**rule, "match": bad}]}, child)
            with self.assertRaisesRegex(ValueError, "match"):
                load_config_file(path, build_parser())
        path = self.file(BASE, child, {"alias": "other", "model": "b", "adapter-routes": [rule]})
        self.assertIn("adapter-routes", str(problems(path)))

    def test_auto_route_only_on_adapter_entries(self):
        child = {"alias": "code", "adapter": "a", "base": "Qwen4"}
        for flag in (True, False):
            path = self.file(BASE, {**child, "auto-route": flag})
            a, _, words, _ = model_settings(build_parser(), ["--config", path])[0]
            self.assertIs(a.adapters[0][0].auto_route, flag)
            self.assertNotIn("--auto-route", words)
        for bad in (1, "true", None):
            self.assertIn("auto-route", str(problems(self.file(BASE, {**child, "auto-route": bad}))))
        self.assertIn("auto-route", str(problems(self.file({**BASE, "auto-route": True}))))
        self.assertIn("auto-route", str(problems(self.file(BASE, engine={"auto-route": True}))))

    def test_invalid_or_duplicate_markers(self):
        child = {"alias": "code", "adapter": "a", "base": "Qwen4"}
        rule = {"adapter": "code", "match": ["write code"], "marker": "CODE"}
        for bad in (None, "BASE", "CODE", "code", "[TAG]", "", 42):
            path = self.file({**BASE, "adapter-routes": [rule, {**rule, "marker": bad}]}, child)
            with self.assertRaisesRegex(ValueError, "marker"):
                load_config_file(path, build_parser())

    def test_errors_name_the_entry(self):
        one = {"alias": "x", "base": "Qwen4", "adapter": "a"}
        for entries, path, text in (
                ([BASE, {**one, "base": "Qwen"}], "models[1].base", 'no model entry has the alias "Qwen" (there is "Qwen4")'),
                ([BASE, one, {**one, "alias": "y", "base": "x"}], "models[2].base", '"x" is an adapter entry itself'),
                ([BASE, {"alias": "x", "adapter": "a"}], "models[1].adapter", 'needs "model" beside it, or "base"'),
                ([BASE, {**one, "kv": "int8"}], "models[1].kv", "the engine is the base entry's"),
                ([BASE, {**one, "max-running": 2}], "models[1].max-running", "the engine is the base entry's"),
                ([BASE, {**one, "model": "q.basalt"}], "models[1].model", 'leave "model" out'),
                ([BASE, {"alias": "x", "base": "Qwen4"}], "models[1]", 'needs an "adapter"'),
                ([BASE, {"base": "Qwen4", "adapter": "a"}], "models[1]", 'needs an "alias"'),
                ([BASE, {**one, "alias": "Qwen4"}], "models[1].alias", "names two entries"),
                ([BASE, {**one, "adapter": {"file": "a", "scale": 0}}], "models[1].adapter", "scale is a number other than 0"),
                ([BASE, {**one, "adapter": {"file": "a", "scale": True}}], "models[1].adapter", "scale is a number other than 0"),
                ([BASE, {**one, "adapter": {"file": "a", "layers": [5, 4]}}], "models[1].adapter", "layers is [first, last]"),
                ([BASE, {**one, "adapter": "a,scale=2"}], "models[1].adapter", "cannot be given to the engine"),
                ([BASE, {**one, "adapter": "a,decode-only=1"}], "models[1].adapter", "cannot be given to the engine"),
                ([BASE, {**one, "adapter": {"file": "a", "decode-only": 1}}], "models[1].adapter", "decode-only is true or false"),
                ([BASE, {**one, "adapter": [{"file": "a", "decode-only": True}, "b"]}], "models[1].adapter", "decode-only must match"),
                ([{**BASE, "adapter": {"path": "a"}}], "models[0].adapter", "'path' is not a setting of an adapter")):
            found = problems(self.file(*entries))
            self.assertEqual([e["path"] for e in found], [path], found)
            self.assertIn(text, found[0]["message"])
            with self.assertRaises(ValueError):
                load_config_file(self.file(*entries), build_parser())
        self.assertEqual([e["path"] for e in problems(self.file(BASE, engine={"adapter": "a"}))], ["engine.adapter"])

    def test_every_error_of_an_entry_is_listed(self):
        found = problems(self.file(BASE, {"base": "no", "kv": "int8", "gpu": 1}))
        self.assertEqual([e["path"] for e in found], ["models[1].base", "models[1]", "models[1]", "models[1].kv", "models[1].gpu"])

    def test_the_benchmark_runs_the_model_entry(self):
        path = self.file({**BASE, "adapter": "always"}, {"alias": "x", "base": "Qwen4", "adapter": "a"})
        from unittest import mock
        with mock.patch("serve.config.engine_flags_of", return_value=None), self.assertRaisesRegex(ValueError, "cannot run"):
            bench_args(path, "engine")
        with mock.patch("serve.config.engine_flags_of", return_value={"--adapter"}):
            self.assertEqual(bench_args(path, "engine")[-2:], ["--adapter", str(self.here / "always")])


class Requests(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, ["Hello."], max_context=4096)
        self.engine.model_path = "/packs/q.basalt"
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name="Qwen4",
                           sampling_defaults={"temperature": 0.9})
        self.view = AdaptedService(self.svc, "Qwen4 pi", adapters.engine_name("Qwen4 pi"), {"sampling_defaults": {"temperature": 0.2}})
        router = Router([self.svc])
        router.adapted.append(self.view)
        self.httpd = serve(router, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def ask(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            c.request(method, path, body=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json", **(headers or {})})
            r = c.getresponse()
            self.response_adapter = r.getheader("X-Basalt-Adapter")
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def chat(self, model, **extra):
        return self.ask("POST", "/v1/chat/completions", {"model": model, "messages": MSGS, "max_tokens": 8, **extra})

    def test_adapter_output_limit_leaves_base_requests_alone(self):
        self.view.max_output_tokens = 2
        self.assertEqual(self.chat("Qwen4 pi")[1]["usage"]["completion_tokens"], 2)
        self.assertEqual(self.chat("Qwen4")[1]["usage"]["completion_tokens"], 6)

    def test_the_name_picks_the_adapter_and_its_settings(self):
        for name, adapter, temperature in (("Qwen4", None, 0.9), ("Qwen4 pi", "Qwen4%20pi", 0.2), ("q.basalt", None, 0.9)):
            status, reply = self.chat(name)
            self.assertEqual((status, reply["model"]), (200, "Qwen4" if name == "q.basalt" else name))
            sampling = self.engine.requests[-1][1]
            self.assertEqual((sampling.get(ADAPTER_KEY), sampling["temperature"]), (adapter, temperature))
        self.assertEqual(ProcessEngine.sampling_keys(sampling | {ADAPTER_KEY: "Qwen4%20pi"}), " adapter=Qwen4%20pi temperature=0.9")
        self.assertEqual(self.svc.sampling_defaults, {"temperature": 0.9})

    def enable_routes(self):
        self.svc.adapter_routes = adapters.routes("test", [
            {"adapter": "Qwen4 pi", "marker": "PLAN", "match": ["план*", "write code", "c++"]},
            {"adapter": "other", "marker": "CODE", "match": ["code"]}],
            [adapters.AdapterEntry(1, "Qwen4 pi", 0), adapters.AdapterEntry(2, "other", 0)])

    def test_chat_routes_preserve_public_name_and_base_defaults(self):
        self.enable_routes()
        for path in ("/v1/messages", "/v1/chat/completions"):
            for text, expected in (("Write  CODE", "Qwen4%20pi"), ("decode", None), ("C++", "Qwen4%20pi"),
                                   ("составь ПЛАНЫ", "Qwen4%20pi"), ("привет", None)):
                body = {"model": "Qwen4", "max_tokens": 16,
                        "messages": [{"role": "user", "content": [{"type": "text", "text": text}]}]}
                status, reply = self.ask("POST", path, body)
                self.assertEqual((status, reply.get("model")), (200, "Qwen4"), reply)
                sampling = self.engine.requests[-1][1]
                self.assertEqual((sampling.get(ADAPTER_KEY), self.response_adapter), (expected, expected))
                self.assertEqual(sampling["temperature"], 0.9)
            body["messages"] = [{"role": "user", "content": "code"}]
            self.ask("POST", path, body, {"X-Basalt-Auto-Adapter": "off"})
            self.assertIsNone(self.response_adapter)
            self.assertNotIn(ADAPTER_KEY, self.engine.requests[-1][1])
            self.ask("POST", path, {**body, "model": "Qwen4 pi"})
            self.assertEqual(self.engine.requests[-1][1][ADAPTER_KEY], "Qwen4%20pi")
            self.assertEqual(self.engine.requests[-1][1]["temperature"], 0.2)

    def test_route_tracks_the_last_user_task_across_tools(self):
        self.enable_routes()
        messages = [{"role": "system", "content": "code"}, {"role": "user", "content": "план"},
                    {"role": "assistant", "content": "code"}, {"role": "tool", "content": "code"},
                    {"role": "user", "content": "<system-reminder>code</system-reminder>"}]
        self.assertEqual(route_chat(self.svc, messages).adapter, "Qwen4%20pi")
        messages.append({"role": "user", "content": "обычный запрос"})
        self.assertIs(route_chat(self.svc, messages), self.svc)
        self.assertIs(route_chat(self.svc, messages[:1]), self.svc)
        self.assertIs(route_chat(self.view, messages), self.view)

    def test_anthropic_tool_followup_and_responses(self):
        self.enable_routes()
        messages = [{"role": "user", "content": "план"},
                    {"role": "assistant", "content": [{"type": "tool_use", "id": "call_1", "name": "lookup", "input": {}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "code"},
                                                  {"type": "text", "text": "<system-reminder>code</system-reminder>"}]}]
        for path, body in (("/v1/messages", {"messages": messages, "max_tokens": 16}),
                           ("/v1/responses", {"input": "план", "max_output_tokens": 16})):
            status, reply = self.ask("POST", path, {"model": "Qwen4", **body})
            self.assertEqual((status, reply.get("model")), (200, "Qwen4"), reply)
            self.assertEqual(self.response_adapter, "Qwen4%20pi")
            self.assertEqual(self.engine.requests[-1][1][ADAPTER_KEY], "Qwen4%20pi")

    def test_marker_precedes_keywords_and_never_reaches_the_engine(self):
        self.enable_routes()
        for path in ("/v1/messages", "/v1/chat/completions"):
            for prefix, adapter in (("[PLAN] ", "Qwen4%20pi"), ("[BASE] ", None), ("", "other")):
                req = {"model": "Qwen4", "max_tokens": 16, "messages": [{"role": "user", "content": prefix + "code"}]}
                status, reply = self.ask("POST", path, req)
                self.assertEqual((status, reply.get("model")), (200, "Qwen4"), reply)
                ids, sampling = self.engine.requests[-1]
                self.assertEqual((sampling.get(ADAPTER_KEY), self.response_adapter), (adapter, adapter))
                if prefix == "[PLAN] ":
                    reference = ids
                self.assertEqual(ids, reference)
                if path == "/v1/messages":
                    code, count = self.ask("POST", path + "/count_tokens", req)
                    self.assertEqual((code, count["input_tokens"]), (200, len(reference)))

    def test_auto_routed_adapter_keeps_name_settings_and_fallback(self):
        self.enable_routes()
        self.view.auto_route = True
        for path in ("/v1/messages", "/v1/chat/completions"):
            for text, expected in (("hi", "Qwen4%20pi"), ("code", "other"), ("[BASE] code", None),
                                   ("[CODE] план", "other"), ("hi", "Qwen4%20pi")):
                req = {"model": "Qwen4 pi", "max_tokens": 16, "messages": [{"role": "user", "content": text}]}
                status, reply = self.ask("POST", path, req)
                self.assertEqual((status, reply.get("model")), (200, "Qwen4 pi"), reply)
                sampling = self.engine.requests[-1][1]
                self.assertEqual((sampling.get(ADAPTER_KEY), self.response_adapter), (expected, expected))
                self.assertEqual(sampling["temperature"], 0.2)
                if expected is None:
                    self.assertNotIn(ADAPTER_KEY, sampling)
            req["messages"] = [{"role": "user", "content": "code"}]
            self.ask("POST", path, req, {"X-Basalt-Auto-Adapter": "off"})
            self.assertEqual(self.response_adapter, "Qwen4%20pi")
        self.assertEqual(self.view.adapter, "Qwen4%20pi")
        self.assertNotIn("auto_route", vars(self.svc))

    def test_routing_an_adapter_preserves_tool_choice_and_replica(self):
        self.enable_routes()
        self.view.auto_route = True
        messages = [{"role": "user", "content": "[CODE] план"}, {"role": "tool", "content": "[BASE] hi"}]
        selected = route_chat(self.view, messages)
        self.assertIs(selected.base, self.svc)
        other = Service(MockEngine(ByteTokenizer(), ["x"]), ByteTokenizer(), self.svc.template, model_name="Qwen4")
        there = selected.on(other)
        self.assertIs(there.base, other)
        self.assertEqual((there.model, there.adapter, there.sampling_defaults), ("Qwen4 pi", "other", {"temperature": 0.2}))

    def test_late_system_does_not_override_user_route(self):
        self.enable_routes()
        for path in ("/v1/messages", "/v1/chat/completions"):
            for task, expected in (("[PLAN] code", "Qwen4%20pi"), ("привет", None), ("code", "other")):
                body = {"model": "Qwen4", "max_tokens": 16, "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "<system-reminder>code</system-reminder>"},
                                                 {"type": "text", "text": task}]},
                    {"role": "system", "content": "[PLAN] Environment code"}]}
                if path == "/v1/messages":
                    body["system"] = "instructions"
                else:
                    body["messages"].insert(0, {"role": "system", "content": "instructions"})
                status, reply = self.ask("POST", path, body)
                self.assertEqual(status, 200, reply)
                self.assertEqual(self.response_adapter, expected)

    def test_marker_scope_and_history(self):
        self.enable_routes()
        reminder = "<system-reminder>code</system-reminder>"
        parts = TextParts([reminder, "[PL", "AN] code"])
        messages = [{"role": "user", "content": parts},
                    {"role": "assistant", "content": "[CODE] reply"},
                    {"role": "tool", "content": "[CODE] output"},
                    {"role": "user", "content": reminder}]
        self.assertEqual(route_chat(self.svc, messages).adapter, "Qwen4%20pi")
        self.assertEqual(messages[0]["content"].parts, (reminder, "code"))
        self.assertEqual(messages[2]["content"], "[CODE] output")
        messages[0]["content"] = parts
        messages.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "[BASE] план"}]})
        self.assertIs(route_chat(self.svc, messages), self.svc)
        self.assertEqual(messages[0]["content"], reminder + "code")
        self.assertEqual(messages[-1]["content"][-1]["text"], "план")
        for text in ("quoted [PLAN] code", "[PLAN](example) code", "[UNKNOWN] code"):
            user = {"role": "user", "content": text}
            self.assertEqual(route_chat(self.svc, [user]).adapter, "other")
            self.assertEqual(user["content"], text)

    def test_the_adapter_name_wins_over_its_base_file(self):
        self.engine.model_path = "/packs/Qwen4 pi"
        status, reply = self.chat("Qwen4 pi")
        self.assertEqual((status, reply["model"]), (200, "Qwen4 pi"))
        self.assertEqual(self.engine.requests[-1][1][ADAPTER_KEY], "Qwen4%20pi")

    def test_raw_completions_take_the_name_too(self):
        self.assertEqual(self.ask("POST", "/v1/completions", {"model": "Qwen4 pi", "prompt": "hi", "max_tokens": 4})[0], 200)
        self.assertEqual(self.engine.requests[-1][1][ADAPTER_KEY], "Qwen4%20pi")

    def test_no_request_field_picks_an_adapter(self):
        for field in ("adapter", "_adapter", "('adapter',)"):
            self.chat("Qwen4", **{field: "Qwen4%20pi"})
            self.assertNotIn("adapter=", ProcessEngine.sampling_keys(self.engine.requests[-1][1]))

    def test_models_lists_the_parent(self):
        rows = self.ask("GET", "/v1/models")[1]["data"]
        self.assertEqual([(m["id"], m.get("parent")) for m in rows], [("Qwen4", None), ("Qwen4 pi", "Qwen4")])
        self.assertEqual(self.ask("GET", "/v1/models/Qwen4%20pi")[1]["parent"], "Qwen4")

    def test_a_wrong_name_is_a_404_beside_adapters(self):
        self.assertEqual(self.chat("Qwen4 pie")[0], 404)
        self.assertEqual(self.ask("POST", "/v1/chat/completions", {"messages": MSGS})[0], 404)

    def test_both_names_share_the_base_state(self):
        self.chat("Qwen4 pi")
        self.assertIs(self.view.engine, self.svc.engine)
        self.assertIs(self.view.fifo, self.svc.fifo)
        self.view.start_tries = 7
        self.assertEqual(self.svc.start_tries, 7)
        self.view.model = "other"
        self.assertEqual(self.svc.model, "Qwen4")

    def test_a_pool_runs_it_on_the_granted_replica(self):
        other = Service(MockEngine(ByteTokenizer(), ["x"]), ByteTokenizer(), self.svc.template, model_name="Qwen4")
        there = self.view.on(other)
        self.assertEqual((there.model, there.adapter, there.sampling_defaults), ("Qwen4 pi", "Qwen4%20pi", {"temperature": 0.2}))
        self.assertIs(there.engine, other.engine)

    def test_a_start_lists_the_entries_before_the_model_is_checked(self):
        registry = Registry([("Qwen4", "q.basalt", 0, ["Qwen4 pi"])])
        router = Router([], shared=self.svc, registry=registry)
        self.assertEqual([(m["id"], m.get("parent"), m["status"]["value"]) for m in router.models()],
                         [("Qwen4", None, "starting"), ("Qwen4 pi", "Qwen4", "starting")])
        router.add_service(self.svc, 0, (), [self.view])
        registry.finish()
        router.await_model("Qwen4 pi")
        self.assertIs(router.service_for("Qwen4 pi"), self.view)
        self.assertEqual([m["id"] for m in router.models()], ["Qwen4", "Qwen4 pi"])


if __name__ == "__main__":
    unittest.main()
