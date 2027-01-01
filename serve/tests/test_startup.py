"""The server listens before its models are checked: the loading state, the bounded wait, failed checks, lazy
tokenizers and the parallel engine probes."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from serve import config, handler, server
from serve.adapted import AdaptedService
from serve.engine.errors import ModelUnavailable, ServerStarting
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.prompt import ADAPTER_KEY
from serve.router import Router
from serve.service import Service
from serve.startup import Registry, Shared
from serve.util.lazy import Lazy
from serve.util.parallel import parallel_map
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"
MSGS = [{"role": "user", "content": "hi"}]


def service(name: str) -> Service:
    tok = ByteTokenizer()
    return Service(MockEngine(tok, ["Thinking.</think>answer"]), tok, ChatTemplate.from_file(TEMPLATE), model_name=name)


class Up(unittest.TestCase):
    """A server whose router has a registry and no model yet."""
    names = [("Alpha", "a.basalt"), ("Beta", "b.basalt")]

    def setUp(self):
        self.registry = Registry(self.names)
        shared = Shared(None)
        shared.build = {"version": "0.10.0", "commit": "2b6848c5cb"}
        self.router = Router([], shared=shared, registry=self.registry)
        self.httpd = handler.serve(self.router, port=0)
        self.port = self.httpd.server_address[1]
        # Cleanups run in reverse order. Stop the serving loop before closing its socket.
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def call(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        c.request(method, path, json.dumps(body) if body is not None else None, hdrs)
        r = c.getresponse()
        data = r.read()
        c.close()
        try:
            return r.status, json.loads(data), r
        except ValueError:
            return r.status, data, r

    def register(self, index, name):
        self.router.add_service(service(name), index)


class Loading(Up):
    def test_the_page_and_the_model_list_answer_before_any_model_exists(self):
        status, body, _ = self.call("GET", "/")
        self.assertEqual(status, 200)
        status, body, _ = self.call("GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual([m["id"] for m in body["data"]], ["Alpha", "Beta"])
        self.assertEqual([m["status"]["value"] for m in body["data"]], ["starting", "starting"])
        self.assertTrue(all(m["object"] == "model" for m in body["data"]))

    def test_status_says_how_many_are_checked(self):
        status, body, _ = self.call("GET", "/v1/status")
        self.assertEqual(status, 200)
        self.assertEqual(body["startup"], {"state": "starting", "total": 2, "checked": 0, "failed": []})
        self.register(0, "Alpha")
        self.registry.failed(1, "no such flag")
        self.registry.finish()
        body = self.call("GET", "/v1/status")[1]
        self.assertEqual(body["engine"], "0.10.0")
        self.assertEqual(body["startup"], {"state": "ready", "total": 2, "checked": 2,
                                            "failed": [{"model": "Beta", "error": "no such flag"}]})
        rows = {m["id"]: m["status"] for m in body["models"]}
        self.assertEqual(rows["Beta"], {"value": "failed", "error": "no such flag"})
        self.assertEqual(rows["Alpha"]["value"], "loaded")

    def test_health_and_the_page_state_before_a_model_is_registered(self):
        status, body, r = self.call("GET", "/health")
        self.assertEqual((status, body["status"]), (503, "starting"))
        self.assertEqual(r.getheader("Retry-After"), "5")
        frame = self.router.starting_frame()
        self.assertEqual(frame["startup"]["checked"], 0)
        self.assertEqual(frame["build"], {"version": "0.10.0", "commit": "2b6848c5cb"})   # the top bar's, with no model yet
        self.assertEqual(self.call("GET", "/openapi.json")[1]["info"]["version"], "0.10.0")
        self.assertEqual(len(frame["models"]), 2)

    def test_a_route_that_needs_a_model_answers_503_with_retry_after(self):
        status, body, r = self.call("GET", "/metrics")
        self.assertEqual(status, 503)
        self.assertEqual(r.getheader("Retry-After"), "5")
        self.assertIn("starting", body["error"]["message"])

    def test_prometheus_metrics_answers_503_until_a_model_is_registered(self):
        prom_accept = (
            "application/openmetrics-text;version=1.0.0;escaping=allow-utf-8;q=0.6,"
            "application/openmetrics-text;version=0.0.1;q=0.5,"
            "text/plain;version=0.0.4;q=0.4,*/*;q=0.2"
        )
        for path, hdrs in (
            ("/metrics?format=prometheus", None),
            ("/metrics", {"Accept": prom_accept}),
            ("/metrics", {"Accept": "text/plain; version=0.0.4"}),
        ):
            with self.subTest(path=path, headers=hdrs):
                status, body, r = self.call("GET", path, headers=hdrs)
                self.assertEqual(status, 503)
                self.assertEqual(r.getheader("Retry-After"), "5")
                self.assertIn("starting", body["error"]["message"])

        self.router.shared.api_key = "k3y"
        try:
            status, _, _ = self.call("GET", "/metrics?format=prometheus")
            self.assertEqual(status, 401)
            status, body, r = self.call("GET", "/metrics?format=prometheus",
                                        headers={"Authorization": "Bearer k3y"})
            self.assertEqual(status, 503)
            self.assertEqual(r.getheader("Retry-After"), "5")
            self.assertIn("starting", body["error"]["message"])
        finally:
            self.router.shared.api_key = ""

        self.register(0, "Alpha")
        for path, hdrs in (
            ("/metrics?format=prometheus", None),
            ("/metrics", {"Accept": prom_accept}),
        ):
            with self.subTest(after_register=path):
                status, body, r = self.call("GET", path, headers=hdrs)
                self.assertEqual(status, 200)
                self.assertIn("text/plain", r.getheader("Content-Type") or "")
                text = body.decode("utf-8")
                self.assertIn('basalt_requests_running{model_name="Alpha"} 0', text)
                self.assertNotIn('model_name="Beta"', text)


class Waiting(Up):
    def chat(self, model):
        return self.call("POST", "/v1/chat/completions", {"model": model, "messages": MSGS, "max_tokens": 32})

    def test_a_request_waits_for_its_model_to_register(self):
        threading.Timer(0.3, self.register, (1, "Beta")).start()
        started = time.monotonic()
        status, body, _ = self.chat("Beta")
        self.assertEqual(status, 200, body)
        self.assertGreaterEqual(time.monotonic() - started, 0.25)
        self.assertEqual(body["model"], "Beta")

    def test_a_model_that_is_up_does_not_wait_for_the_others(self):
        self.register(0, "Alpha")
        started = time.monotonic()
        self.assertEqual(self.chat("Alpha")[0], 200)
        self.assertLess(time.monotonic() - started, 5)

    def test_the_wait_is_bounded_and_ends_in_503_with_retry_after(self):
        with mock.patch("serve.router.REGISTER_WAIT_S", 0.3):
            started = time.monotonic()
            status, body, r = self.chat("Alpha")
        self.assertEqual(status, 503)
        self.assertEqual(r.getheader("Retry-After"), "5")
        self.assertIn("starting", body["error"]["message"])
        self.assertLess(time.monotonic() - started, 10)

    def test_a_model_whose_checks_failed_answers_with_the_reason(self):
        self.registry.failed(0, "Alpha.basalt: no such pack")
        status, body, r = self.chat("Alpha")
        self.assertEqual(status, 503)
        self.assertIsNone(r.getheader("Retry-After"))
        self.assertIn("Alpha did not start: Alpha.basalt: no such pack", body["error"]["message"])

    def test_the_file_name_is_a_route_too_and_an_unknown_name_is_a_404_once_all_are_checked(self):
        self.registry.failed(1, "bad")
        self.register(0, "Alpha")
        self.registry.finish()
        self.assertEqual(self.chat("zzz")[0], 404)
        self.assertEqual(self.chat("b.basalt")[0], 503)


class FileAndAlias(Up):
    names = [(None, "a.basalt"), ("a.basalt", "b.basalt")]

    def chat(self):
        return self.call(
            "POST",
            "/v1/chat/completions",
            {"model": "a.basalt", "messages": MSGS, "max_tokens": 32},
        )

    def test_the_alias_answers_even_when_the_file_registered_first(self):
        first = service("Alpha")
        first.engine.model_path = "/packs/a.basalt"
        self.router.add_service(first, 0)
        with mock.patch("serve.router.REGISTER_WAIT_S", 0):
            self.assertEqual(self.chat()[0], 503)
        self.register(1, "a.basalt")
        self.registry.finish()
        status, body, _ = self.chat()
        self.assertEqual((status, body["model"]), (200, "a.basalt"))

    def test_a_failed_alias_never_sends_the_request_to_the_file(self):
        self.register(0, "Alpha")
        self.registry.failed(1, "bad pack")
        self.registry.finish()
        status, body, _ = self.chat()
        self.assertEqual(status, 503)
        self.assertIn("a.basalt did not start: bad pack", body["error"]["message"])
        self.assertEqual(self.call("GET", "/props?model=a.basalt")[0], 404)

    def test_a_failed_file_does_not_block_the_alias(self):
        self.registry.failed(0, "bad pack")
        self.register(1, "a.basalt")
        self.registry.finish()
        self.assertEqual(self.call("GET", "/v1/models/a.basalt")[1]["status"]["value"], "loaded")
        status, body, _ = self.chat()
        self.assertEqual((status, body["model"]), (200, "a.basalt"))


class SharedFile(Up):
    names = [("A", "f.basalt"), (None, "f.basalt")]

    def test_a_listed_placeholder_remains_retrievable(self):
        path = "/v1/models/f.basalt"
        self.assertEqual(self.call("GET", path)[1]["status"]["value"], "starting")
        self.register(0, "A")
        self.registry.failed(1, "bad pack")
        self.registry.finish()
        self.assertEqual(self.call("GET", path)[1]["status"], {"value": "failed", "error": "bad pack"})

    def test_props_uses_a_ready_profile_when_the_first_failed(self):
        self.registry.failed(0, "bad profile")
        self.register(1, "B")
        self.registry.finish()
        self.assertEqual(self.call("GET", "/props?model=f.basalt")[1]["model_alias"], "B")


class AdapterAndFile(Up):
    names = [(None, "tone.basalt"), ("Base", "b.basalt", 0, ["tone.basalt"])]

    def test_a_waiting_request_runs_on_the_adapter_not_the_file(self):
        self.register(0, "First")
        base = service("Base")
        view = AdaptedService(base, "tone.basalt", "tone", {})
        waiting = threading.Event()
        wait = self.registry.cv.wait

        def entered(timeout):
            waiting.set()
            return wait(timeout)

        replies = []
        request = {"model": view.model, "messages": MSGS, "max_tokens": 32}
        with mock.patch.object(self.registry.cv, "wait", entered):
            thread = threading.Thread(target=lambda: replies.append(self.call("POST", "/v1/chat/completions", request)))
            thread.start()
            try:
                self.assertTrue(waiting.wait(5))
            finally:
                self.router.add_service(base, 1, adapted=[view])
                self.registry.finish()
                thread.join(5)
        self.assertEqual(replies[0][0], 200)
        self.assertEqual(base.engine.requests[-1][1][ADAPTER_KEY], "tone")

    def test_a_pack_name_cannot_take_an_adapter_id(self):
        with self.assertRaisesRegex(ValueError, "alias"):
            self.registry.check_name(0, "tone.basalt")
        self.registry.failed(0, "name collision")
        self.registry.failed(1, "bad base")
        rows = self.call("GET", "/v1/models")[1]["data"]
        self.assertEqual([r["id"] for r in rows], ["Base", "tone.basalt"])
        self.assertEqual(self.call("GET", "/v1/models/tone.basalt")[1]["status"]["error"], "bad base")


class RegistryRules(unittest.TestCase):
    def test_wait_outcomes(self):
        r = Registry([("A", "a"), ("B", "b")])
        self.assertEqual(r.wait("A", 0.05)[0], "starting")
        r.failed(0, "x")
        self.assertEqual(r.wait("A", 0.05)[0], "failed")
        self.assertEqual(r.wait("nope", 0.05)[0], "starting")      # may be the real name of a model not read yet
        r.ready(1, service("B"))
        r.finish()
        self.assertEqual(r.wait("nope", 0.05)[0], "unknown")
        self.assertEqual(r.wait("B", 0.05)[0], "ready")

    def test_router_waits_raise_the_api_errors(self):
        r = Registry([("A", "a")])
        router = Router([], shared=Shared(None), registry=r)
        with mock.patch("serve.router.REGISTER_WAIT_S", 0.05), self.assertRaises(ServerStarting):
            router.await_model("A")
        r.failed(0, "why")
        with self.assertRaisesRegex(ModelUnavailable, "A did not start: why"):
            router.await_model("A")
        self.assertTrue(router.multi is False)
        with self.assertRaises(ServerStarting):
            router.front

    def test_placeholder_and_loading_model_entry_report_context(self):
        r = Registry([("A", "a", 524288), ("B", "b")])
        self.assertEqual(r.placeholder(r.slots[0], 0)["meta"]["n_ctx"], 524288)
        self.assertEqual(r.placeholder(r.slots[1], 0)["meta"]["n_ctx"], 0)
        # the context also as the top-level field OpenAI-shaped clients read; a model not checked yet says only
        # what the config knows
        self.assertEqual(r.placeholder(r.slots[0], 0)["context_length"], 524288)
        self.assertNotIn("context_length", r.placeholder(r.slots[1], 0))
        svc = service("A")
        svc.loading = True
        svc.engine.max_context = 0
        svc.engine.configured_ctx = 524288
        self.assertEqual(svc.model_entry()["status"]["value"], "loading")
        self.assertEqual(svc.model_entry()["meta"]["n_ctx"], 524288)
        self.assertEqual(svc.model_entry()["context_length"], 524288)
        svc.engine.known_ctx = 262144
        self.assertEqual(svc.model_entry()["meta"]["n_ctx"], 262144)
        self.assertEqual(svc.model_entry()["context_length"], 262144)

    def test_model_entry_names_the_effort_tiers_the_template_takes(self):
        svc = service("A")
        reasoning = svc.model_entry()["reasoning"]      # dialect_for(None) is the Qwen one
        self.assertEqual(reasoning, {"supported_efforts": ["xhigh", "medium", "low", "none"], "default_effort": "xhigh"})
        svc.reasoning_effort = "low"
        self.assertEqual(svc.model_entry()["reasoning"]["default_effort"], "low")
        svc.reasoning_effort = "none"
        self.assertEqual(svc.model_entry()["reasoning"]["default_effort"], "none")

    def test_model_entry_names_the_kv_formats_the_engine_declared(self):
        svc = service("A")
        self.assertNotIn("kv", svc.model_entry())                  # a model that takes no --kv, or one without a plan, has none
        svc.kv_formats = {"supported": ["fp16", "int8", "k8v5"], "default": "fp16", "experimental": ["k8v5"]}
        self.assertEqual(svc.model_entry()["kv"],
                         {"supported": ["fp16", "int8", "k8v5"], "default": "fp16", "experimental": ["k8v5"]})
        svc.kv_formats = {"supported": ["fp8", "fp16"], "default": "fp8", "experimental": []}
        self.assertEqual(svc.model_entry()["kv"]["experimental"], [])

    def test_a_model_not_checked_yet_lists_no_kv(self):
        r = Registry([("A", "a", 524288), ("B", "b")])
        self.assertNotIn("kv", r.placeholder(r.slots[0], 0))

    def test_model_entry_omits_an_unknown_context(self):
        svc = service("A")
        svc.engine.max_context = 0          # the mock engine knows no configured context either
        row = svc.model_entry()
        self.assertEqual(row["meta"]["n_ctx"], 0)
        self.assertNotIn("context_length", row)


class BackgroundChecks(unittest.TestCase):
    def test_missing_template_is_reported_only_when_the_fallback_is_used(self):
        from serve.models.qwen4 import QWEN4_PROTOCOL
        a = self.a(mock_engine=True, script=["hello"], max_running=0, sampling_launch={}, more_samplers="off",
                   gbnf_grammar="off", fit_max_tokens=False, grammar=False, video_max_tokens=None, idle_unload=0)
        for arch, files, protocol, reported in (("qwen4exp", {}, None, True),
                                                ("qwen4exp", {"chat_template.jinja": b"custom"}, None, False),
                                                ("qwen4exp", {}, QWEN4_PROTOCOL, False),
                                                ("glm5next", {}, None, True),
                                                ("deepseek41", {}, None, False),
                                                ("ernie55", {}, None, False)):
            cfg = {"tokenizer": files, "arch": arch, "chat_protocol": protocol, "model_name": "My model"}
            with self.subTest(arch=arch, files=files, protocol=protocol), mock.patch.object(server, "tokenizer_of", return_value=ByteTokenizer()), mock.patch("builtins.print") as out:
                svc = server.build_model(a, cfg, None, False, set())
                self.assertEqual(out.called, reported)
                if reported:
                    self.assertIn("My model", str(out.call_args))
                    self.assertIn("bundled", str(out.call_args))
                    self.assertTrue(svc.dialect.uses_template_source)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(server, "tokenizer_of", return_value=ByteTokenizer()), mock.patch("builtins.print") as out:
            a.tokenizer = d
            server.build_model(a, {"arch": "qwen4exp"}, None, False, set())
            out.assert_not_called()

    def a(self, **kw):
        base = dict(gpu=None, gpu_mode=None, gpu_share=None, mock_engine=False, model="/m/x.basalt", engine_bin="/e/basalt",
                    config="c.json", vision="off", alias="X", skipped=[], grammar=True, debug=False)
        return mock.Mock(**{**base, **kw})

    def test_a_failed_engine_plan_is_a_model_error_not_an_exit(self):
        with mock.patch("serve.start_models.model_plan", side_effect=ValueError("no card")):
            plan = server.plan_of(self.a(), [], [])
        self.assertIsInstance(plan, ValueError)
        with mock.patch("serve.engine.modelfile.model_config", return_value={"args": [], "engine_bin": "/e/basalt"}):
            with self.assertRaisesRegex(server.ModelError, "no card"):
                server.check_model(self.a(), [], [], [], set(), plan)

    def test_an_unknown_engine_flag_fails_that_model(self):
        with self.assertRaisesRegex(server.ModelError, "--nope is not an engine flag"):
            server.check_model(self.a(), ["--nope"], [], [], {"--kv"}, None)

    def test_a_pack_without_its_tokenizer_fails_at_the_start(self):
        cfg = {"tokenizer": {"vocab.json": b"{}"}, "items": [], "start_lines": []}
        with self.assertRaisesRegex(server.ModelError, "tokenizer missing: merges.txt, token_type.json"):
            server.build_model(self.a(), cfg, None, False, set())

    def test_a_python_without_regex_fails_at_the_start(self):
        cfg = {"tokenizer": {n: b"{}" for n in server.TOKENIZER_NEEDED}, "items": [], "start_lines": []}
        with mock.patch.dict(sys.modules, {"regex": None}), self.assertRaisesRegex(server.ModelError, "package regex"):
            sys.modules.pop("tokenizer", None)
            server.build_model(self.a(), cfg, None, False, set())

    def test_a_tree_without_tools_tokenizer_names_the_file_not_a_package(self):
        cfg = {"tokenizer": {n: b"{}" for n in server.TOKENIZER_NEEDED}, "items": [], "start_lines": []}
        with mock.patch.dict(sys.modules, {"tokenizer": None}), \
                self.assertRaisesRegex(server.ModelError, r"tools[/\\]tokenizer\.py is missing"):
            server.build_model(self.a(), cfg, None, False, set())

    def test_no_model_plan_without_an_engine_to_ask(self):
        self.assertIsNone(server.plan_of(self.a(mock_engine=True), [], []))


class EngineLogTail(unittest.TestCase):
    """Model entries that share one model file share its engine.log: one tail thread follows it, and a warning or
    error echoes once when any of the log's engines is ready."""

    def setUp(self):
        server._TAILED_LOGS.clear()
        server._LOG_ENGINES.clear()
        self.addCleanup(server._TAILED_LOGS.clear)
        self.addCleanup(server._LOG_ENGINES.clear)

    def cfg(self, log: Path) -> dict:
        return {"engine_bin": "engine", "args": ["--model", "/m/x.basalt"], "log": str(log), "model_name": "M",
                "arch": "qwen35moe", "tokenizer": {n: b"{}" for n in server.TOKENIZER_NEEDED},
                "items": [], "start_lines": [], "name_width": 2}

    def args(self, d: str):
        return mock.Mock(**{
            "gpu": None, "gpu_mode": None, "gpu_share": None, "mock_engine": False, "model": "/m/x.basalt",
            "engine_bin": "engine", "config": "c.json", "vision": "off", "alias": "X", "skipped": [], "grammar": False,
            "debug": False, "chat_template_file": None, "lazy": False, "more_samplers": "off",
            "gbnf_grammar": "off", "sampling_launch": {}, "media_cache": False, "vision_cache_mib": 0,
            "fit_max_tokens": False, "video_max_tokens": None, "idle_unload": 0, "idle_sleep": 0,
            "min_free_vram_mib": 0, "reasoning_budget_tokens": 0, "reasoning_wrap_up": "",
            "answer_room": False, "reasoning_effort": None, "terse": False, "thinking_loop_tokens": 0,
            "thinking_cycle_tokens": 0, "thinking_max_codeblocks": 0, "force_call_on_reopen": False,
            "max_running": 0, "script": ["hi"], "tokenizer": d})

    def test_shared_log_is_followed_once_and_any_ready_engine_echoes(self):
        threads = []

        class FakeThread:
            def __init__(self, target=None, args=(), kwargs=None, daemon=None):
                self.args, self.kwargs = args, kwargs or {}

            def start(self):
                threads.append(self)

        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_bytes(b"")
            a = self.args(d)
            logs = server.LogBuffer()
            tokmod = types.SimpleNamespace(Tokenizer=lambda *x, **k: ByteTokenizer())
            key = server._log_key(str(log))
            with mock.patch.object(server.threading, "Thread", FakeThread), \
                    mock.patch.dict(sys.modules, {"tokenizer": tokmod}):
                one = server.build_model(a, self.cfg(log), logs, False, set())
                two = server.build_model(a, self.cfg(log), logs, False, set())
                self.assertEqual(len(threads), 1)             # entries sharing one model log follow it once
                self.assertEqual(server._LOG_ENGINES[key], (one.engine, two.engine))
                echo = threads[0].kwargs["on_line"]
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    echo("basalt serve: warning: while unloaded", 100)
                self.assertEqual(out.getvalue(), "")          # neither engine loaded yet
                two.engine.known_ctx = 4096                   # not the one that started the tail, but sharing its log
                two.engine.loading = False
                two.engine.unloaded = False
                two.engine.log_ready_pos = 0
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    echo("basalt serve: warning: from the second entry", 100)
                self.assertEqual(out.getvalue(), "basalt serve: warning: from the second entry\n")
                # Unload keeps known_ctx. The old writer must not echo the next writer's startup warnings.
                two.engine.unload()
                one.engine.loading = True
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    echo("basalt serve: warning: loading the first entry", 180)
                self.assertEqual(out.getvalue(), "")


class Lazily(unittest.TestCase):
    def test_the_tokenizer_and_template_are_built_by_the_first_use_and_once(self):
        made = []
        tok = Lazy(lambda: made.append("tok") or ByteTokenizer())
        template = Lazy(lambda: made.append("template") or ChatTemplate.from_file(TEMPLATE))
        svc = Service(MockEngine(ByteTokenizer(), ["x"]), tok, template)
        self.assertEqual(made, [])
        svc.tok.encode("a")
        svc.tok.encode("b")
        self.assertEqual(made, ["tok"])
        svc.template.render([{"role": "user", "content": "hi"}], tools=None, add_generation_prompt=True)
        self.assertEqual(made, ["tok", "template"])
        self.assertIsNotNone(svc.literals)
        self.assertEqual(made, ["tok", "template"])


class Probes(unittest.TestCase):
    def test_parallel_map_keeps_order_and_is_bounded(self):
        live, peak, lock = [0], [0], threading.Lock()

        def work(x):
            with lock:
                live[0] += 1
                peak[0] = max(peak[0], live[0])
            time.sleep(0.02)
            with lock:
                live[0] -= 1
            return x * 2
        with mock.patch("os.cpu_count", return_value=3):
            self.assertEqual(parallel_map(work, list(range(12))), [x * 2 for x in range(12)])
        self.assertLessEqual(peak[0], 3)
        self.assertGreater(peak[0], 1)

    def test_parallel_map_raises_the_first_error_in_order(self):
        def work(x):
            if x in (2, 4):
                raise ValueError(f"bad {x}")
            return x
        with self.assertRaisesRegex(ValueError, "bad 2"):
            parallel_map(work, list(range(6)))

    def test_flag_probes_run_at_once_once_per_distinct_flag_group_and_keep_their_order(self):
        with tempfile.TemporaryDirectory() as d:
            conf = Path(d) / "c.json"
            conf.write_text(json.dumps({"version": 2, "engine": {"kv": "int8", "spec": 3}, "models": [
                {"model": "a.basalt", "alias": "A"}, {"model": "a.basalt", "alias": "A2"}, {"model": "b.basalt", "alias": "B"}]}))
            calls, lock = [], threading.Lock()
            pair = threading.Barrier(2, timeout=30)       # a probe waits for another one to be under way: one at a time cannot pass

            def refused(path, group):
                with lock:
                    calls.append((Path(path).name, tuple(group)))
                pair.wait()
                return group[0] == "--spec" and path.endswith("b.basalt")
            with mock.patch("os.cpu_count", return_value=4):
                out = config.model_settings(config.build_parser(), ["--config", str(conf)], refused)
        self.assertEqual(sorted(calls), sorted({("a.basalt", ("--kv", "int8")), ("a.basalt", ("--spec", "3")),
                                                ("b.basalt", ("--kv", "int8")), ("b.basalt", ("--spec", "3"))}))
        self.assertEqual([m[0].skipped for m in out], [[], [], ["--spec"]])
        self.assertEqual(out[2][2], ["--kv", "int8"])
        self.assertEqual(out[0][2], ["--kv", "int8", "--spec", "3"])


class GpuPlanStartup(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.pack = root / "model.basalt"
        self.pack.touch()
        self.out = self.enterContext(mock.patch.object(sys, "stdout", new_callable=io.StringIO))
        self.err = self.enterContext(mock.patch.object(sys, "stderr", new_callable=io.StringIO))
        self.enterContext(mock.patch.object(server, "serve", side_effect=AssertionError("opened the API")))
        self.argv = ["server", "--engine-bin", "engine", "--host", "127.0.0.1", "--port", "0"]

    def test_explicit_plan_prints_native_json_with_serving_options(self):
        plan = {"error": "", "memory": {"verdict": "fits"}}
        args = [*self.argv, "--model", str(self.pack), "--vision", "dynamic", "--kv", "int8", "--max-context", "196608",
                "--ple-io", "ram", "--gpu", "1,0", "--gpu-mode", "peer", "--gpu-share", "3,1", "--gpu-plan"]
        done = subprocess.CompletedProcess([], 0, json.dumps(plan) + "\n", "")
        with mock.patch.object(sys, "argv", args), mock.patch("serve.engine.vision.subprocess.run", return_value=done) as run:
            self.assertEqual(server.main(), 0)
        self.assertEqual(self.out.getvalue().splitlines(), [json.dumps(plan)])
        self.assertEqual(self.err.getvalue(), "")
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0],
                         ["engine", "--model", str(self.pack), "--serve", "--kv", "int8", "--max-context", "196608",
                          "--ple-io", "ram", "--vision", "--gpu-plan", "--gpu", "1,0", "--gpu-mode", "peer",
                          "--gpu-share", "3,1"])

    def test_planner_error_has_no_startup_or_model_load_message(self):
        done = subprocess.CompletedProcess([], 2, '{"error":"gpu: no GPU is visible"}\n', "")
        args = [*self.argv, "--model", str(self.pack), "--gpu-plan"]
        with mock.patch.object(sys, "argv", args), mock.patch("serve.engine.vision.subprocess.run", return_value=done):
            with self.assertRaises(SystemExit) as exc:
                server.main()
        self.assertEqual(exc.exception.code, 2)
        self.assertEqual(self.out.getvalue(), "")
        self.assertEqual(self.err.getvalue(), "[server] error: gpu: no GPU is visible\n")

    def test_dry_runs_are_not_forwarded_from_model_settings(self):
        config_path = self.pack.with_name("settings.json")
        config_path.write_text(json.dumps({"version": 2, "models": [{"model": self.pack.name, "gpu-plan": True}]}),
                               encoding="utf-8")
        with mock.patch.object(sys, "argv", [*self.argv, "--config", str(config_path)]), \
             mock.patch("serve.engine.vision.subprocess.run") as run:
            with self.assertRaises(SystemExit) as exc:
                server.main()
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("--gpu-plan is a command-line dry run for one explicit model", self.err.getvalue())
        run.assert_not_called()

    def test_dry_run_refuses_pool_placement_without_running_the_engine(self):
        args = [*self.argv, "--model", str(self.pack), "--gpu", "1,0", "--gpu-mode", "pool", "--gpu-plan"]
        with mock.patch.object(sys, "argv", args), mock.patch("serve.engine.vision.subprocess.run") as run:
            with self.assertRaises(SystemExit) as exc:
                server.main()
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("without --config, --mock-engine or --gpu-mode pool", self.err.getvalue())
        run.assert_not_called()


class ListFlags(unittest.TestCase):
    def run_engine(self, stdout="", code=0):
        done = subprocess.CompletedProcess([], code, stdout, "")
        return mock.patch("serve.config.subprocess.run", return_value=done)

    def test_the_flags_are_what_the_engine_prints(self):
        with self.run_engine("--kv\n--max-context\n") as run:
            self.assertEqual(config.engine_flags_of("/e/basalt"), {"--kv", "--max-context"})
        self.assertEqual(run.call_args.args[0], ["/e/basalt", "--list-flags"])

    def test_an_engine_that_cannot_list_its_flags_is_an_error_and_a_missing_one_is_unchecked(self):
        for out, code in (("", 2), ("--kv\n", 2), ("", 0)):
            with self.run_engine(out, code), self.assertRaisesRegex(ValueError, "does not list its flags"):
                config.engine_flags_of("/e/basalt")
        self.assertIsNone(config.engine_flags_of("/no/such/engine"))

    def test_the_build_is_what_the_engine_version_prints(self):
        for out, want in (("v0.10.0 (2b6848c5cb)\n", {"version": "0.10.0", "commit": "2b6848c5cb"}),
                          ("v0.10.0 (2b6848c5cb-dirty)\n", {"version": "0.10.0", "commit": "2b6848c5cb-dirty"}),
                          ("v0.10.0\n", {"version": "0.10.0", "commit": None}),      # built outside a git checkout
                          ("basalt\n", None), ("", None)):
            with self.run_engine(out) as run:
                self.assertEqual(config.engine_build_of("/e/basalt"), want, out)
        self.assertEqual(run.call_args.args[0], ["/e/basalt", "--version"])
        with self.run_engine("v0.10.0 (2b6848c5cb)\n", code=2):
            self.assertIsNone(config.engine_build_of("/e/basalt"))
        self.assertIsNone(config.engine_build_of("/no/such/engine"))

    def test_the_built_engine_lists_the_flags_its_parser_takes(self):
        binary = Path(__file__).resolve().parents[2] / "bin/basalt"
        if not binary.exists():
            self.skipTest("no built bin/basalt")
        known = config.engine_flags_of(str(binary))
        self.assertIn("--list-flags", known)
        self.assertIn("--gpu-plan", known)
        self.assertNotIn("--python", known)


class EffortPosition(unittest.TestCase):
    def args(self, **kw):
        base = dict(gpu=None, gpu_mode=None, gpu_share=None, mock_engine=False, model="/m/x.basalt", engine_bin="/e/basalt",
                    config="c.json", vision="off", alias="X", skipped=[], grammar=False, debug=False, more_samplers="off",
                    gbnf_grammar="off", fit_max_tokens=False, video_max_tokens=None, idle_unload=0, idle_sleep=0,
                    min_free_vram_mib=0, reasoning_budget_tokens=0, reasoning_wrap_up="model", answer_room="auto",
                    reasoning_effort=None, thinking_loop_tokens=0, thinking_max_codeblocks=0, force_call_on_reopen=False,
                    sampling_launch={}, max_running=0, max_running_cards=None, script=["ok"], lazy=False,
                    effort_position="start")
        return mock.Mock(**{**base, **kw})

    def files(self, system=8948):
        return {**{n: b"{}" for n in server.TOKENIZER_NEEDED}, "vocab.json": json.dumps({"system": system}).encode("utf-8")}

    def build(self, a, cfg, known):
        with mock.patch.object(server, "tokenizer_of", return_value=ByteTokenizer()), \
                mock.patch.object(server, "child_env", return_value={}), \
                mock.patch.object(server, "ProcessEngine") as proc, \
                mock.patch("builtins.print") as out:
            svc = server.build_model(a, cfg, None, False, known)
        return svc, proc, "\n".join(str(c) for c in out.call_args_list)

    def test_start_default_leaves_effort_at_top(self):
        cfg = {"tokenizer": self.files(), "arch": "qwen4exp", "model_name": "FN", "items": [], "start_lines": [],
               "engine_bin": "/e/basalt", "args": ["--model", "/m/x.basalt"]}
        svc, proc, printed = self.build(self.args(effort_position="start"), cfg, {"--tail-role-token"})
        self.assertFalse(svc.effort_end)
        self.assertNotIn("--tail-role-token", proc.call_args.args[1])
        self.assertNotIn("effort-position", printed)

    def test_end_passes_tail_role_token_on_supported_dialect(self):
        cfg = {"tokenizer": self.files(8948), "arch": "qwen4exp", "model_name": "FN", "items": [], "start_lines": [],
               "engine_bin": "/e/basalt", "args": ["--model", "/m/x.basalt"]}
        svc, proc, printed = self.build(self.args(effort_position="end"), cfg, {"--tail-role-token"})
        self.assertTrue(svc.effort_end)
        cmd = proc.call_args.args[1]
        idx = cmd.index("--tail-role-token")
        self.assertEqual(cmd[idx + 1], "8948")
        self.assertNotIn("effort-position", printed)

    def test_end_keeps_existing_tail_role_token_without_duplicate(self):
        for existing in (["--tail-role-token", "42"], ["--tail-role-token=42"]):
            with self.subTest(existing=existing):
                cfg = {"tokenizer": self.files(8948), "arch": "qwen4exp", "model_name": "FN", "items": [],
                       "start_lines": [], "engine_bin": "/e/basalt", "args": ["--model", "/m/x.basalt", *existing]}
                svc, proc, printed = self.build(self.args(effort_position="end"), cfg, {"--tail-role-token"})
                self.assertTrue(svc.effort_end)
                cmd = proc.call_args.args[1]
                self.assertEqual(sum(1 for w in cmd if w == "--tail-role-token" or w.startswith("--tail-role-token=")), 1)
                self.assertNotIn("8948", cmd)
                self.assertNotIn("effort-position", printed)

    def test_end_warns_when_engine_lacks_tail_role_token(self):
        for known in (set(), None):
            with self.subTest(known=known):
                cfg = {"tokenizer": self.files(8948), "arch": "qwen4exp", "model_name": "FN", "items": [],
                       "start_lines": [], "engine_bin": "/e/basalt", "args": ["--model", "/m/x.basalt"]}
                svc, proc, printed = self.build(self.args(effort_position="end"), cfg, known)
                self.assertFalse(svc.effort_end)
                self.assertNotIn("--tail-role-token", proc.call_args.args[1])
                self.assertIn("needs an engine with --tail-role-token", printed)

    def test_end_warns_when_vocab_lacks_valid_system_token(self):
        for raw in (b"{}", b'{"system": true}', b'{"system": -1}',
                    b'{"system": 9223372036854775808}', b'{"system": ' + b"9" * 5000 + b'}'):
            with self.subTest(raw=raw):
                files = {**{n: b"{}" for n in server.TOKENIZER_NEEDED}, "vocab.json": raw}
                cfg = {"tokenizer": files, "arch": "qwen4exp", "model_name": "FN", "items": [], "start_lines": [],
                       "engine_bin": "/e/basalt", "args": ["--model", "/m/x.basalt"]}
                svc, proc, printed = self.build(self.args(effort_position="end"), cfg, {"--tail-role-token"})
                self.assertFalse(svc.effort_end)
                self.assertNotIn("--tail-role-token", proc.call_args.args[1])
                self.assertIn("single 'system' token", printed)

    def test_end_warns_on_unsupported_dialects(self):
        for arch, proto in (("qwen4exp", "qwen4"), ("deepseek41", None)):
            with self.subTest(arch=arch, proto=proto):
                cfg = {"tokenizer": self.files(8948), "arch": arch, "chat_protocol": proto, "model_name": "M",
                       "items": [], "start_lines": [], "engine_bin": "/e/basalt", "args": ["--model", "/m/x.basalt"]}
                svc, proc, printed = self.build(self.args(effort_position="end"), cfg, {"--tail-role-token"})
                self.assertFalse(svc.effort_end)
                self.assertNotIn("--tail-role-token", proc.call_args.args[1])
                self.assertIn("not supported by the", printed)

    def test_end_with_mock_engine_respects_dialect(self):
        with tempfile.TemporaryDirectory() as d:
            a = self.args(mock_engine=True, effort_position="end", tokenizer=d)
            svc, _, printed = self.build(a, {"arch": "qwen4exp", "model_name": "FN"}, set())
            self.assertTrue(svc.effort_end)
            self.assertNotIn("effort-position", printed)
            svc4, _, printed4 = self.build(a, {"arch": "qwen4exp", "chat_protocol": "qwen4", "model_name": "Q4"}, set())
            self.assertFalse(svc4.effort_end)
            self.assertIn("not supported by the qwen4 dialect", printed4)

    def test_effort_tiers_cache_key_includes_effort_end(self):
        from serve.models.qwen import Qwen
        svc = service("FN")
        svc.dialect = Qwen()
        calls = []
        orig = svc.render_text

        def spy(messages, tools, kwargs):
            calls.append((svc.effort_end, kwargs))
            return orig(messages, tools, kwargs)

        with mock.patch.object(svc, "render_text", side_effect=spy):
            svc.effort_end = False
            svc.effort_tiers()
            n_first = len(calls)
            svc.effort_tiers()
            self.assertEqual(len(calls), n_first)
            svc.effort_end = True
            svc.effort_tiers()
            self.assertGreater(len(calls), n_first)
            self.assertEqual(svc._effort_probe[0][-1], True)

    def test_effort_position_defaults_to_start_and_command_line_wins(self):
        parser = config.build_parser()
        self.assertEqual(config.parse_settings(parser, [])[0].effort_position, "start")
        with tempfile.TemporaryDirectory() as d:
            cfg_path = Path(d) / "cfg.json"
            cfg_path.write_text(json.dumps({
                "version": config.CONFIG_VERSION, "engine": {"effort-position": "end"}, "models": [
                    {"model": "a.basalt"}, {"model": "b.basalt", "effort-position": "start"},
                    {"model": "c.basalt", "effort-position": "end"},
                ]}), encoding="utf-8")
            cli = ["--config", str(cfg_path)]
            self.assertEqual([a.effort_position for a, *_ in config.model_settings(parser, cli)], ["end", "start", "end"])
            self.assertEqual(
                [a.effort_position for a, *_ in config.model_settings(parser, cli + ["--effort-position", "start"])],
                ["start", "start", "start"])
            bad_path = Path(d) / "bad.json"
            bad_path.write_text(json.dumps({
                "version": config.CONFIG_VERSION, "server": {"effort-position": "end"},
                "models": [{"model": "a.basalt"}]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, '"engine" or in a model entry'):
                config.load_config_file(str(bad_path), parser)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            config.parse_settings(parser, ["--effort-position", "middle"])


class CacheHint(unittest.TestCase):
    """With more than one running conversation and no RAM conversation cache, the server says so once per model."""
    def startup_warnings(self, entry: dict, pool_cards: int = 1) -> tuple[list[str], list[str | None]]:
        with tempfile.TemporaryDirectory() as d:
            cfg_file = Path(d) / "config.json"
            cfg_file.write_text(json.dumps({"version": 2, "models": [{"model": "/m/x.basalt", **entry}]}),
                                encoding="utf-8")
            ((m, _, file_words, cli_words),) = config.model_settings(config.build_parser(), ["--config", str(cfg_file)])
        base = {"tokenizer": {n: b"{}" for n in server.TOKENIZER_NEEDED}, "args": file_words + cli_words, "items": [],
                "start_lines": [], "engine_bin": "/e/basalt", "arch": "qwen4exp", "model_name": "My model",
                "chat_protocol": None, "log": "/tmp/engine.log"}
        if pool_cards > 1:
            base["pool_plans"] = [{"devices": str(i), "cards": [{"smi": i, "visible": i}]} for i in range(pool_cards)]
            if m.max_running_cards:
                base["max_running_cards"] = list(m.max_running_cards)
        configs = server.replica_configs(base)
        with mock.patch.object(server, "tokenizer_of", return_value=ByteTokenizer()), mock.patch("builtins.print") as out:
            replicas = [server.build_model(m, c, None, len(configs) > 1, set()) for c in configs]
            server.warn_without_conversation_cache(replicas)
        warnings = [str(c.args[0]) for c in out.call_args_list if c.args and "conversation cache is off" in str(c.args[0])]
        slot_flags = [server.flag_value(r.engine.spawn[1], "--max-running") for r in replicas]
        return warnings, slot_flags

    def test_two_slots_without_a_cache_warn_at_startup(self):
        warnings, _ = self.startup_warnings({"max-running": 2})
        self.assertEqual(len(warnings), 1)
        self.assertIn("displaced conversations", warnings[0])
        self.assertIn("--conversation-cache-mib", warnings[0])

    def test_one_slot_is_quiet(self):
        for entry in ({}, {"max-running": 1}):
            with self.subTest(entry=entry):
                self.assertEqual(self.startup_warnings(entry)[0], [])

    def test_pool_replicas_warn_once_for_both_spellings(self):
        for setting, expected_flags in ((1, ["1", "1"]), ("1,1", ["1", "1"]), (2, ["2", "2"]), ("2,2", ["2", "2"])):
            with self.subTest(max_running=setting):
                warnings, slot_flags = self.startup_warnings({"gpu": "0,1", "gpu-mode": "pool", "max-running": setting},
                                                             pool_cards=2)
                self.assertEqual(slot_flags, expected_flags)
                self.assertEqual(len(warnings), 1)

    def test_a_ram_cache_silences_it(self):
        self.assertEqual(self.startup_warnings({"max-running": 4, "conversation-cache-mib": 1024})[0], [])
        for setting in (1, "1,1", 2, "2,2"):
            with self.subTest(max_running=setting):
                warnings, _ = self.startup_warnings({"gpu": "0,1", "gpu-mode": "pool", "max-running": setting,
                                                     "conversation-cache-mib": 1024}, pool_cards=2)
                self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()
