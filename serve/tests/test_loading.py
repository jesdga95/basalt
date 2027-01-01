"""One loading state and one wait path: the start-up load, a lazy first request, POST /load, a wake from sleep and a
reload after an idle unload all show state "loading" in /metrics, hold the requests that arrive meanwhile, serve them
normally after, and give them the load's error in the API's own shape when it fails."""
import json
import re
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve import ROOT
from serve.engine.errors import EngineStartError
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.server import open_when_ready
from serve.service import Service
from serve.util.lazy import Lazy
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class GatedEngine(ProcessEngine):
    """Not loaded until restart(), which waits for `go`; wake() waits too. Replies come from the mock engine."""
    takes_text = False

    def __init__(self, tok, loaded=False):
        self.reply = MockEngine(tok, "Hello.", max_context=4096)
        self.max_context, self.info, self.last = 4096, {}, {}
        self.asleep, self.unloaded, self.progress, self.restore_s = False, not loaded, None, 0.0
        self.up = loaded
        self.go, self.entered, self.fail = threading.Event(), threading.Event(), None
        self.load_status = {"percent": 42, "gib": 12.3}
        self.restarts = 0

    def alive(self):
        return self.up

    def restart(self, tries=3):
        self.tries = tries
        self.entered.set()
        self.go.wait(10)
        if self.fail:
            raise EngineStartError(self.fail, None)
        self.up, self.unloaded = True, False
        self.restarts += 1

    def unload(self):
        self.up, self.unloaded = False, True

    def wake(self, timeout=120.0, vram_check=None):
        self.entered.set()
        self.go.wait(10)
        self.asleep = False
        return {}

    def generate(self, *args, **kwargs):
        yield from self.reply.generate(*args, **kwargs)


class Loading(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = GatedEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.engine.go.set()
        self.httpd.shutdown()
        self.httpd.server_close()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as r:
            return json.loads(r.read().decode())

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def chat(self):
        return self.post("/v1/chat/completions", {"model": self.svc.model, "max_tokens": 8,
                                                  "messages": [{"role": "user", "content": "hi"}]})

    def in_thread(self, fn):
        out = []
        t = threading.Thread(target=lambda: out.append(fn()), daemon=True)
        t.start()
        return t, out

    def wait_loading(self, kind="weights"):
        self.assertTrue(self.engine.entered.wait(5))
        live = self.get("/metrics")["live"]
        self.assertEqual(live["state"], "loading")
        self.assertEqual(live["load"]["kind"], kind)
        status = self.get("/v1/status")
        self.assertTrue(status["loading"])
        if kind == "weights":
            self.assertEqual(live["load"]["percent"], 42)
            self.assertEqual(live["load"]["gib"], 12.3)
            self.assertEqual(status["load"]["percent"], 42)
        else:
            self.assertNotIn("percent", live["load"])
        self.assertTrue(self.get("/health")["loading"])
        self.assertEqual(self.get("/v1/models")["data"][0]["status"]["value"], "loading")

    def finish(self, t, out):
        self.engine.go.set()
        t.join(10)
        code, body = out[0]
        self.assertEqual(code, 200)
        self.assertIn(body["choices"][0]["finish_reason"], ("stop", "length"))
        self.assertEqual(self.get("/metrics")["live"]["state"], "idle")
        self.assertIsNone(self.get("/metrics")["live"]["load"])

    def test_start_up_load_serves_the_page_and_holds_requests_until_loaded(self):
        ready = threading.Event()
        self.svc.on_loaded = ready.set
        self.svc.start_load()
        t, out = self.in_thread(self.chat)               # sent during the load
        self.wait_loading()
        with urllib.request.urlopen(self.base + "/", timeout=5) as r:     # the page is up
            self.assertEqual(r.status, 200)
        self.assertTrue(t.is_alive())                    # held, not answered
        self.finish(t, out)
        self.assertTrue(ready.wait(5))

    def test_start_up_and_first_request_share_the_text_factories(self):
        tok, template = self.svc.tok, self.svc.template
        making, joined, release = threading.Event(), threading.Event(), threading.Event()
        made = []

        class Watched(Lazy):
            def get(self):
                if making.is_set():
                    joined.set()
                return super().get()

        def make_tok():
            made.append("tok")
            making.set()
            release.wait(10)
            return tok

        self.svc.tok = Watched(make_tok)
        self.svc.template = Lazy(lambda: made.append("template") or template)
        start, _ = self.in_thread(self.svc.start_load)
        try:
            self.assertTrue(making.wait(5))
            self.assertTrue(self.engine.entered.wait(5))
            request, got = self.in_thread(lambda: self.svc.tok)
            self.assertTrue(joined.wait(5))
        finally:
            release.set()
        start.join(5)
        request.join(5)
        self.assertFalse(start.is_alive())
        self.assertEqual(made, ["tok", "template"])
        self.assertEqual(got, [tok])
        self.assertIs(self.svc.template, template)
        self.assertEqual(made, ["tok", "template"])

    def test_start_up_leaves_a_failed_text_factory_for_the_request_to_retry(self):
        tok = self.svc.tok
        calls = []

        def make_tok():
            calls.append("tok")
            if len(calls) == 1:
                raise ValueError("first attempt")
            return tok

        self.svc.tok = Lazy(make_tok)
        self.svc.start_load()
        self.assertEqual(calls, ["tok"])
        self.assertIs(self.svc.tok, tok)
        self.assertEqual(calls, ["tok", "tok"])

    def test_open_waits_for_the_load_and_fires_once(self):
        opened, ready = [], threading.Event()
        self.svc.on_loaded = ready.set
        open_when_ready(self.svc, "http://x/", opener=opened.append)
        self.svc.start_load()
        self.assertTrue(self.engine.entered.wait(5))
        self.assertEqual(opened, [])                     # still loading
        self.engine.go.set()
        self.assertTrue(ready.wait(5))
        self.svc.on_loaded()                             # a later load or wake does not open it again
        self.assertEqual(opened, ["http://x/"])

    def test_open_does_not_fire_when_the_load_fails(self):
        opened = []
        open_when_ready(self.svc, "http://x/", opener=opened.append)
        self.engine.fail = "no model"
        self.svc.start_load()
        self.assertTrue(self.engine.entered.wait(5))
        self.engine.go.set()
        deadline = time.time() + 5
        while self.svc.boot_error is None and time.time() < deadline:
            time.sleep(0.05)
        self.assertIsNotNone(self.svc.boot_error)
        self.assertEqual(opened, [])

    def test_open_is_immediate_without_a_start_up_load(self):
        opened = []
        open_when_ready(self.svc, "http://x/", now=True, opener=opened.append)
        self.assertEqual(opened, ["http://x/"])

    def test_start_up_load_streams_after_the_wait(self):
        self.svc.start_load()
        body = {"model": self.svc.model, "max_tokens": 8, "stream": True,
                "messages": [{"role": "user", "content": "hi"}]}
        got = []

        def stream():
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=15) as r:
                got.append(r.read().decode())
        t = threading.Thread(target=stream, daemon=True)
        t.start()
        self.wait_loading()
        self.engine.go.set()
        t.join(10)
        self.assertIn("data: [DONE]", got[0])
        self.assertIn('"finish_reason": "stop"', got[0])

    def test_failed_start_up_load_answers_waiting_requests_in_each_apis_shape(self):
        self.engine.fail = "the engine exited before it was ready"
        loaded = []
        self.svc.on_loaded = lambda: loaded.append(1)
        self.svc.start_load()
        results = {}

        def call(name, path, body):
            results[name] = self.post(path, body)
        msgs = [{"role": "user", "content": "hi"}]
        calls = {"openai": ("/v1/chat/completions", {"model": self.svc.model, "messages": msgs, "max_tokens": 8}),
                 "anthropic": ("/v1/messages", {"model": self.svc.model, "messages": msgs, "max_tokens": 8}),
                 "responses": ("/v1/responses", {"model": self.svc.model, "input": "hi", "max_output_tokens": 8})}
        threads = [threading.Thread(target=call, args=(n, *a), daemon=True) for n, a in calls.items()]
        for t in threads:
            t.start()
        self.assertTrue(self.engine.entered.wait(5))
        time.sleep(0.3)
        self.engine.go.set()
        for t in threads:
            t.join(10)
        for name in calls:
            code, body = results[name]
            self.assertEqual(code, 503, name)
            self.assertIn("before it was ready", json.dumps(body), name)
        self.assertIsNotNone(self.svc.boot_error)
        self.assertEqual(loaded, [])                     # a failed load announces nothing
        self.assertEqual(self.engine.restarts, 0)        # waiters did not start it again
        self.assertEqual(self.engine.tries, 1)           # the start-up load tries once

    def test_lazy_first_request_loads_through_the_same_state(self):
        loaded = []
        self.svc.on_loaded = lambda: loaded.append(1)
        t, out = self.in_thread(self.chat)               # no start_load: the request loads it
        self.wait_loading()
        self.assertEqual(self.engine.tries, 3)           # a reload keeps the retries
        self.assertEqual(loaded, [])                     # the weights line waits for the load to end
        self.finish(t, out)
        self.assertEqual(loaded, [1])

    def test_post_load_waits_in_the_same_state(self):
        t, out = self.in_thread(lambda: self.post("/load", {}))
        self.wait_loading()
        self.engine.go.set()
        t.join(10)
        self.assertEqual(out[0][0], 200)
        self.assertEqual(self.get("/metrics")["live"]["state"], "idle")

    def test_wake_from_sleep_loads_through_the_same_state(self):
        self.engine.up, self.engine.unloaded, self.engine.asleep = True, False, True
        self.assertEqual(self.get("/metrics")["live"]["state"], "asleep")
        t, out = self.in_thread(self.chat)
        self.wait_loading("wake")
        self.finish(t, out)

    def test_reload_after_idle_unload_loads_through_the_same_state(self):
        self.engine.up, self.engine.unloaded = True, False
        self.assertEqual(self.svc.unload(), "unloaded")
        self.assertEqual(self.get("/metrics")["live"]["state"], "unloaded")
        t, out = self.in_thread(self.chat)
        self.wait_loading()
        self.finish(t, out)

    def get_status(self, path):
        try:
            with urllib.request.urlopen(self.base + path, timeout=15) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def test_props_and_v1_load_sent_mid_load_wait_for_it(self):
        self.engine.unloaded = False                     # as a ProcessEngine is while its start runs
        self.svc.start_load()
        calls = {"props": lambda: self.get_status("/props"), "v1_load": lambda: self.post("/v1/load", {})}
        threads = {n: self.in_thread(f) for n, f in calls.items()}
        self.wait_loading()
        time.sleep(0.3)
        for t, _ in threads.values():
            self.assertTrue(t.is_alive())                # held, not refused
        self.engine.go.set()
        for t, _ in threads.values():
            t.join(10)
        for n, (_, out) in threads.items():
            self.assertEqual(out[0][0], 200, n)
        self.assertEqual(threads["props"][1][0][1]["total_slots"], self.svc.slot_stats()["total"])
        self.assertEqual(threads["v1_load"][1][0][1]["status"], "loaded")

    def test_props_sent_mid_load_gets_the_failed_loads_503(self):
        self.engine.fail = "the engine exited before it was ready"
        self.engine.unloaded = False
        self.svc.start_load()
        t, out = self.in_thread(lambda: self.get_status("/props"))
        self.assertTrue(self.engine.entered.wait(5))
        time.sleep(0.3)
        self.engine.go.set()
        t.join(10)
        self.assertEqual(out[0][0], 503)
        self.assertIn("before it was ready", json.dumps(out[0][1]))

    def test_ui_shows_the_loading_text(self):
        js = "\n".join((ROOT / "serve/web" / f).read_text(encoding="utf-8") for f in ("console-kit.js", "console-panes.js", "console-experts.js", "app.js"))
        en = (ROOT / "serve/web/i18n-en.js").read_text(encoding="utf-8")   # the English source strings live in the dictionary
        self.assertIn("\"Loading\"", en)
        self.assertIn("Waking up", en)
        self.assertIsNone(re.search(r"—", js))      # no em dashes in UI text
        self.assertIn('data-s="loading"', (ROOT / "serve/web/app.css").read_text(encoding="utf-8").replace(
            "[data-s=\"loading\"]", 'data-s="loading"'))


class HealthWhileLoading(unittest.TestCase):
    """--health-loading 503: /health answers 503 with the load in the shape a front proxy reads, then 200; the page
    still gets its JSON meanwhile; without the flag the answer stays 200 (the tests above read it with urlopen)."""
    HEADER = "Retry-After"

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = GatedEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        self.svc.health_loading_503 = True                   # what --health-loading 503 sets on the shared settings
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.engine.go.set()
        self.httpd.shutdown()
        self.httpd.server_close()

    def health(self, path="/health"):
        try:
            with urllib.request.urlopen(self.base + path, timeout=5) as r:
                return r.status, dict(r.headers), json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), json.loads(e.read().decode())

    def test_start_up_load_answers_503_with_the_progress_then_200(self):
        self.svc.start_load()
        self.assertTrue(self.engine.entered.wait(5))
        code, headers, body = self.health()
        self.assertEqual(code, 503)
        self.assertEqual(body["status"], "loading")
        self.assertEqual(body["message"], "loading the model's weights")
        self.assertAlmostEqual(body["progress"], 0.42)
        self.assertEqual(body["percent"], 42)
        self.assertTrue(body["loading"])
        self.assertFalse(body["loaded"])
        self.assertEqual(body["service"], "basalt")
        self.assertTrue(headers.get(self.HEADER))
        self.assertIn("api_key", body)                        # the page's first fetch reads this field; the body keeps it
        api_code, api_headers, api_body = self.health("/api/health")
        self.assertEqual(api_code, code)
        self.assertEqual(api_headers.get(self.HEADER), headers[self.HEADER])
        self.assertEqual(api_body, body)
        self.engine.go.set()
        deadline = time.time() + 5
        while not self.svc.loaded() and time.time() < deadline:
            time.sleep(0.02)
        code, _, body = self.health()
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["loaded"])
        self.assertNotIn("progress", body)

    def test_an_idle_unloaded_model_is_not_a_load(self):
        self.svc.health_loading_503 = True
        code, _, body = self.health()                       # never loaded, no load under way: as before the flag
        self.assertEqual(code, 200)
        self.assertFalse(body["loaded"])
        self.assertFalse(body["loading"])
        self.assertNotIn("progress", body)

    def test_the_message_names_what_loads_now(self):
        self.svc.start_load()
        self.assertTrue(self.engine.entered.wait(5))
        self.engine.load_status = {"kind": "ngram", "percent": 7, "gib": 1.4}     # the engine's line for the table
        code, _, body = self.health()
        self.assertEqual(code, 503)
        self.assertEqual(body["message"], "loading the n-gram table")
        self.assertAlmostEqual(body["progress"], 0.07)
        self.engine.load_status = {"percent": 42, "gib": 12.3}                   # and its line for the weights
        self.assertEqual(self.health()[2]["message"], "loading the model's weights")


if __name__ == "__main__":
    unittest.main()
