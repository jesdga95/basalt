"""GET /metrics and GET /api/logs - what the stats page reads - and the telemetry behind /metrics' hardware."""
import collections
import ctypes
import json
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.util import telemetry
from serve.frontend import ChatTemplate
from serve.util.logbuf import LogBuffer
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.handler import serve
from serve.service_core import RATE_SAMPLES, REQUESTS_SHOWN
from serve.service import Service
from serve.util.text import ByteTokenizer
from serve.engine.vision import gpus_in_play
from serve.util.telemetry import GPU_KEYS, Telemetry

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class Clocked(MockEngine):
    """The mock engine with a DONE line's figures, as ProcessEngine keeps them."""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        n = 0
        try:
            for t in super().generate(ids, max_new, sampling, cancel, embeddings):
                n += 1
                yield t
        finally:
            self.last = {"generated": n, "prompt_tokens": len(ids), "prompt_ms": 40.0, "decode_ms": 20.0 * n,
                         "finish": "stop", "reused": 3, "hits": 9, "lookups": 10, "drafts_offered": 4,
                         "drafts_accepted": 2}


class Http(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = Clocked(tok, "Thought.</think>\n\nHello.", max_context=16384)
        self.engine.info = {"kv": "fp8", "expert_slots": 100}
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        self.svc.build = {"version": "1.2.3", "commit": "4503d9a78a"}     # the binary's --version, read once at start
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def call(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def ask(self, path):
        body = {"model": "basalt", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}
        if path == "/v1/responses":
            body = {"model": "basalt", "input": "hi"}
        self.assertEqual(self.call(path, body)[0], 200)

    # --- /metrics
    def test_the_contract(self):
        code, m = self.call("/metrics")
        self.assertEqual(code, 200)
        self.assertEqual(set(m), {"engine", "live", "requests", "best", "totals", "conversation", "experts_map", "hardware", "hardware_static",
                                 "history", "gaps", "models", "swap", "started", "build"})
        self.assertEqual(m["build"], {"version": "1.2.3", "commit": "4503d9a78a"})
        self.assertEqual(m["started"], int(self.svc.started_at))
        self.assertEqual(m["best"], {})
        self.assertEqual((m["engine"]["model"], m["engine"]["max_context"]), (self.svc.model, 16384))
        self.assertEqual((m["engine"]["kv"], m["engine"]["expert_slots"]), ("fp8", 100))
        self.assertEqual(set(m["live"]), {"state", "load", "queued", "slots", "queue", "prompt_tokens", "generated", "elapsed_s",
                                          "tok_s", "phase", "prefill_tok_s_mean", "kv", "preempted"})
        self.assertEqual(m["live"]["queue"], [])
        self.assertEqual((m["live"]["state"], m["live"]["queued"]), ("idle", 0))
        self.assertEqual(m["requests"], [])
        self.assertEqual(set(m["hardware"]), {"gpus", "cpu", "ram_used", "ram_total", "disk_read_mb", "disk_hist", "cpu_ccd",
                                              "ram_parts"})
        self.assertIsInstance(m["hardware"]["gpus"], list)
        self.assertEqual(set(m["hardware_static"]), {"gpus", "cpu_name", "cores", "threads", "driver", "cuda"})
        self.assertEqual(set(m["history"]), {"tok_s", "prefill_tok_s_mean", "slot_tok_s", "gpus"})

    def test_the_expert_total_is_reported_with_or_without_spill(self):
        self.engine.info = {"expert_slots": 24576, "spill_experts": 0, "spill_total": 24576, "spill_bytes": 0}
        e = self.call("/metrics")[1]["engine"]
        self.assertEqual((e["expert_slots"], e["expert_total"], e["spill"]), (24576, 24576, None))
        self.engine.info = {"expert_slots": 9, "spill_experts": 320, "spill_total": 15360, "spill_bytes": 5}
        e = self.call("/metrics")[1]["engine"]
        self.assertEqual((e["expert_total"], e["spill"]["experts"]), (15360, 320))
        self.engine.info = {"expert_slots": 9}                       # an engine that reports no total
        self.assertIsNone(self.call("/metrics")[1]["engine"]["expert_total"])

    def test_a_dense_model_reports_its_host_weights(self):
        self.engine.info = {"gpu_weight_bytes": 19756849562, "host_weight_bytes": 0, "host_embedding_bytes": 2576980378, "host_vision_bytes": 900000000, "spill_experts": 0, "spill_total": 0, "spill_bytes": 0}
        e = self.call("/metrics")[1]["engine"]
        self.assertEqual((e["host_weight_bytes"], e["host_embedding_bytes"], e["expert_total"], e["spill"]), (0, 2576980378, 0, None))
        js = "\n".join((TEMPLATE.parent / "web" / f).read_text(encoding="utf-8") for f in ("console-kit.js", "console-panes.js", "console-experts.js", "app.js"))
        en = (TEMPLATE.parent / "web/i18n-en.js").read_text(encoding="utf-8")   # English wording lives in the dictionary
        self.assertIn("num(eng.host_weight_bytes)", js)          # the page tells a dense model by the field only it reports
        self.assertIn("function drawWeights", js)
        self.assertEqual(self.call("/metrics")[1]["engine"]["host_vision_bytes"], 900000000)
        self.assertEqual(self.call("/metrics")[1]["engine"]["gpu_weight_bytes"], 19756849562)
        self.assertIn("eng.gpu_weight_bytes", js)                # the VRAM segment of the Weights bar
        self.assertIn('"On the GPU"', en)
        self.assertNotIn("Vision encoder in RAM", js)

    def test_the_experts_card_reads_the_engine_when_there_is_no_ledger(self):
        js = "\n".join((TEMPLATE.parent / "web" / f).read_text(encoding="utf-8") for f in ("console-kit.js", "console-panes.js", "console-experts.js", "app.js"))
        en = (TEMPLATE.parent / "web/i18n-en.js").read_text(encoding="utf-8")   # English wording lives in the dictionary
        self.assertIn("eng.expert_slots >= eng.expert_total", js)
        self.assertIn("All in VRAM", en)

    def test_prefill_tok_s_mean_drops_to_zero_when_live_req_starts_decoding(self):
        self.engine.prefill_tok_s_mean = 8544.7
        self.svc.status.update(busy=True, first_token=None)
        self.svc.live_reqs[1] = ({"busy": True, "first_token": None}, None)
        self.assertEqual(self.svc._prefill_tok_s_mean(), 8544.7)
        # Streaming/parallel path sets first_token on live_reqs[rid], leaving outer status.first_token None
        self.svc.live_reqs[1] = ({"busy": True, "first_token": 123.4}, None)
        self.assertEqual(self.svc._prefill_tok_s_mean(), 0.0)
        self.svc.live_reqs.clear()
        self.svc.status.update(busy=False, first_token=None)

    def test_the_context_stays_through_a_restart(self):
        self.engine.max_context, self.engine.known_ctx = 0, 16384    # a start under way: no READY yet
        self.assertEqual(self.call("/metrics")[1]["engine"]["max_context"], 16384)
        self.engine.max_context = 32768                              # the new READY wins
        self.assertEqual(self.call("/metrics")[1]["engine"]["max_context"], 32768)
        self.engine.max_context = 0
        del self.engine.known_ctx                                    # never started: nothing to report
        self.assertEqual(self.call("/metrics")[1]["engine"]["max_context"], 0)

    def test_requests_have_an_id_and_the_path(self):
        paths = ["/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/chat/completions"]
        for path in paths:
            self.ask(path)
        rows = self.call("/metrics")[1]["requests"]
        self.assertEqual([r["id"] for r in rows], ["r_0004", "r_0003", "r_0002", "r_0001"])      # newest first
        self.assertEqual([r["path"] for r in rows], paths[::-1])
        self.assertEqual(set(rows[0]), {"id", "path", "slot", "time", "duration_s", "finish", "prompt_tokens", "reused",
                                        "output_tokens", "decode_tok_s", "prompt_ms", "hit_rate",
                                        "pcie_share", "ssd_share", "drafts_offered", "drafts_accepted", "ttft_s", "draft_len"})
        self.assertEqual((rows[0]["reused"], rows[0]["hit_rate"], rows[0]["drafts_accepted"]), (3, 0.9, 2))
        self.assertEqual(rows[0]["slot"], 0)
        self.assertGreaterEqual(rows[0]["ttft_s"], 0)
        self.assertIsNone(rows[0]["draft_len"])                     # the mock engine reports no windows
        self.assertEqual(rows[0]["finish"], "stop")

    def test_only_the_newest_are_listed(self):
        for _ in range(REQUESTS_SHOWN + 3):
            self.ask("/v1/chat/completions")
        rows = self.call("/metrics")[1]["requests"]
        self.assertEqual(len(rows), 12)
        self.assertEqual(rows[0]["id"], f"r_{REQUESTS_SHOWN + 3:04d}")

    def test_best_keeps_the_fastest_big_enough_request(self):
        rows = [{"id": "r_0001", "time": 1.0, "output_tokens": 300, "decode_tok_s": 100.0, "prompt_tokens": 9000,
                 "reused": 1000, "prompt_ms": 2000.0},
                {"id": "r_0002", "time": 2.0, "output_tokens": 100, "decode_tok_s": 500.0, "prompt_tokens": 5000,
                 "reused": 2000, "prompt_ms": 100.0},                      # too short for either
                {"id": "r_0003", "time": 3.0, "output_tokens": 256, "decode_tok_s": 120.0, "prompt_tokens": 100,
                 "reused": None, "prompt_ms": 10.0},
                {"id": "r_0004", "time": 4.0, "output_tokens": 0, "decode_tok_s": None, "prompt_tokens": 197798,
                 "reused": 0, "prompt_ms": 9.1}]          # a whole prompt beside one run's read time: no record
        for r in rows:
            self.svc._note_best(r)
        best = self.call("/metrics")[1]["best"]
        self.assertEqual(best["decode"], {"tok_s": 120.0, "id": "r_0003", "time": 3.0, "output_tokens": 256})
        self.assertEqual(best["prefill"], {"tok_s": 4000.0, "id": "r_0001", "time": 1.0, "read_tokens": 8000})

    def test_best_belongs_to_the_engine_that_made_it(self):
        self.svc._note_best({"id": "r_0001", "time": 1.0, "output_tokens": 300, "decode_tok_s": 400.0,
                             "prompt_tokens": 9000, "reused": 0, "prompt_ms": 1000.0})
        self.assertEqual(set(self.call("/metrics")[1]["best"]), {"decode", "prefill"})
        self.engine.gen = 2                       # a restarted engine: another model, other flags, a crash
        self.assertEqual(self.call("/metrics")[1]["best"], {})

    def test_a_request_waiting_for_the_single_stream_is_queued(self):
        self.engine.delay = 0.05
        body = {"model": "basalt", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}
        ts = [threading.Thread(target=self.call, args=(p, body)) for p in ("/v1/chat/completions", "/v1/messages")]
        ts[0].start()
        end = time.time() + 5
        while self.call("/metrics")[1]["live"]["state"] == "idle":
            self.assertLess(time.time(), end)
            time.sleep(0.01)
        ts[1].start()
        while not self.call("/metrics")[1]["live"]["queue"]:
            self.assertLess(time.time(), end)
            time.sleep(0.01)
        q = self.call("/metrics")[1]["live"]["queue"]
        self.assertEqual(len(q), 1)
        self.assertEqual((q[0]["api"], q[0]["model"]), ("anthropic", "basalt"))
        self.assertGreater(q[0]["prompt_tokens"], 0)
        for t in ts:
            t.join(20)
        self.assertEqual(self.call("/metrics")[1]["live"]["queue"], [])
        self.assertEqual(self.svc.waiting, {})

    def test_the_removed_endpoints_are_gone(self):
        for path in ("/api/requests", "/settings", "/config", "/mcp"):
            self.assertEqual(self.call(path)[0], 404, path)

    def test_both_urls_serve_the_one_shell(self):
        pages = {}
        for path in ("/", "/?x=1", "/api-monitor", "/api-monitor/", "/api-monitor?id=1", "/#tab=logs"):
            with urllib.request.urlopen(self.base + path, timeout=10) as r:
                self.assertEqual(r.status, 200, path)
                self.assertTrue(r.headers["Content-Type"].startswith("text/html"), path)
                pages[path] = r.read()
        self.assertEqual(len(set(pages.values())), 1)        # one document, whichever URL
        body = pages["/"]
        for part in (b"web/app.js", b"web/monitor.js", b"web/shell.js", b'id="view-console"', b'id="view-requests"'):
            self.assertIn(part, body)

    def test_monitor_keeps_timings_with_the_request_that_ran(self):
        body = {"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}
        self.assertEqual(self.call("/v1/messages", body)[0], 200)
        self.assertEqual(self.call("/v1/chat/completions", {**body, "messages": []})[0], 400)
        timed, rejected = list(self.svc.monitor.records)
        self.assertEqual(self.call("/api/monitor?id=" + timed["id"])[1]["timings"]["predicted_per_second"], 50)
        self.assertEqual(self.call("/api/monitor?id=" + rejected["id"])[1]["timings"], {})

    def test_monitor_reads_responses_terminal_event_timings(self):
        # Streaming /v1/responses terminal events carry top-level timings (PR #4820); Monitor must record them on both
        # response.completed and response.incomplete, overriding any earlier note_timings fallback and copying the dict.
        for kind, terminal_rate in (("response.completed", 75.0), ("response.incomplete", 60.0)):
            rec = self.svc.monitor.begin("/v1/responses", {"model": "basalt", "input": "hi", "stream": True})
            self.svc.monitor.note_timings({"predicted_per_second": 25.0, "predicted_n": 2})
            payload = {"predicted_per_second": terminal_rate, "predicted_n": 4}
            events = [
                {"type": "response.created", "response": {"id": "resp_1"}, "timings": {"predicted_per_second": 999.0}},
                {"type": "response.output_text.delta", "delta": "hi"},
                {"type": kind, "response": {"id": "resp_1", "usage": {"input_tokens": 3, "output_tokens": 4}},
                 "timings": payload},
            ]
            self.assertEqual(list(self.svc.monitor.capture(events, "responses")), events)
            payload["predicted_per_second"] = 1.0   # caller mutation must not alter the recorded copy
            self.svc.monitor.finish()
            detail = self.call("/api/monitor?id=" + rec["id"])[1]
            self.assertEqual(detail["timings"]["predicted_per_second"], terminal_rate)
            self.assertEqual(detail["timings"]["predicted_n"], 4)
            self.assertEqual(detail["usage"], {"input_tokens": 3, "output_tokens": 4})

        # A subsequent request whose terminal event has no timings keeps its own note_timings fallback.
        rec = self.svc.monitor.begin("/v1/responses", {"model": "basalt", "input": "hi", "stream": True})
        self.svc.monitor.note_timings({"predicted_per_second": 25.0, "predicted_n": 2})
        events = [
            {"type": "response.output_text.delta", "delta": "ok"},
            {"type": "response.completed", "response": {"id": "resp_2", "usage": {"input_tokens": 2, "output_tokens": 1}}},
        ]
        self.assertEqual(list(self.svc.monitor.capture(events, "responses")), events)
        self.svc.monitor.finish()
        detail = self.call("/api/monitor?id=" + rec["id"])[1]
        self.assertEqual(detail["timings"], {"predicted_per_second": 25.0, "predicted_n": 2})

    def test_api_monitor_shell_and_empty_trace(self):
        with urllib.request.urlopen(self.base + "/api-monitor", timeout=10) as r:
            self.assertEqual(r.status, 200)
            self.assertIn(b"monitor.js", r.read())          # the page is inert without the API, hence no auth
        status, body = self.call("/api/monitor")
        self.assertEqual(status, 200)
        self.assertIsInstance(body["requests"], list)       # always on: no switch and no off state
        self.assertNotIn("enabled", body)
        self.assertNotIn("api_monitor", self.call("/health")[1])
        self.assertEqual(self.call("/api/monitor?id=deadbeef0000")[0], 404)

    # --- /api/logs
    def state_event(self, response):
        self.assertEqual(response.readline(), b"event: state\n")
        data = json.loads(response.readline().removeprefix(b"data: "))
        self.assertEqual(response.readline(), b"\n")
        return data

    def test_ui_stream_combines_metrics_and_slots(self):
        with urllib.request.urlopen(self.base + "/api/state/stream", timeout=3) as r:
            self.assertEqual(r.headers["Content-Type"], "text/event-stream")
            first = self.state_event(r)
            self.assertEqual(first["slots"], self.call("/slots")[1])
            self.assertEqual(first["engine"], self.call("/metrics")[1]["engine"])
            self.assertIn("models", first)
            self.assertIn("history", first)
            self.state_event(r)  # periodic snapshot on the same connection
            self.httpd.ui_state.close()
            self.assertEqual(r.read(), b"")

    def test_ui_stream_publishes_request_changes_before_periodic_tick(self):
        state = self.httpd.ui_state
        with urllib.request.urlopen(self.base + "/api/state/stream", timeout=3) as r:
            self.state_event(r)
            with self.svc.status_lock:
                self.svc.status["queued"] = 1
            started = time.monotonic()
            data = self.state_event(r)
            self.assertEqual(data["live"]["queued"], 1)
            self.assertLess(time.monotonic() - started, .8)
            with state.cv:
                version = state.version
            with urllib.request.urlopen(self.base + "/api/state/stream", timeout=3) as other:
                self.assertEqual(self.state_event(other)["live"]["queued"], 1)
                with state.cv:
                    self.assertEqual(state.version, version)  # clients share the published frame

    def test_ui_stream_auth_and_client_limit(self):
        self.svc.api_key = "secret"
        self.assertEqual(self.call("/api/state/stream")[0], 401)
        state = self.httpd.ui_state
        self.assertIsNone(state.worker)
        for _ in range(8):
            self.assertTrue(state.clients.acquire(blocking=False))
        try:
            self.assertEqual(self.call("/api/state/stream", headers={"Authorization": "Bearer secret"})[0], 503)
        finally:
            for _ in range(8):
                state.clients.release()
        req = urllib.request.Request(self.base + "/api/state/stream", headers={"Authorization": "Bearer secret"})
        with urllib.request.urlopen(req, timeout=3) as r:
            self.state_event(r)

    def test_ui_stream_reconnect_gets_latest_snapshot(self):
        with urllib.request.urlopen(self.base + "/api/state/stream", timeout=3) as r:
            self.state_event(r)
        with self.svc.status_lock:
            self.svc.status["queued"] = 2
        state = self.httpd.ui_state
        deadline = time.monotonic() + 3
        with state.cv:
            while json.loads(state.frame.split(b"data: ", 1)[1])["live"]["queued"] != 2:
                remaining = deadline - time.monotonic()
                self.assertGreater(remaining, 0)
                state.cv.wait(remaining)
        with urllib.request.urlopen(self.base + "/api/state/stream", timeout=3) as r:
            self.assertEqual(self.state_event(r)["live"]["queued"], 2)

    def test_ui_state_key_tracks_model_and_request_transitions(self):
        state = self.httpd.ui_state
        before = state._key()
        self.svc.loading = True
        self.assertNotEqual(state._key(), before)
        self.svc.loading = False
        self.assertEqual(state._key(), before)
        with self.svc.status_lock:
            self.svc.status.update(busy=True, started=time.time(), first_token=None)
        reading = state._key()
        self.assertNotEqual(reading, before)
        with self.svc.status_lock:
            self.svc.status["first_token"] = time.time()
        self.assertNotEqual(state._key(), reading)

    def log_event(self, response):
        self.assertEqual(response.readline(), b"event: logs\n")
        data = json.loads(response.readline().removeprefix(b"data: "))
        self.assertEqual(response.readline(), b"\n")
        return data

    def test_log_stream_backlog_live_and_resume(self):
        self.svc.logs.add("srv", "first")
        with urllib.request.urlopen(self.base + "/api/logs/stream", timeout=3) as r:
            self.assertEqual(r.headers["Content-Type"], "text/event-stream")
            self.assertEqual(r.headers["X-Accel-Buffering"], "no")
            first = self.log_event(r)
            self.assertEqual([x["msg"] for x in first["lines"]], ["first"])
            self.svc.logs.add("eng", "basalt: warning: live")
            self.assertEqual([x["id"] for x in self.log_event(r)["lines"]], [2])
        with urllib.request.urlopen(self.base + "/api/logs/stream?after=1", timeout=3) as r:
            self.assertEqual([x["id"] for x in self.log_event(r)["lines"]], [2])

    def test_log_stream_carries_a_lone_surrogate(self):
        self.svc.logs.add("srv", 'document "a\ud800.pdf" 3 pages é')
        with urllib.request.urlopen(self.base + "/api/logs/stream", timeout=3) as r:
            self.assertEqual([x["msg"] for x in self.log_event(r)["lines"]], ['document "a\ud800.pdf" 3 pages é'])

    def test_log_stream_empty_and_restart(self):
        with urllib.request.urlopen(self.base + "/api/logs/stream?after=5&instance=old", timeout=3) as r:
            data = self.log_event(r)
            self.assertTrue(data["reset"])
            self.assertEqual((data["lines"], data["next"]), ([], 0))

    def test_log_stream_shutdown_releases_client(self):
        with urllib.request.urlopen(self.base + "/api/logs/stream", timeout=3) as r:
            self.log_event(r)
            self.httpd.log_stop.set()
            self.assertEqual(r.read(), b"")
        for _ in range(8):
            self.assertTrue(self.svc.logs.clients.acquire(blocking=False))
        for _ in range(8):
            self.svc.logs.clients.release()

    def test_log_stream_validation_auth_and_limit(self):
        for query in ("after=-1", "after=x", "limit=0", "limit=501", "limit="):
            self.assertEqual(self.call("/api/logs/stream?" + query)[0], 400)
        self.svc.api_key = "secret"
        self.assertEqual(self.call("/api/logs/stream")[0], 401)
        for _ in range(8):
            self.assertTrue(self.svc.logs.clients.acquire(blocking=False))
        try:
            self.assertEqual(self.call("/api/logs/stream", headers={"Authorization": "Bearer secret"})[0], 503)
        finally:
            for _ in range(8):
                self.svc.logs.clients.release()
        req = urllib.request.Request(self.base + "/api/logs/stream", headers={"Authorization": "Bearer secret"})
        with urllib.request.urlopen(req, timeout=3) as r:
            self.assertEqual(self.log_event(r)["next"], 0)

    def test_logs(self):
        self.assertEqual(self.call("/api/logs")[1], {"lines": [], "last": 0})
        for i in range(5):
            self.svc.logs.add("srv", f"line {i}")
        self.svc.logs.add("eng", "basalt: error: CUDA boom")
        code, body = self.call("/api/logs")
        self.assertEqual(code, 200)
        self.assertEqual(set(body), {"lines", "last"})
        self.assertEqual((len(body["lines"]), body["last"]), (6, 6))
        self.assertEqual(body["lines"][-1]["msg"], "basalt: error: CUDA boom")
        self.assertEqual((body["lines"][-1]["src"], body["lines"][-1]["lvl"]), ("eng", "err"))
        self.assertEqual([x["id"] for x in self.call("/api/logs?after=4")[1]["lines"]], [5, 6])
        self.assertEqual(self.call("/api/logs?after=6")[1], {"lines": [], "last": 6})
        self.assertEqual([x["id"] for x in self.call("/api/logs?limit=2")[1]["lines"]], [5, 6])
        self.assertEqual(self.call("/api/logs?after=x")[1]["last"], 6)                  # a bad id: the newest lines

    def test_logs_without_after_are_the_newest_300(self):
        for i in range(400):
            self.svc.logs.add("srv", f"n{i}")
        lines = self.call("/api/logs")[1]["lines"]
        self.assertEqual((len(lines), lines[0]["id"], lines[-1]["id"]), (300, 101, 400))
        for i in range(300):
            self.svc.logs.add("srv", f"m{i}")
        self.assertEqual(len(self.call("/api/logs?after=0")[1]["lines"]), 500)          # at most 500 at once

    def test_logs_need_the_key(self):
        self.svc.api_key = "secret"
        self.svc.logs.add("srv", "hello")
        self.assertEqual(self.call("/api/logs")[0], 401)
        code, body = self.call("/api/logs", headers={"Authorization": "Bearer secret"})
        self.assertEqual((code, body["last"]), (200, 1))
        self.assertEqual(self.call("/metrics")[0], 401)


class FakeGpu:
    def __init__(self, index, ok=True, fail=False):
        self.index, self._ok, self.fail = index, ok, fail

    def ok(self):
        return self._ok

    def name(self):
        return f"Card {self.index}"

    def driver_version(self):
        return "610.57.04"

    def cuda_version(self):
        return "13.3"

    def read(self):
        if self.fail:
            raise OSError("gone")
        return {"util": 10 + self.index, "mem_used": 100 * (self.index + 1), "mem_total": 1000, "temp": 40 + self.index,
                "power": 50.5 + self.index, "power_limit": 400.0 + 200 * self.index, "pcie_gen": 5, "pcie_gen_max": 5,
                "pcie_width": 16, "pcie_rx_mb": 1.5, "pcie_tx_mb": 0.5, "unlisted": 1}


class SamplerLifetime(unittest.TestCase):
    def test_closing_the_server_stops_its_sampler(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate.from_file(Path(__file__).resolve().parents[2] / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        sampler = svc.telemetry
        self.assertFalse(sampler.stopped())
        httpd.shutdown()
        httpd.server_close()
        self.assertTrue(sampler.stopped())
        self.assertFalse(sampler._thread.is_alive())

    def test_router_waits_for_nvml_read_and_shutdown(self):
        import runpy
        from types import SimpleNamespace
        from unittest import mock

        from serve.router import Router

        entered, release, closed = threading.Event(), threading.Event(), threading.Event()
        calls = []

        class FakeLib:
            def nvmlInit_v2(self):
                return 0

            def nvmlDeviceGetHandleByIndex_v2(self, idx, ref):
                ref._obj.value = 1
                return 0

            def nvmlDeviceGetEnforcedPowerLimit(self, dev, ref):
                entered.set()
                release.wait(5)
                calls.append("read")
                return 1

            def nvmlShutdown(self):
                calls.append("shutdown")
                return 0

        # A separate module owns the fake driver's reader count.
        reader = runpy.run_path(telemetry.__file__)["_Nvml"]
        with mock.patch.object(ctypes, "CDLL", return_value=FakeLib()):
            tel = Telemetry(active_cards=lambda: [0], gpu_factory=reader)
            router = SimpleNamespace(shared=SimpleNamespace(telemetry=tel))

            def close():
                Router.stop_telemetry(router)
                closed.set()

            closer = threading.Thread(target=close)
            try:
                self.assertTrue(entered.wait(3))
                # A stuck driver cannot hold shutdown forever. A timeout never frees its live reader.
                with mock.patch.object(telemetry, "_STOP_WAIT_S", 0.01):
                    tel.stop(wait=True)
                self.assertTrue(tel._thread.is_alive())
                self.assertEqual(calls, [])
                closer.start()
                self.assertTrue(tel._stopped.wait(3))
                self.assertFalse(closed.wait(0.05))
            finally:
                release.set()
                if closer.ident is not None:
                    closer.join(3)
                tel.stop(wait=True)
            self.assertTrue(closed.is_set())
            self.assertFalse(tel._thread.is_alive())
            self.assertEqual(calls, ["read", "shutdown"])


class PerGpu(unittest.TestCase):
    def sampler(self, **kw):
        """A Telemetry whose thread ends with the test."""
        tel = Telemetry(**kw)
        self.addCleanup(tel.stop)
        return tel

    def telemetry(self, indices, factories=None):
        factories = factories or {}
        return self.sampler(gpu_indices=indices, gpu_factory=lambda i: factories.get(i) or FakeGpu(i))

    def test_resident_cards(self):
        from types import SimpleNamespace
        from serve.router import Router

        def service(index):
            return SimpleNamespace(engine=SimpleNamespace(asleep=False, unloaded=True), loading=False,
                                   loaded=lambda: True, gpu_indices=[index])

        a, b, c = service(0), service(0), service(1)
        router = SimpleNamespace(engines=[a, b, c])
        created = []

        def factory(i):
            created.append(i)
            return FakeGpu(i)

        tick = threading.Event()
        tel = Telemetry(active_cards=lambda: Router.telemetry_cards(router), gpu_factory=factory, tick=tick.set)
        self.addCleanup(tel.stop)

        def check(indices):
            tick.clear()
            self.assertTrue(tick.wait(3))
            snap = tel.snapshot()
            for section in ("now", "history", "static"):
                self.assertEqual([g["index"] for g in snap[section]["gpus"]], indices)
            self.assertIsNotNone(snap["now"]["ram_total"])
            self.assertIn("cpu", snap["now"])
            self.assertIn("disk_read_mb", snap["now"])

        check([])
        self.assertEqual(created, [])
        a.engine.unloaded = b.engine.unloaded = c.engine.unloaded = False
        c.loading = True
        check([0])
        a.engine.asleep = True
        c.loading = False
        check([0, 1])
        b.loaded = lambda: False
        check([1])
        c.engine.asleep = True
        check([])
        self.assertIsNone(tel.current()[1]["driver"])
        a.engine.asleep = False
        check([0])
        self.assertEqual(created, [0, 1, 0])

    def test_stop_during_read_releases_cards(self):
        entered, release = threading.Event(), threading.Event()
        threads = []

        class BlockingGpu(FakeGpu):
            def read(self):
                threads.append(threading.current_thread())
                entered.set()
                release.wait(5)
                return super().read()

        tel = Telemetry(active_cards=lambda: [0], gpu_factory=BlockingGpu)
        try:
            self.assertTrue(entered.wait(3))
            self.assertEqual(tel.snapshot()["now"]["gpus"], [])
        finally:
            tel.stop()
            release.set()
        threads[0].join(3)
        self.assertFalse(threads[0].is_alive())
        self.assertEqual(tel.gpus, [])
        self.assertEqual(tel.snapshot()["history"]["gpus"], [])

    def test_stop_ends_the_sampling_thread(self):
        before = set(threading.enumerate())
        tel = Telemetry(gpu_indices=[0], gpu_factory=FakeGpu)
        (thread,) = set(threading.enumerate()) - before
        self.assertTrue(thread.is_alive())
        tel.stop()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertTrue(tel.stopped())
        self.assertIn("now", tel.snapshot())

    def test_one_entry_per_card_with_its_own_figures(self):
        s = self.telemetry([0, 1]).sample()
        self.assertEqual([g["index"] for g in s["gpus"]], [0, 1])
        for g in s["gpus"]:
            self.assertEqual(set(g), {"index", *GPU_KEYS})
        self.assertEqual([g["power_limit"] for g in s["gpus"]], [400.0, 600.0])          # not summed
        self.assertEqual([g["mem_used"] for g in s["gpus"]], [100, 200])
        self.assertNotIn("gpu_power", s)
        self.assertNotIn("unlisted", s["gpus"][0])

    def test_a_single_card_is_still_a_list(self):
        s = self.telemetry([0]).sample()
        self.assertEqual(len(s["gpus"]), 1)
        self.assertEqual(s["gpus"][0]["index"], 0)

    def test_static_and_snapshot(self):
        tel = self.telemetry([0, 1])
        snap = tel.snapshot()
        self.assertEqual(snap["static"]["gpus"], [{"index": 0, "name": "Card 0", "bus": None},
                                                  {"index": 1, "name": "Card 1", "bus": None}])
        self.assertEqual((snap["static"]["driver"], snap["static"]["cuda"]), ("610.57.04", "13.3"))
        self.assertEqual(set(snap["static"]), {"gpus", "cpu_name", "cores", "threads", "driver", "cuda"})
        self.assertEqual(set(snap["history"]), {"tok_s", "prefill_tok_s_mean", "slot_tok_s", "gpus"})
        self.assertEqual(set(snap["now"]), {"gpus", "cpu", "cpu_cores", "ram_used", "ram_total", "ram_cached", "disk_read_mb",
                                            "disk_hist"})

    def test_history_keeps_the_speeds_slots_and_cards(self):
        tel = self.sampler(extra=lambda: {"tok_s": 12.3456, "prefill_tok_s_mean": None, "tok_s_mean": 9,
                                       "slot_tok_s": [1.234, 0.0]},
                        gpu_indices=[0, 1], gpu_factory=FakeGpu)
        for _ in range(70):
            tel.record(tel.sample())
        snap = tel.snapshot()
        self.assertEqual(set(snap["history"]), {"tok_s", "prefill_tok_s_mean", "slot_tok_s", "gpus"})
        self.assertEqual(len(snap["history"]["tok_s"]), 60)
        self.assertEqual(snap["history"]["tok_s"][-1], 12.35)
        self.assertEqual(snap["history"]["slot_tok_s"], [[1.23] * 60, [0.0] * 60])     # one series per slot
        self.assertEqual([g["index"] for g in snap["history"]["gpus"]], [0, 1])
        g1 = snap["history"]["gpus"][1]
        self.assertEqual(set(g1), {"index", *telemetry.GPU_SERIES})
        self.assertEqual((len(g1["util"]), g1["util"][-1], g1["power"][-1], g1["temp"][-1]), (60, 11, 51.5, 41))
        self.assertNotIn("slot_tok_s", snap["now"])

    def test_a_slot_series_starts_when_the_slot_appears(self):
        tel = self.sampler(gpu_indices=[0], gpu_factory=FakeGpu)
        for rates in ([5.0], [5.0], [6.0, 2.0]):
            tel.record({"gpus": [], "slot_tok_s": rates})
        self.assertEqual(tel.snapshot()["history"]["slot_tok_s"], [[5.0, 5.0, 6.0], [None, None, 2.0]])

    def test_what_cannot_be_read_is_none_and_nothing_raises(self):
        tel = self.telemetry([0, 1, 2], {1: FakeGpu(1, ok=False), 2: FakeGpu(2, fail=True)})
        s = tel.sample()
        self.assertEqual([g["index"] for g in s["gpus"]], [0, 2])                           # card 1 cannot be read
        self.assertTrue(all(g[k] is None for g in s["gpus"][1:] for k in GPU_KEYS))
        none = self.sampler(gpu_indices=[0], gpu_factory=lambda i: FakeGpu(i, ok=False))
        self.assertEqual(none.sample()["gpus"], [])
        self.assertEqual(none.snapshot()["static"]["gpus"], [])
        self.assertIsNone(none.snapshot()["static"]["driver"])

    def test_cuda_version_from_nvml(self):
        class Lib:
            def nvmlSystemGetCudaDriverVersion_v2(self, ref):
                ref._obj.value = 13030
                return 0

        nv = telemetry._Nvml.__new__(telemetry._Nvml)
        nv.lib, nv.dev = Lib(), ctypes.c_void_p(1)
        self.assertEqual(nv.cuda_version(), "13.3")
        nv.lib = object()
        self.assertIsNone(nv.cuda_version())
        self.assertIsNone(nv.driver_version())

    def test_nvml_shared_until_last_reader(self):
        from unittest import mock
        from serve.util import vram

        calls = {"init": 0, "handle": 0}

        class FakeLib:
            def nvmlShutdown(self):
                calls["shutdown"] = calls.get("shutdown", 0) + 1
                return 0

            def nvmlInit_v2(self):
                calls["init"] += 1
                return 0

            def nvmlDeviceGetHandleByIndex_v2(self, idx, ref):
                calls["handle"] += 1
                if idx.value < 2:
                    ref._obj.value = idx.value + 1
                    return 0
                return 6

        # Keep the fake NVML lifetime independent of other servers in this test process.
        import runpy
        reader_type = runpy.run_path(telemetry.__file__)["_Nvml"]
        with mock.patch.object(vram, "_Nvml", reader_type), mock.patch.object(ctypes, "CDLL", return_value=FakeLib()) as cdll:
            reader = reader_type(0)
            self.assertTrue(reader.ok())
            self.assertTrue(reader_type(1).ok())
            self.assertEqual(vram.gpu_count(), 2)
            self.assertEqual(cdll.call_count, 1)
            self.assertEqual(calls["init"], 1)
            self.assertGreaterEqual(calls["handle"], 4)
            self.assertNotIn("shutdown", calls)
            del reader
            self.assertEqual(calls["shutdown"], 1)
            self.assertTrue(reader_type(0).ok())
            self.assertEqual((calls["init"], calls["shutdown"]), (2, 2))

    def test_nvml_prefers_memory_info_v2_and_falls_back_to_v1(self):
        expected_ver = ctypes.sizeof(telemetry._Nvml.MemV2) | (2 << 24)
        self.assertEqual(ctypes.sizeof(telemetry._Nvml.MemV2), 40)

        # 1) v2 exported and succeeds -> uses m2.used (excluding driver-reserved) and does not call v1.
        seen = {}

        class LibV2:
            def nvmlDeviceGetMemoryInfo_v2(self, dev, ref):
                seen["version"] = ref._obj.version
                ref._obj.total = 32 << 30
                ref._obj.reserved = 550 << 20
                ref._obj.used = 20 << 30
                ref._obj.free = ref._obj.total - ref._obj.reserved - ref._obj.used
                return 0

            def nvmlDeviceGetMemoryInfo(self, dev, ref):
                seen["v1_called"] = True
                return 0

        nv = telemetry._Nvml.__new__(telemetry._Nvml)
        nv.lib, nv.dev = LibV2(), ctypes.c_void_p(1)
        r = nv.read()
        self.assertEqual(seen.get("version"), expected_ver)
        self.assertNotIn("v1_called", seen)
        self.assertEqual((r["mem_used"], r["mem_total"]), (20 << 30, 32 << 30))

        # 2) v2 returns error -> falls back to v1 cleanly.
        class LibV2Fail:
            def nvmlDeviceGetMemoryInfo_v2(self, dev, ref):
                return 3

            def nvmlDeviceGetMemoryInfo(self, dev, ref):
                ref._obj.total = 24 << 30
                ref._obj.used = 12 << 30
                ref._obj.free = 12 << 30
                return 0

        nv.lib = LibV2Fail()
        r = nv.read()
        self.assertEqual((r["mem_used"], r["mem_total"]), (12 << 30, 24 << 30))

        # 3) v2 missing -> falls back to v1 cleanly.
        class LibV1Only:
            def nvmlDeviceGetMemoryInfo(self, dev, ref):
                ref._obj.total = 16 << 30
                ref._obj.used = 8 << 30
                ref._obj.free = 8 << 30
                return 0

        nv.lib = LibV1Only()
        r = nv.read()
        self.assertEqual((r["mem_used"], r["mem_total"]), (8 << 30, 16 << 30))

    def test_disk_uses_monotonic_clock_and_clamps_counter_wrap(self):
        from types import SimpleNamespace
        from unittest import mock

        tel = Telemetry.__new__(Telemetry)
        readings = iter([SimpleNamespace(read_bytes=10 << 20),
                         SimpleNamespace(read_bytes=14 << 20),
                         SimpleNamespace(read_bytes=2 << 20)])
        tel.ps = SimpleNamespace(disk_io_counters=lambda: next(readings))
        tel._disk_prev = None
        mono = iter([100.0, 102.0, 104.0])
        with mock.patch.object(telemetry.time, "monotonic", lambda: next(mono)), \
                mock.patch.object(telemetry.time, "time", side_effect=[1000.0, 900.0, 800.0]):
            self.assertIsNone(tel._disk())
            self.assertAlmostEqual(tel._disk(), 2.0, places=3)
            self.assertEqual(tel._disk(), 0.0)

    def test_proc_fallbacks_close_file_handles(self):
        import builtins
        import io
        from unittest import mock

        opened = []

        def fake_open(path, *args, **kwargs):
            content = {
                "/proc/cpuinfo": "model name\t: Test CPU\n",
                "/proc/stat": "cpu  10 20 30 40 50 0 0 0\n",
                "/proc/meminfo": "MemTotal: 1000 kB\nMemAvailable: 400 kB\n",
            }[path]
            fp = io.StringIO(content)
            opened.append((path, fp))
            return fp

        with mock.patch.object(os.path, "exists", lambda p: p == "/proc/cpuinfo"), \
                mock.patch.object(builtins, "open", fake_open):
            self.assertEqual(telemetry._cpu_name(), "Test CPU")
            fb = telemetry._CpuRamFallback()
            self.assertEqual(fb.ram(), (600 * 1024, 1000 * 1024))
        self.assertEqual([p for p, _ in opened], ["/proc/cpuinfo", "/proc/stat", "/proc/meminfo"])
        self.assertTrue(all(fp.closed for _, fp in opened))


class EngineStderr(unittest.TestCase):
    def test_without_a_log_file_the_engine_stderr_reaches_the_sink(self):
        with tempfile.TemporaryDirectory() as d:
            script = ("import sys\nprint('engine: hello', file=sys.stderr, flush=True)\n"
                      "print('READY 4096 stop', flush=True)\nsys.stdin.readline()\n")
            if os.name == "nt":                               # no shebangs on Windows: a .cmd runs the same script
                py = os.path.join(d, "engine.py")
                with open(py, "w") as f:
                    f.write(script)
                engine_bin = os.path.join(d, "engine.cmd")
                with open(engine_bin, "w") as f:
                    f.write(f'@"{sys.executable}" "{py}" %*\r\n')
            else:
                engine_bin = os.path.join(d, "engine")
                with open(engine_bin, "w") as f:
                    f.write(f"#!{sys.executable}\n{script}")
                os.chmod(engine_bin, os.stat(engine_bin).st_mode | stat.S_IXUSR)
            logs = LogBuffer()
            ProcessEngine.stderr_sink = lambda line: logs.add("eng", line)
            try:
                engine = ProcessEngine(engine_bin, [])
            finally:
                ProcessEngine.stderr_sink = None
            try:
                end = time.time() + 5
                while time.time() < end and not logs.since(0)[0]:
                    time.sleep(0.02)
                self.assertEqual([(x["src"], x["msg"]) for x in logs.since(0)[0]], [("eng", "engine: hello")])
            finally:
                engine.close()


class GpusInPlay(unittest.TestCase):
    def test_every_chosen_card_is_read(self):
        self.assertEqual(gpus_in_play({"gpu": "0,1"}), [0, 1])
        self.assertEqual(gpus_in_play({"gpu": "1,3"}), [1, 3])
        self.assertEqual(gpus_in_play({"gpu": "1,0"}), [1, 0])

    def test_the_plan_numbers_win(self):
        # a card the environment named by UUID: the engine's plan carries its nvidia-smi number
        self.assertEqual(gpus_in_play({"gpu": "GPU-ab,1", "gpu_smi": [2, 1]}), [2, 1])

    def test_defaults(self):
        self.assertEqual(gpus_in_play({}), [0])
        self.assertEqual(gpus_in_play({"gpu": 2}), [2])
        self.assertEqual(gpus_in_play({"gpu": "all"}), [0])



class LiveRate(unittest.TestCase):
    """The live tok/s is the rate over the last RATE_WINDOW_S, also at the speeds MTP reaches."""

    def test_window_at_high_speed(self):
        # 8 s at 300 tok/s, then 2 s at 150: the window reads ~150, not the 270 mean since the first token
        now = time.time()
        rate, n = collections.deque(maxlen=RATE_SAMPLES), 0
        for i in range(2400):
            n += 1
            rate.append((now - 10 + i / 300, n))
        for i in range(300):
            n += 1
            rate.append((now - 2 + (i + 1) / 150, n))
        s = {"busy": True, "first_token": now - 10, "generated": n}
        self.assertAlmostEqual(Service._rate_of(s, list(rate)), 150, delta=10)


if __name__ == "__main__":
    unittest.main()
