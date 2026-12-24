"""The sizing metrics on GET /metrics (Prometheus): queue time, KV refusals, preemptions, KV cells in use, and the
high-water marks, over the mock engine and a fake engine process."""
from __future__ import annotations

import contextlib
import http.client
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.adapted import AdaptedService
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.engine.process_lines import PreemptClock
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prometheus import QUEUE_BUCKETS, Peaks, PromStats, note_sample, render_prometheus
from serve.service import Service
from serve.service_status import pool_kv
from serve.tests.test_prometheus import assert_valid_prometheus
from serve.util.telemetry import Telemetry
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
M = '{model_name="M"}'


def sample(text: str, name: str) -> float:
    """The value of the one sample line `name` (with its labels) in `text`."""
    found = [line.rsplit(" ", 1)[1] for line in text.splitlines() if line.startswith(name + " ")]
    assert len(found) == 1, (name, found)
    return float(found[0])


def assert_histograms(tc: unittest.TestCase, text: str) -> None:
    """Every histogram's buckets rise with `le`, end at +Inf, and +Inf equals _count."""
    fams = assert_valid_prometheus(tc, text)
    kinds = dict(re.findall(r"^# TYPE (\S+) (\S+)$", text, re.M))
    for name, kind in kinds.items():
        if kind != "histogram":
            continue
        by_labels: dict[str, list[tuple[float, int]]] = {}
        counts = {}
        for line in fams[name]:
            head, value = line.rsplit(" ", 1)
            if head.startswith(name + "_bucket{"):
                le = re.search(r'le="([^"]+)"', head).group(1)
                rest = re.sub(r',?le="[^"]+"', "", head[len(name) + 7:])
                by_labels.setdefault(rest, []).append((float("inf") if le == "+Inf" else float(le), int(value)))
            elif head.startswith(name + "_count"):
                counts[head[len(name) + 6:] or "{}"] = int(value)
        tc.assertTrue(by_labels, name)
        for labels, buckets in by_labels.items():
            les = [b[0] for b in buckets]
            tc.assertEqual(les, sorted(les), name)
            tc.assertEqual(les[-1], float("inf"), name)
            values = [b[1] for b in buckets]
            tc.assertEqual(values, sorted(values), f"{name} buckets fall")
            tc.assertEqual(values[-1], counts[labels if labels != "{}" else "{}"], name)


def entry(p=None, **live):
    return {"engine": {"model": "M", "max_context": 4096}, "live": {"state": "idle", **live}, "totals": {}}, \
        (p or PromStats()).snapshot()


class Units(unittest.TestCase):
    def test_queue_histogram_and_kv_refusals(self):
        p = PromStats()
        for q, refused in ((0.0, None), (0.3, None), (45.0, "admit"), (None, "grow"), (None, "bogus")):
            p.record(finish="stop", ttft_s=None, duration_s=1.0, decode_ms=None, output_tokens=0, drafts_offered=None,
                     drafts_accepted=None, queue_s=q, kv_refused=refused)
        text = render_prometheus([entry(p)])
        assert_histograms(self, text)
        self.assertIn("# TYPE basalt_request_queue_time_seconds histogram", text)
        self.assertEqual(sample(text, "basalt_request_queue_time_seconds_count" + M), 3)   # a request never read: none
        self.assertEqual(sample(text, "basalt_request_queue_time_seconds_sum" + M), 45.3)
        self.assertEqual(sample(text, 'basalt_request_queue_time_seconds_bucket{model_name="M",le="0.01"}'), 1)
        self.assertEqual(sample(text, 'basalt_request_queue_time_seconds_bucket{model_name="M",le="60"}'), 3)
        self.assertEqual(QUEUE_BUCKETS[-1], 600.0)                                          # out to minutes
        self.assertIn("# TYPE basalt_kv_refused_total counter", text)
        self.assertEqual(sample(text, 'basalt_kv_refused_total{model_name="M",reason="admit"}'), 1)
        self.assertEqual(sample(text, 'basalt_kv_refused_total{model_name="M",reason="grow"}'), 1)
        self.assertEqual(len(re.findall(r"^basalt_kv_refused_total\{", text, re.M)), 2)

    def test_both_refusal_reasons_read_zero_before_any(self):
        text = render_prometheus([entry()])
        self.assertEqual(sample(text, 'basalt_kv_refused_total{model_name="M",reason="admit"}'), 0)
        self.assertEqual(sample(text, 'basalt_kv_refused_total{model_name="M",reason="grow"}'), 0)
        for absent in ("basalt_preemptions_total", "basalt_requests_preempted", "basalt_kv_cache_capacity_tokens",
                       "_peak"):
            self.assertNotIn(absent, text)                 # not said by the engine, or no marks: no line

    def test_preempt_clock_counts_slot_seconds(self):
        now = [100.0]
        c = PreemptClock(clock=lambda: now[0])
        self.assertEqual(c.seconds(), 0.0)
        c.note(2)
        now[0] = 103.0
        self.assertEqual(c.seconds(), 6.0)                 # the open stretch counts up to the read
        c.note(1)
        now[0] = 104.5
        c.note(0)
        now[0] = 200.0
        self.assertEqual(c.seconds(), 7.5)

    def test_preempt_clock_uses_high_resolution_default_clock(self):
        c = PreemptClock()
        self.assertIs(c.clock, time.perf_counter)

    def test_peaks_only_rise(self):
        pk = Peaks()
        self.assertEqual(pk.note("M", running=3, waiting=0, kv_used_tokens=None), {"running": 3, "waiting": 0})
        self.assertEqual(pk.note("M", running=1, waiting=5, kv_used_tokens=900),
                         {"running": 3, "waiting": 5, "kv_used_tokens": 900})
        self.assertEqual(pk.note("N", running=1), {"running": 1})

    def test_kv_and_slot_gauges_and_peaks_render(self):
        m, p = entry(slots={"total": 4, "active": 2, "queue_depth": 1}, queued=1, preempted=1,
                     kv={"used_tokens": 70000, "capacity_tokens": 180224})
        m["peaks"] = {"running": 4, "waiting": 9, "kv_used_tokens": 150000}
        p["preemptions"] = {"count": 3, "seconds": 12.5}
        text = render_prometheus([(m, p)])
        assert_histograms(self, text)
        for line in ("basalt_request_slots{model_name=\"M\"} 4", "basalt_requests_preempted{model_name=\"M\"} 1",
                     "basalt_preemptions_total{model_name=\"M\"} 3",
                     "basalt_preemption_seconds_total{model_name=\"M\"} 12.5",
                     "basalt_kv_cache_used_tokens{model_name=\"M\"} 70000",
                     "basalt_kv_cache_capacity_tokens{model_name=\"M\"} 180224",
                     "basalt_requests_running_peak{model_name=\"M\"} 4",
                     "basalt_requests_waiting_peak{model_name=\"M\"} 9",
                     "basalt_kv_cache_used_tokens_peak{model_name=\"M\"} 150000"):
            self.assertIn(line, text)
        for kind, name in (("counter", "basalt_preemptions_total"), ("counter", "basalt_preemption_seconds_total"),
                           ("gauge", "basalt_requests_running_peak"), ("gauge", "basalt_kv_cache_used_tokens")):
            self.assertIn(f"# TYPE {name} {kind}", text)
            self.assertIn(f"# HELP {name} ", text)

    def test_a_pools_kv_cells_sum_and_need_every_capacity(self):
        a, b = {"used_tokens": 10, "capacity_tokens": 100}, {"used_tokens": 5, "capacity_tokens": 50}
        self.assertEqual(pool_kv([a, b]), {"used_tokens": 15, "capacity_tokens": 150})
        self.assertEqual(pool_kv([a, {"used_tokens": 1, "capacity_tokens": None}]),
                         {"used_tokens": 11, "capacity_tokens": None})

    def test_gpu_memory_peak_from_the_sampler(self):
        class Card:
            def __init__(self):
                self.used = iter((100, 300, 200))

            def ok(self):
                return True

            def read(self):
                return {"mem_used": next(self.used), "mem_total": 1000}

            def name(self):
                return "RTX"

        t = Telemetry(gpu_indices=[0], gpu_factory=lambda i: Card())
        t.stop()                                    # the test takes the samples
        t.gpus = [(0, Card())]                      # a fresh reading sequence
        peaks = []
        for _ in range(3):
            got = t.sample()
            t.record(got)
            peaks.append(got["gpus"][0]["mem_used_peak"])
        self.assertEqual(peaks, [100, 300, 300])
        m, p = entry()
        m["hardware"] = {"gpus": [dict(t.snapshot()["now"]["gpus"][0], name="RTX")]}
        text = render_prometheus([(m, p)])
        self.assertIn('basalt_gpu_memory_used_bytes{gpu="0",name="RTX"} 200', text)
        self.assertIn('basalt_gpu_memory_used_bytes_peak{gpu="0",name="RTX"} 300', text)


class Server(unittest.TestCase):
    """A server over MockEngine; the metrics as a scraper reads them."""

    def start(self, batch=0, delay=0.0, kv_room=None, script="Hello there, world."):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, [script], max_context=4096, delay_s=delay, batch=batch, kv_room=kv_room)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name="M")
        self.httpd = serve(self.svc, port=0)
        self.router = self.httpd.router
        self.router.stop_telemetry()        # the tests take the samples themselves
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path="/v1/chat/completions", body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            body = body or {"model": "M", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def scrape(self) -> str:
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=10)
        try:
            c.request("GET", "/metrics?format=prometheus")
            r = c.getresponse()
            self.assertEqual(r.status, 200)
            text = r.read().decode()
        finally:
            c.close()
        assert_histograms(self, text)
        return text

    def test_queueing_counts_the_wait_and_the_peaks(self):
        """Four requests on two slots: two wait for a slot, and their wait is the queue time."""
        self.start(batch=2, delay=0.03)
        finish = self.enterContext(mock.patch.object(self.svc, "_finish_request", wraps=self.svc._finish_request))
        results = []
        threads = [threading.Thread(target=lambda: results.append(self.post())) for _ in range(4)]
        for t in threads:
            t.start()
        deadline = time.monotonic() + 30
        while any(t.is_alive() for t in threads) and time.monotonic() < deadline:
            note_sample(self.router)                          # the sampler's tick
            time.sleep(0.01)
        for t in threads:
            t.join(5)
        self.assertEqual([r[0] for r in results], [200] * 4)
        text = self.scrape()
        self.assertEqual(sample(text, "basalt_request_queue_time_seconds_count" + M), 4)
        script_s = 0.03 * 19                                  # the reply's tokens at the mock's pace
        self.assertGreater(sample(text, "basalt_request_queue_time_seconds_sum" + M), script_s)   # two waited one reply
        # Even the first two requests can take over 100 ms from HTTP arrival to admission on a busy runner.
        waits = [c.kwargs["admitted"] - c.kwargs["arrived"] for c in finish.call_args_list]
        self.assertEqual(len(waits), 4)
        self.assertAlmostEqual(sample(text, "basalt_request_queue_time_seconds_sum" + M), sum(waits))
        short = sample(text, 'basalt_request_queue_time_seconds_bucket{model_name="M",le="0.1"}')
        self.assertEqual(short, sum(w <= 0.1 for w in waits))
        self.assertLessEqual(short, 2)
        self.assertEqual(sample(text, "basalt_requests_running_peak" + M), 2)
        self.assertGreaterEqual(sample(text, "basalt_requests_waiting_peak" + M), 1)
        self.assertGreater(sample(text, "basalt_kv_cache_used_tokens_peak" + M), 0)
        self.assertEqual(sample(text, "basalt_request_slots" + M), 2)
        self.assertEqual(sample(text, "basalt_requests_running" + M), 0)      # all done: the marks stay
        self.assertEqual(sample(text, "basalt_kv_cache_used_tokens" + M), 0)

    def test_kv_cells_of_a_running_request(self):
        self.start(batch=2, delay=0.05)
        self.engine.info = {"elastic_kv_ceiling": 180224}
        t = threading.Thread(target=self.post)
        t.start()
        try:
            deadline = time.monotonic() + 10
            used = 0
            while not used and time.monotonic() < deadline:
                text = self.scrape()
                used = sample(text, "basalt_kv_cache_used_tokens" + M)
            self.assertGreater(used, 0)
            self.assertEqual(sample(text, "basalt_kv_cache_capacity_tokens" + M), 180224)
            self.assertGreaterEqual(sample(text, "basalt_kv_cache_used_tokens_peak" + M), used)   # a scrape notes it
        finally:
            t.join(10)

    def test_a_prompt_the_pool_cannot_back_is_an_admit_refusal(self):
        self.start(kv_room=lambda ids: "admit")
        status, body = self.post()
        self.assertEqual(status, 400)
        self.assertIn(b"KV pool has room for", body)
        text = self.scrape()
        self.assertEqual(sample(text, 'basalt_kv_refused_total{model_name="M",reason="admit"}'), 1)
        self.assertEqual(sample(text, 'basalt_kv_refused_total{model_name="M",reason="grow"}'), 0)
        self.assertEqual(sample(text, 'basalt_requests_finished_total{model_name="M",finished_reason="error"}'), 1)
        self.assertEqual(sample(text, "basalt_request_queue_time_seconds_count" + M), 0)    # its prompt was never read

    def test_a_request_that_could_not_grow_is_a_grow_refusal_on_both_paths(self):
        self.start(kv_room=lambda ids: "grow")
        status, body = self.post()
        self.assertGreaterEqual(status, 500)
        self.assertIn(b"no room for this conversation to grow", body)
        status, body = self.post("/v1/completions", {"model": "M", "prompt": "hi", "max_tokens": 16})
        self.assertGreaterEqual(status, 500)                # was a quiet "length" before
        self.assertIn(b"no room for this conversation to grow", body)
        text = self.scrape()
        self.assertEqual(sample(text, 'basalt_kv_refused_total{model_name="M",reason="grow"}'), 2)
        self.assertEqual(sample(text, 'basalt_kv_refused_total{model_name="M",reason="admit"}'), 0)
        self.assertNotIn('finished_reason="length"', text)

    def test_max_tokens_is_no_refusal(self):
        self.start()
        self.assertEqual(self.post(body={"model": "M", "messages": [{"role": "user", "content": "hi"}],
                                          "max_tokens": 3})[0], 200)
        text = self.scrape()
        self.assertEqual(sample(text, 'basalt_requests_finished_total{model_name="M",finished_reason="length"}'), 1)
        self.assertEqual(sample(text, 'basalt_kv_refused_total{model_name="M",reason="admit"}'), 0)
        self.assertEqual(sample(text, 'basalt_kv_refused_total{model_name="M",reason="grow"}'), 0)
        self.assertEqual(sample(text, "basalt_request_queue_time_seconds_count" + M), 1)

    def test_preemptions_count_and_time(self):
        self.start(batch=2)
        self.assertNotIn("basalt_preemptions_total", self.scrape())      # the engine said nothing yet
        self.engine.preempt(1)
        time.sleep(0.2)
        text = self.scrape()
        self.assertEqual(sample(text, "basalt_requests_preempted" + M), 1)
        self.assertEqual(sample(text, "basalt_preemptions_total" + M), 1)
        self.engine.preempt(2)
        self.engine.preempt(0)
        text = self.scrape()
        self.assertEqual(sample(text, "basalt_requests_preempted" + M), 0)
        self.assertEqual(sample(text, "basalt_preemptions_total" + M), 2)
        took = sample(text, "basalt_preemption_seconds_total" + M)
        self.assertGreaterEqual(took, 0.2)
        self.assertLess(took, 5)
        self.assertEqual(sample(self.scrape(), "basalt_preemption_seconds_total" + M), took)   # none open: it stays


class PoolCounters(unittest.TestCase):
    def test_a_pools_decode_windows_and_gaps_include_each_replica(self):
        from serve.engine.console import ConsoleLines
        from serve.prometheus import prom_entries
        from serve.router import Router
        from serve.tests.test_console_lines import XGAP

        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        first, second = [Service(MockEngine(tok, ["ok"], batch=3), tok, tpl, model_name="M") for _ in range(2)]
        first.gpu_index, second.gpu_index = 0, 1
        second.share_model_state(first)
        router = Router([first], pools={first: [first, second]})
        first.engine.console, second.engine.console = ConsoleLines(), ConsoleLines()

        def scrape():
            return render_prometheus(prom_entries(router, [first]))

        self.assertNotIn("basalt_engine_decode_tokens_total", scrape())
        second.engine.console.feed(XGAP.replace("12.5", "24.5").replace("812", "100"))
        text = scrape()
        self.assertEqual(sample(text, "basalt_engine_decode_tokens_total" + M), 100)
        self.assertEqual(sample(text, 'basalt_decode_gap_last_ms{model_name="M",slot="3"}'), 24.5)
        self.assertNotIn('basalt_decode_gap_last_ms{model_name="M",slot="0"}', text)
        first.engine.console.feed(XGAP)
        text = scrape()
        self.assertEqual(sample(text, "basalt_engine_decode_tokens_total" + M), 912)
        self.assertEqual(sample(text, "basalt_engine_decode_busy_seconds_total" + M), 6.5)
        self.assertEqual(sample(text, 'basalt_decode_gaps_over_bar_total{model_name="M",cause="kv"}'), 14)
        self.assertEqual(sample(text, "basalt_decode_gap_max_ms" + M), 24.5)
        for slot, ms in ((0, 12.5), (2, 9), (3, 24.5), (5, 9)):
            self.assertEqual(sample(text, f'basalt_decode_gap_last_ms{{model_name="M",slot="{slot}"}}'), ms)
        self.assertEqual(router.metrics(first)["gaps"], first.engine.console.gaps())

    def test_a_pools_replicas_sum_preemptions_once(self):
        from serve.router import Router
        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        engines = [MockEngine(tok, ["ok"], batch=2) for _ in range(2)]
        svcs = [Service(e, tok, tpl, model_name="M") for e in engines]
        svcs[0].gpu_index, svcs[1].gpu_index = 0, 1
        svcs[1].share_model_state(svcs[0])
        router = Router([svcs[0]], pools={svcs[0]: svcs})
        engines[0].preempt(1)
        engines[1].preempt(2)
        engines[1].preempt(0)
        snap = router.prom_snapshot(svcs[0])
        self.assertEqual(snap["preemptions"]["count"], 3)
        adapter = AdaptedService(svcs[0], "Style", "tone", {})
        self.assertEqual(router.prom_snapshot(adapter)["preemptions"]["count"], 3)
        engines[0].info["elastic_kv_ceiling"] = 1000
        engines[1].info["elastic_kv_ceiling"] = 500
        m = router.metrics(svcs[0], model_queue=True)
        self.assertEqual(m["live"]["kv"], {"used_tokens": 0, "capacity_tokens": 1500})
        self.assertEqual(m["live"]["preempted"], 1)
        svcs[0].accounting.prom.record(finish="stop", ttft_s=None, duration_s=1.0, decode_ms=None, output_tokens=0,
                                       drafts_offered=None, drafts_accepted=None, queue_s=0.5, kv_refused="admit")
        text = render_prometheus([(m, router.prom_snapshot(svcs[0]))])
        self.assertEqual(sample(text, 'basalt_kv_refused_total{model_name="M",reason="admit"}'), 1)   # shared books
        self.assertEqual(sample(text, "basalt_request_queue_time_seconds_count" + M), 1)


    def test_pool_sums_reported_expert_ram_gauges_for_prometheus(self):
        from serve.router import Router

        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        engines = [MockEngine(tok, ["ok"], batch=2) for _ in range(2)]
        for engine in engines:
            engine.info = {}
        svcs = [Service(engine, tok, tpl, model_name="M") for engine in engines]
        svcs[0].gpu_index, svcs[1].gpu_index = 0, 1
        svcs[1].share_model_state(svcs[0])
        router = Router([svcs[0]], pools={svcs[0]: svcs})
        httpd = serve(router, port=0)
        router.stop_telemetry()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        def get(path):
            connection = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
            with contextlib.closing(connection) as conn:
                conn.request("GET", path)
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                return response.read().decode()

        endpoint = "/metrics?format=prometheus"
        ram = "basalt_ram_experts_bytes" + M
        requested = "basalt_resident_budget_requested_bytes" + M
        text = get(endpoint)
        self.assertNotIn(ram, text)
        self.assertNotIn(requested, text)

        engines[0].info.update(ram_experts_mib=8192, resident_budget_requested_bytes=24 << 30)
        engines[1].info.update(ram_experts_mib=2048, resident_budget_requested_bytes=4 << 30)
        text = get(endpoint)
        self.assertEqual(sample(text, ram), 10 << 30)
        self.assertEqual(sample(text, requested), 28 << 30)
        primary = json.loads(get("/metrics"))["engine"]
        self.assertEqual(primary["ram_experts_mib"], 8192)
        self.assertEqual(primary["resident_budget_requested_bytes"], 24 << 30)

        engines[0].info.clear()
        engines[1].info["ram_experts_mib"] = 0
        text = get(endpoint)
        self.assertEqual(sample(text, ram), 0)
        self.assertEqual(sample(text, requested), 4 << 30)


FAKE = r'''
import sys
print("INFO engine=fake context=4096", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("GEN"):
        print("INFO running=1 preempted=1 preemptions=1 preempted_slots=1", flush=True)
        print("T 65", flush=True)
        print("INFO running=2 preempted=0 preemptions=1 preempted_slots=-", flush=True)
        print("DONE 1 3 1.0 1.0 stop 0 0 0 0 0 0 0 0.0 2 0", flush=True)
    elif raw.startswith("QUIT"):
        break
'''


class EngineProcess(unittest.TestCase):
    def test_info_lines_feed_the_preemption_clock_and_a_read_stamps_admission(self):
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "fake_engine.py"
            script.write_text(FAKE, encoding="utf-8")
            real = subprocess.Popen
            with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script)], **kw)):
                engine = ProcessEngine("basalt", [], log=str(Path(d) / "engine.log"))
                try:
                    stamps = {}
                    before = time.time()
                    self.assertEqual([t for t in engine.generate([1, 2, 3], 4, {}, threading.Event(), stamps=stamps)
                                      if t is not None], [65])
                    self.assertGreaterEqual(stamps["admitted"], before)
                    first = stamps["admitted"]
                    list(engine.generate([1, 2, 3], 4, {}, threading.Event(), stamps=stamps))
                    self.assertEqual(stamps["admitted"], first)           # a later pass keeps the first read
                    deadline = time.monotonic() + 5
                    while engine.info.get("preempted") != 0 and time.monotonic() < deadline:
                        time.sleep(0.01)
                    self.assertEqual(engine.info["preemptions"], 1)
                    took = engine.preempts.seconds()
                    self.assertGreater(took, 0)
                    self.assertEqual(engine.preempts.seconds(), took)    # nothing preempted now: it stays
                finally:
                    engine.close()


if __name__ == "__main__":
    unittest.main()
