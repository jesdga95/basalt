"""Prometheus text exposition format (0.0.4) on GET /metrics (mock engine)."""
from __future__ import annotations

import http.client
import json
import re
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process_lines import conversation_facts  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.prometheus import CONTENT_TYPE, Histogram, PromStats, render_prometheus, wants_prometheus  # noqa: E402
from serve.router import Router  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

SAMPLE_RE = re.compile(
    r'^[a-zA-Z_:][a-zA-Z0-9_:]*(\{[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\.)*"'
    r'(?:,[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\.)*")*\})? [-+]?(?:\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|Inf|NaN)$'
)


def assert_valid_prometheus(tc: unittest.TestCase, text: str) -> dict[str, list[str]]:
    """Validate Prometheus 0.0.4 text format: one # HELP and # TYPE per family, valid sample lines."""
    tc.assertTrue(text.endswith("\n"))
    seen_help: set[str] = set()
    seen_type: set[str] = set()
    families: dict[str, list[str]] = {}
    cur = None
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith("# HELP "):
            name = line.split(" ", 3)[2]
            tc.assertNotIn(name, seen_help, f"duplicate # HELP for {name}")
            seen_help.add(name)
            cur = name
            families[cur] = []
        elif line.startswith("# TYPE "):
            parts = line.split(" ")
            tc.assertEqual(len(parts), 4, line)
            name, kind = parts[2], parts[3]
            tc.assertNotIn(name, seen_type, f"duplicate # TYPE for {name}")
            tc.assertIn(kind, ("counter", "gauge", "histogram", "summary", "untyped"))
            seen_type.add(name)
        else:
            tc.assertRegex(line, SAMPLE_RE, f"invalid sample line: {line}")
            tc.assertIsNotNone(cur)
            families[cur].append(line)
    tc.assertEqual(seen_help, seen_type)
    return families


class ContentNegotiation(unittest.TestCase):
    def test_query_format_overrides_accept(self):
        self.assertTrue(wants_prometheus("application/json", "prometheus"))
        self.assertTrue(wants_prometheus(None, "prometheus"))
        self.assertTrue(wants_prometheus(None, "openmetrics"))

    def test_accept_header_negotiation(self):
        # Standard Prometheus scraper header
        prom_accept = (
            "application/openmetrics-text;version=1.0.0;escaping=allow-utf-8;q=0.6,"
            "application/openmetrics-text;version=0.0.1;q=0.5,"
            "text/plain;version=0.0.4;q=0.4,*/*;q=0.2"
        )
        self.assertTrue(wants_prometheus(prom_accept, None))
        self.assertTrue(wants_prometheus("text/plain; version=0.0.4", None))
        self.assertTrue(wants_prometheus("text/plain", None))
        # Browsers / stats page / JSON clients keep JSON
        self.assertFalse(wants_prometheus(None, None))
        self.assertFalse(wants_prometheus("*/*", None))
        self.assertFalse(wants_prometheus("application/json", None))
        self.assertFalse(wants_prometheus("application/json, text/plain;q=0.5", None))


class UnitPrometheus(unittest.TestCase):
    def test_histogram_monotonic_and_inf(self):
        h = Histogram((0.1, 0.5, 1.0))
        h.observe(0.05)
        h.observe(0.5)
        h.observe(2.0)
        h.observe(-1.0)             # ignored
        h.observe(float("nan"))     # ignored
        _, counts, total, count = h.snapshot()
        self.assertEqual(count, 3)
        self.assertEqual(counts, [1, 2, 2, 3])
        self.assertAlmostEqual(total, 2.55)

    def test_label_escaping(self):
        p = PromStats().snapshot()
        m = {"engine": {"model": 'a"b\\c\nd', "max_context": 4096}, "live": {"state": "idle"}, "totals": {}}
        text = render_prometheus([(m, p)])
        assert_valid_prometheus(self, text)
        self.assertIn(r'model_name="a\"b\\c\nd"', text)

    def test_the_refused_parking_counter(self):
        p = PromStats().snapshot()
        m = {"engine": {"model": "M", "max_context": 4096}, "live": {"state": "idle"}, "totals": {},
             "conversation": {"parked": 0, "bytes": 0, "evictions": 0, "refused": 942}}
        text = render_prometheus([(m, p)])
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_conversation_parking_refused_total{model_name="M"} 942', text)
        del m["conversation"]
        self.assertNotIn("parking_refused", render_prometheus([(m, p)]))

    def test_the_lock_figures_and_park_decisions(self):
        # the keys are the engine's own: parse the CONV line protocol.cpp emits and export what it carries
        conv = conversation_facts("CONV parked=1 bytes=2 evictions=3 refused=3 locked_mib=4 lock_skipped_mib=3"
                                  " refused_no_telemetry=0 refused_guard=0 refused_short=2 not_stored=1 yield_short=0")
        p = PromStats().snapshot()
        m = {"engine": {"model": "M", "max_context": 4096}, "live": {"state": "idle"}, "totals": {},
             "conversation": dict(conv)}
        text = render_prometheus([(m, p)])
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_conversation_cache_locked_bytes{model_name="M"} 4194304', text)
        self.assertIn('basalt_conversation_cache_lock_skipped_bytes_total{model_name="M"} 3145728', text)
        self.assertIn('basalt_conversation_parking_decisions_total{model_name="M",decision="refused_short"} 2', text)
        self.assertIn('basalt_conversation_parking_decisions_total{model_name="M",decision="not_stored"} 1', text)
        self.assertIn('basalt_conversation_parking_decisions_total{model_name="M",decision="yield_short"} 0', text)
        self.assertEqual(len(re.findall(r"^basalt_conversation_parking_decisions_total\{", text, re.M)), 5)
        # an engine that says nothing about the lock or the gates: none of these lines
        quiet = {k: v for k, v in conv.items() if not k.endswith("_mib")
                 and not k.startswith(("refused_no", "refused_guard", "refused_short", "not_stored", "yield_short"))}
        m["conversation"] = quiet
        text = render_prometheus([(m, p)])
        self.assertNotIn("conversation_cache_locked", text)
        self.assertNotIn("lock_skipped", text)
        self.assertNotIn("parking_decisions", text)

    def test_the_disk_tier_figures(self):
        p = PromStats().snapshot()
        conv = {"parked": 0, "bytes": 0, "evictions": 0, "refused": 0,
                "disk_files": 7, "disk_bytes": 3082856832, "disk_counted": 16647847936, "disk_budget": 68719476736,
                "disk_written": 11, "disk_written_bytes": 24117248000, "disk_whole_bytes": 26018865152,
                "disk_read_bytes": 4692988416, "disk_restored": 9, "disk_evicted": 2, "disk_dropped": 1,
                "disk_streamed": 6, "disk_streamed_bytes": 17179869184, "disk_kv_in_files": 5,
                "disk_refused_budget": 0, "disk_refused_volume": 3, "disk_refused_queue": 0}
        m = {"engine": {"model": "M", "max_context": 4096}, "live": {"state": "idle"}, "totals": {},
             "conversation": dict(conv)}
        text = render_prometheus([(m, p)])
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_conversation_disk_conversations{model_name="M"} 7', text)
        self.assertIn('basalt_conversation_disk_bytes{model_name="M"} 3082856832', text)
        self.assertIn('basalt_conversation_disk_counted_bytes{model_name="M"} 16647847936', text)
        self.assertIn('basalt_conversation_disk_budget_bytes{model_name="M"} 68719476736', text)
        self.assertIn('basalt_conversation_disk_writes_total{model_name="M"} 11', text)
        self.assertIn('basalt_conversation_disk_written_bytes_total{model_name="M"} 24117248000', text)
        self.assertIn('basalt_conversation_disk_streamed_writes_total{model_name="M"} 6', text)
        self.assertIn('basalt_conversation_disk_streamed_written_bytes_total{model_name="M"} 17179869184', text)
        self.assertIn('basalt_conversation_disk_kv_in_files_reads_total{model_name="M"} 5', text)
        self.assertIn('basalt_conversation_disk_refusals_total{model_name="M",gate="volume"} 3', text)
        self.assertIn('basalt_conversation_disk_refusals_total{model_name="M",gate="budget"} 0', text)
        self.assertEqual(len(re.findall(r"^basalt_conversation_disk_refusals_total\{", text, re.M)), 3)
        # no disk tier: none of these lines
        m["conversation"] = {k: v for k, v in conv.items() if not k.startswith("disk_")}
        self.assertNotIn("basalt_conversation_disk", render_prometheus([(m, p)]))

    def test_the_decode_gap_metrics(self):
        p = PromStats().snapshot()
        m = {"engine": {"model": "M", "max_context": 4096}, "live": {"state": "idle"}, "totals": {},
             "gaps": {"v": 1, "enabled": True, "bar_ms": 50.0,
                      "counts": {"window_gpu": 3, "cpu_offload": 1, "kv": 7, "emit": 0, "idle": 2, "command": 0,
                                 "other": 0},
                      "gap_max_ms": 12.5,
                      "last": [{"slot": 2, "card": None, "t": 999.0, "gap_ms": 60.0, "cause": "window_gpu",
                                "site": "decode_window"}],
                      "slots": {"0": 12.5, "2": 9.0}, "decode_busy_s": 3.25, "decode_tokens": 812,
                      "engine_start": 996.0}}
        text = render_prometheus([(m, p)])
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_decode_gaps_over_bar_total{model_name="M",cause="window_gpu"} 3', text)
        self.assertIn('basalt_decode_gaps_over_bar_total{model_name="M",cause="other"} 0', text)
        self.assertEqual(len(re.findall(r"^basalt_decode_gaps_over_bar_total\{", text, re.M)), 7)
        self.assertIn('basalt_decode_gap_last_ms{model_name="M",slot="0"} 12.5', text)
        self.assertIn('basalt_decode_gap_last_ms{model_name="M",slot="2"} 9', text)
        self.assertIn('basalt_decode_gap_max_ms{model_name="M"} 12.5', text)
        self.assertIn('basalt_engine_decode_busy_seconds_total{model_name="M"} 3.25', text)
        self.assertIn('basalt_engine_decode_tokens_total{model_name="M"} 812', text)
        del m["gaps"]
        self.assertNotIn("decode_gap", render_prometheus([(m, p)]))
        m["gaps"] = None
        self.assertNotIn("engine_decode", render_prometheus([(m, p)]))

    def test_large_counters_keep_subsecond_precision(self):
        stats = PromStats()
        stats.e2e.observe(100000.0)
        stats.e2e.observe(0.125)
        m = {
            "engine": {"model": "TestModel", "max_context": 4096},
            "live": {"state": "idle"},
            "totals": {"prompt_ms": 1_000_000_250.0, "decode_ms": 1_234_567_890.0},
        }
        text = render_prometheus([(m, stats.snapshot())])
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_prompt_seconds_total{model_name="TestModel"} 1000000.25', text)
        self.assertIn('basalt_decode_seconds_total{model_name="TestModel"} 1234567.89', text)
        self.assertIn('basalt_request_duration_seconds_sum{model_name="TestModel"} 100000.125', text)
        self.assertIn('le="1"', text)
        self.assertIn('le="0.01"', text)

    def test_per_request_token_histograms_and_endpoint_counter(self):
        stats = PromStats()
        stats.record(finish="stop", ttft_s=0.2, duration_s=1.5, decode_ms=1000.0, output_tokens=16,
                     drafts_offered=None, drafts_accepted=None, path="/v1/chat/completions", prompt_tokens=120)
        stats.record(finish="stop", ttft_s=None, duration_s=None, decode_ms=None, output_tokens=0,
                     drafts_offered=None, drafts_accepted=None, path="/v1/messages")
        m = {"engine": {"model": "M", "max_context": 4096}, "live": {"state": "idle"}, "totals": {}}
        text = render_prometheus([(m, stats.snapshot())])
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_api_requests_total{model_name="M",endpoint="/v1/chat/completions"} 1', text)
        self.assertIn('basalt_api_requests_total{model_name="M",endpoint="/v1/messages"} 1', text)
        self.assertIn('basalt_request_prompt_tokens_count{model_name="M"} 1', text)
        self.assertIn('basalt_request_prompt_tokens_sum{model_name="M"} 120', text)
        self.assertIn('le="256"', text)
        # a zero-token reply counts neither histogram
        self.assertIn('basalt_request_output_tokens_count{model_name="M"} 1', text)

    def test_session_figures(self):
        p = PromStats().snapshot()
        m = {"engine": {"model": "M", "max_context": 4096},
             "live": {"state": "idle",
                      "queue": [{"api": "openai", "model": "M", "prompt_tokens": 512, "waited_s": 3.5},
                                {"api": None, "model": "M", "prompt_tokens": None, "waited_s": 9.25}]},
             "totals": {"since": time.time() - 100, "cost_usd": 0.25},
             "best": {"decode": {"tok_s": 84.2, "id": "r_0001", "output_tokens": 300, "time": 0.0},
                      "prefill": {"tok_s": 1200.5, "id": "r_0002", "read_tokens": 4000, "time": 0.0}}}
        text = render_prometheus([(m, p)])
        assert_valid_prometheus(self, text)
        self.assertIsNotNone(re.search(r'^basalt_uptime_seconds\{model_name="M"\} 10\d(\.\d+)?$', text, re.M))
        self.assertIn('basalt_best_decode_tokens_per_second{model_name="M"} 84.2', text)
        self.assertIn('basalt_best_prefill_tokens_per_second{model_name="M"} 1200.5', text)
        self.assertIn('basalt_requests_waiting_prompt_tokens{model_name="M"} 512', text)
        self.assertIn('basalt_requests_waiting_longest_seconds{model_name="M"} 9.25', text)
        self.assertIn('basalt_cost_usd_total{model_name="M"} 0.25', text)
        # no since, no best, an empty queue: those figures stay out, the queue's read as zero
        del m["totals"]["since"]
        del m["best"]
        m["live"]["queue"] = []
        t2 = render_prometheus([(m, p)])
        assert_valid_prometheus(self, t2)
        self.assertNotIn("basalt_uptime_seconds", t2)
        self.assertNotIn("basalt_best_", t2)
        self.assertIn('basalt_requests_waiting_prompt_tokens{model_name="M"} 0', t2)
        self.assertIn('basalt_requests_waiting_longest_seconds{model_name="M"} 0', t2)

    def test_load_progress_and_preemption(self):
        # the preemption figures are rendered from the live state and the engine's preempt clock (the prom
        # snapshot), as upstream's sizing metrics do; this test keeps the load-progress figure of the original
        # commit and checks the preemption pair still renders, with the shapes the server now produces
        p = PromStats().snapshot()
        p["preemptions"] = {"count": 5, "seconds": 1.25}
        m = {"engine": {"model": "M", "max_context": 4096},
             "live": {"state": "loading", "load": {"kind": "weights", "percent": 42.5, "gib": 8}, "preempted": 2},
             "totals": {}}
        text = render_prometheus([(m, p)])
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_model_load_progress{model_name="M"} 0.425', text)
        self.assertIn('basalt_requests_preempted{model_name="M"} 2', text)
        self.assertIn('basalt_preemptions_total{model_name="M"} 5', text)
        self.assertIn('basalt_preemption_seconds_total{model_name="M"} 1.25', text)
        # a wake has no percent: the load figure stays out; a server that never preempted says nothing either
        m["live"]["load"] = {"kind": "wake"}
        m["live"].pop("preempted")
        p.pop("preemptions")
        t2 = render_prometheus([(m, p)])
        assert_valid_prometheus(self, t2)
        self.assertNotIn("basalt_model_load_progress", t2)
        self.assertNotIn("basalt_requests_preempted", t2)
        self.assertNotIn("preemption", t2)

    def test_slot_figures(self):
        p = PromStats().snapshot()
        m = {"engine": {"model": "M", "max_context": 4096}, "live": {"state": "generating"}, "totals": {},
             "slots": [
                 {"id": 0, "n_ctx": 4096, "is_processing": True, "state": "decoding", "api": "openai", "model": "M",
                  "tok_s": 61.3, "generated": 120, "max_tokens": 512, "prompt_tokens": 300, "prefill_done": 300,
                  "reused": 64, "ttft_s": 0.42, "draft_len": 2.5, "ctx_used": 420,
                  "drafts_offered": 40, "drafts_accepted": 25, "started": 0.0, "path": "/v1/chat/completions",
                  "prompt_ms": 12.0, "accept_pos": [0.6, 0.3], "accept_hist": None,
                  "hit": {"vram": 0.8, "peer": 0.1, "cpu": 0.1, "lookups_s": 900, "peer_s": 90, "ram_s": 45}},
                 {"id": 1, "n_ctx": 4096, "is_processing": False, "state": "preempted", "api": None, "model": None,
                  "tok_s": 0.0, "generated": 0, "max_tokens": None, "prompt_tokens": 0, "prefill_done": 0,
                  "reused": None, "ttft_s": None, "draft_len": None, "ctx_used": 900,
                  "drafts_offered": None, "drafts_accepted": None, "started": None, "path": None,
                  "prompt_ms": None, "accept_pos": None, "accept_hist": None, "hit": None},
             ]}
        text = render_prometheus([(m, p)])
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_slot_state{model_name="M",slot="0",state="decoding"} 1', text)
        self.assertIn('basalt_slot_state{model_name="M",slot="0",state="idle"} 0', text)
        self.assertEqual(len(re.findall(r'^basalt_slot_state\{model_name="M",slot="0"', text, re.M)), 4)
        self.assertIn('basalt_slot_state{model_name="M",slot="1",state="preempted"} 1', text)
        self.assertIn('basalt_slot_decode_tokens_per_second{model_name="M",slot="0"} 61.3', text)
        self.assertIn('basalt_slot_decode_tokens_per_second{model_name="M",slot="1"} 0', text)
        self.assertIn('basalt_slot_context_tokens{model_name="M",slot="1"} 900', text)
        self.assertIn('basalt_slot_context_max_tokens{model_name="M",slot="0"} 4096', text)
        self.assertIn('basalt_slot_generated_tokens{model_name="M",slot="0"} 120', text)
        self.assertIn('basalt_slot_max_output_tokens{model_name="M",slot="0"} 512', text)
        self.assertIn('basalt_slot_ttft_seconds{model_name="M",slot="0"} 0.42', text)
        self.assertIn('basalt_slot_draft_tokens_offered{model_name="M",slot="0"} 40', text)
        self.assertIn('basalt_slot_draft_tokens_accepted{model_name="M",slot="0"} 25', text)
        self.assertIn('basalt_slot_expert_lookups_per_second{model_name="M",slot="0",tier="total"} 900', text)
        self.assertIn('basalt_slot_expert_lookups_per_second{model_name="M",slot="0",tier="peer"} 90', text)
        self.assertIn('basalt_slot_expert_lookups_per_second{model_name="M",slot="0",tier="ram"} 45', text)
        # an idle slot's missing figures stay out, its state and context do not
        for line in text.splitlines():
            if line.startswith("basalt_slot_max_output_tokens{") or line.startswith("basalt_slot_ttft_seconds{"):
                self.assertIn('slot="0"', line)
            if line.startswith("basalt_slot_draft_tokens") or line.startswith("basalt_slot_expert_lookups"):
                self.assertIn('slot="0"', line)
        # no slots: the families stay out
        m.pop("slots")
        t2 = render_prometheus([(m, p)])
        self.assertNotIn("basalt_slot_", t2)

    def test_dense_model_weight_bytes(self):
        p = PromStats().snapshot()
        m = {"engine": {"model": "M", "max_context": 4096,
                        "gpu_weight_bytes": 8 << 30, "host_weight_bytes": 2 << 30,
                        "host_embedding_bytes": 1 << 29, "host_vision_bytes": 1 << 28,
                        "spill": {"bytes": 1 << 30}},
             "live": {"state": "idle"}, "totals": {}}
        text = render_prometheus([(m, p)])
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_model_weight_bytes{model_name="M",location="gpu"} 8589934592', text)
        self.assertIn('basalt_model_weight_bytes{model_name="M",location="host"} 2147483648', text)
        self.assertIn('basalt_model_weight_bytes{model_name="M",location="host_embedding"} 536870912', text)
        self.assertIn('basalt_model_weight_bytes{model_name="M",location="host_vision"} 268435456', text)
        self.assertIn('basalt_model_weight_bytes{model_name="M",location="ssd"} 1073741824', text)
        # a model with no weight figures at all emits none of them
        m2 = {"engine": {"model": "M", "max_context": 4096}, "live": {"state": "idle"}, "totals": {}}
        self.assertNotIn("basalt_model_weight_bytes", render_prometheus([(m2, p)]))

    def test_hardware_console_figures(self):
        p = PromStats().snapshot()
        m = {"engine": {"model": "M", "max_context": 4096, "version": "0.7.3", "commit": "abc123"},
             "live": {"state": "idle"}, "totals": {},
             "hardware": {
                 "gpus": [{"name": "RTX 5090", "mem_used": 1000, "mem_total": 32000,
                           "power_limit": 575.0, "sm_clock": 2620, "mem_clock": 1750,
                           "pcie_rx_mb": 12.5, "pcie_tx_mb": 3.25, "pcie_gen": 5, "pcie_gen_max": 5,
                           "pcie_width": 16, "h2d_gbps": 52.1, "throttle": "power cap, thermal"}],
                 "ram_used": 1000, "ram_total": 64000,
                 "cpu": 37.5, "cpu_ccd": [42.0, None],
                 "disk_read_mb": 120.5,
             },
             "hardware_static": {"gpus": [{"name": "RTX 5090"}], "driver": "570.86.15", "cuda": "12.8",
                                 "cpu_name": "AMD Ryzen AI 9 HX 370"}}
        text = render_prometheus([(m, p)])
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_gpu_power_limit_watts{gpu="0",name="RTX 5090"} 575', text)
        self.assertIn('basalt_gpu_sm_clock_megahertz{gpu="0",name="RTX 5090"} 2620', text)
        self.assertIn('basalt_gpu_memory_clock_megahertz{gpu="0",name="RTX 5090"} 1750', text)
        self.assertIn('basalt_gpu_pcie_receive_bytes_per_second{gpu="0",name="RTX 5090"} 13107200', text)
        self.assertIn('basalt_gpu_pcie_transmit_bytes_per_second{gpu="0",name="RTX 5090"} 3407872', text)
        self.assertIn('basalt_gpu_pcie_generation{gpu="0",name="RTX 5090"} 5', text)
        self.assertIn('basalt_gpu_pcie_width{gpu="0",name="RTX 5090"} 16', text)
        self.assertIn('basalt_gpu_host_to_device_gigabytes_per_second{gpu="0",name="RTX 5090"} 52.1', text)
        self.assertIn('basalt_gpu_clocks_throttled{gpu="0",name="RTX 5090",reason="power_cap"} 1', text)
        self.assertIn('basalt_gpu_clocks_throttled{gpu="0",name="RTX 5090",reason="thermal"} 1', text)
        self.assertIn('basalt_gpu_clocks_throttled{gpu="0",name="RTX 5090",reason="sync_boost"} 0', text)
        self.assertEqual(len(re.findall(r'^basalt_gpu_clocks_throttled\{', text, re.M)), 6)
        self.assertIn('basalt_cpu_utilization_ratio 0.375', text)
        self.assertIn('basalt_cpu_ccd_utilization_ratio{ccd="0"} 0.42', text)
        self.assertEqual(len(re.findall(r'^basalt_cpu_ccd_utilization_ratio\{', text, re.M)), 1)   # the None CCD stays out
        self.assertIn('basalt_disk_read_bytes_per_second 126353408', text)
        self.assertIn('basalt_build_info{version="0.7.3",commit="abc123",driver="570.86.15",cuda="12.8",'
                      'cpu_model="AMD Ryzen AI 9 HX 370"} 1', text)
        # nothing readable: the once-per-scrape figures stay out
        m2 = {"engine": {"model": "M", "max_context": 4096}, "live": {"state": "idle"}, "totals": {},
              "hardware": {"gpus": []}}
        t2 = render_prometheus([(m2, p)])
        assert_valid_prometheus(self, t2)
        for family in ("power_limit", "sm_clock", "memory_clock", "pcie_", "throttled", "cpu_utilization",
                       "ccd_utilization", "disk_read", "build_info"):
            self.assertNotIn(family, t2)


class LastRequestMetrics(unittest.TestCase):
    """The slots' LAST REQUEST figures: each slot's newest finished request from the history, read as the console's
    mine() reads it (a request the server placed in no slot ran in slot 0). A field the request never reported stays
    out; nothing here is a zero of its own."""

    def render(self, m: dict) -> str:
        text = render_prometheus([(m, PromStats().snapshot())])
        assert_valid_prometheus(self, text)
        return text

    def idle_slot(self, i: int) -> dict:
        """An idle slot's row as the server sends it: no request running, the slot's own figures only."""
        return {"id": i, "n_ctx": 4096, "is_processing": False, "state": "idle", "api": None, "model": None,
                "tok_s": 0.0, "generated": 0, "max_tokens": None, "prompt_tokens": 0, "prefill_done": 0,
                "reused": None, "ttft_s": None, "draft_len": None, "ctx_used": 0, "drafts_offered": None,
                "drafts_accepted": None, "started": None, "path": None, "prompt_ms": None, "accept_pos": None,
                "accept_hist": None, "hit": None}

    def metrics(self, slots: list, requests: list) -> str:
        return self.render({"engine": {"model": "M", "max_context": 4096}, "live": {"state": "idle"},
                            "totals": {}, "slots": slots, "requests": requests})

    def last_request_lines(self, text: str) -> list:
        return [ln for ln in text.splitlines() if ln.startswith("basalt_slot_last_request_")]

    def assert_only_model_and_slot_labels(self, text: str) -> None:
        # every sample carries exactly the model_name and slot labels and a plain number: no extra label, no
        # fabricated value
        bad = [ln for ln in self.last_request_lines(text)
               if not re.match(r'^basalt_slot_last_request_\w+\{model_name="M",slot="\d+"\} [-+0-9.e]+$', ln)]
        self.assertEqual(bad, [])

    def test_a_finished_request_fills_the_slots_last_request_figures(self):
        # the slot's last finished request: every figure it reported, in the request's own numbers
        text = self.metrics([self.idle_slot(0)], [
            {"id": "r_0001", "slot": 0, "prompt_tokens": 300, "prompt_ms": 250.0, "reused": 100,
             "output_tokens": 12, "decode_tok_s": 90.5, "duration_s": 1.4, "finish": "stop"}])
        self.assertIn('basalt_slot_last_request_prompt_tokens{model_name="M",slot="0"} 300', text)
        self.assertIn('basalt_slot_last_request_prompt_duration_seconds{model_name="M",slot="0"} 0.25', text)
        self.assertIn('basalt_slot_last_request_prefix_cache_hit_ratio{model_name="M",slot="0"} 0.3333333333333333', text)
        self.assertIn('basalt_slot_last_request_decode_tokens_per_second{model_name="M",slot="0"} 90.5', text)
        self.assertEqual(len(self.last_request_lines(text)), 4)      # one sample per family, nothing else
        self.assert_only_model_and_slot_labels(text)

    def test_prompt_ms_is_reported_in_seconds(self):
        # the engine's prompt_ms is milliseconds; the figure is seconds, for a float and an int alike
        text = self.metrics([self.idle_slot(0), self.idle_slot(1)], [
            {"id": "r_0002", "slot": 1, "prompt_tokens": 40, "prompt_ms": 75, "reused": 0, "decode_tok_s": 5.0},
            {"id": "r_0001", "slot": 0, "prompt_tokens": 100, "prompt_ms": 1500.0, "reused": 25, "decode_tok_s": 10.0}])
        self.assertIn('basalt_slot_last_request_prompt_duration_seconds{model_name="M",slot="0"} 1.5', text)
        self.assertIn('basalt_slot_last_request_prompt_duration_seconds{model_name="M",slot="1"} 0.075', text)
        self.assertEqual(len(self.last_request_lines(text)), 8)

    def test_a_zero_reused_prefix_is_a_zero_ratio_not_a_missing_one(self):
        # reused = 0 is a fact (the cache served nothing): the ratio is 0, not absent
        text = self.metrics([self.idle_slot(0)], [
            {"id": "r_0001", "slot": 0, "prompt_tokens": 200, "prompt_ms": 150.0, "reused": 0, "decode_tok_s": 80.0}])
        self.assertIn('basalt_slot_last_request_prefix_cache_hit_ratio{model_name="M",slot="0"} 0', text)
        self.assertIn('basalt_slot_last_request_prompt_tokens{model_name="M",slot="0"} 200', text)
        self.assertEqual(len(self.last_request_lines(text)), 4)

    def test_a_missing_reused_leaves_the_ratio_out(self):
        # the engine never reported reused: the ratio's series stays out, the request's other figures do not
        text = self.metrics([self.idle_slot(0)], [
            {"id": "r_0001", "slot": 0, "prompt_tokens": 200, "prompt_ms": 150.0, "reused": None, "decode_tok_s": 80.0}])
        self.assertNotIn("prefix_cache_hit_ratio", text)
        self.assertIn('basalt_slot_last_request_prompt_tokens{model_name="M",slot="0"} 200', text)
        self.assertIn('basalt_slot_last_request_prompt_duration_seconds{model_name="M",slot="0"} 0.15', text)
        self.assertIn('basalt_slot_last_request_decode_tokens_per_second{model_name="M",slot="0"} 80', text)
        self.assertEqual(len(self.last_request_lines(text)), 3)

    def test_prompt_tokens_that_are_not_positive_have_no_ratio_but_keep_their_figure(self):
        # the ratio needs a positive prompt to divide by; the prompt figure itself is the request's own, even at 0
        text = self.metrics([self.idle_slot(0), self.idle_slot(1)], [
            {"id": "r_0002", "slot": 1, "prompt_tokens": -5, "prompt_ms": 10.0, "reused": 3, "decode_tok_s": 1.0},
            {"id": "r_0001", "slot": 0, "prompt_tokens": 0, "prompt_ms": 10.0, "reused": 0, "decode_tok_s": 1.0}])
        self.assertIn('basalt_slot_last_request_prompt_tokens{model_name="M",slot="0"} 0', text)
        self.assertIn('basalt_slot_last_request_prompt_tokens{model_name="M",slot="1"} -5', text)
        self.assertNotIn("prefix_cache_hit_ratio", text)
        self.assertEqual(len(self.last_request_lines(text)), 6)      # two slots x three families, no ratio

    def test_unreported_prompt_ms_and_decode_rate_stay_out(self):
        # a request that generated nothing has no decode rate and no prompt read time: neither series appears
        text = self.metrics([self.idle_slot(0)], [
            {"id": "r_0001", "slot": 0, "prompt_tokens": 100, "prompt_ms": None, "reused": 50, "decode_tok_s": None}])
        self.assertIn('basalt_slot_last_request_prompt_tokens{model_name="M",slot="0"} 100', text)
        self.assertIn('basalt_slot_last_request_prefix_cache_hit_ratio{model_name="M",slot="0"} 0.5', text)
        self.assertNotIn("prompt_duration_seconds", text)
        self.assertNotIn("last_request_decode", text)
        self.assertEqual(len(self.last_request_lines(text)), 2)

    def test_each_slot_shows_only_its_own_last_request(self):
        # two slots: each finished request belongs to the slot that ran it, and only to it
        text = self.metrics([self.idle_slot(0), self.idle_slot(1)], [
            {"id": "r_0002", "slot": 1, "prompt_tokens": 300, "prompt_ms": 250.0, "reused": 100, "decode_tok_s": 90.5},
            {"id": "r_0001", "slot": 0, "prompt_tokens": 200, "prompt_ms": 150.0, "reused": 0, "decode_tok_s": 60.0}])
        self.assertIn('basalt_slot_last_request_prompt_tokens{model_name="M",slot="0"} 200', text)
        self.assertIn('basalt_slot_last_request_prefix_cache_hit_ratio{model_name="M",slot="0"} 0', text)
        self.assertIn('basalt_slot_last_request_decode_tokens_per_second{model_name="M",slot="0"} 60', text)
        self.assertIn('basalt_slot_last_request_prompt_tokens{model_name="M",slot="1"} 300', text)
        self.assertIn('basalt_slot_last_request_prompt_duration_seconds{model_name="M",slot="1"} 0.25', text)
        self.assertIn('basalt_slot_last_request_decode_tokens_per_second{model_name="M",slot="1"} 90.5', text)
        self.assertEqual(len(self.last_request_lines(text)), 8)
        self.assert_only_model_and_slot_labels(text)

    def test_a_request_the_server_placed_in_no_slot_ran_in_slot_0(self):
        # the console's mine() gives a slotless request to slot 0; no other slot ever shows it
        text = self.metrics([self.idle_slot(0), self.idle_slot(1)], [
            {"id": "r_0001", "slot": None, "prompt_tokens": 200, "prompt_ms": 150.0, "reused": 0, "decode_tok_s": 60.0}])
        self.assertIn('basalt_slot_last_request_prompt_tokens{model_name="M",slot="0"} 200', text)
        self.assertIn('basalt_slot_last_request_prompt_duration_seconds{model_name="M",slot="0"} 0.15', text)
        self.assertIn('basalt_slot_last_request_prefix_cache_hit_ratio{model_name="M",slot="0"} 0', text)
        self.assertIn('basalt_slot_last_request_decode_tokens_per_second{model_name="M",slot="0"} 60', text)
        self.assertEqual(len(self.last_request_lines(text)), 4)      # all four on slot 0
        self.assertFalse([ln for ln in self.last_request_lines(text) if 'slot="1"' in ln])
        self.assert_only_model_and_slot_labels(text)

    def test_an_empty_or_missing_history_has_no_last_request_figures(self):
        # no finished request yet: the families stay out entirely; the slot's own figures still render
        text = self.metrics([self.idle_slot(0)], [])
        self.assertNotIn("basalt_slot_last_request", text)
        self.assertIn("basalt_slot_state", text)
        m = {"engine": {"model": "M", "max_context": 4096}, "live": {"state": "idle"}, "totals": {},
             "slots": [self.idle_slot(0)]}
        self.assertNotIn("basalt_slot_last_request", self.render(m))     # no "requests" key at all
        m["requests"] = None
        self.assertNotIn("basalt_slot_last_request", self.render(m))     # a null history

    def test_a_newer_request_replaces_the_slots_previous_one(self):
        # the history is newest first: the slot's figures are its newest entry's, the older ones never show
        text = self.metrics([self.idle_slot(0)], [
            {"id": "r_0003", "slot": 0, "prompt_tokens": 300, "prompt_ms": 250.0, "reused": 100, "decode_tok_s": 90.5},
            {"id": "r_0002", "slot": 0, "prompt_tokens": 200, "prompt_ms": 150.0, "reused": 50, "decode_tok_s": 10.0},
            {"id": "r_0001", "slot": 0, "prompt_tokens": 100, "prompt_ms": 50.0, "reused": 25, "decode_tok_s": 1.0}])
        self.assertCountEqual(self.last_request_lines(text), [
            'basalt_slot_last_request_prompt_tokens{model_name="M",slot="0"} 300',
            'basalt_slot_last_request_prompt_duration_seconds{model_name="M",slot="0"} 0.25',
            'basalt_slot_last_request_prefix_cache_hit_ratio{model_name="M",slot="0"} 0.3333333333333333',
            'basalt_slot_last_request_decode_tokens_per_second{model_name="M",slot="0"} 90.5'])
        self.assert_only_model_and_slot_labels(text)

    def test_an_idle_slot_keeps_its_last_request_figures(self):
        # the request ended and the slot is idle: its last request's figures stand, beside the live rate's zero
        # (the live decode gauge is the slot's now; the last request's mean is its history's)
        text = self.metrics([self.idle_slot(0)], [
            {"id": "r_0001", "slot": 0, "prompt_tokens": 300, "prompt_ms": 250.0, "reused": 100, "decode_tok_s": 90.5}])
        self.assertIn('basalt_slot_last_request_prompt_tokens{model_name="M",slot="0"} 300', text)
        self.assertIn('basalt_slot_last_request_decode_tokens_per_second{model_name="M",slot="0"} 90.5', text)
        self.assertIn('basalt_slot_decode_tokens_per_second{model_name="M",slot="0"} 0', text)
        self.assertIn('basalt_slot_state{model_name="M",slot="0",state="idle"} 1', text)

    # ---- the prefill rate: the tokens the prefix cache did not serve over the prompt read time, from 512 of them on ----

    def test_a_read_below_the_console_threshold_stays_out(self):
        # 300 new tokens: the console shows no rate for a read this small, so the family stays out while the
        # request's other figures stand
        text = self.metrics([self.idle_slot(0)], [
            {"id": "r_0001", "slot": 0, "prompt_tokens": 300, "prompt_ms": 250.0, "reused": 0,
             "output_tokens": 12, "decode_tok_s": 90.5, "duration_s": 1.4, "finish": "stop"}])
        self.assertNotIn("basalt_slot_last_request_prefill_tokens_per_second", text)
        self.assertEqual(len(self.last_request_lines(text)), 4)
        self.assert_only_model_and_slot_labels(text)

    def test_the_prefill_rate_of_a_real_read(self):
        # (700 - 100) new tokens read in 500 ms: 1200 tok/s, the console's formula
        text = self.metrics([self.idle_slot(0)], [
            {"id": "r_0001", "slot": 0, "prompt_tokens": 700, "prompt_ms": 500.0, "reused": 100,
             "output_tokens": 12, "decode_tok_s": 90.5, "duration_s": 1.4, "finish": "stop"}])
        self.assertIn('basalt_slot_last_request_prefill_tokens_per_second{model_name="M",slot="0"} 1200', text)
        self.assertEqual(len(self.last_request_lines(text)), 5)
        self.assert_only_model_and_slot_labels(text)

    def test_the_prefill_rate_never_counts_the_cached_tokens(self):
        # the cached 100 tokens are out of the count: the rate is not the whole prompt over the time (1400)
        text = self.metrics([self.idle_slot(0)], [
            {"id": "r_0001", "slot": 0, "prompt_tokens": 700, "prompt_ms": 500.0, "reused": 100, "decode_tok_s": 1.0}])
        self.assertIn('basalt_slot_last_request_prefill_tokens_per_second{model_name="M",slot="0"} 1200', text)
        self.assertNotIn('basalt_slot_last_request_prefill_tokens_per_second{model_name="M",slot="0"} 1400', text)

    def test_all_tokens_reused_has_no_prefill_rate(self):
        # the cache served the whole prompt: no new token was read, so there is no rate; the ratio reads 1
        text = self.metrics([self.idle_slot(0)], [
            {"id": "r_0001", "slot": 0, "prompt_tokens": 600, "prompt_ms": 300.0, "reused": 600, "decode_tok_s": 80.0}])
        self.assertNotIn("basalt_slot_last_request_prefill_tokens_per_second", text)
        self.assertIn('basalt_slot_last_request_prefix_cache_hit_ratio{model_name="M",slot="0"} 1', text)
        self.assertEqual(len(self.last_request_lines(text)), 4)

    def test_the_threshold_is_512_new_tokens(self):
        # 511 new tokens stay out, 512 come in (the console's MIN_READ)
        text = self.metrics([self.idle_slot(0), self.idle_slot(1)], [
            {"id": "r_0002", "slot": 1, "prompt_tokens": 612, "prompt_ms": 500.0, "reused": 100, "decode_tok_s": 1.0},
            {"id": "r_0001", "slot": 0, "prompt_tokens": 611, "prompt_ms": 500.0, "reused": 100, "decode_tok_s": 1.0}])
        self.assertNotIn('basalt_slot_last_request_prefill_tokens_per_second{model_name="M",slot="0"}', text)
        self.assertIn('basalt_slot_last_request_prefill_tokens_per_second{model_name="M",slot="1"} 1024', text)

    def test_a_non_positive_prompt_ms_stays_out(self):
        # a rate needs a positive read time: zero, negative and missing alike stay out
        text = self.metrics([self.idle_slot(0), self.idle_slot(1), self.idle_slot(2)], [
            {"id": "r_0003", "slot": 2, "prompt_tokens": 1000, "prompt_ms": None, "reused": 0, "decode_tok_s": 1.0},
            {"id": "r_0002", "slot": 1, "prompt_tokens": 1000, "prompt_ms": -50.0, "reused": 0, "decode_tok_s": 1.0},
            {"id": "r_0001", "slot": 0, "prompt_tokens": 1000, "prompt_ms": 0, "reused": 0, "decode_tok_s": 1.0}])
        self.assertNotIn("basalt_slot_last_request_prefill_tokens_per_second", text)

    def test_missing_prompt_tokens_stay_out(self):
        # no prompt count (none, none positive or none numeric): no rate can be computed, however big the read time
        text = self.metrics([self.idle_slot(0), self.idle_slot(1), self.idle_slot(2)], [
            {"id": "r_0003", "slot": 2, "prompt_tokens": "700", "prompt_ms": 500.0, "reused": 0, "decode_tok_s": 1.0},
            {"id": "r_0002", "slot": 1, "prompt_tokens": None, "prompt_ms": 500.0, "reused": 0, "decode_tok_s": 1.0},
            {"id": "r_0001", "slot": 0, "prompt_tokens": 0, "prompt_ms": 500.0, "reused": 0, "decode_tok_s": 1.0}])
        self.assertNotIn("basalt_slot_last_request_prefill_tokens_per_second", text)

    def test_missing_reused_stays_out(self):
        # without the reuse count the read cannot be computed: the rate stays out even with a big prompt
        text = self.metrics([self.idle_slot(0), self.idle_slot(1)], [
            {"id": "r_0002", "slot": 1, "prompt_tokens": 1000, "prompt_ms": 500.0, "reused": "100", "decode_tok_s": 1.0},
            {"id": "r_0001", "slot": 0, "prompt_tokens": 1000, "prompt_ms": 500.0, "reused": None, "decode_tok_s": 1.0}])
        self.assertNotIn("basalt_slot_last_request_prefill_tokens_per_second", text)

    def test_an_idle_slot_keeps_its_prefill_rate(self):
        # the request ended and the slot is idle: its last request's prefill rate stands, beside the live rate's zero
        text = self.metrics([self.idle_slot(0)], [
            {"id": "r_0001", "slot": 0, "prompt_tokens": 700, "prompt_ms": 500.0, "reused": 100, "decode_tok_s": 90.5}])
        self.assertIn('basalt_slot_last_request_prefill_tokens_per_second{model_name="M",slot="0"} 1200', text)
        self.assertIn('basalt_slot_decode_tokens_per_second{model_name="M",slot="0"} 0', text)
        self.assertIn('basalt_slot_state{model_name="M",slot="0",state="idle"} 1', text)

    def test_the_newest_request_of_a_slot_gives_the_rate(self):
        # three requests of one slot, newest first: the rate is the newest's, the older ones never show
        text = self.metrics([self.idle_slot(0)], [
            {"id": "r_0003", "slot": 0, "prompt_tokens": 700, "prompt_ms": 500.0, "reused": 100, "decode_tok_s": 90.5},
            {"id": "r_0002", "slot": 0, "prompt_tokens": 900, "prompt_ms": 300.0, "reused": 0, "decode_tok_s": 10.0},
            {"id": "r_0001", "slot": 0, "prompt_tokens": 100, "prompt_ms": 50.0, "reused": 25, "decode_tok_s": 1.0}])
        self.assertCountEqual(self.last_request_lines(text), [
            'basalt_slot_last_request_prompt_tokens{model_name="M",slot="0"} 700',
            'basalt_slot_last_request_prompt_duration_seconds{model_name="M",slot="0"} 0.5',
            'basalt_slot_last_request_prefix_cache_hit_ratio{model_name="M",slot="0"} 0.14285714285714285',
            'basalt_slot_last_request_prefill_tokens_per_second{model_name="M",slot="0"} 1200',
            'basalt_slot_last_request_decode_tokens_per_second{model_name="M",slot="0"} 90.5'])
        self.assert_only_model_and_slot_labels(text)

    def test_a_cancelled_read_keeps_the_tokens_it_read(self):
        # cancelled mid-read: the history's prompt_tokens is what got through (reused + read), so the rate is over
        # the tokens actually read; below the threshold it stays out like any other small read
        text = self.metrics([self.idle_slot(0), self.idle_slot(1)], [
            {"id": "r_0002", "slot": 1, "prompt_tokens": 300, "prompt_ms": 100.0, "reused": 100,
             "output_tokens": 0, "decode_tok_s": None, "finish": "cancel"},
            {"id": "r_0001", "slot": 0, "prompt_tokens": 800, "prompt_ms": 250.0, "reused": 200,
             "output_tokens": 0, "decode_tok_s": None, "finish": "cancel"}])
        self.assertNotIn('basalt_slot_last_request_prefill_tokens_per_second{model_name="M",slot="1"}', text)
        self.assertIn('basalt_slot_last_request_prefill_tokens_per_second{model_name="M",slot="0"} 2400', text)


class SingleModelMetrics(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, ["Hello world."], max_context=4096)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"),
                           model_name="TestModel")
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, method: str, path: str, body: dict | None = None, headers: dict | None = None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            hdrs = dict(headers or {})
            payload = None
            if body is not None:
                payload = json.dumps(body).encode("utf-8")
                hdrs["Content-Type"] = "application/json"
            c.request(method, path, payload, hdrs)
            r = c.getresponse()
            return r.status, r.getheader("Content-Type") or "", r.read().decode("utf-8")
        finally:
            c.close()

    def test_default_metrics_is_json(self):
        status, ct, raw = self.request("GET", "/metrics")
        self.assertEqual(status, 200)
        self.assertIn("application/json", ct)
        data = json.loads(raw)
        self.assertEqual(data["engine"]["model"], "TestModel")

    def test_resident_expert_amount_and_requested_budget_are_distinct(self):
        from serve.engine.process import info_facts

        path = "/metrics?format=prometheus"
        status, _, text = self.request("GET", path)
        self.assertEqual(status, 200)
        self.assertNotIn("basalt_ram_experts_bytes", text)
        self.assertNotIn("basalt_resident_budget_requested_bytes", text)
        self.engine.info = info_facts("INFO ram_experts_mib=0")
        status, _, text = self.request("GET", path)
        self.assertEqual(status, 200)
        self.assertIn('basalt_ram_experts_bytes{model_name="TestModel"} 0', text)
        self.assertNotIn("basalt_resident_budget_requested_bytes", text)

        self.engine.info.update(info_facts("INFO ram_experts_mib=8192 resident_budget_requested_bytes=25769803776"))
        status, _, raw = self.request("GET", "/metrics")
        self.assertEqual(status, 200)
        engine = json.loads(raw)["engine"]
        self.assertEqual(engine["resident_budget_requested_bytes"], 24 << 30)
        self.assertEqual(engine["ram_experts_mib"], 8192)
        status, _, text = self.request("GET", path)
        self.assertEqual(status, 200)
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_ram_experts_bytes{model_name="TestModel"} 8589934592', text)
        self.assertIn('basalt_resident_budget_requested_bytes{model_name="TestModel"} 25769803776', text)

    def test_prometheus_via_accept_and_query(self):
        # Run one completion so counters & histograms are populated
        st, _, _ = self.request("POST", "/v1/chat/completions", {
            "model": "TestModel",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
        })
        self.assertEqual(st, 200)

        for path, hdrs in (
            ("/metrics", {"Accept": "application/openmetrics-text;version=1.0.0;q=0.5,text/plain;version=0.0.4;q=0.4,*/*;q=0.2"}),
            ("/metrics?format=prometheus", {"Accept": "application/json"}),
        ):
            with self.subTest(path=path):
                status, ct, text = self.request("GET", path, headers=hdrs)
                self.assertEqual(status, 200)
                self.assertEqual(ct, CONTENT_TYPE)
                fams = assert_valid_prometheus(self, text)
                self.assertIn("basalt_requests_running", fams)
                self.assertIn("basalt_requests_waiting", fams)
                self.assertIn("basalt_prompt_tokens_total", fams)
                self.assertIn("basalt_generation_tokens_total", fams)
                self.assertIn("basalt_time_to_first_token_seconds", fams)
                self.assertIn("basalt_request_duration_seconds", fams)
                self.assertIn("basalt_time_per_output_token_seconds", fams)
                self.assertIn("basalt_model_state", fams)
                self.assertIn('basalt_requests_finished_total{model_name="TestModel",finished_reason="stop"} 1', text)
                self.assertIn('basalt_request_duration_seconds_count{model_name="TestModel"} 1', text)
                self.assertIn('basalt_max_context_tokens{model_name="TestModel"} 4096', text)
                # the console's figures: the endpoint counter, the per-request token histograms, the session
                # figures, the slots and the build
                self.assertIn('basalt_api_requests_total{model_name="TestModel",endpoint="/v1/chat/completions"} 1', text)
                self.assertIn('basalt_request_prompt_tokens_count{model_name="TestModel"} 1', text)
                self.assertIn('basalt_request_output_tokens_count{model_name="TestModel"} 1', text)
                self.assertIn("basalt_uptime_seconds", fams)
                self.assertIn("basalt_requests_waiting_prompt_tokens", fams)
                self.assertIn("basalt_slot_state", fams)
                self.assertIn("basalt_cost_usd_total", fams)
                # the slot's LAST REQUEST: the completed request's prompt tokens, on the slot it ran in. The mock
                # reports no timings, so the request's other figures stay out, as they must — the prefill rate
                # needs a read time it does not have
                self.assertIn("basalt_slot_last_request_prompt_tokens", fams)
                self.assertNotIn("basalt_slot_last_request_prefill_tokens_per_second", fams)
                status, _, raw = self.request("GET", "/metrics")
                self.assertEqual(status, 200)
                shown = json.loads(raw)["requests"][0]
                slot = shown["slot"] if shown["slot"] is not None else 0
                self.assertIn(f'basalt_slot_last_request_prompt_tokens{{model_name="TestModel",slot="{slot}"}} '
                              f'{shown["prompt_tokens"]}', text)

    def test_the_last_request_prefill_rate_over_http(self):
        # a request whose engine run reported its read figures: the family appears on /metrics with the rate the
        # history's own fields give. The 700-byte prompt is long enough to pass the 512-new-token threshold
        generate = self.engine.generate

        def generate_with_read(*args, **kwargs):
            try:
                yield from generate(*args, **kwargs)
            finally:  # the service closes the generator on the end token
                self.engine.last = {"generated": 4, "prompt_ms": 500.0, "decode_ms": 40.0,
                                    "finish": "stop", "reused": 100}

        self.engine.generate = generate_with_read
        st, _, _ = self.request("POST", "/v1/chat/completions", {
            "model": "TestModel",
            "messages": [{"role": "user", "content": "x" * 700}],
            "max_tokens": 8,
        })
        self.assertEqual(st, 200)
        status, _, raw = self.request("GET", "/metrics")
        self.assertEqual(status, 200)
        shown = json.loads(raw)["requests"][0]
        read = shown["prompt_tokens"] - shown["reused"]
        self.assertGreaterEqual(read, 512)          # the threshold: this prompt reads enough past the cache
        status, _, text = self.request("GET", "/metrics?format=prometheus")
        self.assertEqual(status, 200)
        assert_valid_prometheus(self, text)
        slot = shown["slot"] if shown["slot"] is not None else 0
        lines = [ln for ln in text.splitlines() if ln.startswith(
            f'basalt_slot_last_request_prefill_tokens_per_second{{model_name="TestModel",slot="{slot}"}}')]
        self.assertEqual(len(lines), 1)
        self.assertEqual(float(lines[0].rsplit(" ", 1)[1]), read / (shown["prompt_ms"] / 1000))

    def test_raw_completions_record_request_metrics(self):
        generate = self.engine.generate

        def generate_with_timings(*args, **kwargs):
            try:
                yield from generate(*args, **kwargs)
            finally:  # the service closes the generator on the end token
                self.engine.last = {"generated": 12, "prompt_ms": 5.0, "decode_ms": 120.0, "finish": "stop",
                                    "drafts_offered": 8, "drafts_accepted": 5}

        self.engine.generate = generate_with_timings
        model = '{model_name="TestModel"}'
        for count, (path, options, stream) in enumerate((
            ("/v1/completions", {"max_tokens": 16}, False),
            ("/v1/completions", {"max_tokens": 16, "stream": True}, True),
            ("/api/v1/generate", {"max_length": 16}, False),
            ("/api/extra/generate/stream", {"max_length": 16}, True),
        ), 1):
            with self.subTest(path=path, stream=stream):
                status, ct, _ = self.request("POST", path, {"prompt": "hi", **options})
                self.assertEqual(status, 200)
                self.assertIn("text/event-stream" if stream else "application/json", ct)

                status, ct, text = self.request("GET", "/metrics?format=prometheus")
                self.assertEqual(status, 200)
                self.assertEqual(ct, CONTENT_TYPE)
                fams = assert_valid_prometheus(self, text)
                self.assertEqual(fams.get("basalt_requests_finished_total"), [
                    f'basalt_requests_finished_total{{model_name="TestModel",finished_reason="stop"}} {count}'])
                for family in ("basalt_time_to_first_token_seconds", "basalt_request_duration_seconds",
                               "basalt_time_per_output_token_seconds"):
                    self.assertIn(f"{family}_count{model} {count}", fams[family])
                self.assertIn(f"basalt_time_per_output_token_seconds_sum{model} {0.01 * count:g}",
                              fams["basalt_time_per_output_token_seconds"])
                self.assertEqual(fams["basalt_draft_tokens_total"], [f"basalt_draft_tokens_total{model} {8 * count}"])
                self.assertEqual(fams["basalt_draft_tokens_accepted_total"],
                                 [f"basalt_draft_tokens_accepted_total{model} {5 * count}"])

    def test_raw_completions_are_counted(self):
        # the raw path (/v1/completions, kobold's generate) finishes through run_raw: it must feed the same
        # counters and histograms as the chat path, or its endpoint stays invisible in /metrics
        st, _, _ = self.request("POST", "/v1/completions", {"model": "TestModel", "prompt": "hi", "max_tokens": 16})
        self.assertEqual(st, 200)
        status, _, text = self.request("GET", "/metrics?format=prometheus")
        self.assertEqual(status, 200)
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_api_requests_total{model_name="TestModel",endpoint="/v1/completions"} 1', text)
        self.assertIn('basalt_request_duration_seconds_count{model_name="TestModel"} 1', text)
        self.assertIn('basalt_request_prompt_tokens_count{model_name="TestModel"} 1', text)
        self.assertIn('basalt_request_output_tokens_count{model_name="TestModel"} 1', text)


class MultiModelAndAuthMetrics(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        svcs = []
        for alias, fname in (("ModelA", "a.basalt"), ("ModelB", "b.basalt")):
            eng = MockEngine(tok, ["Ok."], max_context=8192)
            eng.model_path = "/packs/" + fname
            svc = Service(eng, tok, tpl, model_name=alias)
            svc.api_key = "secret-key"
            svcs.append(svc)
        self.httpd = serve(Router(svcs), port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def get(self, path: str, headers: dict | None = None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            c.request("GET", path, headers=headers or {})
            r = c.getresponse()
            return r.status, r.getheader("Content-Type") or "", r.read().decode("utf-8")
        finally:
            c.close()

    def test_auth_required(self):
        status, _, _ = self.get("/metrics?format=prometheus")
        self.assertEqual(status, 401)
        status, ct, text = self.get("/metrics?format=prometheus", {"Authorization": "Bearer secret-key"})
        self.assertEqual(status, 200)
        self.assertEqual(ct, CONTENT_TYPE)
        assert_valid_prometheus(self, text)
        self.assertIn('model_name="ModelA"', text)
        self.assertIn('model_name="ModelB"', text)

    def test_model_filter_and_404(self):
        hdrs = {"Authorization": "Bearer secret-key"}
        status, _, text = self.get("/metrics?format=prometheus&model=ModelA", hdrs)
        self.assertEqual(status, 200)
        assert_valid_prometheus(self, text)
        self.assertIn('model_name="ModelA"', text)
        self.assertNotIn('model_name="ModelB"', text)

        status, _, _ = self.get("/metrics?format=prometheus&model=NoSuch", hdrs)
        self.assertEqual(status, 404)

    def test_multi_model_waiting_queue_is_not_double_counted(self):
        router = self.httpd.router
        svc_a, svc_b = router.services
        hdrs = {"Authorization": "Bearer secret-key"}
        # Simulate two requests queued for ModelB while ModelA is current.
        from serve.router import Turn
        with router.cv:
            router.current = svc_a
            t1, t2 = Turn(svc_b), Turn(svc_b)
            router.queue.extend([t1, t2])
        try:
            status, _, text = self.get("/metrics?format=prometheus", hdrs)
            self.assertEqual(status, 200)
            assert_valid_prometheus(self, text)
            self.assertIn('basalt_requests_waiting{model_name="ModelA"} 0', text)
            self.assertIn('basalt_requests_waiting{model_name="ModelB"} 2', text)
            # JSON /metrics still reports the router-wide queue on the shown model for the WebUI.
            status, _, raw = self.get("/metrics", hdrs)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(raw)["live"]["queued"], 2)
        finally:
            with router.cv:
                router.queue.clear()


    def test_prometheus_only_counts_turns_waiting_for_the_scraped_model(self):
        from serve.router import Turn

        router = self.httpd.router
        a, b = router.services
        hdrs = {"Authorization": "Bearer secret-key"}
        with router.cv:
            router.current = a
            router.queue.extend((Turn(b), Turn(b), Turn(a, holds=False)))
        try:
            status, _, text = self.get("/metrics?format=prometheus", hdrs)
            self.assertEqual(status, 200)
            assert_valid_prometheus(self, text)
            waiting = [line for line in text.splitlines() if line.startswith("basalt_requests_waiting{")]
            self.assertCountEqual(waiting, ['basalt_requests_waiting{model_name="ModelA"} 0',
                                            'basalt_requests_waiting{model_name="ModelB"} 2'])
            status, _, text = self.get("/metrics?format=prometheus&model=ModelB", hdrs)
            self.assertEqual(status, 200)
            self.assertIn('basalt_requests_waiting{model_name="ModelB"} 2', text)
            self.assertNotIn('model_name="ModelA"', text)
            status, _, raw = self.get("/metrics", hdrs)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(raw)["live"]["queued"], 2)
        finally:
            with router.cv:
                router.queue.clear()


class SpillAndTelemetry(unittest.TestCase):
    def test_prometheus_renders_dict_spill(self):
        from serve.prometheus import PromStats, render_prometheus
        metrics = {
            "engine": {
                "model": "TestModel",
                "max_context": 4096,
                "spill": {"experts": 34, "total": 3072, "bytes": 193273528},
                "expert_total": 3072,
            },
            "live": {"state": "idle"},
            "totals": {},
        }
        text = render_prometheus([(metrics, PromStats().snapshot())])
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_experts_spilled{model_name="TestModel"} 34', text)
        self.assertIn('basalt_experts_spilled_bytes{model_name="TestModel"} 193273528', text)
        self.assertIn('basalt_experts{model_name="TestModel"} 3072', text)

    def test_conversation_cache_metrics(self):
        p = PromStats().snapshot()
        p["conversation_totals"] = {"restores": 2, "restored_tokens": 200000, "restored_ms": 1250.5}
        m = {
            "engine": {"model": "M", "max_context": 4096},
            "live": {"state": "idle"},
            "totals": {},
            "conversation": {"parked": 6, "bytes": 13314398618, "evictions": 3, "refused": 942},
        }
        text = render_prometheus([(m, p)])
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_conversation_cache_parked{model_name="M"} 6', text)
        self.assertIn('basalt_conversation_cache_bytes{model_name="M"} 13314398618', text)
        self.assertIn('basalt_conversation_cache_evictions_total{model_name="M"} 3', text)
        self.assertIn('basalt_conversation_parking_refused_total{model_name="M"} 942', text)
        self.assertIn('basalt_conversation_cache_restores_total{model_name="M"} 2', text)
        self.assertIn('basalt_conversation_cache_restored_tokens_total{model_name="M"} 200000', text)
        self.assertIn('basalt_conversation_cache_restore_seconds_total{model_name="M"} 1.2505', text)
        # Empty conversation and no restore totals emit none of these
        m2 = {"engine": {"model": "M", "max_context": 4096}, "live": {"state": "idle"}, "totals": {}}
        t2 = render_prometheus([(m2, PromStats().snapshot())])
        assert_valid_prometheus(self, t2)
        self.assertNotIn("conversation_cache", t2)

    def test_expert_lookups_and_draft_position_counters(self):
        p = PromStats().snapshot()
        p["expert_lookups"] = {"vram": 800, "peer": 60, "bus": 40, "ram": 80, "ssd": 20}
        p["accept_pos"] = [(90, 100), (60, 100), (20, 80)]
        m = {"engine": {"model": "M", "max_context": 4096}, "live": {"state": "idle"}, "totals": {}}
        text = render_prometheus([(m, p)])
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_expert_lookups_total{model_name="M",tier="vram"} 800', text)
        self.assertIn('basalt_expert_lookups_total{model_name="M",tier="peer"} 60', text)
        self.assertIn('basalt_expert_lookups_total{model_name="M",tier="bus"} 40', text)
        self.assertIn('basalt_expert_lookups_total{model_name="M",tier="ram"} 80', text)
        self.assertIn('basalt_expert_lookups_total{model_name="M",tier="ssd"} 20', text)
        self.assertIn('basalt_draft_position_offered_total{model_name="M",position="1"} 100', text)
        self.assertIn('basalt_draft_position_accepted_total{model_name="M",position="1"} 90', text)
        self.assertIn('basalt_draft_position_offered_total{model_name="M",position="3"} 80', text)
        self.assertIn('basalt_draft_position_accepted_total{model_name="M",position="3"} 20', text)
        # Dense / no drafting omits both families
        t2 = render_prometheus([(m, PromStats().snapshot())])
        self.assertNotIn("basalt_expert_lookups_total", t2)
        self.assertNotIn("basalt_draft_position_", t2)

    def test_memory_breakdown_and_multi_model_unloaded_first(self):
        p = PromStats().snapshot()
        unloaded_a = {
            "engine": {"model": "ModelA", "max_context": 4096},
            "live": {"state": "unloaded"},
            "totals": {},
            "hardware": {
                "gpus": [{"name": "RTX 5080", "mem_used": 100, "mem_total": 16000,
                          "expert_slots": None, "vram_parts": None}],
                "ram_used": 10000, "ram_total": 64000,
                "ram_parts": {"experts": 0, "page_cache": 2000, "other": 10000},
            },
        }
        loaded_b = {
            "engine": {"model": "ModelB", "max_context": 4096},
            "live": {"state": "idle"},
            "totals": {},
            "hardware": {
                "gpus": [
                    {"name": "RTX 5080", "mem_used": 14000, "mem_total": 16000,
                     "expert_slots": 128, "vram_parts": {"experts": 10000, "kv": 3000, "other": 1000}},
                    {"name": "RTX 5070", "mem_used": 8000, "mem_total": 16000,
                     "expert_slots": 64, "vram_parts": {"experts": 6000, "kv": None, "other": 2000}},
                ],
                "ram_used": 10000, "ram_total": 64000,
                "ram_parts": {"experts": 4000, "page_cache": 2000, "other": 6000},
            },
        }
        text = render_prometheus([(unloaded_a, p), (loaded_b, p)])
        assert_valid_prometheus(self, text)
        self.assertIn('basalt_gpu_expert_slots{model_name="ModelB",gpu="0",name="RTX 5080"} 128', text)
        self.assertIn('basalt_gpu_expert_slots{model_name="ModelB",gpu="1",name="RTX 5070"} 64', text)
        self.assertIn('basalt_gpu_memory_part_bytes{model_name="ModelB",gpu="0",name="RTX 5080",part="experts"} 10000', text)
        self.assertIn('basalt_gpu_memory_part_bytes{model_name="ModelB",gpu="0",name="RTX 5080",part="kv"} 3000', text)
        self.assertIn('basalt_gpu_memory_part_bytes{model_name="ModelB",gpu="0",name="RTX 5080",part="other"} 1000', text)
        self.assertNotIn('gpu="1",name="RTX 5070",part="kv"', text)
        self.assertIn('basalt_ram_part_bytes{part="experts"} 4000', text)
        self.assertIn('basalt_ram_part_bytes{part="page_cache"} 2000', text)
        self.assertIn('basalt_ram_part_bytes{part="other"} 6000', text)
        # Missing ram_parts (e.g. Windows) omits basalt_ram_part_bytes cleanly
        loaded_b["hardware"]["ram_parts"] = None
        t_win = render_prometheus([(loaded_b, p)])
        assert_valid_prometheus(self, t_win)
        self.assertNotIn("basalt_ram_part_bytes", t_win)

    def test_console_lines_accumulates_expert_lookups_and_accept_pos(self):
        from serve.engine.console import ConsoleLines
        cl = ConsoleLines(clock=lambda: 100.0)
        # Dense XSLOT (0 lookups, no draft positions) keeps both None
        cl.feed("XSLOT 0 1 1 0 0 0 0 -")
        self.assertEqual(cl.prom_totals(), {"expert_lookups": None, "accept_pos": None})
        # MoE run 1 on slot 0: two XSLOT updates (cumulative within run)
        cl.feed("XSLOT 0 2 6 80 100 10 5 2/2,1/2 4")
        cl.feed("XSLOT 0 5 14 200 250 30 15 4/5,2/5 10")
        # Run 2 on slot 0 (windows drops 5 -> 1)
        cl.feed("XSLOT 0 1 3 40 50 5 2 1/1,0/1 5")
        # Run on slot 1
        cl.feed("XSLOT 1 2 5 60 80 15 3 2/2,1/2,1/2 0")
        got = cl.prom_totals()
        # Total across runs: hits=200+40+60=300, lookups=250+50+80=380, offloaded=30+5+15=50, files=15+2+3=20
        # peer = 10+5+0 of those, bus = 50 - 15 = 35; ram = (380 - 300) - 20 = 60
        self.assertEqual(got["expert_lookups"], {"vram": 300, "peer": 15, "bus": 35, "ram": 60, "ssd": 20})
        self.assertEqual(got["accept_pos"], [(7, 8), (3, 8), (1, 2)])

    def test_telemetry_disk_handles_none_counters(self):
        from types import SimpleNamespace
        from serve.util.telemetry import Telemetry
        t = Telemetry.__new__(Telemetry)
        t.ps = SimpleNamespace(disk_io_counters=lambda: None)
        t._disk_prev = None
        self.assertIsNone(t._disk())


if __name__ == "__main__":
    unittest.main()
