"""Spill and host telemetry in Prometheus output."""
import unittest

from serve.prometheus import PromStats, render_prometheus
from serve.tests.test_prometheus import assert_valid_prometheus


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
