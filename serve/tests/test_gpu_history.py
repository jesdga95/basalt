"""Per-card history: VRAM used and PCIe rx/tx are kept beside util, power and temp, bounded like them (no GPU needed)."""
import unittest

from serve.tests import test_metrics
from serve.util.telemetry import WINDOW_S, Telemetry


class GpuHistory(unittest.TestCase):
    def test_vram_and_pcie_are_kept_as_history_and_served(self):
        tel = Telemetry(gpu_indices=[0], gpu_factory=test_metrics.FakeGpu)
        tel.stop()
        tel.record(tel.sample())
        card = tel.snapshot()["history"]["gpus"][0]
        for key in ("util", "power", "temp", "mem_used", "pcie_rx_mb", "pcie_tx_mb"):
            self.assertIn(key, card)
            self.assertEqual(len(card[key]), len(card["util"]))
        self.assertEqual(card["mem_used"][-1], 100)              # FakeGpu(0): 100 MiB used
        self.assertEqual((card["pcie_rx_mb"][-1], card["pcie_tx_mb"][-1]), (1.5, 0.5))

    def test_the_new_series_stay_bounded(self):
        tel = Telemetry(gpu_indices=[0], gpu_factory=test_metrics.FakeGpu)
        tel.stop()
        for _ in range(WINDOW_S + 5):
            tel.record(tel.sample())
        card = tel.snapshot()["history"]["gpus"][0]
        self.assertEqual(len(card["mem_used"]), WINDOW_S)
        self.assertEqual(len(card["pcie_rx_mb"]), WINDOW_S)
