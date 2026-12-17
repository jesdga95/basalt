"""The request's closing log line shows the expert hit, PCIe and SSD tallies when the engine sent each one; absent ones are left out."""
import unittest

from serve.service_core import done_line


class DoneLineTallies(unittest.TestCase):
    def test_no_tally_from_the_engine_leaves_the_fields_out(self):
        line = done_line(0, 10, 5, "stop", False, None, None, 0.0)
        self.assertTrue(line.startswith("[server] s1 done  "))
        self.assertNotIn("hit=", line)
        self.assertNotIn("pcie=", line)

    def test_a_tally_prints_its_percentages(self):
        line = done_line(1, 10, 5, "stop", False, None, None, 0.0, None, 0.5, 0.25)
        self.assertIn("hit=50.0%  pcie=25.0%", line)
        self.assertTrue(line.startswith("[server] s2 done  "))

    def test_hit_without_pcie_prints_hit_only(self):
        line = done_line(0, 10, 5, "stop", False, None, None, 0.0, None, 0.9, None)
        self.assertIn("hit=90.0%", line)
        self.assertNotIn("pcie=", line)

    def test_pcie_without_hit_still_prints(self):
        line = done_line(0, 10, 5, "stop", False, None, None, 0.0, None, None, 0.25)
        self.assertIn("pcie=25.0%", line)
        self.assertNotIn("hit=", line)

    def test_ssd_without_hit_still_prints(self):
        line = done_line(0, 10, 5, "stop", False, None, None, 0.0, None, None, None, 0.1)
        self.assertIn("ssd=10.0%", line)
        self.assertNotIn("hit=", line)
