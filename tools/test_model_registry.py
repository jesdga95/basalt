"""The model registry (src/models/registry_table.cpp) and tools/check_benchmarks.py name the same models, and the registry's
built binary reads the real packs it is given (the C++ test model_registry_test covers each entry and the quant rules)."""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import check_benchmarks as cb  # noqa: E402

SOURCE = (ROOT / "src" / "models" / "registry_table.cpp").read_text()


def registry_entries():
    table = SOURCE.split("// registry:begin", 1)[1].split("// registry:end", 1)[0]
    return re.findall(r'^\s*\{"([^"]+)", "([a-z0-9_]+)", "([a-z0-9_-]+)", (-?\w+), (-?\w+), (-?\w+), "([a-z0-9]*)", '
                      r'(?:nullptr|"[a-z0-9-]+")(?:, "[a-z0-9_]+", \d+)?\}', table, re.M)


class Registry(unittest.TestCase):
    def test_the_checker_names_the_registry_models(self):
        names = [e[0] for e in registry_entries()]
        self.assertEqual(sorted(names), sorted(cb.MODELS))

    def test_the_registry_labels_are_capitalised_as_written(self):
        self.assertIn('kUnknownLabel = "Unknown"', (ROOT / "include" / "basalt" / "program" / "model_registry.hpp").read_text())

    def test_the_kv_formats_are_ones_the_checker_knows(self):
        for name, _, _, _, _, _, kv in registry_entries():
            self.assertTrue(kv == "" or kv in cb.KV_FORMATS, name)


if __name__ == "__main__":
    unittest.main()
