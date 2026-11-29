"""/v1/models says what a model file is: its architecture, and the family its dialect declares."""
import unittest

from serve.models import dialect_for
from serve.service import Service

FAMILIES = {"qwen4exp": "qwen", "qwen35": "qwen", "qwen35moe": "qwen", "gemma4": "gemma", "inkling2": "inkling",
            "deepseek41": "deepseek", "ernie55": "ernie", "hy4flash": "hunyuan", "hy_v4_flash": "hunyuan"}


def row(facts):
    class Engine:
        max_context = 4096
        asleep = False

    svc = Service.__new__(Service)
    svc.engine, svc.model, svc.started_at, svc.vision, svc.loading = Engine(), "m", 0, None, False
    svc.loaded = lambda: False
    svc.model_facts = facts
    return svc.model_entry()


class ModelFactsTest(unittest.TestCase):
    def test_every_architecture_has_a_family(self):
        for arch, family in FAMILIES.items():
            self.assertEqual(dialect_for(arch).family, family, arch)

    def test_row_carries_family_and_architecture(self):
        r = row({"architecture": "gemma4", "family": "gemma"})
        self.assertEqual(r["family"], "gemma")
        self.assertEqual(r["meta"], {"n_ctx": 4096, "architecture": "gemma4"})

    def test_no_model_file_reports_neither(self):
        r = row(None)                                   # the mock engine: no file, so no claim about what it is
        self.assertNotIn("family", r)
        self.assertEqual(r["meta"], {"n_ctx": 4096})


if __name__ == "__main__":
    unittest.main()
