"""The license a qwen4exp pack carries follows the model: Apache-2.0 for Qwen4-35B-A3B, the Qwen Community License otherwise."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arch import for_architecture  # noqa: E402
from arch import qwen4exp  # noqa: E402

ARCH = for_architecture("qwen4exp")


class LicenseTest(unittest.TestCase):
    def test_declared_apache(self):
        lic = ARCH.license({"general.license": "apache-2.0", "qwen4exp.embedding_length": 4096})
        self.assertEqual(lic, {"name": "Apache License 2.0", "text": qwen4exp.APACHE_TEXT})
        self.assertIn("Apache License", lic["text"])

    def test_qwen4_35b_width_without_declaration(self):
        self.assertEqual(ARCH.license({"qwen4exp.embedding_length": 2048})["name"], "Apache License 2.0")

    def test_flash_next_keeps_community_license(self):
        lic = ARCH.license({"qwen4exp.embedding_length": 4096, "general.quantized_by": "Someone"})
        self.assertEqual(lic["name"], "Qwen Community License 1.0")
        self.assertEqual(lic["text"], qwen4exp.LICENSE_TEXT)
        self.assertEqual(lic["quantized_by"], "Someone")


if __name__ == "__main__":
    unittest.main()
