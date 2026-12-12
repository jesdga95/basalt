"""The DFlash 2 drafter's rounding for the section: which tensors take which type, and the Q8_0 bytes."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dflash2_attach as D  # noqa: E402
import model_sections as S  # noqa: E402


def bf16_rows(rows, cols, seed):
    w = (np.random.default_rng(seed).standard_normal((rows, cols)) * 0.02).astype(np.float32)
    return (w.view(np.uint32) >> 16).astype(np.uint16)


class Rounding(unittest.TestCase):
    def test_types(self):
        self.assertEqual(D.stored_type("layers.0.self_attn.q_proj.weight", [2048, 2048]), "Q8_0")
        self.assertEqual(D.stored_type("layers.3.mlp.down_proj.weight", [2048, 6144]), "Q8_0")
        self.assertEqual(D.stored_type("layers.0.self_attn.k_proj.weight", [100, 2048]), "Q8_0")
        self.assertEqual(D.stored_type("fc.weight", [2048, 10240]), "Q8_0")
        self.assertEqual(D.stored_type("layers.1.mlp_conv.kernel_projection.weight", [512, 2048]), "BF16")
        self.assertEqual(D.stored_type("candidate_selector.hidden_projection.weight", [256, 2048]), "BF16")
        self.assertEqual(D.stored_type("layers.0.input_layernorm.weight", [2048]), "BF16")
        self.assertEqual(D.stored_type("candidate_selector.predecessor_codebook", [1024, 256]), "BF16")

    def test_q8_0(self):
        raw = bf16_rows(64, 64, 2)
        blob, kind, scale = D.round_tensor("layers.0.mlp.up_proj.weight", raw, [64, 64])
        self.assertEqual((kind, scale), ("Q8_0", None))
        self.assertEqual(blob, S.q8_0(S._bf16_to_f32(raw)))



class Rope(unittest.TestCase):
    def test_top_level(self):
        self.assertEqual(D.rope_theta({"rope_theta": 10000.0}), 10000.0)

    def test_rope_parameters(self):   # transformers 5
        self.assertEqual(D.rope_theta({"rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}}), 10000.0)

    def test_refused(self):
        for cfg in ({}, {"rope_parameters": {"rope_theta": 1e6, "rope_type": "yarn"}},
                    {"rope_theta": 1e4, "partial_rotary_factor": 0.5}):
            with self.assertRaises(SystemExit):
                D.rope_theta(cfg)

class Staged(unittest.TestCase):
    def test_read_by_name_then_removed(self):
        """The section's bytes are read back by name while the context is open (which a NamedTemporaryFile open with
        delete on close refuses on Windows), and the file is gone after it."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            with D.staged_file(Path(d), ".dflash2-") as f:
                f.write(b"section bytes")
                f.close()
                with open(f.name, "rb") as r:
                    self.assertEqual(r.read(), b"section bytes")
                name = f.name
            self.assertFalse(Path(name).exists())
            with self.assertRaises(RuntimeError), D.staged_file(Path(d), ".dflash2-") as f:
                name = f.name
                raise RuntimeError
            self.assertFalse(Path(name).exists())


if __name__ == "__main__":
    unittest.main()
