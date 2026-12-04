"""The DFlash 2 drafter's rounding for the section: which tensors take which type, the NVFP4_PLANES layout (codes, then
the scales in 128-row tiles) read back against the matrix it came from, and the Q8_0 bytes."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import checkpoint as C  # noqa: E402
import dflash2_attach as D  # noqa: E402
import model_sections as S  # noqa: E402

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def bf16_rows(rows, cols, seed):
    w = (np.random.default_rng(seed).standard_normal((rows, cols)) * 0.02).astype(np.float32)
    return (w.view(np.uint32) >> 16).astype(np.uint16)


def scale_index(r, g, k):   # include/basalt/kernels/nvfp4_planes.hpp
    return ((r // 128) * (k // 64) + g // 4) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3)


class Rounding(unittest.TestCase):
    def test_types(self):
        self.assertEqual(D.stored_type("layers.0.self_attn.q_proj.weight", [2048, 2048]), "NVFP4_PLANES")
        self.assertEqual(D.stored_type("layers.3.mlp.down_proj.weight", [2048, 6144]), "NVFP4_PLANES")
        self.assertEqual(D.stored_type("layers.0.self_attn.k_proj.weight", [100, 2048]), "BF16")
        self.assertEqual(D.stored_type("fc.weight", [2048, 10240]), "Q8_0")
        self.assertEqual(D.stored_type("layers.1.mlp_conv.kernel_projection.weight", [512, 2048]), "Q8_0")
        self.assertEqual(D.stored_type("layers.0.input_layernorm.weight", [2048]), "BF16")
        self.assertEqual(D.stored_type("candidate_selector.predecessor_codebook", [1024, 256]), "BF16")

    def test_nvfp4_planes(self):
        rows, cols = 256, 128
        raw = bf16_rows(rows, cols, 1)
        blob, kind, s2 = D.round_tensor("layers.0.mlp.up_proj.weight", raw, [rows, cols])
        self.assertEqual(kind, "NVFP4_PLANES")
        self.assertEqual(len(blob), rows * cols // 64 * 36)
        codes = np.frombuffer(blob[:rows * cols // 2], np.uint8).reshape(rows, cols // 2)
        scales = np.frombuffer(blob[rows * cols // 2:], np.uint8)
        nib = np.stack([codes & 15, codes >> 4], axis=-1).reshape(rows, cols)
        val = E2M1[nib & 7] * np.where(nib & 8, -1.0, 1.0)
        idx = np.array([[scale_index(r, k // 16, cols) for k in range(cols)] for r in range(rows)])
        got = val * C.E4M3[scales[idx]] * s2
        ref_codes, ref_scales, ref_s2 = C.nvfp4_quantize(S._bf16_to_f32(raw).reshape(rows, cols))
        self.assertEqual(s2, float(ref_s2))
        ref_nib = np.stack([ref_codes & 15, ref_codes >> 4], axis=-1).reshape(rows, cols)
        ref = E2M1[ref_nib & 7] * np.where(ref_nib & 8, -1.0, 1.0) * C.E4M3[np.repeat(ref_scales, 16, axis=1)] * ref_s2
        np.testing.assert_array_equal(got, ref)

    def test_q8_0(self):
        raw = bf16_rows(64, 64, 2)
        blob, kind, scale = D.round_tensor("candidate_selector.hidden_projection.weight", raw, [64, 64])
        self.assertEqual((kind, scale), ("Q8_0", None))
        self.assertEqual(blob, S.q8_0(S._bf16_to_f32(raw)))


if __name__ == "__main__":
    unittest.main()
