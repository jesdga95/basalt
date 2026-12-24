"""Tests for checkpoint_qwen35.py on a dense checkpoint with 32 GDN value heads (Qwen3.5-9B's geometry), on
test_checkpoint_qwen35.py's fixtures.

    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_qwen35_32_heads.py'"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import model_sections as S  # noqa: E402
import test_checkpoint_qwen35 as T  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402


class Qwen35CompressedTensors32HeadTest(T.Qwen35CompressedTensorsTest):
    """The same checkpoint with 32 GDN value heads (Qwen3.5-9B's geometry)."""

    V_HEADS = 32


@needs_regex
class Qwen35Head32Test(unittest.TestCase):
    """32 GDN value heads with FP8 projections and BF16 gates."""

    def test_gdn_reorder_in_the_pack(self):
        L = "model.language_model.layers.0.linear_attn."
        qkv, value = T.gdn_order(32)
        heads = S.gdn_block_source(32)
        # GGUF value head 17 (r = 1, k = 1) is checkpoint head 1 * 2 + 1
        np.testing.assert_array_equal(value[17 * 128:18 * 128], 3 * 128 + np.arange(128))
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "ck").mkdir()
            fx = T.Fixture(t / "ck", v_heads=32)
            r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(t / "ck"), "--out",
                                str(t / "x.basalt"), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            p = T.Pack(t / "x.basalt", t)
        self.assertEqual(p.meta["gguf_kv"]["qwen35.ssm.time_step_rank"], 32)
        self.assertEqual(p.meta["gguf_kv"]["qwen35.ssm.inner_size"], 4096)
        self.assertEqual(p.raw("blk.0.attn_qkv.weight"), fx.fp8[L + "in_proj_qkv.weight"][0][qkv].tobytes())
        self.assertEqual(p.raw("blk.0.attn_gate.weight"), fx.fp8[L + "in_proj_z.weight"][0][value].tobytes())
        self.assertEqual(p.raw("blk.0.ssm_out.weight"), fx.fp8[L + "out_proj.weight"][0][:, value].tobytes())
        for hf, g in (("in_proj_a", "ssm_alpha"), ("in_proj_b", "ssm_beta")):
            np.testing.assert_array_equal(p.bf16(f"blk.0.{g}.weight"), fx.v[L + hf + ".weight"][heads])
        np.testing.assert_array_equal(p.f32("blk.0.ssm_dt.bias"), fx.v[L + "dt_bias"][heads])
        np.testing.assert_array_equal(p.f32("blk.0.ssm_a"),
                                      (-np.exp(fx.v[L + "A_log"].astype(np.float64))).astype(np.float32)[heads])
        np.testing.assert_array_equal(p.f32("blk.0.ssm_conv1d.weight"), fx.v[L + "conv1d.weight"][:, 0, :][qkv])


if __name__ == "__main__":
    unittest.main()
