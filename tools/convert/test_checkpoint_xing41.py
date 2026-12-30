"""End-to-end converter tests for tools/convert/checkpoint_xing41.py."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import checkpoint_xing41 as X  # noqa: E402
import xing41_fixture as F  # noqa: E402
from model_file import ModelFile  # noqa: E402


class TestCheckpointXing41(unittest.TestCase):
    def test_nvfp4_and_q8_0_conversion(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ck_dir = root / "tiny_ck"
            F.build_tiny_checkpoint(ck_dir, seed=41)

            # 1) Production-style NVFP4 experts + Q8_0 dense
            nv_pack = root / "tiny-nvfp4.basalt"
            X.convert_xing41(nv_pack, checkpoint_dir=ck_dir, expert_format="nvfp4", dense_format="q8_0")
            mf = ModelFile(str(nv_pack))
            meta = json.loads(mf.read("meta"))
            kv = meta["gguf_kv"]
            self.assertEqual(meta["arch"], "xing41")
            self.assertEqual(kv["general.architecture"], "xing41")
            self.assertEqual(kv["general.license"], "apache-2.0")
            self.assertEqual(meta["license"]["spdx"], "Apache-2.0")
            self.assertIn("Xing4.1-Flash", meta["license"]["upstream"])
            self.assertIn("modifications", meta["converter"])
            meta_raw = mf.read("meta").decode("utf-8")
            for forbidden in ("/home/", "/workspace/", "/tmp/", "local_only"):
                self.assertNotIn(forbidden, meta_raw)
            self.assertEqual(kv["xing41.block_count"], 6)
            self.assertEqual(kv["xing41.leading_dense_block_count"], 1)
            self.assertEqual(kv["xing41.attention.indexer.types"], [1, 1, 0, 0, 0, 1])
            self.assertAlmostEqual(kv["xing41.attention.layer_norm_rms_epsilon"], 1e-5, places=9)
            self.assertAlmostEqual(kv["xing41.attention.lora_norm_rms_epsilon"], 1e-6, places=9)
            self.assertAlmostEqual(kv["xing41.attention.indexer.norm_eps"], 1e-6, places=9)
            self.assertEqual(kv["tokenizer.ggml.pre"], "xing41")

            # Anti-tautology ground truth for NVFP4 expert blob:
            # hidden=256, moe_ff=128:
            #   gate [128, 256]: 128 * (256/64) * 36 = 18432 B
            #   up   [128, 256]: 18432 B
            #   down [256, 128]: 256 * (128/64) * 36 = 18432 B
            #   scale tail: 16 B -> 55312 B/expert; 16 experts * 5 MoE layers = 4,424,960 B
            self.assertEqual(X.expert_blob_bytes(256, 128, "nvfp4"), 55312)
            layout = mf.read("experts.layout").decode("utf-8").splitlines()
            layer_lines = [ln for ln in layout if ln.strip() and not ln.startswith("#")]
            self.assertEqual(len(layer_lines), 5)
            self.assertEqual(layer_lines[0], "1 40 40 0 55312 40")
            self.assertEqual(layer_lines[4], f"5 40 40 {4 * 16 * 55312} 55312 40")
            self.assertEqual(mf.sections["experts"][1], 5 * 16 * 55312)

            # Check tensors: indexer only on layers 0, 1, 5; MTP layer 6 excluded
            tens = meta["tensors"]
            self.assertIn("blk.0.indexer.wq_b.weight", tens)
            self.assertIn("blk.1.indexer.wq_b.weight", tens)
            self.assertNotIn("blk.2.indexer.wq_b.weight", tens)
            self.assertIn("blk.5.indexer.wq_b.weight", tens)
            self.assertEqual(tens["blk.0.indexer.weights_proj.weight"]["type"], "F32")
            self.assertEqual(tens["blk.1.ffn_gate_inp.weight"]["type"], "F32")
            self.assertEqual(tens["blk.1.ffn_exp_probs_b"]["type"], "F32")
            self.assertEqual(tens["blk.0.attn_q_a.weight"]["type"], "Q8_0")
            self.assertEqual(tens["token_embd.weight"]["type"], "BF16")
            self.assertFalse(any(k.startswith("blk.6.") for k in tens))

            # 2) Parity-style Q8_0 experts + F32 dense
            q8_pack = root / "tiny-q8.basalt"
            X.convert_xing41(q8_pack, checkpoint_dir=ck_dir, expert_format="q8_0", dense_format="f32")
            mf2 = ModelFile(str(q8_pack))
            # Q8_0: gate 128*(256/32)*34=34816, up 34816, down 256*(128/32)*34=34816 -> 104448 B/expert
            self.assertEqual(X.expert_blob_bytes(256, 128, "q8_0"), 104448)
            self.assertEqual(mf2.sections["experts"][1], 5 * 16 * 104448)
            meta2 = json.loads(mf2.read("meta"))
            self.assertEqual(meta2["tensors"]["blk.0.attn_q_a.weight"]["type"], "F32")


if __name__ == "__main__":
    unittest.main()
