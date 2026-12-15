"""A tiny synthetic nemotron_h_moe GGUF converted end to end: the routed experts as [up | down] blobs (not gated), the layout
that lists only the MoE layers, the layer kinds in meta.geometry, and what the converter refuses."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402

P = "nemotron_h_moe."
PATTERN = "ME*E"
N_EXPERT, LATENT, FF, H = 4, 32, 64, 32
BLOCK = {"Q8_0": (32, 34)}


class NemotronHGgufTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def gguf(self, drop=()):
        rng = np.random.default_rng(5)
        g = GGUFWriter()
        self.raw = {}

        def raw(name, shape):
            if name in drop:
                return
            vals, bpb = BLOCK["Q8_0"]
            data = rng.bytes(math.prod(shape) // vals * bpb)
            self.raw[name] = data
            g.add_raw(name, shape, "Q8_0", data)

        def f32(name, shape):
            if name not in drop:
                g.add_f32(name, rng.standard_normal(shape).astype(np.float32))

        g.add("general.architecture", "nemotron_h_moe")
        g.add("general.name", "Tiny Nemotron")
        g.add("general.license.name", "nvidia-nemotron-open-model-license")
        g.add("mradermacher.quantized_by", "someone")
        g.add(P + "block_count", len(PATTERN), "u32")
        g.add(P + "embedding_length", H, "u32")
        g.add(P + "context_length", 1024, "u32")
        g.add(P + "feed_forward_length", [FF if k == "E" else 0 for k in PATTERN])
        g.add(P + "attention.head_count", 2, "u32")
        g.add(P + "attention.head_count_kv", [1 if k == "*" else 0 for k in PATTERN])
        g.add(P + "ssm.conv_kernel", 4, "u32")
        g.add(P + "ssm.state_size", 8, "u32")
        g.add(P + "ssm.group_count", 2, "u32")
        g.add(P + "ssm.inner_size", 64, "u32")
        g.add(P + "ssm.time_step_rank", 4, "u32")
        g.add(P + "expert_count", N_EXPERT, "u32")
        g.add(P + "expert_used_count", 2, "u32")
        g.add(P + "expert_shared_count", 1, "u32")
        g.add(P + "moe_latent_size", LATENT, "u32")
        g.add("tokenizer.ggml.model", "gpt2")
        g.add("tokenizer.ggml.pre", "pixtral")
        g.add("tokenizer.ggml.tokens", ["a", "b", "c"])
        g.add("tokenizer.ggml.merges", ["a b"])
        raw("token_embd.weight", [H, 3])
        raw("output.weight", [H, 3])
        f32("output_norm.weight", [H])
        for l, k in enumerate(PATTERN):
            b = f"blk.{l}."
            f32(b + "attn_norm.weight", [H])
            if k == "M":
                raw(b + "ssm_in.weight", [H, 164])
                raw(b + "ssm_out.weight", [64, H])
                for n, s in (("ssm_conv1d.weight", [4, 96]), ("ssm_conv1d.bias", [96]), ("ssm_dt.bias", [4]), ("ssm_a", [1, 4]),
                             ("ssm_d", [1, 4]), ("ssm_norm.weight", [32, 2])):
                    f32(b + n, s)
            elif k == "*":
                for n in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"):
                    raw(b + n, [H, 32])
            else:
                f32(b + "ffn_gate_inp.weight", [H, N_EXPERT])
                f32(b + "exp_probs_b.bias", [N_EXPERT])
                raw(b + "ffn_latent_down.weight", [H, LATENT])
                raw(b + "ffn_latent_up.weight", [LATENT, H])
                raw(b + "ffn_up_shexp.weight", [H, FF])
                raw(b + "ffn_down_shexp.weight", [FF, H])
                raw(b + "ffn_up_exps.weight", [LATENT, FF, N_EXPERT])
                raw(b + "ffn_down_exps.weight", [FF, LATENT, N_EXPERT])
        return g.write(self.t / "tiny-nemotron.gguf")

    def args(self, path):
        d = dict(gguf=[str(path)], mmproj=None, out=str(self.t / "out.basalt"), mtp_source=None, mtp_dense=None,
                 draft_vocab=None, profile=None, profile_from=None, hc8=None, name="Tiny", compat_bf16=False,
                 no_vision=False, force=False, sections_from=None)
        return type("A", (), d)()

    def test_experts_are_up_then_down_and_only_moe_layers_are_listed(self):
        convert.convert(self.args(self.gguf()))
        mf = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(mf.read("meta"))
        self.assertEqual(meta["arch"], "nemotronh")
        self.assertEqual(meta["geometry"]["layer_kinds"], PATTERN)
        self.assertEqual(meta["license"]["name"], "NVIDIA Nemotron Open Model License")
        up_b, down_b = LATENT * FF // 32 * 34, FF * LATENT // 32 * 34
        blob = up_b + down_b
        lines = [l for l in mf.read("experts.layout").decode().splitlines() if not l.startswith("#")]
        self.assertEqual(lines, [f"1 8 8 0 {blob}", f"3 8 8 {N_EXPERT * blob} {blob}"])
        data = mf.read("experts")
        for li, l in enumerate((1, 3)):
            up, down = self.raw[f"blk.{l}.ffn_up_exps.weight"], self.raw[f"blk.{l}.ffn_down_exps.weight"]
            for e in range(N_EXPERT):
                got = data[(li * N_EXPERT + e) * blob:(li * N_EXPERT + e + 1) * blob]
                self.assertEqual(got, up[e * up_b:(e + 1) * up_b] + down[e * down_b:(e + 1) * down_b])
        self.assertIn("blk.0.ssm_in.weight", meta["tensors"])
        self.assertEqual(meta["gguf_kv"]["tokenizer.ggml.pre"], "pixtral")

    def test_a_layer_missing_its_tensors_is_refused(self):
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(self.gguf(drop=("blk.0.ssm_d",))))
        self.assertIn("blk.0.ssm_d", str(cm.exception))
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(self.gguf(drop=("blk.3.ffn_latent_up.weight",))))
        self.assertIn("blk.3.ffn_latent_up.weight", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
