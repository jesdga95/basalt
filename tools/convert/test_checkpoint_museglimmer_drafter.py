"""End-to-end tests for tools/convert/checkpoint_museglimmer_drafter.py: the mini Muse Glimmer release of
test_checkpoint_museglimmer.py with a synthetic mini DFlash 2 drafter (two layers, Model Optimizer's W4A16 NVFP4
projections, BF16 convolutions, norms and selector), converted with convert.py --checkpoint --drafter, read back by
verify_museglimmer.py --drafter, and checked: every drafter tensor's bytes in the pack, the metadata, and the refusals
(verify without the drafter or with another one, a drafter of another width).
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_museglimmer_drafter as D  # noqa: E402
import test_checkpoint_museglimmer as T  # noqa: E402
import verify_museglimmer as VM  # noqa: E402
from model_file import ModelFile  # noqa: E402

DL, DNH, DNKV, DFF, GROUP, RANK = 2, 2, 1, 512, 16, 32
TARGETS = [0, 1]


class Drafter:
    """A mini drafter release on disk; `tens` keeps every tensor's bytes."""

    def __init__(self, d: pathlib.Path, seed: int = 7, h: int = T.H):
        rng = np.random.default_rng(seed)
        self.tens = {}

        def fp4(base, rows, K):
            self.tens[base + ".weight"] = ("U8", (rows, K // 2), rng.integers(0, 256, (rows, K // 2), np.uint8).tobytes())
            self.tens[base + ".weight_scale"] = ("F8_E4M3", (rows, K // 16), rng.integers(0x08, 0x78, (rows, K // 16), np.uint8).tobytes())
            self.tens[base + ".weight_scale_2"] = ("F32", (), np.array([rng.uniform(1e-4, 1e-2)], "<f4").tobytes())

        def bf16(name, shape):
            x = rng.standard_normal(shape).astype(np.float32) * 0.1
            self.tens[name] = ("BF16", shape, (x.view(np.uint32) >> 16).astype("<u2").tobytes())

        fp4("fc", h, h * len(TARGETS))
        bf16("hidden_norm.weight", (h,))
        bf16("norm.weight", (h,))
        bf16("candidate_selector.hidden_projection.weight", (RANK, h))
        bf16("candidate_selector.predecessor_codebook", (T.V, RANK))
        bf16("candidate_selector.successor_codebook", (T.V, RANK))
        qd, kd, dyn = DNH * T.HD, DNKV * T.HD, 4 * h // GROUP
        for l in range(DL):
            P = f"layers.{l}."
            for n, rows, K in (("self_attn.q_proj", qd, h), ("self_attn.k_proj", kd, h), ("self_attn.v_proj", kd, h),
                               ("self_attn.o_proj", h, qd), ("mlp.gate_proj", DFF, h), ("mlp.up_proj", DFF, h),
                               ("mlp.down_proj", h, DFF)):
                fp4(P + n, rows, K)
            for n in ("input_layernorm.weight", "post_attention_layernorm.weight"):
                bf16(P + n, (h,))
            bf16(P + "self_attn.q_norm.weight", (T.HD,))
            bf16(P + "self_attn.k_norm.weight", (T.HD,))
            for c in ("attention_conv", "mlp_conv"):
                bf16(P + c + ".base_kernel", (2, 2, h))
                bf16(P + c + ".kernel_projection.weight", (dyn, h))
        T.write_safetensors(d / "model.safetensors", self.tens)
        cfg = {"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": h, "intermediate_size": DFF,
               "num_hidden_layers": DL, "num_attention_heads": DNH, "num_key_value_heads": DNKV, "head_dim": T.HD,
               "rms_norm_eps": 1e-5, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
               "vocab_size": T.V, "hidden_act": "silu", "attention_bias": False, "is_causal": False,
               "num_target_layers": T.L, "sliding_window": 2048, "use_sliding_window": True,
               "layer_types": ["sliding_attention"] * DL,
               "dflash_config": {"block_size": 16, "mask_token_id": 299, "target_layer_ids": TARGETS,
                                 "conv_kernel_size": 2, "conv_group_size": GROUP, "selector_rank": RANK, "selector_top_k": 16},
               "quantization_config": {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "group_size": 16}}
        (d / "config.json").write_text(json.dumps(cfg))


def convert(rel, drafter, out):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(rel), "--drafter", str(drafter),
                           "--out", str(out)], capture_output=True, text=True)


class MuseGlimmerDrafterConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        for n in ("rel", "draft", "other"):
            (cls.d / n).mkdir()
        T.Release(cls.d / "rel")
        cls.dr = Drafter(cls.d / "draft")
        Drafter(cls.d / "other", seed=8)
        cls.pack = cls.d / "mini.basalt"
        r = convert(cls.d / "rel", cls.d / "draft", cls.pack)
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.m = ModelFile(str(cls.pack))
        cls.meta = json.loads(cls.m.read("meta"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tensor(self, name):
        t = self.meta["tensors"][name]
        path, off, _ = self.m.at("gguf")
        with open(path, "rb") as f:
            f.seek(off + t["offset"])
            return np.frombuffer(f.read(t["bytes"]), np.uint8), t

    def test_verify_passes(self):
        self.assertTrue(VM.verify(str(self.pack), str(self.d / "rel"), str(self.d / "draft")))

    def test_verify_needs_the_drafter_it_was_built_from(self):
        self.assertFalse(VM.verify(str(self.pack), str(self.d / "rel")))
        self.assertFalse(VM.verify(str(self.pack), str(self.d / "rel"), str(self.d / "other")))

    def test_every_drafter_tensor_is_in_the_pack(self):
        names = [n for n in self.meta["tensors"] if n.startswith("dflash.")]
        # 5 global BF16, an fc slice (+ scale) per target, per layer 8 BF16 and 7 NVFP4 matrices (+ scales)
        self.assertEqual(len(names), 5 + 2 * len(TARGETS) + DL * (8 + 14))

    def test_projections_keep_their_codes_and_scales(self):
        for name, src, rows, K in (("dflash.blk.1.attn_k", "layers.1.self_attn.k_proj", DNKV * T.HD, T.H),
                                   ("dflash.blk.0.ffn_down", "layers.0.mlp.down_proj", T.H, DFF)):
            b, t = self.tensor(name + ".weight")
            self.assertEqual((t["type"], t["shape"]), ("NVFP4_PLANES", [K, rows]))
            codes, scales = VM.untile(b, rows, K)
            self.assertEqual(codes.tobytes(), self.dr.tens[src + ".weight"][2])
            self.assertEqual(scales.tobytes(), self.dr.tens[src + ".weight_scale"][2])
            self.assertEqual(self.tensor(name + ".scale")[0].tobytes(), self.dr.tens[src + ".weight_scale_2"][2])

    def test_fc_slices_are_its_columns(self):
        codes = np.frombuffer(self.dr.tens["fc.weight"][2], np.uint8).reshape(T.H, -1)
        scales = np.frombuffer(self.dr.tens["fc.weight_scale"][2], np.uint8).reshape(T.H, -1)
        for j in range(len(TARGETS)):
            b, t = self.tensor(f"dflash.fc.{j}.weight")
            self.assertEqual(t["shape"], [T.H, T.H])
            c, sc = VM.untile(b, T.H, T.H)
            self.assertEqual(c.tobytes(), np.ascontiguousarray(codes[:, j * T.H // 2:(j + 1) * T.H // 2]).tobytes())
            self.assertEqual(sc.tobytes(), np.ascontiguousarray(scales[:, j * T.H // 16:(j + 1) * T.H // 16]).tobytes())
            self.assertEqual(self.tensor(f"dflash.fc.{j}.scale")[0].tobytes(), self.dr.tens["fc.weight_scale_2"][2])

    def test_bf16_tensors_as_stored(self):
        for name, src in (("dflash.selector.succ", "candidate_selector.successor_codebook"),
                          ("dflash.blk.1.ffn_conv.weight", "layers.1.mlp_conv.kernel_projection.weight"),
                          ("dflash.blk.0.attn_conv.base", "layers.0.attention_conv.base_kernel"),
                          ("dflash.blk.0.attn_q_norm.weight", "layers.0.self_attn.q_norm.weight")):
            b, t = self.tensor(name)
            self.assertEqual(t["type"], "BF16")
            self.assertEqual(b.tobytes(), self.dr.tens[src][2])
        self.assertEqual(self.meta["tensors"]["dflash.selector.pred"]["shape"], [RANK, T.V])

    def test_metadata(self):
        kv = self.meta["gguf_kv"]
        self.assertEqual(kv["museglimmer.dflash.target_layers"], TARGETS)
        self.assertEqual(kv["museglimmer.dflash.mask_token_id"], 299)
        self.assertEqual(kv["museglimmer.dflash.block_size"], 16)
        self.assertEqual(kv["museglimmer.dflash.attention.head_count_kv"], DNKV)
        self.assertEqual(self.meta["drafter"]["sources"][0]["path"], "model.safetensors")

    def test_a_drafter_of_another_width_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            (d / "draft").mkdir()
            Drafter(d / "draft", h=2 * T.H)
            r = convert(self.d / "rel", d / "draft", d / "x.basalt")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("width or vocabulary", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
