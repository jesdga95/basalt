"""End-to-end tests for tools/convert/checkpoint_museglimmer.py: a synthetic mini Muse Glimmer NVFP4 release (two layers,
a sliding one and a global one, a vocabulary that is not a multiple of 128), converted with convert.py --checkpoint, read
back by verify_museglimmer.py, and checked: every release tensor's bytes in the pack (the codes and the tensor scales
copied, the block scales in their tiles, the [q; gate; k; v] stack, the zero padding rows), the metadata, and the refusals
(different tensor scales in a stack, a changed pack byte).
"""
from __future__ import annotations

import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_museglimmer as M  # noqa: E402
import verify_museglimmer as VM  # noqa: E402
from model_file import ModelFile  # noqa: E402

H, FF, NH, NKV, HD, V, L = 256, 512, 2, 1, 128, 300, 2
TEXT = M.TEXT


def write_safetensors(path: pathlib.Path, tensors: dict) -> None:
    header, body = {}, bytearray()
    for name, (dt, shape, raw) in tensors.items():
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body.extend(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(body))


class Release:
    """A mini release on disk; `tens` keeps every tensor's bytes."""

    def __init__(self, d: pathlib.Path, s2_skew: bool = False, seed: int = 1):
        rng = np.random.default_rng(seed)
        self.tens = {}

        def fp4(base, rows, K, s2=None):
            self.tens[base + ".weight"] = ("U8", (rows, K // 2), rng.integers(0, 256, (rows, K // 2), np.uint8).tobytes())
            sc = rng.integers(0x08, 0x78, (rows, K // 16), np.uint8)   # finite positive UE4M3
            self.tens[base + ".weight_scale"] = ("F8_E4M3", (rows, K // 16), sc.tobytes())
            v = s2 if s2 is not None else float(rng.uniform(1e-4, 1e-2))
            self.tens[base + ".weight_scale_2"] = ("F32", (), np.array([v], "<f4").tobytes())
            return v

        def bf16(name, n):
            x = rng.standard_normal(n).astype(np.float32) * 0.1
            self.tens[name] = ("BF16", (n,), (x.view(np.uint32) >> 16).astype("<u2").tobytes())

        fp4(TEXT + "embed_tokens", V, H)
        fp4("lm_head", V, H)
        bf16(TEXT + "norm.weight", H)
        for l in range(L):
            P = f"{TEXT}layers.{l}."
            s = fp4(P + "self_attn.q_proj", NH * HD, H)
            fp4(P + "self_attn.gate_proj", NH * HD, H, s)
            fp4(P + "self_attn.k_proj", NKV * HD, H, s)
            fp4(P + "self_attn.v_proj", NKV * HD, H, s * 2 if s2_skew and l == 1 else s)
            fp4(P + "self_attn.o_proj", H, NH * HD)
            s = fp4(P + "mlp.gate_proj", FF, H)
            fp4(P + "mlp.up_proj", FF, H, s)
            fp4(P + "mlp.down_proj", H, FF)
            s_in = np.array([rng.uniform(0.01, 1)], "<f4").tobytes()   # gate and up share theirs, as the release's do
            self.tens[P + "mlp.gate_proj.input_scale"] = ("F32", (), s_in)
            self.tens[P + "mlp.up_proj.input_scale"] = ("F32", (), s_in)
            self.tens[P + "mlp.down_proj.input_scale"] = ("F32", (), np.array([rng.uniform(0.01, 1)], "<f4").tobytes())
            for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
                bf16(P + n + ".weight", H)
        write_safetensors(d / "model-00001-of-00001.safetensors", self.tens)
        q = {}
        for l in range(L):
            P = f"{TEXT}layers.{l}."
            for n in ("gate_proj", "up_proj", "down_proj"):
                q[P + "mlp." + n] = {"quant_algo": "NVFP4", "group_size": 16}
            for n in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"):
                q[P + "self_attn." + n] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
        for n in (TEXT + "embed_tokens", "lm_head"):
            q[n] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
        tc = {"model_type": "muse_glimmer_text", "num_hidden_layers": L, "hidden_size": H, "intermediate_size": FF,
              "vocab_size": V, "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD,
              "sliding_window": 2048, "layer_types": ["sliding_attention", "full_attention"],
              "layer_rope_theta": [500000.0, 0.0], "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
              "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87, "output_multiplier": 0.25,
              "final_logit_softcapping": 20.0, "max_position_embeddings": 4096, "attention_bias": False,
              "hidden_activation": "silu", "tie_word_embeddings": False}
        cfg = {"model_type": "muse_glimmer", "text_config": tc, "image_token_id": 290, "video_token_id": 291,
               "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": q}}
        (d / "config.json").write_text(json.dumps(cfg))
        vocab = {chr(0x100 + i) if i >= 26 else chr(97 + i): i for i in range(280)}
        added = [{"id": 280 + i, "content": f"<|special_{i}|>", "special": True} for i in range(20)]
        tj = {"model": {"type": "BPE", "vocab": vocab, "merges": [], "ignore_merges": True},
              "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                  {"type": "Split", "pattern": {"Regex": M.SPLIT}, "behavior": "Isolated", "invert": False},
                  {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
              "decoder": {"type": "ByteLevel"}, "added_tokens": added}
        (d / "tokenizer.json").write_text(json.dumps(tj))
        (d / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<|special_0|>", "eos_token": "<|special_1|>",
                                                             "add_bos_token": True}))
        (d / "generation_config.json").write_text(json.dumps({"bos_token_id": 280, "eos_token_id": [281, 288]}))
        (d / "chat_template.jinja").write_text("{{ messages }}")


def convert(d: pathlib.Path, out: pathlib.Path):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(d), "--out", str(out)],
                          capture_output=True, text=True)


class MuseGlimmerConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        (cls.d / "rel").mkdir()
        cls.rel = Release(cls.d / "rel")
        cls.pack = cls.d / "mini.basalt"
        r = convert(cls.d / "rel", cls.pack)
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
        self.assertTrue(VM.verify(str(self.pack), str(self.d / "rel")))

    def test_the_stack_holds_the_four_projections_as_stored(self):
        b, t = self.tensor("blk.0.attn_qgkv.weight")
        self.assertEqual(t["type"], "NVFP4_PLANES")
        self.assertEqual(t["shape"], [H, 2 * NH * HD + 2 * NKV * HD])
        codes, scales = VM.untile(b, t["shape"][1], H)
        at = 0
        for n in M.QGKV:
            src = f"{TEXT}layers.0.self_attn.{n}"
            r = self.rel.tens[src + ".weight"][1][0]
            self.assertEqual(codes[at:at + r].tobytes(), self.rel.tens[src + ".weight"][2])
            self.assertEqual(scales[at:at + r].tobytes(), self.rel.tens[src + ".weight_scale"][2])
            at += r
        self.assertEqual(self.tensor("blk.0.attn_qgkv.scale")[0].tobytes(), self.rel.tens[f"{TEXT}layers.0.self_attn.q_proj.weight_scale_2"][2])

    def test_the_head_is_padded_with_zero_rows(self):
        b, t = self.tensor("output.weight")
        self.assertEqual(t["shape"], [H, 384])
        codes, scales = VM.untile(b, 384, H)
        self.assertEqual(codes[:V].tobytes(), self.rel.tens["lm_head.weight"][2])
        self.assertFalse(codes[V:].any() or scales[V:].any())

    def test_norms_and_input_scales_are_the_release_bytes(self):
        for name, src in (("output_norm.weight", TEXT + "norm.weight"),
                          ("blk.1.attn_norm.weight", TEXT + "layers.1.input_layernorm.weight"),
                          ("blk.1.ffn_down.input_scale", TEXT + "layers.1.mlp.down_proj.input_scale")):
            b, t = self.tensor(name)
            self.assertEqual(b.tobytes(), self.rel.tens[src][2])
        self.assertEqual(self.meta["tensors"]["blk.0.attn_norm.weight"]["type"], "BF16")

    def test_metadata(self):
        kv = self.meta["gguf_kv"]
        self.assertEqual(kv["general.architecture"], "museglimmer")
        self.assertEqual(kv["museglimmer.attention.sliding_window_pattern"], [True, False])
        self.assertEqual(len(kv["tokenizer.ggml.tokens"]), V)

    def test_a_changed_byte_fails_verify(self):
        bad = self.d / "bad.basalt"
        bad.write_bytes(self.pack.read_bytes())
        t = self.meta["tensors"]["blk.1.ffn_up.weight"]
        _, off, _ = ModelFile(str(bad)).at("gguf")
        with open(bad, "r+b") as f:
            f.seek(off + t["offset"] + t["bytes"] - 7)   # a block scale
            v = f.read(1)[0]
            f.seek(-1, 1)
            f.write(bytes([v ^ 1]))
        self.assertFalse(VM.verify(str(bad), str(self.d / "rel")))

    def test_a_stack_of_different_tensor_scales_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            (d / "rel").mkdir()
            Release(d / "rel", s2_skew=True)
            r = convert(d / "rel", d / "x.basalt")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("different tensor scales", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
