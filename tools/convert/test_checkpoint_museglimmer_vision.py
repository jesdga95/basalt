"""End-to-end tests for tools/convert/checkpoint_museglimmer_vision.py: the mini release of test_checkpoint_museglimmer.py
with a mini vision tower (two layers, a window one and a full one, MXFP8 attention and fc2, NVFP4 fc1, BF16 adapter),
converted with convert.py --checkpoint and read back by verify_museglimmer.py: every vision tensor's bytes in the pack (the
MXFP8 codes and scales in their blocks, the q, k, v stack and its biases, fc1's planes), the metadata, and the refusals (a
changed vision byte, a NaN MXFP8 scale, a position table read in Muse Glimmer 1.0's order).
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_museglimmer_vision as MV  # noqa: E402
import test_checkpoint_museglimmer as T  # noqa: E402
import verify_museglimmer as VM  # noqa: E402
from model_file import ModelFile  # noqa: E402

VW, VF, VL, PROJ = 384, 512, 2, 256      # 4 heads of 96
VIS = MV.VIS


def vision_release(d: pathlib.Path, seed: int = 2, nan_scale: bool = False) -> dict:
    """Adds a mini tower to the release in `d` (a second shard and the config's vision keys); returns its tensors."""
    rng = np.random.default_rng(seed)
    tens = {}

    def bf16(name, shape):
        x = rng.standard_normal(int(np.prod(shape))).astype(np.float32) * 0.1
        tens[name] = ("BF16", shape, (x.view(np.uint32) >> 16).astype("<u2").tobytes())

    def mx8(base, rows, K):
        c = rng.integers(0, 0x7E, (rows, K), np.uint8) | (rng.integers(0, 2, (rows, K), np.uint8) << 7)
        s = rng.integers(110, 125, (rows, K // 32), np.uint8)
        if nan_scale:
            s[0, 0] = 0xFF
        tens[base + ".weight"] = ("F8_E4M3", (rows, K), c.tobytes())
        tens[base + ".weight_scale_inv"] = ("U8", (rows, K // 32), s.tobytes())
        bf16(base + ".bias", (rows,))

    bf16(VIS + "patch_embedder.patch_embedding.weight", (VW, 2 * 3 * 14 * 14))
    bf16(VIS + "patch_embedder.position_embedding_table.weight", (1024, VW))
    for n in ("ln_pre", "ln_post"):
        bf16(VIS + n + ".weight", (VW,))
        bf16(VIS + n + ".bias", (VW,))
    for l in range(VL):
        P = f"{VIS}layers.{l}."
        for n in ("norm1", "norm2"):
            bf16(P + n + ".weight", (VW,))
            bf16(P + n + ".bias", (VW,))
        for n in ("q_proj", "k_proj", "v_proj", "proj"):
            mx8(P + "attn." + n, VW, VW)
        mx8(P + "mlp.fc2", VW, VF)
        tens[P + "mlp.fc1.weight"] = ("U8", (VF, VW // 2), rng.integers(0, 256, (VF, VW // 2), np.uint8).tobytes())
        tens[P + "mlp.fc1.weight_scale"] = ("F8_E4M3", (VF, VW // 16), rng.integers(8, 0x78, (VF, VW // 16), np.uint8).tobytes())
        tens[P + "mlp.fc1.weight_scale_2"] = ("F32", (), np.array([0.003], "<f4").tobytes())
        bf16(P + "mlp.fc1.bias", (VF,))
    bf16("model.vision_adapter.fc1.weight", (PROJ, 4 * VW))
    bf16("model.vision_adapter.fc2.weight", (PROJ, PROJ))
    bf16("model.vision_projection.weight", (T.H, PROJ))
    T.write_safetensors(d / "model-00002-of-00002.safetensors", tens)
    cfg = json.loads((d / "config.json").read_text())
    cfg["vision_config"] = {"model_type": "muse_glimmer_vision", "hidden_size": VW, "intermediate_size": VF,
                            "num_hidden_layers": VL, "num_attention_heads": VW // 96, "patch_size": 14, "merge_size": 2,
                            "patch_temporal": 2, "pos_emb_height": 32, "pos_emb_width": 32, "layer_norm_eps": 1e-5,
                            "hidden_act": "gelu", "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
                            "layer_types": ["window_attention", "full_attention"], "use_ij_pos_encoding": True,
                            "video_compression_ratio": 4}
    cfg.update({"out_hidden_size": 4 * VW, "projector_hidden_size": PROJ, "projector_hidden_act": "gelu"})
    q = cfg["quantization_config"]["quantized_layers"]
    for l in range(VL):
        P = f"{VIS}layers.{l}."
        for n in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc2"):
            q[P + n] = {"quant_algo": "MXFP8", "group_size": 32}
        q[P + "mlp.fc1"] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    (d / "config.json").write_text(json.dumps(cfg))
    return tens


class MuseGlimmerVisionConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        (cls.d / "rel").mkdir()
        T.Release(cls.d / "rel")
        cls.vt = vision_release(cls.d / "rel")
        cls.pack = cls.d / "mini.basalt"
        r = T.convert(cls.d / "rel", cls.pack)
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

    def test_the_qkv_stack_holds_the_release_codes_and_scales(self):
        b, t = self.tensor("v.blk.1.attn_qkv.weight")
        self.assertEqual((t["type"], t["type_id"], t["shape"]), ("MXFP8", 46, [VW, 3 * VW]))
        codes, scales = MV.blocks_split(b, 3 * VW, VW)
        for i, n in enumerate(("q_proj", "k_proj", "v_proj")):
            src = f"{VIS}layers.1.attn.{n}"
            self.assertEqual(codes[i * VW:(i + 1) * VW].tobytes(), self.vt[src + ".weight"][2])
            self.assertEqual(scales[i * VW:(i + 1) * VW].tobytes(), self.vt[src + ".weight_scale_inv"][2])
        bias, _ = self.tensor("v.blk.1.attn_qkv.bias")
        self.assertEqual(bias.tobytes(), b"".join(self.vt[f"{VIS}layers.1.attn.{n}.bias"][2] for n in ("q_proj", "k_proj", "v_proj")))

    def test_a_block_is_four_scales_then_128_codes(self):
        b, _ = self.tensor("v.blk.0.ffn_down.weight")
        src = f"{VIS}layers.0.mlp.fc2"
        c = np.frombuffer(self.vt[src + ".weight"][2], np.uint8).reshape(VW, VF)
        s = np.frombuffer(self.vt[src + ".weight_scale_inv"][2], np.uint8).reshape(VW, VF // 32)
        self.assertEqual(b[:4].tobytes(), s[0, :4].tobytes())
        self.assertEqual(b[4:132].tobytes(), c[0, :128].tobytes())

    def test_fc1_planes_and_globals(self):
        b, t = self.tensor("v.blk.0.ffn_up.weight")
        self.assertEqual((t["type"], t["shape"]), ("NVFP4_PLANES", [VW, VF]))
        codes, _ = VM.untile(b, VF, VW)
        self.assertEqual(codes.tobytes(), self.vt[f"{VIS}layers.0.mlp.fc1.weight"][2])
        p, t = self.tensor("v.projection")
        self.assertEqual((t["type"], t["shape"]), ("BF16", [PROJ, T.H]))
        self.assertEqual(p.tobytes(), self.vt["model.vision_projection.weight"][2])

    def test_metadata(self):
        kv = self.meta["gguf_kv"]
        self.assertEqual(kv["museglimmer.vision.block_count"], VL)
        self.assertEqual(kv["museglimmer.vision.full_attention_pattern"], [False, True])
        self.assertEqual(kv["museglimmer.vision.max_image_tokens"], 4096)
        self.assertEqual(kv["museglimmer.vision.video_compression_ratio"], 4)

    def test_video_ratio(self):
        self.assertEqual(MV.video_ratio(4, {"video_compression_ratio": 16}), 4)   # vision_config's first
        self.assertEqual(MV.video_ratio(None, {"video_compression_ratio": 16}), 16)
        self.assertEqual(MV.video_ratio(None, {}), 1)
        with self.assertRaises(MV.S.ConvertError):
            MV.video_ratio(3, {})

    def test_a_changed_vision_byte_fails_verify(self):
        bad = self.d / "bad.basalt"
        bad.write_bytes(self.pack.read_bytes())
        t = self.meta["tensors"]["v.blk.0.attn_out.weight"]
        _, off, _ = ModelFile(str(bad)).at("gguf")
        with open(bad, "r+b") as f:
            f.seek(off + t["offset"] + 132 * 5 + 1)   # a scale byte of the sixth block
            v = f.read(1)[0]
            f.seek(-1, 1)
            f.write(bytes([v ^ 1]))
        self.assertFalse(VM.verify(str(bad), str(self.d / "rel")))

    def test_a_nan_scale_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            (d / "rel").mkdir()
            T.Release(d / "rel")
            vision_release(d / "rel", nan_scale=True)
            r = T.convert(d / "rel", d / "x.basalt")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("NaN", r.stdout + r.stderr)

    def test_a_tower_without_the_row_and_column_order_is_refused(self):
        cfg = json.loads((self.d / "rel" / "config.json").read_text())
        del cfg["vision_config"]["use_ij_pos_encoding"]
        with self.assertRaisesRegex(MV.S.ConvertError, "use_ij_pos_encoding"):
            MV.VisionGeometry(types.SimpleNamespace(config=cfg, text=cfg["text_config"]))


if __name__ == "__main__":
    unittest.main()
