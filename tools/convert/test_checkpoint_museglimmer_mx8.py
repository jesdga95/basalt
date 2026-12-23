"""End-to-end tests for the 8-bit pack of tools/convert/checkpoint_museglimmer.py: a synthetic mini BF16 checkpoint (the
mini release of test_checkpoint_museglimmer.py with BF16 text weights and no quantization_config), converted with
convert.py --checkpoint, alone and with --drafter and --vision-from (the mini NVFP4 release's tower), read back by
verify_museglimmer.py, and checked: the tensor table (every text matrix MXFP8, no tensor scales), each code against the
nearest E4M3 value found by search, each scale the smallest power of two that fits its 32 values, the stacks' row order,
the zero padding rows, the tower's bytes against an NVFP4 pack's, and the refusals.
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

import checkpoint_museglimmer as M  # noqa: E402
import test_checkpoint_museglimmer as T  # noqa: E402
import test_checkpoint_museglimmer_drafter as TD  # noqa: E402
import test_checkpoint_museglimmer_vision as TV  # noqa: E402
import verify_museglimmer as VM  # noqa: E402
from checkpoint_file import E4M3  # noqa: E402
from fp8_fp4_codecs import mxfp8_scaled  # noqa: E402
from model_file import ModelFile  # noqa: E402

H, FF, V, L, TEXT = T.H, T.FF, T.V, T.L, T.TEXT
QD, KD = T.NH * T.HD, T.NKV * T.HD
MATRICES = {"attn_qgkv": (H, 2 * QD + 2 * KD), "attn_output": (QD, H), "ffn_gate_up": (H, 2 * FF), "ffn_down": (FF, H)}
NORMS = ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")


def bf16_checkpoint(d: pathlib.Path, config_of: pathlib.Path | None = None, seed: int = 3, inf_at: str | None = None,
                    edit=None) -> dict:
    """A mini BF16 checkpoint in `d`: the mini release's tokenizer and config (`config_of`'s when given, so the vision
    keys are a release's) without quantization_config, and BF16 text tensors spanning many binades; returns the float32
    values by tensor name."""
    T.Release(d)
    rng = np.random.default_rng(seed)
    tens, vals = {}, {}

    def bf16(name, shape, spread=True):
        x = rng.standard_normal(shape).astype(np.float32) * 0.05
        if spread and len(shape) == 2:
            x *= np.exp2(rng.integers(-12, 4, (shape[0], 1))).astype(np.float32)     # rows of very different sizes
            x[0, :32] = 0.0                                                          # a group of zeros
        if name == inf_at:
            x[1, 5] = np.inf
        u = (x.view(np.uint32) >> 16).astype("<u2")
        vals[name] = (u.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        tens[name] = ("BF16", shape, u.tobytes())

    bf16(TEXT + "embed_tokens.weight", (V, H))
    bf16("lm_head.weight", (V, H))
    bf16(TEXT + "norm.weight", (H,))
    for l in range(L):
        P = f"{TEXT}layers.{l}."
        for n, r in (("q_proj", QD), ("gate_proj", QD), ("k_proj", KD), ("v_proj", KD)):
            bf16(P + "self_attn." + n + ".weight", (r, H))
        bf16(P + "self_attn.o_proj.weight", (H, QD))
        bf16(P + "mlp.gate_proj.weight", (FF, H))
        bf16(P + "mlp.up_proj.weight", (FF, H))
        bf16(P + "mlp.down_proj.weight", (H, FF))
        for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            bf16(P + n + ".weight", (H,))
    bf16("model.vision_tower.ln_pre.weight", (TV.VW,))      # a BF16 tower's tensor: not the text model's, left alone
    T.write_safetensors(d / "model-00001-of-00001.safetensors", tens)
    cfg = json.loads(((config_of or d) / "config.json").read_text())
    del cfg["quantization_config"]
    if edit:
        edit(cfg)
    (d / "config.json").write_text(json.dumps(cfg))
    return vals


def convert(ck, out, *more):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(ck), "--out", str(out), *map(str, more)],
                          capture_output=True, text=True)


def nearest_e4m3(y: np.ndarray) -> np.ndarray:
    """The distance from each value to the nearest finite E4M3 value, by search over the table."""
    finite = E4M3[np.isfinite(E4M3)].astype(np.float64)
    return np.abs(y.astype(np.float64)[:, None] - finite[None, :]).min(axis=1)


class MuseGlimmerMx8ConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = d = pathlib.Path(cls.tmp.name)
        for n in ("nv", "bf", "draft"):
            (d / n).mkdir()
        T.Release(d / "nv")
        cls.vt = TV.vision_release(d / "nv")
        cls.vals = bf16_checkpoint(d / "bf", d / "nv")
        TD.Drafter(d / "draft")
        cls.pack, cls.full, cls.nvfp4 = d / "mx8.basalt", d / "full.basalt", d / "nvfp4.basalt"
        for r in (convert(d / "bf", cls.pack), convert(d / "nv", cls.nvfp4),
                  convert(d / "bf", cls.full, "--drafter", d / "draft", "--vision-from", d / "nv")):
            if r.returncode:
                raise AssertionError(r.stdout + r.stderr)
        cls.m = ModelFile(str(cls.pack))
        cls.meta = json.loads(cls.m.read("meta"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tensor(self, name, pack=None):
        m = ModelFile(str(pack)) if pack else self.m
        meta = json.loads(m.read("meta")) if pack else self.meta
        t = meta["tensors"][name]
        path, off, _ = m.at("gguf")
        with open(path, "rb") as f:
            f.seek(off + t["offset"])
            return np.frombuffer(f.read(t["bytes"]), np.uint8), t

    def blocks(self, name):
        """A type 46 tensor as scale exponents [rows][K/32] and code values [rows][K]."""
        b, t = self.tensor(name)
        K, R = t["shape"]
        blk = b.reshape(R, K // 128, 132)
        return blk[:, :, :4].astype(np.int32).reshape(R, K // 32) - 127, E4M3[blk[:, :, 4:]].reshape(R, K)

    def test_grouped_packs(self):
        for bits in (6, 8):
            for attn in (False, True):
                out = self.d / f"grouped-{bits}-{attn}.basalt"
                flags = ["--attention-int8"] if attn else []
                r = convert(self.d / "bf", out, "--mlp-bits", bits, *flags,
                            "--drafter", self.d / "draft", "--vision-from", self.d / "nv")
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertTrue(VM.verify(str(out), str(self.d / "bf"), str(self.d / "draft"), str(self.d / "nv")))
                for name in ("output", "token_embd"):
                    self.assertEqual(self.tensor(name + ".weight", out)[1]["type"], "BF16")
                for name, (k, rows) in MATRICES.items():
                    b, t = self.tensor(f"blk.0.{name}.weight", out)
                    width = bits if name.startswith("ffn_") else 8 if attn else 0
                    self.assertEqual(t["type"], f"G{width}_32" if width else "BF16")
                    self.assertEqual(len(b), rows * k * (width * 4 + 2 if width else 64) // 32)

    def test_grouped_codes(self):
        # Decode a tile independently, one pair per lane at offsets 0, 8, 16, 24.
        a = self.vals[TEXT + "layers.0.mlp.down_proj.weight"][:8, :32].copy()
        for bits in (6, 8):
            raw = M.grouped((a.view(np.uint32) >> 16).astype("<u2"), 32, bits)
            limit = (1 << (bits - 1)) - 1
            for r, row in enumerate(a):
                scale = np.float16(np.max(np.abs(row)) / limit)
                self.assertEqual(scale, np.frombuffer(raw[-16:], "<f2")[r])
                for i, x in enumerate(row):
                    lane, j = r * 4 + i % 8 // 2, 2 * (i // 8) + i % 2
                    if bits == 8:
                        code = raw[8 * lane + j]
                    else:
                        lo = (raw[4 * lane + j % 4] >> (4 * (j // 4))) & 15
                        hi = (raw[128 + 2 * lane + j % 2] >> (2 * (j // 2))) & 3
                        code = lo | (hi << 4)
                    want = np.clip(np.rint(x / np.float32(scale)), -limit, limit) if scale else 0
                    self.assertEqual(code - limit - 1, want)

    def test_grouped_refusals(self):
        for source, flags in (("bf", ["--attention-int8"]), ("nv", ["--mlp-bits", "6"]),
                              ("bf", ["--mlp-bits", "4"])):
            self.assertNotEqual(convert(self.d / source, self.d / "bad.basalt", *flags).returncode, 0)

    def test_verify_passes(self):
        self.assertTrue(VM.verify(str(self.pack), str(self.d / "bf")))
        self.assertTrue(VM.verify(str(self.full), str(self.d / "bf"), str(self.d / "draft"), str(self.d / "nv")))

    def test_the_table_is_the_8_bit_pack(self):
        want = {"token_embd.weight": ("MXFP8", [H, 384]), "output.weight": ("MXFP8", [H, 384]), "output_norm.weight": ("BF16", [H])}
        for l in range(L):
            for n, (K, R) in MATRICES.items():
                want[f"blk.{l}.{n}.weight"] = ("MXFP8", [K, R])
            for n in NORMS:
                want[f"blk.{l}.{n}.weight"] = ("BF16", [H])
        got = self.meta["tensors"]
        self.assertEqual(set(got), set(want))             # no .scale, no .input_scale, no ffn_gate or ffn_up, no v.*
        for name, (ty, ne) in want.items():
            t = got[name]
            size = ne[1] * ne[0] // 128 * 132 if ty == "MXFP8" else 2 * H
            self.assertEqual((t["type"], t["type_id"], t["shape"], t["bytes"]), (ty, 46 if ty == "MXFP8" else 30, ne, size), name)
        kv = self.meta["gguf_kv"]
        self.assertEqual((kv["general.file_type"], kv["general.name"]), (46, "Muse Glimmer 1.5 30B MXFP8"))
        self.assertFalse(any(k.startswith("museglimmer.vision.") for k in kv))
        self.assertNotIn("vision", self.meta)

    def test_each_code_is_the_nearest_e4m3_value_at_the_smallest_scale_that_fits(self):
        for name, srcs in (("blk.1.attn_output.weight", ["self_attn.o_proj"]), ("blk.0.ffn_down.weight", ["mlp.down_proj"])):
            x = self.vals[f"{TEXT}layers.{name[4]}.{srcs[0]}.weight"]
            e, q = self.blocks(name)
            R, K = x.shape
            amax = np.abs(x).reshape(R, K // 32, 32).max(axis=2).astype(np.float64)
            some = amax > 0
            self.assertTrue((amax[some] <= 448.0 * np.exp2(e[some])).all(), name)
            self.assertTrue((amax[some] > 448.0 * np.exp2(e[some] - 1.0)).all(), name)
            self.assertTrue((e[~some] == -127).all() and not q.reshape(R, K // 32, 32)[~some].any(), name)
            y = (x.astype(np.float64) / np.exp2(np.repeat(e, 32, axis=1).astype(np.float64))).reshape(-1)[:16384]
            got = np.abs(y - q.reshape(-1)[:16384].astype(np.float64))
            np.testing.assert_array_equal(got, nearest_e4m3(y), name)

    def test_the_stacks_hold_their_matrices_in_order(self):
        for name, srcs in (("blk.0.attn_qgkv.weight", ["self_attn." + n for n in M.QGKV]),
                           ("blk.1.ffn_gate_up.weight", ["mlp.gate_proj", "mlp.up_proj"])):
            b, _ = self.tensor(name)
            want = b"".join(mxfp8_scaled(self.vals[f"{TEXT}layers.{name[4]}.{s}.weight"], None) for s in srcs)
            self.assertEqual(b.tobytes(), want, name)

    def test_the_embedding_and_the_head_are_padded_with_zero_rows(self):
        for name, src in (("token_embd.weight", TEXT + "embed_tokens.weight"), ("output.weight", "lm_head.weight")):
            b, t = self.tensor(name)
            self.assertEqual(t["shape"], [H, 384])
            row = H // 128 * 132
            self.assertEqual(b[:V * row].tobytes(), mxfp8_scaled(self.vals[src], None))
            self.assertFalse(b[V * row:].any())
            self.assertEqual(b[V * row:].tobytes(), mxfp8_scaled(np.zeros((384 - V, H), np.float32), None))

    def test_norms_are_the_checkpoint_bytes(self):
        for name, src in (("output_norm.weight", TEXT + "norm.weight"),
                          ("blk.1.post_ffw_norm.weight", TEXT + "layers.1.post_feedforward_layernorm.weight")):
            want = (self.vals[src].view(np.uint32) >> 16).astype("<u2").tobytes()
            self.assertEqual(self.tensor(name)[0].tobytes(), want)

    def test_the_tower_and_the_drafter_are_the_nvfp4_pack_s(self):
        meta = json.loads(ModelFile(str(self.full)).read("meta"))
        nvfp4 = json.loads(ModelFile(str(self.nvfp4)).read("meta"))
        tower = [n for n in nvfp4["tensors"] if n.startswith("v.")]
        self.assertTrue(tower)
        self.assertEqual([n for n in meta["tensors"] if n.startswith("v.")], tower)
        for n in tower:
            (b, t), (sb, st) = self.tensor(n, self.full), self.tensor(n, self.nvfp4)
            self.assertEqual((t["type"], t["shape"], b.tobytes()), (st["type"], st["shape"], sb.tobytes()), n)
        self.assertEqual({k: v for k, v in meta["gguf_kv"].items() if k.startswith("museglimmer.vision.")},
                         {k: v for k, v in nvfp4["gguf_kv"].items() if k.startswith("museglimmer.vision.")})
        self.assertEqual(meta["vision"]["dir"], "nv")
        self.assertTrue(any(n.startswith("dflash.") for n in meta["tensors"]))
        self.assertEqual(meta["tensors"]["blk.0.ffn_gate_up.weight"]["type"], "MXFP8")

    def test_a_changed_byte_fails_verify(self):
        bad = self.d / "bad.basalt"
        bad.write_bytes(self.pack.read_bytes())
        t = self.meta["tensors"]["blk.1.ffn_gate_up.weight"]
        _, off, _ = ModelFile(str(bad)).at("gguf")
        with open(bad, "r+b") as f:
            f.seek(off + t["offset"] + 132 * 7 + 50)   # a code of the eighth block
            v = f.read(1)[0]
            f.seek(-1, 1)
            f.write(bytes([v ^ 1]))
        self.assertFalse(VM.verify(str(bad), str(self.d / "bf")))

    def test_verify_wants_the_tower_s_release(self):
        self.assertFalse(VM.verify(str(self.full), str(self.d / "bf"), str(self.d / "draft")))
        self.assertFalse(VM.verify(str(self.pack), str(self.d / "bf"), None, str(self.d / "nv")))

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            for n in ("inf", "other"):
                (d / n).mkdir()
            bf16_checkpoint(d / "inf", self.d / "nv", inf_at=f"{TEXT}layers.1.mlp.up_proj.weight")
            r = convert(d / "inf", d / "x.basalt")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("layers.1.mlp.up_proj.weight: non-finite weight", r.stdout + r.stderr)
            self.assertFalse((d / "x.basalt").exists())
            # a tower of another shape than the checkpoint's own config names
            bf16_checkpoint(d / "other", self.d / "nv", edit=lambda c: c["vision_config"].update(layer_norm_eps=1e-6))
            r = convert(d / "other", d / "y.basalt", "--vision-from", self.d / "nv")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("vision_config differs", r.stdout + r.stderr)
            # the NVFP4 release carries its own tower
            r = convert(self.d / "nv", d / "z.basalt", "--vision-from", self.d / "nv")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("--vision-from goes with a BF16 checkpoint", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
