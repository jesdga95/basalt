"""End-to-end tests for the 8-bit pack of tools/convert/checkpoint_museglimmer.py: a synthetic mini BF16 checkpoint (the
mini release of test_checkpoint_museglimmer.py with BF16 text weights and no quantization_config), converted with
convert.py --checkpoint, alone and with --drafter and --vision-from (the mini NVFP4 release's tower), read back by
verify_museglimmer.py, and checked: the tensor table (every text matrix MXFP8, no tensor scales), each code against the
nearest E4M3 value found by search, each scale the smallest power of two that fits its 32 values, the stacks' row order,
the zero padding rows, the tower's bytes against an NVFP4 pack's, and the refusals. The mixed pack (--mx8-layers): its
table (an 8-bit layer's four MXFP8 matrices, an NVFP4 layer's five with their tensor scales and no input scales), the
NVFP4 matrices against fp4q_rows of the stacked weights, the drafter and the tower copied from another pack, the layer
specs and the refusals.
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

import checkpoint_museglimmer as M  # noqa: E402
import checkpoint_museglimmer_pack as PK  # noqa: E402
import model_sections as S  # noqa: E402
import test_checkpoint_museglimmer as T  # noqa: E402
import test_checkpoint_museglimmer_drafter as TD  # noqa: E402
import test_checkpoint_museglimmer_vision as TV  # noqa: E402
import verify_museglimmer as VM  # noqa: E402
from checkpoint_file import E4M3  # noqa: E402
from fp8_fp4_codecs import fp4q_rows, mxfp8_scaled  # noqa: E402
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


FP4_MATRICES = {   # an NVFP4 layer's: K, rows, the checkpoint's matrices stacked in it
    "attn_qgkv": (H, 2 * QD + 2 * KD, ["self_attn." + n for n in M.QGKV]), "attn_output": (QD, H, ["self_attn.o_proj"]),
    "ffn_gate": (H, FF, ["mlp.gate_proj"]), "ffn_up": (H, FF, ["mlp.up_proj"]), "ffn_down": (FF, H, ["mlp.down_proj"])}


def read_pack(path):
    """A pack's meta and its tensors' bytes by name."""
    m = ModelFile(str(path))
    meta = json.loads(m.read("meta"))
    raw = m.read("gguf")
    return meta, {n: raw[t["offset"]:t["offset"] + t["bytes"]] for n, t in meta["tensors"].items()}


class MuseGlimmerMixedConvertTest(unittest.TestCase):
    """Layer 0 (sliding-window) NVFP4 and layer 1 (global) MXFP8."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = d = pathlib.Path(cls.tmp.name)
        for n in ("nv", "bf", "draft"):
            (d / n).mkdir()
        T.Release(d / "nv")
        TV.vision_release(d / "nv")
        TD.Drafter(d / "draft")
        cls.vals = bf16_checkpoint(d / "bf", d / "nv")
        cls.src, cls.plain, cls.all, cls.mixed, cls.full = (d / f"{n}.basalt" for n in ("src", "plain", "all", "mixed", "full"))
        for r in (convert(d / "nv", cls.src, "--drafter", d / "draft"),
                  convert(d / "bf", cls.plain),
                  convert(d / "bf", cls.all, "--mx8-layers", "all"),
                  convert(d / "bf", cls.mixed, "--mx8-layers", "1", "--workers", 2),
                  convert(d / "bf", cls.full, "--mx8-layers", "auto:1", "--embd-nvfp4", "--drafter-from-basalt", cls.src,
                          "--vision-from-basalt", cls.src, "--workers", 1)):
            if r.returncode:
                raise AssertionError(r.stdout + r.stderr)
        cls.meta, cls.raw = read_pack(cls.mixed)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def rounded(self, srcs, rows):
        """The checkpoint's matrices stacked, rounded to NVFP4 and padded to `rows`: the planes' bytes and the scale's."""
        x = np.concatenate([self.vals[s + ".weight"] for s in srcs])
        gs = np.float32(np.abs(x).max()) / np.float32(6 * 448)
        codes, sc = fp4q_rows(x, gs)
        pad = ((0, rows - len(x)), (0, 0))
        return np.pad(codes, pad).tobytes() + M.scale_tiles(np.pad(sc, pad)).tobytes(), np.array([gs], "<f4").tobytes()

    def test_the_table_holds_each_layer_in_its_format(self):
        want = {"token_embd.weight": ("MXFP8", [H, 384]), "output.weight": ("MXFP8", [H, 384]), "output_norm.weight": ("BF16", [H])}
        for l in range(L):
            want.update({f"blk.{l}.{n}.weight": ("BF16", [H]) for n in NORMS})
        want.update({f"blk.1.{n}.weight": ("MXFP8", [K, R]) for n, (K, R) in MATRICES.items()})
        for n, (K, R, _) in FP4_MATRICES.items():
            want[f"blk.0.{n}.weight"], want[f"blk.0.{n}.scale"] = ("NVFP4_PLANES", [K, R]), ("F32", [1])
        got = self.meta["tensors"]
        self.assertEqual(set(got), set(want))      # no scale beside an MXFP8 matrix, no input_scale, no v.* or dflash.*
        ids = {"MXFP8": 46, "NVFP4_PLANES": 45, "BF16": 30, "F32": 0}
        for name, (ty, ne) in want.items():
            t = got[name]
            size = {"MXFP8": lambda: ne[1] * ne[0] // 128 * 132, "NVFP4_PLANES": lambda: ne[0] * ne[1] * 9 // 16,
                    "BF16": lambda: 2 * ne[0], "F32": lambda: 4}[ty]()
            self.assertEqual((t["type"], t["type_id"], t["shape"], t["bytes"]), (ty, ids[ty], ne, size), name)
        self.assertEqual((self.meta["checkpoint"]["mx8_layers"], self.meta["checkpoint"]["embd_nvfp4"]), ([1], False))
        self.assertEqual(self.meta["name"], "Muse Glimmer 1.5 30B MXFP8 + NVFP4")
        self.assertEqual(self.meta["gguf_kv"]["general.file_type"], 46)

    def test_nvfp4_layers_are_the_bf16_weights_rounded_once(self):
        for n, (_, R, srcs) in FP4_MATRICES.items():
            planes, scale = self.rounded([f"{TEXT}layers.0.{s}" for s in srcs], R)
            self.assertEqual(self.raw[f"blk.0.{n}.weight"], planes, n)
            self.assertEqual(self.raw[f"blk.0.{n}.scale"], scale, n)

    def test_8_bit_layers_and_norms_are_the_8_bit_pack_s(self):
        _, plain = read_pack(self.plain)
        for name, b in self.raw.items():
            if self.meta["tensors"][name]["type"] in ("MXFP8", "BF16"):
                self.assertEqual(b, plain[name], name)

    def test_all_layers_is_the_8_bit_pack(self):
        self.assertEqual(read_pack(self.all), read_pack(self.plain))
        self.assertNotIn("mx8_layers", read_pack(self.plain)[0]["checkpoint"])

    def test_embd_nvfp4_rounds_the_embedding_and_the_head(self):
        meta, raw = read_pack(self.full)
        for name, src in (("token_embd", TEXT + "embed_tokens"), ("output", "lm_head")):
            planes, scale = self.rounded([src], 384)
            self.assertEqual(meta["tensors"][name + ".weight"]["type"], "NVFP4_PLANES")
            self.assertEqual((raw[name + ".weight"], raw[name + ".scale"]), (planes, scale), name)
        self.assertEqual((meta["checkpoint"]["mx8_layers"], meta["checkpoint"]["embd_nvfp4"]), ([1], True))   # auto:1: the global layer

    def test_the_drafter_and_the_tower_are_the_other_pack_s(self):
        (meta, raw), (smeta, sraw) = read_pack(self.full), read_pack(self.src)
        for prefix, keys in (("dflash.", "museglimmer.dflash."), ("v.", "museglimmer.vision.")):
            names = [n for n in sraw if n.startswith(prefix)]
            self.assertTrue(names)
            self.assertEqual([n for n in raw if n.startswith(prefix)], names)
            for n in names:
                a, b = meta["tensors"][n], smeta["tensors"][n]
                self.assertEqual([a[k] for k in ("type", "type_id", "shape", "bytes", "how")],
                                 [b[k] for k in ("type", "type_id", "shape", "bytes", "how")], n)
                self.assertEqual(raw[n], sraw[n], n)
            kv = {k: v for k, v in smeta["gguf_kv"].items() if k.startswith(keys)}
            self.assertTrue(kv)
            self.assertEqual({k: v for k, v in meta["gguf_kv"].items() if k.startswith(keys)}, kv)
        self.assertEqual((meta["drafter"]["pack"], meta["drafter"]["release"]["dir"]), ("src.basalt", "draft"))
        self.assertEqual((meta["vision"]["pack"], meta["vision"]["release"]["dir"]), ("src.basalt", "nv"))

    def test_verify(self):
        bf, src = str(self.d / "bf"), str(self.src)
        self.assertTrue(VM.verify(str(self.mixed), bf))
        self.assertTrue(VM.verify(str(self.full), bf, drafter_from_basalt=src, vision_from_basalt=src))
        self.assertFalse(VM.verify(str(self.full), bf))
        self.assertFalse(VM.verify(str(self.full), bf, drafter_from_basalt=src))
        self.assertFalse(VM.verify(str(self.mixed), bf, drafter_from_basalt=src))
        bad = self.d / "bad.basalt"
        bad.write_bytes(self.mixed.read_bytes())
        t = self.meta["tensors"]["blk.0.ffn_down.weight"]
        _, off, _ = ModelFile(str(bad)).at("gguf")
        with open(bad, "r+b") as f:
            f.seek(off + t["offset"] + t["bytes"] - 7)   # a block scale
            v = f.read(1)[0]
            f.seek(-1, 1)
            f.write(bytes([v ^ 1]))
        self.assertFalse(VM.verify(str(bad), bf))

    def test_layer_specs(self):
        kinds = ["full_attention" if l % 4 == 3 else "sliding_attention" for l in range(52)]
        wide = [l for l in range(52) if l % 4 == 3]
        self.assertEqual(M.mx8_layers("all", kinds), list(range(52)))
        self.assertEqual(M.mx8_layers("0-5, 7,11,50-51,51", kinds), [0, 1, 2, 3, 4, 5, 7, 11, 50, 51])
        self.assertEqual(M.mx8_layers("auto:0", kinds), [])
        self.assertEqual(M.mx8_layers("auto:13", kinds), wide)
        self.assertEqual(M.mx8_layers("auto:16", kinds), sorted(wide + [0, 1, 50]))
        self.assertEqual(M.mx8_layers("auto:52", kinds), list(range(52)))
        picked = M.mx8_layers("auto:36", kinds)
        self.assertEqual((len(picked), set(wide) <= set(picked)), (36, True))
        for bad in ("", "52", "3-60", "5-3", "-3", "4-", "x", "1,,2", "auto:", "auto:53", "auto:-1"):
            with self.assertRaises(S.ConvertError, msg=bad):
                M.mx8_layers(bad, kinds)

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = pathlib.Path(tmp), pathlib.Path(tmp) / "x.basalt"
            (d / "inf").mkdir()
            bf16_checkpoint(d / "inf", self.d / "nv", inf_at=f"{TEXT}layers.0.mlp.up_proj.weight")
            for ck, more, text in (
                    (self.d / "nv", ["--mx8-layers", "1"], "go with a BF16 checkpoint"),
                    (self.d / "nv", ["--vision-from-basalt", self.src], "goes with a BF16 checkpoint"),
                    (self.d / "bf", ["--mx8-layers", "2"], "not within layers 0-1"),
                    (self.d / "bf", ["--drafter-from-basalt", self.plain], "the pack has no drafter"),
                    (self.d / "bf", ["--vision-from-basalt", self.plain], "the pack has no vision tower"),
                    (self.d / "bf", ["--drafter", self.d / "draft", "--drafter-from-basalt", self.src], "one of each"),
                    (self.d / "bf", ["--drafter-from-basalt", self.d / "bf" / "config.json"], "config.json"),
                    (d / "inf", ["--mx8-layers", "1"], "blk.0.ffn_up: non-finite weight")):
                r = convert(ck, out, *more)
                self.assertNotEqual(r.returncode, 0, more)
                self.assertIn(text, " ".join((r.stdout + r.stderr).split()), more)
                self.assertFalse(out.exists(), more)
        with self.assertRaisesRegex(S.ConvertError, "block_count is 2, the checkpoint's is 3"):
            PK.drafter(self.src, types.SimpleNamespace(h=H, n_layers=L + 1, n_vocab=V))


if __name__ == "__main__":
    unittest.main()
