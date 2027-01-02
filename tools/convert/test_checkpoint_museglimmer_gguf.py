"""End-to-end tests for tools/convert/checkpoint_museglimmer_gguf.py: the mini release and drafter of the other Muse Glimmer
tests written as llama.cpp writes them (NVFP4 blocks, q and k rows in rotary order, norms as 1 + w, a Q8_0 embedding) by a
value-by-value encoder of this file's own, converted with convert.py --gguf --checkpoint, and compared with the pack
the release itself gives: the same tensors, byte for byte.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_museglimmer_drafter as D  # noqa: E402
import checkpoint_museglimmer_gguf as G  # noqa: E402
import test_checkpoint_museglimmer as T  # noqa: E402
import test_checkpoint_museglimmer_drafter as TD  # noqa: E402
from checkpoint_file import E2M1, E4M3  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402

BAD_SCALES = {"nan scale": np.nan, "inf scale": np.inf}     # of the embedding's first Q8_0 block


def blocks(codes: bytes, scales: bytes, rows: int, K: int, head_dim: int = 0) -> bytes:
    """ggml's NVFP4 blocks of a release matrix, one value at a time."""
    c, s, out = np.frombuffer(codes, np.uint8).reshape(rows, -1), np.frombuffer(scales, np.uint8).reshape(rows, -1), bytearray()
    for r in range(rows):
        if head_dim:                       # GGUF row 2 i + side of a head is the release's i + side * head_dim / 2
            i = r % head_dim
            r = r - i + i // 2 + (i % 2) * (head_dim // 2)
        v = [n for x in c[r].tolist() for n in (x & 15, x >> 4)]
        for k in range(0, K, 64):
            out += s[r, k // 16:k // 16 + 4].tobytes()
            for g in range(k, k + 64, 16):
                out += bytes(v[g + j] | v[g + j + 8] << 4 for j in range(8))
    return bytes(out)


def widen(raw: bytes) -> np.ndarray:
    return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")


def q8_embedding(tens: dict, base: str, reference=False) -> bytes:
    c = np.frombuffer(tens[base + ".weight"][2], np.uint8).reshape(T.V, -1)
    sc = E4M3[np.frombuffer(tens[base + ".weight_scale"][2], np.uint8)].reshape(T.V, -1)
    v = np.stack([E2M1[c & 15], E2M1[c >> 4]], 2).reshape(T.V, -1, 16) * sc[:, :, None]
    v = (v * np.frombuffer(tens[base + ".weight_scale_2"][2], "<f4")[0]).reshape(-1, 32)
    if reference:
        from quant_codecs import q8_0
        return q8_0(v)
    d = (np.abs(v).max(1) / 127).astype("<f2")
    q = np.clip(np.rint(v / np.where(d > 0, d, 1).astype(np.float32)[:, None]), -127, 127).astype(np.int8)
    return b"".join(a.tobytes() + b.tobytes() for a, b in zip(d, q))


def tokenizer(w: GGUFWriter, rel: pathlib.Path):
    import checkpoint_museglimmer as M
    for k, v in M.Checkpoint(rel).tokenizer_kv().items():
        if isinstance(v, list) and not v:
            w.add(k, v, "array:string")
        else:
            w.add(k, "inkling2" if k == "tokenizer.ggml.pre" else v)


def fp4(w, tens, src, name, head_dim=0):
    rows, half = tens[src + ".weight"][1]
    w.add_raw(name + ".weight", [2 * half, rows], "NVFP4",
              blocks(tens[src + ".weight"][2], tens[src + ".weight_scale"][2], rows, 2 * half, head_dim))
    w.add_raw(name + ".scale", [1], "F32", tens[src + ".weight_scale_2"][2])


def model_gguf(rel: T.Release, d: pathlib.Path, out: pathlib.Path, change=None):
    w, tc, A = GGUFWriter(), json.loads((d / "config.json").read_text())["text_config"], "muse-glimmer."
    w.add("general.architecture", "muse-glimmer")
    w.add("general.sampling.top_k", 64)
    for k, v in (("block_count", T.L), ("context_length", 4096), ("embedding_length", T.H), ("feed_forward_length", T.FF),
                 ("attention.head_count", T.NH), ("attention.head_count_kv", T.NKV), ("attention.key_length", T.HD),
                 ("attention.value_length", T.HD), ("attention.sliding_window", 2048),
                 ("attention.sliding_window_pattern", [True, False])):
        w.add(A + k, v)
    for k, v in (("rope.freq_base", 5e5), ("attention.layer_norm_rms_epsilon", 1e-5), ("logit_scale", tc["output_multiplier"]),
                 ("final_logit_softcapping", 20.0)):
        w.add(A + k, v, "f32")
    tokenizer(w, d)
    fp4(w, rel.tens, "lm_head", "output")
    if change == "nvfp4 embedding":
        fp4(w, rel.tens, T.TEXT + "embed_tokens", "token_embd")
    else:
        emb = bytearray(q8_embedding(rel.tens, T.TEXT + "embed_tokens", change == "reference"))
        if change in ("max scale", "zero codes"):
            emb[0:2] = np.array([65504], "<f2").tobytes()
            emb[2:34] = bytes(32)
            if change == "max scale":
                emb[2] = 127
        elif change == "embedding":
            emb[5 * 34 * (T.H // 32) + 9] ^= 0x40
        elif change in BAD_SCALES:
            emb[0:2] = np.array([BAD_SCALES[change]], "<f2").tobytes()
        w.add_raw("token_embd.weight", [T.H, T.V], "Q8_0", emb)
    w.add_raw("output_norm.weight", [T.H], "F32", widen(rel.tens[T.TEXT + "norm.weight"][2]).tobytes())
    for l in range(T.L):
        P, b = f"{T.TEXT}layers.{l}.", f"blk.{l}."
        for g, r in G.FP4.items():
            fp4(w, rel.tens, P + r, b + g, T.HD if g in ("attn_q", "attn_k") else 0)
            if g.startswith("ffn_"):
                w.add_raw(b + g + ".input_scale", [1], "F32", rel.tens[P + r + ".input_scale"][2])
        for g, r in G.NORMS.items():
            v = widen(rel.tens[P + r + ".weight"][2]) + np.float32(1)
            if change == "norm" and l == 1 and g == "ffn_norm":
                v[3] += np.float32(1e-6)
            w.add_raw(b + g + ".weight", [T.H], "F32", v.tobytes())
        w.add_raw(b + "attn_q_norm.weight", [T.HD], "F32", np.full(T.HD, 3.87, "<f4").tobytes())
        w.add_raw(b + "attn_k_norm.weight", [T.HD], "F32", np.ones(T.HD, "<f4").tobytes())
    if change == "extra":
        w.add_raw("blk.0.unknown.weight", [1], "F32", bytes(4))
    with open(out, "wb") as f:
        f.writelines(w.chunks())


def drafter_gguf(dr: TD.Drafter, rel: pathlib.Path, out: pathlib.Path):
    w, A = GGUFWriter(), "dflash."
    w.add("general.architecture", "dflash")
    for k, v in (("block_count", TD.DL), ("embedding_length", T.H), ("feed_forward_length", TD.DFF),
                 ("attention.head_count", TD.DNH), ("attention.head_count_kv", TD.DNKV), ("attention.causal", False),
                 ("attention.key_length", T.HD), ("block_size", 16), ("conv_kernel_size", 2), ("conv_group_size", TD.GROUP),
                 ("selector_rank", TD.RANK), ("selector_top_k", 16), ("target_layers", [t + 1 for t in TD.TARGETS]),
                 ("attention.sliding_window", 2048), ("attention.sliding_window_pattern", [True] * TD.DL)):
        w.add(A + k, v)
    w.add(A + "rope.freq_base", 5e5, "f32")
    w.add(A + "attention.layer_norm_rms_epsilon", 1e-5, "f32")
    tokenizer(w, rel)
    w.add("tokenizer.ggml.mask_token_id", 299)
    fp4(w, dr.tens, "fc", "fc")

    def bf16(src, name):
        _, shape, raw = dr.tens[src]
        f32 = "norm" in name or name.endswith("_base")
        w.add_raw(name, list(reversed(shape)), "F32" if f32 else "BF16", widen(raw).tobytes() if f32 else raw)
    for g, r in G.DRAFT_GLOBAL.items():
        bf16(r, g)
    for l in range(TD.DL):
        for g, r in D.FP4.items():
            fp4(w, dr.tens, f"layers.{l}.{r}", f"blk.{l}.{g}")
        for g, r in G.DRAFT_LAYER.items():
            bf16(f"layers.{l}.{r}", f"blk.{l}.{g}")
    with open(out, "wb") as f:
        f.writelines(w.chunks())


def run(*args):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), *map(str, args)], capture_output=True, text=True)


def tensors(pack):
    m = ModelFile(str(pack))
    meta, (path, off, _) = json.loads(m.read("meta")), m.at("gguf")
    b = np.memmap(path, np.uint8, "r")
    return meta, {n: (t["type"], t["shape"], b[off + t["offset"]:off + t["offset"] + t["bytes"]].tobytes())
                  for n, t in meta["tensors"].items()}


class MuseGlimmerGgufTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = pathlib.Path(cls.tmp.name)
        for n in ("rel", "draft"):
            (cls.d / n).mkdir()
        cls.rel, dr = T.Release(cls.d / "rel"), TD.Drafter(cls.d / "draft")
        model_gguf(cls.rel, cls.d / "rel", cls.d / "m.gguf")
        drafter_gguf(dr, cls.d / "rel", cls.d / "d.gguf")
        cls.src = ("--gguf", cls.d / "m.gguf", "--checkpoint", cls.d / "rel", "--drafter", cls.d / "d.gguf")
        for r in (run(*cls.src, "--out", cls.d / "gguf.basalt"),
                  run("--checkpoint", cls.d / "rel", "--drafter", cls.d / "draft", "--out", cls.d / "rel.basalt")):
            if r.returncode:
                raise AssertionError(r.stdout + r.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def same_tensors(self, a: dict, b: dict):
        self.assertEqual(list(a), list(b))
        for n in a:
            if n.split(".")[-2] in G.NORMS and n.startswith("blk."):   # two tiny w can share the 1 + w the engine computes
                one = [widen(x[n][2]) + np.float32(1) for x in (a, b)]
                self.assertEqual(one[0].tobytes(), one[1].tobytes(), n)
            else:
                self.assertEqual(a[n], b[n], n)

    def test_the_pack_is_the_releases(self):
        (ma, a), (mb, b) = tensors(self.d / "gguf.basalt"), tensors(self.d / "rel.basalt")
        self.same_tensors(a, b)
        ka, kb = ma["gguf_kv"], mb["gguf_kv"]
        self.assertEqual(ka["general.sampling.top_k"], 64)
        self.assertEqual({k: ka.get(k) for k in kb}, kb)

    def test_an_nvfp4_embedding_is_the_ggufs(self):
        bare, gguf, out = self.d / "bare", self.d / "e.gguf", self.d / "e.basalt"
        shutil.copytree(self.d / "rel", bare)
        T.write_safetensors(bare / "model-00001-of-00001.safetensors",     # a release without the embedding
                            {k: v for k, v in self.rel.tens.items() if not k.startswith(T.TEXT + "embed_tokens")})
        model_gguf(self.rel, self.d / "rel", gguf, "nvfp4 embedding")
        src = ("--gguf", gguf, "--checkpoint", bare, "--drafter", self.d / "d.gguf")
        for r in (run(*src, "--out", out), run("--verify", out, *src)):
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.same_tensors(tensors(out)[1], tensors(self.d / "rel.basalt")[1])

    def test_verify(self):
        r = run("--verify", self.d / "gguf.basalt", *self.src)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_the_drafter_is_optional_and_may_be_its_release(self):
        _, want = tensors(self.d / "gguf.basalt")
        for i, extra in enumerate(((), ("--drafter", self.d / "draft"))):
            out = self.d / f"o{i}.basalt"
            src = (*self.src[:4], *extra)
            for r in (run(*src, "--out", out), run("--verify", out, *src)):
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            _, got = tensors(out)
            self.assertEqual(got, {n: t for n, t in want.items() if extra or not n.startswith("dflash.")})

    def test_refusals(self):
        for change, text in (("embedding", "embedding was changed"), ("max scale", "embedding was changed"),
                             ("zero codes", "embedding was changed"), *((c, "not finite") for c in BAD_SCALES),
                             ("norm", "not BF16"), ("extra", "blk.0.unknown.weight")):
            model_gguf(self.rel, self.d / "rel", self.d / "x.gguf", change)
            r = run("--gguf", self.d / "x.gguf", "--checkpoint", self.d / "rel", "--out", self.d / "x.basalt")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(text, r.stdout + r.stderr)
            self.assertFalse((self.d / "x.basalt").exists())

    def test_reference_q8_rounding(self):
        gguf = self.d / "reference.gguf"
        model_gguf(self.rel, self.d / "rel", gguf, "reference")
        r = run("--gguf", gguf, "--checkpoint", self.d / "rel", "--out", self.d / "reference.basalt")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_nonfinite_release_embedding(self):
        bad = self.d / "bad"
        shutil.copytree(self.d / "rel", bad)
        tens = dict(self.rel.tens)
        name = T.TEXT + "embed_tokens.weight_scale"
        dtype, shape, raw = tens[name]
        tens[name] = (dtype, shape, b"\x7f" + raw[1:])
        T.write_safetensors(bad / "model-00001-of-00001.safetensors", tens)
        r = run(*self.src[:3], bad, "--out", self.d / "bad.basalt")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not finite", r.stderr)

    def test_a_glimmer_gguf_alone_is_refused(self):
        r = run("--gguf", self.d / "m.gguf", "--no-vision", "--out", self.d / "y.basalt")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("needs --checkpoint", r.stderr)


if __name__ == "__main__":
    unittest.main()
