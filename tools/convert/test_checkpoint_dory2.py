"""Dory 2.0 checkpoints (checkpoint_dory2.py) through convert.py: names, dtypes, shapes, bytes, metadata, refusals.
The tensor table below is written out by hand; schema() is not used to build it."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checkpoint_dory2 as D  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import bf16, needs_regex, write_safetensors  # noqa: E402

# three blocks (input, recurrent, output), each with a linear_attention, a full_attention and an mlp layer
CFG = {
    "model_type": "dory2", "hidden_act": "relu2", "tie_word_embeddings": False,
    "vocab_size": 32, "hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 9,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4, "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "layer_types": ["linear_attention", "full_attention", "mlp"] * 3,
    "n_input_layers": 3, "n_recurrent_layers": 3, "n_output_layers": 3,
    "linear_num_key_heads": 2, "linear_key_head_dim": 4, "linear_num_value_heads": 4, "linear_value_head_dim": 4,
    "linear_num_householder": 2, "linear_conv_kernel_dim": 4,
    "loop_conditioning_hidden_size": 8, "loop_adapter_rank": 2, "loop_input_mixing": True,
}
# (checkpoint suffix, pack suffix, pack dtype, checkpoint shape, pack shape or None for the same)
KIND = {
    "linear_attention": [
        ("q_proj.weight", "gdp_q.weight", "BF16", (8, 16), None),
        ("k_proj.weight", "gdp_k.weight", "BF16", (16, 16), None),
        ("v_proj.weight", "gdp_v.weight", "BF16", (32, 16), None),
        ("z_proj.weight", "gdp_z.weight", "BF16", (16, 16), None),
        ("a_proj.weight", "gdp_a.weight", "BF16", (4, 16), None),
        ("b_proj.weight", "gdp_b.weight", "BF16", (8, 16), None),
        ("out_proj.weight", "gdp_out.weight", "BF16", (16, 16), None),
        ("conv1d.weight", "gdp_conv.weight", "F32", (56, 1, 4), (56, 4)),
        ("A_log", "gdp_a_log", "F32", (4,), None),
        ("dt_bias", "gdp_dt", "F32", (4,), None),
        ("norm.weight", "gdp_norm.weight", "F32", (16,), None),
    ],
    "full_attention": [
        ("q_proj.weight", "attn_q.weight", "BF16", (16, 16), None),
        ("k_proj.weight", "attn_k.weight", "BF16", (8, 16), None),
        ("v_proj.weight", "attn_v.weight", "BF16", (8, 16), None),
        ("o_proj.weight", "attn_output.weight", "BF16", (16, 16), None),
    ],
    "mlp": [
        ("up_proj.weight", "ffn_up.weight", "BF16", (24, 16), None),
        ("down_proj.weight", "ffn_down.weight", "BF16", (16, 24), None),
    ],
}
# loop conditioning, layers 3 and up (the recurrent and output blocks)
COND = [
    ("loop_conditioning.gamma_head.weight", "cond_gamma.weight", "BF16", (16, 8), None),
    ("loop_conditioning.gamma_head.bias", "cond_gamma.bias", "F32", (16,), None),
    ("loop_conditioning.beta_head.weight", "cond_beta.weight", "BF16", (16, 8), None),
    ("loop_conditioning.beta_head.bias", "cond_beta.bias", "F32", (16,), None),
    ("loop_conditioning.gate_head.weight", "cond_gate.weight", "BF16", (16, 8), None),
    ("loop_conditioning.gate_head.bias", "cond_gate.bias", "F32", (16,), None),
    ("loop_conditioning.adapter_gate.weight", "cond_adapter_gate.weight", "BF16", (2, 8), None),
    ("loop_conditioning.adapter_gate.bias", "cond_adapter_gate.bias", "F32", (2,), None),
    ("loop_conditioning.up_proj.weight", "adapter_up.weight", "BF16", (16, 2), None),
    ("loop_conditioning.down_proj.weight", "adapter_down.weight", "BF16", (2, 16), None),
]
GLOBAL = [
    ("model.embed_tokens.weight", "token_embd.weight", "BF16", (32, 16), None),
    ("lm_head.weight", "output.weight", "BF16", (32, 16), None),
    ("model.norm_f.weight", "output_norm.weight", "F32", (16,), None),
    ("model.loop_conditioner.mlp.0.weight", "cond_mlp_0.weight", "BF16", (8, 16), None),
    ("model.loop_conditioner.mlp.0.bias", "cond_mlp_0.bias", "F32", (8,), None),
    ("model.loop_conditioner.mlp.2.weight", "cond_mlp_2.weight", "BF16", (8, 8), None),
    ("model.loop_conditioner.mlp.2.bias", "cond_mlp_2.bias", "F32", (8,), None),
    ("model.loop_seam.entry_gamma.weight", "loop_entry_gamma.weight", "BF16", (16, 8), None),
    ("model.loop_seam.entry_gamma.bias", "loop_entry_gamma.bias", "F32", (16,), None),
    ("model.loop_seam.entry_beta.weight", "loop_entry_beta.weight", "BF16", (16, 8), None),
    ("model.loop_seam.entry_beta.bias", "loop_entry_beta.bias", "F32", (16,), None),
    ("model.loop_seam.exit_gate.weight", "loop_exit_gate.weight", "BF16", (16, 8), None),
    ("model.loop_seam.exit_gate.bias", "loop_exit_gate.bias", "F32", (16,), None),
    ("model.loop_seam.input_mix.weight", "loop_input_mix.weight", "BF16", (16, 8), None),
    ("model.loop_seam.input_mix.bias", "loop_input_mix.bias", "F32", (16,), None),
    ("model.loop_seam.entry_norm.weight", "loop_entry_norm.weight", "F32", (16,), None),
    ("model.state_update.proj.weight", "state_update.weight", "BF16", (16, 16), None),
    ("model.state_update.proj.bias", "state_update.bias", "F32", (16,), None),
    ("model.state_update.base_alpha_raw", "state_alpha", "F32", (16,), None),
]


def table(types):
    """(checkpoint name, pack name, pack dtype, checkpoint shape, pack shape) in checkpoint order."""
    rows = list(GLOBAL[:3])                  # embedding, head, final norm come first
    for p, kind in enumerate(types):
        b, m = f"blk.{p}.", f"model.layers.{p}."
        rows.append((m + "norm.weight", b + "norm.weight", "F32", (16,), None))
        rows += [(m + "mixer." + h, b + k, dt, s, ps) for h, k, dt, s, ps in KIND[kind]]
        if p >= 3:
            rows += [(m + h, b + k, dt, s, ps) for h, k, dt, s, ps in COND]
    return rows + GLOBAL[3:]


def make_rows(rng):
    """table rows with random BF16 codes: the checkpoint's bits and the pack's expected bytes."""
    out = []
    for hf, pk, dt, shape, pshape in table(CFG["layer_types"]):
        x = (rng.standard_normal(shape) * 0.5).astype(np.float32)
        codes = bf16((x.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32))
        c = codes.reshape(pshape or shape)
        exp = c.astype("<u2").tobytes() if dt == "BF16" else (c.astype("<u4") << 16).astype("<u4").tobytes()
        out.append((hf, pk, dt, tuple(shape), pshape, codes, exp))
    return out


def ck_tensors(rows):
    return {hf: ("BF16", shape, codes.tobytes()) for hf, _, _, shape, _, codes, _ in rows}


def write_ck(d: Path, cfg: dict, tensors: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg))
    write_safetensors(d / "model-00001-of-00001.safetensors", tensors)
    tj = {"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]},
          "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
              {"type": "Split", "pattern": {"Regex": D.DORY2_SPLIT}}, {"type": "ByteLevel"}]},
          "added_tokens": [{"id": 4, "content": "<|end|>", "special": True},
                           {"id": 5, "content": "<|bos|>", "special": True}]}
    (d / "tokenizer.json").write_text(json.dumps(tj))
    (d / "tokenizer_config.json").write_text(json.dumps(
        {"eos_token": "<|end|>", "bos_token": "<|bos|>", "pad_token": "<|end|>"}))
    (d / "generation_config.json").write_text(json.dumps({"bos_token_id": 5}))
    (d / "chat_template.jinja").write_text("{{ x }}")


def run_convert(ck: Path, out: Path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(ck), "--out", str(out),
                           "--workers", "2"], capture_output=True, text=True, env=env)


class Dory2ConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        cls.rows = make_rows(np.random.default_rng(3))
        write_ck(t / "ck", CFG, ck_tensors(cls.rows))
        cls.out = t / "x.basalt"
        r = run_convert(t / "ck", cls.out)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        mf = ModelFile(str(cls.out))
        cls.meta = json.loads(mf.read("meta"))
        cls.gguf = mf.read("gguf")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @needs_regex
    def test_tensors_bit_exact(self):
        T = self.meta["tensors"]
        self.assertEqual(list(T), [pk for _, pk, *_ in self.rows])
        for hf, pk, dt, shape, pshape, _, exp in self.rows:
            with self.subTest(tensor=pk):
                t = T[pk]
                ps = list(pshape or shape)
                self.assertEqual(t["type"], dt)
                self.assertEqual(t["type_id"], D.TYPE_ID[dt])
                self.assertEqual(t["shape"], list(reversed(ps)))
                self.assertEqual(t["bytes"], len(exp))
                self.assertEqual(self.gguf[t["offset"]:t["offset"] + t["bytes"]], exp)

    @needs_regex
    def test_metadata(self):
        kv = self.meta["gguf_kv"]
        self.assertEqual(self.meta["arch"], "dory2")
        self.assertEqual(kv["general.architecture"], "dory2")
        self.assertEqual(self.meta["geometry"], CFG)
        self.assertEqual(kv["dory2.block_count"], 9)
        self.assertEqual(kv["dory2.context_length"], 64)
        self.assertEqual(kv["dory2.embedding_length"], 16)
        self.assertEqual(kv["dory2.feed_forward_length"], 24)
        self.assertEqual(kv["dory2.attention.head_count"], 4)
        self.assertEqual(kv["dory2.attention.head_count_kv"], 2)
        self.assertEqual(kv["dory2.attention.key_length"], 4)
        self.assertAlmostEqual(kv["dory2.attention.layer_norm_rms_epsilon"], 1e-6, delta=1e-12)
        self.assertEqual(kv["tokenizer.ggml.pre"], "dory2")
        self.assertEqual(kv["tokenizer.ggml.eos_token_id"], 4)
        self.assertEqual(kv["tokenizer.ggml.bos_token_id"], 5)
        self.assertEqual(len(kv["tokenizer.ggml.tokens"]), 32)


class Dory2RefusalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.rows = make_rows(np.random.default_rng(5))
        cls.base = ck_tensors(cls.rows)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def refuse(self, want, cfg=None, drop=(), add=None, change=None):
        conf = dict(CFG, **(cfg or {}))
        tensors = {k: v for k, v in self.base.items() if k not in drop}
        tensors.update(add or {})
        tensors.update(change or {})
        d = Path(self.tmp.name) / "ck"
        if d.exists():
            for f in d.iterdir():
                f.unlink()
        write_ck(d, conf, tensors)
        r = run_convert(d, Path(self.tmp.name) / "x.basalt")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(want, r.stdout + r.stderr)

    def test_refusals(self):
        L = CFG["layer_types"]
        zeros = ("F32", (16,), np.zeros(16, "<f4").tobytes())
        cases = {
            "per_tensor_quantization": (dict(cfg={"per_tensor_quantization": "fp8"}),
                                        "per_tensor_quantization: only BF16"),
            "hidden_act": (dict(cfg={"hidden_act": "silu"}), "hidden_act 'silu', expected 'relu2'"),
            "tied head": (dict(cfg={"tie_word_embeddings": True}), "tie_word_embeddings"),
            "no input mixing": (dict(cfg={"loop_input_mixing": False}), "loop_input_mixing"),
            "layer_types length": (dict(cfg={"layer_types": L[:8]}),
                                   "layer_types has 8 entries, num_hidden_layers is 9"),
            "unknown layer type": (dict(cfg={"layer_types": ["sliding_attention"] + L[1:]}),
                                   "layer_types 'sliding_attention' is not one of"),
            "block counts": (dict(cfg={"n_input_layers": 4}),
                             "input + recurrent + output layers is 10, num_hidden_layers is 9"),
            "heads not divisible": (dict(cfg={"linear_num_value_heads": 3}),
                                    "linear_num_value_heads is not divisible"),
            "missing conditioning tensor": (dict(drop=["model.layers.4.loop_conditioning.gamma_head.weight"]),
                                            "missing tensor model.layers.4.loop_conditioning.gamma_head.weight"),
            "missing layer conditioning": (dict(drop=[k for k in self.base if k.startswith("model.layers.7.loop_conditioning.")]),
                                           "missing tensor model.layers.7.loop_conditioning."),
            "unexpected tensor": (dict(add={"model.layers.0.mixer.extra.weight": ("BF16", (2, 2), bf16(np.zeros((2, 2), np.float32)).tobytes())}),
                                  "unexpected tensor model.layers.0.mixer.extra.weight"),
            "wrong shape": (dict(change={"model.layers.1.mixer.o_proj.weight": ("BF16", (8, 32), self.base["model.layers.1.mixer.o_proj.weight"][2])}),
                            "model.layers.1.mixer.o_proj.weight: shape [8, 32], expected [16, 16]"),
            "wrong dtype": (dict(change={"model.norm_f.weight": zeros}), "model.norm_f.weight: dtype F32, expected BF16"),
            "matrix bytes short": (dict(change={"model.layers.1.mixer.o_proj.weight": ("BF16", (16, 16), self.base["model.layers.1.mixer.o_proj.weight"][2][:-2])}),
                                   "model.layers.1.mixer.o_proj.weight has 510 bytes, its shape [16, 16] and BF16 need 512"),
            "matrix bytes long": (dict(change={"model.layers.1.mixer.o_proj.weight": ("BF16", (16, 16), self.base["model.layers.1.mixer.o_proj.weight"][2] + b"\0\0")}),
                                  "model.layers.1.mixer.o_proj.weight has 514 bytes"),
            "float layer count": (dict(cfg={"num_hidden_layers": 9.0}), "config.json:"),
            "zero key heads": (dict(cfg={"linear_num_key_heads": 0}), "config.json:"),
        }
        for name, (kw, want) in cases.items():
            with self.subTest(refusal=name):
                self.refuse(want, **kw)

    def test_malformed_files(self):
        d = Path(self.tmp.name) / "ck"
        for f in d.glob("*") if d.exists() else []:
            f.unlink()
        write_ck(d, CFG, self.base)
        p = next(d.glob("*.safetensors"))
        raw = p.read_bytes()
        n = struct.unpack("<Q", raw[:8])[0]
        head = json.loads(raw[8:8 + n])
        del head["model.norm_f.weight"]["dtype"]
        hb = json.dumps(head).encode()
        hb += b" " * (n - len(hb))
        p.write_bytes(struct.pack("<Q", n) + hb + raw[8 + n:])
        r = run_convert(d, Path(self.tmp.name) / "x.basalt")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("model.norm_f.weight has a bad header entry", r.stdout + r.stderr)
        self.assertNotIn("Traceback", r.stderr)


# mixed release: width 128, so NVFP4 (n_in a multiple of 64) and MXFP8 (of 128) both fit
MCFG = dict(CFG, hidden_size=128, intermediate_size=128, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
            linear_key_head_dim=32, linear_value_head_dim=32, loop_conditioning_hidden_size=64)
PQ = {"version": 1, "activations": "bfloat16", "allocation": "alloc.json"}
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])


def e4m3(b):
    """Independent E4M3 decoder: uint8 codes -> float64 (no NaN codes are generated)."""
    b = np.asarray(b, np.uint8).astype(np.int64)
    e, m = (b >> 3) & 15, b & 7
    v = np.where(e == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * 2.0 ** (e - 7.0))
    return np.where(b & 0x80, -v, v)


def e2m1(n):
    n = np.asarray(n, np.int64)
    return np.where(n & 8, -1.0, 1.0) * E2M1[n & 7]


def pack_nvfp4(buf, out, n_in):
    """Pack type 40 blocks decoded by the header's layout: value 16s+j low nibble of qs[8s+j], 16s+j+8 high."""
    blk = np.frombuffer(buf, np.uint8).reshape(out, n_in // 64, 36)
    d, qs = e4m3(blk[..., :4]), blk[..., 4:]
    v = np.zeros((out, n_in // 64, 64))
    for s in range(4):
        for j in range(8):
            q = qs[..., 8 * s + j].astype(np.int64)
            v[..., 16 * s + j] = e2m1(q & 15) * d[..., s]
            v[..., 16 * s + j + 8] = e2m1(q >> 4) * d[..., s]
    return v.reshape(out, n_in)


def pack_mxfp8(buf, out, n_in):
    blk = np.frombuffer(buf, np.uint8).reshape(out, n_in // 128, 132)
    d = 2.0 ** (blk[..., :4].astype(np.float64) - 127)
    return (e4m3(blk[..., 4:]).reshape(out, n_in // 128, 4, 32) * d[..., None]).reshape(out, n_in)


def ck_nvfp4(w, s, s2, out, n_in):
    """Checkpoint NVFP4: byte b holds values 2b (low nibble) and 2b+1 (high)."""
    w = np.frombuffer(w, np.uint8).reshape(out, n_in // 2).astype(np.int64)
    codes = np.empty((out, n_in))
    codes[:, 0::2], codes[:, 1::2] = e2m1(w & 15), e2m1(w >> 4)
    sc = np.repeat(e4m3(np.frombuffer(s, np.uint8).reshape(out, n_in // 16)), 16, axis=1)
    return codes * sc * float(np.frombuffer(s2, "<f4")[0])


def ck_mxfp8(w, s, out, n_in):
    e = np.repeat(np.frombuffer(s, np.uint8).reshape(out, n_in // 32).astype(np.float64) - 127, 32, axis=1)
    return e4m3(np.frombuffer(w, np.uint8).reshape(out, n_in)) * 2.0 ** e


def pick(hf, shape):
    """The format this test gives a matrix: NVFP4 by default; BF16 for the embedding, a_proj, the adapter's up
    projection (n_in 2), and non-matrices; MXFP8 for lm_head, the FFN up projection and the state update."""
    if not hf.endswith(".weight") or len(shape) != 2:
        return "BF16"
    if hf == "model.embed_tokens.weight" or hf.endswith("mixer.a_proj.weight") or hf.endswith("loop_conditioning.up_proj.weight"):
        return "BF16"
    if hf in ("lm_head.weight", "model.state_update.proj.weight") or hf.endswith("mixer.up_proj.weight"):
        return "MXFP8"
    return "NVFP4"


def mixed_checkpoint(rng):
    """(safetensors tensors, formats) of the mixed checkpoint: every weight in its format, bytes random but valid."""
    ck, formats = {}, {}
    for hf, _, _, shape, _ in D.schema(MCFG):
        f = pick(hf, shape)
        formats[hf] = f   # the release names its vectors too
        out, n = shape if len(shape) == 2 else (0, 0)
        if f == "NVFP4":
            ck[hf] = ("U8", (out, n // 2), rng.integers(0, 256, (out, n // 2), dtype=np.uint8).tobytes())
            ck[hf + "_scale"] = ("F8_E4M3", (out, n // 16), rng.integers(0, 0x7F, (out, n // 16), dtype=np.uint8).tobytes())
            ck[hf + "_scale_2"] = ("F32", (), np.array(rng.uniform(0.01, 2.0), "<f4").tobytes())
        elif f == "MXFP8":
            c = rng.integers(0, 256, (out, n), dtype=np.uint8)
            c[(c & 0x7F) == 0x7F] = 0x7E
            ck[hf] = ("F8_E4M3", (out, n), c.tobytes())
            ck[hf + "_scale"] = ("U8", (out, n // 32), rng.integers(120, 134, (out, n // 32), dtype=np.uint8).tobytes())
        else:
            x = (rng.standard_normal(shape) * 0.5).astype(np.float32)
            ck[hf] = ("BF16", tuple(shape), bf16((x.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)).tobytes())
    return ck, formats


class Dory2MixedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        cls.ck, cls.formats = mixed_checkpoint(np.random.default_rng(7))
        write_ck(t / "ck", MCFG | {"per_tensor_quantization": PQ}, cls.ck)
        (t / "ck" / "alloc.json").write_text(json.dumps({"formats": cls.formats}))
        cls.out = t / "x.basalt"
        r = run_convert(t / "ck", cls.out)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        mf = ModelFile(str(cls.out))
        cls.meta = json.loads(mf.read("meta"))
        cls.gguf = mf.read("gguf")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @needs_regex
    def test_mixed_pack_exact(self):
        T, G, names = self.meta["tensors"], self.gguf, []
        for hf, pk, *_ in D.schema(MCFG):
            names.append(pk)
            if self.formats.get(hf) == "NVFP4":
                names.append(pk[:-len(".weight")] + ".scale")
        self.assertEqual(list(T), names)
        self.assertEqual(self.meta["geometry"], dict(MCFG, per_tensor_quantization=True))
        self.assertEqual(self.meta["checkpoint"]["allocation"], "alloc.json")
        for hf, pk, dt, shape, _ in D.schema(MCFG):
            f = self.formats.get(hf, "BF16")
            t = T[pk]
            with self.subTest(tensor=pk, fmt=f):
                buf = G[t["offset"]:t["offset"] + t["bytes"]]
                if f == "NVFP4":
                    out, n = shape
                    self.assertEqual((t["type"], t["type_id"], t["shape"]), ("NVFP4", 40, [n, out]))
                    s = T[pk[:-len(".weight")] + ".scale"]
                    self.assertEqual((s["type"], s["shape"], s["bytes"]), ("F32", [1], 4))
                    s2 = self.ck[hf + "_scale_2"][2]
                    self.assertEqual(G[s["offset"]:s["offset"] + 4], s2)
                    got = pack_nvfp4(buf, out, n) * float(np.frombuffer(s2, "<f4")[0])
                    want = ck_nvfp4(self.ck[hf][2], self.ck[hf + "_scale"][2], s2, out, n)
                    np.testing.assert_array_equal(got, want)
                elif f == "MXFP8":
                    out, n = shape
                    self.assertEqual((t["type"], t["type_id"], t["shape"]), ("MXFP8", 46, [n, out]))
                    got = pack_mxfp8(buf, out, n)
                    want = ck_mxfp8(self.ck[hf][2], self.ck[hf + "_scale"][2], out, n)
                    np.testing.assert_array_equal(got, want)
                else:
                    raw = self.ck[hf][2]
                    exp = raw if dt == "BF16" else (np.frombuffer(raw, "<u2").astype("<u4") << 16).astype("<u4").tobytes()
                    self.assertEqual(t["type"], dt)
                    self.assertEqual(buf, exp)


class Dory2MixedRefusalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ck, cls.formats = mixed_checkpoint(np.random.default_rng(9))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def refuse(self, want, ck=None, drop=(), formats=None, drop_fmt=(), pq=None, alloc=None, cfg=None):
        tensors = {k: v for k, v in self.ck.items() if k not in drop}
        tensors.update(ck or {})
        fm = dict(self.formats, **(formats or {}))
        for k in drop_fmt:
            fm.pop(k)
        d = Path(self.tmp.name) / "ck"
        if d.exists():
            for f in d.iterdir():
                f.unlink()
        name = alloc or PQ["allocation"]
        write_ck(d, dict(MCFG, per_tensor_quantization=pq or dict(PQ, allocation=name), **(cfg or {})), tensors)
        if name == PQ["allocation"]:
            (d / name).write_text(json.dumps({"formats": fm}))
        r = run_convert(d, Path(self.tmp.name) / "x.basalt")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(want, r.stdout + r.stderr)

    def test_refusals(self):
        Q = "model.layers.0.mixer.q_proj.weight"
        O = "model.layers.1.mixer.o_proj.weight"
        cases = {
            "version": (dict(pq=dict(PQ, version=2)), "per_tensor_quantization version 2, expected 1"),
            "activations": (dict(pq=dict(PQ, activations="float16")), "activations 'float16', expected 'bfloat16'"),
            "allocation path": (dict(alloc="../alloc.json"), "allocation must be a plain file name"),
            "allocation missing": (dict(alloc="gone.json"), "gone.json not found"),
            "matrix not named": (dict(drop_fmt=[Q]), f"{Q}: not named by the allocation"),
            "unknown format": (dict(formats={Q: "FP4X"}), "unknown format 'FP4X'"),
            "embedding not BF16": (dict(formats={"model.embed_tokens.weight": "NVFP4"}),
                                   "model.embed_tokens.weight: format NVFP4, expected BF16"),
            "NVFP4 n_in": (dict(formats={"model.layers.3.loop_conditioning.up_proj.weight": "NVFP4"}),
                           "n_in 2 is not a multiple of 64 (NVFP4)"),
            "MXFP8 n_in": (dict(formats={O: "MXFP8"}), f"{O}: n_in 64 is not a multiple of 128 (MXFP8)"),
            "scale sign": (dict(ck={Q + "_scale": ("F8_E4M3", (64, 8), b"\x80" * 512)}),
                           f"{Q}_scale: a scale with its sign bit set"),
            "scale NaN": (dict(ck={Q + "_scale": ("F8_E4M3", (64, 8), b"\x7f" * 512)}), f"{Q}_scale: a NaN scale"),
            "weight dtype": (dict(ck={Q: ("BF16", (64, 64), bytes(8192))}), f"{Q}: dtype BF16, expected U8"),
            "scale shape": (dict(ck={Q + "_scale": ("F8_E4M3", (64, 4), bytes(256))}),
                            f"{Q}_scale: shape [64, 4], expected [64, 8]"),
            "missing scale": (dict(drop=[Q + "_scale"]), f"missing tensor {Q}_scale"),
            "extra scale": (dict(ck={"model.layers.0.mixer.a_proj.weight_scale": ("U8", (4, 8), bytes(32))}),
                            "unexpected tensor model.layers.0.mixer.a_proj.weight_scale"),
            "scale_2 not finite": (dict(ck={Q + "_scale_2": ("F32", (), np.array(np.nan, "<f4").tobytes())}),
                                   f"{Q}_scale_2 has a non-finite value"),
            "packed vector": (dict(formats={"model.layers.0.mixer.A_log": "NVFP4"}),
                              "model.layers.0.mixer.A_log: format 'NVFP4', only matrices are packed"),
            "allocation names an unknown tensor": (dict(formats={"model.layers.0.mixer.foo.weight": "BF16"}),
                                              "allocation names model.layers.0.mixer.foo.weight"),
        }
        for name, (kw, want) in cases.items():
            with self.subTest(refusal=name):
                self.refuse(want, **kw)
