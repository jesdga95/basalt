"""Tests for checkpoint_flint.py on a tiny synthetic GGUF. The expected values come from a decoder written here from
the formats' description, not from the converter's helpers.

    python3 -m pytest tools/convert/test_checkpoint_flint.py"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_flint as F  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402

H, VOCAB, HEADS, KV, HD, FF, NE, FFE, FFS, LAYERS, DENSE = 128, 128, 4, 2, 64, 256, 3, 64, 128, 4, 2
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def ue4m3(b: np.ndarray) -> np.ndarray:
    e, m = (b >> 3).astype(int), (b & 7).astype(float)
    return np.where(e == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * 2.0 ** (e - 7.0))


def decode_blocks(raw: bytes, rows: int, K: int) -> np.ndarray:
    """ggml NVFP4: per 64 values 4 UE4M3 scales, then qs[32]; qs[8s + j] holds value 16s + j low, 16s + j + 8 high."""
    b = np.frombuffer(raw, np.uint8).reshape(rows, K // 64, 36)
    out = np.empty((rows, K // 64, 64))
    for s in range(4):
        for j in range(8):
            q = b[..., 4 + 8 * s + j]
            out[..., 16 * s + j] = E2M1[q & 15] * ue4m3(b[..., s])
            out[..., 16 * s + j + 8] = E2M1[q >> 4] * ue4m3(b[..., s])
    return out.reshape(rows, K)


def decode_planes(raw: bytes, rows: int, K: int) -> np.ndarray:
    """Codes [rows][K/2] (value 2b low, 2b + 1 high), then 512-byte scale tiles of 128 rows x 4 groups of 16 values."""
    b = np.frombuffer(raw, np.uint8)
    codes = b[:rows * K // 2].reshape(rows, K // 2)
    values = np.empty((rows, K))
    values[:, 0::2] = E2M1[codes & 15]
    values[:, 1::2] = E2M1[codes >> 4]
    scales = b[rows * K // 2:]
    r, g = np.meshgrid(np.arange(rows), np.arange(K // 16), indexing="ij")
    at = ((r // 128) * (K // 64) + g // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + g % 4
    return values * np.repeat(ue4m3(scales[at]), 16, axis=1)



class Fixture:
    def __init__(self, d: Path, drop: str | None = None, extra: str | None = None):
        rng = np.random.default_rng(11)
        self.raw, self.ne = {}, {}
        w = GGUFWriter()
        tokens = [chr(0x100 + i) for i in range(VOCAB)]
        for k, v, t in (("general.architecture", "flint", "string"), ("general.name", "Tiny", "string"),
                        ("general.license", "apache-2.0", "string"), ("general.tensor_extra.name", ["x"], "array:string"),
                        ("flint.block_count", LAYERS, "u32"), ("flint.leading_dense_block_count", DENSE, "u32"),
                        ("flint.embedding_length", H, "u32"), ("flint.feed_forward_length", FF, "u32"),
                        ("flint.expert_count", NE, "u32"), ("flint.expert_feed_forward_length", FFE, "u32"),
                        ("flint.expert_shared_feed_forward_length", FFS, "u32"),
                        ("flint.attention.head_count", HEADS, "u32"), ("flint.attention.head_count_kv", KV, "u32"),
                        ("flint.attention.key_length", HD, "u32"),
                        ("flint.attention.sliding_window_pattern", [False, True], "array:bool"),
                        ("tokenizer.ggml.model", "gpt2", "string"), ("tokenizer.ggml.pre", "flint", "string"),
                        ("tokenizer.ggml.tokens", tokens, "array:string"),
                        ("tokenizer.ggml.token_type", [1] * VOCAB, "array:i32"),
                        ("tokenizer.ggml.merges", [tokens[0] + " " + tokens[1]], "array:string"),
                        ("tokenizer.chat_template", "{{ x }}", "string")):
            w.add(k, v, t)

        def add(name, type_name, ne, data):
            self.raw[name], self.ne[name] = data, ne
            if name != drop:
                w.add_raw(name, ne, type_name, data)

        def f32(name, ne):
            add(name, "F32", ne, (rng.random(int(np.prod(ne)), np.float32) + 0.5).astype("<f4").tobytes())

        def nvfp4(name, ne, scale_n=1):
            n = int(np.prod(ne)) // 64
            b = rng.integers(0, 256, (n, 36), np.uint8)
            b[:, :4] &= 0x7F
            add(name, "NVFP4", ne, b.tobytes())
            f32(name[:-len(".weight")] + ".scale", [scale_n])

        q8 = np.empty((VOCAB * H // 32, 34), np.uint8)
        q8[:, :2] = np.frombuffer(rng.random(len(q8)).astype("<f2").tobytes(), np.uint8).reshape(-1, 2)
        q8[:, 2:] = rng.integers(0, 256, (len(q8), 32), np.uint8)
        add("token_embd.weight", "Q8_0", [H, VOCAB], q8.tobytes())
        nvfp4("output.weight", [H, VOCAB])
        f32("output_norm.weight", [H])
        for l in range(LAYERS):
            b = f"blk.{l}."
            for n, ne in (("attn_norm", [H]), ("attn_q_norm", [HD]), ("attn_k_norm", [HD]), ("attn_sinks", [HEADS]),
                          ("ffn_norm", [H])):
                f32(f"{b}{n}.weight", ne)
            nvfp4(b + "attn_q.weight", [H, HEADS * HD])
            nvfp4(b + "attn_k.weight", [H, KV * HD])
            nvfp4(b + "attn_v.weight", [H, KV * HD])
            nvfp4(b + "attn_output.weight", [HEADS * HD, H])
            moe = l >= DENSE
            sfx, ff = ("_shexp", FFS) if moe else ("", FF)
            nvfp4(f"{b}ffn_gate{sfx}.weight", [H, ff])
            nvfp4(f"{b}ffn_up{sfx}.weight", [H, ff])
            nvfp4(f"{b}ffn_down{sfx}.weight", [ff, H])
            if moe:
                f32(b + "ffn_gate_inp.weight", [H, NE])
                nvfp4(b + "ffn_gate_exps.weight", [H, FFE, NE], NE)
                nvfp4(b + "ffn_up_exps.weight", [H, FFE, NE], NE)
                nvfp4(b + "ffn_down_exps.weight", [FFE, H, NE], NE)
        if extra:
            f32(extra, [H])
        self.gguf = d / "tiny.gguf"
        w.write(self.gguf)
        self.emb = np.random.default_rng(4).integers(0, 0x7F00, VOCAB * H, np.uint16).astype("<u2").tobytes()
        self.embedding = d / "e.safetensors"
        write_safetensors(self.embedding, {"model.embed_tokens.weight": ("BF16", (VOCAB, H), self.emb)})


def section(path: Path, name: str) -> bytes:
    return ModelFile(str(path)).read(name)


class FlintTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)

    def test_plane_codes(self):
        rows, K = 256, 128
        b = np.random.default_rng(3).integers(0, 256, (rows, K // 64, 36), np.uint8)
        b[..., :4] &= 0x7F
        planes = b"".join(F.Plan._plane_chunks(b.reshape(-1), rows, K))
        self.assertEqual(len(planes), rows * K // 64 * 36)
        np.testing.assert_array_equal(decode_planes(planes, rows, K), decode_blocks(b.tobytes(), rows, K))

    def test_full_round(self):
        fx = Fixture(self.d)
        out = self.d / "tiny.basalt"
        F.convert(fx.gguf, fx.embedding, out)
        meta = json.loads(section(out, "meta"))
        self.assertEqual(meta["arch"], "flint")
        self.assertNotIn("general.tensor_extra.name", meta["gguf_kv"])
        self.assertEqual(meta["gguf_kv"]["flint.attention.sliding_window_pattern"], [False, True])
        self.assertEqual(meta["gguf_kv"]["tokenizer.chat_template"], "{{ x }}")
        self.assertEqual(json.loads(section(out, "tokenizer/tokenizer.json"))["pre"], "flint")
        self.assertEqual(len(json.loads(section(out, "tokenizer/tokenizer.json"))["pre_patterns"]), 3)

        tensors, data = meta["tensors"], section(out, "gguf")
        self.assertEqual(set(tensors), {n for n in fx.raw if "_exps." not in n})
        for name, t in tensors.items():
            got = data[t["offset"]:t["offset"] + t["bytes"]]
            self.assertEqual(t["shape"], fx.ne[name], name)
            if name == "token_embd.weight":
                self.assertEqual((t["type"], got), ("BF16", fx.emb))
            elif name.endswith(".weight") and name[:-7] + ".scale" in fx.raw:
                K, rows = t["shape"]
                self.assertEqual((t["type"], t["type_id"]), ("NVFP4_PLANES", 45))
                np.testing.assert_array_equal(decode_planes(got, rows, K), decode_blocks(fx.raw[name], rows, K))
            else:
                self.assertEqual((t["type"], got), ("F32", fx.raw[name]), name)

    def test_experts_and_tail_order(self):
        fx = Fixture(self.d)
        out = self.d / "tiny.basalt"
        F.convert(fx.gguf, fx.embedding, out)
        gu = FFE * H // 64 * 36
        dn = H * FFE // 64 * 36
        blob = 2 * gu + dn + 16
        lines = section(out, "experts.layout").decode().splitlines()
        self.assertEqual([x for x in lines if not x.startswith("#")],
                         [f"2 40 40 0 {blob}", f"3 40 40 {NE * blob} {blob}"])
        experts = section(out, "experts")
        self.assertEqual(len(experts), 2 * NE * blob)
        for i, l in enumerate((2, 3)):
            for e in range(NE):
                x = experts[(i * NE + e) * blob:][:blob]
                scales = []
                for role, at, rows, K in (("gate", 0, FFE, H), ("up", gu, FFE, H), ("down", 2 * gu, H, FFE)):
                    n = f"blk.{l}.ffn_{role}_exps."
                    size = rows * K // 64 * 36
                    np.testing.assert_array_equal(decode_blocks(x[at:at + size], rows, K),
                                                  decode_blocks(fx.raw[n + "weight"][e * size:(e + 1) * size], rows, K))
                    scales.append(np.frombuffer(fx.raw[n + "scale"], "<f4")[e])
                np.testing.assert_array_equal(np.frombuffer(x[-16:], "<f4"), np.array([scales[0], scales[1] / 1024, scales[2] * 1024, 0], "<f4"))

    def test_the_embedding_is_the_checkpoints(self):
        fx = Fixture(self.d)
        out = self.d / "tiny.basalt"
        F.convert(fx.gguf, fx.embedding, out)
        t = json.loads(section(out, "meta"))["tensors"]["token_embd.weight"]
        self.assertEqual(section(out, "gguf")[t["offset"]:t["offset"] + t["bytes"]], fx.emb)

    def test_missing_scale_is_an_error(self):
        for drop in ("blk.1.ffn_up.scale", "blk.3.ffn_up_exps.scale"):
            fx = Fixture(self.d, drop=drop)
            with self.assertRaisesRegex(S.ConvertError, drop):
                F.convert(fx.gguf, fx.embedding, self.d / "tiny.basalt")
            self.assertEqual(sorted(p.name for p in self.d.iterdir()), ["e.safetensors", "tiny.gguf"])

    def test_unknown_tensor_is_an_error(self):
        fx = Fixture(self.d, extra="blk.0.surprise.weight")
        with self.assertRaisesRegex(S.ConvertError, "surprise"):
            F.convert(fx.gguf, fx.embedding, self.d / "tiny.basalt")


if __name__ == "__main__":
    unittest.main()
