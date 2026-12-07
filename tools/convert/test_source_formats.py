"""Tests for source_formats.py: what a --source is, and GPTQ, AWQ and MLX checkpoints read back to BF16.

The quantized tensors are packed here the way the reference tools pack them (AutoGPTQ, AutoAWQ, mlx), written independently of
the readers under test, so a reader that agrees only with itself fails.

    python3 -m unittest discover -s tools/convert -p 'test_source_formats.py'"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint as C  # noqa: E402
import model_sections as S  # noqa: E402
import source_formats as F  # noqa: E402

RNG = np.random.default_rng(7)


def write_safetensors(path: Path, tensors: dict) -> None:
    """name -> (dtype, array), in the given order."""
    head, blobs, at = {}, [], 0
    for k, (dt, a) in tensors.items():
        raw = np.ascontiguousarray(a).tobytes()
        head[k] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [at, at + len(raw)]}
        blobs.append(raw)
        at += len(raw)
    hb = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))


def bf16_round(x: np.ndarray) -> np.ndarray:
    return C._round_bf16(x)


# ------------------------------------------------------------------ the reference packers
def gptq_pack(q: np.ndarray, z: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """AutoGPTQ: q [in, out] packed along the input, z [groups, out] packed along the output, both from bit 0, zeros minus one."""
    per = 32 // bits
    qw = np.zeros((q.shape[0] // per, q.shape[1]), np.uint32)
    for k in range(q.shape[0]):
        qw[k // per] |= q[k].astype(np.uint32) << np.uint32(bits * (k % per))
    zm = (z - 1).astype(np.uint32)
    qz = np.zeros((z.shape[0], z.shape[1] // per), np.uint32)
    for n in range(z.shape[1]):
        qz[:, n // per] |= zm[:, n] << np.uint32(bits * (n % per))
    return qw.view(np.int32), qz.view(np.int32)


def awq_pack(q: np.ndarray) -> np.ndarray:
    """AutoAWQ GEMM: q [rows, out] packed along the output, word j nibble i holding column 8 j + order[i]."""
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    w = np.zeros((q.shape[0], q.shape[1] // 8), np.uint32)
    for j in range(q.shape[1] // 8):
        for i in range(8):
            w[:, j] |= q[:, 8 * j + order[i]].astype(np.uint32) << np.uint32(4 * i)
    return w.view(np.int32)


def mlx_pack(q: np.ndarray, bits: int) -> np.ndarray:
    """mlx: each row's values one after another in a little-endian bit stream of uint32 words."""
    rows, n = q.shape
    out = np.zeros((rows, n * bits // 32), np.uint32)
    for r in range(rows):
        acc, nbits, w = 0, 0, 0
        for v in q[r]:
            acc |= int(v) << nbits
            nbits += bits
            while nbits >= 32:
                out[r, w] = acc & 0xFFFFFFFF
                acc >>= 32
                nbits -= 32
                w += 1
    return out


class Readers(unittest.TestCase):
    def test_gptq_with_act_order_and_both_zero_conventions(self):
        n_in, n_out, gs = 64, 32, 16
        for bits in (2, 4, 8):
            q = RNG.integers(0, 1 << bits, (n_in, n_out))
            z = RNG.integers(1, 1 << bits, (n_in // gs, n_out))
            s = RNG.uniform(0.01, 0.1, (n_in // gs, n_out)).astype(np.float16)
            g = RNG.permutation(np.repeat(np.arange(n_in // gs), gs)).astype(np.int32)       # act-order: groups out of order
            qw, qz = gptq_pack(q, z, bits)
            want = ((q - z[g]) * s.astype(np.float32)[g]).T
            got = F.gptq_rows(qw, qz, s, g, bits, gs, slice(0, n_out), True)
            np.testing.assert_array_equal(got, want.astype(np.float32))
            part = F.gptq_rows(qw, qz, s, g, bits, gs, slice(8, 16), True)
            np.testing.assert_array_equal(part, want[8:16].astype(np.float32))
            v2 = F.gptq_rows(qw, gptq_pack(q, z + 1, bits)[1], s, g, bits, gs, slice(0, n_out), False)    # gptq_v2 stores the zero itself
            np.testing.assert_array_equal(v2, want.astype(np.float32))
        with self.assertRaises(S.ConvertError):
            F.gptq_rows(qw, qz, s, g, 3, gs, slice(0, n_out), True)

    def test_awq_gemm_order(self):
        n_in, n_out, gs = 32, 16, 8
        q = RNG.integers(0, 16, (n_in, n_out))
        z = RNG.integers(0, 16, (n_in // gs, n_out))
        s = RNG.uniform(0.01, 0.1, (n_in // gs, n_out)).astype(np.float16)
        g = np.arange(n_in) // gs
        want = ((q - z[g]) * s.astype(np.float32)[g]).T
        np.testing.assert_array_equal(F.awq_rows(awq_pack(q), awq_pack(z), s, gs, slice(0, n_out)), want.astype(np.float32))
        np.testing.assert_array_equal(F.awq_rows(awq_pack(q), awq_pack(z), s, gs, slice(8, 16)), want[8:16].astype(np.float32))

    def test_mlx_bits_including_the_ones_that_cross_words(self):
        rows, n_in, gs = 6, 128, 64
        for bits in (2, 3, 4, 6, 8):
            q = RNG.integers(0, 1 << bits, (rows, n_in))
            sc = RNG.uniform(0.01, 0.1, (rows, n_in // gs)).astype(np.float16)
            bi = RNG.uniform(-0.5, 0.5, (rows, n_in // gs)).astype(np.float16)
            want = (q.reshape(rows, -1, gs) * sc.astype(np.float32)[..., None] + bi.astype(np.float32)[..., None]).reshape(rows, n_in)
            got = F.mlx_rows(mlx_pack(q, bits), sc, bi, slice(0, rows), gs, bits)
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)


class Checkpoints(unittest.TestCase):
    """A whole quantized checkpoint read back, and the result opened by the converter's own --checkpoint reader."""

    def roundtrip(self, kind, tensors, config, expect):
        with tempfile.TemporaryDirectory() as t:
            src, dst = Path(t) / "src", Path(t) / "bf16"
            src.mkdir()
            write_safetensors(src / "model.safetensors", tensors)
            (src / "config.json").write_text(json.dumps(config))
            (src / "tokenizer.json").write_text("{}")
            info = F.detect(str(src))
            self.assertEqual(info["kind"], kind)
            F.dequantize(info, str(dst), say=lambda *_: None)
            ck = C.Checkpoint(dst)
            self.assertNotIn("quantization_config", ck.config)
            self.assertNotIn("quantization", ck.config)
            self.assertTrue((dst / "tokenizer.json").is_file())
            for name, values in expect.items():
                np.testing.assert_array_equal(ck.values(name), S._bf16_to_f32(bf16_round(values)).reshape(values.shape), name)
            return ck

    def test_gptq_checkpoint(self):
        n_in, n_out, gs = 64, 32, 32
        q = RNG.integers(0, 16, (n_in, n_out))
        z = RNG.integers(1, 16, (n_in // gs, n_out))
        s = RNG.uniform(0.01, 0.1, (n_in // gs, n_out)).astype(np.float16)
        qw, qz = gptq_pack(q, z, 4)
        norm = RNG.uniform(0.5, 1.5, n_in).astype(np.float16)
        g = (np.arange(n_in) // gs).astype(np.int32)
        ck = self.roundtrip("gptq", {"model.layers.0.self_attn.q_proj.qweight": ("I32", qw), "model.layers.0.self_attn.q_proj.qzeros": ("I32", qz),
                                     "model.layers.0.self_attn.q_proj.scales": ("F16", s), "model.layers.0.self_attn.q_proj.g_idx": ("I32", g),
                                     "model.norm.weight": ("F16", norm)},
                            {"architectures": ["X"], "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": gs}},
                            {"model.layers.0.self_attn.q_proj.weight": ((q - z[g]) * s.astype(np.float32)[g]).T.astype(np.float32),
                             "model.norm.weight": norm.astype(np.float32)})
        self.assertEqual(sorted(ck.t), ["model.layers.0.self_attn.q_proj.weight", "model.norm.weight"])

    def test_awq_checkpoint(self):
        n_in, n_out, gs = 32, 16, 16
        q = RNG.integers(0, 16, (n_in, n_out))
        z = RNG.integers(0, 16, (n_in // gs, n_out))
        s = RNG.uniform(0.01, 0.1, (n_in // gs, n_out)).astype(np.float16)
        g = np.arange(n_in) // gs
        self.roundtrip("awq", {"model.layers.0.mlp.up_proj.qweight": ("I32", awq_pack(q)), "model.layers.0.mlp.up_proj.qzeros": ("I32", awq_pack(z)),
                               "model.layers.0.mlp.up_proj.scales": ("F16", s)},
                       {"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": gs, "version": "gemm"}},
                       {"model.layers.0.mlp.up_proj.weight": ((q - z[g]) * s.astype(np.float32)[g]).T.astype(np.float32)})

    def test_mlx_checkpoint_with_stacked_experts(self):
        rows, n_in, gs, experts = 8, 64, 32, 3
        q = RNG.integers(0, 16, (experts, rows, n_in))
        sc = RNG.uniform(0.01, 0.1, (experts, rows, n_in // gs)).astype(np.float16)
        bi = RNG.uniform(-0.5, 0.5, (experts, rows, n_in // gs)).astype(np.float16)
        packed = np.stack([mlx_pack(q[e], 4) for e in range(experts)])
        dense = RNG.integers(0, 16, (rows, n_in))
        dsc, dbi = sc[0], bi[0]
        deq = lambda qq, s_, b_: (qq.reshape(qq.shape[0], -1, gs) * s_.astype(np.float32)[..., None] + b_.astype(np.float32)[..., None]).reshape(qq.shape[0], n_in)
        expect = {f"model.layers.0.mlp.experts.{e}.gate_proj.weight": deq(q[e], sc[e], bi[e]) for e in range(experts)}
        expect["model.embed_tokens.weight"] = deq(dense, dsc, dbi)
        self.roundtrip("mlx", {"model.embed_tokens.weight": ("U32", mlx_pack(dense, 4)), "model.embed_tokens.scales": ("F16", dsc),
                               "model.embed_tokens.biases": ("F16", dbi), "model.layers.0.mlp.switch_mlp.gate_proj.weight": ("U32", packed),
                               "model.layers.0.mlp.switch_mlp.gate_proj.scales": ("F16", sc), "model.layers.0.mlp.switch_mlp.gate_proj.biases": ("F16", bi)},
                       {"quantization": {"group_size": gs, "bits": 4}}, expect)

    def test_mlx_mixed_quantization_takes_each_layers_own_bits(self):
        rows, n_in = 4, 128
        q8 = RNG.integers(0, 256, (rows, n_in))
        sc = RNG.uniform(0.01, 0.1, (rows, n_in // 32)).astype(np.float16)
        bi = RNG.uniform(-0.5, 0.5, (rows, n_in // 32)).astype(np.float16)
        want = (q8.reshape(rows, -1, 32) * sc.astype(np.float32)[..., None] + bi.astype(np.float32)[..., None]).reshape(rows, n_in)
        self.roundtrip("mlx", {"lm_head.weight": ("U32", mlx_pack(q8, 8)), "lm_head.scales": ("F16", sc), "lm_head.biases": ("F16", bi)},
                       {"quantization": {"group_size": 64, "bits": 4, "lm_head": {"group_size": 32, "bits": 8}}}, {"lm_head.weight": want})


class Detect(unittest.TestCase):
    def test_gguf_split_gguf_with_its_projector_and_a_folder_of_them(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            for n in ("M-00001-of-00002.gguf", "M-00002-of-00002.gguf", "mmproj-F16.gguf"):
                (d / n).write_bytes(b"GGUF" + bytes(20))
            info = F.detect(str(d / "M-00001-of-00002.gguf"))
            self.assertEqual((info["kind"], [Path(p).name for p in info["gguf"]], Path(info["mmproj"]).name),
                             ("gguf", ["M-00001-of-00002.gguf", "M-00002-of-00002.gguf"], "mmproj-F16.gguf"))
            self.assertEqual([Path(p).name for p in F.detect(t)["gguf"]], ["M-00001-of-00002.gguf", "M-00002-of-00002.gguf"])
            (d / "M-00002-of-00002.gguf").unlink()
            with self.assertRaisesRegex(S.ConvertError, "missing"):
                F.detect(str(d / "M-00001-of-00002.gguf"))

    def test_an_ollama_model_by_name_and_by_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            models = Path(t)
            (models / "blobs").mkdir()
            (models / "blobs" / "sha256-aa").write_bytes(b"GGUF" + bytes(20))
            (models / "blobs" / "sha256-bb").write_bytes(b"GGUF" + bytes(20))
            man = models / "manifests" / "registry.ollama.ai" / "library" / "qwen3" / "8b"
            man.parent.mkdir(parents=True)
            man.write_text(json.dumps({"layers": [{"mediaType": F.OLLAMA_MODEL, "digest": "sha256:aa"},
                                                  {"mediaType": F.OLLAMA_PROJECTOR, "digest": "sha256:bb"},
                                                  {"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:cc"}]}))
            import os
            old = os.environ.get("OLLAMA_MODELS")
            os.environ["OLLAMA_MODELS"] = t
            try:
                for ref in ("qwen3:8b", str(man)):
                    info = F.detect(ref)
                    self.assertEqual((info["kind"], Path(info["gguf"][0]).name, Path(info["mmproj"]).name), ("ollama", "sha256-aa", "sha256-bb"))
                with self.assertRaisesRegex(S.ConvertError, "no Ollama model"):
                    F.detect("qwen3:32b")
            finally:
                if old is None:
                    os.environ.pop("OLLAMA_MODELS")
                else:
                    os.environ["OLLAMA_MODELS"] = old

    def test_checkpoint_kinds_and_the_refused_ones(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            write_safetensors(d / "model.safetensors", {"a.weight": ("BF16", np.zeros((2, 2), np.uint16))})
            for cfg, kind in (({}, "checkpoint"), ({"quantization_config": {"quant_method": "fp8"}}, "checkpoint"),
                              ({"quantization_config": {"quant_method": "exl3"}}, "exl3"), ({"quantization_config": {"quant_method": "gptq"}}, "gptq"),
                              ({"quantization_config": {"quant_method": "awq"}}, "awq")):
                (d / "config.json").write_text(json.dumps(cfg))
                self.assertEqual(F.detect(t)["kind"], kind, cfg)
            for method, why in (("exl2", "EXL2"), ("compressed-tensors", "compressed-tensors")):
                (d / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": method}}))
                with self.assertRaisesRegex(S.ConvertError, why):
                    F.detect(t)


if __name__ == "__main__":
    unittest.main()


class FromTheCommandLine(unittest.TestCase):
    """convert.py --source on a GPTQ copy of the tiny qwen35 checkpoint gives the pack the BF16 checkpoint gives."""

    def test_a_gptq_source_converts_like_its_bf16_checkpoint(self):
        import shutil
        import subprocess
        from test_checkpoint_qwen35 import Fixture, Pack
        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "bf16").mkdir()
            Fixture(t / "bf16")
            shutil.copytree(t / "bf16", t / "gptq")
            shard = t / "gptq" / "model-00001-of-00001.safetensors"
            head, base = S.read_safetensors_header(shard)
            raw = shard.read_bytes()
            tensors = {}
            for k, v in sorted(((k, v) for k, v in head.items() if k != "__metadata__"), key=lambda kv: kv[1]["data_offsets"][0]):
                a, b = v["data_offsets"]
                dt = {"BF16": "<u2", "F32": "<f4", "F8_E4M3": "u1", "U8": "u1", "I64": "<i8", "F16": "<f2", "I32": "<i4"}[v["dtype"]]
                arr = np.frombuffer(raw[base + a:base + b], dt).reshape(v["shape"])
                if k != "mtp.fc.weight":
                    tensors[k] = (v["dtype"], arr)
                    continue
                x = S._bf16_to_f32(arr)                                     # multiples of 1/64 in [-1, 1): 8-bit GPTQ holds them exactly
                q = (x.T * 64 + 128).astype(np.int64)                       # [in, out]
                z = np.full((x.shape[1] // 32, x.shape[0]), 128)
                qw, qz = gptq_pack(q, z, 8)
                tensors["mtp.fc.qweight"] = ("I32", qw)
                tensors["mtp.fc.qzeros"] = ("I32", qz)
                tensors["mtp.fc.scales"] = ("F16", np.full(z.shape, 1 / 64, np.float16))
            write_safetensors(shard, tensors)
            cfg = json.loads((t / "gptq" / "config.json").read_text())
            cfg["quantization_config"] = {"quant_method": "gptq", "bits": 8, "group_size": 32}
            (t / "gptq" / "config.json").write_text(json.dumps(cfg))
            run = lambda *args: subprocess.run([sys.executable, str(here / "convert.py"), *args, "--workers", "2"], capture_output=True, text=True)
            r1 = run("--checkpoint", str(t / "bf16"), "--out", str(t / "a.basalt"))
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            r2 = run("--source", str(t / "gptq"), "--work-dir", str(t / "work"), "--out", str(t / "b.basalt"))
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertIn("--source: gptq", r2.stdout)
            r3 = run("--source", str(t / "gptq"), "--out", str(t / "c.basalt"))
            self.assertNotEqual(r3.returncode, 0)
            self.assertIn("--work-dir", r3.stderr)
            (t / "pa").mkdir()
            (t / "pb").mkdir()
            a, b = Pack(t / "a.basalt", t / "pa"), Pack(t / "b.basalt", t / "pb")
            self.assertEqual(a.gguf, b.gguf)
            self.assertEqual(a.meta["tensors"], b.meta["tensors"])
            self.assertEqual(a.mmraw, b.mmraw)
