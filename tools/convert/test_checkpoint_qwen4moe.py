"""checkpoint.py on a Qwen4-MoE checkpoint at the geometry of the tiny reference models (transformers' Qwen4MoeConfig, see
testdata/qwen4moe_tiny.json): every tensor of the config, built from qwen4moe_spec, goes through the same readers as
Flash-Next's. The checkpoint stores BF16 dense tensors and NVFP4 experts, the layout of NVIDIA's exports.

    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_qwen4moe.py'"""
import json
import multiprocessing
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint as C  # noqa: E402
import checkpoint_qwen35 as Q35  # noqa: E402
import model_sections as S  # noqa: E402
import qwen4moe_spec as Q  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import bf16, needs_regex, write_safetensors  # noqa: E402

FIXTURE = json.loads((Path(__file__).resolve().parent / "testdata" / "qwen4moe_tiny.json").read_text())
PREFIX = "model.language_model."


def build(d: Path, variant: str = "base", seed: int = 0, drop=(), experts: str = "nvfp4", config: dict | None = None):
    """Writes the variant's checkpoint (config, tokenizer, one shard) and returns (spec, values of the BF16 tensors).
    `experts`: "nvfp4" (random codes), "bf16" (per-expert BF16 matrices), "fused" (transformers' fused BF16 tensors) or
    "fp8" / "fp8bf16" (Qwen's block FP8: E4M3 codes and 128 x 128 `weight_scale_inv` in F32 / BF16); the BF16 experts'
    values are in the returned dict, the FP8 ones' decoded values under their weight names."""
    cfg = config or FIXTURE[variant]["config"]
    spec = Q.Spec.from_text_config(cfg)
    rng = np.random.default_rng(seed)
    tens, vals = {}, {}
    ple = {PREFIX + f"layers.{l}.ple.ple_embedding." for l in spec.ple_layers}
    for name, shape in spec.tensors().items():
        if name in drop:
            continue
        if ".mlp.experts." in name and experts.startswith("fp8"):
            rows, cols = shape
            codes = rng.integers(0, 0x7F, shape, np.uint8) | rng.integers(0, 2, shape, np.uint8) * np.uint8(0x80)
            sshape = (-(-rows // 128), -(-cols // 128))
            sc = bf16_round(rng.uniform(0.001, 0.02, sshape).astype(np.float32)) if experts == "fp8bf16" \
                else rng.uniform(0.001, 0.02, sshape).astype(np.float32)
            vals[name] = C.E4M3[codes] * np.repeat(np.repeat(sc, 128, 0), 128, 1)[:rows, :cols]
            p = name[:-len("weight")]
            tens[name] = ("F8_E4M3", shape, codes.tobytes())
            tens[p + "weight_scale_inv"] = ("BF16", sshape, bf16(sc).tobytes()) if experts == "fp8bf16" \
                else ("F32", sshape, sc.tobytes())
        elif ".mlp.experts." in name and experts != "nvfp4":
            x = (rng.integers(-64, 64, size=shape) / 512).astype(np.float32)
            vals[name] = x
            if experts == "bf16":
                tens[name] = ("BF16", shape, bf16(x).tobytes())
        elif ".mlp.experts." in name:
            rows, cols = shape
            p = name[:-len("weight")]
            tens[p + "weight"] = ("U8", (rows, cols // 2), rng.integers(0, 256, (rows, cols // 2), np.uint8).tobytes())
            tens[p + "weight_scale"] = ("F8_E4M3", (rows, cols // 16), rng.integers(1, 0x70, (rows, cols // 16), np.uint8).tobytes())
            tens[p + "weight_scale_2"] = ("F32", (), np.float32(0.01).tobytes())
        elif any(name.startswith(x) for x in ple) and name.rsplit(".", 1)[1] in (
                "layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
            layer = int(name[len(PREFIX + "layers."):].split(".")[0])
            t = spec.ple_layers.index(layer)
            x = {"layer_multipliers": spec.ple_multipliers(t), "ngram_heads_vocab_sizes": spec.ple_head_vocab(t)[0],
                 "ngram_heads_offsets": spec.ple_head_vocab(t)[1]}[name.rsplit(".", 1)[1]]
            tens[name] = ("I64", shape, np.array(x, "<i8").tobytes())
        else:
            x = (rng.integers(-64, 64, size=shape) / 64).astype(np.float32)
            vals[name] = x
            tens[name] = ("BF16", shape, bf16(x).tobytes())
    if experts == "fused":
        for l in range(spec.layers):
            p = PREFIX + f"layers.{l}.mlp.experts."
            gu = np.stack([np.concatenate([vals[f"{p}{e}.gate_proj.weight"], vals[f"{p}{e}.up_proj.weight"]]) for e in range(spec.experts)])
            dn = np.stack([vals[f"{p}{e}.down_proj.weight"] for e in range(spec.experts)])
            tens[p + "gate_up_proj"] = ("BF16", gu.shape, bf16(gu).tobytes())
            tens[p + "down_proj"] = ("BF16", dn.shape, bf16(dn).tobytes())
    write_safetensors(d / "model-00001-of-00001.safetensors", tens)
    cfg = dict(cfg)
    (d / "config.json").write_text(json.dumps({"text_config": cfg, "image_token_id": 7, "model_type": "qwen4_moe"}))
    return spec, vals


def bf16_round(x):
    return S._bf16_to_f32(C._round_bf16(x))


def tokenizer_files(d: Path, vocab: int):
    tokens = {chr(0x100 + i): i for i in range(vocab - 3)}
    added = [{"id": vocab - 3 + i, "content": c, "special": True} for i, c in enumerate(("<|end|>", "<|a|>", "<|b|>"))]
    tj = {"model": {"type": "BPE", "vocab": tokens, "merges": []},
          "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
              {"type": "Split", "pattern": {"Regex": C.QWEN35_HF_SPLIT}}, {"type": "ByteLevel"}]},
          "added_tokens": added}
    (d / "tokenizer.json").write_text(json.dumps(tj))
    (d / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|end|>", "pad_token": "<|end|>", "add_bos_token": False}))


class Qwen4MoeCheckpointTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.spec, self.v = build(self.d)
        self.ck = C.Checkpoint(self.d)

    def dense(self, **kw):
        return C.CheckpointDense(self.ck, **kw)

    def test_every_dense_tensor_is_read_and_the_set_is_complete(self):
        dn = self.dense()
        s = self.spec
        self.assertEqual(dn.tensors["blk.3.attn_q.weight"].ne, [s.hidden, s.q_rows])
        self.assertEqual(dn.tensors["blk.0.attn_qkv.weight"].ne, [s.hidden, s.gdn_conv_channels])
        self.assertEqual(dn.tensors["blk.3.indexer.k_proj.weight"].ne, [s.hidden, s.idx_dim])
        self.assertEqual(dn.tensors["blk.3.indexer.q_proj.weight"].ne, [s.hidden, s.idx_heads * s.idx_dim])
        self.assertNotIn("blk.0.attn_q.weight", dn.tensors)
        self.assertNotIn("blk.3.attn_qkv.weight", dn.tensors)
        self.assertIn("blk.0.ple_key.weight", dn.tensors)
        self.assertNotIn("blk.1.ple_key.weight", dn.tensors)

    def test_missing_qsa_tensor_is_refused(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        build(d, drop=(PREFIX + "layers.3.self_attn.indexer.index_qk_proj.weight",))
        with self.assertRaisesRegex(S.ConvertError, "indexer.k_proj"):
            C.CheckpointDense(C.Checkpoint(d))

    def test_gdn_heads_follow_the_tiny_geometry(self):
        s = self.spec
        dn = self.dense(q6k=False)
        L = PREFIX + "layers.0.linear_attn."
        heads = S.gdn_block_source(s.gdn_v_heads, s.gdn_k_heads)
        np.testing.assert_array_equal(heads, [0, 2, 1, 3])      # value head h meets key head h % 2, the checkpoint has k * 2 + r
        self.assertEqual(dn.bytes("blk.0.ssm_alpha.weight").tobytes(), bf16(self.v[L + "in_proj_a.weight"][heads]).tobytes())
        a = self.v[L + "A_log"]
        np.testing.assert_array_equal(dn.bytes("blk.0.ssm_a").view("<f4"),
                                      (-np.exp(a.astype(np.float64))).astype(np.float32)[heads])
        first = 2 * s.gdn_key_width
        conv = self.v[L + "conv1d.weight"][:, 0, :]
        np.testing.assert_array_equal(dn.bytes("blk.0.ssm_conv1d.weight").view("<f4").reshape(-1, s.gdn_conv),
                                      conv[S.gdn_index(s.gdn_conv_channels, first, s.gdn_v_heads, s.gdn_k_heads, s.gdn_k_dim)])
        with multiprocessing.Pool(2) as pool:
            z = b"".join(dn.chunks("blk.0.attn_gate.weight", pool))
            o = b"".join(dn.chunks("blk.0.ssm_out.weight", pool))
            qkv = b"".join(dn.chunks("blk.0.attn_qkv.weight", pool))
        idx = S.gdn_index(s.gdn_value_width, 0, s.gdn_v_heads, s.gdn_k_heads, s.gdn_k_dim)
        self.assertEqual(z, S.q8_0(self.v[L + "in_proj_z.weight"][idx].reshape(-1)))
        self.assertEqual(o, S.q8_0(np.ascontiguousarray(self.v[L + "out_proj.weight"][:, idx]).reshape(-1)))
        rows = S.gdn_index(s.gdn_conv_channels, first, s.gdn_v_heads, s.gdn_k_heads, s.gdn_k_dim)
        self.assertEqual(qkv, S.q8_0(self.v[L + "in_proj_qkv.weight"][rows].reshape(-1)))

    def test_experts_are_repacked(self):
        ex = C.CheckpointExperts(self.ck)
        s = self.spec
        self.assertEqual((ex.n_layers, ex.n_expert), (s.layers, s.experts))
        with multiprocessing.Pool(2) as pool:
            blob = b"".join(ex.chunks(pool, group=s.experts))
        self.assertEqual(len(blob), ex.total)

    def test_metadata(self):
        tokenizer_files(self.d, s_vocab := self.spec.vocab)
        (self.d / "generation_config.json").write_text(json.dumps({"top_k": 20}))
        kv = C.model_kv(self.ck, 18, "tiny")
        m = self.spec.meta()
        for k, v in m.items():
            if k in ("qwen4exp.context_length",):
                continue
            self.assertEqual(kv[k], v if not isinstance(v, float) else float(np.float32(v)), k)
        self.assertEqual(kv["qwen4exp.expert_weights_norm"], True)
        self.assertEqual(kv["qwen4exp.ssm.output_gate_activation"], "silu")
        self.assertEqual(kv["qwen4exp.rope.mrope_interleaved"], True)
        self.assertEqual(kv["qwen4exp.full_attention_interval"], 4)
        self.assertEqual(kv["qwen4exp.ple.layer_multipliers"], self.spec.ple_multipliers(0)[:self.spec.ple_ngram])
        self.assertEqual(len(kv["tokenizer.ggml.tokens"]), s_vocab)

    def test_sigmoid_variant_metadata(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        build(d, "sigmoid")
        tokenizer_files(d, 512)
        kv = C.model_kv(C.Checkpoint(d), 18, None)
        self.assertEqual((kv["qwen4exp.expert_weights_norm"], kv["qwen4exp.ssm.output_gate_activation"]), (False, "sigmoid"))

    def test_several_ple_layers_each_have_a_table(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        spec, vals = build(d, "deep")
        tokenizer_files(d, 512)
        ck = C.Checkpoint(d)
        kv = C.model_kv(ck, 18, None)
        self.assertEqual(kv["qwen4exp.ple.layers"], list(spec.ple_layers))
        for t in range(len(spec.ple_layers)):
            q = "qwen4exp.ple." + (f"{t}." if t else "")
            self.assertEqual(kv[q + "layer_multipliers"], spec.ple_multipliers(t), q)
            self.assertEqual(kv[q + "head_vocab_sizes"], spec.ple_head_vocab(t)[0], q)
            ple = C.ple_table(ck, spec.ple_head_dim, layer=spec.ple_layers[t])
            self.assertEqual(ple.rows, spec.ple_rows(t))
            with multiprocessing.Pool(2) as pool:
                got = b"".join(ple.chunks(pool))
            L = PREFIX + f"layers.{spec.ple_layers[t]}.ple.ple_embedding.ngram_embedding."
            want = b"".join(S.q8_0(vals[L + f"shard_{i}.weight"].reshape(-1)) for i in range(spec.ple_parts))
            self.assertEqual(got, want)

    def test_ple_table_from_bf16_shards(self):
        s = self.spec
        ple = C.ple_table(self.ck, s.ple_head_dim)
        self.assertIsInstance(ple, C.PleFloat)
        self.assertEqual((ple.rows, ple.nbytes), (s.ple_rows(0), s.ple_rows(0) * s.ple_head_dim // 32 * 34))
        with multiprocessing.Pool(2) as pool:
            got = b"".join(ple.chunks(pool))
        L = PREFIX + "layers.0.ple.ple_embedding.ngram_embedding."
        want = b"".join(S.q8_0(self.v[L + f"shard_{i}.weight"].reshape(-1)) for i in range(s.ple_parts))
        self.assertEqual(got, want)

    def test_ple_table_from_bf16_shards_as_iq4_nl(self):
        s = self.spec
        ple = C.ple_table(self.ck, s.ple_head_dim, quant="iq4_nl")
        self.assertEqual((ple.type_name, ple.nbytes), ("IQ4_NL", s.ple_rows(0) * s.ple_head_dim // 32 * 18))
        with multiprocessing.Pool(2) as pool:
            got = b"".join(ple.chunks(pool))
        L = PREFIX + "layers.0.ple.ple_embedding.ngram_embedding."
        want = b"".join(S.iq4_nl(self.v[L + f"shard_{i}.weight"].reshape(-1)) for i in range(s.ple_parts))
        self.assertEqual(got, want)


class Bf16ExpertsTest(unittest.TestCase):
    """A BF16 checkpoint's experts are quantized to NVFP4 by the converter: the same blobs from per-expert matrices and
    from transformers' fused tensors, and each matrix is nvfp4_quantize's own result."""

    def blobs(self, experts):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, vals = build(d, experts=experts)
            ex = C.CheckpointExperts(C.Checkpoint(d))
            self.assertTrue(ex.quantized)
            with multiprocessing.Pool(2) as pool:
                return spec, vals, ex, b"".join(ex.chunks(pool, group=spec.experts))

    def test_per_expert_and_fused_agree_and_follow_the_quantizer(self):
        spec, vals, ex, per = self.blobs("bf16")
        _, _, _, fused = self.blobs("fused")
        self.assertEqual(len(per), ex.total)
        self.assertEqual(ex.source_form, "bf16")
        self.assertEqual(per, fused)
        p = PREFIX + "layers.0.mlp.experts.1."
        w = vals[p + "up_proj.weight"]
        codes, sc, s2 = C.nvfp4_quantize(w)
        want = C.nvfp4_rows(codes, sc).tobytes()
        off = ex.blob * 1 + spec.moe_ff * S.nvfp4_row_bytes(spec.hidden)      # expert 1 of layer 0, after its gate rows
        self.assertEqual(per[off:off + len(want)], want)
        tail = np.frombuffer(per[ex.blob * 2 - S.NVFP4_TAIL:ex.blob * 2], "<f4")
        self.assertEqual(tail[1], s2)

    def test_expert_stats_weigh_each_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, vals = build(d, experts="bf16")
            rng = np.random.default_rng(5)
            L, E, h, ff = spec.layers, spec.experts, spec.hidden, spec.moe_ff
            z = {}
            for l in range(L):
                n = rng.integers(0, 50, E).astype(np.float64)
                z[f"x2_{l}"] = rng.uniform(0, 4, (E, h)) * n[:, None]
                z[f"h2_{l}"] = rng.uniform(0, 4, (E, ff)) * n[:, None]
                z[f"n_{l}"] = n
            np.savez(d / "stats.npz", **z)
            ex = C.CheckpointExperts(C.Checkpoint(d), str(d / "stats.npz"))
            with multiprocessing.Pool(2) as pool:
                got = b"".join(ex.chunks(pool, group=E))
        l, e = L - 1, 1
        x2, h2, n = z[f"x2_{l}"], z[f"h2_{l}"], z[f"n_{l}"]
        cw = [(s[e] + C.STATS_PRIOR * s.sum(0) / n.sum()) / (n[e] + C.STATS_PRIOR) for s in (x2, h2)]
        cw = [(c / c.mean()).astype(np.float32) for c in cw]
        base = (l * E + e) * ex.blob
        p = PREFIX + f"layers.{l}.mlp.experts.{e}."
        up = C.nvfp4_rows(*C.nvfp4_quantize(vals[p + "up_proj.weight"], cw[0])[:2]).tobytes()
        off = base + ff * S.nvfp4_row_bytes(h)
        self.assertEqual(got[off:off + len(up)], up)
        down = C.nvfp4_rows(*C.nvfp4_quantize(vals[p + "down_proj.weight"], cw[1])[:2]).tobytes()
        off = base + 2 * ff * S.nvfp4_row_bytes(h)
        self.assertEqual(got[off:off + len(down)], down)
        plain = C.nvfp4_rows(*C.nvfp4_quantize(vals[p + "down_proj.weight"])[:2]).tobytes()
        self.assertNotEqual(down, plain)

    def test_expert_stats_with_second_moments_feed_errors_forward(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, vals = build(d, experts="bf16")
            rng = np.random.default_rng(6)
            L, E, h, ff = spec.layers, spec.experts, spec.hidden, spec.moe_ff
            z = {}
            for l in range(L):
                n = rng.integers(1, 50, E).astype(np.float64)
                z[f"x2_{l}"] = rng.uniform(0.5, 4, (E, h)) * n[:, None]
                z[f"h2_{l}"] = rng.uniform(0.5, 4, (E, ff)) * n[:, None]
                z[f"n_{l}"] = n
                a, b = rng.normal(size=(h, 2 * h)), rng.normal(size=(ff, 2 * ff))
                z[f"cx_{l}"], z[f"ch_{l}"] = a @ a.T, b @ b.T
                hb = rng.normal(size=(E, ff, 2 * ff))
                z[f"hh_{l}"] = np.einsum("eij,ekj->eik", hb, hb)
            np.savez(d / "stats.npz", **z)
            ex = C.CheckpointExperts(C.Checkpoint(d), str(d / "stats.npz"))
            with multiprocessing.Pool(2) as pool:
                got = b"".join(ex.chunks(pool, group=E))
        l, e = 0, 1
        n = z[f"n_{l}"]
        c = (z[f"x2_{l}"][e] + C.STATS_PRIOR * z[f"x2_{l}"].sum(0) / n.sum()) / (n[e] + C.STATS_PRIOR)
        sq = np.sqrt((c / c.mean()).astype(np.float32).astype(np.float64))
        cx = z[f"cx_{l}"]
        dg = np.sqrt(np.diag(cx))
        hx = sq[:, None] * (cx / dg[:, None] / dg[None, :]) * sq[None, :]
        p = PREFIX + f"layers.{l}.mlp.experts.{e}."
        base = (l * E + e) * ex.blob
        up = C.nvfp4_rows(*C.nvfp4_quantize(vals[p + "up_proj.weight"], hessian=hx)[:2]).tobytes()
        off = base + ff * S.nvfp4_row_bytes(h)
        self.assertEqual(got[off:off + len(up)], up)
        hh = z[f"hh_{l}"].astype(np.float32)
        hd = (hh[e] + np.float32(C.STATS_PRIOR) * (hh.sum(0) / np.float32(n.sum()))) / np.float32(n[e] + C.STATS_PRIOR)
        down = C.nvfp4_rows(*C.nvfp4_quantize(vals[p + "down_proj.weight"], hessian=hd)[:2]).tobytes()
        off = base + 2 * ff * S.nvfp4_row_bytes(h)
        self.assertEqual(got[off:off + len(down)], down)

    def test_error_feedback_lowers_the_weighted_error(self):
        rng = np.random.default_rng(7)
        K = 256
        a = rng.normal(size=(K, 16))
        x = rng.normal(size=(4000, 16)) @ a.T + 0.3 * rng.normal(size=(4000, K))
        hs = x.T @ x / len(x)
        w = (rng.normal(size=(64, K)) * 0.02).astype(np.float32)

        def err(codes, sc, s2):
            v = np.empty(w.shape, np.float32)
            v[:, 0::2], v[:, 1::2] = C.E2M1[codes & 15], C.E2M1[codes >> 4]
            dlt = (v * np.repeat(C.E4M3[sc], 16, axis=1) * s2 - w).astype(np.float64)
            return np.einsum("ij,jk,ik->", dlt, hs, dlt)
        self.assertLess(err(*C.nvfp4_quantize(w, hessian=hs)), 0.8 * err(*C.nvfp4_quantize(w, np.diag(hs))))

    def test_quantizer_round_trip(self):
        rng = np.random.default_rng(1)
        w = (rng.normal(size=(16, 128)) * 0.02).astype(np.float32)
        codes, sc, s2 = C.nvfp4_quantize(w)
        v = np.empty(w.shape, np.float32)
        v[:, 0::2], v[:, 1::2] = C.E2M1[codes & 15], C.E2M1[codes >> 4]
        got = v * np.repeat(C.E4M3[sc], 16, axis=1) * s2
        self.assertLess(np.sqrt(((got - w) ** 2).mean() / (w ** 2).mean()), 0.12)
        self.assertEqual(float(s2), np.float32(np.abs(w).max()) / np.float32(6 * 448))

    def test_block_fp8_experts_are_dequantized_then_quantized(self):
        for kind in ("fp8", "fp8bf16"):
            spec, vals, ex, got = self.blobs(kind)
            self.assertEqual(len(got), ex.total)
            self.assertEqual(ex.source_form, "fp8")
            for l, e, role in ((0, 0, "gate_proj"), (spec.layers - 1, spec.experts - 1, "down_proj")):
                w = vals[PREFIX + f"layers.{l}.mlp.experts.{e}.{role}.weight"]
                codes, sc, s2 = C.nvfp4_quantize(w)
                want = C.nvfp4_rows(codes, sc).tobytes()
                r = ex.ROLES.index(role)
                base = (l * spec.experts + e) * ex.blob
                off = base + sum(len(want) for _ in range(r)) if r < 2 else base + 2 * spec.moe_ff * S.nvfp4_row_bytes(spec.hidden)
                self.assertEqual(got[off:off + len(want)], want, (kind, l, e, role))
                tail = np.frombuffer(got[base + ex.blob - S.NVFP4_TAIL:base + ex.blob], "<f4")
                self.assertEqual(tail[r], s2)

    def test_block_fp8_dequant_follows_the_definition(self):
        rng = np.random.default_rng(3)
        rows, cols = 200, 300      # blocks are not aligned to the matrix
        codes = rng.integers(0, 0x7F, (rows, cols), np.uint8)
        sc = rng.uniform(0.5, 2, (2, 3)).astype(np.float32)
        want = np.empty((rows, cols), np.float32)
        for i in range(rows):
            for j in range(cols):
                want[i, j] = C.E4M3[codes[i, j]] * sc[i // 128, j // 128]
        rr = np.array([0, 127, 128, 199])
        self.assertTrue(np.array_equal(C.fp8_block_dequant(codes[rr], sc, rr, cols), want[rr]))

    def test_mixed_experts_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            build(d, experts="bf16")
            ck = C.Checkpoint(d)
            ck.t.pop(PREFIX + "layers.1.mlp.experts.0.gate_proj.weight")
            with self.assertRaises(S.ConvertError):
                C.CheckpointExperts(ck)


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@unittest.skipUnless(_cuda(), "needs torch with a CUDA GPU")
class CudaExpertsTest(unittest.TestCase):
    """--expert-device cuda rounds the experts as the CPU path does, all but the few codes and scales a float sum's last
    bits can move (a near tie between two scales' errors, or the error feedback)."""

    def both(self, stats):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, _ = build(d, experts="bf16")
            path = None
            if stats:
                rng = np.random.default_rng(8)
                L, E, h, ff = spec.layers, spec.experts, spec.hidden, spec.moe_ff
                z = {}
                for l in range(L):
                    n = rng.integers(1, 50, E).astype(np.float64)
                    z[f"x2_{l}"] = rng.uniform(0.5, 4, (E, h)) * n[:, None]
                    z[f"h2_{l}"] = rng.uniform(0.5, 4, (E, ff)) * n[:, None]
                    z[f"n_{l}"] = n
                    if stats == "gptq":
                        a, b = rng.normal(size=(h, 2 * h)), rng.normal(size=(ff, 2 * ff))
                        z[f"cx_{l}"], z[f"ch_{l}"] = a @ a.T, b @ b.T
                        hb = rng.normal(size=(E, ff, 2 * ff))
                        z[f"hh_{l}"] = np.einsum("eij,ekj->eik", hb, hb)
                path = str(d / "stats.npz")
                np.savez(path, **z)
            out = []
            for dev in ("cpu", "cuda"):
                ex = C.CheckpointExperts(C.Checkpoint(d), path, dev, batch=3)
                with multiprocessing.Pool(2) as pool:
                    out.append(b"".join(ex.chunks(pool, group=spec.experts)))
            self.assertEqual(len(out[1]), ex.total)
            return out

    def same(self, stats):
        cpu, gpu = self.both(stats)
        return np.mean(np.frombuffer(cpu, np.uint8) == np.frombuffer(gpu, np.uint8))

    def test_plain_and_weighted_scales_match_the_cpu_but_for_float_ties(self):
        for stats in (None, "weighted"):
            self.assertGreater(self.same(stats), 0.999, stats)

    def test_error_feedback_matches_the_cpu_but_for_float_ties(self):
        self.assertGreater(self.same("gptq"), 0.99)


@needs_regex
class StandalonePackTest(unittest.TestCase):
    """`convert.py --checkpoint DIR --out PACK` for a Qwen4-MoE checkpoint: no BASE pack, no drafter or vision sections,
    every width from the config."""

    def test_pack_from_the_checkpoint_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            spec, _ = build(d)
            tokenizer_files(d, spec.vocab)
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d),
                                  "--out", str(out), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            mf = ModelFile(str(out))
            names = set(mf.names())
            self.assertTrue({"dense", "dense.index", "experts", "experts.layout", "gguf", "hc8", "meta"} <= names)
            self.assertFalse([n for n in names if n.startswith(("mtp/", "vision/"))])
            meta = json.loads(mf.read("meta"))
            kv = meta["gguf_kv"]
            self.assertEqual(kv["general.architecture"], "qwen4exp")
            self.assertEqual(kv["qwen4exp.expert_count"], spec.experts)
            self.assertEqual((meta["mtp"], meta["vision"], meta["checkpoint"]["sections_from"]), (None, None, None))
            ple = meta["tensors"]["per_layer_token_embd.weight"]
            self.assertEqual(ple["shape"], [spec.ple_head_dim, spec.ple_rows(0)])
            self.assertEqual(meta["tensors"]["blk.3.attn_q.weight"]["shape"], [spec.hidden, spec.q_rows])


def mxfp8_values(blob: bytes, rows: int, cols: int) -> np.ndarray:
    """Type-46 rows (per 128 values 4 UE8M0 scales, then 128 E4M3 codes) as float64."""
    b = np.frombuffer(blob, np.uint8).reshape(rows, cols // 128, 132)
    sc = np.ldexp(1.0, b[:, :, :4].astype(np.int64) - 127)
    return (C.E4M3[b[:, :, 4:]].astype(np.float64).reshape(rows, cols // 128, 4, 32) * sc[:, :, :, None]).reshape(rows, cols)


class ExpertsMxfp8Test(unittest.TestCase):
    """--splice PACK --experts-mxfp8 LAYERS --checkpoint DIR: the layers' routed experts rounded once from DIR's BF16
    weights to MXFP8, every other layer's experts and every other section PACK's bytes."""

    def setUp(self):
        import copy
        cfg = copy.deepcopy(FIXTURE["base"])
        cfg["config"].get("text_config", cfg["config"])["moe_intermediate_size"] = 128   # whole 128-value blocks
        FIXTURE["mx8"] = cfg
        self.addCleanup(FIXTURE.pop, "mx8")

    def convert(self, *args, ok=True):
        run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), *map(str, args),
                              "--workers", "2"], capture_output=True, text=True)
        self.assertEqual(run.returncode == 0, ok, run.stderr + run.stdout)
        return run.stderr

    def test_rounding_rule(self):
        rng = np.random.default_rng(3)
        x = (rng.standard_t(4, size=(4, 256)) * 0.01).astype(np.float32)
        x[1, :32] = 0.0                                    # an all-zero block
        x[2, 32:64] *= 1e-6                                # a block far below the others
        x[3, 64] = 448.0 * 4                               # a block whose largest magnitude is a power of two times 448
        got = mxfp8_values(C.mxfp8_matrix(x), 4, 256)
        b = np.frombuffer(C.mxfp8_matrix(x), np.uint8).reshape(4, 2, 132)
        e = b[:, :, :4].astype(np.int64).reshape(4, 8) - 127
        amax = np.abs(x.astype(np.float64)).reshape(4, 8, 32).max(axis=2)
        live = amax > 0
        self.assertTrue((np.ldexp(448.0, e)[live] >= amax[live]).all())          # within 448 after the scale
        self.assertTrue((np.ldexp(448.0, e - 1)[live] < amax[live]).all())       # and the smallest such power of two
        self.assertEqual(e[1, 0], -127)
        self.assertEqual(e[3, 2], 2)
        self.assertTrue((got[1, :32] == 0).all())
        # each code is the nearest E4M3 value of x / 2^e (the table's finite values; ties to the even code)
        fin = np.isfinite(C.E4M3)
        vals = C.E4M3[fin].astype(np.float64)
        for r in range(4):
            for c in range(256):
                s = np.ldexp(1.0, int(e[r, c // 32]))
                d = np.abs(vals - x[r, c] / s)
                self.assertLessEqual(abs(got[r, c] / s - x[r, c] / s), d.min() + 1e-12, (r, c))
        rel = np.linalg.norm(got - x) / np.linalg.norm(x)
        self.assertLess(rel, 0.04)

    @needs_regex
    def test_splice(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, vals = build(d, "mx8", experts="bf16")
            tokenizer_files(d, spec.vocab)
            base, out = Path(tmp) / "base.basalt", Path(tmp) / "mx8.basalt"
            self.convert("--checkpoint", d, "--out", base)
            self.convert("--splice", base, "--experts-mxfp8", "0,2-3", "--checkpoint", d, "--out", out)
            b, m = ModelFile(str(base)), ModelFile(str(out))
            self.assertEqual(m.names(), b.names())
            for name in b.names():
                if name not in ("experts", "experts.layout", "meta"):
                    self.assertEqual(m.read(name), b.read(name), name)
                self.assertTrue(m.verify(name), name)
            h, ff, ne = spec.hidden, spec.moe_ff, spec.experts
            blob = C.mxfp8_expert_bytes(h, ff)
            self.assertEqual(blob, 2 * ff * (h // 128) * 132 + h * (ff // 128) * 132)
            lines = [list(map(int, x.split())) for x in m.read("experts.layout").decode().splitlines()[1:] if x.strip()]
            old = [list(map(int, x.split())) for x in b.read("experts.layout").decode().splitlines()[1:] if x.strip()]
            self.assertTrue(m.read("experts.layout").decode().startswith("# experts v6:"))
            off = 0
            for (l, gt, dt, o, bb), (_, ogt, odt, oo, obb) in zip(lines, old):
                self.assertEqual(o, off)
                if l in (0, 2, 3):
                    self.assertEqual((gt, dt, bb), (46, 46, blob))
                else:
                    self.assertEqual((gt, dt, bb), (ogt, odt, obb))
                    self.assertEqual(m.read("experts")[o:o + bb * ne], b.read("experts")[oo:oo + obb * ne])
                off += bb * ne
            self.assertEqual(m.section("experts")[1], off)
            ex = m.read("experts")
            l, e = 2, 5
            at = lines[l][3] + e * blob
            p = PREFIX + f"layers.{l}.mlp.experts.{e}."
            rows = [(vals[p + "gate_proj.weight"], ff, h), (vals[p + "up_proj.weight"], ff, h), (vals[p + "down_proj.weight"], h, ff)]
            for w, r, c in rows:
                n = r * (c // 128) * 132
                self.assertEqual(ex[at:at + n], C.mxfp8_matrix(w))
                self.assertTrue(np.array_equal(mxfp8_values(ex[at:at + n], r, c), mxfp8_values(C.mxfp8_matrix(w), r, c)))
                at += n
            rec = json.loads(m.read("meta"))["checkpoint"]["experts"]
            self.assertEqual(rec["format"], "nvfp4 + mxfp8")
            self.assertIn("layers 0, 2, 3", rec["repack"])
            self.assertIn("other_layers", rec)
            err = self.convert("--splice", base, "--experts-mxfp8", "4", "--checkpoint", d, "--out", Path(tmp) / "x.basalt", ok=False)
            self.assertIn("do not exist", err)
            err = self.convert("--splice", base, "--experts-mxfp8", "0", "--ple-q", "q8_0", "--checkpoint", d,
                               "--out", Path(tmp) / "y.basalt", ok=False)
            self.assertIn("--splice with --experts-mxfp8 takes --checkpoint and --out", err)

    @needs_regex
    def test_pack_from_the_checkpoint(self):
        """--checkpoint DIR --experts-mxfp8 0-3 --dense-q8-0 --head-i8: the experts and head_i8 sections are the ones the
        splices write, the projections are Q8_0 blocks, and the layers must all be named."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, _ = build(d, "mx8", experts="bf16")
            tokenizer_files(d, spec.vocab)
            base, spl, whole = (Path(tmp) / f"{n}.basalt" for n in ("base", "spl", "whole"))
            self.convert("--checkpoint", d, "--dense-q8-0", "--out", base)
            self.convert("--splice", base, "--experts-mxfp8", "0-3", "--checkpoint", d, "--out", spl)
            self.convert("--checkpoint", d, "--experts-mxfp8", "0-3", "--dense-q8-0", "--head-i8", "--out", whole)
            s, w = ModelFile(str(spl)), ModelFile(str(whole))
            self.assertEqual(set(w.names()) - set(s.names()), {"head_i8"})
            for name in ("dense", "dense.index", "experts", "experts.layout", "gguf", "hc8"):
                self.assertEqual(w.read(name), s.read(name), name)
            self.assertTrue(w.verify("head_i8"))
            meta = json.loads(w.read("meta"))
            self.assertEqual(meta["checkpoint"]["experts"]["format"], "mxfp8")
            self.assertEqual(meta["head_i8"]["section"], "head_i8")
            self.assertEqual({t["type"] for n, t in meta["tensors"].items() if n.startswith("blk.0.ffn_") and "shexp" in n and "inp" not in n},
                             {"Q8_0"})
            err = self.convert("--checkpoint", d, "--experts-mxfp8", "0-2", "--out", Path(tmp) / "x.basalt", ok=False)
            self.assertIn("names every layer", err)

    @needs_regex
    def test_nvfp4_checkpoint_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, _ = build(d, "mx8")
            tokenizer_files(d, spec.vocab)
            base = Path(tmp) / "base.basalt"
            self.convert("--checkpoint", d, "--out", base)
            err = self.convert("--splice", base, "--experts-mxfp8", "0", "--checkpoint", d, "--out", Path(tmp) / "x.basalt", ok=False)
            self.assertIn("not BF16", err)


class DenseInt8Test(unittest.TestCase):
    """--dense-i8: the dense projections as int8 with an FP16 scale per row per 128 inputs, in the GGUF row order of
    the tensors they stand for; beside them (both, also added to a pack with --into) or in their place (only)."""

    def setUp(self):
        import copy
        cfg = copy.deepcopy(FIXTURE["base"])
        cfg["config"].get("text_config", cfg["config"])["shared_expert_intermediate_size"] = 128   # whole int8 blocks
        FIXTURE["i8"] = cfg
        self.addCleanup(FIXTURE.pop, "i8")

    def check(self, pack: Path, ck: Path):
        import ggufq
        mf = ModelFile(str(pack))
        meta = json.loads(mf.read("meta"))
        rec = meta["dense_i8"]
        self.assertEqual((rec["section"], rec["only_copy"]), ("dense_i8", False))
        self.assertEqual(rec["block"], "row")
        sdt = {"fp32": "<f4", "fp16": "<f2"}[rec["scale"]]
        self.assertEqual(mf.section("dense_i8")[1], rec["bytes"])
        sec = np.frombuffer(mf.read("dense_i8"), np.uint8)
        names = set(rec["tensors"])
        for n in ("blk.0.attn_qkv.weight", "blk.0.ssm_out.weight", "blk.3.attn_q.weight", "blk.3.indexer.k_proj.weight",
                  "blk.1.ffn_down_shexp.weight", "blk.2.hc_attn_down.weight", "blk.2.hc_ffn_up.weight"):
            self.assertIn(n, names)            # rows / columns in the GGUF value-head order for the first two
        self.assertFalse([n for n in names if not n.startswith("blk.")])
        g_off, _ = mf.section("gguf")
        for name, r in rec["tensors"].items():
            k, n = r["in"], r["out"]
            self.assertEqual(r["offset"] % 256, 0)
            codes = sec[r["offset"]:r["offset"] + k * n].view(np.int8).reshape(n, k)
            sc = sec[r["scales_offset"]:r["scales_offset"] + np.dtype(sdt).itemsize * n].view(sdt)
            got = codes.astype(np.float32) * sc.astype(np.float32)[:, None]
            t = meta["tensors"][name]
            raw = np.fromfile(str(pack), np.uint8, count=t["bytes"], offset=g_off + t["offset"])
            if t["type"] == "BF16":
                want = (raw.view("<u2").astype(np.uint32) << 16).view(np.float32).reshape(n, k)
                q, sq = C.i8_quantize(want, rec["scale"])
                self.assertTrue(np.array_equal(codes, q), name)
                self.assertTrue(np.array_equal(sc, sq), name)
            else:
                want = ggufq.dequantize(raw, getattr(ggufq.GGMLQuantizationType, t["type"])).reshape(n, k)
            err = np.linalg.norm(got - want) / np.linalg.norm(want)
            self.assertLess(err, 0.05, name)     # Q6_K's rounding; a misplaced row or column would be about 1.4
            self.assertEqual(r["scales_zero"] + r.get("scales_subnormal", 0), 0, name)
        x = C.CheckpointDense(C.Checkpoint(ck)).values("blk.3.attn_q.weight")
        q, _ = C.i8_quantize(x, rec["scale"])
        r = rec["tensors"]["blk.3.attn_q.weight"]
        self.assertTrue(np.array_equal(sec[r["offset"]:r["offset"] + q.size].view(np.int8).reshape(q.shape), q))

    def convert(self, tmp, *args):
        run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), *map(str, args),
                              "--workers", "2"], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout)

    @needs_regex
    def test_beside_built_with_the_pack_and_added_to_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, _ = build(d, "i8")
            tokenizer_files(d, spec.vocab)
            one, two = Path(tmp) / "one.basalt", Path(tmp) / "two.basalt"
            self.convert(tmp, "--checkpoint", d, "--out", one, "--dense-i8", "both")
            self.check(one, d)
            self.assertEqual(json.loads(ModelFile(str(one)).read("meta"))["dense_i8"]["block"], "row")
            self.convert(tmp, "--checkpoint", d, "--out", two)
            before = two.read_bytes()
            undo = Path(tmp) / "undo"
            self.convert(tmp, "--dense-i8", "both", "--into", two, "--checkpoint", d, "--undo-dir", undo)
            self.check(two, d)
            self.assertEqual(ModelFile(str(two)).read("dense_i8"), ModelFile(str(one)).read("dense_i8"))
            self.convert(tmp, "--roll-back", "--into", two, "--undo-dir", undo)
            self.assertEqual(two.read_bytes(), before)

    @needs_regex
    def test_fp16_scales(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, _ = build(d, "i8")
            tokenizer_files(d, spec.vocab)
            one = Path(tmp) / "one.basalt"
            self.convert(tmp, "--checkpoint", d, "--out", one, "--dense-i8", "both", "--dense-i8-scale", "fp16")
            self.assertEqual(json.loads(ModelFile(str(one)).read("meta"))["dense_i8"]["scale"], "fp16")
            self.check(one, d)

    @needs_regex
    def test_only_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, _ = build(d, "i8")
            tokenizer_files(d, spec.vocab)
            out = {m: Path(tmp) / f"{m}.basalt" for m in ("both", "only")}
            for m, path in out.items():
                self.convert(tmp, "--checkpoint", d, "--out", path, "--dense-i8", m)
            both, only = (ModelFile(str(out[m])) for m in ("both", "only"))
            self.assertEqual(both.read("dense_i8"), only.read("dense_i8"))
            mb, mo = (json.loads(m.read("meta")) for m in (both, only))
            gone = set(mb["dense_i8"]["tensors"])
            self.assertIn("blk.3.attn_q.weight", gone)
            self.assertIn("blk.3.indexer.q_proj.weight", gone)
            self.assertIn("blk.2.hc_attn_down.weight", gone)
            # the BF16 mixing matrices (hc8) and the indexer's BF16 q and k stay; the draft layer's (mtp.) never were gguf
            gone = {n for n in gone if ".hc_" not in n and ".indexer." not in n and not n.startswith("mtp.")}
            self.assertEqual(set(mo["tensors"]), set(mb["tensors"]) - gone)
            self.assertTrue(mo["dense_i8"]["only_copy"])
            self.assertLess(only.section("gguf")[1], both.section("gguf")[1])
            self.assertEqual(only.read("hc8"), both.read("hc8"))

    @needs_regex
    def test_splice_into_a_built_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, _ = build(d, "i8")
            tokenizer_files(d, spec.vocab)
            plain, only, spliced = (Path(tmp) / f"{m}.basalt" for m in ("plain", "only", "spliced"))
            self.convert(tmp, "--checkpoint", d, "--out", plain)
            self.convert(tmp, "--checkpoint", d, "--out", only, "--dense-i8", "only")
            self.convert(tmp, "--dense-i8", "only", "--splice", plain, "--checkpoint", d, "--out", spliced)
            p, o, s = (ModelFile(str(x)) for x in (plain, only, spliced))
            mp, mo, ms = (json.loads(m.read("meta")) for m in (p, o, s))
            self.assertEqual(s.read("dense_i8"), o.read("dense_i8"))
            self.assertEqual(ms["dense_i8"], mo["dense_i8"])
            self.assertEqual(set(ms["tensors"]), set(mo["tensors"]))
            for name in p.names():         # every section but gguf and meta as BASE has it
                if name not in ("gguf", "meta"):
                    self.assertEqual(s.sections[name][2], p.sections[name][2], name)
            pg, sg = p.section("gguf")[0], s.section("gguf")[0]
            for name, t in ms["tensors"].items():
                self.assertEqual(t["offset"] % 4096, 0)
                b = mp["tensors"][name]
                self.assertEqual({**t, "offset": 0}, {**b, "offset": 0}, name)
                self.assertEqual(np.fromfile(str(spliced), np.uint8, count=t["bytes"], offset=sg + t["offset"]).tobytes(),
                                 np.fromfile(str(plain), np.uint8, count=b["bytes"], offset=pg + b["offset"]).tobytes(), name)
            self.assertEqual({k: v for k, v in ms.items() if k not in ("tensors", "dense_i8")},
                             {k: v for k, v in mp.items() if k != "tensors"})
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--dense-i8", "only",
                                  "--splice", spliced, "--checkpoint", d, "--out", Path(tmp) / "again.basalt"],
                                 capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("int8 dense copy already", run.stderr)

    @needs_regex
    def test_splice_a_new_ple_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, _ = build(d, "i8")
            tokenizer_files(d, spec.vocab)
            fresh, stale, spliced = (Path(tmp) / f"{m}.basalt" for m in ("fresh", "stale", "spliced"))
            self.convert(tmp, "--checkpoint", d, "--out", fresh, "--ple-q", "iq4_nl")
            # BASE: the same pack with other bytes in its table
            shutil.copyfile(fresh, stale)
            f = ModelFile(str(stale))
            t = json.loads(f.read("meta"))["tensors"]["per_layer_token_embd.weight"]
            with open(stale, "r+b") as out:
                out.seek(f.section("gguf")[0] + t["offset"])
                out.write(b"\0" * t["bytes"])
            self.convert(tmp, "--splice", stale, "--ple-q", "iq4_nl", "--checkpoint", d, "--out", spliced)
            a, s = ModelFile(str(fresh)), ModelFile(str(spliced))
            self.assertEqual(s.names(), a.names())
            for name in a.names():
                self.assertEqual(s.section(name), a.section(name), name)
                self.assertEqual(s.read(name), a.read(name), name)
            self.assertTrue(s.verify("gguf") and s.verify("meta"))
            # another row format: the table's record changes, every other tensor keeps its bytes
            for q in ("q8_0",):
                built, other = Path(tmp) / f"{q}.basalt", Path(tmp) / f"{q}-spliced.basalt"
                self.convert(tmp, "--checkpoint", d, "--out", built, "--ple-q", q)
                self.convert(tmp, "--splice", fresh, "--ple-q", q, "--checkpoint", d, "--out", other)
                b_, o_ = ModelFile(str(built)), ModelFile(str(other))
                for name in b_.names():
                    self.assertEqual(o_.read(name), b_.read(name), (q, name))

    def test_rounding_against_the_stored_scale(self):
        x = np.zeros((2, 256), np.float32)
        x[0, :4] = [127.0, -63.5, 0.5, -0.5]
        x[1, 0], x[1, 200] = 254.0, 1.0
        q, s = C.i8_quantize(x)
        self.assertEqual((s.dtype, s.tolist()), (np.float32, [1.0, 2.0]))     # one scale per row
        self.assertEqual(q[0, :4].tolist(), [127, -64, 0, 0])      # ties to even
        self.assertEqual((q[1, 0], q[1, 200]), (127, 0))
        y = np.zeros((1, 128), np.float32)
        y[0, :2] = [1.0, 0.3]
        q16, s16 = C.i8_quantize(y, "fp16")
        t = np.float32(np.float16(np.float32(1.0) / np.float32(127)))
        self.assertEqual((s16.dtype, q16[0, :2].tolist()), (np.float16, [min(127, int(np.rint(1.0 / t))),
                                                                       int(np.rint(np.float32(0.3) / t))]))
        z, sz = C.i8_quantize(np.full((1, 128), 1e-12, np.float32), "fp16")      # underflows FP16: codes 0
        self.assertEqual((sz.tolist(), int(np.abs(z).max())), ([0.0], 0))


@needs_regex
class SpliceDraftLayerTest(unittest.TestCase):
    """--splice PACK --mtp --checkpoint DIR: a --one-copy pack takes the draft layer of a checkpoint whose mtp.* tensors
    changed and is then, byte for byte, the pack the whole recipe builds from that checkpoint."""

    def setUp(self):
        import copy
        cfg = copy.deepcopy(FIXTURE["base"])
        cfg["config"].get("text_config", cfg["config"])["shared_expert_intermediate_size"] = 128   # whole int8 blocks
        FIXTURE["i8"] = cfg
        self.addCleanup(FIXTURE.pop, "i8")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def checkpoint(self, where: str, seed: int, wide: bool = False) -> Path:
        """The tiny checkpoint as `where`/ck with a draft layer in a shard of its own; `seed` picks the layer's values."""
        d = self.tmp / where / "ck"
        d.mkdir(parents=True)
        spec, _ = build(d, "i8")
        (d / "model-00001-of-00001.safetensors").rename(d / "model-00001-of-00002.safetensors")
        tokenizer_files(d, spec.vocab)
        h, ff, ne, r, hd = spec.hidden, spec.moe_ff, spec.experts, spec.hc_lowrank, spec.hc_dim
        shapes = {"mtp.fc_embedding.weight": (2 * h if wide else h, h),                 # Q8_0
                  "mtp.hyper_connection_mixer.hc_norm.weight": (hd,),                   # F32, +1
                  "mtp.layers.0.mlp.gate.weight": (ne, h),                              # BF16 as it is
                  "mtp.layers.0.self_attn.q_proj.weight": (h, h),
                  "mtp.layers.0.mlp.experts.gate_up_proj": (ne, 2 * ff, h),
                  "mtp.layers.0.mlp.experts.down_proj": (ne, h, ff)}
        for n in ("hyper_connection_mixer", "layers.0.attn_hyper_connection", "layers.0.mlp_hyper_connection"):
            shapes[f"mtp.{n}.input_mix_weight_down.weight"] = (r, hd)                   # hc_fp8 alone after --one-copy
            shapes[f"mtp.{n}.input_mix_weight_up.weight"] = (hd, r)
        rng = np.random.default_rng(seed)
        write_safetensors(d / "model-00002-of-00002.safetensors",
                          {n: ("BF16", shp, bf16((rng.integers(-64, 64, size=shp) / 64).astype(np.float32)).tobytes())
                           for n, shp in shapes.items()})
        return d

    def convert(self, *args, ok: bool = True) -> str:
        run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), *map(str, args),
                              "--workers", "2"], capture_output=True, text=True)
        self.assertEqual(run.returncode == 0, ok, run.stderr + run.stdout)
        return run.stderr

    def recipe(self, d: Path) -> dict:
        """The published recipe's packs from `d`, by step."""
        out = {k: d.parent / f"{k}.basalt" for k in ("base", "i8", "head", "one")}
        self.convert("--checkpoint", d, "--out", out["base"])
        self.convert("--checkpoint", d, "--dense-i8", "only", "--splice", out["base"], "--out", out["i8"])
        self.convert("--checkpoint", d, "--splice", out["i8"], "--head-i8", "--hc-fp8", "--out", out["head"])
        self.convert("--one-copy", "--splice", out["head"], "--out", out["one"])
        return out

    def test_the_spliced_pack_is_the_rebuilt_one(self):
        old, new = self.recipe(self.checkpoint("a", 1)), self.recipe(self.checkpoint("b", 2))
        a, b = ModelFile(str(old["one"])), ModelFile(str(new["one"]))
        changed = {n for n in a.names() if a.sections[n] != b.sections[n]}
        self.assertEqual(changed, {"mtp/dense", "mtp/experts", "hc_fp8", "meta"})
        self.assertNotIn("input_mix_weight", a.read("mtp/dense.index").decode())       # the matrices are hc_fp8's alone
        spliced = self.tmp / "spliced.basalt"
        self.convert("--splice", old["one"], "--mtp", "--checkpoint", self.tmp / "b" / "ck", "--out", spliced)
        self.assertEqual(spliced.read_bytes(), new["one"].read_bytes())
        # the other tensors of hc_fp8 are the old pack's bytes
        draft_at = min(e["codes"] for n, e in json.loads(a.read("meta"))["hc_fp8"]["tensors"].items() if n.startswith("mtp."))
        self.assertGreater(draft_at, 0)
        self.assertEqual(ModelFile(str(spliced)).read("hc_fp8")[:draft_at], a.read("hc_fp8")[:draft_at])
        # the pack's own checkpoint gives the pack back
        same = self.tmp / "same.basalt"
        self.convert("--splice", old["one"], "--mtp", "--checkpoint", self.tmp / "a" / "ck", "--out", same)
        self.assertEqual(same.read_bytes(), old["one"].read_bytes())
        # the shard with the draft layer is all --mtp reads beside config.json
        part = self.tmp / "part" / "ck"
        part.mkdir(parents=True)
        for f in ("config.json", "model-00002-of-00002.safetensors"):
            shutil.copyfile(self.tmp / "b" / "ck" / f, part / f)
        alone = self.tmp / "alone.basalt"
        self.convert("--splice", old["one"], "--mtp", "--checkpoint", part, "--out", alone)
        self.assertEqual(alone.read_bytes(), new["one"].read_bytes())

    def test_refusals(self):
        old = self.recipe(self.checkpoint("a", 1))
        out = self.tmp / "out.basalt"
        for step in ("base", "i8", "head"):          # the draft layer's matrices or rows are still in other sections
            err = self.convert("--splice", old[step], "--mtp", "--checkpoint", self.tmp / "a" / "ck", "--out", out, ok=False)
            self.assertIn("--one-copy pack", err, step)
        err = self.convert("--splice", old["one"], "--mtp", "--checkpoint", self.checkpoint("w", 1, wide=True), "--out", out,
                           ok=False)
        self.assertIn("mtp/dense.index would change", err)
        err = self.convert("--splice", old["one"], "--mtp", "--out", out, ok=False)
        self.assertIn("--mtp takes --splice, --checkpoint and --out", err)
        err = self.convert("--mtp", "--checkpoint", self.tmp / "a" / "ck", "--out", out, ok=False)
        self.assertIn("--mtp takes --splice, --checkpoint and --out", err)
        self.assertFalse(out.exists())


class Qwen4TokenizerTest(unittest.TestCase):
    """Qwen4's tokenizer.json sets ignore_merges (tiktoken-encoded) and may sit in tokenizer-compat/: the pack names `qwen4`."""

    def kv(self, compat: bool, ignore_merges: bool):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, _ = build(d)
            tokenizer_files(d, spec.vocab)
            tj = json.loads((d / "tokenizer.json").read_text())
            tj["model"]["ignore_merges"] = ignore_merges
            if compat:
                (d / "tokenizer-compat").mkdir()
                (d / "tokenizer-compat" / "tokenizer.json").write_text(json.dumps(tj))
                (d / "tokenizer.json").unlink()
            else:
                (d / "tokenizer.json").write_text(json.dumps(tj))
            return C.tokenizer_kv(C.Checkpoint(d), n_vocab=spec.vocab)

    def test_ignore_merges_names_qwen4(self):
        self.assertEqual(self.kv(False, True)["tokenizer.ggml.pre"], "qwen4")

    def test_compat_directory_is_read(self):
        self.assertEqual(self.kv(True, True)["tokenizer.ggml.pre"], "qwen4")

    def test_without_ignore_merges_it_stays_qwen35(self):
        self.assertEqual(self.kv(False, False)["tokenizer.ggml.pre"], "qwen35")


@needs_regex
class NoPleTest(unittest.TestCase):
    """A Qwen4-MoE config without per-layer embeddings (ple_layer_ids empty, transformers' default): a pack without the n-gram
    table and without any ple key."""

    def test_pack_without_ple(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            spec, _ = build(d, "nople")
            tokenizer_files(d, spec.vocab)
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d),
                                  "--out", str(out), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            meta = json.loads(ModelFile(str(out)).read("meta"))
            self.assertNotIn("per_layer_token_embd.weight", meta["tensors"])
            self.assertEqual([k for k in meta["gguf_kv"] if k.startswith("qwen4exp.ple.") and k != "qwen4exp.ple.eos_token_id"
                              and k != "qwen4exp.ple.image_token_id"], [])
            self.assertEqual(meta["conversions"]["tensors"], [])


@needs_regex
class SeveralPleLayersPackTest(unittest.TestCase):
    def test_pack_has_a_table_per_layer(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            spec, _ = build(d, "deep")
            tokenizer_files(d, spec.vocab)
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d),
                                  "--out", str(out), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            t = json.loads(ModelFile(str(out)).read("meta"))["tensors"]
            for k in range(len(spec.ple_layers)):
                name = "per_layer_token_embd.weight" if k == 0 else f"per_layer_token_embd.{k}.weight"
                self.assertEqual(t[name]["shape"], [spec.ple_head_dim, spec.ple_rows(k)], name)


class DensePackTest(unittest.TestCase):
    """transformers' dense `qwen4` (tiny config pinned to its checkpoint): a qwen4exp pack (as llama.cpp converts it) with a gated MLP in each layer
    and no experts, drafter, vision or n-gram sections."""

    @needs_regex
    def test_pack_from_the_checkpoint_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            spec, _ = build(d, "dense")
            tokenizer_files(d, spec.vocab)
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d),
                                  "--out", str(out), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            mf = ModelFile(str(out))
            names = set(mf.names())
            self.assertTrue({"dense", "dense.index", "gguf", "hc8", "meta"} <= names)
            self.assertFalse([n for n in names if n.startswith(("experts", "mtp/", "vision/"))])
            meta = json.loads(mf.read("meta"))
            kv = meta["gguf_kv"]
            self.assertEqual(kv["general.architecture"], "qwen4exp")
            self.assertEqual(kv["qwen4exp.feed_forward_length"], spec.dense_ff)
            self.assertEqual(kv["qwen4exp.block_count"], spec.layers)
            self.assertFalse([k for k in kv if ".expert" in k or ".ple." in k])
            t = meta["tensors"]
            self.assertNotIn("per_layer_token_embd.weight", t)
            self.assertEqual(t["blk.0.ffn_gate.weight"]["shape"], [spec.hidden, spec.dense_ff])
            self.assertEqual(t["blk.3.ffn_down.weight"]["shape"], [spec.dense_ff, spec.hidden])
            self.assertFalse([n for n in t if "ffn_gate_inp" in n or "shexp" in n])
            self.assertIsNone(meta["checkpoint"]["experts"])

    def test_missing_mlp_tensor_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            build(d, "dense", drop=(PREFIX + "layers.2.mlp.up_proj.weight",))
            with self.assertRaisesRegex(S.ConvertError, "ffn_up"):
                C.CheckpointDense(C.Checkpoint(d))


class DenseMlpNvfp4Test(unittest.TestCase):
    """--mlp-nvfp4 on a dense Qwen4 checkpoint: the MLP's three matrices as NVFP4_PLANES with their `.scale`, a BF16 source
    rounded once as checkpoint_qwen35's FP4Q rounds it, an NVFP4 source's codes and group scales kept; the other
    projections as without it."""

    CFG = {**FIXTURE["dense"]["config"], "intermediate_size": 512}   # the planes take K in 256s

    def planes(self, dn, name, rows, K):
        with multiprocessing.Pool(2) as pool:
            b = b"".join(dn.chunks(name, pool))
        self.assertEqual(len(b), rows * K // 64 * 36)
        return np.frombuffer(b[:rows * K // 2], np.uint8).reshape(rows, K // 2), np.frombuffer(b[rows * K // 2:], np.uint8)

    def test_bf16_mlp_is_rounded_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _, vals = build(d, "dense", config=self.CFG)
            dn = C.CheckpointDense(C.Checkpoint(d), mlp_nvfp4=True)
            for role, src in (("ffn_gate", "gate_proj"), ("ffn_up", "up_proj"), ("ffn_down", "down_proj")):
                name = f"blk.1.{role}.weight"
                self.assertEqual((dn.tensors[name].type_name, dn.tensors[name].type_id), ("NVFP4_PLANES", 45))
                x = vals[PREFIX + f"layers.1.mlp.{src}.weight"].astype(np.float32)
                gs = Q35.fp4q_global(float(np.abs(x).max()))
                want_codes, want_sc = Q35.fp4q_rows(x, gs)
                codes, tiles = self.planes(dn, name, *x.shape)
                np.testing.assert_array_equal(codes, want_codes)
                np.testing.assert_array_equal(tiles, Q35.nvfp4_scale_tiles(want_sc))
                self.assertEqual(dn.tensors[f"blk.1.{role}.scale"].type_name, "F32")
                self.assertEqual(dn.bytes(f"blk.1.{role}.scale").view("<f4")[0], np.float32(gs))
            self.assertEqual(dn.tensors["blk.0.attn_qkv.weight"].type_name, "Q6_K")

    def test_nvfp4_mlp_keeps_its_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            mlp = [PREFIX + f"layers.{l}.mlp.{p}_proj.weight" for l in range(4) for p in ("gate", "up", "down")]
            spec, _ = build(d, "dense", drop=tuple(mlp), config=self.CFG)
            rng = np.random.default_rng(5)
            tens, want = {}, {}
            for n in mlp:
                rows, K = (spec.hidden, spec.dense_ff) if ".down_proj." in n else (spec.dense_ff, spec.hidden)
                codes = rng.integers(0, 256, (rows, K // 2), np.uint8)
                sc = rng.integers(1, 0x70, (rows, K // 16), np.uint8)
                p = n[:-len("weight")]
                tens[n] = ("U8", (rows, K // 2), codes.tobytes())
                tens[p + "weight_scale"] = ("F8_E4M3", (rows, K // 16), sc.tobytes())
                tens[p + "weight_scale_2"] = ("F32", (), np.float32(0.003).tobytes())
                want[n] = (codes, sc)
            write_safetensors(d / "model-00002-of-00002.safetensors", tens)
            dn = C.CheckpointDense(C.Checkpoint(d), mlp_nvfp4=True)
            for name, src in (("blk.2.ffn_up.weight", "layers.2.mlp.up_proj.weight"),
                              ("blk.3.ffn_down.weight", "layers.3.mlp.down_proj.weight")):
                codes, sc = want[PREFIX + src]
                got, tiles = self.planes(dn, name, codes.shape[0], codes.shape[1] * 2)
                np.testing.assert_array_equal(got, codes)
                np.testing.assert_array_equal(tiles, Q35.nvfp4_scale_tiles(sc))
                self.assertEqual(dn.bytes(name[:-len("weight")] + "scale").view("<f4")[0], np.float32(0.003))

    def test_a_width_off_the_tiles_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            build(d, "dense")   # MLP 384: K of the down product not a multiple of 256
            with self.assertRaisesRegex(S.ConvertError, "NVFP4 planes"):
                C.CheckpointDense(C.Checkpoint(d), mlp_nvfp4=True)


class Fp8PleTableRecordTest(unittest.TestCase):
    """The conversion record names what the pack actually holds: the rows' format, the scale's dtype, and how each
    row format is reached. A pack built with `--ple-q iq4_nl` used to record Q8_0 rows read from a BF16 scale, and
    `meta.conversions` is what a pack reader trusts to tell one table from another."""

    def table(self, scale_dtype: str, quant: str):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        dim, rows = 128, 4
        stem = PREFIX + "layers.0.ple.ple_embedding.ngram_embedding."
        scale = np.array([0.5], np.float32)
        tens = {stem + "shard_0.weight": ("F8_E4M3", (rows, dim), np.full((rows, dim), 0x38, np.uint8).tobytes()),
                stem + "weight_scale": (scale_dtype, (1,),
                                        bf16(scale).tobytes() if scale_dtype == "BF16" else scale.tobytes())}
        write_safetensors(d / "model-00001-of-00001.safetensors", tens)
        return S.PleFp8([d / "model-00001-of-00001.safetensors"], quant=quant, dim=dim)

    def test_iq4_nl_rows_and_their_method_are_recorded(self):
        ple = self.table("F32", "iq4_nl")
        self.assertEqual((ple.type_name, ple.conversion["dst_type"]), ("IQ4_NL", "IQ4_NL"))
        self.assertIn("IQ4_NL", ple.conversion["method"])
        self.assertIn("signed scale", ple.conversion["method"])   # not the q8_0 rounding

    def test_q8_0_rows_keep_the_reference_rounding(self):
        self.assertIn("ggml reference rounding", self.table("BF16", "q8_0").conversion["method"])

    def test_the_record_names_the_scale_dtype_it_read(self):
        for scale_dtype in ("F32", "BF16"):
            ple = self.table(scale_dtype, "q8_0").conversion
            self.assertEqual(ple["scale_dtype"], scale_dtype)
            self.assertIn(f"{scale_dtype} scale", ple["method"])   # the method interpolates the dtype, not a literal

    def test_a_scale_of_another_form_is_refused(self):
        with self.assertRaisesRegex(S.ConvertError, "BF16 or F32"):
            self.table("F16", "q8_0")   # refuse the scale by dtype, before reading its bytes


if __name__ == "__main__":
    unittest.main()
