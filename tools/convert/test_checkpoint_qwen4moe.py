"""checkpoint.py on a Qwen4-MoE checkpoint at the geometry of the tiny reference models (transformers' Qwen4MoeConfig, see
testdata/qwen4moe_tiny.json): every tensor of the config, built from qwen4moe_spec, goes through the same readers as
Flash-Next's. The checkpoint stores BF16 dense tensors and NVFP4 experts, the layout of NVIDIA's exports.

    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_qwen4moe.py'"""
import json
import multiprocessing
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint as C  # noqa: E402
import model_sections as S  # noqa: E402
import qwen4moe_spec as Q  # noqa: E402
import test_checkpoint_qwen35 as Q35T  # noqa: E402
from model_file import ModelFile, append_section  # noqa: E402
from test_checkpoint import bf16, needs_regex, write_safetensors  # noqa: E402

FIXTURE = json.loads((Path(__file__).resolve().parent / "testdata" / "qwen4moe_tiny.json").read_text())
PREFIX = "model.language_model."


def build(d: Path, variant: str = "base", seed: int = 0, drop=(), experts: str = "nvfp4", extra=()):
    """Writes the variant's checkpoint (config, tokenizer, one shard) and returns (spec, values of the BF16 tensors).
    `experts`: "nvfp4" (random codes), "bf16" (per-expert BF16 matrices), "fused" (transformers' fused BF16 tensors) or
    "fp8" / "fp8bf16" (Qwen's block FP8: E4M3 codes and 128 x 128 `weight_scale_inv` in F32 / BF16); the BF16 experts'
    values are in the returned dict, the FP8 ones' decoded values under their weight names."""
    cfg = FIXTURE[variant]["config"]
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
    tens.update(extra)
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
    """Standalone Qwen4 MoE packs with and without an embedded drafter."""

    def test_pack_from_the_checkpoint_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            spec, _ = build(d)
            tokenizer_files(d, spec.vocab)
            cmd = [sys.executable, str(Path(__file__).with_name("convert.py")), "--checkpoint", str(d), "--workers", "2"]
            run = subprocess.run([*cmd, "--out", str(out)], capture_output=True, text=True)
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
            other = Path(tmp) / "omitted.basalt"
            again = subprocess.run([*cmd, "--out", str(other), "--no-checkpoint-mtp"], capture_output=True, text=True)
            self.assertEqual(again.returncode, 0, again.stderr)
            omitted = ModelFile(str(other))
            self.assertEqual(omitted.names(), mf.names())
            for name in names:
                self.assertEqual(mf.read(name), omitted.read(name), name)

    def test_omit_embedded_mtp_preserves_target_sections(self):
        for sidecar in (True, False):
            with self.subTest(sidecar=sidecar):
                self.check_omitted_mtp(sidecar)

    def check_omitted_mtp(self, sidecar):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "ck"
            src.mkdir()
            spec = Q.Spec.from_text_config(FIXTURE["base"]["config"])
            h, ff, ne = spec.hidden, spec.moe_ff, spec.experts
            tensors = {}
            for name, shape in (("mtp.norm.weight", (h,)),
                                ("mtp.layers.0.mlp.experts.gate_up_proj", (ne, 2 * ff, h)),
                                ("mtp.layers.0.mlp.experts.down_proj", (ne, h, ff))):
                tensors[name] = ("BF16", shape, bf16(np.ones(shape, dtype=np.float32)).tobytes())
            build(src, extra=() if sidecar else tensors)
            tokenizer_files(src, spec.vocab)
            if sidecar:
                write_safetensors(src / "draft.safetensors", tensors)
            cmd = [sys.executable, str(Path(__file__).with_name("convert.py")), "--checkpoint", str(src), "--workers", "1"]
            full, target = Path(tmp) / "full.basalt", Path(tmp) / "target.basalt"
            for out, options in ((full, []), (target, ["--no-checkpoint-mtp"])):
                run = subprocess.run([*cmd, "--out", str(out), *options], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            self.assertLess(target.stat().st_size, full.stat().st_size)
            before, after = ModelFile(str(full)), ModelFile(str(target))
            self.assertTrue({"mtp/dense", "mtp/dense.index", "mtp/experts"} <= set(before.names()))
            self.assertEqual(set(after.names()), {name for name in before.names() if not name.startswith("mtp/")})
            meta = json.loads(before.read("meta"))
            self.assertIsNotNone(meta["mtp"])
            shard = "model-00001-of-00001.safetensors"
            expected = ["draft.safetensors", shard] if sidecar else [shard]
            self.assertCountEqual([s["path"] for s in meta["sources"]], expected)
            meta["sources"] = [s for s in meta["sources"] if s["path"] == shard]
            meta["mtp"] = None
            self.assertEqual(json.loads(after.read("meta")), meta)
            for name in set(after.names()) - {"meta"}:
                self.assertEqual(after.read(name), before.read(name), name)

    def test_omit_mtp_requires_a_standalone_moe_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            cmd = [sys.executable, str(Path(__file__).with_name("convert.py")), "--checkpoint", tmp,
                   "--out", str(src / "out.basalt"), "--no-checkpoint-mtp"]
            for kind, options in (("qwen4", []), ("gemma4", []), ("qwen4_moe", ["--sections-from", "base.basalt"]),
                                  ("qwen4_moe", ["--requant-dense-q6k", "base.basalt"]),
                                  ("qwen4_moe", ["--drafter", tmp]), ("qwen4_moe", ["--dflash2", tmp]),
                                  ("qwen4_moe", ["--splice", "base.basalt", "--mtp"]),
                                  ("qwen4_moe", ["--into", "base.basalt", "--dense-i8", "both"])):
                with self.subTest(kind=kind, options=options):
                    (src / "config.json").write_text(json.dumps({"model_type": kind}))
                    run = subprocess.run([*cmd, *options], capture_output=True, text=True)
                    self.assertEqual(run.returncode, 2)
                    self.assertIn("error: --no-checkpoint-mtp", run.stderr)

    def test_pack_with_sections_from_uses_config_ple_head_dim(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, base, out = Path(tmp) / "ck", Path(tmp) / "base.basalt", Path(tmp) / "out.basalt"
            d.mkdir()
            spec, _ = build(d)
            self.assertNotEqual(spec.ple_head_dim, S.PLE_DIM)
            tokenizer_files(d, spec.vocab)
            conv = str(Path(__file__).resolve().parent / "convert.py")
            r1 = subprocess.run([sys.executable, conv, "--checkpoint", str(d), "--out", str(base), "--workers", "2"],
                                capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)
            r2 = subprocess.run([sys.executable, conv, "--sections-from", str(base), "--checkpoint", str(d),
                                 "--out", str(out), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, r2.stderr + r2.stdout)
            meta = json.loads(ModelFile(str(out)).read("meta"))
            self.assertEqual(meta["tensors"]["per_layer_token_embd.weight"]["shape"], [spec.ple_head_dim, spec.ple_rows(0)])
            self.assertEqual(meta["checkpoint"]["sections_from"]["path"], base.name)

    def test_sections_from_copies_dflash2_and_leaves_out_an_mtp_layer_whose_matrices_only_hc_fp8_holds(self):
        # BASE as --one-copy leaves it (test_convert.py has the same for --gguf)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            d, base, out = t / "ck", t / "base.basalt", t / "out.basalt"
            d.mkdir()
            spec, _ = build(d)
            tokenizer_files(d, spec.vocab)
            cmd = [sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d), "--workers", "2"]
            run = subprocess.run([*cmd, "--no-checkpoint-mtp", "--out", str(base)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            meta = json.loads(ModelFile(str(base)).read("meta"))
            meta.update(mtp={"draft_vocab": True}, dflash2={"section": "dflash2", "bytes": 64},
                        hc_fp8={"tensors": {"mtp.attn_hyper_connection.input_mix_weight_down.weight": {}}})
            sections = {"mtp/dense": b"\0" * 64, "mtp/dense.index": b"attn_hyper_connection.hc_norm.weight f32 1 8 0 32\n",
                        "mtp/experts": b"\0" * 64, "mtp/experts.layout": b"# experts\n", "mtp/draft_vocab": b"\1" * 16,
                        "dflash2": bytes(range(64))}
            for i, (name, data) in enumerate(sections.items()):
                (t / "section.bin").write_bytes(data)
                append_section(str(base), name, str(t / "section.bin"), json.dumps(meta).encode(), str(t / f"undo{i}"))
            run = subprocess.run([*cmd, "--sections-from", str(base), "--out", str(out)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            self.assertIn("MTP layer keeps its hyper-connection matrices only in hc_fp8", run.stdout)
            m = ModelFile(str(out))
            new = json.loads(m.read("meta"))
            self.assertTrue({"mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/experts.layout"}.isdisjoint(m.names()))
            self.assertEqual((m.read("dflash2"), m.read("mtp/draft_vocab")), (bytes(range(64)), b"\1" * 16))
            self.assertEqual((new["dflash2"], new["mtp"]), (meta["dflash2"], None))
            self.assertEqual(set(new["checkpoint"]["sections_from"]["copied"]), {"mtp/draft_vocab", "dflash2"})
            run = subprocess.run([*cmd, "--sections-from", str(base), "--mtp-dense", str(t / "section.bin"), "--out",
                                  str(t / "tuned.basalt")], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("MTP layer cannot be copied", run.stderr + run.stdout)
            self.assertFalse((t / "tuned.basalt").exists())

    def test_a_tuned_mtp_dense_is_not_listed_as_copied(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            d, base, out = t / "ck", t / "base.basalt", t / "out.basalt"
            d.mkdir()
            spec, _ = build(d)
            tokenizer_files(d, spec.vocab)
            cmd = [sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d), "--workers", "2"]
            run = subprocess.run([*cmd, "--no-checkpoint-mtp", "--out", str(base)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            meta = json.loads(ModelFile(str(base)).read("meta"))
            meta.update(mtp={"draft_vocab": True})
            sections = {"mtp/dense": b"\0" * 64, "mtp/dense.index": b"attn_hyper_connection.hc_norm.weight f32 1 8 0 32\n",
                        "mtp/experts": b"\0" * 64, "mtp/experts.layout": b"# experts\n", "mtp/draft_vocab": b"\1" * 16}
            for i, (name, data) in enumerate(sections.items()):
                (t / "section.bin").write_bytes(data)
                append_section(str(base), name, str(t / "section.bin"), json.dumps(meta).encode(), str(t / f"undo{i}"))
            (t / "tuned.bin").write_bytes(bytes(range(64)))
            b = ModelFile(str(base))
            for tuned in ([], ["--mtp-dense", str(t / "tuned.bin")]):
                run = subprocess.run([*cmd, "--sections-from", str(base), *tuned, "--force", "--out", str(out)],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
                m = ModelFile(str(out))
                copied = json.loads(m.read("meta"))["checkpoint"]["sections_from"]["copied"]
                self.assertEqual(set(copied), set(sections) - ({"mtp/dense"} if tuned else set()))
                for name in copied:
                    self.assertEqual(m.read(name), b.read(name), name)
                self.assertEqual(m.read("mtp/dense"), bytes(range(64)) if tuned else b"\0" * 64)

    def test_pack_records_hyper_connection_side_file_in_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            hc_key = PREFIX + "layers.0.attn_hyper_connection.hc_norm.weight"
            spec, _ = build(d, drop=(hc_key,))
            sh = spec.tensors()[hc_key]
            write_safetensors(d / "model-00001-weights.safetensors",
                              {hc_key: ("BF16", sh, bytes(2 * int(np.prod(sh))))})
            tokenizer_files(d, spec.vocab)
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d),
                                  "--out", str(out), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            meta = json.loads(ModelFile(str(out)).read("meta"))
            self.assertEqual([s["path"] for s in meta["sources"]],
                             ["model-00001-of-00001.safetensors", "model-00001-weights.safetensors"])

    def test_vision_tower_image_settings_from_either_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            d, qwen35 = t / "ck", t / "qwen35"
            d.mkdir()
            qwen35.mkdir()
            tower = {k: v for k, v in Q35T.Fixture(qwen35).tens.items() if k.startswith("model.visual.")}
            spec, _ = build(d, extra=tower)
            tokenizer_files(d, spec.vocab)
            cfg = json.loads((d / "config.json").read_text())
            (d / "config.json").write_text(json.dumps(dict(cfg, vision_config=Q35T.VISION_CONFIG)))
            settings = {"image_mean": [0.5] * 3, "image_std": [0.25] * 3}

            def convert(out, *options):
                return subprocess.run([sys.executable, str(Path(__file__).with_name("convert.py")), "--checkpoint", str(d), "--out",
                                       str(t / out), "--workers", "2", *options], capture_output=True, text=True)
            packs = []
            for name, content in (("preprocessor_config.json", settings), ("processor_config.json", {"image_processor": settings})):
                (d / name).write_text(json.dumps(content))
                run = convert(name + ".basalt")
                self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
                packs.append(ModelFile(str(t / (name + ".basalt"))).read("vision/mmproj"))
                (d / name).unlink()
            self.assertEqual(*packs)
            before = set(t.iterdir())
            run = convert("neither.basalt")
            self.assertEqual(run.returncode, 1, run.stderr + run.stdout)
            self.assertEqual(run.stderr, f"convert: {d}: the vision tower needs image_mean and image_std in "
                                         "preprocessor_config.json or processor_config.json; --no-vision leaves the tower out\n")
            self.assertEqual(set(t.iterdir()), before)
            run = convert("text.basalt", "--no-vision")
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)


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
