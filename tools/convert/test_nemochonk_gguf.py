"""Unit tests for tools/convert/nemochonk_gguf.py (GDP row reordering, gate logits, and tensor planning)."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "convert"))

from gguf_writer import GGUFWriter  # noqa: E402
import nemochonk_gguf as NG  # noqa: E402


def _bf16_bytes(arr: np.ndarray) -> bytes:
    """Exact BF16 encoding for float32 values with zero low-16-bit mantissa."""
    u = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    return (u >> np.uint32(16)).astype("<u2").tobytes()


def _bf16_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << np.uint32(16)
    return u.view("<f4").reshape(shape)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


class TestNemochonkGguf(unittest.TestCase):
    def test_by_step_perm_matches_pack_layout(self) -> None:
        heads, n_step = 4, 3
        for width in (1, NG.GDP_K, NG.GDP_V):
            perm = NG._by_step_perm(heads, n_step, width)
            # Label each element in GGUF step-major layout (step, head, width) by its (step, head, d) triple.
            gguf = np.arange(heads * n_step * width, dtype=np.int64).reshape(n_step, heads, width)
            got = gguf.reshape(-1)[perm].reshape(heads, n_step, width)
            expected = np.transpose(gguf, (1, 0, 2))
            np.testing.assert_array_equal(got, expected)

    def test_plan_gguf_tensors_gdp_reordering_and_logits(self) -> None:
        heads, n_step, conv_k = 4, 3, 2
        n_embd, n_vocab = 8, 16
        idx_heads, idx_dim = 4, 4
        q_cols = heads * NG.GDP_K
        k_cols = heads * n_step * NG.GDP_K
        v_cols = heads * n_step * NG.GDP_V
        cc = q_cols + k_cols + v_cols

        # Unique row values in BF16 (exact small floats so BF16 round-trips without rounding noise).
        alpha_f32 = np.arange(heads * n_embd, dtype="<f4").reshape(heads, n_embd)
        beta_gguf_ids = (np.arange(n_step)[:, None] * 16 + np.arange(heads)[None, :]).astype("<f4")
        beta_f32 = np.repeat(beta_gguf_ids.reshape(n_step * heads, 1), n_embd, axis=1)

        # Unique BF16 rows for attn_k/v (use float32 values with exact BF16 encodings via uint16 row tags).
        q_raw = np.arange(q_cols * n_embd, dtype="<u2").tobytes()
        k_tags = np.repeat(np.arange(k_cols, dtype="<u2")[:, None], n_embd, axis=1)
        v_tags = np.repeat((np.arange(v_cols, dtype="<u2") + np.uint16(10000))[:, None], n_embd, axis=1)
        gate_raw = bytes(v_cols * n_embd * 2)
        out_raw = bytes(n_embd * v_cols * 2)

        # Conv weights: [cc, conv_k] stored inner-first [conv_k, cc].
        conv_q = np.arange(q_cols * conv_k, dtype="<f4").reshape(q_cols, conv_k)
        conv_k_g = (np.arange(k_cols, dtype="<f4") + 1000.0)[:, None] + np.arange(conv_k, dtype="<f4")[None, :]
        conv_v_g = (np.arange(v_cols, dtype="<f4") + 5000.0)[:, None] + np.arange(conv_k, dtype="<f4")[None, :]
        conv_all = np.concatenate([conv_q, conv_k_g, conv_v_g], axis=0)

        # Pre-evaluated hyper-connection gates and negative ssm_a.
        hc_read = np.array([0.05, 0.5, 0.95], dtype="<f4")
        hc_write = np.array([0.02, 0.8, 1.8], dtype="<f4")
        hc_mix_diag = np.array([0.905, 0.93, 0.98], dtype="<f4")
        hc_mix = np.diag(hc_mix_diag).astype("<f4")
        hc_head = np.array([0.2, 0.6, 0.9], dtype="<f4")
        ssm_a = -np.array([0.1, 1.5, 12.0, 250.0], dtype="<f4")

        gw = GGUFWriter()
        gw.add("general.architecture", "nemochonk")
        gw.add_raw("token_embd.weight", [n_embd, n_vocab], "BF16", bytes(n_vocab * n_embd * 2))
        gw.add_raw("output.weight", [n_embd, n_vocab], "BF16", bytes(n_vocab * n_embd * 2))
        gw.add_f32("output_norm.weight", np.ones(n_embd, dtype="<f4"))
        gw.add_f32("hc_head_read.weight", hc_head)

        p = "blk.0."
        gw.add_f32(p + "attn_norm.weight", np.ones(n_embd, dtype="<f4"))
        gw.add_f32(p + "hc_attn_read.weight", hc_read)
        gw.add_f32(p + "hc_attn_write.weight", hc_write)
        gw.add_f32(p + "hc_attn_mix.weight", hc_mix)
        gw.add_raw(p + "attn_q.weight", [n_embd, q_cols], "BF16", q_raw)
        gw.add_raw(p + "attn_k.weight", [n_embd, k_cols], "BF16", k_tags.tobytes())
        gw.add_raw(p + "attn_v.weight", [n_embd, v_cols], "BF16", v_tags.tobytes())
        gw.add_raw(p + "attn_gate.weight", [n_embd, v_cols], "BF16", gate_raw)
        gw.add_raw(p + "attn_output.weight", [v_cols, n_embd], "BF16", out_raw)
        gw.add_raw(p + "ssm_alpha.weight", [n_embd, heads], "BF16", _bf16_bytes(alpha_f32))
        gw.add_raw(p + "ssm_beta.weight", [n_embd, heads * n_step], "BF16", _bf16_bytes(beta_f32))
        gw.add_raw(p + "ssm_conv1d.weight", [conv_k, cc], "F32", conv_all.tobytes())
        gw.add_f32(p + "ssm_a.weight", ssm_a)
        gw.add_f32(p + "ssm_dt.bias", np.zeros(heads, dtype="<f4"))
        gw.add_f32(p + "ssm_norm.weight", np.ones(v_cols, dtype="<f4"))

        with tempfile.TemporaryDirectory() as td:
            gguf_path = pathlib.Path(td) / "tiny.gguf"
            gw.write(gguf_path)

            src = NG._SourceMap([gguf_path])
            pattern, mixers = NG._reconstruct_pattern(src, 1)
            self.assertEqual(pattern, "M")
            plan = NG._plan_gguf_tensors(src, mixers, heads, n_step, n_embd, n_vocab, idx_heads, idx_dim)
            produced = {name: (tid, shape, fn()) for name, tid, shape, fn, _ in plan}

        # 1. gdp_ab: alpha untouched, beta reordered from (step, head) to (head, step).
        ab_tid, ab_shape, ab_raw = produced["blk.0.gdp_ab"]
        self.assertEqual(ab_tid, NG.TYPE_BF16)
        self.assertEqual(ab_shape, [n_embd, heads * (1 + n_step)])
        ab = _bf16_to_f32(ab_raw, (heads * (1 + n_step), n_embd))
        np.testing.assert_array_equal(ab[:heads], alpha_f32)
        beta_got = ab[heads:].reshape(heads, n_step, n_embd)
        beta_exp = np.transpose(beta_f32.reshape(n_step, heads, n_embd), (1, 0, 2))
        np.testing.assert_array_equal(beta_got, beta_exp)

        # 2. gdp_k and gdp_v reordered byte-for-byte from (step, head, width) to (head, step, width).
        k_got = np.frombuffer(produced["blk.0.gdp_k"][2], dtype="<u2").reshape(heads, n_step, NG.GDP_K, n_embd)
        k_exp = np.transpose(k_tags.reshape(n_step, heads, NG.GDP_K, n_embd), (1, 0, 2, 3))
        np.testing.assert_array_equal(k_got, k_exp)

        v_got = np.frombuffer(produced["blk.0.gdp_v"][2], dtype="<u2").reshape(heads, n_step, NG.GDP_V, n_embd)
        v_exp = np.transpose(v_tags.reshape(n_step, heads, NG.GDP_V, n_embd), (1, 0, 2, 3))
        np.testing.assert_array_equal(v_got, v_exp)

        # 3. gdp_conv: Q unchanged, K and V slices reordered.
        conv_got = np.frombuffer(produced["blk.0.gdp_conv"][2], dtype="<f4").reshape(cc, conv_k)
        np.testing.assert_array_equal(conv_got[:q_cols], conv_q)
        np.testing.assert_array_equal(
            conv_got[q_cols:q_cols + k_cols].reshape(heads, n_step, NG.GDP_K, conv_k),
            np.transpose(conv_k_g.reshape(n_step, heads, NG.GDP_K, conv_k), (1, 0, 2, 3)),
        )
        np.testing.assert_array_equal(
            conv_got[q_cols + k_cols:].reshape(heads, n_step, NG.GDP_V, conv_k),
            np.transpose(conv_v_g.reshape(n_step, heads, NG.GDP_V, conv_k), (1, 0, 2, 3)),
        )

        # 4. gdp_a_log == log(-ssm_a).
        a_log = np.frombuffer(produced["blk.0.gdp_a_log"][2], dtype="<f4")
        np.testing.assert_allclose(a_log, np.log(-ssm_a), rtol=1e-6, atol=1e-6)

        # 5. hc_* logits invert streams.cu's forward gate equations.
        rd_logit = np.frombuffer(produced["blk.0.attn_read"][2], dtype="<f4")
        wr_logit = np.frombuffer(produced["blk.0.attn_write"][2], dtype="<f4")
        rt_logit = np.frombuffer(produced["blk.0.attn_retain"][2], dtype="<f4")
        hd_logit = np.frombuffer(produced["readout"][2], dtype="<f4")
        np.testing.assert_allclose(_sigmoid(rd_logit), hc_read, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(2.0 * _sigmoid(wr_logit), hc_write, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(1.0 - NG.MAX_FORGET * _sigmoid(-rt_logit), hc_mix_diag, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(_sigmoid(hd_logit), hc_head, rtol=1e-6, atol=1e-6)

    def test_gguf_kv_preserves_sampling_or_falls_back_to_mistral5_defaults(self) -> None:
        base_meta = {
            "general.name": "Tiny NemoChonk",
            "nemochonk.embedding_length": 8,
            "nemochonk.vocab_size": 16,
            "nemochonk.context_length": 1024,
            "nemochonk.attention.layer_norm_rms_epsilon": 1e-5,
            "nemochonk.attention.head_count": 4,
            "nemochonk.attention.key_length": 8,
            "nemochonk.attention.indexer.head_count": 2,
            "nemochonk.attention.indexer.key_length": 4,
            "nemochonk.attention.indexer.top_k": 8,
            "nemochonk.attention.layer_norm_epsilon": 1e-6,
            "nemochonk.ssm.group_count": 4,
            "nemochonk.ssm.conv_kernel": 2,
            "nemochonk.hyper_connection.count": 3,
            "nemochonk.expert_count": 8,
            "nemochonk.expert_used_count": 2,
            "nemochonk.moe_latent_size": 4,
            "nemochonk.expert_weights_scale": 3.16,
        }
        src_with = type("_Src", (), {"meta": {
            **base_meta,
            "general.sampling.temp": 0.7,
            "general.sampling.top_p": 0.95,
            "general.sampling.min_p": 0.01,
            "general.sampling.top_k": 40,
            "general.sampling.penalty_repeat": 1.05,
            "general.sampling.penalty_last_n": 128,
        }})()
        kv_with = NG._gguf_kv(src_with, "M", 3, 16, 8)
        self.assertEqual(kv_with["general.sampling.temp"], 0.7)
        self.assertEqual(kv_with["general.sampling.top_p"], 0.95)
        self.assertEqual(kv_with["general.sampling.min_p"], 0.01)
        self.assertEqual(kv_with["general.sampling.top_k"], 40)
        self.assertEqual(kv_with["general.sampling.penalty_repeat"], 1.05)
        self.assertEqual(kv_with["general.sampling.penalty_last_n"], 128)

        src_without = type("_Src", (), {"meta": dict(base_meta)})()
        kv_without = NG._gguf_kv(src_without, "M", 3, 16, 8)
        self.assertEqual(kv_without["general.sampling.temp"], 1.0)
        self.assertEqual(kv_without["general.sampling.top_p"], 1.0)
        self.assertEqual(kv_without["general.sampling.min_p"], 0.005)
        self.assertNotIn("general.sampling.top_k", kv_without)


if __name__ == "__main__":
    unittest.main()
