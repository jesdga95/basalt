"""Tests for checkpoint_gemma4_config.py and per_layer_config handling in checkpoint_gemma4.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_gemma4 as G  # noqa: E402
import model_sections as S  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402

rng = np.random.default_rng(7)


def bf16_values(shape) -> np.ndarray:
    x = rng.standard_normal(shape).astype(np.float32)
    return (x.view(np.uint32) & 0xFFFF0000).view(np.float32)


class PerLayerConfigTest(unittest.TestCase):
    H, FF, VOCAB, NQ = 128, 128, 16, 2
    HD, GHD, NKV, GNKV = 64, 128, 4, 2
    DH, DFF = 128, 128

    def _write_two_layer_checkpoint(self, d: Path, use_per_layer_config: bool):
        G._AMAX.clear()
        G._ROW_AMAX.clear()
        h, ff, vocab, nq = self.H, self.FF, self.VOCAB, self.NQ
        tens = {}

        def add(name, sh):
            v = bf16_values(sh)
            tens[name] = ("BF16", sh, (v.view(np.uint32) >> 16).astype("<u2").tobytes())

        P = G.TEXT
        add(P + "embed_tokens.weight", (vocab, h))
        add(P + "norm.weight", (h,))
        for l, (hd, nkv, full) in enumerate(((self.HD, self.NKV, False), (self.GHD, self.GNKV, True))):
            L = f"{P}layers.{l}."
            add(L + "input_layernorm.weight", (h,))
            add(L + "self_attn.q_proj.weight", (nq * hd, h))
            add(L + "self_attn.k_proj.weight", (nkv * hd, h))
            if not full:
                add(L + "self_attn.v_proj.weight", (nkv * hd, h))
            add(L + "self_attn.o_proj.weight", (h, nq * hd))
            add(L + "self_attn.q_norm.weight", (hd,))
            add(L + "self_attn.k_norm.weight", (hd,))
            add(L + "post_attention_layernorm.weight", (h,))
            add(L + "pre_feedforward_layernorm.weight", (h,))
            add(L + "mlp.gate_proj.weight", (ff, h))
            add(L + "mlp.up_proj.weight", (ff, h))
            add(L + "mlp.down_proj.weight", (h, ff))
            add(L + "post_feedforward_layernorm.weight", (h,))
            add(L + "layer_scalar", (1,))
        write_safetensors(d / "model-00001-of-00001.safetensors", tens)
        tc = {"model_type": "gemma4_text", "num_hidden_layers": 2, "hidden_size": h, "intermediate_size": ff,
              "vocab_size": vocab, "max_position_embeddings": 1024, "num_attention_heads": nq,
              "num_key_value_heads": self.NKV, "head_dim": self.HD,
              "layer_types": ["sliding_attention", "full_attention"], "enable_moe_block": False,
              "attention_k_eq_v": True, "attention_bias": False, "hidden_size_per_layer_input": 0,
              "num_kv_shared_layers": 0, "use_double_wide_mlp": False, "hidden_activation": "gelu_pytorch_tanh",
              "rms_norm_eps": 1e-6, "sliding_window": 512, "final_logit_softcapping": 30.0,
              "rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                                  "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0,
                                                     "partial_rotary_factor": 0.25}}}
        if use_per_layer_config:
            tc["per_layer_config"] = {"01": {"head_dim": self.GHD, "num_key_value_heads": self.GNKV}}
        else:
            tc["global_head_dim"] = self.GHD
            tc["num_global_key_value_heads"] = self.GNKV
        (d / "config.json").write_text(json.dumps({"model_type": "gemma4", "image_token_id": 1, "text_config": tc}))

    def _write_drafter_checkpoint(self, d: Path, use_per_layer_config: bool):
        dh, dff, vocab, nq = self.DH, self.DFF, self.VOCAB, self.NQ
        tens = {}

        def add(name, sh):
            v = bf16_values(sh)
            tens[name] = ("BF16", sh, (v.view(np.uint32) >> 16).astype("<u2").tobytes())

        P = G.ASSIST
        add(P + "embed_tokens.weight", (vocab, dh))
        add(P + "norm.weight", (dh,))
        add("pre_projection.weight", (dh, 2 * self.H))
        add("post_projection.weight", (self.H, dh))
        for l, hd in enumerate((self.HD, self.GHD)):
            L = f"{P}layers.{l}."
            add(L + "input_layernorm.weight", (dh,))
            add(L + "self_attn.q_proj.weight", (nq * hd, dh))
            add(L + "self_attn.o_proj.weight", (dh, nq * hd))
            add(L + "self_attn.q_norm.weight", (hd,))
            add(L + "post_attention_layernorm.weight", (dh,))
            add(L + "pre_feedforward_layernorm.weight", (dh,))
            add(L + "mlp.gate_proj.weight", (dff, dh))
            add(L + "mlp.up_proj.weight", (dff, dh))
            add(L + "mlp.down_proj.weight", (dh, dff))
            add(L + "post_feedforward_layernorm.weight", (dh,))
            add(L + "layer_scalar", (1,))
        write_safetensors(d / "model.safetensors", tens)
        tc = {"model_type": "gemma4_text", "num_hidden_layers": 2, "num_kv_shared_layers": 2,
              "hidden_size": dh, "intermediate_size": dff, "vocab_size": vocab,
              "num_attention_heads": nq, "num_key_value_heads": self.NKV, "head_dim": self.HD,
              "layer_types": ["sliding_attention", "full_attention"], "enable_moe_block": False,
              "attention_k_eq_v": True, "rms_norm_eps": 1e-6, "sliding_window": 512,
              "rope_parameters": {"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                                  "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0,
                                                     "partial_rotary_factor": 0.25}}}
        if use_per_layer_config:
            tc["per_layer_config"] = {"01": {"head_dim": self.GHD, "num_key_value_heads": self.GNKV}}
        else:
            tc["global_head_dim"] = self.GHD
            tc["num_global_key_value_heads"] = self.GNKV
        (d / "config.json").write_text(json.dumps({
            "model_type": "gemma4_assistant", "backbone_hidden_size": self.H,
            "use_ordered_embeddings": False, "text_config": tc}))
        (d / "generation_config.json").write_text(json.dumps({"num_assistant_tokens": 3}))

    def test_per_layer_config_matches_top_level_global_keys_with_drafter(self):
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            m1, dr1 = Path(t1) / "m", Path(t1) / "dr"
            m2, dr2 = Path(t2) / "m", Path(t2) / "dr"
            for p in (m1, dr1, m2, dr2):
                p.mkdir()
            self._write_two_layer_checkpoint(m1, use_per_layer_config=True)
            self._write_drafter_checkpoint(dr1, use_per_layer_config=True)
            self._write_two_layer_checkpoint(m2, use_per_layer_config=False)
            self._write_drafter_checkpoint(dr2, use_per_layer_config=False)
            ck1, dck1 = C.Checkpoint(m1), C.Checkpoint(dr1, single=True)
            ck2, dck2 = C.Checkpoint(m2), C.Checkpoint(dr2, single=True)
            p1, p2 = G.Plan(ck1, dck1), G.Plan(ck2, dck2)
            self.assertEqual({k: (t.form, t.ne) for k, t in p1.tensors.items()},
                             {k: (t.form, t.ne) for k, t in p2.tensors.items()})
            self.assertEqual(p1.tensors["blk.0.attn_q.weight"].ne, [self.H, self.NQ * self.HD])
            self.assertEqual(p1.tensors["blk.1.attn_q.weight"].ne, [self.H, self.NQ * self.GHD])
            self.assertEqual(p1.tensors["blk.1.attn_k.weight"].ne, [self.H, self.GNKV * self.GHD])
            self.assertEqual(p1.tensors["assistant.blk.1.attn_q.weight"].ne, [self.DH, self.NQ * self.GHD])
            with mock.patch.object(G, "tokenizer_kv", return_value={}):
                kv1 = G.model_kv(ck1, dck1, "Test")
                kv2 = G.model_kv(ck2, dck2, "Test")
            self.assertEqual(kv1, kv2)
            self.assertEqual(kv1["gemma4.attention.key_length"], self.HD)
            self.assertEqual(kv1["gemma4.attention.key_length_full"], self.GHD)
            self.assertEqual(kv1["gemma4.attention.head_count_kv"], self.NKV)
            self.assertEqual(kv1["gemma4.attention.head_count_kv_full"], self.GNKV)
            self.assertEqual(kv1["gemma4.assistant.draft_tokens"], 3)

    def test_per_layer_config_validation_fails_closed(self):
        base = {"num_hidden_layers": 3, "head_dim": 256, "num_key_value_heads": 8, "attention_k_eq_v": True,
                "layer_types": ["sliding_attention", "full_attention", "full_attention"]}
        with self.assertRaisesRegex(S.ConvertError, "missing global_head_dim"):
            G._normalize_text_config(dict(base))
        with self.assertRaisesRegex(S.ConvertError, "full_attention layers disagree on head_dim"):
            G._normalize_text_config({**base, "per_layer_config": {"01": {"head_dim": 512, "num_key_value_heads": 2}}})
        with self.assertRaisesRegex(S.ConvertError, "full_attention layers disagree on num_key_value_heads"):
            G._normalize_text_config({**base, "per_layer_config": {
                "01": {"head_dim": 512, "num_key_value_heads": 2},
                "02": {"head_dim": 512, "num_key_value_heads": 4}}})
        with self.assertRaisesRegex(S.ConvertError, "sliding_attention layer 0 overrides head_dim"):
            G._normalize_text_config({**base, "per_layer_config": {
                "00": {"head_dim": 128},
                "01": {"head_dim": 512, "num_key_value_heads": 2},
                "02": {"head_dim": 512, "num_key_value_heads": 2}}})
        with self.assertRaisesRegex(S.ConvertError, "overrides unsupported key 'num_attention_heads'"):
            G._normalize_text_config({**base, "per_layer_config": {
                "01": {"head_dim": 512, "num_attention_heads": 16},
                "02": {"head_dim": 512}}})
        with self.assertRaisesRegex(S.ConvertError, "global_head_dim \\(256\\) disagrees with per_layer_config \\(512\\)"):
            G._normalize_text_config({**base, "global_head_dim": 256, "per_layer_config": {
                "01": {"head_dim": 512, "num_key_value_heads": 2},
                "02": {"head_dim": 512, "num_key_value_heads": 2}}})
        with self.assertRaisesRegex(S.ConvertError, "without attention_k_eq_v"):
            G._normalize_text_config({**base, "attention_k_eq_v": False, "per_layer_config": {
                "01": {"head_dim": 512, "num_key_value_heads": 2},
                "02": {"head_dim": 512, "num_key_value_heads": 2}}})
        with self.assertRaisesRegex(S.ConvertError, "duplicate per_layer_config entry"):
            G._normalize_text_config({**base, "per_layer_config": {"1": {"head_dim": 512}, "01": {"head_dim": 512}}})
        with self.assertRaisesRegex(S.ConvertError, "out of range"):
            G._normalize_text_config({**base, "per_layer_config": {"99": {"head_dim": 512}}})
        with self.assertRaisesRegex(S.ConvertError, "must be an integer"):
            G._normalize_text_config({**base, "per_layer_config": {
                "01": {"head_dim": True, "num_key_value_heads": 2},
                "02": {"head_dim": True, "num_key_value_heads": 2}}})


if __name__ == "__main__":
    unittest.main()
