"""Tests for qwen4moe_spec.py. testdata/qwen4moe_tiny.json holds the text config and the tensor names and shapes (routed
experts left out) of tiny models saved by transformers' Qwen4MoeForConditionalGeneration.save_pretrained, so the spec is
pinned to the reference rather than to a reading of it; the PLE hashing constants below are the ones the reference
computed for the same configs.

    python3 tools/convert/test_qwen4moe_spec.py
"""
import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4moe_spec as Q  # noqa: E402

FIXTURE = json.loads((Path(__file__).resolve().parent / "testdata" / "qwen4moe_tiny.json").read_text())
TEXT = {"model_type": "qwen4_moe_text", "eos_token_id": 1, "ple_layer_ids": [2],
        "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]}}


class DefaultsTest(unittest.TestCase):
    """transformers' defaults: the shape of a config that names only what differs."""

    def setUp(self):
        self.s = Q.Spec.from_text_config(TEXT)

    def test_widths(self):
        s = self.s
        self.assertEqual((s.hidden, s.layers, s.heads, s.kv_heads, s.head_dim), (2048, 40, 16, 2, 256))
        self.assertEqual((s.hc_dim, s.gdn_conv_channels, s.gdn_value_width), (8192, 8192, 4096))
        self.assertEqual((s.q_rows, s.kv_rows, s.idx_rows, s.rope_dim), (8192, 512, 1280, 64))
        self.assertEqual((s.ple_heads, s.ple_head_dim, s.idx_blocks), (16, 128, 512))
        self.assertEqual((s.experts, s.used, s.norm_topk, s.gate_act), (512, 10, True, "silu"))

    def test_layer_pattern_and_names(self):
        s = self.s
        self.assertEqual(sum(s.is_qsa(i) for i in range(s.layers)), 10)
        self.assertTrue(s.is_qsa(3) and not s.is_qsa(0))
        tc = dict(TEXT, ple_layer_ids=[1], layer_types=["linear_attention", "full_attention"] * 20)
        self.assertEqual(Q.Spec.from_text_config(tc).kinds[1], Q.QSA)

    def test_ple_layers_are_zero_based(self):
        self.assertEqual(self.s.ple_layers, (1,))

    def test_metadata(self):
        m = self.s.meta()
        self.assertEqual(m["qwen4exp.expert_count"], 512)
        self.assertEqual(m["qwen4exp.rope.dimension_sections"], [11, 11, 10, 0])
        self.assertEqual(m["qwen4exp.embedding_length_per_layer_input"], 128)
        self.assertEqual(m["qwen4exp.attention.compress_ratios"][:4], [0, 0, 0, 4])
        self.assertEqual(sum(m["qwen4exp.attention.recurrent_layers"]), 30)
        self.assertEqual(m["qwen4exp.ple.layers"], [1])

    def test_refusals(self):
        for change, text in (
            ({"model_type": "qwen3"}, "model_type"),
            ({"layer_types": ["moe"] * 40}, "neither"),
            ({"indexer_budget": 2050}, "budget"),
            ({"indexer_kv_heads": 2}, "one key head"),
            ({"num_key_value_heads": 3}, "KV heads"),
            ({"output_gate_type": "gelu"}, "gate"),
            ({"linear_num_value_heads": 24}, "key heads"),
            ({"ple_layer_ids": [4]}, "linear_attention"),
            ({"eos_token_id": None}, "eos"),
            ({"num_experts_per_tok": 600}, "experts used"),
        ):
            with self.subTest(change):
                with self.assertRaisesRegex(Q.SpecError, text):
                    Q.Spec.from_text_config({**TEXT, **change})


class ReferenceTest(unittest.TestCase):
    def test_tensors_match_the_reference_checkpoints(self):
        for name, f in FIXTURE.items():
            with self.subTest(name):
                s = Q.Spec.from_text_config(f["config"])
                want = {k: list(v) for k, v in s.tensors().items() if ".mlp.experts." not in k}
                self.assertEqual(want, f["tensors"])
                # the experts: one gate, up and down matrix each, per layer
                self.assertEqual(sum(".mlp.experts." in k for k in s.tensors()), 3 * s.experts * s.layers)

    def test_ple_hashing_matches_the_reference(self):
        s = Q.Spec.from_text_config(FIXTURE["deep"]["config"])
        self.assertEqual(s.ple_layers, (0, 1, 4))
        self.assertEqual(s.ple_multipliers(0), [4295158889763781, 17440218147737327, 1270917961434445])
        self.assertEqual(s.ple_multipliers(2), [13443899041138143, 16031870186515441, 5745773040689033])
        self.assertEqual(s.ple_head_vocab(0), ([1009, 1013, 1019, 1021], [0, 1009, 2022, 3041]))
        self.assertEqual(s.ple_head_vocab(1)[0], [1031, 1033, 1039, 1049])
        self.assertEqual((s.ple_rows(0), s.ple_rows(2)), (4096, 4352))

    def test_geometry_follows_the_config(self):
        base = Q.Spec.from_text_config(FIXTURE["base"]["config"])
        self.assertEqual(base.kinds, (Q.LINEAR,) * 3 + (Q.QSA,))
        self.assertEqual((base.gdn_conv_channels, base.hc_dim, base.q_rows, base.idx_rows), (256, 1024, 512, 192))
        sig = Q.Spec.from_text_config(FIXTURE["sigmoid"]["config"])
        self.assertEqual((sig.gate_act, sig.norm_topk), ("sigmoid", False))
        changed = copy.deepcopy(FIXTURE["base"]["config"])
        changed["num_hidden_layers"] = 8
        changed["layer_types"] = None
        self.assertEqual(sum(Q.Spec.from_text_config(changed).kinds[i] == Q.QSA for i in range(8)), 2)


class DenseTest(unittest.TestCase):
    """transformers' dense `qwen4`: Qwen4-Exp's layers with a gated MLP, no experts and no PLE; its pack is a qwen4exp one with no experts (llama.cpp converts it the same way)."""

    def test_defaults(self):
        s = Q.Spec.from_text_config({"model_type": "qwen4_text", "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25}})
        self.assertEqual((s.dense, s.arch, s.dense_ff, s.idx_heads, s.experts, s.ple_layers), (True, "qwen4exp", 12288, 16, 0, ()))
        self.assertEqual(s.tensors()["model.language_model.layers.0.mlp.gate_proj.weight"], (12288, 2048))
        self.assertEqual(s.tensors()["model.language_model.layers.0.mlp.down_proj.weight"], (2048, 12288))

    def test_tensors_match_the_reference_checkpoint(self):
        f = FIXTURE["dense"]
        s = Q.Spec.from_text_config(f["config"])
        self.assertEqual({k: list(v) for k, v in s.tensors().items()}, f["tensors"])

    def test_metadata_has_no_expert_or_ple_keys(self):
        s = Q.Spec.from_text_config(FIXTURE["dense"]["config"])
        m = s.meta()
        self.assertTrue(all(k.startswith("qwen4exp.") for k in m))
        self.assertEqual(m["qwen4exp.feed_forward_length"], 384)
        self.assertFalse([k for k in m if "expert" in k or ".ple." in k or "per_layer" in k])

    def test_the_routed_spec_is_unchanged(self):
        s = Q.Spec.from_text_config(FIXTURE["base"]["config"])
        self.assertEqual((s.dense, s.arch), (False, "qwen4exp"))
        self.assertIn("qwen4exp.expert_count", s.meta())


class AgnesAliasTest(unittest.TestCase):
    """Agnes-3.1-Flash: the Qwen4-Exp architecture saved under its own model_type strings, its layer types renamed
    (linear_attention -> agnes_delta_attention, full_attention -> agnes_global_attention). The spec is the same one."""

    NAMES = {"linear_attention": "agnes_delta_attention", "indexed_attention": "agnes_global_attention",
             "full_attention": "agnes_global_attention"}

    def agnes(self, cfg, top="agnes_moe"):
        out = copy.deepcopy(cfg)
        out["model_type"] = top
        out["layer_types"] = [self.NAMES[k] for k in cfg["layer_types"]]
        if "mtp" in out:
            out["mtp"] = dict(out["mtp"], layer_types=[self.NAMES[k] for k in out["mtp"]["layer_types"]])
        return out

    def test_the_spec_is_the_qwen4_one(self):
        for variant, f in FIXTURE.items():
            if f["config"].get("model_type") != "qwen4_moe_text":
                continue
            with self.subTest(variant):
                want = Q.Spec.from_text_config(f["config"])
                a = Q.Spec.from_text_config(self.agnes(f["config"], "agnes_moe_text"))
                self.assertEqual((a.layers, a.kinds, a.arch), (want.layers, want.kinds, want.arch))
                self.assertEqual(a.tensors(), want.tensors())
                self.assertEqual(a.meta(), want.meta())

    def test_layer_type_aliases(self):
        self.assertEqual(Q.canonical_kind("agnes_delta_attention"), Q.LINEAR)
        self.assertEqual(Q.canonical_kind("agnes_global_attention"), Q.QSA)
        for k in ("linear_attention", "full_attention", "indexed_attention"):
            self.assertEqual(Q.canonical_kind(k), Q.canonical_kind(Q.canonical_kind(k)))
        self.assertEqual(Q.canonical_kind("agnes_other_attention"), "agnes_other_attention")

    def test_top_level_model_type_is_accepted(self):
        for top in ("agnes_moe", "agnes_moe_text"):
            s = Q.Spec.from_text_config(self.agnes(FIXTURE["base"]["config"], top))
            self.assertEqual(s.arch, "qwen4exp")

    def test_an_unknown_agnes_layer_type_is_still_refused(self):
        cfg = self.agnes(FIXTURE["base"]["config"])
        cfg["layer_types"][0] = "agnes_delta_attention_v2"
        with self.assertRaisesRegex(Q.SpecError, "neither"):
            Q.Spec.from_text_config(cfg)

    def test_48_layers_three_to_one(self):
        # Agnes-3.1-Flash's own pattern: 48 layers, three delta layers then one global attention layer
        cfg = copy.deepcopy(FIXTURE["base"]["config"])
        cfg.update(num_hidden_layers=48,
                   layer_types=(["agnes_delta_attention"] * 3 + ["agnes_global_attention"]) * 12)
        s = Q.Spec.from_text_config(cfg)
        self.assertEqual((s.layers, s.kinds.count(Q.LINEAR), s.kinds.count(Q.QSA)), (48, 36, 12))
        m = s.meta()
        self.assertEqual(m["qwen4exp.block_count"], 48)
        self.assertEqual(sum(m["qwen4exp.attention.recurrent_layers"]), 36)
        self.assertEqual(m["qwen4exp.attention.compress_ratios"][:4], [0, 0, 0, 4])
        self.assertEqual(m["qwen4exp.attention.compress_ratios"][-1], 4)
        base = Q.Spec.from_text_config(FIXTURE["base"]["config"])

        def blocks(t, first):     # the local names and shapes of the 4 layers starting at `first`
            out = []
            for i in range(4):
                p = f"model.language_model.layers.{first + i}."
                out += [(k[len(p):], v) for k, v in t.items() if k.startswith(p)]
            return out

        want = blocks(base.tensors(), 0)
        self.assertEqual(len(want), len(base.tensors()) - 5)   # every tensor but embed, head and the mixer's three
        self.assertEqual(blocks(s.tensors(), 0), want)
        no_ple = [(k, v) for k, v in want if not k.startswith("ple.")]   # the fixture puts one table on layer 1 alone
        for b in range(1, 12):
            self.assertEqual(blocks(s.tensors(), 4 * b), no_ple, f"layers {4 * b}-{4 * b + 3}")


if __name__ == "__main__":
    unittest.main()
