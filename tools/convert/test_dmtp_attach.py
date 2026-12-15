"""--dmtp --into: a synthetic DMTP checkpoint (header only, real shapes) joins a synthetic qwen4exp pack; the record's
settings and offsets, every refusal, and roll-back."""
import copy
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert  # noqa: E402
import dmtp_attach as D  # noqa: E402
from model_file import ModelFile, ModelWriter, undo_append  # noqa: E402

HIDDEN, VOCAB, N_LAYERS, LAYERS, HEADS, KV_HEADS, HEAD_DIM, FF, HC, LOWRANK, RANK = 2048, 248320, 40, 5, 16, 2, 256, 512, 4, 256, 256
TARGETS = [0, 10, 20, 30, 39]
CONFIG = {
    "architectures": ["DFlash2DraftModel"], "hidden_size": HIDDEN, "vocab_size": VOCAB, "num_hidden_layers": LAYERS,
    "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM, "intermediate_size": FF,
    "rope_theta": 1e7, "rms_norm_eps": 1e-6, "sliding_window": 2049, "is_causal": False, "partial_rotary_factor": 0.25,
    "layer_types": ["sliding_attention"] * 4 + ["full_attention"],
    "dflash_config": {
        "block_size": 8, "mask_token_id": 248280, "mask_mode": "consecutive", "swa_window_size": 2048,
        "full_attention_layer_ids": [4], "num_target_layers": N_LAYERS, "target_layer_ids": list(TARGETS),
        "feature_type": "fuse_hidden", "target_hidden_source": "post_next_hc_mix", "fc_in_features": 10240,
        "hc_count": HC, "hc_lowrank": LOWRANK, "hc_method": "gated_residual_simple", "use_attn_output_gate": True,
        "use_final_hc_mixer": True, "has_final_layernorm": False, "conv_type": "dflash2", "conv_kernel_size": 2,
        "conv_group_size": 16, "selector_rank": RANK, "selector_top_k": 16,
        "zero_centered_gamma": {"block_norms": True, "hidden_norm": True, "hc_norm": True}, "clip_mlp_output": 1000.0,
        "mtp": True, "mtp_prefix": True, "mtp_t1_residual": True, "mtp_t1_residual_type": "frozen_t1_lowrank_rmsnorm",
        "mtp_t1_residual_rank": 256, "mtp_t1_residual_eps": 1e-6, "mtp_t1_residual_norm_zero_centered_gamma": False,
        "known_prefix_tokens": 2, "mtp_t1_input_slot": 1, "scored_query_slots": [1, 2, 3, 4, 5, 6],
        "mtp_proposal_token_count": 1, "dflash_proposal_token_count": 6, "total_proposal_token_count": 8,
    },
}
WANT = D.shapes(HIDDEN, VOCAB, LAYERS, HEADS, KV_HEADS, HEAD_DIM, FF, HC, LOWRANK, RANK, len(TARGETS))
BASE = 8 + 4096


def fake_header(shapes=None, dtype="BF16", drop=(), extra=()):
    """A safetensors header as read_header returns it: the given shapes laid out end to end."""
    head, off = {}, 0
    for name, shape in (shapes or WANT).items():
        if name not in drop:
            n = math.prod(shape) * 2
            head[name] = {"dtype": dtype if not isinstance(dtype, dict) else dtype.get(name, "BF16"), "shape": shape,
                          "data_offsets": [off, off + n]}
            off += n
    for name in extra:
        head[name] = {"dtype": "BF16", "shape": [4], "data_offsets": [off, off + 8]}
        off += 8
    return head, BASE


class DmtpAttachTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.dir = self.t / "dmtp"
        self.dir.mkdir()
        self.src = self.dir / "model.safetensors"
        self.src.write_bytes(b"\0" * 1000)
        self.cfg_path = self.dir / "config.json"
        self.cfg_path.write_text(json.dumps(CONFIG))
        self.pack = self.t / "p.basalt"
        self.make_pack()

    def make_pack(self, name="Qwen4-35B-A3B"):
        if self.pack.exists():
            self.pack.unlink()
        w = ModelWriter(str(self.pack))
        w.add_bytes("dense", b"d" * 100)
        w.add_bytes("dflash2", b"f" * 64)
        w.add_bytes("meta", json.dumps({
            "gguf_kv": {"general.architecture": "qwen4exp", "general.name": name,
                        "qwen4exp.embedding_length": HIDDEN,
                        "qwen4exp.block_count": N_LAYERS, "qwen4exp.vocab_size": VOCAB},
            "dflash2": {"section": "dflash2"}, "sources": [],
        }).encode())
        w.close()

    def tearDown(self):
        self.tmp.cleanup()

    def record(self, cfg=None, head=None):
        with mock.patch.object(D, "read_header", return_value=head or fake_header()):
            return D.dmtp_record(self.src, copy.deepcopy(cfg or CONFIG), HIDDEN, VOCAB, N_LAYERS)

    def args(self, **kw):
        d = dict(into=str(self.pack), dmtp=str(self.dir), undo_dir=str(self.t / "undo"), roll_back=False)
        d.update(kw)
        return type("A", (), d)()

    def refuse(self, cfg=None, head=None):
        with mock.patch.object(D, "read_header", return_value=head or fake_header()):
            with self.assertRaises(SystemExit) as cm:
                D.dmtp_record(self.src, copy.deepcopy(cfg or CONFIG), HIDDEN, VOCAB, N_LAYERS)
        return str(cm.exception)

    def test_the_tensor_table_has_the_real_shapes(self):
        self.assertEqual(len(WANT), 11 + 22 * LAYERS)
        for i in range(LAYERS):
            p = f"layers.{i}."
            self.assertEqual(WANT[p + "self_attn.q_proj.weight"], [4096, 2048])
            self.assertEqual(WANT[p + "self_attn.output_gate_proj.weight"], [4096, 2048])
            self.assertEqual(WANT[p + "self_attn.o_proj.weight"], [2048, 4096])
            self.assertEqual(WANT[p + "self_attn.k_norm.weight"], [256])
            self.assertEqual(WANT[p + "attention_conv.base_kernel"], [2, 2, 2048])
            self.assertEqual(WANT[p + "mlp_hc.block_inject_weight.weight"], [4, 8192])
            self.assertEqual(WANT[p + "mlp_hc.input_mix_weight_down.weight"], [256, 8192])
            self.assertEqual(WANT[p + "mlp_conv.kernel_projection.weight"], [512, 2048])
        self.assertEqual(WANT["fc.weight"], [2048, 10240])
        self.assertEqual(WANT["candidate_selector.predecessor_codebook"], [VOCAB, 256])
        self.assertEqual(WANT["hc_mixer.hc_norm.weight"], [8192])
        self.assertEqual(WANT["mtp_prefix_conditioner.down_proj.weight"], [256, 2048])

    def test_the_record_of_a_valid_checkpoint(self):
        rec = self.record()
        self.assertEqual(rec["section"], "dmtp")
        self.assertEqual({k: v for k, v in rec.items() if k != "tensors"}, {
            "section": "dmtp", "format": "safetensors", "bytes": 1000, "layers": 5, "block": 8, "mask_token_id": 248280,
            "mask_mode": "consecutive", "target_layers": TARGETS, "window": 2048, "causal": False,
            "full_attention_layers": [4], "heads": 16, "kv_heads": 2, "head_dim": 256, "rotary": 64, "ff": 512,
            "rope_theta": 1e7, "eps": 1e-6, "conv_group": 16, "rank": 256, "top_k": 16, "clip_mlp": 1000.0, "hc": 4,
            "hc_lowrank": 256, "scored_rows": [1, 6], "t1_slot": 1,
            "conditioner": {"type": "frozen_t1_lowrank_rmsnorm", "rank": 256, "eps": 1e-6}})
        self.assertEqual(rec["tensors"]["candidate_selector.successor_codebook"],
                         {"shape": [VOCAB, 256], "offset": BASE + 2 * (2048 + 3 * 256 * 2048 + VOCAB * 256),
                          "bytes": VOCAB * 256 * 2})
        self.assertEqual(sum(t["bytes"] for t in rec["tensors"].values()), 717714432)
        self.assertEqual(set(rec["tensors"]), set(WANT))
        self.assertIsInstance(rec["rotary"], int)
        self.assertIsInstance(rec["block"], int)
        self.assertIsInstance(rec["rope_theta"], float)

    def test_config_refusals(self):
        def changed(*path, value):
            cfg = copy.deepcopy(CONFIG)
            c = cfg
            for k in path[:-1]:
                c = c[k]
            c[path[-1]] = value
            return cfg

        cases = [
            (changed("architectures", value=["DFlashDraftModel"]), "DFlash2DraftModel"),
            (changed("hidden_size", value=1536), "1536 wide"),
            (changed("vocab_size", value=VOCAB - 1), "vocabulary"),
            (changed("num_key_value_heads", value=3), "grouped-query"),
            (changed("layer_types", value=["full_attention"] + ["sliding_attention"] * 4), "sliding-window"),
            (changed("layer_types", value=["sliding_attention"] * 5), "sliding-window"),
            (changed("is_causal", value=True), "bidirectional"),
            (changed("partial_rotary_factor", value=0.5), "partial_rotary_factor"),
            (changed("rope_scaling", value={"rope_type": "yarn"}), "plain partial RoPE"),
            (changed("attention_bias", value=True), "biases or sinks"),
            (changed("hidden_act", value="gelu"), "SiLU"),
            (changed("dflash_config", "mask_mode", value="all"), "mask_mode"),
            (changed("dflash_config", "hc_method", value="add"), "hc_method"),
            (changed("dflash_config", "full_attention_layer_ids", value=[0]), "full_attention_layer_ids"),
            (changed("dflash_config", "target_layer_ids", value=[0, 10, 20, 30, 40]), "do not fit"),
            (changed("dflash_config", "target_layer_ids", value=[0, 10, 20, 30]), "num_target_layers"),
            (changed("dflash_config", "num_target_layers", value=39), "num_target_layers"),
            (changed("dflash_config", "fc_in_features", value=8192), "num_target_layers"),
            (changed("dflash_config", "conv_kernel_size", value=3), "two-tap"),
            (changed("dflash_config", "use_attn_output_gate", value=False), "use_attn_output_gate"),
            (changed("dflash_config", "use_final_hc_mixer", value=False), "use_final_hc_mixer"),
            (changed("dflash_config", "mtp_t1_residual", value=False), "mtp_t1_residual is"),
            (changed("dflash_config", "mtp_t1_residual_type", value="add"), "mtp_t1_residual_type"),
            (changed("dflash_config", "has_final_layernorm", value=True), "final norm"),
            (changed("dflash_config", "zero_centered_gamma", "hc_norm", value=False), "zero_centered_gamma"),
            (changed("dflash_config", "scored_query_slots", value=[1, 2, 3, 4, 5, 7]), "scored_query_slots"),
            (changed("dflash_config", "block_size", value=4), "block of 4"),
            (changed("dflash_config", "mtp_t1_input_slot", value=2), "scored_query_slots"),
            (changed("dflash_config", "mask_token_id", value=VOCAB), "vocabulary"),
            (changed("rope_theta", value=None), "config.rope_theta is missing"),
            (changed("dflash_config", "hc_count", value=None), "hc_count"),
        ]
        for cfg, text in cases:
            with self.subTest(text=text):
                self.assertIn(text, self.refuse(cfg))
        cfg = copy.deepcopy(CONFIG)
        del cfg["rope_theta"]
        self.assertIn("config.rope_theta is missing", self.refuse(cfg))
        cfg = copy.deepcopy(CONFIG)
        del cfg["dflash_config"]
        self.assertIn("dflash_config", self.refuse(cfg))

    def test_the_pack_model_gate(self):
        # only a pack of the model a published draft exists for takes a dmtp section
        for name in ("Qwen3.6-27B", "Qwen3.8-Flash-Next-unknown", "Qwen4-35B-A3B-abliterated", ""):
            self.make_pack(name)
            with mock.patch.object(D, "read_header", return_value=fake_header()):
                with self.assertRaises(SystemExit) as cm:
                    D.add_dmtp(self.args())
            self.assertIn("no dmtp draft exists for", str(cm.exception))
        # the name's trailing parenthesized part (the projector's tag) is not the model's name
        self.make_pack("Qwen4-35B-A3B (mmproj)")
        with mock.patch.object(D, "read_header", return_value=fake_header()):
            with redirect_stdout(io.StringIO()):
                D.add_dmtp(self.args())

    def test_the_last_target_layer_is_allowed(self):
        self.assertEqual(self.record()["target_layers"][-1], N_LAYERS - 1)

    def test_tensor_refusals(self):
        self.assertIn("lacks drafter tensors: mtp_prefix_conditioner.down_proj.weight",
                      self.refuse(head=fake_header(drop=("mtp_prefix_conditioner.down_proj.weight",))))
        shapes = dict(WANT)
        shapes["candidate_selector.successor_codebook"] = [VOCAB - 1, RANK]
        self.assertIn("candidate_selector.successor_codebook is [248319, 256], expected [248320, 256]", self.refuse(head=fake_header(shapes)))
        shapes = dict(WANT)
        shapes["layers.4.mlp_hc.block_inject_weight.weight"] = [1, 8192]
        self.assertIn("layers.4.mlp_hc.block_inject_weight.weight is [1, 8192], expected [4, 8192]", self.refuse(head=fake_header(shapes)))
        self.assertIn("is F32; the engine reads the drafter's BF16 tensors", self.refuse(head=fake_header(dtype="F32")))
        self.assertIn("layers.0.self_attn.q_proj.weight is F32; the engine reads the drafter's BF16 tensors",
                      self.refuse(head=fake_header(dtype={"layers.0.self_attn.q_proj.weight": "F32"})))
        self.assertIn("lm_head.weight is not a tensor the engine reads", self.refuse(head=fake_header(extra=("lm_head.weight",))))
        head, base = fake_header()
        head["hidden_norm.weight"]["data_offsets"] = [0, 4000]
        self.assertIn("hidden_norm.weight has 4000 bytes, expected 4096", self.refuse(head=(head, BASE)))

    def test_attach_beside_dflash2_offsets_and_roll_back(self):
        before = ModelFile(str(self.pack))
        dense = before.read("dense")
        with mock.patch.object(D, "read_header", return_value=fake_header()):
            with redirect_stdout(io.StringIO()):
                D.add_dmtp(self.args(), convert.source_record)
        m = ModelFile(str(self.pack))
        self.assertTrue(m.verify("dmtp") and m.verify("meta") and m.verify("dflash2"))
        self.assertEqual(m.read("dense"), dense)
        self.assertEqual(m.read("dmtp"), b"\0" * 1000)
        meta = json.loads(m.read("meta"))
        self.assertEqual(sorted(m.names()), sorted(before.names() + ["dmtp"]))
        self.assertEqual(m.names()[-1], "meta")
        self.assertTrue(meta["dflash2"] and meta["sources"][0]["path"] == "model.safetensors")
        self.assertEqual(meta["dmtp"]["bytes"], m.section("dmtp")[1])
        self.assertEqual(max(t["offset"] + t["bytes"] for t in meta["dmtp"]["tensors"].values()), BASE + 717714432)

    def test_a_second_dmtp_or_another_pack_is_refused_before_anything_changes(self):
        with mock.patch.object(D, "read_header", return_value=fake_header()):
            with redirect_stdout(io.StringIO()):
                D.add_dmtp(self.args())
                n = ModelFile(str(self.pack)).names()
                for undo in ("undo2", "undo3"):
                    with self.assertRaises(SystemExit) as cm:
                        D.add_dmtp(self.args(undo_dir=str(self.t / undo)))
                    self.assertIn("has a dmtp drafter already", str(cm.exception))
                    self.assertFalse((self.t / undo).exists())
        meta = json.loads(ModelFile(str(self.pack)).read("meta"))
        del meta["dmtp"]
        w = ModelWriter(str(self.t / "nometa.basalt"))
        w.add_bytes("dmtp", b"x")
        w.add_bytes("meta", json.dumps(meta).encode())
        w.close()
        with self.assertRaises(SystemExit):
            D.add_dmtp(self.args(into=str(self.t / "nometa.basalt"), undo_dir=str(self.t / "undo4")))
        for kv in ({"general.architecture": "qwen35"}, {"general.architecture": "qwen4exp", "qwen4exp.embedding_length": 1536,
                                                       "qwen4exp.block_count": N_LAYERS, "qwen4exp.vocab_size": VOCAB}):
            w = ModelWriter(str(self.t / "other.basalt"))
            w.add_bytes("meta", json.dumps({"gguf_kv": kv}).encode())
            w.close()
            with self.assertRaises(SystemExit) as cm:
                D.add_dmtp(self.args(into=str(self.t / "other.basalt"), undo_dir=str(self.t / "undo5")))
            self.assertNotIn("Traceback", str(cm.exception))
            self.assertFalse((self.t / "undo5").exists())
        with self.assertRaises(SystemExit):
            D.add_dmtp(self.args(dmtp=str(self.t / "nowhere")))
        (self.t / "bad").mkdir()
        (self.t / "bad" / "model.safetensors").write_bytes(b"")
        with self.assertRaises(SystemExit):
            D.add_dmtp(self.args(dmtp=str(self.t / "bad")))

    def test_flash_next_uses_its_own_conditioner_and_target(self):
        cfg = {
            "architectures": ["Qwen4DMTPT1DraftModel"], "hidden_size": 2560, "vocab_size": VOCAB, "num_target_layers": 48,
            "num_hidden_layers": 5, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "intermediate_size": 7680, "rms_norm_eps": 1e-6, "rope_theta": 10000, "partial_rotary_factor": 1,
            "layer_types": ["sliding_attention"] * 5, "is_causal": False, "hidden_act": "silu",
            "attention_bias": False, "block_size": 8, "rope_scaling": None,
            "dflash_config": {
                "target_layer_ids": [5, 15, 25, 35, 45], "target_hidden_source": "layer_output_mean", "target_hc_count": 4,
                "fc_in_features": 12800, "full_attention_layer_ids": [], "swa_window_size": 2048, "use_hc": False,
                "use_attn_output_gate": False, "has_final_layernorm": True, "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 256, "selector_top_k": 16, "block_size": 8, "mask_mode": "shared", "mask_token_id": 248077,
                "mtp_t1_fusion": True, "mtp_t1_residual": True, "mtp_t1_input_slot": 1, "mtp_drop_anchor": False,
                "mtp_fusion_norm_zero_centered_gamma": False, "known_prefix_tokens": 2,
                "mtp_prefix_concat_order": ["T1_embedding", "mtp_t1_hidden"], "scored_query_slots": list(range(1, 8)),
                "input_layout": ["A", "T1"] + ["MASK"] * 6, "target_context_end_offset": 0,
                "mtp_proposal_token_count": 1, "dflash_proposal_token_count": 7, "total_proposal_token_count": 8,
                "context_kv_boundary": "strictly_before_old_anchor", "mtp_hidden_index_relative_to_old_anchor": -1,
                "conv_base_kernel_identity_folded": True, "rope_is_neox_style": True, "qk_layernorm": True,
                "use_pre_fc_norm": False, "use_final_hc_mixer": False, "mtp_prefix": True,
                "zero_centered_gamma": {"block_norms": False, "hidden_norm": False},
            },
        }
        self.cfg_path.write_text(json.dumps(cfg))
        self.src.rename(self.dir / "model-00001-of-00001.safetensors")
        with self.assertRaisesRegex(SystemExit, "does not match"):
            D.add_dmtp(self.args())
        self.make_pack("Qwen3.8-Flash-Next")
        with self.assertRaisesRegex(SystemExit, "native MTP"):
            D.add_dmtp(self.args())
        self.pack.unlink()
        w = ModelWriter(str(self.pack))
        for section in ("mtp/dense", "mtp/dense.index", "mtp/experts"):
            w.add_bytes(section, b"native")
        w.add_bytes("meta", json.dumps({"gguf_kv": {
            "general.architecture": "qwen4exp", "general.name": "Qwen3.8-Flash-Next GSQ-RCO",
            "qwen4exp.embedding_length": 2560, "qwen4exp.hyper_connection.count": 4,
            "qwen4exp.block_count": 48, "qwen4exp.vocab_size": VOCAB}}).encode())
        w.close()
        before = self.pack.read_bytes()
        for key, wrong in (("mask_mode", "consecutive"), ("target_hidden_source", "post_next_hc_mix"),
                           ("mtp_prefix_concat_order", ["mtp_t1_hidden", "T1_embedding"]), ("target_context_end_offset", 1)):
            bad = copy.deepcopy(cfg)
            bad["dflash_config"][key] = wrong
            self.cfg_path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(SystemExit, key):
                D.add_dmtp(self.args())
            self.assertEqual(self.pack.read_bytes(), before)
        self.cfg_path.write_text(json.dumps(cfg))
        tensors = D.flash_shapes()
        self.assertEqual(len(tensors), 84)
        self.assertEqual(tensors["mtp_prefix_conditioner.linear_fc.weight"], [2560, 5120])
        with mock.patch.object(D, "read_header", return_value=fake_header(tensors)), redirect_stdout(io.StringIO()):
            D.add_dmtp(self.args())
        rec = json.loads(ModelFile(str(self.pack)).read("meta"))["dmtp"]
        self.assertEqual(rec["scored_rows"], [1, 6])
        self.assertEqual(rec["conditioner"]["type"], "t1_fusion")
        self.assertEqual(rec["full_attention_layers"], [])
        undo_append(str(self.pack), str(self.t / "undo"))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_rollback_restores_the_pack_bit_for_bit(self):
        before = self.pack.read_bytes()
        with mock.patch.object(D, "read_header", return_value=fake_header()):
            with redirect_stdout(io.StringIO()):
                D.add_dmtp(self.args())
        undo_append(str(self.pack), str(self.t / "undo"))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_cli_routes_dmtp(self):
        with mock.patch.object(D, "read_header", return_value=fake_header()), redirect_stdout(io.StringIO()):
            argv = ["convert.py", "--dmtp", str(self.dir), "--into", str(self.pack), "--undo-dir", str(self.t / "undo")]
            with mock.patch.object(sys, "argv", argv):
                convert.main()
            self.assertIn("dmtp", ModelFile(str(self.pack)).names())
            for argv in (["convert.py", "--dmtp", str(self.dir)],
                         ["convert.py", "--dmtp", str(self.dir), "--drafter", str(self.dir), "--into", str(self.pack),
                          "--undo-dir", str(self.t / "undo2")]):
                with mock.patch.object(sys, "argv", argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    convert.main()
            self.assertFalse((self.t / "undo2").exists())


if __name__ == "__main__":
    unittest.main()
