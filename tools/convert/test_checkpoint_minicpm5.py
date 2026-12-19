"""MiniCPM5 NVFP4 import across shards and both shared-expert formats."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint_minicpm5 as M
from test_checkpoint import write_safetensors


def fixture(d, local, activation=7.0):
    group = dict(weights=dict(M.FP4, actorder=None if local else "static"),
                 input_activations=dict(M.FP4, dynamic="local") if local else None)
    quant = dict(quant_method="compressed-tensors", format="nvfp4-pack-quantized", config_groups={"group": group})
    cfg = dict(M.CONFIG, architectures=["MiniCPM5MoEForCausalLM"], quantization_config=quant)
    (d / "config.json").write_text(json.dumps(cfg))
    first, second = {}, {}

    def raw(key, *shape, dtype="BF16"):
        first[key] = dtype, shape, bytes((2 if dtype == "BF16" else 4) * np.prod(shape))

    def packed(key, r, c, divisor):
        first[key + ".weight_packed"] = "U8", [r, c // 2], bytes(range(256)) * (r * c // 512)
        scales = (np.arange(r * c // 16) % 127).astype("u1")
        second[key + ".weight_scale"] = "F8_E4M3", [r, c // 16], scales.tobytes()
        second[key + ".weight_global_scale"] = "F32", [1], struct.pack("<f", divisor)
        if local:
            first[key + ".input_global_scale"] = "F32", [1], struct.pack("<f", activation)

    raw("model.embed_tokens.weight", 128, 256)
    raw("lm_head.weight", 128, 256)
    raw("model.norm.weight", 256)
    for i in range(2):
        prefix = f"model.layers.{i}."
        raw(prefix + "input_layernorm.weight", 256)
        raw(prefix + "post_attention_layernorm.weight", 256)
        for role, r, c in (("q", 512, 256), ("k", 128, 256), ("v", 128, 256), ("o", 256, 256)):
            raw(prefix + f"self_attn.{role}_proj.weight", r, c)
        mlp = prefix + "mlp."
        if i:
            raw(mlp + "gate.weight", 1, 256)
            raw(mlp + "gate.e_score_correction_bias", 1, dtype="F32")
        for role, r, c, scale in (("gate", 128, 256, 3), ("up", 128, 256, 5), ("down", 256, 128, 11)):
            tail = role + "_proj"
            if i:
                packed(mlp + "experts.0." + tail, r, c, scale)
                tail = "shared_experts." + tail
            if i and not local:
                raw(mlp + tail + ".weight", r, c)
            else:
                packed(mlp + tail, r, c, scale)
    owners = {}
    for i, contents in enumerate((first, second), 1):
        name = f"model-{i:05}-of-00002.safetensors"
        write_safetensors(d / name, contents)
        owners.update(dict.fromkeys(contents, name))
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": owners}))
    return M.C.Checkpoint(d)


class Import(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        for ctx in (patch.multiple(M, LAYERS=2, EXPERTS=1, HIDDEN=256, FF=128),
                    patch.dict(M.CONFIG, vocab_size=128, hidden_size=256, intermediate_size=128,
                               num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                               n_routed_experts=1, moe_intermediate_size=128, num_experts_per_tok=1)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_both_schemes(self):
        for local in (True, False):
            ck = fixture(self.d, local)
            plan = M.Plan(ck)
            self.assertEqual(plan.tensors["blk.1.ffn_gate_shexp.weight"]["type_id"], 45 if local else 30)
            self.assertEqual(plan.tensors["blk.0.attn_q.weight"]["shape"], [256, 512])
            self.assertEqual(plan.tensors["blk.0.ffn_gate.weight"]["type_id"], 45)
            blob = M.C._expert_job((plan.experts, 1))
            self.assertEqual(blob[-16:], struct.pack("<4f", 1/3, 1/5, 1/11, 0))
            rows = np.frombuffer(blob[:-16], "u1").reshape(3, -1, 36)
            for row in rows:
                np.testing.assert_array_equal(row[:, :4].ravel(), np.arange(2048) % 127)
                pairs = row[:, 4:].reshape(-1, 8)
                codes = np.concatenate([pairs & 15, pairs >> 4], axis=1)
                self.assertEqual((codes[:, ::2] | (codes[:, 1::2] << 4)).tobytes(), bytes(range(256)) * 64)
            codes, tiles = M.planes(ck, "model.layers.0.mlp.down_proj")
            self.assertEqual(codes, bytes(range(256)) * 64)
            for r in range(256):
                for g in range(8):
                    idx = (r // 128 * 2 + g // 4) * 512 + r % 32 * 16 + r % 128 // 32 * 4 + g % 4
                    self.assertEqual(tiles[idx], (r * 8 + g) % 127)
            if local:
                changed = M.Plan(fixture(self.d, True, activation=101))
                self.assertEqual(blob, M.C._expert_job((changed.experts, 1)))

    def test_bad_inputs(self):
        key = "model.layers.1.mlp.experts.0.up_proj.weight_scale"
        for field, value in (("n_group", 2), ("norm_topk_prob", False), ("rope_scaling", {"factor": 2})):
            ck = fixture(self.d, True)
            ck.config[field] = value
            with self.assertRaisesRegex(M.S.ConvertError, field):
                M.Plan(ck)
        for value in (0, -1, float("nan"), float("inf")):
            with self.assertRaisesRegex(M.S.ConvertError, "input_global_scale"):
                M.Plan(fixture(self.d, True, value))
        ck = fixture(self.d, False)
        path, off, dtype, shape, n = ck.t[key]
        for entry in ((path, off, dtype, [64, 32], n), (path, off - 1, dtype, shape, n),
                      (path, off, dtype, shape, n - 1), (ck.files[0], off, dtype, shape, n)):
            ck.t[key] = entry
            with self.assertRaises(M.S.ConvertError):
                M.Plan(ck)
        del ck.t[key]
        with self.assertRaisesRegex(M.S.ConvertError, key):
            M.Plan(ck)

    def test_invalid_weight_divisor(self):
        ck = fixture(self.d, True)
        key = "model.layers.1.mlp.experts.0.gate_proj.weight_global_scale"
        path, off = ck.t[key][:2]
        for value in (0, -1, float("nan"), float("inf"), 2.0**-149):
            with path.open("r+b") as f:
                f.seek(off)
                f.write(struct.pack("<f", value))
            with self.assertRaisesRegex(M.S.ConvertError, key):
                M.Plan(ck)

    def test_duplicate_and_extra(self):
        ck = fixture(self.d, True)
        key = "model.layers.1.mlp.experts.0.gate_proj.weight_global_scale"
        write_safetensors(self.d / "model-00003-of-00003.safetensors", {key: ("F32", [1], bytes(4))})
        with self.assertRaisesRegex(M.S.ConvertError, "duplicate tensor"):
            M.C.Checkpoint(self.d)
        ck.t["extra"] = ck.t[key]
        with self.assertRaisesRegex(M.S.ConvertError, "missing index entry"):
            M.Plan(ck)

    def test_invalid_scale_bytes(self):
        ck = fixture(self.d, True)
        key = "model.layers.0.mlp.gate_proj"
        path, off = ck.t[key + ".weight_scale"][:2]
        for code in (127, 128, 255):
            with path.open("r+b") as f:
                f.seek(off)
                f.write(bytes([code]))
            with self.assertRaisesRegex(M.S.ConvertError, "E4M3"):
                list(M.planes(ck, key))


class Layout(unittest.TestCase):
    def test_layout(self):
        rows = M.layout().decode().splitlines()[1:]
        self.assertEqual(len(rows), 27)
        self.assertEqual(rows[0], "1 40 40 0 1769488")
        self.assertEqual(rows[-1], "27 40 40 7361070080 1769488")
        self.assertEqual(7361070080 + 159 * M.BLOB + M.BLOB, 7644188160)
