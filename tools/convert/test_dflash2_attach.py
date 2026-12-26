"""The DFlash 2 drafter's rounding for the section: which tensors take which type, the Q8_0 bytes and the NVFP4 planes."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import checkpoint_experts as CE  # noqa: E402
import checkpoint_qwen35 as Q35  # noqa: E402
import dflash2_attach as D  # noqa: E402
import model_sections as S  # noqa: E402


def bf16_rows(rows, cols, seed):
    w = (np.random.default_rng(seed).standard_normal((rows, cols)) * 0.02).astype(np.float32)
    return (w.view(np.uint32) >> 16).astype(np.uint16)


def planes(codes: np.ndarray, sc: np.ndarray) -> bytes:
    """NVFP4_PLANES bytes of codes [rows, K / 2] and UE4M3 scales [rows, K / 16] (nvfp4_planes.hpp's formula)."""
    rows, cols = codes.shape[0], codes.shape[1] * 2
    tiles = np.zeros(rows * cols // 16, np.uint8)
    r, q = np.meshgrid(np.arange(rows), np.arange(cols // 16), indexing="ij")
    tiles[((r // 128) * (cols // 64) + q // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + q % 4] = sc
    return codes.tobytes() + tiles.tobytes()


class Rounding(unittest.TestCase):
    def test_types(self):
        self.assertEqual(D.stored_type("layers.0.self_attn.q_proj.weight", [2048, 2048]), "Q8_0")
        self.assertEqual(D.stored_type("layers.3.mlp.down_proj.weight", [2048, 6144]), "Q8_0")
        self.assertEqual(D.stored_type("layers.0.self_attn.k_proj.weight", [100, 2048]), "Q8_0")
        self.assertEqual(D.stored_type("fc.weight", [2048, 10240]), "Q8_0")
        self.assertEqual(D.stored_type("layers.1.mlp_conv.kernel_projection.weight", [512, 2048]), "BF16")
        self.assertEqual(D.stored_type("candidate_selector.hidden_projection.weight", [256, 2048]), "BF16")
        self.assertEqual(D.stored_type("layers.0.input_layernorm.weight", [2048]), "BF16")
        self.assertEqual(D.stored_type("candidate_selector.predecessor_codebook", [1024, 256]), "BF16")

    def test_q8_0(self):
        raw = bf16_rows(64, 64, 2)
        blob, kind, scale = D.round_tensor("layers.0.mlp.up_proj.weight", raw, [64, 64])
        self.assertEqual((kind, scale), ("Q8_0", None))
        self.assertEqual(blob, S.q8_0(S._bf16_to_f32(raw)))


class SectionTypes(unittest.TestCase):
    def test_fitting_group_takes_planes(self):
        tensors = {"layers.2.self_attn.q_proj.weight": {"shape": [256, 128]},
                   "layers.2.self_attn.k_proj.weight": {"shape": [128, 128]},
                   "layers.2.self_attn.v_proj.weight": {"shape": [128, 128]},
                   "layers.2.mlp.gate_proj.weight": {"shape": [384, 256]},
                   "layers.2.mlp.up_proj.weight": {"shape": [384, 256]}}
        self.assertEqual(set(D.section_types(tensors).values()), {"NVFP4_PLANES"})

    def test_group_falls_back_as_a_whole(self):
        tensors = {"layers.0.self_attn.q_proj.weight": {"shape": [128, 2048]},
                   "layers.0.self_attn.k_proj.weight": {"shape": [100, 2048]},   # rows not in 128s
                   "layers.0.self_attn.v_proj.weight": {"shape": [128, 2048]},
                   "layers.0.mlp.gate_proj.weight": {"shape": [6144, 2048]},
                   "layers.0.mlp.up_proj.weight": {"shape": [6144, 96]}}         # K in 32s, not in 64s
        types = D.section_types(tensors)
        self.assertEqual([types["layers.0.self_attn." + n + "_proj.weight"] for n in "qkv"], ["Q8_0"] * 3)
        self.assertEqual([types["layers.0.mlp." + n + "_proj.weight"] for n in ("gate", "up")], ["Q8_0"] * 2)

    def test_independent_projections(self):
        tensors = {"fc.weight": {"shape": [2048, 10240]},                        # no layer prefix
                   "layers.0.self_attn.q_proj.weight": {"shape": [2048, 2048]},
                   "layers.0.self_attn.k_proj.weight": {"shape": [512, 2048]},
                   "layers.0.self_attn.v_proj.weight": {"shape": [512, 2048]},
                   "layers.0.self_attn.o_proj.weight": {"shape": [2048, 96]},    # K not in 64s
                   "layers.0.mlp.down_proj.weight": {"shape": [2048, 6240]}}    # K not in 64s
        types = D.section_types(tensors)
        self.assertEqual(types["fc.weight"], "NVFP4_PLANES")
        self.assertEqual([types["layers.0.self_attn." + n + "_proj.weight"] for n in "qkv"], ["NVFP4_PLANES"] * 3)
        self.assertEqual(types["layers.0.self_attn.o_proj.weight"], "Q8_0")
        self.assertEqual(types["layers.0.mlp.down_proj.weight"], "Q8_0")

    def test_other_tensors_stay_bf16(self):
        tensors = {"layers.1.mlp_conv.kernel_projection.weight": {"shape": [512, 2048]},
                   "layers.1.attention_conv.kernel_projection.weight": {"shape": [512, 2048]},
                   "candidate_selector.hidden_projection.weight": {"shape": [256, 2048]},
                   "layers.0.input_layernorm.weight": {"shape": [2048]},
                   "candidate_selector.predecessor_codebook": {"shape": [1024, 256]}}
        self.assertEqual(set(D.section_types(tensors).values()), {"BF16"})

    def test_plane_shape_and_uniform_fallback(self):
        for shape in ([0, 64], [128, 0], [-128, 64], [128, -64]):
            self.assertFalse(D.nvfp4_fits(shape))
        tensors = {"layers.1.mlp.gate_proj.weight": {"shape": [128, 64]},
                   "layers.1.mlp.up_proj.weight": {"shape": [128, 48]}}
        self.assertEqual(set(D.section_types(tensors).values()), {"BF16"})

    def test_fallback_chain(self):
        tensors = {"fc.weight": {"shape": [256, 48]},                            # K in neither 64s nor 32s
                   "layers.0.mlp.gate_proj.weight": {"shape": [256, 32]},        # K in 32s, not in 64s
                   "layers.0.mlp.up_proj.weight": {"shape": [256, 32]}}
        types = D.section_types(tensors)
        self.assertEqual(types["fc.weight"], "BF16")
        self.assertEqual([types["layers.0.mlp." + n + "_proj.weight"] for n in ("gate", "up")], ["Q8_0"] * 2)


class Nvfp4Planes(unittest.TestCase):
    def test_plane_bytes_match_the_hpp_formula(self):
        for rows, K, seed in ((128, 64, 3), (256, 128, 4)):
            raw = bf16_rows(rows, K, seed)
            blob, kind, scale = D.round_tensor("layers.0.self_attn.q_proj.weight", raw, [rows, K], "NVFP4_PLANES")
            self.assertEqual(kind, "NVFP4_PLANES")
            self.assertEqual(len(blob), rows * K // 64 * 36)
            f32 = S._bf16_to_f32(raw).reshape(rows, K)
            codes, sc, gs = CE.nvfp4_quantize(f32)
            self.assertEqual(blob, planes(codes, sc))
            self.assertEqual(scale, float(np.float32(gs)))
            self.assertEqual(scale, float(Q35.fp4q_global(float(np.abs(f32).max()))))

    def test_round_trip(self):
        rows, K = 256, 128
        raw = bf16_rows(rows, K, 5)
        blob, _, scale = D.round_tensor("fc.weight", raw, [rows, K], "NVFP4_PLANES")
        codes = np.frombuffer(blob[:rows * K // 2], np.uint8).reshape(rows, K // 2)
        r, g = np.meshgrid(np.arange(rows), np.arange(K // 16), indexing="ij")
        tiles = np.frombuffer(blob[rows * K // 2:], np.uint8)
        sc = tiles[((r // 128) * (K // 64) + g // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + g % 4]
        v = np.empty((rows, K), np.float64)
        v[:, 0::2], v[:, 1::2] = Q35.E2M1[codes & 15], Q35.E2M1[codes >> 4]
        recon = v * np.repeat(Q35.UE4M3[sc], 16, axis=1) * scale
        orig = S._bf16_to_f32(raw).reshape(rows, K).astype(np.float64)
        # each value lands within the E2M1 rounding step of its group's scale (a transposed plane or a wrong scale
        # would err by whole matrices, far past this)
        bound = 2.0 * np.repeat(Q35.UE4M3[sc], 16, axis=1) * scale
        self.assertTrue(np.all(np.abs(recon - orig) <= bound))

    def test_all_zeros_gets_the_scale_one(self):
        blob, kind, scale = D.round_tensor("fc.weight", np.zeros((128, 64), np.uint16), [128, 64], "NVFP4_PLANES")
        self.assertEqual((kind, scale), ("NVFP4_PLANES", 1.0))
        self.assertEqual(blob, bytes(128 * 64 // 64 * 36))


class SectionRecords(unittest.TestCase):
    def test_records(self):
        specs = [("fc.weight", 128, 64), ("layers.0.self_attn.q_proj.weight", 128, 128),
                 ("layers.0.self_attn.o_proj.weight", 128, 96),
                 ("layers.0.mlp_conv.kernel_projection.weight", 128, 128)]
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "drafter.bin"
            data, tensors = b"", {}
            for i, (name, rows, K) in enumerate(specs):
                raw = bf16_rows(rows, K, i + 1)
                tensors[name] = {"shape": [rows, K], "offset": len(data), "bytes": raw.nbytes}
                data += raw.tobytes()
            src.write_bytes(data)
            out = io.BytesIO()
            D.write_section(src, tensors, out)
            fc = tensors["fc.weight"]
            self.assertEqual((fc["type"], fc["bytes"]), ("NVFP4_PLANES", 128 * 64 // 64 * 36))
            self.assertIsInstance(fc["scale"], float)
            q = tensors["layers.0.self_attn.q_proj.weight"]
            self.assertEqual((q["type"], q["bytes"]), ("NVFP4_PLANES", 128 * 128 // 64 * 36))
            self.assertIsInstance(q["scale"], float)
            o = tensors["layers.0.self_attn.o_proj.weight"]
            self.assertEqual((o["type"], o["bytes"]), ("Q8_0", 128 * 96 // 32 * 34))
            self.assertNotIn("scale", o)
            conv = tensors["layers.0.mlp_conv.kernel_projection.weight"]
            self.assertEqual((conv["type"], conv["bytes"]), ("BF16", 128 * 128 * 2))
            self.assertNotIn("scale", conv)
            for t in tensors.values():
                self.assertEqual(t["offset"] % 256, 0)
            self.assertEqual(out.tell(), max(t["offset"] + t["bytes"] for t in tensors.values()))

    def test_q8_and_bf16_unchanged(self):
        raw = bf16_rows(64, 64, 2)
        blob, kind, scale = D.round_tensor("layers.0.mlp.up_proj.weight", raw, [64, 64])
        self.assertEqual((kind, scale), ("Q8_0", None))
        self.assertEqual(blob, S.q8_0(S._bf16_to_f32(raw)))
        # a shape that would fit the planes still takes stored_type's Q8_0 without a kind: the 3-arg callers are unchanged
        raw2 = bf16_rows(128, 128, 6)
        blob2, kind2, scale2 = D.round_tensor("layers.0.mlp.up_proj.weight", raw2, [128, 128])
        self.assertEqual((kind2, scale2), ("Q8_0", None))
        self.assertEqual(blob2, S.q8_0(S._bf16_to_f32(raw2)))
        norm = bf16_rows(1, 64, 7)
        self.assertEqual(D.round_tensor("layers.0.input_layernorm.weight", norm, [64]), (norm.tobytes(), "BF16", None))


class TargetLayers(unittest.TestCase):
    def record(self, targets, **kw):
        H = 64
        shapes = {n: [H, H] for n in D.wanted(1)} | {"fc.weight": [H, H * len(targets)]}
        head, at = {}, 0
        for name, (rows, K) in shapes.items():
            head[name] = {"dtype": "BF16", "shape": [rows, K], "data_offsets": [at, at + rows * K * 2]}
            at += rows * K * 2
        cfg = {"architectures": ["DFlash2DraftModel"], "num_hidden_layers": 1, "hidden_size": H, "vocab_size": 100,
               "layer_types": ["sliding_attention"], "sliding_window": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
               "head_dim": 128, "intermediate_size": H, "rope_theta": 1e4,
               "dflash_config": {"conv_kernel_size": 2, "target_layer_ids": targets, "block_size": 8, "mask_token_id": 9,
                                 "conv_group_size": 16, "selector_rank": 8, "selector_top_k": 4}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.safetensors"
            text = json.dumps(head).encode()
            path.write_bytes(len(text).to_bytes(8, "little") + text + bytes(at))
            return D.dflash2_record(path, cfg, H, 100, 48, **kw)

    def test_block_input_is_the_default(self):
        r = self.record([0, 5])
        self.assertEqual(r["target_layers"], [0, 5])
        self.assertNotIn("mean_layers", r)

    def test_mean_has_its_own_layer_key(self):
        r = self.record([45, 5], hc_mean=True)
        self.assertEqual(r["mean_layers"], [45, 5])
        self.assertNotIn("target_layers", r)


class Rope(unittest.TestCase):
    def test_top_level(self):
        self.assertEqual(D.rope_theta({"rope_theta": 10000.0}), 10000.0)

    def test_rope_parameters(self):   # transformers 5
        self.assertEqual(D.rope_theta({"rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}}), 10000.0)

    def test_refused(self):
        for cfg in ({}, {"rope_parameters": {"rope_theta": 1e6, "rope_type": "yarn"}},
                    {"rope_theta": 1e4, "partial_rotary_factor": 0.5}):
            with self.assertRaises(SystemExit):
                D.rope_theta(cfg)

class Staged(unittest.TestCase):
    def test_read_by_name_then_removed(self):
        """The section's bytes are read back by name while the context is open (which a NamedTemporaryFile open with
        delete on close refuses on Windows), and the file is gone after it."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            with D.staged_file(Path(d), ".dflash2-") as f:
                f.write(b"section bytes")
                f.close()
                with open(f.name, "rb") as r:
                    self.assertEqual(r.read(), b"section bytes")
                name = f.name
            self.assertFalse(Path(name).exists())
            with self.assertRaises(RuntimeError), D.staged_file(Path(d), ".dflash2-") as f:
                name = f.name
                raise RuntimeError
            self.assertFalse(Path(name).exists())


if __name__ == "__main__":
    unittest.main()
