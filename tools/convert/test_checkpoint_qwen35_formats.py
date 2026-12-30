from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import subprocess
import tempfile
import unittest

import checkpoint as C
import checkpoint_qwen35 as Q
import checkpoint_qwen35moe as M
import model_sections as S
import numpy as np
from model_file import ModelFile
from test_checkpoint import needs_regex, write_safetensors
from test_checkpoint_qwen35 import E4M3, FF, HERE, QKV, VALUE, VOCAB, Fixture, H, Pack


def planes(codes: np.ndarray, sc: np.ndarray) -> bytes:
    """NVFP4_PLANES bytes of codes [rows, K / 2] and UE4M3 scales [rows, K / 16] (nvfp4_planes.hpp's formula)."""
    rows, cols = codes.shape[0], codes.shape[1] * 2
    tiles = np.zeros(rows * cols // 16, np.uint8)
    r, q = np.meshgrid(np.arange(rows), np.arange(cols // 16), indexing="ij")
    tiles[((r // 128) * (cols // 64) + q // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + q % 4] = sc
    return codes.tobytes() + tiles.tobytes()


def nvfp4_dequant(codes: np.ndarray, sc: np.ndarray) -> np.ndarray:
    v = np.empty((codes.shape[0], codes.shape[1] * 2), np.float64)
    v[:, 0::2], v[:, 1::2] = Q.E2M1[codes & 15], Q.E2M1[codes >> 4]
    return v * np.repeat(E4M3[sc], 16, axis=1)


@needs_regex
class Qwen35CompressedTensorsTest(unittest.TestCase):
    """The compressed-tensors checkpoint: GDN, attention and MLP projections move as planes with 1 / weight_global_scale,
    the a / b projections become BF16 of their values, the BF16 head is rounded to NVFP4 (--head nvfp4)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        (t / "ck").mkdir()
        cls.fx = Fixture(t / "ck", ct=True)
        out = t / "x.basalt"
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(t / "ck"), "--out", str(out),
                            "--head", "nvfp4", "--workers", "2"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        cls.p = Pack(out, t)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.fx, self.p = type(self).fx, type(self).p

    def check_planes(self, name, src, rows=None, cols=None):
        codes, sc, g = self.fx.fp4[src]
        if rows is not None:
            codes, sc = codes[rows], sc[rows]
        if cols is not None:   # whole 128-value heads move: their code bytes and their group scales
            codes, sc = codes[:, cols[::2] // 2], sc[:, cols[::16] // 16]
        T = self.p.meta["tensors"][name]
        self.assertEqual((T["type"], T["shape"]), ("NVFP4_PLANES", [codes.shape[1] * 2, codes.shape[0]]), name)
        self.assertEqual(self.p.raw(name), planes(np.ascontiguousarray(codes), np.ascontiguousarray(sc)), name)
        self.assertEqual(self.p.f32(name[:-len(".weight")] + ".scale").tolist(), [float(np.float32(1 / np.float64(g)))], name)

    def test_projections_as_planes(self):
        L0, L1 = "model.language_model.layers.0.", "model.language_model.layers.1."
        self.check_planes("blk.0.attn_qkv.weight", L0 + "linear_attn.in_proj_qkv.weight", rows=S.gdn_index(QKV, S.GDN_QK_ROWS))
        self.check_planes("blk.0.attn_gate.weight", L0 + "linear_attn.in_proj_z.weight", rows=S.gdn_index(VALUE, 0))
        self.check_planes("blk.0.ssm_out.weight", L0 + "linear_attn.out_proj.weight", cols=S.gdn_index(VALUE, 0))
        for hf, g in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
            self.check_planes(f"blk.1.{g}.weight", L1 + f"self_attn.{hf}.weight")
        for l in (0, 1):
            for n in ("gate", "up", "down"):
                self.check_planes(f"blk.{l}.ffn_{n}.weight", f"model.language_model.layers.{l}.mlp.{n}_proj.weight")
        self.assertEqual(self.p.meta["tensors"]["mtp.ffn_gate.weight"]["type"], "Q8_0")

    def test_gdn_gates_as_bf16(self):
        L = "model.language_model.layers.0.linear_attn."
        for hf, g in (("in_proj_a", "ssm_alpha"), ("in_proj_b", "ssm_beta")):
            codes, sc, gs = self.fx.fp4[L + hf + ".weight"]
            x = (nvfp4_dequant(codes, sc) / np.float64(gs))[S.gdn_block_source()]
            got = self.p.bf16(f"blk.0.{g}.weight").astype(np.float64)
            self.assertEqual(self.p.meta["tensors"][f"blk.0.{g}.weight"]["type"], "BF16")
            # to nearest: within half a BF16 step (8 significant bits)
            self.assertTrue((np.abs(got - x) <= np.abs(x) * 2.0 ** -8 + 1e-30).all(), g)
            np.testing.assert_array_equal(got, Q.bf16_round(x).astype(np.uint32).__lshift__(16).view(np.float32))

    def test_bf16_rounding(self):
        x = np.array([1 + 2 ** -8, 1 + 3 * 2 ** -8, 1 + 2 ** -8 + 2 ** -30, -(1 + 2 ** -8), 0.0, 3.0])
        u = Q.bf16_round(x).astype(np.uint32) << 16
        np.testing.assert_array_equal(u.view(np.float32), [1.0, 1 + 4 * 2 ** -8, 1 + 2 * 2 ** -8, -1.0, 0.0, 3.0])

    def test_head_rounded_to_nvfp4(self):
        x = self.fx.v["lm_head.weight"]
        T = self.p.meta["tensors"]["output.weight"]
        self.assertEqual((T["type"], T["shape"]), ("NVFP4_PLANES", [H, VOCAB]))
        gs = np.float32(np.abs(x).max()) / np.float32(2688)
        self.assertEqual(self.p.f32("output.scale").tolist(), [float(gs)])
        raw = np.frombuffer(self.p.raw("output.weight"), np.uint8)
        codes = raw[:VOCAB * H // 2].reshape(VOCAB, H // 2)
        r, q = np.meshgrid(np.arange(VOCAB), np.arange(H // 16), indexing="ij")
        sc = raw[VOCAB * H // 2:][((r // 128) * (H // 64) + q // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + q % 4]
        got = nvfp4_dequant(codes, sc) * np.float64(gs)
        # each group's scale is the least-error one of those tried, so no worse than amax / 6 (round to nearest)
        g = x.reshape(VOCAB, H // 16, 16).astype(np.float64)
        s0 = E4M3[Q.ue4m3_round(np.abs(g).max(-1).astype(np.float32) / (np.float32(6) * gs))] * gs
        q0 = Q.E2M1[Q.e2m1_round((g / np.where(s0 > 0, s0, 1)[..., None]).astype(np.float32))] * s0[..., None]
        err = ((got.reshape(g.shape) - g) ** 2).sum(-1)
        err0 = ((q0 - g) ** 2).sum(-1)
        self.assertTrue((err <= err0 * (1 + 1e-6) + 1e-30).all())
        self.assertLess(err.sum(), err0.sum())
        self.assertIn("bf16_to_nvfp4", self.p.meta["checkpoint"])
        self.assertIn("nvfp4_bf16", self.p.meta["checkpoint"])

    def test_e2m1_rounding(self):
        x = np.array([0.25, 0.26, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.1, 100, -0.75, -0.1], np.float32)
        np.testing.assert_array_equal(Q.e2m1_round(x), [0, 1, 2, 2, 4, 4, 6, 6, 7, 7, 10, 0])


@needs_regex
class Qwen35Fp8HeadTest(unittest.TestCase):
    """The compressed-tensors checkpoint by default: the BF16 head becomes E4M3 rows, each with its FP32 scale."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        (t / "ck").mkdir()
        cls.fx = Fixture(t / "ck", ct=True)
        out = t / "x.basalt"
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(t / "ck"), "--out", str(out),
                            "--workers", "2"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        cls.p = Pack(out, t)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_head_as_fp8_rows(self):
        x = type(self).fx.v["lm_head.weight"]
        p = type(self).p
        T = p.meta["tensors"]["output.weight"]
        self.assertEqual((T["type"], T["type_id"], T["shape"]), ("F8_E4M3", 44, [H, VOCAB]))
        self.assertEqual(p.meta["tensors"]["output.scale"]["shape"], [VOCAB])
        sc = p.f32("output.scale")
        np.testing.assert_array_equal(sc, (np.abs(x).max(-1).astype(np.float32) / np.float32(448)).astype(np.float32))
        codes = np.frombuffer(p.raw("output.weight"), np.uint8).reshape(VOCAB, H)
        self.assertFalse(((codes & 0x7F) == 0x7F).any())
        got = E4M3[codes].astype(np.float64)
        ref = x.astype(np.float64) / sc.astype(np.float64)[:, None]
        # to nearest: no E4M3 value is closer than the one written
        cand = np.sort(np.unique(E4M3[np.isfinite(E4M3)]).astype(np.float64))
        i = np.clip(np.searchsorted(cand, ref), 1, len(cand) - 1)
        best = np.minimum(np.abs(cand[i] - ref), np.abs(cand[i - 1] - ref))
        np.testing.assert_array_equal(np.abs(got - ref), best)
        self.assertEqual(np.abs(got).max(-1).tolist(), [448.0] * VOCAB)   # each row's amax lands on the largest code
        self.assertIn("bf16_to_fp8", p.meta["checkpoint"])
        self.assertEqual(p.meta["tensors"]["blk.0.ffn_gate.weight"]["type"], "NVFP4_PLANES")   # only the head changes

    def test_e4m3_rounding(self):
        x = np.array([0.0, -0.0, 1.0625, 1.1875, -1.0625, 448.0, 500.0, -1000.0, 2.0 ** -10, 3 * 2.0 ** -10])
        np.testing.assert_array_equal(E4M3[Q.e4m3_round(x)], [0, 0, 1.0, 1.25, -1.0, 448, 448, -448, 0, 2.0 ** -8])


class Qwen35MoeTest(unittest.TestCase):
    def test_checkpoint_without_a_next_token_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fx = Fixture(d)
            # Keep the fixture's full-attention layer, replacing its dense FFN with routed experts and a shared expert.
            layer = "model.language_model.layers."
            fx.tens = {k.replace(layer + "1.", layer + "0."): v for k, v in fx.tens.items()
                       if not k.startswith((layer + "0.", "mtp.")) and not (k.startswith(layer) and ".mlp." in k)}
            mlp = layer + "0.mlp."
            fx.bf(mlp + "gate.weight", (2, H))
            fx.bf(mlp + "shared_expert_gate.weight", (1, H))
            for name in ("gate", "up", "down"):
                fx.bf(mlp + f"shared_expert.{name}_proj.weight", (H, FF) if name == "down" else (FF, H))
            fx.bf(mlp + "experts.gate_up_proj", (2, 2 * FF, H))
            fx.bf(mlp + "experts.down_proj", (2, H, FF))
            path = d / "model-00001-of-00001.safetensors"
            write_safetensors(path, fx.tens)
            ck = C.Checkpoint(d)
            ck.text.update(model_type=M.MoePlan.TEXT_TYPE, num_hidden_layers=1, layer_types=["full_attention"],
                           linear_num_value_heads=32, num_experts=2, num_experts_per_tok=1, moe_intermediate_size=FF,
                           shared_expert_intermediate_size=FF, mtp_num_hidden_layers=0)
            plan = M.MoePlan(ck)
            self.assertEqual(list(plan.experts), [0])
            self.assertIn("blk.0.ffn_gate_inp.weight", plan.tensors)
            self.assertFalse(any(k.startswith("mtp.") for k in plan.tensors))

            del ck.text["mtp_num_hidden_layers"]
            self.assertEqual(list(M.MoePlan(ck).experts), [0])

            # A partial or declared head is still required to be complete.
            fx.bf("mtp.norm.weight", (H,))
            write_safetensors(path, fx.tens)
            partial = C.Checkpoint(d)
            partial.text.update(ck.text, mtp_num_hidden_layers=0)
            with self.assertRaisesRegex(S.ConvertError, "mtp.fc.weight"):
                M.MoePlan(partial)
            ck.text["mtp_num_hidden_layers"] = 1
            with self.assertRaisesRegex(S.ConvertError, "mtp.layers.0.mlp.experts"):
                M.MoePlan(ck)


class Qwen35RefusalTest(unittest.TestCase):
    """The plan refuses checkpoints it would convert wrongly; Plan reads headers only, so no conversion runs."""

    def plan(self, extra=None, edit=None):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            Fixture(d, extra)
            if edit:
                cfg = json.loads((d / "config.json").read_text())
                edit(cfg)
                (d / "config.json").write_text(json.dumps(cfg))
            return Q.Plan(C.Checkpoint(d))

    def test_the_fixture_plans(self):
        t = self.plan().tensors
        self.assertIn("blk.1.attn_q.weight", t)
        self.assertEqual(t["output.weight"].form, "FP4")   # an NVFP4 head is kept whatever the --head default

    def test_unknown_tensor(self):
        with self.assertRaisesRegex(S.ConvertError, "no GGUF counterpart.*linear_attn.new_thing"):
            self.plan({"model.language_model.layers.0.linear_attn.new_thing.weight": ("BF16", (2,), b"\0" * 4)})

    def test_moe_checkpoint(self):
        with self.assertRaisesRegex(S.ConvertError, "num_experts"):
            self.plan(edit=lambda c: c["text_config"].update(num_experts=8))

    def test_other_gdn_geometry(self):
        with self.assertRaisesRegex(S.ConvertError, "GDN head geometry"):
            self.plan(edit=lambda c: c["text_config"].update(linear_num_value_heads=32))

    def test_wrong_model_type(self):
        with self.assertRaisesRegex(S.ConvertError, "qwen3_5_text"):
            self.plan(edit=lambda c: c["text_config"].update(model_type="qwen3_moe"))

    def test_fp8_head_needs_a_bf16_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            Fixture(d)
            with self.assertRaisesRegex(S.ConvertError, "--head fp8 rounds a BF16 head; lm_head.weight"):
                Q.Plan(C.Checkpoint(d), "fp8")

    def test_missing_layer_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fx = Fixture(d)
            del fx.tens["model.language_model.layers.1.self_attn.v_proj.weight"]
            del fx.tens["model.language_model.layers.1.self_attn.v_proj.weight_scale"]
            write_safetensors(d / "model-00001-of-00001.safetensors", fx.tens)
            with self.assertRaisesRegex(S.ConvertError, "lacks 1 tensors.*blk.1.attn_v.weight"):
                Q.Plan(C.Checkpoint(d))

    def test_nvfp4_scale_with_the_sign_bit(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fx = Fixture(d)
            codes, sc, g = fx.fp4["lm_head.weight"]
            sc = sc.copy()
            sc[0, 0] |= 0x80
            data = Q._job(("fp4s", str(d / "model-00001-of-00001.safetensors"),
                           C.Checkpoint(d).t["lm_head.weight_scale"][1], H, VOCAB, 0, VOCAB, None, 0, S.GDN_V_HEADS))
            self.assertIsInstance(data, bytes)      # the intact scales convert
            fx.tens["lm_head.weight_scale"] = ("F8_E4M3", sc.shape, sc.tobytes())
            write_safetensors(d / "model-00001-of-00001.safetensors", fx.tens)
            ck = C.Checkpoint(d)
            bad = Q._job(("fp4s", str(d / "model-00001-of-00001.safetensors"), ck.t["lm_head.weight_scale"][1], H, VOCAB, 0,
                          VOCAB, None, 0, S.GDN_V_HEADS))
            self.assertIsInstance(bad, str)

    def test_bf16_mlp_weight_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fx = Fixture(d)
            k = "model.language_model.layers.0.mlp.gate_proj.weight"
            base = k[:-len(".weight")]
            for side in (".weight_scale", ".weight_scale_2", ".input_scale"):
                fx.tens.pop(base + side, None)
            fx.bf(k, (FF, H))
            write_safetensors(d / "model-00001-of-00001.safetensors", fx.tens)
            with self.assertRaisesRegex(S.ConvertError, "NVFP4 codes are U8"):
                Q.Plan(C.Checkpoint(d))

    @needs_regex
    def test_scalar_base_model_and_single_nvfp4_decode(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            d = t / "ck"
            d.mkdir()
            Fixture(d, ct=True)
            # Scalar YAML base_model (not a list) must resolve to repo name, not its first letter "Q".
            (d / "README.md").write_text("---\nlicense: apache-2.0\nbase_model: Qwen/Qwen3.8-27B\n---\n")
            out = t / "scalar.basalt"
            r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(d), "--out", str(out),
                                "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            meta = json.loads(ModelFile(str(out)).read("meta"))
            self.assertEqual(meta["name"], "Qwen3.8-27B NVFP4")

            # float_bytes() on packed NVFP4 BF16 target (in_proj_a) must decode nvfp4_values only once.
            plan = Q.Plan(C.Checkpoint(d))
            orig = plan.nvfp4_values
            with mock.patch.object(plan, "nvfp4_values", side_effect=orig) as spy:
                got = plan.float_bytes("blk.0.ssm_alpha.weight")
            self.assertEqual(spy.call_count, 1)
            self.assertEqual(got, Q.bf16_round(orig("blk.0.ssm_alpha.weight", reorder=True)).tobytes())


if __name__ == "__main__":
    unittest.main()
