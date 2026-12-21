"""Tests for tools/convert/nemochonk_gguf.py (NemoChonk / Mistral 5 GGUF -> .basalt).

Includes a synthetic tiny Nemochonk release (one GDP+MoE block, one SDSA+dense block, an MTP GGUF) converted end to end
through convert.py --gguf --no-vision, plus unit checks of the port inversion and the GGUF->pack householder order.

    python3 -m unittest discover -s tools/convert -p 'test_nemochonk_gguf.py'
"""
from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "convert"))

from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402
import nemochonk_gguf as NC  # noqa: E402

N_EMBD = 256
N_HEAD = 1
HEAD_DIM = 256
GDP_HEADS = 2
STREAMS = 3
N_EXPERT = 4
N_USED = 2
LATENT = 256
FF_EXP = 256
FF_DENSE = 256
VOCAB = 32
IDX_HEADS = 1
IDX_DIM = 128
CONV_K = 4


def _f32(shape_ne, values):
    a = np.asarray(values, dtype=np.float32).reshape(*reversed(shape_ne))
    return a.tobytes()


def _mat(rng, rows, cols, scale=0.05):
    return (rng.standard_normal((rows, cols)) * scale).astype(np.float32)


def _add_f32(gw, name, shape, arr):
    gw.add_raw(name, shape, "F32", np.ascontiguousarray(arr, dtype="<f4").tobytes())


def _add_bf16(gw, name, shape, arr):
    gw.add_raw(name, shape, "BF16", NC._f32_to_bf16(arr).tobytes())


def _add_blocks(gw, name, shape, type_name, rng):
    block_elems, block_bytes = NC.BLOCK_GEOMETRY[type_name]
    n = int(np.prod(shape))
    assert n % block_elems == 0
    gw.add_raw(name, shape, type_name, rng.integers(0, 256, size=n // block_elems * block_bytes,
                                                    dtype=np.uint8).tobytes())


def _ports(gw, prefix, rng):
    read = np.array([0.5, 0.25, 0.75], dtype=np.float32)
    write = np.array([1.0, 0.5, 1.5], dtype=np.float32)
    mix = np.diag([0.95, 0.8, 0.9]).astype(np.float32)
    gw.add_raw(f"{prefix}_read.weight", [STREAMS], "F32", read.tobytes())
    gw.add_raw(f"{prefix}_write.weight", [STREAMS], "F32", write.tobytes())
    _add_f32(gw, f"{prefix}_mix.weight", [STREAMS, STREAMS], mix)


def _write_tiny_ggufs(main_path: pathlib.Path, mtp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(7)

    gw = GGUFWriter()
    gw.add("general.architecture", "nemochonk")
    gw.add("general.name", "NemoChonk-Tiny")
    gw.add("nemochonk.block_count", 2, "u32")
    gw.add("nemochonk.embedding_length", N_EMBD, "u32")
    gw.add("nemochonk.attention.head_count", N_HEAD, "u32")
    gw.add("nemochonk.attention.key_length", HEAD_DIM, "u32")
    gw.add("nemochonk.vocab_size", VOCAB, "u32")
    gw.add("nemochonk.context_length", 4096, "u32")
    gw.add("nemochonk.expert_count", N_EXPERT, "u32")
    gw.add("nemochonk.expert_used_count", N_USED, "u32")
    gw.add("nemochonk.expert_shared_count", 1, "u32")
    gw.add("nemochonk.moe_latent_size", LATENT, "u32")
    gw.add("nemochonk.attention.indexer.head_count", IDX_HEADS, "u32")
    gw.add("nemochonk.attention.indexer.key_length", IDX_DIM, "u32")
    gw.add("nemochonk.attention.indexer.top_k", 4, "u32")
    gw.add("nemochonk.ssm.group_count", GDP_HEADS, "u32")
    gw.add("nemochonk.ssm.conv_kernel", CONV_K, "u32")
    gw.add("nemochonk.hyper_connection.count", STREAMS, "u32")
    gw.add("nemochonk.attention.layer_norm_rms_epsilon", 1e-5, "f32")
    gw.add("nemochonk.attention.layer_norm_epsilon", 1e-6, "f32")
    gw.add("nemochonk.expert_weights_scale", 3.16, "f32")
    gw.add("nemochonk.expert_feed_forward_length", [FF_EXP, 0], "array:u32")
    gw.add("nemochonk.feed_forward_length", [0, FF_DENSE], "array:u32")

    tokens = [f"t{i}" for i in range(VOCAB)]
    gw.add("tokenizer.ggml.model", "gpt2")
    gw.add("tokenizer.ggml.pre", "tekken-num3")
    gw.add("tokenizer.ggml.tokens", tokens, "array:string")
    gw.add("tokenizer.ggml.merges", [], "array:string")
    gw.add("tokenizer.ggml.token_type", [1] * VOCAB, "array:i32")
    gw.add("tokenizer.ggml.bos_token_id", 1, "u32")
    gw.add("tokenizer.ggml.eos_token_id", 2, "u32")
    gw.add("tokenizer.ggml.padding_token_id", 3, "u32")
    gw.add("tokenizer.ggml.unknown_token_id", 0, "u32")
    gw.add("tokenizer.ggml.add_bos_token", False, "bool")
    gw.add("tokenizer.chat_template", "{{ messages }}")

    # globals
    _add_bf16(gw, "token_embd.weight", [N_EMBD, VOCAB], _mat(rng, VOCAB, N_EMBD))
    _add_f32(gw, "output.weight", [N_EMBD, VOCAB], _mat(rng, VOCAB, N_EMBD))
    _add_f32(gw, "output_norm.weight", [N_EMBD], np.ones(N_EMBD, dtype=np.float32))
    _add_f32(gw, "hc_head_read.weight", [STREAMS], np.array([0.5, 0.25, 0.75], dtype=np.float32))

    # block 0: GDP mixer + MoE
    gw.add_raw("blk.0.attn_norm.weight", [N_EMBD], "F32", np.ones(N_EMBD, dtype=np.float32).tobytes())
    _ports(gw, "blk.0.hc_attn", rng)
    _ports(gw, "blk.0.hc_ffn", rng)
    _add_f32(gw, "blk.0.hc_moe_read.weight", [STREAMS], np.array([0.5, 0.25, 0.75], dtype=np.float32))
    nq, nk, nv, ngate = GDP_HEADS * NC.GDP_K, GDP_HEADS * NC.GDP_N * NC.GDP_K, GDP_HEADS * NC.GDP_N * NC.GDP_V, GDP_HEADS * NC.GDP_V
    _add_f32(gw, "blk.0.attn_q.weight", [N_EMBD, nq], _mat(rng, nq, N_EMBD))
    _add_f32(gw, "blk.0.attn_k.weight", [N_EMBD, nk], _mat(rng, nk, N_EMBD))
    _add_f32(gw, "blk.0.attn_v.weight", [N_EMBD, nv], _mat(rng, nv, N_EMBD))
    _add_f32(gw, "blk.0.attn_gate.weight", [N_EMBD, ngate], _mat(rng, ngate, N_EMBD))
    _add_f32(gw, "blk.0.attn_output.weight", [ngate, N_EMBD], _mat(rng, N_EMBD, ngate))
    _add_f32(gw, "blk.0.ssm_a.weight", [GDP_HEADS], np.array([-1.5, -2.0], dtype=np.float32))
    _add_f32(gw, "blk.0.ssm_alpha.weight", [N_EMBD, GDP_HEADS], _mat(rng, GDP_HEADS, N_EMBD))
    _add_f32(gw, "blk.0.ssm_beta.weight", [N_EMBD, GDP_HEADS * NC.GDP_N], _mat(rng, GDP_HEADS * NC.GDP_N, N_EMBD))
    _add_f32(gw, "blk.0.ssm_conv1d.weight", [CONV_K, nq + nk + nv], _mat(rng, nq + nk + nv, CONV_K))
    _add_f32(gw, "blk.0.ssm_dt.bias", [GDP_HEADS], np.zeros(GDP_HEADS, dtype=np.float32))
    _add_f32(gw, "blk.0.ssm_norm.weight", [ngate], np.ones(ngate, dtype=np.float32))
    _add_f32(gw, "blk.0.ffn_norm.weight", [N_EMBD], np.ones(N_EMBD, dtype=np.float32))
    _add_f32(gw, "blk.0.ffn_pre_exp_norm.weight", [N_EMBD], np.ones(N_EMBD, dtype=np.float32))
    _add_f32(gw, "blk.0.ffn_gate_inp.weight", [N_EMBD, N_EXPERT], _mat(rng, N_EXPERT, N_EMBD))
    _add_f32(gw, "blk.0.exp_probs_b.bias", [N_EXPERT], np.zeros(N_EXPERT, dtype=np.float32))
    _add_f32(gw, "blk.0.ffn_latent_down.weight", [N_EMBD, LATENT], _mat(rng, LATENT, N_EMBD))
    _add_f32(gw, "blk.0.ffn_routed_norm.weight", [LATENT], np.ones(LATENT, dtype=np.float32))
    _add_f32(gw, "blk.0.ffn_latent_up.weight", [LATENT, N_EMBD], _mat(rng, N_EMBD, LATENT))
    _add_f32(gw, "blk.0.ffn_up_shexp.weight", [N_EMBD, FF_EXP], _mat(rng, FF_EXP, N_EMBD))
    _add_f32(gw, "blk.0.ffn_down_shexp.weight", [FF_EXP, N_EMBD], _mat(rng, N_EMBD, FF_EXP))
    _add_blocks(gw, "blk.0.ffn_up_exps.weight", [LATENT, FF_EXP, N_EXPERT], "IQ2_XXS", rng)
    _add_blocks(gw, "blk.0.ffn_down_exps.weight", [FF_EXP, LATENT, N_EXPERT], "IQ1_S", rng)

    # block 1: SDSA mixer + dense MLP
    gw.add_raw("blk.1.attn_norm.weight", [N_EMBD], "F32", np.ones(N_EMBD, dtype=np.float32).tobytes())
    _ports(gw, "blk.1.hc_attn", rng)
    _ports(gw, "blk.1.hc_ffn", rng)
    q_rows = N_HEAD * HEAD_DIM
    _add_f32(gw, "blk.1.attn_q.weight", [N_EMBD, q_rows], _mat(rng, q_rows, N_EMBD))
    _add_f32(gw, "blk.1.attn_k.weight", [N_EMBD, HEAD_DIM], _mat(rng, HEAD_DIM, N_EMBD))
    _add_f32(gw, "blk.1.attn_v.weight", [N_EMBD, HEAD_DIM], _mat(rng, HEAD_DIM, N_EMBD))
    _add_f32(gw, "blk.1.attn_output.weight", [q_rows, N_EMBD], _mat(rng, N_EMBD, q_rows))
    _add_f32(gw, "blk.1.indexer.attn_q_b.weight", [N_EMBD, IDX_HEADS * IDX_DIM], _mat(rng, IDX_HEADS * IDX_DIM, N_EMBD))
    _add_f32(gw, "blk.1.indexer.attn_k.weight", [N_EMBD, IDX_DIM], _mat(rng, IDX_DIM, N_EMBD))
    _add_f32(gw, "blk.1.indexer.proj.weight", [N_EMBD, 4], _mat(rng, 4, N_EMBD))
    _add_f32(gw, "blk.1.indexer.q_norm.weight", [N_EMBD], np.ones(N_EMBD, dtype=np.float32))
    _add_f32(gw, "blk.1.indexer.q_norm.bias", [N_EMBD], np.zeros(N_EMBD, dtype=np.float32))
    _add_f32(gw, "blk.1.indexer.k_norm.weight", [IDX_DIM], np.ones(IDX_DIM, dtype=np.float32))
    _add_f32(gw, "blk.1.indexer.k_norm.bias", [IDX_DIM], np.zeros(IDX_DIM, dtype=np.float32))
    _add_f32(gw, "blk.1.ffn_norm.weight", [N_EMBD], np.ones(N_EMBD, dtype=np.float32))
    _add_f32(gw, "blk.1.ffn_up.weight", [N_EMBD, FF_DENSE], _mat(rng, FF_DENSE, N_EMBD))
    _add_f32(gw, "blk.1.ffn_down.weight", [FF_DENSE, N_EMBD], _mat(rng, N_EMBD, FF_DENSE))

    gw.write(main_path)

    # MTP GGUF: blk.40.* only
    gm = GGUFWriter()
    gm.add("general.architecture", "nemochonk")
    gm.add("general.name", "NemoChonk-Tiny-MTP")
    gm.add("nemochonk.block_count", 3, "u32")
    _add_f32(gm, "blk.40.nextn.enorm.weight", [N_EMBD], np.ones(N_EMBD, dtype=np.float32))
    _add_f32(gm, "blk.40.nextn.hnorm.weight", [N_EMBD], np.ones(N_EMBD, dtype=np.float32))
    _add_f32(gm, "blk.40.nextn.shared_head_norm.weight", [N_EMBD], np.ones(N_EMBD, dtype=np.float32))
    _add_f32(gm, "blk.40.nextn.eh_proj.weight", [2 * N_EMBD, N_EMBD], _mat(rng, N_EMBD, 2 * N_EMBD))
    _add_f32(gm, "blk.40.attn_norm.weight", [N_EMBD], np.ones(N_EMBD, dtype=np.float32))
    _add_f32(gm, "blk.40.attn_q.weight", [N_EMBD, q_rows], _mat(rng, q_rows, N_EMBD))
    _add_f32(gm, "blk.40.attn_k.weight", [N_EMBD, HEAD_DIM], _mat(rng, HEAD_DIM, N_EMBD))
    _add_f32(gm, "blk.40.attn_v.weight", [N_EMBD, HEAD_DIM], _mat(rng, HEAD_DIM, N_EMBD))
    _add_f32(gm, "blk.40.attn_output.weight", [q_rows, N_EMBD], _mat(rng, N_EMBD, q_rows))
    _add_f32(gm, "blk.40.indexer.attn_q_b.weight", [N_EMBD, IDX_HEADS * IDX_DIM], _mat(rng, IDX_HEADS * IDX_DIM, N_EMBD))
    _add_f32(gm, "blk.40.indexer.attn_k.weight", [N_EMBD, IDX_DIM], _mat(rng, IDX_DIM, N_EMBD))
    _add_f32(gm, "blk.40.indexer.proj.weight", [N_EMBD, 4], _mat(rng, 4, N_EMBD))
    _add_f32(gm, "blk.40.indexer.q_norm.weight", [N_EMBD], np.ones(N_EMBD, dtype=np.float32))
    _add_f32(gm, "blk.40.indexer.q_norm.bias", [N_EMBD], np.zeros(N_EMBD, dtype=np.float32))
    _add_f32(gm, "blk.40.indexer.k_norm.weight", [IDX_DIM], np.ones(IDX_DIM, dtype=np.float32))
    _add_f32(gm, "blk.40.indexer.k_norm.bias", [IDX_DIM], np.zeros(IDX_DIM, dtype=np.float32))
    _add_f32(gm, "blk.40.ffn_norm.weight", [N_EMBD], np.ones(N_EMBD, dtype=np.float32))
    _add_f32(gm, "blk.40.ffn_pre_exp_norm.weight", [N_EMBD], np.ones(N_EMBD, dtype=np.float32))
    _add_f32(gm, "blk.40.ffn_gate_inp.weight", [N_EMBD, N_EXPERT], _mat(rng, N_EXPERT, N_EMBD))
    _add_f32(gm, "blk.40.exp_probs_b.bias", [N_EXPERT], np.zeros(N_EXPERT, dtype=np.float32))
    _add_f32(gm, "blk.40.ffn_latent_down.weight", [N_EMBD, LATENT], _mat(rng, LATENT, N_EMBD))
    _add_f32(gm, "blk.40.ffn_routed_norm.weight", [LATENT], np.ones(LATENT, dtype=np.float32))
    _add_f32(gm, "blk.40.ffn_latent_up.weight", [LATENT, N_EMBD], _mat(rng, N_EMBD, LATENT))
    _add_f32(gm, "blk.40.ffn_up_shexp.weight", [N_EMBD, FF_EXP], _mat(rng, FF_EXP, N_EMBD))
    _add_f32(gm, "blk.40.ffn_down_shexp.weight", [FF_EXP, N_EMBD], _mat(rng, N_EMBD, FF_EXP))
    _add_blocks(gm, "blk.40.ffn_up_exps.weight", [LATENT, FF_EXP, N_EXPERT], "MXFP4", rng)
    _add_blocks(gm, "blk.40.ffn_down_exps.weight", [FF_EXP, LATENT, N_EXPERT], "MXFP4", rng)
    gm.write(mtp_path)


class HelperTest(unittest.TestCase):
    def test_gdp_householder_order(self):
        # GGUF order (householder j, head h, dim d); pack order (head h, j, d), values distinct
        a = np.arange(NC.GDP_N * 2 * NC.GDP_K, dtype=np.float32).reshape(NC.GDP_N, 2, NC.GDP_K)
        b = NC._gdp_hj(a.reshape(-1), 2, NC.GDP_N, NC.GDP_K)
        self.assertEqual(b.shape, (NC.GDP_N * 2 * NC.GDP_K,))
        self.assertEqual(b.dtype, a.dtype)
        bv = b.reshape(2, NC.GDP_N, NC.GDP_K)
        for h in range(2):
            for j in range(NC.GDP_N):
                np.testing.assert_array_equal(bv[h, j], a[j, h])

    def test_logit_clamps_saturated_gates(self):
        self.assertEqual(NC.logit(0.0), -NC.LOGIT_FLOOR)
        self.assertEqual(NC.logit(1.0), NC.LOGIT_FLOOR)
        self.assertEqual(NC.logit(-0.5), -NC.LOGIT_FLOOR)
        self.assertEqual(NC.logit(1.5), NC.LOGIT_FLOOR)
        self.assertAlmostEqual(NC.logit(0.5), 0.0, places=7)
        self.assertAlmostEqual(NC.logit(0.25), math.log(1 / 3), places=7)

    def test_bf16_rounding(self):
        x = np.array([1.0, 1.00390625, 1.0078125, -2.5], dtype=np.float32)
        got = NC._f32_to_bf16(x).view("<u2")
        self.assertEqual(got.dtype, np.dtype("<u2"))
        self.assertEqual(got[0], 0x3F80)
        self.assertEqual(got[1], 0x3F80)
        self.assertEqual(got[2], 0x3F81)   # ties to even
        self.assertEqual(got[3], 0xC020)


class TinyNemochonkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        td = pathlib.Path(cls._tmp.name)
        cls.main = td / "tiny-nemochonk.gguf"
        cls.mtp = td / "mtp-tiny.gguf"
        _write_tiny_ggufs(cls.main, cls.mtp)
        cls.out = td / "tiny.basalt"
        cls.result = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "convert" / "convert.py"), "--gguf", str(cls.main),
             "--no-vision", "--out", str(cls.out), "--workers", "2", "--force"],
            capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self.assertEqual(self.result.returncode, 0, self.result.stderr + self.result.stdout)
        self.m = ModelFile(str(self.out))
        self.meta = json.loads(self.m.read("meta"))

    def test_sections_and_sizes_verify(self):
        for sec in ("experts", "experts.layout", "gguf", "meta"):
            self.assertIn(sec, self.m.sections, sec)
            self.assertTrue(self.m.verify(sec), sec)
        self.assertEqual(self.meta["arch"], "mistral5")
        kv = self.meta["gguf_kv"]
        self.assertEqual(kv["general.architecture"], "mistral5")
        self.assertEqual(kv["mistral5.layer_pattern"], "ME*-")
        self.assertEqual(kv["mistral5.block_count"], 4)
        self.assertEqual(kv["mistral5.expert_layer_count"], 1)
        self.assertEqual(kv["mistral5.gdp.householder_count"], 3)
        self.assertEqual(kv["mistral5.tokenizer.version"], "v15")
        self.assertEqual(kv["tokenizer.ggml.pre"], "mistral5")
        self.assertNotIn("mistral5.vision.block_count", kv)

    def _f32_tensor(self, name):
        t = self.meta["tensors"][name]
        off = t["offset"]
        raw = self.m.read("gguf")[off:off + t["bytes"]]
        return np.frombuffer(raw, dtype="<f4")

    def test_ports_invert_gates(self):
        # read weights [0.5, 0.25, 0.75] -> logit 0, -ln3, +ln3
        np.testing.assert_allclose(self._f32_tensor("blk.0.attn_read"), [0.0, -math.log(3), math.log(3)], atol=1e-6)
        # write weights [1.0, 0.5, 1.5] -> write/2 = [0.5, 0.25, 0.75] -> same logits
        np.testing.assert_allclose(self._f32_tensor("blk.0.attn_write"), [0.0, -math.log(3), math.log(3)], atol=1e-6)
        # retain from hc_mix diagonal [0.95, 0.8, 0.9]: p = (1-m)/0.1 = [0.5, 2.0, 1.0];
        # logit(0.5)=0, logit(2 and 1) clamped at +16.75 -> retain [0, -16.75, -16.75]
        np.testing.assert_allclose(self._f32_tensor("blk.0.attn_retain"), [0.0, -16.75, -16.75], atol=1e-6)
        # moe_read / readout use logit(0.5), logit(0.25), logit(0.75) directly
        np.testing.assert_allclose(self._f32_tensor("blk.0.moe_read"), [0.0, -math.log(3), math.log(3)], atol=1e-6)
        np.testing.assert_allclose(self._f32_tensor("readout"), [0.0, -math.log(3), math.log(3)], atol=1e-6)
        # the SDSA mixer is sublayer 2, its dense MLP sublayer 3
        self.assertIn("blk.2.attn_retain", self.meta["tensors"])
        self.assertIn("blk.3.ffn_retain", self.meta["tensors"])

    def test_experts_layout_mixed_types(self):
        layout = self.m.read("experts.layout").decode()
        lines = [l for l in layout.splitlines() if l and not l.startswith("#")]
        self.assertEqual(len(lines), 2)   # MoE layer 0 + MTP layer 1
        parts = [l.split() for l in lines]
        self.assertEqual(parts[0][:3], ["0", "16", "19"])   # IQ2_XXS up, IQ1_S down
        self.assertEqual(parts[1][:3], ["1", "39", "39"])   # MXFP4 MTP
        # blob = n_expert * (up row bytes * ff_exp + down row bytes * latent)
        up_eb = FF_EXP * (LATENT // 256 * 66)
        dn_eb = LATENT * (FF_EXP // 256 * 50)
        self.assertEqual(int(parts[0][4]), up_eb + dn_eb)

    def test_tensor_table(self):
        t = self.meta["tensors"]
        self.assertEqual(t["token_embd"]["type"], "BF16")
        self.assertEqual(t["output"]["type"], "MXFP8")
        self.assertEqual(t["blk.0.gdp_in"]["type"], "MXFP8")
        self.assertEqual(t["blk.2.attn_qkv"]["type"], "MXFP8")
        self.assertEqual(t["blk.2.idx_kw"]["shape"], [N_EMBD, 144])   # idx_kw rows (128+4) padded to 144, meta shape reversed
        self.assertEqual(t["blk.0.gdp_a_log"]["type"], "F32")
        self.assertIn("mtp.eh_proj", t)
        self.assertIn("mtp.shexp_down", t)


if __name__ == "__main__":
    unittest.main()
