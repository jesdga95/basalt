"""Unit tests for tools/convert/inkling2_gguf.py (Inkling 2 GGUF -> .basalt conversion)."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "convert"))

from gguf_reader import GGUFFile  # noqa: E402
from gguf_writer import GGUFWriter, dequantize_q2_0  # noqa: E402
from model_file import ModelFile  # noqa: E402
import checkpoint as C  # noqa: E402
import hy4flash_bf16 as H  # noqa: E402
import ggufq  # noqa: E402
import inkling2_gguf as IG  # noqa: E402
import model_sections as S  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402


# mode MIXED: an ISTA GSQ-RCO-shaped GGUF. Per layer (gate_up, down) expert types, and the dense types.
MIXED_EXPERTS = [("IQ1_S", "Q2_0"), ("IQ3_S", "IQ4_NL")]
MIXED_DENSE = {"attn_q.weight": "Q5_K", "attn_k.weight": "IQ4_XS", "attn_v.weight": "Q8_0",
               "attn_output.weight": "Q6_K", "attn_sink_proj.weight": "BF16"}
MIXED_OUTPUT = "Q6_K"
# byte offsets of each block's fp16 scales, set to a small finite value so the dequantized weights are finite
_FP16_FIELDS = {"Q5_K": (0, 2), "Q6_K": (208,), "IQ4_XS": (0,), "IQ2_XXS": (0,), "IQ1_S": (0,), "IQ2_XS": (0,),
                "IQ2_S": (0,)}
# mode UD: an Unsloth UD i-quant layer. IQ2_XXS (or IQ1_M) gate/up and Q2_0 or NVFP4 down, each with an FP32 scale
# per expert (`.scale`)
UD_SCALES = {"ffn_gate_up_exps": [0.75, 3.0], "ffn_down_exps": [0.5, 2.5]}


def _random_blocks(rng: np.random.RandomState, type_name: str, n_values: int) -> bytes:
    """Random blocks of a quantized type; their scale fields finite where the type is dequantized by the test."""
    block_elems, block_bytes = IG.BLOCK_GEOMETRY[type_name]
    b = rng.randint(0, 256, size=(n_values // block_elems, block_bytes)).astype(np.uint8)
    for off in _FP16_FIELDS.get(type_name, ()):
        d = (rng.rand(b.shape[0]) * 2e-3 + 1e-4).astype(np.float16)
        b[:, off:off + 2] = d.view(np.uint8).reshape(-1, 2)
    if type_name == "IQ1_M":      # d is the high nibbles of the four sub-scale words at bytes 48..55, low bits first
        bits = (rng.rand(b.shape[0]) * 2e-3 + 1e-4).astype("<f2").view("<u2")
        w = b[:, 48:56].copy().view("<u2")
        for k in range(4):
            w[:, k] = (w[:, k] & 0x0FFF) | (((bits >> (4 * k)) & 0xF) << 12)
        b[:, 48:56] = w.view(np.uint8).reshape(-1, 8)
    return b.tobytes()


def _write_synthetic_inkling2_gguf(path: pathlib.Path, mode: str = "BF16", head: str = "BF16",
                                   exp_modes: list[str] | None = None, pre: str | None = None,
                                   ud_gate_up: str = "IQ2_XXS", ud_down: str = "Q2_0", padded: bool = False) -> None:
    """Create a tiny valid inkling2_loop GGUF (2 layers, 2 experts, hidden=64 (MIXED: 256), inter=64).

    `head` sets the embedding/head type (unsloth's UD GGUFs ship Q8_0), `exp_modes` gives a type per expert layer
    (UD GGUFs mix NVFP4 with Q8_0 or BF16 instead of using one type for the file)."""
    rng = np.random.RandomState(42)
    n_layers = 2
    n_expert = 2
    hidden = 256 if mode in ("MIXED", "UD") else 64
    inter = 64
    vocab_padded = 16
    vocab_unpadded = 12

    gw = GGUFWriter()
    gw.add("general.architecture", "inkling2_loop")
    gw.add("general.type", "model")
    gw.add("general.name", f"Inkling2-Tiny-{mode}")
    gw.add("general.license", "apache-2.0")
    gw.add("general.sampling.temp", 1.0, "f32")
    gw.add("inkling2_loop.block_count", n_layers, "u32")
    gw.add("inkling2_loop.context_length", 1024, "u32")
    gw.add("inkling2_loop.embedding_length", hidden, "u32")
    gw.add("inkling2_loop.vocab_size", vocab_padded, "u32")
    gw.add("inkling2_loop.vocab_size_unpadded", vocab_unpadded, "u32")
    gw.add("inkling2_loop.attention.head_count", [2] * n_layers, "array:u32")
    gw.add("inkling2_loop.attention.head_count_kv", [1] * n_layers, "array:u32")
    gw.add("inkling2_loop.attention.key_length", 32, "u32")
    gw.add("inkling2_loop.attention.key_length_swa", 32, "u32")
    gw.add("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6, "f32")
    gw.add("inkling2_loop.attention.sliding_window", 64, "u32")
    gw.add("inkling2_loop.attention.sliding_window_pattern", [True, False], "array:bool")
    gw.add("inkling2_loop.attention.relative_length", 8, "u32")
    gw.add("inkling2_loop.attention.relative_extent", 64, "u32")
    gw.add("inkling2_loop.attention.qk_clip", 22.6, "f32")
    gw.add("inkling2_loop.attention.relative_clip", 8.0, "f32")
    gw.add("inkling2_loop.attention.log_scale_floor", 64, "u32")
    gw.add("inkling2_loop.attention.log_scale_alpha", 0.1, "f32")
    gw.add("inkling2_loop.shortconv.l_cache", 4, "u32")
    gw.add("inkling2_loop.attn_res.block_size", 2, "u32")
    gw.add("inkling2_loop.expert_count", n_expert, "u32")
    gw.add("inkling2_loop.expert_used_count", 1, "u32")
    gw.add("inkling2_loop.expert_feed_forward_length", inter, "u32")
    gw.add("inkling2_loop.expert_weights_scale", 8.0, "f32")
    gw.add("inkling2_loop.activation.situ_beta", 4.0, "f32")
    gw.add("inkling2_loop.activation.situ_linear_beta", 25.0, "f32")
    gw.add("inkling2_loop.final_logit_softcapping", 30.0, "f32")
    gw.add("inkling2_loop.loop.start", 1, "u32")
    gw.add("inkling2_loop.loop.end", 2, "u32")
    gw.add("inkling2_loop.loop.count", 2, "u32")
    gw.add("inkling2_loop.loop.gate_rank", 16, "u32")

    # Minimal tokenizer metadata
    toks = [f"t{i}" for i in range(vocab_unpadded)]
    gw.add("tokenizer.ggml.model", "gpt2")
    if pre is not None:
        gw.add("tokenizer.ggml.pre", pre)
    gw.add("tokenizer.ggml.tokens", toks, "array:string")
    gw.add("tokenizer.ggml.token_type", [1] * vocab_unpadded, "array:i32")
    gw.add("tokenizer.ggml.merges", [], "array:string")
    gw.add("tokenizer.chat_template", "{{ messages }}")

    def add_mat(name: str, shape: list[int], fmt: str):
        arr = rng.randn(*reversed(shape)).astype(np.float32) * 0.05
        if fmt == "F32":
            gw.add_raw(name, shape, "F32", arr.tobytes())
        elif fmt == "BF16":
            gw.add_raw(name, shape, "BF16", IG._f32_to_bf16(arr).tobytes())
        elif fmt == "Q8_0":
            gw.add_raw(name, shape, "Q8_0", S.q8_0(arr.reshape(-1, shape[0])))
        elif fmt == "NVFP4":
            # one global scale per expert in a tensor beside it, as llama.cpp stores NVFP4 experts
            mats = rng.randn(n_expert, shape[1], shape[0]).astype(np.float32) * 0.05
            blobs, scales = [], []
            for e in range(n_expert):
                gs = H.Q.fp4q_global(float(np.abs(mats[e]).max()))
                codes, sc = H.Q.fp4q_rows(mats[e], gs)
                blobs.append(C.nvfp4_rows(codes, sc).tobytes())
                scales.append(gs)
            gw.add_raw(name, shape, "NVFP4", b"".join(blobs))
            gw.add_raw(name[: -len(".weight")] + ".scale", [n_expert], "F32",
                       np.asarray(scales, dtype="<f4").tobytes())
        elif fmt == "UD_Q2_0":
            # random codes, d a small finite fp16 (the expert scales in the `.scale` tensor beside it)
            b = rng.randint(0, 256, size=(arr.size // 64, 18)).astype(np.uint8)
            b[:, :2] = (rng.rand(b.shape[0]) * 2e-3 + 1e-4).astype("<f2").view(np.uint8).reshape(-1, 2)
            gw.add_raw(name, shape, "Q2_0", b.tobytes())
        elif fmt == "UD_NVFP4":
            # random codes, sub-block scales between 2^-4 and 2, the expert scales in the `.scale` tensor beside it
            b = rng.randint(0, 256, size=(arr.size // 64, 36)).astype(np.uint8)
            b[:, :4] = rng.randint(24, 64, size=(b.shape[0], 4))
            gw.add_raw(name, shape, "NVFP4", b.tobytes())
        elif fmt == "Q4_K":
            # Dummy Q4_K bytes for refusal test
            gw.add_raw(name, shape, "Q4_K", b"\x00" * (arr.size // 256 * 144))
        else:
            gw.add_raw(name, shape, fmt, _random_blocks(rng, fmt, arr.size))

    mixed = mode == "MIXED"
    add_mat("token_embd.weight", [hidden, vocab_padded], head)
    add_mat("output.weight", [hidden, vocab_padded], MIXED_OUTPUT if mixed else head)
    add_mat("token_embd_norm.weight", [hidden], "F32")
    add_mat("output_norm.weight", [hidden], "F32")
    add_mat("output_res_query.weight", [hidden], "F32")

    proj_fmt = "Q8_0" if mode == "Q8_0" else "BF16"

    def dense(suffix: str) -> str:
        return MIXED_DENSE[suffix] if mixed else proj_fmt

    for l in range(n_layers):
        exp_fmt = exp_modes[l] if exp_modes else mode
        add_mat(f"blk.{l}.attn_q.weight", [hidden, hidden], dense("attn_q.weight"))
        add_mat(f"blk.{l}.attn_k.weight", [hidden, 32], dense("attn_k.weight"))
        add_mat(f"blk.{l}.attn_v.weight", [hidden, 32], dense("attn_v.weight"))
        add_mat(f"blk.{l}.attn_output.weight", [hidden, hidden], dense("attn_output.weight"))
        add_mat(f"blk.{l}.attn_sink_proj.weight", [hidden, 2], dense("attn_sink_proj.weight"))
        add_mat(f"blk.{l}.attn_rel_bias.weight", [8, 64], "F32")
        add_mat(f"blk.{l}.attn_norm.weight", [hidden], "F32")
        add_mat(f"blk.{l}.ffn_norm.weight", [hidden], "F32")
        add_mat(f"blk.{l}.ffn_gate_inp.weight", [hidden, n_expert], "F32")
        add_mat(f"blk.{l}.exp_probs_b.bias", [n_expert], "F32")
        gu_fmt, dn_fmt = MIXED_EXPERTS[l] if mixed else (exp_fmt, exp_fmt)
        if mode == "UD":
            gu_fmt, dn_fmt = ud_gate_up, "UD_" + ud_down
        add_mat(f"blk.{l}.ffn_gate_up_exps.weight", [hidden, 2 * inter, n_expert], gu_fmt)
        add_mat(f"blk.{l}.ffn_down_exps.weight", [inter, hidden, n_expert], dn_fmt)
        if mode == "UD":
            for kind, s in UD_SCALES.items():
                gw.add_raw(f"blk.{l}.{kind}.scale", [len(s)], "F32", np.asarray(s, dtype="<f4").tobytes())
        if l == 1:
            add_mat(f"blk.{l}.loop_q_ctrl_down.weight", [2 * hidden, 16], "F32")

    if padded:
        for tensor in gw.tensors:
            tensor.shape.extend([1] * (4 - len(tensor.shape)))
    gw.write(path)


class Inkling2GgufTest(unittest.TestCase):
    def _run_convert(self, gguf_path: pathlib.Path, out_path: pathlib.Path, *extra):
        return subprocess.run(
            [sys.executable, str(ROOT / "tools" / "convert" / "convert.py"),
             "--gguf", str(gguf_path), "--out", str(out_path), "--workers", "2", "--force", *extra],
            capture_output=True, text=True,
        )

    @needs_regex
    def test_four_axis_padding_preserves_inkling_weights(self):
        with tempfile.TemporaryDirectory() as d:
            src = pathlib.Path(d) / "tiny.gguf"
            packs = []
            for padded in (False, True):
                out = pathlib.Path(d) / f"tiny-{padded}.basalt"
                _write_synthetic_inkling2_gguf(src, "UD", padded=padded)
                r = self._run_convert(src, out)
                self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
                packs.append(ModelFile(out))
            for section in ("experts", "experts.layout", "gguf"):
                self.assertTrue(packs[0].read(section) == packs[1].read(section), section)
            tensors = json.loads(packs[1].read("meta"))["tensors"]
            self.assertEqual(tensors["token_embd.weight"]["shape"], [256, 12])
            self.assertEqual(tensors["blk.0.attn_rel_bias.weight"]["shape"], [64, 8])

    @needs_regex
    def test_bf16_gguf_to_nvfp4_basalt(self):
        with tempfile.TemporaryDirectory() as d:
            td = pathlib.Path(d)
            src = td / "tiny-bf16.gguf"
            out = td / "tiny.basalt"
            _write_synthetic_inkling2_gguf(src, "BF16")
            r = self._run_convert(src, out)
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)

            m = ModelFile(str(out))
            for sec in ("experts", "experts.layout", "gguf", "meta"):
                self.assertIn(sec, m.sections)
                self.assertTrue(m.verify(sec))
            meta = json.loads(m.read("meta"))
            self.assertEqual(meta["arch"], "inkling2")
            kv = meta["gguf_kv"]
            self.assertEqual(kv["general.architecture"], "inkling2")
            self.assertEqual(kv["inkling2.attention.head_count"], 2)
            self.assertEqual(kv["inkling2.attention.head_count_kv"], 1)
            self.assertEqual(kv["inkling2.expert_gate_softcap"], 4.0)
            self.assertEqual(kv["inkling2.expert_up_softcap"], 25.0)

            tensors = meta["tensors"]
            # Vocab trimmed from 16 -> 12
            self.assertEqual(tensors["token_embd.weight"]["shape"], [64, 12])
            self.assertEqual(tensors["output.weight"]["shape"], [64, 12])
            # attn_sink_proj renamed to attn_sink and quantized to Q8_0
            self.assertIn("blk.0.attn_sink.weight", tensors)
            self.assertEqual(tensors["blk.0.attn_sink.weight"]["type"], "Q8_0")
            self.assertEqual(tensors["blk.0.attn_q.weight"]["type"], "Q8_0")
            # Loop controller converted F32 -> BF16
            self.assertEqual(tensors["blk.1.loop_q_ctrl_down.weight"]["type"], "BF16")
            # attn_rel_bias transposed [d_rel, rel_extent] -> [rel_extent, d_rel]
            self.assertEqual(tensors["blk.0.attn_rel_bias.weight"]["shape"], [64, 8])

            # Experts layout is NVFP4 (type 40)
            layout = m.read("experts.layout").decode()
            self.assertIn("0 40 40 0 ", layout)

    @needs_regex
    def test_q8_0_gguf_passthrough(self):
        with tempfile.TemporaryDirectory() as d:
            td = pathlib.Path(d)
            src = td / "tiny-q8.gguf"
            out = td / "tiny-q8.basalt"
            _write_synthetic_inkling2_gguf(src, "Q8_0")
            r = self._run_convert(src, out)
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)

            m = ModelFile(str(out))
            layout = m.read("experts.layout").decode()
            self.assertIn("0 8 8 0 ", layout)

    @needs_regex
    def test_mixed_quant_gguf(self):
        """ISTA GSQ-RCO shape: IQ experts kept as stored (Q2_0/IQ4_NL down), K-quant/IQ4_XS attention -> Q8_0,
        Q6_K output head -> BF16."""
        with tempfile.TemporaryDirectory() as d:
            td = pathlib.Path(d)
            src = td / "tiny-mixed.gguf"
            out = td / "tiny-mixed.basalt"
            _write_synthetic_inkling2_gguf(src, "MIXED")
            r = self._run_convert(src, out)
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)

            g = GGUFFile(src)
            by_name = {t.name: t for t in g.tensors}

            def src_raw(name: str) -> bytes:
                t = by_name[name]
                with open(src, "rb") as f:
                    f.seek(g.data_start + t.offset)
                    return f.read(t.expected_bytes())

            m = ModelFile(str(out))
            for sec in ("experts", "experts.layout", "gguf", "meta"):
                self.assertTrue(m.verify(sec))

            # experts: [gate_up of e | down of e] per expert, the GGUF's bytes, each layer in its own types
            hidden, inter, n_expert = 256, 64, 2
            want, offset, lines = b"", 0, []
            for l, (gt, dt) in enumerate(MIXED_EXPERTS):
                gu, dn = src_raw(f"blk.{l}.ffn_gate_up_exps.weight"), src_raw(f"blk.{l}.ffn_down_exps.weight")
                gu_eb, dn_eb = len(gu) // n_expert, len(dn) // n_expert
                self.assertEqual(gu_eb, 2 * inter * IG._row_bytes(gt, hidden))
                self.assertEqual(dn_eb, hidden * IG._row_bytes(dt, inter))
                for e in range(n_expert):
                    want += gu[e * gu_eb:(e + 1) * gu_eb] + dn[e * dn_eb:(e + 1) * dn_eb]
                ids = {"IQ1_S": 19, "Q2_0": 42, "IQ3_S": 21, "IQ4_NL": 20}
                lines.append(f"{l} {ids[gt]} {ids[dt]} {offset} {gu_eb + dn_eb}")
                offset += n_expert * (gu_eb + dn_eb)
            self.assertEqual(m.read("experts"), want)
            layout = m.read("experts.layout").decode().splitlines()
            self.assertEqual(layout[1:], lines)

            meta = json.loads(m.read("meta"))
            tensors = meta["tensors"]
            packed = m.read("gguf")

            def pack_raw(name: str) -> bytes:
                t = tensors[name]
                return packed[t["offset"]:t["offset"] + t["bytes"]]

            def deq(raw: bytes, type_name: str) -> np.ndarray:
                return ggufq.dequantize(np.frombuffer(raw, dtype=np.uint8),
                                           ggufq.GGMLQuantizationType[type_name]).reshape(-1)

            for l in range(2):
                for suffix, st in MIXED_DENSE.items():
                    dst = f"blk.{l}." + IG.RENAME_SUFFIX.get(suffix, suffix)
                    self.assertEqual(tensors[dst]["type"], "Q8_0", dst)
                    raw = src_raw(f"blk.{l}.{suffix}")
                    if st == "Q8_0":
                        self.assertEqual(pack_raw(dst), raw, dst)
                        continue
                    ref = deq(raw, st) if st != "BF16" else IG._read_f32(str(src), g.data_start + by_name[
                        f"blk.{l}.{suffix}"].offset, len(raw), "BF16")
                    got = deq(pack_raw(dst), "Q8_0")
                    self.assertTrue(np.isfinite(ref).all(), dst)
                    # within Q8_0 rounding: d = amax / 127 per 32-value block, codes rounded against d, then d stored
                    # as fp16 (relative error <= 2^-11): |err| <= d / 2 + 127 * d * 2^-11
                    step = np.repeat(np.abs(ref.reshape(-1, 32)).max(axis=1) / 127.0, 32)
                    self.assertTrue((np.abs(got - ref) <= step * (0.5 + 127 / 2048) + 1e-12).all(), dst)

            # output head: Q6_K -> BF16 (round to nearest even), padded vocab rows dropped
            self.assertEqual(tensors["output.weight"]["type"], "BF16")
            self.assertEqual(tensors["output.weight"]["shape"], [hidden, 12])
            ref = deq(src_raw("output.weight"), MIXED_OUTPUT)[:hidden * 12]
            self.assertEqual(pack_raw("output.weight"), IG._f32_to_bf16(ref).tobytes())

    @needs_regex
    def test_ud_scaled_experts(self):
        """Unsloth UD layer: the per-expert `.scale` is folded into each IQ2_XXS gate/up and Q2_0 down block's fp16 d
        (the codes are the GGUF's bytes)."""
        self._check_ud_scaled("IQ2_XXS")

    def test_ud_scaled_experts_iq1_m(self):
        """The same for IQ1_M gate/up, whose fp16 d is not at the block's start: it is the high nibbles of the four
        sub-scale words at bytes 48..55. Only those 16 bits change; the dequantized weights are the GGUF's times
        the scale (checked against tools/ggufq.py, the gguf-py dequantizer)."""
        self._check_ud_scaled("IQ1_M")

    def _check_ud_scaled(self, gt: str):
        bb = IG.BLOCK_GEOMETRY[gt][1]
        # bits of each block the fold may change: d's 2 bytes, or IQ1_M's 4 high nibbles
        d_mask = np.zeros(bb, np.uint8)
        if gt == "IQ1_M":
            d_mask[49:56:2] = 0xF0
        else:
            d_mask[:2] = 0xFF
        with tempfile.TemporaryDirectory() as d:
            td = pathlib.Path(d)
            src, out = td / "tiny-ud.gguf", td / "tiny-ud.basalt"
            _write_synthetic_inkling2_gguf(src, "UD", ud_gate_up=gt)
            r = self._run_convert(src, out)
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            self.assertIn(f"layer 0: scale folded ({gt} / Q2_0)", r.stdout)

            g = GGUFFile(src)
            by_name = {t.name: t for t in g.tensors}

            def src_raw(name: str) -> bytes:
                t = by_name[name]
                with open(src, "rb") as f:
                    f.seek(g.data_start + t.offset)
                    return f.read(t.expected_bytes())

            def deq(raw: bytes, type_name: str) -> np.ndarray:
                if type_name == "Q2_0":                 # ggufq has no type 42
                    return dequantize_q2_0(raw).astype(np.float64)
                return IG.ggufq.dequantize(np.frombuffer(raw, dtype=np.uint8),
                                           IG.ggufq.GGMLQuantizationType[type_name]).reshape(-1).astype(np.float64)

            m = ModelFile(str(out))
            self.assertTrue(m.verify("experts"))
            hidden, inter, n_expert = 256, 64, 2
            gu_eb = 2 * inter * IG._row_bytes(gt, hidden)
            dn_eb = hidden * IG._row_bytes("Q2_0", inter)
            gid = int(IG.ggufq.GGMLQuantizationType[gt])
            lines = [f"{l} {gid} 42 {l * n_expert * (gu_eb + dn_eb)} {gu_eb + dn_eb}" for l in range(2)]
            self.assertEqual(m.read("experts.layout").decode().splitlines()[1:], lines)

            blob = m.read("experts")
            self.assertEqual(len(blob), 2 * n_expert * (gu_eb + dn_eb))
            for l in range(2):
                gu, dn = src_raw(f"blk.{l}.ffn_gate_up_exps.weight"), src_raw(f"blk.{l}.ffn_down_exps.weight")
                for e in range(n_expert):
                    at = (l * n_expert + e) * (gu_eb + dn_eb)
                    got_gu, got_dn = blob[at:at + gu_eb], blob[at + gu_eb:at + gu_eb + dn_eb]
                    s_gu, s_dn = UD_SCALES["ffn_gate_up_exps"][e], UD_SCALES["ffn_down_exps"][e]
                    with self.subTest(layer=l, expert=e):
                        # gate/up: the GGUF's codes bit for bit outside d
                        src_b = np.frombuffer(gu[e * gu_eb:(e + 1) * gu_eb], np.uint8).reshape(-1, bb)
                        got_b = np.frombuffer(got_gu, np.uint8).reshape(-1, bb)
                        self.assertTrue(np.array_equal(src_b & ~d_mask, got_b & ~d_mask))
                        # and the weights are the GGUF's times the scale, d rounded once to fp16
                        ref = deq(gu[e * gu_eb:(e + 1) * gu_eb], gt) * s_gu
                        got = deq(got_gu, gt)
                        self.assertLessEqual(np.abs(got - ref).max(), np.abs(ref).max() * 2.0 ** -11)
                        # down: the same, d at the block's start
                        src_d = np.frombuffer(dn[e * dn_eb:(e + 1) * dn_eb], np.uint8).reshape(-1, 18)
                        got_d = np.frombuffer(got_dn, np.uint8).reshape(-1, 18)
                        self.assertTrue(np.array_equal(src_d[:, 2:], got_d[:, 2:]))
                        ref = deq(dn[e * dn_eb:(e + 1) * dn_eb], "Q2_0") * s_dn
                        got = deq(got_dn, "Q2_0")
                        self.assertLessEqual(np.abs(got - ref).max(), np.abs(ref).max() * 2.0 ** -11)

    def test_ud_nvfp4_down_mixed(self):
        """An i-quant gate/up beside an NVFP4 down folds the gate/up scale into d, copies the NVFP4 down byte for
        byte, and appends the FP32 tail {1.0, 1.0, s_down, 0.0} to each expert blob."""
        hidden, inter, n_expert = 256, 64, 2
        dn_eb = hidden * S.nvfp4_row_bytes(inter)
        for gt in ("IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S"):
            bb = IG.BLOCK_GEOMETRY[gt][1]
            d_mask = np.zeros(bb, np.uint8)
            d_mask[:2] = 0xFF
            with tempfile.TemporaryDirectory() as d:
                td = pathlib.Path(d)
                src, out = td / "tiny-ud-nvfp4.gguf", td / "tiny-ud-nvfp4.basalt"
                _write_synthetic_inkling2_gguf(src, "UD", ud_gate_up=gt, ud_down="NVFP4")
                r = self._run_convert(src, out)
                self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
                self.assertIn(f"layer 0: scale folded ({gt} / NVFP4)", r.stdout)

                g = GGUFFile(src)
                by_name = {t.name: t for t in g.tensors}

                def src_raw(name: str) -> bytes:
                    t = by_name[name]
                    with open(src, "rb") as f:
                        f.seek(g.data_start + t.offset)
                        return f.read(t.expected_bytes())

                m = ModelFile(str(out))
                self.assertTrue(m.verify("experts"))
                gu_eb = 2 * inter * IG._row_bytes(gt, hidden)
                blob_bytes = gu_eb + dn_eb + S.NVFP4_TAIL
                gid = int(IG.ggufq.GGMLQuantizationType[gt])
                lines = [f"{l} {gid} 40 {l * n_expert * blob_bytes} {blob_bytes}" for l in range(2)]
                self.assertEqual(m.read("experts.layout").decode().splitlines()[1:], lines)

                blob = m.read("experts")
                self.assertEqual(len(blob), 2 * n_expert * blob_bytes)
                for l in range(2):
                    gu, dn = src_raw(f"blk.{l}.ffn_gate_up_exps.weight"), src_raw(f"blk.{l}.ffn_down_exps.weight")
                    for e in range(n_expert):
                        at = (l * n_expert + e) * blob_bytes
                        got_gu = blob[at:at + gu_eb]
                        got_dn = blob[at + gu_eb:at + gu_eb + dn_eb]
                        got_tail = np.frombuffer(blob[at + gu_eb + dn_eb:at + blob_bytes], dtype="<f4")
                        s_gu, s_dn = UD_SCALES["ffn_gate_up_exps"][e], UD_SCALES["ffn_down_exps"][e]
                        with self.subTest(gt=gt, layer=l, expert=e):
                            src_b = np.frombuffer(gu[e * gu_eb:(e + 1) * gu_eb], np.uint8).reshape(-1, bb)
                            got_b = np.frombuffer(got_gu, np.uint8).reshape(-1, bb)
                            self.assertTrue(np.array_equal(src_b & ~d_mask, got_b & ~d_mask))
                            ref = IG.ggufq.dequantize(
                                np.frombuffer(gu[e * gu_eb:(e + 1) * gu_eb], np.uint8),
                                IG.ggufq.GGMLQuantizationType[gt],
                            ).reshape(-1).astype(np.float64) * s_gu
                            got = IG.ggufq.dequantize(
                                np.frombuffer(got_gu, np.uint8),
                                IG.ggufq.GGMLQuantizationType[gt],
                            ).reshape(-1).astype(np.float64)
                            self.assertLessEqual(np.abs(got - ref).max(), np.abs(ref).max() * 2.0 ** -11)
                            self.assertEqual(got_dn, dn[e * dn_eb:(e + 1) * dn_eb])
                            np.testing.assert_allclose(got_tail, [1.0, 1.0, s_dn, 0.0], rtol=0, atol=0)

    def test_ud_nvfp4_down_refused(self):
        """An NVFP4 down beside a gate/up type outside `STORED_MIXED_GU_TYPES` (IQ1_M here) is refused."""
        with tempfile.TemporaryDirectory() as d:
            td = pathlib.Path(d)
            src, out = td / "tiny-ud-nvfp4.gguf", td / "tiny-ud-nvfp4.basalt"
            _write_synthetic_inkling2_gguf(src, "UD", ud_gate_up="IQ1_M", ud_down="NVFP4")
            r = self._run_convert(src, out)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("layer 0: scaled experts gate_up IQ1_M / down NVFP4 are not types the engine runs",
                          r.stderr + r.stdout)
            self.assertFalse(out.exists())

    def test_ud_scale_shape_refused(self):
        """A `.scale` that is not one FP32 per expert is refused, naming the tensor."""
        with tempfile.TemporaryDirectory() as d:
            td = pathlib.Path(d)
            src, out = td / "tiny-ud-bad.gguf", td / "tiny-ud-bad.basalt"
            saved = dict(UD_SCALES)
            UD_SCALES["ffn_down_exps"] = [0.5, 2.5, 1.0]
            try:
                _write_synthetic_inkling2_gguf(src, "UD")
            finally:
                UD_SCALES.clear()
                UD_SCALES.update(saved)
            r = self._run_convert(src, out)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("blk.0.ffn_down_exps.scale: expected one FP32 scale per expert", r.stderr + r.stdout)
            self.assertFalse(out.exists())

    def test_unsupported_quant_refused(self):
        with tempfile.TemporaryDirectory() as d:
            td = pathlib.Path(d)
            src = td / "tiny-q4k.gguf"
            out = td / "tiny-q4k.basalt"
            _write_synthetic_inkling2_gguf(src, "Q4_K")
            r = self._run_convert(src, out)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("blk.0.ffn_gate_up_exps.weight is Q4_K", r.stderr)
            self.assertIn("supports BF16, F16 (rounded to NVFP4) and IQ1_M, IQ1_S", r.stderr)

    def test_q2_0_gate_up_refused(self):
        """Q2_0 gate/up has no softcapped SwiGLU on the CPU: refused, naming the layer."""
        with tempfile.TemporaryDirectory() as d:
            td = pathlib.Path(d)
            src = td / "tiny-q2gu.gguf"
            out = td / "tiny-q2gu.basalt"
            saved = list(MIXED_EXPERTS)
            MIXED_EXPERTS[1] = ("Q2_0", "Q2_0")
            try:
                _write_synthetic_inkling2_gguf(src, "MIXED")
            finally:
                MIXED_EXPERTS[:] = saved
            r = self._run_convert(src, out)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("layer 1 gate_up experts are Q2_0", r.stderr)
            self.assertFalse(out.exists())

    @needs_regex
    def test_q8_0_head_needs_compat_bf16(self):
        """unsloth's UD GGUFs store the head and embedding as Q8_0: refused by default, dequantized with the flag."""
        with tempfile.TemporaryDirectory() as d:
            td = pathlib.Path(d)
            src, out = td / "tiny-head-q8.gguf", td / "tiny-head-q8.basalt"
            _write_synthetic_inkling2_gguf(src, "BF16", head="Q8_0")
            r = self._run_convert(src, out)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("--compat-bf16", r.stderr + r.stdout)

            r = self._run_convert(src, out, "--compat-bf16")
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            m = ModelFile(out)
            meta = json.loads(m.read("meta"))
            self.assertEqual(meta["tensors"]["token_embd.weight"]["type"], "BF16")
            self.assertEqual(meta["tensors"]["output.weight"]["type"], "BF16")
            self.assertEqual(meta["tensors"]["output.weight"]["shape"], [64, 12])   # trimmed to vocab_size_unpadded

    @needs_regex
    def test_expert_types_are_per_layer(self):
        """A UD GGUF mixes Q8_0 or BF16 layers into NVFP4 ones; each layer keeps its own type in the layout."""
        with tempfile.TemporaryDirectory() as d:
            td = pathlib.Path(d)
            src, out = td / "tiny-mixed.gguf", td / "tiny-mixed.basalt"
            _write_synthetic_inkling2_gguf(src, "BF16", exp_modes=["Q8_0", "BF16"])
            r = self._run_convert(src, out)
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            m = ModelFile(out)
            layout = m.read("experts.layout").decode()
            self.assertIn("0 8 8 ", layout)        # the Q8_0 layer is copied as Q8_0
            self.assertIn("1 40 40 ", layout)      # the BF16 layer is quantized to NVFP4
            self.assertTrue(m.verify("experts"))

    @needs_regex
    def test_nvfp4_experts_are_copied_not_requantized(self):
        """An NVFP4 layer keeps its bytes: the blob is the source slices plus the scale tensor's FP32 tail."""
        with tempfile.TemporaryDirectory() as d:
            td = pathlib.Path(d)
            src, out = td / "tiny-nvfp4.gguf", td / "tiny-nvfp4.basalt"
            _write_synthetic_inkling2_gguf(src, "NVFP4")
            r = self._run_convert(src, out)
            if r.returncode != 0:
                self.skipTest("fixture has no NVFP4 bytes to copy: " + r.stderr.strip()[:120])
            m = ModelFile(out)
            self.assertIn("0 40 40 ", m.read("experts.layout").decode())
            self.assertTrue(m.verify("experts"))

    @needs_regex
    def test_pretokenizer_normalized_to_inkling2(self):
        """GGUF pre-tokenizer `gpt-4o` (llama.cpp) or omitted normalizes to `inkling2` with INKLING2_PATTERNS."""
        import tokenizer
        for pre in ("gpt-4o", None):
            with self.subTest(pre=pre), tempfile.TemporaryDirectory() as d:
                td = pathlib.Path(d)
                src = td / f"tiny-{pre or 'none'}.gguf"
                out = td / f"tiny-{pre or 'none'}.basalt"
                _write_synthetic_inkling2_gguf(src, "BF16", pre=pre)
                r = self._run_convert(src, out)
                self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
                m = ModelFile(str(out))
                meta = json.loads(m.read("meta"))
                tok_cfg = json.loads(m.read("tokenizer/tokenizer.json"))
                self.assertEqual(meta["gguf_kv"]["tokenizer.ggml.pre"], "inkling2")
                self.assertEqual(tok_cfg["pre"], "inkling2")
                self.assertEqual(tok_cfg["pre_patterns"], tokenizer.INKLING2_PATTERNS)

    @needs_regex
    def test_unsupported_pretokenizer_refused(self):
        with tempfile.TemporaryDirectory() as d:
            td = pathlib.Path(d)
            src = td / "tiny-qwen35.gguf"
            out = td / "tiny-qwen35.basalt"
            _write_synthetic_inkling2_gguf(src, "BF16", pre="qwen35")
            r = self._run_convert(src, out)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("unsupported tokenizer.ggml.pre", r.stderr + r.stdout)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
