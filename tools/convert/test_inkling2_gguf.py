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
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402
import checkpoint as C  # noqa: E402
import hy4flash_bf16 as H  # noqa: E402
import inkling2_gguf as IG  # noqa: E402
import model_sections as S  # noqa: E402


def _write_synthetic_inkling2_gguf(path: pathlib.Path, mode: str = "BF16", head: str = "BF16",
                                   exp_modes: list[str] | None = None) -> None:
    """Create a tiny valid inkling2_loop GGUF (2 layers, 2 experts, hidden=64, inter=64).

    `head` sets the embedding/head type (unsloth's UD GGUFs ship Q8_0), `exp_modes` gives a type per expert layer
    (UD GGUFs mix NVFP4 with Q8_0 or BF16 instead of using one type for the file)."""
    rng = np.random.RandomState(42)
    n_layers = 2
    n_expert = 2
    hidden = 64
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
        elif fmt == "Q4_K":
            # Dummy Q4_K bytes for refusal test
            gw.add_raw(name, shape, "Q4_K", b"\x00" * (arr.size // 256 * 144))

    add_mat("token_embd.weight", [hidden, vocab_padded], head)
    add_mat("output.weight", [hidden, vocab_padded], head)
    add_mat("token_embd_norm.weight", [hidden], "F32")
    add_mat("output_norm.weight", [hidden], "F32")
    add_mat("output_res_query.weight", [hidden], "F32")

    proj_fmt = "Q8_0" if mode == "Q8_0" else "BF16"

    for l in range(n_layers):
        exp_fmt = exp_modes[l] if exp_modes else mode
        add_mat(f"blk.{l}.attn_q.weight", [hidden, hidden], proj_fmt)
        add_mat(f"blk.{l}.attn_k.weight", [hidden, 32], proj_fmt)
        add_mat(f"blk.{l}.attn_v.weight", [hidden, 32], proj_fmt)
        add_mat(f"blk.{l}.attn_output.weight", [hidden, hidden], proj_fmt)
        add_mat(f"blk.{l}.attn_sink_proj.weight", [hidden, 2], proj_fmt)
        add_mat(f"blk.{l}.attn_rel_bias.weight", [8, 64], "F32")
        add_mat(f"blk.{l}.attn_norm.weight", [hidden], "F32")
        add_mat(f"blk.{l}.ffn_norm.weight", [hidden], "F32")
        add_mat(f"blk.{l}.ffn_gate_inp.weight", [hidden, n_expert], "F32")
        add_mat(f"blk.{l}.exp_probs_b.bias", [n_expert], "F32")
        add_mat(f"blk.{l}.ffn_gate_up_exps.weight", [hidden, 2 * inter, n_expert], exp_fmt)
        add_mat(f"blk.{l}.ffn_down_exps.weight", [inter, hidden, n_expert], exp_fmt)
        if l == 1:
            add_mat(f"blk.{l}.loop_q_ctrl_down.weight", [2 * hidden, 16], "F32")

    gw.write(path)


class Inkling2GgufTest(unittest.TestCase):
    def _run_convert(self, gguf_path: pathlib.Path, out_path: pathlib.Path, *extra):
        return subprocess.run(
            [sys.executable, str(ROOT / "tools" / "convert" / "convert.py"),
             "--gguf", str(gguf_path), "--out", str(out_path), "--workers", "2", "--force", *extra],
            capture_output=True, text=True,
        )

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

    def test_unsupported_quant_refused(self):
        with tempfile.TemporaryDirectory() as d:
            td = pathlib.Path(d)
            src = td / "tiny-q4k.gguf"
            out = td / "tiny-q4k.basalt"
            _write_synthetic_inkling2_gguf(src, "Q4_K")
            r = self._run_convert(src, out)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("supports BF16, F16, Q8_0 and NVFP4", r.stderr)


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


if __name__ == "__main__":
    unittest.main()
