import json
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import convert as CV  # noqa: E402
import muse_glimmer_gguf as MG  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402


def _scalar_nvfp4_to_planes(src: bytes, src_rows: int, pad_rows: int, src_k: int, col_offset: int, dst_k: int) -> bytes:
    src_nb = src_k // 64
    dst_nb = dst_k // 64
    b0 = col_offset // 64
    out = bytearray((pad_rows * dst_k // 64) * 36)
    scale_off = pad_rows * (dst_k // 2)
    for r in range(src_rows):
        for b in range(dst_nb):
            off = (r * src_nb + b0 + b) * 36
            blk = src[off:off + 36]
            qs = blk[4:36]
            for s in range(4):
                for c in range(8):
                    v0 = (qs[8 * s + (2 * c) % 8] & 0x0F) if (2 * c) < 8 else (qs[8 * s + (2 * c) % 8] >> 4)
                    v1 = (qs[8 * s + (2 * c + 1) % 8] & 0x0F) if (2 * c + 1) < 8 else (qs[8 * s + (2 * c + 1) % 8] >> 4)
                    out[r * (dst_k // 2) + b * 32 + s * 8 + c] = v0 | (v1 << 4)
                g = 4 * b + s
                si = ((r // 128) * (dst_k // 64) + g // 4) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3)
                out[scale_off + si] = blk[s]
    return bytes(out)


def _write_synthetic_main(path: pathlib.Path, H: int = 128, V: int = 130) -> None:
    w = GGUFWriter()
    w.add("general.architecture", "muse-glimmer")
    w.add("general.name", "Muse-Glimmer-Tiny")
    w.add("muse-glimmer.block_count", 2)
    w.add("muse-glimmer.context_length", 1024)
    w.add("muse-glimmer.embedding_length", H)
    w.add("muse-glimmer.feed_forward_length", 128)
    w.add("muse-glimmer.attention.head_count", 4)
    w.add("muse-glimmer.attention.head_count_kv", 2)
    w.add("muse-glimmer.attention.key_length", 128)
    w.add("muse-glimmer.attention.sliding_window", 256)
    w.add("muse-glimmer.attention.sliding_window_pattern", [True, False])
    w.add("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-6)
    w.add("muse-glimmer.final_logit_softcapping", 20.0)
    tokens = [f"t{i}" for i in range(V)]
    tokens[0], tokens[1], tokens[2] = "<|begin_of_text|>", "<|eot|>", "<|end_of_text|>"
    ttypes = [3, 3, 3] + [1] * (V - 3)
    w.add("tokenizer.ggml.model", "gpt2")
    w.add("tokenizer.ggml.tokens", tokens)
    w.add("tokenizer.ggml.token_type", ttypes)
    w.add("tokenizer.ggml.merges", [], "array:string")
    w.add("tokenizer.ggml.bos_token_id", 0)
    w.add("tokenizer.ggml.eos_token_id", 1)
    rng = np.random.default_rng(7)
    q8 = np.zeros((V * H // 32, 34), dtype=np.uint8)
    q8[:, :2] = np.frombuffer(np.float16(0.25).tobytes(), dtype=np.uint8)
    q8[:, 2:] = rng.integers(-64, 64, size=(V * H // 32, 32), dtype=np.int8).view(np.uint8)
    w.add_raw("token_embd.weight", [H, V], "Q8_0", q8.tobytes())
    w.add_raw("output_norm.weight", [H], "F32", np.ones(H, dtype="<f4").tobytes())
    head_nv = rng.integers(0, 256, size=(V * H // 64 * 36,), dtype=np.uint8).tobytes()
    w.add_raw("output.weight", [H, V], "NVFP4", head_nv)
    w.add_raw("output.scale", [1], "F32", struct.pack("<f", 0.5))
    w.add_raw("output.input_scale", [1], "F32", struct.pack("<f", 1.0))
    blk_nv = rng.integers(0, 256, size=(H * H // 64 * 36,), dtype=np.uint8).tobytes()
    w.add_raw("blk.0.attn_output.weight", [H, H], "NVFP4", blk_nv)
    w.add_raw("blk.0.attn_output.scale", [1], "F32", struct.pack("<f", 0.25))
    w.write(path)


def _write_synthetic_dflash(path: pathlib.Path, H: int = 128, V: int = 130, fc_type: str = "NVFP4") -> bytes:
    w = GGUFWriter()
    w.add("general.architecture", "dflash")
    w.add("dflash.block_count", 1)
    w.add("dflash.block_size", 16)
    w.add("tokenizer.ggml.mask_token_id", 3)
    w.add("dflash.target_layers", [1, 2])
    w.add("dflash.conv_kernel_size", 2)
    w.add("dflash.conv_group_size", 16)
    w.add("dflash.selector_rank", 32)
    w.add("dflash.selector_top_k", 16)
    w.add("dflash.attention.sliding_window", 256)
    w.add("dflash.attention.head_count", 4)
    w.add("dflash.attention.head_count_kv", 2)
    w.add("dflash.attention.key_length", 128)
    w.add("dflash.feed_forward_length", 128)
    w.add("dflash.rope.freq_base", 500000.0)
    w.add("dflash.attention.layer_norm_rms_epsilon", 1e-6)
    rng = np.random.default_rng(11)
    if fc_type == "NVFP4":
        fc_raw = rng.integers(0, 256, size=(H * (2 * H) // 64 * 36,), dtype=np.uint8).tobytes()
        w.add_raw("fc.weight", [2 * H, H], "NVFP4", fc_raw)
        w.add_raw("fc.scale", [1], "F32", struct.pack("<f", 0.75))
    elif fc_type == "Q8_0":
        fc_raw = rng.integers(0, 256, size=(H * (2 * H // 32) * 34,), dtype=np.uint8).tobytes()
        w.add_raw("fc.weight", [2 * H, H], "Q8_0", fc_raw)
    elif fc_type == "BF16":
        fc_raw = rng.integers(0, 256, size=(H * (2 * H) * 2,), dtype=np.uint8).tobytes()
        w.add_raw("fc.weight", [2 * H, H], "BF16", fc_raw)
    elif fc_type == "F8_E4M3":
        fc_raw = rng.integers(0, 256, size=(H * (2 * H),), dtype=np.uint8).tobytes()
        w.add_raw("fc.weight", [2 * H, H], "F8_E4M3", fc_raw)
        w.add_raw("fc.scale", [1], "F32", struct.pack("<f", 0.5))
    else:
        raise AssertionError(fc_type)
    w.add_raw("enc.output_norm.weight", [H], "F32", np.ones(H, dtype="<f4").tobytes())
    w.add_raw("output_norm.weight", [H], "F32", np.ones(H, dtype="<f4").tobytes())
    w.add_raw("selector_hidden.weight", [H, 32], "BF16", np.zeros(H * 32, dtype="<u2").tobytes())
    w.add_raw("selector_predecessor.weight", [32, V], "BF16", np.zeros(32 * V, dtype="<u2").tobytes())
    w.add_raw("selector_successor.weight", [32, V], "BF16", np.zeros(32 * V, dtype="<u2").tobytes())
    w.add_raw("blk.0.ffn_norm.weight", [H], "F32", np.ones(H, dtype="<f4").tobytes())
    w.add_raw("blk.0.attn_conv_base", [H, 4], "F32", np.zeros(H * 4, dtype="<f4").tobytes())
    w.add_raw("blk.0.attn_conv_proj.weight", [H, 32], "BF16", np.zeros(H * 32, dtype="<u2").tobytes())
    w.write(path)
    return fc_raw


class TestMuseGlimmerGGUF(unittest.TestCase):
    def test_nvfp4_blocks_to_planes_matches_scalar(self):
        rng = np.random.default_rng(42)
        for src_rows, pad_rows, src_k, col_off, dst_k in (
            (128, 128, 128, 0, 128),
            (130, 256, 128, 0, 128),
            (128, 128, 256, 128, 128),
        ):
            src = rng.integers(0, 256, size=(src_rows * src_k // 64 * 36,), dtype=np.uint8).tobytes()
            got = MG.nvfp4_blocks_to_planes(src, src_rows, pad_rows, src_k, col_off, dst_k)
            want = _scalar_nvfp4_to_planes(src, src_rows, pad_rows, src_k, col_off, dst_k)
            self.assertEqual(got, want)

    def test_q8_0_to_bf16(self):
        blk = bytearray(34)
        blk[:2] = np.float16(0.5).tobytes()
        for i in range(32):
            blk[2 + i] = (i - 16) & 0xFF
        got = np.frombuffer(MG.q8_0_to_bf16(bytes(blk)), dtype="<u2")
        got_f = (got.astype(np.uint32) << 16).view(np.float32)
        want = np.array([(i - 16) * 0.5 for i in range(32)], dtype=np.float32)
        np.testing.assert_allclose(got_f, want, atol=1e-6)

    def test_end_to_end_pack_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            main_gguf = d / "main.gguf"
            df_gguf = d / "dflash.gguf"
            out_pack = d / "out.basalt"
            _write_synthetic_main(main_gguf)
            _write_synthetic_dflash(df_gguf)
            argv = ["--gguf", str(main_gguf), "--drafter", str(df_gguf), "--out", str(out_pack), "--force"]
            old = sys.argv
            try:
                sys.argv = ["convert.py", *argv]
                CV.main()
            finally:
                sys.argv = old
            mf = ModelFile(out_pack, one_file=True)
            meta = json.loads(mf.read("meta"))
            self.assertEqual(meta["arch"], "muse_glimmer")
            self.assertEqual(meta["gguf_kv"]["general.architecture"], "muse_glimmer")
            self.assertEqual(meta["gguf_kv"]["muse_glimmer.dflash.target_layers"], [0, 1])
            tens = meta["tensors"]
            self.assertNotIn("output.input_scale", tens)
            self.assertEqual(tens["token_embd.weight"]["type"], "BF16")
            self.assertEqual(tens["output.weight"]["type"], "NVFP4_PLANES")
            self.assertEqual(tens["output.weight"]["shape"], [128, 256])
            self.assertEqual(tens["dflash.fc.0.weight"]["type"], "NVFP4_PLANES")
            self.assertEqual(tens["dflash.fc.1.weight"]["type"], "NVFP4_PLANES")
            self.assertEqual(tens["dflash.fc.0.scale"]["type"], "F32")
            self.assertIn("dflash.hidden_norm.weight", tens)
            self.assertIn("dflash.blk.0.post_attention_norm.weight", tens)
            self.assertIn("dflash.blk.0.attn_conv.base", tens)
            self.assertIn("dflash.blk.0.attn_conv.weight", tens)
            self.assertIn("tokenizer/vocab.json", mf.sections)

    def test_non_nvfp4_dflash_fc_slicing(self):
        H = 128
        for fc_type, row_b, slice_b in (
            ("Q8_0", (2 * H // 32) * 34, (H // 32) * 34),
            ("BF16", 2 * H * 2, H * 2),
            ("F8_E4M3", 2 * H, H),
        ):
            with self.subTest(fc_type=fc_type), tempfile.TemporaryDirectory() as td:
                d = pathlib.Path(td)
                main_gguf = d / "main.gguf"
                df_gguf = d / "dflash.gguf"
                out_pack = d / "out.basalt"
                _write_synthetic_main(main_gguf, H=H)
                fc_raw = _write_synthetic_dflash(df_gguf, H=H, fc_type=fc_type)
                argv = ["--gguf", str(main_gguf), "--drafter", str(df_gguf), "--out", str(out_pack), "--force"]
                old = sys.argv
                try:
                    sys.argv = ["convert.py", *argv]
                    CV.main()
                finally:
                    sys.argv = old
                mf = ModelFile(out_pack, one_file=True)
                meta = json.loads(mf.read("meta"))
                tens = meta["tensors"]
                gguf_off = mf.sections["gguf"][0]
                arr = np.frombuffer(fc_raw, dtype=np.uint8).reshape(H, row_b)
                raw_file = out_pack.read_bytes()
                for j in (0, 1):
                    t = tens[f"dflash.fc.{j}.weight"]
                    self.assertEqual(t["type"], fc_type)
                    self.assertEqual(t["shape"], [H, H])
                    if fc_type == "F8_E4M3":
                        self.assertEqual(tens[f"dflash.fc.{j}.scale"]["type"], "F32")
                    else:
                        self.assertNotIn(f"dflash.fc.{j}.scale", tens)
                    off = gguf_off + t["offset"]
                    got = raw_file[off:off + t["bytes"]]
                    want = np.ascontiguousarray(arr[:, j * slice_b:(j + 1) * slice_b]).tobytes()
                    self.assertEqual(got, want)

    def test_q8_head_4d_shape_strips_trailing_ones(self):
        H, V = 128, 130
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            main_gguf = d / "main_q8.gguf"
            out_pack = d / "out_q8.basalt"
            w = GGUFWriter()
            w.add("general.architecture", "muse-glimmer")
            w.add("general.name", "Muse-Glimmer-Q8-Tiny")
            w.add("muse-glimmer.block_count", 1)
            w.add("muse-glimmer.context_length", 1024)
            w.add("muse-glimmer.embedding_length", H)
            w.add("muse-glimmer.feed_forward_length", 128)
            w.add("muse-glimmer.attention.head_count", 4)
            w.add("muse-glimmer.attention.head_count_kv", 2)
            w.add("muse-glimmer.attention.key_length", 128)
            w.add("muse-glimmer.attention.sliding_window", 256)
            w.add("muse-glimmer.attention.sliding_window_pattern", [True])
            tokens = [f"t{i}" for i in range(V)]
            tokens[0], tokens[1], tokens[2] = "<|begin_of_text|>", "<|eot|>", "<|end_of_text|>"
            w.add("tokenizer.ggml.model", "gpt2")
            w.add("tokenizer.ggml.tokens", tokens)
            w.add("tokenizer.ggml.token_type", [3, 3, 3] + [1] * (V - 3))
            w.add("tokenizer.ggml.merges", [], "array:string")
            w.add("tokenizer.ggml.bos_token_id", 0)
            w.add("tokenizer.ggml.eos_token_id", 1)
            q8 = np.zeros((V * H // 32, 34), dtype=np.uint8)
            w.add_raw("token_embd.weight", [H, V, 1, 1], "Q8_0", q8.tobytes())
            w.add_raw("output_norm.weight", [H], "F32", np.ones(H, dtype="<f4").tobytes())
            w.add_raw("output.weight", [H, V, 1, 1], "Q8_0", q8.tobytes())
            w.write(main_gguf)
            old = sys.argv
            try:
                sys.argv = ["convert.py", "--gguf", str(main_gguf), "--out", str(out_pack), "--force"]
                CV.main()
            finally:
                sys.argv = old
            mf = ModelFile(out_pack, one_file=True)
            tens = json.loads(mf.read("meta"))["tensors"]
            self.assertEqual(tens["token_embd.weight"]["shape"], [H, V])
            self.assertEqual(tens["output.weight"]["type"], "Q8_0")
            self.assertEqual(tens["output.weight"]["shape"], [H, V])
            self.assertEqual(tens["output.weight"]["bytes"], V * (H // 32) * 34)


if __name__ == "__main__":
    unittest.main()
