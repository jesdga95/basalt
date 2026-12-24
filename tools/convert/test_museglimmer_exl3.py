"""Unit tests for tools/convert/museglimmer_exl3.py (pytest / unittest)."""
from __future__ import annotations

import json
import pathlib
import struct
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import exl3 as X  # noqa: E402
import model_sections as S  # noqa: E402
import museglimmer_exl3 as MGX  # noqa: E402
from model_file import ModelFile, ModelWriter, TENSOR_ALIGN  # noqa: E402


def _write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr: dict[str, dict] = {}
    body = bytearray()
    for name, (dt, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [start, len(body)]}
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(body)


def _make_base_pack(path: pathlib.Path, n_layers: int = 2, h: int = 256, ff: int = 512,
                    n_head: int = 2, n_kv: int = 1, hd: int = 128, n_vocab: int = 256) -> None:
    qd, kd = n_head * hd, n_kv * hd
    parts: list[bytes] = []
    entries: list[tuple[str, str, int, list[int]]] = []

    def add_raw(name: str, tname: str, tid: int, shape: list[int], raw: bytes):
        parts.append(raw)
        entries.append((name, tname, tid, shape))

    def add_nvfp4(prefix: str, K: int, rows: int):
        nbytes = rows * K // 2 + rows * K // 16
        add_raw(prefix + ".weight", "NVFP4_PLANES", 45, [K, rows], b"\x11" * nbytes)
        add_raw(prefix + ".scale", "F32", 0, [1], struct.pack("<f", 1.0))

    add_nvfp4("token_embd", h, n_vocab)
    add_nvfp4("output", h, n_vocab)
    add_raw("output_norm.weight", "BF16", 30, [h], b"\x00\x3f" * h)
    for l in range(n_layers):
        bp = f"blk.{l}."
        add_raw(bp + "attn_norm.weight", "BF16", 30, [h], b"\x00\x3f" * h)
        add_nvfp4(bp + "attn_qgkv", h, 2 * qd + 2 * kd)
        add_nvfp4(bp + "attn_output", qd, h)
        add_raw(bp + "post_attention_norm.weight", "BF16", 30, [h], b"\x00\x3f" * h)
        add_raw(bp + "ffn_norm.weight", "BF16", 30, [h], b"\x00\x3f" * h)
        add_nvfp4(bp + "ffn_gate", h, ff)
        add_raw(bp + "ffn_gate.input_scale", "F32", 0, [1], struct.pack("<f", 1.0))
        add_nvfp4(bp + "ffn_up", h, ff)
        add_raw(bp + "ffn_up.input_scale", "F32", 0, [1], struct.pack("<f", 1.0))
        add_nvfp4(bp + "ffn_down", ff, h)
        add_raw(bp + "ffn_down.input_scale", "F32", 0, [1], struct.pack("<f", 1.0))
        add_raw(bp + "post_ffw_norm.weight", "BF16", 30, [h], b"\x00\x3f" * h)

    w = ModelWriter(str(path))
    offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
    w.add_bytes("tokenizer/tokenizer.json", b"{}")
    tensors = {}
    for (name, tname, tid, shape), off, raw in zip(entries, offs, parts):
        tensors[name] = {"type": tname, "type_id": tid, "shape": shape, "bytes": len(raw), "offset": off}
    kv = {
        "general.architecture": "museglimmer",
        "general.name": "Synthetic-MuseGlimmer",
        "museglimmer.block_count": n_layers,
        "museglimmer.embedding_length": h,
        "museglimmer.feed_forward_length": ff,
        "museglimmer.attention.head_count": n_head,
        "museglimmer.attention.head_count_kv": n_kv,
        "museglimmer.attention.key_length": hd,
        "museglimmer.attention.sliding_window": 1024,
        "museglimmer.attention.sliding_window_pattern": [True, False][:n_layers],
        "museglimmer.attention.layer_norm_rms_epsilon": 1e-6,
        "museglimmer.attention.post_norm_epsilon": 1e-6,
        "museglimmer.attention.q_scale": 1.0,
        "museglimmer.rope.freq_base": 500000.0,
        "museglimmer.output_multiplier": 1.0,
        "museglimmer.final_logit_softcapping": 30.0,
        "museglimmer.image_token_id": 10,
        "museglimmer.context_length": 8192,
        "tokenizer.ggml.tokens": [f"tok{i}" for i in range(n_vocab)],
    }
    meta = {"format": "basalt", "version": 2, "arch": "museglimmer", "name": "Synthetic-MuseGlimmer",
            "gguf_kv": kv, "tensors": tensors}
    w.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
    w.close()


def _make_exl3_dir(d: pathlib.Path, n_layers: int = 2, h: int = 256, ff: int = 512,
                   n_head: int = 2, n_kv: int = 1, hd: int = 128, n_vocab: int = 256,
                   mul1_val: int = X.MUL1_MULT,
                   with_exl3_head: bool = False) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    d.mkdir(parents=True, exist_ok=True)
    qd, kd = n_head * hd, n_kv * hd
    cfg = {
        "model_type": "muse_glimmer",
        "quantization_config": {"quant_method": "exl3", "bits": 5.0},
        "text_config": {
            "model_type": "muse_glimmer_text",
            "num_hidden_layers": n_layers,
            "hidden_size": h,
            "intermediate_size": ff,
            "num_attention_heads": n_head,
            "num_key_value_heads": n_kv,
            "head_dim": hd,
            "sliding_window": 1024,
            "layer_types": ["sliding_attention", "full_attention"][:n_layers],
            "vocab_size": n_vocab,
            "rms_norm_eps": 1e-6,
            "post_norm_eps": 1e-6,
            "qk_scale_factor": 1.0,
            "output_multiplier": 1.0,
            "final_logit_softcapping": 30.0,
        },
    }
    (d / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    rng = np.random.default_rng(42)
    st_map: dict[str, tuple[str, list[int], bytes]] = {}
    refs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    mul1_raw = struct.pack("<I", mul1_val)

    def add_exl3(dst_name: str, src_prefix: str, K: int, rows: int, k2: int):
        words = 8 * k2
        tr = rng.integers(0, 65536, size=(K // 16, rows // 16, words), dtype=np.uint16)
        suh = (rng.choice([-1.0, 1.0], size=K) * rng.uniform(0.25, 1.5, size=K)).astype(np.float16)
        svh = (rng.choice([-1.0, 1.0], size=rows) * rng.uniform(0.25, 1.5, size=rows)).astype(np.float16)
        st_map[f"{src_prefix}.trellis"] = ("I16", list(tr.shape), tr.astype("<i2").tobytes())
        st_map[f"{src_prefix}.suh"] = ("F16", [K], suh.astype("<f2").tobytes())
        st_map[f"{src_prefix}.svh"] = ("F16", [rows], svh.astype("<f2").tobytes())
        st_map[f"{src_prefix}.mul1"] = ("I32", [], mul1_raw)
        refs[dst_name] = (tr, suh, svh)

    st_map["model.language_model.norm.weight"] = ("BF16", [h], b"\x80\x3f" * h)
    if with_exl3_head:
        vr = ((n_vocab + 127) // 128) * 128
        add_exl3("output.weight", "lm_head", h, vr, 12)
    for l in range(n_layers):
        lp = f"model.language_model.layers.{l}."
        bp = f"blk.{l}."
        st_map[lp + "input_layernorm.weight"] = ("BF16", [h], b"\x80\x3f" * h)
        add_exl3(bp + "attn_q.weight", lp + "self_attn.q_proj", h, qd, 10)
        add_exl3(bp + "attn_gate.weight", lp + "self_attn.gate_proj", h, qd, 8)
        add_exl3(bp + "attn_k.weight", lp + "self_attn.k_proj", h, kd, 12)
        add_exl3(bp + "attn_v.weight", lp + "self_attn.v_proj", h, kd, 7)
        add_exl3(bp + "attn_output.weight", lp + "self_attn.o_proj", qd, h, 10)
        add_exl3(bp + "ffn_gate.weight", lp + "mlp.gate_proj", h, ff, 10)
        add_exl3(bp + "ffn_up.weight", lp + "mlp.up_proj", h, ff, 8)
        add_exl3(bp + "ffn_down.weight", lp + "mlp.down_proj", ff, h, 10)
    _write_safetensors(d / "model-00001-of-00001.safetensors", st_map)
    return refs


class MuseGlimmerExl3PackTests(unittest.TestCase):

    def test_pack_verify_and_bit_exact_dequant(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_path = root / "base.basalt"
            exl3_dir = root / "exl3"
            out_path = root / "out_exl3.basalt"

            _make_base_pack(base_path)
            refs = _make_exl3_dir(exl3_dir)

            args = SimpleNamespace(
                sections_from=str(base_path),
                exl3=str(exl3_dir),
                out=str(out_path),
                name=None,
                chat_template=None,
                force=True,
            )
            MGX.from_exl3_museglimmer(args)

            rep = MGX.verify_exl3_pack(out_path, exl3_dir)
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["tensors"], 16)

            mf = ModelFile(str(out_path))
            meta = json.loads(mf.read("meta"))
            self.assertNotIn("blk.0.attn_qgkv.weight", meta["tensors"])
            self.assertNotIn("blk.0.ffn_gate.input_scale", meta["tensors"])
            self.assertIn("token_embd.weight", meta["tensors"])
            self.assertIn("output.weight", meta["tensors"])
            self.assertEqual(meta["stq"]["format"], MGX.EXL3_FORMAT)
            self.assertEqual(meta["stq"]["codebook"], "mul1")

            gguf_path, gguf_off, _ = mf.at("gguf")
            ninfo = meta["tensors"]["output_norm.weight"]
            with open(gguf_path, "rb") as f:
                f.seek(gguf_off + ninfo["offset"])
                self.assertEqual(f.read(ninfo["bytes"]), b"\x80\x3f" * 256)

            stq_path, stq_off, _ = mf.at("stq")
            with open(stq_path, "rb") as f:
                for name, (tr_ref, suh_ref, svh_ref) in refs.items():
                    ti = meta["tensors"][name]
                    K, rows = ti["shape"]
                    k2 = ti["exl3_k2"]
                    tb = K * rows * k2 // 16
                    f.seek(stq_off + ti["offset"])
                    blob = f.read(ti["bytes"])
                    pm = np.frombuffer(blob[:tb], dtype="<u2").reshape(rows // 32, K // 16, 2, 8 * k2)
                    tr_rt = np.ascontiguousarray(pm.transpose(1, 0, 2, 3)).reshape(K // 16, rows // 16, 8 * k2)
                    suh_rt = np.frombuffer(blob[tb:tb + 2 * K], dtype="<f2")
                    svh_rt = np.frombuffer(blob[tb + 2 * K:], dtype="<f2")
                    self.assertTrue(np.array_equal(tr_rt, tr_ref), name)
                    self.assertTrue(np.array_equal(suh_rt, suh_ref), name)
                    self.assertTrue(np.array_equal(svh_rt, svh_ref), name)
                    self.assertTrue(np.array_equal(X.weight(tr_ref, suh_ref, svh_ref), X.weight(tr_rt, suh_rt, svh_rt)), name)

    def test_pack_calibrated_exl3_lm_head(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            base_path = root / "base.basalt"
            exl3_dir = root / "exl3_kfc"
            out_path = root / "out_exl3_kfc.basalt"

            _make_base_pack(base_path)
            refs = _make_exl3_dir(exl3_dir, with_exl3_head=True)

            args = SimpleNamespace(
                sections_from=str(base_path),
                exl3=str(exl3_dir),
                out=str(out_path),
                name=None,
                chat_template=None,
                force=True,
            )
            MGX.from_exl3_museglimmer(args)

            rep = MGX.verify_exl3_pack(out_path, exl3_dir)
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["tensors"], 17)

            mf = ModelFile(str(out_path))
            meta = json.loads(mf.read("meta"))
            self.assertIn("output.weight", meta["tensors"])
            self.assertEqual(meta["tensors"]["output.weight"]["section"], "stq")
            self.assertEqual(meta["tensors"]["output.weight"]["exl3_k2"], 12)
            self.assertNotIn("output.scale", meta["tensors"])
            self.assertTrue(meta["exl3"]["head_from_checkpoint"])

            stq_path, stq_off, _ = mf.at("stq")
            with open(stq_path, "rb") as f:
                tr_ref, suh_ref, svh_ref = refs["output.weight"]
                ti = meta["tensors"]["output.weight"]
                K, rows = ti["shape"]
                k2 = ti["exl3_k2"]
                tb = K * rows * k2 // 16
                f.seek(stq_off + ti["offset"])
                blob = f.read(ti["bytes"])
                pm = np.frombuffer(blob[:tb], dtype="<u2").reshape(rows // 32, K // 16, 2, 8 * k2)
                tr_rt = np.ascontiguousarray(pm.transpose(1, 0, 2, 3)).reshape(K // 16, rows // 16, 8 * k2)
                suh_rt = np.frombuffer(blob[tb:tb + 2 * K], dtype="<f2")
                svh_rt = np.frombuffer(blob[tb + 2 * K:], dtype="<f2")
                self.assertTrue(np.array_equal(tr_rt, tr_ref))
                self.assertTrue(np.array_equal(suh_rt, suh_ref))
                self.assertTrue(np.array_equal(svh_rt, svh_ref))
                self.assertTrue(np.array_equal(X.weight(tr_ref, suh_ref, svh_ref), X.weight(tr_rt, suh_rt, svh_rt)))

    def test_rejects_bad_mul1_marker(self):
        with tempfile.TemporaryDirectory() as td:
            exl3_dir = pathlib.Path(td) / "bad_exl3"
            _make_exl3_dir(exl3_dir, mul1_val=0x12345678)
            with self.assertRaises(S.ConvertError):
                MGX.MuseGlimmerExl3Checkpoint(exl3_dir)


if __name__ == "__main__":
    unittest.main()
