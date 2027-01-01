"""Tests for FITQ 2.0 container validation, codecs, and DeepSeek-V4.1 converter (--fitq)."""
from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fitq as FQ  # noqa: E402


def _sign_manifest(obj: dict) -> bytes:
    obj["meta"]["signature"] = "0" * 64
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    sig = hashlib.sha256(raw).hexdigest()
    return raw.replace(b'"signature":"' + b"0" * 64 + b'"', f'"signature":"{sig}"'.encode("ascii"), 1)


def _minimal_manifest(tensors: dict, tensor_sha: dict, **meta_overrides) -> bytes:
    wsha = FQ.logical_weights_sha256_v2(tensor_sha, tensors)
    meta = {
        "names": {"embedding": "e", "experts": "x", "head": "h", "layers": "l"},
        "partial": None,
        "a8_block_size": 128,
        "tensor_sha256": tensor_sha,
        "weights_sha256": wsha,
        "shards": [{"file": "model.safetensors", "bytes": 0, "data_offset": 0, "sha256": "0" * 64}],
    }
    meta.update(meta_overrides)
    return _sign_manifest({"format": "FITQ", "meta": meta, "tensors": tensors, "tile_order": "input_major", "version": 2})


def test_weights_sha256_normative_vector():
    tensors = {
        "L0.in.q": {"block": 16, "kind": "signs", "layer": 0, "n": 16, "parts": {"bits": "L0.in.q.signs"},
                    "role": "signs", "shape": [16], "shard": 0},
        "model.layers.0.self_attn.q_proj.weight": {
            "code": "fq0p5", "effort": "1x", "kind": "packed", "layer": 0,
            "parts": {"s_row": "s", "streams": "st"}, "role": "attn",
            "rot_in": 16, "rot_out": 1, "shape": [16, 16], "shard": 0,
            "sign_in": "L0.in.q", "tile_order": "input_major", "unit": 0.7529288530349731,
        },
    }
    tsha = {"L0.in.q": "11" * 32, "model.layers.0.self_attn.q_proj.weight": "22" * 32}
    got = FQ.logical_weights_sha256_v2(tsha, tensors)
    assert got == "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57"


def test_verify_manifest_refusals():
    t = {"s": {"kind": "signs", "layer": 0, "n": 16, "block": 16, "parts": {"bits": "s.signs"},
               "role": "signs", "shape": [16], "shard": 0}}
    ts = {"s": "00" * 32}
    ok_raw = _minimal_manifest(t, ts)
    assert FQ.verify_manifest_v2(ok_raw)["version"] == 2

    # partial refused
    with pytest.raises(FQ.FitqError, match="partial"):
        FQ.verify_manifest_v2(_minimal_manifest(t, ts, partial={"layers": [0]}))
    # trim refused
    with pytest.raises(FQ.FitqError, match="trim"):
        FQ.verify_manifest_v2(_minimal_manifest(t, ts, trim={"layers": 1, "of": 4}))
    # unknown required_feature refused
    with pytest.raises(FQ.FitqError, match="required_features"):
        FQ.verify_manifest_v2(_minimal_manifest(t, ts, required_features=["future_feature"]))
    # legacy v1 code refused
    bad_t = dict(t)
    bad_t["w"] = {"code": "t3", "kind": "packed", "layer": 0, "parts": {}, "role": "attn",
                  "shape": [16, 16], "shard": 0, "tile_order": "input_major", "unit": 0.1}
    with pytest.raises(FQ.FitqError, match="legacy"):
        FQ.verify_manifest_v2(_minimal_manifest(bad_t, {**ts, "w": "aa" * 32}))


def test_pad_bit_refusals():
    c = FQ.CODES_V2["fq1p75"]  # kS_c=7, n_steps=64 -> B=448, wc=14, cpad=0
    assert c.kS_c == 7
    c5 = FQ.CODES_V2["fq5"]  # f_bits=3, W=40
    words = np.zeros((1, c5.W), dtype=np.uint32)
    FQ.check_ring_pad_bits(words, 256, c5)
    # Non-multiple of 32 refused
    c3 = FQ.CODES_V2["fq3"]
    wc, wf = FQ.ring_word_counts(36, c3)
    bad = np.zeros((1, wc + wf), dtype=np.uint32)
    with pytest.raises(FQ.FitqError, match="invalid ring width"):
        FQ.check_ring_pad_bits(bad, 144, c3)
    # Non-zero coarse pad bit on short ring: fq1p75 with 128 values (32 steps * 7 = 224 bits = 7 words, no pad);
    # 160 values (40 steps * 7 = 280 bits -> wc=9, cpad=8)
    wc_c, wf_c = FQ.ring_word_counts(160 // 4, c)
    bad_c = np.zeros((1, wc_c + wf_c), dtype=np.uint32)
    bad_c[0, wc_c - 1] = np.uint32(1)
    with pytest.raises(FQ.FitqError, match="coarse pad"):
        FQ.check_ring_pad_bits(bad_c, 160, c)
    # V=16 non-multiple of 64 refused
    c05 = FQ.CODES_V2["fq0p5"]
    with pytest.raises(FQ.FitqError, match="multiple of 64"):
        FQ.check_ring_pad_bits(np.zeros((1, 2), dtype=np.uint32), 32, c05)


def test_blob_packers_roundtrip():
    rng = np.random.default_rng(7)
    n_out, n_in = 128, 256
    c = FQ.CODES_V2["fq2p5"]
    im = rng.integers(0, 1 << 32, size=(n_in // 16, n_out // 16, c.W), dtype=np.uint32)
    om = FQ.transpose_streams_output_major(im, n_out, n_in, c.W)
    assert om.shape == (n_out // 16, n_in // 16, c.W)
    assert np.array_equal(om[3, 5], im[5, 3])
    sr = rng.uniform(0.01, 0.2, size=n_out).astype(np.float32)
    sin = rng.integers(0, 1 << 32, size=n_in // 32, dtype=np.uint32)
    sout = rng.integers(0, 1 << 32, size=n_out // 32, dtype=np.uint32)
    unit = struct.unpack("<f", struct.pack("<I", c.unit_u32))[0]
    blob = FQ.pack_dense_blob(c.type_id, om.tobytes(), sr, unit, 128, 128, sin, sout, n_out, n_in, groups=2)
    hdr = struct.unpack_from("<IHHIIIIII", blob, 0)
    assert hdr[0] == FQ.FITQ_MAT_MAGIC
    assert hdr[1] == 128 and hdr[2] == 128
    assert hdr[3] == c.unit_u32
    assert hdr[4] == 2 and hdr[5] == n_out and hdr[6] == n_in
    want_len = 32 + om.nbytes + FQ.align16(n_out * 4) + FQ.sign_bytes_aligned(n_in) + FQ.sign_bytes_aligned(n_out)
    assert len(blob) == want_len

    # int8row & packedrow
    u8 = rng.integers(0, 256, size=(4, 256), dtype=np.uint8)
    sc = rng.integers(0, 1000, size=4, dtype=np.uint16)
    ib = FQ.pack_int8row(u8, sc)
    assert len(ib) == 4 * 258
    pb = FQ.pack_packedrow(rng.integers(0, 1 << 32, size=(4, c.W), dtype=np.uint32), sc, c)
    assert len(pb) == 4 * (2 + 4 * c.W)


def test_load_manifest_v2_partial_and_trim(tmp_path: pathlib.Path):
    import hashlib
    import json

    tsha = {"layers.0.proj": "0" * 64}
    tensors = {"layers.0.proj": {"kind": "packed", "code": "fq2p5", "tile_order": "input_major"}}
    manifest = {
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": {
            "names": {"embedding": "", "experts": "", "head": "", "layers": ""},
            "partial": {"reason": "unit_test"},
            "trim": {"layers": 1},
            "a8_block_size": 128,
            "tensor_sha256": tsha,
            "weights_sha256": FQ.logical_weights_sha256_v2(tsha, tensors),
            "signature": "0" * 64,
        },
        "tensors": tensors,
    }
    raw = json.dumps(manifest, separators=(",", ":")).encode("ascii")
    sig = hashlib.sha256(raw).hexdigest()
    manifest["meta"]["signature"] = sig
    (tmp_path / "fitq_manifest.json").write_bytes(json.dumps(manifest, separators=(",", ":")).encode("ascii"))

    with pytest.raises(FQ.FitqError, match="partial"):
        FQ.load_manifest_v2(tmp_path)
    with pytest.raises(FQ.FitqError, match="trimmed"):
        FQ.load_manifest_v2(tmp_path, allow_partial=True)
    m = FQ.load_manifest_v2(tmp_path, allow_partial=True, allow_trim=True)
    assert m["version"] == 2
    assert m["format"] == "FITQ"


def test_shard_cache_stream_delete(tmp_path: pathlib.Path):
    import fitq_deepseek41 as FD

    s0 = tmp_path / "model-00000.safetensors"
    s1 = tmp_path / "model-00001.safetensors"
    s_mtp = tmp_path / "model-mtp.safetensors"
    for p in (s0, s1, s_mtp):
        p.write_bytes(b"data")
    manifest = {
        "meta": {"shards": [{"file": s0.name}, {"file": s1.name}, {"file": s_mtp.name}]},
        "tensors": {},
    }
    cache = FD._ShardCache(tmp_path, manifest, stream=True)
    cache.add_consumer(0)
    cache.add_consumer(0)
    cache.add_consumer(1)
    # s_mtp has no consumer added, so it must remain intact.
    cache.mark_consumed(0)
    assert s0.exists()
    cache.mark_consumed(0)
    assert not s0.exists()
    assert s1.exists() and s_mtp.exists()
    cache.mark_consumed(1)
    assert not s1.exists()
    assert s_mtp.exists()


def _write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    hdr = {}
    body = bytearray()
    for name, (dt, arr) in tensors.items():
        raw = arr.tobytes()
        s = len(body)
        body += raw
        pad = (-len(body)) % 8
        body += b"\0" * pad
        hdr[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [s, s + len(raw)]}
    hraw = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(hraw)) % 8
    hraw += b" " * pad
    path.write_bytes(struct.pack("<Q", len(hraw)) + hraw + bytes(body))


def test_build_fitq_dspark_gguf(tmp_path: pathlib.Path):
    import fitq_deepseek41 as FD
    from convert_splice import check_dspark
    from gguf_reader import GGUFFile

    rng = np.random.default_rng(13)
    c4 = FQ.CODES_V2["fq4"]
    unit4 = struct.unpack("<f", struct.pack("<I", c4.unit_u32))[0]
    n_embd, n_ff, n_exp, n_stage, o_groups = 128, 128, 2, 1, 8
    woa_out = o_groups * 128  # 1024

    def rand_u32(shape):
        return rng.integers(0, 1 << 32, size=shape, dtype=np.uint32)

    def rand_f32(shape):
        return rng.uniform(-0.2, 0.2, size=shape).astype(np.float32)

    def rand_bf16(shape):
        return rng.integers(0x3800, 0x4000, size=shape, dtype=np.uint16)

    st_data: dict[str, tuple[str, np.ndarray]] = {}
    tmeta: dict[str, dict] = {}
    tsha: dict[str, str] = {}

    def add_sign(name: str, n: int):
        st_data[name + ".bits"] = ("U32", rand_u32((n // 32,)))
        tmeta[name] = {"kind": "signs", "layer": 0, "n": n, "block": 128,
                       "parts": {"bits": name + ".bits"}, "role": "signs", "shape": [n], "shard": 0}
        tsha[name] = "11" * 32

    def add_packed(name: str, n_out: int, n_in: int, sin_name: str, role: str):
        im = rand_u32((n_in // 16, n_out // 16, c4.W))
        sr = rand_f32((n_out,))
        sout = rand_u32((n_out // 32,))
        st_data[name + ".streams"] = ("U32", im)
        st_data[name + ".s_row"] = ("F32", sr)
        st_data[name + ".out_signs"] = ("U32", sout)
        tmeta[name] = {"kind": "packed", "code": "fq4", "effort": "1x", "layer": 0, "role": role,
                       "shape": [n_out, n_in], "rot_in": 128, "rot_out": 128, "sign_in": sin_name,
                       "tile_order": "input_major", "unit": unit4, "shard": 0,
                       "parts": {"streams": name + ".streams", "s_row": name + ".s_row",
                                 "out_signs": name + ".out_signs"}}
        tsha[name] = "22" * 32

    def add_exact(name: str, dt: str, arr: np.ndarray):
        st_data[name] = (dt, arr)
        tmeta[name] = {"kind": "exact", "dtype": dt, "layer": 0, "role": "norm",
                       "shape": list(arr.shape), "shard": 0, "parts": {"data": name}}
        tsha[name] = "33" * 32

    add_sign("mtp.in.emb", n_embd)
    add_sign("mtp.in.ff", n_ff)
    add_packed("mtp.0.main_proj.weight", n_embd, n_embd, "mtp.in.emb", "attn")
    add_packed("mtp.0.attn.wo_a.weight", woa_out, n_embd, "mtp.in.emb", "attn")
    add_exact("mtp.0.main_norm.weight", "F32", rand_f32((n_embd,)))
    add_exact("mtp.0.ffn.gate.weight", "F32", rand_f32((n_exp, n_embd)))
    add_exact("mtp.0.ffn.gate.bias", "F32", rand_f32((n_exp,)))
    add_exact("mtp.0.ffn.gate.bias_vl", "F32", rand_f32((n_exp,)))  # dropped
    add_exact("mtp.0.markov_head.embed.weight", "BF16", rand_bf16((16, 256)))
    add_exact("mtp.0.markov_head.head.weight", "BF16", rand_bf16((16, 256)))
    for e in range(n_exp):
        add_packed(f"mtp.0.ffn.experts.{e}.gate_up", 2 * n_ff, n_embd, "mtp.in.emb", "expert")
        add_packed(f"mtp.0.ffn.experts.{e}.down", n_embd, n_ff, "mtp.in.ff", "expert")

    st_path = tmp_path / "model-mtp-00001-of-00001.safetensors"
    _write_safetensors(st_path, st_data)
    cfg = {
        "model_type": "deepseek_v41",
        "text_config": {
            "num_nextn_predict_layers": n_stage, "max_position_embeddings": 1024,
            "hidden_size": n_embd, "moe_intermediate_size": n_ff,
            "num_attention_heads": 8, "head_dim": 64, "qk_rope_head_dim": 16,
            "rope_theta": 10000.0, "rms_norm_eps": 1e-20, "q_lora_rank": 64,
            "sliding_window": 128, "dspark_n_routed_experts": n_exp,
            "dspark_num_experts_per_tok": 1, "n_shared_experts": 1,
            "routed_scaling_factor": 1.5, "norm_topk_prob": True, "swiglu_limit": 10.0,
            "o_groups": o_groups, "o_lora_rank": 128, "hc_mult": 4,
            "hc_sinkhorn_iters": 20, "hc_eps": 1e-6, "dspark_block_size": 5,
            "dspark_target_layer_ids": [0], "dspark_noise_token_id": 2,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    manifest = {
        "format": "FITQ", "version": 2, "tile_order": "input_major",
        "meta": {
            "shards": [{"file": st_path.name, "bytes": st_path.stat().st_size, "data_offset": 0, "sha256": "0" * 64}],
            "tensor_sha256": tsha,
            "weights_sha256": FQ.logical_weights_sha256_v2(tsha, tmeta),
            "names": {}, "partial": None, "a8_block_size": 128,
        },
        "tensors": tmeta,
    }
    out_gguf = tmp_path / "dspark.gguf"
    assert FD.build_fitq_dspark_gguf(tmp_path, out_gguf, manifest=manifest, cfg=cfg, typed_tok={}, name="test")
    check_dspark(out_gguf)

    g = GGUFFile(out_gguf)
    by = {t.name: t for t in g.tensors}
    assert "blk.0.exp_probs_b_vl.bias" not in by
    assert by["fc.weight"].type_id == c4.type_id and by["fc.weight"].type_name == "FQ4"
    assert by["blk.0.attn_output_a.weight"].shape == [n_embd, woa_out]
    assert by["markov_w1.weight"].type_name == "BF16" and by["markov_w1.weight"].shape == [256, 16]
    assert by["enc.output_norm.weight"].type_name == "F32"

    # Check FitqMatHeader on grouped wo_a
    raw = out_gguf.read_bytes()
    woa = by["blk.0.attn_output_a.weight"]
    hdr = struct.unpack_from("<IHHIIIIII", raw, g.data_start + woa.offset)
    assert hdr[0] == FQ.FITQ_MAT_MAGIC and hdr[1] == 128 and hdr[2] == 128 and hdr[4] == o_groups
    assert hdr[5] == woa_out and hdr[6] == n_embd

    # Check expert tensor shape and alignment
    exp_t = by["blk.0.ffn_fitq_exps.weight"]
    gu_bytes = (2 * n_ff // 16) * (n_embd // 16) * c4.W * 4
    dn_bytes = (n_embd // 16) * (n_ff // 16) * c4.W * 4
    tail_bytes = (FQ.align16(2 * n_ff * 4) + FQ.align16(n_embd * 4) +
                  FQ.sign_bytes_aligned(n_embd) + FQ.sign_bytes_aligned(2 * n_ff) +
                  FQ.sign_bytes_aligned(n_ff) + FQ.sign_bytes_aligned(n_embd) + 16)
    want_blob = gu_bytes + dn_bytes + tail_bytes
    assert exp_t.type_id == c4.type_id and exp_t.shape == [want_blob, n_exp]
    assert (want_blob % 16) == 0 and (exp_t.offset % 32) == 0
