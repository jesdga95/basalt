"""A mistral5 pack (Mistral 5 Nano / NemoChonk) from a nemochonk GGUF (`general.architecture = nemochonk`),
preserving all quantized dense projections and routed experts byte-for-byte for tools/convert/convert.py.

  experts             per MoE layer, n_expert blobs of [up | down] (no gate matrix), copied byte-for-byte from
                      blk.<m>.ffn_up_exps.weight and blk.<m>.ffn_down_exps.weight in their native ggml types
  experts.layout      one `layer up_type down_type offset blob_bytes` line per MoE layer
  gguf                all other tensors under Basalt's mistral5 names (sublayer-indexed blk.<L>.*):
                        - quantized dense projections (attn_q/k/v/gate/out, shexp_up/down, ffn_up/down, output):
                          copied byte-for-byte in their source ggml types; GDP concatenated inputs are stored as
                          gdp_q, gdp_k, gdp_v, gdp_gate when separate/mixed-type, SDSA as attn_q, attn_k, attn_v
                        - GDP attn_k, attn_v, ssm_beta and the K/V slices of ssm_conv1d: row-reordered from GGUF's
                          step-then-head order to the pack's head-then-step order
                        - hc_* precomputed gates -> logits (read, write, retain) using max_forget = 0.1
                        - ssm_a -> gdp_a_log = log(-ssm_a)
                        - ssm_alpha + reordered ssm_beta -> gdp_ab (BF16)
                        - indexer.attn_k + bf16(indexer.proj) + zero pad -> idx_kw (BF16, padded to 16 rows)
                        - ffn_gate_inp (F32) -> moe_router (BF16)
                        - ffn_latent_down / ffn_latent_up (Q8_0) -> moe_lat_down / moe_lat_up (BF16)
                        - norms, biases, readout, conv, dt_bias: F32; token_embd: BF16
  tokenizer/*, meta   extracted from the source GGUF

Needs numpy.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import tempfile
import time

import numpy as np

import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import ggufq  # noqa: E402
from gguf_reader import GGUFFile, TensorInfo  # noqa: E402
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "mistral5"
MAX_FORGET = 0.1
ACT_CLAMP = 16.0
TYPE_F32 = 0
TYPE_BF16 = 30
# GDP constants matching include/basalt/models/mistral5/kernels.hpp
GDP_K = 128
GDP_V = 64
GDP_N = 3  # Householder count (derived from GGUF k_cols / (heads * GDP_K) when available)


def _pad_to(n: int, align: int) -> int:
    return (n + align - 1) // align * align


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even FP32 -> BF16 raw little-endian bytes."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    b = ((u + rounding) >> np.uint32(16)).astype("<u2")
    return b.tobytes()


def _q8_0_to_bf16_bytes(raw: bytes, shape: list[int]) -> bytes:
    """Dequantize a Q8_0 tensor to BF16 raw little-endian bytes."""
    f = ggufq.dequantize(np.frombuffer(raw, dtype=np.uint8), ggufq.GGMLQuantizationType.Q8_0)
    return _f32_to_bf16_bytes(f.reshape(shape))


def _logit_f32(p: np.ndarray) -> np.ndarray:
    """Inverse sigmoid in float64, clamped so float32 sigmoidf recovers exact 0/1 endpoints."""
    p64 = np.clip(p.astype(np.float64), 1e-18, 1.0 - 1e-8)
    return np.log(p64 / (1.0 - p64)).astype("<f4")


def _by_step_perm(heads: int, n_step: int, width: int) -> np.ndarray:
    """Inverse of places.cpp's by_step(): maps GGUF row order (step, head, width) -> pack order (head, step, width)."""
    # In pack order index i = (h * n_step + s) has GGUF block at (s * heads + h).
    # src_block[dst_block] = (dst_block % n_step) * heads + (dst_block // n_step)
    dst = np.arange(heads * n_step, dtype=np.int64)
    src_blk = (dst % n_step) * heads + (dst // n_step)
    offs = np.arange(width, dtype=np.int64)
    return (src_blk[:, None] * width + offs[None, :]).reshape(-1)


def _reorder_rows_bytes(raw: bytes, n_rows: int, perm: np.ndarray) -> bytes:
    """Permute fixed-size rows of a byte buffer (works identically for raw quantized blocks and F32 rows)."""
    row_bytes = len(raw) // n_rows
    if row_bytes * n_rows != len(raw):
        raise S.ConvertError(f"cannot reorder {len(raw)} bytes into {n_rows} equal rows")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, row_bytes)
    return np.ascontiguousarray(arr[perm]).tobytes()


class _SourceMap:
    """Index of tensors across one or more GGUF shards."""

    def __init__(self, paths: list[pathlib.Path]):
        self.paths = paths
        self.files = [GGUFFile(p) for p in paths]
        self.meta = self.files[0].metadata
        self.tensors: dict[str, tuple[GGUFFile, TensorInfo]] = {}
        for gf in self.files:
            for t in gf.tensors:
                if t.name in self.tensors:
                    raise S.ConvertError(f"duplicate tensor {t.name} across shards")
                self.tensors[t.name] = (gf, t)

    def has(self, name: str) -> bool:
        return name in self.tensors

    def info(self, name: str) -> TensorInfo:
        if name not in self.tensors:
            raise S.ConvertError(f"missing GGUF tensor {name}")
        return self.tensors[name][1]

    def read_raw(self, name: str, offset: int = 0, length: int | None = None) -> bytes:
        if name not in self.tensors:
            raise S.ConvertError(f"missing GGUF tensor {name}")
        gf, t = self.tensors[name]
        total = t.expected_bytes()
        n = total - offset if length is None else length
        if offset < 0 or n < 0 or offset + n > total:
            raise S.ConvertError(f"{name}: slice [{offset}, {offset + n}) outside {total}")
        with open(gf.path, "rb") as f:
            f.seek(gf.data_start + t.offset + offset)
            data = f.read(n)
        if len(data) != n:
            raise S.ConvertError(f"{name}: short read at {offset}")
        return data

    def read_f32(self, name: str) -> np.ndarray:
        t = self.info(name)
        if t.type_name != "F32":
            raise S.ConvertError(f"{name}: expected F32, got {t.type_name}")
        return np.frombuffer(self.read_raw(name), dtype="<f4").copy()


def _reconstruct_pattern(src: _SourceMap, block_count: int) -> tuple[str, list[dict]]:
    """Build mistral5.layer_pattern and a per-mixer mapping from the GGUF blocks."""
    pattern_chars: list[str] = []
    mixers: list[dict] = []
    sublayer = 0
    moe_idx = 0
    for m in range(block_count):
        p = f"blk.{m}."
        if src.has(p + "ssm_a.weight"):
            kind = "gdp"
            ch = "M"
        elif src.has(p + "indexer.attn_k.weight"):
            kind = "sdsa"
            ch = "*"
        else:
            raise S.ConvertError(f"blk.{m}: neither GDP (ssm_a.weight) nor SDSA (indexer.attn_k.weight)")
        has_moe = src.has(p + "ffn_up_exps.weight")
        has_mlp = src.has(p + "ffn_up.weight")
        if has_moe and has_mlp:
            raise S.ConvertError(f"blk.{m}: has both MoE experts and dense MLP")
        entry = {
            "mixer": m,
            "layer": sublayer,
            "kind": kind,
            "moe": moe_idx if has_moe else -1,
            "mlp_layer": -1,
        }
        pattern_chars.append(ch)
        sublayer += 1
        if has_moe:
            pattern_chars.append("E")
            sublayer += 1
            moe_idx += 1
        if has_mlp:
            pattern_chars.append("-")
            entry["mlp_layer"] = sublayer
            sublayer += 1
        mixers.append(entry)
    return "".join(pattern_chars), mixers


def _gguf_kv(src: _SourceMap, pattern: str, gdp_n: int, n_ff: int, n_ff_exp: int) -> dict:
    """Translate nemochonk.* metadata keys to mistral5.* metadata keys expected by pack.cpp."""
    m = src.meta

    def req(key: str):
        if key not in m:
            raise S.ConvertError(f"missing GGUF metadata key {key}")
        return m[key]

    kv = {
        "general.architecture": ARCH,
        "general.name": m.get("general.name", "NemoChonk Nano 95B A7B Preview GSQ-RCO"),
        "mistral5.layer_pattern": pattern,
        "mistral5.block_count": len(pattern),
        "mistral5.embedding_length": int(req("nemochonk.embedding_length")),
        "mistral5.feed_forward_length": int(n_ff),
        "mistral5.vocab_size": int(req("nemochonk.vocab_size")),
        "mistral5.context_length": int(req("nemochonk.context_length")),
        "mistral5.attention.layer_norm_rms_epsilon": float(req("nemochonk.attention.layer_norm_rms_epsilon")),
        "mistral5.attention.head_count": int(req("nemochonk.attention.head_count")),
        "mistral5.attention.key_length": int(req("nemochonk.attention.key_length")),
        "mistral5.attention.indexer.head_count": int(req("nemochonk.attention.indexer.head_count")),
        "mistral5.attention.indexer.key_length": int(req("nemochonk.attention.indexer.key_length")),
        "mistral5.attention.indexer.top_k": int(req("nemochonk.attention.indexer.top_k")),
        "mistral5.attention.indexer.layer_norm_epsilon": float(req("nemochonk.attention.layer_norm_epsilon")),
        "mistral5.gdp.head_count": int(req("nemochonk.ssm.group_count")),
        "mistral5.gdp.householder_count": int(gdp_n),
        "mistral5.gdp.conv_kernel": int(req("nemochonk.ssm.conv_kernel")),
        "mistral5.gdp.key_length": GDP_K,
        "mistral5.gdp.value_length": GDP_V,
        "mistral5.residual.stream_count": int(req("nemochonk.hyper_connection.count")),
        "mistral5.residual.max_forget": float(MAX_FORGET),
        "mistral5.expert_count": int(req("nemochonk.expert_count")),
        "mistral5.expert_used_count": int(req("nemochonk.expert_used_count")),
        "mistral5.expert_feed_forward_length": int(n_ff_exp),
        "mistral5.expert_latent_length": int(req("nemochonk.moe_latent_size")),
        "mistral5.expert_weights_scale": float(req("nemochonk.expert_weights_scale")),
        "mistral5.activation_clamp": float(ACT_CLAMP),
    }
    sampling_keys = (
        ("general.sampling.temp", float),
        ("general.sampling.top_p", float),
        ("general.sampling.min_p", float),
        ("general.sampling.top_k", int),
        ("general.sampling.penalty_repeat", float),
        ("general.sampling.penalty_last_n", int),
    )
    copied_sampling = False
    for key, conv in sampling_keys:
        if key in m and m[key] is not None:
            kv[key] = conv(m[key])
            copied_sampling = True
    if not copied_sampling:
        # Fallback to Mistral 5's release sampling defaults (checkpoint_mistral5.py) when the source GGUF omits them.
        kv["general.sampling.temp"] = 1.0
        kv["general.sampling.top_p"] = 1.0
        kv["general.sampling.min_p"] = 0.005
    return kv


def _plan_gguf_tensors(src: _SourceMap, mixers: list[dict], gdp_heads: int, gdp_n: int,
                       n_embd: int, n_vocab: int, idx_heads: int, idx_dim: int):
    """Return a list of (name, type_id, shape_list_inner_first, producer_fn, how) for the gguf section."""
    items = []
    k_perm = _by_step_perm(gdp_heads, gdp_n, GDP_K)
    v_perm = _by_step_perm(gdp_heads, gdp_n, GDP_V)
    beta_perm = _by_step_perm(gdp_heads, gdp_n, 1)
    q_cols = gdp_heads * GDP_K
    k_cols = gdp_heads * gdp_n * GDP_K
    v_cols = gdp_heads * gdp_n * GDP_V

    def add_raw(dst_name: str, src_name: str, how: str = "gguf_raw"):
        t = src.info(src_name)
        items.append((dst_name, t.type_id, list(t.shape),
                      lambda s=src_name: src.read_raw(s), how))

    def add_reordered(dst_name: str, src_name: str, n_rows: int, perm: np.ndarray, how: str = "gguf_reorder"):
        t = src.info(src_name)
        items.append((dst_name, t.type_id, list(t.shape),
                      lambda s=src_name, nr=n_rows, p=perm: _reorder_rows_bytes(src.read_raw(s), nr, p), how))

    def add_port(dst_prefix: str, src_prefix: str, role: str):
        # GGUF stores pre-evaluated gates; invert to logits matching streams.cu
        rd_name = f"{src_prefix}hc_{role}_read.weight"
        wr_name = f"{src_prefix}hc_{role}_write.weight"
        mx_name = f"{src_prefix}hc_{role}_mix.weight"
        items.append((f"{dst_prefix}{role}_read", TYPE_F32, [3],
                      lambda s=rd_name: _logit_f32(src.read_f32(s)).tobytes(), "hc_logit"))
        items.append((f"{dst_prefix}{role}_write", TYPE_F32, [3],
                      lambda s=wr_name: _logit_f32(src.read_f32(s) * 0.5).tobytes(), "hc_logit"))

        def make_retain(s=mx_name):
            diag = src.read_f32(s).reshape(3, 3).diagonal()
            # ret = 1 - max_forget * sigmoid(-retain)  =>  retain = -logit((1 - ret) / max_forget)
            return (-_logit_f32((1.0 - diag) / MAX_FORGET)).tobytes()

        items.append((f"{dst_prefix}{role}_retain", TYPE_F32, [3], make_retain, "hc_logit"))

    # Global tensors
    add_raw("token_embd", "token_embd.weight")
    add_raw("output", "output.weight")
    add_raw("output_norm", "output_norm.weight")
    items.append(("readout", TYPE_F32, [3],
                  lambda: _logit_f32(src.read_f32("hc_head_read.weight")).tobytes(), "hc_logit"))

    for entry in mixers:
        p = f"blk.{entry['mixer']}."
        b = f"blk.{entry['layer']}."
        add_raw(b + "attn_norm", p + "attn_norm.weight")
        add_port(b, p, "attn")

        if entry["kind"] == "gdp":
            add_raw(b + "gdp_q", p + "attn_q.weight")
            add_reordered(b + "gdp_k", p + "attn_k.weight", k_cols, k_perm)
            add_reordered(b + "gdp_v", p + "attn_v.weight", v_cols, v_perm)
            add_raw(b + "gdp_gate", p + "attn_gate.weight")
            add_raw(b + "gdp_out", p + "attn_output.weight")

            def make_ab(sp=p):
                beta_raw = _reorder_rows_bytes(src.read_raw(sp + "ssm_beta.weight"), gdp_heads * gdp_n, beta_perm)
                return src.read_raw(sp + "ssm_alpha.weight") + beta_raw

            items.append((b + "gdp_ab", TYPE_BF16, [n_embd, gdp_heads * (1 + gdp_n)], make_ab, "concat_bf16"))

            def make_conv(sp=p):
                raw = src.read_raw(sp + "ssm_conv1d.weight")
                conv_t = src.info(sp + "ssm_conv1d.weight")
                conv_k = int(conv_t.shape[0])
                cc = q_cols + k_cols + v_cols
                arr = np.frombuffer(raw, dtype="<f4").reshape(cc, conv_k)
                q_part = arr[:q_cols]
                k_part = arr[q_cols:q_cols + k_cols][k_perm]
                v_part = arr[q_cols + k_cols:][v_perm]
                return np.ascontiguousarray(np.concatenate([q_part, k_part, v_part], axis=0)).tobytes()

            conv_k = int(src.info(p + "ssm_conv1d.weight").shape[0])
            items.append((b + "gdp_conv", TYPE_F32, [conv_k, q_cols + k_cols + v_cols], make_conv, "conv_reorder"))

            def make_a_log(sp=p):
                a = src.read_f32(sp + "ssm_a.weight").astype(np.float64)
                return np.log(np.maximum(-a, 1e-30)).astype("<f4").tobytes()

            items.append((b + "gdp_a_log", TYPE_F32, [gdp_heads], make_a_log, "a_log"))
            add_raw(b + "gdp_dt_bias", p + "ssm_dt.bias")
            add_raw(b + "gdp_norm", p + "ssm_norm.weight")
        else:
            # SDSA
            add_raw(b + "attn_q", p + "attn_q.weight")
            add_raw(b + "attn_k", p + "attn_k.weight")
            add_raw(b + "attn_v", p + "attn_v.weight")
            add_raw(b + "attn_out", p + "attn_output.weight")
            add_raw(b + "idx_q", p + "indexer.attn_q_b.weight")
            padded_kw = (idx_dim + idx_heads + 15) // 16 * 16

            def make_idx_kw(sp=p, pk=padded_kw):
                k_raw = src.read_raw(sp + "indexer.attn_k.weight")
                w_bf16 = _f32_to_bf16_bytes(src.read_f32(sp + "indexer.proj.weight"))
                pad_bytes = bytes(2 * n_embd * (pk - idx_dim - idx_heads))
                return k_raw + w_bf16 + pad_bytes

            items.append((b + "idx_kw", TYPE_BF16, [n_embd, padded_kw], make_idx_kw, "idx_kw"))
            add_raw(b + "idx_q_norm", p + "indexer.q_norm.weight")
            add_raw(b + "idx_q_norm_b", p + "indexer.q_norm.bias")
            add_raw(b + "idx_k_norm", p + "indexer.k_norm.weight")
            add_raw(b + "idx_k_norm_b", p + "indexer.k_norm.bias")

        if entry["moe"] >= 0:
            add_raw(b + "ffn_norm", p + "ffn_norm.weight")
            add_port(b, p, "ffn")
            items.append((b + "moe_read", TYPE_F32, [3],
                          lambda s=p + "hc_moe_read.weight": _logit_f32(src.read_f32(s)).tobytes(), "hc_logit"))
            add_raw(b + "moe_norm", p + "ffn_pre_exp_norm.weight")

            def make_router(s=p + "ffn_gate_inp.weight"):
                return _f32_to_bf16_bytes(src.read_f32(s))

            rt_shape = list(src.info(p + "ffn_gate_inp.weight").shape)
            items.append((b + "moe_router", TYPE_BF16, rt_shape, make_router, "f32_to_bf16"))
            add_raw(b + "moe_router_bias", p + "exp_probs_b.bias")

            for dst_lat, src_lat in (("moe_lat_down", "ffn_latent_down.weight"),
                                     ("moe_lat_up", "ffn_latent_up.weight")):
                lt = src.info(p + src_lat)
                if lt.type_name == "BF16":
                    add_raw(b + dst_lat, p + src_lat)
                elif lt.type_name == "Q8_0":
                    items.append((b + dst_lat, TYPE_BF16, list(lt.shape),
                                  lambda s=p + src_lat, sh=list(lt.shape): _q8_0_to_bf16_bytes(src.read_raw(s), sh),
                                  "q8_0_to_bf16"))
                else:
                    raise S.ConvertError(f"{p + src_lat}: unsupported type {lt.type_name} (expected BF16 or Q8_0)")

            add_raw(b + "moe_lat_norm", p + "ffn_routed_norm.weight")
            add_raw(b + "shexp_up", p + "ffn_up_shexp.weight")
            add_raw(b + "shexp_down", p + "ffn_down_shexp.weight")

        if entry["mlp_layer"] >= 0:
            mb = f"blk.{entry['mlp_layer']}."
            add_raw(mb + "ffn_norm", p + "ffn_norm.weight")
            add_port(mb, p, "ffn")
            add_raw(mb + "ffn_up", p + "ffn_up.weight")
            add_raw(mb + "ffn_down", p + "ffn_down.weight")

    return items


def _dequant_to_bf16_bytes(src: _SourceMap, name: str) -> bytes:
    """Read a BF16, F32, or Q8_0 tensor and return BF16 raw little-endian bytes."""
    t = src.info(name)
    raw = src.read_raw(name)
    if t.type_name == "BF16":
        return raw
    if t.type_name == "F32":
        return _f32_to_bf16_bytes(np.frombuffer(raw, dtype="<f4"))
    if t.type_name == "Q8_0":
        return _q8_0_to_bf16_bytes(raw, list(t.shape))
    raise S.ConvertError(f"{name}: unsupported type {t.type_name} for BF16 conversion (expected BF16, F32, or Q8_0)")


def _plan_mtp_tensors(mtp: _SourceMap, n_embd: int, idx_heads: int, idx_dim: int) -> tuple[list, dict]:
    """Plan mtp.* tensors from a nemochonk MTP GGUF (single nextn block, e.g. blk.40.*)."""
    nextn_blocks = sorted({int(name.split(".")[1]) for name in mtp.tensors
                           if name.startswith("blk.") and ".nextn.eh_proj.weight" in name})
    if len(nextn_blocks) != 1:
        raise S.ConvertError(f"MTP GGUF: expected 1 nextn block, found {nextn_blocks}")
    mb = nextn_blocks[0]
    p = f"blk.{mb}."
    b = "mtp."
    items = []

    def add_raw(dst: str, src_name: str, how: str = "mtp_raw"):
        t = mtp.info(src_name)
        items.append((dst, t.type_id, list(t.shape), lambda s=src_name: mtp.read_raw(s), how))

    def add_bf16(dst: str, src_name: str, how: str = "mtp_to_bf16"):
        t = mtp.info(src_name)
        items.append((dst, TYPE_BF16, list(t.shape), lambda s=src_name: _dequant_to_bf16_bytes(mtp, s), how))

    add_raw(b + "enorm", p + "nextn.enorm.weight")
    add_raw(b + "hnorm", p + "nextn.hnorm.weight")
    add_raw(b + "norm", p + "nextn.shared_head_norm.weight")
    add_raw(b + "eh_proj", p + "nextn.eh_proj.weight")
    add_raw(b + "attn_norm", p + "attn_norm.weight")
    add_raw(b + "attn_q", p + "attn_q.weight")
    add_raw(b + "attn_k", p + "attn_k.weight")
    add_raw(b + "attn_v", p + "attn_v.weight")
    add_raw(b + "attn_out", p + "attn_output.weight")
    add_raw(b + "idx_q", p + "indexer.attn_q_b.weight")
    padded_kw = (idx_dim + idx_heads + 15) // 16 * 16

    def make_idx_kw(sp=p, pk=padded_kw):
        k_bf16 = _dequant_to_bf16_bytes(mtp, sp + "indexer.attn_k.weight")
        w_bf16 = _f32_to_bf16_bytes(mtp.read_f32(sp + "indexer.proj.weight"))
        pad_bytes = bytes(2 * n_embd * (pk - idx_dim - idx_heads))
        return k_bf16 + w_bf16 + pad_bytes

    items.append((b + "idx_kw", TYPE_BF16, [n_embd, padded_kw], make_idx_kw, "mtp_idx_kw"))
    add_raw(b + "idx_q_norm", p + "indexer.q_norm.weight")
    add_raw(b + "idx_q_norm_b", p + "indexer.q_norm.bias")
    add_raw(b + "idx_k_norm", p + "indexer.k_norm.weight")
    add_raw(b + "idx_k_norm_b", p + "indexer.k_norm.bias")
    add_raw(b + "ffn_norm", p + "ffn_norm.weight")
    add_raw(b + "moe_norm", p + "ffn_pre_exp_norm.weight")
    add_bf16(b + "moe_router", p + "ffn_gate_inp.weight", "f32_to_bf16")
    add_raw(b + "moe_router_bias", p + "exp_probs_b.bias")
    add_bf16(b + "moe_lat_down", p + "ffn_latent_down.weight")
    add_raw(b + "moe_lat_norm", p + "ffn_routed_norm.weight")
    add_bf16(b + "moe_lat_up", p + "ffn_latent_up.weight")
    add_raw(b + "shexp_up", p + "ffn_up_shexp.weight")
    add_raw(b + "shexp_down", p + "ffn_down_shexp.weight")
    return items, {"blk": mb, "kv": {"mistral5.nextn_predict_layers": 1, "mistral5.nextn_depth": 3}}


def _plan_vision_tensors(vis: _SourceMap, n_embd: int) -> tuple[list, dict]:
    """Plan v.* tensors from a Pixtral mmproj GGUF (Q8_0/F32 -> BF16/F32 matching checkpoint_mistral5.py)."""
    vm = vis.meta
    if vm.get("clip.projector_type") != "pixtral":
        raise S.ConvertError(f"mmproj: expected projector_type 'pixtral', got {vm.get('clip.projector_type')!r}")
    v_layers = int(vm["clip.vision.block_count"])
    W = int(vm["clip.vision.embedding_length"])
    F = int(vm["clip.vision.feed_forward_length"])
    ps = int(vm["clip.vision.patch_size"])
    merge = int(vm["clip.vision.spatial_merge_size"])
    items = []

    def add_raw_f32(dst: str, src_name: str):
        t = vis.info(src_name)
        items.append((dst, TYPE_F32, list(t.shape), lambda s=src_name: vis.read_raw(s), "vision_f32"))

    def add_bf16(dst: str, src_name: str, shape: list[int]):
        items.append((dst, TYPE_BF16, shape, lambda s=src_name: _dequant_to_bf16_bytes(vis, s), "vision_bf16"))

    def add_bf16_cat(dst: str, src_names: list[str], shape: list[int]):
        items.append((dst, TYPE_BF16, shape,
                      lambda ss=src_names: b"".join(_dequant_to_bf16_bytes(vis, s) for s in ss), "vision_bf16_cat"))

    add_bf16("v.patch_embd", "v.patch_embd.weight", [ps, ps, 3, W])
    add_raw_f32("v.ln_pre", "v.pre_ln.weight")
    for l in range(v_layers):
        p = f"v.blk.{l}."
        b = f"v.blk.{l}."
        add_raw_f32(b + "attn_norm", p + "ln1.weight")
        add_raw_f32(b + "ffn_norm", p + "ln2.weight")
        add_bf16_cat(b + "attn_qkv", [p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"], [W, 3 * W])
        add_bf16(b + "attn_out", p + "attn_out.weight", [W, W])
        add_bf16_cat(b + "ffn_gate_up", [p + "ffn_gate.weight", p + "ffn_up.weight"], [W, 2 * F])
        add_bf16(b + "ffn_down", p + "ffn_down.weight", [F, W])
    add_raw_f32("v.pre_proj_norm", "mm.input_norm.weight")
    add_bf16("v.merger", "mm.patch_merger.weight", [W * merge * merge, W])
    add_bf16("v.adapter_in", "mm.1.weight", [W, n_embd])
    add_bf16("v.adapter_out", "mm.2.weight", [n_embd, n_embd])

    v_kv = {
        "mistral5.vision.block_count": v_layers,
        "mistral5.vision.embedding_length": W,
        "mistral5.vision.feed_forward_length": F,
        "mistral5.vision.head_count": int(vm["clip.vision.attention.head_count"]),
        "mistral5.vision.patch_size": ps,
        "mistral5.vision.image_size": int(vm["clip.vision.image_size"]),
        "mistral5.vision.spatial_merge_size": merge,
        "mistral5.vision.rope.freq_base": float(vm["clip.rope.freq_base"]),
        "mistral5.vision.image_token_id": 10,
        "mistral5.vision.image_break_token_id": 12,
        "mistral5.vision.image_end_token_id": 13,
    }
    return items, v_kv


def build(a, Job, source_paths, export_tokenizer, fingerprint, die):
    t0 = time.monotonic()
    if not a.out:
        die("--out is required")
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} already exists (use --force to overwrite)")
    paths = [pathlib.Path(p) for p in source_paths(a.gguf)]
    src = _SourceMap(paths)
    m = src.meta
    block_count = int(m["nemochonk.block_count"])
    pattern, mixers = _reconstruct_pattern(src, block_count)
    n_embd = int(m["nemochonk.embedding_length"])
    n_vocab = int(m["nemochonk.vocab_size"])
    gdp_heads = int(m["nemochonk.ssm.group_count"])
    idx_heads = int(m["nemochonk.attention.indexer.head_count"])
    idx_dim = int(m["nemochonk.attention.indexer.key_length"])
    n_expert = int(m["nemochonk.expert_count"])

    ff_list = m["nemochonk.feed_forward_length"]
    n_ff = next(int(x) for x in ff_list if int(x) > 0)
    ffe_list = m["nemochonk.expert_feed_forward_length"]
    n_ff_exp = next(int(x) for x in ffe_list if int(x) > 0)
    # Derive GDP Householder count from blk.0.attn_k.weight shape [n_embd, heads * n * GDP_K]
    k0_shape = src.info("blk.0.attn_k.weight").shape
    gdp_n = int(k0_shape[1]) // (gdp_heads * GDP_K)
    if gdp_heads * gdp_n * GDP_K != int(k0_shape[1]):
        die(f"unexpected GDP attn_k shape {k0_shape} for heads={gdp_heads}, K={GDP_K}")

    kv = _gguf_kv(src, pattern, gdp_n, n_ff, n_ff_exp)
    plan = _plan_gguf_tensors(src, mixers, gdp_heads, gdp_n, n_embd, n_vocab, idx_heads, idx_dim)

    mtp_src = None
    mtp_blk = None
    if getattr(a, "mtp_gguf", None):
        mtp_path = pathlib.Path(a.mtp_gguf)
        if not mtp_path.is_file():
            die(f"missing --mtp-gguf: {mtp_path}")
        mtp_src = _SourceMap([mtp_path])
        mtp_items, mtp_info = _plan_mtp_tensors(mtp_src, n_embd, idx_heads, idx_dim)
        plan.extend(mtp_items)
        kv.update(mtp_info["kv"])
        mtp_blk = mtp_info["blk"]
        paths.append(mtp_path)
        print(f"  mtp: blk.{mtp_blk} from {mtp_path.name} ({len(mtp_items)} tensors)")

    if a.mmproj and not a.no_vision:
        vis_path = pathlib.Path(a.mmproj)
        if not vis_path.is_file():
            die(f"missing --mmproj: {vis_path}")
        vis_src = _SourceMap([vis_path])
        vis_items, vis_kv = _plan_vision_tensors(vis_src, n_embd)
        plan.extend(vis_items)
        kv.update(vis_kv)
        paths.append(vis_path)
        print(f"  vision: pixtral from {vis_path.name} ({len(vis_items)} tensors)")

    name = a.name or m.get("general.name") or out.stem
    print(f"nemochonk GGUF -> mistral5 pack: {name}")
    print(f"  pattern ({len(pattern)}): {pattern}")
    print(f"  gdp: heads={gdp_heads} n={gdp_n}  n_ff={n_ff}  n_ff_exp={n_ff_exp}  n_expert={n_expert}")
    print(f"  gguf tensors planned: {len(plan)}")

    # Compute experts.layout (28 MoE layers + optional MTP layer 28)
    moe_entries = [e for e in mixers if e["moe"] >= 0]
    exp_layers = []
    exp_off = 0
    for e in moe_entries:
        p = f"blk.{e['mixer']}."
        tu = src.info(p + "ffn_up_exps.weight")
        td = src.info(p + "ffn_down_exps.weight")
        up_exp_bytes = tu.expected_bytes() // n_expert
        dn_exp_bytes = td.expected_bytes() // n_expert
        if up_exp_bytes * n_expert != tu.expected_bytes() or dn_exp_bytes * n_expert != td.expected_bytes():
            die(f"{p}: expert tensor bytes not divisible by n_expert={n_expert}")
        blob_bytes = up_exp_bytes + dn_exp_bytes
        exp_layers.append((src, e["moe"], e["mixer"], tu.ggml_type if hasattr(tu, "ggml_type") else tu.type_id,
                           td.type_id, tu.type_name, td.type_name, exp_off, blob_bytes, up_exp_bytes, dn_exp_bytes))
        exp_off += blob_bytes * n_expert
    if mtp_src is not None:
        p = f"blk.{mtp_blk}."
        tu = mtp_src.info(p + "ffn_up_exps.weight")
        td = mtp_src.info(p + "ffn_down_exps.weight")
        up_exp_bytes = tu.expected_bytes() // n_expert
        dn_exp_bytes = td.expected_bytes() // n_expert
        if up_exp_bytes * n_expert != tu.expected_bytes() or dn_exp_bytes * n_expert != td.expected_bytes():
            die(f"mtp {p}: expert tensor bytes not divisible by n_expert={n_expert}")
        blob_bytes = up_exp_bytes + dn_exp_bytes
        exp_layers.append((mtp_src, len(moe_entries), mtp_blk, tu.type_id, td.type_id,
                           tu.type_name, td.type_name, exp_off, blob_bytes, up_exp_bytes, dn_exp_bytes))
        exp_off += blob_bytes * n_expert

    layout_lines = [
        f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {exp_off}; "
        f"blob [up | down], no gate)\n"
    ]
    for _, li, _, gu_t, dn_t, _, _, off, bb, _, _ in exp_layers:
        layout_lines.append(f"{li} {gu_t} {dn_t} {off} {bb}\n")
    layout_bytes = "".join(layout_lines).encode("utf-8")

    # Export tokenizer (prefer tekken.json beside the GGUF if available, else extract from GGUF)
    with tempfile.TemporaryDirectory() as td:
        tok_root = pathlib.Path(td)
        tok_dir = tok_root / "tokenizer"
        tekken_cand = paths[0].parent / "tokenizer" / "tekken.json"
        if tekken_cand.is_file():
            import checkpoint_mistral5 as M5
            import tokenizer as T
            tk_kv = M5.tokenizer_kv(type("_TkDir", (), {"dir": tekken_cand.parent})())
            T.extract_metadata(tk_kv, tok_root)
            ct = paths[0].parent / "tokenizer" / "chat_template.jinja"
            if ct.is_file():
                (tok_dir / "chat_template.jinja").write_bytes(ct.read_bytes())
            print(f"  tokenizer: tekken from {tekken_cand}")
        else:
            export_tokenizer(str(paths[0]), tok_root)
        tok_files = sorted(p for p in tok_dir.iterdir() if p.is_file())

        partial, mw = S.stage_pack(out)
        try:
            job = Job(mw)
            job.bytes("experts.layout", layout_bytes)
            for p in tok_files:
                job.file(f"tokenizer/{p.name}", p)

            # 1. experts section: [up(e) | down(e)] per expert, byte-for-byte
            print(f"  writing experts section: {exp_off / (1 << 30):.2f} GiB across {len(exp_layers)} layers")

            def expert_chunks():
                for esrc, li, mi, gu_t, dn_t, gu_n, dn_n, off, bb, ub, db in exp_layers:
                    p = f"blk.{mi}."
                    up_raw = esrc.read_raw(p + "ffn_up_exps.weight")
                    dn_raw = esrc.read_raw(p + "ffn_down_exps.weight")
                    up_mv = memoryview(up_raw)
                    dn_mv = memoryview(dn_raw)
                    for ex in range(n_expert):
                        yield up_mv[ex * ub:(ex + 1) * ub]
                        yield dn_mv[ex * db:(ex + 1) * db]
                    tag = " [mtp]" if esrc is not src else ""
                    print(f"    layer {li:2d} (blk.{mi:2d}){tag}: {gu_n:8s}/{dn_n:8s}  {(bb * n_expert) / (1 << 20):6.1f} MiB")

            job.chunks("experts", expert_chunks(), exp_off)

            # 2. gguf section (pre-compute tensor offsets, then stream chunks)
            tensors_meta = {}
            gguf_total = 0
            for tname, tid, shape, fn, how in plan:
                pad = _pad_to(gguf_total, TENSOR_ALIGN) - gguf_total
                gguf_total += pad
                # Measure bytes without keeping all data in RAM
                if tname.endswith("gdp_ab"):
                    nbytes = n_embd * gdp_heads * (1 + gdp_n) * 2
                elif tname.endswith("gdp_conv"):
                    nbytes = shape[0] * shape[1] * 4
                elif tname.endswith("gdp_a_log"):
                    nbytes = gdp_heads * 4
                elif tname.endswith("idx_kw"):
                    nbytes = n_embd * shape[1] * 2
                elif tname.endswith(("moe_router", "moe_lat_down", "moe_lat_up")) or tname.startswith("v.") and tid == TYPE_BF16:
                    nbytes = math.prod(shape) * 2
                elif tname.endswith(("_read", "_write", "_retain")) or tname == "readout":
                    nbytes = 3 * 4
                elif tname.startswith("mtp.") or tname.startswith("v."):
                    nbytes = len(fn())
                else:
                    # Raw or row-reordered tensor: size matches exact GGUF tensor size
                    src_name = {
                        "token_embd": "token_embd.weight",
                        "output": "output.weight",
                        "output_norm": "output_norm.weight",
                    }.get(tname)
                    if src_name is not None:
                        nbytes = src.info(src_name).expected_bytes()
                    else:
                        nbytes = len(fn())
                tensors_meta[tname] = {
                    "type_id": int(tid),
                    "shape": [int(d) for d in shape],
                    "offset": gguf_total,
                    "bytes": nbytes,
                    "how": how,
                }
                gguf_total += nbytes

            print(f"  writing gguf section ({len(plan)} tensors, {gguf_total / (1 << 30):.2f} GiB)")

            def gguf_chunks():
                pos = 0
                for tname, tid, shape, fn, how in plan:
                    pad = _pad_to(pos, TENSOR_ALIGN) - pos
                    if pad:
                        yield bytes(pad)
                        pos += pad
                    data = fn()
                    want = tensors_meta[tname]["bytes"]
                    if len(data) != want:
                        raise S.ConvertError(f"{tname}: produced {len(data)} bytes, expected {want}")
                    yield data
                    pos += len(data)

            job.chunks("gguf", gguf_chunks(), gguf_total)

            meta = {
                "format": "basalt",
                "version": 2,
                "name": name,
                "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [fingerprint(p) for p in paths],
                "gguf_kv": kv,
                "tensors": tensors_meta,
                "license": {
                    "name": str(m.get("general.license.name", "mistral-5-ecosystem-open-weight-license")),
                    "spdx": str(m.get("general.license", "other")),
                },
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            mw.close()
        except BaseException:
            try:
                mw.f.close()
            finally:
                partial.unlink(missing_ok=True)
            raise

        S.publish_pack(partial, out, a.force)

    dt = time.monotonic() - t0
    print(f"done in {dt:.1f}s -> {out} ({out.stat().st_size / (1 << 30):.2f} GiB)")
