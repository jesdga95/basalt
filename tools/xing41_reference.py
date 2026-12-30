"""Exact FP32 NumPy reference for Xing4.1-Flash matching XingChen-AGI/Xing4.1-Flash/modeling_xing4_1_flash.py.

Used to produce golden prefill + autoregressive decode logits and per-layer hidden states for
parity verification against Basalt's CUDA xing41 implementation.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct

import numpy as np


def _load_checkpoint(ck_dir: pathlib.Path) -> tuple[dict, dict[str, np.ndarray]]:
    cfg = json.loads((ck_dir / "config.json").read_text(encoding="utf-8"))
    wm = json.loads((ck_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shards: dict[str, list[str]] = {}
    for k, s in wm.items():
        shards.setdefault(s, []).append(k)
    weights: dict[str, np.ndarray] = {}
    for sname, keys in shards.items():
        p = ck_dir / sname
        with open(p, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            base = 8 + hlen
            for k in keys:
                info = hdr[k]
                off0, off1 = info["data_offsets"]
                f.seek(base + off0)
                raw = f.read(off1 - off0)
                shape = tuple(int(d) for d in info["shape"])
                dt = info["dtype"]
                if dt == "F32":
                    arr = np.frombuffer(raw, "<f4").reshape(shape).copy()
                elif dt == "BF16":
                    u16 = np.frombuffer(raw, "<u2")
                    arr = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape)
                else:
                    raise ValueError(f"unsupported dtype {dt} for {k}")
                weights[k] = arr
    return cfg, weights


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    v = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float64)
    return (x * (1.0 / np.sqrt(v + eps))).astype(np.float32) * w


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    mean = np.mean(x64, axis=-1, keepdims=True)
    var = np.mean((x64 - mean) ** 2, axis=-1, keepdims=True)
    y = (x64 - mean) / np.sqrt(var + eps)
    return (y * w.astype(np.float64) + b.astype(np.float64)).astype(np.float32)


def yarn_inv_freq(cfg: dict) -> tuple[np.ndarray, float]:
    dim = int(cfg["qk_rope_head_dim"])
    base = float(cfg["rope_theta"])
    rs = cfg.get("rope_scaling") or {}
    factor = float(rs.get("factor", 1.0))
    orig = float(rs.get("original_max_position_embeddings", cfg["max_position_embeddings"]))
    beta_fast = float(rs.get("beta_fast", 32.0))
    beta_slow = float(rs.get("beta_slow", 1.0))
    mscale = float(rs.get("mscale", 1.0))
    mscale_all = float(rs.get("mscale_all_dim", 1.0))

    pos_freqs = base ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    inv_extrap = 1.0 / pos_freqs
    inv_interp = 1.0 / (factor * pos_freqs)

    def find_corr_dim(n_rot: float) -> float:
        return (dim * math.log(orig / (n_rot * 2.0 * math.pi))) / (2.0 * math.log(base))

    low = max(math.floor(find_corr_dim(beta_fast)), 0)
    high = min(math.ceil(find_corr_dim(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    ramp = np.clip((np.arange(dim // 2, dtype=np.float64) - low) / (high - low), 0.0, 1.0)
    inv_freq = inv_interp * ramp + inv_extrap * (1.0 - ramp)

    def get_mscale(s: float, m: float) -> float:
        return 1.0 if s <= 1.0 else (0.1 * m * math.log(s) + 1.0)

    attn_scale_rope = get_mscale(factor, mscale) / get_mscale(factor, mscale_all) if (mscale and mscale_all) else 1.0
    return inv_freq.astype(np.float64), attn_scale_rope


def rope_cos_sin(inv_freq: np.ndarray, attn_scale: float, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    freqs = positions[:, None].astype(np.float64) * inv_freq[None, :]  # [S, D/2]
    emb = np.concatenate([freqs, freqs], axis=-1)  # [S, D]
    return (np.cos(emb) * attn_scale).astype(np.float32), (np.sin(emb) * attn_scale).astype(np.float32)


def apply_rope_interleave(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    # x: [S, H, D], cos/sin: [S, D]
    c = cos[:, None, : cos.shape[-1] // 2]
    s = sin[:, None, : sin.shape[-1] // 2]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def apply_rope_neox(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    # x: [S, H, D], cos/sin: [S, D]
    half = x.shape[-1] // 2
    rot = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos[:, None, :] + rot * sin[:, None, :]


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x.astype(np.float64))).astype(np.float32)


def run_reference(ck_dir: pathlib.Path, prompt_ids: list[int], n_decode: int = 4) -> dict:
    cfg, w = _load_checkpoint(ck_dir)
    n_layers = int(cfg["num_hidden_layers"])
    n_dense = int(cfg["first_k_dense_replace"])
    nh = int(cfg["num_attention_heads"])
    kvl = int(cfg["kv_lora_rank"])
    nope = int(cfg["qk_nope_head_dim"])
    rope = int(cfg["qk_rope_head_dim"])
    vd = int(cfg["v_head_dim"])
    ih = int(cfg["index_n_heads"])
    idim = int(cfg["index_head_dim"])
    topk = int(cfg["index_topk"])
    ne = int(cfg["n_routed_experts"])
    n_used = int(cfg["num_experts_per_tok"])
    r_scale = float(cfg["routed_scaling_factor"])
    rms_eps = float(cfg["rms_norm_eps"])
    idx_types = cfg["indexer_types"]

    inv_freq, rope_scale = yarn_inv_freq(cfg)
    rs = cfg.get("rope_scaling") or {}
    mscale_all = float(rs.get("mscale_all_dim", 1.0))
    factor = float(rs.get("factor", 1.0))
    mscale = 1.0 if factor <= 1.0 else (0.1 * mscale_all * math.log(factor) + 1.0)
    attn_scale = ((nope + rope) ** -0.5) * (mscale * mscale if mscale_all else 1.0)

    kv_cache_k: list[np.ndarray | None] = [None] * n_layers
    kv_cache_v: list[np.ndarray | None] = [None] * n_layers
    idx_cache_k: list[np.ndarray | None] = [None] * n_layers

    def step(token_ids: list[int], start_pos: int) -> tuple[np.ndarray, list[np.ndarray]]:
        S = len(token_ids)
        positions = np.arange(start_pos, start_pos + S, dtype=np.int64)
        cos, sin = rope_cos_sin(inv_freq, rope_scale, positions)
        h = w["model.embed_tokens.weight"][token_ids].astype(np.float32)  # [S, H]
        prev_topk: np.ndarray | None = None
        layer_outs: list[np.ndarray] = []

        for l in range(n_layers):
            p = f"model.layers.{l}"
            res = h
            xn = rms_norm(h, w[f"{p}.input_layernorm.weight"], rms_eps)

            # MLA projections
            q_resid = rms_norm(xn @ w[f"{p}.self_attn.q_a_proj.weight"].T, w[f"{p}.self_attn.q_a_layernorm.weight"], 1e-6)
            q = (q_resid @ w[f"{p}.self_attn.q_b_proj.weight"].T).reshape(S, nh, nope + rope)
            q_nope, q_rot = q[..., :nope], q[..., nope:]

            kv_a = xn @ w[f"{p}.self_attn.kv_a_proj_with_mqa.weight"].T
            kv_lat = rms_norm(kv_a[:, :kvl], w[f"{p}.self_attn.kv_a_layernorm.weight"], 1e-6)
            k_rot = kv_a[:, kvl:].reshape(S, 1, rope)

            q_rot = apply_rope_interleave(q_rot, cos, sin)
            k_rot = apply_rope_interleave(k_rot, cos, sin)
            q_full = np.concatenate([q_nope, q_rot], axis=-1)  # [S, nh, nope+rope]

            kv_b = (kv_lat @ w[f"{p}.self_attn.kv_b_proj.weight"].T).reshape(S, nh, nope + vd)
            k_nope, v_cur = kv_b[..., :nope], kv_b[..., nope:]
            k_cur = np.concatenate([k_nope, np.broadcast_to(k_rot, (S, nh, rope))], axis=-1)

            if kv_cache_k[l] is None:
                kv_cache_k[l], kv_cache_v[l] = k_cur, v_cur
            else:
                kv_cache_k[l] = np.concatenate([kv_cache_k[l], k_cur], axis=0)
                kv_cache_v[l] = np.concatenate([kv_cache_v[l], v_cur], axis=0)
            K_all, V_all = kv_cache_k[l], kv_cache_v[l]
            T_kv = K_all.shape[0]

            # DSA Indexer or IndexShare
            if idx_types[l] == "full":
                iq = (q_resid @ w[f"{p}.self_attn.indexer.wq_b.weight"].T).reshape(S, ih, idim)
                iq_rot = apply_rope_neox(iq[..., :rope], cos, sin)
                iq = np.concatenate([iq_rot, iq[..., rope:]], axis=-1)

                ik = layer_norm(
                    xn @ w[f"{p}.self_attn.indexer.wk.weight"].T,
                    w[f"{p}.self_attn.indexer.k_norm.weight"],
                    w[f"{p}.self_attn.indexer.k_norm.bias"],
                    1e-6,
                ).reshape(S, 1, idim)
                ik_rot = apply_rope_neox(ik[..., :rope], cos, sin)
                ik = np.concatenate([ik_rot, ik[..., rope:]], axis=-1)[:, 0, :]  # [S, idim]

                idx_cache_k[l] = ik if idx_cache_k[l] is None else np.concatenate([idx_cache_k[l], ik], axis=0)
                IK_all = idx_cache_k[l]  # [T_kv, idim]

                dots = np.einsum("shd,td->sht", iq.astype(np.float64), IK_all.astype(np.float64)) * (idim ** -0.5)
                dots = np.maximum(dots, 0.0)
                iw = (xn @ w[f"{p}.self_attn.indexer.weights_proj.weight"].T).astype(np.float64) * (ih ** -0.5)
                idx_scores = np.einsum("sh,sht->st", iw, dots)  # [S, T_kv]
                key_pos = np.arange(T_kv)[None, :]
                idx_scores = np.where(key_pos > positions[:, None], -np.inf, idx_scores)
                k_sel = min(topk, T_kv)
                sel = np.empty((S, k_sel), dtype=np.int32)
                for s_i in range(S):
                    # Stable descending sort so tie-breaking favors lower index
                    order = np.argsort(-idx_scores[s_i], kind="stable")[:k_sel]
                    sel[s_i] = order.astype(np.int32)
                prev_topk = sel
            else:
                assert prev_topk is not None
                sel = prev_topk

            # Sparse causal attention
            attn_out = np.zeros((S, nh, vd), dtype=np.float32)
            for s_i in range(S):
                valid = sel[s_i][sel[s_i] <= positions[s_i]]
                q_s = q_full[s_i].astype(np.float64)  # [nh, nope+rope]
                k_s = K_all[valid].astype(np.float64)  # [M, nh, nope+rope]
                v_s = V_all[valid].astype(np.float64)  # [M, nh, vd]
                sc = np.einsum("hd,mhd->hm", q_s, k_s) * attn_scale
                sc -= np.max(sc, axis=-1, keepdims=True)
                pr = np.exp(sc)
                pr /= np.sum(pr, axis=-1, keepdims=True)
                attn_out[s_i] = np.einsum("hm,mhd->hd", pr, v_s).astype(np.float32)

            h = res + (attn_out.reshape(S, nh * vd) @ w[f"{p}.self_attn.o_proj.weight"].T)

            # MLP / MoE
            res = h
            xn = rms_norm(h, w[f"{p}.post_attention_layernorm.weight"], rms_eps)
            if l < n_dense:
                g = xn @ w[f"{p}.mlp.gate_proj.weight"].T
                u = xn @ w[f"{p}.mlp.up_proj.weight"].T
                mlp_out = (silu(g) * u) @ w[f"{p}.mlp.down_proj.weight"].T
            else:
                logits_r = xn.astype(np.float64) @ w[f"{p}.mlp.gate.weight"].T.astype(np.float64)
                scores = 1.0 / (1.0 + np.exp(-logits_r))
                choice = scores + w[f"{p}.mlp.gate.e_score_correction_bias"].astype(np.float64)[None, :]
                mlp_out = np.zeros_like(xn, dtype=np.float32)
                for s_i in range(S):
                    ids = np.argsort(-choice[s_i], kind="stable")[:n_used]
                    wt = scores[s_i, ids]
                    wt = (wt / (np.sum(wt) + 1e-20)) * r_scale
                    acc = np.zeros((xn.shape[1],), dtype=np.float64)
                    for e_id, ew in zip(ids, wt):
                        ep = f"{p}.mlp.experts.{int(e_id)}"
                        eg = xn[s_i] @ w[f"{ep}.gate_proj.weight"].T
                        eu = xn[s_i] @ w[f"{ep}.up_proj.weight"].T
                        ed = (silu(eg) * eu) @ w[f"{ep}.down_proj.weight"].T
                        acc += float(ew) * ed.astype(np.float64)
                    mlp_out[s_i] = acc.astype(np.float32)
                sg = xn @ w[f"{p}.mlp.shared_experts.gate_proj.weight"].T
                su = xn @ w[f"{p}.mlp.shared_experts.up_proj.weight"].T
                mlp_out = mlp_out + (silu(sg) * su) @ w[f"{p}.mlp.shared_experts.down_proj.weight"].T
            h = res + mlp_out
            layer_outs.append(h.copy())

        h_final = rms_norm(h, w["model.norm.weight"], rms_eps)
        logits = h_final @ w["lm_head.weight"].T
        return logits, layer_outs

    prefill_logits, _ = step(prompt_ids, 0)
    next_tok = int(np.argmax(prefill_logits[-1]))
    decode_tokens = [next_tok]
    decode_logits = [prefill_logits[-1]]
    pos = len(prompt_ids)
    for _ in range(n_decode):
        lg, _ = step([next_tok], pos)
        pos += 1
        next_tok = int(np.argmax(lg[-1]))
        decode_tokens.append(next_tok)
        decode_logits.append(lg[-1])

    return {
        "prompt_ids": prompt_ids,
        "prefill_last_logits": prefill_logits[-1].astype(np.float32),
        "decode_tokens": decode_tokens,
        "decode_logits": np.stack(decode_logits, axis=0).astype(np.float32),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Xing4.1-Flash FP32 reference on a HF checkpoint")
    ap.add_argument("--checkpoint", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--prompt-len", type=int, default=24)
    ap.add_argument("--decode-steps", type=int, default=4)
    args = ap.parse_args()
    prompt_ids = [(i * 17 + 11) % 1000 for i in range(args.prompt_len)]
    res = run_reference(args.checkpoint, prompt_ids, args.decode_steps)
    np.savez(
        args.out,
        prompt_ids=np.array(res["prompt_ids"], dtype=np.int32),
        prefill_last_logits=res["prefill_last_logits"],
        decode_tokens=np.array(res["decode_tokens"], dtype=np.int32),
        decode_logits=res["decode_logits"],
    )
    print(f"wrote {args.out}: greedy tokens={res['decode_tokens']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
