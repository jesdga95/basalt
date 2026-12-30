"""Generate a deterministic tiny Xing4.1-Flash HF safetensors checkpoint for converter and parity testing.

Uses the real MLA + DSA head dimensions (kv_lora=512, qk_nope=128, qk_rope=64, v_dim=128, idx_heads=64,
idx_dim=128) with compact hidden/layer/expert counts and IndexShare ["full","full","shared","shared","shared","full"]
plus a dummy layer 6 MTP shard to exercise every real kernel and converter path.
"""
from __future__ import annotations

import json
import pathlib
import struct

import numpy as np


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    r = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + r) >> np.uint32(16)).astype("<u2").tobytes()


def _write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    hdr: dict = {}
    blobs: list[bytes] = []
    off = 0
    for name in sorted(tensors.keys()):
        dt, arr = tensors[name]
        if dt == "F32":
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif dt == "BF16":
            raw = _f32_to_bf16_bytes(arr)
        else:
            raise ValueError(dt)
        hdr[name] = {"dtype": dt, "shape": [int(d) for d in arr.shape], "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hbytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hbytes) % 8)) % 8
    hbytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for b in blobs:
            f.write(b)


def build_tiny_checkpoint(out_dir: pathlib.Path, seed: int = 41) -> dict:
    """Create a 6-layer (+1 MTP) sharded Xing4.1-Flash checkpoint in `out_dir` and return its config."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    cfg = {
        "architectures": ["Xing4_1FlashForCausalLM"],
        "model_type": "xing4_1_flash",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "first_k_dense_replace": 1,
        "hidden_act": "silu",
        "hidden_size": 256,
        "intermediate_size": 512,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 6,
        "num_nextn_predict_layers": 1,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "q_lora_rank": 256,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "index_n_heads": 64,
        "index_head_dim": 128,
        "index_topk": 16,
        "indexer_types": ["full", "full", "shared", "shared", "shared", "full"],
        "n_routed_experts": 16,
        "n_shared_experts": 1,
        "num_experts_per_tok": 4,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "rms_norm_eps": 1e-5,
        "rope_theta": 100000.0,
        "rope_scaling": {
            "type": "yarn",
            "factor": 32.0,
            "original_max_position_embeddings": 32768,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
        "max_position_embeddings": 4096,
        "tie_word_embeddings": False,
        "vocab_size": 1024,
        "dtype": "bfloat16",
        "use_cache": True,
        "use_index_cache": True,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out_dir / "generation_config.json").write_text(json.dumps({
        "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2,
        "temperature": 0.8, "top_p": 0.95, "repetition_penalty": 1.05,
    }, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text("---\nlicense: apache-2.0\n---\n# Tiny Xing4.1-Flash\n", encoding="utf-8")
    (out_dir / "chat_template.jinja").write_text(
        "{%- for m in messages -%}<_{{ m.role }}>{{ m.content }}{%- endfor -%}<_bot><think>\n", encoding="utf-8"
    )

    # Minimal valid BPE tokenizer matching Xing4.1-Flash's special tokens and byte-level vocab
    vocab = {
        "<_start>": 0, "<_end>": 1, "<_pad>": 2, "<_user>": 3, "<_bot>": 4,
        "<_system>": 5, "<_sep>": 6, "<_observation>": 7,
    }
    for i in range(8, 264):
        vocab[chr(0x100 + i)] = i
    for i in range(264, 1018):
        vocab[f"tok{i}"] = i
    extras = [
        (1018, "<think>", False), (1019, "</think>", False),
        (1020, "<tool_call>", False), (1021, "</tool_call>", False),
        (1022, "<tool_response>", False), (1023, "</tool_response>", False),
    ]
    added_tokens = [
        {"id": i, "content": s, "special": True}
        for s, i in list(vocab.items())[:8]
    ]
    for tid, content, spec in extras:
        vocab[content] = tid
        added_tokens.append({"id": tid, "content": content, "special": spec})
    (out_dir / "tokenizer.json").write_text(json.dumps({
        "version": "1.0",
        "added_tokens": added_tokens,
        "model": {"type": "BPE", "ignore_merges": False, "vocab": vocab, "merges": []},
    }), encoding="utf-8")
    (out_dir / "tokenizer_config.json").write_text(json.dumps({
        "add_bos_token": False,
        "bos_token": {"content": "<_start>"},
        "eos_token": {"content": "<_end>"},
        "pad_token": {"content": "<_pad>"},
    }, indent=2), encoding="utf-8")

    def rand_w(shape, scale=0.04):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def rand_norm(dim):
        return (1.0 + rng.standard_normal((dim,)) * 0.05).astype(np.float32)

    H = cfg["hidden_size"]
    V = cfg["vocab_size"]
    NH = cfg["num_attention_heads"]
    QL = cfg["q_lora_rank"]
    KVL = cfg["kv_lora_rank"]
    NOPE = cfg["qk_nope_head_dim"]
    ROPE = cfg["qk_rope_head_dim"]
    VD = cfg["v_head_dim"]
    IH = cfg["index_n_heads"]
    ID = cfg["index_head_dim"]
    FF = cfg["intermediate_size"]
    MFF = cfg["moe_intermediate_size"]
    NE = cfg["n_routed_experts"]
    n_layers = cfg["num_hidden_layers"]
    n_shards = n_layers + 1  # L0..L5 + dummy L6 MTP

    weight_map: dict[str, str] = {}
    for l in range(n_shards):
        sname = f"model-{l + 1:05d}-of-{n_shards:05d}.safetensors"
        t: dict[str, tuple[str, np.ndarray]] = {}
        if l == 0:
            t["model.embed_tokens.weight"] = ("BF16", rand_w((V, H), 0.1))
        if l == n_layers:
            # Dummy MTP layer 6 + global norm & lm_head (matches real Xing4.1-Flash shard 46)
            t["model.norm.weight"] = ("BF16", rand_norm(H))
            t["lm_head.weight"] = ("BF16", rand_w((V, H), 0.05))
            t[f"model.layers.{l}.eh_proj.weight"] = ("BF16", rand_w((H, 2 * H)))
            t[f"model.layers.{l}.enorm.weight"] = ("BF16", rand_norm(H))
            t[f"model.layers.{l}.hnorm.weight"] = ("BF16", rand_norm(H))
            t[f"model.layers.{l}.shared_head.norm.weight"] = ("BF16", rand_norm(H))
        else:
            p = f"model.layers.{l}"
            t[f"{p}.input_layernorm.weight"] = ("BF16", rand_norm(H))
            t[f"{p}.post_attention_layernorm.weight"] = ("BF16", rand_norm(H))
            t[f"{p}.self_attn.q_a_proj.weight"] = ("BF16", rand_w((QL, H)))
            t[f"{p}.self_attn.q_a_layernorm.weight"] = ("BF16", rand_norm(QL))
            t[f"{p}.self_attn.q_b_proj.weight"] = ("BF16", rand_w((NH * (NOPE + ROPE), QL)))
            t[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = ("BF16", rand_w((KVL + ROPE, H)))
            t[f"{p}.self_attn.kv_a_layernorm.weight"] = ("BF16", rand_norm(KVL))
            t[f"{p}.self_attn.kv_b_proj.weight"] = ("BF16", rand_w((NH * (NOPE + VD), KVL)))
            t[f"{p}.self_attn.o_proj.weight"] = ("BF16", rand_w((H, NH * VD)))
            if cfg["indexer_types"][l] == "full":
                t[f"{p}.self_attn.indexer.wq_b.weight"] = ("BF16", rand_w((IH * ID, QL)))
                t[f"{p}.self_attn.indexer.wk.weight"] = ("BF16", rand_w((ID, H)))
                t[f"{p}.self_attn.indexer.k_norm.weight"] = ("F32", rand_norm(ID))
                t[f"{p}.self_attn.indexer.k_norm.bias"] = ("F32", rand_w((ID,), 0.02))
                t[f"{p}.self_attn.indexer.weights_proj.weight"] = ("BF16", rand_w((IH, H)))
            if l < cfg["first_k_dense_replace"]:
                t[f"{p}.mlp.gate_proj.weight"] = ("BF16", rand_w((FF, H)))
                t[f"{p}.mlp.up_proj.weight"] = ("BF16", rand_w((FF, H)))
                t[f"{p}.mlp.down_proj.weight"] = ("BF16", rand_w((H, FF)))
            else:
                t[f"{p}.mlp.gate.weight"] = ("F32", rand_w((NE, H), 0.1))
                t[f"{p}.mlp.gate.e_score_correction_bias"] = ("F32", rand_w((NE,), 0.02))
                t[f"{p}.mlp.shared_experts.gate_proj.weight"] = ("BF16", rand_w((MFF, H)))
                t[f"{p}.mlp.shared_experts.up_proj.weight"] = ("BF16", rand_w((MFF, H)))
                t[f"{p}.mlp.shared_experts.down_proj.weight"] = ("BF16", rand_w((H, MFF)))
                for e in range(NE):
                    t[f"{p}.mlp.experts.{e}.gate_proj.weight"] = ("BF16", rand_w((MFF, H)))
                    t[f"{p}.mlp.experts.{e}.up_proj.weight"] = ("BF16", rand_w((MFF, H)))
                    t[f"{p}.mlp.experts.{e}.down_proj.weight"] = ("BF16", rand_w((H, MFF)))
        _write_safetensors(out_dir / sname, t)
        for k in t:
            weight_map[k] = sname

    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2), encoding="utf-8"
    )
    return cfg


if __name__ == "__main__":
    import sys
    build_tiny_checkpoint(pathlib.Path(sys.argv[1]))
