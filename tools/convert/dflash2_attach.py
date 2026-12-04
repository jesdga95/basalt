"""--drafter DIR --into PACK.basalt: a DFlash 2 block drafter joins a qwen4exp pack as the `dflash2` section.

DIR holds the drafter's model.safetensors (a DFlash2DraftModel's BF16 tensors: fc, hidden_norm, norm, five layers with
their two grouped convolutions, the candidate selector) and its config.json.  The file is stored whole; meta.dflash2 records
where each tensor lies (offsets from the start of the section) and the settings the engine runs it by: the block width, the
mask token, the target layers whose completed outputs it reads and the feature it reads there, the sliding window, the
attention's causality and the selector's rank and candidates.  The embedding and the head are the target's.  No other section moves, and --roll-back
restores the pack bit for bit.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from dfly_attach import read_header

SECTION = "dflash2"
# The feature a drafter was trained on at each target layer: the mean of the completed layer's hyper-connection streams, or
# the gated mix of them that enters the next layer's attention (SGLang's capture point, so a SpecForge artifact in its
# format reads that unless its config names another).
FEATURES = ("hc_mean", "hc_block_input")


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


def wanted(layers: int) -> set[str]:
    """The tensor names the engine reads."""
    names = {"fc.weight", "hidden_norm.weight", "norm.weight", "candidate_selector.hidden_projection.weight",
             "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}
    for i in range(layers):
        names |= {f"layers.{i}.{s}" for s in (
            "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.weight",
            "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.q_norm.weight",
            "self_attn.k_norm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
            "attention_conv.base_kernel", "attention_conv.kernel_projection.weight", "mlp_conv.base_kernel",
            "mlp_conv.kernel_projection.weight")}
    return names


def dflash2_record(path: Path, cfg: dict, hidden: int, vocab: int, n_layers: int) -> dict:
    """meta.dflash2 for the drafter's file and config, checked against the target's widths."""
    if cfg.get("architectures") != ["DFlash2DraftModel"]:
        die(f"{path.parent}: config.json is not a DFlash2DraftModel's")
    dc = cfg.get("dflash_config") or {}
    layers = int(cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    if H != hidden:
        die(f"the drafter is {H} wide, the target {hidden}")
    if int(cfg.get("vocab_size", 0)) != vocab:
        die(f"the drafter's vocabulary is {cfg.get('vocab_size')} tokens, the target's {vocab}")
    for k in ("output_multiplier",):
        if float(dc.get(k, 1.0)) != 1.0:
            die(f"dflash_config.{k} is {dc[k]}; the engine runs 1.0")
    for k in ("final_logit_softcapping", "projector_type", "attention_value_scale"):
        if dc.get(k) is not None:
            die(f"dflash_config.{k} is set; the engine runs without it")
    if dc.get("attention_sink_bias") or cfg.get("attention_sink_bias") or cfg.get("attention_bias"):
        die("the engine runs the drafter's attention without biases or sinks")
    if dc.get("attention_mode", "gqa") != "gqa" or cfg.get("hidden_act", "silu") != "silu":
        die("the engine runs GQA attention and a SiLU MLP")
    if int(dc.get("conv_kernel_size") or 0) != 2:
        die("the engine runs two-tap grouped convolutions")
    types = cfg.get("layer_types") or []
    if len(types) != layers or any(t != "sliding_attention" for t in types):
        die("the engine runs sliding-window layers only")
    if float(cfg.get("partial_rotary_factor", 1.0)) != 1.0 or (cfg.get("rope_scaling") or {}).get("rope_type", "default") != "default":
        die("the engine runs plain RoPE over the whole head")
    targets = [int(x) for x in dc["target_layer_ids"]]
    features = dc.get("target_feature_reduction") or (
        "hc_block_input" if (cfg.get("specforge_artifact") or {}).get("format") == "sglang" else "hc_mean")
    if features not in FEATURES:
        die(f"dflash_config.target_feature_reduction is {features}; the engine reads {' or '.join(FEATURES)}")
    if not targets or any(not 0 <= t < n_layers - 1 for t in targets):
        die(f"target layers {targets} do not fit the target's {n_layers} layers")
    head, base = read_header(path)
    tensors = {}
    for name, t in head.items():
        if t["dtype"] != "BF16":
            die(f"{path}: {name} is {t['dtype']}; the engine reads the drafter's BF16 tensors")
        lo, hi = t["data_offsets"]
        if hi - lo != math.prod(t["shape"]) * 2:
            die(f"{path}: {name} has {hi - lo} bytes, expected {math.prod(t['shape']) * 2} for BF16 {t['shape']}")
        tensors[name] = {"shape": t["shape"], "offset": base + lo, "bytes": hi - lo}
    want = wanted(layers)
    if missing := sorted(want - tensors.keys()):
        die(f"{path} lacks drafter tensors: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}")
    if tensors["fc.weight"]["shape"] != [H, H * len(targets)]:
        die(f"fc.weight is {tensors['fc.weight']['shape']}, expected [{H}, {H * len(targets)}]")
    return {
        "section": SECTION, "format": "safetensors", "bytes": path.stat().st_size, "layers": layers,
        "block": int(dc.get("block_size") or cfg["block_size"]), "mask_token_id": int(dc["mask_token_id"]),
        "target_layers": targets, "features": features, "window": int(cfg["sliding_window"]), "causal": bool(cfg.get("is_causal", False)),
        "heads": int(cfg["num_attention_heads"]), "kv_heads": int(cfg["num_key_value_heads"]),
        "head_dim": int(cfg["head_dim"]), "ff": int(cfg["intermediate_size"]),
        "rope_theta": float(cfg["rope_theta"]), "eps": float(cfg.get("rms_norm_eps", 1e-6)),
        "conv_group": int(dc["conv_group_size"]), "rank": int(dc["selector_rank"]), "top_k": int(dc["selector_top_k"]),
        "tensors": {k: v for k, v in tensors.items() if k in want},
    }


def add_dflash2(a, source_record=None) -> None:
    """--drafter with --into: the drafter joins a qwen4exp pack that exists, whose other sections stay where and as they are."""
    from model_file import ModelFile, append_section
    pack = Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    d = Path(a.drafter)
    src, cfg_path = d / "model.safetensors", d / "config.json"
    if not src.is_file() or not cfg_path.is_file():
        die(f"{d}: expected model.safetensors and config.json")
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    kv = meta.get("gguf_kv") or {}
    if kv.get("general.architecture") != "qwen4exp":
        die(f"{pack} is no qwen4exp pack")
    if SECTION in m.names() or meta.get("dflash2"):
        die(f"{pack} has a block drafter already")
    vocab = len(kv["tokenizer.ggml.tokens"]) if isinstance(kv.get("tokenizer.ggml.tokens"), list) else int(kv.get("qwen4exp.vocab_size", 0))
    meta["dflash2"] = dflash2_record(src, json.loads(cfg_path.read_text()), int(kv["qwen4exp.embedding_length"]), vocab,
                                     int(kv["qwen4exp.block_count"]))
    if source_record is not None:
        meta.setdefault("sources", []).append(source_record(src))
    try:
        append_section(str(pack), SECTION, str(src), json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), a.undo_dir)
    except (ValueError, FileExistsError) as e:
        die(str(e))
    m = ModelFile(str(pack))
    if not m.verify(SECTION) or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")
