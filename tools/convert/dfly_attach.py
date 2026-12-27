"""--dfly FILE --into PACK.basalt: the DFly2 drafter joins a hy4flash pack as the `dfly` section.

FILE holds the drafter's BF16 tensors (`model.dfly_layers.*`, 87 for DFly2 or 91 for DFly2.1) in the last shard of
Hy4-flash or Hy4.1-flash, or an extracted side file. It is stored whole; meta.dfly2 records where each tensor
lies (offsets from the start of the section), the drafter's settings and the shapes the engine checks. With
--hf-dir the matching BF16 shard's config supplies DFly2.1's head settings (DFly2 has none: the pack's own config
describes it). The target's meta.hf_config stays intact.
Like --dspark: no other section moves, and --roll-back restores the pack bit for bit.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

PREFIX = "model.dfly_layers."
SECTION = "dfly"


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


def read_header(path: Path) -> tuple[dict, int]:
    """The safetensors header (without __metadata__) and the file offset where the tensor data starts."""
    size = path.stat().st_size
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            die(f"{path}: not a safetensors file")
        (n,) = struct.unpack("<Q", raw)
        if n > 64 << 20 or 8 + n > size:
            die(f"{path}: truncated or not a safetensors file")
        try:
            head = json.loads(f.read(n))
        except ValueError:
            die(f"{path}: not a safetensors file")
    if not isinstance(head, dict):
        die(f"{path}: not a safetensors file")
    head.pop("__metadata__", None)
    end = 0
    for k, v in head.items():
        if not isinstance(v, dict) or "data_offsets" not in v or len(v["data_offsets"]) != 2:
            die(f"{path}: {k} has a bad safetensors header entry")
        lo, hi = v["data_offsets"]
        if not isinstance(lo, int) or not isinstance(hi, int) or not 0 <= lo <= hi:
            die(f"{path}: {k} has bad data offsets {lo}..{hi}")
        end = max(end, hi)
    if 8 + n + end > size:
        die(f"{path}: truncated, its header covers {8 + n + end} bytes but the file has {size}")
    return head, 8 + n


def wanted(layers: int, logit: bool = False) -> set[str]:
    """The drafter's tensor names, without the model.dfly_layers. prefix."""
    names = {f"{i}.{s}" for i in range(layers) for s in (
        "input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
        "mlp.down_proj.weight", "self_attn.q_a_proj.weight", "self_attn.q_a_layernorm.weight", "self_attn.q_b_proj.weight",
        "self_attn.kv_a_proj_with_mqa.weight", "self_attn.kv_a_layernorm.weight", "self_attn.kv_b_proj.weight",
        "self_attn.linear_gate.weight", "self_attn.o_proj.weight", "self_attn.post_proj_norm.weight",
        "self_attn.learnable_sink_param")}
    names |= {"final_norm.weight", "mtp_fusion.eh_proj.weight", "mtp_fusion.enorm.weight", "mtp_fusion.hnorm.weight",
              "mtp_fusion.gate", "confidence_head.proj.weight", "confidence_head.proj.bias"}
    prefix = "logit_correction." if logit else "hidden_correction."
    names.update(prefix + key + ".weight" for key in ("gate_proj", "up_proj", "down_proj", "hidden_norm", "embed_norm"))
    if logit:
        names |= {"mtp_fusion.gate1", "mtp_fusion.gate2", "logit_correction.out_proj.weight", "logit_correction.slot_scale"}
    return names


def settings(config: dict) -> dict:
    """The config's text settings with the dfly_* keys, which the released config.json keeps at its top level."""
    text = {**config.get("text_config", {}), **config}
    if text.get("dfly_use_mtp_fuse012") is True:
        text.setdefault("dfly_mtp_fusion", "fuse012")
    return text


def is_dfly21(text: dict) -> bool:
    return bool(text.get("dfly_enable_logit_correction") or text.get("dfly_mtp_fusion") == "fuse012")


def dfly_record(path: Path, hf_config: dict | None) -> dict:
    """meta.dfly2 for the file: what the engine loads by, from the file's header and the checkpoint's config."""
    text = settings(hf_config or {})
    for k in ("dfly_num_hidden_layers", "dfly_mask_token_id", "dfly_target_kv_layers", "dfly_target_index_layer"):
        if text.get(k) is None:
            die(f"the pack's meta.hf_config has no {k}: the pack was made without --hf-dir, or not from Hy4-flash")
    layers = int(text["dfly_num_hidden_layers"])
    logit = is_dfly21(text)
    if logit:
        # As in vLLM, an omitted confidence input flag can be inferred from the
        # projection width. The shape check below requires hidden + rank (3200).
        text.setdefault("dfly_enable_hidden_correction", False)
        text.setdefault("dfly_confidence_head_with_lc", True)
        required = {
            "dfly_mtp_fusion": "fuse012", "dfly_enable_hidden_correction": False, "dfly_enable_logit_correction": True,
            "dfly_sample_from_anchor": True, "dfly_confidence_head_with_lc": True, "dfly_has_own_lm_head": False,
            "dfly_num_hidden_layers": 5, "dfly_block_size": 8, "dfly_logit_correction_num_slots": 7,
            "dfly_logit_correction_rank": 128, "dfly_logit_correction_intermediate_size": 3072,
            "hidden_size": 3072, "vocab_size": 120832, "dfly_attn_causal": True, "dfly_enable_ihc": False,
        }
        for key, value in required.items():
            if type(text.get(key)) is not type(value) or text[key] != value:
                die(f"DFly2.1 requires {key}={value!r}; convert without --dfly for a target-only pack")
    elif text.get("dfly_mtp_fusion", "slot0") != "slot0" or text.get("dfly_enable_hidden_correction", True) is not True:
        die("the engine requires DFly2 slot0 fusion with hidden correction")
    head, base = read_header(path)
    tensors = {}
    for name, t in head.items():
        if not name.startswith(PREFIX):
            continue
        if t["dtype"] != "BF16":
            die(f"{path}: {name} is {t['dtype']}; the engine reads the drafter's BF16 tensors")
        lo, hi = t["data_offsets"]
        shape = t["shape"]
        if hi - lo != math.prod(shape) * 2:
            die(f"{path}: {name} has {hi - lo} bytes, expected {math.prod(shape) * 2} for BF16 {shape}")
        tensors[name[len(PREFIX):]] = {"dtype": "BF16", "shape": shape, "offset": base + lo, "bytes": hi - lo}
    if not tensors:
        die(f"{path} holds no {PREFIX}* tensors")
    want = wanted(layers, logit)
    if missing := sorted(want - tensors.keys()):
        if logit and "logit_correction.gate_proj.weight" in missing and "hidden_correction.gate_proj.weight" in tensors:
            die(f"{path}: DFly2.1 config but hidden_correction in a DFly2 shard; check the checkpoint and config.json")
        if not logit and "hidden_correction.gate_proj.weight" in missing and "logit_correction.gate_proj.weight" in tensors:
            die(f"{path}: DFly2 config but logit_correction in a DFly2.1 shard; check the checkpoint and config.json")
        die(f"{path} lacks drafter tensors: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}")
    if logit:
        for name, shape in {
            "mtp_fusion.gate1": [3072], "mtp_fusion.gate2": [3072], "logit_correction.slot_scale": [7],
            "logit_correction.down_proj.weight": [128, 3072], "logit_correction.out_proj.weight": [120832, 128],
            "confidence_head.proj.weight": [1, 3200],
        }.items():
            if tensors[name]["shape"] != shape:
                die(f"{path}: DFly2.1 expects {name} of shape {shape}")
    window = text.get("dfly_context_local_window")
    return {
        "section": SECTION, "format": "safetensors", "bytes": path.stat().st_size, "layers": layers,
        **({"logit_correction_rank": text["dfly_logit_correction_rank"], "vocab_size": text["vocab_size"]} if logit else {}),
        "mask_token_id": int(text["dfly_mask_token_id"]),
        "target_kv_layers": [int(x) for x in text["dfly_target_kv_layers"]],
        "target_index_layers": [int(x) for x in text["dfly_target_index_layer"]],
        "target_index_topk": int(text.get("dfly_target_index_topk") or 2048),
        "context_local_window": int(window) if window else 0,
        "tensors": {k: v for k, v in tensors.items() if k in want},
    }


def shared_head_config(path: Path, target: dict) -> dict | None:
    """An INT4 target may describe its own FP8 drafter head. Check the BF16 donor before using its shared head.
    None when donor and target are both the original DFly2, whose settings the target's config holds."""
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        die(f"{path}: {e}")
    for config in (cfg, target):
        if not isinstance(config, dict) or not isinstance(config.get("text_config", {}), dict):
            die("DFly2.1 needs a target and donor config with text settings")
    donor, base = settings(cfg), settings(target)
    if not is_dfly21(donor) and not is_dfly21(base):
        return None
    if donor.get("dfly_enable_logit_correction") is not True or donor.get("dfly_has_own_lm_head") is not False:
        die(f"{path}: --dfly --into with --hf-dir needs the shared-head DFly2.1 checkpoint")
    keys = {k for k in donor.keys() | base.keys() if k.startswith("dfly_")}
    keys -= {"dfly_has_own_lm_head", "dfly_lm_head_provenance"}
    for key in sorted(keys | {"hidden_size", "vocab_size", "tie_word_embeddings"}):
        if type(donor.get(key)) is not type(base.get(key)) or donor.get(key) != base.get(key):
            die(f"{path}: drafter and target disagree on {key}")
    return cfg


def add_dfly(a, source_record=None) -> None:
    """--dfly with --into: the drafter joins a pack that exists, whose other sections stay where and as they are."""
    from model_file import ModelFile, append_section
    pack = Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    src = Path(a.dfly)
    if not src.is_file():
        die(f"missing input: {src}")
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != "hy4flash":
        die(f"{pack} is no hy4flash pack")
    if SECTION in m.names() or meta.get("dfly2"):
        die(f"{pack} has a drafter already")
    config = meta.get("hf_config")
    if getattr(a, "hf_dir", None):
        path = Path(a.hf_dir) / "config.json"
        if donor := shared_head_config(path, config):
            config = donor
            if source_record is not None:
                meta.setdefault("sources", []).append({**source_record(path), "path": "dfly/config.json"})
    meta["dfly2"] = dfly_record(src, config)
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
