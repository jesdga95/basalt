"""--dfly FILE --into PACK.basalt: the DFly2 drafter joins a hy4flash pack as the `dfly` section.

FILE holds the drafter's BF16 tensors (`model.dfly_layers.*`, 87 for DFly2 or 91 for DFly2.1) in the last shard of
Hy4-flash or Hy4.1-flash, or an extracted side file. It is stored whole; meta.dfly2 records where each tensor
lies (offsets from the start of the section), the drafter's settings and the shapes the engine checks. With
--hf-dir the matching BF16 shard's config supplies DFly2.1's head settings (DFly2 has none: the pack's own config
describes it). The target's meta.hf_config stays intact.
Like --dspark: no other section moves, and --roll-back restores the pack bit for bit.
"""
from __future__ import annotations

import io
import json
import sys
import numpy as np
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


def _validate_dfly_config(hf_config: dict | None) -> tuple[dict, int, bool]:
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
    return text, layers, logit


def _make_record(path: Path, text: dict, layers: int, logit: bool, total_bytes: int, tensors: dict) -> dict:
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
        "section": SECTION, "format": "safetensors", "bytes": total_bytes, "layers": layers,
        **({"logit_correction_rank": text["dfly_logit_correction_rank"], "vocab_size": text["vocab_size"]} if logit else {}),
        "mask_token_id": int(text["dfly_mask_token_id"]),
        "target_kv_layers": [int(x) for x in text["dfly_target_kv_layers"]],
        "target_index_layers": [int(x) for x in text["dfly_target_index_layer"]],
        "target_index_topk": int(text.get("dfly_target_index_topk") or 2048),
        "context_local_window": int(window) if window else 0,
        "tensors": {k: v for k, v in tensors.items() if k in want},
    }


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 (uint16), round-to-nearest ties-to-even."""
    u = np.asarray(arr, dtype="<f4").view("<u4")
    rounding = ((u >> 16) & 1) + np.uint32(0x7FFF)
    return ((u + rounding) >> 16).astype("<u2")


def _read_gguf_as_bf16(f, data_start: int, t) -> np.ndarray:
    """Read a GGUF tensor (F32, BF16, or Q8_0) as a flat uint16 BF16 array."""
    n = int(math.prod(t.shape))
    f.seek(data_start + t.offset)
    if t.type_name == "BF16":
        return np.frombuffer(f.read(n * 2), dtype="<u2").copy()
    if t.type_name == "F32":
        vals = np.frombuffer(f.read(n * 4), dtype="<f4")
        return _f32_to_bf16_u16(vals)
    if t.type_name == "Q8_0":
        if n % 32 != 0:
            die(f"{t.name}: Q8_0 element count {n} is not a multiple of 32")
        raw = np.frombuffer(f.read(n // 32 * 34), dtype=np.uint8).reshape(-1, 34)
        scales = raw[:, :2].copy().view("<f2").astype(np.float32)
        qs = raw[:, 2:].view(np.int8).astype(np.float32)
        return _f32_to_bf16_u16((qs * scales).reshape(-1))
    die(f"{t.name}: unsupported GGUF drafter tensor type {t.type_name}")


def _gguf_is_dfly(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def dfly_gguf_payload(path: Path, hf_config: dict | None) -> tuple[bytes, dict]:
    """Convert a llama.cpp `hy_v4_next_dfly` GGUF into the canonical BF16 safetensors bytes and meta.dfly2."""
    tools_dir = str(Path(__file__).resolve().parent.parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from gguf_reader import GGUFFile

    text, layers, logit = _validate_dfly_config(hf_config)
    g = GGUFFile(path)
    arch = g.metadata.get("general.architecture")
    if arch != "hy_v4_next_dfly":
        die(f"{path}: expected general.architecture 'hy_v4_next_dfly', got {arch!r}")
    g_layers = int(g.metadata.get("hy_v4_next_dfly.block_count", 0))
    if g_layers != layers:
        die(f"{path}: has {g_layers} layers, config expects {layers}")
    g_fusion = g.metadata.get("hy_v4_next_dfly.mtp_fusion")
    if logit and g_fusion not in (None, "fuse012"):
        die(f"{path}: GGUF mtp_fusion is {g_fusion!r}, expected 'fuse012' for DFly2.1")
    if not logit and g_fusion == "fuse012":
        die(f"{path}: GGUF is DFly2.1 (fuse012) but config is DFly2")

    by_name = {t.name: t for t in g.tensors}
    out_tensors: dict[str, tuple[list[int], bytes]] = {}

    def shape_c(t) -> list[int]:
        return [int(d) for d in reversed(t.shape)]

    with path.open("rb") as f:
        def load(gname: str) -> tuple[list[int], np.ndarray]:
            t = by_name.get(gname)
            if t is None:
                die(f"{path}: missing tensor {gname}")
            return shape_c(t), _read_gguf_as_bf16(f, g.data_start, t)

        def put(canon: str, gname: str, expect_shape: list[int] | None = None) -> None:
            sh, u16 = load(gname)
            if expect_shape is not None:
                if int(math.prod(sh)) != int(math.prod(expect_shape)):
                    die(f"{path}: {gname} has shape {sh}, expected {expect_shape}")
                sh = expect_shape
            out_tensors[canon] = (sh, u16.tobytes())

        for i in range(layers):
            gp = f"blk.{i}."
            cp = f"{i}."
            put(cp + "input_layernorm.weight", gp + "attn_norm.weight")
            put(cp + "post_attention_layernorm.weight", gp + "ffn_norm.weight")
            put(cp + "mlp.gate_proj.weight", gp + "ffn_gate.weight")
            put(cp + "mlp.up_proj.weight", gp + "ffn_up.weight")
            put(cp + "mlp.down_proj.weight", gp + "ffn_down.weight")
            put(cp + "self_attn.q_a_proj.weight", gp + "attn_q_a.weight")
            put(cp + "self_attn.q_a_layernorm.weight", gp + "attn_q_a_norm.weight")
            put(cp + "self_attn.q_b_proj.weight", gp + "attn_q_b.weight")
            put(cp + "self_attn.kv_a_proj_with_mqa.weight", gp + "attn_kv_a_mqa.weight")
            put(cp + "self_attn.kv_a_layernorm.weight", gp + "attn_kv_a_norm.weight")
            put(cp + "self_attn.linear_gate.weight", gp + "attn_gate.weight")
            put(cp + "self_attn.o_proj.weight", gp + "attn_output.weight")
            put(cp + "self_attn.post_proj_norm.weight", gp + "post_attention_norm.weight")
            put(cp + "self_attn.learnable_sink_param", gp + "attn_sinks.weight")

            # Combine per-head attn_k_b (GGUF [192, 512, H] -> C [H, 512, 192] -> T [H, 192, 512])
            # with attn_v_b (GGUF [512, 256, H] -> C [H, 256, 512]) into [H * 448, 512].
            ksh, ku = load(gp + "attn_k_b.weight")
            vsh, vu = load(gp + "attn_v_b.weight")
            if len(ksh) != 3 or len(vsh) != 3 or ksh[0] != vsh[0] or ksh[1] != 512 or ksh[2] != 192 or vsh[1] != 256 or vsh[2] != 512:
                die(f"{path}: unexpected kv_b shapes {gp}attn_k_b={ksh}, attn_v_b={vsh}")
            H = ksh[0]
            k_arr = ku.reshape(H, 512, 192).transpose(0, 2, 1)
            v_arr = vu.reshape(H, 256, 512)
            kvb = np.ascontiguousarray(np.concatenate([k_arr, v_arr], axis=1)).reshape(H * 448, 512)
            out_tensors[cp + "self_attn.kv_b_proj.weight"] = ([H * 448, 512], kvb.tobytes())

        put("final_norm.weight", "output_norm.weight")
        put("mtp_fusion.eh_proj.weight", "dfly_fusion_eh.weight")
        put("mtp_fusion.enorm.weight", "dfly_fusion_enorm.weight")
        put("mtp_fusion.hnorm.weight", "dfly_fusion_hnorm.weight")
        put("mtp_fusion.gate", "dfly_fusion_gate.weight")

        cpref = "logit_correction." if logit else "hidden_correction."
        gpref = "dfly_correction_"
        put(cpref + "gate_proj.weight", gpref + "gate.weight")
        put(cpref + "up_proj.weight", gpref + "up.weight")
        put(cpref + "down_proj.weight", gpref + "down.weight")
        put(cpref + "hidden_norm.weight", gpref + "hnorm.weight")
        put(cpref + "embed_norm.weight", gpref + "enorm.weight")
        if logit:
            put("mtp_fusion.gate1", "dfly_fusion_gate1.weight")
            put("mtp_fusion.gate2", "dfly_fusion_gate2.weight")
            put(cpref + "out_proj.weight", gpref + "out.weight")
            put(cpref + "slot_scale", gpref + "scale.weight")
            E = int(text["hidden_size"])
            rank = int(text["dfly_logit_correction_rank"])
            put("confidence_head.proj.weight", "dfly_confidence.weight", [1, E + rank])
        else:
            put("confidence_head.proj.weight", "dfly_confidence.weight")
        put("confidence_head.proj.bias", "dfly_confidence.bias", [1])

    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    cur = 0
    for name in sorted(out_tensors):
        sh, raw = out_tensors[name]
        header[name] = {"dtype": "BF16", "shape": sh, "data_offsets": [cur, cur + len(raw)]}
        blobs.append(raw)
        cur += len(raw)
    hdr_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    base = 8 + len(hdr_bytes)
    buf = io.BytesIO()
    buf.write(struct.pack("<Q", len(hdr_bytes)))
    buf.write(hdr_bytes)
    for b in blobs:
        buf.write(b)
    payload = buf.getvalue()
    tensors_meta = {
        name: {"dtype": "BF16", "shape": e["shape"], "offset": base + e["data_offsets"][0],
               "bytes": e["data_offsets"][1] - e["data_offsets"][0]}
        for name, e in header.items()
    }
    rec = _make_record(path, text, layers, logit, len(payload), tensors_meta)
    return payload, rec


def dfly_record(path: Path, hf_config: dict | None) -> dict:
    """meta.dfly2 for the file: what the engine loads by, from the file's header and the checkpoint's config."""
    text, layers, logit = _validate_dfly_config(hf_config)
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
    return _make_record(path, text, layers, logit, path.stat().st_size, tensors)


def load_dfly_source(path: Path, hf_config: dict | None) -> tuple[bytes | Path, dict]:
    """Return (payload_bytes_or_path, meta_dfly2) for either a safetensors shard or a hy_v4_next_dfly GGUF."""
    if _gguf_is_dfly(path):
        return dfly_gguf_payload(path, hf_config)
    return path, dfly_record(path, hf_config)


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
    import tempfile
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
    payload, rec = load_dfly_source(src, config)
    meta["dfly2"] = rec
    if source_record is not None:
        meta.setdefault("sources", []).append(source_record(src))
    tmp_path = None
    try:
        if isinstance(payload, bytes):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".safetensors") as tf:
                tf.write(payload)
                tmp_path = Path(tf.name)
            data_path = str(tmp_path)
        else:
            data_path = str(payload)
        append_section(str(pack), SECTION, data_path, json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), a.undo_dir)
    except (ValueError, FileExistsError) as e:
        die(str(e))
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    m = ModelFile(str(pack))
    if not m.verify(SECTION) or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")
