"""Build a Muse Glimmer `.basalt` pack from an ExLlamaV3 EXL3 (`mul1`) checkpoint and a base Muse Glimmer `.basalt` pack.

    python3 tools/convert/convert.py --sections-from BASE.basalt --exl3 EXL3_DIR --out MODEL.basalt \
        [--chat-template FILE] [--name NAME] [--force]
    python3 tools/convert/museglimmer_exl3.py --verify PACK.basalt [--exl3 EXL3_DIR]

Layout written into the output `.basalt` pack (zero re-quantization):

  stq           every transformer layer's EXL3 mul1 projections (plus `output.weight` when the checkpoint holds
                a calibrated EXL3 mul1 `lm_head`), 256-byte aligned:
                  [pair-major trellis uint32 [rows/32][K/16][2][4*k2] | suh fp16[K] | svh fp16[rows]]
                with type_id = 160 + k2 (k2 in {2,3,4,5,6,7,8,10,12,14,16}, rate_n = 8*k2).
                Standard ExLlamaV3 checkpoints store q_proj, gate_proj, k_proj, v_proj separately (each with its own
                suh[K]); they are packed as blk.{l}.attn_{q,gate,k,v}.weight. If a checkpoint provides a fused
                self_attn.qgkv_proj, it is packed as blk.{l}.attn_qgkv.weight.
  stq.layout    text index with header `# exl3 dense mul1 v1` / `# codebook=mul1 tile_order=pair_major hadamard=128`
  gguf          non-projection tensors: token_embd.{weight,scale}, dflash.* and v.* (plus output.{weight,scale}
                when the EXL3 checkpoint has no EXL3 `lm_head`) copied byte-for-byte from BASE; norms taken from
                EXL3_DIR (as BF16) when present, else copied from BASE.
                Replaced layer NVFP4 projections and MLP input_scales (and base output.{weight,scale} when
                replaced by EXL3 `lm_head`) are omitted so the pack is single-copy.
  tokenizer/*   copied byte-for-byte from BASE (or chat_template.jinja replaced with --chat-template).
  meta          updated metadata with meta.stq (exl3 dense mul1 v1), meta.tensors, and meta.exl3 provenance.

Needs numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import time
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import exl3 as X  # noqa: E402
import model_sections as S  # noqa: E402
from convert_job import Job, die, fingerprint  # noqa: E402
from model_file import ModelFile, TENSOR_ALIGN  # noqa: E402

ARCH = "museglimmer"
EXL3_FORMAT = "exl3 dense mul1 v1"
EXL3_CODEBOOK = "mul1"
EXL3_HAD = 128
STQ_ALIGN = 256
EXL3_TYPE_BASE = 160
TEXT = "model.language_model."

ITEMSIZE = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U64": 8, "U32": 4, "U16": 2, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}

# Base pack tensor suffixes dropped when replaced by section `stq` EXL3 projections.
REPLACED_PROJS = (
    "attn_qgkv", "attn_q", "attn_gate", "attn_k", "attn_v",
    "attn_output", "ffn_gate", "ffn_up", "ffn_down",
)
REPLACED_SUFFIXES = (".weight", ".scale", ".input_scale")

DROPPED_SECTIONS = ("stq", "stq.layout", "meta", "gguf")
DROPPED_META = ("checkpoint", "exl3", "stq", "sections_from", "dense_requant")


def exl3_type_id(k2: int) -> int:
    if k2 not in X.K2_VALID:
        raise S.ConvertError(f"unsupported EXL3 bitrate k2={k2} (valid: {sorted(X.K2_VALID)})")
    return EXL3_TYPE_BASE + k2


def exl3_trellis_bytes(K: int, rows: int, k2: int) -> int:
    if K % EXL3_HAD or rows % EXL3_HAD:
        raise S.ConvertError(f"EXL3 dense matrix {rows}x{K} is not divisible by {EXL3_HAD}")
    return K * rows * k2 // 16


def exl3_vec_bytes(K: int, rows: int) -> int:
    return 2 * (K + rows)


def _float32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round float32 array to BF16 (round-to-nearest-even) and return little-endian uint16 bytes."""
    u = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = ((u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype("<u2")
    if nan.any():
        rounded = np.where(nan, ((u >> np.uint32(16)) | np.uint32(0x0040)).astype("<u2"), rounded)
    return rounded.tobytes()


class MuseGlimmerExl3Checkpoint:
    """Safetensors reader for an ExLlamaV3 Muse Glimmer directory (single or sharded)."""

    def __init__(self, d: str | pathlib.Path):
        self.dir = pathlib.Path(d)
        cfg_path = self.dir / "config.json"
        if not cfg_path.is_file():
            raise S.ConvertError(f"{self.dir}: missing config.json")
        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.text = self.config.get("text_config", self.config)
        q = self.config.get("quantization_config") or {}
        if q.get("quant_method") != "exl3":
            raise S.ConvertError(
                f"{cfg_path}: quantization_config.quant_method is {q.get('quant_method')!r}, expected 'exl3'"
            )
        self.quant = q
        sharded = sorted(self.dir.glob("model-*-of-*.safetensors"))
        if sharded:
            m = re.fullmatch(r"model-\d+-of-(\d+)\.safetensors", sharded[0].name)
            if not m or int(m.group(1)) != len(sharded):
                raise S.ConvertError(f"{self.dir}: found {len(sharded)} of {m.group(1) if m else '?'} model shards")
            self.shards = sharded
        elif (self.dir / "model.safetensors").is_file():
            self.shards = [self.dir / "model.safetensors"]
        else:
            raise S.ConvertError(f"{self.dir}: no model*.safetensors files found")

        self.t: dict[str, tuple[pathlib.Path, int, str, list[int], int]] = {}
        for p in self.shards:
            head, base = S.read_safetensors_header(p)
            for k, v in head.items():
                if k == "__metadata__":
                    continue
                if k in self.t:
                    raise S.ConvertError(f"{self.dir}: duplicate tensor {k}")
                dt = v["dtype"]
                shape = [int(x) for x in v["shape"]]
                a, b = int(v["data_offsets"][0]), int(v["data_offsets"][1])
                size = ITEMSIZE.get(dt)
                if size is None:
                    raise S.ConvertError(f"{k} in {p.name}: unsupported dtype {dt}")
                want = size * int(np.prod(shape, dtype=np.int64))
                if b - a != want:
                    raise S.ConvertError(f"{k} in {p.name}: {b - a} bytes != {dt} {shape} ({want})")
                self.t[k] = (p, base + a, dt, shape, b - a)
        self._check_mul1_markers()

    def _check_mul1_markers(self) -> None:
        for p in self.shards:
            marks = sorted((v[1], k, v) for k, v in self.t.items() if k.endswith(".mul1") and v[0] == p)
            if not marks:
                continue
            with open(p, "rb") as f:
                for off, k, (_, _, dt, shape, n) in marks:
                    if dt != "I32" or shape or n != 4:
                        raise S.ConvertError(f"{k}: {dt} {shape}, expected I32 scalar")
                    f.seek(off)
                    stored = int.from_bytes(f.read(4), "little")
                    if stored != X.MUL1_MULT:
                        raise S.ConvertError(
                            f"{k}: codebook marker {stored:#x}, expected {X.MUL1_MULT:#x} (mul1)"
                        )

    def has_exl3_linear(self, prefix: str) -> bool:
        return (
            f"{prefix}.trellis" in self.t
            and f"{prefix}.suh" in self.t
            and f"{prefix}.svh" in self.t
            and f"{prefix}.mul1" in self.t
        )

    def inspect_linear(self, prefix: str, expect_K: int, expect_rows: int) -> int:
        """Validate EXL3 linear `<prefix>.{trellis,suh,svh,mul1}` and return k2."""
        for part in ("trellis", "suh", "svh", "mul1"):
            if f"{prefix}.{part}" not in self.t:
                raise S.ConvertError(f"missing EXL3 tensor {prefix}.{part}")
        _, _, t_dt, t_sh, _ = self.t[f"{prefix}.trellis"]
        _, _, u_dt, u_sh, _ = self.t[f"{prefix}.suh"]
        _, _, v_dt, v_sh, _ = self.t[f"{prefix}.svh"]
        if t_dt not in ("I16", "U16") or len(t_sh) != 3:
            raise S.ConvertError(f"{prefix}.trellis: {t_dt} {t_sh}, expected 3D I16/U16 [K/16, rows/16, words]")
        if u_dt != "F16" or u_sh != [expect_K]:
            raise S.ConvertError(f"{prefix}.suh: {u_dt} {u_sh}, expected F16 [{expect_K}]")
        if v_dt != "F16" or v_sh != [expect_rows]:
            raise S.ConvertError(f"{prefix}.svh: {v_dt} {v_sh}, expected F16 [{expect_rows}]")
        kt, nt, words = t_sh
        if kt * 16 != expect_K or nt * 16 != expect_rows:
            raise S.ConvertError(
                f"{prefix}.trellis: shape {t_sh} gives {kt * 16}x{nt * 16}, expected {expect_K}x{expect_rows}"
            )
        try:
            k2 = X.k2_of_words(words)
        except X.Exl3Error as e:
            raise S.ConvertError(f"{prefix}.trellis: {e}") from None
        return k2

    def pack_pair_major_blob(self, prefix: str, K: int, rows: int, k2: int) -> bytes:
        """Read `<prefix>.{trellis,suh,svh}` and return pair-major `[rows/32][K/16][2][4*k2] u32 | suh | svh` bytes."""
        tp, to, _, t_sh, _ = self.t[f"{prefix}.trellis"]
        up, uo, _, _, _ = self.t[f"{prefix}.suh"]
        vp, vo, _, _, _ = self.t[f"{prefix}.svh"]
        kt, nt, words = t_sh
        trellis_u16 = np.fromfile(tp, dtype="<u2", count=kt * nt * words, offset=to).reshape(kt, nt, words)
        if nt % 2 != 0:
            raise S.ConvertError(f"{prefix}.trellis: nt={nt} is not even")
        pm = np.ascontiguousarray(trellis_u16.reshape(kt, nt // 2, 2, words).transpose(1, 0, 2, 3))
        suh = np.fromfile(up, dtype="<f2", count=K, offset=uo)
        svh = np.fromfile(vp, dtype="<f2", count=rows, offset=vo)
        if not np.isfinite(suh).all():
            raise S.ConvertError(f"{prefix}.suh has non-finite values")
        if not np.isfinite(svh).all():
            raise S.ConvertError(f"{prefix}.svh has non-finite values")
        return pm.tobytes() + suh.tobytes() + svh.tobytes()

    def read_norm_bf16(self, key: str, width: int) -> bytes | None:
        if key not in self.t:
            return None
        p, off, dt, shape, n = self.t[key]
        if shape != [width]:
            raise S.ConvertError(f"{key}: shape {shape}, expected [{width}]")
        if dt == "BF16":
            with open(p, "rb") as f:
                f.seek(off)
                raw = f.read(n)
            u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            if not np.isfinite(u.view("<f4")).all():
                raise S.ConvertError(f"{key}: BF16 norm has non-finite values")
            return raw
        if dt == "F32":
            arr = np.fromfile(p, dtype="<f4", count=width, offset=off)
        elif dt == "F16":
            arr = np.fromfile(p, dtype="<f2", count=width, offset=off).astype(np.float32)
        else:
            raise S.ConvertError(f"{key}: unsupported norm dtype {dt}")
        if not np.isfinite(arr).all():
            raise S.ConvertError(f"{key}: norm has non-finite values")
        return _float32_to_bf16_bytes(arr)


def check_museglimmer_config(ck: MuseGlimmerExl3Checkpoint, kv: dict[str, Any]) -> dict[str, int]:
    """Check EXL3 checkpoint config.json against BASE's museglimmer gguf_kv and return geometry dict."""
    c, tc = ck.config, ck.text
    if c.get("model_type") != "muse_glimmer" or tc.get("model_type") != "muse_glimmer_text":
        raise S.ConvertError(
            f"{ck.dir / 'config.json'}: model_type {c.get('model_type')!r}/{tc.get('model_type')!r}, "
            "expected 'muse_glimmer'/'muse_glimmer_text'"
        )
    n_layers = int(tc["num_hidden_layers"])
    h = int(tc["hidden_size"])
    ff = int(tc["intermediate_size"])
    n_head = int(tc["num_attention_heads"])
    n_kv = int(tc["num_key_value_heads"])
    hd = int(tc["head_dim"])
    window = int(tc["sliding_window"])
    n_vocab = int(tc["vocab_size"])
    swa = [lt == "sliding_attention" for lt in tc["layer_types"]]
    checks = {
        "museglimmer.block_count": n_layers,
        "museglimmer.embedding_length": h,
        "museglimmer.feed_forward_length": ff,
        "museglimmer.attention.head_count": n_head,
        "museglimmer.attention.head_count_kv": n_kv,
        "museglimmer.attention.key_length": hd,
        "museglimmer.attention.sliding_window": window,
        "museglimmer.attention.sliding_window_pattern": swa,
    }
    for k, v in checks.items():
        if kv.get(k) != v:
            raise S.ConvertError(f"{k} is {v!r} in EXL3 config.json and {kv.get(k)!r} in base pack")
    base_vocab = len(kv.get("tokenizer.ggml.tokens") or [])
    if base_vocab != n_vocab:
        raise S.ConvertError(f"vocab_size is {n_vocab} in EXL3 config.json and {base_vocab} in base pack")
    for k, ck_key in (
        ("museglimmer.attention.layer_norm_rms_epsilon", "rms_norm_eps"),
        ("museglimmer.attention.post_norm_epsilon", "post_norm_eps"),
        ("museglimmer.attention.q_scale", "qk_scale_factor"),
        ("museglimmer.output_multiplier", "output_multiplier"),
        ("museglimmer.final_logit_softcapping", "final_logit_softcapping"),
    ):
        a, b = float(tc[ck_key]), float(kv[k])
        if abs(a - b) > 1e-6 * max(1.0, abs(a), abs(b)):
            raise S.ConvertError(f"{k} is {a} in EXL3 config.json and {b} in base pack")
    return {
        "n_layers": n_layers, "h": h, "ff": ff, "n_head": n_head,
        "n_kv": n_kv, "hd": hd, "qd": n_head * hd, "kd": n_kv * hd,
        "v": n_vocab, "vr": ((n_vocab + EXL3_HAD - 1) // EXL3_HAD) * EXL3_HAD,
    }


def _is_replaced_base_tensor(name: str, n_layers: int, replace_head: bool = False) -> bool:
    if replace_head and name in ("output.weight", "output.scale"):
        return True
    if not name.startswith("blk."):
        return False
    parts = name.split(".", 2)
    if len(parts) != 3 or not parts[1].isdigit():
        return False
    if int(parts[1]) >= n_layers:
        return False
    rest = parts[2]
    for proj in REPLACED_PROJS:
        for suf in REPLACED_SUFFIXES:
            if rest == proj + suf:
                return True
    return False


def _plan_exl3_projections(ck: MuseGlimmerExl3Checkpoint, geo: dict[str, int]) -> list[dict[str, Any]]:
    """Build ordered list of EXL3 projection descriptors for all layers (plus calibrated lm_head if present)."""
    h, ff, qd, kd = geo["h"], geo["ff"], geo["qd"], geo["kd"]
    plan: list[dict[str, Any]] = []
    offset = 0

    def add_proj(dst_name: str, src_prefix: str, K: int, rows: int) -> None:
        nonlocal offset
        k2 = ck.inspect_linear(src_prefix, K, rows)
        tid = exl3_type_id(k2)
        rate_n = 8 * k2
        tb = exl3_trellis_bytes(K, rows, k2)
        vb = exl3_vec_bytes(K, rows)
        bb = tb + vb
        offset = (offset + STQ_ALIGN - 1) // STQ_ALIGN * STQ_ALIGN
        plan.append({
            "name": dst_name, "src": src_prefix, "k2": k2, "type_id": tid,
            "rate_n": rate_n, "K": K, "rows": rows, "trellis_bytes": tb,
            "vec_bytes": vb, "blob_bytes": bb, "offset": offset,
        })
        offset += bb

    for l in range(geo["n_layers"]):
        lp = f"{TEXT}layers.{l}."
        bp = f"blk.{l}."
        if ck.has_exl3_linear(lp + "self_attn.qgkv_proj"):
            attn_in = [(bp + "attn_qgkv.weight", lp + "self_attn.qgkv_proj", h, 2 * qd + 2 * kd)]
        else:
            attn_in = [
                (bp + "attn_q.weight", lp + "self_attn.q_proj", h, qd),
                (bp + "attn_gate.weight", lp + "self_attn.gate_proj", h, qd),
                (bp + "attn_k.weight", lp + "self_attn.k_proj", h, kd),
                (bp + "attn_v.weight", lp + "self_attn.v_proj", h, kd),
            ]
        layer_projs = attn_in + [
            (bp + "attn_output.weight", lp + "self_attn.o_proj", qd, h),
            (bp + "ffn_gate.weight", lp + "mlp.gate_proj", h, ff),
            (bp + "ffn_up.weight", lp + "mlp.up_proj", h, ff),
            (bp + "ffn_down.weight", lp + "mlp.down_proj", ff, h),
        ]
        for dst_name, src_prefix, K, rows in layer_projs:
            add_proj(dst_name, src_prefix, K, rows)
    for head_prefix in ("lm_head", "model.lm_head", f"{TEXT}lm_head"):
        if ck.has_exl3_linear(head_prefix):
            add_proj("output.weight", head_prefix, h, geo["vr"])
            break
    return plan


def _layout_text(plan: list[dict[str, Any]]) -> bytes:
    lines = [
        f"# {EXL3_FORMAT}",
        f"# codebook={EXL3_CODEBOOK} tile_order=pair_major hadamard={EXL3_HAD}",
    ]
    for e in plan:
        lines.append(
            f"{e['name']} {e['type_id']} {e['rows']} {e['K']} {e['rate_n']} "
            f"{e['trellis_bytes']} {e['vec_bytes']} {e['blob_bytes']} {e['offset']}"
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _norm_key_map(n_layers: int) -> dict[str, str]:
    m = {"output_norm.weight": f"{TEXT}norm.weight"}
    for l in range(n_layers):
        lp, bp = f"{TEXT}layers.{l}.", f"blk.{l}."
        m[bp + "attn_norm.weight"] = lp + "input_layernorm.weight"
        m[bp + "post_attention_norm.weight"] = lp + "post_attention_layernorm.weight"
        m[bp + "ffn_norm.weight"] = lp + "pre_feedforward_layernorm.weight"
        m[bp + "post_ffw_norm.weight"] = lp + "post_feedforward_layernorm.weight"
    return m


def _stream_stq_section(ck: MuseGlimmerExl3Checkpoint, plan: list[dict[str, Any]]):
    pos = 0
    for e in plan:
        if e["offset"] > pos:
            yield b"\0" * (e["offset"] - pos)
            pos = e["offset"]
        blob = ck.pack_pair_major_blob(e["src"], e["K"], e["rows"], e["k2"])
        if len(blob) != e["blob_bytes"]:
            raise S.ConvertError(f"{e['name']}: packed {len(blob)} bytes != expected {e['blob_bytes']}")
        yield blob
        pos += len(blob)


def from_exl3_museglimmer(a, base: ModelFile | None = None, base_meta: dict[str, Any] | None = None) -> None:
    """Pack a Muse Glimmer ExLlamaV3 EXL3 checkpoint onto a base Muse Glimmer `.basalt` pack."""
    out, src = pathlib.Path(a.out), pathlib.Path(a.sections_from)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    if not src.is_file():
        die(f"missing input: {src}")
    if base is None:
        base = ModelFile(str(src), one_file=True)
    if base_meta is None:
        base_meta = json.loads(base.read("meta"))
    if base_meta.get("arch") != ARCH:
        die(f"{src}: arch is {base_meta.get('arch')!r}, expected {ARCH!r}")

    base_tensors = base_meta.get("tensors", {})
    embd_info = base_tensors.get("token_embd.weight")
    if isinstance(embd_info, dict) and embd_info.get("type") == "MXFP8":
        die(f"{src}: MXFP8 base packs cannot be combined with EXL3 projections; pass an NVFP4 or STQ base pack")

    kv = dict(base_meta.get("gguf_kv", {}))
    template = None
    if getattr(a, "chat_template", None):
        template = pathlib.Path(a.chat_template).read_text(encoding="utf-8")
        kv["tokenizer.chat_template"] = template

    try:
        ck = MuseGlimmerExl3Checkpoint(a.exl3)
        geo = check_museglimmer_config(ck, kv)
        plan = _plan_exl3_projections(ck, geo)
    except S.ConvertError as e:
        die(str(e))

    head_entry = next((e for e in plan if e["name"] == "output.weight"), None)
    has_exl3_head = head_entry is not None

    gguf_off, _ = base.section("gguf")
    norm_map = _norm_key_map(geo["n_layers"])

    kept_gguf = [
        (name, info)
        for name, info in base_tensors.items()
        if isinstance(info, dict)
        and info.get("section", "gguf") == "gguf"
        and not _is_replaced_base_tensor(name, geo["n_layers"], replace_head=has_exl3_head)
    ]
    kept_gguf.sort(key=lambda item: int(item[1]["offset"]))

    norms_from_ck = 0
    gguf_parts: list[Any] = []
    gguf_names: list[str] = []
    gguf_meta_base: dict[str, dict[str, Any]] = {}
    try:
        for name, info in kept_gguf:
            if name in norm_map:
                raw_norm = ck.read_norm_bf16(norm_map[name], geo["h"])
                if raw_norm is not None:
                    gguf_parts.append(raw_norm)
                    gguf_names.append(name)
                    gguf_meta_base[name] = {
                        "type": "BF16", "type_id": 30, "shape": [geo["h"]],
                        "bytes": len(raw_norm), "how": "exl3_norm_bf16",
                    }
                    norms_from_ck += 1
                    continue
            gguf_parts.append((str(src), gguf_off + int(info["offset"]), int(info["bytes"])))
            gguf_names.append(name)
            gguf_meta_base[name] = dict(info)
    except S.ConvertError as e:
        die(str(e))

    total_stq_bytes = plan[-1]["offset"] + plan[-1]["blob_bytes"] if plan else 0
    total_weights = sum(e["K"] * e["rows"] for e in plan)
    avg_bpw = (sum(e["K"] * e["rows"] * (e["k2"] * 0.5) for e in plan) / total_weights) if total_weights else 0.0
    head_note = f", calibrated output.weight ({head_entry['k2'] * 0.5:g} bpw EXL3)" if head_entry else ""
    print(
        f"museglimmer exl3: {len(plan)} projections ({avg_bpw:.2f} avg bpw, "
        f"{total_stq_bytes / (1 << 30):.3f} GiB in stq), {norms_from_ck} norms from EXL3 checkpoint{head_note}",
        flush=True,
    )

    partial, w = S.stage_pack(out)
    job = Job(w)
    replaced_secs = set(DROPPED_SECTIONS)
    if template is not None:
        replaced_secs.add("tokenizer/chat_template.jinja")
    copied_secs = [n for n in base.names() if n not in replaced_secs]

    ok = False
    try:
        print("writing sections:", flush=True)
        for name in base.names():
            if name == "gguf":
                t0 = time.time()
                offs = dict(zip(gguf_names, w.add_parts("gguf", gguf_parts, TENSOR_ALIGN)))
                job._report("gguf", w.entries[-1][2], time.time() - t0)
            elif name == "tokenizer/chat_template.jinja" and template is not None:
                job.bytes(name, template.encode("utf-8"))
            elif name not in replaced_secs:
                off, size = base.section(name)
                job.file(name, src, off, size)

        job.chunks("stq", _stream_stq_section(ck, plan), total_stq_bytes)
        job.bytes("stq.layout", _layout_text(plan))

        for name, _, _, digest in w.entries:
            if name in copied_secs and digest != base.sections[name][2]:
                die(f"section {name}: the copy's SHA-256 differs from {src}'s")

        tensors: dict[str, dict[str, Any]] = {}
        for name in gguf_names:
            ent = dict(gguf_meta_base[name])
            ent["offset"] = offs[name]
            ent.pop("section", None)
            tensors[name] = ent
        for e in plan:
            tensors[e["name"]] = {
                "type": "EXL3_MUL1", "type_id": e["type_id"], "exl3_k2": e["k2"],
                "rate_n": e["rate_n"], "shape": [e["K"], e["rows"]],
                "bytes": e["blob_bytes"], "offset": e["offset"],
                "section": "stq", "how": "exl3_mul1",
            }

        meta = {k: v for k, v in base_meta.items() if k not in DROPPED_META}
        model_name = kv.get("general.name") or base_meta.get("name") or ck.dir.name
        if getattr(a, "name", None):
            kv["general.name"] = a.name
            meta["name"] = a.name
        else:
            meta["name"] = f"{model_name} EXL3-{avg_bpw:.2f}bpw"
        meta["arch"] = ARCH
        meta["converter"] = {"tool": "tools/convert/museglimmer_exl3.py"}
        meta["sources"] = [
            {
                "path": p.name, "size": p.stat().st_size,
                "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p),
            }
            for p in ck.shards
        ]
        meta["gguf_kv"] = kv
        if template is not None:
            meta["chat_template"] = {
                "from": pathlib.Path(a.chat_template).name,
                "sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
            }
        meta["tensors"] = tensors
        meta["stq"] = {
            "format": EXL3_FORMAT, "codebook": EXL3_CODEBOOK,
            "tile_order": "pair_major", "hadamard": EXL3_HAD,
        }
        k2_hist: dict[str, int] = {}
        for e in plan:
            lbl = f"{e['k2'] * 0.5:g}bpw"
            k2_hist[lbl] = k2_hist.get(lbl, 0) + 1
        meta["exl3"] = {
            "dir": pathlib.Path(a.exl3).name,
            "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
            "quantization_config": {k: v for k, v in ck.quant.items() if not isinstance(v, (dict, list))},
            "dense_projections": {
                "format": EXL3_FORMAT, "count": len(plan),
                "avg_bpw": round(avg_bpw, 4), "bitrate_counts": k2_hist,
                "repack": "trellis words unchanged, tiles reordered pair-major [rows/32][K/16][2][4*k2]; suh/svh unchanged",
            },
            "norms_from_checkpoint": norms_from_ck,
            "head_from_checkpoint": has_exl3_head,
            "sections_from": {
                "path": src.name, "size": src.stat().st_size,
                "fingerprint_sha256_first_last_64mib_and_size": fingerprint(src),
                "copied_sections": copied_secs,
                "base_gguf_tensors": len(gguf_names) - norms_from_ck,
            },
        }
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def verify_exl3_pack(pack_path: str | pathlib.Path, exl3_dir: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Verify structure, hashes, alignment, and (optionally) bit-exact trellis/suh/svh against EXL3_DIR."""
    mf = ModelFile(str(pack_path))
    for name in mf.names():
        if not mf.verify(name):
            raise S.ConvertError(f"section {name}: SHA-256 mismatch")
    meta = json.loads(mf.read("meta"))
    if meta.get("arch") != ARCH:
        raise S.ConvertError(f"meta.arch {meta.get('arch')!r} != {ARCH!r}")
    sm = meta.get("stq") or {}
    if (sm.get("format"), sm.get("codebook"), sm.get("tile_order"), sm.get("hadamard")) != (
        EXL3_FORMAT, EXL3_CODEBOOK, "pair_major", EXL3_HAD
    ):
        raise S.ConvertError(f"unexpected meta.stq: {sm}")
    layout_lines = [ln.strip() for ln in mf.read("stq.layout").decode("utf-8").splitlines() if ln.strip()]
    if len(layout_lines) < 2 or layout_lines[0] != f"# {EXL3_FORMAT}":
        raise S.ConvertError("stq.layout: invalid header")
    stq_tensors = {n: t for n, t in meta["tensors"].items() if isinstance(t, dict) and t.get("section") == "stq"}
    parsed = 0
    ck = MuseGlimmerExl3Checkpoint(exl3_dir) if exl3_dir is not None else None
    src_by_dst: dict[str, str] = {}
    if ck is not None:
        geo = check_museglimmer_config(ck, meta["gguf_kv"])
        for e in _plan_exl3_projections(ck, geo):
            src_by_dst[e["name"]] = e["src"]
    stq_path, stq_sec_off, stq_sec_size = mf.at("stq")
    with open(stq_path, "rb") as f:
        for ln in layout_lines[2:]:
            if ln.startswith("#"):
                continue
            toks = ln.split()
            if len(toks) != 9:
                raise S.ConvertError(f"stq.layout: malformed line {ln!r}")
            name = toks[0]
            tid, rows, K, rate_n, tb, vb, bb, off = (int(x) for x in toks[1:])
            k2 = tid - EXL3_TYPE_BASE
            if k2 not in X.K2_VALID or rate_n != 8 * k2:
                raise S.ConvertError(f"{name}: invalid type_id={tid} / rate_n={rate_n}")
            if tb != exl3_trellis_bytes(K, rows, k2) or vb != exl3_vec_bytes(K, rows) or bb != tb + vb:
                raise S.ConvertError(f"{name}: byte accounting mismatch")
            if off % STQ_ALIGN or off + bb > stq_sec_size:
                raise S.ConvertError(f"{name}: offset/size {off}+{bb} invalid for stq section {stq_sec_size}")
            mt = stq_tensors.get(name)
            if not mt or mt["type_id"] != tid or mt["shape"] != [K, rows] or mt["bytes"] != bb or mt["offset"] != off:
                raise S.ConvertError(f"{name}: meta.tensors disagrees with stq.layout")
            f.seek(stq_sec_off + off)
            blob = f.read(bb)
            suh = np.frombuffer(blob[tb:tb + 2 * K], "<f2")
            svh = np.frombuffer(blob[tb + 2 * K:], "<f2")
            if not np.isfinite(suh).all() or not np.isfinite(svh).all():
                raise S.ConvertError(f"{name}: non-finite suh/svh")
            if ck is not None:
                if name not in src_by_dst:
                    raise S.ConvertError(f"{name}: not in EXL3 checkpoint plan")
                want = ck.pack_pair_major_blob(src_by_dst[name], K, rows, k2)
                if blob != want:
                    raise S.ConvertError(f"{name}: packed blob differs from EXL3 checkpoint {src_by_dst[name]}")
            parsed += 1
    if parsed != len(stq_tensors):
        raise S.ConvertError(f"stq.layout has {parsed} entries, meta.tensors has {len(stq_tensors)}")
    return {"ok": True, "tensors": parsed, "stq_bytes": stq_sec_size}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack or verify a Muse Glimmer EXL3 .basalt model")
    ap.add_argument("--sections-from", type=str, help="Base Muse Glimmer .basalt pack (NVFP4 or STQ)")
    ap.add_argument("--exl3", type=str, help="ExLlamaV3 EXL3 checkpoint directory")
    ap.add_argument("--out", type=str, help="Output .basalt path")
    ap.add_argument("--name", type=str, default=None, help="Override model name in metadata")
    ap.add_argument("--chat-template", type=str, default=None, help="Optional chat_template.jinja override")
    ap.add_argument("--force", action="store_true", help="Overwrite --out if it exists")
    ap.add_argument("--verify", type=str, default=None, help="Verify an existing Muse Glimmer EXL3 .basalt pack")
    args = ap.parse_args(argv)
    if args.verify:
        try:
            rep = verify_exl3_pack(args.verify, args.exl3)
        except S.ConvertError as e:
            print(f"museglimmer_exl3: FAIL: {e}", file=sys.stderr)
            return 1
        print(f"ok: {rep['tensors']} EXL3 tensors, {rep['stq_bytes'] / (1 << 30):.3f} GiB in stq")
        return 0
    if not args.sections_from or not args.exl3 or not args.out:
        ap.error("--sections-from, --exl3 and --out are required (or use --verify PACK)")
    from_exl3_museglimmer(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
