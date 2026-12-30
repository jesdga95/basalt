"""Convert a Xing4.1-Flash Hugging Face BF16 safetensors checkpoint directly to a .basalt pack.

Supports both local checkpoint directories and 1-shard-at-a-time streaming (each layer of Xing4.1-Flash
lives in a single ~13 GB safetensors shard, so streaming keeps peak disk usage near the final pack size).

  experts / experts.layout  Routed experts [gate_proj | up_proj | down_proj] for layers >= first_k_dense_replace:
                            - nvfp4 (default): Basalt GGML_TYPE_NVFP4 (type 40) via GPU fp4q_cuda or CPU fp4q_rows
                              plus the 16-byte FP32 scale tail {s_gate, s_up, s_down, 0}.
                            - q8_0: GGML_TYPE_Q8_0 (type 8), useful for near-lossless synthetic parity fixtures.
  gguf                      All non-routed tensors under Basalt's xing41 naming:
                            - norms, router gate/bias, indexer k_norm.{weight,bias}, indexer.weights_proj -> F32
                            - token_embd.weight, output.weight -> BF16 (or F32 when --dense-format f32)
                            - MLA / dense MLP / shared expert / indexer wq_b, wk -> Q8_0 (default), BF16, or F32
  tokenizer/*, meta         From config.json, generation_config.json, tokenizer.json, tokenizer_config.json,
                            chat_template.jinja, and README.md.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import struct
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import checkpoint as C  # noqa: E402
import checkpoint_experts as CE  # noqa: E402
import fp4q_cuda as FP4Q  # noqa: E402
import model_sections as S  # noqa: E402
import quant_codecs as QC  # noqa: E402
from model_file import TENSOR_ALIGN  # noqa: E402

ARCH = "xing41"
F32, Q8_0, BF16, NVFP4 = 0, 8, 30, 40
TYPE_ID = {"F32": F32, "Q8_0": Q8_0, "BF16": BF16, "NVFP4": NVFP4}
EXPERT_ROLES = ("gate_proj", "up_proj", "down_proj")
EXPERT_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")

# Per-layer non-expert mappings: HF suffix -> (Basalt suffix, kind)
# kind: "F32" = always F32, "PROJ" = dense_format (Q8_0/BF16/F32)
LAYER_COMMON = {
    "input_layernorm.weight": ("attn_norm.weight", "F32"),
    "post_attention_layernorm.weight": ("ffn_norm.weight", "F32"),
    "self_attn.q_a_proj.weight": ("attn_q_a.weight", "PROJ"),
    "self_attn.q_a_layernorm.weight": ("attn_q_a_norm.weight", "F32"),
    "self_attn.q_b_proj.weight": ("attn_q_b.weight", "PROJ"),
    "self_attn.kv_a_proj_with_mqa.weight": ("attn_kv_a_mqa.weight", "PROJ"),
    "self_attn.kv_a_layernorm.weight": ("attn_kv_a_norm.weight", "F32"),
    "self_attn.kv_b_proj.weight": ("attn_kv_b.weight", "PROJ"),
    "self_attn.o_proj.weight": ("attn_output.weight", "PROJ"),
}
LAYER_INDEXER = {
    "self_attn.indexer.wq_b.weight": ("indexer.wq_b.weight", "PROJ"),
    "self_attn.indexer.wk.weight": ("indexer.wk.weight", "PROJ"),
    "self_attn.indexer.k_norm.weight": ("indexer.k_norm.weight", "F32"),
    "self_attn.indexer.k_norm.bias": ("indexer.k_norm.bias", "F32"),
    "self_attn.indexer.weights_proj.weight": ("indexer.weights_proj.weight", "F32"),
}
LAYER_DENSE_MLP = {
    "mlp.gate_proj.weight": ("ffn_gate.weight", "PROJ"),
    "mlp.up_proj.weight": ("ffn_up.weight", "PROJ"),
    "mlp.down_proj.weight": ("ffn_down.weight", "PROJ"),
}
LAYER_MOE_DENSE = {
    "mlp.gate.weight": ("ffn_gate_inp.weight", "F32"),
    "mlp.gate.e_score_correction_bias": ("ffn_exp_probs_b", "F32"),
    "mlp.shared_experts.gate_proj.weight": ("ffn_gate_shexp.weight", "PROJ"),
    "mlp.shared_experts.up_proj.weight": ("ffn_up_shexp.weight", "PROJ"),
    "mlp.shared_experts.down_proj.weight": ("ffn_down_shexp.weight", "PROJ"),
}
GLOBAL_TENSORS = {
    "model.embed_tokens.weight": ("token_embd.weight", "HEAD"),
    "lm_head.weight": ("output.weight", "HEAD"),
    "model.norm.weight": ("output_norm.weight", "F32"),
}


def _req(obj: dict, key: str, where: str = "config.json"):
    if key not in obj or obj[key] is None:
        raise S.ConvertError(f"{where}: missing required key {key!r}")
    return obj[key]


def resolve_indexer_types(cfg: dict) -> list[int]:
    n_layers = int(_req(cfg, "num_hidden_layers"))
    raw = cfg.get("indexer_types")
    if raw is not None:
        if len(raw) != n_layers:
            raise S.ConvertError(f"config.json: indexer_types length {len(raw)} != num_hidden_layers {n_layers}")
        out = []
        for i, item in enumerate(raw):
            if item in ("full", "F", 1, True):
                out.append(1)
            elif item in ("shared", "S", 0, False):
                out.append(0)
            else:
                raise S.ConvertError(f"config.json: invalid indexer_types[{i}]={item!r}")
        return out
    freq = max(int(cfg.get("index_topk_freq", 1)), 1)
    offset = int(cfg.get("index_skip_topk_offset", 2))
    return [1 if (max(i - offset + 1, 0) % freq) == 0 else 0 for i in range(n_layers)]


def _read_safetensors_header(path: pathlib.Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


def _read_tensor_f32(path: pathlib.Path, data_base: int, info: dict) -> np.ndarray:
    off0, off1 = info["data_offsets"]
    dt = info["dtype"]
    shape = tuple(int(d) for d in info["shape"])
    n_bytes = off1 - off0
    with open(path, "rb") as f:
        f.seek(data_base + off0)
        raw = f.read(n_bytes)
    if len(raw) != n_bytes:
        raise S.ConvertError(f"{path.name}: short read ({len(raw)}/{n_bytes})")
    if dt == "F32":
        arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    elif dt == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        arr = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape)
    elif dt == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    else:
        raise S.ConvertError(f"{path.name}: unsupported tensor dtype {dt!r}")
    if not np.isfinite(arr).all():
        raise S.ConvertError(f"{path.name}: non-finite values detected")
    return arr


def _read_tensor_bf16_u16(path: pathlib.Path, data_base: int, info: dict) -> np.ndarray:
    off0, off1 = info["data_offsets"]
    dt = info["dtype"]
    shape = tuple(int(d) for d in info["shape"])
    with open(path, "rb") as f:
        f.seek(data_base + off0)
        raw = f.read(off1 - off0)
    if dt == "BF16":
        return np.frombuffer(raw, dtype="<u2").reshape(shape).copy()
    f32 = _read_tensor_f32(path, data_base, info)
    return _f32_to_bf16_u16(f32)


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + rounding) >> np.uint32(16)).astype("<u2")


def _nvfp4_row_bytes(cols: int) -> int:
    if cols % 64 != 0:
        raise S.ConvertError(f"NVFP4 requires cols divisible by 64, got {cols}")
    return (cols // 64) * 36


def _q8_0_row_bytes(cols: int) -> int:
    if cols % 32 != 0:
        raise S.ConvertError(f"Q8_0 requires cols divisible by 32, got {cols}")
    return (cols // 32) * 34


def expert_blob_bytes(n_embd: int, n_ff_exp: int, fmt: str) -> int:
    if fmt == "nvfp4":
        gu = n_ff_exp * _nvfp4_row_bytes(n_embd)
        dn = n_embd * _nvfp4_row_bytes(n_ff_exp)
        return 2 * gu + dn + 16   # + {s_gate, s_up, s_down, 0} fp32 tail
    if fmt == "q8_0":
        gu = n_ff_exp * _q8_0_row_bytes(n_embd)
        dn = n_embd * _q8_0_row_bytes(n_ff_exp)
        return 2 * gu + dn
    raise S.ConvertError(f"unsupported expert format {fmt!r}")


def _quantize_nvfp4_matrix(bf16_u16: np.ndarray) -> tuple[bytes, float]:
    """Quantize a 2-D BF16 matrix [rows, cols] into Basalt NVFP4 blocks + FP32 matrix scale."""
    rows, cols = bf16_u16.shape
    f32 = (bf16_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    amax = float(np.abs(f32).max())
    s2 = np.float32(amax / (6.0 * 448.0)) if amax > 0.0 else np.float32(1.0)
    gpu_res = FP4Q.rows_bf16(np.ascontiguousarray(bf16_u16), rows, cols, float(s2))
    if gpu_res is not None:
        codes, scales = gpu_res
    else:
        codes, scales, s2 = CE.nvfp4_quantize(f32)
    return CE.nvfp4_rows(codes, scales).tobytes(), float(s2)


def _quantize_expert(path: pathlib.Path, data_base: int, hdr: dict, layer: int, expert: int, fmt: str) -> bytes:
    pfx = f"model.layers.{layer}.mlp.experts.{expert}"
    if fmt == "nvfp4":
        parts = []
        scales = []
        for role in EXPERT_ROLES:
            key = f"{pfx}.{role}.weight"
            bf16 = _read_tensor_bf16_u16(path, data_base, hdr[key])
            blob, s2 = _quantize_nvfp4_matrix(bf16)
            parts.append(blob)
            scales.append(s2)
        parts.append(struct.pack("<4f", scales[0], scales[1], scales[2], 0.0))
        return b"".join(parts)
    if fmt == "q8_0":
        parts = []
        for role in EXPERT_ROLES:
            key = f"{pfx}.{role}.weight"
            arr = _read_tensor_f32(path, data_base, hdr[key])
            parts.append(QC.q8_0(arr))
        return b"".join(parts)
    raise S.ConvertError(f"unsupported expert format {fmt!r}")


def _encode_dense_tensor(path: pathlib.Path, data_base: int, info: dict, kind: str,
                         dense_format: str) -> tuple[bytes, str, list[int]]:
    shape = [int(d) for d in info["shape"]]
    ne = list(reversed(shape))   # GGUF innermost-first shape
    if kind == "F32":
        arr = _read_tensor_f32(path, data_base, info)
        return np.ascontiguousarray(arr, dtype="<f4").tobytes(), "F32", ne
    if kind == "HEAD":
        if dense_format == "f32":
            arr = _read_tensor_f32(path, data_base, info)
            return np.ascontiguousarray(arr, dtype="<f4").tobytes(), "F32", ne
        bf16 = _read_tensor_bf16_u16(path, data_base, info)
        return np.ascontiguousarray(bf16, dtype="<u2").tobytes(), "BF16", ne
    # kind == "PROJ"
    if dense_format == "f32":
        arr = _read_tensor_f32(path, data_base, info)
        return np.ascontiguousarray(arr, dtype="<f4").tobytes(), "F32", ne
    if dense_format == "bf16":
        bf16 = _read_tensor_bf16_u16(path, data_base, info)
        return np.ascontiguousarray(bf16, dtype="<u2").tobytes(), "BF16", ne
    if dense_format == "q8_0":
        arr = _read_tensor_f32(path, data_base, info)
        return QC.q8_0(arr), "Q8_0", ne
    raise S.ConvertError(f"unsupported dense format {dense_format!r}")


def tokenizer_kv(meta_dir: pathlib.Path, cfg: dict) -> dict:
    tj = json.loads((meta_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tcfg = json.loads((meta_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    model = tj.get("model", {})
    if model.get("type") != "BPE":
        raise S.ConvertError(f"tokenizer.json: expected BPE, got {model.get('type')!r}")
    n_vocab = int(_req(cfg, "vocab_size"))
    rev = {int(i): t for t, i in model["vocab"].items()}
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    for i, a in added.items():
        rev[i] = a["content"]
    if rev and max(rev) >= n_vocab:
        raise S.ConvertError(f"tokenizer.json: token id {max(rev)} >= vocab_size {n_vocab}")
    tokens, types = [], []
    for i in range(n_vocab):
        if i not in rev:
            tokens.append(f"[PAD{i}]")
            types.append(C.UNUSED)
            continue
        tok = rev[i]
        tokens.append(tok)
        if i in added:
            types.append(C.CONTROL if bool(added[i].get("special")) else C.USER_DEFINED)
        else:
            types.append(C.NORMAL)
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    ids = {tok: i for i, tok in enumerate(tokens)}

    def tok_id(key: str):
        v = tcfg.get(key)
        v = v.get("content") if isinstance(v, dict) else v
        return ids.get(v) if v else None

    gen_p = meta_dir / "generation_config.json"
    gen = json.loads(gen_p.read_text(encoding="utf-8")) if gen_p.is_file() else {}
    kv = {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": ARCH,
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.merges": merges,
        "tokenizer.ggml.add_bos_token": bool(tcfg.get("add_bos_token", False)),
    }
    for gkey, tkey, ckey in (("eos", "eos_token", "eos_token_id"),
                             ("bos", "bos_token", "bos_token_id"),
                             ("padding", "pad_token", "pad_token_id")):
        val = tok_id(tkey)
        if val is None:
            v = gen.get(ckey, cfg.get(ckey))
            val = v[0] if isinstance(v, list) else v
        if val is not None:
            kv[f"tokenizer.ggml.{gkey}_token_id"] = int(val)
    tpl_p = meta_dir / "chat_template.jinja"
    if tpl_p.is_file():
        kv["tokenizer.chat_template"] = tpl_p.read_text(encoding="utf-8")
    elif isinstance(tcfg.get("chat_template"), str):
        kv["tokenizer.chat_template"] = tcfg["chat_template"]
    return kv


def model_kv(meta_dir: pathlib.Path, cfg: dict, name: str, expert_format: str) -> dict:
    A = ARCH + "."
    rs = cfg.get("rope_scaling") or {}
    gen_p = meta_dir / "generation_config.json"
    gen = json.loads(gen_p.read_text(encoding="utf-8")) if gen_p.is_file() else {}
    card = C.front_matter(meta_dir / "README.md")
    idx_types = resolve_indexer_types(cfg)

    kv: dict = {"general.architecture": ARCH, "general.type": "model", "general.name": name}
    kv["general.license"] = str(card.get("license") or "apache-2.0")
    if "temperature" in gen:
        kv["general.sampling.temp"] = C.f32(gen["temperature"])
    if "top_p" in gen:
        kv["general.sampling.top_p"] = C.f32(gen["top_p"])
    if "repetition_penalty" in gen:
        kv["general.sampling.penalty_repeat"] = C.f32(gen["repetition_penalty"])

    qk_nope = int(_req(cfg, "qk_nope_head_dim"))
    qk_rope = int(_req(cfg, "qk_rope_head_dim"))
    kv.update({
        A + "block_count": int(_req(cfg, "num_hidden_layers")),
        A + "leading_dense_block_count": int(cfg.get("first_k_dense_replace", 3)),
        A + "context_length": int(_req(cfg, "max_position_embeddings")),
        A + "embedding_length": int(_req(cfg, "hidden_size")),
        A + "feed_forward_length": int(_req(cfg, "intermediate_size")),
        A + "vocab_size": int(_req(cfg, "vocab_size")),
        A + "attention.head_count": int(_req(cfg, "num_attention_heads")),
        A + "attention.q_lora_rank": int(_req(cfg, "q_lora_rank")),
        A + "attention.kv_lora_rank": int(_req(cfg, "kv_lora_rank")),
        A + "attention.key_length_mla": qk_nope + qk_rope,
        A + "attention.qk_nope_head_dim": qk_nope,
        A + "attention.qk_rope_head_dim": qk_rope,
        A + "attention.v_head_dim": int(_req(cfg, "v_head_dim")),
        A + "attention.layer_norm_rms_epsilon": C.f32(cfg.get("rms_norm_eps", 1e-5)),
        A + "attention.lora_norm_rms_epsilon": C.f32(1e-6),
        A + "attention.indexer.head_count": int(_req(cfg, "index_n_heads")),
        A + "attention.indexer.head_dim": int(_req(cfg, "index_head_dim")),
        A + "attention.indexer.top_k": int(_req(cfg, "index_topk")),
        A + "attention.indexer.norm_eps": C.f32(1e-6),
        A + "attention.indexer.types": idx_types,
        A + "rope.freq_base": C.f32(cfg.get("rope_theta", 100000.0)),
        A + "rope.scaling.factor": C.f32(rs.get("factor", 1.0)),
        A + "rope.scaling.original_context_length": int(rs.get("original_max_position_embeddings", cfg["max_position_embeddings"])),
        A + "rope.scaling.beta_fast": C.f32(rs.get("beta_fast", 32.0)),
        A + "rope.scaling.beta_slow": C.f32(rs.get("beta_slow", 1.0)),
        A + "rope.scaling.mscale": C.f32(rs.get("mscale", 1.0)),
        A + "rope.scaling.mscale_all_dim": C.f32(rs.get("mscale_all_dim", 1.0)),
        A + "expert_count": int(_req(cfg, "n_routed_experts")),
        A + "expert_used_count": int(_req(cfg, "num_experts_per_tok")),
        A + "expert_shared_count": int(cfg.get("n_shared_experts", 1)),
        A + "expert_feed_forward_length": int(_req(cfg, "moe_intermediate_size")),
        A + "expert_weights_scale": C.f32(cfg.get("routed_scaling_factor", 2.5)),
        A + "expert_weights_norm": bool(cfg.get("norm_topk_prob", True)),
        "general.file_type": NVFP4 if expert_format == "nvfp4" else Q8_0,
        "general.quantization_version": 2,
    })
    kv.update(tokenizer_kv(meta_dir, cfg))
    return kv


def _fetch_hf_file(repo_id: str, filename: str, cache_dir: pathlib.Path, revision: str | None) -> pathlib.Path:
    from huggingface_hub import hf_hub_download
    return pathlib.Path(hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        local_dir=str(cache_dir),
    ))


class ShardProvider:
    """Provides checkpoint metadata files and shard paths from a local dir or on-demand HF 1-shard streaming."""

    def __init__(self, local_dir: pathlib.Path | None, hf_repo: str | None, revision: str | None,
                 tmp_dir: pathlib.Path, delete_after: bool):
        self.local_dir = local_dir
        self.hf_repo = hf_repo
        self.revision = revision
        self.tmp_dir = tmp_dir
        self.delete_after = delete_after
        self.resolved_revision = revision or ""
        self.meta_dir = local_dir if local_dir is not None else (tmp_dir / "hf_meta")
        if self.hf_repo is not None:
            self.meta_dir.mkdir(parents=True, exist_ok=True)
            try:
                from huggingface_hub import HfApi
                info = HfApi().model_info(self.hf_repo, revision=self.revision)
                if getattr(info, "sha", None):
                    self.resolved_revision = str(info.sha)
            except Exception:
                pass
            for fname in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"):
                _fetch_hf_file(self.hf_repo, fname, self.meta_dir, self.resolved_revision or self.revision)
            for opt in ("generation_config.json", "chat_template.jinja", "README.md"):
                try:
                    _fetch_hf_file(self.hf_repo, opt, self.meta_dir, self.resolved_revision or self.revision)
                except Exception:
                    pass
        self.config = json.loads((self.meta_dir / "config.json").read_text(encoding="utf-8"))
        idx_path = self.meta_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            self.weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        else:
            single = self.meta_dir / "model.safetensors"
            if not single.is_file():
                raise S.ConvertError(f"missing model.safetensors.index.json and model.safetensors in {self.meta_dir}")
            _, hdr = _read_safetensors_header(single)
            self.weight_map = {k: "model.safetensors" for k in hdr if k != "__metadata__"}

    def acquire(self, shard_name: str) -> pathlib.Path:
        if self.local_dir is not None:
            p = self.local_dir / shard_name
            if not p.is_file():
                raise S.ConvertError(f"missing shard: {p}")
            return p
        assert self.hf_repo is not None
        return _fetch_hf_file(self.hf_repo, shard_name, self.meta_dir, self.resolved_revision or self.revision)

    def release(self, shard_path: pathlib.Path) -> None:
        if self.delete_after and shard_path.is_file():
            shard_path.unlink()


def convert_xing41(
    out_path: pathlib.Path,
    checkpoint_dir: pathlib.Path | None = None,
    hf_repo: str | None = None,
    revision: str | None = None,
    expert_format: str = "nvfp4",
    dense_format: str = "q8_0",
    name: str | None = None,
    base_model: str | None = None,
    force: bool = False,
    stream_delete: bool = False,
) -> pathlib.Path:
    """Build a Xing4.1-Flash .basalt pack in a single shard pass."""
    import tokenizer as tok_mod

    if (checkpoint_dir is None) == (hf_repo is None):
        raise S.ConvertError("specify exactly one of checkpoint_dir or hf_repo")
    if out_path.exists() and not force:
        raise S.ConvertError(f"{out_path} exists (use --force to overwrite)")

    t0 = time.time()
    partial, w = S.stage_pack(out_path)
    ok = False
    try:
        with tempfile.TemporaryDirectory(prefix="xing41_conv_") as td:
            tmp = pathlib.Path(td)
            provider = ShardProvider(checkpoint_dir, hf_repo, revision, tmp,
                                     delete_after=(hf_repo is not None or stream_delete))
            cfg = provider.config
            if cfg.get("model_type") != "xing4_1_flash":
                raise S.ConvertError(f"expected model_type='xing4_1_flash', got {cfg.get('model_type')!r}")

            n_layers = int(_req(cfg, "num_hidden_layers"))
            n_dense = int(cfg.get("first_k_dense_replace", 3))
            n_embd = int(_req(cfg, "hidden_size"))
            n_expert = int(_req(cfg, "n_routed_experts"))
            n_ff_exp = int(_req(cfg, "moe_intermediate_size"))
            idx_types = resolve_indexer_types(cfg)

            pack_name = name or f"Xing4.1-Flash {expert_format.upper()}"
            kv = model_kv(provider.meta_dir, cfg, pack_name, expert_format)

            # Group shards by layer and identify needed shards (skipping MTP layers >= n_layers except ROOT tensors)
            shard_layers: dict[str, set[int]] = {}
            shard_keys: dict[str, list[str]] = {}
            for k, sname in provider.weight_map.items():
                shard_keys.setdefault(sname, []).append(k)
                m = LAYER_RE.match(k)
                if m:
                    lid = int(m.group(1))
                    if lid < n_layers:
                        shard_layers.setdefault(sname, set()).add(lid)
                elif k in GLOBAL_TENSORS:
                    shard_layers.setdefault(sname, set())

            # Order shards so MoE layers are streamed in strict ascending layer order 0..n_layers-1
            ordered_shards: list[str] = []
            seen_shards: set[str] = set()
            for l in range(n_layers):
                for sname, lids in shard_layers.items():
                    if l in lids and sname not in seen_shards:
                        ordered_shards.append(sname)
                        seen_shards.add(sname)
            for sname in sorted(shard_layers.keys()):
                if sname not in seen_shards:
                    ordered_shards.append(sname)
                    seen_shards.add(sname)

            # Verify every MoE layer lives inside a single shard (true for Xing4.1-Flash)
            moe_shard_map: dict[int, set[str]] = {}
            for k, sname in provider.weight_map.items():
                em = EXPERT_RE.match(k)
                if em:
                    lid = int(em.group(1))
                    if lid < n_layers:
                        moe_shard_map.setdefault(lid, set()).add(sname)
            for l in range(n_dense, n_layers):
                s = moe_shard_map.get(l, set())
                if len(s) != 1:
                    raise S.ConvertError(f"layer {l} routed experts span {len(s)} shards ({sorted(s)}); expected 1")

            # Prepare tokenizer files
            tok_mod.extract_metadata(kv, tmp)
            for p in sorted(q for q in (tmp / "tokenizer").iterdir() if q.is_file()):
                w.add_file(f"tokenizer/{p.name}", str(p))

            # Single pass over shards: stream NVFP4/Q8_0 experts directly into `experts` section,
            # while spooling all non-expert dense tensors into a temporary dense file (~10 GB max).
            blob_size = expert_blob_bytes(n_embd, n_ff_exp, expert_format)
            exp_type_id = TYPE_ID[expert_format.upper()]
            layout_lines = [f"# experts v7 (n_expert {n_expert})"]
            dense_spool = tmp / "dense_spool.bin"
            dense_records: list[tuple[str, str, int, list[int], int, int]] = []  # (name, type_name, type_id, ne, spool_off, nbytes)
            dense_pos = 0
            exp_offset = 0
            seen_dense_names: set[str] = set()

            with open(dense_spool, "wb") as df:
                def expert_chunks():
                    nonlocal dense_pos, exp_offset
                    for si, sname in enumerate(ordered_shards, 1):
                        sp = provider.acquire(sname)
                        try:
                            data_base, hdr = _read_safetensors_header(sp)
                            # 1) Spool all non-expert tensors present in this shard
                            for k in sorted(shard_keys.get(sname, [])):
                                if k in GLOBAL_TENSORS:
                                    bname, kind = GLOBAL_TENSORS[k]
                                else:
                                    lm = LAYER_RE.match(k)
                                    if not lm:
                                        continue
                                    lid, suf = int(lm.group(1)), lm.group(2)
                                    if lid >= n_layers or EXPERT_RE.match(k):
                                        continue
                                    if suf in LAYER_COMMON:
                                        bsuf, kind = LAYER_COMMON[suf]
                                    elif idx_types[lid] == 1 and suf in LAYER_INDEXER:
                                        bsuf, kind = LAYER_INDEXER[suf]
                                    elif lid < n_dense and suf in LAYER_DENSE_MLP:
                                        bsuf, kind = LAYER_DENSE_MLP[suf]
                                    elif lid >= n_dense and suf in LAYER_MOE_DENSE:
                                        bsuf, kind = LAYER_MOE_DENSE[suf]
                                    else:
                                        continue
                                    bname = f"blk.{lid}.{bsuf}"
                                if bname in seen_dense_names:
                                    continue
                                raw, tname, ne = _encode_dense_tensor(sp, data_base, hdr[k], kind, dense_format)
                                df.write(raw)
                                dense_records.append((bname, tname, TYPE_ID[tname], ne, dense_pos, len(raw)))
                                dense_pos += len(raw)
                                seen_dense_names.add(bname)

                            # 2) Stream routed experts of any MoE layer owned by this shard
                            owned_moe = sorted(l for l in shard_layers.get(sname, set()) if l >= n_dense)
                            for lid in owned_moe:
                                layout_lines.append(
                                    f"{lid} {exp_type_id} {exp_type_id} {exp_offset} {blob_size} {exp_type_id}"
                                )
                                for e in range(n_expert):
                                    blob = _quantize_expert(sp, data_base, hdr, lid, e, expert_format)
                                    if len(blob) != blob_size:
                                        raise S.ConvertError(
                                            f"layer {lid} expert {e}: blob {len(blob)} != expected {blob_size}"
                                        )
                                    yield blob
                                exp_offset += blob_size * n_expert
                            print(f"  [{si}/{len(ordered_shards)}] {sname}: done ({time.time() - t0:.1f}s)", flush=True)
                        finally:
                            provider.release(sp)

                w.add_chunks("experts", expert_chunks())

            w.add_bytes("experts.layout", ("\n".join(layout_lines) + "\n").encode("utf-8"))

            # Verify required dense tensors were all converted
            required_global = {"token_embd.weight", "output_norm.weight", "output.weight"}
            missing = required_global - seen_dense_names
            if missing:
                raise S.ConvertError(f"missing global tensors: {sorted(missing)}")

            # Write `gguf` section aligned to TENSOR_ALIGN from the spool file
            parts = [(str(dense_spool), off, nbytes) for _, _, _, _, off, nbytes in dense_records]
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            tens = {}
            for (bname, tname, tid, ne, _, nbytes), off in zip(dense_records, offs):
                tens[bname] = {
                    "type": tname,
                    "type_id": tid,
                    "shape": ne,
                    "bytes": nbytes,
                    "offset": off,
                }

            upstream_id = base_model or hf_repo or "XingChen-AGI/Xing4.1-Flash"
            meta = {
                "format": "basalt",
                "version": 2,
                "name": pack_name,
                "arch": ARCH,
                "converter": {
                    "tool": "tools/convert/checkpoint_xing41.py",
                    "base_model": upstream_id,
                    "base_revision": provider.resolved_revision,
                    "expert_format": expert_format,
                    "dense_format": dense_format,
                    "modifications": (
                        f"Deterministic BF16 -> {expert_format.upper()} routed experts + "
                        f"{dense_format.upper()} dense projections; Layer {n_layers} MTP omitted; "
                        "no calibration, fine-tuning, or retraining."
                    ),
                },
                "gguf_kv": kv,
                "tensors": tens,
                "license": {
                    "name": "Apache License 2.0",
                    "spdx": "Apache-2.0",
                    "url": "https://www.apache.org/licenses/LICENSE-2.0",
                    "upstream": f"https://huggingface.co/{upstream_id}",
                    "copyright": "Copyright (c) 2026 China Telecom Artificial Intelligence Technology (Beijing) Co., Ltd.",
                },
            }
            meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            meta_text = meta_bytes.decode("utf-8")
            for forbidden in ("/home/", "/workspace/", "/tmp/", "local_only"):
                if forbidden in meta_text:
                    raise S.ConvertError(f"pack meta hygiene check failed: found forbidden token {forbidden!r}")
            w.add_bytes("meta", meta_bytes)
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out_path, force)
    print(f"wrote {out_path} ({out_path.stat().st_size / (1 << 30):.2f} GiB) in {time.time() - t0:.1f}s", flush=True)
    return out_path


def build(a, Job, fingerprint, die) -> None:
    """Entry point for tools/convert/convert.py --checkpoint DIR."""
    try:
        convert_xing41(
            out_path=pathlib.Path(a.out),
            checkpoint_dir=pathlib.Path(a.checkpoint),
            expert_format="nvfp4",
            dense_format="q8_0",
            name=a.name,
            force=a.force,
            stream_delete=bool(getattr(a, "stream_shards", False)),
        )
    except S.ConvertError as exc:
        die(str(exc))


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert Xing4.1-Flash BF16 safetensors directly to a .basalt pack")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=pathlib.Path, help="Local HF checkpoint directory")
    src.add_argument("--hf-repo", help="Hugging Face repo ID for 1-shard-at-a-time streaming (e.g. XingChen-AGI/Xing4.1-Flash)")
    ap.add_argument("--revision", default=None, help="Optional HF revision / commit SHA")
    ap.add_argument("--out", required=True, type=pathlib.Path, help="Output .basalt path")
    ap.add_argument("--expert-format", choices=("nvfp4", "q8_0"), default="nvfp4")
    ap.add_argument("--dense-format", choices=("q8_0", "bf16", "f32"), default="q8_0")
    ap.add_argument("--name", default=None)
    ap.add_argument("--base-model", default=None, help="Upstream HF repo ID recorded in pack metadata")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--stream-delete", action="store_true", help="Delete local shards after packing")
    args = ap.parse_args()
    convert_xing41(
        out_path=args.out,
        checkpoint_dir=args.checkpoint,
        hf_repo=args.hf_repo,
        revision=args.revision,
        expert_format=args.expert_format,
        dense_format=args.dense_format,
        name=args.name,
        base_model=args.base_model,
        force=args.force,
        stream_delete=args.stream_delete,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
