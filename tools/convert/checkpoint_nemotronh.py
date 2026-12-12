"""A nemotronh pack (NVIDIA Nemotron-H: Mamba-2, attention and latent mixture-of-experts layers) straight from a Hugging
Face safetensors checkpoint, for tools/convert/convert.py: Nemotron 3 Super and Nano (`model_type: nemotron_h`) and the
text model of Nemotron 3.5 Super VL (`nemotron_h_omni`, its `llm_config` and `language_model.` tensors).

  experts             each routed expert of the MoE layers as [up | down] in Basalt's NVFP4 blocks (type 40) and the FP32
                      tail {s_up, s_up, s_down, 0}, zero-padded to a multiple of 144 bytes (the up rows sit where a gated
                      blob's gate rows do, so each scale is in the slot the kernels read): Model Optimizer's NVFP4 codes and
                      UE4M3 scales moved bit for bit with their weight_scale_2, a BF16 checkpoint's experts rounded once
  experts.layout      one `layer 40 40 offset blob_bytes` line per MoE layer
  gguf                every other language-model tensor under the GGUF names llama.cpp gives nemotron_h_moe, so a pack
                      from a GGUF and one from a checkpoint are read alike: the projections (BF16, FP8 with one FP32
                      scale, or NVFP4) decoded and rounded once to Q8_0; the embedding BF16; norms, the Mamba-2 constants
                      (A = -exp(A_log), D, dt bias, conv1d), the router and its correction bias as F32
  tokenizer/*, meta   from config.json, generation_config.json, tokenizer.json, tokenizer_config.json, the chat template and
                      README.md

The MTP layers and the vision tower are not written. Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import pathlib
import re
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "nemotronh"
NVFP4 = 40
TYPE_ID = {"F32": 0, "Q8_0": 8, "BF16": 30}
BLOB_ALIGN = 144          # lcm(36, 16): whole NVFP4 blocks and 16-byte aligned reads, as the qwen35moe packs
EXPERTS_PER_JOB = 8
ROWS_PER_JOB = 1 << 22
E4M3 = S.fp8_e4m3_table()
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
EXPERT_RE = re.compile(r"\.mixer\.experts\.\d+\.(up_proj|down_proj)\.")
QUANT_SIDE = (".weight_scale", ".weight_scale_2", ".input_scale", ".k_scale", ".v_scale")


class Checkpoint:
    """The safetensors shards of a Nemotron-H checkpoint, its text config and the prefix of its language-model tensors."""

    def __init__(self, d):
        self.dir = pathlib.Path(d)
        cfg = self.dir / "config.json"
        if not cfg.is_file():
            raise S.ConvertError(f"{cfg} not found")
        self.config = json.loads(cfg.read_text(encoding="utf-8"))
        mt = self.config.get("model_type")
        if mt == "nemotron_h":
            self.text, self.prefix = self.config, ""
        elif mt == "nemotron_h_omni":
            self.text, self.prefix = self.config.get("llm_config") or {}, "language_model."
        else:
            raise S.ConvertError(f"config.json: model_type {mt!r}, expected 'nemotron_h' or 'nemotron_h_omni'")
        if self.text.get("model_type") != "nemotron_h":
            raise S.ConvertError("the text config is not nemotron_h")
        self.shards = sorted(p for p in self.dir.glob("*.safetensors"))
        if not self.shards:
            raise S.ConvertError(f"{self.dir}: no .safetensors shards")
        self.t: dict[str, tuple[pathlib.Path, int, str, list[int], int]] = {}
        self.order: list[str] = []
        for p in self.shards:
            head, base = S.read_safetensors_header(p)
            for k, v in sorted(((k, v) for k, v in head.items() if k != "__metadata__"), key=lambda kv: kv[1]["data_offsets"][0]):
                if not k.startswith(self.prefix):
                    continue
                a, b = v["data_offsets"]
                self.t[k] = (p, base + a, v["dtype"], list(v["shape"]), b - a)
                self.order.append(k)

    def has(self, name: str) -> bool:
        return self.prefix + name in self.t

    def entry(self, name: str):
        key = self.prefix + name
        if key not in self.t:
            raise S.ConvertError(f"missing tensor {key}")
        return self.t[key]

    def raw(self, name: str) -> np.ndarray:
        p, off, _, _, n = self.entry(name)
        return np.fromfile(p, dtype=np.uint8, count=n, offset=off)

    def scalar(self, name: str) -> np.float32:
        p, off, dt, _, n = self.entry(name)
        if dt != "F32" or n != 4:
            raise S.ConvertError(f"{name}: expected one F32 value, got {dt} of {n} bytes")
        return np.fromfile(p, dtype="<f4", count=1, offset=off)[0]

    def values(self, name: str) -> np.ndarray:
        """A BF16 or F32 tensor as float32."""
        _, _, dt, shape, _ = self.entry(name)
        raw = self.raw(name)
        if dt == "F32":
            return raw.view("<f4").reshape(shape).astype(np.float32)
        if dt == "BF16":
            return S._bf16_to_f32(raw.view("<u2")).reshape(shape)
        raise S.ConvertError(f"{name}: expected F32 or BF16, got {dt}")


def _req(d: dict, key: str):
    if not isinstance(d, dict) or d.get(key) is None:
        raise S.ConvertError(f"config: missing required key {key!r}")
    return d[key]


# a layer's kind as a pattern letter: the 3.x configs spell the pattern as a string, the 3.5 ones as a list of names
# (newer transformers name the Mamba-2 layers linear_attention and the attention ones full_attention)
KIND_NAMES = {"mamba": "M", "linear_attention": "M", "moe": "E", "attention": "*", "full_attention": "*", "mlp": "-"}


def _kinds(text: dict, string_key: str, list_key: str) -> str:
    if text.get(list_key) is not None:
        names = text[list_key]
        if not isinstance(names, list) or any(k not in KIND_NAMES for k in names):
            raise S.ConvertError(f"config: {list_key} {names!r} names a layer kind other than {sorted(KIND_NAMES)}")
        return "".join(KIND_NAMES[k] for k in names)
    return str(text.get(string_key) or "")


def experts_in(text: dict, l: int, mtp: bool) -> int:
    """The experts layer `l` holds: a pruned checkpoint's num_experts_per_layer (main stack only), else n_routed_experts."""
    per = text.get("num_experts_per_layer") or {}
    return int(per.get(str(l), _req(text, "n_routed_experts")) if not mtp else _req(text, "n_routed_experts"))


# a padded router row: its correction bias keeps it out of every top-k
PAD_BIAS = -1e30


def expert_io(width: int) -> int:
    """The experts' stored width: `width` rounded up to whole 256-value tiles."""
    return -(-width // 256) * 256


def mtp_pattern(text: dict) -> str:
    """The MTP layers' kinds after the main stack ('' without them)."""
    n = int(text.get("num_nextn_predict_layers") or 0)
    if n <= 0:
        return ""
    p = _kinds(text, "mtp_hybrid_override_pattern", "mtp_layers_block_type")
    if not p or set(p) - set("ME*-"):
        raise S.ConvertError(f"config: MTP layer kinds {p!r} with {n} next-n layer(s)")
    return p


def pattern(text: dict) -> str:
    p = _kinds(text, "hybrid_override_pattern", "layers_block_type")
    if not p:
        raise S.ConvertError("config: missing required key 'hybrid_override_pattern' (or 'layers_block_type')")
    if len(p) != int(text.get("num_hidden_layers") or len(p)) or set(p) - set("ME*-"):
        raise S.ConvertError(f"config: layer kinds {p!r} do not fit num_hidden_layers")
    return p


# ------------------------------------------------------------------ dense tensors
def _source(ck: Checkpoint, w: str) -> tuple:
    """How a projection's values are read: ("bf16", entry) | ("fp8", entry, scale entry) | ("nvfp4", codes, scales, s2)."""
    p, off, dt, shape, n = ck.entry(w)
    base = w[:-len("weight")]
    if dt == "BF16":
        return ("bf16", str(p), off, shape)
    if dt == "F8_E4M3":
        return ("fp8", str(p), off, shape, float(ck.scalar(base + "weight_scale")))
    if dt == "U8":
        sp, soff, sdt, sshape, sn = ck.entry(base + "weight_scale")
        if sdt != "F8_E4M3":
            raise S.ConvertError(f"{w}: NVFP4 codes with a {sdt} block scale")
        return ("nvfp4", str(p), off, shape, str(sp), soff, sshape, float(ck.scalar(base + "weight_scale_2")))
    raise S.ConvertError(f"{w}: a projection stored as {dt}")


def _rows(src: tuple, r0: int, n: int) -> np.ndarray:
    """Rows [r0, r0 + n) of a projection as float32."""
    kind = src[0]
    if kind == "bf16":
        _, p, off, (rows, cols) = src
        u = np.fromfile(p, dtype="<u2", count=n * cols, offset=off + 2 * r0 * cols)
        return S._bf16_to_f32(u).reshape(n, cols)
    if kind == "fp8":
        _, p, off, (rows, cols), scale = src
        c = np.fromfile(p, dtype=np.uint8, count=n * cols, offset=off + r0 * cols)
        return (E4M3[c] * np.float32(scale)).reshape(n, cols)
    _, p, off, (rows, half), sp, soff, (srows, scols), s2 = src
    cols = half * 2
    c = np.fromfile(p, dtype=np.uint8, count=n * half, offset=off + r0 * half).reshape(n, half)
    sc = np.fromfile(sp, dtype=np.uint8, count=n * scols, offset=soff + r0 * scols).reshape(n, scols)
    v = np.empty((n, cols), np.float32)
    v[:, 0::2], v[:, 1::2] = E2M1[c & 0x0F], E2M1[c >> 4]
    return v * np.repeat(E4M3[sc], 16, axis=1) * np.float32(s2)


class Tensor:
    def __init__(self, name: str, type_name: str, ne: list[int], how: str, src):
        self.name, self.type_name, self.ne, self.how, self.src = name, type_name, ne, how, src
        self.type_id = TYPE_ID[type_name]

    def expected_bytes(self) -> int:
        n = int(np.prod(self.ne))
        return {"F32": 4 * n, "BF16": 2 * n, "Q8_0": n // 32 * 34}[self.type_name]


# checkpoint name after `backbone.layers.N.` -> (GGUF name after `blk.N.`, form)
LAYER = {
    "norm.weight": ("attn_norm.weight", "F32"),
    "mixer.in_proj.weight": ("ssm_in.weight", "Q8_0"),
    "mixer.out_proj.weight": ("ssm_out.weight", "Q8_0"),
    "mixer.conv1d.weight": ("ssm_conv1d.weight", "conv"),
    "mixer.conv1d.bias": ("ssm_conv1d.bias", "F32"),
    "mixer.dt_bias": ("ssm_dt.bias", "F32"),
    "mixer.A_log": ("ssm_a", "a"),
    "mixer.D": ("ssm_d", "d"),
    "mixer.norm.weight": ("ssm_norm.weight", "norm_groups"),
    "mixer.q_proj.weight": ("attn_q.weight", "Q8_0"),
    "mixer.k_proj.weight": ("attn_k.weight", "Q8_0"),
    "mixer.v_proj.weight": ("attn_v.weight", "Q8_0"),
    "mixer.o_proj.weight": ("attn_output.weight", "Q8_0"),
    "mixer.gate.weight": ("ffn_gate_inp.weight", "F32"),
    "mixer.gate.e_score_correction_bias": ("exp_probs_b.bias", "F32"),
    "mixer.fc1_latent_proj.weight": ("ffn_latent_down.weight", "Q8_0"),
    "mixer.fc2_latent_proj.weight": ("ffn_latent_up.weight", "Q8_0"),
    "mixer.shared_experts.up_proj.weight": ("ffn_up_shexp.weight", "Q8_0"),
    "mixer.shared_experts.down_proj.weight": ("ffn_down_shexp.weight", "Q8_0"),
    "mixer.up_proj.weight": ("ffn_up.weight", "Q8_0"),
    "mixer.down_proj.weight": ("ffn_down.weight", "Q8_0"),
}
# the MTP block's own tensors, after `mtp.layers.N.`, the GGUF name after `blk.(n_layers + N).` (llama.cpp's next-n names)
NEXTN = {
    "eh_proj.weight": ("nextn.eh_proj.weight", "Q8_0"),
    "enorm.weight": ("nextn.enorm.weight", "F32"),
    "hnorm.weight": ("nextn.hnorm.weight", "F32"),
    "final_layernorm.weight": ("nextn.shared_head_norm.weight", "F32"),
}
GLOBAL = {
    "backbone.embeddings.weight": ("token_embd.weight", "BF16"),
    "backbone.norm_f.weight": ("output_norm.weight", "F32"),
    "lm_head.weight": ("output.weight", "Q8_0"),
}


class Plan:
    """Every non-expert `gguf` tensor of the pack."""

    def __init__(self, ck: Checkpoint):
        self.ck = ck
        tx = ck.text
        self.kinds = pattern(tx)
        self.mtp_kinds = mtp_pattern(tx)
        self.groups = int(_req(tx, "n_groups"))
        self.tensors: dict[str, Tensor] = {}
        unknown = []
        for full in ck.order:
            k = full[len(ck.prefix):]
            if EXPERT_RE.search(k) or k.endswith(QUANT_SIDE):
                continue
            if k in GLOBAL:
                self._add(GLOBAL[k][0], GLOBAL[k][1], k)
                continue
            m = re.match(r"mtp\.layers\.(\d+)\.(.+)$", k)
            if m:
                if not self.mtp_kinds:
                    continue
                blk = len(self.kinds) + int(m.group(1))
                if m.group(2) in NEXTN:
                    gname, form = NEXTN[m.group(2)]
                elif m.group(2) in LAYER:
                    gname, form = LAYER[m.group(2)]
                else:
                    unknown.append(k)
                    continue
                self._add(f"blk.{blk}.{gname}", form, k)
                continue
            m = re.match(r"backbone\.layers\.(\d+)\.(.+)$", k)
            if not m or m.group(2) not in LAYER:
                unknown.append(k)
                continue
            gname, form = LAYER[m.group(2)]
            self._add(f"blk.{m.group(1)}.{gname}", form, k, int(m.group(1)))
        if unknown:
            raise S.ConvertError(f"{len(unknown)} tensors this converter does not know: " + ", ".join(unknown[:6]))
        self._check()

    def _add(self, name: str, form: str, src: str, layer: int = -1):
        _, _, dt, shape, _ = self.ck.entry(src)
        n_all = int(self.ck.text.get("n_routed_experts") or 0)
        if layer >= 0 and src.endswith(("mixer.gate.weight", "mixer.gate.e_score_correction_bias")):
            # a pruned layer's router: its rows are the layer's experts, padded to n_routed_experts
            n = experts_in(self.ck.text, layer, False)
            if shape[0] != n or n > n_all:
                raise S.ConvertError(f"{src}: {shape[0]} rows for the layer's {n} experts of {n_all}")
            if n < n_all:
                how = "router" if src.endswith("weight") else "router_bias"
                ne = [shape[1], n_all] if how == "router" else [n_all]
                self.tensors[name] = Tensor(name, "F32", ne, how, src)
                return
        if form == "Q8_0":
            s = _source(self.ck, src)
            rows = shape[0]
            cols = shape[1] * (2 if dt == "U8" else 1)
            if cols % 32:
                raise S.ConvertError(f"{src}: {cols} columns is not whole Q8_0 blocks")
            self.tensors[name] = Tensor(name, "Q8_0", [cols, rows], "q8", s)
        elif form == "BF16":
            if dt != "BF16":
                raise S.ConvertError(f"{src}: expected BF16, got {dt}")
            self.tensors[name] = Tensor(name, "BF16", list(reversed(shape)), "bf16", src)
        elif form == "conv":                      # [channels, 1, kernel] -> GGUF [kernel, channels]
            self.tensors[name] = Tensor(name, "F32", [shape[2], shape[0]], "f32", src)
        elif form in ("a", "d"):                  # [heads] -> GGUF [1, heads]
            self.tensors[name] = Tensor(name, "F32", [1, shape[0]], form, src)
        elif form == "norm_groups":               # [inner] -> GGUF [inner / groups, groups]
            self.tensors[name] = Tensor(name, "F32", [shape[0] // self.groups, self.groups], "f32", src)
        else:
            self.tensors[name] = Tensor(name, "F32", list(reversed(shape)), "f32", src)

    def _check(self):
        need = ["token_embd.weight", "output_norm.weight", "output.weight"]
        n = len(self.kinds)
        if self.mtp_kinds:
            need += [f"blk.{n}.nextn.eh_proj.weight", f"blk.{n}.nextn.enorm.weight", f"blk.{n}.nextn.hnorm.weight",
                     f"blk.{n + len(self.mtp_kinds) - 1}.nextn.shared_head_norm.weight"]
        for l, k in enumerate(self.kinds + self.mtp_kinds):
            need.append(f"blk.{l}.attn_norm.weight")
            if k == "M":
                need += [f"blk.{l}.{s}" for s in ("ssm_in.weight", "ssm_out.weight", "ssm_conv1d.weight", "ssm_conv1d.bias",
                                                  "ssm_dt.bias", "ssm_a", "ssm_d", "ssm_norm.weight")]
            elif k == "*":
                need += [f"blk.{l}.{s}" for s in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight")]
            elif k == "E":
                need += [f"blk.{l}.{s}" for s in ("ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_up_shexp.weight",
                                                  "ffn_down_shexp.weight")]
                if self.ck.text.get("moe_latent_size"):
                    need += [f"blk.{l}.ffn_latent_down.weight", f"blk.{l}.ffn_latent_up.weight"]
            else:
                need += [f"blk.{l}.ffn_up.weight", f"blk.{l}.ffn_down.weight"]
        missing = [n for n in need if n not in self.tensors]
        if missing:
            raise S.ConvertError(f"the checkpoint lacks {len(missing)} tensors the pack needs: " + ", ".join(missing[:8]))

    def float_bytes(self, name: str) -> bytes:
        t = self.tensors[name]
        if t.how == "bf16":
            return self.ck.raw(t.src).tobytes()
        x = self.ck.values(t.src).astype(np.float32)
        if t.how == "a":
            x = -np.exp(x)
        elif t.how == "router":
            x = np.pad(x.reshape(-1, t.ne[0]), ((0, t.ne[1] - x.size // t.ne[0]), (0, 0)))
        elif t.how == "router_bias":
            x = np.pad(x.reshape(-1), (0, t.ne[0] - x.size), constant_values=PAD_BIAS)
        x = np.ascontiguousarray(x.reshape(-1), dtype="<f4")
        if not np.isfinite(x).all():
            raise S.ConvertError(f"{name} has a non-finite value")
        return x.tobytes()

    def chunks(self, name: str, pool, depth: int = 16):
        t = self.tensors[name]
        cols, rows = t.ne
        step = max(32, ROWS_PER_JOB // cols)
        jobs = (("q8", t.src, r0, min(step, rows - r0)) for r0 in range(0, rows, step))
        for b in S.bounded_imap(pool, _job, jobs, depth):
            if isinstance(b, str):
                raise S.ConvertError(f"{name}: {b}")
            yield b


# ------------------------------------------------------------------ experts
class Experts:
    """The `experts` section: per MoE layer, n_routed_experts blobs [up | down] in NVFP4 with their FP32 tail. The
    experts' width is stored rounded up to whole 256-value tiles, which the grouped kernels read: the up rows gain zero
    columns and the down part zero rows."""

    def __init__(self, ck: Checkpoint, kinds: str, mtp_kinds: str = ""):
        tx = ck.text
        self.ck = ck
        self.n_main = len(kinds)
        self.n_expert = int(_req(tx, "n_routed_experts"))
        self.ff = int(_req(tx, "moe_intermediate_size"))
        self.width = int(tx.get("moe_latent_size") or _req(tx, "hidden_size"))
        self.width_io = expert_io(self.width)
        up_b = self.ff * S.nvfp4_row_bytes(self.width_io)
        down_b = self.width_io * S.nvfp4_row_bytes(self.ff)
        self.rows_bytes = up_b + down_b
        raw = up_b + down_b + 16
        self.blob = -(-raw // BLOB_ALIGN) * BLOB_ALIGN
        self.layers, offset = [], 0
        for l, k in enumerate(kinds + mtp_kinds):
            if k != "E":
                continue
            self.layers.append((l, offset))
            offset += self.blob * self.n_expert
        self.total = offset
        self.nvfp4 = ck.entry(self._prefix(self.layers[0][0]) + "mixer.experts.0.up_proj.weight")[2] == "U8"

    def _prefix(self, l: int) -> str:
        """The checkpoint names of pack layer `l`: the main stack's, or the MTP block's after it."""
        return f"backbone.layers.{l}." if l < self.n_main else f"mtp.layers.{l - self.n_main}."

    def layout_text(self) -> bytes:
        head = (f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {self.n_expert}, total {self.total}); "
                f"a blob is [up | down] and ends in FP32 {{s_up, s_up, s_down, 0}}\n")
        return (head + "".join(f"{l} {NVFP4} {NVFP4} {off} {self.blob}\n" for l, off in self.layers)).encode()

    def _spec(self, l: int, e: int):
        out = []
        for role, rows, cols in (("up_proj", self.ff, self.width), ("down_proj", self.width, self.ff)):
            p = f"{self._prefix(l)}mixer.experts.{e}.{role}."
            wp, woff, dt, shape, wn = self.ck.entry(p + "weight")
            if dt == "U8":
                if dt != "U8" or shape != [rows, cols // 2]:
                    raise S.ConvertError(f"{p}weight: {dt} {shape}, expected U8 {[rows, cols // 2]}")
                sp, soff, _, sshape, sn = self.ck.entry(p + "weight_scale")
                if sshape != [rows, cols // 16]:
                    raise S.ConvertError(f"{p}weight_scale: {sshape}, expected {[rows, cols // 16]}")
                out.append(("nvfp4", str(wp), woff, wn, str(sp), soff, sn, float(self.ck.scalar(p + "weight_scale_2")), rows, cols))
            else:
                if dt != "BF16" or shape != [rows, cols]:
                    raise S.ConvertError(f"{p}weight: {dt} {shape}, expected BF16 {[rows, cols]}")
                out.append(("bf16", str(wp), woff, wn, rows, cols))
        return out

    def held(self, l: int) -> int:
        """The experts pack layer `l` holds in the checkpoint; the rest of n_routed_experts are zero blobs."""
        return experts_in(self.ck.text, l, l >= self.n_main)

    def chunks(self, pool, depth: int = 8):
        def jobs():
            for l, _ in self.layers:
                n = self.held(l)
                for e0 in range(0, self.n_expert, EXPERTS_PER_JOB):
                    yield ("experts", [(l, e, self._spec(l, e) if e < n else None)
                                       for e in range(e0, min(self.n_expert, e0 + EXPERTS_PER_JOB))], self.blob, self.width_io,
                           self.rows_bytes)
        for b in S.bounded_imap(pool, _job, jobs(), depth):
            if isinstance(b, str):
                raise S.ConvertError(b)
            yield b


def _job(args):
    kind = args[0]
    if kind == "q8":
        _, src, r0, n = args
        v = _rows(src, r0, n)
        if not np.isfinite(v).all():
            return f"rows {r0}..{r0 + n}: a non-finite value"
        return S.q8_0(v.reshape(-1))
    if kind == "experts":
        _, batch, blob, width_io, rows_bytes = args
        out = []
        for l, e, spec in batch:
            if spec is None:   # a pruned layer's missing expert: zero rows (its router row is never picked), unit scales
                t = np.array([1.0, 1.0, 1.0, 0.0], dtype="<f4").tobytes()
                out.append(bytes(rows_bytes) + t + bytes(blob - rows_bytes - len(t)))
                continue
            parts, tail = [], []
            for role, s in enumerate(spec):
                if s[0] == "nvfp4":
                    _, wp, woff, wn, sp, soff, sn, s2, rows, cols = s
                    codes = np.fromfile(wp, dtype=np.uint8, count=wn, offset=woff).reshape(rows, cols // 2)
                    sc = np.fromfile(sp, dtype=np.uint8, count=sn, offset=soff).reshape(rows, cols // 16)
                    if (sc & 0x80).any() or (sc == 0x7F).any():
                        return f"layer {l} expert {e}: a UE4M3 scale with the sign bit set or NaN"
                else:
                    _, wp, woff, wn, rows, cols = s
                    x = S._bf16_to_f32(np.fromfile(wp, dtype="<u2", count=wn // 2, offset=woff)).reshape(rows, cols)
                    if not np.isfinite(x).all():
                        return f"layer {l} expert {e}: a non-finite value"
                    codes, sc, s2 = C.nvfp4_quantize(x)
                # up: zero columns up to the stored width; down: zero rows (a zero scale decodes to zero)
                rows, cols2 = codes.shape
                if role == 0 and cols2 * 2 < width_io:
                    codes = np.pad(codes, ((0, 0), (0, width_io // 2 - cols2)))
                    sc = np.pad(sc, ((0, 0), (0, width_io // 16 - sc.shape[1])))
                elif role == 1 and rows < width_io:
                    codes = np.pad(codes, ((0, width_io - rows), (0, 0)))
                    sc = np.pad(sc, ((0, width_io - rows), (0, 0)))
                parts.append(C.nvfp4_rows(codes, sc))
                tail.append(np.float32(s2))
            t = np.array([tail[0], tail[0], tail[1], 0.0], dtype="<f4")
            if not (np.isfinite(t).all() and (t[:3] > 0).all()):
                return f"layer {l} expert {e}: a weight_scale_2 that is not finite and positive: {t[:3].tolist()}"
            b = np.concatenate(parts).tobytes() + t.tobytes()
            out.append(b + bytes(blob - len(b)))
        return b"".join(out)
    return f"unknown job {kind}"


# ------------------------------------------------------------------ metadata
def tokenizer_kv(ck: Checkpoint) -> dict:
    """The byte-level BPE vocabulary in GGUF keys, with llama.cpp's pre-tokenizer name for this split (`pixtral`)."""
    d = ck.dir
    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    model = tj.get("model", {})
    if model.get("type") != "BPE":
        raise S.ConvertError(f"tokenizer.json: a {model.get('type')} model; expected BPE")
    n_vocab = int(_req(ck.text, "vocab_size"))
    rev = {int(i): t for t, i in model["vocab"].items()}
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    for i, a in added.items():
        rev[i] = a["content"]
    tokens, types = [], []
    for i in range(n_vocab):
        if i not in rev:
            tokens.append(f"[PAD{i}]")
            types.append(C.UNUSED)
            continue
        tokens.append(rev[i])
        types.append((C.CONTROL if added[i].get("special") else C.USER_DEFINED) if i in added else C.NORMAL)
    ids = {t: i for i, t in enumerate(tokens)}

    def tok(key):
        v = tcfg.get(key)
        v = v.get("content") if isinstance(v, dict) else v
        return ids.get(v) if v else None

    kv = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "pixtral", "tokenizer.ggml.tokens": tokens,
          "tokenizer.ggml.token_type": types,
          "tokenizer.ggml.merges": [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]}
    for k, v in (("bos", tok("bos_token")), ("eos", tok("eos_token")), ("padding", tok("pad_token"))):
        if v is not None:
            kv[f"tokenizer.ggml.{k}_token_id"] = int(v)
    kv["tokenizer.ggml.add_bos_token"] = bool(tcfg.get("add_bos_token", False))
    tmpl = d / "chat_template.jinja"
    if tmpl.is_file():
        kv["tokenizer.chat_template"] = tmpl.read_text(encoding="utf-8")
    elif isinstance(tcfg.get("chat_template"), str):
        kv["tokenizer.chat_template"] = tcfg["chat_template"]
    return kv


def model_kv(ck: Checkpoint, name: str, kinds: str, mtp_kinds: str = "") -> dict:
    tx = ck.text
    moe = "E" in kinds
    P = ("nemotron_h_moe" if moe else "nemotron_h") + "."
    d = ck.dir
    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
    card = C.front_matter(d / "README.md")
    heads = int(_req(tx, "mamba_num_heads"))
    kv = {"general.architecture": P[:-1], "general.type": "model", "general.name": name}
    if card.get("license_name") or card.get("license"):
        kv["general.license.name"] = card.get("license_name") or card.get("license")
    if "temperature" in gen:
        kv["general.sampling.temp"] = C.f32(gen["temperature"])
    if "top_p" in gen:
        kv["general.sampling.top_p"] = C.f32(gen["top_p"])
    ff = [int(tx.get("moe_intermediate_size", 0)) if k == "E" else int(tx.get("intermediate_size", 0)) if k == "-" else 0 for k in kinds]
    kv.update({
        P + "block_count": len(kinds),
        P + "context_length": int(_req(tx, "max_position_embeddings")),
        P + "embedding_length": int(_req(tx, "hidden_size")),
        P + "feed_forward_length": ff,
        P + "attention.head_count": int(_req(tx, "num_attention_heads")),
        P + "attention.head_count_kv": [int(_req(tx, "num_key_value_heads")) if k == "*" else 0 for k in kinds],
        P + "rope.freq_base": C.f32(tx.get("rope_theta", 10000.0)),
        P + "attention.layer_norm_rms_epsilon": C.f32(_req(tx, "layer_norm_epsilon")),
        P + "attention.layer_norm_epsilon": C.f32(_req(tx, "layer_norm_epsilon")),
        P + "vocab_size": int(_req(tx, "vocab_size")),
        P + "rope.dimension_count": int(_req(tx, "head_dim")),
        P + "ssm.conv_kernel": int(_req(tx, "conv_kernel")),
        P + "ssm.state_size": int(_req(tx, "ssm_state_size")),
        P + "ssm.group_count": int(_req(tx, "n_groups")),
        P + "ssm.inner_size": heads * int(_req(tx, "mamba_head_dim")),
        P + "ssm.time_step_rank": heads,
        P + "attention.key_length": int(_req(tx, "head_dim")),
        P + "attention.value_length": int(_req(tx, "head_dim")),
        "general.file_type": NVFP4 if moe else TYPE_ID["Q8_0"],
        "general.quantization_version": 2,
    })
    if moe:
        kv.update({
            P + "expert_used_count": int(_req(tx, "num_experts_per_tok")),
            P + "expert_group_count": int(tx.get("n_group", 1)),
            P + "expert_group_used_count": int(tx.get("topk_group", 1)),
            P + "expert_feed_forward_length": int(_req(tx, "moe_intermediate_size")),
            P + "expert_shared_feed_forward_length": int(_req(tx, "moe_shared_expert_intermediate_size")),
            P + "expert_count": int(_req(tx, "n_routed_experts")),
            P + "expert_shared_count": int(tx.get("n_shared_experts", 1)),
            P + "expert_weights_norm": bool(tx.get("norm_topk_prob", True)),
            P + "expert_weights_scale": C.f32(tx.get("routed_scaling_factor", 1.0)),
        })
        if tx.get("moe_latent_size"):
            kv[P + "moe_latent_size"] = int(tx["moe_latent_size"])
    if mtp_kinds:   # the MTP block, after the main stack's block_count layers
        kv[P + "nextn_predict_layers"] = int(_req(tx, "num_nextn_predict_layers"))
        kv[P + "nextn_layer_kinds"] = mtp_kinds
    kv.update(tokenizer_kv(ck))
    return kv


METHODS = {
    "q8": "BF16, FP8 (E4M3 x one FP32 weight_scale) or NVFP4 (E2M1 x UE4M3 per 16 x FP32 weight_scale_2) -> float32 -> Q8_0 "
          "(ggml reference rounding)",
    "bf16": "BF16 as stored",
    "f32": "BF16 or F32 widened to F32 (conv1d [channels, 1, kernel] read as [channels, kernel])",
    "a": "A = -exp(A_log), F32",
    "d": "D as F32",
    "router": "a pruned layer's router rows as F32, zero rows up to n_routed_experts",
    "router_bias": f"a pruned layer's correction bias as F32, {PAD_BIAS:g} up to n_routed_experts (never picked)",
}


def build(a, Job, fingerprint, die) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = Checkpoint(a.checkpoint)
        plan = Plan(ck)
        kinds = plan.kinds
        experts = Experts(ck, kinds, plan.mtp_kinds) if "E" in kinds else None
        name = a.name or ck.dir.name
        kv = model_kv(ck, name, kinds, plan.mtp_kinds)
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            if experts is not None:
                job.chunks("experts", experts.chunks(pool), experts.total)
                job.bytes("experts.layout", experts.layout_text())
            t0 = time.time()
            parts, names = [], []
            for n, info in plan.tensors.items():
                parts.append(Stream(info.expected_bytes(), plan.chunks(n, pool)) if info.type_name == "Q8_0" else plan.float_bytes(n))
                names.append(n)
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t0)
            tens = {n: {"type": plan.tensors[n].type_name, "type_id": plan.tensors[n].type_id,
                        "shape": [int(x) for x in plan.tensors[n].ne], "bytes": plan.tensors[n].expected_bytes(), "offset": off}
                    for n, off in zip(names, offs)}
            P = kv["general.architecture"] + "."
            geometry = {k[len(P):]: v for k, v in kv.items() if k.startswith(P)}
            geometry["layer_kinds"] = kinds
            if plan.mtp_kinds:
                geometry["nextn_layer_kinds"] = plan.mtp_kinds
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.shards],
                "gguf_kv": kv, "tensors": tens, "geometry": geometry,
                "license": {"name": kv.get("general.license.name", "see the model card")},
                "hf_config": ck.config,
                "checkpoint": {
                    "dir": ck.dir.name,
                    "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                    "experts": ("Model Optimizer NVFP4 up / down codes and UE4M3 scales moved bit for bit into type 40, "
                                "FP32 tail {s_up, s_up, s_down, 0} from weight_scale_2" if experts is not None and experts.nvfp4 else
                                "BF16 up / down rounded once to NVFP4 (type 40), FP32 tail {s_up, s_up, s_down, 0}") +
                               ("; the MTP block's BF16 experts rounded once to NVFP4" if plan.mtp_kinds else ""),
                    "not_written": "the vision tower",
                    "transforms": {k: METHODS[k] for k in sorted({t.how for t in plan.tensors.values()})},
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
