"""The engine's mtp/* sections for a Qwen4 GGUF that keeps llama.cpp's next-n block.

The GGUF's last block is the draft layer. Its tensors are renamed to the engine's mtp/dense names, its merged
hyper-connection injections split by `arch/qwen4exp.py`, its `nextn.eh_proj` row split into the two 2048-wide
halves (`torch.cat([fc_embedding, fc_hidden], dim=1)` in llama.cpp's converter), and its routed experts quantized
to Q2_0 blobs. The official pack keeps six `input_mix_weight_*` rows in `hc_fp8`; here they stay in mtp/dense as
BF16 so `tools/convert/hc8.py` can build their 8-bit copies.
"""
from __future__ import annotations

import hashlib
import multiprocessing
from pathlib import Path

import numpy as np

import ggufq
import model_sections as S

P = "qwen4exp."
# the source types `S._dequantize` (ggufq) can decode; the drafter's rows are read as floats
_DEQUANTIZABLE = frozenset({"F32", "F16", "BF16"}) | frozenset(t.name for t in ggufq._type_traits)
ALIGN = 256


# (target, source without `blk.N.`, kind); rows/cols are the engine's, i.e. (ne1, ne0) of the source tensor.
_DENSE_SPECS = (
    ("fc_embedding.weight", "nextn.eh_proj.weight", "q8_0"),
    ("fc_hidden.weight", "nextn.eh_proj.weight", "q8_0"),
    ("self_attn.q_proj.weight", "attn_q.weight", "q8_0"),
    ("self_attn.k_proj.weight", "attn_k.weight", "q8_0"),
    ("self_attn.v_proj.weight", "attn_v.weight", "q8_0"),
    ("self_attn.o_proj.weight", "attn_output.weight", "q8_0"),
    ("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight", "q8_0"),
    ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight", "q8_0"),
    ("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight", "q8_0"),
    ("pre_fc_norm_embedding.weight", "nextn.enorm.weight", "f32"),
    ("pre_fc_norm_hidden.weight", "nextn.hnorm.weight", "f32"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight", "f32"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight", "f32"),
    ("hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight", "f32"),
    ("attn_hyper_connection.hc_norm.weight", "hc_attn_norm.weight", "f32"),
    ("mlp_hyper_connection.hc_norm.weight", "hc_ffn_norm.weight", "f32"),
    ("mlp.gate.weight", "ffn_gate_inp.weight", "bf16"),
    ("mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight", "bf16"),
    ("attn_hyper_connection.block_inject_weight.weight", "hc_attn_inject.weight", "bf16"),
    ("mlp_hyper_connection.block_inject_weight.weight", "hc_ffn_inject.weight", "bf16"),
    ("attn_hyper_connection.input_mix_weight_down.weight", "hc_attn_down.weight", "bf16"),
    ("attn_hyper_connection.input_mix_weight_up.weight", "hc_attn_up.weight", "bf16"),
    ("mlp_hyper_connection.input_mix_weight_down.weight", "hc_ffn_down.weight", "bf16"),
    ("mlp_hyper_connection.input_mix_weight_up.weight", "hc_ffn_up.weight", "bf16"),
    ("hyper_connection_mixer.input_mix_weight_down.weight", "nextn.hc_head_down.weight", "bf16"),
    ("hyper_connection_mixer.input_mix_weight_up.weight", "nextn.hc_head_up.weight", "bf16"),
)
# `nextn.eh_proj` holds fc_embedding then fc_hidden in each row; these targets take one half
_HALF = {"fc_embedding.weight": 0, "fc_hidden.weight": 1}
# the shape each source tensor must have, from the GGUF's own geometry; None is whichever the engine takes
_EXPECTED = {
    "nextn.eh_proj.weight": ("n", "2n"), "attn_q.weight": ("qh", "n"), "attn_k.weight": ("kh", "n"),
    "attn_v.weight": ("kh", "n"), "attn_output.weight": ("n", "oh"), "attn_q_norm.weight": (1, "key_length"),
    "attn_k_norm.weight": (1, "value_length"), "ffn_gate_inp.weight": ("ne", "n"), "ffn_gate_inp_shexp.weight": (1, "n"),
    "ffn_gate_shexp.weight": ("ff", "n"), "ffn_up_shexp.weight": ("ff", "n"),
    "ffn_down_shexp.weight": ("n", "ff"), "hc_attn_norm.weight": (1, "d"), "hc_ffn_norm.weight": (1, "d"),
    "hc_attn_inject.weight": ("hc", "d"), "hc_ffn_inject.weight": ("hc", "d"),
    "hc_attn_down.weight": ("lr", "d"), "hc_ffn_down.weight": ("lr", "d"),
    "hc_attn_up.weight": ("d", "lr"), "hc_ffn_up.weight": ("d", "lr"),
    "nextn.hc_head_norm.weight": (1, "d"), "nextn.hc_head_down.weight": ("lr", "d"),
    "nextn.hc_head_up.weight": ("d", "lr"), "nextn.enorm.weight": (1, "n"), "nextn.hnorm.weight": (1, "d"),
}


def _rows_cols(t) -> tuple[int, int]:
    """(ne1, ne0) of a 2-D GGUF tensor, (1, ne0) of a 1-D one."""
    return (int(t.shape[1]), int(t.shape[0])) if len(t.shape) == 2 else (1, int(t.shape[0]))


def _bf16_exact(raw: np.ndarray) -> np.ndarray | None:
    """The BF16 bytes of an F32 tensor whose values are BF16's, or None when rounding is needed."""
    values = np.ascontiguousarray(raw).view("<f4")
    if not np.isfinite(values).all():
        return None
    u = values.view(np.uint32)
    if np.count_nonzero(u & np.uint32(0xFFFF)):
        return None
    return (u >> np.uint32(16)).astype("<u2")


def _convert(target: str, raw: np.ndarray, type_name: str, kind: str, compat_bf16: bool) -> bytes:
    """One mtp/dense tensor in its engine form, from the source bytes."""
    if kind == "q8_0":
        if type_name == "Q8_0":
            return np.ascontiguousarray(raw).tobytes()
        if type_name in S.FLOAT and not compat_bf16:
            raise S.ConvertError(f"{target} is {type_name} rounded to Q8_0; use --compat-bf16")
        if type_name not in S.FLOAT and not compat_bf16:
            raise S.ConvertError(f"{target} is {type_name}, but the engine reads Q8_0; use --compat-bf16 "
                                 "(rounds to nearest-even)")
        values = S._dequantize(raw, type_name)
        if values.size % 32:
            raise S.ConvertError(f"{target}: {values.size} values are not whole Q8_0 blocks of 32")
        return S.q8_0(values)
    if kind == "f32":
        if type_name == "F32":
            return np.ascontiguousarray(raw).tobytes()
        if type_name not in ("F16", "BF16") and not compat_bf16:
            raise S.ConvertError(f"{target} is {type_name}, but the engine reads F32; use --compat-bf16")
        return S._dequantize(raw, type_name).astype("<f4").tobytes()
    if kind == "bf16":
        if type_name == "BF16":
            return np.ascontiguousarray(raw).tobytes()
        if type_name == "F32":
            exact = _bf16_exact(raw)
            if exact is not None:
                return exact.tobytes()
        if not compat_bf16:
            raise S.ConvertError(f"{target} is {type_name} with values that are not BF16; use --compat-bf16 "
                                 "(rounds to nearest-even)")
        try:
            return S.bf16_bytes(raw, type_name)
        except ValueError as e:
            raise S.ConvertError(f"{target}: {e}")
    raise S.ConvertError(f"{target}: unknown mtp/dense kind {kind}")


def _expert_values(path: str, off: int, nbytes: int, type_name: str) -> np.ndarray:
    """One expert's slice, dequantized to float32."""
    raw = np.fromfile(path, dtype=np.uint8, count=nbytes, offset=off)
    if raw.size != nbytes:
        raise S.ConvertError(f"{path}: short read of an expert slice")
    return S._dequantize(raw, type_name)


def _expert_job(args):
    """One Q2_0 blob in the engine layout: gate/up interleaved by row, then the down rows (model_sections.mtp_blob)."""
    gp, go, gb, gt, up, uo, ub, ut, dp, do, db, dt, h, ff = args
    gate = _expert_values(gp, go, gb, gt).reshape(ff, h)
    up = _expert_values(up, uo, ub, ut).reshape(ff, h)
    down = _expert_values(dp, do, db, dt).reshape(h, ff)
    g = S.q2_0(np.concatenate([gate, up], axis=0).reshape(-1)).reshape(2 * ff, h // 64, 18)
    d = S.q2_0(down.reshape(-1)).reshape(h, ff // 64, 18)
    return S.mtp_blob(g, d)


class Qwen4GgufMtp:
    """The draft layer's mtp/dense, its index and mtp/experts from the GGUF's next-n block."""

    tuned = None
    tuned_sha256 = None

    def __init__(self, model, compat_bf16: bool = False):
        self.model = model
        self.compat_bf16 = compat_bf16
        kv = {}
        for g in model.files:
            for k, v in g.metadata.items():
                kv.setdefault(k, v)
        self.block_count = int(kv.get(P + "block_count", 0))
        self.nextn = int(kv.get(P + "nextn_predict_layers", 0))
        if self.nextn != 1:
            raise S.ConvertError(f"the GGUF has {self.nextn} next-n layers; the engine's mtp sections are one block")
        if self.block_count < 2:
            raise S.ConvertError(f"the GGUF has {self.block_count} blocks, no trunk block before the next-n one")
        self.layer = self.block_count - 1
        self.n_embd = int(kv.get(P + "embedding_length", 0))
        self.n_ff = int(kv.get(P + "expert_feed_forward_length", 0))
        self.n_expert = int(kv.get(P + "expert_count", 0))
        self.hc = int(kv.get(P + "hyper_connection.count", 0))
        self.low_rank = int(kv.get(P + "hyper_connection.low_rank", 0))
        self.head_count = int(kv.get(P + "attention.head_count", 0))
        self.head_count_kv = int(kv.get(P + "attention.head_count_kv", 0))
        self.key_length = int(kv.get(P + "attention.key_length", 0))
        self.value_length = int(kv.get(P + "attention.value_length", 0))
        self.dense_lines: list[str] = []
        self.dense_bytes = 0
        self._built = False
        self.records: list[dict] = []
        self._sha: str | None = None
        self._check()

    def _name(self, short: str) -> str:
        return f"blk.{self.layer}.{short}"

    def _tensor(self, short: str):
        name = self._name(short)
        if name not in self.model.where:
            raise S.ConvertError(f"the GGUF has no {name} (the next-n block's {short})")
        return self.model.where[name][1]

    def _check(self):
        """Every source tensor exists and has the shape the next-n block's geometry says; the experts are 3-D at the
        model's widths."""
        if self.n_embd <= 0 or self.n_ff <= 0 or self.n_expert <= 0:
            raise S.ConvertError("the GGUF lacks embedding_length, expert_feed_forward_length or expert_count")
        attention = {"head_count": self.head_count, "head_count_kv": self.head_count_kv,
                     "key_length": self.key_length, "value_length": self.value_length}
        if any(v <= 0 for v in attention.values()):
            raise S.ConvertError("the GGUF lacks the attention head counts or key/value lengths")
        geom = {"n": self.n_embd, "2n": 2 * self.n_embd, "ff": self.n_ff, "ne": self.n_expert,
                "hc": self.hc, "lr": self.low_rank, "d": self.n_embd * self.hc,
                "key_length": attention["key_length"], "value_length": attention["value_length"],
                "qh": attention["head_count"] * attention["key_length"] * 2,
                "kh": attention["head_count_kv"] * attention["value_length"],
                "oh": attention["head_count"] * attention["key_length"]}
        self.dense_specs = []
        for target, source, kind in _DENSE_SPECS:
            half = _HALF.get(target)
            t = self._tensor(source)
            if t.type_name not in _DEQUANTIZABLE:
                raise S.ConvertError(f"{self._name(source)} is {t.type_name}; the drafter's rows need a type this "
                                     "converter can dequantize")
            rows, cols = _rows_cols(t)
            if t.expected_bytes() is None:
                raise S.ConvertError(f"{self._name(source)} is {t.type_name}; its blocks are not whole")
            want_rows, want_cols = _EXPECTED.get(source, (None, None))
            ok = lambda value, want: want is None or value == (geom[want] if isinstance(want, str) else want)
            if not ok(rows, want_rows) or not ok(cols, want_cols):
                raise S.ConvertError(f"{self._name(source)} is {t.type_name} {list(t.shape)}; expected "
                                     f"{want_rows if want_rows is not None else 'any'} x "
                                     f"{want_cols if want_cols is not None else 'any'}")
            if half is not None:
                if cols != 2 * rows:
                    raise S.ConvertError(f"{self._name(source)}: its two halves are not equal")
                cols //= 2
            self.dense_specs.append((target, source, kind, half, rows, cols))
        shapes = {"gate": (self.n_embd, self.n_ff, self.n_expert),
                  "up": (self.n_embd, self.n_ff, self.n_expert),
                  "down": (self.n_ff, self.n_embd, self.n_expert)}
        for role, want in shapes.items():
            t = self._tensor(f"ffn_{role}_exps.weight")
            if t.type_name not in _DEQUANTIZABLE:
                raise S.ConvertError(f"{t.name} is {t.type_name}; the drafter's experts need a type this converter "
                                     "can dequantize")
            if tuple(int(d) for d in t.shape) != want or t.expected_bytes() is None \
                    or t.expected_bytes() % self.n_expert:
                raise S.ConvertError(f"{self._name(f'ffn_{role}_exps.weight')} is {t.type_name} {list(t.shape)}; "
                                     f"expected {list(want)}")
        if self.n_embd % 64 or self.n_ff % 64:
            raise S.ConvertError(f"the next-n block is {self.n_embd} wide with experts of {self.n_ff}; Q2_0 needs "
                                 "multiples of 64")
    def source_names(self) -> set[str]:
        """Every tensor of the next-n block: the ones the mtp sections carry and the ones the trunk drops."""
        prefix = f"blk.{self.layer}."
        return {n for n in self.model.where if n.startswith(prefix)}

    def _dense_bytes(self, target: str, source: str, kind: str, half, rows: int, cols: int) -> bytes:
        raw = self.model.bytes(self._name(source))
        t = self._tensor(source)
        if half is not None:
            row = raw.size // rows
            if row * rows != raw.size or row % 2:
                raise S.ConvertError(f"{self._name(source)}: {raw.size} bytes do not form {rows} rows of two halves")
            cells = np.ascontiguousarray(raw).reshape(rows, row)
            h = row // 2
            raw = cells[:, half * h:(half + 1) * h]
        data = _convert(target, np.ascontiguousarray(raw), t.type_name, kind, self.compat_bf16)
        want = {"q8_0": rows * cols // 32 * 34, "f32": rows * cols * 4, "bf16": rows * cols * 2}[kind]
        if len(data) != want:
            raise S.ConvertError(f"{target}: {len(data)} bytes, the index's {rows}x{cols} {kind} is {want}")
        dst = {"q8_0": "Q8_0", "f32": "F32", "bf16": "BF16"}[kind]
        if t.type_name != dst:
            values = S._dequantize(np.ascontiguousarray(raw).reshape(-1), t.type_name).reshape(-1)
            got = S._dequantize(np.frombuffer(data, dtype=np.uint8), dst).reshape(-1)
            self.records.append({
                "name": target, "shard": Path(self.model.where[self._name(source)][2]).name,
                "src_type": t.type_name, "dst_type": dst,
                "method": f"{t.type_name.lower()} -> {kind}" + (" (--compat-bf16)" if self.compat_bf16 else ""),
                "exact": bool(np.array_equal(got, values)),
                "max_abs_err": float(np.max(np.abs(got.astype(np.float64) - values.astype(np.float64))))
                if values.size else 0.0})
        return data

    def dense_chunks(self):
        """The dense section; each tensor starts at a multiple of 256 and fills `dense_lines`."""
        self.dense_lines = []
        off = 0
        for target, source, kind, half, rows, cols in self.dense_specs:
            data = self._dense_bytes(target, source, kind, half, rows, cols)
            pad = (-off) % ALIGN
            if pad:
                yield b"\0" * pad
                off += pad
            yield data
            self.dense_lines.append(f"{target} {kind} {rows} {cols} {off} {len(data)}")
            off += len(data)
        self.dense_bytes = off
        self._built = True

    def dense_index(self) -> bytes:
        if not self._built:
            for _ in self.dense_chunks():
                pass
        return ("\n".join(self.dense_lines) + "\n").encode("utf-8")

    @property
    def expert_bytes(self) -> int:
        return self.n_expert * 3 * (self.n_embd * self.n_ff * 18 // 64)

    def _expert_source(self, role: str):
        name = self._name(f"ffn_{role}_exps.weight")
        t = self.model.where[name][1]
        path, off, size = self.model.abs_range(name)
        per = size // self.n_expert
        if per * self.n_expert != size:
            raise S.ConvertError(f"{name}: {size} bytes do not split into {self.n_expert} experts")
        return str(path), off, per, t.type_name

    def expert_chunks(self, pool=None, depth: int = 16):
        """One Q2_0 blob per expert; with a pool, `depth` of them are made at a time."""
        gate, up, down = (self._expert_source(r) for r in ("gate", "up", "down"))
        jobs = ((gate[0], gate[1] + e * gate[2], gate[2], gate[3],
                 up[0], up[1] + e * up[2], up[2], up[3],
                 down[0], down[1] + e * down[2], down[2], down[3],
                 self.n_embd, self.n_ff) for e in range(self.n_expert))
        if pool is not None:
            yield from S.bounded_imap(pool, _expert_job, jobs, depth)
            return
        for j in jobs:
            yield _expert_job(j)

    def source_sha256(self) -> str:
        h = hashlib.sha256()
        if self._sha is None:
            h = hashlib.sha256()
            for name in sorted(self.source_names()):
                t = self.model.where[name][1]
                h.update(f"{name} {t.type_name} {list(t.shape)}\n".encode())
                h.update(np.ascontiguousarray(self.model.bytes(name)).tobytes())
            self._sha = h.hexdigest()
        return self._sha

    def from_gguf(self) -> dict:
        return {"block": self.layer, "tensors": sorted(self.source_names()), "sha256": self.source_sha256()}


def verify_gguf_mtp(src, pack, meta: dict, bad, workers: int = 16) -> set:
    """Rebuild the three sections from the source and compare them with the pack's; returns their source names."""
    mtp = meta.get("mtp") or {}
    if not str(mtp.get("from", "")).startswith("gguf"):
        return set()
    compat = bool((meta.get("conversions") or {}).get("compat_bf16", False))
    try:
        w = Qwen4GgufMtp(src, compat)
    except S.ConvertError as e:
        bad(f"mtp: {e}")
        return set()

    for name in ("mtp/dense", "mtp/dense.index", "mtp/experts"):
        if name not in pack.sections:
            bad(f"mtp: the pack has no {name}")
            return w.source_names()

    try:
        dense = hashlib.sha256()
        for b in w.dense_chunks():
            dense.update(b)
        if pack.sections["mtp/dense"][2] != dense.digest():
            bad("mtp/dense differs from the source block's rebuilt bytes")
        index = w.dense_index()
        if pack.read("mtp/dense.index") != index:
            bad("mtp/dense.index differs from the source block's rebuild")

        experts = hashlib.sha256()
        total = 0
        with multiprocessing.Pool(max(1, int(workers))) as pool:
            for b in w.expert_chunks(pool):
                experts.update(b)
                total += len(b)
        if total != w.expert_bytes:
            bad(f"mtp/experts rebuilt {total} bytes, expected {w.expert_bytes}")
        if pack.sections["mtp/experts"][1] != total or pack.sections["mtp/experts"][2] != experts.digest():
            bad("mtp/experts differs from the source experts' rebuilt bytes")
    except (S.ConvertError, ValueError) as e:
        bad(f"mtp: {e}")
    return w.source_names()
