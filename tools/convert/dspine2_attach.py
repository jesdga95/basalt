#!/usr/bin/env python3
"""The DSpine2 drafter of a DeepSeek-V4.1 release as a GGUF, in a pack (`dspine2/gguf`) or on its own.

    python3 tools/convert/dspine2_attach.py --drafter DIR --into PACK.basalt --undo-dir DIR [options]
    python3 tools/convert/dspine2_attach.py --drafter DIR --out FILE.gguf [options]
    python3 tools/convert/dspine2_attach.py --roll-back --into PACK.basalt --undo-dir DIR

  --drafter DIR      the checkpoint: config.json and its safetensors (FP8 and MXFP4 as released, or BF16)
  --into PACK        a deepseek41 pack with a BF16, Q8_0, Q6_K or Q5_K token_embd.weight and a BF16 or Q6_K
                     output.weight. No other section moves, and --roll-back restores the pack bit for bit. The section
                     also holds the pack's output matrix as IQ4_NL (`shortlist.weight`), which the drafter's first pass
                     over the vocabulary reads
  --out FILE         the GGUF alone, for ds41_dspine2_parity; without shortlist.weight that pass reads the output matrix,
                     which must then be BF16
  --keep-experts N   the N most routed experts of each stage (default 0: all); a file without them is smaller
  --ranking FILE     which those are (default: the shipped data/profiles/deepseek41-dspine2-3x128.prof)
  --expert-type T    mxfp4 (default, the released codes bit for bit), q2_0, iq2_xxs or iq2_xs
  --tail-type T      the tail's projections: mxfp8 (default) or iq4_nl
  --imatrix FILE     .npz of importance weights by tensor name, [experts of the checkpoint, inputs], for q2_0 and iq2
  --ggml-lib FILE    llama.cpp's libggml-base, which encodes iq2_xxs and iq2_xs

The other matrices are MXFP8 (released FP8 codes bit for bit, BF16 ones rounded), norms, gates and hyper-connections F32. The
checkpoint's two-hop token spine (`selected_prefix_bridge.*` but for the tail) is left out: the engine does not run it.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import multiprocessing
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from checkpoint_deepseek41 import fp8_mxfp8, fp8_values  # noqa: E402
from checkpoint_experts import mxfp4_rows, mxfp8_matrix  # noqa: E402
from convert_job import source_record  # noqa: E402
from dflash2_attach import staged_file  # noqa: E402
from dfly_attach import die, read_header  # noqa: E402
from gguf_writer import TYPE_IDS, GGUFWriter  # noqa: E402
from model_file import ModelFile, append_section, undo_append  # noqa: E402
from model_sections import ConvertError, _dequantize, bounded_imap  # noqa: E402
from quant_codecs import _bf16_to_f32, iq4_nl  # noqa: E402

SECTION = "dspine2/gguf"
SHORTLIST = "shortlist.weight"
RANKING = Path(__file__).resolve().parents[2] / "data/profiles/deepseek41-dspine2-3x128.prof"
EXPERT_TYPES = ("mxfp4", "q2_0", "iq2_xxs", "iq2_xs")
TAIL_TYPES = ("mxfp8", "iq4_nl")
GGML_ROW = {"iq2_xxs": (256, 66), "iq2_xs": (256, 74)}   # values and bytes of a block
ROWS_PER_JOB = 2048
# the types the drafter reads the pack's matrices in: values and bytes of a block
TABLE_TYPES = {"BF16": (1, 2), "Q8_0": (32, 34), "Q5_K": (256, 176), "Q6_K": (256, 210)}
HEAD_TYPES = {t: TABLE_TYPES[t] for t in ("BF16", "Q6_K")}


def q2_0_weighted(x: np.ndarray, weight: np.ndarray | None) -> bytes:
    """Rows as Q2_0 blocks (an FP16 step d, then 64 codes of d x {-1, 0, 1, 2}, d of either sign). A block already on
    such a grid comes back exactly; any other gets the step of least squared error, weighted by `weight` per column."""
    g = np.ascontiguousarray(x, np.float32).reshape(-1, 64)
    w = np.ones(x.shape[1], np.float32) if weight is None else np.asarray(weight, np.float32)
    w = np.tile(w.reshape(-1, 64), (x.shape[0], 1))

    def codes(d):
        return np.clip(np.rint(g / np.where(d == 0, np.float32(1), d)[:, None]), -1, 2).astype(np.float32)

    best_d, best_err = np.zeros(len(g), np.float32), np.full(len(g), np.inf)

    def consider(d):
        nonlocal best_d, best_err
        with np.errstate(over="ignore"):
            d = np.asarray(d, np.float32).astype(np.float16).astype(np.float32)
        r = g - codes(d) * d[:, None]
        err = np.einsum("ij,ij,ij->i", r, r, w)
        better = (err < best_err) & np.isfinite(d)
        best_d, best_err = np.where(better, d, best_d), np.where(better, err, best_err)
        return d

    hi, lo = g.max(1), g.min(1)
    for d in (-lo, hi / 2, hi, -hi, lo / 2, lo):   # the step of a block on a grid is one of these
        consider(d)
    if (best_err > 0).any():
        for base in (hi, lo):
            for f in (0.75, 0.6, 0.5, 0.42, 0.35, 0.28, 0.21):
                c = codes(consider(base * np.float32(f)))
                den = np.einsum("ij,ij,ij->i", c, c, w)
                consider(np.where(den > 0, np.einsum("ij,ij,ij->i", g, c, w) / np.maximum(den, 1e-30), 0))   # least squares
    q = (codes(best_d) + 1).astype(np.uint8).reshape(len(g), 16, 4)
    out = np.empty((len(g), 18), np.uint8)
    out[:, :2] = best_d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q[..., 0] | (q[..., 1] << 2) | (q[..., 2] << 4) | (q[..., 3] << 6)
    return out.tobytes()


class Ggml:
    """llama.cpp's own encoders."""

    def __init__(self, path: str):
        lib = ctypes.CDLL(os.path.abspath(path))
        lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                            ctypes.c_int64, ctypes.c_void_p]
        lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        self.lib = lib

    def rows(self, ty: str, x: np.ndarray, weight: np.ndarray | None) -> bytes:
        rows, cols = x.shape
        values, size = GGML_ROW[ty]
        x = np.ascontiguousarray(x, np.float32)
        w = np.ones(cols, np.float32) if weight is None else np.ascontiguousarray(weight, np.float32)
        out = np.zeros(rows * (cols // values) * size, np.uint8)
        self.lib.ggml_quantize_init(TYPE_IDS[ty.upper()])
        n = self.lib.ggml_quantize_chunk(TYPE_IDS[ty.upper()], x.ctypes.data, out.ctypes.data, 0, rows, cols, w.ctypes.data)
        if n != out.size:
            raise RuntimeError(f"ggml wrote {n} of {out.size} bytes of {ty}")
        return out.tobytes()


class Checkpoint:
    """The drafter's settings and where each of its tensors lies."""

    def __init__(self, folder: Path):
        files = sorted(folder.glob("*.safetensors"))
        if not files or not (folder / "config.json").is_file():
            die(f"{folder}: no config.json with safetensors")
        self.files = [folder / "config.json", *files]
        config = json.loads(self.files[0].read_text(encoding="utf-8"))
        own = config.get("dspine2_config") or config.get("text_config", {}).get("dspine2_config")
        if not own:
            die(f"{folder}: config.json has no dspine2_config: not a DSpine2 drafter")
        self.config = {**config, **config.get("text_config", {}), **own}
        self.where = {}
        for path in files:
            head, base = read_header(path)
            for name, v in head.items():
                self.where[name] = (str(path), base + v["data_offsets"][0], v["dtype"], v["shape"])

    def tensor(self, name: str):
        if name not in self.where:
            die(f"the drafter has no {name}")
        return self.where[name]

    def shape(self, name: str) -> list[int]:
        """[outputs, inputs] of a matrix, whatever it is stored as."""
        _, _, dtype, shape = self.tensor(name)
        return [shape[0], shape[1] * 2] if dtype == "I8" else list(shape)

    def codes(self, name: str) -> tuple[np.ndarray, np.ndarray | None]:
        path, at, dtype, shape = self.tensor(name)
        kinds = {"F8_E4M3": "u1", "I8": "u1", "F8_E8M0": "u1", "BF16": "<u2", "F32": "<f4"}
        if dtype not in kinds:
            die(f"{name} is {dtype}")
        raw = np.fromfile(path, kinds[dtype], int(np.prod(shape)), offset=at).reshape(shape)
        scaled = dtype in ("F8_E4M3", "I8")
        return raw, self.codes(name.removesuffix("weight") + "scale")[0] if scaled else None

    def values(self, name: str) -> np.ndarray:
        raw, scales = self.codes(name)
        dtype = self.tensor(name)[2]
        if dtype == "I8":
            two = np.stack([raw & 15, raw >> 4], 2).reshape(len(raw), -1)
            step = np.ldexp(np.float32(1), scales.astype(np.int32) - 127).astype(np.float32)
            v = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)[two] * np.repeat(step, 32, 1)
        else:
            v = fp8_values(raw, scales) if dtype == "F8_E4M3" else _bf16_to_f32(raw) if dtype == "BF16" else raw
        if not np.isfinite(v).all():
            die(f"{name} has a non-finite value")
        return v


_ck: Checkpoint
_ggml: Ggml | None


def _start(ck: Checkpoint, lib: str | None) -> None:
    global _ck, _ggml
    _ck, _ggml = ck, Ggml(lib) if lib else None


def _encode(job) -> bytes | str:
    """One matrix of the checkpoint, or its columns `cols`, as rows of `ty`; a message when it cannot be."""
    try:
        return _rows(*job)
    except (ConvertError, SystemExit) as e:   # an exit would leave the pool waiting
        return f"{job[0]}: {e}"


def _rows(name: str, ty: str, cols: tuple[int, int] | None, weight: np.ndarray | None) -> bytes:
    dtype = _ck.tensor(name)[2]
    if (ty, dtype) in (("mxfp4", "I8"), ("mxfp8", "F8_E4M3")):   # the released codes, moved into the engine's blocks
        raw, scales = _ck.codes(name)
        if ty == "mxfp4":
            return mxfp4_rows(raw, scales).tobytes()
        a, b = cols or (0, raw.shape[1])
        return fp8_mxfp8(np.ascontiguousarray(raw[:, a:b]), np.ascontiguousarray(scales[:, a // 32:b // 32]))
    x = _ck.values(name)
    if cols:
        x = np.ascontiguousarray(x[:, cols[0]:cols[1]])
    if ty == "mxfp8":
        return mxfp8_matrix(x)
    if ty == "iq4_nl":
        return iq4_nl(x)
    if ty == "q2_0":
        return q2_0_weighted(x, weight)
    if ty == "mxfp4":
        raise ConvertError(f"{dtype} experts are not rounded to MXFP4, pick another --expert-type")
    return _ggml.rows(ty, x, weight)


def _shortlist_rows(job) -> bytes:
    path, at, rows, cols, ty = job
    if ty == "BF16":
        return iq4_nl(_bf16_to_f32(np.fromfile(path, "<u2", rows * cols, offset=at)))
    block, size = HEAD_TYPES[ty]
    raw = np.fromfile(path, "u1", rows * cols // block * size, offset=at)
    return iq4_nl(_dequantize(raw.reshape(rows, -1), ty))


def read_ranking(path: Path, stages: int, experts: int) -> list[list[int]]:
    """A routing profile's experts of each stage, most routed first."""
    raw = path.read_bytes()
    if len(raw) < 20:
        die(f"{path}: not a routing profile")
    _, s, e, _, n = struct.unpack_from("<5I", raw)
    if (s, e) != (stages, experts) or len(raw) < 20 + 4 * n:
        die(f"{path}: a ranking of {s} x {e} experts, the drafter has {stages} x {experts}")
    order: list[list[int]] = [[] for _ in range(stages)]
    for stage, expert in np.frombuffer(raw, "<u2", 2 * n, 20).reshape(n, 2):
        order[stage].append(int(expert))
    return order


def kept_experts(a, stages: int, experts: int) -> list[list[int]]:
    keep = a.keep_experts or experts
    if not 3 <= keep <= experts:
        die(f"--keep-experts {keep}: 3 to {experts}, or 0 for all")
    if keep == experts:
        return [list(range(experts))] * stages
    order = read_ranking(Path(a.ranking), stages, experts)
    if min(map(len, order)) < keep:
        die(f"{a.ranking}: ranks fewer than {keep} experts of a stage")
    return [sorted(o[:keep]) for o in order]


def metadata(c: dict, kept: list[list[int]], tail_scale: float) -> dict[str, tuple[str, object]]:
    u32 = {"block_count": c["num_stages"], "embedding_length": c["hidden_size"], "feed_forward_length": c["moe_intermediate_size"],
           "block_size": c["block_size"], "expert_count": len(kept[0]), "expert_used_count": c["dspark_num_experts_per_tok"],
           "attention.head_count": c["num_attention_heads"], "attention.head_dim": c["head_dim"],
           "attention.sliding_window": c["sliding_window"], "attention.sparse_topk": c["sparse_topk"],
           "global_kv_layer": c["global_kv_layer"], "aux_fusion_rank": c["aux_fusion_rank"], "ctx_slot_rank": c["ctx_slot_rank"],
           "pass1_topk_cand": c["pass1_topk_cand"]}
    f32 = {"expert_weights_scale": c["routed_scaling_factor"], "swiglu_clamp": c["swiglu_limit"], "rms_norm_eps": c["rms_norm_eps"],
           "bridge_rms_norm_eps": c.get("bridge_rms_norm_eps", 1e-6), "tail_scale": tail_scale}
    if c["multi_index"] != "union_l32_l36":
        die(f"multi_index {c['multi_index']}: the engine unites the rows of layers 32 and 36")
    lists = {"target_layers": c["target_layer_ids"], "window_kv_layers": c["window_kv_layers"], "index_layers": [32, 36],
             "expert_ids": [e for stage in kept for e in stage]}
    kv: dict[str, tuple[str, object]] = {"general.architecture": ("string", "dspine2")}
    kv.update({f"dspine2.{k}": ("u32", int(v)) for k, v in u32.items()})
    kv.update({f"dspine2.{k}": ("f32", float(v)) for k, v in f32.items()})
    kv.update({f"dspine2.{k}": ("array:u32", [int(x) for x in v]) for k, v in lists.items()})
    kv["tokenizer.ggml.mask_token_id"] = ("u32", int(c["dspark_noise_token_id"]))
    return kv


class Build:
    """The GGUF's tensors, each a file of `spool` until the GGUF is written."""

    def __init__(self, a, ck: Checkpoint, pool, spool: Path):
        self.ck, self.pool, self.spool, self.gguf = ck, pool, spool, GGUFWriter()
        self.imatrix = dict(np.load(a.imatrix)) if a.imatrix else {}
        c = ck.config
        kept = kept_experts(a, c["num_stages"], c["dspark_n_routed_experts"])
        scales = ck.values("selected_prefix_bridge.fp32_controls.tail_scales")
        for k, (t, v) in metadata(c, kept, float(scales[1])).items():
            self.gguf.add(k, v, t)
        self.tensors(c, kept, a.expert_type, a.tail_type)
        if self.imatrix:
            die(f"{a.imatrix}: no matrix of --expert-type {a.expert_type} is named {sorted(self.imatrix)[0]}")

    def spooled(self, name: str, shape: list[int], ty: str, fn, jobs) -> None:
        path = self.spool / f"{len(self.gguf.tensors):04d}"
        with path.open("wb") as f:
            for b in bounded_imap(self.pool, fn, jobs, 32):
                if isinstance(b, str):
                    die(b)
                f.write(b)
        self.gguf.add_file(name, shape, ty.upper(), path)

    def f32(self, name: str, source: str, rows: list[int] | None = None, transpose: bool = False) -> None:
        v = self.ck.values(source)
        v = np.ascontiguousarray(v.T if transpose else v if rows is None else v[rows], np.float32)
        self.gguf.add_raw(name, list(v.shape[::-1]), "F32", v.tobytes())

    def dense(self, name: str, source: str, ty: str = "mxfp8", cols: tuple[int, int] | None = None) -> None:
        outputs, inputs = self.ck.shape(source)
        self.spooled(name, [cols[1] - cols[0] if cols else inputs, outputs], ty, _encode, [(source, ty, cols, None)])

    def tensors(self, c: dict, kept: list[list[int]], expert_type: str, tail_type: str) -> None:
        for i in range(len(c["target_layer_ids"])):
            self.f32(f"aux.norm.{i}.weight", f"aux_hidden_fusion.aux_norms.{i}.weight")
        self.f32("aux.l40_norm.weight", "aux_hidden_fusion.l40_norm.weight")
        for part in ("down", "gate", "up"):
            self.dense(f"aux.{part}.weight", f"aux_hidden_fusion.{part}.weight")
        self.f32("aux.gate.bias", "aux_hidden_fusion.gate.bias")
        for norm in ("enorm", "hnorm"):
            self.f32(f"entry.{norm}.weight", f"mtp.0.mtp_fusion.{norm}.weight")
            self.f32(f"slot_init.{norm}.weight", f"mtp.0.ctx_slot_init.{norm}.weight")
        self.dense("entry.eh_proj.weight", "mtp.0.mtp_fusion.eh_proj.weight")
        self.f32("entry.gate", "mtp.0.mtp_fusion.gate")
        self.f32("entry.slot_embed", "mtp.0.slot_conv.slot_embed", transpose=True)
        self.dense("slot_init.down.weight", "mtp.0.ctx_slot_init.down.weight")
        for j in range(c["block_size"] - 1):
            self.dense(f"slot_init.up.{j}.weight", f"mtp.0.ctx_slot_init.up.{j}.weight")
        for s in range(c["num_stages"]):
            to, of = f"blk.{s}.", f"mtp.{s}."
            for name, source in (("attn_norm.weight", "attn_norm.weight"), ("attn_q_norm.weight", "attn.q_norm.weight"),
                                 ("attn_kv_norm.weight", "attn.kv_norm.weight"), ("attn_sink", "attn.attn_sink"),
                                 ("swa_in_norm.weight", "attn.swa_in_norm.weight"), ("swa_kv_norm.weight", "attn.swa_kv_norm.weight"),
                                 ("swa_gate", "attn.swa_gate"), ("ffn_norm.weight", "ffn_norm.weight"),
                                 ("hc_attn_fn.weight", "hc_attn_fn"), ("hc_attn_scale", "hc_attn_scale"),
                                 ("hc_attn_base", "hc_attn_base"), ("hc_ffn_fn.weight", "hc_ffn_fn"),
                                 ("hc_ffn_scale", "hc_ffn_scale"), ("hc_ffn_base", "hc_ffn_base")):
                self.f32(to + name, of + source)
            for name, source in (("attn_q_a", "attn.wq_a"), ("attn_q_b", "attn.wq_b"), ("attn_kv", "attn.wkv"),
                                 ("attn_output_a", "attn.wo_a"), ("attn_output_b", "attn.wo_b"), ("swa_wkv", "attn.swa_wkv"),
                                 ("ffn_gate_shexp", "ffn.shared_experts.w1"), ("ffn_up_shexp", "ffn.shared_experts.w3"),
                                 ("ffn_down_shexp", "ffn.shared_experts.w2")):
                self.dense(f"{to}{name}.weight", f"{of}{source}.weight")
            self.f32(to + "ffn_gate_inp.weight", of + "ffn.gate.weight", kept[s])
            self.f32(to + "exp_probs_b.bias", of + "ffn.gate.bias", kept[s])
            for role, w in (("gate", "w1"), ("up", "w3"), ("down", "w2")):
                name, sources = f"{to}ffn_{role}_exps.weight", [f"{of}ffn.experts.{e}.{w}.weight" for e in kept[s]]
                outputs, inputs = self.ck.shape(sources[0])
                weight = self.imatrix.pop(name, None) if expert_type != "mxfp4" else None
                self.spooled(name, [inputs, outputs, len(sources)], expert_type, _encode,
                             ((x, expert_type, None, None if weight is None else weight[e]) for x, e in zip(sources, kept[s])))
        self.f32("output_norm.weight", f"mtp.{c['num_stages'] - 1}.norm.weight")
        tail = "selected_prefix_bridge.tail_"
        self.f32("tail.h_norm.weight", tail + "h_norm.weight")
        self.f32("tail.embed_norm.weight", tail + "embed_norm.weight")
        for part in ("gate", "up"):   # the released projection reads [the hidden row | the token's row]
            half = self.ck.shape(f"{tail}{part}_proj.weight")[1] // 2
            self.dense(f"tail.{part}_h.weight", f"{tail}{part}_proj.weight", tail_type, (0, half))
            self.dense(f"tail.{part}_e.weight", f"{tail}{part}_proj.weight", tail_type, (half, 2 * half))
        self.dense("tail.down.weight", tail + "down_proj.weight", tail_type)

    def shortlist(self, path: str, at: int, n_vocab: int, n_embd: int, ty: str) -> None:
        block, size = HEAD_TYPES[ty]
        stride = n_embd // block * size
        jobs = [(path, at + r * stride, min(ROWS_PER_JOB, n_vocab - r), n_embd, ty) for r in range(0, n_vocab, ROWS_PER_JOB)]
        self.spooled(SHORTLIST, [n_embd, n_vocab], "iq4_nl", _shortlist_rows, jobs)

    def write(self, f) -> None:
        for b in self.gguf.chunks():
            f.write(b)
        f.flush()


@contextlib.contextmanager
def building(a, folder: Path):
    """The Build of the arguments, its files in `folder` until the end."""
    ck = Checkpoint(Path(a.drafter))
    if a.expert_type in GGML_ROW and not a.ggml_lib:
        die(f"--expert-type {a.expert_type} needs --ggml-lib")
    spool = Path(tempfile.mkdtemp(dir=folder, prefix=".dspine2-"))
    try:
        with multiprocessing.Pool(a.workers, _start, (ck, a.ggml_lib)) as pool:
            yield Build(a, ck, pool, spool)
    finally:
        shutil.rmtree(spool, ignore_errors=True)


def export(a) -> None:
    out = Path(a.out)
    if out.exists():
        die(f"{out} exists")
    with building(a, out.resolve().parent) as b, staged_file(out.resolve().parent, ".dspine2-") as f:
        b.write(f)
        f.close()
        shutil.copyfile(f.name, out)
    print(f"done: {out} is {out.stat().st_size} bytes, {len(b.gguf.tensors)} tensors")


def attach(a) -> None:
    pack = Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != "deepseek41":
        die(f"{pack} is no deepseek41 pack")
    if SECTION in m.names():
        die(f"{pack} has a DSpine2 drafter already")
    with building(a, pack.resolve().parent) as b:
        c = b.ck.config
        n_vocab, n_embd = int(c["vocab_size"]), int(c["hidden_size"])
        for name, types in (("token_embd.weight", TABLE_TYPES), ("output.weight", HEAD_TYPES)):
            t = meta["tensors"].get(name, {})
            block, size = types.get(t.get("type"), (1, 0))
            if t.get("bytes") != n_vocab * (n_embd // block) * size:
                die(f"{pack}: {name} is not a [{n_vocab}, {n_embd}] matrix in {', '.join(types)}, which the drafter reads")
        head = meta["tensors"]["output.weight"]
        path, at, _ = m.at(head.get("section", "gguf"))
        b.shortlist(path, at + head["offset"], n_vocab, n_embd, head["type"])
        meta["dspine2"] = {"section": SECTION, "bytes": b.gguf.size(), "architecture": "dspine2",
                           "experts": b.gguf.metadata["dspine2.expert_count"][1], "expert_type": a.expert_type.upper(),
                           "tail_type": a.tail_type.upper()}
        meta.setdefault("sources", []).extend(source_record(p) for p in b.ck.files)
        with staged_file(pack.resolve().parent, ".dspine2-") as f:
            b.write(f)
            f.close()
            try:
                append_section(str(pack), SECTION, f.name, json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                               a.undo_dir)
            except (ValueError, FileExistsError) as e:
                die(str(e))
    m = ModelFile(str(pack))
    if not m.verify(SECTION) or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drafter")
    ap.add_argument("--into")
    ap.add_argument("--undo-dir")
    ap.add_argument("--roll-back", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--keep-experts", type=int, default=0)
    ap.add_argument("--ranking", default=str(RANKING))
    ap.add_argument("--expert-type", choices=EXPERT_TYPES, default="mxfp4")
    ap.add_argument("--tail-type", choices=TAIL_TYPES, default="mxfp8")
    ap.add_argument("--imatrix")
    ap.add_argument("--ggml-lib")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    a = ap.parse_args(argv)
    if bool(a.into) == bool(a.out) or bool(a.into) != bool(a.undo_dir):
        ap.error("--into PACK with --undo-dir DIR, or --out FILE")
    if a.roll_back:
        if not a.into or a.drafter:
            ap.error("--roll-back takes --into and --undo-dir alone")
        try:
            undo_append(a.into, a.undo_dir)
        except (ValueError, OSError) as e:
            die(str(e))
        print(f"done: {a.into} is back to {Path(a.into).stat().st_size} bytes")
        return
    if not a.drafter:
        ap.error("--drafter DIR")
    (attach if a.into else export)(a)


if __name__ == "__main__":
    main()
