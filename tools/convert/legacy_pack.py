"""Adapt a newer-upstream qwen4exp pack (hc_fp8 / dense_i8 / head_i8 / tensors-dflash2) to this fork's format.

    python3 tools/convert/convert.py --legacy-pack --into PACK.basalt --undo-dir DIR

Newer upstream packs (`jesdga95/basalt`) store the hyper-connection down/up matrices only as E4M3FN rows in
`hc_fp8`, the native projections only as per-row int8 in `dense_i8`/`head_i8`, and the DFlash2 drafter as
HF-named tensors in a `dflash2` section. The engine reads these forms too; this module adds the older ones, an
`hc8` section, the projections as GGUF tensors in `meta.tensors`, and `dflash2/data` with fork tensor names, all
three from the pack's own bytes (no source checkpoint needed):

  * `hc8`      - down/up dequantized from `hc_fp8` (E4M3FN x bf16 row scale) and requantized with the engine's
                 own quantizer (`hc8.quantize`); inject/block_inject taken from the bf16 dense pools the same way.
  * `gguf_extra` - `dense_i8` + `head_i8` transposed to GGUF Q8_0 blocks, registered in `meta.tensors` with a
                 `section` pointer; the engine reads them as ordinary Q8_0 tensors where a pack has no `dense_i8`.
  * `dflash2/data` - the `dflash2` tensors renamed/split/widened by the same rules as `dflash2_qwen4.py`, with
                 fork-schema meta, so `--drafter dflash2` binds.

The indexes stay as they are: the engine reads the hyper-connection matrices from `hc_fp8` or `hc8`, and a
dense.index row for them would have to name bytes that `dense` does not hold.

Every added section goes through `append_section` with its own folder under the undo directory; `--roll-back`
with that directory undoes them all (`undo_legacy_pack`). It also takes back the index rows that earlier versions
of this module wrote, which made the engine refuse the pack.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import sys
import tempfile

import numpy as np

import model_sections as S
import hc8 as H

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import (  # noqa: E402
    ENTRY, HEADER, HEADER_BYTES, TENSOR_ALIGN, ModelFile, append_section, undo_append, undo_state)

TYPE_F32, TYPE_Q8_0, TYPE_BF16 = 0, 8, 30


def _e4m3_table() -> np.ndarray:
    """E4M3FN code -> float32 value (the reserved 0x7F/0xFF patterns are NaN, as in checkpoint_deepseek41)."""
    t = np.zeros(256, np.float32)
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        v = m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        t[b] = -v if b >> 7 else v
    t[0x7F] = t[0xFF] = np.nan
    return t


E4M3 = _e4m3_table()


def _bf16_bits(f32: np.ndarray) -> np.ndarray:
    """float32 -> bf16 bits, round-to-nearest-even (the reference rounding)."""
    u = f32.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _q8_0_from_i8(codes: np.int8 | np.ndarray, scales_f32: np.ndarray) -> bytes:
    """Per-row int8 codes + fp32 row scales -> GGUF Q8_0 blocks (one fp16 scale + 32 int8 per 32 values).

    The values are dequantized exactly (codes x scale, fp32) and requantized per 32 with the ggml reference
    rounding (`S.q8_0`), so the result is the Q8_0 nearest to the stored int8 matrix.
    """
    codes = np.asarray(codes)
    out_rows, cols = codes.shape
    if cols % 32:
        raise S.ConvertError(f"Q8_0 conversion needs a multiple of 32 columns, got {cols}")
    w = codes.astype(np.float32) * np.asarray(scales_f32, np.float32)[:, None]
    return S.q8_0(w)


def _index_rows(text: str) -> dict[str, list[str]]:
    rows = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            f = line.split()
            rows[f[0]] = f
    return rows


# The sections in the order they are added, each with its folder under the undo directory.
STEPS = (("hc8", "hc8"), ("gguf_extra", "gguf_extra"), ("dflash2/data", "dflash2"))
INDEXES = ("dense.index", "mtp/dense.index")


def _saved_index(undo_dir: pathlib.Path, section: str) -> pathlib.Path:
    return undo_dir / (section.replace("/", "_") + ".orig")


def _restore_index(pack: str, section: str, old: bytes) -> None:
    """Puts back an index that an earlier version rewrote in place, with its entry in the header table."""
    m = ModelFile(pack, one_file=True)
    off, size = m.section(section)
    end = min((o for o, _, _ in m.sections.values() if o > off), default=off + len(old))   # up to there a gap
    entry = ENTRY.pack(section.encode(), off, len(old), hashlib.sha256(old).digest(), 0, b"\0" * 15)
    with open(pack, "r+b") as f:
        f.seek(off)
        f.write(old + b"\0" * (end - off - len(old)))
        f.flush()
        os.fsync(f.fileno())
        f.seek(HEADER.size + m.names().index(section) * ENTRY.size)
        f.write(entry)
        f.flush()
        os.fsync(f.fileno())


def is_undo_dir(undo_dir: str) -> bool:
    """Whether --legacy-pack made this undo directory."""
    d = pathlib.Path(undo_dir)
    return not (d / "header.bin").exists() and (
        any((d / sub).exists() or _digest_file(d, sub).exists() for _, sub in STEPS)
        or any(_saved_index(d, s).exists() for s in INDEXES))


def _digest_file(undo_dir: pathlib.Path, sub: str) -> pathlib.Path:
    return undo_dir / (sub + ".sha256")


def _append(pack: pathlib.Path, name: str, blob: bytes, meta: bytes, undo_dir: pathlib.Path) -> None:
    """One step. The hashes of its section, the new meta and the header it replaces are kept first, so the undo knows the
    section from a later one of that name and its own state from a damaged one."""
    sub = dict(STEPS)[name]
    undo_dir.mkdir(parents=True, exist_ok=True)
    with open(pack, "rb") as f:
        head = f.read(HEADER_BYTES)
    with open(_digest_file(undo_dir, sub), "wb") as f:
        for part in (blob, meta, head):
            f.write(hashlib.sha256(part).digest())
        f.flush()
        os.fsync(f.fileno())
    with _tempfile() as tmp:
        tmp.write_bytes(blob)
        append_section(str(pack), name, str(tmp), meta, str(undo_dir / sub))


def undo_legacy_pack(pack: str, undo_dir: str) -> None:
    """Restores the pack --legacy-pack changed, bit for bit: the indexes first, then the sections, last one first.
    Everything is compared before the first write, so another pack, one with a section added since, or a damaged undo
    directory leaves it as it is. (Earlier versions kept no hashes. With their directories, or with every hash file gone,
    a later section or meta in the place of the last step's is taken for it, and a missing first step or a small damage
    to a saved header is not noticed.)"""
    d = pathlib.Path(undo_dir)
    m = ModelFile(pack, one_file=True)
    cur = m.sections
    if "meta" not in cur:
        raise ValueError(f"{pack}: has no meta section")
    digest = {}   # section: the hashes of it, of the meta written with it and of the header before it
    for name, sub in STEPS:
        f = _digest_file(d, sub)
        if f.exists():
            got = f.read_bytes()
            digest[name] = got[:32], got[32:64], got[64:]
            if name in cur and not (d / sub).exists():
                raise ValueError(f"{undo_dir}: the state of the step {sub} is missing, or another run added {name} since; "
                                 "undo that one first")
    kept = [(name, d / sub) for name, sub in STEPS if (d / sub).exists()]
    for name, sub in kept:
        if digest and name not in digest:   # earlier versions kept a hash for no step
            raise ValueError(f"{sub}.sha256 is missing")
    steps = []   # (section, its undo directory, the file's bytes and sections before it)
    for i, (name, sub) in enumerate(kept):
        try:
            head, _, *state = undo_state(str(sub))
            if name in digest and hashlib.sha256(head).digest() != digest[name][2]:
                raise ValueError(f"{sub}: header.bin or its hash is damaged")
            steps.append((name, sub, *state))
        except (ValueError, OSError):
            # append_section keeps its state before it touches the pack: only the last step can have stopped there
            if i + 1 < len(kept) or name in cur:
                raise
    if not steps:
        if any(_saved_index(d, s).exists() for s in INDEXES):
            raise ValueError(f"{undo_dir}: holds only the indexes of a run that added no section; copy its .orig files into "
                             "the undo directory of the run before it, and use that one")
        raise ValueError(f"{undo_dir}: holds no finished step of --legacy-pack, which changed nothing")
    first = steps[0][3]

    def rest(table, *but):
        return {k: v for k, v in table.items() if k != "meta" and k not in but}

    def follows(after, step, *but):   # whether `after` is the table that adding step's section left
        name, _, size, table = step
        return (name in after and name not in table and after["meta"][0] >= size
                and rest(after, *but) == {**rest(table, *but), name: after[name]})

    for step, (_, sub, _, after) in zip(steps, steps[1:]):
        if not follows(after, step):
            raise ValueError(f"{undo_dir}: the state of a step before {sub.name} is missing")
        if step[0] in digest and digest[step[0]][:2] != (after[step[0]][2], after["meta"][2]):
            raise ValueError(f"{step[1]}.sha256 is damaged")
    # the last step the pack still holds; none after an undo that was cut short at its end: the first is repeated
    held = [i for i, step in enumerate(steps) if follows(cur, step, *INDEXES)
            and (i + 1 == len(steps) or all(cur[k] == steps[i + 1][3][k] for k in (step[0], "meta")))
            and (step[0] not in digest or digest[step[0]][:2] == (cur[step[0]][2], cur["meta"][2]))]
    if not held and (rest(cur, *INDEXES) != rest(first, *INDEXES) or cur["meta"] != first["meta"]):
        raise ValueError(f"{pack}: does not match {undo_dir}, or a section was added since; undo that one first")
    todo = steps[:max(held, default=0) + 1]
    if os.path.getsize(pack) < todo[-1][2]:
        raise ValueError(f"{pack}: shorter than {undo_dir} says")
    indexes = []
    for section in INDEXES:
        now, was, saved = cur.get(section), first.get(section), _saved_index(d, section)
        old = saved.read_bytes() if saved.exists() else None
        if (old is not None and now is not None and was is not None and now[0] == was[0]
                and was[1:] == (len(old), hashlib.sha256(old).digest())):
            indexes.append((section, old))
        elif now != was or (now is not None and not m.verify(section)):   # else never rewritten: a .orig cut short comes before
            raise ValueError(f"{pack}: does not match {undo_dir} ({section}); if --legacy-pack ran again with another "
                             f"directory, copy its {saved.name} here")
    for section, old in indexes:
        _restore_index(pack, section, old)
    for _, sub, *_ in reversed(todo):
        undo_append(pack, str(sub))


def _rows_past_dense(m: ModelFile) -> bool:
    """Whether an earlier version added its index rows: hyper-connection matrices past the end of `dense`."""
    rows = _index_rows(m.read("dense.index").decode())
    return any(".hc_" in n or n.startswith("output_hc_") for n, f in rows.items()
               if int(f[3]) + int(f[4]) > m.section("dense")[1])


def _hc8_section(m: ModelFile, meta: dict, die) -> bytes:
    """The `hc8` table: fp8 down/up matrices dequantized and requantized, bf16 inject matrices requantized."""
    kv = meta.get("gguf_kv") or {}
    try:
        layers = int(kv["qwen4exp.block_count"])
        hc_n = int(kv["qwen4exp.hyper_connection.count"])
        n_embd = int(kv["qwen4exp.embedding_length"])
        lr = int(kv["qwen4exp.hyper_connection.low_rank"])
    except (KeyError, TypeError, ValueError):
        die("legacy-pack: gguf_kv lacks the qwen4exp hyper-connection geometry")
    dim = hc_n * n_embd
    if "hc_fp8" not in m.names():
        die("legacy-pack: the pack has no hc_fp8 section to take the down/up matrices from")
    if "hc8" in m.names():
        die("legacy-pack: the pack already has an hc8 section")
    fp8 = (meta.get("hc_fp8") or {}).get("tensors") or {}
    raw_fp8 = m.read("hc_fp8")
    dense = m.read("dense")
    mtp_dense = m.read("mtp/dense") if "mtp/dense" in m.names() else b""
    drows = _index_rows(m.read("dense.index").decode())
    mrows = _index_rows(m.read("mtp/dense.index").decode()) if "mtp/dense.index" in m.names() else {}

    def fp8_copy(name):
        t = fp8.get(name)
        if t is None:
            die(f"legacy-pack: hc_fp8 lacks {name}")
        r, c = int(t["rows"]), int(t["cols"])
        codes = np.frombuffer(raw_fp8, np.uint8, count=r * c, offset=int(t["codes"])).reshape(r, c)
        sc = np.frombuffer(raw_fp8, "<u2", count=r, offset=int(t["scales"]))
        scale = (sc.astype(np.uint32) << 16).view(np.float32)
        v = E4M3[codes] * scale[:, None]
        if not np.isfinite(v).all():
            die(f"legacy-pack: {name} holds a NaN E4M3 code")
        return r, c, H.quantize(_bf16_bits(v))

    def dense_bf16_copy(name):
        f = drows.get(name)
        if f is None:
            return None
        r, c, off = int(f[8]), int(f[7]), int(f[3])
        return r, c, H.quantize(np.frombuffer(dense, "<u2", count=r * c, offset=off).reshape(r, c))

    def mtp_bf16_copy(name):
        f = mrows.get(name)
        if f is None or f[1] != "bf16":
            return None
        r, c, off = int(f[2]), int(f[3]), int(f[4])
        return r, c, H.quantize(np.frombuffer(mtp_dense, "<u2", count=r * c, offset=off).reshape(r, c))

    copies = []
    for l in range(layers):
        for p in ("attn", "ffn"):
            base = f"blk.{l}.hc_{p}_"
            for w in ("down", "up"):
                nm = base + w + ".weight"
                r, c, b = fp8_copy(nm)
                copies.append((nm, r, c, b))
            nm = base + "inject.weight"
            got = dense_bf16_copy(nm)
            if got is None:
                die(f"legacy-pack: dense.index lacks {nm}")
            copies.append((nm, *got))
    for nm in ("output_hc_down.weight", "output_hc_up.weight"):
        r, c, b = fp8_copy(nm)
        copies.append((nm, r, c, b))
    # the drafter's matrices (mtp. + its mtp/dense name), the order hc8._matrices uses
    for pre in ("attn_hyper_connection.", "mlp_hyper_connection.", "hyper_connection_mixer."):
        for w in ("input_mix_weight_down", "input_mix_weight_up"):
            nm = "mtp." + pre + w + ".weight"
            if nm in fp8:
                r, c, b = fp8_copy(nm)
                copies.append((nm, r, c, b))
            elif pre + w + ".weight" in fp8:
                r, c, b = fp8_copy(pre + w + ".weight")
                copies.append((nm, r, c, b))
            elif pre + w + ".weight" in mrows and mrows[pre + w + ".weight"][1] == "bf16":
                got = mtp_bf16_copy(pre + w + ".weight")
                if got:
                    copies.append((nm, *got))
        if pre != "hyper_connection_mixer.":
            nm = "mtp." + pre + "block_inject_weight.weight"
            got = mtp_bf16_copy(pre + "block_inject_weight.weight")
            if got:
                copies.append((nm, *got))
    return H.table(copies)


def _gguf_extra_section(m: ModelFile, meta: dict, die):
    """(section bytes, meta.tensors additions) for dense_i8 + head_i8 as GGUF Q8_0."""
    if "dense_i8" not in m.names() and "head_i8" not in m.names():
        return None, {}
    blob = bytearray()
    additions = {}

    def add(name, codes, scales):
        b = _q8_0_from_i8(codes, scales)
        additions[name] = {"type": "Q8_0", "type_id": TYPE_Q8_0,
                           "shape": [int(codes.shape[1]), int(codes.shape[0])],
                           "bytes": len(b), "offset": len(blob), "section": "gguf_extra"}
        blob.extend(b)
        blob.extend(b"\0" * ((-len(blob)) % 256))

    di8 = (meta.get("dense_i8") or {}).get("tensors") or {}
    if di8:
        sec = m.read("dense_i8")
        for name, t in di8.items():
            inp, out = int(t["in"]), int(t["out"])
            codes = np.frombuffer(sec, np.int8, count=inp * out, offset=int(t["offset"])).reshape(out, inp)
            sc = np.frombuffer(sec, "<f4", count=out, offset=int(t["scales_offset"]))
            add(name, codes, sc)
    hi = meta.get("head_i8")
    if hi:
        sec = m.read("head_i8")
        inp, out = int(hi["in"]), int(hi["out"])
        codes = np.frombuffer(sec, np.int8, count=inp * out, offset=0).reshape(out, inp)
        sc = np.frombuffer(sec, "<f4", count=out, offset=int(hi["scales_offset"]))
        add("output.weight", codes, sc)
    return bytes(blob), additions


_DF_LAYER = {
    "self_attn.q_proj.weight": ("attn_q.weight", "Q8_0"),
    "self_attn.k_proj.weight": ("attn_k.weight", "Q8_0"),
    "self_attn.v_proj.weight": ("attn_v.weight", "Q8_0"),
    "self_attn.o_proj.weight": ("attn_output.weight", "Q8_0"),
    "mlp.gate_proj.weight": ("ffn_gate.weight", "Q8_0"),
    "mlp.up_proj.weight": ("ffn_up.weight", "Q8_0"),
    "mlp.down_proj.weight": ("ffn_down.weight", "Q8_0"),
    "attention_conv.kernel_projection.weight": ("attn_conv.weight", "Q8_0"),
    "mlp_conv.kernel_projection.weight": ("ffn_conv.weight", "Q8_0"),
    "input_layernorm.weight": ("attn_norm.weight", "F32"),
    "post_attention_layernorm.weight": ("ffn_norm.weight", "F32"),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", "F32"),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", "F32"),
    "attention_conv.base_kernel": ("attn_conv.base", "F32"),
    "mlp_conv.base_kernel": ("ffn_conv.base", "F32"),
}
_DF_GLOBAL = {
    "hidden_norm.weight": ("hidden_norm.weight", "F32"),
    "norm.weight": ("norm.weight", "F32"),
    "candidate_selector.hidden_projection.weight": ("selector.hidden.weight", "BF16"),
    "candidate_selector.predecessor_codebook": ("selector.pred", "BF16"),
    "candidate_selector.successor_codebook": ("selector.succ", "BF16"),
}


def _dflash2_section(m: ModelFile, meta: dict, hidden: int, die):
    """(section bytes, fork-schema meta.dflash2) from the pack's HF-named `dflash2` tensors, or (None, None)."""
    df = meta.get("dflash2")
    if not df or "dflash2/data" in m.names():
        return None, None
    tensors = df.get("tensors") or {}
    if "fc.weight" not in tensors or "target_layers" not in df:
        return None, None
    sec = m.read("dflash2")
    targets = [int(x) for x in df["target_layers"]]
    n_layers = int(df.get("layers", 5))

    def f32_of(name):
        t = tensors[name]
        raw = sec[int(t["offset"]):int(t["offset"]) + int(t["bytes"])]
        if t["type"] == "BF16":
            return S._bf16_to_f32(np.frombuffer(raw, "<u2").reshape(t["shape"])), list(t["shape"])
        if t["type"] == "Q8_0":
            b = np.frombuffer(raw, np.uint8).reshape(-1, 34)
            sf = b[:, :2].copy().view("<f2").reshape(-1).astype(np.float32)
            q = b[:, 2:].view(np.int8).astype(np.float32)
            return (q * sf[:, None]).reshape(t["shape"]), list(t["shape"])
        die(f"legacy-pack: dflash2 tensor {name} has type {t['type']}, expected BF16 or Q8_0")

    def encode(name, dtype):
        v, shape = f32_of(name)
        if not np.isfinite(v).all():
            die(f"legacy-pack: dflash2 tensor {name} contains non-finite values")
        if dtype == "BF16":
            return np.ascontiguousarray(_bf16_bits(v), dtype="<u2").tobytes(), shape
        if dtype == "F32":
            return np.ascontiguousarray(v, dtype="<f4").tobytes(), shape
        return S.q8_0(v), shape

    items = []
    fc_shape = list(tensors["fc.weight"]["shape"])
    if fc_shape != [hidden, hidden * len(targets)]:
        die(f"legacy-pack: fc.weight shape {fc_shape} != {[hidden, hidden * len(targets)]}")
    fcv, _ = f32_of("fc.weight")
    for j in range(len(targets)):
        items.append((f"fc.{j}.weight", "Q8_0", [hidden, hidden], S.q8_0(fcv[:, j * hidden:(j + 1) * hidden])))
    for k in tensors:
        if k == "fc.weight":
            continue
        mm = re.fullmatch(r"layers\.(\d+)\.(.+)", k)
        if mm:
            rule = _DF_LAYER.get(mm.group(2))
            if rule is None:
                die(f"legacy-pack: unexpected dflash2 tensor {k}")
            name, dtype = f"blk.{mm.group(1)}.{rule[0]}", rule[1]
        elif k in _DF_GLOBAL:
            name, dtype = _DF_GLOBAL[k]
        else:
            die(f"legacy-pack: unexpected dflash2 tensor {k}")
        raw, shape = encode(k, dtype)
        items.append((name, dtype, shape, raw))

    blob = bytearray()
    tmeta = {}
    type_ids = {"F32": TYPE_F32, "Q8_0": TYPE_Q8_0, "BF16": TYPE_BF16}
    for name, dtype, shape, raw in items:
        blob.extend(b"\0" * ((-len(blob)) % TENSOR_ALIGN))
        tmeta[name] = {"type": dtype, "type_id": type_ids[dtype], "shape": shape,
                       "bytes": len(raw), "offset": len(blob)}
        blob.extend(raw)
    new_meta = {
        "section": "dflash2/data", "n_layers": n_layers, "hidden_size": hidden,
        "intermediate_size": int(df["ff"]), "n_head": int(df["heads"]), "n_head_kv": int(df["kv_heads"]),
        "head_dim": int(df["head_dim"]), "sliding_window": int(df["window"]), "block_size": int(df["block"]),
        "is_causal": bool(df.get("causal", True)), "rope_theta": float(df["rope_theta"]),
        "rms_norm_eps": float(df["eps"]), "mask_token_id": int(df["mask_token_id"]),
        "conv_kernel_size": 4, "conv_group_size": int(df["conv_group"]),
        "selector_rank": int(df["rank"]), "selector_top_k": int(df["top_k"]),
        "logit_softcap": 0.0, "target_layer_ids": targets, "tensors": tmeta,
    }
    return bytes(blob), new_meta


def add_legacy_pack(a, die) -> None:
    """--legacy-pack with --into: backfill hc8, gguf_extra and dflash2/data into an existing newer pack."""
    pack = pathlib.Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    undo_dir = pathlib.Path(a.undo_dir)
    m = ModelFile(str(pack), one_file=True)
    meta = json.loads(m.read("meta"))
    kv = meta.get("gguf_kv") or {}
    if kv.get("general.architecture") != "qwen4exp":
        die(f"{pack}: --legacy-pack supports qwen4exp packs (got {kv.get('general.architecture')!r})")
    if _rows_past_dense(m):
        die(f"{pack}: an earlier --legacy-pack left it unreadable for the engine; restore it with --roll-back and the "
            "undo directory of that run")
    if undo_dir.exists() and (not undo_dir.is_dir() or any(undo_dir.iterdir())):
        die(f"{undo_dir} holds the undo state of another change; name a new directory")
    hidden = int(kv.get("qwen4exp.embedding_length") or 0)
    if not hidden:
        die(f"{pack}: gguf_kv lacks qwen4exp.embedding_length")

    def dump_meta() -> bytes:
        return json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    # 1. hc8 from hc_fp8 + the bf16 inject pools (the engine reads the table by name)
    if "hc8" not in m.names():
        blob = _hc8_section(m, meta, die)
        _append(pack, "hc8", blob, dump_meta(), undo_dir)
        m = ModelFile(str(pack))
        if not m.verify("hc8"):
            die(f"{pack}: hc8 verification failed; --roll-back puts the file back")
        print(f"legacy-pack: hc8 ({len(blob)} bytes)")

    # 2. dense_i8 / head_i8 as GGUF Q8_0 in gguf_extra, registered in meta.tensors
    if "gguf_extra" not in m.names():
        blob, additions = _gguf_extra_section(m, meta, die)
        if blob is not None:
            meta.setdefault("tensors", {}).update(additions)
            _append(pack, "gguf_extra", blob, dump_meta(), undo_dir)
            m = ModelFile(str(pack))
            meta = json.loads(m.read("meta"))
            if not m.verify("gguf_extra"):
                die(f"{pack}: gguf_extra verification failed; --roll-back puts the file back")
            print(f"legacy-pack: gguf_extra ({len(blob)} bytes, {len(additions)} tensors)")

    # 3. dflash2/data from the pack's tensors-format dflash2 section
    blob, df_meta = _dflash2_section(m, meta, hidden, die)
    if blob is not None:
        meta["dflash2"] = df_meta
        _append(pack, "dflash2/data", blob, dump_meta(), undo_dir)
        m = ModelFile(str(pack))
        meta = json.loads(m.read("meta"))
        if not m.verify("dflash2/data"):
            die(f"{pack}: dflash2/data verification failed; --roll-back puts the file back")
        print(f"legacy-pack: dflash2/data ({len(blob)} bytes)")

    ok = all(m.verify(n) for n in m.names())
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections, "
          f"all sha256 {'ok' if ok else 'FAILED'}")
    if not ok:
        die(f"{pack}: section verification failed after adaptation")


class _tempfile:
    """A uniquely named temp file for append_section's source, removed on exit."""
    def __enter__(self):
        fd, path = tempfile.mkstemp(prefix="legacy-pack-", suffix=".bin")
        self.path = pathlib.Path(path)
        os.close(fd)
        return self.path

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)
        return False
