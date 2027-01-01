"""Dense Q6_K stand-in conversion helpers (split from model_sections.py)."""
import math
import pathlib

import numpy as np

from model_sections import (
    ConvertError, GDN_HEAD, GDN_K_HEADS, GDN_QK_ROWS, GDN_V_HEADS,
    Q6K_BLOCK, Q6K_BYTES, Q6K_LAYOUT, Q6K_TARGETS, Q6K_VALUES_PER_JOB,
    _bf16_to_f32, q6_k, read_safetensors_header,
)


def gdn_block_source(v_heads: int = GDN_V_HEADS, k_heads: int = GDN_K_HEADS) -> np.ndarray:
    j = np.arange(v_heads)
    return (j % k_heads) * (v_heads // k_heads) + j // k_heads


def gdn_index(n: int, first: int, v_heads: int = GDN_V_HEADS, k_heads: int = GDN_K_HEADS, head: int = GDN_HEAD) -> np.ndarray:
    """Checkpoint index of each of the GGUF's n positions: identity below `first`, head-block reordered above."""
    idx = np.arange(n)
    blocks = (n - first) // head
    idx[first:] = first + (gdn_block_source(v_heads, k_heads)[:blocks, None] * head + np.arange(head)).reshape(-1)
    return idx


def q6k_target(name: str, info: dict):
    """The checkpoint tensor name for a Q8_0 dense tensor that can move to Q6_K, else None (rows must be whole blocks)."""
    if info["type"] != "Q8_0" or info["shape"][0] % Q6K_BLOCK:
        return None
    for rx, hf in Q6K_TARGETS:
        m = rx.fullmatch(name)
        if m:
            return f"model.language_model.layers.{m.group(1)}.{hf}.weight"
    return None


def q8_0_values(raw: np.ndarray) -> np.ndarray:
    b = raw.reshape(-1, 34)
    return b[:, :2].copy().view(np.float16).astype(np.float32) * b[:, 2:].view(np.int8).astype(np.float32)


def _q6k_job(args):
    """One row range: its Q6_K bytes, and the largest distance between the Q8_0 values and the BF16 source in Q8_0 steps."""
    pack, off, ne0, row0, rows, st_path, st_off, layout = args
    raw = np.fromfile(pack, dtype=np.uint8, count=rows * ne0 // 32 * 34, offset=off + row0 * ne0 // 32 * 34)
    q8 = q8_0_values(raw).reshape(rows, ne0)
    if not np.isfinite(q8).all():
        raise ConvertError("a non-finite value in pack Q8_0 tensor")
    if st_path is None:
        return q6_k(q8), 0.0
    if layout is None:
        u = np.fromfile(st_path, dtype="<u2", count=rows * ne0, offset=st_off + 2 * row0 * ne0)
    else:
        kind, ne1 = layout
        mm = np.memmap(st_path, dtype="<u2", mode="r", offset=st_off, shape=(ne1, ne0))
        if kind == "rows":
            u = mm[gdn_index(ne1, GDN_QK_ROWS if ne1 > GDN_V_HEADS * GDN_HEAD else 0)[row0:row0 + rows]]
        else:
            u = mm[row0:row0 + rows][:, gdn_index(ne0, 0)]
    src = _bf16_to_f32(np.ascontiguousarray(u)).reshape(rows, ne0)
    if not np.isfinite(src).all():
        raise ConvertError("a non-finite value in BF16 source")
    step = np.abs(src).reshape(-1, 32).max(axis=1) / 127.0
    err = np.abs(q8 - src).reshape(-1, 32).max(axis=1)
    worst = float((err / np.maximum(step, 2e-5)).max())
    if not math.isfinite(worst):
        raise ConvertError("a non-finite distance from pack Q8_0")
    return q6_k(src), worst


class DenseQ6K:
    """Q6_K stand-ins for the Q8_0 dense projections of a pack, quantized from the checkpoint's BF16 tensors when
    `checkpoint` (a directory of safetensors shards) is given, else from the pack's own Q8_0 values. Each BF16
    tensor is checked against the pack's Q8_0 copy: a name or layout mismatch shows as a distance above one step."""

    def __init__(self, tensors: dict, checkpoint=None):
        hf = {}
        if checkpoint:
            for p in sorted(pathlib.Path(checkpoint).glob("model-0*.safetensors")):
                head, base = read_safetensors_header(p)
                for k, t in head.items():
                    if k != "__metadata__":
                        hf[k] = (str(p), base + t["data_offsets"][0], t["dtype"], t["shape"])
        self.plan, self.layout = {}, {}
        for n, info in tensors.items():
            want = q6k_target(n, info)
            if want is None:
                continue
            src = hf.get(want)
            if checkpoint and (src is None or src[2] != "BF16" or list(reversed(info["shape"])) != src[3]):
                raise ConvertError(f"{n}: no matching BF16 tensor {want} in {checkpoint}")
            self.plan[n] = src
            kind = Q6K_LAYOUT.get(n.split(".", 2)[2].rsplit(".weight", 1)[0])
            if kind:
                self.layout[n] = (kind, info["shape"][1])
        self.worst = 0.0

    @staticmethod
    def nbytes(info: dict) -> int:
        return info["shape"][0] // Q6K_BLOCK * Q6K_BYTES * info["shape"][1]

    def jobs(self, name, info, pack, gguf_off):
        ne0, ne1 = info["shape"]
        step = max(1, Q6K_VALUES_PER_JOB // ne0)
        src = self.plan[name]
        for r in range(0, ne1, step):
            yield (pack, gguf_off + info["offset"], ne0, r, min(step, ne1 - r),
                   src[0] if src else None, src[1] if src else 0, self.layout.get(name))

    def chunks(self, name, info, pack, gguf_off, pool):
        for blob, worst in pool.imap(_q6k_job, self.jobs(name, info, pack, gguf_off), chunksize=1):
            if not (worst <= 1.05):
                raise ConvertError(f"{name}: the BF16 source is {worst:.2f} Q8_0 steps from the pack's copy")
            self.worst = max(self.worst, worst)
            yield blob