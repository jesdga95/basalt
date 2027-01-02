"""Synthetic EXL3 n-gram files shared by reader and conversion tests."""
import json
from pathlib import Path

import numpy as np

import exl3_checkpoint as E
from test_checkpoint import write_safetensors


NG_VOCAB = [1 + h % 3 for h in range(E.NGRAM_HEADS)]   # 16 heads of 1 .. 3 rows: 31 rows in all
NG_OFFSETS = [sum(NG_VOCAB[:h]) for h in range(E.NGRAM_HEADS)]
NG_ROWS = sum(NG_VOCAB)
NG_WIDTH = 160   # values a row
NG_KV = {"general.architecture": "m", "m.ple.head_offsets": NG_OFFSETS, "m.ple.head_vocab_sizes": NG_VOCAB,
         "m.ple.layer_multipliers": [3, 5, 7]}


def make_ngram(path: Path, k=3, shard_rows=(12, 12, 7), gap=False, offsets=None, fmt="exl3_ngram_trellis",
               bias_value=None, cut=0, scale_bits=None, md=None, width=NG_WIDTH, row_words=None):
    """An n-gram table file of the given shards and row width; returns (rows uint16 [n, 1 + width k / 16], bias fp16
    [16, width]).
    `cut` drops that many bytes of the last tensor's data while its header still claims them; `scale_bits` is the fp16
    scale of row 5, `md` entries replace the file's __metadata__."""
    rng = np.random.default_rng(11)
    stem = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
    bias = (rng.standard_normal((E.NGRAM_HEADS, width)) * 0.01).astype("<f2")
    if bias_value is not None:
        bias[3, 5] = bias_value
    rows = rng.integers(0, 65536, size=(sum(shard_rows), row_words or 1 + width * k // 16), dtype=np.uint16)
    rows[:, 0] = 0x3800 + rows[:, 0] % 0x400   # finite scales
    if scale_bits is not None:
        rows[5, 0] = scale_bits
    t = {stem + "head_bias": ("F16", bias.shape, bias.tobytes()),
         stem + "head_offsets": ("I64", (E.NGRAM_HEADS,), np.array(offsets or NG_OFFSETS, "<i8").tobytes()),
         stem + "head_vocab_sizes": ("I64", (E.NGRAM_HEADS,), np.array(NG_VOCAB, "<i8").tobytes()),
         stem + "layer_multipliers": ("I64", (3,), np.array([3, 5, 7], "<i8").tobytes())}
    at = 0
    for i, n in enumerate(shard_rows):
        if gap and i == 1:
            t[stem + "pad"] = ("I16", (1,), b"\0\0")
        t[stem + f"shard_{i}.trellis"] = ("I16", (n, rows.shape[1]), rows[at:at + n].tobytes())
        at += n
    write_safetensors(path, t)
    raw = path.read_bytes()
    n = int.from_bytes(raw[:8], "little")
    head = json.loads(raw[8:8 + n])
    head["__metadata__"] = {"format": fmt, "codebook": "mul1", "row_dim": str(width), "K": str(k), "rows": str(sum(shard_rows)),
                            **(md or {})}
    hb = json.dumps(head).encode()
    path.write_bytes(len(hb).to_bytes(8, "little") + hb + raw[8 + n:])
    if cut:   # the last tensor's header says more bytes than it holds, and the file ends where its data does
        last = [k for k in head if k != "__metadata__"][-1]
        a, b = head[last]["data_offsets"]
        head[last]["data_offsets"] = [a, b + cut]
        hb = json.dumps(head).encode()
        path.write_bytes(len(hb).to_bytes(8, "little") + hb + raw[8 + n:])
    return rows, bias
