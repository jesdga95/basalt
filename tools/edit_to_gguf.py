#!/usr/bin/env python3
"""Write a projection edit, W' = W - s Q Q^T W on a model's residual writers, as an adapter file: --adapter takes it as a GGUF.

    python3 tools/edit_to_gguf.py EDIT PACK.basalt OUT.gguf

EDIT is one of the published forms, and PACK the model it is for:
  .npz          Q [n_embd, k] with scales [n_layers, 2] (attention, shared expert)
  .npz          Q [n_embd, k] with blocks, kinds ("mix" or "ffn") and scales, one entry each
  .safetensors  B.<layer> [n_embd, k] and s.<layer> [k], for all that writes the residual in the layer

The edit is a step on a projection's output, y - s Q (Q^T y): no weight is read or changed.
"""
from __future__ import annotations

import json
import pathlib
import re
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402

MAX_HEADER = 32 << 20


def writers(meta: dict) -> tuple[str, list[dict[str, list[str]]]]:
    """The architecture a GGUF names and, by layer, the tensors that write the residual after the mixer and after the MLP."""
    if meta["arch"] == "mistral5":
        after = {"-": ["ffn_down"], "E": ["ffn_down_shexp", "ffn_latent_up"]}
        # a layer is a mixer (M or *) and the MLP or the experts behind it
        return "nemochonk", [{"mix": ["attn_output"], "ffn": after.get(layer[1:], [])}
                             for layer in re.findall(r"[M*][-E]?", meta["gguf_kv"]["mistral5.layer_pattern"])]
    if meta["arch"] == "deepseek41":
        return "deepseek41", [{"mix": ["attn_output_b"], "ffn": ["ffn_down_shexp"]}] * int(meta["gguf_kv"]["deepseek41.block_count"])
    if meta["arch"] == "hy4flash":
        n_layers = int(meta["geometry"]["block_count"])
        n_dense = int(meta["geometry"].get("leading_dense_block_count", 0))
        return "hy4flash", [{"mix": ["attn_output"], "ffn": ["ffn_down"] if l < n_dense else ["ffn_down_shexp", "ffn_routed_up"]}
                            for l in range(n_layers)]
    if meta["arch"] == "glm5next":
        g = meta["geometry"]
        n = int(g["block_count"]) - int(g.get("nextn_predict_layers", 0))
        dense = int(g.get("leading_dense_block_count", 0))
        shared = int(g.get("expert_shared_count", 0))
        return "glm5-next", [{"mix": ["attn_output"],
                              "ffn": ["ffn_down"] if l < dense else (["ffn_down_shexp"] if shared > 0 else [])}
                             for l in range(n)]
    raise SystemExit(f"{meta['arch']}: this model takes no such edit")


def safetensors(path: pathlib.Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    if size > min(MAX_HEADER, len(raw) - 8):
        raise SystemExit(f"{path}: a bad header")
    out = {}
    for name, t in json.loads(raw[8:8 + size]).items():
        if name == "__metadata__":
            continue
        if t["dtype"] != "F32":
            raise SystemExit(f"{path}: {name} is {t['dtype']}, expected F32")
        start, end = t["data_offsets"]
        out[name] = np.frombuffer(raw[8 + size + start:8 + size + end], "<f4").reshape(t["shape"])
    return out


def edits(path: pathlib.Path):
    """(layer, "mix" or "ffn", Q [n_embd, k], strengths [k]) of the file's entries."""
    if path.suffix == ".safetensors":
        t = safetensors(path)
        for name in sorted(t):
            if name.startswith("B."):
                for kind in ("mix", "ffn"):
                    yield int(name[2:]), kind, t[name], t["s." + name[2:]]
        return
    with np.load(path, allow_pickle=False) as z:
        q, scales = z["Q"], z["scales"]
        if "blocks" in z.files:
            entries = zip(z["blocks"].tolist(), z["kinds"].tolist(), scales.tolist(), strict=True)
        else:
            entries = ((layer, kind, s) for layer, row in enumerate(scales.tolist()) for kind, s in zip(("mix", "ffn"), row, strict=True))
        for layer, kind, s in entries:
            yield int(layer), kind, q, np.full(q.shape[1], s)


def convert(edit: pathlib.Path, meta: dict, out: pathlib.Path) -> int:
    arch, layers = writers(meta)
    w = GGUFWriter()
    w.add("general.architecture", arch)
    w.add("general.type", "adapter")
    w.add("adapter.type", "lora")
    count = 0
    for layer, kind, q, s in edits(edit):
        if not np.any(s):
            continue
        if not 0 <= layer < len(layers) or not np.allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-3):
            raise SystemExit(f"{edit}: layer {layer} is not the model's, or its directions are not orthonormal")
        for tensor in layers[layer][kind]:
            for name, m in (("a", q.T), ("b", -q * s)):   # [k, n_embd] and [n_embd, k]
                w.add_raw(f"blk.{layer}.{tensor}.output.lora_{name}", list(m.shape[::-1]), "F32", np.ascontiguousarray(m, "<f4").tobytes())
            count += 1
    w.write(out)
    return count


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    src, pack, dst = map(pathlib.Path, sys.argv[1:])
    print(f"{dst}: {convert(src, json.loads(ModelFile(str(pack)).read('meta')), dst)} steps on outputs")
