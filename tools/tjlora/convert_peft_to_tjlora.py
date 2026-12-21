#!/usr/bin/env python3
"""Convert a Hugging Face PEFT LoRA adapter (q_proj / v_proj) into Basalt TJLORA01 binary format.

Format (little-endian):
  Header (16 bytes):
    - 8 bytes: magic "TJLORA01"
    - uint32 : version (1)
    - uint32 : n_entries
  Per entry:
    - int32  : layer index
    - uint32 : proj (0 = q_proj, 1 = v_proj)
    - uint32 : in_dim
    - uint32 : out_dim
    - uint32 : rank
    - float32: scale (lora_alpha / r)
    - float32[rank * in_dim]  : A matrix (row-major)
    - float32[out_dim * rank] : B matrix (row-major)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import tempfile
from pathlib import Path

import numpy as np

PROJ_MAP = {
    "q_proj": 0,
    "v_proj": 1,
}


def write_tjlora(out_path: str, entries: list[dict]) -> None:
    if not entries:
        raise ValueError("An adapter needs at least one projection")
    target = Path(out_path)
    temp = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
    try:
        with temp:
            _write_entries(temp, entries)
        Path(temp.name).replace(target)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def _write_entries(f, entries):
    seen = set()
    f.write(b"TJLORA01")
    f.write(struct.pack("<II", 1, len(entries)))
    for e in entries:
        key = (e["layer"], e["proj"])
        if key in seen or key[0] < 0 or key[1] not in (0, 1):
            raise ValueError(f"Invalid or duplicate adapter entry {key}")
        seen.add(key)
        if not 1 <= e["rank"] <= 64 or min(e["in_dim"], e["out_dim"]) <= 0:
            raise ValueError(f"Invalid dimensions for entry {key}")
        A = np.ascontiguousarray(e["A"], dtype="<f4")
        B = np.ascontiguousarray(e["B"], dtype="<f4")
        if not math.isfinite(e["scale"]) or not np.isfinite(A).all() or not np.isfinite(B).all():
            raise ValueError(f"Non-finite weight or scale for entry {key}")
        if A.shape != (e["rank"], e["in_dim"]):
            raise ValueError(f"Bad A shape {A.shape}, expected ({e['rank']}, {e['in_dim']})")
        if B.shape != (e["out_dim"], e["rank"]):
            raise ValueError(f"Bad B shape {B.shape}, expected ({e['out_dim']}, {e['rank']})")
        f.write(
            struct.pack(
                "<iIIIIf",
                int(e["layer"]),
                int(e["proj"]),
                int(e["in_dim"]),
                int(e["out_dim"]),
                int(e["rank"]),
                float(e["scale"]),
            )
        )
        f.write(A.tobytes())
        f.write(B.tobytes())


def convert_peft_dir(in_dir: str, out_path: str) -> None:
    from safetensors.torch import load_file

    cfg_path = os.path.join(in_dir, "adapter_config.json")
    wt_path = os.path.join(in_dir, "adapter_model.safetensors")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    if not 1 <= r <= 64 or not math.isfinite(alpha):
        raise ValueError("Expected rank 1..64 and a finite LoRA alpha")
    if any(cfg.get(k) for k in ("rank_pattern", "alpha_pattern", "use_dora", "fan_in_fan_out")):
        raise ValueError("This converter requires uniform rank and alpha, standard Q/V orientation and no DoRA")
    scale = alpha / (math.sqrt(r) if cfg.get("use_rslora") else r)
    sd = load_file(wt_path)

    grouped: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    pat = re.compile(r"layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.(lora_A|lora_B)\.weight$")
    for k, v in sd.items():
        m = pat.search(k)
        if not m:
            raise ValueError(f"Unsupported LoRA tensor key (expected q_proj/v_proj): {k}")
        layer = int(m.group(1))
        proj = PROJ_MAP[m.group(2)]
        ab = m.group(3)
        pair = grouped.setdefault((layer, proj), {})
        if ab in pair:
            raise ValueError(f"Duplicate LoRA tensor for {layer}/{proj}/{ab}")
        pair[ab] = v.float().cpu().numpy()

    entries = []
    for (layer, proj), pair in sorted(grouped.items()):
        if set(pair) != {"lora_A", "lora_B"}:
            raise ValueError(f"Incomplete A/B pair at layer {layer}, projection {proj}")
        A = pair["lora_A"]
        B = pair["lora_B"]
        rank, in_dim = A.shape
        out_dim, rank2 = B.shape
        if not (rank == rank2 == r):
            raise ValueError(f"Rank mismatch at layer {layer}: {rank} vs {rank2} vs config r={r}")
        entries.append(
            {
                "layer": layer,
                "proj": proj,
                "in_dim": in_dim,
                "out_dim": out_dim,
                "rank": rank,
                "scale": scale,
                "A": A,
                "B": B,
            }
        )
    write_tjlora(out_path, entries)
    sz = os.path.getsize(out_path)
    print(f"Wrote {out_path}: {len(entries)} entries, {sz:,} bytes ({sz / 1024:.2f} KiB), scale={scale}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert PEFT q_proj/v_proj LoRA adapter to TJLORA01 binary.")
    ap.add_argument("peft_dir", help="Directory containing adapter_config.json and adapter_model.safetensors")
    ap.add_argument("out_path", help="Output .tjlora file path")
    args = ap.parse_args()
    convert_peft_dir(args.peft_dir, args.out_path)


if __name__ == "__main__":
    main()
