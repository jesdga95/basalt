"""Attach Xing4.1-Flash's Layer-45 MTP speculative drafter (`model.layers.45.*`) to an existing
xing41 `.basalt` pack as the `mtp` section, without reconverting or moving main model weights.

Usage:
    python3 tools/convert/xing41_mtp_attach.py \\
        --shard model-00046-of-00046.safetensors --into PACK.basalt \\
        [--undo-dir DIR] [--dense-format q8_0|bf16|f32] [--experts nvfp4|q8_0]
    python3 tools/convert/xing41_mtp_attach.py \\
        --roll-back --into PACK.basalt --undo-dir DIR

Layout of the `mtp` section:
  1. 23 dense Layer-45 tensors (each 64-byte aligned), indexed in `meta["mtp"]["tensors"]` with
     `{type_id, shape, offset, bytes}` (GGUF innermost-first shape; `offset` relative to `mtp` section):
       - enorm, hnorm, shared_head_norm, attn_norm, ffn_norm, q_a_norm, kv_a_norm,
         indexer.k_norm.{weight,bias}, indexer.weights_proj, ffn_gate_inp, ffn_exp_probs_b -> F32
       - eh_proj, attn_{q_a,q_b,kv_a_mqa,kv_b,output}, indexer.{wq_b,wk},
         ffn_{gate,up,down}_shexp -> dense_format (Q8_0 by default)
  2. Padded to 4096 bytes: contiguous NVFP4 (type 40) or Q8_0 (type 8) routed expert blobs for
     `e = 0..n_expert-1`, each `[gate_proj | up_proj | down_proj | (16B NVFP4 scale tail)]`.
     Indexed in `meta["mtp"]["experts"]`.

No existing section moves or changes; `--roll-back` restores the pack bit for bit.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import checkpoint_xing41 as X  # noqa: E402
from model_file import ModelFile, append_section, undo_append  # noqa: E402

SECTION = "mtp"
DENSE_ALIGN = 64
EXPERT_ALIGN = 4096

MTP_EXTRA = {
    "enorm.weight": ("enorm.weight", "F32"),
    "hnorm.weight": ("hnorm.weight", "F32"),
    "eh_proj.weight": ("eh_proj.weight", "PROJ"),
    "shared_head.norm.weight": ("shared_head_norm.weight", "F32"),
}


def _die(msg: str) -> None:
    raise SystemExit(f"xing41-mtp-attach: {msg}")


def _pad_to(f, align: int) -> int:
    pos = f.tell()
    rem = pos % align
    if rem:
        f.write(b"\0" * (align - rem))
        pos += align - rem
    return pos


def attach_mtp(
    shard: pathlib.Path,
    into: pathlib.Path,
    undo_dir: pathlib.Path,
    layer: int = 45,
    dense_format: str = "q8_0",
    expert_format: str = "nvfp4",
) -> None:
    if not shard.is_file():
        _die(f"shard not found: {shard}")
    if not into.is_file():
        _die(f"pack not found: {into}")
    if undo_dir.exists():
        _die(f"undo-dir already exists: {undo_dir} (remove it or pick a fresh path)")

    mf = ModelFile(str(into))
    if SECTION in mf.sections:
        _die(f"{into} already contains section {SECTION!r}")
    meta = json.loads(mf.read("meta").decode("utf-8"))
    arch = meta.get("arch") or meta.get("architecture") or meta.get("model", {}).get("architecture")
    if arch != X.ARCH:
        _die(f"{into} has architecture {arch!r}, expected {X.ARCH!r}")

    # Read geometry from GGUF or meta to verify dimensions
    data_base, hdr = X._read_safetensors_header(shard)
    pfx = f"model.layers.{layer}."

    dense_map: dict[str, tuple[str, str]] = {}
    dense_map.update(MTP_EXTRA)
    dense_map.update(X.LAYER_COMMON)
    dense_map.update(X.LAYER_INDEXER)
    dense_map.update(X.LAYER_MOE_DENSE)

    missing = [pfx + k for k in dense_map if (pfx + k) not in hdr]
    if missing:
        _die(f"{shard.name} missing {len(missing)} required Layer-{layer} dense tensors (e.g. {missing[0]})")

    # Discover n_expert from shard
    n_expert = 0
    while f"{pfx}mlp.experts.{n_expert}.gate_proj.weight" in hdr:
        n_expert += 1
    if n_expert <= 0:
        _die(f"{shard.name} has no model.layers.{layer}.mlp.experts.*.gate_proj.weight tensors")

    gate0 = hdr[f"{pfx}mlp.experts.0.gate_proj.weight"]["shape"]
    n_ff_exp, n_embd = int(gate0[0]), int(gate0[1])
    blob_bytes = X.expert_blob_bytes(n_embd, n_ff_exp, expert_format)
    exp_type = X.NVFP4 if expert_format == "nvfp4" else X.Q8_0

    t0 = time.time()
    print(
        f"xing41-mtp-attach: layer={layer} n_embd={n_embd} n_ff_exp={n_ff_exp} "
        f"n_expert={n_expert} dense={dense_format} experts={expert_format} "
        f"(blob={blob_bytes / (1024 * 1024):.2f} MiB)",
        flush=True,
    )

    tmp_fd, tmp_path = tempfile.mkstemp(prefix="xing41_mtp_", suffix=".bin", dir=str(into.parent))
    os.close(tmp_fd)
    try:
        tensors_meta: dict[str, dict] = {}
        with open(tmp_path, "wb") as out:
            for hf_sfx, (b_sfx, kind) in dense_map.items():
                hf_key = pfx + hf_sfx
                raw, tname, ne = X._encode_dense_tensor(shard, data_base, hdr[hf_key], kind, dense_format)
                off = _pad_to(out, DENSE_ALIGN)
                out.write(raw)
                tensors_meta[f"mtp.{b_sfx}"] = {
                    "type_id": X.TYPE_ID[tname],
                    "shape": ne,
                    "offset": off,
                    "bytes": len(raw),
                }
            dense_end = out.tell()
            exp_off = _pad_to(out, EXPERT_ALIGN)
            print(
                f"  dense: {len(tensors_meta)} tensors ({dense_end / (1024 * 1024):.2f} MiB) in {time.time() - t0:.1f}s",
                flush=True,
            )

            te0 = time.time()
            for e in range(n_expert):
                blob = X._quantize_expert(shard, data_base, hdr, layer, e, expert_format)
                if len(blob) != blob_bytes:
                    _die(f"expert {e}: blob size {len(blob)} != expected {blob_bytes}")
                out.write(blob)
                if (e + 1) % 64 == 0 or (e + 1) == n_expert:
                    print(f"  experts: {e + 1}/{n_expert} ({time.time() - te0:.1f}s)", flush=True)

            total_bytes = out.tell()

        meta[SECTION] = {
            "version": 1,
            "layer": layer,
            "dense_format": dense_format,
            "expert_format": expert_format,
            "n_expert": n_expert,
            "tensors": tensors_meta,
            "experts": {
                "gu_type": exp_type,
                "d_type": exp_type,
                "offset": exp_off,
                "blob_bytes": blob_bytes,
                "n_expert": n_expert,
            },
        }
        new_meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        print(
            f"  appending section {SECTION!r} ({total_bytes / (1024 ** 3):.2f} GiB) into {into.name} ...",
            flush=True,
        )
        append_section(str(into), SECTION, tmp_path, new_meta_bytes, str(undo_dir))
        print(f"  done in {time.time() - t0:.1f}s (undo saved to {undo_dir})", flush=True)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Attach or roll back Xing4.1-Flash Layer-45 MTP drafter section.")
    ap.add_argument("--into", required=True, type=pathlib.Path, help="Target xing41 .basalt pack")
    ap.add_argument("--shard", type=pathlib.Path, help="Safetensors shard holding model.layers.45.*")
    ap.add_argument("--undo-dir", type=pathlib.Path, help="Directory for append_section undo snapshot")
    ap.add_argument("--layer", type=int, default=45, help="MTP layer index in shard (default: 45)")
    ap.add_argument("--dense-format", choices=("q8_0", "bf16", "f32"), default="q8_0")
    ap.add_argument("--experts", choices=("nvfp4", "q8_0"), default="nvfp4")
    ap.add_argument("--roll-back", action="store_true", help="Restore pack bit-for-bit using --undo-dir")
    args = ap.parse_args()

    undo_dir = args.undo_dir or args.into.with_suffix(".mtp_undo")
    if args.roll_back:
        undo_append(str(args.into), str(undo_dir))
        print(f"xing41-mtp-attach: rolled back {args.into} from {undo_dir}")
        return
    if not args.shard:
        _die("--shard is required unless --roll-back is set")
    attach_mtp(args.shard, args.into, undo_dir, args.layer, args.dense_format, args.experts)


if __name__ == "__main__":
    main()
