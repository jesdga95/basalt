"""A museglimmer pack with its DFlash 2 drafter's MLPs replaced by STQ_PAIR1 blobs, as a new file.

    python tools/convert/museglimmer_stq_drafter.py PACK.basalt BLOBS OUT.basalt

BLOBS holds one file per matrix, `L.ffn_gate.stq`, `L.ffn_up.stq` and `L.ffn_down.stq` for every drafter layer L, each the
engine's dense STQ blob: the pair-major trellis [rows/32][K/16][2][n] uint16, then suh[K] and svh[rows] fp16, of the table
pair1-w16-v1 (tools/convert/stq.py). The rate follows from the file's size. Encode them from the drafter release that PACK
holds: the NVFP4 and BF16 assistant releases have different weights. PACK must be an STQ pack; every other tensor's bytes
move unchanged, and PACK itself is only read. The drafter shapes drafts alone: the text model checks every one.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from model_file import ModelFile, ModelWriter  # noqa: E402
from verify_museglimmer_stq import (STQ_ALIGN, STQ_CODEBOOK, VerifyError, pair1_matrix_bytes, pair1_type_id,  # noqa: E402
                                    pair1_vec_bytes, parse_dense_layout)

MLP = ("ffn_gate", "ffn_up", "ffn_down")


def blob_rate(size: int, rows: int, K: int) -> int:
    """The PAIR1 rate n of a [rows][K] blob of `size` bytes."""
    trellis, unit = size - pair1_vec_bytes(K, rows), pair1_matrix_bytes(K, rows, 2) // 2
    if trellis <= 0 or trellis % unit or trellis // unit not in range(24, 65, 2):
        raise VerifyError(f"{size} bytes are no PAIR1 blob of [{rows}][{K}]")
    return trellis // unit


def layout_line(name: str, t: dict) -> str:
    K, rows = t["shape"]
    n = t["rate_n"]
    return (f"{name} {t['type_id']} {rows} {K} {n} {pair1_matrix_bytes(K, rows, n)} {pair1_vec_bytes(K, rows)} "
            f"{t['bytes']} {t['offset']}")


def splice(pack: str, blobs: str, out: str) -> dict:
    mf = ModelFile(pack)
    meta = copy.deepcopy(json.loads(mf.read("meta")))
    if meta.get("arch") != "museglimmer" or (meta.get("stq") or {}).get("codebook") != STQ_CODEBOOK:
        raise VerifyError(f"{pack}: not a museglimmer STQ pack of {STQ_CODEBOOK}")
    layers = int(meta["gguf_kv"].get("museglimmer.dflash.block_count", 0))
    if not layers:
        raise VerifyError(f"{pack}: no DFlash 2 drafter")
    text = mf.read("stq.layout").decode("utf-8")
    parse_dense_layout(text)
    tensors = meta["tensors"]
    new: dict[str, tuple[str, int]] = {}
    for layer in range(layers):
        for m in MLP:
            name = f"dflash.blk.{layer}.{m}"
            old = tensors.pop(name + ".weight")
            tensors.pop(name + ".scale", None)
            if old["type"] != "NVFP4_PLANES":
                raise VerifyError(f"{name}.weight is {old['type']}, expected NVFP4_PLANES")
            path = Path(blobs) / f"{layer}.{m}.stq"
            K, rows = old["shape"]
            size = path.stat().st_size
            n = blob_rate(size, rows, K)
            tensors[name + ".weight"] = {"type": "STQ_PAIR1", "type_id": pair1_type_id(n), "shape": [K, rows], "bytes": size,
                                         "offset": 0, "section": "stq", "how": "stq_pair1", "rate_n": n}
            new[name + ".weight"] = (str(path), size)

    # the gguf section without the replaced planes, the stq section with the blobs after its own
    gpath, goff, _ = mf.at("gguf")
    spath, soff, _ = mf.at("stq")
    kept = sorted((t["offset"], n) for n, t in tensors.items() if t.get("section", "gguf") == "gguf")
    old_stq = sorted((t["offset"], n) for n, t in tensors.items() if t.get("section") == "stq" and n not in new)
    lines = text.rstrip("\n").split("\n")
    w = ModelWriter(out, exclusive=True)
    try:
        for section in mf.names():
            if section == "gguf":
                at = w.add_parts("gguf", [(gpath, goff + o, tensors[n]["bytes"]) for o, n in kept])
                for (_, n), o in zip(kept, at):
                    tensors[n]["offset"] = o
            elif section == "stq":
                parts = [(spath, soff + o, tensors[n]["bytes"]) for o, n in old_stq]
                names = [n for _, n in old_stq] + list(new)
                at = w.add_parts("stq", parts + [(p, 0, size) for p, size in new.values()], align=STQ_ALIGN)
                for n, o in zip(names, at):
                    tensors[n]["offset"] = o
                head = [ln for ln in lines if ln.startswith("#")]
                lines = head + [layout_line(n, tensors[n]) for n in names]
            elif section == "stq.layout":
                w.add_bytes(section, ("\n".join(lines) + "\n").encode())
            elif section == "meta":
                per = meta["stq"].get("tensors")
                if isinstance(per, dict):
                    for n, (p, _) in new.items():
                        per[n] = {"blob_sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()}
                meta["drafter"]["bits"] += "; the MLPs replaced by STQ_PAIR1 (museglimmer_stq_drafter.py)"
                w.add_bytes("meta", json.dumps(meta).encode())
            else:
                w.add_file(section, *mf.at(section))
    except BaseException:
        w.f.close()
        Path(out).unlink()
        raise
    w.close()
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack")
    ap.add_argument("blobs")
    ap.add_argument("out")
    a = ap.parse_args(argv)
    try:
        splice(a.pack, a.blobs, a.out)
    except (VerifyError, OSError, KeyError) as e:
        print(f"museglimmer_stq_drafter: {e}", file=sys.stderr)
        return 1
    print(f"{a.out}: {Path(a.out).stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
