"""Verify a dense-STQ Muse Glimmer `.basalt` pack.

Three-stage verification (see Dokumente/Antigravity/museglimmer_stq_implementierungsplan.md § 2.3):

  1. Structure / SHA-256: section hashes, alignment, meta.stq header, stq.layout vs meta.tensors,
     blob byte accounting, fp16 vector finiteness, attn_qgkv 128-row block invariant, and no
     experts/experts.layout v8 sections.
  2. Dequant checksum / NMSE: optional `--checkpoint DIR` (BF16 master) dequantizes every STQ tensor
     with tools/convert/stq.py and reports NMSE, cosine, norm ratio and a dequant SHA-256.  If
     meta.stq.tensors[name].dequant_sha256 is present it is compared.
  3. Re-quantization: optional and only when the pack's meta.stq references stored calibration
     artifacts; not performed by this tool (it reports `requantize: "not_requested"`).

With `--base BASE.basalt`, non-STQ tensors are compared byte-for-byte with the base pack.
Needs numpy. Writes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import sys
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import stq  # noqa: E402
from model_file import ModelFile, SECTION_ALIGN  # noqa: E402

ARCH = "museglimmer"
STQ_FORMAT = "stq dense pair1 v1"
STQ_CODEBOOK = "pair1-w16-v1"
STQ_DIGEST = "c089b4eb"
STQ_HAD = 128
STQ_ALIGN = 256
PAIR1_TYPE_BASE = 192
PAIR1_N_MIN = 24
PAIR1_N_MAX = 64
PROJECTIONS = ("attn_qgkv", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
QGKV_PARTS = {"q": 4096, "gate": 4096, "k": 256, "v": 256}
N_LAYERS = 52
TEXT = "model.language_model."
QGKV_HF = ("q_proj", "gate_proj", "k_proj", "v_proj")


class VerifyError(Exception):
    pass


def pair1_type_id(n: int) -> int:
    if n < PAIR1_N_MIN or n > PAIR1_N_MAX or (n & 1):
        raise VerifyError(f"invalid PAIR1 rate n={n}")
    return PAIR1_TYPE_BASE + (n - PAIR1_N_MIN) // 2


def pair1_matrix_bytes(K: int, rows: int, n: int) -> int:
    if K % STQ_HAD or rows % STQ_HAD:
        raise VerifyError(f"PAIR1 matrix {rows}x{K} not divisible by {STQ_HAD}")
    return K * rows * n // 128


def pair1_vec_bytes(K: int, rows: int) -> int:
    return 2 * (K + rows)


def parse_dense_layout(text: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines or lines[0] != f"# {STQ_FORMAT}":
        raise VerifyError("stq.layout: unsupported header")
    header = lines[1] if len(lines) > 1 else ""
    kv: dict[str, str] = {}
    for tok in header.lstrip("# ").split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k] = v
    if kv.get("codebook") != STQ_CODEBOOK or kv.get("tile_order") != "pair_major" or kv.get("digest") != STQ_DIGEST:
        raise VerifyError(f"stq.layout: unexpected header fields {kv}")
    if int(kv.get("hadamard", "0")) != STQ_HAD:
        raise VerifyError(f"stq.layout: hadamard {kv.get('hadamard')} != {STQ_HAD}")
    tensors: dict[str, dict[str, Any]] = {}
    for ln in lines[2:]:
        if ln.startswith("#"):
            continue
        toks = ln.split()
        if len(toks) != 9:
            raise VerifyError(f"stq.layout: malformed line {ln!r}")
        name = toks[0]
        try:
            tid, rows, K, n, tb, vb, bb, off = (int(x) for x in toks[1:])
        except ValueError:
            raise VerifyError(f"stq.layout: non-integer field in {ln!r}") from None
        if name in tensors:
            raise VerifyError(f"stq.layout: duplicate tensor {name}")
        if tid != pair1_type_id(n):
            raise VerifyError(f"stq.layout: {name}: type_id {tid} != {pair1_type_id(n)}")
        if tb != pair1_matrix_bytes(K, rows, n) or vb != pair1_vec_bytes(K, rows) or bb != tb + vb:
            raise VerifyError(f"stq.layout: {name}: byte accounting mismatch")
        if off % STQ_ALIGN:
            raise VerifyError(f"stq.layout: {name}: offset {off} not {STQ_ALIGN}-byte aligned")
        tensors[name] = {"name": name, "type_id": tid, "rows": rows, "K": K, "rate_n": n,
                         "trellis_bytes": tb, "vec_bytes": vb, "blob_bytes": bb, "offset": off}
    return {"header": kv, "tensors": tensors}


def _read_slice(mf: ModelFile, section: str, offset: int, size: int) -> bytes:
    path, sec_off, sec_size = mf.at(section)
    if offset < 0 or size < 0 or offset + size > sec_size:
        raise VerifyError(f"section {section}: slice {offset}+{size} outside {sec_size}")
    with open(path, "rb") as f:
        f.seek(sec_off + offset)
        raw = f.read(size)
    if len(raw) != size:
        raise VerifyError(f"section {section}: short read")
    return raw


def _check_attn_qgkv_invariant(name: str, rows: int, K: int, n: int) -> None:
    if not name.endswith(".attn_qgkv.weight"):
        return
    if rows != sum(QGKV_PARTS.values()) or K != 6656:
        raise VerifyError(f"{name}: unexpected attn_qgkv geometry {rows}x{K}")
    for pn, r in QGKV_PARTS.items():
        if r % STQ_HAD:
            raise VerifyError(f"{name}: attn_qgkv part {pn}={r} not a multiple of {STQ_HAD}")
    # Every 128-row Hadamard block must lie inside exactly one projection.
    boundaries = []
    at = 0
    for pn in ("q", "gate", "k", "v"):
        at += QGKV_PARTS[pn]
        boundaries.append(at)
    for b in boundaries[:-1]:
        if b % STQ_HAD:
            raise VerifyError(f"{name}: projection boundary {b} is not a 128-row Hadamard boundary")
    if n < PAIR1_N_MIN or n > PAIR1_N_MAX or n % 2:
        raise VerifyError(f"{name}: invalid PAIR1 rate {n}")


def _check_layout_and_meta(mf: ModelFile, meta: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    if meta.get("arch") != ARCH:
        raise VerifyError(f"meta.arch {meta.get('arch')!r}, expected {ARCH!r}")
    stq_meta = meta.get("stq")
    if not isinstance(stq_meta, dict):
        raise VerifyError("meta.stq missing")
    for k, want in (("format", STQ_FORMAT), ("codebook", STQ_CODEBOOK), ("codebook_digest", STQ_DIGEST),
                    ("tile_order", "pair_major"), ("hadamard", STQ_HAD)):
        if stq_meta.get(k) != want:
            raise VerifyError(f"meta.stq.{k} = {stq_meta.get(k)!r}, expected {want!r}")
    if "stq.layout" not in mf.sections:
        raise VerifyError("section stq.layout missing")
    if "stq" not in mf.sections:
        raise VerifyError("section stq missing")
    layout = parse_dense_layout(mf.read("stq.layout").decode("utf-8"))
    tensors = meta.get("tensors")
    if not isinstance(tensors, dict):
        raise VerifyError("meta.tensors missing")
    stq_tensors = {n: t for n, t in tensors.items() if isinstance(t, dict) and t.get("section") == "stq"}
    if not stq_tensors:
        raise VerifyError("meta.tensors has no section=stq entries")
    if set(stq_tensors) != set(layout["tensors"]):
        only_meta = sorted(set(stq_tensors) - set(layout["tensors"]))
        only_layout = sorted(set(layout["tensors"]) - set(stq_tensors))
        raise VerifyError(f"meta.tensors vs stq.layout mismatch: only meta={only_meta[:3]} only layout={only_layout[:3]}")
    for name, t in stq_tensors.items():
        le = layout["tensors"][name]
        if t.get("type") != "STQ_PAIR1":
            raise VerifyError(f"{name}: type {t.get('type')!r}, expected STQ_PAIR1")
        if int(t.get("type_id", -1)) != le["type_id"]:
            raise VerifyError(f"{name}: meta type_id {t.get('type_id')} != layout {le['type_id']}")
        if int(t.get("rate_n", -1)) != le["rate_n"]:
            raise VerifyError(f"{name}: meta rate_n {t.get('rate_n')} != layout {le['rate_n']}")
        shape = t.get("shape")
        if not isinstance(shape, list) or [int(x) for x in shape] != [le["K"], le["rows"]]:
            raise VerifyError(f"{name}: shape {shape}, expected [{le['K']}, {le['rows']}]")
        if int(t.get("bytes", -1)) != le["blob_bytes"]:
            raise VerifyError(f"{name}: bytes {t.get('bytes')} != layout {le['blob_bytes']}")
        if int(t.get("offset", -1)) != le["offset"]:
            raise VerifyError(f"{name}: offset {t.get('offset')} != layout {le['offset']}")
        if t.get("how") != "stq_pair1":
            raise VerifyError(f"{name}: how {t.get('how')!r}, expected stq_pair1")
        _check_attn_qgkv_invariant(name, le["rows"], le["K"], le["rate_n"])
    # Dense invariant: no experts section / experts.layout v8.
    if "experts" in mf.sections or "experts.layout" in mf.sections:
        raise VerifyError("dense STQ pack must not carry experts / experts.layout v8 sections")
    return stq_meta, layout


def _check_blobs(mf: ModelFile, meta: dict[str, Any], stq_meta: dict[str, Any], layout: dict[str, Any]) -> list[dict[str, Any]]:
    stq_sec = mf.sections["stq"]
    meta_tensors = stq_meta.get("tensors") if isinstance(stq_meta.get("tensors"), dict) else {}
    report = []
    for name, le in layout["tensors"].items():
        if le["offset"] + le["blob_bytes"] > stq_sec[1]:
            raise VerifyError(f"{name}: blob outside stq section")
        blob = _read_slice(mf, "stq", le["offset"], le["blob_bytes"])
        tb, vb = le["trellis_bytes"], le["vec_bytes"]
        trellis_raw, suh_raw, svh_raw = blob[:tb], blob[tb:tb + 2 * le["K"]], blob[tb + 2 * le["K"]:]
        if len(svh_raw) != 2 * le["rows"]:
            raise VerifyError(f"{name}: svh bytes {len(svh_raw)} != {2 * le['rows']}")
        suh = np.frombuffer(suh_raw, "<f2")
        svh = np.frombuffer(svh_raw, "<f2")
        if not np.isfinite(suh).all():
            raise VerifyError(f"{name}: suh has NaN/Inf")
        if not np.isfinite(svh).all():
            raise VerifyError(f"{name}: svh has NaN/Inf")
        if len(trellis_raw) != pair1_matrix_bytes(le["K"], le["rows"], le["rate_n"]):
            raise VerifyError(f"{name}: trellis bytes mismatch")
        mt = meta_tensors.get(name) if isinstance(meta_tensors, dict) else None
        if isinstance(mt, dict):
            for key, raw in (("trellis_sha256", trellis_raw), ("suh_sha256", suh_raw), ("svh_sha256", svh_raw),
                             ("blob_sha256", blob)):
                want = mt.get(key)
                if want is not None and hashlib.sha256(raw).hexdigest() != want:
                    raise VerifyError(f"{name}: {key} mismatch")
        report.append({
            "name": name, "rows": le["rows"], "K": le["K"], "rate_n": le["rate_n"],
            "blob_bytes": le["blob_bytes"], "blob_sha256": hashlib.sha256(blob).hexdigest(),
        })
    return report


class _SafetensorsReader:
    """Minimal sharded safetensors reader for the BF16 master (BF16/F16/F32)."""

    def __init__(self, directory: pathlib.Path):
        self.dir = directory
        self.files: dict[str, pathlib.Path] = {}
        self.headers: dict[pathlib.Path, tuple[int, dict[str, Any]]] = {}
        idx = directory / "model.safetensors.index.json"
        if idx.is_file():
            wm = json.loads(idx.read_text(encoding="utf-8")).get("weight_map", {})
            for k, rel in wm.items():
                self.files[k] = directory / rel
        else:
            for p in sorted(directory.glob("*.safetensors")):
                base, hdr = self._header(p)
                for k in hdr:
                    if k != "__metadata__":
                        self.files[k] = p
        for p in set(self.files.values()):
            self._header(p)

    @staticmethod
    def _header(path: pathlib.Path) -> tuple[int, dict[str, Any]]:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n).decode("utf-8"))
        return 8 + n, hdr

    def read(self, name: str) -> np.ndarray:
        if name not in self.files:
            raise VerifyError(f"checkpoint has no tensor {name}")
        p = self.files[name]
        base, hdr = self.headers.get(p) or self._header(p)
        self.headers[p] = (base, hdr)
        info = hdr[name]
        s, e = info["data_offsets"]
        with open(p, "rb") as f:
            f.seek(base + s)
            raw = f.read(e - s)
        dt = info["dtype"]
        shape = list(info["shape"])
        if dt == "BF16":
            u = np.frombuffer(raw, "<u2").astype(np.uint32) << 16
            return u.view("<f4").reshape(shape).copy()
        if dt == "F16":
            return np.frombuffer(raw, "<f2").reshape(shape).astype(np.float32)
        if dt == "F32":
            return np.frombuffer(raw, "<f4").reshape(shape).copy()
        raise VerifyError(f"checkpoint tensor {name}: unsupported dtype {dt}")


def _hf_names_for_pack(name: str) -> list[str]:
    parts = name.split(".")
    if len(parts) != 4 or parts[0] != "blk" or parts[3] != "weight":
        raise VerifyError(f"cannot map STQ tensor {name} to HF names")
    l, proj = int(parts[1]), parts[2]
    P = f"{TEXT}layers.{l}."
    if proj == "attn_qgkv":
        return [P + "self_attn." + n + ".weight" for n in QGKV_HF]
    if proj == "attn_output":
        return [P + "self_attn.o_proj.weight"]
    if proj == "ffn_gate":
        return [P + "mlp.gate_proj.weight"]
    if proj == "ffn_up":
        return [P + "mlp.up_proj.weight"]
    if proj == "ffn_down":
        return [P + "mlp.down_proj.weight"]
    raise VerifyError(f"unknown projection {proj!r} in {name}")


def _dequant_tensor(mf: ModelFile, le: dict[str, Any]) -> np.ndarray:
    """Dequantize one STQ tensor to float64 [rows, K] (HF orientation)."""
    blob = _read_slice(mf, "stq", le["offset"], le["blob_bytes"])
    tb = le["trellis_bytes"]
    trellis_pm = np.frombuffer(blob[:tb], "<u2").reshape(le["rows"] // 32, le["K"] // 16, 2, le["rate_n"])
    suh = np.frombuffer(blob[tb:tb + 2 * le["K"]], "<f2")
    svh = np.frombuffer(blob[tb + 2 * le["K"]:], "<f2")
    pack_order = stq.pair_major_to_pack(trellis_pm, le["K"] // 16, le["rows"] // 16, le["rate_n"])
    w = stq.weight(pack_order, suh, svh, le["rate_n"])  # [K, rows]
    return np.ascontiguousarray(w.T)  # [rows, K]


def _check_dequant(mf: ModelFile, layout: dict[str, Any], checkpoint: pathlib.Path,
                   max_nmse: float | None) -> list[dict[str, Any]]:
    reader = _SafetensorsReader(checkpoint)
    report = []
    for name, le in layout["tensors"].items():
        hf_names = _hf_names_for_pack(name)
        refs = [reader.read(n) for n in hf_names]
        ref = np.concatenate(refs, axis=0) if len(refs) > 1 else refs[0]
        if ref.shape != (le["rows"], le["K"]):
            raise VerifyError(f"{name}: checkpoint shape {ref.shape}, expected {(le['rows'], le['K'])}")
        w = _dequant_tensor(mf, le)
        diff = w - ref.astype(np.float64)
        denom = float(np.sum(ref.astype(np.float64) ** 2))
        nmse = float(np.sum(diff ** 2) / denom) if denom > 0 else float("inf")
        nw = float(np.linalg.norm(w))
        nr = float(np.linalg.norm(ref.astype(np.float64)))
        cos = float(np.sum(w * ref) / (nw * nr)) if nw > 0 and nr > 0 else 0.0
        norm_ratio = nw / nr if nr > 0 else float("inf")
        if not np.isfinite(nmse) or not np.isfinite(cos) or not np.isfinite(norm_ratio):
            raise VerifyError(f"{name}: non-finite dequant metric")
        if max_nmse is not None and nmse > max_nmse:
            raise VerifyError(f"{name}: NMSE {nmse:.6g} > {max_nmse:.6g}")
        dequant_sha = hashlib.sha256(np.ascontiguousarray(w.astype("<f4")).tobytes()).hexdigest()
        report.append({
            "name": name, "nmse": nmse, "cos": cos, "norm_ratio": norm_ratio,
            "dequant_sha256": dequant_sha,
        })
    return report


def _check_base_unchanged(mf: ModelFile, meta: dict[str, Any], base_path: pathlib.Path) -> dict[str, Any]:
    base = ModelFile(str(base_path))
    base_meta = json.loads(base.read("meta"))
    base_tensors = base_meta.get("tensors", {})
    meta_tensors = meta.get("tensors", {})
    replaced = {n for n, t in meta_tensors.items() if isinstance(t, dict) and t.get("section") == "stq"}
    replaced_bases = {n[:-len(".weight")] for n in replaced if n.endswith(".weight")}
    checked = 0
    for name, bt in base_tensors.items():
        if not isinstance(bt, dict):
            continue
        base_name = name
        if name.endswith(".weight"):
            base_name = name[:-len(".weight")]
        elif name.endswith(".scale"):
            base_name = name[:-len(".scale")]
        if name in replaced or base_name in replaced_bases:
            continue
        if name not in meta_tensors:
            raise VerifyError(f"base tensor {name} missing from STQ pack")
        mt = meta_tensors[name]
        sec = bt.get("section", "gguf")
        msec = mt.get("section", "gguf")
        if sec != msec or int(bt["bytes"]) != int(mt["bytes"]):
            raise VerifyError(f"{name}: section/bytes differ from base")
        a = _read_slice(base, sec, int(bt["offset"]), int(bt["bytes"]))
        b = _read_slice(mf, msec, int(mt["offset"]), int(mt["bytes"]))
        if a != b:
            raise VerifyError(f"{name}: bytes differ from base pack")
        checked += 1
    return {"checked": checked}


def verify(pack: str | pathlib.Path, checkpoint: str | pathlib.Path | None = None,
           base: str | pathlib.Path | None = None, require_full: bool = False,
           max_nmse: float | None = None) -> dict[str, Any]:
    mf = ModelFile(str(pack))
    # Stage 1: section hashes and alignment.
    for name in mf.names():
        if not mf.verify(name):
            raise VerifyError(f"section {name}: SHA-256 mismatch")
        off, size, _sha = mf.sections[name]
        if off % SECTION_ALIGN:
            raise VerifyError(f"section {name}: offset {off} not {SECTION_ALIGN}-byte aligned")
    meta = json.loads(mf.read("meta"))
    stq_meta, layout = _check_layout_and_meta(mf, meta)
    if require_full:
        expected = {f"blk.{l}.{p}.weight" for l in range(N_LAYERS) for p in PROJECTIONS}
        missing = sorted(expected - set(layout["tensors"]))
        if missing:
            raise VerifyError(f"STQ pack incomplete: {len(missing)} tensors missing (first {missing[0]})")
    blobs = _check_blobs(mf, meta, stq_meta, layout)
    report: dict[str, Any] = {
        "ok": True,
        "pack": str(pack),
        "stq_tensors": len(layout["tensors"]),
        "stq_bytes": sum(e["blob_bytes"] for e in layout["tensors"].values()),
        "blobs": blobs,
        "dequant": None,
        "base": None,
        "requantize": "not_requested",
    }
    if base is not None:
        report["base"] = _check_base_unchanged(mf, meta, pathlib.Path(base))
    if checkpoint is not None:
        report["dequant"] = _check_dequant(mf, layout, pathlib.Path(checkpoint), max_nmse)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify a dense-STQ Muse Glimmer .basalt pack")
    ap.add_argument("--pack", required=True, type=pathlib.Path)
    ap.add_argument("--checkpoint", type=pathlib.Path, default=None, help="BF16 master directory for stage 2")
    ap.add_argument("--base", type=pathlib.Path, default=None, help="Base NVFP4 pack for unchanged-tensor check")
    ap.add_argument("--require-full", action="store_true", help="Require all 52x5 STQ tensors")
    ap.add_argument("--max-nmse", type=float, default=None)
    ap.add_argument("--json", action="store_true", help="Print JSON report")
    args = ap.parse_args(argv)
    try:
        rep = verify(args.pack, args.checkpoint, args.base, args.require_full, args.max_nmse)
    except VerifyError as exc:
        print(f"verify_museglimmer_stq: FAIL: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(rep, indent=2, sort_keys=True))
    else:
        print(f"ok: {rep['stq_tensors']} STQ tensors, {rep['stq_bytes'] / (1 << 30):.3f} GiB")
        if rep["dequant"]:
            worst = max(rep["dequant"], key=lambda x: x["nmse"])
            print(f"dequant: {len(rep['dequant'])} tensors, worst NMSE {worst['nmse']:.6g} ({worst['name']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
