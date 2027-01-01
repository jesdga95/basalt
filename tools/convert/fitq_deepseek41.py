"""Convert a FITQ 2.0 DeepSeek-V4.1 checkpoint folder into a .basalt pack (--fitq DIR).

Reuses deepseek41_release.py for tokenizer, metadata, Engram hash constants, and vision GGUF maps.
All supported weights are copied natively with zero re-quantization:
  experts        per-expert FITQ2 blobs (types 240..254, output-major streams) + experts.layout v8
  gguf           dense FITQ2 blobs (types 240..255), token_embd.weight int8row (256),
                 exact F32/BF16 tensors, and the 11 tiny indexer matrices decoded FP64->BF16
  engram         packedrow rows (types 260..274: [F16 scale | streams]), unit recorded in meta.engram.fitq_unit
  vision/mmproj  vision tower reconstructed FP64->BF16 as a deepseek41v clip GGUF (unless --no-vision)
  dspark/gguf    native FITQ2 dflash GGUF built from mtp.* tensors when present in fitq_manifest.json
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import struct
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fitq as FQ  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import TENSOR_ALIGN  # noqa: E402

EXPERT_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(gate_up|down)$")
ENGRAM_RE = re.compile(r"^layers\.(\d+)\.engram\.embed\.weight$")
LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
MTP_RE = re.compile(r"^mtp\.")
MTP_STAGE_RE = re.compile(r"^mtp\.(\d+)\.(.+)$")
MTP_EXP_RE = re.compile(r"^ffn\.experts\.(\d+)\.(gate_up|down)$")
VISION_RE = re.compile(r"^(vision\.|aligner\.|image_)")

TYPE_ID_EXTRA = {"F32": 0, "BF16": 30, "INT8ROW": FQ.FITQ_INT8ROW, "PLAIN8": FQ.FITQ_PLAIN8}
ENGRAM_CHUNK_ROWS = 1 << 19


def _read_st_tensor(path: pathlib.Path, hdr: dict, base: int, st_name: str, want_dtype: str | None = None) -> np.ndarray:
    info = hdr[st_name]
    dt = info["dtype"]
    if want_dtype is not None and dt != want_dtype:
        raise FQ.FitqError(f"{path.name}:{st_name}: expected {want_dtype}, got {dt}")
    s, e = info["data_offsets"]
    nbytes = e - s
    np_dt = {
        "U8": np.uint8, "I8": np.int8, "U16": "<u2", "I16": "<i2", "U32": "<u4", "I32": "<i4",
        "F16": "<u2", "BF16": "<u2", "F32": "<f4", "F64": "<f8",
    }.get(dt)
    if np_dt is None:
        raise FQ.FitqError(f"{path.name}:{st_name}: unsupported dtype {dt}")
    arr = np.fromfile(path, dtype=np_dt, count=nbytes // FQ.ST_ITEMSIZE[dt], offset=base + s)
    return arr.reshape(info["shape"])


def _exact_to_f32(arr: np.ndarray, dt: str) -> np.ndarray:
    if dt == "F32":
        return np.ascontiguousarray(arr, "<f4")
    if dt == "BF16":
        return S._bf16_to_f32(arr)
    if dt == "F16":
        return arr.view("<f2").astype(np.float32)
    raise FQ.FitqError(f"cannot widen dtype {dt} to F32")


def _exact_to_bf16_u16(arr: np.ndarray, dt: str) -> np.ndarray:
    if dt == "BF16":
        return np.ascontiguousarray(arr, "<u2")
    if dt == "F32":
        return FQ._f32_to_bf16_rn(arr)
    raise FQ.FitqError(f"cannot store dtype {dt} as BF16")


def _type_id_of_name(name: str) -> int:
    return TYPE_ID_EXTRA[name] if name in TYPE_ID_EXTRA else FQ.CODES_V2[name].type_id


def _type_name_of_id(tid: int) -> str:
    if tid == 0:
        return "F32"
    if tid == 30:
        return "BF16"
    if tid == FQ.FITQ_PLAIN8:
        return "FITQ_PLAIN8"
    if tid == FQ.FITQ_INT8ROW:
        return "FITQ_INT8ROW"
    for c in FQ.CODES_V2.values():
        if c.type_id == tid:
            return c.name.upper()
        if c.row_type_id == tid:
            return f"ENGRAM_{c.name.upper()}"
    raise FQ.FitqError(f"unknown FITQ type id {tid}")


def _form_for_exact_key(key: str, arch) -> tuple[str, str]:
    """Return (dst_type, method) for a non-quantized GGUF tensor key."""
    if key in arch.F32_GLOBAL:
        return "F32", "f32"
    if key.startswith("blk."):
        parts = key.split(".", 2)
        if len(parts) == 3 and parts[1].isdigit():
            suf = parts[2]
            if suf in arch.F32_LAYER:
                return "F32", "f32"
            if suf in arch.F32_OR_BF16_LAYER:
                return "BF16", "bf16"
            if suf in arch.BF16_LAYER:
                return "BF16", "bf16"
    return "BF16", "bf16"


def _must_be_bf16_key(key: str, arch) -> bool:
    if key.startswith("blk."):
        parts = key.split(".", 2)
        if len(parts) == 3 and parts[1].isdigit() and parts[2] in arch.BF16_LAYER:
            return True
    return False


class _ShardCache:
    """Reads FITQ safetensors shards in order; caches sign vectors; deletes shards if stream=True."""

    def __init__(self, folder: pathlib.Path, manifest: dict, stream: bool):
        self.dir = folder
        self.shards = manifest["meta"]["shards"]
        self.stream = stream
        self._hdrs: dict[int, tuple[dict, int]] = {}
        self.signs: dict[str, np.ndarray] = {}
        self.tensors_meta = manifest["tensors"]
        self.remaining: dict[int, int] = {}

    def add_consumer(self, shard_idx: int) -> None:
        self.remaining[shard_idx] = self.remaining.get(shard_idx, 0) + 1

    def mark_consumed(self, shard_idx: int) -> None:
        if shard_idx not in self.remaining:
            return
        self.remaining[shard_idx] -= 1
        if self.remaining[shard_idx] <= 0:
            self.remaining.pop(shard_idx, None)
            self.release_shard(shard_idx)

    def shard_path(self, idx: int) -> pathlib.Path:
        return self.dir / self.shards[idx]["file"]

    def open_shard(self, idx: int) -> tuple[dict, int]:
        if idx not in self._hdrs:
            p = self.shard_path(idx)
            if self.stream and not p.is_file():
                print(f"  waiting for {p.name} ...", flush=True)
                while not p.is_file():
                    time.sleep(5)
            if not p.is_file():
                raise FQ.FitqError(f"missing shard: {p}")
            head, base = S.read_safetensors_header(p)
            self._hdrs[idx] = (head, base)
            # Load all sign vectors stored in this shard immediately.
            for name, rec in self.tensors_meta.items():
                if rec["kind"] == "signs" and int(rec["shard"]) == idx:
                    st_name = rec["parts"]["bits"]
                    arr = _read_st_tensor(p, head, base, st_name, "U32")
                    self.signs[name] = np.ascontiguousarray(arr, "<u4")
        return self._hdrs[idx]

    def read_part(self, shard_idx: int, st_name: str, want_dtype: str | None = None) -> np.ndarray:
        head, base = self.open_shard(shard_idx)
        return _read_st_tensor(self.shard_path(shard_idx), head, base, st_name, want_dtype)

    def get_sign(self, name: str | None) -> np.ndarray | None:
        if name is None:
            return None
        if name not in self.signs:
            rec = self.tensors_meta[name]
            self.open_shard(int(rec["shard"]))
        return self.signs[name]

    def release_shard(self, idx: int) -> None:
        if self.stream:
            self._hdrs.pop(idx, None)
            self.shard_path(idx).unlink(missing_ok=True)


def _pack_dense_from_rec(cache: _ShardCache, rec: dict, name: str, groups: int = 1) -> tuple[bytes, int, list[int]]:
    kind = rec["kind"]
    n_out, n_in = int(rec["shape"][0]), int(rec["shape"][1])
    rot_in = int(rec["rot_in"])
    rot_out = int(rec["rot_out"])
    sh = int(rec["shard"])
    s_row = cache.read_part(sh, rec["parts"]["s_row"], "F32")
    sig_in = cache.get_sign(rec.get("sign_in")) if rot_in > 1 else None
    sig_out = cache.read_part(sh, rec["parts"]["out_signs"], "U32") if rot_out > 1 else None
    if kind == "packed":
        c = FQ.CODES_V2[rec["code"]]
        streams_im = cache.read_part(sh, rec["parts"]["streams"], "U32")
        streams_om = FQ.transpose_streams_output_major(streams_im, n_out, n_in, c.W)
        unit = float(rec["unit"])
        blob = FQ.pack_dense_blob(c.type_id, streams_om.tobytes(), s_row, unit, rot_in, rot_out,
                                  sig_in, sig_out, n_out, n_in, groups=groups, label=name)
        return blob, c.type_id, [n_in, n_out]
    if kind == "plain8":
        u8 = cache.read_part(sh, rec["parts"]["u8"], "U8")
        blob = FQ.pack_dense_blob(FQ.FITQ_PLAIN8, np.ascontiguousarray(u8, np.uint8).tobytes(), s_row, 1.0,
                                  rot_in, rot_out, sig_in, sig_out, n_out, n_in, groups=groups, label=name)
        return blob, FQ.FITQ_PLAIN8, [n_in, n_out]
    raise FQ.FitqError(f"{name}: unsupported dense FITQ kind {kind!r}")


def _decode_to_bf16_from_rec(cache: _ShardCache, rec: dict, name: str) -> np.ndarray:
    sh = int(rec["shard"])
    kind = rec["kind"]
    if kind == "exact":
        arr = cache.read_part(sh, rec["parts"]["data"])
        return _exact_to_bf16_u16(arr, rec["dtype"])
    rot_in = int(rec["rot_in"])
    rot_out = int(rec["rot_out"])
    s_row = cache.read_part(sh, rec["parts"]["s_row"], "F32")
    sig_in = cache.get_sign(rec.get("sign_in")) if rot_in > 1 else None
    sig_out = cache.read_part(sh, rec["parts"]["out_signs"], "U32") if rot_out > 1 else None
    if kind == "packed":
        c = FQ.CODES_V2[rec["code"]]
        streams_im = cache.read_part(sh, rec["parts"]["streams"], "U32")
        return FQ.decode_packed_to_bf16(streams_im, s_row, c, float(rec["unit"]), sig_in, rot_in, sig_out, rot_out)
    if kind == "plain8":
        u8 = cache.read_part(sh, rec["parts"]["u8"], "U8")
        return FQ.decode_plain8_to_bf16(u8, s_row, sig_in, rot_in, sig_out, rot_out)
    raise FQ.FitqError(f"{name}: cannot decode kind {kind!r} to BF16")


def _mtp_tensor_shards(tmeta: dict) -> list[int]:
    return [int(rec["shard"]) for tname, rec in tmeta.items() if rec["kind"] != "signs" and MTP_RE.match(tname)]


def build_fitq_dspark_gguf(
    d: pathlib.Path,
    out_path: pathlib.Path,
    *,
    manifest: dict | None = None,
    cache: _ShardCache | None = None,
    cfg: dict | None = None,
    typed_tok: dict | None = None,
    name: str | None = None,
    mark_consumed: bool = False,
) -> bool:
    """Build a native FITQ 2.0 `dspark/gguf` from mtp.* tensors in a FITQ checkpoint directory.

    Returns False if `fitq_manifest.json` contains no `mtp.*` tensors.
    """
    import deepseek41_release as R
    from gguf_writer import GGUFWriter

    d = pathlib.Path(d)
    if manifest is None:
        manifest = FQ.load_manifest_v2(d)
    tmeta = manifest["tensors"]
    mtp_tensors = {tn: rec for tn, rec in tmeta.items() if rec["kind"] != "signs" and MTP_RE.match(tn)}
    if not mtp_tensors:
        return False

    if cfg is None:
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "deepseek_v41":
        raise FQ.FitqError(f"DSpark FITQ2 currently supports deepseek_v41, got {cfg.get('model_type')!r}")
    tc = cfg.get("text_config", cfg)
    n_stage = int(tc["num_nextn_predict_layers"])
    n_exp = int(tc["dspark_n_routed_experts"])
    n_embd = int(tc["hidden_size"])
    n_ff = int(tc["moe_intermediate_size"])
    o_groups = int(tc["o_groups"])
    if name is None:
        name = d.name
    if typed_tok is None:
        typed_tok, _ = R.model_kv(d, cfg, name)
    if cache is None:
        cache = _ShardCache(d, manifest, stream=False)

    experts_map: dict[tuple[int, int], dict[str, dict]] = {}
    dense_items: dict[str, tuple[str, dict]] = {}
    dropped_shards: list[int] = []
    for tname, rec in mtp_tensors.items():
        m = MTP_STAGE_RE.match(tname)
        if not m:
            raise FQ.FitqError(f"unexpected MTP tensor name {tname}")
        s, rest = int(m.group(1)), m.group(2)
        if s >= n_stage:
            raise FQ.FitqError(f"MTP stage {s} out of range ({n_stage}) for {tname}")
        if rest in R.DSPARK_DROPPED:
            dropped_shards.append(int(rec["shard"]))
            continue
        em = MTP_EXP_RE.match(rest)
        if em:
            e, role = int(em.group(1)), em.group(2)
            experts_map.setdefault((s, e), {})[role] = rec
        elif rest in R.LAYER:
            dense_items[f"blk.{s}.{R.LAYER[rest]}"] = (tname, rec)
        elif rest in R.DSPARK_ROOT:
            dense_items[R.DSPARK_ROOT[rest]] = (tname, rec)
        else:
            raise FQ.FitqError(f"unknown MTP tensor {tname}")

    for s in range(n_stage):
        for e in range(n_exp):
            pair = experts_map.get((s, e))
            if not pair or "gate_up" not in pair or "down" not in pair:
                raise FQ.FitqError(f"missing FITQ DSpark expert ({s}, {e})")

    gv = GGUFWriter(alignment=32)
    for k, (t, val) in R.dspark_kv(cfg, typed_tok, name).items():
        gv.add(k, val, t)

    with tempfile.TemporaryDirectory(prefix="ds41-fitq-dspark-", dir=out_path.parent) as tmp_dir:
        tmp = pathlib.Path(tmp_dir)
        # 1. Non-expert tensors (dense FITQ2 blobs + exact F32 / BF16 Markov)
        for gname, (tname, rec) in sorted(dense_items.items()):
            kind = rec["kind"]
            sh = int(rec["shard"])
            if kind in ("packed", "plain8"):
                groups = o_groups if gname.endswith(".attn_output_a.weight") else 1
                blob, tid, shape_gguf = _pack_dense_from_rec(cache, rec, tname, groups=groups)
                gv.add_raw(gname, shape_gguf, _type_name_of_id(tid), blob)
            elif kind == "exact":
                arr = cache.read_part(sh, rec["parts"]["data"])
                shape_gguf = [int(x) for x in reversed(rec["shape"])]
                if gname in ("markov_w1.weight", "markov_w2.weight"):
                    bf = _exact_to_bf16_u16(arr, rec["dtype"])
                    gv.add_raw(gname, shape_gguf, "BF16", bf.tobytes())
                else:
                    f32 = _exact_to_f32(arr, rec["dtype"])
                    if not np.isfinite(f32).all():
                        raise FQ.FitqError(f"{tname}: non-finite value")
                    gv.add_raw(gname, shape_gguf, "F32", f32.tobytes())
            else:
                raise FQ.FitqError(f"{tname}: unexpected DSpark FITQ kind {kind!r}")
            if mark_consumed:
                cache.mark_consumed(sh)

        # 2. Routed experts per stage: contiguous FITQ2 expert blobs
        exp_gu_tid: int | None = None
        exp_dn_tid: int | None = None
        for s in range(n_stage):
            sp = tmp / f"dspark_stage_{s}.fitq"
            s_blen = -1
            with sp.open("wb") as fh:
                for e in range(n_exp):
                    gu_r = experts_map[(s, e)]["gate_up"]
                    dn_r = experts_map[(s, e)]["down"]
                    c_gu = FQ.CODES_V2[gu_r["code"]]
                    c_dn = FQ.CODES_V2[dn_r["code"]]
                    if exp_gu_tid is None:
                        exp_gu_tid, exp_dn_tid = c_gu.type_id, c_dn.type_id
                    elif exp_gu_tid != c_gu.type_id or exp_dn_tid != c_dn.type_id:
                        raise FQ.FitqError(
                            f"DSpark stage {s} expert {e} has mixed FITQ types ({c_gu.name}/{c_dn.name})"
                        )
                    gu_sh, dn_sh = int(gu_r["shard"]), int(dn_r["shard"])
                    gu_om = FQ.transpose_streams_output_major(
                        cache.read_part(gu_sh, gu_r["parts"]["streams"], "U32"), 2 * n_ff, n_embd, c_gu.W)
                    dn_om = FQ.transpose_streams_output_major(
                        cache.read_part(dn_sh, dn_r["parts"]["streams"], "U32"), n_embd, n_ff, c_dn.W)
                    gu_sr = cache.read_part(gu_sh, gu_r["parts"]["s_row"], "F32")
                    dn_sr = cache.read_part(dn_sh, dn_r["parts"]["s_row"], "F32")
                    gu_sin = cache.get_sign(gu_r["sign_in"])
                    gu_sout = cache.read_part(gu_sh, gu_r["parts"]["out_signs"], "U32")
                    dn_sin = cache.get_sign(dn_r["sign_in"])
                    dn_sout = cache.read_part(dn_sh, dn_r["parts"]["out_signs"], "U32")
                    blob = FQ.pack_expert_blob(
                        gu_om, dn_om, gu_sr, dn_sr, gu_sin, gu_sout, dn_sin, dn_sout,
                        float(gu_r["unit"]), float(dn_r["unit"]), n_embd, n_ff, f"MTP{s}.E{e}")
                    if s_blen < 0:
                        s_blen = len(blob)
                    elif len(blob) != s_blen:
                        raise FQ.FitqError(f"DSpark stage {s} expert {e} blob size mismatch")
                    fh.write(blob)
                    if mark_consumed:
                        cache.mark_consumed(gu_sh)
                        cache.mark_consumed(dn_sh)
            assert exp_gu_tid is not None and s_blen > 0
            gv.add_file(f"blk.{s}.ffn_fitq_exps.weight", [s_blen, n_exp], _type_name_of_id(exp_gu_tid), sp)
            print(f"  DSpark stage {s} FITQ2 experts staged ({n_exp} x {s_blen} B)", flush=True)

        if exp_gu_tid is not None and exp_dn_tid is not None and exp_dn_tid != exp_gu_tid:
            gv.add("dflash.fitq.expert_down_type", exp_dn_tid, "u32")
        if mark_consumed:
            for sh in dropped_shards:
                cache.mark_consumed(sh)
        gv.write(out_path)
    return True


def convert_fitq_deepseek41(a, Job, source_record) -> None:
    """Entry point for tools/convert/convert.py --fitq DIR on a DeepSeek-V4.1 FITQ 2.0 checkpoint."""
    import arch as A
    import deepseek41_release as R
    import tokenizer
    from arch.deepseek41 import ENGRAM_TENSOR
    from gguf_reader import TensorInfo
    from gguf_writer import GGUFWriter

    d = pathlib.Path(a.fitq)
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        raise SystemExit(f"convert: {out} exists (use --force to overwrite)")
    for req_file in ("config.json", "fitq_manifest.json", "tokenizer.json", "tokenizer_config.json"):
        if not (d / req_file).is_file():
            raise SystemExit(f"convert: {d / req_file} not found")

    try:
        manifest = FQ.load_manifest_v2(d)
    except FQ.FitqError as e:
        raise SystemExit(f"convert: {e}")

    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "deepseek_v41":
        raise SystemExit(f"convert: --fitq currently supports deepseek_v41, got {cfg.get('model_type')!r}")
    tc = cfg.get("text_config", cfg)
    n_layers = int(tc["num_hidden_layers"])
    n_expert = int(tc["n_routed_experts"])
    n_embd = int(tc["hidden_size"])
    n_ff = int(tc["moe_intermediate_size"])
    o_groups = int(tc["o_groups"])
    name = a.name or d.name
    arch = A.for_architecture("deepseek41")
    typed_tok, kv = R.model_kv(d, cfg, name)

    tmeta = manifest["tensors"]
    cache = _ShardCache(d, manifest, a.stream_shards)

    # Categorize tensors from manifest
    experts_map: dict[tuple[int, int], dict[str, dict]] = {}
    engram_map: dict[int, tuple[str, dict]] = {}
    engram_gate: dict[int, dict[str, tuple[str, dict]]] = {}
    gguf_items: dict[str, tuple[str, dict]] = {}
    vision_items: dict[str, tuple[str, dict]] = {}
    for tname, rec in tmeta.items():
        if rec["kind"] == "signs":
            continue
        if MTP_RE.match(tname):
            continue
        m = EXPERT_RE.match(tname)
        if m:
            l, e, role = int(m.group(1)), int(m.group(2)), m.group(3)
            experts_map.setdefault((l, e), {})[role] = rec
            continue
        m = ENGRAM_RE.match(tname)
        if m:
            engram_map[int(m.group(1))] = (tname, rec)
            continue
        if VISION_RE.match(tname):
            if not a.no_vision:
                vision_items[tname] = (tname, rec)
            continue
        m = LAYER_RE.match(tname)
        if m:
            l, suf = int(m.group(1)), m.group(2)
            if suf in R.ENGRAM_GATE:
                engram_gate.setdefault(l, {})[suf] = (tname, rec)
                continue
            if suf not in R.LAYER:
                raise SystemExit(f"convert: unknown FITQ layer tensor {tname}")
            gname = f"blk.{l}.{R.LAYER[suf]}"
            gguf_items[gname] = (tname, rec)
        elif tname in R.GLOBAL:
            gguf_items[R.GLOBAL[tname]] = (tname, rec)
        else:
            raise SystemExit(f"convert: unknown FITQ global tensor {tname}")

    for l in range(n_layers):
        for e in range(n_expert):
            pair = experts_map.get((l, e))
            if not pair or "gate_up" not in pair or "down" not in pair:
                raise SystemExit(f"convert: missing FITQ expert ({l}, {e})")

    # Validate Engram tables share one code and unit
    engram_layers = sorted(engram_map)
    if not engram_layers:
        raise SystemExit("convert: FITQ checkpoint has no Engram table")
    engram_code: FQ.FitqCode | None = None
    engram_unit: float | None = None
    for l in engram_layers:
        tn, rec = engram_map[l]
        if rec["kind"] != "packedrow":
            raise SystemExit(f"convert: {tn}: expected packedrow Engram table, got {rec['kind']!r}")
        c = FQ.CODES_V2[rec["code"]]
        u = float(rec["unit"])
        if engram_code is None:
            engram_code, engram_unit = c, u
        elif engram_code.name != c.name or engram_unit != u:
            raise SystemExit(f"convert: Engram tables differ in code/unit across layers")
    assert engram_code is not None and engram_unit is not None

    partial, w = S.stage_pack(out)
    job = Job(w)
    spool = pathlib.Path(tempfile.mkdtemp(prefix="ds41-fitq-spool-"))
    spooled: dict[str, tuple[str, int, int, list[int]]] = {}  # key -> (path, bytes, type_id, gguf_shape)
    vision_spooled: dict[str, tuple[str, int, str, list[int]]] = {}
    ok = False
    try:
        # 1. tokenizer/*
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)

        # Pre-load sign shards so every sign_in reference works even with mixed shard ordering.
        for _, rec in tmeta.items():
            if rec["kind"] == "signs":
                cache.open_shard(int(rec["shard"]))

        # Count non-sign tensors per shard so --stream-shards deletes each shard only after its last read.
        for _, rec in gguf_items.values():
            cache.add_consumer(int(rec["shard"]))
        for pair in engram_gate.values():
            cache.add_consumer(int(pair["engram.q_weight"][1]["shard"]))
            cache.add_consumer(int(pair["engram.k_weight"][1]["shard"]))
        for pair in experts_map.values():
            cache.add_consumer(int(pair["gate_up"]["shard"]))
            cache.add_consumer(int(pair["down"]["shard"]))
        for _, rec in vision_items.values():
            cache.add_consumer(int(rec["shard"]))
        for _, rec in engram_map.values():
            cache.add_consumer(int(rec["shard"]))
        mtp_shards = _mtp_tensor_shards(tmeta)
        for sh in mtp_shards:
            cache.add_consumer(sh)

        total_engram_rows = sum(int(engram_map[l][1]["shape"][0]) for l in engram_layers)
        engram_tid = engram_code.row_type_id
        engram_row_b = 2 + 4 * engram_code.W
        engram_bytes = total_engram_rows * engram_row_b
        et = TensorInfo(ENGRAM_TENSOR, [256, total_engram_rows], engram_tid, _type_name_of_id(engram_tid), 0)

        # 2. gguf tensors (shards 00..02) — written & validated before any expert/engram shard is touched.
        def spool_bytes(key: str, data: bytes, tid: int, shape_gguf: list[int]):
            sp = spool / f"{len(spooled):05d}"
            sp.write_bytes(data)
            spooled[key] = (str(sp), len(data), tid, shape_gguf)

        gguf_consumed: list[int] = []
        for gname, (tname, rec) in sorted(gguf_items.items()):
            kind = rec["kind"]
            sh = int(rec["shard"])
            if kind == "int8row":
                u8 = cache.read_part(sh, rec["parts"]["u8"], "U8")
                sc = cache.read_part(sh, rec["parts"]["scale"], "F16")
                spool_bytes(gname, FQ.pack_int8row(u8, sc), FQ.FITQ_INT8ROW, [int(u8.shape[1]), int(u8.shape[0])])
            elif kind == "exact":
                arr = cache.read_part(sh, rec["parts"]["data"])
                dst_ty, _ = _form_for_exact_key(gname, arch)
                shape_gguf = [int(x) for x in reversed(rec["shape"])]
                if dst_ty == "F32":
                    f32 = _exact_to_f32(arr, rec["dtype"])
                    if not np.isfinite(f32).all():
                        raise FQ.FitqError(f"{tname}: non-finite value")
                    spool_bytes(gname, f32.tobytes(), 0, shape_gguf)
                else:
                    bf = _exact_to_bf16_u16(arr, rec["dtype"])
                    spool_bytes(gname, bf.tobytes(), 30, shape_gguf)
            elif kind in ("packed", "plain8"):
                if _must_be_bf16_key(gname, arch):
                    bf = _decode_to_bf16_from_rec(cache, rec, tname)
                    spool_bytes(gname, bf.tobytes(), 30, [int(bf.shape[1]), int(bf.shape[0])])
                else:
                    groups = o_groups if gname.endswith(".attn_output_a.weight") else 1
                    blob, tid, shape_gguf = _pack_dense_from_rec(cache, rec, tname, groups=groups)
                    spool_bytes(gname, blob, tid, shape_gguf)
            else:
                raise FQ.FitqError(f"{tname}: unexpected kind {kind!r}")
            gguf_consumed.append(sh)

        for l, pair in sorted(engram_gate.items()):
            qn, qr = pair["engram.q_weight"]
            kn, kr = pair["engram.k_weight"]
            q_sh, k_sh = int(qr["shard"]), int(kr["shard"])
            q = _exact_to_f32(cache.read_part(q_sh, qr["parts"]["data"]), qr["dtype"])
            k = _exact_to_f32(cache.read_part(k_sh, kr["parts"]["data"]), kr["dtype"])
            prod = (q * k).astype("<f4")
            spool_bytes(f"blk.{l}.engram_gate.weight", prod.tobytes(), 0, [int(x) for x in reversed(prod.shape)])
            gguf_consumed.extend((q_sh, k_sh))

        order = sorted(spooled)
        info = {n: TensorInfo(n, spooled[n][3], spooled[n][2], _type_name_of_id(spooled[n][2]), 0) for n in order}
        arch.check(kv, {et.name: et})
        arch.check_tensors(info)
        offs = w.add_parts("gguf", [(spooled[k][0], 0, spooled[k][1]) for k in order], TENSOR_ALIGN)
        tens = {
            k: {
                "type": _type_name_of_id(spooled[k][2]),
                "type_id": spooled[k][2],
                "shape": spooled[k][3],
                "bytes": spooled[k][1],
                "offset": o,
            }
            for k, o in zip(order, offs)
        }
        tens[ENGRAM_TENSOR] = {
            "type": et.type_name, "type_id": engram_tid, "shape": et.shape,
            "bytes": engram_bytes, "offset": 0, "section": "engram",
        }
        for sp_path, _, _, _ in spooled.values():
            pathlib.Path(sp_path).unlink(missing_ok=True)
        for sh in gguf_consumed:
            cache.mark_consumed(sh)
        print(f"  FITQ2 dense gguf written ({len(order)} tensors)", flush=True)

        # 3. experts + experts.layout v8 (shards 03..43)
        layout_lines = []
        expert_off = 0
        elines = []

        def expert_chunks():
            nonlocal expert_off
            for l in range(n_layers):
                l_start = expert_off
                l_gu0 = FQ.CODES_V2[experts_map[(l, 0)]["gate_up"]["code"]].type_id
                l_d0 = FQ.CODES_V2[experts_map[(l, 0)]["down"]["code"]].type_id
                max_b = 0
                for e in range(n_expert):
                    gu_r = experts_map[(l, e)]["gate_up"]
                    dn_r = experts_map[(l, e)]["down"]
                    c_gu = FQ.CODES_V2[gu_r["code"]]
                    c_dn = FQ.CODES_V2[dn_r["code"]]
                    gu_sh, dn_sh = int(gu_r["shard"]), int(dn_r["shard"])
                    gu_om = FQ.transpose_streams_output_major(
                        cache.read_part(gu_sh, gu_r["parts"]["streams"], "U32"), 2 * n_ff, n_embd, c_gu.W)
                    dn_om = FQ.transpose_streams_output_major(
                        cache.read_part(dn_sh, dn_r["parts"]["streams"], "U32"), n_embd, n_ff, c_dn.W)
                    gu_sr = cache.read_part(gu_sh, gu_r["parts"]["s_row"], "F32")
                    dn_sr = cache.read_part(dn_sh, dn_r["parts"]["s_row"], "F32")
                    gu_sin = cache.get_sign(gu_r["sign_in"])
                    gu_sout = cache.read_part(gu_sh, gu_r["parts"]["out_signs"], "U32")
                    dn_sin = cache.get_sign(dn_r["sign_in"])
                    dn_sout = cache.read_part(dn_sh, dn_r["parts"]["out_signs"], "U32")
                    blob = FQ.pack_expert_blob(
                        gu_om, dn_om, gu_sr, dn_sr, gu_sin, gu_sout, dn_sin, dn_sout,
                        float(gu_r["unit"]), float(dn_r["unit"]), n_embd, n_ff, f"L{l}.E{e}")
                    cache.mark_consumed(gu_sh)
                    cache.mark_consumed(dn_sh)
                    blen = len(blob)
                    if blen > max_b:
                        max_b = blen
                    elines.append(f"e {l} {e} {c_gu.type_id} {c_dn.type_id} {c_gu.type_id} {blen}\n")
                    expert_off += blen
                    yield blob
                layout_lines.append(f"{l} {l_gu0} {l_d0} {l_start} {max_b} {l_gu0}\n")
                print(f"  layer {l} FITQ2 experts written", flush=True)

        job.chunks("experts", expert_chunks())
        layout_hdr = (f"# experts v8: layer gu_type d_type offset max_blob up_type "
                      f"(n_expert {n_expert}, total {expert_off})\n")
        job.bytes("experts.layout", (layout_hdr + "".join(layout_lines) + "".join(elines)).encode("utf-8"))

        # 4. vision/mmproj (shard 44, reconstructed FP64 -> BF16)
        sizes = {e[0]: e[2] for e in w.entries}
        vision_meta = None
        if vision_items:
            def _save_vis(vkey: str, raw: bytes, ty: str, ne: list[int]):
                vp = spool / f"vis-{len(vision_spooled):05d}"
                vp.write_bytes(raw)
                vision_spooled[vkey] = (str(vp), len(raw), ty, ne)

            for vname, (_, rec) in sorted(vision_items.items()):
                sh = int(rec["shard"])
                if vname in R.VISION:
                    vkey = R.VISION[vname]
                    if vname.endswith(".weight") and len(rec["shape"]) == 2:
                        bf = _decode_to_bf16_from_rec(cache, rec, vname)
                        _save_vis(vkey, bf.tobytes(), "BF16", [int(bf.shape[1]), int(bf.shape[0])])
                    else:
                        arr = _exact_to_f32(cache.read_part(sh, rec["parts"]["data"]), rec["dtype"])
                        _save_vis(vkey, arr.tobytes(), "F32", [int(x) for x in reversed(arr.shape)])
                elif vname.startswith("vision.blocks."):
                    m = re.match(r"^vision\.blocks\.(\d+)\.(.+)$", vname)
                    if not m:
                        raise FQ.FitqError(f"unexpected vision tensor {vname}")
                    bi, rest = int(m.group(1)), m.group(2)
                    if rest == R.VISION_SWIGLU:
                        bf = _decode_to_bf16_from_rec(cache, rec, vname)
                        half = bf.shape[0] // 2
                        _save_vis(f"v.blk.{bi}.ffn_gate.weight", bf[:half].tobytes(), "BF16", [int(bf.shape[1]), half])
                        _save_vis(f"v.blk.{bi}.ffn_up.weight", bf[half:].tobytes(), "BF16", [int(bf.shape[1]), half])
                    elif rest in R.VISION_BLOCK:
                        vkey = f"v.blk.{bi}.{R.VISION_BLOCK[rest]}"
                        if rest.endswith(".weight") and len(rec["shape"]) == 2:
                            bf = _decode_to_bf16_from_rec(cache, rec, vname)
                            _save_vis(vkey, bf.tobytes(), "BF16", [int(bf.shape[1]), int(bf.shape[0])])
                        else:
                            arr = _exact_to_f32(cache.read_part(sh, rec["parts"]["data"]), rec["dtype"])
                            _save_vis(vkey, arr.tobytes(), "F32", [int(x) for x in reversed(arr.shape)])
                cache.mark_consumed(sh)
            gv = GGUFWriter()
            for k, (t, val) in R.mmproj_kv(cfg, name).items():
                gv.add(k, val, t)
            for vkey in sorted(vision_spooled):
                vp, _, ty, ne = vision_spooled[vkey]
                gv.add_file(vkey, ne, ty, vp)
            job.chunks("vision/mmproj", gv.chunks())
            for vp, _, _, _ in vision_spooled.values():
                pathlib.Path(vp).unlink(missing_ok=True)
            sizes = {e[0]: e[2] for e in w.entries}
            vision_meta = {"mmproj": "vision/mmproj", "mmproj_bytes": sizes["vision/mmproj"], "extra": []}
            print(f"  FITQ2 vision/mmproj written ({len(vision_spooled)} tensors)", flush=True)

        # 5. engram (shards 45..46, packedrow) — shard 45 deleted before shard 46 is read.
        def engram_chunks():
            for l in engram_layers:
                _, rec = engram_map[l]
                sh = int(rec["shard"])
                rows = int(rec["shape"][0])
                p = cache.shard_path(sh)
                hdr, base = cache.open_shard(sh)
                s_info = hdr[rec["parts"]["streams"]]
                sc_info = hdr[rec["parts"]["scale"]]
                s_base = base + s_info["data_offsets"][0]
                sc_base = base + sc_info["data_offsets"][0]
                for r0 in range(0, rows, ENGRAM_CHUNK_ROWS):
                    cnt = min(ENGRAM_CHUNK_ROWS, rows - r0)
                    st = np.fromfile(p, dtype="<u4", count=cnt * engram_code.W,
                                     offset=s_base + r0 * engram_code.W * 4).reshape(cnt, engram_code.W)
                    sc = np.fromfile(p, dtype="<u2", count=cnt, offset=sc_base + r0 * 2)
                    yield FQ.pack_packedrow(st, sc, engram_code)
                cache.mark_consumed(sh)
                print(f"  layer {l} FITQ2 Engram table written ({rows} rows)", flush=True)

        job.chunks("engram", engram_chunks())

        dspark_meta = None
        if mtp_shards:
            ds_path = spool / "dspark.gguf"
            if build_fitq_dspark_gguf(d, ds_path, manifest=manifest, cache=cache, cfg=cfg,
                                      typed_tok=typed_tok, name=name, mark_consumed=True):
                job.file("dspark/gguf", ds_path)
                ds_path.unlink(missing_ok=True)
                sizes = {e[0]: e[2] for e in w.entries}
                dspark_meta = {"section": "dspark/gguf", "bytes": sizes["dspark/gguf"], "architecture": "dflash"}
                print(f"  FITQ2 dspark/gguf written ({sizes['dspark/gguf'] / (1 << 30):.3f} GiB)", flush=True)

        extra = arch.meta_extra(kv, info, {et.name: et})
        extra["engram"]["fitq_unit"] = engram_unit
        meta = {
            "format": "basalt", "version": 2, "name": name,
            "converter": {"tool": "tools/convert/convert.py"},
            "sources": [source_record(d / f) for f in ("config.json", "fitq_manifest.json", "tokenizer.json")],
            "gguf_kv": kv,
            "tensors": tens,
            "conversions": {"compat_bf16": False, "tensors": []},
            "license": arch.license(kv),
            **extra,
            "mtp": None,
            "vision": vision_meta,
            "dspark": dspark_meta,
            "fitq": {
                "dir": d.name,
                "version": 2,
                "tile_order": "output_major",
                "weights_sha256": manifest["meta"]["weights_sha256"],
                "a8_block_size": manifest["meta"].get("a8_block_size", 128),
            },
        }
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except (FQ.FitqError, S.ConvertError) as e:
        raise SystemExit(f"convert: {e}")
    finally:
        for p in spool.iterdir():
            p.unlink(missing_ok=True)
        spool.rmdir()
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)

    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB -> {out}")
