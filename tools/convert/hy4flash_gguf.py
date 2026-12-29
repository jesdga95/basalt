"""Convert quantized Hy4-flash / Hy4.1-flash GGUFs (including ISTA-DASLab GSQ-RCO) to .basalt packs.

Features:
- Accepts all GSQ-RCO routed expert types verbatim (`Q1_0`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`,
  `IQ4_XS`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, etc.) interleaved as `[gate | up | down]` per expert.
- Accepts a separate unsplit Engram companion GGUF (`--engram FILE` or as an extra `--gguf FILE`).
- Rounds BF16 Engram tables (`per_layer_token_embd.weight`) deterministically to E4M3 codes (type 43),
  or copies existing E4M3 tables verbatim.
- Rounds non-embedding, non-head BF16 dense projections deterministically to Q8_0 (matching hy4flash_bf16.py),
  while preserving `token_embd.weight` (BF16/Q8_0), `output.weight` (native GSQ-RCO type or BF16),
  `attn_gate`/`attn_output` (native IQ4_XS/Q4_K/Q5_K/Q8_0), and all F32 tensors as stored.
- Does not require a `nextn` block.
- Optionally embeds `--mmproj` (`vision/mmproj`) and `--dfly` (DFly2 / DFly2.1 `.safetensors` OR `.gguf`).
"""
from __future__ import annotations

import json
import math
import multiprocessing
import re
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
for p in (str(HERE), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import hy4flash_bf16 as H  # noqa: E402
import model_sections as S  # noqa: E402
from arch.hy4flash import ENGRAM_SECTION, ENGRAM_TENSOR, F8_E4M3_RAW, Hy4Flash  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import SECTION_ALIGN, TENSOR_ALIGN, ModelFile, Stream  # noqa: E402

ROLES = ("gate", "up", "down")
ROWS_VALUES_PER_JOB = 1 << 22
ENGRAM_VALUES_PER_JOB = 1 << 22
ARCH = Hy4Flash()
ARCH.needs_nextn = False


def is_hy4flash_quant_gguf(gguf_paths: list[Path], engram_path: str | None = None) -> bool:
    """True when the hy_v4_flash GGUF(s) should use the GSQ-RCO / companion-Engram path."""
    if engram_path:
        return True
    if len(gguf_paths) >= 2:
        for p in gguf_paths[1:]:
            g = GGUFFile(p)
            if [t.name for t in g.tensors] == [ENGRAM_TENSOR] and "split.count" not in g.metadata:
                return True
    g0 = GGUFFile(gguf_paths[0])
    if int(g0.metadata.get("hy_v4_flash.nextn_predict_layers", 0)) == 0:
        return True
    for t in g0.tensors:
        if t.name == "output.weight" and t.type_name not in ("F32", "BF16"):
            return True
        if t.name == ENGRAM_TENSOR and t.type_name == "BF16":
            return True
    return False


def _split_inputs(gguf_paths: list[Path], engram_arg: str | None) -> tuple[list[Path], Path | None]:
    """Separate backbone shard paths from an optional unsplit Engram companion GGUF."""
    engram_path = Path(engram_arg) if engram_arg else None
    body: list[Path] = []
    for p in gguf_paths:
        g = GGUFFile(p)
        names = [t.name for t in g.tensors]
        if names == [ENGRAM_TENSOR] and "split.count" not in g.metadata:
            if engram_path is not None and engram_path.resolve() != p.resolve():
                raise S.ConvertError(f"multiple Engram files given: {engram_path} and {p}")
            engram_path = p
        else:
            body.append(p)
    if not body:
        raise S.ConvertError("no backbone GGUF file given")
    if len(body) == 1:
        body = S.expand_shards(body[0])
    return body, engram_path


def _die_on(x):
    if isinstance(x, str):
        raise S.ConvertError(x)
    return x


class GsqPlan:
    """Conversion plan for a quantized hy_v4_flash GGUF + optional Engram companion GGUF."""

    def __init__(self, body_paths: list[Path], engram_path: Path | None, sections_from: Path | None = None,
                 engram_meta: dict | None = None):
        self.body_paths = body_paths
        self.engram_path = engram_path
        self.engram_from_base: tuple[Path, tuple[int, int], dict] | None = None
        self.engram_skip_compare = False
        self.body = S.SourceModel(body_paths, frozenset())
        self.kv = dict(self.body.files[0].metadata)
        self.T = {n: w[1] for n, w in self.body.where.items()}
        self.paths = {n: w[2] for n, w in self.body.where.items()}

        # Locate Engram tensor (companion file, inside backbone, --sections-from base, or pack metadata on verify)
        if engram_path is not None:
            eg = GGUFFile(engram_path)
            et = next((t for t in eg.tensors if t.name == ENGRAM_TENSOR), None)
            if et is None:
                raise S.ConvertError(f"{engram_path}: missing {ENGRAM_TENSOR}")
            self.engram_tensor = et
            self.engram_file = engram_path
            self.engram_off = eg.data_start + et.offset
            self.engram_bytes_src = et.expected_bytes()
            if self.engram_bytes_src is None:
                raise S.ConvertError(f"{engram_path}: cannot determine byte size of {ENGRAM_TENSOR} ({et.type_name})")
        elif ENGRAM_TENSOR in self.body.where:
            g, et, ep = self.body.where[ENGRAM_TENSOR]
            self.engram_tensor = et
            self.engram_file = ep
            self.engram_off = g.data_start + et.offset
            self.engram_bytes_src = et.expected_bytes()
        elif sections_from is not None:
            mf = ModelFile(str(sections_from), one_file=True)
            base_meta = json.loads(mf.read("meta"))
            if base_meta.get("gguf_kv", {}).get("general.architecture") != ARCH.name:
                raise S.ConvertError(f"{sections_from}: architecture is not {ARCH.name}")
            donor = base_meta["gguf_kv"]
            for key in ("tokenizer.ggml.tokens", "hy_v4_flash.engram.token_map", "hy_v4_flash.ple.head_vocab_sizes",
                        "hy_v4_flash.ple.layers", "hy_v4_flash.embedding_length_per_layer_input"):
                if donor.get(key) != self.kv.get(key):
                    raise S.ConvertError(f"{sections_from}: mismatched {key}")
            if ENGRAM_SECTION not in mf.sections or ENGRAM_TENSOR not in base_meta.get("tensors", {}):
                raise S.ConvertError(f"{sections_from}: missing {ENGRAM_SECTION} section or {ENGRAM_TENSOR} metadata")
            et_meta = base_meta["tensors"][ENGRAM_TENSOR]
            self.engram_tensor = types.SimpleNamespace(
                name=ENGRAM_TENSOR, type_id=F8_E4M3_RAW, type_name="F8_E4M3_RAW",
                shape=[int(d) for d in et_meta["shape"]],
            )
            self.engram_file = sections_from
            self.engram_off, self.engram_bytes_src = mf.section(ENGRAM_SECTION)
            if self.engram_bytes_src != self.engram_out_bytes():
                raise S.ConvertError(
                    f"{sections_from}: {ENGRAM_SECTION} size {self.engram_bytes_src} != expected {self.engram_out_bytes()}"
                )
            self.engram_from_base = (
                sections_from, mf.section(ENGRAM_SECTION),
                dict(base_meta.get("quantized_from", {}).get("engram", {})),
            )
        elif engram_meta is not None:
            self.engram_tensor = types.SimpleNamespace(
                name=ENGRAM_TENSOR, type_id=F8_E4M3_RAW, type_name="F8_E4M3_RAW",
                shape=[int(d) for d in engram_meta["shape"]],
            )
            self.engram_file = None
            self.engram_off = 0
            self.engram_bytes_src = int(engram_meta["bytes"])
            self.engram_skip_compare = True
        else:
            raise S.ConvertError(f"missing {ENGRAM_TENSOR}: pass --engram Hy4.1-flash-Engram-BF16.gguf or --sections-from")

        # Validate Engram table metadata (BF16 or F8_E4M3_RAW)
        if self.engram_tensor.type_name not in ("BF16", "F8_E4M3_RAW"):
            raise S.ConvertError(f"{ENGRAM_TENSOR} is {self.engram_tensor.type_name}; expected BF16 or F8_E4M3_RAW")
        arch_chk = Hy4Flash()
        arch_chk.needs_nextn = False
        arch_chk.engram_type = self.engram_tensor.type_id
        arch_chk.check(self.kv, {ENGRAM_TENSOR: self.engram_tensor})

        # Routed experts (layers 1..N-1)
        exps = sorted(int(m.group(1)) for n in self.T if (m := re.fullmatch(r"blk\.(\d+)\.ffn_gate_exps\.weight", n)))
        if not exps:
            raise S.ConvertError("the model has no expert tensors (blk.N.ffn_{gate,up,down}_exps.weight)")
        self.layers = exps
        self.n_expert = int(self.kv.get("hy_v4_flash.expert_count", self.T[f"blk.{exps[0]}.ffn_gate_exps.weight"].shape[2]))

        self.layout: list[tuple[int, int, int, int, int]] = []
        self.expert_layer_names: dict[int, tuple[str, str, str]] = {}
        cur_off = 0
        for l in exps:
            names = tuple(f"blk.{l}.ffn_{r}_exps.weight" for r in ROLES)
            ts = [self.T.get(nm) for nm in names]
            for nm, t in zip(names, ts):
                if t is None:
                    raise S.ConvertError(f"layer {l}: missing {nm}")
                if len(t.shape) != 3 or int(t.shape[2]) != self.n_expert:
                    raise S.ConvertError(f"{nm}: expected 3D [cols, rows, {self.n_expert}], got {t.shape}")
                if t.expected_bytes() is None:
                    raise S.ConvertError(f"{nm}: unsupported type {t.type_name} ({t.type_id})")
            if ts[0].type_id != ts[1].type_id:
                raise S.ConvertError(f"layer {l}: gate ({ts[0].type_name}) and up ({ts[1].type_name}) types differ")
            blob = sum(t.expected_bytes() // self.n_expert for t in ts)
            self.layout.append((l, ts[0].type_id, ts[2].type_id, cur_off, blob))
            self.expert_layer_names[l] = names
            cur_off += self.n_expert * blob
        self.expert_bytes = cur_off

        # Non-expert tensors: name -> (how, stored_type_name)
        self.how: dict[str, tuple[str, str]] = {}
        for n, t in self.T.items():
            if S.is_expert(n) or n == ENGRAM_TENSOR:
                continue
            self.how[n] = self.classify(n, t)

    def classify(self, name: str, t) -> tuple[str, str]:
        tn, ne0 = t.type_name, int(t.shape[0])
        if name in ("token_embd.weight", "output.weight"):
            return "raw", tn
        if tn == "F32":
            return "raw", "F32"
        if tn == "BF16":
            if ne0 % 32 != 0:
                raise S.ConvertError(f"{name}: BF16 rows of {ne0} values are not whole Q8_0 blocks")
            return "quant", "Q8_0"
        return "raw", tn

    @staticmethod
    def stored_bytes(t, ty: str) -> int:
        n = int(math.prod(int(d) for d in t.shape))
        if ty == t.type_name:
            b = t.expected_bytes()
            if b is None:
                raise S.ConvertError(f"{t.name}: unknown block geometry for {ty}")
            return b
        if ty == "Q8_0":
            return n // 32 * 34
        raise S.ConvertError(f"{t.name}: unexpected target type {ty}")

    def layout_text(self) -> bytes:
        head = ("# experts v5: layer gu_type d_type offset blob_bytes (n_expert %d, total %d)\n"
                % (self.n_expert, self.expert_bytes))
        return (head + "".join("%d %d %d %d %d\n" % row for row in self.layout)).encode("utf-8")

    def expert_chunks(self, pool=None, group: int = 16):
        """Stream `[gate_e | up_e | down_e]` blobs layer by layer without holding whole tensors in RAM."""
        for l, _gt, _dt, _off, _blob in self.layout:
            names = self.expert_layer_names[l]
            ranges = [self.body.abs_range(nm) for nm in names]
            per_exp = [sz // self.n_expert for _, _, sz in ranges]
            files = [open(p, "rb") for p, _, _ in ranges]
            try:
                for f, (_, base_off, _) in zip(files, ranges):
                    f.seek(base_off)
                for e0 in range(0, self.n_expert, group):
                    cnt = min(group, self.n_expert - e0)
                    parts = [np.frombuffer(f.read(cnt * pe), dtype=np.uint8).reshape(cnt, pe)
                             for f, pe in zip(files, per_exp)]
                    yield np.concatenate(parts, axis=1).tobytes()
            finally:
                for f in files:
                    f.close()
            print(f"  layer {l} experts", flush=True)

    def parts(self, pool):
        out = []
        for n, (how, ty) in self.how.items():
            path, off, size = self.body.abs_range(n)
            t = self.T[n]
            nb = self.stored_bytes(t, ty)
            if how == "raw":
                out.append((n, ty, (path, off, size)))
            else:
                ne0 = int(t.shape[0])
                ne1 = int(math.prod(int(d) for d in t.shape[1:]))
                step = max(1, ROWS_VALUES_PER_JOB // ne0)
                jobs = [(path, off, ne0, r, min(step, ne1 - r), ty) for r in range(0, ne1, step)]
                out.append((n, ty, Stream(nb, (_die_on(b) for b in S.bounded_imap(pool, H._rows_job, jobs, 32)) if pool else iter(()))))
        return out

    def dense(self):
        return H.QuantDense(self.body, ARCH, self.how)

    def engram_out_bytes(self) -> int:
        return int(self.engram_tensor.shape[0]) * int(self.engram_tensor.shape[1])

    def engram_chunks(self, pool, hist: list):
        if self.engram_tensor.type_name == "F8_E4M3_RAW":
            off, rem = self.engram_off, self.engram_bytes_src
            while rem > 0:
                take = min(64 << 20, rem)
                yield bytes(H.pread(self.engram_file, off, take))
                off += take
                rem -= take
            return
        n_val = self.engram_bytes_src // 2
        jobs = [(self.engram_file, self.engram_off + v * 2, min(ENGRAM_VALUES_PER_JOB, n_val - v))
                for v in range(0, n_val, ENGRAM_VALUES_PER_JOB)]
        done = 0
        for b in S.bounded_imap(pool, H._engram_job, jobs, 16):
            if isinstance(b, str):
                raise S.ConvertError(b)
            codes, h = b
            hist[0] = h if hist[0] is None else hist[0] + h
            done += len(codes)
            yield codes
            if done // (8 << 30) != (done - len(codes)) // (8 << 30):
                print(f"  engram {done / 1e9:.1f} of {n_val / 1e9:.1f} GB", flush=True)


def _tensor_record_table(plan: GsqPlan, dense) -> dict:
    from gguf_reader import GGML_TYPES
    rev = {v: k for k, v in GGML_TYPES.items()}
    tensors = {}
    cur = 0
    for n, (_how, ty) in plan.how.items():
        t = plan.T[n]
        nb = plan.stored_bytes(t, ty)
        cur = (cur + TENSOR_ALIGN - 1) // TENSOR_ALIGN * TENSOR_ALIGN
        tensors[n] = {"type": ty, "type_id": rev[ty], "shape": [int(d) for d in t.shape], "offset": cur, "bytes": nb}
        cur += nb
    return tensors


def build(a, Job, source_record, die) -> None:
    """Build a .basalt pack from a quantized hy_v4_flash GGUF + optional Engram/mmproj/dfly sidecars."""
    from dfly_attach import load_dfly_source

    gguf_paths = [Path(p) for p in a.gguf]
    body_paths, engram_path = _split_inputs(gguf_paths, getattr(a, "engram", None))
    sections_from = Path(a.sections_from) if getattr(a, "sections_from", None) else None
    if sections_from is not None:
        if not sections_from.is_file():
            die(f"missing --sections-from: {sections_from}")
        if engram_path is not None or a.mmproj or a.dfly:
            die("--sections-from supplies engram, vision and dfly; do not combine it with --engram, --mmproj or --dfly")
    if not a.hf_dir:
        die("hy_v4_flash GSQ-RCO conversion needs --hf-dir (with config.json and LICENSE)")
    hf_dir = Path(a.hf_dir)
    if not hf_dir.is_dir():
        die(f"missing --hf-dir: {hf_dir}")

    try:
        plan = GsqPlan(body_paths, engram_path, sections_from=sections_from)
    except S.ConvertError as e:
        die(str(e))

    hf_meta = ARCH.hf_meta(hf_dir)
    kv = dict(plan.kv)
    kv["general.architecture"] = ARCH.name
    vision = None
    vision_from_base: tuple[int, int] | None = None
    dfly_payload = None
    dfly_meta = None
    dfly_from_base: tuple[int, int] | None = None
    copied_sections: list[str] = []
    mmproj = Path(a.mmproj) if a.mmproj and not a.no_vision and sections_from is None else None
    if sections_from is not None:
        base_mf = ModelFile(str(sections_from), one_file=True)
        base_meta = json.loads(base_mf.read("meta"))
        if not a.no_vision and "vision/mmproj" in base_mf.sections:
            vision = base_meta.get("vision")
            vision_from_base = base_mf.section("vision/mmproj")
        if "dfly" in base_mf.sections:
            dfly_meta = base_meta.get("dfly2")
            dfly_from_base = base_mf.section("dfly")
    else:
        if mmproj is not None:
            if not mmproj.is_file():
                die(f"missing --mmproj: {mmproj}")
            mg = GGUFFile(mmproj)
            if mg.metadata.get("general.architecture") != "clip" or mg.metadata.get("clip.projector_type") != ARCH.projector_type:
                die(f"{mmproj} is not a {ARCH.projector_type} projector GGUF")
            vision = {"mmproj": "vision/mmproj", "mmproj_bytes": mmproj.stat().st_size, "extra": []}

        if a.dfly:
            dfly_src = Path(a.dfly)
            if not dfly_src.is_file():
                die(f"missing --dfly: {dfly_src}")
            dfly_payload, dfly_meta = load_dfly_source(dfly_src, hf_meta.get("hf_config"))

    out = Path(a.out)
    partial = w = None
    dry = bool(a.dry_run)
    ok = False
    pool = None
    try:
        import tempfile
        import convert as CV
        from convert_job import DryWriter
        partial, w = (None, DryWriter()) if dry else S.stage_pack(out)
        job = Job(w)
        with tempfile.TemporaryDirectory() as td:
            tok_files = CV.export_tokenizer(body_paths[0], Path(td))
            for tf in tok_files:
                job.file(f"tokenizer/{tf.name}", str(tf))
        if vision_from_base is not None:
            job.file("vision/mmproj", str(sections_from), vision_from_base[0], vision_from_base[1])
            copied_sections.append("vision/mmproj")
        elif mmproj is not None:
            job.file("vision/mmproj", str(mmproj))
        if dfly_from_base is not None:
            job.file("dfly", str(sections_from), dfly_from_base[0], dfly_from_base[1])
            copied_sections.append("dfly")
        elif dfly_payload is not None:
            if isinstance(dfly_payload, bytes):
                job.bytes("dfly", dfly_payload)
            else:
                job.file("dfly", str(dfly_payload))

        pool = None if dry else multiprocessing.Pool(min(a.workers, 4))
        dense = plan.dense()
        tensors = _tensor_record_table(plan, dense)

        # gguf section
        parts = plan.parts(pool)
        offs = w.add_parts("gguf", [p for _, _, p in parts])
        for (n, _ty, _part), off in zip(parts, offs):
            tensors[n]["offset"] = off
        job.rows.append(("gguf", w.entries[-1][2]))

        # dense + dense.index
        job.chunks("dense", dense.chunks(), size=getattr(dense, "total", None))
        job.bytes("dense.index", dense.index_text())

        # experts + experts.layout
        job.chunks("experts", plan.expert_chunks(pool), size=plan.expert_bytes)
        job.bytes("experts.layout", plan.layout_text())

        # engram
        hist = [None]
        if plan.engram_from_base is not None:
            ep_base, (e_off, e_size), engram_cost = plan.engram_from_base
            job.file(ENGRAM_SECTION, str(ep_base), e_off, e_size)
            copied_sections.append(ENGRAM_SECTION)
        else:
            job.chunks(ENGRAM_SECTION, plan.engram_chunks(pool, hist), size=plan.engram_out_bytes())
            engram_cost = H.engram_error(hist[0]) if hist[0] is not None else {}
            if engram_cost.get("non_finite"):
                raise S.ConvertError(f"the Engram table holds {engram_cost['non_finite']} non-finite values")

        if not dry and copied_sections:
            checksums = {name: sha for name, _, _, sha in w.entries}
            for name in copied_sections:
                if checksums[name] != base_mf.sections[name][2]:
                    raise S.ConvertError(f"{name}: the copy differs from {sections_from}")
        # meta
        et = plan.engram_tensor
        tensors[ENGRAM_TENSOR] = {
            "section": ENGRAM_SECTION, "type": "F8_E4M3_RAW", "type_id": F8_E4M3_RAW,
            "shape": [int(d) for d in et.shape], "offset": 0, "bytes": plan.engram_out_bytes(),
        }
        sources = [source_record(p) for p in body_paths]
        if engram_path is not None:
            sources.append(source_record(engram_path))
        if mmproj is not None:
            sources.append(source_record(mmproj))
        if a.dfly:
            sources.append(source_record(Path(a.dfly)))
        sources.append({"file": str(hf_dir / "config.json"), "role": "hf_config"})

        extra = ARCH.meta_extra(kv, {n: t for n, t in tensors.items() if n != ENGRAM_TENSOR}, {ENGRAM_TENSOR: et})
        meta = {
            "format": "basalt", "version": 2,
            "name": a.name or ARCH.default_name(body_paths[0], kv),
            "converter": {"tool": "tools/convert/convert.py"},
            "sources": sources,
            "gguf_kv": kv,
            "tensors": tensors,
            "conversions": {"compat_bf16": False, "tensors": dense.records},
            "mtp": None,
            **extra,
            "vision": vision,
            "quantized_from": {
                "source": "GSQ-RCO GGUF",
                "experts": "kept verbatim from source GGUF",
                "dense": "BF16 projections rounded to Q8_0; quantized projections, token_embd, output.weight and F32 kept verbatim",
                "engram": {"format": "E4M3 codes (llama.cpp type 43), to nearest, ties to even, no scale", **engram_cost},
            },
            **({"dfly2": dfly_meta} if dfly_meta is not None else {}),
            **({"sections_from": {"path": sections_from.name, "size": sections_from.stat().st_size,
                                  "copied": copied_sections}} if sections_from is not None else {}),
            **hf_meta,
            "license": {**ARCH.license(kv), **hf_meta.get("license", {})},
        }
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if pool is not None:
            pool.terminate()
        if not ok and partial is not None:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)

    if dry:
        end = w.pos
        print(f"dry run: {'section':<28} {'offset':>16} {'bytes':>16}")
        for n, off, size, _ in w.entries:
            print(f"         {n:<28} {off:>16} {size:>16}")
        print(f"dry run: {len(w.entries)} sections, {end} bytes ({end / (1 << 30):.3f} GiB) -> {out}")
        return
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def verify(pack: str, gguf_args, engram_arg: str | None = None, workers: int = 8) -> bool:
    """Verify every section's SHA-256, layout, experts, dense/gguf tensors, and Engram table against source GGUFs."""
    t0 = time.time()
    problems: list[str] = []

    def bad(msg: str):
        problems.append(msg)
        print("  FAIL", msg, flush=True)

    m = ModelFile(pack)
    meta = json.loads(m.read("meta"))
    gguf_paths = [Path(p) for p in ([gguf_args] if isinstance(gguf_args, (str, Path)) else gguf_args)]
    body_paths, engram_path = _split_inputs(gguf_paths, engram_arg)
    copied = set(meta.get("sections_from", {}).get("copied", []))
    engram_meta = meta["tensors"].get(ENGRAM_TENSOR) if (engram_path is None and ENGRAM_SECTION in copied) else None
    plan = GsqPlan(body_paths, engram_path, engram_meta=engram_meta)
    print(f"{pack}: {len(m.names())} sections, {m.total_bytes} bytes; source {len(body_paths)} backbone + "
          f"{1 if engram_path else 0} engram GGUF")
    for n in m.names():
        off, size = m.section(n)
        ok = m.verify(n)
        print(f"  {n:<24} {off:>16} {size:>16}  {'sha256 ok' if ok else 'sha256 MISMATCH'}")
        if not ok or off % SECTION_ALIGN:
            bad(f"section {n}: " + ("checksum differs" if not ok else "not 2 MiB aligned"))

    file_maps = {q: np.memmap(q, dtype=np.uint8, mode="r") for q in m.parts}

    def view(name: str):
        q, off, size = m.at(name)
        return file_maps[q][off:off + size]

    if m.read("experts.layout") != plan.layout_text():
        bad("experts.layout differs from source")
    if m.section("experts")[1] != plan.expert_bytes:
        bad("experts section has wrong size")
    dense = plan.dense()
    with multiprocessing.Pool(workers) as pool:
        if H.compare(view("dense"), 0, dense.chunks(), "dense", bad) != m.section("dense")[1]:
            bad("dense section has wrong size")
        if m.read("dense.index") != dense.index_text():
            bad("dense.index differs from source")
        print("  dense compared", flush=True)
        H.compare(view("experts"), 0, plan.expert_chunks(pool), "experts", bad)
        print("  experts compared", flush=True)
        gg = view("gguf")
        tens = meta["tensors"]
        for n, _ty, part in plan.parts(pool):
            e = tens[n]
            at = e["offset"]
            chunks = ((bytes(H.pread(part[0], part[1] + o, min(64 << 20, part[2] - o)))
                       for o in range(0, part[2], 64 << 20))
                      if isinstance(part, tuple) else part.chunks)
            if H.compare(gg, at, chunks, n, bad) != at + e["bytes"]:
                bad(f"{n}: wrong length")
        print("  gguf compared", flush=True)
        if plan.engram_skip_compare:
            if m.section(ENGRAM_SECTION)[1] != plan.engram_out_bytes():
                bad(f"{ENGRAM_SECTION}: size differs from metadata")
            print("  engram copied from --sections-from (sha256 verified)", flush=True)
        else:
            h = [None]
            H.compare(view(ENGRAM_SECTION), 0, plan.engram_chunks(pool, h), "engram", bad)
            if h[0] is not None:
                want_e = meta.get("quantized_from", {}).get("engram", {})
                got_e = H.engram_error(h[0])
                if got_e != {k: v for k, v in want_e.items() if k in got_e}:
                    bad("meta Engram rounding error differs from repeat")
            print("  engram compared", flush=True)
    for key, sec in (("vision", "vision/mmproj"), ("dfly2", "dfly")):
        if bool(meta.get(key)) != (sec in m.sections):
            bad(f"meta.{key} and {sec} section disagree")
    print(f"verify: {'OK' if not problems else str(len(problems)) + ' problems'} in {time.time() - t0:.0f} s")
    return not problems
