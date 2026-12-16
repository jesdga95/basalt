"""Community benchmark baseline matching for basalt-optimize."""
from __future__ import annotations

import json
import re
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .probe import ProbeResult


@dataclass
class BaselineMatch:
    similarity: float
    submitter: str
    model: str
    quant: str
    kv: str
    gpu_summary: str
    gpu_mode: str
    decode_tps: float
    prefill_16k_tps: float
    prefill_64k_tps: float
    engine_args: str
    ram_gbps: float = 0.0
    ram_gib: float = 0.0
    sm_mhz: int = 0
    mem_mhz: int = 0
    file_path: str = ""


@dataclass
class BaselineSummary:
    model: str
    total_rows_for_model: int
    top_matches: list[BaselineMatch] = field(default_factory=list)
    expected_decode_tps: float = 0.0
    expected_prefill_16k_tps: float = 0.0
    expected_prefill_64k_tps: float = 0.0
    recommended_kv: str = ""
    recommended_gpu_mode: str = "single"
    anchor_config: dict[str, Any] = field(default_factory=dict)
    topology_summary: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm_slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _quant_tier(q: str) -> str:
    ql = q.lower()
    if "nvfp4" in ql or "fp4" in ql:
        return "fp4"
    if "mxfp8" in ql or "fp8" in ql or "q8" in ql:
        return "8bit"
    if "stq" in ql or "iq" in ql:
        return "stq"
    if "q4" in ql:
        return "q4"
    if "exl3" in ql:
        return "exl3"
    if "q5" in ql or "q6" in ql:
        return "q56"
    return ql


def _parse_engine_args(args_str: str) -> dict[str, str]:
    toks = args_str.split()
    out: dict[str, str] = {}
    i = 0
    while i < len(toks):
        if toks[i].startswith("--") and i + 1 < len(toks) and not toks[i + 1].startswith("--"):
            out[toks[i]] = toks[i + 1]
            i += 2
        else:
            i += 1
    return out


def load_community_runs(community_dir: str | Path) -> list[dict[str, Any]]:
    runs_dir = Path(community_dir) / "runs"
    if not runs_dir.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for p in sorted(runs_dir.rglob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                d["_file_path"] = str(p)
                rows.append(d)
        except (OSError, json.JSONDecodeError):
            continue
    return rows


def _score_row(row: dict[str, Any], probe: ProbeResult) -> tuple[float, BaselineMatch]:
    hw = probe.hardware
    gpus = row.get("gpus") or []
    r_gpu0 = gpus[0] if gpus else {}
    r_gpu_name = str(r_gpu0.get("name", ""))
    r_vram = float(r_gpu0.get("vram_gib", 0) or 0)
    r_ngpu = len(gpus)

    parsed = _parse_engine_args(str(row.get("engine_args", "")))
    r_mode = parsed.get("--gpu-mode", "single" if r_ngpu <= 1 else "peer")

    score = 0.0
    if hw.gpus:
        main_gpu = hw.gpus[probe.profile.main_gpu] if probe.profile.main_gpu < len(hw.gpus) else hw.gpus[0]
        my_name = main_gpu.name.lower()
        rn_low = r_gpu_name.lower()
        if my_name and my_name == rn_low:
            score += 35.0
        elif my_name and any(tok in rn_low for tok in ("5050", "5060 ti", "5060", "5070 ti", "5070", "5080", "5090", "1000", "2000", "4000", "4500", "5000", "6000", "gb10") if tok in my_name):
            score += 18.0
        my_vram_gib = main_gpu.vram_mib / 1024.0
        if r_vram > 0 and my_vram_gib > 0:
            score += 12.0 * (min(my_vram_gib, r_vram) / max(my_vram_gib, r_vram))

    # Total VRAM across all GPUs & GPU count
    r_total_vram = sum(float(g.get("vram_gib", 0) or 0) for g in gpus)
    my_total_vram = probe.profile.total_vram_gib or (sum(g.vram_mib for g in hw.gpus) / 1024.0)
    if r_total_vram > 0 and my_total_vram > 0:
        score += 15.0 * (min(my_total_vram, r_total_vram) / max(my_total_vram, r_total_vram))
    if r_ngpu == len(hw.gpus):
        score += 10.0
    elif r_ngpu == 1 and len(hw.gpus) > 1:
        score += 4.0

    # Quant match
    r_quant = str(row.get("quant", ""))
    if probe.pack.quant and r_quant.lower() == probe.pack.quant.lower():
        score += 15.0
    elif probe.pack.quant and _quant_tier(r_quant) == _quant_tier(probe.pack.quant):
        score += 7.0

    # RAM capacity & bandwidth
    r_ram_gib = float(row.get("ram_gib", 0) or 0)
    my_ram_gib = hw.ram_total_mib / 1024.0
    if my_ram_gib > 0 and r_ram_gib > 0:
        score += 8.0 * (min(my_ram_gib, r_ram_gib) / max(my_ram_gib, r_ram_gib))
    r_ram_gbps = float(row.get("ram_gbps", 0) or 0)
    if hw.ram_gbps > 0 and r_ram_gbps > 0:
        score += 8.0 * (min(hw.ram_gbps, r_ram_gbps) / max(hw.ram_gbps, r_ram_gbps))

    # OS match
    if str(row.get("os", "")).lower() == hw.os_name.lower():
        score += 4.0

    gpu_summary = f"{r_ngpu}x {r_gpu_name}".strip()
    match = BaselineMatch(
        similarity=round(score, 1),
        submitter=str(row.get("submitter", "")),
        model=str(row.get("model", "")),
        quant=r_quant,
        kv=str(row.get("kv", "")),
        gpu_summary=gpu_summary,
        gpu_mode=r_mode,
        decode_tps=float(row.get("decode_tps", 0) or 0),
        prefill_16k_tps=float(row.get("prefill_16k_tps", 0) or 0),
        prefill_64k_tps=float(row.get("prefill_64k_tps", 0) or 0),
        engine_args=str(row.get("engine_args", "")),
        ram_gbps=r_ram_gbps,
        ram_gib=r_ram_gib,
        sm_mhz=int(r_gpu0.get("sm_mhz", 0) or 0),
        mem_mhz=int(r_gpu0.get("mem_mhz", 0) or 0),
        file_path=str(row.get("_file_path", "")),
    )
    return score, match


def match_baseline(probe: ProbeResult, community_dir: str | Path, *, gpu_mode_filter: str = "") -> BaselineSummary:
    rows = load_community_runs(community_dir)
    target_slug = _norm_slug(probe.pack.model or probe.gpu_plan.get("model", ""))
    matched_rows = [r for r in rows if _norm_slug(str(r.get("model", ""))) == target_slug] if target_slug else []

    scored = [_score_row(r, probe) for r in matched_rows]
    if gpu_mode_filter:
        filtered = [x for x in scored if x[1].gpu_mode == gpu_mode_filter]
        if filtered:
            scored = filtered
    scored.sort(key=lambda x: (-x[0], -x[1].decode_tps))
    top = [m for _, m in scored[:5]]

    topo_groups: dict[str, list[BaselineMatch]] = {}
    for _, m in scored:
        topo_groups.setdefault(m.gpu_mode, []).append(m)
    topo_summary: dict[str, dict[str, Any]] = {}
    for mode, ms in topo_groups.items():
        tgs = [m.decode_tps for m in ms if m.decode_tps > 0]
        kv_counts: dict[str, int] = {}
        for m in ms:
            if m.kv:
                kv_counts[m.kv] = kv_counts.get(m.kv, 0) + 1
        dom_kv = max(kv_counts.items(), key=lambda kv: kv[1])[0] if kv_counts else ""
        topo_summary[mode] = {
            "count": len(ms),
            "median_decode_tps": round(statistics.median(tgs), 1) if tgs else 0.0,
            "max_decode_tps": round(max(tgs), 1) if tgs else 0.0,
            "dominant_kv": dom_kv,
        }

    summary = BaselineSummary(
        model=probe.pack.model or str(probe.gpu_plan.get("model", "unknown")),
        total_rows_for_model=len(matched_rows),
        top_matches=top,
        topology_summary=topo_summary,
    )

    kv_info = probe.gpu_plan.get("kv") or {}
    supported_kv = list(kv_info.get("supported") or [])
    default_kv = str(kv_info.get("default") or (supported_kv[0] if supported_kv else "fp16"))

    if top:
        best = top[0]
        summary.expected_decode_tps = best.decode_tps
        summary.expected_prefill_16k_tps = best.prefill_16k_tps
        summary.expected_prefill_64k_tps = best.prefill_64k_tps
        kv_cand = best.kv.split("+")[0] if "+" in best.kv else best.kv
        summary.recommended_kv = kv_cand if kv_cand in supported_kv else default_kv
        summary.recommended_gpu_mode = best.gpu_mode if best.gpu_mode in probe.valid_modes else "single"
    else:
        summary.recommended_kv = str(probe.gpu_plan.get("community_kv") or default_kv)
        summary.recommended_gpu_mode = "single"

    summary.anchor_config = {
        "gpu_topology": summary.recommended_gpu_mode,
        "kv": summary.recommended_kv,
        "max_context": int(probe.gpu_plan.get("max_context") or 16384),
        "spec": int(probe.gpu_plan.get("spec") or 0),
    }
    return summary


def compare_to_baseline(
    measured_tg: float,
    measured_pp: float,
    baseline: BaselineSummary,
) -> dict[str, Any]:
    out: dict[str, Any] = {"tg_pct": None, "pp_pct": None, "warnings": []}
    if baseline.expected_decode_tps > 0 and measured_tg > 0:
        pct = 100.0 * measured_tg / baseline.expected_decode_tps
        out["tg_pct"] = round(pct, 1)
        if pct < 75.0:
            out["warnings"].append(
                f"Decode {measured_tg:.1f} t/s is {pct:.0f}% of nearest community baseline "
                f"({baseline.expected_decode_tps:.1f} t/s); check GPU power limit, PCIe link, or thermals."
            )
    if baseline.expected_prefill_16k_tps > 0 and measured_pp > 0:
        pct_pp = 100.0 * measured_pp / baseline.expected_prefill_16k_tps
        out["pp_pct"] = round(pct_pp, 1)
    return out
