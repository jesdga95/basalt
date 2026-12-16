"""Basalt knob registry, use-case runbooks, flag emitters, and --gpu-plan fit pruner."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from typing import Any

from .baselines import BaselineSummary
from .probe import ProbeResult, get_largest_context


@dataclass(frozen=True)
class UseCaseSpec:
    name: str
    driver: str
    fixtures: str
    prefill_depths: tuple[int, ...]
    parallel: int
    ctx_floor: int
    prompt_tokens: int
    gen_tokens: int
    reuse: float
    objective: str
    probe_ceiling: bool = False


USE_CASES: dict[str, UseCaseSpec] = {
    "single": UseCaseSpec(
        name="single",
        driver="bench",
        fixtures="conv,struct,prose",
        prefill_depths=(16384,),
        parallel=1,
        ctx_floor=16384,
        prompt_tokens=512,
        gen_tokens=256,
        reuse=0.0,
        objective="tg_tps",
        probe_ceiling=False,
    ),
    "max-context": UseCaseSpec(
        name="max-context",
        driver="bench",
        fixtures="conv,struct",
        prefill_depths=(16384, 65536),
        parallel=1,
        ctx_floor=65536,
        prompt_tokens=1024,
        gen_tokens=256,
        reuse=0.0,
        objective="tg_tps",
        probe_ceiling=True,
    ),
    "agents": UseCaseSpec(
        name="agents",
        driver="server",
        fixtures="conv,struct",
        prefill_depths=(16384,),
        parallel=4,
        ctx_floor=65536,
        prompt_tokens=4096,
        gen_tokens=256,
        reuse=0.75,
        objective="agg_tps",
        probe_ceiling=False,
    ),
    "multi-user": UseCaseSpec(
        name="multi-user",
        driver="server",
        fixtures="conv,struct",
        prefill_depths=(16384,),
        parallel=8,
        ctx_floor=16384,
        prompt_tokens=1024,
        gen_tokens=256,
        reuse=0.25,
        objective="agg_tps",
        probe_ceiling=False,
    ),
}

KV_QUALITY_ORDER = ("f32", "fp16", "int8", "fp8", "k8v5", "k8v4", "nvfp4", "q4_0")
LOSSY_KV = {"nvfp4", "k8v4", "q4_0"}


@dataclass
class Factor:
    name: str
    levels: list[Any]
    footprint_relevant: bool = False
    description: str = ""
    lossy: bool = False


KNOWN_FACTORS = frozenset({
    "gpu_topology", "gpu_share", "kv", "max_context", "kv_resident", "spec", "drafter",
    "draft_experts", "suffix_draft", "vram_reserve_mib", "peer_exclusive", "no_prompt_split",
    "ple_io", "ple_row_cache", "resident_budget_gib", "prefill_cpu_share", "prefill",
    "pool_affinity", "pool_workers", "adapt_every", "adapt_swaps", "max_running", "kv_pool",
    "prompt_cache", "conversation_cache_mib", "relaxed_drafting", "route_tail_skip",
})


@dataclass
class FitVerdict:
    ok: bool
    verdict: str
    why: str = ""
    free_vram_min_mib: int = 0
    experts_on_gpu_share: float = 0.0
    host_ram_mib: int = 0


def _flag_supported_for_arch(flag_name: str, probe: ProbeResult) -> bool:
    cli_flag = f"--{flag_name}"
    if probe.supported_flags and cli_flag not in probe.supported_flags:
        return False
    spec = probe.flag_specs.get(flag_name)
    if not spec:
        return True
    arch = probe.pack.arch
    if arch:
        models = spec.get("models")
        if models and arch not in models:
            return False
        exc = spec.get("except")
        if exc and arch in exc:
            return False
    return True


def _filter_kv_levels(
    probe: ProbeResult,
    min_kv: str,
    include_experimental: bool,
    *,
    use_case_name: str = "single",
    model_max: int = 262144,
) -> list[str]:
    kv_info = probe.gpu_plan.get("kv") or {}
    supported = list(kv_info.get("supported") or ["fp16"])
    experimental = set(kv_info.get("experimental") or [])
    if not include_experimental:
        supported = [k for k in supported if k not in experimental]
    if not supported:
        supported = list(kv_info.get("supported") or ["fp16"])

    if min_kv == "auto":
        no_f32 = [k for k in supported if k != "f32"] or supported
        near_lossless = [k for k in no_f32 if k not in LOSSY_KV] or no_f32
        verdict = str((probe.gpu_plan.get("memory") or {}).get("verdict", "fits"))
        largest = get_largest_context(probe.gpu_plan)
        best_nl_starts = max((int((largest.get(k) or {}).get("starts", 0) or 0) for k in near_lossless), default=0)
        if probe.profile.vram_tier in ("tight", "mid") and (verdict != "fits" or use_case_name == "max-context" or best_nl_starts < model_max):
            return no_f32
        if use_case_name in ("max-context", "agents", "multi-user") and best_nl_starts < model_max:
            has_more = any(int((largest.get(k) or {}).get("starts", 0) or 0) > best_nl_starts for k in no_f32 if k in LOSSY_KV)
            if has_more or (use_case_name in ("agents", "multi-user") and model_max >= 524288):
                return no_f32
        return near_lossless

    if min_kv != "any":
        if min_kv in KV_QUALITY_ORDER:
            max_idx = KV_QUALITY_ORDER.index(min_kv)
            filtered = [k for k in supported if k in KV_QUALITY_ORDER and KV_QUALITY_ORDER.index(k) <= max_idx]
            if filtered:
                supported = filtered
        else:
            near_lossless = [k for k in supported if k not in LOSSY_KV and k != "f32"]
            if near_lossless:
                supported = near_lossless
    return supported


def resolve_model_max_context(probe: ProbeResult, max_ctx_cap: int = 0) -> int:
    largest_ctx = get_largest_context(probe.gpu_plan)
    gp_max = max((int(v.get("starts", 0) or 0) for v in largest_ctx.values()), default=0)
    native = probe.pack.context_length or gp_max or 262144
    return min(native, max_ctx_cap) if max_ctx_cap > 0 else native


def _vram_share_ratio(probe: ProbeResult, gpu_list: str) -> str:
    ids = [int(x) for x in gpu_list.split(",") if x.strip().isdigit()]
    vrams = [max(1, round(probe.hardware.gpus[i].vram_mib / 1024)) for i in ids if i < len(probe.hardware.gpus)]
    if len(vrams) < 2:
        return "1,1"
    g = vrams[0]
    for v in vrams[1:]:
        g = math.gcd(g, v)
    return ",".join(str(v // g) for v in vrams)


def build_factor_space(
    probe: ProbeResult,
    baseline: BaselineSummary,
    use_case: UseCaseSpec,
    *,
    min_kv: str = "auto",
    include_experimental: bool = False,
    allow_lossy: bool = False,
    max_ctx_cap: int = 0,
    parallel_override: int | None = None,
    factor_overrides: dict[str, list[Any]] | None = None,
    pins: dict[str, Any] | None = None,
) -> list[Factor]:
    factors: list[Factor] = []
    mem = probe.gpu_plan.get("memory") or {}
    verdict = str(mem.get("verdict", "fits"))
    experts_total = int((mem.get("experts") or {}).get("total", 0) or 0)
    prof = probe.profile
    model_max = resolve_model_max_context(probe, max_ctx_cap)

    # 1. GPU topology & share
    topo_levels = ["single"]
    slow_pcie_peer = len(probe.hardware.gpus) >= 2 and any(
        0.0 < g.h2d_gbps < 10.0 for i, g in enumerate(probe.hardware.gpus) if i != prof.main_gpu
    )
    mode_order = ("peer", "pool", "split") if use_case.driver == "server" else ("peer", "split", "pool")
    ordered_modes = [m for m in mode_order if m in probe.valid_modes] + [m for m in probe.valid_modes if m not in mode_order]
    for m in ordered_modes:
        if m == "pool" and use_case.driver != "server":
            continue
        if m == "split" and slow_pcie_peer and verdict == "fits":
            continue
        if m not in topo_levels:
            topo_levels.append(m)
    if len(topo_levels) > 1:
        factors.append(Factor("gpu_topology", topo_levels, footprint_relevant=True, description="GPU placement mode"))
        if any(m in topo_levels for m in ("peer", "split")) and len(probe.hardware.gpus) >= 2:
            n_cards = len(probe.hardware.gpus)
            equal_str = ",".join(["1"] * n_cards)
            ratio_str = _vram_share_ratio(probe, prof.peer_gpus)
            share_levels = ["auto", equal_str]
            if ratio_str not in share_levels:
                share_levels.append(ratio_str)
            factors.append(Factor("gpu_share", share_levels, footprint_relevant=True, description="Multi-GPU relative shares"))

    # 2. KV cache format
    kv_levels = _filter_kv_levels(probe, min_kv, include_experimental, use_case_name=use_case.name, model_max=model_max)
    if len(kv_levels) > 1:
        factors.append(Factor("kv", kv_levels, footprint_relevant=True, description="KV cache precision"))

    # 3. Context capacity
    largest_ctx = get_largest_context(probe.gpu_plan)
    kv_starts = [int((largest_ctx.get(k) or {}).get("starts", 0) or 0) for k in kv_levels]
    max_starts = max(kv_starts, default=0)
    ceiling = min(model_max, max_starts) if max_starts > 0 else model_max
    ceiling = (ceiling // 1024) * 1024 if ceiling >= 1024 else ceiling
    if use_case.name == "max-context":
        ladder = (65536, 262144, 524288, 1048576) if ceiling >= 1048576 else (65536, 131072, 262144)
        grid = [c for c in ladder if c <= ceiling]
    else:
        ladder = (16384, 65536, 262144, 524288, 1048576) if ceiling >= 1048576 else (8192, 16384, 32768, 65536, 131072, 262144)
        grid = [c for c in ladder if use_case.ctx_floor <= c <= ceiling]
    if not grid:
        grid = [min(use_case.ctx_floor, ceiling)] if ceiling > 0 else [8192]
    elif ceiling > grid[-1]:
        grid.append(ceiling)
    if len(grid) > 1:
        factors.append(Factor("max_context", grid, footprint_relevant=True, description="KV context capacity"))

    # 4. KV streaming (--kv-resident)
    if _flag_supported_for_arch("kv-resident", probe) and (verdict == "ram" or prof.vram_tier in ("tight", "mid") or use_case.name == "max-context"):
        if probe.pack.arch in ("qwen35", "qwen35moe"):
            factors.append(Factor("kv_resident", [0, 8192, 32768, 65536], footprint_relevant=True, description="KV cells kept in VRAM"))
        else:
            factors.append(Factor("kv_resident", [0, 20480, 32768, 65536], footprint_relevant=True, description="KV cells kept in VRAM"))

    # 5. Speculative decoding window (--spec)
    if _flag_supported_for_arch("spec", probe):
        default_spec = int(probe.gpu_plan.get("spec") or 0)
        if default_spec > 8:
            spec_levels = [6, 10, 16]
        elif default_spec > 0:
            spec_levels = [4, 6, 8]
        else:
            spec_levels = [4, 6]
        factors.append(Factor("spec", spec_levels, footprint_relevant=False, description="Speculative verify window"))

    # 6. Drafter selection (only include when >1 drafter section is present in the pack)
    if _flag_supported_for_arch("drafter", probe) and probe.pack.has_drafter:
        drafter_levels: list[str] = []
        if probe.pack.has_dmtp:
            drafter_levels.append("dmtp")
        if probe.pack.has_dflash2:
            drafter_levels.append("dflash2")
        if probe.pack.has_mtp:
            drafter_levels.append("mtp")
        if len(drafter_levels) > 1:
            factors.append(Factor("drafter", drafter_levels, footprint_relevant=False, description="Drafter architecture"))

    # 7. Draft experts
    if _flag_supported_for_arch("draft-experts", probe):
        factors.append(Factor("draft_experts", [32, 64, 96, 128], footprint_relevant=True, description="Drafter experts in VRAM"))

    # 8. Suffix draft
    if _flag_supported_for_arch("suffix-draft", probe):
        factors.append(Factor("suffix_draft", [0, 3, 5], footprint_relevant=False, description="Prompt-lookup suffix length"))

    # 9. MoE / RAM-tier / VRAM-tier knobs
    host_info = mem.get("host") or {}
    host_total_mib = int(host_info.get("total", 0) or 0) // (1024 * 1024)
    host_expert_mib = int(host_info.get("expert_bytes", 0) or 0) // (1024 * 1024)
    ram_avail_mib = probe.hardware.ram_available_mib or probe.hardware.ram_total_mib

    if (verdict == "ram" or prof.vram_tier in ("tight", "mid")) and _flag_supported_for_arch("vram-reserve-mib", probe):
        if probe.hardware.os_name in ("Windows", "WSL2"):
            factors.append(Factor("vram_reserve_mib", [512, 700, 1024], footprint_relevant=True, description="VRAM reserve (MiB)"))
        elif prof.vram_tier in ("tight", "mid"):
            factors.append(Factor("vram_reserve_mib", [256, 512, 700], footprint_relevant=True, description="VRAM reserve (MiB)"))
        else:
            factors.append(Factor("vram_reserve_mib", [300, 544, 700], footprint_relevant=True, description="VRAM reserve (MiB)"))

    if "peer" in topo_levels and _flag_supported_for_arch("peer-exclusive", probe):
        if prof.ram_tier in ("tight", "mid") or (host_expert_mib > 0 and ram_avail_mib < host_expert_mib * 1.4):
            factors.append(Factor("peer_exclusive", [False, True], footprint_relevant=True, description="Hold peer experts only on peer GPU"))
    if "peer" in topo_levels and _flag_supported_for_arch("no-prompt-split", probe) and (prof.heterogeneous_gpus or slow_pcie_peer):
        factors.append(Factor("no_prompt_split", [False, True], footprint_relevant=False, description="Keep prompt layers on main GPU in peer mode"))

    if _flag_supported_for_arch("ple-io", probe) and probe.pack.has_ple:
        if prof.ram_tier == "massive" and ram_avail_mib > host_total_mib + 32768:
            factors.append(Factor("ple_io", ["ram"], footprint_relevant=True, description="PLE n-gram table I/O"))
        elif prof.ram_tier != "tight" and ram_avail_mib > host_total_mib + 16384:
            factors.append(Factor("ple_io", ["direct", "ram"], footprint_relevant=True, description="PLE n-gram table I/O"))
        else:
            factors.append(Factor("ple_io", ["direct"], footprint_relevant=True, description="PLE n-gram table I/O"))
    if _flag_supported_for_arch("ple-row-cache", probe) and probe.pack.has_ple:
        if prof.ram_tier != "massive" or ram_avail_mib <= host_total_mib + 32768:
            prc_levels = [1048576, 8000000, 24000000] if ram_avail_mib > 16384 else [1048576, 8000000]
            factors.append(Factor("ple_row_cache", prc_levels, footprint_relevant=True, description="PLE n-gram row cache"))

    if experts_total > 0 and verdict == "ram":
        if _flag_supported_for_arch("resident-budget-gib", probe) and (prof.ram_tier == "tight" or (host_total_mib > 0 and host_total_mib > ram_avail_mib * 0.75)):
            avail_gib = max(4, int((ram_avail_mib - 6144) // 1024))
            if probe.hardware.os_name in ("Windows", "WSL2") and probe.hardware.ram_total_mib > 0:
                roof_45_gib = max(4, int((probe.hardware.ram_total_mib * 0.45) // 1024))
                safe_gib = min(avail_gib, roof_45_gib)
            else:
                safe_gib = avail_gib
            factors.append(Factor("resident_budget_gib", ["auto", safe_gib], footprint_relevant=True, description="RAM expert budget (GiB)"))
        if _flag_supported_for_arch("prefill-cpu-share", probe):
            factors.append(Factor("prefill_cpu_share", [0.0, 0.3, 0.6, 0.8], footprint_relevant=False, description="CPU share of streamed prompt experts"))
        if _flag_supported_for_arch("prefill", probe):
            factors.append(Factor("prefill", ["auto", "auto:16384", "auto:32768"], footprint_relevant=False, description="Prompt chunk size"))
        if _flag_supported_for_arch("pool-affinity", probe):
            factors.append(Factor("pool_affinity", ["auto", "p-cores", "all"], footprint_relevant=False, description="CPU expert pool affinity"))
        if _flag_supported_for_arch("pool-workers", probe) and probe.hardware.cpu_cores >= 8:
            c = probe.hardware.cpu_cores
            pw = sorted({0, max(2, c // 2), max(2, c - 2)})
            factors.append(Factor("pool_workers", pw, footprint_relevant=False, description="CPU expert pool workers"))
        if _flag_supported_for_arch("adapt-every", probe):
            factors.append(Factor("adapt_every", [1, 4], footprint_relevant=False, description="Adaptive expert swap cadence"))
        if _flag_supported_for_arch("adapt-swaps", probe):
            factors.append(Factor("adapt_swaps", [48, 96, 192], footprint_relevant=False, description="Max experts swapped per round"))

    # 10. Server concurrency knobs (prioritized ahead of fine CPU/MoE knobs so they never overflow L27)
    if use_case.driver == "server":
        srv_factors: list[Factor] = []
        par = parallel_override or use_case.parallel
        if _flag_supported_for_arch("max-running", probe):
            mr_levels = sorted({max(1, par), max(1, par * 2)})
            if len(mr_levels) > 1:
                srv_factors.append(Factor("max_running", mr_levels, footprint_relevant=True, description="Max concurrent slots"))
        if _flag_supported_for_arch("kv-pool", probe):
            srv_factors.append(Factor("kv_pool", ["on", "full"], footprint_relevant=True, description="KV pool allocation policy"))
        if _flag_supported_for_arch("prompt-cache", probe):
            srv_factors.append(Factor("prompt_cache", [0, 6, 12], footprint_relevant=False, description="Conversation checkpoints"))
        if prof.ram_tier in ("high", "massive") and _flag_supported_for_arch("conversation-cache-mib", probe):
            srv_factors.append(Factor("conversation_cache_mib", [0, 4096, 8192], footprint_relevant=False, description="Parked conversation RAM budget"))
        # Insert server knobs right after core topology/KV/context/drafter knobs
        insert_at = min(len(factors), 6)
        factors[insert_at:insert_at] = srv_factors

    # 11. Opt-in lossy knobs
    if allow_lossy:
        if _flag_supported_for_arch("relaxed-drafting", probe):
            factors.append(Factor("relaxed_drafting", [0.0, 0.5, 0.7], footprint_relevant=False, description="Relaxed drafting threshold", lossy=True))
        if _flag_supported_for_arch("route-tail-skip", probe):
            factors.append(Factor("route_tail_skip", [0, 6, 7], footprint_relevant=False, description="Skip cold tail experts", lossy=True))

    # Apply --factor and --pin overrides
    overrides = factor_overrides or {}
    pin_map = pins or {}
    by_name = {f.name: f for f in factors}
    footprint_names = {"kv", "max_context", "gpu_topology", "kv_resident", "max_running", "kv_pool"}

    def _ensure_factor(name: str) -> Factor:
        if name in by_name:
            return by_name[name]
        if name not in KNOWN_FACTORS:
            raise ValueError(f"unknown factor {name!r}")
        factor = Factor(name, [], footprint_relevant=(name in footprint_names))
        factors.append(factor)
        by_name[name] = factor
        return factor

    for name, vals in overrides.items():
        if not vals:
            raise ValueError(f"factor {name!r} has no levels")
        _ensure_factor(name).levels = list(vals)
    for name, val in pin_map.items():
        if name == "kv_pool" and val is True:
            val = "on"
        factor = _ensure_factor(name)
        if not factor.levels:
            factor.levels = [val]
        elif val not in factor.levels:
            raise ValueError(f"pin {name}={val!r} is not in levels {factor.levels}")
        else:
            factor.levels = [val]

    return factors


def config_to_engine_flags(cfg: dict[str, Any], probe: ProbeResult) -> list[str]:
    """Single source of truth: convert a config dict to exact engine CLI flags."""
    flags: list[str] = []
    topo = str(cfg.get("gpu_topology", "single"))
    prof = probe.profile
    if topo == "peer" and len(prof.peer_gpus.split(",")) >= 2:
        gpu_arg = prof.peer_gpus
        flags.extend(["--gpu", gpu_arg, "--gpu-mode", "peer"])
    elif topo in ("split", "tensor") and len(prof.split_gpus.split(",")) >= 2:
        gpu_arg = prof.split_gpus
        flags.extend(["--gpu", gpu_arg, "--gpu-mode", topo])
    else:
        gpu_arg = str(prof.main_gpu)
        flags.extend(["--gpu", gpu_arg])

    g_share = str(cfg.get("gpu_share", "auto"))
    if topo in ("peer", "split") and g_share != "auto" and len(g_share.split(",")) == len(gpu_arg.split(",")):
        flags.extend(["--gpu-share", g_share])

    kv = cfg.get("kv")
    if kv:
        flags.extend(["--kv", str(kv)])

    ctx = cfg.get("max_context")
    if ctx:
        flags.extend(["--max-context", str(int(ctx))])

    # Constrained pair: k8v4 and k8v5 do not support --kv-resident
    kv_res = int(cfg.get("kv_resident", 0) or 0)
    if kv_res > 0 and kv not in ("k8v4", "k8v5") and _flag_supported_for_arch("kv-resident", probe):
        flags.extend(["--kv-resident", str(kv_res)])

    if "spec" in cfg and _flag_supported_for_arch("spec", probe):
        flags.extend(["--spec", str(int(cfg["spec"]))])

    # Constrained pair: dmtp does not run with gpu-mode split (dflash2 does as of 76923e54e)
    if "drafter" in cfg and cfg["drafter"] and _flag_supported_for_arch("drafter", probe):
        drafter = "mtp" if (topo == "split" and str(cfg["drafter"]) == "dmtp") else str(cfg["drafter"])
        flags.extend(["--drafter", drafter])

    if "draft_experts" in cfg and _flag_supported_for_arch("draft-experts", probe):
        flags.extend(["--draft-experts", str(int(cfg["draft_experts"]))])

    if "suffix_draft" in cfg and _flag_supported_for_arch("suffix-draft", probe):
        flags.extend(["--suffix-draft", str(int(cfg["suffix_draft"]))])

    if "ple_io" in cfg and cfg["ple_io"] and _flag_supported_for_arch("ple-io", probe):
        flags.extend(["--ple-io", str(cfg["ple_io"])])

    if "ple_row_cache" in cfg and int(cfg["ple_row_cache"] or 0) > 0 and _flag_supported_for_arch("ple-row-cache", probe):
        flags.extend(["--ple-row-cache", str(int(cfg["ple_row_cache"]))])

    if "ram_reserve_mib" in cfg and int(cfg["ram_reserve_mib"] or 0) > 0 and _flag_supported_for_arch("ram-reserve-mib", probe):
        flags.extend(["--ram-reserve-mib", str(int(cfg["ram_reserve_mib"]))])

    if "checkpoint_pool_mib" in cfg and int(cfg["checkpoint_pool_mib"] or 0) > 0 and _flag_supported_for_arch("checkpoint-pool-mib", probe):
        flags.extend(["--checkpoint-pool-mib", str(int(cfg["checkpoint_pool_mib"]))])

    if "vram_reserve_mib" in cfg and int(cfg["vram_reserve_mib"] or 0) > 0 and _flag_supported_for_arch("vram-reserve-mib", probe):
        flags.extend(["--vram-reserve-mib", str(int(cfg["vram_reserve_mib"]))])

    if topo == "peer" and cfg.get("peer_exclusive") and _flag_supported_for_arch("peer-exclusive", probe):
        flags.append("--peer-exclusive")
    if topo == "peer" and cfg.get("no_prompt_split") and _flag_supported_for_arch("no-prompt-split", probe):
        flags.append("--no-prompt-split")
    if topo == "peer" and cfg.get("peer_reserve_mib") and _flag_supported_for_arch("peer-reserve-mib", probe):
        flags.extend(["--peer-reserve-mib", str(cfg["peer_reserve_mib"])])

    rb = cfg.get("resident_budget_gib")
    if rb and str(rb) != "auto" and _flag_supported_for_arch("resident-budget-gib", probe):
        flags.extend(["--resident-budget-gib", str(rb)])

    if "prefill_cpu_share" in cfg and _flag_supported_for_arch("prefill-cpu-share", probe):
        flags.extend(["--prefill-cpu-share", str(cfg["prefill_cpu_share"])])

    if "prefill" in cfg and cfg["prefill"] and _flag_supported_for_arch("prefill", probe):
        flags.extend(["--prefill", str(cfg["prefill"])])

    if "pool_affinity" in cfg and cfg["pool_affinity"] and _flag_supported_for_arch("pool-affinity", probe):
        flags.extend(["--pool-affinity", str(cfg["pool_affinity"])])

    if "pool_workers" in cfg and int(cfg["pool_workers"] or 0) > 0 and _flag_supported_for_arch("pool-workers", probe):
        flags.extend(["--pool-workers", str(int(cfg["pool_workers"]))])

    if "adapt_every" in cfg and _flag_supported_for_arch("adapt-every", probe):
        flags.extend(["--adapt-every", str(int(cfg["adapt_every"]))])

    if "adapt_swaps" in cfg and _flag_supported_for_arch("adapt-swaps", probe):
        flags.extend(["--adapt-swaps", str(int(cfg["adapt_swaps"]))])

    if "max_running" in cfg and int(cfg["max_running"] or 0) > 0 and _flag_supported_for_arch("max-running", probe):
        flags.extend(["--max-running", str(int(cfg["max_running"]))])

    kv_pool = cfg.get("kv_pool")
    if kv_pool is not None and kv_pool is not False and str(kv_pool).strip().lower() not in ("", "false", "off") and _flag_supported_for_arch("kv-pool", probe):
        if kv_pool is True or str(kv_pool).strip().lower() in ("true", "on"):
            kv_pool_value = "on"
        else:
            kv_pool_value = str(kv_pool)
        flags.extend(["--kv-pool", kv_pool_value])

    if "prompt_cache" in cfg and _flag_supported_for_arch("prompt-cache", probe):
        flags.extend(["--prompt-cache", str(int(cfg["prompt_cache"]))])

    if "relaxed_drafting" in cfg and float(cfg["relaxed_drafting"] or 0) > 0 and _flag_supported_for_arch("relaxed-drafting", probe):
        flags.extend(["--relaxed-drafting", str(cfg["relaxed_drafting"])])

    if "route_tail_skip" in cfg and int(cfg["route_tail_skip"] or 0) > 0 and _flag_supported_for_arch("route-tail-skip", probe):
        flags.extend(["--route-tail-skip", str(int(cfg["route_tail_skip"]))])

    return flags


def config_to_server_flags(cfg: dict[str, Any], probe: ProbeResult) -> list[str]:
    flags = config_to_engine_flags(cfg, probe)
    if cfg.get("conversation_cache_mib") and int(cfg["conversation_cache_mib"]) > 0 and _flag_supported_for_arch("conversation-cache-mib", probe):
        flags.extend(["--conversation-cache-mib", str(int(cfg["conversation_cache_mib"]))])
        if cfg.get("conversation_cache_min_tokens") and int(cfg["conversation_cache_min_tokens"]) > 0 and _flag_supported_for_arch("conversation-cache-min-tokens", probe):
            flags.extend(["--conversation-cache-min-tokens", str(int(cfg["conversation_cache_min_tokens"]))])
        if cfg.get("conversation_cache_eviction") and _flag_supported_for_arch("conversation-cache-eviction", probe):
            flags.extend(["--conversation-cache-eviction", str(cfg["conversation_cache_eviction"])])
    if cfg.get("fit_max_tokens"):
        flags.append("--fit-max-tokens")
    vision = cfg.get("vision")
    if vision and str(vision).strip().lower() not in ("", "off"):
        flags.extend(["--vision", str(vision)])
        if cfg.get("media_cache") and str(vision).strip().lower() == "dynamic":
            flags.append("--media-cache")
    reasoning_budget = cfg.get("reasoning_budget_tokens")
    if reasoning_budget is not None and int(reasoning_budget) > 0:
        flags.extend(["--reasoning-budget-tokens", str(int(reasoning_budget))])
    answer_room = cfg.get("answer_room")
    if answer_room is not None:
        flags.extend(["--answer-room", str(answer_room)])
    topo = str(cfg.get("gpu_topology", "single"))
    if topo == "pool" and len(probe.profile.split_gpus.split(",")) >= 2:
        out: list[str] = []
        i = 0
        while i < len(flags):
            if flags[i] == "--gpu" and i + 1 < len(flags):
                out.extend(["--gpu", probe.profile.split_gpus, "--gpu-mode", "pool"])
                i += 2
            else:
                out.append(flags[i])
                i += 1
        return out
    return flags


def config_to_basalt_config(cfg: dict[str, Any], model_path: str, probe: ProbeResult) -> dict[str, Any]:
    """Emit a version 2 basalt_config.json matching docs/configuration/examples.md."""
    entry: dict[str, Any] = {"model": model_path}
    topo = str(cfg.get("gpu_topology", "single"))
    prof = probe.profile
    if topo == "peer" and len(prof.peer_gpus.split(",")) >= 2:
        entry["gpu"] = prof.peer_gpus
        entry["gpu-mode"] = "peer"
    elif topo in ("split", "tensor", "pool") and len(prof.split_gpus.split(",")) >= 2:
        entry["gpu"] = prof.split_gpus
        entry["gpu-mode"] = topo
    else:
        entry["gpu"] = str(prof.main_gpu)

    g_share = str(cfg.get("gpu_share", "auto"))
    if topo in ("peer", "split") and g_share != "auto" and len(g_share.split(",")) == len(entry["gpu"].split(",")):
        entry["gpu-share"] = g_share

    if cfg.get("kv"):
        entry["kv"] = str(cfg["kv"])
    if cfg.get("max_context"):
        entry["max-context"] = int(cfg["max_context"])
    if cfg.get("max_running") and int(cfg["max_running"]) > 0:
        entry["max-running"] = int(cfg["max_running"])
    kv_pool = cfg.get("kv_pool")
    if kv_pool is not None and kv_pool is not False and str(kv_pool).strip().lower() not in ("", "false", "off"):
        if kv_pool is True or str(kv_pool).strip().lower() in ("true", "on"):
            entry["kv-pool"] = True
        elif isinstance(kv_pool, int) and not isinstance(kv_pool, bool):
            entry["kv-pool"] = kv_pool
        else:
            entry["kv-pool"] = str(kv_pool)
    if cfg.get("spec") is not None and int(cfg["spec"]) >= 0 and _flag_supported_for_arch("spec", probe):
        entry["spec"] = int(cfg["spec"])
    if cfg.get("drafter") and _flag_supported_for_arch("drafter", probe):
        entry["drafter"] = "mtp" if (topo == "split" and str(cfg["drafter"]) == "dmtp") else str(cfg["drafter"])
    if cfg.get("suffix_draft") is not None and _flag_supported_for_arch("suffix-draft", probe):
        entry["suffix-draft"] = int(cfg["suffix_draft"])
    if cfg.get("prompt_cache") is not None and _flag_supported_for_arch("prompt-cache", probe):
        entry["prompt-cache"] = int(cfg["prompt_cache"])
    if cfg.get("pool_workers") and int(cfg["pool_workers"]) > 0:
        entry["pool-workers"] = int(cfg["pool_workers"])
    if cfg.get("relaxed_drafting") and float(cfg["relaxed_drafting"]) > 0:
        entry["relaxed-drafting"] = float(cfg["relaxed_drafting"])
    if cfg.get("draft_experts") is not None and _flag_supported_for_arch("draft-experts", probe):
        entry["draft-experts"] = int(cfg["draft_experts"])
    if cfg.get("route_tail_skip") is not None and _flag_supported_for_arch("route-tail-skip", probe):
        route_tail_skip = cfg["route_tail_skip"]
        if isinstance(route_tail_skip, bool):
            if route_tail_skip:
                entry["route-tail-skip"] = True
        elif int(route_tail_skip or 0) > 0:
            entry["route-tail-skip"] = int(route_tail_skip)
    if cfg.get("fit_max_tokens"):
        entry["fit-max-tokens"] = True
    vision = cfg.get("vision")
    if vision and str(vision).strip().lower() not in ("", "off"):
        entry["vision"] = str(vision)
        if cfg.get("media_cache") and str(vision).strip().lower() == "dynamic":
            entry["media-cache"] = True
    if cfg.get("reasoning_budget_tokens") and int(cfg["reasoning_budget_tokens"]) > 0:
        entry["reasoning-budget-tokens"] = int(cfg["reasoning_budget_tokens"])
    if cfg.get("answer_room") is not None:
        entry["answer-room"] = cfg["answer_room"]
    if cfg.get("conversation_cache_mib") and int(cfg["conversation_cache_mib"]) > 0:
        entry["conversation-cache-mib"] = int(cfg["conversation_cache_mib"])
        if cfg.get("conversation_cache_min_tokens") and int(cfg["conversation_cache_min_tokens"]) > 0:
            entry["conversation-cache-min-tokens"] = int(cfg["conversation_cache_min_tokens"])
        entry["conversation-cache-eviction"] = str(cfg.get("conversation_cache_eviction", "value"))

    server_sec: dict[str, Any] = {"host": "127.0.0.1", "port": 8080}
    if cfg.get("max_running") and int(cfg["max_running"]) > 1:
        server_sec["max-payload-mib"] = 2048

    doc: dict[str, Any] = {
        "version": 2,
        "models": [entry],
        "server": server_sec,
    }
    engine_sec: dict[str, Any] = {}
    if cfg.get("vram_reserve_mib") and int(cfg["vram_reserve_mib"]) > 0:
        engine_sec["vram-reserve-mib"] = int(cfg["vram_reserve_mib"])
    if cfg.get("kv_resident") and int(cfg["kv_resident"]) > 0 and cfg.get("kv") not in ("k8v4", "k8v5"):
        engine_sec["kv-resident"] = int(cfg["kv_resident"])
    if cfg.get("ple_io"):
        engine_sec["ple-io"] = str(cfg["ple_io"])
    if cfg.get("ple_row_cache") and int(cfg["ple_row_cache"]) > 0:
        engine_sec["ple-row-cache"] = int(cfg["ple_row_cache"])
    if cfg.get("ram_reserve_mib") and int(cfg["ram_reserve_mib"]) > 0:
        engine_sec["ram-reserve-mib"] = int(cfg["ram_reserve_mib"])
    if cfg.get("checkpoint_pool_mib") and int(cfg["checkpoint_pool_mib"]) > 0:
        engine_sec["checkpoint-pool-mib"] = int(cfg["checkpoint_pool_mib"])
    if cfg.get("conversation_cache_disk_mib") and int(cfg["conversation_cache_disk_mib"]) > 0:
        engine_sec["conversation-cache-disk-mib"] = int(cfg["conversation_cache_disk_mib"])
    if cfg.get("idle_sleep") and int(cfg["idle_sleep"]) > 0:
        engine_sec["idle-sleep"] = int(cfg["idle_sleep"])
    if topo == "peer" and cfg.get("peer_exclusive"):
        engine_sec["peer-exclusive"] = True
    if topo == "peer" and cfg.get("no_prompt_split"):
        engine_sec["no-prompt-split"] = True
    if topo == "peer" and cfg.get("peer_reserve_mib"):
        pr = cfg["peer_reserve_mib"]
        engine_sec["peer-reserve-mib"] = int(pr) if isinstance(pr, int) or (isinstance(pr, str) and pr.isdigit()) else str(pr)
    resident_budget = cfg.get("resident_budget_gib")
    if resident_budget is not None and str(resident_budget) != "auto" and _flag_supported_for_arch("resident-budget-gib", probe):
        engine_sec["resident-budget-gib"] = resident_budget
    def _differs_from_default(flag_name: str, val: Any, *, default_override: Any = None) -> bool:
        if default_override is not None:
            return str(val) != str(default_override)
        spec = probe.flag_specs.get(flag_name)
        if not spec or "default" not in spec:
            return True
        return str(val) != str(spec["default"])

    if cfg.get("prefill") and _flag_supported_for_arch("prefill", probe) and _differs_from_default("prefill", cfg["prefill"]):
        engine_sec["prefill"] = str(cfg["prefill"])
    if cfg.get("prefill_cpu_share") is not None and _flag_supported_for_arch("prefill-cpu-share", probe) and _differs_from_default("prefill-cpu-share", float(cfg["prefill_cpu_share"])):
        engine_sec["prefill-cpu-share"] = float(cfg["prefill_cpu_share"])
    if cfg.get("pool_affinity") and _flag_supported_for_arch("pool-affinity", probe) and _differs_from_default("pool-affinity", cfg["pool_affinity"]):
        engine_sec["pool-affinity"] = str(cfg["pool_affinity"])
    if cfg.get("adapt_every") is not None and _flag_supported_for_arch("adapt-every", probe) and _differs_from_default("adapt-every", int(cfg["adapt_every"]), default_override=1):
        engine_sec["adapt-every"] = int(cfg["adapt_every"])
    if cfg.get("adapt_swaps") is not None and _flag_supported_for_arch("adapt-swaps", probe) and _differs_from_default("adapt-swaps", int(cfg["adapt_swaps"])):
        engine_sec["adapt-swaps"] = int(cfg["adapt_swaps"])
    if engine_sec:
        doc["engine"] = engine_sec
    return doc


def config_key(cfg: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def recommend_instant_config(
    probe: ProbeResult,
    baseline: BaselineSummary,
    use_case: UseCaseSpec,
    *,
    max_ctx_cap: int = 0,
    parallel_override: int | None = None,
    min_kv: str = "auto",
    fit_cache: FitCache | None = None,
) -> dict[str, Any]:
    """Derive a safe, hardware-tailored config from probe + baseline with optional FitCache validation."""
    prof = probe.profile
    mem = probe.gpu_plan.get("memory") or {}
    verdict = str(mem.get("verdict", "fits"))
    largest = get_largest_context(probe.gpu_plan)
    model_max = resolve_model_max_context(probe, max_ctx_cap)

    # Topology: keep single when the model already fits on the main GPU; use peer/split only when needed
    slow_pcie_peer = len(probe.hardware.gpus) >= 2 and any(
        0.0 < g.h2d_gbps < 10.0 for i, g in enumerate(probe.hardware.gpus) if i != prof.main_gpu
    )
    topo = "single"
    if verdict != "fits":
        if (prof.heterogeneous_gpus or slow_pcie_peer) and "peer" in probe.valid_modes:
            topo = "peer"
        elif baseline.recommended_gpu_mode in probe.valid_modes and baseline.recommended_gpu_mode != "single":
            topo = baseline.recommended_gpu_mode
        elif verdict == "ram" and "peer" in probe.valid_modes:
            topo = "peer"

    # KV: pick near-lossless by default, or compact on tight VRAM / high-ctx concurrent server
    kv_levels = _filter_kv_levels(probe, min_kv, False, use_case_name=use_case.name, model_max=model_max)
    kv = baseline.recommended_kv if baseline.recommended_kv in kv_levels else (kv_levels[0] if kv_levels else "fp16")
    if prof.vram_tier in ("tight", "mid") and "int8" in kv_levels:
        kv = "int8"
    elif use_case.name == "max-context":
        kv = max(kv_levels, key=lambda k: int((largest.get(k) or {}).get("starts", 0) or 0))
    elif use_case.driver == "server" and model_max >= 524288:
        for pref in ("nvfp4", "int8", "fp8"):
            if pref in kv_levels:
                kv = pref
                break

    kv_starts = int((largest.get(kv) or {}).get("starts", 0) or model_max)
    target_ctx = min(model_max, kv_starts)
    if use_case.name not in ("max-context", "agents", "multi-user"):
        target_ctx = min(target_ctx, max(use_case.ctx_floor, 32768))
    if max_ctx_cap > 0:
        target_ctx = min(target_ctx, max_ctx_cap)
    target_ctx = max(min(use_case.ctx_floor, target_ctx), (target_ctx // 1024) * 1024)

    cfg: dict[str, Any] = {
        "gpu_topology": topo,
        "kv": kv,
        "max_context": target_ctx,
    }
    if use_case.driver == "server":
        cfg["max_running"] = parallel_override or use_case.parallel
        if _flag_supported_for_arch("kv-pool", probe):
            cfg["kv_pool"] = "on"
        cfg["fit_max_tokens"] = True
        if probe.hardware.ram_available_mib >= 131072:
            cfg["conversation_cache_mib"] = 32768
            cfg["conversation_cache_min_tokens"] = 8192
            cfg["conversation_cache_eviction"] = "value"
        elif probe.hardware.ram_available_mib >= 49152:
            cfg["conversation_cache_mib"] = 13312
            cfg["conversation_cache_min_tokens"] = 8192
            cfg["conversation_cache_eviction"] = "value"
    cfg["answer_room"] = "auto"
    if probe.pack.arch in ("hy4flash", "inkling2"):
        cfg["reasoning_budget_tokens"] = 4096
    if probe.pack.has_vision:
        cfg["vision"] = "dynamic"
        cfg["media_cache"] = True
    if _flag_supported_for_arch("spec", probe) and probe.gpu_plan.get("spec"):
        cfg["spec"] = int(probe.gpu_plan["spec"])
    if topo in ("peer", "split") and len(probe.hardware.gpus) >= 2 and prof.heterogeneous_gpus:
        cfg["gpu_share"] = _vram_share_ratio(probe, prof.peer_gpus if topo == "peer" else prof.split_gpus)
    if topo == "peer" and prof.ram_tier in ("tight", "mid") and _flag_supported_for_arch("peer-exclusive", probe):
        cfg["peer_exclusive"] = True
    if topo == "peer" and (prof.heterogeneous_gpus or slow_pcie_peer) and _flag_supported_for_arch("no-prompt-split", probe):
        cfg["no_prompt_split"] = True
    if _flag_supported_for_arch("ple-io", probe) and probe.pack.has_ple:
        cfg["ple_io"] = "direct" if prof.ram_tier in ("tight", "mid") else "ram"
        if cfg["ple_io"] == "direct" and _flag_supported_for_arch("ple-row-cache", probe) and probe.hardware.ram_available_mib > 16384:
            cfg["ple_row_cache"] = 24000000 if probe.hardware.ram_available_mib >= 24576 else 8000000
    if prof.ram_tier == "tight" and probe.hardware.os_name in ("Windows", "WSL2") and _flag_supported_for_arch("ram-reserve-mib", probe):
        cfg["ram_reserve_mib"] = 4096
    if _flag_supported_for_arch("vram-reserve-mib", probe):
        if prof.vram_tier in ("tight", "mid"):
            cfg["vram_reserve_mib"] = 512 if probe.hardware.os_name in ("Windows", "WSL2") else 256
        else:
            cfg["vram_reserve_mib"] = 500
    if fit_cache is not None:
        verdict = fit_cache.check(cfg)
        if not verdict.ok:
            why = verdict.why or "fit pruner rejected config"
            fitted = False
            compact_order = [k for k in ("int8", "fp8", "nvfp4", "k8v4") if k in kv_levels and k != cfg["kv"]]
            for alt_kv in compact_order:
                cand = dict(cfg)
                cand["kv"] = alt_kv
                if fit_cache.check(cand).ok:
                    cfg = cand
                    fitted = True
                    break
            if not fitted:
                ctx_try = int(cfg["max_context"])
                while ctx_try > use_case.ctx_floor:
                    ctx_try = max(use_case.ctx_floor, ((ctx_try // 2) // 1024) * 1024)
                    cand = dict(cfg)
                    cand["max_context"] = ctx_try
                    if fit_cache.check(cand).ok:
                        cfg = cand
                        fitted = True
                        break
                    if ctx_try == use_case.ctx_floor:
                        break
            if not fitted:
                raise RuntimeError(f"no fitting config found: {why}")
    return cfg


class FitCache:
    """Memoized --gpu-plan fit pruner keyed by exact emitted footprint flags."""

    def __init__(self, engine_bin: str, model_path: str, probe: ProbeResult) -> None:
        self.engine_bin = engine_bin
        self.model_path = model_path
        self.probe = probe
        self._cache: dict[str, FitVerdict] = {}

    @staticmethod
    def footprint_flags_for(cfg: dict[str, Any], probe: ProbeResult, *, gpu_override: str | None = None) -> list[str]:
        all_flags = config_to_engine_flags(cfg, probe)
        footprint_value_flags = {
            "--gpu", "--gpu-mode", "--gpu-share", "--kv", "--max-context", "--kv-resident",
            "--draft-experts", "--ple-io", "--max-running", "--kv-pool",
            "--vram-reserve-mib", "--peer-reserve-mib", "--resident-budget-gib",
        }
        footprint_switches = {"--peer-exclusive"}
        out: list[str] = []
        i = 0
        while i < len(all_flags):
            f = all_flags[i]
            if f == "--gpu" and gpu_override is not None and i + 1 < len(all_flags):
                out.extend([f, gpu_override])
                i += 2
            elif f in footprint_switches:
                out.append(f)
                i += 1
            elif f in footprint_value_flags and i + 1 < len(all_flags):
                out.extend([f, all_flags[i + 1]])
                i += 2
            else:
                i += 1
        return out

    def cache_key(self, cfg: dict[str, Any]) -> str:
        topo = str(cfg.get("gpu_topology", "single"))
        flags = self.footprint_flags_for(cfg, self.probe)
        pool_cards = [c.strip() for c in self.probe.profile.split_gpus.split(",") if c.strip()] if topo == "pool" else []
        return hashlib.sha1(json.dumps({"topo": topo, "flags": flags, "pool_cards": pool_cards}).encode("utf-8")).hexdigest()[:16]

    def _run_plan(self, flags: list[str]) -> FitVerdict:
        cmd = [self.engine_bin, "--model", self.model_path, "--serve", *flags, "--gpu-plan"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return FitVerdict(ok=False, verdict="error", why=str(exc))
        text = p.stdout.strip() or p.stderr.strip()
        plan: dict[str, Any] = {}
        for line in reversed(text.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    plan = json.loads(line)
                    break
                except json.JSONDecodeError:
                    pass
        if p.returncode != 0:
            why = str(plan.get("error") or (text.splitlines()[-1] if text else f"exit {p.returncode}"))
            return FitVerdict(ok=False, verdict="no", why=why)
        if plan.get("error"):
            return FitVerdict(ok=False, verdict="no", why=str(plan["error"]))
        mem = plan.get("memory")
        if not isinstance(mem, dict):
            return FitVerdict(ok=True, verdict="unknown")
        verdict_str = str(mem.get("verdict", "fits"))
        why = str(mem.get("why", ""))
        cards = mem.get("cards") or []
        free_min = min((int(c.get("free", 0) or 0) - int(c.get("used", 0) or 0) for c in cards), default=0) // (1024 * 1024)
        share_sum = sum(float((c.get("experts") or {}).get("share", 0.0) or 0.0) for c in cards)
        host_mib = int((mem.get("host") or {}).get("total", 0) or 0) // (1024 * 1024)
        return FitVerdict(
            ok=(verdict_str != "no"),
            verdict=verdict_str,
            why=why,
            free_vram_min_mib=free_min,
            experts_on_gpu_share=round(share_sum, 4),
            host_ram_mib=host_mib,
        )

    def check(self, cfg: dict[str, Any]) -> FitVerdict:
        key = self.cache_key(cfg)
        if key in self._cache:
            return self._cache[key]

        topo = str(cfg.get("gpu_topology", "single"))
        cards = [c.strip() for c in self.probe.profile.split_gpus.split(",") if c.strip()] if topo == "pool" else []
        if topo == "pool" and len(cards) >= 2:
            verdicts: list[FitVerdict] = []
            for card in cards:
                flags = self.footprint_flags_for(cfg, self.probe, gpu_override=card)
                v = self._run_plan(flags)
                if not v.ok:
                    self._cache[key] = v
                    return v
                verdicts.append(v)
            v = FitVerdict(
                ok=True,
                verdict="fits" if all(x.verdict == "fits" for x in verdicts) else "unknown",
                why="",
                free_vram_min_mib=min(x.free_vram_min_mib for x in verdicts),
                experts_on_gpu_share=max(x.experts_on_gpu_share for x in verdicts),
                host_ram_mib=max(x.host_ram_mib for x in verdicts),
            )
            self._cache[key] = v
            return v

        v = self._run_plan(self.footprint_flags_for(cfg, self.probe))
        self._cache[key] = v
        return v
