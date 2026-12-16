"""CLI orchestrator and --selftest for basalt-optimize."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .baselines import match_baseline
from .doe import (
    ARRAYS,
    analyze_morris,
    detect_out_of_bounds,
    generate_morris_design,
    meets_targets,
    narrow_factors,
    select_orthogonal_array,
    taguchi_main_effects,
    verify_orthogonality,
)
from .drivers import probe_context_ceiling, run_bench_trial, run_server_trial, validate_measurements
from .factors import (
    USE_CASES,
    Factor,
    FitCache,
    build_factor_space,
    config_key,
    config_to_server_flags,
    recommend_instant_config,
    resolve_model_max_context,
)
from .probe import get_largest_context, probe_system, probe_system_summary
from .report import format_terminal_report, select_picks, write_basalt_config, write_html_report
from .state import TrialLedger


def _parse_kv_pairs(items: list[str]) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    for item in items:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        vals: list[Any] = []
        for raw in v.split(","):
            raw = raw.strip()
            low = raw.lower()
            if low == "true":
                vals.append(True)
                continue
            if low == "false":
                vals.append(False)
                continue
            try:
                vals.append(int(raw))
            except ValueError:
                try:
                    vals.append(float(raw))
                except ValueError:
                    vals.append(raw)
        out[k.strip()] = vals
    return out


def _parse_pins(items: list[str]) -> dict[str, Any]:
    parsed = _parse_kv_pairs(items)
    return {k: v[0] for k, v in parsed.items() if v}


def _apply_pins(cfg: dict[str, Any], pins: dict[str, Any]) -> dict[str, Any]:
    out = dict(cfg)
    for k, v in pins.items():
        if k == "kv_pool" and v is True:
            v = "on"
        out[k] = v
    return out


def _run_selftest() -> int:
    # 1. Taguchi OA orthogonality
    for name, (_, builder) in ARRAYS.items():
        mat = builder()
        if not verify_orthogonality(mat):
            print(f"selftest FAIL: {name} failed orthogonality", file=sys.stderr)
            return 1

    # 2. Measurement validity filter
    med, spread, rej, _ = validate_measurements([
        {"tps": 100.0, "tokens": 200, "wall_s": 2.0},
        {"tps": 104.0, "tokens": 200, "wall_s": 1.92},
        {"tps": 999999.0, "tokens": 200, "wall_s": 0.001},
    ])
    if med != 102.0 or rej != 1:
        print(f"selftest FAIL: validate_measurements med={med} rej={rej}", file=sys.stderr)
        return 1

    # 3. Crash-safe ledger resume
    with tempfile.TemporaryDirectory() as td:
        led = TrialLedger(td)
        led.record_pending("t1", "k1", {"kv": "int8"})
        led2 = TrialLedger(td)
        res = led2.get("k1")
        if not res or res.get("status") != "CRASHED_PREV":
            print(f"selftest FAIL: ledger resume got {res}", file=sys.stderr)
            return 1

    # 4. Synthetic Factor + OA selection
    f_list = [Factor("a", [1, 2, 3]), Factor("b", [10, 20, 30]), Factor("c", ["x", "y", "z"])]
    oa, cfgs = select_orthogonal_array(f_list)
    if oa != "L9" or len(cfgs) != 9:
        print(f"selftest FAIL: select_orthogonal_array got {oa} len={len(cfgs)}", file=sys.stderr)
        return 1

    print("basalt-optimize selftest: ok")
    return 0


def discover_models(search_dirs: list[Path]) -> list[Path]:
    """Find .basalt packs (including -01.basalt, skipping -02.basalt+ continuations)."""
    found: list[Path] = []
    seen: set[Path] = set()
    part_re = re.compile(r"-(\d{2})\.basalt$", re.IGNORECASE)
    for d in search_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*.basalt")):
            if len(p.relative_to(d).parts) > 3:
                continue
            m = part_re.search(p.name)
            if m and m.group(1) != "01":
                continue
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(rp)
    return found


def _pick_model_interactive(models: list[Path]) -> Path:
    print("Found multiple .basalt models:")
    for i, m in enumerate(models, 1):
        print(f"  [{i}] {m.name} ({m.parent})")
    ans = input(f"Select model [1-{len(models)}] (default 1): ").strip()
    if not ans:
        return models[0]
    try:
        idx = int(ans)
        if 1 <= idx <= len(models):
            return models[idx - 1]
    except ValueError:
        pass
    return models[0]


def _validate_config(engine_bin: str, cfg_path: Path) -> bool:
    try:
        p = subprocess.run([engine_bin, "config", "check", str(cfg_path)], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"warning: config check failed for {cfg_path}: {exc}", file=sys.stderr)
        return False
    if p.returncode != 0:
        print(f"warning: config check failed for {cfg_path}: {p.stderr.strip() or p.stdout.strip()}", file=sys.stderr)
        return False
    return True


def _build_anchor(
    factors: list[Factor],
    pins: dict[str, Any],
    baseline: Any,
    inst_seed: dict[str, Any],
    probe: Any,
    uc: Any,
    max_ctx_cap: int,
) -> dict[str, Any]:
    """Build the anchor config shared by --plan-only and --run."""
    anchor: dict[str, Any] = {}
    for f in factors:
        if f.name in pins:
            anchor[f.name] = pins[f.name]
        elif f.name in baseline.anchor_config and baseline.anchor_config[f.name] in f.levels:
            anchor[f.name] = baseline.anchor_config[f.name]
        elif f.name in inst_seed and inst_seed[f.name] in f.levels:
            anchor[f.name] = inst_seed[f.name]
        else:
            spec_def = (probe.flag_specs.get(f.name.replace("_", "-")) or {}).get("default")
            if spec_def is not None and spec_def in f.levels:
                anchor[f.name] = spec_def
            else:
                anchor[f.name] = f.levels[0]
    if uc.name == "max-context":
        model_max = resolve_model_max_context(probe, max_ctx_cap)
        largest = get_largest_context(probe.gpu_plan)
        kv_f = next((f for f in factors if f.name == "kv"), None)
        if kv_f and "kv" not in pins:
            best_kv = max(kv_f.levels, key=lambda k: int((largest.get(str(k)) or {}).get("starts", 0) or 0))
            anchor["kv"] = best_kv
            kv_lim = int((largest.get(str(best_kv)) or {}).get("starts", 0) or model_max)
        else:
            kv_lim = int((largest.get(str(anchor.get("kv", ""))) or {}).get("starts", 0) or model_max)
        if "max_context" not in pins:
            anchor["max_context"] = (min(model_max, kv_lim) // 1024) * 1024
    elif "max_context" in anchor and "max_context" not in pins:
        anchor["max_context"] = max(int(anchor["max_context"]), uc.ctx_floor)
    for k, v in pins.items():
        anchor[k] = v
    return anchor


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="basalt-optimize", description="DoE-driven parameter optimizer for Basalt")
    ap.add_argument("model_pos", nargs="?", help="Path to .basalt model file")
    ap.add_argument("--model", dest="model_flag", default="", help="Path to .basalt model file")
    ap.add_argument("--auto", action="store_true", help="Autonomous one-command tune (single + ceiling probe + save config & report)")
    ap.add_argument("--run", action="store_true", help="Execute live benchmark sweeps")
    ap.add_argument("--plan-only", dest="plan_only", action="store_true", help="Print probe & experiment plan only (no GPU runs)")
    ap.add_argument("--instant-config", default="", help="Write a probe-derived basalt_config.json immediately and exit (no sweeps)")
    ap.add_argument("--use-case", choices=["auto", "single", "max-context", "agents", "multi-user", "all"], default="auto")
    ap.add_argument("--quick", action="store_true", help="Fast screen (1 rep, fewer levels)")
    ap.add_argument("--full", action="store_true", help="Thorough sweep (3 reps + confirm)")
    ap.add_argument("--screen", action="store_true", help="Run Morris screening before Taguchi")
    ap.add_argument("--iterate", type=int, default=1, help="Refinement passes (default 1)")
    ap.add_argument("--confirm", action="store_true", help="Confirm predicted optimum")
    ap.add_argument("--probe-ceiling", action="store_true", default=None, help="Binary-search max context ceiling")
    ap.add_argument("--no-probe-ceiling", action="store_true", help="Skip max context ceiling probe")
    ap.add_argument("--target-tps", type=float, default=0.0)
    ap.add_argument("--target-pp-tps", type=float, default=0.0)
    ap.add_argument("--target-ctx", type=int, default=0)
    ap.add_argument("--min-stream-tps", type=float, default=0.0)
    ap.add_argument("--min-tgs", type=float, default=0.0)
    ap.add_argument("--exhaustive", action="store_true", help="Do not early-stop when targets are met")
    ap.add_argument("--parallel", type=int, default=0)
    ap.add_argument("--max-ctx", type=int, default=0, help="Cap max context (0 = model native max)")
    ap.add_argument("--levels", type=int, default=0)
    ap.add_argument("--reps", type=int, default=0)
    ap.add_argument("--max-runs", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--min-kv", default="auto", choices=["auto", "near-lossless", "f32", "fp16", "int8", "fp8", "k8v4", "nvfp4", "any"])
    ap.add_argument("--include-experimental", action="store_true")
    ap.add_argument("--allow-lossy", action="store_true")
    ap.add_argument("--factor", action="append", default=[])
    ap.add_argument("--pin", action="append", default=[])
    ap.add_argument("--no-fit-prune", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--html", default="")
    ap.add_argument("--config-out", default="")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--engine-bin", default="")
    ap.add_argument("--bench-bin", default="")
    ap.add_argument("--device-bin", default="")
    ap.add_argument("--community-dir", default="")
    ap.add_argument("--selftest", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    a = ap.parse_args(argv)
    if a.selftest:
        return _run_selftest()

    repo_root = Path(__file__).resolve().parents[2]
    ext = ".exe" if sys.platform == "win32" else ""
    engine_bin = a.engine_bin or str(repo_root / "bin" / f"basalt{ext}")
    bench_bin = a.bench_bin or str(repo_root / "bin" / f"basalt-bench{ext}")
    device_bin = a.device_bin or str(repo_root / "bin" / f"basalt-device{ext}")
    community_dir = a.community_dir or str(repo_root / "docs" / "community")

    model_path = a.model_flag or a.model_pos or ""
    if not model_path:
        search_dirs = [Path.cwd(), Path.cwd() / "models", repo_root / "models", repo_root.parent / "models", Path.home() / "models"]
        candidates = discover_models(search_dirs)
        if len(candidates) == 1:
            model_path = str(candidates[0])
            if not a.json:
                print(f"Auto-selected model: {model_path}")
        elif len(candidates) > 1 and sys.stdin.isatty() and sys.stdout.isatty() and not a.json:
            model_path = str(_pick_model_interactive(candidates))
        else:
            msg = "No .basalt model specified."
            if candidates:
                msg += " Found:\n  " + "\n  ".join(str(c) for c in candidates[:8])
            ap.error(msg + "\nPass MODEL.basalt or --model FILE.basalt.")

    pins = _parse_pins(a.pin)
    factor_overrides = _parse_kv_pairs(a.factor)
    probe = probe_system(model_path, engine_bin, bench_bin, device_bin, repo_root)
    baseline = match_baseline(probe, community_dir, gpu_mode_filter=str(pins.get("gpu_topology", "")))

    if a.instant_config:
        inst_uc = USE_CASES["single" if a.use_case in ("auto", "all") else a.use_case]
        inst_fit = None if a.no_fit_prune else FitCache(engine_bin, str(Path(model_path).resolve()), probe)
        try:
            build_factor_space(
                probe, baseline, inst_uc,
                min_kv=a.min_kv,
                include_experimental=a.include_experimental,
                allow_lossy=a.allow_lossy,
                max_ctx_cap=a.max_ctx,
                parallel_override=a.parallel or None,
                factor_overrides=factor_overrides,
                pins=pins,
            )
            inst_cfg = recommend_instant_config(
                probe,
                baseline,
                inst_uc,
                max_ctx_cap=a.max_ctx,
                parallel_override=a.parallel or None,
                min_kv=a.min_kv,
                fit_cache=inst_fit,
            )
            inst_cfg = _apply_pins(inst_cfg, pins)
            if inst_fit is not None:
                fv = inst_fit.check(inst_cfg)
                if not fv.ok:
                    raise RuntimeError(f"no fitting config found: {fv.why or 'fit pruner rejected pinned config'}")
        except (ValueError, RuntimeError) as exc:
            if a.json:
                print(json.dumps({"error": str(exc)}))
            else:
                print(f"error: {exc}", file=sys.stderr)
            return 2 if isinstance(exc, ValueError) else 1
        out_p = write_basalt_config(a.instant_config, inst_cfg, str(Path(model_path).resolve()), probe)
        valid = _validate_config(engine_bin, out_p)
        if a.json:
            print(json.dumps({"config_path": str(out_p), "config": inst_cfg, "valid": valid}, indent=2))
        else:
            print(probe_system_summary(probe))
            print(f"\nInstant config written to {out_p}")
            print(f"Start serving with:\n  {engine_bin} serve --config {out_p}")
        return 0 if valid else 1

    do_run = a.run or a.auto
    if not do_run and not a.plan_only and not a.json and sys.stdin.isatty() and sys.stdout.isatty():
        print(probe_system_summary(probe))
        inst_fit = None if a.no_fit_prune else FitCache(engine_bin, str(Path(model_path).resolve()), probe)
        try:
            build_factor_space(
                probe, baseline, USE_CASES["single"],
                min_kv=a.min_kv,
                include_experimental=a.include_experimental,
                allow_lossy=a.allow_lossy,
                max_ctx_cap=a.max_ctx,
                parallel_override=a.parallel or None,
                factor_overrides=factor_overrides,
                pins=pins,
            )
            inst_cfg = recommend_instant_config(probe, baseline, USE_CASES["single"], fit_cache=inst_fit)
            inst_cfg = _apply_pins(inst_cfg, pins)
            if inst_fit is not None:
                fv = inst_fit.check(inst_cfg)
                if not fv.ok:
                    raise RuntimeError(f"no fitting config found: {fv.why or 'fit pruner rejected pinned config'}")
        except (ValueError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2 if isinstance(exc, ValueError) else 1
        print(f"\nInstant recommended serve:\n  {engine_bin} serve {Path(model_path).resolve()} {' '.join(config_to_server_flags(inst_cfg, probe))}")
        print("\nChoose optimization goal:")
        print("  [1] Auto: fastest single-stream + max-context ceiling (default)")
        print("  [2] Max context")
        print("  [3] Multiple agents (concurrent server)")
        print("  [4] All three")
        print("  [5] Save instant config only and exit")
        g = input("Goal [1-5] (Enter = 1): ").strip() or "1"
        if g == "5":
            out_p = write_basalt_config(a.config_out or "basalt_config.json", inst_cfg, str(Path(model_path).resolve()), probe)
            valid = _validate_config(engine_bin, out_p)
            print(f"Saved {out_p}. Start with:\n  {engine_bin} serve --config {out_p}")
            return 0 if valid else 1
        a.use_case = {"1": "auto", "2": "max-context", "3": "agents", "4": "all"}.get(g, "auto")
        d = input("Depth: [1] Quick (default)  [2] Full (Enter = 1): ").strip() or "1"
        if d == "2":
            a.full = True
        else:
            a.quick = True
        do_run = True

    if a.use_case == "auto":
        uc_names = ["single"]
        if a.probe_ceiling is None and not a.no_probe_ceiling:
            a.probe_ceiling = True
    elif a.use_case == "all":
        uc_names = ["single", "max-context", "agents"]
    else:
        uc_names = [a.use_case]

    reps = a.reps if a.reps > 0 else (1 if a.quick else (3 if a.full else 1))
    max_levels = a.levels if a.levels > 0 else (3 if a.quick else None)

    if not do_run:
        uc = USE_CASES[uc_names[0]]
        try:
            factors = build_factor_space(
                probe, baseline, uc,
                min_kv=a.min_kv,
                include_experimental=a.include_experimental,
                allow_lossy=a.allow_lossy,
                max_ctx_cap=a.max_ctx,
                parallel_override=a.parallel or None,
                factor_overrides=factor_overrides,
                pins=pins,
            )
            inst_plan = recommend_instant_config(
                probe, baseline, uc, max_ctx_cap=a.max_ctx, parallel_override=a.parallel or None, min_kv=a.min_kv
            )
            anchor = _build_anchor(factors, pins, baseline, inst_plan, probe, uc, a.max_ctx)
            oa_name, cfgs = select_orthogonal_array(factors, max_levels=max_levels, defaults=anchor)
        except (ValueError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2 if isinstance(exc, ValueError) else 1
        plan_doc = {
            "mode": "plan-only",
            "model": probe.pack.model or probe.pack.arch,
            "quant": probe.pack.quant,
            "valid_modes": probe.valid_modes,
            "baseline_matches": len(baseline.top_matches),
            "expected_decode_tps": baseline.expected_decode_tps,
            "use_case": uc.name,
            "orthogonal_array": oa_name,
            "planned_configs": len(cfgs),
            "anchor": anchor,
            "factors": [{"name": f.name, "levels": f.levels} for f in factors],
        }
        if a.json:
            print(json.dumps(plan_doc, indent=2))
        else:
            print(f"basalt-optimize (plan only, pass --run to execute)")
            src_lbl = f" ({probe.pack.context_source})" if probe.pack.context_source else ""
            prof = probe.profile
            print(f"Hardware profile: vram={prof.vram_tier} ({prof.total_vram_gib:.0f} GiB total, main=GPU{prof.main_gpu}) | ram={prof.ram_tier} ({probe.hardware.ram_total_mib // 1024} GiB) | os={probe.hardware.os_name}")
            print(f"Model: {plan_doc['model']} ({plan_doc['quant']}) | Max context: {resolve_model_max_context(probe, a.max_ctx)}{src_lbl} | Valid modes: {', '.join(probe.valid_modes) or 'single'}")
            print(f"Baseline: {baseline.total_rows_for_model} community rows, expected decode {baseline.expected_decode_tps:.1f} t/s")
            print(f"Use case: {uc.name} | Array: {oa_name} ({len(cfgs)} configs)")
            for f in factors:
                print(f"  {f.name:<20s} {f.levels}")
        return 0

    if a.resume or a.out:
        out_dir = Path(a.resume or a.out)
    else:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", Path(model_path).stem).strip("-")
        out_dir = Path.cwd() / "basalt-optimize-runs" / f"{slug}-{time.strftime('%Y%m%d-%H%M%S')}"
    ledger = TrialLedger(out_dir)
    ledger.save_json("probe.json", probe.to_dict())
    ledger.save_json("baseline.json", baseline.to_dict())

    resolved_model = str(Path(model_path).resolve())
    fit_cache = None if a.no_fit_prune else FitCache(engine_bin, resolved_model, probe)
    all_trials: list[dict[str, Any]] = []
    trials_by_uc: dict[str, list[dict[str, Any]]] = {}
    effects_by_uc: dict[str, list[Any]] = {}
    morris_by_uc: dict[str, list[Any]] = {}
    factors_by_uc: dict[str, list[Factor]] = {}
    ceiling_info = None
    trial_counter = 0

    def execute_cfg(cfg: dict[str, Any], uc: Any, context: dict[str, Any]) -> dict[str, Any]:
        nonlocal trial_counter
        ckey = config_key({"config": cfg, "context": context})
        existing = ledger.get(ckey)
        if existing is not None:
            return existing

        trial_counter += 1
        tid = f"t{trial_counter:03d}"
        if fit_cache is not None:
            fv = fit_cache.check(cfg)
            if not fv.ok:
                rec = {
                    "trial_id": tid,
                    "config_key": ckey,
                    "config": cfg,
                    "use_case": uc.name,
                    "status": "SKIP_PRED",
                    "tg_tps": 0.0,
                    "pp_tps": 0.0,
                    "context": int(cfg.get("max_context") or 8192),
                    "error": fv.why or "fit_pruner rejected",
                }
                ledger.record_result(rec)
                return rec

        ledger.record_pending(tid, ckey, cfg)
        if uc.driver == "server":
            res = run_server_trial(
                engine_bin, resolved_model, cfg, probe, uc,
                parallel=a.parallel or None, reps=reps, timeout_s=a.timeout, min_tgs=a.min_tgs,
            )
        else:
            res = run_bench_trial(
                bench_bin, resolved_model, cfg, probe, uc,
                reps=reps, timeout_s=a.timeout, min_tgs=a.min_tgs,
            )
        rec = {"trial_id": tid, "config_key": ckey, "config": cfg, "use_case": uc.name, **res}
        ledger.record_result(rec)
        print(
            f"[{tid}] {rec['status']} tg={rec.get('tg_tps', 0.0):.1f} pp={rec.get('pp_tps', 0.0):.1f} ctx={rec.get('context', 0)} ({rec.get('elapsed_s', 0)}s)",
            file=sys.stderr if a.json else sys.stdout,
        )
        return rec

    has_targets = any([a.target_tps > 0, a.target_pp_tps > 0, a.target_ctx > 0, a.min_stream_tps > 0])

    for uc_name in uc_names:
        uc = USE_CASES[uc_name]
        metric_key = uc.objective
        try:
            factors = build_factor_space(
                probe, baseline, uc,
                min_kv=a.min_kv,
                include_experimental=a.include_experimental,
                allow_lossy=a.allow_lossy,
                max_ctx_cap=a.max_ctx,
                parallel_override=a.parallel or None,
                factor_overrides=factor_overrides,
                pins=pins,
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        # Anchor baseline trial first (pins > baseline > instant hardware config > flags.toml default > levels[0])
        inst_seed = recommend_instant_config(
            probe, baseline, uc, max_ctx_cap=a.max_ctx, parallel_override=a.parallel or None, min_kv=a.min_kv
        )
        anchor = _build_anchor(factors, pins, baseline, inst_seed, probe, uc, a.max_ctx)
        context = {
            "model": resolved_model,
            "use_case": uc.name,
            "driver": uc.driver,
            "reps": reps,
            "parallel": a.parallel or None,
            "min_tgs": a.min_tgs,
            "timeout": a.timeout,
            "engine_bin": engine_bin,
            "bench_bin": bench_bin,
            "community_dir": community_dir,
            "min_kv": a.min_kv,
            "include_experimental": a.include_experimental,
            "allow_lossy": a.allow_lossy,
            "max_ctx": a.max_ctx,
            "max_levels": max_levels,
            "no_fit_prune": a.no_fit_prune,
            "factor_overrides": factor_overrides,
            "pins": pins,
        }
        uc_trials: list[dict[str, Any]] = []
        uc_effects: list[Any] = []
        uc_morris: list[Any] = []
        anchor_res = execute_cfg(anchor, uc, context)
        uc_trials.append(anchor_res)
        all_trials.append(anchor_res)

        if has_targets and not a.exhaustive and meets_targets(
            anchor_res, target_tps=a.target_tps, target_pp_tps=a.target_pp_tps,
            target_ctx=a.target_ctx, min_stream_tps=a.min_stream_tps,
        ):
            print("Target met by baseline anchor config; stopping early.", file=sys.stderr if a.json else sys.stdout)
            trials_by_uc[uc.name] = uc_trials
            effects_by_uc[uc.name] = uc_effects
            morris_by_uc[uc.name] = uc_morris
            factors_by_uc[uc.name] = factors
            continue

        # Optional Morris screening
        if a.screen and len(factors) > 2:
            trajs, m_cfgs = generate_morris_design(factors, trajectories=3)
            by_sig: dict[str, dict[str, Any]] = {}
            for mc in m_cfgs:
                if a.max_runs > 0 and trial_counter >= a.max_runs:
                    break
                r = execute_cfg(mc, uc, context)
                uc_trials.append(r)
                all_trials.append(r)
                by_sig[str(sorted(mc.items()))] = r
            uc_morris = analyze_morris(factors, trajs, by_sig, metric_key=metric_key)
            if uc_morris:
                by_mu = {m.factor: m for m in uc_morris}
                inert = {m.factor for m in uc_morris if m.n_effects > 0 and m.mu_star == 0.0}
                if inert:
                    factors = [
                        Factor(
                            f.name,
                            [anchor.get(f.name, f.levels[0])] if f.name in inert else f.levels,
                            f.footprint_relevant,
                            f.description,
                            f.lossy,
                        )
                        for f in factors
                    ]
                factors.sort(key=lambda f: -(by_mu[f.name].mu_star if f.name in by_mu else 0.0))

        # Taguchi OA + iterative refinement
        cur_factors = factors
        for _ in range(max(1, a.iterate)):
            _, cfgs = select_orthogonal_array(cur_factors, max_levels=max_levels, defaults=anchor)
            for c in cfgs:
                if a.max_runs > 0 and trial_counter >= a.max_runs:
                    break
                r = execute_cfg(c, uc, context)
                uc_trials.append(r)
                all_trials.append(r)
                if has_targets and not a.exhaustive and meets_targets(
                    r, target_tps=a.target_tps, target_pp_tps=a.target_pp_tps,
                    target_ctx=a.target_ctx, min_stream_tps=a.min_stream_tps,
                ):
                    break
            uc_effects, predicted = taguchi_main_effects(cur_factors, uc_trials, metric_key=metric_key)
            oob = detect_out_of_bounds(cur_factors, uc_trials)
            if a.confirm or a.full:
                confirm_res = execute_cfg(predicted, uc, context)
                uc_trials.append(confirm_res)
                all_trials.append(confirm_res)
            cur_factors = narrow_factors(cur_factors, uc_effects, oob)

        do_ceil = a.probe_ceiling if a.probe_ceiling is not None else (uc.probe_ceiling and not a.no_probe_ceiling)
        if do_ceil:
            picks = select_picks(uc_trials, metric_key=metric_key)
            if picks.get("max_context"):
                ceiling_info = probe_context_ceiling(
                    bench_bin, resolved_model,
                    picks["max_context"]["config"], probe, uc, max_ctx_cap=a.max_ctx, timeout_s=a.timeout,
                )
                if ceiling_info and float(ceiling_info.get("tg_tps", 0) or 0) <= 0:
                    ceiling_info["tg_tps"] = float(picks["max_context"].get("tg_tps", 0) or 0)

        trials_by_uc[uc.name] = uc_trials
        effects_by_uc[uc.name] = uc_effects
        morris_by_uc[uc.name] = uc_morris
        factors_by_uc[uc.name] = cur_factors

    uc_final = USE_CASES[uc_names[-1]]
    final_trials = trials_by_uc.get(uc_final.name, [])
    final_factors = factors_by_uc.get(uc_final.name, [])
    effects_last = effects_by_uc.get(uc_final.name, [])
    morris_last = morris_by_uc.get(uc_final.name, [])
    oob_final = detect_out_of_bounds(final_factors, final_trials)
    report_txt = format_terminal_report(
        probe, baseline, final_trials, effects_last, morris_last, oob_final,
        engine_bin=engine_bin, model_path=resolved_model,
        metric_key=uc_final.objective, ceiling_info=ceiling_info,
    )
    ledger.save_json(
        "summary.json",
        {"trials": all_trials, "use_cases": {name: trials_by_uc[name] for name in uc_names if name in trials_by_uc}, "ceiling": ceiling_info},
    )

    html_path = Path(a.html) if a.html else (out_dir / "report.html")
    write_html_report(html_path, probe, baseline, final_trials, effects_last, metric_key=uc_final.objective)

    picks = select_picks(final_trials, metric_key=uc_final.objective)
    best = picks.get("balanced") or picks.get("fastest")
    mc_pick = picks.get("max_context")
    if best and mc_pick and float(mc_pick.get(uc_final.objective, 0) or 0) >= float(best.get(uc_final.objective, 0) or 0) * 0.97:
        best = mc_pick
    cfg_path: Path | None = None
    if best:
        cfg_path = write_basalt_config(a.config_out or (out_dir / "basalt_config.json"), best["config"], str(Path(model_path).resolve()), probe)
        _validate_config(engine_bin, cfg_path)

    if a.json:
        print(json.dumps({"trials": all_trials, "ceiling": ceiling_info, "config_path": str(cfg_path) if cfg_path else None, "html_path": str(html_path)}, indent=2))
    else:
        print(report_txt)
        if cfg_path:
            print(f"Saved config: {cfg_path}")
            print(f"Saved report: {html_path}")
            print(f"Start serving with:\n  {engine_bin} serve --config {cfg_path}")
    return 0
