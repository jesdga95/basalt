"""Terminal, JSON, basalt_config.json, and self-contained HTML reporting for basalt-optimize."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .baselines import BaselineSummary, compare_to_baseline
from .doe import MainEffect, MorrisEffect, pareto_frontier
from .factors import config_to_basalt_config, config_to_server_flags
from .probe import ProbeResult


def _serve_cmd(engine_bin: str, model_path: str, cfg: dict[str, Any], probe: ProbeResult) -> str:
    flags = config_to_server_flags(cfg, probe)
    return " ".join([engine_bin, "serve", model_path, *flags])


def select_picks(
    trials: list[dict[str, Any]],
    metric_key: str = "tg_tps",
    balanced_ctx_floor: int = 8192,
) -> dict[str, dict[str, Any] | None]:
    ok = [t for t in trials if t.get("status") == "OK" and float(t.get(metric_key, 0) or 0) > 0]
    if not ok:
        return {"fastest": None, "balanced": None, "max_context": None}

    fastest = max(ok, key=lambda t: float(t.get(metric_key, 0) or 0))
    bal_pool = [t for t in ok if int(t.get("context", 0) or 0) >= balanced_ctx_floor]
    balanced = max(bal_pool, key=lambda t: float(t.get(metric_key, 0) or 0)) if bal_pool else fastest
    max_ctx = max(ok, key=lambda t: (int(t.get("context", 0) or 0), float(t.get(metric_key, 0) or 0)))
    return {"fastest": fastest, "balanced": balanced, "max_context": max_ctx}


def format_terminal_report(
    probe: ProbeResult,
    baseline: BaselineSummary,
    trials: list[dict[str, Any]],
    effects: list[MainEffect],
    morris: list[MorrisEffect],
    oob: dict[str, list[Any]],
    *,
    engine_bin: str,
    model_path: str,
    metric_key: str = "tg_tps",
    ceiling_info: dict[str, Any] | None = None,
) -> str:
    lines: list[str] = []
    hw = probe.hardware
    gpu_str = ", ".join(f"GPU{g.index} {g.name} ({g.vram_mib // 1024} GiB)" for g in hw.gpus)
    lines.append(f"=== basalt-optimize: {probe.pack.model or probe.pack.arch} ({probe.pack.quant or 'unknown'}) ===")
    max_ctx_lbl = f"{probe.pack.context_length} ({probe.pack.context_source})" if probe.pack.context_length else "unknown"
    prof = probe.profile
    lines.append(
        f"Hardware: {hw.cpu_name} ({hw.cpu_cores} cores) | RAM {hw.ram_total_mib // 1024} GiB ({hw.ram_gbps:.1f} GB/s, {prof.ram_tier}) | "
        f"{gpu_str} (vram={prof.vram_tier}, main=GPU{prof.main_gpu}) | max_ctx={max_ctx_lbl}"
    )

    if baseline.top_matches:
        b0 = baseline.top_matches[0]
        lines.append(
            f"Community baseline ({baseline.total_rows_for_model} rows, nearest {b0.similarity:.0f}%): "
            f"{b0.submitter} on {b0.gpu_summary} ({b0.quant}, {b0.kv}) -> "
            f"decode {b0.decode_tps:.1f} t/s, pp16k {b0.prefill_16k_tps:.1f} t/s"
        )
    else:
        lines.append("Community baseline: no matching rows found for this model.")

    ok_count = sum(1 for t in trials if t.get("status") == "OK")
    lines.append(f"\nRESULTS: {ok_count}/{len(trials)} configs succeeded")

    picks = select_picks(trials, metric_key=metric_key)
    for label, key in (("FASTEST", "fastest"), ("BALANCED", "balanced"), ("MAX CONTEXT", "max_context")):
        t = picks.get(key)
        if not t:
            continue
        cfg = t.get("config") or {}
        tg = float(t.get("tg_tps", 0) or 0)
        pp = float(t.get("pp_tps", 0) or 0)
        ctx = int(t.get("context", 0) or 0)
        cmp_b = compare_to_baseline(tg, pp, baseline) if metric_key != "agg_tps" else {"tg_pct": None, "pp_pct": None, "warnings": []}
        pct_str = f"  ({cmp_b['tg_pct']:.0f}% of baseline)" if cmp_b["tg_pct"] is not None else ""
        if metric_key == "agg_tps" and baseline.expected_decode_tps > 0:
            pct_str = f"  (single-stream ref: {baseline.expected_decode_tps:.1f} t/s)"
        extra = f"  agg={t['agg_tps']:.1f} t/s  min_stream={t['min_stream_tps']:.1f} t/s" if "agg_tps" in t else ""
        lines.append(f"\n### {label}")
        lines.append(f"  tg={tg:.1f} t/s  pp={pp:.1f} t/s  ctx={ctx}{extra}{pct_str}")
        lines.append(f"  config: {json.dumps(cfg, sort_keys=True)}")
        lines.append(f"  serve:  {_serve_cmd(engine_bin, model_path, cfg, probe)}")
        for w in cmp_b["warnings"]:
            lines.append(f"  warning: {w}")

    if ceiling_info and ceiling_info.get("ceiling_ctx"):
        tag = " (model max)" if ceiling_info.get("at_model_max") else ""
        lines.append("\n### PROBED CONTEXT CEILING")
        lines.append(
            f"  ceiling={ceiling_info['ceiling_ctx']} tokens{tag}  "
            f"recommended={ceiling_info['recommended_ctx']} tokens  "
            f"spot_tg={ceiling_info.get('tg_tps', 0.0):.1f} t/s"
        )
        if ceiling_info.get("config"):
            lines.append(f"  serve:  {_serve_cmd(engine_bin, model_path, ceiling_info['config'], probe)}")

    frontier = pareto_frontier(trials, x_key="context", y_key=metric_key)
    if frontier:
        lines.append("\n### Pareto frontier (context vs throughput)")
        for t in frontier:
            lines.append(f"  ctx={int(t.get('context', 0)):>7d}  {metric_key}={float(t.get(metric_key, 0)):>6.1f} t/s  kv={t.get('config', {}).get('kv', '-')}")

    if morris:
        lines.append("\n### Morris screening (mu* / sigma)")
        for m in morris:
            lines.append(f"  {m.factor:<20s} mu*={m.mu_star:>7.2f}  mu={m.mu:>7.2f}  sigma={m.sigma:>7.2f}")

    if effects:
        lines.append("\n### Taguchi main effects (delta)")
        for e in effects:
            lines.append(f"  {e.factor:<20s} delta={e.delta:>7.2f}  best={e.best_level}")

    if oob:
        lines.append("\n### OUT OF BOUNDS levels")
        for fname, lvls in oob.items():
            lines.append(f"  {fname}: {', '.join(str(x) for x in lvls)}")

    return "\n".join(lines) + "\n"


def write_html_report(
    out_path: str | Path,
    probe: ProbeResult,
    baseline: BaselineSummary,
    trials: list[dict[str, Any]],
    effects: list[MainEffect],
    *,
    metric_key: str = "tg_tps",
) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    frontier = pareto_frontier(trials, x_key="context", y_key=metric_key)
    max_delta = max((e.delta for e in effects), default=1.0) or 1.0

    effect_bars = []
    for i, e in enumerate(effects[:12]):
        w = max(2, int(280 * (e.delta / max_delta)))
        y = 10 + i * 24
        effect_bars.append(
            f'<text x="4" y="{y + 14}" fill="#e2e8f0" font-size="12">{html.escape(e.factor)}</text>'
            f'<rect x="150" y="{y + 2}" width="{w}" height="16" rx="3" fill="#38bdf8"/>'
            f'<text x="{156 + w}" y="{y + 14}" fill="#94a3b8" font-size="11">{e.delta:.2f} (best: {html.escape(str(e.best_level))})</text>'
        )
    svg_h = max(40, 20 + len(effect_bars) * 24)
    effects_svg = f'<svg width="560" height="{svg_h}" xmlns="http://www.w3.org/2000/svg">{"".join(effect_bars)}</svg>'

    rows_html = []
    for t in trials:
        cfg = html.escape(json.dumps(t.get("config") or {}, sort_keys=True))
        rows_html.append(
            f"<tr><td>{html.escape(str(t.get('trial_id', '')))}</td>"
            f"<td>{html.escape(str(t.get('status', '')))}</td>"
            f"<td>{float(t.get('tg_tps', 0) or 0):.1f}</td>"
            f"<td>{float(t.get('agg_tps', 0) or 0):.1f}</td>"
            f"<td>{float(t.get('pp_tps', 0) or 0):.1f}</td>"
            f"<td>{int(t.get('context', 0) or 0)}</td>"
            f"<td><code>{cfg}</code></td></tr>"
        )

    pareto_rows = "".join(
        f"<li>ctx={int(t.get('context', 0))} | {metric_key}={float(t.get(metric_key, 0)):.1f} t/s | kv={html.escape(str((t.get('config') or {}).get('kv', '-')))}</li>"
        for t in frontier
    )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>basalt-optimize report: {html.escape(probe.pack.model or probe.pack.arch)}</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }}
h1, h2 {{ color: #38bdf8; }}
table {{ border-collapse: collapse; width: 100%; margin-top: 12px; font-size: 13px; }}
th, td {{ border: 1px solid #334155; padding: 6px 8px; text-align: left; }}
th {{ background: #1e293b; }}
code {{ color: #a5f3fc; }}
</style>
</head>
<body>
<h1>basalt-optimize: {html.escape(probe.pack.model or probe.pack.arch)} ({html.escape(probe.pack.quant)})</h1>
<p>CPU: {html.escape(probe.hardware.cpu_name)} | RAM: {probe.hardware.ram_total_mib // 1024} GiB ({probe.hardware.ram_gbps:.1f} GB/s) | Baseline rows: {baseline.total_rows_for_model}</p>
<h2>Pareto Frontier</h2>
<ul>{pareto_rows or "<li>No passing trials</li>"}</ul>
<h2>Taguchi Main Effects</h2>
{effects_svg}
<h2>All Trials ({len(trials)})</h2>
<table>
<thead><tr><th>Trial</th><th>Status</th><th>tg t/s</th><th>agg t/s</th><th>pp t/s</th><th>Context</th><th>Config</th></tr></thead>
<tbody>{"".join(rows_html)}</tbody>
</table>
</body>
</html>
"""
    p.write_text(doc, encoding="utf-8")
    return p


def write_basalt_config(
    out_path: str | Path,
    cfg: dict[str, Any],
    model_path: str,
    probe: ProbeResult,
) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = config_to_basalt_config(cfg, model_path, probe)
    p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return p
