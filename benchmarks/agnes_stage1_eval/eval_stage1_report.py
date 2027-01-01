#!/usr/bin/env python3
"""Stage 1 Paired Statistical Analysis & Report Generator (Agnes vs Qwen4)."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from stage1_common import exact_mcnemar_test  # noqa: E402


def _load_jsonl_by(path: str, key: str) -> dict[str, dict]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out[d[key]] = d
    return out


def _fmt_pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def _fmt_ci(ci: tuple[float, float]) -> str:
    return f"[{100.0 * ci[0]:.1f}%, {100.0 * ci[1]:.1f}%]"


def _med(vals: list[float]) -> float:
    return statistics.median(vals) if vals else 0.0


def _mean(vals: list[float]) -> float:
    return statistics.mean(vals) if vals else 0.0


def _telemetry(records: list[dict], pass_map: dict[str, bool], key: str, is_agentic: bool = False) -> dict:
    n = len(records)
    if n == 0:
        return {}
    toks = [r["completion_tokens"] for r in records]
    walls = [r["wall_s"] for r in records]
    tps = [r["tps"] for r in records if r["tps"] > 0]
    rchars = [r["reasoning_chars"] for r in records]
    pass_walls = [r["wall_s"] for r in records if pass_map.get(r[key], False)]
    pass_toks = [r["completion_tokens"] for r in records if pass_map.get(r[key], False)]
    if is_agentic:
        len_rate = sum(1 for r in records if r.get("length_hits", 0) > 0) / n
        loop_rate = sum(1 for r in records if r.get("loop_any", False)) / n
        turns_all = [r["turns"] for r in records]
        turns_pass = [r["turns"] for r in records if pass_map.get(r[key], False)]
        tc_total = sum(r["tool_calls"] for r in records)
        tc_err = sum(r["tool_errors"] for r in records)
        tc_mal = sum(r["malformed_calls"] for r in records)
        vis_only = sum(1 for r in records if r.get("passed_visible") and not r.get("passed"))
    else:
        len_rate = sum(1 for r in records if r.get("finish_reason") == "length") / n
        loop_rate = sum(1 for r in records if r.get("loop_any", False)) / n
        turns_all = []
        turns_pass = []
        tc_total = tc_err = tc_mal = vis_only = 0
    return {
        "n": n,
        "median_tokens": round(_med(toks), 1),
        "mean_tokens": round(_mean(toks), 1),
        "median_pass_tokens": round(_med(pass_toks), 1),
        "median_reasoning_chars": round(_med(rchars), 1),
        "median_wall_s": round(_med(walls), 2),
        "mean_wall_s": round(_mean(walls), 2),
        "total_wall_s": round(sum(walls), 1),
        "median_pass_wall_s": round(_med(pass_walls), 2),
        "median_tps": round(_med(tps), 1),
        "length_cap_rate": round(len_rate, 4),
        "loop_rate": round(loop_rate, 4),
        "mean_turns": round(_mean(turns_all), 2) if turns_all else None,
        "mean_pass_turns": round(_mean(turns_pass), 2) if turns_pass else None,
        "tool_calls": tc_total,
        "tool_errors": tc_err,
        "malformed_calls": tc_mal,
        "visible_only_hidden_fail": vis_only,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=os.path.join(SCRIPT_DIR, "results"))
    ap.add_argument("--a", default="agnes_nvfp4")
    ap.add_argument("--b", default="qwen4_nvfp4")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()

    rdir = args.results_dir
    out_json = args.out_json or os.path.join(rdir, "stage1_paired_report.json")
    out_md = args.out_md or os.path.join(rdir, "stage1_paired_report.md")

    # Load Part A (LCB)
    lcb_a_gen = _load_jsonl_by(os.path.join(rdir, f"lcb_{args.a}.jsonl"), "question_id")
    lcb_b_gen = _load_jsonl_by(os.path.join(rdir, f"lcb_{args.b}.jsonl"), "question_id")
    lcb_a_ev = json.load(open(os.path.join(rdir, f"lcb_{args.a}_eval.json"), encoding="utf-8"))
    lcb_b_ev = json.load(open(os.path.join(rdir, f"lcb_{args.b}_eval.json"), encoding="utf-8"))

    lcb_ids = [q for q in lcb_a_ev["detail"] if q in lcb_b_ev["detail"]]
    lcb_pairs = [(bool(lcb_a_ev["detail"][q]["passed"]), bool(lcb_b_ev["detail"][q]["passed"])) for q in lcb_ids]
    lcb_stats = exact_mcnemar_test(lcb_pairs)

    lcb_by_diff = {}
    for d in ("easy", "medium", "hard"):
        sub = [q for q in lcb_ids if lcb_a_gen[q]["difficulty"] == d]
        lcb_by_diff[d] = exact_mcnemar_test(
            [(bool(lcb_a_ev["detail"][q]["passed"]), bool(lcb_b_ev["detail"][q]["passed"])) for q in sub]
        )

    lcb_by_plat = {}
    for p in ("atcoder", "leetcode"):
        sub = [q for q in lcb_ids if lcb_a_gen[q]["platform"] == p]
        lcb_by_plat[p] = exact_mcnemar_test(
            [(bool(lcb_a_ev["detail"][q]["passed"]), bool(lcb_b_ev["detail"][q]["passed"])) for q in sub]
        )

    # Load Part B (Agentic)
    ag_a = _load_jsonl_by(os.path.join(rdir, f"agentic_{args.a}.jsonl"), "task_id")
    ag_b = _load_jsonl_by(os.path.join(rdir, f"agentic_{args.b}.jsonl"), "task_id")
    ag_ids = [t for t in ag_a if t in ag_b]
    ag_pairs = [(bool(ag_a[t]["passed"]), bool(ag_b[t]["passed"])) for t in ag_ids]
    ag_stats = exact_mcnemar_test(ag_pairs)

    ag_by_dom = {}
    for dom in ("python", "cpp20", "sql", "ops"):
        sub = [t for t in ag_ids if ag_a[t]["domain"] == dom]
        ag_by_dom[dom] = exact_mcnemar_test([(bool(ag_a[t]["passed"]), bool(ag_b[t]["passed"])) for t in sub])

    # Combined N = 92 paired test
    combined_stats = exact_mcnemar_test(lcb_pairs + ag_pairs)

    lcb_pass_a = {q: bool(lcb_a_ev["detail"][q]["passed"]) for q in lcb_ids}
    lcb_pass_b = {q: bool(lcb_b_ev["detail"][q]["passed"]) for q in lcb_ids}
    ag_pass_a = {t: bool(ag_a[t]["passed"]) for t in ag_ids}
    ag_pass_b = {t: bool(ag_b[t]["passed"]) for t in ag_ids}

    tel = {
        "lcb_a": _telemetry([lcb_a_gen[q] for q in lcb_ids], lcb_pass_a, "question_id", False),
        "lcb_b": _telemetry([lcb_b_gen[q] for q in lcb_ids], lcb_pass_b, "question_id", False),
        "agentic_a": _telemetry([ag_a[t] for t in ag_ids], ag_pass_a, "task_id", True),
        "agentic_b": _telemetry([ag_b[t] for t in ag_ids], ag_pass_b, "task_id", True),
    }

    # Discordant case lists for forensic inspection
    lcb_a_only = [q for q in lcb_ids if lcb_pass_a[q] and not lcb_pass_b[q]]
    lcb_b_only = [q for q in lcb_ids if not lcb_pass_a[q] and lcb_pass_b[q]]
    ag_a_only = [t for t in ag_ids if ag_pass_a[t] and not ag_pass_b[t]]
    ag_b_only = [t for t in ag_ids if not ag_pass_a[t] and ag_pass_b[t]]

    report = {
        "model_a": args.a,
        "model_b": args.b,
        "combined": combined_stats,
        "lcb": {"overall": lcb_stats, "by_difficulty": lcb_by_diff, "by_platform": lcb_by_plat},
        "agentic": {"overall": ag_stats, "by_domain": ag_by_dom},
        "telemetry": tel,
        "discordant": {
            "lcb_a_only": lcb_a_only,
            "lcb_b_only": lcb_b_only,
            "agentic_a_only": ag_a_only,
            "agentic_b_only": ag_b_only,
        },
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    def row_md(name: str, st: dict) -> str:
        return (
            f"| {name} | {st['n']} | "
            f"**{st['a_pass']}/{st['n']}** ({_fmt_pct(st['a_rate'])}) | "
            f"**{st['b_pass']}/{st['n']}** ({_fmt_pct(st['b_rate'])}) | "
            f"{st['delta']*100:+.1f} pp {_fmt_ci(st['delta_boot_95'])} | "
            f"{st['a_only']} vs {st['b_only']} | {st['mcnemar_exact_p']:.4f} |"
        )

    lines = [
        f"# Stage 1 Paired Coding Evaluation: `{args.a}` vs. `{args.b}`",
        "",
        "## 1. Headline Paired Results (Exact Two-Sided McNemar Test)",
        "",
        f"| Suite / Slice | N | {args.a} Pass | {args.b} Pass | Δ (A − B, 95% Boot CI) | Discordant (A-only vs B-only) | McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|",
        row_md("**Combined (LCB + Agentic)**", combined_stats),
        row_md("**Part A: LiveCodeBench v6**", lcb_stats),
        row_md("  ↳ LCB Easy", lcb_by_diff["easy"]),
        row_md("  ↳ LCB Medium", lcb_by_diff["medium"]),
        row_md("  ↳ LCB Hard", lcb_by_diff["hard"]),
        row_md("  ↳ LCB AtCoder", lcb_by_plat["atcoder"]),
        row_md("  ↳ LCB LeetCode", lcb_by_plat["leetcode"]),
        row_md("**Part B: Agentic Repo Suite**", ag_stats),
        row_md("  ↳ Python (8)", ag_by_dom["python"]),
        row_md("  ↳ C++20 (6)", ag_by_dom["cpp20"]),
        row_md("  ↳ SQL/SQLite (3)", ag_by_dom["sql"]),
        row_md("  ↳ Ops/CLI (3)", ag_by_dom["ops"]),
        "",
        "## 2. Thinking Hygiene, Loop Rate & Efficiency Telemetry",
        "",
        f"| Metric | LCB {args.a} | LCB {args.b} | Agentic {args.a} | Agentic {args.b} |",
        "|---|---:|---:|---:|---:|",
        f"| Median Completion Tokens | {tel['lcb_a']['median_tokens']} | {tel['lcb_b']['median_tokens']} | {tel['agentic_a']['median_tokens']} | {tel['agentic_b']['median_tokens']} |",
        f"| Mean Completion Tokens | {tel['lcb_a']['mean_tokens']} | {tel['lcb_b']['mean_tokens']} | {tel['agentic_a']['mean_tokens']} | {tel['agentic_b']['mean_tokens']} |",
        f"| Median Pass Tokens | {tel['lcb_a']['median_pass_tokens']} | {tel['lcb_b']['median_pass_tokens']} | {tel['agentic_a']['median_pass_tokens']} | {tel['agentic_b']['median_pass_tokens']} |",
        f"| Median Wall Time (s) | {tel['lcb_a']['median_wall_s']} | {tel['lcb_b']['median_wall_s']} | {tel['agentic_a']['median_wall_s']} | {tel['agentic_b']['median_wall_s']} |",
        f"| Median Wall Time to PASS (s) | {tel['lcb_a']['median_pass_wall_s']} | {tel['lcb_b']['median_pass_wall_s']} | {tel['agentic_a']['median_pass_wall_s']} | {tel['agentic_b']['median_pass_wall_s']} |",
        f"| Median Speed (tok/s) | {tel['lcb_a']['median_tps']} | {tel['lcb_b']['median_tps']} | {tel['agentic_a']['median_tps']} | {tel['agentic_b']['median_tps']} |",
        f"| `finish=length` Rate | {_fmt_pct(tel['lcb_a']['length_cap_rate'])} | {_fmt_pct(tel['lcb_b']['length_cap_rate'])} | {_fmt_pct(tel['agentic_a']['length_cap_rate'])} | {_fmt_pct(tel['agentic_b']['length_cap_rate'])} |",
        f"| Repetition Loop Rate | {_fmt_pct(tel['lcb_a']['loop_rate'])} | {_fmt_pct(tel['lcb_b']['loop_rate'])} | {_fmt_pct(tel['agentic_a']['loop_rate'])} | {_fmt_pct(tel['agentic_b']['loop_rate'])} |",
        f"| Agentic Mean Turns (All / Pass) | — | — | {tel['agentic_a']['mean_turns']} / {tel['agentic_a']['mean_pass_turns']} | {tel['agentic_b']['mean_turns']} / {tel['agentic_b']['mean_pass_turns']} |",
        f"| Agentic Tool Calls (Total / Err / Malformed) | — | — | {tel['agentic_a']['tool_calls']} / {tel['agentic_a']['tool_errors']} / {tel['agentic_a']['malformed_calls']} | {tel['agentic_b']['tool_calls']} / {tel['agentic_b']['tool_errors']} / {tel['agentic_b']['malformed_calls']} |",
        f"| Agentic Visible-Pass / Hidden-Fail | — | — | {tel['agentic_a']['visible_only_hidden_fail']} | {tel['agentic_b']['visible_only_hidden_fail']} |",
        "",
        "## 3. Agentic Task-by-Task Breakdown",
        "",
        f"| Task | Domain | {args.a} | {args.b} |",
        "|---|---|---|---|",
    ]
    for tid in ag_ids:
        ra, rb = ag_a[tid], ag_b[tid]
        sa = f"{'PASS' if ra['passed'] else ('VIS' if ra['passed_visible'] else 'FAIL')} ({ra['turns']}t, {ra['completion_tokens']}tok, {ra['wall_s']:.0f}s)"
        sb = f"{'PASS' if rb['passed'] else ('VIS' if rb['passed_visible'] else 'FAIL')} ({rb['turns']}t, {rb['completion_tokens']}tok, {rb['wall_s']:.0f}s)"
        lines.append(f"| `{tid}` | {ra['domain']} | {sa} | {sb} |")

    lines += [
        "",
        "## 4. Discordant Cases",
        f"- **LCB {args.a}-only wins ({len(lcb_a_only)}):** {', '.join(lcb_a_only) or '(none)'}",
        f"- **LCB {args.b}-only wins ({len(lcb_b_only)}):** {', '.join(lcb_b_only) or '(none)'}",
        f"- **Agentic {args.a}-only wins ({len(ag_a_only)}):** {', '.join(ag_a_only) or '(none)'}",
        f"- **Agentic {args.b}-only wins ({len(ag_b_only)}):** {', '.join(ag_b_only) or '(none)'}",
    ]

    md = "\n".join(lines) + "\n"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md)
    print(md, flush=True)


if __name__ == "__main__":
    main()
