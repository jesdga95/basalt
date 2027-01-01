#!/usr/bin/env python3
"""Stage 1 Part A: Official LiveCodeBench v6 evaluator (spawn + max_tasks_per_child=1)."""
from __future__ import annotations

import multiprocessing

multiprocessing.set_start_method("spawn", force=True)

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _eval_one(args: tuple[dict, str, int]) -> dict:
    row, code, timeout = args
    qid = row["question_id"]
    if not code or not code.strip():
        return {
            "question_id": qid,
            "passed": False,
            "tests_total": 0,
            "tests_passed": 0,
            "error": "no_code_extracted",
        }
    if SCRIPT_DIR not in sys.path:
        sys.path.insert(0, SCRIPT_DIR)
    from stage1_common import init_lcb_imports

    CodeGenerationProblem, _, _, _, _ = init_lcb_imports()
    from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness

    try:
        problem = CodeGenerationProblem(**row)
        res, _meta = check_correctness(problem.get_evaluation_sample(), code, timeout, debug=False)
        ok = [bool(r and int(r) > 0) for r in res]
        return {
            "question_id": qid,
            "passed": bool(ok) and all(ok),
            "tests_total": len(ok),
            "tests_passed": sum(ok),
            "error": None,
        }
    except Exception as e:
        return {
            "question_id": qid,
            "passed": False,
            "tests_total": 0,
            "tests_passed": 0,
            "error": f"{type(e).__name__}: {e}",
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--slice", default=os.path.join(SCRIPT_DIR, "lcb_v6_72.jsonl"))
    ap.add_argument("--samples", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--timeout", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    res_dir = os.path.join(SCRIPT_DIR, "results")
    samples_path = a.samples or os.path.join(res_dir, f"lcb_{a.label}.jsonl")
    out_path = a.out or os.path.join(res_dir, f"lcb_{a.label}_eval.json")

    rows = {}
    order = []
    with open(a.slice, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[r["question_id"]] = r
            order.append(r["question_id"])

    samples = {}
    with open(samples_path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            samples[d["question_id"]] = d

    ids = [q for q in order if q in samples]
    missing = [q for q in order if q not in samples]
    if missing:
        print(f"[EVAL {a.label}] WARNING missing {len(missing)} tasks: {missing[:5]}", flush=True)

    inputs = [(rows[q], samples[q].get("solution") or "", a.timeout) for q in ids]
    print(f"[EVAL {a.label}] Evaluating {len(inputs)} tasks (timeout={a.timeout}s, workers={a.workers})...", flush=True)

    results: dict[str, dict] = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as pool:
        futs = {pool.submit(_eval_one, inp): inp[0]["question_id"] for inp in inputs}
        done_n = 0
        for f in as_completed(futs):
            r = f.result()
            results[r["question_id"]] = r
            done_n += 1
            if done_n % 12 == 0 or done_n == len(inputs):
                cur_pass = sum(1 for x in results.values() if x["passed"])
                print(
                    f"  [{done_n:2d}/{len(inputs)}] running pass={cur_pass}/{done_n} ({100*cur_pass/done_n:.1f}%) "
                    f"elapsed={time.perf_counter()-t0:.0f}s",
                    flush=True,
                )

    n_pass = sum(1 for q in ids if results[q]["passed"])
    by_diff = defaultdict(lambda: [0, 0])
    by_plat = defaultdict(lambda: [0, 0])
    for q in ids:
        p = 1 if results[q]["passed"] else 0
        by_diff[rows[q]["difficulty"]][0] += p
        by_diff[rows[q]["difficulty"]][1] += 1
        by_plat[rows[q]["platform"]][0] += p
        by_plat[rows[q]["platform"]][1] += 1

    summary = {
        "label": a.label,
        "n": len(ids),
        "passed": n_pass,
        "pass_at_1": n_pass / len(ids) if ids else 0.0,
        "by_difficulty": {k: {"passed": v[0], "n": v[1], "rate": v[0] / v[1]} for k, v in sorted(by_diff.items())},
        "by_platform": {k: {"passed": v[0], "n": v[1], "rate": v[0] / v[1]} for k, v in sorted(by_plat.items())},
        "eval_wall_s": round(time.perf_counter() - t0, 2),
        "detail": {q: results[q] for q in ids},
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(
        f"[EVAL {a.label}] DONE: {n_pass}/{len(ids)} = {100*summary['pass_at_1']:.1f}% "
        f"| easy={by_diff['easy'][0]}/{by_diff['easy'][1]} "
        f"med={by_diff['medium'][0]}/{by_diff['medium'][1]} "
        f"hard={by_diff['hard'][0]}/{by_diff['hard'][1]} -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
