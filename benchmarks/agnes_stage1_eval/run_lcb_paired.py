#!/usr/bin/env python3
"""Stage 1 Part A: Concurrent paired LiveCodeBench v6 generator."""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from stage1_common import (  # noqa: E402
    chat_completion,
    detect_loop,
    fetch_model_id,
    init_lcb_imports,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18085")
    ap.add_argument("--label", required=True)
    ap.add_argument("--slice", default=os.path.join(SCRIPT_DIR, "lcb_v6_72.jsonl"))
    ap.add_argument("--out-dir", default=os.path.join(SCRIPT_DIR, "results"))
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=42000)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    out_jsonl = os.path.join(a.out_dir, f"lcb_{a.label}.jsonl")

    (
        CodeGenerationProblem,
        SYSTEM_MESSAGE_GENERIC,
        get_generic_question_template_answer,
        extract_code,
        LMStyle,
    ) = init_lcb_imports()

    raw_rows = [json.loads(line) for line in open(a.slice, encoding="utf-8")]
    if a.limit:
        raw_rows = raw_rows[: a.limit]
    problems = [CodeGenerationProblem(**r) for r in raw_rows]

    done_ids: set[str] = set()
    if os.path.exists(out_jsonl):
        with open(out_jsonl, encoding="utf-8") as f:
            for line in f:
                try:
                    done_ids.add(json.loads(line)["question_id"])
                except Exception:
                    pass
        if done_ids:
            print(f"[LCB {a.label}] Resume: {len(done_ids)}/{len(problems)} already done", flush=True)

    model_id = fetch_model_id(a.base)
    print(
        f"[LCB {a.label}] model={model_id} tasks={len(problems)} todo={len(problems)-len(done_ids)} "
        f"max_tokens={a.max_tokens} T={a.temperature} top_p={a.top_p} top_k={a.top_k} "
        f"concurrency={a.concurrency}",
        flush=True,
    )

    write_lock = threading.Lock()
    progress = {"done": len(done_ids)}
    t_start = time.perf_counter()

    def run_one(idx: int, prob) -> dict:
        qid = prob.question_id
        user_prompt = get_generic_question_template_answer(prob)
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": SYSTEM_MESSAGE_GENERIC},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": a.max_tokens,
            "temperature": a.temperature,
            "top_p": a.top_p,
            "top_k": a.top_k,
            "seed": a.seed_base + idx,
        }
        try:
            resp, wall_s = chat_completion(a.base, payload, timeout_s=900, retries=2)
            choice = resp["choices"][0]
            msg = choice.get("message", {}) or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            finish_reason = choice.get("finish_reason") or "unknown"
            usage = resp.get("usage", {}) or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            # Some servers expose reasoning_tokens in completion_tokens_details
            ctd = usage.get("completion_tokens_details") or {}
            reasoning_tokens = int(ctd.get("reasoning_tokens") or 0)
            error = None
        except Exception as e:
            content = ""
            reasoning = ""
            finish_reason = "error"
            prompt_tokens = 0
            completion_tokens = 0
            reasoning_tokens = 0
            wall_s = 0.0
            error = f"{type(e).__name__}: {e}"

        solution = extract_code(content, LMStyle.OpenAIChat) if content else ""
        loop_r = detect_loop(reasoning)
        loop_c = detect_loop(content)
        tps = (completion_tokens / wall_s) if wall_s > 0 else 0.0

        rec = {
            "idx": idx,
            "question_id": qid,
            "question_title": prob.question_title,
            "difficulty": prob.difficulty.value,
            "platform": prob.platform.value,
            "seed": a.seed_base + idx,
            "model_id": model_id,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "reasoning_chars": len(reasoning),
            "content_chars": len(content),
            "wall_s": round(wall_s, 3),
            "tps": round(tps, 2),
            "loop_reasoning": loop_r["loop"],
            "loop_reasoning_reason": loop_r["reason"],
            "loop_content": loop_c["loop"],
            "loop_content_reason": loop_c["reason"],
            "loop_any": bool(loop_r["loop"] or loop_c["loop"]),
            "has_code": bool(solution.strip()),
            "solution": solution,
            "content": content,
            "reasoning_content": reasoning,
            "error": error,
        }
        with write_lock:
            with open(out_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            progress["done"] += 1
            n_done = progress["done"]
            elapsed = time.perf_counter() - t_start
            flag = "LOOP" if rec["loop_any"] else ("LEN" if finish_reason == "length" else ("NOCODE" if not rec["has_code"] else "OK"))
            print(
                f"  [{n_done:2d}/{len(problems)}] {qid:10s} ({prob.difficulty.value:6s}/{prob.platform.value:8s}) "
                f"fin={finish_reason:6s} tok={completion_tokens:5d} r_ch={len(reasoning):5d} "
                f"{wall_s:5.1f}s ({tps:5.0f}t/s) [{flag}] (elap {elapsed/60:.1f}m)",
                flush=True,
            )
        return rec

    todo = [(i, p) for i, p in enumerate(problems) if p.question_id not in done_ids]
    if todo:
        with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
            futs = [ex.submit(run_one, i, p) for i, p in todo]
            for f in as_completed(futs):
                f.result()

    total_s = time.perf_counter() - t_start
    print(f"[LCB {a.label}] Finished {len(problems)} tasks in {total_s/60:.2f} min -> {out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
