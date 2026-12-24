"""Build the looped-Glimmer round-0 SFT dataset (plan §2).

    python -m training.loop_glimmer.sft.build --out DIR --n 300 --concurrency 4 [--dry-run]

Per item: task-pool prompt (pools.py) -> benchmark dedup gate (dedup.py) -> k on-policy Glummer samples
(sampler.py, :8011) -> deterministic verifier (verifiers.py) -> DeepSeek V4.1 Flash verdict (teacher.py).
Rules (plan §2.3): a passing trace the teacher accepts is kept as-is (on-policy); an unsound/failing trace
is replaced by the teacher's corrected trace and re-verified; a rejected item is dropped.  The dedup gate is
applied to task prompts before sampling and to corrected answers.

Writes into --out: items.jsonl, dedup_report.json, run.log, run_summary.json.
`--dry-run` builds the pool + dedup index only (no sampler or teacher calls) and writes the reports plus an
empty items.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import pools
from .dedup import BenchmarkDedup, load_benchmark_dir, posthoc_check
from .sampler import DEFAULT_SAMPLER_BASE_URL, DEFAULT_SAMPLER_MODEL, SamplerClient, SamplerError, TraceSample
from .teacher import (
    DEFAULT_TEACHER_BASE_URL,
    DEFAULT_TEACHER_MODEL,
    TeacherBudgetExceeded,
    TeacherClient,
    TeacherError,
    MAX_TEACHER_CONCURRENCY,
)
from .verifiers import verify

TASK_ID = pools.TASK_ID
ORIGIN_GLUMMER = "glummer_accept"
ORIGIN_CORRECTED = "teacher_corrected"


class RunLog:
    def __init__(self, path: Path):
        self.path = path
        self.lines: List[str] = []
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def write(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
        self.lines.append(line)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


@dataclass
class BuildConfig:
    out: Path
    n: int = 100
    concurrency: int = MAX_TEACHER_CONCURRENCY
    dry_run: bool = False
    seed: int = pools.SEED
    k: int = 6
    retention_frac: float = pools.RETENTION_FRAC_DEFAULT
    benchmark_dir: Optional[Path] = None
    teacher_base_url: str = DEFAULT_TEACHER_BASE_URL
    teacher_model: str = DEFAULT_TEACHER_MODEL
    teacher_time_budget_s: Optional[float] = None
    teacher_max_retries: int = 3
    sampler_base_url: str = DEFAULT_SAMPLER_BASE_URL
    sampler_model: str = DEFAULT_SAMPLER_MODEL
    sampler_passes: int = 2
    adapter_path: Optional[str] = None


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _item_record(
    task: pools.TaskItem,
    sample: TraceSample,
    *,
    reasoning: str,
    answer: str,
    origin: str,
    teacher_meta: Dict[str, Any],
    verifier_result: Dict[str, Any],
    teacher_verdict: Dict[str, Any],
    k: int,
) -> Dict[str, Any]:
    tm = dict(teacher_verdict)
    tm.pop("_meta", None)
    return {
        "task": task.task,
        "prompt": task.prompt,
        "reasoning": reasoning,
        "answer": answer,
        "source": task.source,
        "meta": {
            "prompt_sha256": prompt_sha256(task.prompt),
            "sample_index": sample.index,
            "k": k,
            "origin": origin,
            "sampler": {"identity": teacher_meta["sampler"], "sample_index": sample.index},
            "adapter": teacher_meta["adapter"],
            "teacher": {
                "model": teacher_meta.get("requested_model"),
                "response_model": teacher_meta.get("response_model"),
                "system_fingerprint": teacher_meta.get("system_fingerprint"),
                "verdict": tm,
                "usage": teacher_meta.get("usage"),
                "attempts": teacher_meta.get("attempts"),
            },
            "verifier": verifier_result,
        },
    }


def process_task(
    task: pools.TaskItem,
    *,
    sampler: SamplerClient,
    teacher: TeacherClient,
    dedup: BenchmarkDedup,
    k: int,
    log: RunLog,
    sampler_identity: Dict[str, Any],
    adapter: Dict[str, Any],
) -> Dict[str, Any]:
    """All k samples of one task -> accepted records + counts. Never raises for teacher/sampler item errors."""
    out: Dict[str, Any] = {
        "task": task.task,
        "source": task.source,
        "prompt_sha256": prompt_sha256(task.prompt),
        "items": [],
        "dropped": [],
        "teacher_calls": 0,
        # raw-sample verifier outcome, counted once per sample verify() call (teacher-fix re-verifies excluded)
        "raw_verifier": {"n": 0, "passed": 0, "by_verifier": {}},
    }
    if dedup.is_contaminated(task.prompt):
        out["dropped"].append({"stage": "prompt_dedup", "reason": "task prompt contaminated"})
        return out
    try:
        samples = sampler.sample(task.prompt, k=k)
    except SamplerError as exc:
        out["dropped"].append({"stage": "sampler", "reason": str(exc)[:200]})
        return out
    for sample in samples:
        vr = verify(task.verify, sample.answer, sample.reasoning)
        vr_dict = vr.as_dict()
        raw = out["raw_verifier"]
        by_kind = raw["by_verifier"].setdefault(vr.verifier, {"n": 0, "passed": 0})
        raw["n"] += 1
        by_kind["n"] += 1
        if vr.ok:
            raw["passed"] += 1
            by_kind["passed"] += 1
        try:
            tv = teacher.verdict(
                task=task.task,
                prompt=task.prompt,
                trace=sample.text,
                verifier_result=vr_dict,
            )
            out["teacher_calls"] += 1
        except TeacherBudgetExceeded:
            raise
        except TeacherError as exc:
            out["dropped"].append({"stage": "teacher", "reason": str(exc)[:200], "sample_index": sample.index})
            continue
        verdict = tv["verdict"]
        tmeta = dict(tv.get("_meta") or {})
        tmeta["sampler"] = sampler_identity
        tmeta["requested_model"] = tmeta.get("requested_model", teacher.model)
        tmeta["adapter"] = adapter
        if verdict == "reject":
            out["dropped"].append({"stage": "teacher", "reason": "verdict reject", "sample_index": sample.index})
            continue
        if verdict == "accept":
            if not vr.ok:
                out["dropped"].append(
                    {
                        "stage": "teacher",
                        "reason": "teacher accept but verifier failed",
                        "sample_index": sample.index,
                        "verifier": vr_dict,
                    }
                )
                continue
            out["items"].append(
                _item_record(
                    task,
                    sample,
                    reasoning=sample.reasoning,
                    answer=sample.answer,
                    origin=ORIGIN_GLUMMER,
                    teacher_meta=tmeta,
                    verifier_result=vr_dict,
                    teacher_verdict=tv,
                    k=k,
                )
            )
            continue
        # verdict == "fix": the teacher's corrected trace must pass the same deterministic verifier.
        corr_answer = str(tv.get("corrected_answer") or "")
        corr_reasoning = str(tv.get("corrected_reasoning") or sample.reasoning)
        vr2 = verify(task.verify, corr_answer, corr_reasoning)
        if not vr2.ok:
            out["dropped"].append(
                {
                    "stage": "teacher",
                    "reason": "corrected trace failed verifier",
                    "sample_index": sample.index,
                    "verifier": vr2.as_dict(),
                }
            )
            continue
        if corr_answer and dedup.is_contaminated(corr_answer):
            out["dropped"].append({"stage": "corrected_dedup", "reason": "corrected answer contaminated"})
            continue
        out["items"].append(
            _item_record(
                task,
                sample,
                reasoning=corr_reasoning,
                answer=corr_answer,
                origin=ORIGIN_CORRECTED,
                teacher_meta=tmeta,
                verifier_result=vr2.as_dict(),
                teacher_verdict=tv,
                k=k,
            )
        )
    return out


def run_build(
    cfg: BuildConfig,
    *,
    sampler: Optional[SamplerClient] = None,
    teacher: Optional[TeacherClient] = None,
    log: Optional[RunLog] = None,
) -> Dict[str, Any]:
    out_dir = Path(cfg.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = log or RunLog(out_dir / "run.log")
    log.write(
        f"build start task={TASK_ID} n={cfg.n} concurrency={cfg.concurrency} dry_run={cfg.dry_run} "
        f"seed={cfg.seed} k={cfg.k} retention_frac={cfg.retention_frac}"
    )
    if not (1 <= int(cfg.concurrency) <= MAX_TEACHER_CONCURRENCY):
        raise ValueError(f"concurrency must be in [1, {MAX_TEACHER_CONCURRENCY}]")

    tasks = pools.sample_tasks(cfg.n, seed=cfg.seed, retention_frac=cfg.retention_frac)
    counts = pools.bucket_counts(cfg.n, cfg.retention_frac)
    log.write("pool counts: " + json.dumps(counts, sort_keys=True))
    dedup = load_benchmark_dir(cfg.benchmark_dir) if cfg.benchmark_dir else BenchmarkDedup()
    log.write("dedup index: " + json.dumps(dedup.stats(), sort_keys=True))

    dedup_report: Dict[str, Any] = {
        "task": TASK_ID,
        "dry_run": cfg.dry_run,
        "index": dedup.stats(),
        "pool": {"buckets": counts, "n_tasks": len(tasks), "seed": cfg.seed, "retention_frac": cfg.retention_frac},
        "pre_gate": {"n_checked": len(tasks), "n_rejected": 0, "examples": []},
        "posthoc": None,
    }
    summary: Dict[str, Any] = {
        "task": TASK_ID,
        "out": str(out_dir),
        "dry_run": cfg.dry_run,
        "n_requested": cfg.n,
        "pool_counts": counts,
        "items_written": 0,
        "dropped": 0,
        "teacher_calls": 0,
        "origins": {ORIGIN_GLUMMER: 0, ORIGIN_CORRECTED: 0},
        "verifier_stats": {
            "raw_samples": 0,
            "raw_passed": 0,
            "raw_failed": 0,
            "raw_pass_rate": None,
            "by_verifier": {},
        },
        "aborted": None,
    }

    items_path = out_dir / "items.jsonl"
    items_path.write_text("", encoding="utf-8")

    if cfg.dry_run:
        rejected = [t for t in tasks if dedup.is_contaminated(t.prompt)]
        dedup_report["pre_gate"]["n_rejected"] = len(rejected)
        dedup_report["pre_gate"]["examples"] = [t.prompt_hash() for t in rejected[:10]]
        log.write(f"dry-run: {len(tasks)} tasks sampled, {len(rejected)} rejected by the dedup pre-gate")
        for name, payload in (("dedup_report.json", dedup_report), ("run_summary.json", summary)):
            (out_dir / name).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        log.write("build done (dry-run)")
        return summary

    if sampler is None:
        sampler = SamplerClient(
            base_url=cfg.sampler_base_url,
            model=cfg.sampler_model,
            k=cfg.k,
            passes=cfg.sampler_passes,
            adapter_path=cfg.adapter_path,
            seed=cfg.seed,
        )
    if teacher is None:
        teacher = TeacherClient(
            base_url=cfg.teacher_base_url,
            model=cfg.teacher_model,
            max_concurrency=cfg.concurrency,
            max_retries=cfg.teacher_max_retries,
            time_budget_s=cfg.teacher_time_budget_s,
        )
    adapter = sampler.identity()["adapter"]
    sampler_identity = sampler.identity()

    results: List[Dict[str, Any]] = []
    indexed: List[tuple] = []
    errors: List[str] = []
    aborted: Optional[str] = None
    with ThreadPoolExecutor(max_workers=min(cfg.concurrency, MAX_TEACHER_CONCURRENCY)) as pool:
        futures = {
            pool.submit(
                process_task,
                t,
                sampler=sampler,
                teacher=teacher,
                dedup=dedup,
                k=cfg.k,
                log=log,
                sampler_identity=sampler_identity,
                adapter=adapter,
            ): i
            for i, t in enumerate(tasks)
        }
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                r = fut.result()
                results.append(r)
                indexed.append((i, r))
            except TeacherBudgetExceeded as exc:
                aborted = f"time budget exhausted: {exc}"
            except Exception as exc:  # keep the batch: an unexpected item error drops that task
                errors.append(f"task {i}: {type(exc).__name__}: {exc}")
            if aborted:
                break
        if aborted:
            for f in futures:
                f.cancel()

    indexed.sort(key=lambda pair: pair[0])
    results = [r for _, r in indexed]
    all_items: List[Dict[str, Any]] = []
    n_dropped = 0
    n_teacher_calls = 0
    raw_n = 0
    raw_passed = 0
    raw_by: Dict[str, Dict[str, int]] = {}
    for r in results:
        all_items.extend(r["items"])
        n_dropped += len(r["dropped"])
        n_teacher_calls += r["teacher_calls"]
        raw = r["raw_verifier"]
        raw_n += raw["n"]
        raw_passed += raw["passed"]
        for kind, c in raw["by_verifier"].items():
            agg = raw_by.setdefault(kind, {"n": 0, "passed": 0})
            agg["n"] += c["n"]
            agg["passed"] += c["passed"]
    if results:
        rejected = sum(1 for r in results if any(d["stage"] == "prompt_dedup" for d in r["dropped"]))
        dedup_report["pre_gate"]["n_rejected"] = rejected
    dedup_report["posthoc"] = posthoc_check(all_items, dedup) if all_items else {"n_items": 0, "n_rejected": 0}

    with items_path.open("w", encoding="utf-8") as f:
        for item in all_items:
            f.write(json.dumps(item, sort_keys=True) + "\n")

    summary.update(
        {
            "items_written": len(all_items),
            "dropped": n_dropped,
            "teacher_calls": n_teacher_calls,
            "origins": {
                ORIGIN_GLUMMER: sum(1 for it in all_items if it["meta"]["origin"] == ORIGIN_GLUMMER),
                ORIGIN_CORRECTED: sum(1 for it in all_items if it["meta"]["origin"] == ORIGIN_CORRECTED),
            },
            "aborted": aborted,
            "errors": errors,
            "teacher": teacher.meta(),
            "sampler": sampler_identity,
            "sampler_stats": dict(sampler.stats),
            "verifier_stats": {
                "raw_samples": raw_n,
                "raw_passed": raw_passed,
                "raw_failed": raw_n - raw_passed,
                "raw_pass_rate": round(raw_passed / raw_n, 4) if raw_n else None,
                "by_verifier": {k: raw_by[k] for k in sorted(raw_by)},
            },
            "dedup_posthoc": dedup_report["posthoc"],
        }
    )
    if aborted:
        log.write(f"ABORTED: {aborted}; kept {len(all_items)} items from completed tasks")
    if errors:
        log.write(f"errors: {errors}")
    log.write(
        f"build done: items={len(all_items)} dropped={n_dropped} teacher_calls={n_teacher_calls} "
        f"origins={summary['origins']}"
    )
    (out_dir / "dedup_report.json").write_text(json.dumps(dedup_report, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="looped-Glimmer round-0 SFT dataset builder")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--n", required=True, type=int, help="number of items (from pools.sample_tasks)")
    p.add_argument("--concurrency", type=int, default=MAX_TEACHER_CONCURRENCY, help="teacher concurrency, cap 4")
    p.add_argument("--dry-run", action="store_true", help="pools + dedup gate only; no sampler/teacher calls")
    p.add_argument("--seed", type=int, default=pools.SEED)
    p.add_argument("--k", type=int, default=6, help="samples per item (4-8)")
    p.add_argument("--retention-frac", type=float, default=pools.RETENTION_FRAC_DEFAULT)
    p.add_argument("--benchmark-dir", type=Path, default=None, help="dir of benchmark *.jsonl/*.json prompt sets")
    p.add_argument("--teacher-base-url", default=DEFAULT_TEACHER_BASE_URL)
    p.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    p.add_argument("--teacher-time-budget", type=float, default=None, help="wall-clock seconds for teacher calls")
    p.add_argument("--teacher-max-retries", type=int, default=3)
    p.add_argument("--sampler-base-url", default=DEFAULT_SAMPLER_BASE_URL)
    p.add_argument("--sampler-model", default=DEFAULT_SAMPLER_MODEL)
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--adapter", default=None, help="loop adapter file (safetensors); omit for zero-init round 0")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = BuildConfig(
        out=args.out,
        n=args.n,
        concurrency=args.concurrency,
        dry_run=args.dry_run,
        seed=args.seed,
        k=args.k,
        retention_frac=args.retention_frac,
        benchmark_dir=args.benchmark_dir,
        teacher_base_url=args.teacher_base_url,
        teacher_model=args.teacher_model,
        teacher_time_budget_s=args.teacher_time_budget,
        teacher_max_retries=args.teacher_max_retries,
        sampler_base_url=args.sampler_base_url,
        sampler_model=args.sampler_model,
        sampler_passes=args.passes,
        adapter_path=args.adapter,
    )
    if not (1 <= cfg.concurrency <= MAX_TEACHER_CONCURRENCY):
        print(f"error: --concurrency must be in [1, {MAX_TEACHER_CONCURRENCY}]", file=sys.stderr)
        return 2
    summary = run_build(cfg)
    print(json.dumps({k: summary[k] for k in ("dry_run", "n_requested", "items_written", "dropped")}, sort_keys=True))
    return 0 if not summary.get("aborted") else 3


if __name__ == "__main__":
    raise SystemExit(main())
