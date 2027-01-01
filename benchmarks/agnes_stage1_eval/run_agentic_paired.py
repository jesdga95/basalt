#!/usr/bin/env python3
"""Stage 1 Part B: Multi-Turn Agentic Repo Coding & Tool-Use Benchmark (N = 20)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from agentic_tasks_a import TASKS_A  # noqa: E402
from agentic_tasks_b import TASKS_B  # noqa: E402
from stage1_common import chat_completion, detect_loop, fetch_model_id  # noqa: E402

ALL_TASKS: list[dict] = TASKS_A + TASKS_B

SYSTEM_PROMPT = (
    "You are a senior software engineer working in a local repository workspace. "
    "Use the provided tools to inspect the files, make clean edits to fix the bugs or implement "
    "the required behavior, and run the tests via `run_tests` to verify your solution. "
    "Do not modify existing test files unless explicitly asked. "
    "Once `run_tests` exits with code 0 and you are confident all requirements and edge cases are handled, "
    "stop calling tools and reply with a brief final summary."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the repository workspace.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file in the workspace (relative path).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring in an existing file. Fails if old_text is not found or matches multiple times.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file in the workspace with full content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the repository test suite and return exit code, stdout, and stderr.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def _safe_path(root: str, rel: str) -> str:
    rel = (rel or "").lstrip("/").strip()
    full = os.path.realpath(os.path.join(root, rel))
    root_real = os.path.realpath(root)
    if not (full == root_real or full.startswith(root_real + os.sep)):
        raise ValueError(f"path escapes workspace: {rel}")
    return full


def _run_shell(cmd: str, cwd: str, timeout_s: int = 30) -> tuple[int, str]:
    try:
        p = subprocess.run(
            cmd,
            shell=True,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        out = p.stdout or ""
        if len(out) > 6000:
            out = out[:3000] + "\n...[truncated]...\n" + out[-2500:]
        return p.returncode, out
    except subprocess.TimeoutExpired:
        return 124, f"TIMEOUT after {timeout_s}s"


def exec_tool(root: str, task: dict, name: str, raw_args: Any) -> tuple[str, bool]:
    """Execute one sandboxed tool call. Returns (output_str, ok_bool)."""
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except Exception as e:
            return f"ERROR: invalid JSON arguments: {e}", False
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        return "ERROR: arguments must be a JSON object", False

    if not isinstance(args, dict):
        return "ERROR: arguments must be a JSON object", False

    try:
        if name == "list_files":
            found = []
            for dirpath, _, filenames in os.walk(root):
                for fn in sorted(filenames):
                    rel = os.path.relpath(os.path.join(dirpath, fn), root)
                    if not rel.startswith(".") and "__pycache__" not in rel:
                        found.append(rel)
            return "\n".join(sorted(found)) or "(empty)", True

        if name == "read_file":
            p = _safe_path(root, str(args.get("path", "")))
            if not os.path.isfile(p):
                return f"ERROR: file not found: {args.get('path')}", False
            txt = open(p, encoding="utf-8", errors="replace").read()
            numbered = "\n".join(f"{i+1:4d}: {ln}" for i, ln in enumerate(txt.splitlines()))
            return numbered, True

        if name == "edit_file":
            rel = str(args.get("path", ""))
            p = _safe_path(root, rel)
            if not os.path.isfile(p):
                return f"ERROR: file not found: {rel}", False
            old_t = str(args.get("old_text", ""))
            new_t = str(args.get("new_text", ""))
            txt = open(p, encoding="utf-8").read()
            cnt = txt.count(old_t)
            if cnt == 0:
                return f"ERROR: old_text not found in {rel}", False
            if cnt > 1:
                return f"ERROR: old_text matched {cnt} times in {rel}; provide more context", False
            open(p, "w", encoding="utf-8").write(txt.replace(old_t, new_t, 1))
            return f"OK: edited {rel}", True

        if name == "write_file":
            rel = str(args.get("path", ""))
            p = _safe_path(root, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w", encoding="utf-8").write(str(args.get("content", "")))
            return f"OK: wrote {rel} ({len(str(args.get('content', '')))} chars)", True

        if name == "run_tests":
            rc, out = _run_shell(task["visible_cmd"], root, timeout_s=30)
            return f"EXIT_CODE={rc}\n{out}", True

        return f"ERROR: unknown tool '{name}'", False
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}", False


def self_check_fixtures() -> None:
    """Verify every task's buggy starter fails visible tests and hidden test files parse/compile cleanly."""
    print(f"[SELF-CHECK] Checking {len(ALL_TASKS)} agentic task fixtures...", flush=True)
    bad = []
    for task in ALL_TASKS:
        td = tempfile.mkdtemp(prefix=f"chk_{task['id']}_")
        try:
            for rel, content in task["files"].items():
                p = os.path.join(td, rel)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                open(p, "w", encoding="utf-8").write(content)
            rc, out = _run_shell(task["visible_cmd"], td, timeout_s=30)
            if rc == 0:
                bad.append((task["id"], "starter unexpectedly PASSED visible_cmd!"))
                continue
            # Also verify Python syntax of hidden tests / C++ syntax of hidden test files
            for rel, content in task["hidden_files"].items():
                p = os.path.join(td, rel)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                open(p, "w", encoding="utf-8").write(content)
                if rel.endswith(".py"):
                    compile(content, rel, "exec")
                elif rel.endswith(".cpp"):
                    # Compile-check hidden C++ test against starter header (except cpp_ringbuf where NonDefault fails on vector resize — wait: check!)
                    rc_c, out_c = _run_shell(f"g++ -std=c++20 -fsyntax-only -Wall -Wextra {rel}", td, timeout_s=20)
                    if rc_c != 0 and task["id"] != "cpp_ringbuf":
                        bad.append((task["id"], f"hidden cpp syntax fail: {out_c[:200]}"))
            print(f"  OK {task['id']:22s} ({task['domain']:6s}) starter_rc={rc}", flush=True)
        finally:
            shutil.rmtree(td, ignore_errors=True)
    if bad:
        for tid, msg in bad:
            print(f"  FAIL {tid}: {msg}", flush=True)
        raise SystemExit(1)
    print(f"[SELF-CHECK] ALL {len(ALL_TASKS)} fixtures verified!", flush=True)


def run_task(
    idx: int,
    task: dict,
    base_url: str,
    model_id: str,
    max_turns: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed_base: int,
) -> dict:
    td = tempfile.mkdtemp(prefix=f"ag_{task['id']}_")
    t_task_start = time.perf_counter()
    try:
        for rel, content in task["files"].items():
            p = os.path.join(td, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w", encoding="utf-8").write(content)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task["prompt"]},
        ]

        turns = 0
        tool_calls_total = 0
        tool_errors = 0
        malformed_calls = 0
        total_comp_tokens = 0
        total_prompt_tokens = 0
        total_reasoning_chars = 0
        total_model_wall_s = 0.0
        length_hits = 0
        loop_hits = 0
        stop_reason = "max_turns"
        api_error = None
        turn_log = []

        for turn in range(1, max_turns + 1):
            turns = turn
            payload = {
                "model": model_id,
                "messages": messages,
                "tools": TOOLS,
                "tool_choice": "auto",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed_base + idx * 100 + turn,
            }
            try:
                resp, dt = chat_completion(base_url, payload, timeout_s=900, retries=2)
            except Exception as e:
                api_error = f"turn {turn}: {type(e).__name__}: {e}"
                stop_reason = "api_error"
                break

            total_model_wall_s += dt
            choice = resp["choices"][0]
            msg = choice.get("message", {}) or {}
            fin = choice.get("finish_reason") or "unknown"
            usage = resp.get("usage", {}) or {}
            c_tok = int(usage.get("completion_tokens") or 0)
            p_tok = int(usage.get("prompt_tokens") or 0)
            total_comp_tokens += c_tok
            total_prompt_tokens += p_tok

            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            total_reasoning_chars += len(reasoning)

            if fin == "length":
                length_hits += 1
            lr = detect_loop(reasoning)
            lc = detect_loop(content)
            if lr["loop"] or lc["loop"]:
                loop_hits += 1

            tcalls = msg.get("tool_calls") or []
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if tcalls:
                assistant_msg["tool_calls"] = tcalls
            messages.append(assistant_msg)

            turn_log.append({
                "turn": turn,
                "finish_reason": fin,
                "completion_tokens": c_tok,
                "reasoning_chars": len(reasoning),
                "n_tool_calls": len(tcalls),
                "wall_s": round(dt, 2),
                "loop": bool(lr["loop"] or lc["loop"]),
            })

            if not tcalls:
                stop_reason = f"finished:{fin}"
                break

            for tc in tcalls:
                tool_calls_total += 1
                tc_id = tc.get("id") or f"call_{turn}_{tool_calls_total}"
                fn = tc.get("function") or {}
                fn_name = fn.get("name") or ""
                fn_args = fn.get("arguments", "{}")
                out, ok = exec_tool(td, task, fn_name, fn_args)
                if not ok:
                    tool_errors += 1
                    if "invalid JSON" in out or "unknown tool" in out:
                        malformed_calls += 1
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fn_name,
                    "content": out,
                })

        # Post-run grading: restore original visible test files so tests cannot be tampered with,
        # then inject hidden tests and run hidden_cmd!
        for rel, content in task["files"].items():
            if os.path.basename(rel).startswith("test_"):
                open(os.path.join(td, rel), "w", encoding="utf-8").write(content)
        for rel, content in task["hidden_files"].items():
            p = os.path.join(td, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w", encoding="utf-8").write(content)

        vis_rc, vis_out = _run_shell(task["visible_cmd"], td, timeout_s=30)
        hid_rc, hid_out = _run_shell(task["hidden_cmd"], td, timeout_s=30)
        passed_visible = (vis_rc == 0)
        passed_all = (vis_rc == 0 and hid_rc == 0)
        wall_total_s = time.perf_counter() - t_task_start

        return {
            "idx": idx,
            "task_id": task["id"],
            "domain": task["domain"],
            "title": task["title"],
            "model_id": model_id,
            "passed_visible": passed_visible,
            "passed": passed_all,
            "turns": turns,
            "tool_calls": tool_calls_total,
            "tool_errors": tool_errors,
            "malformed_calls": malformed_calls,
            "completion_tokens": total_comp_tokens,
            "prompt_tokens": total_prompt_tokens,
            "reasoning_chars": total_reasoning_chars,
            "length_hits": length_hits,
            "loop_hits": loop_hits,
            "loop_any": loop_hits > 0,
            "model_wall_s": round(total_model_wall_s, 3),
            "wall_s": round(wall_total_s, 3),
            "tps": round((total_comp_tokens / total_model_wall_s) if total_model_wall_s > 0 else 0.0, 2),
            "stop_reason": stop_reason,
            "api_error": api_error,
            "hidden_tail": hid_out[-500:] if not passed_all else "",
            "turn_log": turn_log,
        }
    finally:
        shutil.rmtree(td, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--base", default="http://127.0.0.1:18085")
    ap.add_argument("--label", default="")
    ap.add_argument("--out-dir", default=os.path.join(SCRIPT_DIR, "results"))
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=10240)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=52000)
    ap.add_argument("--concurrency", type=int, default=2)
    a = ap.parse_args()

    if a.self_check:
        self_check_fixtures()
        return

    if not a.label:
        raise SystemExit("--label is required")

    os.makedirs(a.out_dir, exist_ok=True)
    out_jsonl = os.path.join(a.out_dir, f"agentic_{a.label}.jsonl")

    done_ids: set[str] = set()
    if os.path.exists(out_jsonl):
        with open(out_jsonl, encoding="utf-8") as f:
            for line in f:
                try:
                    done_ids.add(json.loads(line)["task_id"])
                except Exception:
                    pass
        if done_ids:
            print(f"[AGENTIC {a.label}] Resume: {len(done_ids)}/{len(ALL_TASKS)} done", flush=True)

    model_id = fetch_model_id(a.base)
    print(
        f"[AGENTIC {a.label}] model={model_id} tasks={len(ALL_TASKS)} todo={len(ALL_TASKS)-len(done_ids)} "
        f"max_turns={a.max_turns} max_tokens={a.max_tokens} concurrency={a.concurrency}",
        flush=True,
    )

    write_lock = threading.Lock()
    progress = {"done": len(done_ids), "passed": 0}
    if done_ids:
        with open(out_jsonl, encoding="utf-8") as f:
            for line in f:
                try:
                    if json.loads(line).get("passed"):
                        progress["passed"] += 1
                except Exception:
                    pass

    t0 = time.perf_counter()
    todo = [(i, t) for i, t in enumerate(ALL_TASKS) if t["id"] not in done_ids]

    def _work(idx: int, task: dict):
        rec = run_task(
            idx=idx,
            task=task,
            base_url=a.base,
            model_id=model_id,
            max_turns=a.max_turns,
            max_tokens=a.max_tokens,
            temperature=a.temperature,
            top_p=a.top_p,
            top_k=a.top_k,
            seed_base=a.seed_base,
        )
        with write_lock:
            with open(out_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            progress["done"] += 1
            if rec["passed"]:
                progress["passed"] += 1
            st = "PASS" if rec["passed"] else ("VIS_ONLY" if rec["passed_visible"] else "FAIL")
            lp = " LOOP" if rec["loop_any"] else ""
            print(
                f"  [{progress['done']:2d}/{len(ALL_TASKS)}] {rec['task_id']:22s} ({rec['domain']:6s}) "
                f"{st:8s} turns={rec['turns']} tc={rec['tool_calls']:2d}(err={rec['tool_errors']}) "
                f"tok={rec['completion_tokens']:5d} {rec['wall_s']:5.1f}s ({rec['tps']:4.0f}t/s){lp} "
                f"| cum={progress['passed']}/{progress['done']}",
                flush=True,
            )
        return rec

    if todo:
        with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
            futs = [ex.submit(_work, i, t) for i, t in todo]
            for f in as_completed(futs):
                f.result()

    print(
        f"[AGENTIC {a.label}] DONE: {progress['passed']}/{len(ALL_TASKS)} passed in {(time.perf_counter()-t0)/60:.2f}m -> {out_jsonl}",
        flush=True,
    )


if __name__ == "__main__":
    main()
