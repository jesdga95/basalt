#!/usr/bin/env python3
"""Exercise Mistral 5 dynamic VRAM reserve through a running server.

The gate checks a baseline, a lend, generation during the lend, a full restore with greedy identity,
and rollback after an impossible reserve. The last arm checks refusal and recovery, not CUDA fault injection.
It requires one served Mistral5 pack and the experimental single-card/single-slot hook.
"""

import argparse
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


def call(base, path, key, body=None, timeout=300):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="GET" if body is None else "POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return response.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as error:
        raw = error.read()
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            parsed = {"error": raw.decode(errors="replace")}
        return error.code, parsed


def chat(base, key, model, timeout, pack_file):
    body = {
        "model": pack_file,
        "messages": [{"role": "user", "content": "Reply with exactly: VRAM gate ready"}],
        "reasoning_effort": "low",
        "max_tokens": 128,
        "temperature": 0,
        "top_p": 1.0,
        "min_p": 0.005,
    }
    started = time.monotonic()
    status, answer = call(base, "/v1/chat/completions", key, body, timeout)
    elapsed = time.monotonic() - started
    if status != 200:
        raise RuntimeError(f"chat failed with HTTP {status}: {answer}")
    if answer.get("model") != model:
        raise RuntimeError(f"chat identity mismatch: expected {model!r}, got {answer.get('model')!r}")
    message = answer["choices"][0]["message"]
    return {
        "content": message.get("content") or "",
        "reasoning_content": message.get("reasoning_content") or "",
        "elapsed": elapsed,
        "timings": answer.get("timings") or {},
        "usage": answer.get("usage") or {},
    }


def reserve(base, key, mib, timeout):
    return call(base, "/v1/vram", key, {"reserve_mib": mib}, timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--key-file", default=str(Path.home() / ".config" / "strata" / "api.key"))
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--pack-file", default="NemoChonk-Nano-95B-A7B-Preview-MXFP4.basalt")
    parser.add_argument("--lend-mib", type=int, default=6144)
    parser.add_argument("--restore-mib", type=int, default=512)
    parser.add_argument("--bad-mib", type=int, default=65536)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--out")
    args = parser.parse_args()
    key = Path(args.key_file).read_text(encoding="utf-8").strip()
    report = {"args": vars(args), "steps": []}
    failures = []
    needs_restore = False

    def record(name, value):
        report["steps"].append({"name": name, "value": value})
        print(name, json.dumps(value, ensure_ascii=False), flush=True)

    def check(condition, name, details):
        record(name, {"ok": bool(condition), "details": details})
        if not condition:
            failures.append(name)

    def restore_best_effort():
        nonlocal needs_restore
        if not needs_restore:
            return
        try:
            status, body = reserve(args.base, key, args.restore_mib, args.timeout)
            record("best_effort_restore", {"status": status, "body": body})
            if status == 200:
                needs_restore = False
        except Exception as error:
            record("best_effort_restore_error", str(error))

    try:
        status, models = call(args.base, "/v1/models", key, timeout=args.timeout)
        rows = models.get("data") or []
        identity = {"status": status, "ids": [row.get("id") for row in rows]}
        if status != 200 or len(rows) != 1 or rows[0].get("id") != args.model:
            record("single_model_identity", {"ok": False, "details": identity})
            raise RuntimeError(f"gate requires one served model {args.model!r}; got {identity}")
        record("single_model_identity", {"ok": True, "details": identity})

        baseline_chat = chat(args.base, key, args.model, args.timeout, args.pack_file)
        record("baseline_chat", baseline_chat)

        status, baseline = reserve(args.base, key, args.restore_mib, args.timeout)
        record("baseline_reserve", {"status": status, "body": baseline})
        check(status == 200, "baseline_reserve_http", status)
        baseline_slots = baseline.get("expert_slots")
        check(isinstance(baseline_slots, int) and baseline_slots > 0, "baseline_slots", baseline_slots)

        status, state = call(args.base, "/v1/status", key, timeout=args.timeout)
        elastic = (state.get("vram") or {}).get("elastic")
        check(status == 200 and elastic is True, "status_elastic", {"status": status, "elastic": elastic})

        reference_chat = chat(args.base, key, args.model, args.timeout, args.pack_file)
        record("reference_chat", reference_chat)

        needs_restore = True
        status, lent = reserve(args.base, key, args.lend_mib, args.timeout)
        record("lend", {"status": status, "body": lent})
        check(status == 200, "lend_http", status)
        check(lent.get("vram_free_mib", -1) >= args.lend_mib, "lend_free_vram", lent.get("vram_free_mib"))
        check(isinstance(lent.get("expert_slots"), int) and lent["expert_slots"] < baseline_slots,
              "lend_reduces_slots", {"before": baseline_slots, "after": lent.get("expert_slots")})

        lent_chat = chat(args.base, key, args.model, args.timeout, args.pack_file)
        record("lent_chat", lent_chat)
        check(bool(lent_chat["content"]), "lent_chat_nonempty", lent_chat["content"])

        status, restored = reserve(args.base, key, args.restore_mib, args.timeout)
        record("restore", {"status": status, "body": restored})
        check(status == 200, "restore_http", status)
        if status == 200:
            needs_restore = False
        check(restored.get("vram_free_mib", -1) >= args.restore_mib, "restore_free_vram", restored.get("vram_free_mib"))
        check(restored.get("expert_slots") == baseline_slots, "restore_slots",
              {"expected": baseline_slots, "actual": restored.get("expert_slots")})

        restored_chat = chat(args.base, key, args.model, args.timeout, args.pack_file)
        record("restored_chat", restored_chat)
        check(restored_chat["content"] == reference_chat["content"],
              "greedy_identity", {"reference": reference_chat["content"], "restored": restored_chat["content"]})
        baseline_speed = reference_chat["timings"].get("predicted_per_second") or 0
        restored_speed = restored_chat["timings"].get("predicted_per_second") or 0
        check(not baseline_speed or restored_speed >= 0.75 * baseline_speed, "restore_decode_speed",
              {"baseline": baseline_speed, "restored": restored_speed})

        needs_restore = True
        status, bad = reserve(args.base, key, args.bad_mib, args.timeout)
        record("impossible_reserve", {"status": status, "body": bad})
        check(status == 400, "impossible_reserve_refused", status)
        error_message = (bad.get("error") or {}).get("message", "") if isinstance(bad, dict) else str(bad)
        record("rollback_reported", {"ok": "rolled back" in error_message, "details": error_message})
        check(bool(error_message), "error_reported", error_message)

        status, immediate = call(args.base, "/v1/status", key, timeout=args.timeout)
        gpu = (immediate.get("machine") or {}).get("gpu") or {}
        total_mib = gpu.get("total_mib")
        used_mib = gpu.get("used_mib")
        free_mib = total_mib - used_mib if isinstance(total_mib, (int, float)) and isinstance(used_mib, (int, float)) else -1
        immediate_slots = (immediate.get("vram") or {}).get("expert_slots")
        record("post_error_immediate", {"status": status, "expert_slots": immediate_slots, "free_mib": free_mib})
        check(status == 200 and immediate_slots == baseline_slots and free_mib >= args.restore_mib,
              "post_error_immediate_state", {"slots": immediate_slots, "free_mib": free_mib})
        immediate_chat = chat(args.base, key, args.model, args.timeout, args.pack_file)
        record("post_error_immediate_chat", immediate_chat)
        check(immediate_chat["content"] == reference_chat["content"],
              "post_error_immediate_identity", immediate_chat["content"])

        status, recovered = reserve(args.base, key, args.restore_mib, args.timeout)
        record("post_error_recovery", {"status": status, "body": recovered})
        check(status == 200 and recovered.get("expert_slots") == baseline_slots, "post_error_slots",
              {"expected": baseline_slots, "actual": recovered.get("expert_slots")})
        if status == 200:
            needs_restore = False
        recovered_chat = chat(args.base, key, args.model, args.timeout, args.pack_file)
        record("post_error_chat", recovered_chat)
        check(recovered_chat["content"] == reference_chat["content"],
              "post_error_greedy_identity", recovered_chat["content"])

        needs_restore = True
        status, lent_null = reserve(args.base, key, args.lend_mib, args.timeout)
        record("lend_before_null_restore", {"status": status, "body": lent_null})
        check(status == 200, "lend_before_null_restore_http", status)
        status, null_restored = reserve(args.base, key, None, args.timeout)
        record("null_restore", {"status": status, "body": null_restored})
        check(status == 200, "null_restore_http", status)
        if status == 200:
            needs_restore = False
        check(null_restored.get("expert_slots") == baseline_slots, "null_restore_slots",
              {"expected": baseline_slots, "actual": null_restored.get("expert_slots")})
        check(null_restored.get("vram_free_mib", -1) >= args.restore_mib, "null_restore_free_vram",
              null_restored.get("vram_free_mib"))
        null_chat = chat(args.base, key, args.model, args.timeout, args.pack_file)
        record("null_restore_chat", null_chat)
        check(null_chat["content"] == reference_chat["content"],
              "null_restore_greedy_identity", null_chat["content"])
    except Exception as error:
        failures.append("exception")
        record("exception", str(error))
    finally:
        restore_best_effort()

    report["failures"] = failures
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("VRAM_GATE_STATUS=" + ("FAIL" if failures else "OK"), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
