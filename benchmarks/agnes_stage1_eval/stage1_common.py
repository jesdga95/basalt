#!/usr/bin/env python3
"""Shared utilities for Stage 1 paired coding evaluation (Agnes vs Qwen4)."""
from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
import types
import urllib.error
import urllib.request
from collections import Counter
from typing import Any

LCB_REPO = os.environ.get("LCB_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "LiveCodeBench"))


def init_lcb_imports():
    """Import official LiveCodeBench classes without requiring HuggingFace `datasets`."""
    if "datasets" not in sys.modules:
        stub = types.ModuleType("datasets")
        stub.load_dataset = None  # type: ignore[attr-defined]
        sys.modules["datasets"] = stub
    if LCB_REPO not in sys.path:
        sys.path.insert(0, LCB_REPO)

    import importlib.util
    old_cwd = os.getcwd()
    try:
        os.chdir(LCB_REPO)
        from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
        from lcb_runner.lm_styles import LMStyle
        from lcb_runner.utils.extraction_utils import extract_code

        pspec = importlib.util.spec_from_file_location(
            "lcb_prompts_cg",
            os.path.join(LCB_REPO, "lcb_runner", "prompts", "code_generation.py"),
        )
        assert pspec and pspec.loader
        pmod = importlib.util.module_from_spec(pspec)
        pspec.loader.exec_module(pmod)
        return (
            CodeGenerationProblem,
            pmod.PromptConstants.SYSTEM_MESSAGE_GENERIC,
            pmod.get_generic_question_template_answer,
            extract_code,
            LMStyle,
        )
    finally:
        os.chdir(old_cwd)


def detect_loop(text: str) -> dict[str, Any]:
    """Detect degenerate repetition loops in thinking or answer text.

    Checks three complementary signals:
    1. Long repeated substring block (>= 80 chars repeated >= 4 times).
    2. Repeated identical non-trivial lines (>= 16 chars repeated >= 6 times).
    3. Trailing cyclic suffix (tail chunk of 40..250 chars repeated >= 4x at end).
    """
    if not text or len(text) < 200:
        return {"loop": False, "reason": None}

    # 1. Repeated lines
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 18]
    if lines:
        cnt = Counter(lines)
        most_line, most_n = cnt.most_common(1)[0]
        if most_n >= 6 and len(most_line) >= 24:
            return {"loop": True, "reason": f"line_repeat:{most_n}x", "sample": most_line[:80]}

    # 2. Repeated sliding 80-char chunks (stride 40 for speed)
    n = len(text)
    if n >= 600:
        chunk_cnt: Counter[str] = Counter()
        for i in range(0, n - 80, 40):
            c = text[i : i + 80]
            if len(set(c.strip())) >= 6:  # ignore pure whitespace/dashes
                chunk_cnt[c] += 1
        if chunk_cnt:
            best_c, best_n = chunk_cnt.most_common(1)[0]
            if best_n >= 4:
                return {"loop": True, "reason": f"chunk80_repeat:{best_n}x", "sample": best_c[:80]}

    # 3. Trailing cyclic tail
    tail = text[-1200:]
    for period in (32, 48, 64, 96, 128, 192):
        if len(tail) >= period * 4:
            unit = tail[-period:]
            if len(set(unit.strip())) >= 5 and tail.count(unit) >= 4:
                return {"loop": True, "reason": f"tail_cycle_p{period}", "sample": unit[:80]}

    return {"loop": False, "reason": None}


def chat_completion(
    base_url: str,
    payload: dict[str, Any],
    timeout_s: int = 600,
    retries: int = 2,
) -> tuple[dict[str, Any], float]:
    """POST /v1/chat/completions with clean retry on transient 502/503/connection resets."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                dt = time.perf_counter() - t0
                return json.loads(raw), dt
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {e.code}: {err_body}")
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise last_err
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    raise last_err  # pragma: no cover


def fetch_model_id(base_url: str, timeout_s: int = 30) -> str:
    url = base_url.rstrip("/") + "/v1/models"
    with urllib.request.urlopen(url, timeout=timeout_s) as r:
        data = json.load(r)
    return data["data"][0]["id"]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval for binomial proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_test(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    """Exact two-sided paired McNemar test for (model_a_pass, model_b_pass).

    b = A passed, B failed (A-only wins)
    c = A failed, B passed (B-only wins)
    Exact two-sided binomial p-value under H0: P(A-only | discordant) = 0.5.
    """
    n = len(pairs)
    a_pass = sum(1 for a, _ in pairs if a)
    b_pass = sum(1 for _, b in pairs if b)
    both_pass = sum(1 for a, b in pairs if a and b)
    both_fail = sum(1 for a, b in pairs if not a and not b)
    a_only = sum(1 for a, b in pairs if a and not b)
    b_only = sum(1 for a, b in pairs if not a and b)
    disc = a_only + b_only
    if disc == 0:
        p_val = 1.0
    else:
        k = min(a_only, b_only)
        # Exact binomial tail probability: 2 * sum_{i=0..k} C(disc, i) * 0.5^disc
        tail = sum(math.comb(disc, i) for i in range(k + 1)) * (0.5 ** disc)
        p_val = min(1.0, 2.0 * tail)

    # Paired bootstrap 95% CI for delta = pass_rate(A) - pass_rate(B)
    delta = (a_pass - b_pass) / n if n else 0.0
    rng = random.Random(20260418)
    diffs: list[float] = []
    if n > 0:
        vals = [(1 if a else 0) - (1 if b else 0) for a, b in pairs]
        for _ in range(10000):
            s = sum(vals[rng.randrange(n)] for _ in range(n))
            diffs.append(s / n)
        diffs.sort()
        ci_lo = diffs[250]
        ci_hi = diffs[9750]
    else:
        ci_lo, ci_hi = 0.0, 0.0

    return {
        "n": n,
        "a_pass": a_pass,
        "b_pass": b_pass,
        "a_rate": a_pass / n if n else 0.0,
        "b_rate": b_pass / n if n else 0.0,
        "a_wilson_95": wilson_ci(a_pass, n),
        "b_wilson_95": wilson_ci(b_pass, n),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "a_only": a_only,
        "b_only": b_only,
        "discordant": disc,
        "delta": delta,
        "delta_boot_95": (ci_lo, ci_hi),
        "mcnemar_exact_p": p_val,
    }


def extract_code_fallback(text: str) -> str:
    """Diagnostic fallback extractor (NOT used for official Pass@1, only telemetry)."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S | re.I)
    return blocks[-1].strip() if blocks else ""
