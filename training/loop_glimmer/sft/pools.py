"""Task pools and bucket mix for the looped-Glimmer SFT set (plan §2.2).

Shares of the main set: math 30 %, logic 20 %, coding bug-fix/perf 25 %, coding algorithm 15 %,
agent/tool 10 %; plus a retention slice of 15-25 % of the total (default 20 %).

Round-0 pools are local synthetic generators (deterministic, seeded, no downloads): every item carries the
verifier spec that checks it.  External datasets (OpenR1-Math, NuminaMath, SWE-smith, DebugBench,
CodeContests/OpenCodeReasoning, ...) are listed in `EXTERNAL_POOLS` with the HF id and bucket — they need a
download and are NOT fetched here.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import random
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .verifiers import solve_zebra

TASK_ID = "task-d338a986"
SEED = 0

BUCKET_SHARES: Dict[str, float] = {
    "math": 0.30,
    "logic": 0.20,
    "coding_bugfix": 0.25,
    "coding_algorithm": 0.15,
    "agent_tool": 0.10,
}
MAIN_BUCKETS: Tuple[str, ...] = tuple(BUCKET_SHARES)
RETENTION_BUCKET = "retention"
RETENTION_FRAC_DEFAULT = 0.20
RETENTION_FRAC_RANGE = (0.15, 0.25)

# Datasets that would extend each bucket; none is downloaded by this module.
EXTERNAL_POOLS: List[Dict[str, str]] = [
    {"name": "OpenR1-Math-220k", "hf": "open-r1/OpenR1-Math-220k", "bucket": "math", "note": "competition math with reference answers"},
    {"name": "NuminaMath-CoT", "hf": "AI-MO/NuminaMath-CoT", "bucket": "math", "note": "CoT math; dedup against AIME required"},
    {"name": "SWE-smith", "hf": "SWE-bench/SWE-smith", "bucket": "coding_bugfix", "note": "mutated repos with tests"},
    {"name": "DebugBench", "hf": "Rtian77/debugbench", "bucket": "coding_bugfix", "note": "single/multi-function bug fixes"},
    {"name": "CodeContests", "hf": "deepmind/code_contests", "bucket": "coding_algorithm", "note": "competitive problems with tests"},
    {"name": "OpenCodeReasoning", "hf": "nvidia/OpenCodeReasoning", "bucket": "coding_algorithm", "note": "code + reasoning traces; dedup against LCB v6"},
    {"name": "BFCL / tool traces", "hf": "gorilla-llm/Berkeley-Function-Calling-Leaderboard", "bucket": "agent_tool", "note": "tool-call schemas and traces"},
]

BENCHMARK_SETS: Tuple[str, ...] = (
    "AIME 2024",
    "AIME 2025",
    "GPQA Diamond",
    "MMLU-Pro",
    "LiveCodeBench v6",
    "HumanEval+",
    "MBPP+",
)


@dataclass
class TaskItem:
    task: str
    prompt: str
    source: str
    verify: Dict[str, Any]
    meta: Dict[str, Any] = field(default_factory=dict)
    reference_answer: str = ""

    def prompt_hash(self) -> str:
        return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()


# ---- bucket counts ---------------------------------------------------------


def bucket_counts(n: int, retention_frac: float = RETENTION_FRAC_DEFAULT) -> Dict[str, int]:
    """Deterministic allocation: retention slice first, then the main buckets by largest remainder."""
    lo, hi = RETENTION_FRAC_RANGE
    if not (lo <= retention_frac <= hi):
        raise ValueError(f"retention_frac must be in [{lo}, {hi}], got {retention_frac}")
    if n < 0:
        raise ValueError("n must be non-negative")
    n_ret = int(round(n * retention_frac))
    counts = {b: 0 for b in MAIN_BUCKETS}
    counts[RETENTION_BUCKET] = n_ret
    n_main = n - n_ret
    raw = {b: n_main * BUCKET_SHARES[b] for b in MAIN_BUCKETS}
    for b in MAIN_BUCKETS:
        counts[b] = int(raw[b])
    remainder = n_main - sum(counts[b] for b in MAIN_BUCKETS)
    order = sorted(MAIN_BUCKETS, key=lambda b: (-(raw[b] - int(raw[b])), MAIN_BUCKETS.index(b)))
    for b in order[:remainder]:
        counts[b] += 1
    return counts


# ---- synthetic generators: math -------------------------------------------

_MODS = (7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)


def _gen_math(rng: random.Random) -> Tuple[str, str, Dict[str, Any], str, str]:
    kind = rng.choice(["quad_sym", "modpow", "noconn", "fraction", "linear_sys"])
    if kind == "quad_sym":
        s = rng.randint(3, 25)
        p = rng.randint(-20, 40)
        prompt = (
            f"Let r and s be the two roots of the quadratic equation x^2 - {s}x + ({p}) = 0. "
            "Compute r^2 + s^2. Give the final answer as an integer."
        )
        ans = s * s - 2 * p
        return prompt, f"synthetic:math/{kind}", {"kind": "math_exact", "answer": str(ans)}, str(ans), "math"
    if kind == "modpow":
        b = rng.randint(2, 15)
        e = rng.randint(20, 200)
        m = rng.choice(_MODS)
        ans = pow(b, e, m)
        prompt = (
            f"Compute the remainder when {b}^{e} is divided by {m}. "
            "Give the final answer as an integer."
        )
        return prompt, f"synthetic:math/{kind}", {"kind": "math_exact", "answer": str(ans)}, str(ans), "math"
    if kind == "noconn":
        n = rng.randint(8, 24)
        k = rng.randint(2, min(6, n // 2))
        ans = math.comb(n - k + 1, k)
        prompt = (
            f"How many subsets of size {k} of {{1, 2, ..., {n}}} contain no two consecutive integers? "
            "Give the final answer as an integer."
        )
        return prompt, f"synthetic:math/{kind}", {"kind": "math_exact", "answer": str(ans)}, str(ans), "math"
    if kind == "fraction":
        a, b = rng.randint(1, 9), rng.randint(2, 11)
        c, d = rng.randint(1, 9), rng.randint(2, 11)
        x, y = Fraction(a, b), Fraction(c, d)
        if x == y:
            y = Fraction(c + 1, d)
        res = (x + y) / (x - y)
        ans = f"{res.numerator}/{res.denominator}"
        prompt = (
            f"Let a = {a}/{b} and b = {c}/{d}. Compute the exact value of (a + b) / (a - b) "
            "as a reduced fraction p/q (write it as p/q)."
        )
        return prompt, f"synthetic:math/{kind}", {"kind": "math_exact", "answer": ans}, ans, "math"
    # linear_sys
    x = rng.choice([v for v in range(-9, 10) if v != 0])
    y = rng.choice([v for v in range(-9, 10) if v != 0])
    c1, c2 = 2 * x + 3 * y, 5 * x - y
    ans = x + y
    prompt = (
        f"Solve the system of equations 2x + 3y = {c1} and 5x - y = {c2} for the ordered pair (x, y). "
        "Report the value of x + y as an integer."
    )
    return prompt, f"synthetic:math/{kind}", {"kind": "math_exact", "answer": str(ans)}, str(ans), "math"


# ---- synthetic generators: logic ------------------------------------------


def _render_zebra_clue(clue: Sequence[str]) -> str:
    kind = clue[0]
    if kind == "pos":
        _, attr, value, pos = clue
        return f"House {pos} (counting 1, 2, 3 from the left) has {attr} {value}."
    if kind == "eq":
        _, a1, v1, a2, v2 = clue
        return f"The person whose {a1} is {v1} has {a2} {v2}."
    if kind == "neq":
        _, a1, v1, a2, v2 = clue
        return f"The person whose {a1} is {v1} does not have {a2} {v2}."
    if kind == "adj":
        _, a1, v1, a2, v2 = clue
        return f"The person whose {a1} is {v1} lives next to the person whose {a2} is {v2}."
    raise ValueError(kind)


def _gen_logic_zebra(rng: random.Random) -> Tuple[str, str, Dict[str, Any], str, str]:
    attrs = {
        "color": ["red", "blue", "green"],
        "pet": ["cat", "dog", "fish"],
        "drink": ["tea", "milk", "water"],
    }
    for _ in range(50):
        sol = {a: rng.sample(vals, len(vals)) for a, vals in attrs.items()}
        cands: List[List[Any]] = []
        for attr, vals in attrs.items():
            for v in vals:
                cands.append(["pos", attr, v, sol[attr].index(v) + 1])
        for a1, a2 in itertools.permutations(attrs, 2):
            for v1 in attrs[a1]:
                for v2 in attrs[a2]:
                    same = sol[a1].index(v1) == sol[a2].index(v2)
                    cands.append(["eq" if same else "neq", a1, v1, a2, v2])
                    if abs(sol[a1].index(v1) - sol[a2].index(v2)) == 1:
                        cands.append(["adj", a1, v1, a2, v2])
        rng.shuffle(cands)
        clues: List[List[Any]] = []
        puzzle = {"houses": 3, "attributes": attrs, "clues": clues}
        nsol = len(solve_zebra(puzzle, max_solutions=1000))
        for c in cands:
            if nsol == 1 and len(clues) >= 2:
                break
            trial = clues + [c]
            puzzle["clues"] = trial
            n2 = len(solve_zebra(puzzle, max_solutions=1000))
            if n2 < nsol:
                clues.append(c)
                nsol = n2
            elif nsol == 1 and len(clues) < 2:
                clues.append(c)
        puzzle["clues"] = clues
        if len(solve_zebra(puzzle, max_solutions=2)) != 1:
            continue
        given_attr = rng.choice(["drink", "color", "pet"])
        given_value = rng.choice(attrs[given_attr])
        ask_attr = rng.choice([a for a in attrs if a != given_attr])
        idx = sol[given_attr].index(given_value)
        expected = sol[ask_attr][idx]
        clue_txt = "\n".join(f"- {_render_zebra_clue(c)}" for c in clues)
        prompt = (
            "There are 3 houses in a row, numbered 1, 2, 3 from left to right. Each house has exactly one "
            "color (red, blue, green), one pet (cat, dog, fish), and one drink (tea, milk, water).\n"
            f"Clues:\n{clue_txt}\n\n"
            f"What is the {ask_attr} of the person who has {given_attr} {given_value}? "
            "Answer with a single word."
        )
        spec = {
            "kind": "logic_zebra",
            "puzzle": puzzle,
            "question": {"given_attr": given_attr, "given_value": given_value, "ask_attr": ask_attr},
        }
        return prompt, "synthetic:logic/zebra", spec, expected, "logic"
    raise RuntimeError("zebra generator could not build a unique puzzle")


def _gen_logic_exec(rng: random.Random) -> Tuple[str, str, Dict[str, Any], str, str]:
    kind = rng.choice(["bitmask", "mod_prefix", "stack"])
    if kind == "bitmask":
        ops = [(rng.choice(["SET", "TOGGLE", "CLEAR", "SHIFT"]), rng.randint(0, 5)) for _ in range(rng.randint(4, 7))]
        init = rng.randint(1, 31)
        code = (
            "def run_fsm(mask, ops):\n"
            "    for op, k in ops:\n"
            "        if op == 'SET':\n"
            "            mask |= (1 << k)\n"
            "        elif op == 'TOGGLE':\n"
            "            mask ^= (1 << k)\n"
            "        elif op == 'CLEAR':\n"
            "            mask &= ~(1 << k)\n"
            "        elif op == 'SHIFT':\n"
            "            mask = ((mask << 1) | (mask & 1)) & 0x3F\n"
            "    return mask\n\n"
            f"final = run_fsm({init}, {ops!r})\n"
        )
    elif kind == "mod_prefix":
        arr = [rng.randint(1, 9) for _ in range(rng.randint(5, 9))]
        m = rng.choice([3, 5, 7])
        code = (
            "def total(arr, m):\n"
            "    acc = 0\n"
            "    seen = {}\n"
            "    count = 0\n"
            "    for x in arr:\n"
            "        acc = (acc + x) % m\n"
            "        count += seen.get(acc, 0)\n"
            "        if acc == 0:\n"
            "            count += 1\n"
            "        seen[acc] = seen.get(acc, 0) + 1\n"
            "    return count\n\n"
            f"final = total({arr!r}, {m})\n"
        )
    else:
        arr = [rng.randint(1, 20) for _ in range(rng.randint(5, 9))]
        code = (
            "def residual(seq):\n"
            "    st = []\n"
            "    for x in seq:\n"
            "        while st and st[-1] <= x:\n"
            "            st.pop()\n"
            "        st.append(x)\n"
            "    return sum(st) * 10 + len(st)\n\n"
            f"final = residual({arr!r})\n"
        )
    ns: Dict[str, Any] = {}
    exec(code, ns, ns)
    expected = str(ns["final"])
    prompt = (
        "Trace the Python snippet below exactly as written and report the value of `final`.\n\n"
        f"```python\n{code}```\n\nReport `final` as an integer."
    )
    spec = {"kind": "logic_exec", "code": code, "var": "final"}
    return prompt, f"synthetic:logic/{kind}", spec, expected, "logic"


# ---- synthetic generators: coding bug-fix ---------------------------------

_BUGFIX_TEMPLATES = ("rotate_right", "merge_intervals", "normalize_path")


def _bugfix_template(name: str) -> Tuple[str, str, str]:
    if name == "rotate_right":
        buggy = (
            "def rotate_right(nums, k):\n"
            "    n = len(nums)\n"
            "    if n == 0:\n"
            "        return []\n"
            "    return nums[-k:] + nums[:-k]\n"
        )
        gold = (
            "def rotate_right(nums, k):\n"
            "    n = len(nums)\n"
            "    if n == 0:\n"
            "        return []\n"
            "    k %= n\n"
            "    if k == 0:\n"
            "        return list(nums)\n"
            "    return nums[-k:] + nums[:-k]\n"
        )
        tests = (
            "assert rotate_right([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]\n"
            "assert rotate_right([1, 2, 3], 5) == [2, 3, 1]\n"
            "assert rotate_right([], 3) == []\n"
            "assert rotate_right([1, 2], 0) == [1, 2]\n"
            "assert rotate_right([7, 8, 9], 3) == [7, 8, 9]\n"
        )
    elif name == "merge_intervals":
        buggy = (
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    out = []\n"
            "    for s, e in sorted(intervals):\n"
            "        if out and s < out[-1][1]:\n"
            "            out[-1] = [out[-1][0], e]\n"
            "        else:\n"
            "            out.append([s, e])\n"
            "    return out\n"
        )
        gold = (
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    out = []\n"
            "    for s, e in sorted(intervals):\n"
            "        if out and s <= out[-1][1]:\n"
            "            out[-1] = [out[-1][0], max(out[-1][1], e)]\n"
            "        else:\n"
            "            out.append([s, e])\n"
            "    return out\n"
        )
        tests = (
            "assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]\n"
            "assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]\n"
            "assert merge_intervals([[1, 10], [2, 3], [4, 5]]) == [[1, 10]]\n"
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[2, 2], [2, 3]]) == [[2, 3]]\n"
        )
    else:
        buggy = (
            "def normalize_path(parts):\n"
            "    stack = []\n"
            "    for p in parts:\n"
            "        if p in ('', '.'):\n"
            "            continue\n"
            "        if p == '..':\n"
            "            stack.pop()\n"
            "        else:\n"
            "            stack.append(p)\n"
            "    return '/' + '/'.join(stack)\n"
        )
        gold = (
            "def normalize_path(parts):\n"
            "    stack = []\n"
            "    for p in parts:\n"
            "        if p in ('', '.'):\n"
            "            continue\n"
            "        if p == '..':\n"
            "            if stack:\n"
            "                stack.pop()\n"
            "        else:\n"
            "            stack.append(p)\n"
            "    return '/' + '/'.join(stack)\n"
        )
        tests = (
            "assert normalize_path(['a', 'b', '..', 'c']) == '/a/c'\n"
            "assert normalize_path(['..', 'a']) == '/a'\n"
            "assert normalize_path(['a', '.', 'b', '..', '..']) == '/'\n"
            "assert normalize_path([]) == '/'\n"
        )
    return buggy, gold, tests


def _eval_in(code: str, expr: str) -> Any:
    ns: Dict[str, Any] = {}
    exec(code, ns, ns)
    return eval(expr, ns, ns)


def _gen_bugfix(rng: random.Random) -> Tuple[str, str, Dict[str, Any], str, str]:
    name = rng.choice(_BUGFIX_TEMPLATES)
    buggy, gold, tests = _bugfix_template(name)
    if name == "rotate_right":
        arr = [rng.randint(1, 9) for _ in range(rng.randint(3, 6))]
        k = rng.randint(4, 20)
        exp = _eval_in(gold, f"rotate_right({arr!r}, {k})")
        tests += f"assert rotate_right({arr!r}, {k}) == {exp!r}\n"
    elif name == "merge_intervals":
        ivs = sorted(
            [s, s + rng.randint(0, 4)] for s in (rng.randint(0, 12) for _ in range(rng.randint(3, 5)))
        )
        exp = _eval_in(gold, f"merge_intervals({ivs!r})")
        tests += f"assert merge_intervals({ivs!r}) == {exp!r}\n"
    else:
        parts = [rng.choice(["a", "b", "c", "..", ".", ""]) for _ in range(rng.randint(4, 7))]
        exp = _eval_in(gold, f"normalize_path({parts!r})")
        tests += f"assert normalize_path({parts!r}) == {exp!r}\n"
    prompt = (
        f"The Python function `{name}` below has a bug: the test assertions fail on the current code. "
        "Fix the function so every assertion passes. Return the corrected function in a single "
        "```python code block.\n\n"
        f"```python\n{buggy}```\n\n"
        f"Tests:\n```python\n{tests}```"
    )
    spec = {"kind": "code_bugfix", "buggy": buggy, "tests": tests}
    return prompt, f"synthetic:coding_bugfix/{name}", spec, f"```python\n{gold}```", "coding_bugfix"


# ---- synthetic generators: coding algorithm -------------------------------


def _algo_template(name: str) -> Tuple[str, str, str, str]:
    if name == "count_pairs":
        naive = (
            "def count_pairs(nums, target):\n"
            "    n = len(nums)\n"
            "    c = 0\n"
            "    for i in range(n):\n"
            "        for j in range(i + 1, n):\n"
            "            if nums[i] + nums[j] == target:\n"
            "                c += 1\n"
            "    return c\n"
        )
        fast = (
            "def count_pairs(nums, target):\n"
            "    from collections import Counter\n"
            "    c = 0\n"
            "    seen = Counter()\n"
            "    for x in nums:\n"
            "        c += seen[target - x]\n"
            "        seen[x] += 1\n"
            "    return c\n"
        )
        tests = (
            "assert count_pairs([1, 2, 3, 4], 5) == 2\n"
            "assert count_pairs([1, 1, 1], 2) == 3\n"
            "assert count_pairs([], 3) == 0\n"
            "assert count_pairs([0, 0, 0, 0], 0) == 6\n"
        )
        bench = "nums = [i % 500 for i in range(4000)]\n_r = count_pairs(nums, 700)\n"
    elif name == "pairwise_abs_sum":
        naive = (
            "def pairwise_abs_sum(nums):\n"
            "    total = 0\n"
            "    n = len(nums)\n"
            "    for i in range(n):\n"
            "        for j in range(i + 1, n):\n"
            "            total += abs(nums[i] - nums[j])\n"
            "    return total\n"
        )
        fast = (
            "def pairwise_abs_sum(nums):\n"
            "    s = sorted(nums)\n"
            "    total = 0\n"
            "    prefix = 0\n"
            "    for i, x in enumerate(s):\n"
            "        total += x * i - prefix\n"
            "        prefix += x\n"
            "    return total\n"
        )
        tests = (
            "assert pairwise_abs_sum([1, 2, 3]) == 4\n"
            "assert pairwise_abs_sum([5]) == 0\n"
            "assert pairwise_abs_sum([]) == 0\n"
            "assert pairwise_abs_sum([1, 3, 6]) == 10\n"
        )
        bench = "nums = [(i * 37) % 1000 for i in range(4000)]\n_r = pairwise_abs_sum(nums)\n"
    else:
        naive = (
            "def longest_unique(s):\n"
            "    best = 0\n"
            "    for i in range(len(s)):\n"
            "        seen = set()\n"
            "        for j in range(i, len(s)):\n"
            "            if s[j] in seen:\n"
            "                break\n"
            "            seen.add(s[j])\n"
            "            best = max(best, j - i + 1)\n"
            "    return best\n"
        )
        fast = (
            "def longest_unique(s):\n"
            "    last = {}\n"
            "    left = 0\n"
            "    best = 0\n"
            "    for right, ch in enumerate(s):\n"
            "        if ch in last and last[ch] >= left:\n"
            "            left = last[ch] + 1\n"
            "        last[ch] = right\n"
            "        best = max(best, right - left + 1)\n"
            "    return best\n"
        )
        tests = (
            "assert longest_unique('abcabcbb') == 3\n"
            "assert longest_unique('') == 0\n"
            "assert longest_unique('bbbbb') == 1\n"
            "assert longest_unique('pwwkew') == 3\n"
            "assert longest_unique('abcdef') == 6\n"
        )
        bench = "s = 'abcdefghijklmnopqrstuvwxyz' * 80\n_r = longest_unique(s)\n"
    return naive, fast, tests, bench


_ALGO_TEMPLATES = ("count_pairs", "pairwise_abs_sum", "longest_unique")


def _gen_algorithm(rng: random.Random) -> Tuple[str, str, Dict[str, Any], str, str]:
    name = rng.choice(_ALGO_TEMPLATES)
    naive, fast, tests, bench = _algo_template(name)
    if name == "count_pairs":
        nums = [rng.randint(0, 9) for _ in range(rng.randint(6, 10))]
        target = rng.randint(3, 12)
        exp = _eval_in(fast, f"count_pairs({nums!r}, {target})")
        tests += f"assert count_pairs({nums!r}, {target}) == {exp!r}\n"
    elif name == "pairwise_abs_sum":
        nums = [rng.randint(0, 20) for _ in range(rng.randint(4, 7))]
        exp = _eval_in(fast, f"pairwise_abs_sum({nums!r})")
        tests += f"assert pairwise_abs_sum({nums!r}) == {exp!r}\n"
    else:
        s = "".join(rng.choice("abcde") for _ in range(rng.randint(6, 12)))
        exp = _eval_in(fast, f"longest_unique({s!r})")
        tests += f"assert longest_unique({s!r}) == {exp!r}\n"
    prompt = (
        f"The function `{name}` below is correct but too slow for large inputs. Write a more efficient "
        "implementation with the same behaviour: it must pass all tests and run at least 2x faster than "
        "the current version on large inputs. Return the new function in a single ```python code block.\n\n"
        f"```python\n{naive}```\n\n"
        f"Tests:\n```python\n{tests}```"
    )
    spec = {"kind": "code_algorithm", "naive": naive, "tests": tests, "bench": bench, "min_speedup": 2.0}
    return prompt, f"synthetic:coding_algorithm/{name}", spec, f"```python\n{fast}```", "coding_algorithm"


# ---- synthetic generators: agent / tool -----------------------------------

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "search_notes",
        "description": "Search saved notes for a query.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "get_weather",
        "description": "Current forecast for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "units": {"type": "string", "enum": ["c", "f"]}},
            "required": ["city"],
        },
    },
    {
        "name": "list_events",
        "description": "List calendar events for a day.",
        "parameters": {
            "type": "object",
            "properties": {"day": {"type": "string"}},
            "required": ["day"],
        },
    },
    {
        "name": "create_reminder",
        "description": "Create a reminder with a title and a due day.",
        "parameters": {
            "type": "object",
            "properties": {"title": {"type": "string"}, "due": {"type": "string"}},
            "required": ["title", "due"],
        },
    },
    {
        "name": "post_summary",
        "description": "Post a short summary to a channel.",
        "parameters": {
            "type": "object",
            "properties": {"channel": {"type": "string"}, "count": {"type": "integer"}},
            "required": ["channel", "count"],
        },
    },
]

_CITIES = ("Ottawa", "Montreal", "Kingston", "Halifax", "Winnipeg")
_QUERIES = ("passport renewal", "winter tires", "recipe binder", "tax slips", "book list")
_TITLES = ("pack the car", "call the dentist", "send the invoice", "renew the library card")
_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
_CHANNELS = ("family", "planning", "work")


def _gen_agent_tool(rng: random.Random) -> Tuple[str, str, Dict[str, Any], str, str]:
    city = rng.choice(_CITIES)
    query = rng.choice(_QUERIES)
    title = rng.choice(_TITLES)
    day = rng.choice(_DAYS)
    channel = rng.choice(_CHANNELS)
    request = (
        "Plan my morning step by step with the tools below:\n"
        f"1. search my notes for '{query}';\n"
        f"2. check the weather in {city};\n"
        f"3. list my events for {day};\n"
        f"4. create a reminder titled '{title}' due on {day};\n"
        f"5. finish with a one-line summary for the #{channel} channel that mentions {city}.\n"
    )
    prompt = (
        request
        + "\nTools (JSON schemas):\n```json\n"
        + json_dumps(TOOL_SCHEMAS)
        + "```\n\nRespond with exactly one JSON object of the form "
        '{"tool_calls": [{"name": "...", "arguments": {...}}, ...], "final": {"summary": "..."}} '
        "and nothing else."
    )
    spec = {
        "kind": "agent_structural",
        "tools": TOOL_SCHEMAS,
        "required_calls": [
            {"name": "search_notes", "args": {"query": query}},
            {"name": "get_weather", "args": {"city": city}},
            {"name": "list_events", "args": {"day": day}},
            {"name": "create_reminder", "args": {"title": title, "due": day}},
        ],
        "ordered_pairs": [
            ["search_notes", "get_weather"],
            ["get_weather", "create_reminder"],
            ["list_events", "create_reminder"],
        ],
        "must_start_with": "search_notes",
        "min_calls": 4,
        "max_calls": 6,
        "final_required_keys": ["summary"],
        "final_must_mention": [city],
    }
    reference = {
        "tool_calls": [
            {"name": "search_notes", "arguments": {"query": query}},
            {"name": "get_weather", "arguments": {"city": city, "units": "c"}},
            {"name": "list_events", "arguments": {"day": day}},
            {"name": "create_reminder", "arguments": {"title": title, "due": day}},
        ],
        "final": {"summary": f"Notes searched, {city} weather checked, {day} events listed, reminder set."},
    }
    return prompt, "synthetic:agent_tool/plan_morning", spec, json_dumps(reference), "agent_tool"


def json_dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, indent=2, sort_keys=False)


# ---- synthetic generators: retention --------------------------------------

_RET_TEMPLATES = (
    "Explain in {n} plain sentences why {thing} matters, as if talking to {audience}.",
    "Rewrite this sentence to be more concise: '{sentence}' Keep it under {n} words and keep the meaning.",
    "Write a short, friendly {n}-line reply to a colleague who {situation}. The reader is {audience}.",
    "Give {n} quick bullet points on how to {task}, for {audience}.",
    "What is the difference between {a} and {b}? Answer in {n} sentences for {audience}.",
)
_THINGS = ("backing up photos", "flossing daily", "a weekly review", "checking smoke alarms")
_SENTENCES = (
    "In the event that the meeting should happen to be cancelled due to unforeseen circumstances, we will be sure to inform everyone as soon as it is possible to do so.",
    "The report, which was written by the team over the course of several weeks, was finally submitted to the manager on Friday afternoon.",
)
_SITUATIONS = (
    "is sick and has a deadline tomorrow",
    "is starting a new role next week",
    "asked for feedback on a short draft",
)
_TASKS = ("organize a digital photo library", "plan a simple weekly meal menu", "prepare for a short trip")
_AB = (("a fixed-rate mortgage", "a variable-rate mortgage"), ("a stock", "a bond"), ("a visa", "a passport"))


_AUDIENCES = (
    "a beginner",
    "a busy parent",
    "a new teammate",
    "a first-time visitor",
    "a student",
)


def _gen_retention(rng: random.Random) -> Tuple[str, str, Dict[str, Any], str, str]:
    tpl = rng.choice(_RET_TEMPLATES)
    audience = rng.choice(_AUDIENCES)
    n_items = rng.choice([2, 3, 4])
    if "{thing}" in tpl:
        prompt = tpl.format(thing=rng.choice(_THINGS), n=n_items, audience=audience)
    elif "{sentence}" in tpl:
        prompt = tpl.format(sentence=rng.choice(_SENTENCES), n=rng.randint(12, 25), audience=audience)
    elif "{situation}" in tpl:
        prompt = tpl.format(situation=rng.choice(_SITUATIONS), n=n_items, audience=audience)
    elif "{task}" in tpl:
        prompt = tpl.format(task=rng.choice(_TASKS), n=n_items, audience=audience)
    else:
        a, b = rng.choice(_AB)
        prompt = tpl.format(a=a, b=b, n=n_items, audience=audience)
    return prompt, "synthetic:retention/chat", {"kind": "retention"}, "", RETENTION_BUCKET


_GENERATORS = {
    "math": _gen_math,
    "logic": lambda rng: (_gen_logic_zebra(rng) if rng.random() < 0.5 else _gen_logic_exec(rng)),
    "coding_bugfix": _gen_bugfix,
    "coding_algorithm": _gen_algorithm,
    "agent_tool": _gen_agent_tool,
    RETENTION_BUCKET: _gen_retention,
}


def generate_one(bucket: str, rng: random.Random) -> TaskItem:
    """Generate one item for `bucket`; the 5-tuple is (prompt, source, verify, reference, task)."""
    prompt, source, verify, reference, task = _GENERATORS[bucket](rng)
    return TaskItem(task=task, prompt=prompt, source=source, verify=verify, reference_answer=reference)


# ---- sampling --------------------------------------------------------------


def sample_tasks(
    n: int,
    seed: int = SEED,
    retention_frac: float = RETENTION_FRAC_DEFAULT,
    buckets: Optional[Sequence[str]] = None,
) -> List[TaskItem]:
    """Deterministic seeded sample: `n` items across the buckets of `bucket_counts`.

    Items are ordered by bucket (main buckets in share order, then retention); each bucket has its own
    rng derived from `seed`, so the mix is reproducible and independent of the total `n` for a fixed
    bucket count.  Duplicate prompts inside a bucket are skipped.
    """
    counts = bucket_counts(n, retention_frac)
    if buckets is not None:
        counts = {b: counts.get(b, 0) for b in buckets if b in counts}
    items: List[TaskItem] = []
    for bucket in list(MAIN_BUCKETS) + [RETENTION_BUCKET]:
        need = counts.get(bucket, 0)
        if need <= 0:
            continue
        rng = random.Random(f"{seed}:{bucket}")
        seen: set = set()
        made = 0
        attempts = 0
        while made < need:
            attempts += 1
            if attempts > need * 20:
                raise RuntimeError(f"bucket {bucket}: could not generate {need} unique items")
            item = generate_one(bucket, rng)
            h = item.prompt_hash()
            if h in seen:
                continue
            seen.add(h)
            items.append(item)
            made += 1
    return items


def pool_report() -> Dict[str, Any]:
    return {
        "buckets": {b: {"share": s, "generator": "synthetic"} for b, s in BUCKET_SHARES.items()},
        "retention": {"frac_default": RETENTION_FRAC_DEFAULT, "frac_range": list(RETENTION_FRAC_RANGE)},
        "external_pools": EXTERNAL_POOLS,
        "benchmarks_for_dedup": list(BENCHMARK_SETS),
        "downloads_needed": [p["hf"] for p in EXTERNAL_POOLS],
        "downloads_performed": False,
    }
