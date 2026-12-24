"""Deterministic verifiers for the looped-Glimmer SFT pipeline (plan §2.1, §2.2).

`verify(spec, answer, reasoning="")` dispatches on `spec["kind"]`:

  math_exact      exact answer / sympy equality (integers, rationals, simple algebraic expressions)
  logic_zebra     brute-force solver over a small zebra puzzle; unique solution required
  logic_exec      re-runs a Python snippet in a subprocess and compares the reported integer value
  code_bugfix     AST parse + subprocess tests: buggy fails, candidate passes (fail-before/pass-after)
  code_algorithm  subprocess tests + timing: candidate passes and is >= min_speedup faster than naive
  agent_structural structural validator for tool-call traces (JSON, schema, required calls, order)
  retention       non-empty answer for the retention slice

The verifier never trusts a stored label for logic/code items: it recomputes the answer from the spec.
All Python execution is isolated (`python -I -c`) with a timeout. No network access.
"""

from __future__ import annotations

import ast
import itertools
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import sympy

PYTHON_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
INT_RE = re.compile(r"-?\d+")

SUB_TIMEOUT_S = 4.0
ALGO_TIMEOUT_S = 15.0
MAX_ANSWER_CHARS = 20000


@dataclass
class VerifierResult:
    ok: bool
    verifier: str
    detail: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "verifier": self.verifier, "detail": self.detail}


# ---- shared code helpers ---------------------------------------------------


def has_valid_python(answer: str) -> bool:
    """Every fenced python block must parse (loopedqwen `_has_valid_python`)."""
    blocks = PYTHON_BLOCK_RE.findall(answer or "")
    for b in blocks:
        if len(b.strip()) < 8:
            continue
        try:
            ast.parse(b)
        except SyntaxError:
            return False
    return True


def extract_python_code(answer: str) -> Tuple[Optional[str], str]:
    """The candidate solution: the joined fenced python blocks, else the whole answer if it parses."""
    answer = answer or ""
    blocks = PYTHON_BLOCK_RE.findall(answer)
    if blocks:
        code = "\n\n".join(b for b in blocks if b.strip())
        try:
            ast.parse(code)
        except SyntaxError as exc:
            return None, f"fenced python does not parse: {exc}"
        return code, "fenced"
    stripped = answer.strip()
    if not stripped:
        return None, "empty answer"
    try:
        ast.parse(stripped)
    except SyntaxError as exc:
        return None, f"no python code block and answer is not python: {exc}"
    return stripped, "bare"


def extract_python_blocks(answer: str) -> List[str]:
    return [b for b in PYTHON_BLOCK_RE.findall(answer or "") if b.strip()]


def run_py_subprocess(script: str, timeout_s: float = SUB_TIMEOUT_S) -> Tuple[bool, str, float]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        dt = time.perf_counter() - t0
        return proc.returncode == 0, (proc.stdout + proc.stderr).strip(), dt
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT", timeout_s


# ---- math ------------------------------------------------------------------

_WHOLE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_+-]*\s*\n?(.*?)\n?```$", re.DOTALL)
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_UNDERSCORE_BOLD_RE = re.compile(r"__(.+?)__", re.DOTALL)
_FRAC_RE = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_SQRT_RE = re.compile(r"\\sqrt\s*\{([^{}]*)\}")
_TRAILING_PUNCT_RE = re.compile(r"[.;,]+$")
_LATEX_WRAP_CMDS = ("boxed", "fbox", "text", "mathrm", "mathbf", "mathit")


def _matching_brace(text: str, open_idx: int) -> Optional[int]:
    """Index of the `}` closing the `{` at open_idx (brace-balanced), or None."""
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def extract_boxed(text: str) -> Optional[str]:
    """Payload of the last \\boxed{...} (brace-balanced, so \\boxed{\\frac{1}{2}} survives)."""
    found: Optional[str] = None
    for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        start = m.end() - 1
        end = _matching_brace(text, start)
        if end is not None:
            found = text[start + 1 : end]
    return found


def _unwrap_latex_commands(text: str) -> str:
    """\\boxed{..} / \\text{..} / \\mathbf{..} … wrapping the whole string -> the inner text."""
    t = text.strip()
    changed = True
    while changed:
        changed = False
        for cmd in _LATEX_WRAP_CMDS:
            prefix = "\\" + cmd
            if not t.startswith(prefix):
                continue
            rest = t[len(prefix) :].lstrip()
            if rest.startswith("{"):
                end = _matching_brace(rest, 0)
                if end == len(rest) - 1:
                    t = rest[1:end].strip()
                    changed = True
                    break
    return t


def _strip_math_delims(text: str) -> str:
    t = text.strip()
    for left, right in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")):
        if t.startswith(left) and t.endswith(right) and len(t) >= len(left) + len(right) + 1:
            return t[len(left) : len(t) - len(right)].strip()
    return t


def normalize_answer(text: str) -> str:
    """Strip presentation-only wrapping before exact matching (markdown, fences, LaTeX, punctuation).

    Removes: a code fence around the whole answer, inline backticks, `**bold**` / `__bold__` emphasis,
    a wrapping `\\boxed{..}` / `\\text{..}` / `\\mathbf{..}` and `$..$` / `\\(..\\)` delimiters, LaTeX
    spacing commands (`\\,`, `\\;`, `\\!`, `\\quad`, `\\left`/`\\right`), `\\frac{a}{b}` -> `((a)/(b))`,
    `\\sqrt{a}` -> `sqrt(a)`,
    and trailing `.` `;` `,` plus surrounding whitespace.  Only formatting goes; the value is untouched,
    so a wrong answer stays wrong.
    """
    t = (text or "").strip()
    m = _WHOLE_FENCE_RE.match(t)
    if m:
        t = m.group(1).strip()
    t = t.replace("`", "").strip()
    changed = True
    while changed:
        changed = False
        for pat in (_BOLD_RE, _UNDERSCORE_BOLD_RE):
            new = pat.sub(lambda mm: mm.group(1), t)
            if new != t:
                t, changed = new, True
        t = t.strip()
        new = _unwrap_latex_commands(t)
        if new != t:
            t, changed = new, True
        new = _strip_math_delims(t)
        if new != t:
            t, changed = new, True
        new = _TRAILING_PUNCT_RE.sub("", t).strip()
        if new != t:
            t, changed = new, True
    t = re.sub(r"\\(?:left|right)\b", "", t)
    t = re.sub(r"\\(?:,|;|!|:|qquad|quad|\s)", "", t)
    prev = None
    while prev != t:  # nested \frac{a}{b} inside \frac
        prev, t = t, _FRAC_RE.sub(lambda mm: f"(({mm.group(1)})/({mm.group(2)}))", t)
    t = _SQRT_RE.sub(lambda mm: f"sqrt({mm.group(1)})", t)
    t = re.sub(r"(?<=[0-9])\s+(?=sqrt\()", "*", t)  # 5\sqrt{2} -> 5*sqrt(2) for sympy
    return t.strip().rstrip(".;, ").strip()


def extract_math_answer(answer: str) -> str:
    answer = normalize_answer(answer)
    boxed = extract_boxed(answer)
    if boxed is not None:
        cand = boxed
    else:
        lines = [l.strip() for l in answer.splitlines() if l.strip()]
        cand = lines[-1] if lines else ""
        cand = re.sub(r"^(the\s+)?(final\s+)?answer\s*(is|:|=)?\s*", "", cand, flags=re.IGNORECASE)
    return normalize_answer(cand)


def _sympy_parse(text: str) -> Optional[sympy.Expr]:
    t = text.strip().strip("$").replace("\\,", "").replace(" ", "")
    t = t.replace("^", "**")
    if not t or len(t) > 80:
        return None
    if not re.fullmatch(r"[0-9a-zA-Z+\-*/().]+", t):
        return None
    try:
        return sympy.sympify(t, evaluate=True)
    except Exception:
        return None


def answers_equal(candidate: str, expected: str) -> bool:
    c = normalize_answer(candidate)
    e = normalize_answer(expected)
    if c == e:
        return True
    ce = _sympy_parse(c)
    ee = _sympy_parse(e)
    if ce is None or ee is None:
        return c.lower() == e.lower()
    try:
        return bool(sympy.simplify(ce - ee) == 0)
    except Exception:
        return False


def verify_math(spec: Dict[str, Any], answer: str) -> VerifierResult:
    cand = extract_math_answer(answer)
    expected = str(spec["answer"])
    if not cand:
        return VerifierResult(False, "math_exact", "no final answer found")
    ok = answers_equal(cand, expected)
    return VerifierResult(ok, "math_exact", f"candidate={cand!r} expected={expected!r}")


# ---- logic: zebra ----------------------------------------------------------

_ZEBRA_ATTRS = ("color", "pet", "drink")


def _zebra_holds(clue: Sequence[str], assign: Dict[str, List[str]]) -> bool:
    kind = clue[0]
    if kind == "pos":
        _, attr, value, pos = clue
        return assign[attr][int(pos) - 1] == value
    if kind == "eq":
        _, a1, v1, a2, v2 = clue
        return assign[a1].index(v1) == assign[a2].index(v2)
    if kind == "neq":
        _, a1, v1, a2, v2 = clue
        return assign[a1].index(v1) != assign[a2].index(v2)
    if kind == "adj":
        _, a1, v1, a2, v2 = clue
        return abs(assign[a1].index(v1) - assign[a2].index(v2)) == 1
    raise ValueError(f"unknown clue kind {kind!r}")


def solve_zebra(puzzle: Dict[str, Any], max_solutions: int = 5) -> List[Dict[str, str]]:
    """Enumerate assignments (one value per attribute per house) satisfying every clue."""
    attrs: Dict[str, List[str]] = puzzle["attributes"]
    names = list(attrs)
    n = int(puzzle["houses"])
    solutions: List[Dict[str, str]] = []
    for combo in itertools.product(*[itertools.permutations(attrs[a], n) for a in names]):
        assign = {a: list(vals) for a, vals in zip(names, combo)}
        if all(_zebra_holds(c, assign) for c in puzzle["clues"]):
            solutions.append({a: assign[a] for a in names})
            if len(solutions) >= max_solutions:
                break
    return solutions


def _answer_choice(answer: str, vocab: Sequence[str]) -> Optional[str]:
    toks = re.findall(r"[a-z]+", (answer or "").lower())
    for t in reversed(toks):
        if t in vocab:
            return t
    return None


def verify_zebra(spec: Dict[str, Any], answer: str) -> VerifierResult:
    puzzle = spec["puzzle"]
    solutions = solve_zebra(puzzle, max_solutions=2)
    if len(solutions) != 1:
        return VerifierResult(False, "logic_zebra", f"puzzle has {len(solutions)} solutions (need 1)")
    sol = solutions[0]
    q = spec["question"]
    given_attr, given_value, ask_attr = q["given_attr"], q["given_value"], q["ask_attr"]
    idx = sol[given_attr].index(given_value)
    expected = sol[ask_attr][idx]
    cand = _answer_choice(answer, puzzle["attributes"][ask_attr])
    ok = cand == expected
    return VerifierResult(ok, "logic_zebra", f"candidate={cand!r} expected={expected!r}")


# ---- logic: execution trace ------------------------------------------------


def _last_int(text: str) -> Optional[int]:
    m = INT_RE.findall(text or "")
    return int(m[-1]) if m else None


def verify_exec(spec: Dict[str, Any], answer: str) -> VerifierResult:
    code = spec["code"]
    var = spec.get("var", "final")
    ok, out, _ = run_py_subprocess(f"{code}\nprint(repr({var}))\n")
    if not ok:
        return VerifierResult(False, "logic_exec", f"snippet failed: {out[:200]}")
    expected = out.strip()
    cand = _last_int(answer)
    try:
        exp_val = int(ast.literal_eval(expected))
    except Exception:
        return VerifierResult(False, "logic_exec", f"snippet printed non-integer: {expected[:80]}")
    if cand is None:
        return VerifierResult(False, "logic_exec", "no integer answer found")
    return VerifierResult(cand == exp_val, "logic_exec", f"candidate={cand} expected={exp_val}")


# ---- coding: bug-fix -------------------------------------------------------


def verify_bugfix_spec(spec: Dict[str, Any], answer: str) -> VerifierResult:
    code, how = extract_python_code(answer)
    if code is None:
        return VerifierResult(False, "code_bugfix", how)
    buggy, tests = spec["buggy"], spec["tests"]
    ok_buggy, out_buggy, _ = run_py_subprocess(buggy + "\n\n" + tests, timeout_s=3.0)
    if ok_buggy:
        return VerifierResult(False, "code_bugfix", "buggy code unexpectedly passed its tests")
    ok_cand, out_cand, _ = run_py_subprocess(code + "\n\n" + tests, timeout_s=4.0)
    if not ok_cand:
        return VerifierResult(False, "code_bugfix", f"candidate failed tests: {out_cand[-300:]}")
    return VerifierResult(True, "code_bugfix", f"{how} code passes tests; buggy failed as expected")


# ---- coding: algorithm / perf ---------------------------------------------


def _bench_seconds(code: str, bench: str, timeout_s: float) -> Optional[float]:
    script = (
        "import time\n"
        + code
        + "\n_t0 = time.perf_counter()\n"
        + bench
        + "\n_t1 = time.perf_counter()\n"
        + "print('BENCH=%.6f' % (_t1 - _t0))\n"
    )
    ok, out, _ = run_py_subprocess(script, timeout_s=timeout_s)
    if not ok or "BENCH=" not in out:
        return None
    try:
        return float(out.split("BENCH=")[-1].splitlines()[0])
    except ValueError:
        return None


def verify_algorithm_spec(spec: Dict[str, Any], answer: str) -> VerifierResult:
    code, how = extract_python_code(answer)
    if code is None:
        return VerifierResult(False, "code_algorithm", how)
    tests, bench = spec["tests"], spec["bench"]
    naive = spec["naive"]
    min_speedup = float(spec.get("min_speedup", 2.0))
    ok_n, out_n, _ = run_py_subprocess(naive + "\n\n" + tests, timeout_s=4.0)
    if not ok_n:
        return VerifierResult(False, "code_algorithm", f"naive reference failed tests: {out_n[:200]}")
    ok_c, out_c, _ = run_py_subprocess(code + "\n\n" + tests, timeout_s=4.0)
    if not ok_c:
        return VerifierResult(False, "code_algorithm", f"candidate failed tests: {out_c[-300:]}")
    t_naive = _bench_seconds(naive, bench, timeout_s=ALGO_TIMEOUT_S)
    t_cand = _bench_seconds(code, bench, timeout_s=ALGO_TIMEOUT_S)
    if t_naive is None or t_cand is None:
        return VerifierResult(False, "code_algorithm", "benchmark failed to run")
    speedup = t_naive / max(t_cand, 1e-6)
    ok = speedup >= min_speedup
    return VerifierResult(
        ok, "code_algorithm", f"{how}: speedup={speedup:.2f}x (naive={t_naive:.4f}s cand={t_cand:.4f}s)"
    )


# ---- agent / tool structural validator ------------------------------------


_JSON_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def _schema_errors(name: str, args: Any, schema: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    if not isinstance(args, dict):
        return [f"{name}: arguments must be an object"]
    props = schema.get("properties", {})
    for req in schema.get("required", []):
        if req not in args:
            errs.append(f"{name}: missing required argument {req!r}")
    for k, v in args.items():
        if k not in props:
            errs.append(f"{name}: unknown argument {k!r}")
            continue
        want = props[k].get("type")
        if want in _JSON_TYPES:
            py = _JSON_TYPES[want]
            if isinstance(v, bool) and want in ("integer", "number"):
                errs.append(f"{name}: argument {k!r} must be {want}, got bool")
            elif not isinstance(v, py):
                errs.append(f"{name}: argument {k!r} must be {want}, got {type(v).__name__}")
            elif "enum" in props[k] and v not in props[k]["enum"]:
                errs.append(f"{name}: argument {k!r} not in enum {props[k]['enum']}")
    return errs


def parse_agent_trace(answer: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """The trace is a JSON object: `{"tool_calls": [{"name", "arguments"}], "final": {...}}`."""
    text = answer or ""
    blocks = JSON_BLOCK_RE.findall(text)
    if not blocks:
        # last {...} span in the answer
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            blocks = [text[start : end + 1]]
    if not blocks:
        return None, "no JSON object found"
    last_err = ""
    for b in reversed(blocks):
        try:
            obj = json.loads(b)
        except json.JSONDecodeError as exc:
            last_err = str(exc)
            continue
        if isinstance(obj, dict):
            return obj, "ok"
        last_err = "JSON is not an object"
    return None, f"invalid JSON: {last_err}"


def verify_agent_structural(spec: Dict[str, Any], answer: str) -> VerifierResult:
    obj, detail = parse_agent_trace(answer)
    if obj is None:
        return VerifierResult(False, "agent_structural", detail)
    tools = {t["name"]: t for t in spec["tools"]}
    calls = obj.get("tool_calls")
    errs: List[str] = []
    if not isinstance(calls, list) or not calls:
        return VerifierResult(False, "agent_structural", "tool_calls must be a non-empty list")
    if len(calls) < int(spec.get("min_calls", 1)):
        errs.append(f"need at least {spec['min_calls']} calls, got {len(calls)}")
    if len(calls) > int(spec.get("max_calls", 12)):
        errs.append(f"too many calls ({len(calls)})")
    names: List[str] = []
    for i, call in enumerate(calls):
        if not isinstance(call, dict):
            errs.append(f"call {i}: not an object")
            continue
        name = call.get("name")
        if not isinstance(name, str) or name not in tools:
            errs.append(f"call {i}: unknown tool {name!r}")
            continue
        names.append(name)
        errs.extend(_schema_errors(f"call {i} ({name})", call.get("arguments", {}), tools[name]["parameters"]))
    if names and "must_start_with" in spec and names[0] != spec["must_start_with"]:
        errs.append(f"first call must be {spec['must_start_with']!r}, got {names[0]!r}")
    for pair in spec.get("ordered_pairs", []):
        a, b = pair[0], pair[1]
        if a in names and b in names and names.index(a) > names.index(b):
            errs.append(f"order: {a!r} must precede {b!r}")
        if a not in names:
            errs.append(f"missing required call {a!r}")
        elif b not in names:
            errs.append(f"missing required call {b!r}")
    for req in spec.get("required_calls", []):
        if not any(
            isinstance(c, dict)
            and c.get("name") == req["name"]
            and all(c.get("arguments", {}).get(k) == v for k, v in req.get("args", {}).items())
            for c in calls
        ):
            errs.append(f"missing required call {req['name']}({json.dumps(req.get('args', {}))})")
    for forbidden in spec.get("forbidden_calls", []):
        if forbidden in names:
            errs.append(f"forbidden call {forbidden!r} used")
    final = obj.get("final")
    if not isinstance(final, dict):
        errs.append("final must be an object")
    else:
        for key in spec.get("final_required_keys", []):
            if key not in final or final[key] in (None, "", [], {}):
                errs.append(f"final missing {key!r}")
        text = json.dumps(final).lower()
        for mention in spec.get("final_must_mention", []):
            if str(mention).lower() not in text:
                errs.append(f"final must mention {mention!r}")
    if errs:
        return VerifierResult(False, "agent_structural", "; ".join(errs[:6]))
    return VerifierResult(True, "agent_structural", f"{len(calls)} calls, schema + order ok")


# ---- retention -------------------------------------------------------------


def verify_retention(spec: Dict[str, Any], answer: str) -> VerifierResult:
    ok = bool((answer or "").strip())
    return VerifierResult(ok, "retention", "non-empty answer" if ok else "empty answer")


# ---- dispatch --------------------------------------------------------------


_DISPATCH = {
    "math_exact": verify_math,
    "logic_zebra": verify_zebra,
    "logic_exec": verify_exec,
    "code_bugfix": verify_bugfix_spec,
    "code_algorithm": verify_algorithm_spec,
    "agent_structural": verify_agent_structural,
    "retention": verify_retention,
}


def verify(spec: Dict[str, Any], answer: str, reasoning: str = "") -> VerifierResult:
    if len(answer or "") > MAX_ANSWER_CHARS:
        return VerifierResult(False, str(spec.get("kind", "unknown")), "answer exceeds length cap")
    kind = spec.get("kind")
    fn = _DISPATCH.get(kind)
    if fn is None:
        return VerifierResult(False, str(kind), f"unknown verifier kind {kind!r}")
    try:
        return fn(spec, answer)
    except Exception as exc:  # a malformed spec must never crash the build
        return VerifierResult(False, str(kind), f"verifier error: {type(exc).__name__}: {exc}")
