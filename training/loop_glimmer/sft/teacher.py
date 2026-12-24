"""DeepSeek V4.1 Flash supervisor/teacher client (plan §2.1, §2.3).

Endpoint: http://192.168.68.75:8000/v1 (Spark pair Bree+Fiona, model id `deepseek-v4.1-flash`).
The teacher gets the task, the deterministic verifier result, and the Glummer trace, and returns one JSON
verdict:  {"verdict": "accept"|"fix"|"reject", "issues": [...],
           "corrected_reasoning": "...", "corrected_answer": "..."}  (the last two optional).

The client enforces a concurrency cap of 4 (the same serve answers the house agents), retries with backoff
on 429/5xx/transport errors, and honours an optional wall-clock time budget.  Transport is injectable so
tests never touch the network.
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_TEACHER_BASE_URL = "http://192.168.68.75:8000/v1"
DEFAULT_TEACHER_MODEL = "deepseek-v4.1-flash"
MAX_TEACHER_CONCURRENCY = 4
VERDICTS = ("accept", "fix", "reject")
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

Transport = Callable[[str, Dict[str, Any], float], Tuple[int, Dict[str, Any]]]


class TeacherError(RuntimeError):
    pass


class TeacherBudgetExceeded(TeacherError):
    pass


def build_teacher_messages(task: str, prompt: str, trace: str, verifier_result: Dict[str, Any]) -> List[Dict[str, str]]:
    system = (
        "You are the supervisor for a reasoning dataset. You receive a task, the candidate solution trace, "
        "and the deterministic verifier result. Judge the trace for soundness. Reply with ONE JSON object and "
        "nothing else, with keys: verdict (one of accept, fix, reject), issues (list of strings), "
        "corrected_reasoning (string, only when verdict is fix), corrected_answer (string, only when verdict "
        "is fix). accept = trace is sound and complete; fix = the approach is leaky or wrong but the item is "
        "salvageable, provide the corrected reasoning and the corrected final answer; reject = the task is "
        "broken or cannot be answered soundly."
    )
    user = (
        f"TASK ({task}):\n{prompt}\n\n"
        f"VERIFIER RESULT:\n{json.dumps(verifier_result, sort_keys=True)}\n\n"
        f"CANDIDATE TRACE:\n{trace}\n\n"
        "Return the JSON verdict now."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _extract_json_object(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        raise ValueError("empty teacher response")
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    candidates = [b for b in fenced if b.strip()]
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])
    last_err = "no JSON object in response"
    for c in candidates:
        try:
            obj = json.loads(c)
        except json.JSONDecodeError as exc:
            last_err = str(exc)
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"unparseable teacher JSON: {last_err}")


def parse_verdict(text: str) -> Dict[str, Any]:
    """Validate and normalize the teacher's JSON verdict. Raises ValueError when malformed."""
    obj = _extract_json_object(text)
    verdict = obj.get("verdict")
    if not isinstance(verdict, str) or verdict.strip().lower() not in VERDICTS:
        raise ValueError(f"verdict must be one of {VERDICTS}, got {verdict!r}")
    verdict = verdict.strip().lower()
    issues = obj.get("issues", [])
    if issues is None:
        issues = []
    if isinstance(issues, str):
        issues = [issues]
    if not isinstance(issues, list):
        raise ValueError("issues must be a list of strings")
    out: Dict[str, Any] = {"verdict": verdict, "issues": [str(i) for i in issues]}
    for key in ("corrected_reasoning", "corrected_answer"):
        v = obj.get(key)
        if v is not None and not isinstance(v, str):
            raise ValueError(f"{key} must be a string when present")
        if isinstance(v, str) and v.strip():
            out[key] = v.strip()
    if verdict == "fix" and not out.get("corrected_answer"):
        raise ValueError("verdict fix requires corrected_answer")
    return out


class TeacherClient:
    def __init__(
        self,
        base_url: str = DEFAULT_TEACHER_BASE_URL,
        model: str = DEFAULT_TEACHER_MODEL,
        api_key: Optional[str] = None,
        timeout: float = 180.0,
        max_concurrency: int = MAX_TEACHER_CONCURRENCY,
        max_retries: int = 3,
        backoff: float = 2.0,
        time_budget_s: Optional[float] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        reasoning_effort: Optional[str] = None,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
        transport: Optional[Transport] = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        clamp = min(max(int(max_concurrency), 1), MAX_TEACHER_CONCURRENCY)
        self.max_concurrency = clamp
        self.concurrency_clamped = clamp != max_concurrency
        self.max_retries = max_retries
        self.backoff = backoff
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.chat_template_kwargs = chat_template_kwargs
        self._transport = transport or self._http_transport
        self._sleep = sleep
        self._clock = clock
        self._sem = threading.Semaphore(clamp)
        self._lock = threading.Lock()
        self._deadline = None if time_budget_s is None else self._clock() + time_budget_s
        self.stats: Dict[str, Any] = {
            "calls": 0,
            "attempts": 0,
            "retries": 0,
            "invalid_verdicts": 0,
            "budget_exceeded": 0,
            "errors": 0,
        }

    # -- internals ---------------------------------------------------------

    def _http_transport(self, url: str, payload: Dict[str, Any], timeout: float) -> Tuple[int, Dict[str, Any]]:
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore") if hasattr(exc, "read") else ""
            try:
                parsed = json.loads(body) if body else {}
            except json.JSONDecodeError:
                parsed = {"error": body[:500]}
            return exc.code, parsed

    def _bump(self, key: str, n: int = 1) -> None:
        with self._lock:
            self.stats[key] = self.stats.get(key, 0) + n

    def _check_budget(self) -> None:
        if self._deadline is not None and self._clock() >= self._deadline:
            self._bump("budget_exceeded")
            raise TeacherBudgetExceeded("teacher time budget exhausted")

    def _payload(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = self.chat_template_kwargs
        return payload

    # -- public ------------------------------------------------------------

    def verdict(
        self,
        task: str,
        prompt: str,
        trace: str,
        verifier_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """One supervised verdict. Returns the parsed verdict plus `_meta` (model, usage, requested)."""
        self._check_budget()
        messages = build_teacher_messages(task, prompt, trace, verifier_result)
        payload = self._payload(messages)
        url = f"{self.base_url}/chat/completions"
        last_err = ""
        with self._sem:
            for attempt in range(self.max_retries + 1):
                self._check_budget()
                self._bump("attempts")
                if attempt:
                    self._bump("retries")
                try:
                    status, resp = self._transport(url, payload, self.timeout)
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    last_err = f"transport error: {exc}"
                    status, resp = 0, {}
                if status == 200 and isinstance(resp, dict):
                    try:
                        content = resp["choices"][0]["message"]["content"]
                    except (KeyError, IndexError, TypeError):
                        last_err = "response has no choices[0].message.content"
                    else:
                        try:
                            verdict = parse_verdict(content if isinstance(content, str) else "")
                        except ValueError as exc:
                            last_err = f"invalid verdict: {exc}"
                            self._bump("invalid_verdicts")
                        else:
                            self._bump("calls")
                            verdict["_meta"] = {
                                "requested_model": self.model,
                                "response_model": resp.get("model"),
                                "system_fingerprint": resp.get("system_fingerprint"),
                                "usage": resp.get("usage"),
                                "temperature": self.temperature,
                                "reasoning_effort": self.reasoning_effort,
                                "chat_template_kwargs": self.chat_template_kwargs,
                                "attempts": attempt + 1,
                            }
                            return verdict
                elif status in RETRY_STATUS or status == 0:
                    last_err = f"HTTP {status}"
                    if isinstance(resp, dict) and resp.get("error"):
                        last_err += f": {str(resp.get('error'))[:200]}"
                else:
                    self._bump("errors")
                    raise TeacherError(f"teacher request failed: HTTP {status}: {str(resp)[:300]}")
                if attempt < self.max_retries:
                    self._sleep(self.backoff * (2 ** attempt))
            self._bump("errors")
            raise TeacherError(f"teacher request failed after {self.max_retries + 1} attempts: {last_err}")

    def meta(self) -> Dict[str, Any]:
        return {
            "base_url": self.base_url,
            "model": self.model,
            "temperature": self.temperature,
            "max_concurrency": self.max_concurrency,
            "concurrency_clamped": self.concurrency_clamped,
            "reasoning_effort": self.reasoning_effort,
            "chat_template_kwargs": self.chat_template_kwargs,
            "stats": dict(self.stats),
        }
