"""On-policy Glummer sampler client for the :8011 OpenAI-compatible server (plan §2.1, §2.3).

The sampler is the assistant being trained: round 0 runs the zero-init loop adapter, which is the unlooped
tune (T=2 with zero gates/LoRA B == T=1).  Each call requests k samples (k = 4-8, temperature 0.8,
top_p 0.95) from `POST {base_url}/chat/completions`; when the server rejects n>1 (:8011 HTTP 400
"n: only 1 choice per request") the client falls back to k sequential n=1 requests.

`TraceSample.text` is the teacher-facing trace: when the server splits the think block into
`reasoning_content`, text is `"<think>{reasoning}</think>\n{answer}"` so the teacher sees the whole trace;
`reasoning` and `answer` stay separate for the stored item.

Identity recorded for provenance: base_url, model, sampling params, loop passes, and the adapter identity
(sha256 of the adapter file, or zero_init when no adapter path is given).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_SAMPLER_BASE_URL = "http://127.0.0.1:8011/v1"
DEFAULT_SAMPLER_MODEL = "amuse-glimmer-30b"
K_RANGE = (4, 8)
DEFAULT_TEMPERATURE = 0.8
DEFAULT_TOP_P = 0.95

THINK_RE = re.compile(r"<think>(.*?)</think>\s*(.*)", re.DOTALL | re.IGNORECASE)

Transport = Callable[[str, Dict[str, Any], float], Tuple[int, Dict[str, Any]]]


class SamplerError(RuntimeError):
    pass


def is_single_choice_400(status: int, resp: Any) -> bool:
    """The :8011 HTTP 400 for n>1: "n: only 1 choice per request, not 4"."""
    if status != 400:
        return False
    try:
        text = json.dumps(resp).lower()
    except (TypeError, ValueError):
        text = str(resp).lower()
    return "only 1 choice" in text


@dataclass
class TraceSample:
    text: str
    reasoning: str
    answer: str
    finish_reason: str = "stop"
    tokens: Optional[int] = None
    index: int = 0


def split_trace(text: str) -> Tuple[str, str]:
    """(reasoning, answer) from a Glummer trace; a `<think>...</think>` block splits it when present."""
    text = text or ""
    m = THINK_RE.search(text)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", text.strip()


def adapter_identity(path: Optional[str]) -> Dict[str, Any]:
    """Provenance for the loop adapter: path, size, sha256. No path = the zero-init adapter (round 0)."""
    if not path:
        return {"path": None, "sha256": None, "size": None, "zero_init": True}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"loop adapter not found: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"path": str(p), "sha256": h.hexdigest(), "size": p.stat().st_size, "zero_init": False}


class SamplerClient:
    def __init__(
        self,
        base_url: str = DEFAULT_SAMPLER_BASE_URL,
        model: str = DEFAULT_SAMPLER_MODEL,
        k: int = 6,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        max_tokens: int = 4096,
        passes: int = 2,
        adapter_path: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 600.0,
        seed: Optional[int] = None,
        transport: Optional[Transport] = None,
        think: bool = True,
    ):
        if not (K_RANGE[0] <= int(k) <= K_RANGE[1]):
            raise ValueError(f"k must be in [{K_RANGE[0]}, {K_RANGE[1]}], got {k}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.k = int(k)
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.passes = passes
        self.adapter_path = adapter_path
        self.api_key = api_key
        self.timeout = timeout
        self.seed = seed
        self.think = think
        self._transport = transport or self._http_transport
        self._single_choice_only = False
        self.stats: Dict[str, Any] = {
            "requests": 0,
            "samples": 0,
            "errors": 0,
            "fallback_n1": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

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

    def identity(self) -> Dict[str, Any]:
        return {
            "base_url": self.base_url,
            "model": self.model,
            "k": self.k,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "passes": self.passes,
            "think": self.think,
            "seed": self.seed,
            "adapter": adapter_identity(self.adapter_path),
        }

    def _payload(self, messages: List[Dict[str, str]], k: int, seed: Optional[int]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "n": k,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if not self.think:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    def _request(self, url: str, payload: Dict[str, Any]) -> Tuple[int, Any]:
        """One POST; counts the request and transport errors (HTTP-level errors are the caller's)."""
        try:
            status, resp = self._transport(url, payload, self.timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self.stats["errors"] += 1
            raise SamplerError(f"sampler transport error: {exc}") from exc
        self.stats["requests"] += 1
        return status, resp

    def _add_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        for key in ("prompt_tokens", "completion_tokens"):
            v = usage.get(key)
            if isinstance(v, int):
                self.stats[key] += v

    @staticmethod
    def _trace_sample(ch: Any, index: int, usage: Any) -> TraceSample:
        msg = (ch or {}).get("message") or {}
        content = msg.get("content") or ""
        reasoning = (msg.get("reasoning_content") or "").strip()
        if reasoning:
            # :8011 returns the think block in reasoning_content and only the answer in content; the
            # teacher trace is the whole thing, while the stored item keeps reasoning and answer apart.
            answer = content.strip()
            text = f"<think>{reasoning}</think>\n{answer}"
        else:
            reasoning, answer = split_trace(content)
            text = content
        tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        return TraceSample(
            text=text,
            reasoning=reasoning.strip(),
            answer=answer.strip(),
            finish_reason=str((ch or {}).get("finish_reason") or "stop"),
            tokens=tokens,
            index=index,
        )

    def _sample_sequential(
        self, url: str, messages: List[Dict[str, str]], k: int, seed: Optional[int]
    ) -> List[TraceSample]:
        """k sequential n=1 requests, for servers that reject n>1 (the :8011 400 "only 1 choice")."""
        out: List[TraceSample] = []
        for i in range(k):
            # seed + i keeps the k draws distinct on a server that honours `seed`
            payload = self._payload(messages, 1, None if seed is None else seed + i)
            status, resp = self._request(url, payload)
            if status != 200 or not isinstance(resp, dict):
                self.stats["errors"] += 1
                raise SamplerError(f"sampler HTTP {status} on n=1 sample {i + 1}/{k}: {str(resp)[:300]}")
            choices = resp.get("choices")
            if not isinstance(choices, list) or not choices:
                self.stats["errors"] += 1
                raise SamplerError(f"sampler response has no choices on n=1 sample {i + 1}/{k}")
            usage = resp.get("usage") or {}
            self._add_usage(usage)
            out.append(self._trace_sample(choices[0], i, usage))
        return out

    def sample(self, prompt: str, k: Optional[int] = None, seed: Optional[int] = None) -> List[TraceSample]:
        """k samples for one prompt (system-less user message, the tune's chat template on the server side).

        Tries one `n=k` request first.  A server that rejects n>1 (HTTP 400 "n: only 1 choice per request")
        is remembered, and the k samples are then fetched as k sequential n=1 requests: each choice is
        re-indexed 0..k-1, each keeps its own request's usage, and `stats["samples"]` still counts the k
        logical samples once.  `stats["requests"]` counts every HTTP request actually sent (the rejected
        n=k attempt included); a rejected n=k attempt that the fallback recovers is not an error.
        """
        k = self.k if k is None else int(k)
        messages = [{"role": "user", "content": prompt}]
        seed = self.seed if seed is None else seed
        url = f"{self.base_url}/chat/completions"
        if self._single_choice_only:
            out = self._sample_sequential(url, messages, k, seed)
        else:
            payload = self._payload(messages, k, seed)
            status, resp = self._request(url, payload)
            if k > 1 and is_single_choice_400(status, resp):
                self._single_choice_only = True
                self.stats["fallback_n1"] += 1
                out = self._sample_sequential(url, messages, k, seed)
            else:
                if status != 200 or not isinstance(resp, dict):
                    self.stats["errors"] += 1
                    raise SamplerError(f"sampler HTTP {status}: {str(resp)[:300]}")
                choices = resp.get("choices")
                if not isinstance(choices, list) or not choices:
                    self.stats["errors"] += 1
                    raise SamplerError("sampler response has no choices")
                usage = resp.get("usage") or {}
                self._add_usage(usage)
                out = [self._trace_sample(ch, i, usage) for i, ch in enumerate(choices)]
        self.stats["samples"] += len(out)
        return out
