"""On-policy Glummer sampler client for the :8011 OpenAI-compatible server (plan §2.1, §2.3).

The sampler is the assistant being trained: round 0 runs the zero-init loop adapter, which is the unlooped
tune (T=2 with zero gates/LoRA B == T=1).  Each call requests k samples (k = 4-8, temperature 0.8,
top_p 0.95) from `POST {base_url}/chat/completions`.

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
        self.stats: Dict[str, Any] = {"requests": 0, "samples": 0, "errors": 0}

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

    def sample(self, prompt: str, k: Optional[int] = None, seed: Optional[int] = None) -> List[TraceSample]:
        """k samples for one prompt (system-less user message, the tune's chat template on the server side)."""
        k = self.k if k is None else int(k)
        messages = [{"role": "user", "content": prompt}]
        payload = self._payload(messages, k, self.seed if seed is None else seed)
        url = f"{self.base_url}/chat/completions"
        try:
            status, resp = self._transport(url, payload, self.timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self.stats["errors"] += 1
            raise SamplerError(f"sampler transport error: {exc}") from exc
        self.stats["requests"] += 1
        if status != 200 or not isinstance(resp, dict):
            self.stats["errors"] += 1
            raise SamplerError(f"sampler HTTP {status}: {str(resp)[:300]}")
        choices = resp.get("choices")
        if not isinstance(choices, list) or not choices:
            self.stats["errors"] += 1
            raise SamplerError("sampler response has no choices")
        out: List[TraceSample] = []
        for i, ch in enumerate(choices):
            msg = (ch or {}).get("message") or {}
            text = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            ans = text
            if not reasoning:
                reasoning, ans = split_trace(text)
            usage = resp.get("usage") or {}
            tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
            out.append(
                TraceSample(
                    text=text,
                    reasoning=reasoning.strip(),
                    answer=ans.strip(),
                    finish_reason=str((ch or {}).get("finish_reason") or "stop"),
                    tokens=tokens,
                    index=i,
                )
            )
        self.stats["samples"] += len(out)
        return out
