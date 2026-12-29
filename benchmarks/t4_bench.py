#!/usr/bin/env python3
"""Benchmark a running Basalt-T4 OpenAI-compatible HTTP server on Tesla T4 hardware.

Measures TTFT (prompt prefill tok/s), steady-state decode tok/s, end-to-end latency,
peak GPU VRAM (MB via nvidia-smi), and host RAM (MB via /proc/meminfo, plus optional
server VmRSS via --server-pid).

Never fabricates or hardcodes benchmark numbers: if nvidia-smi or token usage fields
are unavailable, metrics are refused or reported explicitly as null / non-hardware.

Use --self-test to verify SSE parsing, math, JSON, and Markdown rendering against a
local mock HTTP server on 127.0.0.1:0 (clearly labeled as a mock self-test, NOT a
Tesla T4 benchmark).
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def parse_csv_ints(value: str) -> list[int]:
    items: list[int] = []
    for part in value.split(","):
        s = part.strip()
        if not s:
            continue
        n = int(s)
        if n <= 0:
            raise ValueError(f"Expected positive integer, got {n}")
        items.append(n)
    if not items:
        raise ValueError("Expected at least one positive integer")
    return items


def probe_nvidia_smi(gpu_index: int = 0) -> tuple[dict[str, Any] | None, str | None]:
    """Query nvidia-smi for GPU identity and memory; return (info, error)."""
    if shutil.which("nvidia-smi") is None:
        return None, "nvidia-smi not found on PATH (no NVIDIA GPU environment detected)"
    cmd = [
        "nvidia-smi",
        "-i",
        str(gpu_index),
        "--query-gpu=name,compute_cap,driver_version,memory.total,memory.used",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"nvidia-smi failed: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
        return None, f"nvidia-smi error: {detail}"
    line = proc.stdout.strip().splitlines()
    if not line:
        return None, f"nvidia-smi returned empty output for GPU index {gpu_index}"
    parts = [p.strip() for p in line[0].split(",")]
    if len(parts) < 5:
        return None, f"Unexpected nvidia-smi output: {line[0]!r}"
    try:
        total_mb = float(parts[3])
        used_mb = float(parts[4])
    except ValueError as exc:
        return None, f"Failed to parse nvidia-smi memory values from {line[0]!r}: {exc}"
    return {
        "index": gpu_index,
        "name": parts[0],
        "compute_cap": parts[1],
        "driver_version": parts[2],
        "memory_total_mb": total_mb,
        "memory_used_baseline_mb": used_mb,
    }, None


def query_vram_used_mb(gpu_index: int = 0) -> float | None:
    if shutil.which("nvidia-smi") is None:
        return None
    cmd = [
        "nvidia-smi",
        "-i",
        str(gpu_index),
        "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=2, check=False)
        if proc.returncode != 0:
            return None
        lines = proc.stdout.strip().splitlines()
        return float(lines[0].strip()) if lines else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def read_host_ram_used_mb() -> float | None:
    """Return system RAM used in MiB from /proc/meminfo (MemTotal - MemAvailable)."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    total_kb = avail_kb = None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    if total_kb is None or avail_kb is None:
        return None
    return round((total_kb - avail_kb) / 1024.0, 2)


def read_process_rss_mb(pid: int | None) -> float | None:
    if pid is None:
        return None
    status = Path(f"/proc/{pid}/status")
    if not status.exists():
        return None
    try:
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 2)
    except (OSError, ValueError, IndexError):
        return None
    return None


class MemorySampler:
    """Background sampler tracking peak GPU VRAM and host RAM during a request."""

    def __init__(self, gpu_index: int, gpu_available: bool, server_pid: int | None, interval_s: float = 0.05):
        self.gpu_index = gpu_index
        self.gpu_available = gpu_available
        self.server_pid = server_pid
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_vram_mb: float | None = None
        self.peak_host_ram_mb: float | None = None
        self.peak_server_rss_mb: float | None = None
        self.samples = 0

    def _sample_once(self) -> None:
        if self.gpu_available:
            vram = query_vram_used_mb(self.gpu_index)
            if vram is not None:
                self.peak_vram_mb = vram if self.peak_vram_mb is None else max(self.peak_vram_mb, vram)
        ram = read_host_ram_used_mb()
        if ram is not None:
            self.peak_host_ram_mb = ram if self.peak_host_ram_mb is None else max(self.peak_host_ram_mb, ram)
        rss = read_process_rss_mb(self.server_pid)
        if rss is not None:
            self.peak_server_rss_mb = rss if self.peak_server_rss_mb is None else max(self.peak_server_rss_mb, rss)
        self.samples += 1

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "MemorySampler":
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()


def _open_conn(base_url: str, timeout: float) -> tuple[http.client.HTTPConnection, str]:
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid --base-url: {base_url!r}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    return conn_cls(host, port, timeout=timeout), parsed.path.rstrip("/")


def _auth_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def verify_models(base_url: str, api_key: str | None, timeout: float, requested_model: str | None) -> tuple[str, list[str]]:
    """Verify GET /v1/models and select target model id."""
    conn, prefix = _open_conn(base_url, timeout)
    try:
        conn.request("GET", f"{prefix}/v1/models", headers=_auth_headers(api_key))
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"GET /v1/models failed with HTTP {resp.status}: {body[:300]}")
    finally:
        conn.close()
    payload = json.loads(body)
    rows = payload.get("data")
    if not isinstance(rows, list) or not rows:
        raise RuntimeError(f"GET /v1/models returned no models: {body[:300]}")
    model_ids = [str(r["id"]) for r in rows if isinstance(r, dict) and r.get("id")]
    if not model_ids:
        raise RuntimeError(f"GET /v1/models entries missing 'id': {body[:300]}")
    if requested_model:
        if requested_model not in model_ids:
            raise RuntimeError(f"Requested model {requested_model!r} not in /v1/models: {model_ids}")
        return requested_model, model_ids
    return model_ids[0], model_ids


def build_prompt(approx_tokens: int) -> str:
    """Build deterministic repeating text targeting ~approx_tokens tokens (approximate)."""
    unit = "The quick brown fox jumps over the lazy dog near the quiet river bank. "
    unit_words = len(unit.split())
    target_words = max(1, int(round(approx_tokens * 0.75)))
    reps = max(1, (target_words + unit_words - 1) // unit_words)
    words = (unit * reps).split()[:target_words]
    return (
        "Read the following passage carefully and then write a concise, coherent technical explanation "
        "of how memory bandwidth affects transformer decoding latency.\n\n"
        + " ".join(words)
    )


def compute_stream_metrics(
    t_start: float,
    t_first_tok: float | None,
    t_last_tok: float | None,
    t_end: float,
    prompt_tokens_usage: int | None,
    completion_tokens_usage: int | None,
    delta_chunks: int,
    include_usage_ok: bool,
) -> dict[str, Any]:
    """Compute TTFT, prefill tok/s, steady-state decode tok/s, and end-to-end latency."""
    e2e_s = max(0.0, t_end - t_start)
    ttft_s = (t_first_tok - t_start) if t_first_tok is not None else None
    prefill_tok_s = (
        round(prompt_tokens_usage / ttft_s, 3)
        if (prompt_tokens_usage is not None and prompt_tokens_usage > 0 and ttft_s is not None and ttft_s > 0)
        else None
    )
    if completion_tokens_usage is not None:
        out_count = completion_tokens_usage
        token_source = "usage"
    else:
        out_count = delta_chunks if delta_chunks > 0 else None
        token_source = "sse_delta_chunks" if include_usage_ok is False or delta_chunks > 0 else "none"

    decode_span_s = (
        (t_last_tok - t_first_tok)
        if (t_first_tok is not None and t_last_tok is not None and t_last_tok > t_first_tok)
        else None
    )
    decode_done_span_s = (t_end - t_first_tok) if (t_first_tok is not None and t_end > t_first_tok) else None
    decode_tok_s = (
        round((out_count - 1) / decode_span_s, 3)
        if (out_count is not None and out_count > 1 and decode_span_s is not None and decode_span_s > 0)
        else None
    )
    return {
        "e2e_s": round(e2e_s, 6),
        "ttft_s": round(ttft_s, 6) if ttft_s is not None else None,
        "ttft_ms": round(ttft_s * 1000.0, 3) if ttft_s is not None else None,
        "decode_span_s": round(decode_span_s, 6) if decode_span_s is not None else None,
        "decode_done_span_s": round(decode_done_span_s, 6) if decode_done_span_s is not None else None,
        "prompt_tokens": prompt_tokens_usage,
        "completion_tokens": completion_tokens_usage,
        "delta_chunks": delta_chunks,
        "token_count_source": token_source,
        "prefill_tok_per_s": prefill_tok_s,
        "decode_tok_per_s": decode_tok_s,
    }


def run_chat_stream(
    base_url: str,
    api_key: str | None,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
    gpu_index: int,
    gpu_available: bool,
    server_pid: int | None,
    send_include_usage: bool = True,
) -> dict[str, Any]:
    """Execute one streaming POST /v1/chat/completions request and collect timings + memory."""
    payload: dict[str, Any] = {
        "model": model,
        "stream": True,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if send_include_usage:
        payload["stream_options"] = {"include_usage": True}
    raw_body = json.dumps(payload).encode("utf-8")
    headers = _auth_headers(api_key)
    headers["Content-Type"] = "application/json"
    headers["Accept"] = "text/event-stream"
    headers["Content-Length"] = str(len(raw_body))

    t_first_tok: float | None = None
    t_last_tok: float | None = None
    delta_chunks = 0
    prompt_tokens_usage: int | None = None
    completion_tokens_usage: int | None = None
    finish_reason: str | None = None
    saw_done = False

    with MemorySampler(gpu_index=gpu_index, gpu_available=gpu_available, server_pid=server_pid) as mem:
        conn, prefix = _open_conn(base_url, timeout)
        t_start = time.perf_counter()
        try:
            conn.request("POST", f"{prefix}/v1/chat/completions", body=raw_body, headers=headers)
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"POST /v1/chat/completions HTTP {resp.status}: {err_body[:300]}")
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].lstrip()
                if data_str == "[DONE]":
                    saw_done = True
                    break
                chunk = json.loads(data_str)
                now = time.perf_counter()
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    if isinstance(usage.get("prompt_tokens"), int):
                        prompt_tokens_usage = usage["prompt_tokens"]
                    if isinstance(usage.get("completion_tokens"), int):
                        completion_tokens_usage = usage["completion_tokens"]
                choices = chunk.get("choices")
                if isinstance(choices, list) and choices:
                    c0 = choices[0] if isinstance(choices[0], dict) else {}
                    if c0.get("finish_reason") is not None:
                        finish_reason = str(c0["finish_reason"])
                    delta = c0.get("delta") if isinstance(c0.get("delta"), dict) else {}
                    piece = (
                        (delta.get("content") or "")
                        + (delta.get("reasoning_content") or "")
                        + (delta.get("reasoning") or "")
                    )
                    if piece:
                        delta_chunks += 1
                        if t_first_tok is None:
                            t_first_tok = now
                        t_last_tok = now
        finally:
            t_end = time.perf_counter()
            conn.close()

    metrics = compute_stream_metrics(
        t_start=t_start,
        t_first_tok=t_first_tok,
        t_last_tok=t_last_tok,
        t_end=t_end,
        prompt_tokens_usage=prompt_tokens_usage,
        completion_tokens_usage=completion_tokens_usage,
        delta_chunks=delta_chunks,
        include_usage_ok=(prompt_tokens_usage is not None or completion_tokens_usage is not None),
    )
    metrics.update({
        "saw_done": saw_done,
        "finish_reason": finish_reason,
        "peak_vram_mb": mem.peak_vram_mb,
        "peak_host_ram_mb": mem.peak_host_ram_mb,
        "peak_server_rss_mb": mem.peak_server_rss_mb,
        "mem_samples": mem.samples,
    })
    return metrics


def _stat_pair(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    return {
        "mean": round(statistics.fmean(vals), 3),
        "median": round(statistics.median(vals), 3),
    }


def aggregate_results(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_len: dict[int, list[dict[str, Any]]] = {}
    for r in runs:
        by_len.setdefault(int(r["prompt_len_target"]), []).append(r)
    summary: list[dict[str, Any]] = []
    for target in sorted(by_len):
        grp = by_len[target]
        def nums(key: str) -> list[float]:
            return [float(r[key]) for r in grp if r.get(key) is not None]
        vram_vals = nums("peak_vram_mb")
        ram_vals = nums("peak_host_ram_mb")
        rss_vals = nums("peak_server_rss_mb")
        sources = sorted({str(r.get("token_count_source", "none")) for r in grp})
        summary.append({
            "prompt_len_target": target,
            "runs": len(grp),
            "prompt_tokens_usage_mean": _stat_pair(nums("prompt_tokens")),
            "completion_tokens_usage_mean": _stat_pair(nums("completion_tokens")),
            "delta_chunks_mean": _stat_pair(nums("delta_chunks")),
            "token_count_sources": sources,
            "ttft_ms": _stat_pair(nums("ttft_ms")),
            "prefill_tok_per_s": _stat_pair(nums("prefill_tok_per_s")),
            "decode_tok_per_s": _stat_pair(nums("decode_tok_per_s")),
            "e2e_s": _stat_pair(nums("e2e_s")),
            "peak_vram_mb": round(max(vram_vals), 2) if vram_vals else None,
            "peak_host_ram_mb": round(max(ram_vals), 2) if ram_vals else None,
            "peak_server_rss_mb": round(max(rss_vals), 2) if rss_vals else None,
        })
    return summary


def _fmt_stat(stat: dict[str, float] | None, decimals: int = 2) -> str:
    if not stat:
        return "n/a"
    return f"{stat['mean']:.{decimals}f} (med {stat['median']:.{decimals}f})"


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    if report.get("mock_self_test"):
        lines.append("# Basalt-T4 Benchmark — MOCK SELF-TEST (NOT A TESLA T4 BENCHMARK)")
    elif not report.get("hardware_available"):
        lines.append("# Basalt-T4 Benchmark — NO GPU DETECTED (Unvalidated Host)")
    else:
        lines.append("# Basalt-T4 Benchmark Summary")
    lines.append("")
    gpu = report.get("gpu_info")
    if gpu:
        lines.append(
            f"- **GPU:** {gpu['name']} (`sm_{gpu['compute_cap'].replace('.', '')}`, driver `{gpu['driver_version']}`, "
            f"total `{gpu['memory_total_mb']:.0f} MiB`, baseline used `{gpu['memory_used_baseline_mb']:.0f} MiB`)"
        )
    else:
        lines.append(f"- **GPU:** unavailable ({report.get('gpu_error') or 'not queried'})")
    lines.append(f"- **Model:** `{report['model']}` | **Server:** `{report['base_url']}`")
    lines.append(f"- **Config:** max_tokens={report['config']['max_tokens']}, runs={report['config']['runs']}, "
                 f"warmup={report['config']['warmup']}, temperature={report['config']['temperature']}")
    lines.append(f"- **Timestamp (UTC):** `{report['timestamp_utc']}`")
    lines.append("")
    lines.append(
        "| Prompt Target | Runs | Token Source | TTFT ms | Prefill tok/s | Decode tok/s | E2E s | Peak VRAM MiB | Peak Host RAM MiB |"
    )
    lines.append("| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in report["summary"]:
        vram = f"{row['peak_vram_mb']:.0f}" if row["peak_vram_mb"] is not None else "n/a"
        ram = f"{row['peak_host_ram_mb']:.0f}" if row["peak_host_ram_mb"] is not None else "n/a"
        lines.append(
            f"| {row['prompt_len_target']} | {row['runs']} | {','.join(row['token_count_sources'])} | "
            f"{_fmt_stat(row['ttft_ms'], 1)} | {_fmt_stat(row['prefill_tok_per_s'], 2)} | "
            f"{_fmt_stat(row['decode_tok_per_s'], 2)} | {_fmt_stat(row['e2e_s'], 3)} | {vram} | {ram} |"
        )
    lines.append("")
    return "\n".join(lines)


def execute_benchmark(
    base_url: str,
    api_key: str | None,
    requested_model: str | None,
    prompt_lengths: list[int],
    max_tokens: int,
    runs: int,
    warmup: int,
    temperature: float,
    timeout: float,
    gpu_index: int,
    gpu_info: dict[str, Any] | None,
    gpu_error: str | None,
    server_pid: int | None,
    mock_self_test: bool = False,
    send_include_usage: bool = True,
) -> dict[str, Any]:
    model, all_models = verify_models(base_url, api_key, timeout, requested_model)
    gpu_available = gpu_info is not None
    all_runs: list[dict[str, Any]] = []
    for plen in prompt_lengths:
        prompt = build_prompt(plen)
        for _ in range(warmup):
            run_chat_stream(
                base_url, api_key, model, prompt, max_tokens, temperature, timeout,
                gpu_index, gpu_available, server_pid, send_include_usage,
            )
        for r_idx in range(runs):
            rec = run_chat_stream(
                base_url, api_key, model, prompt, max_tokens, temperature, timeout,
                gpu_index, gpu_available, server_pid, send_include_usage,
            )
            rec["prompt_len_target"] = plen
            rec["run_index"] = r_idx
            all_runs.append(rec)
    return {
        "schema_version": 1,
        "mock_self_test": mock_self_test,
        "hardware_available": gpu_available,
        "gpu_error": gpu_error,
        "gpu_info": gpu_info,
        "base_url": base_url,
        "model": model,
        "available_models": all_models,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {
            "prompt_lengths": prompt_lengths,
            "max_tokens": max_tokens,
            "runs": runs,
            "warmup": warmup,
            "temperature": temperature,
            "timeout_s": timeout,
            "send_include_usage": send_include_usage,
        },
        "summary": aggregate_results(all_runs),
        "runs": all_runs,
    }


def run_self_test() -> int:
    """Verify SSE parsing, metrics math, JSON/Markdown output, and no-GPU guards via a local mock server."""

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "mock-gemma-4-12b"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            max_tok = int(req.get("max_tokens", 8))
            include_usage = bool((req.get("stream_options") or {}).get("include_usage"))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(b": keepalive\r\n\r\n")
            self.wfile.flush()
            time.sleep(0.025)
            for i in range(max_tok):
                delta = {"reasoning_content": f"r{i} "} if i == 0 else {"content": f"tok{i} "}
                chunk = {"id": "mock-1", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\r\n\r\n".encode("utf-8"))
                self.wfile.flush()
                if i + 1 < max_tok:
                    time.sleep(0.01)
            done_chunk: dict[str, Any] = {
                "id": "mock-1",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
            }
            self.wfile.write(f"data: {json.dumps(done_chunk)}\r\n\r\n".encode("utf-8"))
            if include_usage:
                usage_chunk = {"id": "mock-1", "choices": [], "usage": {"prompt_tokens": 64, "completion_tokens": max_tok}}
                self.wfile.write(f"data: {json.dumps(usage_chunk)}\r\n\r\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\r\n\r\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        report_usage = execute_benchmark(
            base_url=base_url, api_key=None, requested_model=None,
            prompt_lengths=[64], max_tokens=5, runs=2, warmup=1,
            temperature=0.0, timeout=10.0, gpu_index=0,
            gpu_info=None, gpu_error="mock self-test (no GPU queried)",
            server_pid=os.getpid(), mock_self_test=True, send_include_usage=True,
        )
        assert report_usage["mock_self_test"] is True
        assert report_usage["hardware_available"] is False
        assert report_usage["model"] == "mock-gemma-4-12b"
        row = report_usage["summary"][0]
        assert row["runs"] == 2 and row["token_count_sources"] == ["usage"]
        assert row["prefill_tok_per_s"]["mean"] > 0 and row["decode_tok_per_s"]["mean"] > 0
        assert row["peak_vram_mb"] is None
        md = render_markdown(report_usage)
        assert "MOCK SELF-TEST" in md and "mock-gemma-4-12b" in md

        report_no_usage = execute_benchmark(
            base_url=base_url, api_key=None, requested_model="mock-gemma-4-12b",
            prompt_lengths=[32], max_tokens=4, runs=1, warmup=0,
            temperature=0.0, timeout=10.0, gpu_index=0,
            gpu_info=None, gpu_error="mock self-test (no GPU queried)",
            server_pid=None, mock_self_test=True, send_include_usage=False,
        )
        row2 = report_no_usage["summary"][0]
        assert row2["token_count_sources"] == ["sse_delta_chunks"]
        assert row2["prefill_tok_per_s"] is None and row2["decode_tok_per_s"]["mean"] > 0

        # Deterministic formula unit check
        m = compute_stream_metrics(
            t_start=10.0, t_first_tok=10.5, t_last_tok=12.5, t_end=12.6,
            prompt_tokens_usage=500, completion_tokens_usage=21, delta_chunks=21, include_usage_ok=True,
        )
        assert m["ttft_ms"] == 500.0
        assert m["prefill_tok_per_s"] == 1000.0
        assert m["decode_tok_per_s"] == 10.0
        assert m["e2e_s"] == 2.6

        # Missing model must raise
        try:
            verify_models(base_url, None, 5.0, "nonexistent-model")
            raise AssertionError("Expected RuntimeError for missing model")
        except RuntimeError:
            pass

        json.dumps(report_usage)
        print(md)
        print("SELF-TEST PASS (mock SSE server only; NOT a Tesla T4 GPU benchmark)")
        return 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark a Basalt-T4 OpenAI-compatible API server.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Server base URL (default: http://127.0.0.1:8000)")
    parser.add_argument("--api-key", default=os.environ.get("BASALT_API_KEY"), help="Optional bearer API key")
    parser.add_argument("--model", default=None, help="Model ID from /v1/models (defaults to first listed)")
    parser.add_argument("--prompt-lengths", default="128,512,2048", help="Comma-separated approximate prompt token lengths")
    parser.add_argument("--max-tokens", type=int, default=128, help="Decode tokens requested per run (default: 128)")
    parser.add_argument("--runs", type=int, default=3, help="Measured runs per prompt length (default: 3)")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per prompt length (default: 1)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    parser.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout in seconds")
    parser.add_argument("--gpu-index", type=int, default=0, help="GPU index for nvidia-smi queries (default: 0)")
    parser.add_argument("--server-pid", type=int, default=None, help="Optional basalt server PID for VmRSS sampling")
    parser.add_argument("--json-out", default=None, help="Write JSON results to this path")
    parser.add_argument("--md-out", default=None, help="Write Markdown summary table to this path")
    parser.add_argument("--no-include-usage", action="store_true", help="Omit stream_options.include_usage")
    parser.add_argument("--allow-no-gpu", action="store_true", help="Allow running without nvidia-smi (marks hardware_available=false)")
    parser.add_argument("--require-t4", action="store_true", help="Refuse if detected GPU compute_cap != 7.5")
    parser.add_argument("--self-test", action="store_true", help="Run CPU mock SSE self-test (NOT a T4 benchmark)")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    try:
        prompt_lengths = parse_csv_ints(args.prompt_lengths)
    except ValueError as exc:
        print(f"error: invalid --prompt-lengths: {exc}", file=sys.stderr)
        return 2
    if args.max_tokens < 1 or args.runs < 1 or args.warmup < 0:
        print("error: --max-tokens and --runs must be >= 1, --warmup must be >= 0", file=sys.stderr)
        return 2

    gpu_info, gpu_error = probe_nvidia_smi(args.gpu_index)
    if gpu_info is None and not args.allow_no_gpu:
        print(f"error: GPU hardware unavailable: {gpu_error} (pass --allow-no-gpu to override, or --self-test)", file=sys.stderr)
        return 2
    if args.require_t4 and (gpu_info is None or gpu_info["compute_cap"] != "7.5"):
        found = gpu_info["compute_cap"] if gpu_info else "none"
        print(f"error: --require-t4 requires compute capability 7.5 (Tesla T4), got {found!r}", file=sys.stderr)
        return 2
    if gpu_info is not None and gpu_info["compute_cap"] != "7.5":
        print(f"warning: GPU compute capability is {gpu_info['compute_cap']} ({gpu_info['name']}), not 7.5 (Tesla T4)", file=sys.stderr)

    report = execute_benchmark(
        base_url=args.base_url.rstrip("/"),
        api_key=args.api_key,
        requested_model=args.model,
        prompt_lengths=prompt_lengths,
        max_tokens=args.max_tokens,
        runs=args.runs,
        warmup=args.warmup,
        temperature=args.temperature,
        timeout=args.timeout,
        gpu_index=args.gpu_index,
        gpu_info=gpu_info,
        gpu_error=gpu_error,
        server_pid=args.server_pid,
        mock_self_test=False,
        send_include_usage=not args.no_include_usage,
    )
    md = render_markdown(report)
    print(md)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
