"""Benchmark drivers (basalt-bench, basalt serve concurrency) and measurement validity."""
from __future__ import annotations

import http.client
import json
import math
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

from .factors import UseCaseSpec, config_to_engine_flags, config_to_server_flags, resolve_model_max_context
from .probe import ProbeResult, get_largest_context

MAX_PLAUSIBLE_TG_TPS = 2500.0
MAX_PLAUSIBLE_PP_TPS = 60000.0


def validate_measurements(
    samples: list[dict[str, float]],
    *,
    max_ceiling: float = MAX_PLAUSIBLE_TG_TPS,
) -> tuple[float, float, int, str]:
    """Filter implausible reps and return (median, spread_pct, rejected_count, reason)."""
    valid: list[float] = []
    rejected = 0
    last_reason = ""
    for s in samples:
        tps = float(s.get("tps", 0.0) or 0.0)
        tokens = float(s.get("tokens", 0.0) or 0.0)
        wall_s = float(s.get("wall_s", 0.0) or 0.0)
        if not math.isfinite(tps) or tps <= 0.0 or tokens <= 0.0:
            rejected += 1
            last_reason = "non-positive tokens or throughput"
            continue
        if tps > max_ceiling:
            rejected += 1
            last_reason = f"reported {tps:.1f} t/s exceeds physical ceiling {max_ceiling:.0f}"
            continue
        if wall_s > 0.05 and (tokens / wall_s) * 2.5 < tps:
            rejected += 1
            last_reason = f"reported {tps:.1f} t/s exceeds wall-clock bound ({tokens / wall_s:.1f} t/s)"
            continue
        valid.append(tps)

    if not valid:
        return 0.0, 0.0, rejected, last_reason or "no valid measurements"

    med = statistics.median(valid)
    spread = ((max(valid) - min(valid)) / med * 100.0) if med > 0 and len(valid) > 1 else 0.0
    return round(med, 2), round(spread, 1), rejected, ""


def _classify_failure(rc: int, stderr: str) -> str:
    low = stderr.lower()
    if "out of memory" in low or "cuda error" in low and "memory" in low or "does not fit" in low:
        return "OOM"
    if rc < 0:
        return "SIGNAL"
    return "ERROR"


def run_bench_trial(
    bench_bin: str,
    model_path: str,
    cfg: dict[str, Any],
    probe: ProbeResult,
    use_case: UseCaseSpec,
    *,
    reps: int = 1,
    timeout_s: int = 600,
    min_tgs: float = 0.0,
) -> dict[str, Any]:
    engine_flags = config_to_engine_flags(cfg, probe)
    eff_ctx = int(cfg.get("max_context") or probe.gpu_plan.get("max_context") or 16384)
    clamped_depths = sorted({
        min(d, max(2048, eff_ctx - (512 if d >= eff_ctx else 2048)))
        for d in use_case.prefill_depths
    })
    depths_str = ",".join(str(d) for d in clamped_depths)
    cmd = [
        bench_bin,
        "--model", model_path,
        "-o", "json",
        "--seed", "42",
        "-t", use_case.fixtures,
        "-p", depths_str,
        "-r", str(max(1, reps)),
        "--",
        *engine_flags,
    ]
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "tg_tps": 0.0, "pp_tps": 0.0, "elapsed_s": round(time.monotonic() - t0, 1), "error": f"timed out after {timeout_s}s"}
    except OSError as exc:
        return {"status": "ERROR", "tg_tps": 0.0, "pp_tps": 0.0, "elapsed_s": round(time.monotonic() - t0, 1), "error": str(exc)}

    elapsed = round(time.monotonic() - t0, 2)
    if p.returncode != 0:
        return {
            "status": _classify_failure(p.returncode, p.stderr),
            "tg_tps": 0.0,
            "pp_tps": 0.0,
            "elapsed_s": elapsed,
            "error": (p.stderr.strip().splitlines()[-1] if p.stderr.strip() else f"exit {p.returncode}"),
        }

    try:
        doc = json.loads(p.stdout)
    except json.JSONDecodeError as e:
        return {"status": "PARSE_FAIL", "tg_tps": 0.0, "pp_tps": 0.0, "elapsed_s": elapsed, "error": str(e)}

    results = doc.get("results") or []
    by_rep_tg: dict[int, tuple[float, float]] = {}
    pp_by_depth: dict[int, list[dict[str, float]]] = {}
    acc_vals: list[float] = []
    ms_win_vals: list[float] = []
    sm_clocks: list[int] = []

    for r in results:
        rep = int(r.get("repetition", 1))
        test = str(r.get("test", ""))
        sm_val = r.get("sm_mhz") or r.get("sm_mhz_after")
        if sm_val:
            sm_clocks.append(int(sm_val))
        if test.startswith("pp"):
            m_depth = re.search(r"(\d+)", test)
            depth = int(m_depth.group(1)) if m_depth else 0
            pp_by_depth.setdefault(depth, []).append({
                "tps": float(r.get("engine_tok_s", 0.0) or 0.0),
                "tokens": float(r.get("prompt_tokens", 0.0) or 0.0),
                "wall_s": float(r.get("wall_s", 0.0) or 0.0),
            })
        elif test.startswith("tg "):
            toks = float(r.get("tokens", 0.0) or 0.0)
            ms = float(r.get("decode_ms", 0.0) or 0.0)
            prev_toks, prev_ms = by_rep_tg.get(rep, (0.0, 0.0))
            by_rep_tg[rep] = (prev_toks + toks, prev_ms + ms)
            if r.get("acceptance_pct") is not None:
                acc_vals.append(float(r["acceptance_pct"]))
            if r.get("ms_per_window") is not None:
                ms_win_vals.append(float(r["ms_per_window"]))

    tg_samples = [
        {"tps": (toks / (ms / 1000.0)) if ms > 0 else 0.0, "tokens": toks, "wall_s": ms / 1000.0}
        for toks, ms in by_rep_tg.values()
    ]
    tg_med, tg_spread, tg_rej, tg_reason = validate_measurements(tg_samples, max_ceiling=MAX_PLAUSIBLE_TG_TPS)
    if tg_med <= 0.0:
        return {"status": "IMPLAUSIBLE", "tg_tps": 0.0, "pp_tps": 0.0, "elapsed_s": elapsed, "error": tg_reason}

    pp_by_depth_med: dict[str, float] = {}
    for depth in sorted(pp_by_depth):
        med_depth, _, _, _ = validate_measurements(pp_by_depth[depth], max_ceiling=MAX_PLAUSIBLE_PP_TPS)
        if med_depth > 0:
            pp_by_depth_med[str(depth)] = med_depth
    pp_med = pp_by_depth_med.get("16384", next(iter(pp_by_depth_med.values()), 0.0))
    if min_tgs > 0 and tg_med < min_tgs:
        return {"status": "SLOW", "tg_tps": tg_med, "pp_tps": pp_med, "elapsed_s": elapsed, "error": f"below --min-tgs {min_tgs}"}

    return {
        "status": "OK",
        "tg_tps": tg_med,
        "pp_tps": pp_med,
        "pp_by_depth": pp_by_depth_med,
        "spread_pct": tg_spread,
        "rejected_reps": tg_rej,
        "acceptance_pct": round(statistics.mean(acc_vals), 1) if acc_vals else 0.0,
        "ms_per_window": round(statistics.mean(ms_win_vals), 2) if ms_win_vals else 0.0,
        "sm_mhz_after": sm_clocks[-1] if sm_clocks else 0,
        "context": int(cfg.get("max_context") or probe.gpu_plan.get("max_context") or 8192),
        "elapsed_s": elapsed,
        "engine_flags": engine_flags,
    }


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _kill_pg(proc: subprocess.Popen[str]) -> None:
    if sys.platform == "win32":
        try:
            import psutil  # type: ignore[import-untyped]
            parent = psutil.Process(proc.pid)
            children = parent.children(recursive=True)
            for ch in children:
                ch.terminate()
            parent.terminate()
            _, alive = psutil.wait_procs([*children, parent], timeout=5)
            for p in alive:
                p.kill()
            return
        except Exception:
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=5)
                return
            except Exception:
                pass
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        proc.wait(timeout=5)
    except Exception:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGKILL)
        except Exception:
            pass


def _build_messages(target_tokens: int, reuse_fraction: float, stream_id: int) -> list[dict[str, str]]:
    # ~4 chars per token; put shared prefix in system role so Basalt's prompt-cache-root can reuse it.
    total_chars = max(128, target_tokens * 4)
    shared_chars = int(total_chars * max(0.0, min(0.95, reuse_fraction)))
    unique_chars = max(64, total_chars - shared_chars)
    unique_block = (f"Stream {stream_id} task: summarize key invariants and return concise bullet points. " * ((unique_chars // 78) + 1))[:unique_chars]
    if shared_chars >= 256:
        shared_block = ("System context block for agentic tool execution and code analysis. " * ((shared_chars // 66) + 1))[:shared_chars]
        return [{"role": "system", "content": shared_block}, {"role": "user", "content": unique_block}]
    return [{"role": "user", "content": unique_block}]


def run_server_trial(
    engine_bin: str,
    model_path: str,
    cfg: dict[str, Any],
    probe: ProbeResult,
    use_case: UseCaseSpec,
    *,
    parallel: int | None = None,
    reps: int = 1,
    timeout_s: int = 600,
    min_tgs: float = 0.0,
) -> dict[str, Any]:
    port = _free_port()
    srv_flags = config_to_server_flags(cfg, probe)
    cmd = [
        engine_bin,
        "serve",
        model_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        *srv_flags,
    ]
    t0 = time.monotonic()
    stderr_f = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    popen_kw: dict[str, Any] = {"stdout": subprocess.DEVNULL, "stderr": stderr_f}
    if sys.platform == "win32":
        popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    else:
        popen_kw["start_new_session"] = True
    try:
        proc = subprocess.Popen(cmd, **popen_kw)
    except OSError as exc:
        stderr_f.close()
        return {"status": "ERROR", "tg_tps": 0.0, "agg_tps": 0.0, "pp_tps": 0.0, "elapsed_s": round(time.monotonic() - t0, 1), "error": str(exc)}
    try:
        # Poll /health until loaded
        deadline = time.monotonic() + min(180, timeout_s)
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                stderr_f.seek(0)
                err_txt = stderr_f.read()
                return {
                    "status": _classify_failure(proc.returncode or 1, err_txt),
                    "tg_tps": 0.0,
                    "agg_tps": 0.0,
                    "pp_tps": 0.0,
                    "elapsed_s": round(time.monotonic() - t0, 1),
                    "error": err_txt.strip().splitlines()[-1] if err_txt.strip() else f"server exited {proc.returncode}",
                }
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                body = resp.read().decode("utf-8", errors="replace")
                conn.close()
                if resp.status == 200 and json.loads(body).get("loaded") is True:
                    ready = True
                    break
            except (OSError, http.client.HTTPException, json.JSONDecodeError, ValueError):
                pass
            time.sleep(0.5)

        if not ready:
            return {"status": "TIMEOUT", "tg_tps": 0.0, "agg_tps": 0.0, "pp_tps": 0.0, "elapsed_s": round(time.monotonic() - t0, 1), "error": "server /health load timeout"}

        # Query served model id
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise ValueError(f"HTTP {resp.status} from /v1/models")
            models_doc = json.loads(body)
            model_id = models_doc["data"][0]["id"]
        except (OSError, http.client.HTTPException, json.JSONDecodeError, ValueError, KeyError, IndexError, TypeError) as exc:
            return {"status": "ERROR", "tg_tps": 0.0, "agg_tps": 0.0, "pp_tps": 0.0, "elapsed_s": round(time.monotonic() - t0, 1), "error": f"model discovery failed: {exc}"}
        finally:
            conn.close()

        n_streams = parallel or use_case.parallel
        results: list[dict[str, Any]] = [{} for _ in range(n_streams)]

        def worker(idx: int) -> None:
            messages = _build_messages(use_case.prompt_tokens, use_case.reuse, idx)
            req_body = json.dumps({
                "model": model_id,
                "messages": messages,
                "max_tokens": use_case.gen_tokens,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            })
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
            st = time.monotonic()
            ttft = 0.0
            comp_toks = 0
            prompt_toks = 0
            cached_toks = 0
            chunks = 0
            try:
                c.request(
                    "POST",
                    "/v1/chat/completions",
                    req_body,
                    {"Content-Type": "application/json", "X-Session-Id": f"basalt-opt-stream-{idx}"},
                )
                r = c.getresponse()
                if r.status != 200:
                    results[idx] = {"ok": False, "error": f"HTTP {r.status}"}
                    return
                for raw in r:
                    ln = raw.decode("utf-8", errors="replace").strip()
                    if not ln.startswith("data:"):
                        continue
                    d = ln[5:].strip()
                    if d == "[DONE]":
                        break
                    try:
                        j = json.loads(d)
                    except ValueError:
                        continue
                    if j.get("usage"):
                        u = j["usage"]
                        comp_toks = int(u.get("completion_tokens") or comp_toks)
                        prompt_toks = int(u.get("prompt_tokens") or prompt_toks)
                        ptd = u.get("prompt_tokens_details") or {}
                        cached_toks = int(ptd.get("cached_tokens") or cached_toks)
                    for ch in j.get("choices") or []:
                        delta = ch.get("delta") or {}
                        if delta.get("content") or delta.get("reasoning_content"):
                            if ttft == 0.0:
                                ttft = time.monotonic() - st
                            chunks += 1
                wall = time.monotonic() - st
                toks = comp_toks if comp_toks > 0 else chunks
                gen_s = max(0.01, wall - ttft) if ttft > 0 and wall > ttft else max(0.01, wall)
                results[idx] = {
                    "ok": toks > 0,
                    "tokens": toks,
                    "prompt_tokens": prompt_toks,
                    "cached_tokens": cached_toks,
                    "wall_s": wall,
                    "gen_s": gen_s,
                    "ttft_s": ttft,
                    "tps": toks / gen_s,
                }
            except Exception as exc:
                results[idx] = {"ok": False, "error": str(exc)}
            finally:
                c.close()

        # Warmup 1 short request with the shared system prompt so CUDA graphs / pool replicas / prompt-cache-root are primed
        try:
            warm_body = json.dumps({
                "model": model_id,
                "messages": _build_messages(use_case.prompt_tokens, use_case.reuse, 0),
                "max_tokens": 16,
                "temperature": 0.0,
            })
            wc = http.client.HTTPConnection("127.0.0.1", port, timeout=min(60, timeout_s))
            wc.request("POST", "/v1/chat/completions", warm_body, {"Content-Type": "application/json", "X-Session-Id": "basalt-opt-warmup"})
            wc.getresponse().read()
            wc.close()
        except (OSError, http.client.HTTPException, ValueError):
            pass

        wave_aggs: list[float] = []
        wave_meds: list[float] = []
        wave_mins: list[float] = []
        wave_ttfts: list[float] = []
        wave_ttft_mins: list[float] = []
        wave_ttft_maxs: list[float] = []
        wave_hits: list[float] = []
        wave_samples: list[dict[str, float]] = []
        last_ok_count = 0
        for _ in range(max(1, reps)):
            results[:] = [{} for _ in range(n_streams)]
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_streams)]
            w_start = time.monotonic()
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            w_wall = max(0.01, time.monotonic() - w_start)
            ok_streams = [r for r in results if r.get("ok")]
            if len(ok_streams) != n_streams:
                failed = [str(r.get("error", "failed")) for r in results if not r.get("ok")]
                return {
                    "status": "ERROR",
                    "tg_tps": 0.0,
                    "agg_tps": 0.0,
                    "pp_tps": 0.0,
                    "streams_ok": len(ok_streams),
                    "streams_total": n_streams,
                    "elapsed_s": round(time.monotonic() - t0, 1),
                    "error": f"{len(ok_streams)}/{n_streams} streams succeeded: {'; '.join(failed[:3])}",
                }
            stream_samples = [
                {
                    "tps": float(r["tps"]),
                    "tokens": float(r["tokens"]),
                    "wall_s": float(r.get("gen_s", r["wall_s"])),
                }
                for r in ok_streams
            ]
            _, _, stream_rej, stream_reason = validate_measurements(stream_samples, max_ceiling=MAX_PLAUSIBLE_TG_TPS)
            if stream_rej > 0:
                return {
                    "status": "IMPLAUSIBLE",
                    "tg_tps": 0.0,
                    "agg_tps": 0.0,
                    "pp_tps": 0.0,
                    "elapsed_s": round(time.monotonic() - t0, 1),
                    "error": stream_reason or "implausible stream measurement",
                }
            last_ok_count = len(ok_streams)
            stream_tps = [float(r["tps"]) for r in ok_streams]
            total_toks = sum(int(r["tokens"]) for r in ok_streams)
            wave_aggs.append(total_toks / w_wall)
            wave_samples.append({"tps": total_toks / w_wall, "tokens": float(total_toks), "wall_s": w_wall})
            wave_mins.append(min(stream_tps))
            wave_meds.append(statistics.median(stream_tps))
            ttfts_ms = [float(r["ttft_s"]) * 1000.0 for r in ok_streams]
            wave_ttfts.append(statistics.median(ttfts_ms))
            wave_ttft_mins.append(min(ttfts_ms))
            wave_ttft_maxs.append(max(ttfts_ms))
            tot_prompt = sum(int(r.get("prompt_tokens", 0) or 0) for r in ok_streams)
            tot_cached = sum(int(r.get("cached_tokens", 0) or 0) for r in ok_streams)
            wave_hits.append(100.0 * tot_cached / tot_prompt if tot_prompt > 0 else 0.0)

        agg_med, _, agg_rej, agg_reason = validate_measurements(
            wave_samples, max_ceiling=MAX_PLAUSIBLE_TG_TPS * max(1, n_streams)
        )
        if agg_med <= 0 or agg_rej > 0:
            return {
                "status": "IMPLAUSIBLE",
                "tg_tps": 0.0,
                "agg_tps": 0.0,
                "pp_tps": 0.0,
                "elapsed_s": round(time.monotonic() - t0, 1),
                "error": agg_reason or "implausible aggregate measurement",
            }
        agg_tps = round(statistics.median(wave_aggs), 2)
        min_s = round(statistics.median(wave_mins), 2)
        med_s = round(statistics.median(wave_meds), 2)
        ttft_ms = round(statistics.median(wave_ttfts), 1)
        ttft_min_ms = round(statistics.median(wave_ttft_mins), 1)
        ttft_max_ms = round(statistics.median(wave_ttft_maxs), 1)
        cache_hit_pct = round(statistics.median(wave_hits), 1)

        if min_tgs > 0 and min_s < min_tgs:
            return {"status": "SLOW", "tg_tps": med_s, "agg_tps": agg_tps, "min_stream_tps": min_s, "pp_tps": 0.0, "elapsed_s": round(time.monotonic() - t0, 1), "error": f"min_stream_tps {min_s} < {min_tgs}"}

        return {
            "status": "OK",
            "tg_tps": med_s,
            "agg_tps": agg_tps,
            "min_stream_tps": min_s,
            "ttft_ms": ttft_ms,
            "ttft_min_ms": ttft_min_ms,
            "ttft_max_ms": ttft_max_ms,
            "cache_hit_pct": cache_hit_pct,
            "pp_tps": 0.0,
            "streams_ok": last_ok_count,
            "streams_total": n_streams,
            "context": int(cfg.get("max_context") or probe.gpu_plan.get("max_context") or 8192),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "engine_flags": srv_flags,
        }
    finally:
        _kill_pg(proc)
        stderr_f.close()


def probe_context_ceiling(
    bench_bin: str,
    model_path: str,
    base_cfg: dict[str, Any],
    probe: ProbeResult,
    use_case: UseCaseSpec,
    *,
    max_ctx_cap: int = 0,
    max_steps: int = 4,
    timeout_s: int = 300,
) -> dict[str, Any]:
    """Test model-native max context first, then binary-search if it fails."""
    kv = str(base_cfg.get("kv") or (probe.gpu_plan.get("kv") or {}).get("default") or "fp16")
    largest = get_largest_context(probe.gpu_plan).get(kv) or {}
    model_max = resolve_model_max_context(probe, max_ctx_cap)
    hi = (min(model_max, int(largest.get("starts") or model_max)) // 1024) * 1024
    lo = int(base_cfg.get("max_context") or use_case.ctx_floor or 16384)
    if hi <= lo:
        return {
            "ceiling_ctx": lo,
            "recommended_ctx": lo,
            "tg_tps": 0.0,
            "at_model_max": (lo >= model_max),
            "config": dict(base_cfg, max_context=lo),
        }

    small_uc = UseCaseSpec(
        name="ceiling",
        driver="bench",
        fixtures="conv",
        prefill_depths=(min(4096, lo),),
        parallel=1,
        ctx_floor=lo,
        prompt_tokens=512,
        gen_tokens=64,
        reuse=0.0,
        objective="tg_tps",
    )

    # Test hi (up to model native max) directly first
    hi_cfg = dict(base_cfg, max_context=hi)
    hi_res = run_bench_trial(bench_bin, model_path, hi_cfg, probe, small_uc, reps=1, timeout_s=timeout_s)
    if hi_res.get("status") == "OK":
        return {
            "ceiling_ctx": hi,
            "recommended_ctx": hi,
            "tg_tps": float(hi_res.get("tg_tps", 0.0)),
            "at_model_max": (hi >= model_max),
            "config": hi_cfg,
        }

    floor_ctx = lo
    best_ctx = lo
    best_tg = 0.0
    best_cfg = dict(base_cfg, max_context=lo)

    for _ in range(max_steps):
        if hi - lo < 4096:
            break
        mid = ((lo + hi) // 2 // 1024) * 1024
        if mid <= lo:
            break
        cand = dict(base_cfg, max_context=mid)
        res = run_bench_trial(bench_bin, model_path, cand, probe, small_uc, reps=1, timeout_s=timeout_s)
        status = res.get("status")
        if status == "OK":
            best_ctx = mid
            best_tg = float(res.get("tg_tps", 0.0))
            best_cfg = cand
            lo = mid
        elif status == "OOM":
            hi = mid
        else:
            break

    rec = max(floor_ctx, (int(best_ctx * 0.95) // 1024) * 1024)
    rec_cfg = dict(best_cfg, max_context=rec)
    return {
        "ceiling_ctx": best_ctx,
        "recommended_ctx": rec,
        "tg_tps": best_tg,
        "at_model_max": False,
        "config": rec_cfg,
    }
