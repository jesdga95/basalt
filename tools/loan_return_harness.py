#!/usr/bin/env python3
"""Multi-slot loan-return harness for PR #4121 (manual GPU regression).

Drives one engine (via serve.server + HTTP) with three background slots
decoding and one measured slot reading a long prompt beside them, the
configuration of the PR's concurrent evidence:

    --resident-experts --expert-cache 3072 --adapt-swaps 96 --spec 8
    --kv int8 --max-context 262144 --max-running 4 --prompt-cache 0
    --conversation-cache-mib 0 --short-read 0 --exp beside_loan=1

Modes:
  failure  BASALT_TEST_LOAN_FAIL_BATCH=1 fails the second 64-slot batch
           of the measured read's loan return (requires a
           -DBASALT_TEST_INJECTION=ON build; malformed values are unset).
           Asserts: the measured
           request terminates with an error and no generated content
           (no window proceeds with missing experts), background
           requests terminate without hanging, the first engine
           instance reports the specific terminal error and exits
           (pid pinned across the failure), the next request is
           classified by pinned generation (same instance: latched
           re-report; fresh generation: its own specific terminal
           error), and a fresh engine without the injection serves
           again.
  latency  No injection. Times the measured request's admission ->
           first content token and admission -> completion. Run once
           per binary (baseline/candidate) in ABBA order to compare
           client-visible latency under the four-slot workload.
  sustained  No injection. Fixed initial placement (cold start plus an
             identical discarded warmup request per arm), then the
             measured slot runs a fixed number of back-to-back reads
             while three background slots decode continuously. Prints
             phase wall time, per-read first-token times, and completed
             generations per slot: overlap shows up here as more
             measured reads (and background generations) per unit time.
  queue      No injection. Prompt-path saturation with no decode
             contention: a fixed total of identical reads (same prompt
             sequence every arm, max_tokens=1) submitted through a fixed
             client concurrency so the prompt path never idles. The
             baseline pays each read's loan-return copies on the prompt
             path; the candidate overlaps them with the next queued
             read. Prints aggregate phase wall time and reads/s.

Usage:
    loan_return_harness.py failure --bin BIN --model PACK --gpu 2
    loan_return_harness.py latency --bin BIN --model PACK --gpu 2 --label A
"""
import argparse
import http.client
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV_PYTHON = ROOT / ".venv" / "bin" / "python"


def prompt_text(tokens, seed):
    words = ("expert cache residency routing token window sovereign lending "
             "prompt buffers slots publication barrier adaptive ranking ").split()
    out = []
    n = 0
    i = seed
    while n < tokens * 4:
        w = words[i % len(words)]
        out.append(w)
        n += len(w) + 1
        i += 7
    return " ".join(out)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Server:
    def __init__(self, engine_bin, model, gpu, port, workdir, fail_batch=None,
                 expert_cache=3072):
        self.engine_bin = str(engine_bin)
        self.port = port
        self.log_path = workdir / f"server-{port}.log"
        config = {
            "version": 2,
            "models": [{
                "model": str(model),
                "alias": "Qwen4-35B-A3B-NVFP4",
                "gpu": "0",
                "kv": "int8",
                "max-running": "4",
                "max-context": 262144,
                "expert-cache": expert_cache,
                "adapt-swaps": 96,
                "spec": 8,
                "prompt-cache": 0,
                "conversation-cache-mib": 0,
                "short-read": 0,
                "exp": "beside_loan=1",
            }],
            "engine": {"resident-experts": True},
            "server": {"host": "127.0.0.1", "port": port},
        }
        self.config_path = workdir / f"config-{port}.json"
        self.config_path.write_text(json.dumps(config), encoding="utf-8")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env.pop("BASALT_TEST_LOAN_FAIL_BATCH", None)
        if fail_batch is not None:
            env["BASALT_TEST_LOAN_FAIL_BATCH"] = str(fail_batch)
        self.log = open(self.log_path, "ab")
        python = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
        self.proc = subprocess.Popen(
            [python, "-m", "serve.server", "--engine-bin", str(engine_bin),
             "--config", str(self.config_path)],
            cwd=str(ROOT), env=env, stdout=self.log, stderr=subprocess.STDOUT,
            start_new_session=True)

    def wait_ready(self, timeout=420):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited early ({self.proc.returncode}); see {self.log_path}")
            try:
                status, body = self.request("GET", "/v1/models", timeout=5)
                if status == 200:
                    value = json.loads(body)["data"][0]["status"]["value"]
                    if value in ("loaded", "ready", "awake"):
                        return value
            except Exception:
                pass
            time.sleep(3)
        raise RuntimeError(f"server not ready in {timeout}s; see {self.log_path}")

    def engine_pids(self):
        """Live engine-process pids under this server (serve.server's children running the engine bin)."""
        pids = []
        for proc in pathlib.Path("/proc").glob("[0-9]*"):
            try:
                if int((proc / "stat").read_text().split()[3]) != self.proc.pid:  # ppid
                    continue
                cmdline = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
            except (OSError, ValueError, IndexError):
                continue
            if self.engine_bin in cmdline:
                pids.append(int(proc.name))
        return sorted(pids)

    def stop(self, timeout=30):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(timeout=10)
        self.log.close()

    def request(self, method, path, payload=None, timeout=30):
        body = json.dumps(payload).encode() if payload is not None else None
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request(method, path, body=body,
                         headers={"Content-Type": "application/json"} if body else {})
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def chat(self, tokens, max_tokens, seed, timeout=300):
        """One streaming request; returns dict with timing/error/content."""
        result = {"tokens_in": tokens, "error": None, "content": "",
                  "first_token_s": None, "total_s": None, "status": None}
        payload = {
            "model": "Qwen4-35B-A3B-NVFP4",
            "messages": [{"role": "user", "content": prompt_text(tokens, seed)}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "reasoning_effort": "none",
        }
        start = time.time()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
            conn.request("POST", "/v1/chat/completions",
                         body=json.dumps(payload).encode(),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            result["status"] = resp.status
            if resp.status != 200:
                result["error"] = f"http {resp.status}: {resp.read()[:300]!r}"
                result["total_s"] = time.time() - start
                return result
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if "error" in chunk:
                    result["error"] = str(chunk["error"])[:300]
                    break
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content") or ""
                    if text and result["first_token_s"] is None:
                        result["first_token_s"] = time.time() - start
                    result["content"] += text
            result["total_s"] = time.time() - start
        except Exception as e:  # timeouts surface as hangs to guard against
            result["error"] = f"{type(e).__name__}: {e}"
            result["total_s"] = time.time() - start
        return result


def run_workload(server, measured_tokens=12288, background_tokens=20480,
                 background_gen=1200, measured_gen=64, stagger_s=0.5):
    """Three background slots decode while the measured slot reads beside them."""
    results = {}

    def background(i):
        results[f"bg{i}"] = server.chat(background_tokens, background_gen, seed=100 + i, timeout=600)

    threads = [threading.Thread(target=background, args=(i,), daemon=True) for i in range(3)]
    for t in threads:
        t.start()
    time.sleep(stagger_s)
    results["measured"] = server.chat(measured_tokens, measured_gen, seed=7, timeout=300)
    return results, threads


def mode_failure(args):
    workdir = pathlib.Path(args.workdir).mkdir(parents=True, exist_ok=True) or pathlib.Path(args.workdir)
    checks = []

    def check(name, ok, detail=""):
        checks.append(ok)
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)

    server = Server(args.bin, args.model, args.gpu, free_port(), workdir, fail_batch=1)
    try:
        server.wait_ready()
        pid_first = server.engine_pids()
        results, threads = run_workload(server)
        m = results["measured"]
        check("measured request terminates with error",
              m["error"] is not None and m["total_s"] is not None and m["total_s"] < 300,
              f"status={m['status']} error={str(m['error'])[:120]} total={m['total_s']}")
        check("no generated content from measured request (no window with missing experts)",
              m["content"] == "" and m["first_token_s"] is None,
              f"content_len={len(m['content'])} first_token_s={m['first_token_s']}")
        for t in threads:
            t.join(timeout=90)
        alive = [t.is_alive() for t in threads]
        check("background slots terminate without hanging", not any(alive),
              f"alive={alive} " + ", ".join(
                  f"bg{i}: error={str(results[f'bg{i}']['error'])[:60]} len={len(results[f'bg{i}']['content'])}"
                  for i in range(3)))
        # Pin the generation across the failure: the reporting instance exits (terminal for the
        # process), so the next request either re-reports a latched failure on that same pid or
        # runs on a fresh generation whose own lending read hits the still-set injector. The
        # specific terminal text is asserted either way; a generic disconnect does not pass.
        specific = "expert loan return failed: injected loan copy failure"
        bg_texts = [str(results[f"bg{i}"]["error"]) for i in range(3)]
        pid_after = server.engine_pids()
        deadline = time.time() + 30
        while time.time() < deadline and pid_after == pid_first:
            time.sleep(1)
            pid_after = server.engine_pids()
        check("first instance reports the specific terminal error and exits (pid pinned)",
              bool(pid_first) and any(specific in t for t in bg_texts) and pid_after != pid_first,
              f"pid_first={pid_first} pid_after={pid_after} bg0={bg_texts[0][:160]}")
        pid_before_again = server.engine_pids()
        again = server.chat(4096, 16, seed=9, timeout=300)
        pid_after_again = server.engine_pids()
        again_text = str(again["error"])
        if pid_before_again == pid_first and pid_after_again == pid_first:
            check("same instance re-reports the latched failure",
                  specific in again_text,
                  f"pid={pid_after_again} error={again_text[:160]} total={again['total_s']}")
        else:
            check("fresh generation reports its own specific terminal error (original exited)",
                  specific in again_text and pid_after_again != pid_first,
                  f"pid_first={pid_first} pid_before={pid_before_again} pid_after={pid_after_again} "
                  f"error={again_text[:160]} total={again['total_s']}")
    finally:
        server.stop()
    log = server.log_path.read_text(encoding="utf-8", errors="replace")
    check("log shows partial landing with the injected copy failure",
          "slots landed" in log and "injected loan copy failure" in log,
          next((ln.strip()[:160] for ln in log.splitlines() if "slots landed" in ln), "no landed line"))

    server = Server(args.bin, args.model, args.gpu, free_port(), workdir, fail_batch=None)
    try:
        server.wait_ready()
        fresh = server.chat(2048, 32, seed=11, timeout=300)
        check("fresh engine serves again",
              fresh["error"] is None and len(fresh["content"]) > 0,
              f"error={fresh['error']} content_len={len(fresh['content'])} total={fresh['total_s']}")
    finally:
        server.stop()
    print(f"failure mode: {sum(checks)}/{len(checks)} checks passed")
    return 0 if all(checks) else 1


def mode_latency(args):
    workdir = pathlib.Path(args.workdir).mkdir(parents=True, exist_ok=True) or pathlib.Path(args.workdir)
    server = Server(args.bin, args.model, args.gpu, free_port(), workdir, fail_batch=None)
    try:
        server.wait_ready()
        results, threads = run_workload(server, measured_gen=256)
        for t in threads:
            t.join(timeout=600)
        m = results["measured"]
        print(json.dumps({"label": args.label, "bin": str(args.bin),
                          "first_token_s": m["first_token_s"], "total_s": m["total_s"],
                          "error": m["error"], "content_len": len(m["content"])}))
        return 0 if m["error"] is None else 1
    finally:
        server.stop()


def mode_sustained(args):
    import statistics
    workdir = pathlib.Path(args.workdir).mkdir(parents=True, exist_ok=True) or pathlib.Path(args.workdir)
    server = Server(args.bin, args.model, args.gpu, free_port(), workdir, fail_batch=None)
    try:
        server.wait_ready()
        warmup = server.chat(2048, 64, seed=3, timeout=300)
        if warmup["error"] is not None:
            print(json.dumps({"label": args.label, "error": f"warmup: {warmup['error']}"}))
            return 1
        stop = threading.Event()
        counts = {"bg": 0}
        errors = []

        def background(i):
            while not stop.is_set():
                r = server.chat(20480, 1200, seed=100 + i, timeout=600)
                if r["error"] is not None:
                    errors.append(str(r["error"])[:120])
                    return
                counts["bg"] += 1

        threads = [threading.Thread(target=background, args=(i,), daemon=True) for i in range(3)]
        for t in threads:
            t.start()
        time.sleep(0.5)
        firsts, totals = [], []
        phase_start = time.time()
        for k in range(args.reads):
            r = server.chat(12288, 256, seed=20 + k, timeout=300)
            if r["error"] is not None:
                print(json.dumps({"label": args.label, "error": f"read {k}: {r['error']}"}))
                stop.set()
                return 1
            firsts.append(r["first_token_s"])
            totals.append(r["total_s"])
        phase_s = time.time() - phase_start
        stop.set()
        for t in threads:
            t.join(timeout=120)
        print(json.dumps({"label": args.label, "bin": str(args.bin), "reads": args.reads,
                          "phase_s": round(phase_s, 3),
                          "first_token_median_s": round(statistics.median(firsts), 3),
                          "first_token_s": [round(x, 3) for x in firsts],
                          "bg_completions": counts["bg"], "bg_errors": errors[:2]}))
        return 0
    finally:
        server.stop()


def mode_queue(args):
    import concurrent.futures
    import statistics
    workdir = pathlib.Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    server = Server(args.bin, args.model, args.gpu, free_port(), workdir, fail_batch=None,
                    expert_cache=args.expert_cache)
    try:
        server.wait_ready()
        warmup = server.chat(4096, 1, seed=3, timeout=300)
        if warmup["error"] is not None:
            print(json.dumps({"label": args.label, "error": f"warmup: {warmup['error']}"}))
            return 1

        def one(i):
            return server.chat(args.prompt_tokens, 1, seed=1000 + i, timeout=600)

        start = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            results = list(ex.map(one, range(args.reads)))
        phase_s = time.time() - start
        errors = [str(r["error"])[:120] for r in results if r["error"] is not None]
        firsts = [r["first_token_s"] for r in results if r["first_token_s"] is not None]
        print(json.dumps({"label": args.label, "bin": str(args.bin), "reads": args.reads,
                          "concurrency": args.concurrency, "prompt_tokens": args.prompt_tokens,
                          "expert_cache": args.expert_cache,
                          "phase_s": round(phase_s, 3), "reads_per_s": round(args.reads / phase_s, 4),
                          "first_token_median_s": round(statistics.median(firsts), 3) if firsts else None,
                          "errors": errors[:2]}))
        return 1 if errors else 0
    finally:
        server.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("failure", "latency", "sustained", "queue"):
        p = sub.add_parser(name)
        p.add_argument("--bin", required=True)
        p.add_argument("--model", required=True)
        p.add_argument("--gpu", required=True)
        p.add_argument("--label", default="")
        p.add_argument("--reads", type=int, default=6)
        p.add_argument("--prompt-tokens", type=int, default=16384)
        p.add_argument("--concurrency", type=int, default=8)
        p.add_argument("--expert-cache", type=int, default=3072)
        p.add_argument("--workdir", default="/tmp/loan-return-harness")
    args = parser.parse_args()
    args.gpu = int(args.gpu)
    if args.mode == "failure":
        return mode_failure(args)
    if args.mode == "sustained":
        return mode_sustained(args)
    if args.mode == "queue":
        return mode_queue(args)
    return mode_latency(args)


if __name__ == "__main__":
    sys.exit(main())
