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
  beside     Every expert on the card, so a prompt chunk is read beside
             the running slot's windows (Engine::slot_read_beside), and
             beside_loan=1 makes it borrow cache slots all the same.
             First without the injection: the client leaves the measured
             read at --stops moments spread over it while another slot
             decodes. Asserts: the decoding request ends once and without
             an error, no request stays in the engine, the engine is the
             same process, loans were returned, and the same prompt sent
             again gets the text it got alone. Then with batch 1 of the
             return failing (needs a -DBASALT_TEST_INJECTION=ON build):
             the measured and the decoding request each end once, with an
             error, the engine that failed exits, and a short request on
             the next one gets the text it got without the injection.

Usage:
    loan_return_harness.py failure --bin BIN --model PACK --gpu 2
    loan_return_harness.py latency --bin BIN --model PACK --gpu 2 --label A
    loan_return_harness.py beside --bin BIN --model PACK --gpu 0 --prompt-tokens 120000

(--prompt-tokens counts four characters a token; these words come to about half as many real ones.)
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
                 expert_cache=3072, flags=None):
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
        entry = config["models"][0]
        entry.update(flags or {})
        config["models"][0] = {k: v for k, v in entry.items() if v is not None}   # None: the engine's default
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

    def follow_engine_log(self):
        """`engine_text` starts here: the engine's log is one per model, and every run appends to it."""
        mark = "engine log: "
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        self.engine_log = pathlib.Path(next(ln.split(mark, 1)[1].strip() for ln in lines if mark in ln))
        self.engine_from = self.engine_log.stat().st_size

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

    def ask(self, prompt, max_tokens, leave_after=None, timeout=300):
        """One streaming request read to the end of its stream: its text and how often it ended (`ends`: finish reasons
        and errors). `leave_after`: the client closes the connection that many seconds after it asked (`left`)."""
        r = {"text": "", "ends": 0, "error": None, "left": False, "first": None, "start": time.time(), "end": None}
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        leave = None
        try:
            conn.request("POST", "/v1/chat/completions", headers={"Content-Type": "application/json"},
                         body=json.dumps({"model": "Qwen4-35B-A3B-NVFP4", "max_tokens": max_tokens, "temperature": 0,
                                          "stream": True, "reasoning_effort": "none",
                                          "messages": [{"role": "user", "content": prompt}]}).encode())
            if leave_after is not None:
                def close(sock=conn.sock):   # the response takes the socket from `conn`
                    r["left"] = True
                    sock.shutdown(socket.SHUT_RDWR)
                leave = threading.Timer(leave_after, close)
                leave.start()
            resp = conn.getresponse()
            if resp.status != 200:
                r["ends"], r["error"] = 1, f"http {resp.status}: {resp.read()[:300]!r}"
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                chunk = json.loads(line[5:])
                if "error" in chunk:
                    r["ends"] += 1
                    r["error"] = str(chunk["error"])[:300]
                for choice in chunk.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content") or ""
                    if text and r["first"] is None:
                        r["first"] = time.time()
                    r["text"] += text
                    r["ends"] += choice.get("finish_reason") is not None
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as e:
            if not r["left"]:
                r["error"] = f"{type(e).__name__}: {e}"
        finally:
            if leave is not None:
                leave.cancel()
            conn.close()
        r["end"] = time.time()
        return r

    def running(self):
        """The requests in the engine's slots now, and those that wait for one."""
        live = json.loads(self.request("GET", "/metrics")[1])["live"]
        return live["slots"]["active"] + live["queued"]

    def engine_text(self):
        """What the engine wrote to its own log since `follow_engine_log`: the server repeats only warnings and errors."""
        path = self.engine_log
        if path.stat().st_size < self.engine_from:   # a new engine rotated it
            self.engine_from = 0
        with path.open("rb") as f:
            f.seek(self.engine_from)
            return f.read().decode("utf-8", "replace")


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


def mode_beside(args):
    workdir = pathlib.Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, ok, detail=""):
        checks.append(bool(ok))
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)

    # no expert cache size: every expert is on the card. The decoding slot's own prompt is short enough for the decode windows,
    # so the only loan is the measured read's.
    flags = {"expert-cache": None, "short-read": 512}
    long_prompt = (f"Code one is 7f3a91c2.\n\n{prompt_text(args.prompt_tokens, 7)}\n\nCode two is 0be54d18.\n"
                   "Reply with code one and code two only.")
    short_prompt = "Write the numbers from one to thirty in words, separated by commas."
    decode_prompt = "Write about 2500 words on how bridges work."
    begun, beside = "async loan return: ", "prompt read: beside the running slots"

    def decoding(server, results):
        """Another slot that decodes: returns once its first token is out."""
        def go():
            results.append(server.ask(decode_prompt, 3000))
        size = len(server.engine_text())
        t = threading.Thread(target=go, daemon=True)
        t.start()
        deadline = time.time() + 60
        while time.time() < deadline and t.is_alive() and server.running() < 1:
            time.sleep(0.05)
        time.sleep(0.3)   # past its short prompt
        return t, size

    server = Server(args.bin, args.model, args.gpu, free_port(), workdir, flags=flags)
    try:
        server.wait_ready()
        server.follow_engine_log()
        pid = server.engine_pids()
        short_alone = server.ask(short_prompt, 200)
        alone = server.ask(long_prompt, 40)
        check("the prompt alone is answered", alone["error"] is None and alone["ends"] == 1 and "7f3a91c2" in alone["text"]
              and "0be54d18" in alone["text"], f"error={alone['error']} text={alone['text'][:80]!r}")
        read_s = (alone["first"] or alone["end"]) - alone["start"]
        for k in range(args.stops):
            results = []
            thread, size = decoding(server, results)
            stopped = server.ask(long_prompt, 40, leave_after=read_s * (k + 1) / (args.stops + 1))
            thread.join(timeout=300)
            bg = results[0] if results else {"ends": 0, "error": "still running", "end": 0}
            check(f"stop {k + 1}: the client left during the read, another slot decoding",
                  stopped["left"] and stopped["first"] is None and bg["end"] > stopped["end"],
                  f"after {stopped['end'] - stopped['start']:.2f} s of {read_s:.2f} s")
            check(f"stop {k + 1}: the read's loan went back", begun in server.engine_text()[size:])
            check(f"stop {k + 1}: the decoding request ended once, without an error", bg["ends"] == 1 and bg["error"] is None,
                  f"ends={bg['ends']} error={bg['error']}")
            deadline = time.time() + 30
            while time.time() < deadline and server.running() > 0:
                time.sleep(0.2)
            check(f"stop {k + 1}: no request is left in the engine", server.running() == 0)
        again = server.ask(long_prompt, 40)
        check("the same prompt again gets the text it got alone", again["error"] is None and again["text"] == alone["text"],
              f"error={again['error']} text={again['text'][:80]!r}")
        check("the engine is the same process", pid and server.engine_pids() == pid, f"pid={pid}")
        log = server.engine_text()
        check("a chunk was read beside the running slot", beside in log)
        check("no copy of a return failed", "slots landed" not in log)
    finally:
        server.stop()

    server = Server(args.bin, args.model, args.gpu, free_port(), workdir, fail_batch=1, flags=flags)
    try:
        server.wait_ready()
        server.follow_engine_log()
        pid = server.engine_pids()
        results = []
        thread, size = decoding(server, results)
        check("no loan before the measured read", begun not in server.engine_text()[size:])
        read = server.ask(long_prompt, 40)
        thread.join(timeout=300)
        bg = results[0] if results else {"ends": 0, "error": None}
        log = server.engine_text()[size:]
        check("a chunk was read beside the running slot, and a copy of its loan's return failed",
              beside in log and "injected loan copy failure" in log, "" if "injected" in log else "(a -DBASALT_TEST_INJECTION=ON build?)")
        check("the read ended once, with an error and no text", read["ends"] == 1 and read["error"] and not read["text"],
              f"ends={read['ends']} error={read['error']}")
        check("the decoding request ended once, with an error", bg["ends"] == 1 and bg["error"], f"ends={bg['ends']} error={bg['error']}")
        check("one of them names the failed copy", "injected loan copy failure" in f"{read['error']} {bg['error']}")
        fresh = server.ask(short_prompt, 200)
        check("a short request on the next engine gets the text it got without the injection",
              fresh["error"] is None and fresh["ends"] == 1 and fresh["text"] == short_alone["text"],
              f"error={fresh['error']} text={fresh['text'][:60]!r}")
        check("the engine that failed exited", pid and server.engine_pids() != pid, f"pid={pid} -> {server.engine_pids()}")
    finally:
        server.stop()
    print(f"beside mode: {sum(checks)}/{len(checks)} checks passed")
    return 0 if all(checks) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("failure", "latency", "sustained", "queue", "beside"):
        p = sub.add_parser(name)
        p.add_argument("--bin", required=True)
        p.add_argument("--model", required=True)
        p.add_argument("--gpu", required=True)
        p.add_argument("--label", default="")
        p.add_argument("--reads", type=int, default=6)
        p.add_argument("--prompt-tokens", type=int, default=16384)
        p.add_argument("--concurrency", type=int, default=8)
        p.add_argument("--expert-cache", type=int, default=3072)
        p.add_argument("--stops", type=int, default=4)
        p.add_argument("--workdir", default="/tmp/loan-return-harness")
    args = parser.parse_args()
    args.gpu = int(args.gpu)
    if args.mode == "failure":
        return mode_failure(args)
    if args.mode == "sustained":
        return mode_sustained(args)
    if args.mode == "queue":
        return mode_queue(args)
    if args.mode == "beside":
        return mode_beside(args)
    return mode_latency(args)


if __name__ == "__main__":
    sys.exit(main())
