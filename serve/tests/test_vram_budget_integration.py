"""GPU integration: --vram-budget-mib on, then POST /v1/vram makes the expert tiers re-plan from the budget's room.

The memory-budget feature (`--vram-budget-mib`, `--ram-budget-mib`) adds `--vram-budget-mib`, which flips the
engine's VRAM planning from "the card's host-free VRAM" to "budget minus what the engine already holds"
(`core::vram_room()`).  Code review flagged the one real uncovered path: ExpertTier's open -> replan ->
`VRAM <mib>` -- with the budget on, the serve API's reserve command, `POST /v1/vram {"reserve_mib": N}`
("keep N MiB free"), makes the RAM/VRAM expert tiers RE-PLAN from the budget's room instead of host-free
VRAM, and that has never been executed on real hardware.  This test does it once, end to end:

    1. start `bin/basalt serve --model FILE --vram-budget-mib B` on an idle machine (B = 90% of the
       primary card's free VRAM at start, read with nvidia-smi -- 90% of the free VRAM can never exceed
       the card's total, so the engine's over-card-total refusal cannot fire, and the headroom leaves
       room for the model's weights and session beside the budget's reserve margin),
    2. wait for the engine to reach its ready/loaded state -- poll GET /health until "loaded": true
       (that is only true once the engine has reported READY; the server's own READY deadline is 15 minutes,
       serve/engine/process.py ENGINE_READY_S -- the test polls, never fixed-sleeps, and a hard deadline over
       the whole test fails a hung load instead of letting CI hang),
    3. assert the engine announced the budget at start ("VRAM budget: <B> MiB ..." in its log file),
    4. POST /v1/vram {"reserve_mib": 2048} and assert the engine's ok reply (reserve_mib, the slots it
       holds, vram_free_mib),
    5. assert GET /v1/status's vram_state applied field: applied.reserve_mib == 2048, nothing pending,
       no error,
    6. assert the ExpertTier re-planned: its resize line ("VRAM expert tier N of M experts per layer (K beside the
       prompt workspaces)", the info line of ExpertTier::grow() at src/core/expert_tier.cpp:1737, reached only when
       the command's replan actually opens more expert slots on the card) appears in the engine log after the
       command.

Run it where the CI runner has an NVIDIA RTX Pro 6000 (Blackwell sm_120, 96 GB) and a built bin/basalt;
everywhere else it skips cleanly (no built engine, no visible CUDA GPU -- probed with `nvidia-smi -L` --
or no model file).  The model to load comes from BASALT_TEST_MODEL, or, when unset, the newest *.basalt
file under $HOME/models (the documented default location).  The file must be one of the ExpertTier
models that implement the resize (ernie55, hy4flash, deepseek41): gemma4 and glm5next inherit the
base NotImplemented, so the engine would refuse the command and the test would fail, not skip.  inkling2
answers the command too, but resizes through its own spill mechanism (src/models/inkling2/session.cpp's
set_vram_reserve), which never writes the ExpertTier resize line this test asserts on, so it is left out
of the gate as well.

The machine must be idle: no other program may use the GPU (or much of the RAM).

There is deliberately no off-mode control run here (the same POST /v1/vram without --vram-budget-mib):
it would mean a second full model load to re-execute the host-free semantics that shipped with the
reserve feature itself, while the budget path is the one that never ran.
"""
from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repo root, so `serve` imports stand-alone

ROOT = Path(__file__).resolve().parents[2]

# The ExpertTier models that implement set_vram_reserve (the session.cpp override), under the
# architecture names the model file's meta section spells them, plus the alias serve's dialect
# table also knows (hy_v4_flash).  gemma4 and glm5next inherit the base NotImplemented
# (include/basalt/model/adapter.hpp) and the engine would answer the command with an error;
# inkling2 answers it through its own spill mechanism, which never writes the ExpertTier resize
# line the test's last step asserts on -- so it is excluded here, too.
EXPERT_TIER_ARCHS = ("ernie55", "hy4flash", "hy_v4_flash", "deepseek41")

RESERVE_MIB = 2048            # the reserve to keep free; above the engine's floor (256 MiB driver-paged, 128 MiB else)
LOAD_WAIT_S = 15 * 60         # the server's own READY deadline (ENGINE_READY_S, serve/engine/process.py): longer means nothing
TOTAL_DEADLINE_S = 40 * 60    # the hard deadline over the whole test
LOG_LINE_WAIT_S = 120         # how long the tier's resize line may take to reach the engine log after the reply
STOP_WAIT_S = 60              # how long SIGTERM's graceful stop (the engine's QUIT) may take


def free_port() -> int:
    """A TCP port nothing is using, from the OS's point of view."""
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


def cuda_visible() -> bool:
    """Whether a CUDA GPU is visible here: nvidia-smi lists at least one card."""
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and bool(re.search(r"^GPU \d+:", r.stdout, re.MULTILINE))


def card_free_mib(index: int = 0) -> int | None:
    """The card's free VRAM in MiB from nvidia-smi; None when unreadable."""
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(index)],
                           capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.isdigit():
            return int(line)
    return None


def model_file() -> Path | None:
    """The model to load: BASALT_TEST_MODEL, or the newest *.basalt under $HOME/models when unset."""
    given = os.environ.get("BASALT_TEST_MODEL", "").strip()
    if given:
        p = Path(given).expanduser()
        return p if p.is_file() else None
    default = Path.home() / "models"
    if not default.is_dir():
        return None
    files = sorted(default.glob("*.basalt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def model_arch(path: Path) -> str | None:
    """The model file's architecture (meta section), for the ExpertTier gate."""
    from serve.engine.modelfile import ModelFile
    try:
        meta = json.loads(ModelFile(str(path)).read("meta"))
    except (OSError, ValueError, KeyError):
        return None
    return (meta.get("gguf_kv") or {}).get("general.architecture")


class VramBudgetCommand(unittest.TestCase):
    """One real-hardware run: --vram-budget-mib on, then POST /v1/vram re-plans the expert tiers from it."""

    # ---- process plumbing -----------------------------------------------------------

    def _pump_lines(self, proc, stop: threading.Event) -> None:
        for line in proc.stdout:
            with self._lines_lock:
                self._lines.append(line)
            if stop.is_set():
                break

    def _server_output(self) -> str:
        with self._lines_lock:
            return "".join(self._lines)

    def _http(self, method: str, port: int, path: str, body: dict | None = None) -> tuple[int, dict | None]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.status, json.loads(resp.read().decode() or "{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read().decode() or "{}")
            except (ValueError, json.JSONDecodeError):
                return e.code, None

    def _engine_log_path(self, proc, deadline: float) -> Path:
        """The engine's log file, from the server's own line: `[server] engine log: <path>`."""
        wait_until = time.time() + min(300.0, max(1.0, deadline - time.time()))
        while time.time() < wait_until:
            if proc.poll() is not None:
                self._fail_died(proc)
            m = re.search(r"\[server\] engine log: (\S+)", self._server_output())
            if m:
                p = Path(m.group(1))
                for _ in range(30):                          # the engine creates it when it starts
                    if p.is_file():
                        return p
                    time.sleep(1)
            time.sleep(1)
        self.fail("the server never said where its engine log is; its output:\n" + self._server_output())

    def _wait_loaded(self, proc, port: int, deadline: float) -> None:
        """Poll GET /health until the engine has reached READY ("loaded": true)."""
        while time.time() < deadline:
            if proc.poll() is not None:
                self._fail_died(proc)
            try:
                status, body = self._http("GET", port, "/health")
            except (urllib.error.URLError, OSError):
                time.sleep(2)                                # the server is not listening yet
                continue
            if status == 200 and body and body.get("loaded") is True:
                return
            time.sleep(2)
        self.fail(f"the engine did not reach its ready state within {LOAD_WAIT_S // 60} minutes; "
                  "the last server lines:\n" + self._server_output()[-2000:])

    def _fail_died(self, proc) -> None:
        """The server process ended; fail with what it said and whatever its engine log holds."""
        output = self._server_output()
        try:
            m = re.search(r"\[server\] engine log: (\S+)", output)
            if m and Path(m.group(1)).is_file():
                tail = Path(m.group(1)).read_text(encoding="utf-8", errors="replace")[-4000:]
                output += "\n-- the engine log's last lines --\n" + tail
        except OSError:
            pass
        self.fail(f"the server ended (exit code {proc.returncode}) before the test finished; its output:\n{output}")

    def _stop_server(self, proc, stop: threading.Event) -> None:
        """End the server and its engine, however the test finished: SIGTERM (the server's own graceful
        path -- QUIT to the engine), then SIGKILL.  There is no HTTP stop endpoint: SIGTERM is how a
        container stop ends the server (serve/server.py)."""
        try:
            proc.send_signal(signal.SIGTERM)
        except OSError:
            pass                                             # the server is already gone
        deadline = time.time() + STOP_WAIT_S
        while proc.poll() is None and time.time() < deadline:
            time.sleep(1)
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        stop.set()
        # the engine child ends with the server on every platform (Linux: PR_SET_PDEATHSIG, Windows: the
        # job object), so no stray basalt process outlives this

    # ---- the test -------------------------------------------------------------------

    def test_budgeted_reserve_replans_the_expert_tier(self):
        engine_bin = ROOT / "bin" / "basalt"
        if not engine_bin.is_file():
            self.skipTest("no built bin/basalt")
        if not cuda_visible():
            self.skipTest("no visible CUDA GPU (nvidia-smi -L lists no card): the test needs a real card, "
                          "e.g. the CI runner's RTX Pro 6000")
        model = model_file()
        if model is None:
            self.skipTest("no model file: set BASALT_TEST_MODEL or put a model under $HOME/models")
        arch = model_arch(model)
        if arch not in EXPERT_TIER_ARCHS:
            self.skipTest(f"architecture {arch!r} is not in the test's gate: gemma4 and glm5next inherit the base "
                          "NotImplemented (the engine would refuse the command), and inkling2 resizes through its "
                          "own spill mechanism, which never writes the ExpertTier resize line the test asserts on")
        free = card_free_mib(0)
        if free is None or free < 2 * 1024:
            self.skipTest(f"cannot read the primary card's free VRAM (nvidia-smi) or it holds only {free} MiB")
        budget = int(free * 0.9)
        if budget <= 8192:
            self.skipTest(f"the primary card's 90% budget is only {budget} MiB: too small for a model load")

        port = free_port()
        self._lines, self._lines_lock = [], threading.Lock()
        started_at = time.time()
        total_deadline = started_at + TOTAL_DEADLINE_S
        # --gpu 0 pins the engine's primary card to the card nvidia-smi numbers 0 (the server numbers cards as
        # nvidia-smi does): the budget above was read from that same card
        cmd = [str(engine_bin), "serve", "--model", str(model), "--vram-budget-mib", str(budget),
               "--gpu", "0", "--host", "127.0.0.1", "--port", str(port)]
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        stop = threading.Event()
        threading.Thread(target=self._pump_lines, args=(proc, stop), daemon=True).start()
        self.addCleanup(self._stop_server, proc, stop)

        # 1 -- where the engine's stderr reaches its log file
        log_path = self._engine_log_path(proc, total_deadline)

        # 2 -- the engine reaches its ready/loaded state (poll; the server's own READY deadline is 15 minutes)
        self._wait_loaded(proc, port, min(started_at + LOAD_WAIT_S, total_deadline))
        ready_line = next((l for l in self._server_output().splitlines() if l.startswith("[server] ready")), "")
        self.assertIn(f"127.0.0.1:{port}/v1", ready_line,
                      "the server never announced its ready URL; its output:\n" + self._server_output()[-2000:])

        # 3 -- the engine announced the budget at start (its log file, not the host's free VRAM)
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        self.assertIn(f"VRAM budget: {budget} MiB", log_text,
                      f"the engine did not announce its VRAM budget; its log:\n{log_text[-4000:]}")

        # 4 -- the command: keep RESERVE_MIB of VRAM free, from the budget's room
        pre = os.path.getsize(log_path)                 # where this start's lines end: the tier's resize line is new
        status, body = self._http("POST", port, "/v1/vram", {"reserve_mib": RESERVE_MIB})
        self.assertEqual(status, 200, f"POST /v1/vram answered {status}: {body!r}")
        self.assertIsInstance(body, dict, f"POST /v1/vram answered no JSON object: {body!r}")
        self.assertEqual(body.get("status"), "ok", f"the engine refused the reserve command: {body!r}; "
                                                   f"the engine log's last lines:\n{log_path.read_text(encoding='utf-8', errors='replace')[-2000:]}")
        self.assertEqual(body.get("reserve_mib"), RESERVE_MIB, f"the engine's ok reply: {body!r}")
        self.assertIsInstance(body.get("vram_free_mib"), int, f"the ok reply names the free VRAM: {body!r}")

        # 5 -- /v1/status's vram_state says it is applied: nothing pending, no error
        status, body = self._http("GET", port, "/v1/status")
        self.assertEqual(status, 200, f"GET /v1/status answered {status}: {body!r}")
        vram = (body or {}).get("vram") or {}
        self.assertIsNone(vram.get("error"), f"the vram state reports an error: {vram!r}")
        self.assertIsNone(vram.get("pending"), f"the vram state still has a queued resize: {vram!r}")
        applied = vram.get("applied") or {}
        self.assertEqual(applied.get("reserve_mib"), RESERVE_MIB,
                         f"/v1/status's vram_state applied field: {vram!r}")

        # 6 -- the ExpertTier re-planned: its resize line, written after the command, in its own log
        # (the info line of ExpertTier::grow(), src/core/expert_tier.cpp:1737 -- its warning form at :1730 says
        # "cannot take back its", so the pattern is the full success line, not the shared phrase)
        tier_line = re.compile(r"VRAM expert tier \d+ of \d+ experts per layer \(\d+ beside the prompt workspaces\)")
        tier_line_deadline = min(time.time() + LOG_LINE_WAIT_S, total_deadline)
        new_bytes = ""
        while time.time() < tier_line_deadline:
            with log_path.open("rb") as f:
                f.seek(pre)
                new_bytes = f.read().decode("utf-8", errors="replace")
            if tier_line.search(new_bytes):
                break
            time.sleep(2)
        else:
            self.fail("the ExpertTier's resize line never reached its log after the command "
                      f"(its log's new lines:\n{new_bytes[-2000:] or 'nothing new'})")


if __name__ == "__main__":
    unittest.main()
